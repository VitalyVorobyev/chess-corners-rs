//! Application-level helpers.
//!
//! These functions wire up I/O (load image, JSON/PNG output) around the
//! detector APIs so both the CLI and examples can share the same behavior.

use anyhow::{bail, Context, Result};
use chess_corners::{
    AxisEstimate, CornerDescriptor, Detector, DetectorConfig, ImageRefiner, OnReject, SaddlePoint,
    SearchScale,
};
use clap::ValueEnum;
use image::{ImageBuffer, ImageReader, Luma};
use log::info;
use serde::{Deserialize, Serialize};
use std::{fs::File, io::Write, path::Path, path::PathBuf};

/// Speed/accuracy level selector exposed by the CLI (`--level`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum Level {
    Fast,
    Balanced,
    Thorough,
}

impl Level {
    fn detector_config(self) -> DetectorConfig {
        match self {
            Self::Fast => DetectorConfig::fast(),
            Self::Balanced => DetectorConfig::balanced(),
            Self::Thorough => DetectorConfig::thorough(),
        }
    }
}

/// The CLI's JSON config file: the run's I/O settings plus the detector
/// configuration nested under `detector`. Unknown keys are rejected at
/// every level.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ConfigFile {
    image: PathBuf,
    output_json: Option<PathBuf>,
    output_png: Option<PathBuf>,
    log_level: Option<String>,
    detector: Option<DetectorConfig>,
}

impl ConfigFile {
    /// The run this file describes. `level` and the file's `detector` block
    /// both name a whole detector configuration, so only one may be given;
    /// with neither it is the library default.
    fn resolve(self, level: Option<Level>) -> Result<DetectionConfig> {
        let detector = match (self.detector, level) {
            (Some(_), Some(_)) => bail!(
                "--level and the config file's \"detector\" block both set the detector \
                 configuration; drop one of them (other flags override single settings)"
            ),
            (Some(detector), None) => detector,
            (None, Some(level)) => level.detector_config(),
            (None, None) => DetectorConfig::default(),
        };
        Ok(DetectionConfig {
            image: self.image,
            output_json: self.output_json,
            output_png: self.output_png,
            log_level: self.log_level,
            detector,
        })
    }
}

/// One detection run: its I/O settings and the detector configuration.
#[derive(Debug)]
pub struct DetectionConfig {
    pub image: PathBuf,
    pub output_json: Option<PathBuf>,
    pub output_png: Option<PathBuf>,
    #[cfg_attr(
        feature = "tracing",
        allow(dead_code, reason = "the tracing subscriber sets its own filter")
    )]
    pub log_level: Option<String>,
    pub detector: DetectorConfig,
}

/// CLI overrides applied on top of the detector configuration the JSON file or
/// `--level` selected. Each `Option` represents a flag the user passed on the
/// command line; `None` means "leave the selected value alone".
#[derive(Debug, Default)]
pub struct DetectionOverrides {
    pub output_json: Option<PathBuf>,
    pub output_png: Option<PathBuf>,
    pub threshold: Option<f32>,
    pub scale: Option<SearchScale>,
    pub refiner_radius: Option<i32>,
    pub on_reject: Option<OnReject>,
    /// Takes the image refiner away.
    pub no_refiner: bool,
}

#[derive(Serialize)]
pub struct AxisOut {
    pub angle: f32,
    pub fit_std_error: f32,
}

#[derive(Serialize)]
pub struct CornerOut {
    pub x: f32,
    pub y: f32,
    pub response: f32,
    /// `null` when the orientation fit was skipped.
    pub axes: Option<[AxisOut; 2]>,
}

impl From<&AxisEstimate> for AxisOut {
    fn from(a: &AxisEstimate) -> Self {
        Self {
            angle: a.angle,
            fit_std_error: a.fit_std_error,
        }
    }
}

#[derive(Serialize)]
pub struct DetectionDump {
    pub image: String,
    pub width: u32,
    pub height: u32,
    pub detector: DetectorConfig,
    pub corners: Vec<CornerOut>,
}

/// Detect corners and write the results; with `report`, also print what each
/// stage did.
pub fn run_detection(cfg: DetectionConfig, report: bool) -> Result<()> {
    let mut detector = Detector::new(cfg.detector).context("invalid detector config")?;

    let image = || format!("reading image {}", cfg.image.display());
    let img = ImageReader::open(&cfg.image).with_context(image)?;
    let img = img.decode().with_context(image)?.to_luma8();

    info!("image refiner: {:?}", cfg.detector.refiner);
    let corners = detector.detect(&img)?;
    if report {
        println!("{}", detector.diagnostics().report(&img)?);
    }

    let beside_image = |extension| cfg.image.with_extension(extension);
    let json_out = (cfg.output_json.clone()).unwrap_or_else(|| beside_image("corners.json"));
    let dump = DetectionDump {
        image: cfg.image.to_string_lossy().into_owned(),
        width: img.width(),
        height: img.height(),
        detector: cfg.detector,
        corners: corners.iter().map(CornerOut::from).collect(),
    };
    write_json(&json_out, &dump)?;

    let png_out = (cfg.output_png.clone()).unwrap_or_else(|| beside_image("corners.png"));
    let mut vis: ImageBuffer<Luma<u8>, _> = img.clone();
    draw_corners(&mut vis, dump.corners.iter().map(|c| (c.x, c.y)))?;
    vis.save(&png_out)?;

    Ok(())
}

impl From<&CornerDescriptor> for CornerOut {
    fn from(c: &CornerDescriptor) -> Self {
        Self {
            x: c.x,
            y: c.y,
            response: c.response,
            axes: c
                .axes
                .map(|axes| [AxisOut::from(&axes[0]), AxisOut::from(&axes[1])]),
        }
    }
}

pub fn apply_overrides(cfg: &mut DetectionConfig, overrides: DetectionOverrides) -> Result<()> {
    let DetectionOverrides {
        output_json,
        output_png,
        threshold,
        scale,
        refiner_radius,
        on_reject,
        no_refiner,
    } = overrides;

    cfg.output_json = output_json.or(cfg.output_json.take());
    cfg.output_png = output_png.or(cfg.output_png.take());
    let detector = &mut cfg.detector;
    if let Some(v) = threshold {
        detector.threshold = v;
    }
    if let Some(v) = scale {
        detector.scale = v;
    }
    if no_refiner {
        detector.refiner = None;
    }
    if let Some(v) = refiner_radius {
        match &mut detector.refiner {
            Some(ImageRefiner::SaddlePoint(refiner)) => refiner.radius = v,
            _ => detector.refiner = Some(SaddlePoint::new(v).into()),
        }
    }
    if let Some(v) = on_reject {
        match &mut detector.refiner {
            Some(ImageRefiner::SaddlePoint(refiner)) => refiner.on_reject = v,
            _ => bail!("--on-reject needs an image refiner; add --refiner-radius"),
        }
    }
    Ok(())
}

fn draw_corners(
    vis: &mut ImageBuffer<Luma<u8>, Vec<u8>>,
    corners: impl Iterator<Item = (f32, f32)>,
) -> Result<()> {
    for (x_f, y_f) in corners {
        let x = x_f.round() as i32;
        let y = y_f.round() as i32;
        for dy in -1..=1 {
            for dx in -1..=1 {
                let xx = x + dx;
                let yy = y + dy;
                if xx >= 0 && yy >= 0 && xx < vis.width() as i32 && yy < vis.height() as i32 {
                    vis.put_pixel(xx as u32, yy as u32, Luma([255u8]));
                }
            }
        }
    }
    Ok(())
}

fn write_json(path: &Path, value: &impl Serialize) -> Result<()> {
    let mut json_file = File::create(path)?;
    serde_json::to_writer_pretty(&mut json_file, value)?;
    json_file.write_all(b"\n")?;
    Ok(())
}

/// Read the config file at `path`, taking the detector configuration from
/// `level` when given.
pub fn load_config(path: &Path, level: Option<Level>) -> Result<DetectionConfig> {
    let file = File::open(path).with_context(|| format!("opening config {}", path.display()))?;
    let cfg: ConfigFile = serde_json::from_reader(file)
        .with_context(|| format!("parsing config {}", path.display()))?;
    cfg.resolve(level)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn temp_dir() -> PathBuf {
        let dir = std::env::temp_dir().join(format!("chess-corners-cli-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn run_with(detector: DetectorConfig, name: &str) -> Result<serde_json::Value> {
        let dir = temp_dir();
        let output_json = dir.join(format!("{name}.json"));
        run_detection(
            DetectionConfig {
                image: workspace_file("testimages/small.png"),
                output_json: Some(output_json.clone()),
                output_png: Some(dir.join(format!("{name}.png"))),
                log_level: None,
                detector,
            },
            true,
        )?;
        Ok(serde_json::from_reader(File::open(output_json)?)?)
    }

    #[test]
    fn run_writes_the_corners_and_the_config() {
        let dump = run_with(DetectorConfig::fast(), "fast").unwrap();
        assert!(!dump["corners"].as_array().unwrap().is_empty());
        let detector: DetectorConfig = serde_json::from_value(dump["detector"].clone()).unwrap();
        assert_eq!(detector, DetectorConfig::fast());
    }

    /// Runs on `image` without output names.
    fn run_beside(image: PathBuf) -> Result<()> {
        let config = DetectionConfig {
            image,
            output_json: None,
            output_png: None,
            log_level: None,
            detector: DetectorConfig::fast(),
        };
        run_detection(config, false)
    }

    #[test]
    fn results_lie_beside_the_image_by_default() {
        let image = temp_dir().join("board.v2.png");
        std::fs::copy(workspace_file("testimages/small.png"), &image).unwrap();
        run_beside(image.clone()).unwrap();
        for name in ["board.v2.corners.json", "board.v2.corners.png"] {
            assert!(image.with_file_name(name).exists(), "{name}");
        }
    }

    #[test]
    fn an_unreadable_image_is_named() {
        let broken = temp_dir().join("broken.png");
        std::fs::write(&broken, "no image").unwrap();
        for image in [PathBuf::from("missing.png"), broken] {
            let name = image.display().to_string();
            let err = run_beside(image).unwrap_err();
            assert!(format!("{err:#}").contains(&name), "{err:#}");
        }
    }

    #[test]
    fn run_reports_the_library_error_for_an_invalid_config() {
        let base = DetectorConfig::balanced();
        for (detector, needle) in [
            (base.with_threshold(-1.0), "threshold"),
            (base.with_refiner(SaddlePoint::new(0)), "radius"),
        ] {
            let err = run_with(detector, "invalid").unwrap_err();
            assert!(format!("{err:#}").contains(needle), "{err:#}");
        }
    }

    fn workspace_file(rel: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(rel)
    }

    #[test]
    fn example_config_loads_with_its_detector_block() {
        let cfg = load_config(
            &workspace_file("config/chess_cli_config_example.json"),
            None,
        )
        .unwrap();
        assert_eq!(cfg.image, PathBuf::from("testimages/mid.png"));
        assert_eq!(cfg.log_level.as_deref(), Some("info"));
        let algorithm_only: DetectorConfig = serde_json::from_reader(
            File::open(workspace_file("config/chess_algorithm_config_example.json")).unwrap(),
        )
        .unwrap();
        assert_ne!(algorithm_only, DetectorConfig::default());
    }

    #[test]
    fn detector_block_is_optional() {
        let cfg = config_file(r#"{"image": "a.png"}"#).resolve(None).unwrap();
        assert_eq!(cfg.detector, DetectorConfig::default());
        assert_eq!(cfg.output_json, None);
    }

    fn config_file(json: &str) -> ConfigFile {
        serde_json::from_str(json).unwrap()
    }

    const LEVELS: [(Level, fn() -> DetectorConfig); 3] = [
        (Level::Fast, DetectorConfig::fast),
        (Level::Balanced, DetectorConfig::balanced),
        (Level::Thorough, DetectorConfig::thorough),
    ];

    #[test]
    fn a_level_is_the_library_preset_of_its_name() {
        for (level, preset) in LEVELS {
            let file = config_file(r#"{"image": "a.png"}"#);
            assert_eq!(file.resolve(Some(level)).unwrap().detector, preset());
        }
    }

    /// `level` with `flags` on top.
    fn with_flags(level: Level, flags: DetectionOverrides) -> Result<DetectorConfig> {
        let mut cfg = config_file(r#"{"image": "a.png"}"#).resolve(Some(level))?;
        apply_overrides(&mut cfg, flags)?;
        Ok(cfg.detector)
    }

    #[test]
    fn flags_override_the_level() {
        for (level, preset) in LEVELS {
            let flags = DetectionOverrides {
                threshold: Some(55.0),
                scale: Some(SearchScale::Triple),
                no_refiner: true,
                ..Default::default()
            };
            let expected = preset()
                .with_threshold(55.0)
                .with_scale(SearchScale::Triple)
                .without_refiner();
            assert_eq!(with_flags(level, flags).unwrap(), expected, "{level:?}");
        }
    }

    #[test]
    fn refiner_flags_change_only_what_they_name() {
        let radius = DetectionOverrides {
            refiner_radius: Some(1),
            ..Default::default()
        };
        let keep = SaddlePoint::new(1).with_on_reject(OnReject::KeepCenterOfMass);
        assert_eq!(
            with_flags(Level::Thorough, radius).unwrap(),
            DetectorConfig::thorough().with_refiner(keep)
        );
        let on_reject = DetectionOverrides {
            on_reject: Some(OnReject::KeepCenterOfMass),
            ..Default::default()
        };
        let keep = SaddlePoint::new(3).with_on_reject(OnReject::KeepCenterOfMass);
        assert_eq!(
            with_flags(Level::Balanced, on_reject).unwrap(),
            DetectorConfig::balanced().with_refiner(keep)
        );
    }

    #[test]
    fn on_reject_without_a_refiner_is_an_error() {
        let file = r#"{"image": "a.png", "detector": {"refiner": null}}"#;
        let mut cfg = config_file(file).resolve(None).unwrap();
        let flags = DetectionOverrides {
            on_reject: Some(OnReject::Drop),
            ..Default::default()
        };
        let err = apply_overrides(&mut cfg, flags).unwrap_err();
        assert!(err.to_string().contains("--on-reject"), "{err}");
    }

    #[test]
    fn a_level_and_a_detector_block_conflict() {
        for json in [
            r#"{"image": "a.png", "detector": {}}"#,
            r#"{"image": "a.png", "detector": {"threshold": 50.0}}"#,
        ] {
            let err = config_file(json).resolve(Some(Level::Fast)).unwrap_err();
            let message = err.to_string();
            assert!(message.contains("--level"), "{message}");
            assert!(message.contains("\"detector\""), "{message}");
        }
    }

    #[test]
    fn unknown_keys_are_rejected_and_named_at_every_level() {
        for (json, key) in [
            // A 1.x flat file: detector keys beside the CLI keys.
            (r#"{"image": "a.png", "threshold": 30.0}"#, "threshold"),
            (
                r#"{"image": "a.png", "output_jsn": "o.json"}"#,
                "output_jsn",
            ),
            (
                r#"{"image": "a.png", "detector": {"noise_sigma": 1.5}}"#,
                "noise_sigma",
            ),
        ] {
            let err = serde_json::from_str::<ConfigFile>(json)
                .expect_err(json)
                .to_string();
            assert!(
                err.contains(&format!("unknown field `{key}`")),
                "{json}: {err}"
            );
        }
        let old = r#"{"image": "a.png", "detector": {"multiscale": "single_scale"}}"#;
        let err = serde_json::from_str::<ConfigFile>(old).unwrap_err();
        assert!(err.to_string().contains("chess-corners 2.x"), "{err}");
    }
}
