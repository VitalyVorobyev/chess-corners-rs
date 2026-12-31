//! Application-level helpers.
//!
//! These functions wire up I/O (load image, JSON/PNG output) around the
//! detector APIs so both the CLI and examples can share the same behavior.

// The CLI offers the deprecated settings until 3.0 and warns about them.
#![allow(deprecated)]

use anyhow::{bail, Context, Result};
use chess_corners::{
    AxisEstimate, ChessConfig, ChessRing, CornerDescriptor, DetectionStrategy, Detector,
    DetectorConfig, ImageRefiner, MultiscaleConfig, OnRefinerReject, SaddlePointConfig,
    Uncertainty, UpscaleConfig,
};
use clap::ValueEnum;
use image::{ImageBuffer, ImageReader, Luma};
use log::info;
use serde::{Deserialize, Serialize};
use std::{fmt::Display, fs::File, io::Write, path::Path, path::PathBuf};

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

/// Image-refiner selector exposed by the CLI (`--refiner`), with default
/// tuning. `none` keeps the detector's own subpixel localizer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RefinerSel {
    None,
    SaddlePoint,
}

impl RefinerSel {
    fn image_refiner(self) -> Option<ImageRefiner> {
        match self {
            Self::None => None,
            Self::SaddlePoint => Some(ImageRefiner::saddle_point()),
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
            implied_levels: false,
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
    /// `--pyramid-min-size` or `--refinement-radius` switched the pyramid on,
    /// so nobody chose its number of levels.
    pub implied_levels: bool,
}

/// CLI overrides applied on top of the detector configuration the JSON file or
/// `--level` selected. Each `Option` represents a flag the user passed on the
/// command line; `None` means "leave the selected value alone".
#[derive(Debug, Default)]
pub struct DetectionOverrides {
    pub pyramid_levels: Option<u8>,
    pub pyramid_min_size: Option<u32>,
    pub refinement_radius: Option<u32>,
    pub merge_radius: Option<f32>,
    pub output_json: Option<PathBuf>,
    pub output_png: Option<PathBuf>,
    pub threshold: Option<f32>,
    pub chess_ring: Option<ChessRing>,
    pub nms_radius: Option<u32>,
    pub min_cluster_size: Option<u32>,
    /// Override the image refiner (either strategy).
    pub refiner: Option<RefinerSel>,
    /// Override what a ChESS detection does with a corner the image refiner
    /// rejects.
    pub on_refiner_reject: Option<OnRefinerReject>,
    /// Integer upscale factor override. `Some(0)` means no override;
    /// `Some(k)` for k >= 2 sets `upscale = Fixed(k)`.
    pub upscale_factor: Option<u32>,
}

#[derive(Serialize)]
pub struct AxisOut {
    pub angle: f32,
    pub fit_std_error: f32,
}

#[derive(Serialize)]
pub struct CovarianceOut {
    pub xx: f32,
    pub xy: f32,
    pub yy: f32,
}

#[derive(Serialize)]
pub struct CornerOut {
    pub x: f32,
    pub y: f32,
    pub response: f32,
    /// `null` when the orientation fit was skipped.
    pub axes: Option<[AxisOut; 2]>,
    /// Position covariance in px²; `null` when the localizer reports none.
    pub position_covariance: Option<CovarianceOut>,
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
    /// Image noise σ (gray levels) the position covariances were computed
    /// with; `null` when no corner carries one.
    pub noise_sigma: Option<f32>,
    pub corners: Vec<CornerOut>,
}

/// Where the book says what replaces the Radon detector.
const REPLACING_RADON: &str = "https://vitalyvorobyev.github.io/chess-corners-rs/book/part-02-using-the-detector.html#213-replacing-the-radon-detector";

/// The warning for a setting that has another value than the one 3.0 fixes it at.
fn no_longer_constant<T: PartialEq + Display>(name: &str, value: T, constant: T) -> Option<String> {
    (value != constant).then(|| {
        format!(
            "the \"{name}\" setting is deprecated: 3.0 fixes it at {constant}. Where another value \
             finds more corners on real images, it adds false ones, or another preset finds more"
        )
    })
}

/// What to tell a user whose config relies on something deprecated.
/// `implied_levels` is [`DetectionConfig::implied_levels`].
fn deprecation_warnings(cfg: &DetectorConfig, implied_levels: bool) -> Vec<String> {
    let mut warnings = Vec::new();
    if cfg.uncertainty != Uncertainty::Off {
        warnings.push(
            "the \"uncertainty\" setting is deprecated: the position covariance does not tell \
             accurate corners from inaccurate ones. Use one constant: the localization error of \
             the saddle-point refiner is about 0.05 px per axis on real images"
                .to_string(),
        );
    }
    let fixed = DetectorConfig::fast();
    warnings.extend(no_longer_constant(
        "merge_radius",
        cfg.merge_radius,
        fixed.merge_radius,
    ));
    if let (
        MultiscaleConfig::Pyramid {
            levels,
            min_size,
            refinement_radius,
        },
        MultiscaleConfig::Pyramid {
            levels: l,
            min_size: m,
            refinement_radius: r,
        },
    ) = (cfg.multiscale, fixed.multiscale)
    {
        if implied_levels {
            warnings.push(
                "--pyramid-min-size and --refinement-radius are deprecated, and here they switch \
                 a pyramid on: use `--level fast` for a pyramid, or leave them out"
                    .to_string(),
            );
        } else if levels == 1 {
            warnings.push(
                "a pyramid with \"levels\" 1 is deprecated: for a single scale write \
                 \"multiscale\": \"single_scale\" in the config file, or leave out \
                 --pyramid-levels and `--level fast`"
                    .to_string(),
            );
        } else {
            warnings.extend(no_longer_constant("levels", levels, l));
            warnings.extend(no_longer_constant("min_size", min_size, m));
            warnings.extend(no_longer_constant(
                "refinement_radius",
                refinement_radius,
                r,
            ));
        }
    }
    if let Some(ImageRefiner::SaddlePoint(own)) = cfg.refiner {
        let fixed = SaddlePointConfig::default();
        warnings.extend(
            [
                no_longer_constant("max_offset", own.max_offset, fixed.max_offset),
                no_longer_constant("det_margin", own.det_margin, fixed.det_margin),
                no_longer_constant("min_abs_det", own.min_abs_det, fixed.min_abs_det),
            ]
            .into_iter()
            .flatten(),
        );
    }
    let DetectionStrategy::Chess(chess) = cfg.strategy else {
        warnings.push(format!(
            "the Radon detector is deprecated: use `--level thorough`; {REPLACING_RADON} says \
             what to set for small squares"
        ));
        return warnings;
    };
    let (own, fixed) = (cfg.detection, fixed.detection);
    warnings.extend(no_longer_constant(
        "nms_radius",
        own.nms_radius,
        fixed.nms_radius,
    ));
    warnings.extend(no_longer_constant(
        "min_cluster_size",
        own.min_cluster_size,
        fixed.min_cluster_size,
    ));
    let fixed = ChessConfig::default();
    warnings.extend(no_longer_constant(
        "center_of_mass.radius",
        chess.center_of_mass.radius,
        fixed.center_of_mass.radius,
    ));
    if chess.ring != fixed.ring {
        warnings.push(
            "the \"broad\" ring is deprecated: for blurred boards lower the threshold instead"
                .to_string(),
        );
    }
    warnings
}

/// Detect corners and write the results; with `report`, also print what each
/// stage did.
pub fn run_detection(cfg: DetectionConfig, report: bool) -> Result<()> {
    let mut detector = Detector::new(cfg.detector).context("invalid detector config")?;
    for warning in deprecation_warnings(&cfg.detector, cfg.implied_levels) {
        // Not through the logger: `log_level` could hide it.
        eprintln!("warning: {warning}");
    }

    let img = ImageReader::open(&cfg.image)?.decode()?.to_luma8();

    log_active_refiner(&cfg.detector);
    let corners = detector.detect(&img)?;
    if report {
        println!("{}", detector.diagnostics().report(&img)?);
    }

    let multiscale_active = matches!(cfg.detector.multiscale, MultiscaleConfig::Pyramid { .. });
    let json_out = cfg.output_json.clone().unwrap_or_else(|| {
        if multiscale_active {
            cfg.image.with_extension("multiscale.corners.json")
        } else {
            cfg.image.with_extension("corners.json")
        }
    });
    let dump = DetectionDump {
        image: cfg.image.to_string_lossy().into_owned(),
        width: img.width(),
        height: img.height(),
        detector: cfg.detector,
        noise_sigma: detector.last_noise_sigma(),
        corners: corners.iter().map(CornerOut::from).collect(),
    };
    write_json(&json_out, &dump)?;

    let png_out = cfg.output_png.clone().unwrap_or_else(|| {
        if multiscale_active {
            cfg.image.with_extension("multiscale.corners.png")
        } else {
            cfg.image.with_extension("corners.png")
        }
    });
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
            position_covariance: c.position_covariance.map(|p| CovarianceOut {
                xx: p.xx,
                xy: p.xy,
                yy: p.yy,
            }),
        }
    }
}

fn log_active_refiner(cfg: &DetectorConfig) {
    let localizer = match &cfg.strategy {
        DetectionStrategy::Chess(chess) => format!("{:?}", chess.center_of_mass),
        DetectionStrategy::Radon(radon) => format!("{:?} peak fit", radon.peak_fit),
        _ => "<unknown strategy>".to_string(),
    };
    info!("localizer: {localizer}; image refiner: {:?}", cfg.refiner);
}

fn chess_strategy_mut(cfg: &mut DetectorConfig) -> Option<&mut ChessConfig> {
    match &mut cfg.strategy {
        DetectionStrategy::Chess(c) => Some(c),
        _ => None,
    }
}

pub fn apply_overrides(cfg: &mut DetectionConfig, overrides: DetectionOverrides) {
    let DetectionOverrides {
        pyramid_levels,
        pyramid_min_size,
        refinement_radius,
        merge_radius,
        output_json,
        output_png,
        threshold,
        chess_ring,
        nms_radius,
        min_cluster_size,
        refiner,
        on_refiner_reject,
        upscale_factor,
    } = overrides;

    // Multiscale overrides apply to the top-level multiscale field,
    // which is honoured by both ChESS and Radon strategies. Any single
    // multiscale override coerces `multiscale` from `SingleScale` →
    // `Pyramid { defaults }` so subsequent fields land somewhere visible.
    if pyramid_levels.is_some() || pyramid_min_size.is_some() || refinement_radius.is_some() {
        if cfg.detector.multiscale == MultiscaleConfig::SingleScale {
            cfg.detector.multiscale = MultiscaleConfig::pyramid_default();
            cfg.implied_levels = pyramid_levels.is_none();
        }
        if let MultiscaleConfig::Pyramid {
            levels,
            min_size,
            refinement_radius: radius,
        } = &mut cfg.detector.multiscale
        {
            *levels = pyramid_levels.unwrap_or(*levels);
            *min_size = pyramid_min_size.map_or(*min_size, |v| v as usize);
            *radius = refinement_radius.unwrap_or(*radius);
        }
    }
    if let Some(v) = merge_radius {
        cfg.detector.merge_radius = v;
    }
    if let Some(v) = output_json {
        cfg.output_json = Some(v);
    }
    if let Some(v) = output_png {
        cfg.output_png = Some(v);
    }
    if let Some(v) = threshold {
        cfg.detector.threshold = v;
    }
    if let Some(v) = chess_ring {
        if let Some(chess) = chess_strategy_mut(&mut cfg.detector) {
            chess.ring = v;
        }
    }
    if let Some(v) = on_refiner_reject {
        if let Some(chess) = chess_strategy_mut(&mut cfg.detector) {
            chess.on_refiner_reject = v;
        }
    }
    // NMS / clustering are shared detection knobs honoured by both
    // strategies; they live on `DetectorConfig::detection`.
    if let Some(v) = nms_radius {
        cfg.detector.detection.nms_radius = v;
    }
    if let Some(v) = min_cluster_size {
        cfg.detector.detection.min_cluster_size = v;
    }
    if let Some(v) = refiner {
        cfg.detector.refiner = v.image_refiner();
    }
    // `Some(0)` is the documented sentinel for "no override — keep the value
    // parsed from the JSON config". Any other value is forwarded to
    // `UpscaleConfig::Fixed`; `Detector::new` rejects factors outside
    // `{2, 3, 4}` with a clear error.
    if let Some(factor) = upscale_factor {
        if factor != 0 {
            cfg.detector.upscale = UpscaleConfig::Fixed(factor);
        }
    }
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

    fn empty_overrides() -> DetectionOverrides {
        DetectionOverrides::default()
    }

    fn radon_detection_config() -> DetectionConfig {
        let mut detector = DetectorConfig::radon();
        // Sanity: confirm `DetectorConfig::radon()` actually selects the
        // Radon strategy, so the regression below tests the intended
        // dispatch path.
        assert!(matches!(detector.strategy, DetectionStrategy::Radon(_)));
        // Pin the shared NMS / cluster fields away from defaults so the
        // override path is observable.
        detector.detection.nms_radius = 7;
        detector.detection.min_cluster_size = 3;
        DetectionConfig {
            image: PathBuf::from("ignored.png"),
            output_json: None,
            output_png: None,
            log_level: None,
            detector,
            implied_levels: false,
        }
    }

    #[test]
    fn nms_radius_override_applies_to_active_radon_strategy() {
        let mut cfg = radon_detection_config();
        apply_overrides(
            &mut cfg,
            DetectionOverrides {
                nms_radius: Some(11),
                ..empty_overrides()
            },
        );
        assert!(matches!(cfg.detector.strategy, DetectionStrategy::Radon(_)));
        assert_eq!(cfg.detector.detection.nms_radius, 11);
    }

    #[test]
    fn min_cluster_size_override_applies_to_active_radon_strategy() {
        let mut cfg = radon_detection_config();
        apply_overrides(
            &mut cfg,
            DetectionOverrides {
                min_cluster_size: Some(5),
                ..empty_overrides()
            },
        );
        assert!(matches!(cfg.detector.strategy, DetectionStrategy::Radon(_)));
        assert_eq!(cfg.detector.detection.min_cluster_size, 5);
    }

    #[test]
    fn nms_overrides_still_apply_to_chess_strategy() {
        let mut cfg = DetectionConfig {
            image: PathBuf::from("ignored.png"),
            output_json: None,
            output_png: None,
            log_level: None,
            detector: DetectorConfig::chess(),
            implied_levels: false,
        };
        apply_overrides(
            &mut cfg,
            DetectionOverrides {
                nms_radius: Some(9),
                min_cluster_size: Some(4),
                ..empty_overrides()
            },
        );
        assert!(matches!(cfg.detector.strategy, DetectionStrategy::Chess(_)));
        assert_eq!(cfg.detector.detection.nms_radius, 9);
        assert_eq!(cfg.detector.detection.min_cluster_size, 4);
    }

    // The shared detection knobs must reach both detectors' low-level
    // params. If a future change drops the threading for one strategy,
    // this fails fast — better than a silent CLI-override no-op.
    #[test]
    fn shared_detection_params_reach_both_strategies() {
        let cfg = DetectorConfig::chess().with_detection(|d| {
            d.nms_radius = 5;
            d.min_cluster_size = 3;
        });
        let chess = cfg.chess_params();
        assert_eq!(chess.nms_radius, 5);
        assert_eq!(chess.min_cluster_size, 3);

        let cfg = DetectorConfig::radon().with_detection(|d| {
            d.nms_radius = 6;
            d.min_cluster_size = 2;
        });
        let radon = cfg.radon_detector_params();
        assert_eq!(radon.nms_radius, 6);
        assert_eq!(radon.min_cluster_size, 2);
    }

    fn detection_config_with_upscale(upscale: UpscaleConfig) -> DetectionConfig {
        let mut detector = DetectorConfig::chess();
        detector.upscale = upscale;
        DetectionConfig {
            image: PathBuf::from("ignored.png"),
            output_json: None,
            output_png: None,
            log_level: None,
            detector,
            implied_levels: false,
        }
    }

    #[test]
    fn upscale_factor_zero_preserves_json_config_value() {
        let mut cfg = detection_config_with_upscale(UpscaleConfig::Fixed(3));
        apply_overrides(
            &mut cfg,
            DetectionOverrides {
                upscale_factor: Some(0),
                ..empty_overrides()
            },
        );
        assert_eq!(cfg.detector.upscale, UpscaleConfig::Fixed(3));
    }

    #[test]
    fn upscale_factor_nonzero_overrides_json_config_value() {
        let mut cfg = detection_config_with_upscale(UpscaleConfig::Disabled);
        apply_overrides(
            &mut cfg,
            DetectionOverrides {
                upscale_factor: Some(2),
                ..empty_overrides()
            },
        );
        assert_eq!(cfg.detector.upscale, UpscaleConfig::Fixed(2));
    }

    fn run_with(detector: DetectorConfig, name: &str) -> Result<serde_json::Value> {
        let dir = std::env::temp_dir().join(format!("chess-corners-cli-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let output_json = dir.join(format!("{name}.json"));
        run_detection(
            DetectionConfig {
                image: workspace_file("testimages/small.png"),
                output_json: Some(output_json.clone()),
                output_png: Some(dir.join(format!("{name}.png"))),
                log_level: None,
                detector,
                implied_levels: false,
            },
            true,
        )?;
        Ok(serde_json::from_reader(File::open(output_json)?)?)
    }

    /// The CLI accepts exactly the detector configs the library does: a zero
    /// `merge_radius`, `refinement_radius` or `min_size` is an ordinary value.
    #[test]
    fn run_accepts_zero_radii() {
        let detector = DetectorConfig::chess()
            .with_merge_radius(0.0)
            .with_multiscale(MultiscaleConfig::pyramid(2, 0, 0));
        let dump = run_with(detector, "zero-radii").unwrap();
        assert!(!dump["corners"].as_array().unwrap().is_empty());
    }

    #[test]
    fn run_reports_the_library_error_for_an_invalid_config() {
        for (detector, needle) in [
            (DetectorConfig::chess().with_radon(|_| {}), "fraction"),
            (
                DetectorConfig::chess().with_merge_radius(-1.0),
                "merge_radius",
            ),
            (
                DetectorConfig::chess().with_upscale(UpscaleConfig::Fixed(9)),
                "upscale factor 9",
            ),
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
        for detector in [cfg.detector, algorithm_only] {
            assert_eq!(deprecation_warnings(&detector, false), [""; 0]);
        }
    }

    #[test]
    fn a_config_that_repeats_the_constants_does_not_warn() {
        for (_, preset) in LEVELS {
            assert_eq!(deprecation_warnings(&preset(), false), [""; 0]);
        }
    }

    #[test]
    fn one_level_is_sent_to_a_single_scale() {
        let json = r#"{"image": "a.png", "detector": {"multiscale":
            {"pyramid": {"levels": 1, "min_size": 64, "refinement_radius": 4}}}}"#;
        let from_file = config_file(json).resolve(None).unwrap();
        let mut from_flag = config_file(r#"{"image": "a.png"}"#).resolve(None).unwrap();
        apply_overrides(
            &mut from_flag,
            DetectionOverrides {
                pyramid_levels: Some(1),
                ..empty_overrides()
            },
        );
        for cfg in [from_file, from_flag] {
            let warnings = deprecation_warnings(&cfg.detector, cfg.implied_levels);
            assert_eq!(warnings.len(), 1, "{warnings:?}");
            assert!(warnings[0].contains("single_scale"), "{warnings:?}");
        }
    }

    #[test]
    fn pyramid_flags_do_not_warn_about_levels_nobody_set() {
        for flags in [
            DetectionOverrides {
                pyramid_min_size: Some(64),
                ..empty_overrides()
            },
            DetectionOverrides {
                refinement_radius: Some(3),
                ..empty_overrides()
            },
        ] {
            let mut cfg = config_file(r#"{"image": "a.png"}"#).resolve(None).unwrap();
            apply_overrides(&mut cfg, flags);
            let warnings = deprecation_warnings(&cfg.detector, cfg.implied_levels);
            assert_eq!(warnings.len(), 1, "{warnings:?}");
            assert!(!warnings[0].contains("levels"), "{warnings:?}");
            assert!(warnings[0].contains("--level fast"), "{warnings:?}");
        }
    }

    #[test]
    fn deprecated_settings_warn_once_each() {
        for (detector, needles) in [
            (
                r#""uncertainty": {"propagated": {"noise": "estimate"}}"#,
                &["uncertainty"][..],
            ),
            (r#""merge_radius": 2.0"#, &["merge_radius"]),
            (
                r#""detection": {"nms_radius": 3, "min_cluster_size": 1}"#,
                &["nms_radius", "min_cluster_size"],
            ),
            (
                r#""multiscale": {"pyramid": {"levels": 3, "min_size": 64, "refinement_radius": 4}}"#,
                &["levels", "min_size", "refinement_radius"],
            ),
            (
                r#""refiner": {"saddle_point": {"max_offset": 2.0, "det_margin": 0.0, "min_abs_det": 0.0}}"#,
                &["max_offset", "det_margin", "min_abs_det"],
            ),
            (
                r#""strategy": {"chess": {"ring": "broad", "center_of_mass": {"radius": 1}}}"#,
                &["center_of_mass.radius", "ring"],
            ),
            (r#""strategy": {"radon": {}}"#, &["Radon"]),
        ] {
            let json = format!(r#"{{"image": "a.png", "detector": {{{detector}}}}}"#);
            let cfg = config_file(&json).resolve(None).unwrap();
            let warnings = deprecation_warnings(&cfg.detector, cfg.implied_levels);
            assert_eq!(warnings.len(), needles.len(), "{warnings:?}");
            for (warning, needle) in warnings.iter().zip(needles) {
                assert!(warning.contains(needle), "{warning}");
            }
        }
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

    #[test]
    fn flags_override_the_level() {
        for (level, preset) in LEVELS {
            let mut cfg = config_file(r#"{"image": "a.png"}"#)
                .resolve(Some(level))
                .unwrap();
            apply_overrides(
                &mut cfg,
                DetectionOverrides {
                    threshold: Some(55.0),
                    refiner: Some(RefinerSel::None),
                    pyramid_min_size: Some(64),
                    ..empty_overrides()
                },
            );
            // The levels without a pyramid get the three-level one.
            let levels = if level == Level::Fast { 2 } else { 3 };
            let expected = preset()
                .with_threshold(55.0)
                .without_refiner()
                .with_multiscale(MultiscaleConfig::pyramid(levels, 64, 3));
            assert_eq!(cfg.detector, expected, "{level:?}");
        }
    }

    #[test]
    fn a_level_and_a_detector_block_conflict() {
        for json in [
            r#"{"image": "a.png", "detector": {"strategy": {"radon": {}}}}"#,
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
            (
                r#"{"image": "a.png", "detector": {"strategy": {"chess": {"refiner": "center_of_mass"}}}}"#,
                "refiner",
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
    }
}
