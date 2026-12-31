//! Runs named detector configs over the images of a manifest.
//!
//! ```text
//! corner-bench-runner presets                                  named configs, to stdout
//! corner-bench-runner boards MANIFEST OUT                      OUT/boards/<capture>.png
//! corner-bench-runner detect MANIFEST CONFIGS OUT [CAPTURE,..] OUT/raw/<capture>@<scale>/<config>.json
//! corner-bench-runner time   MANIFEST CONFIGS OUT ROUNDS [CAPTURE,..] OUT/timing/<capture>@<scale>.json
//! corner-bench-runner --set NAME=VALUE detect ..
//! ```
//!
//! `detect` skips an output whose key (this binary, config, variant, manifest
//! entry, image sizes and dates) has not changed. A file under its final name is
//! complete: a run that is stopped leaves `.part` files, which the next one starts
//! again. `--set` runs a variant that the detector reads from an environment
//! variable; `+VALUE` is added to the names of the configs. Formats: `../README.md`.

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fs::{File, OpenOptions};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::io::{BufReader, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use calib_targets::charuco::CharucoParams;
use calib_targets::detect::{
    detect_charuco_with_corners, detect_puzzleboard_with_corners, gray_view, DetectError,
};
use calib_targets::printable::{
    render_screen_target, CharucoTargetSpec, PuzzleBoardTargetSpec, ScreenTargetOptions, TargetSpec,
};
use calib_targets::puzzleboard::PuzzleBoardParams;
use calib_targets::{chessboard::ChessCorner, core::AxisEstimate};
use chess_corners::{CornerDescriptor, Detector, DetectorConfig, ImageRefiner, OnRefinerReject};
use image::GrayImage;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

// Does not compile if calib-targets was built with another chess-corners than
// this checkout: Cargo ignores a patch whose version does not fit.
const _: fn() -> DetectorConfig = calib_targets::detect::default_chess_config;

/// Side of one square in the board rasters, px.
const RASTER_SQUARE: u32 = 64;

#[derive(Deserialize)]
struct Manifest {
    captures: Vec<Capture>,
}

/// The fields the runner needs; the scorer reads more from the same entry.
#[derive(Deserialize, Serialize)]
struct Capture {
    id: String,
    /// Folder of the images; `$NAME` at its start is an environment variable.
    root: String,
    target: Target,
    #[serde(default = "one")]
    scales: Vec<u32>,
    images: Vec<ImageEntry>,
}

fn one() -> Vec<u32> {
    vec![1]
}

#[derive(Deserialize, Serialize, Clone)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum Target {
    /// Nothing in the images is a chessboard corner.
    None,
    Charuco {
        rows: u32,
        cols: u32,
        square_mm: f64,
        marker_rel: f64,
        dictionary: String,
        /// Side of the white square inside every black one; none by default.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        inner_square_rel: Option<f64>,
    },
    Puzzleboard {
        rows: u32,
        cols: u32,
        square_mm: f64,
    },
}

#[derive(Deserialize, Serialize)]
struct ImageEntry {
    view: String,
    cam: u32,
    path: String,
}

#[derive(Deserialize, Serialize, Clone)]
#[serde(deny_unknown_fields)]
struct Named {
    name: String,
    config: DetectorConfig,
}

impl Target {
    fn printable(&self) -> Result<Option<TargetSpec>> {
        Ok(match self {
            Self::None => None,
            Self::Charuco {
                rows,
                cols,
                square_mm,
                marker_rel,
                dictionary,
                inner_square_rel,
            } => {
                let dictionary = serde_json::from_value(json!(dictionary))?;
                let mut spec =
                    CharucoTargetSpec::new(*rows, *cols, *square_mm, *marker_rel, dictionary);
                spec.inner_square_rel = *inner_square_rel;
                Some(TargetSpec::Charuco(spec))
            }
            Self::Puzzleboard {
                rows,
                cols,
                square_mm,
            } => Some(TargetSpec::PuzzleBoard(PuzzleBoardTargetSpec::new(
                *rows, *cols, *square_mm,
            ))),
        })
    }
}

impl Capture {
    fn folder(&self) -> Result<PathBuf> {
        let Some(rest) = self.root.strip_prefix('$') else {
            return Ok(PathBuf::from(&self.root));
        };
        let (name, tail) = rest.split_once('/').unwrap_or((rest, ""));
        let base = std::env::var(name).map_err(|_| format!("${name} is not set"))?;
        Ok(Path::new(&base).join(tail))
    }
}

/// Mean of `s`×`s` blocks; a remainder at the right and bottom is cut off, so
/// that x_small = (x + 0.5) / s - 0.5.
fn area_average(image: GrayImage, s: u32) -> GrayImage {
    if s == 1 {
        return image;
    }
    GrayImage::from_fn(image.width() / s, image.height() / s, |x, y| {
        let mut sum = 0u32;
        for dy in 0..s {
            for dx in 0..s {
                sum += u32::from(image.get_pixel(x * s + dx, y * s + dy)[0]);
            }
        }
        image::Luma([((sum + s * s / 2) / (s * s)) as u8])
    })
}

fn load(folder: &Path, entry: &ImageEntry, scale: u32) -> Result<GrayImage> {
    let path = folder.join(&entry.path);
    let image = image::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(area_average(image.into_luma8(), scale))
}

/// `[x_mm, y_mm, x_px, y_px, index of the detected corner or -1]` per labelled
/// corner, or why there are none. The strength floor of calib-targets is off:
/// it is made for ChESS responses, and Radon's have another unit.
fn labels(image: &GrayImage, corners: &[CornerDescriptor], target: &Target) -> Result<Value> {
    let input: Vec<ChessCorner> = corners
        .iter()
        .map(|c| {
            let axes = c.axes.map_or([AxisEstimate::default(); 2], |a| {
                a.map(|a| AxisEstimate {
                    angle: a.angle,
                    fit_std_error: a.fit_std_error,
                })
            });
            ChessCorner::new([c.x, c.y].into(), axes, c.response)
        })
        .collect();
    let found: std::result::Result<Vec<_>, DetectError> = match target.printable()? {
        Some(TargetSpec::Charuco(spec)) => {
            let mut params = CharucoParams::for_board(spec.to_board_spec());
            params.chessboard.min_corner_strength = 0.0;
            detect_charuco_with_corners(&gray_view(image), &input, &params).map(|d| {
                d.corners
                    .iter()
                    .map(|c| (c.target_position, c.position))
                    .collect()
            })
        }
        Some(TargetSpec::PuzzleBoard(spec)) => {
            let mut params = PuzzleBoardParams::for_board(spec.to_board_spec()?);
            params.chessboard.min_corner_strength = 0.0;
            detect_puzzleboard_with_corners(&gray_view(image), &input, &params).map(|d| {
                d.corners
                    .iter()
                    .map(|c| (c.target_position, c.position))
                    .collect()
            })
        }
        _ => return Ok(json!([])),
    };
    Ok(match found {
        Err(e) => json!(e.to_string()),
        Ok(found) => found
            .iter()
            .map(|(board, at)| {
                let own = corners.iter().position(|c| c.x == at.x && c.y == at.y);
                json!([board.x, board.y, at.x, at.y, own.map_or(-1, |i| i as i64)])
            })
            .collect(),
    })
}

/// `[x, y, response, angle 1, error 1, angle 2, error 2, cov xx, xy, yy]`.
#[allow(deprecated)] // the covariance: a field like any other as long as it exists
fn row(c: &CornerDescriptor) -> Value {
    let axes = c.axes.map(|a| a.map(|a| [a.angle, a.fit_std_error]));
    let cov = c.position_covariance.map(|p| [p.xx, p.xy, p.yy]);
    json!([
        c.x,
        c.y,
        c.response,
        axes.map(|a| a[0][0]),
        axes.map(|a| a[0][1]),
        axes.map(|a| a[1][0]),
        axes.map(|a| a[1][1]),
        cov.map(|p| p[0]),
        cov.map(|p| p[1]),
        cov.map(|p| p[2])
    ])
}

fn run_image(image: &GrayImage, entry: &ImageEntry, target: &Target, c: &Named) -> Result<Value> {
    let mut detector = Detector::new(c.config)?;
    let corners = detector.detect(image)?;
    let report = detector.diagnostics().report(image)?;
    let search = |s: &chess_corners::diagnostics::SearchReport| {
        json!({
            "scale": s.scale, "strongest_response": s.strongest_response, "threshold": s.threshold,
            "candidates": s.candidates, "removed_isolated": s.removed_isolated,
            "removed_not_saddle": s.removed_not_saddle, "removed_by_refiner": s.removed_by_refiner,
            "removed_below_frame_threshold": s.removed_below_frame_threshold,
            "found": s.found, "at_fallback_position": s.at_fallback_position,
        })
    };
    if report.corners != corners.len() {
        return Err("the report and the detection disagree".into());
    }
    Ok(json!({
        "view": entry.view, "cam": entry.cam,
        "size": [image.width(), image.height()],
        "corners": corners.iter().map(row).collect::<Vec<_>>(),
        "labels": labels(image, &corners, target)?,
        "report": {
            "search": search(&report.search),
            "window_search": report.window_search.as_ref().map(search),
            "merged_duplicates": report.merged_duplicates,
        },
    }))
}

fn hash(value: impl Hash) -> String {
    let mut h = DefaultHasher::new();
    value.hash(&mut h);
    format!("{:016x}", h.finish())
}

fn write(path: &Path, value: &Value) -> Result<()> {
    std::fs::create_dir_all(path.parent().expect("has a parent"))?;
    let part = path.with_extension("part");
    std::fs::write(&part, serde_json::to_vec(value)?)?;
    Ok(std::fs::rename(part, path)?)
}

/// The key of a stored output. A cut-off file does not parse, so it has none.
fn stored_key(path: &Path) -> Option<String> {
    #[derive(Deserialize)]
    struct Stored {
        key: String,
    }
    let file = BufReader::new(File::open(path).ok()?);
    Some(serde_json::from_reader::<_, Stored>(file).ok()?.key)
}

/// An output that grows image by image beside its place, and moves there when it is complete.
struct Output<'a> {
    config: &'a Named,
    path: PathBuf,
    part: PathBuf,
    /// What follows the last image.
    tail: String,
}

impl<'a> Output<'a> {
    /// `frame` is the whole output with an empty list of images. Its keys stay in this order,
    /// because `sources` in `reference.py` hashes the bytes from `images` to `key`.
    fn begin(config: &'a Named, path: PathBuf, frame: &Value) -> Result<Self> {
        std::fs::create_dir_all(path.parent().expect("has a parent"))?;
        let part = path.with_extension("part");
        let frame = frame.to_string();
        let at = frame.find(r#""images":[]"#).expect("has images") + r#""images":["#.len();
        std::fs::write(&part, &frame[..at])?;
        let tail = frame[at..].to_owned();
        Ok(Self {
            config,
            path,
            part,
            tail,
        })
    }

    /// Opened for each call: a file per config would exceed the limit of open files.
    fn append(&self, bytes: &[u8]) -> Result<()> {
        let mut file = OpenOptions::new().append(true).open(&self.part)?;
        Ok(file.write_all(bytes)?)
    }

    fn finish(&self) -> Result<()> {
        self.append(self.tail.as_bytes())?;
        Ok(std::fs::rename(&self.part, &self.path)?)
    }
}

/// Holds one image per thread and their results for one config at a time.
fn detect(captures: &[Capture], configs: &[Named], variant: &str, out: &Path) -> Result<()> {
    let binary = hash(std::fs::read(std::env::current_exe()?)?);
    for capture in captures {
        let folder = capture.folder()?;
        let mut files = Vec::new();
        for e in &capture.images {
            let meta = std::fs::metadata(folder.join(&e.path))?;
            files.push((meta.len(), meta.modified()?));
        }
        for &scale in &capture.scales {
            // The configs whose stored output is missing or old.
            let mut todo = Vec::new();
            for c in configs {
                let config = serde_json::to_string(&c.config)?;
                let key = hash((
                    &binary,
                    &config,
                    variant,
                    serde_json::to_string(&capture.target)?,
                    serde_json::to_string(&capture.images)?,
                    &files,
                    scale,
                ));
                let path = out.join(format!("raw/{}@{scale}/{}.json", capture.id, c.name));
                if stored_key(&path).as_ref() != Some(&key) {
                    let output = Output::begin(
                        c,
                        path,
                        &json!({"key": key, "binary": binary, "capture": capture.id, "scale": scale,
                                "name": c.name, "config": c.config, "variant": variant, "images": []}),
                    )?;
                    todo.push(output);
                }
            }
            let batch = rayon::current_num_threads();
            for (b, entries) in capture.images.chunks(batch).enumerate() {
                if todo.is_empty() {
                    break;
                }
                let images: Vec<GrayImage> = entries
                    .par_iter()
                    .map(|e| load(&folder, e, scale))
                    .collect::<Result<_>>()?;
                for output in &todo {
                    let rows: Vec<Vec<u8>> = images
                        .par_iter()
                        .zip(entries)
                        .map(|(image, e)| {
                            let row = run_image(image, e, &capture.target, output.config)?;
                            Ok(serde_json::to_vec(&row)?)
                        })
                        .collect::<Result<_>>()?;
                    let comma: &[u8] = if b == 0 { b"" } else { b"," };
                    output.append(&[comma, &rows.join(&b',')].concat())?;
                }
            }
            for output in &todo {
                output.finish()?;
            }
            let (new, all) = (todo.len(), configs.len());
            println!("{}@{scale}: {new} of {all} configs run", capture.id);
        }
    }
    Ok(())
}

/// Every image is detected `rounds` times by every config, the configs taking
/// turns, on one thread. The first round warms the buffers up and is not kept.
fn time(captures: &[Capture], configs: &[Named], out: &Path, rounds: usize) -> Result<()> {
    for capture in captures {
        let folder = capture.folder()?;
        for &scale in &capture.scales {
            let mut ms: BTreeMap<&str, Vec<Value>> = BTreeMap::new();
            let mut detectors = configs
                .iter()
                .map(|c| Ok(Detector::new(c.config)?))
                .collect::<Result<Vec<_>>>()?;
            for e in &capture.images {
                let image = load(&folder, e, scale)?;
                let mut runs = vec![Vec::with_capacity(rounds); configs.len()];
                for round in 0..=rounds {
                    for (d, runs) in detectors.iter_mut().zip(&mut runs) {
                        let start = Instant::now();
                        std::hint::black_box(d.detect(&image)?);
                        if round > 0 {
                            runs.push(start.elapsed().as_secs_f64() * 1e3);
                        }
                    }
                }
                for (c, mut r) in configs.iter().zip(runs) {
                    r.sort_by(f64::total_cmp);
                    let row =
                        json!({"view": e.view, "cam": e.cam, "min": r[0], "median": r[rounds / 2]});
                    ms.entry(&c.name).or_default().push(row);
                }
            }
            let path = out.join(format!("timing/{}@{scale}.json", capture.id));
            write(&path, &json!({"rounds": rounds, "ms": ms}))?;
        }
    }
    Ok(())
}

/// The board as printed, `RASTER_SQUARE` px per square without a margin.
fn boards(captures: &[Capture], out: &Path) -> Result<()> {
    for capture in captures {
        let Some(mut target) = capture.target.printable()? else {
            continue;
        };
        // Only the picture matters here: one raster pixel is one millimetre.
        let (rows, cols) = match &mut target {
            TargetSpec::Charuco(t) => {
                t.square_size_mm = f64::from(RASTER_SQUARE);
                (t.rows, t.cols)
            }
            TargetSpec::PuzzleBoard(t) => {
                t.square_size_mm = f64::from(RASTER_SQUARE);
                (t.rows, t.cols)
            }
            _ => unreachable!("printable() makes two kinds"),
        };
        let screen = ScreenTargetOptions::new(cols * RASTER_SQUARE, rows * RASTER_SQUARE, 1.0)
            .with_margin_px(0);
        let path = out.join(format!("boards/{}.png", capture.id));
        std::fs::create_dir_all(path.parent().expect("has a parent"))?;
        std::fs::write(&path, render_screen_target(&target, &screen)?.png_bytes)?;
    }
    Ok(())
}

fn presets() -> Vec<Named> {
    let named = |name: &str, config| Named {
        name: name.into(),
        config,
    };
    vec![
        named("fast", DetectorConfig::fast()),
        named("balanced", DetectorConfig::balanced()),
        named("thorough", DetectorConfig::thorough()),
        named("radon", DetectorConfig::radon()),
        named("radon_multiscale", DetectorConfig::radon_multiscale()),
        named("radon_peak", DetectorConfig::radon().without_refiner()),
        // The default of calib-targets, and the same with the refiner.
        named("chess15", chess15()),
        named(
            "chess15_saddle",
            chess15().with_refiner(ImageRefiner::saddle_point()),
        ),
    ]
}

fn chess15() -> DetectorConfig {
    DetectorConfig::chess()
        .with_threshold(15.0)
        .with_chess(|c| c.on_refiner_reject = OnRefinerReject::KeepCenterOfMass)
}

fn read<T: for<'a> Deserialize<'a>>(path: &str) -> Result<T> {
    let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    Ok(serde_json::from_slice(&bytes).map_err(|e| format!("{path}: {e}"))?)
}

/// The named configs of a file, `+VALUE` added to the names for the variant `NAME=VALUE`.
fn configs(path: &str, variant: &str) -> Result<Vec<Named>> {
    let mut all = read::<Vec<Named>>(path)?;
    let mut names = BTreeSet::new();
    for c in &mut all {
        if !names.insert(c.name.clone()) {
            return Err(format!("{path}: two configs are called {}", c.name).into());
        }
        if let Some((_, value)) = variant.split_once('=') {
            c.name = format!("{}+{value}", c.name);
        }
    }
    Ok(all)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut args: Vec<&str> = args.iter().map(String::as_str).collect();
    let mut variant = "";
    if let ["--set", set, "detect", ..] = args[..] {
        let (name, value) = set.split_once('=').ok_or("--set NAME=VALUE")?;
        std::env::set_var(name, value); // before the first thread starts
        variant = set;
        args.drain(..2);
    }
    let captures = |path: &str, ids: Option<&&str>| -> Result<Vec<Capture>> {
        let mut all = read::<Manifest>(path)?.captures;
        if let Some(ids) = ids {
            let ids: Vec<&str> = ids.split(',').collect();
            all.retain(|c| ids.contains(&c.id.as_str()));
            if all.len() != ids.len() {
                return Err("unknown or repeated capture id".into());
            }
        }
        Ok(all)
    };
    match args.as_slice() {
        ["presets"] => println!("{}", serde_json::to_string_pretty(&presets())?),
        ["boards", manifest, out] => boards(&captures(manifest, None)?, Path::new(out))?,
        ["detect", manifest, file, out, rest @ ..] if rest.len() < 2 => {
            detect(&captures(manifest, rest.first())?, &configs(file, variant)?, variant, Path::new(out))?;
        }
        ["time", manifest, file, out, rounds, rest @ ..] if rest.len() < 2 => {
            // calib-targets turns the rayon feature on; one thread turns it off.
            rayon::ThreadPoolBuilder::new().num_threads(1).build_global()?;
            let rounds: usize = rounds.parse()?;
            time(&captures(manifest, rest.first())?, &configs(file, variant)?, Path::new(out), rounds.max(1))?;
        }
        _ => return Err("usage: presets | boards MANIFEST OUT | [--set NAME=VALUE] detect MANIFEST CONFIGS OUT [CAPTURE,..] | time MANIFEST CONFIGS OUT ROUNDS [CAPTURE,..]".into()),
    }
    Ok(())
}
