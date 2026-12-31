//! **Dev-only tool — excluded from the published package.**
//!
//! Speed and accuracy of the same named detector configurations, as one JSON
//! document: the three levels (`fast`, `balanced`, `thorough`) and the
//! configurations they are compared with.
//!
//! ```sh
//! cargo run --release -p chess-corners --example levels_report -- --out levels.json
//! ```
//!
//! `tools/render_level_timings.py levels.json` writes the times to the
//! published tables.
//!
//! Options: `--accuracy-only`, `--timing-only`, `--out PATH` (default:
//! stdout), `--seconds S` (time budget of the timing part, default 20; at
//! least 3 rounds run whatever the budget).
//!
//! # Schema
//!
//! ```text
//! {
//!   "schema": 1,
//!   "environment": {
//!     "crate_version", "os", "arch",
//!     "cpu": model name, or null where it is unknown,
//!     "features":  [enabled chess-corners features],
//!     "detector_threads": threads one detect call may use (1 without `rayon`)
//!   },
//!   "timing": {                      // absent with --accuracy-only
//!     "statistic": how the times were taken,
//!     "repetitions": rounds,
//!     "rows": [{ "config", "image", "width", "height", "orientation": bool,
//!                "corners": count, "min_ms", "median_ms" }]
//!   },
//!   "accuracy": {                    // absent with --timing-only
//!     "match_radius_px", "margin_px", "board_size_px",
//!     "conditions": [{ "name", "blur_sigma_px", "noise_sigma", "dark", "bright" }],
//!     "poses":      [{ "name", "rotation_deg", "axis_angle_deg", "phase_px" }],
//!     "boards":  [{ "config", "condition", "cell_px",   // pooled over poses
//!                   "true_corners", "recall",
//!                   "recall_by_pose": {pose: recall},
//!                   "false_per_true_corner",
//!                   "rms_per_axis_px", "p95_px",        // null: no match
//!                   "mean_offset_px": [x, y] }],
//!     "texture": [{ "config", "megapixels", "false_corners",
//!                   "false_per_megapixel" }],
//!     "photos":  [{ "config", "image", "corners": count,
//!                   "true_corners", "found", "in_markers", "false_corners",
//!                   "median_px" }]                     // null: no match
//!   }
//! }
//! ```
//!
//! Errors are detection minus truth over the matched corners; recall and
//! false corners count one-to-one matches (`tests/common/accuracy.rs`). The
//! accuracy part does not depend on the machine load; the timing part does,
//! so compare its configurations with each other and prefer `min_ms` on a
//! busy machine.

// It measures the deprecated Radon detector and three-level pyramid too.
#![allow(deprecated)]

use std::process::ExitCode;
use std::time::{Duration, Instant};

use chess_corners::{Detector, DetectorConfig, MultiscaleConfig};
use rayon::prelude::*;
use serde_json::{json, Map, Value};

#[path = "../tests/common/accuracy.rs"]
mod accuracy;
#[path = "../benches/common/mod.rs"]
mod images;
#[path = "../tests/common/levels.rs"]
mod levels;
#[path = "../tests/common/photos.rs"]
mod photos;

use accuracy::{Condition, Score, BLURRED, DEFOCUSED, LOW_CONTRAST, POSES, SHARP};
use photos::{Photo, PHOTOS};

const CELLS: [u32; 12] = [5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 32, 48];
const CONDITIONS: [Condition; 6] = [
    SHARP,
    BLURRED,
    DEFOCUSED,
    LOW_CONTRAST,
    // The noise of LOW_CONTRAST at a contrast of 30 and of 20 gray levels.
    Condition {
        name: "contrast_30",
        dark: 105,
        bright: 135,
        ..LOW_CONTRAST
    },
    Condition {
        name: "contrast_20",
        dark: 110,
        bright: 130,
        ..LOW_CONTRAST
    },
];
/// Board image side, px: the presets' three-level pyramid stops at 128 px.
const BOARD_SIZE: usize = 512;
/// Texture image side, px.
const TEXTURE_SIZE: usize = 1024;
const TEXTURE_SEEDS: [u64; 4] = [1, 2, 3, 4];
const MIN_ROUNDS: usize = 3;

type NamedConfig = (&'static str, DetectorConfig);

/// ChESS and Radon, single-scale and with a pyramid: without an image refiner,
/// and for Radon also with the saddle-point one of its presets.
fn references() -> [NamedConfig; 6] {
    let (radon, radon_multiscale) = (DetectorConfig::radon(), DetectorConfig::radon_multiscale());
    [
        ("chess", DetectorConfig::chess()),
        (
            "chess_multiscale",
            DetectorConfig::chess().with_multiscale(MultiscaleConfig::pyramid_default()),
        ),
        ("radon", radon.without_refiner()),
        ("radon_multiscale", radon_multiscale.without_refiner()),
        ("radon+saddle_point", radon),
        ("radon_multiscale+saddle_point", radon_multiscale),
    ]
}

struct Options {
    accuracy: bool,
    timing: bool,
    out: Option<String>,
    timing_budget: Duration,
}

fn parse_options() -> Result<Options, String> {
    let mut options = Options {
        accuracy: true,
        timing: true,
        out: None,
        timing_budget: Duration::from_secs(20),
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(format!("{arg} needs a value"));
        match arg.as_str() {
            "--accuracy-only" => options.timing = false,
            "--timing-only" => options.accuracy = false,
            "--out" => options.out = Some(value()?),
            "--seconds" => {
                options.timing_budget = value()?
                    .parse()
                    .ok()
                    .and_then(|s| Duration::try_from_secs_f64(s).ok())
                    .ok_or("--seconds needs a non-negative number")?;
            }
            _ => return Err(format!("unknown option {arg}")),
        }
    }
    if !options.accuracy && !options.timing {
        return Err("--accuracy-only and --timing-only exclude each other".into());
    }
    Ok(options)
}

fn main() -> ExitCode {
    let options = match parse_options() {
        Ok(options) => options,
        Err(message) => {
            eprintln!("error: {message}");
            return ExitCode::FAILURE;
        }
    };
    let configs: Vec<NamedConfig> = levels::levels().into_iter().chain(references()).collect();
    let mut report = json!({ "schema": 1, "environment": environment() });
    if options.accuracy {
        report["accuracy"] = accuracy_report(&configs);
    }
    if options.timing {
        report["timing"] = timing_report(&configs, options.timing_budget);
    }
    let text = serde_json::to_string_pretty(&report).expect("report serializes");
    match options.out {
        None => println!("{text}"),
        Some(path) => {
            if let Err(e) = std::fs::write(&path, text + "\n") {
                eprintln!("error: {path}: {e}");
                return ExitCode::FAILURE;
            }
        }
    }
    ExitCode::SUCCESS
}

fn environment() -> Value {
    let features: Vec<&str> = [
        ("image", cfg!(feature = "image")),
        ("rayon", cfg!(feature = "rayon")),
        ("simd", cfg!(feature = "simd")),
        ("par_pyramid", cfg!(feature = "par_pyramid")),
        ("tracing", cfg!(feature = "tracing")),
    ]
    .into_iter()
    .filter_map(|(name, on)| on.then_some(name))
    .collect();
    let threads = if cfg!(feature = "rayon") {
        rayon::current_num_threads()
    } else {
        1
    };
    json!({
        "crate_version": env!("CARGO_PKG_VERSION"),
        "os": std::env::consts::OS,
        "arch": std::env::consts::ARCH,
        "cpu": cpu_name(),
        "features": features,
        "detector_threads": threads,
    })
}

/// CPU model name on macOS and x86 Linux.
fn cpu_name() -> Option<String> {
    let name = if cfg!(target_os = "macos") {
        let output = std::process::Command::new("sysctl")
            .args(["-n", "machdep.cpu.brand_string"])
            .output()
            .ok()?;
        String::from_utf8(output.stdout).ok()?
    } else {
        let info = std::fs::read_to_string("/proc/cpuinfo").ok()?;
        let line = info.lines().find(|line| line.starts_with("model name"))?;
        line.split_once(':')?.1.to_owned()
    };
    let name = name.trim();
    (!name.is_empty()).then(|| name.to_owned())
}

// ---------------------------------------------------------------------------
// Accuracy

fn accuracy_report(configs: &[NamedConfig]) -> Value {
    // Positions do not depend on the orientation fit.
    let detect = |(_, config): &NamedConfig, image: &[u8], size| {
        accuracy::detect(&config.without_orientation(), image, size)
    };

    // One job per image, so each is rendered once and only a few are alive.
    let jobs: Vec<(usize, usize, usize)> = (0..CONDITIONS.len())
        .flat_map(|condition| (0..CELLS.len()).map(move |cell| (condition, cell)))
        .flat_map(|(condition, cell)| (0..POSES.len()).map(move |pose| (condition, cell, pose)))
        .collect();
    let scores: Vec<Vec<Score>> = jobs
        .par_iter()
        .map(|&(condition, cell, pose)| {
            let board = accuracy::render_board(
                BOARD_SIZE,
                CELLS[cell],
                &CONDITIONS[condition],
                &POSES[pose],
            );
            configs
                .iter()
                .map(|c| Score::of(&board, &detect(c, &board.image, BOARD_SIZE)))
                .collect()
        })
        .collect();

    let mut boards = Vec::new();
    for (c, (name, _)) in configs.iter().enumerate() {
        for (group, per_pose) in jobs.chunks(POSES.len()).zip(scores.chunks(POSES.len())) {
            let (condition, cell, _) = group[0];
            let mut pooled = Score::default();
            let mut by_pose = Map::new();
            for (pose, scores) in POSES.iter().zip(per_pose) {
                pooled.merge(&scores[c]);
                by_pose.insert(pose.name.into(), json!(round4(scores[c].recall())));
            }
            boards.push(json!({
                "config": name,
                "condition": CONDITIONS[condition].name,
                "cell_px": CELLS[cell],
                "true_corners": pooled.truth,
                "recall": round4(pooled.recall()),
                "recall_by_pose": by_pose,
                "false_per_true_corner": round4(pooled.false_rate()),
                "rms_per_axis_px": pooled.rms_per_axis().map(round4),
                "p95_px": pooled.p95().map(round4),
                "mean_offset_px": pooled.mean_offset().map(|m| m.map(round4)),
            }));
        }
    }

    let false_counts: Vec<Vec<usize>> = TEXTURE_SEEDS
        .par_iter()
        .map(|&seed| {
            let image = accuracy::render_texture(TEXTURE_SIZE, seed);
            configs
                .iter()
                .map(|c| detect(c, &image, TEXTURE_SIZE).len())
                .collect()
        })
        .collect();
    let megapixels = (TEXTURE_SEEDS.len() * TEXTURE_SIZE.pow(2)) as f64 / 1e6;
    let texture: Vec<Value> = configs
        .iter()
        .enumerate()
        .map(|(c, (name, _))| {
            let count: usize = false_counts.iter().map(|per_config| per_config[c]).sum();
            json!({
                "config": name,
                "megapixels": round4(megapixels),
                "false_corners": count,
                "false_per_megapixel": round4(count as f64 / megapixels),
            })
        })
        .collect();

    json!({
        "match_radius_px": accuracy::MATCH_RADIUS,
        "margin_px": accuracy::MARGIN,
        "board_size_px": BOARD_SIZE,
        "conditions": CONDITIONS.map(|c| json!({
            "name": c.name,
            "blur_sigma_px": round4(f64::from(c.blur)),
            "noise_sigma": c.noise,
            "dark": c.dark,
            "bright": c.bright,
        })),
        "poses": POSES.map(|p| json!({
            "name": p.name,
            "rotation_deg": p.rotation,
            "axis_angle_deg": p.axis_angle,
            "phase_px": [round4(f64::from(p.phase.0)), round4(f64::from(p.phase.1))],
        })),
        "boards": boards,
        "texture": texture,
        "photos": photo_report(configs),
    })
}

fn photo_report(configs: &[NamedConfig]) -> Vec<Value> {
    let mut rows = Vec::new();
    for photo in PHOTOS.map(Photo::load) {
        let image = photo.image.to_luma8();
        for (name, config) in configs {
            let corners = Detector::new(config.without_orientation())
                .expect("valid config")
                .detect_u8(image.as_raw(), image.width(), image.height())
                .expect("image matches its size");
            let score = photo.score(&corners);
            rows.push(json!({
                "config": name,
                "image": photo.name,
                "corners": corners.len(),
                "true_corners": score.board.truth,
                "found": score.board.errors.len(),
                "in_markers": score.in_markers,
                "false_corners": score.board.false_corners,
                "median_px": score.board.median().map(round4),
            }));
        }
    }
    rows
}

// ---------------------------------------------------------------------------
// Timing

struct TimedCase {
    config: &'static str,
    image: usize,
    orientation: bool,
    detector: Detector,
    corners: usize,
    times: Vec<Duration>,
}

fn timing_report(configs: &[NamedConfig], budget: Duration) -> Value {
    let images: Vec<(String, Vec<u8>, u32, u32)> = PHOTOS
        .into_iter()
        .map(|name| {
            let name = format!("{name}.png");
            let (data, width, height) = images::load_test_image(&name)
                .unwrap_or_else(|| panic!("testimages/{name} is missing or is not an image"));
            (name, data, width, height)
        })
        .collect();
    let mut cases = Vec::new();
    for image in 0..images.len() {
        for orientation in [true, false] {
            for &(name, full) in configs {
                let config = if orientation {
                    full
                } else {
                    full.without_orientation()
                };
                cases.push(TimedCase {
                    config: name,
                    image,
                    orientation,
                    detector: Detector::new(config).expect("valid config"),
                    corners: 0,
                    times: Vec::new(),
                });
            }
        }
    }

    let run = |case: &mut TimedCase| {
        let (_, data, width, height) = &images[case.image];
        let start = Instant::now();
        let corners = case.detector.detect_u8(data, *width, *height);
        let elapsed = start.elapsed();
        case.corners = corners.expect("image matches its size").len();
        elapsed
    };
    // Untimed: allocates every detector's buffers.
    for case in &mut cases {
        run(case);
    }
    let start = Instant::now();
    let mut rounds = 0;
    while rounds < MIN_ROUNDS || start.elapsed() < budget {
        for case in &mut cases {
            let elapsed = run(case);
            case.times.push(elapsed);
        }
        rounds += 1;
    }

    let rows: Vec<Value> = cases
        .iter_mut()
        .map(|case| {
            case.times.sort();
            let ms = |d: Duration| round4(d.as_secs_f64() * 1e3);
            let (name, _, width, height) = &images[case.image];
            json!({
                "config": case.config,
                "image": name,
                "width": width,
                "height": height,
                "orientation": case.orientation,
                "corners": case.corners,
                "min_ms": ms(case.times[0]),
                "median_ms": ms(case.times[case.times.len() / 2]),
            })
        })
        .collect();
    json!({
        "statistic": "wall time of one detect_u8 call on a reused detector; every \
                      configuration runs once per round, one at a time, after an untimed \
                      warm-up; minimum and median over the rounds",
        "repetitions": rounds,
        "rows": rows,
    })
}

fn round4(v: f64) -> f64 {
    (v * 1e4).round() / 1e4
}
