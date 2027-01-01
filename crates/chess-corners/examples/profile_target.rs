//! Hot-loop binary for sampling profilers (`samply`, `cargo-flamegraph`).
//!
//! The example deliberately keeps argument parsing minimal so the
//! profile target itself contributes negligible overhead. Compile with
//! release-profile debug-info to get readable stack frames:
//!
//! ```sh
//! CARGO_PROFILE_RELEASE_DEBUG=line-tables-only \
//!   cargo build --release --example profile_target -p chess-corners
//! ```
//!
//! Usage:
//!
//! ```sh
//! profile_target [--refiner <none|saddle>] \
//!                --image <path> \
//!                [--iters N]
//! ```

// It profiles the deprecated three-level pyramid.
#![allow(deprecated)]

use chess_corners::{Detector, DetectorConfig, ImageRefiner, MultiscaleConfig};
use image::ImageReader;
use std::env;
use std::error::Error;
use std::path::PathBuf;
use std::time::Instant;

/// Image refiner: `None` keeps the center of mass of the response.
#[derive(Clone, Copy, PartialEq, Eq)]
enum RefinerSel {
    None,
    Saddle,
}

fn parse_refiner(s: &str) -> Result<RefinerSel, String> {
    match s {
        "none" => Ok(RefinerSel::None),
        "saddle" | "saddle_point" => Ok(RefinerSel::Saddle),
        other => Err(format!("unknown refiner '{other}' (expected none|saddle)")),
    }
}

struct Args {
    refiner: RefinerSel,
    image: PathBuf,
    iters: u32,
}

fn parse_args() -> Result<Args, Box<dyn Error>> {
    let mut refiner = RefinerSel::None;
    let mut image = None;
    let mut iters: u32 = 200;

    let mut argv = env::args().skip(1);
    while let Some(arg) = argv.next() {
        match arg.as_str() {
            "--refiner" => {
                let v = argv.next().ok_or("--refiner requires a value")?;
                refiner = parse_refiner(&v)?;
            }
            "--image" => {
                let v = argv.next().ok_or("--image requires a path")?;
                image = Some(PathBuf::from(v));
            }
            "--iters" => {
                let v = argv.next().ok_or("--iters requires a value")?;
                iters = v.parse()?;
            }
            "--help" | "-h" => {
                println!("profile_target [--refiner <none|saddle>] --image <path> [--iters N]");
                std::process::exit(0);
            }
            other => return Err(format!("unknown flag '{other}'").into()),
        }
    }

    let image = image.ok_or("--image is required")?;
    Ok(Args {
        refiner,
        image,
        iters,
    })
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = parse_args()?;
    let img = ImageReader::open(&args.image)?.decode()?.to_luma8();
    let (w, h) = (img.width(), img.height());
    let data = img.into_raw();

    let cfg = DetectorConfig::chess().with_multiscale(MultiscaleConfig::pyramid_default());
    let cfg = match args.refiner {
        RefinerSel::None => cfg.without_refiner(),
        RefinerSel::Saddle => cfg.with_refiner(ImageRefiner::saddle_point()),
    };
    let mut detector = Detector::new(cfg).unwrap();

    // Warm up: pages, caches, and any one-time allocations.
    let warm = detector.detect_u8(&data, w, h).unwrap();
    println!(
        "warm: {} corners in {}x{} (refiner={:?})",
        warm.len(),
        w,
        h,
        as_str_refiner(args.refiner),
    );

    let start = Instant::now();
    let mut total = 0usize;
    for _ in 0..args.iters {
        let corners = detector.detect_u8(&data, w, h).unwrap();
        total = total.wrapping_add(corners.len());
    }
    let elapsed = start.elapsed();
    let per_iter_ms = elapsed.as_secs_f64() * 1000.0 / args.iters as f64;
    println!(
        "{} iters, {:.3} ms/iter, total corners (sink) = {}",
        args.iters, per_iter_ms, total
    );
    Ok(())
}

fn as_str_refiner(r: RefinerSel) -> &'static str {
    match r {
        RefinerSel::None => "none",
        RefinerSel::Saddle => "saddle",
    }
}
