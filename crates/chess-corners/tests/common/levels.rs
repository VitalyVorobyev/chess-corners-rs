//! The speed/accuracy levels: the single definition behind
//! `examples/levels_report.rs`, `benches/levels.rs` and
//! `tests/level_contract.rs` (each includes this file with `#[path]`).

use chess_corners::{
    DetectorConfig, ImageRefiner, MultiscaleConfig, SaddlePointConfig, UpscaleConfig,
};

fn saddle_point(radius: i32) -> ImageRefiner {
    let mut config = SaddlePointConfig::default();
    config.radius = radius;
    ImageRefiner::SaddlePoint(config)
}

/// The three levels, from the fastest to the one that finds the smallest
/// cells: ChESS seeded at half, full and double resolution, with the
/// saddle-point refiner. Each comes with the name every report uses for it.
pub fn levels() -> [(&'static str, DetectorConfig); 3] {
    let chess = DetectorConfig::chess();
    [
        (
            "fast",
            chess
                .with_multiscale(MultiscaleConfig::pyramid(2, 128, 3))
                .with_refiner(saddle_point(3)),
        ),
        ("balanced", chess.with_refiner(saddle_point(3))),
        (
            "thorough",
            chess
                .with_upscale(UpscaleConfig::Fixed(2))
                .with_refiner(saddle_point(2)),
        ),
    ]
}
