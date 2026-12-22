//! The speed/accuracy levels: the single definition behind
//! `examples/levels_report.rs`, `benches/levels.rs` and
//! `tests/level_contract.rs` (each includes this file with `#[path]`).

use chess_corners::{
    DetectorConfig, ImageRefiner, MultiscaleConfig, OnRefinerReject, SaddlePointConfig,
    UpscaleConfig,
};

fn saddle_point(radius: i32) -> ImageRefiner {
    let mut config = SaddlePointConfig::default();
    config.radius = radius;
    ImageRefiner::SaddlePoint(config)
}

/// The three levels, from the fastest to the one that finds the smallest
/// cells: ChESS seeded at half, full and double resolution, with the
/// saddle-point refiner. Each comes with the name every report uses for it.
///
/// `thorough` also keeps the corners the refiner rejects: they sit at the
/// center-of-mass position of the upscaled response and have no position
/// covariance. The other two levels drop them: keeping them there would add
/// about a third more false corners on texture, against 0.5% for `thorough`.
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
                .with_refiner(saddle_point(2))
                .with_chess(|c| c.on_refiner_reject = OnRefinerReject::KeepCenterOfMass),
        ),
    ]
}
