//! The speed/accuracy levels under the names every report uses for them, for
//! `examples/levels_report.rs`, `benches/levels.rs` and
//! `tests/level_contract.rs` (each includes this file with `#[path]`).

use chess_corners::DetectorConfig;

/// The three levels, from the fastest to the one that finds the smallest
/// cells.
pub fn levels() -> [(&'static str, DetectorConfig); 3] {
    [
        ("fast", DetectorConfig::fast()),
        ("balanced", DetectorConfig::balanced()),
        ("thorough", DetectorConfig::thorough()),
    ]
}
