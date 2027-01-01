mod chess;
mod detection;
mod multiscale;
mod refiner;
mod removed;

#[cfg(test)]
mod tests;

pub use chess::{ChessConfig, OnRefinerReject};
pub use detection::{DetectionStrategy, DetectorConfig};
pub use multiscale::MultiscaleConfig;
pub use refiner::ImageRefiner;
pub use removed::removed_setting_note;
#[allow(deprecated)]
pub use {chess::ChessRing, detection::DetectionParams};
