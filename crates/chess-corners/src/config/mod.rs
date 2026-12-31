mod chess;
mod detection;
mod multiscale;
mod radon;
mod refiner;
mod uncertainty;

#[cfg(test)]
mod tests;

pub use chess::{ChessConfig, OnRefinerReject};
pub use detection::{DetectionStrategy, DetectorConfig};
pub use multiscale::MultiscaleConfig;
pub use refiner::ImageRefiner;
#[allow(deprecated)]
pub use {
    chess::ChessRing,
    detection::DetectionParams,
    radon::RadonConfig,
    uncertainty::{NoiseLevel, Uncertainty},
};
