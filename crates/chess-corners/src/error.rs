//! Top-level error type for the `chess-corners` facade.
use crate::upscale::UpscaleError;
use std::fmt;

/// Errors returned by configuration checks and by detection and heatmap
/// entry points.
///
/// This type aggregates all failure modes reachable from the public
/// API. The [`From`] implementation for [`UpscaleError`] lets callers
/// propagate upscale failures with `?`.
#[derive(Debug)]
#[non_exhaustive]
pub enum ChessError {
    /// The supplied image slice length does not match `width * height`.
    DimensionMismatch {
        /// Expected length (`width * height`).
        expected: usize,
        /// Actual slice length.
        actual: usize,
    },
    /// An upscale configuration or execution error.
    Upscale(UpscaleError),
    /// A known noise level ([`NoiseLevel::Known`](crate::NoiseLevel::Known))
    /// is negative or not finite.
    #[deprecated(
        since = "2.3.0",
        note = "only the deprecated `Uncertainty` setting causes it"
    )]
    InvalidNoiseSigma(f32),
    /// [`DetectorConfig::threshold`](crate::DetectorConfig::threshold) is
    /// negative or not finite.
    InvalidThreshold(f32),
    /// The strategy is Radon and
    /// [`DetectorConfig::threshold`](crate::DetectorConfig::threshold)
    /// exceeds 1. Radon reads it as a fraction of the per-frame maximum
    /// response, so nothing could pass; a value like `30` is an absolute
    /// ChESS response floor.
    #[deprecated(since = "2.4.0", note = "only the deprecated Radon detector causes it")]
    RadonThresholdAboveOne(f32),
    /// [`MultiscaleConfig::Pyramid`](crate::MultiscaleConfig::Pyramid) has
    /// `levels = 0`.
    #[deprecated(
        since = "2.4.0",
        note = "only the deprecated `levels` setting causes it"
    )]
    ZeroPyramidLevels,
    /// [`DetectorConfig::merge_radius`](crate::DetectorConfig::merge_radius)
    /// is negative or not finite.
    #[deprecated(
        since = "2.4.0",
        note = "only the deprecated `merge_radius` setting causes it"
    )]
    InvalidMergeRadius(f32),
    /// [`DetectionParams`](crate::DetectionParams) ask for more positive
    /// neighbours than the suppression window holds,
    /// `(2·nms_radius + 1)² − 1`, so no candidate could be accepted.
    #[deprecated(
        since = "2.4.0",
        note = "only the deprecated `DetectionParams` cause it"
    )]
    UnreachableClusterSize {
        /// The configured
        /// [`nms_radius`](crate::DetectionParams::nms_radius).
        nms_radius: u32,
        /// The configured
        /// [`min_cluster_size`](crate::DetectionParams::min_cluster_size).
        min_cluster_size: u32,
    },
    /// The ChESS center-of-mass window radius
    /// ([`CenterOfMassConfig::radius`](crate::CenterOfMassConfig::radius))
    /// is negative.
    #[deprecated(
        since = "2.4.0",
        note = "only the deprecated `center_of_mass` setting causes it"
    )]
    InvalidCenterOfMassRadius(i32),
    /// The saddle-point patch radius
    /// ([`SaddlePointConfig::radius`](crate::SaddlePointConfig::radius)) is
    /// outside `1..=255`.
    InvalidSaddlePointRadius(i32),
    /// A saddle-point tuning value is negative or not finite.
    #[deprecated(
        since = "2.4.0",
        note = "only deprecated `SaddlePointConfig` settings cause it"
    )]
    InvalidSaddlePointValue {
        /// The [`SaddlePointConfig`](crate::SaddlePointConfig) field.
        field: &'static str,
        /// Its value.
        value: f32,
    },
}

#[allow(deprecated)]
impl fmt::Display for ChessError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DimensionMismatch { expected, actual } => write!(
                f,
                "image buffer length mismatch: expected {expected} bytes (width*height), got {actual}"
            ),
            Self::Upscale(e) => write!(f, "upscale error: {e}"),
            Self::InvalidNoiseSigma(s) => {
                write!(f, "known noise sigma must be finite and >= 0, got {s}")
            }
            Self::InvalidThreshold(t) => {
                write!(f, "threshold must be finite and >= 0, got {t}")
            }
            Self::RadonThresholdAboveOne(t) => write!(
                f,
                "threshold {t} is out of range for the Radon detector, which reads it as a \
                 fraction in [0, 1] of the frame's maximum response; only the ChESS detector \
                 reads threshold as an absolute response floor"
            ),
            Self::ZeroPyramidLevels => write!(f, "multiscale pyramid levels must be >= 1, got 0"),
            Self::InvalidMergeRadius(r) => {
                write!(f, "merge_radius must be finite and >= 0, got {r}")
            }
            Self::UnreachableClusterSize {
                nms_radius,
                min_cluster_size,
            } => write!(
                f,
                "min_cluster_size {min_cluster_size} can never be reached: nms_radius \
                 {nms_radius} leaves (2*nms_radius + 1)^2 - 1 neighbours to count"
            ),
            Self::InvalidCenterOfMassRadius(r) => {
                write!(f, "center_of_mass radius must be >= 0, got {r}")
            }
            Self::InvalidSaddlePointRadius(r) => {
                write!(f, "saddle_point radius must be in 1..=255, got {r}")
            }
            Self::InvalidSaddlePointValue { field, value } => {
                write!(f, "saddle_point {field} must be finite and >= 0, got {value}")
            }
        }
    }
}

impl std::error::Error for ChessError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Upscale(e) => Some(e),
            _ => None,
        }
    }
}

impl From<UpscaleError> for ChessError {
    fn from(e: UpscaleError) -> Self {
        Self::Upscale(e)
    }
}

/// `(width, height)` as `usize`, or [`ChessError::DimensionMismatch`] when
/// `img` does not hold `width * height` bytes. A product that overflows
/// `usize` (32-bit targets) saturates, and no slice is that long.
pub(crate) fn image_dims(
    img: &[u8],
    width: u32,
    height: u32,
) -> Result<(usize, usize), ChessError> {
    let (w, h) = (width as usize, height as usize);
    let expected = w.saturating_mul(h);
    if img.len() != expected {
        return Err(ChessError::DimensionMismatch {
            expected,
            actual: img.len(),
        });
    }
    Ok((w, h))
}
