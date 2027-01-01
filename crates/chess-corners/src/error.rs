//! Top-level error type for the `chess-corners` facade.
use std::fmt;

/// Errors returned by configuration checks and by detection entry points.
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
    /// The enlarged copy that [`DetectorConfig::scale`](crate::DetectorConfig::scale)
    /// asks for has more pixels than the platform can address. Only 32-bit
    /// targets, such as WebAssembly, reach this limit.
    ImageTooLarge {
        /// Width of the input image.
        width: usize,
        /// Height of the input image.
        height: usize,
        /// How many times the copy is enlarged.
        upscale: u32,
    },
    /// [`DetectorConfig::threshold`](crate::DetectorConfig::threshold) is
    /// negative or not finite.
    InvalidThreshold(f32),
    /// The saddle-point patch radius
    /// ([`SaddlePoint::radius`](crate::SaddlePoint::radius)) is outside
    /// `1..=255`.
    InvalidSaddlePointRadius(i32),
}

impl fmt::Display for ChessError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DimensionMismatch { expected, actual } => write!(
                f,
                "image buffer length mismatch: expected {expected} bytes (width*height), got {actual}"
            ),
            Self::ImageTooLarge {
                width,
                height,
                upscale,
            } => write!(
                f,
                "image too large: {width}x{height} pixels cannot be enlarged {upscale} times"
            ),
            Self::InvalidThreshold(t) => {
                write!(f, "threshold must be finite and >= 0, got {t}")
            }
            Self::InvalidSaddlePointRadius(r) => {
                write!(f, "saddle_point radius must be in 1..=255, got {r}")
            }
        }
    }
}

impl std::error::Error for ChessError {}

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
