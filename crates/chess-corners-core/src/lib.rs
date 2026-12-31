#![cfg_attr(feature = "simd", feature(portable_simd))]
#![warn(missing_docs)]
//! Core primitives for the ChESS response, subpixel refinement, and corner
//! descriptors.
//!
//! The crate exposes a deliberate low-level contract through its
//! crate root: response computation ([`chess_response_u8`],
//! [`chess_response_u8_patch`]), corner
//! detection ([`find_corners_u8`], [`detect_corners_from_response`])
//! and its individual stages — threshold + NMS via
//! [`detect_peaks_from_response_with_refine_radius`] and subpixel
//! localization via [`refine_corners_on_image`] — the [`ChessParams`]
//! configuration consumed by those stages, the subpixel refiners (the
//! [`CornerRefiner`] trait, ChESS's center-of-mass localizer, and the
//! image refiners selected by [`RefinerKind`]), the two-axis
//! orientation fit ([`fit_axes_at_point`], [`describe_corners`]), and
//! the [`ImageView`] borrowed-buffer type. The detector pipeline
//! composes three orthogonal stages — detection, refinement, and
//! orientation fit — all reachable from the crate root. A second
//! detector, Radon, is deprecated.
//!
//! Most users should work through the `chess-corners` facade crate rather than
//! depending on `chess-corners-core` directly. Depend on this crate only when
//! you need raw response maps or control over each stage.
//!
//! # Features
//!
//! - `std` *(default)* – compatibility feature reserved for future use.
//!   The current detector implementation requires the Rust standard library.
//! - `rayon` – parallelizes the dense response computation and Radon accumulation
//!   over image rows, and the subpixel refinement (with its position
//!   covariance) of large corner sets, using the `rayon` crate. Does not
//!   change numerical results.
//! - `simd` – explicit `portable_simd` kernels for the ChESS and Radon
//!   responses. Requires a nightly compiler. The ChESS kernel needs it
//!   least: without the feature, the compiler already vectorizes it.
//! - `tracing` – emits structured spans around response and detector functions
//!   using the [`tracing`](https://docs.rs/tracing) ecosystem, useful for
//!   profiling and diagnostics.
//!
//! Feature combinations:
//!
//! - no features / `std` only – single‑threaded; the compiler vectorizes the
//!   ChESS response loops for the target.
//! - `rayon` – the same kernels, with rows and corners processed in parallel.
//! - `simd` – single‑threaded, with the explicit SIMD response kernels.
//! - `rayon + simd` – the explicit SIMD kernels on rows processed in parallel.
//!
//! The detector is independent of `rayon`/`simd`, and `tracing`
//! only adds observability; none of these features change the numerical
//! results, only performance and instrumentation.
//!
//! # Minimum supported Rust version
//!
//! The default (stable) build requires Rust **1.91** or newer, as
//! declared by `rust-version` in `Cargo.toml`. The optional `simd`
//! feature uses `portable_simd` and therefore requires a **nightly**
//! toolchain; every other feature builds on stable.
//!
//! The ChESS idea is proposed in Bennett, Lasenby, *ChESS: A Fast and
//! Accurate Chessboard Corner Detector*, CVIU 2014.

mod detect;
mod frame;
mod imageview;
mod noise;
mod orientation;
mod par;
mod params;
mod refine;
mod uncertainty;
#[cfg(test)]
mod uncertainty_eval;

use crate::detect::chess::ring::RingOffsets;

/// Low-level ChESS detection parameters consumed by the response and
/// detection stages. The `chess-corners` facade lowers its
/// `DetectorConfig` onto this type; depend on it directly when driving
/// the response and detection stages without going through the facade.
pub use crate::params::ChessParams;

pub use crate::detect::chess::response::{chess_response_u8, chess_response_u8_patch, Roi};
pub use crate::detect::dense::{ChessBuffers, ChessDetector, DenseDetector};
// Re-exporting a deprecated item counts as using it.
#[allow(deprecated)]
pub use crate::detect::dense::RadonDetector;
#[allow(deprecated)]
pub use crate::detect::radon::primitives::PeakFitMode;
#[allow(deprecated)]
pub use crate::detect::radon::{
    detect_peaks_from_radon, radon_response_u8, RadonBuffers, RadonDetectorParams,
    RadonResponseView,
};
pub use crate::detect::{
    detect_corners_from_response, detect_corners_from_response_with_refiner,
    detect_peaks_from_response_with_refine_radius, find_corners_u8, merge_corners_simple,
    refine_corners_on_image, refine_corners_on_image_with_fallback, AxisEstimate, Corner,
    CornerDescriptor, PeakRejects,
};
pub use crate::frame::FrameMap;
#[allow(deprecated)]
pub use crate::noise::estimate_noise_sigma_u8;
pub use crate::orientation::{
    describe_corners, fit_axes_at_point, AxisFitResult, OrientationMethod,
};
#[allow(deprecated)]
pub use crate::refine::{CenterOfMassConfig, PositionCovariance};
pub use crate::refine::{
    CenterOfMassRefiner, CornerRefiner, RefineContext, RefineResult, RefineStatus, Refiner,
    RefinerKind, SaddlePointConfig, SaddlePointRefiner,
};
pub use imageview::ImageView;

/// Dense response map in row-major layout.
#[derive(Clone, Debug, Default)]
pub struct ResponseMap {
    pub(crate) w: usize,
    pub(crate) h: usize,
    pub(crate) data: Vec<f32>,
    /// The ChESS ring the map was computed with, when it is a ChESS
    /// response; the center-of-mass refiner propagates image noise through
    /// it.
    pub(crate) chess_ring: Option<RingOffsets>,
    /// Half-open rectangle `[x0, y0, x1, y1]` of the map whose rings lie
    /// inside the image, when the map is an ROI of the image's response; the
    /// rest of the map is zero. `None` for a whole-image map, whose rings
    /// leave the image within a ring radius of the map's border.
    pub(crate) valid: Option<[usize; 4]>,
}

impl ResponseMap {
    /// Create a new response map. `data` must have exactly `w * h` elements.
    ///
    /// # Panics
    ///
    /// Panics if `data.len() != w * h`.
    pub fn new(w: usize, h: usize, data: Vec<f32>) -> Self {
        assert_eq!(data.len(), w * h, "ResponseMap data length mismatch");
        Self {
            w,
            h,
            data,
            chess_ring: None,
            valid: None,
        }
    }

    /// Width of the response map.
    #[inline]
    pub fn width(&self) -> usize {
        self.w
    }

    /// Height of the response map.
    #[inline]
    pub fn height(&self) -> usize {
        self.h
    }

    /// Raw response data in row-major order.
    #[inline]
    pub fn data(&self) -> &[f32] {
        &self.data
    }

    /// Mutable access to the raw response data.
    #[inline]
    pub fn data_mut(&mut self) -> &mut [f32] {
        &mut self.data
    }

    #[inline]
    /// Response value at an integer coordinate.
    pub fn at(&self, x: usize, y: usize) -> f32 {
        self.data[y * self.w + x]
    }
}
