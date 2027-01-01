//! Subpixel refiners.
//!
//! Every refiner implements the sealed [`CornerRefiner`] trait; the
//! [`Refiner`] enum dispatches over them.
//!
//! - [`center_of_mass`] — weighted centroid on the ChESS response map:
//!   the ChESS detector's own subpixel localizer
//!   ([`ChessParams::center_of_mass`](crate::ChessParams::center_of_mass)).
//! - [`saddle_point`] — quadratic surface fit on the image patch: an
//!   *image refiner*, selected through [`RefinerKind`]. It reads only the
//!   image, so it refines the peaks of either detector
//!   ([`refine_corners_on_image`](crate::refine_corners_on_image),
//!   [`DenseDetector::refine_peaks_on_image`](crate::DenseDetector::refine_peaks_on_image)).
#![allow(deprecated)]

use crate::frame::FrameMap;
use crate::imageview::ImageView;
use crate::ResponseMap;
use serde::{Deserialize, Serialize};

pub mod center_of_mass;
pub mod saddle_point;

pub use center_of_mass::{CenterOfMassConfig, CenterOfMassRefiner};
pub use saddle_point::{SaddlePointConfig, SaddlePointRefiner};

/// Sealing supertrait for [`CornerRefiner`]. Implemented only for the
/// in-crate refiners, so downstream crates cannot add their own
/// [`CornerRefiner`] implementations.
mod private {
    /// `Sync` so a refiner can be shared with worker threads to
    /// [`fork`](Sealed::fork) per-thread copies.
    pub trait Sealed: Sync {
        /// A refiner with the same configuration and fresh scratch: it
        /// returns the same result as `self` for every seed.
        fn fork(&self) -> super::Refiner;

        /// Typical time of one [`refine`](super::CornerRefiner::refine)
        /// call in nanoseconds (single-threaded, Apple M4 Pro, from the
        /// `refiners` bench), which sizes the parallel jobs.
        fn cost_ns(&self) -> u32;
    }
}

/// Work per parallel job in [`refine_each`], in nanoseconds: well above
/// the cost of forking a refiner and waking a worker thread. Below twice
/// this, refinement stays on the calling thread.
const REFINE_JOB_NS: u32 = 20_000;

/// Refine every corner of `corners` with `refiner`, results in corner order.
///
/// Under `rayon`, a set worth more than two jobs of
/// [`REFINE_JOB_NS`] is split across worker threads, each with a
/// [`fork`](private::Sealed::fork) of `refiner`; a refiner's result does not
/// depend on its scratch history, so the output is the same bit for bit.
pub(crate) fn refine_each(
    refiner: &mut dyn CornerRefiner,
    ctx: RefineContext<'_>,
    corners: &[crate::detect::Corner],
) -> Vec<RefineResult> {
    let min_len = (REFINE_JOB_NS / refiner.cost_ns().max(1)) as usize;
    crate::par::map_with_scratch(
        corners,
        min_len,
        refiner,
        |r| -> Box<dyn CornerRefiner> { Box::new(r.fork()) },
        |r, c| r.refine([c.x, c.y], ctx),
    )
}

/// Status of a refinement attempt.
///
/// A refiner returns one of these variants to indicate whether it
/// produced a usable subpixel location and, if not, why it did not.
///
/// - [`Accepted`](RefineStatus::Accepted) — refinement converged; use
///   `RefineResult::x` and `y`.
/// - [`Rejected`](RefineStatus::Rejected) — the refiner ran but the
///   result did not pass an acceptance criterion (e.g. the saddle-point
///   fit moved farther than [`SaddlePointConfig::max_offset`]). Fall back
///   to the original seed or skip this candidate.
/// - [`OutOfBounds`](RefineStatus::OutOfBounds) — the seed is too close
///   to the image border for the refiner's patch window. The seed
///   coordinates in `RefineResult` are unchanged from the input.
/// - [`IllConditioned`](RefineStatus::IllConditioned) — the patch does
///   not contain enough structure for the refiner to produce a reliable
///   estimate (e.g. no positive response in the center-of-mass window,
///   or a degenerate Hessian for saddle-point). The seed coordinates are
///   unchanged.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum RefineStatus {
    /// Refinement converged; the result's `x`/`y` are usable.
    Accepted,
    /// The refiner ran but the result failed its acceptance criterion.
    Rejected,
    /// The seed is too close to the image border for the refiner's patch window.
    OutOfBounds,
    /// The patch lacks enough structure for a reliable estimate.
    IllConditioned,
}

/// Result of refining a single corner candidate.
///
/// Coordinates are in the **input image pixel frame**, with the origin
/// at the top-left corner of the top-left pixel (i.e. pixel (0, 0) has
/// its center at `(0.0, 0.0)`). Both `x` and `y` are subpixel values
/// in pixels — no normalization or scaling is applied by the refiner
/// itself.
///
/// Check [`status`](RefineResult::status) before using `x` and `y`:
/// only [`RefineStatus::Accepted`] guarantees that the refiner moved
/// the position. For all other statuses the coordinates are copied
/// unchanged from the input seed.
///
/// The [`score`](RefineResult::score) field measures how well the local
/// image structure supports the refined position. Its meaning depends on
/// the active refiner:
///
/// - **CenterOfMass**: `score` is the sum of positive response weights
///   in the patch (`Σ w` where `w = response.clamp(0, ∞)`). Higher is
///   stronger; units match the ChESS response scale. A window with no
///   positive response yields [`RefineStatus::IllConditioned`] and a
///   score of `0.0`.
/// - **SaddlePoint**: `score` is `sqrt(|det(H)|)` where `H` is the
///   fitted quadratic Hessian. Larger magnitude indicates a sharper
///   saddle (steeper curvature); no absolute scale is defined.
#[derive(Copy, Clone, Debug)]
#[non_exhaustive]
pub struct RefineResult {
    /// Refined subpixel x coordinate in input-image pixels. Valid only
    /// when [`status`](RefineResult::status) is
    /// [`RefineStatus::Accepted`]; otherwise equals the input seed x.
    pub x: f32,
    /// Refined subpixel y coordinate in input-image pixels. Valid only
    /// when [`status`](RefineResult::status) is
    /// [`RefineStatus::Accepted`]; otherwise equals the input seed y.
    pub y: f32,
    /// Refiner-specific quality score. Higher values indicate stronger
    /// evidence for the refined position. See the [`RefineResult`] docs
    /// for per-refiner definitions. Always `0.0` on `OutOfBounds` and
    /// may be `0.0` on other non-`Accepted` statuses.
    pub score: f32,
    /// Whether the refiner accepted, rejected, or could not process this
    /// candidate. See [`RefineStatus`].
    pub status: RefineStatus,
    /// The refiner reached its own fixed point: the saddle-point refiner's
    /// re-centring converged; always `true` for the single-shot refiners'
    /// accepted results. A Radon peak keeps its peak-fit position unless the
    /// refinement converged.
    pub(crate) converged: bool,
}

impl RefineResult {
    /// Build a [`RefineStatus::Accepted`] result at `xy` with the given `score`.
    #[inline]
    pub fn accepted(xy: [f32; 2], score: f32) -> Self {
        Self {
            x: xy[0],
            y: xy[1],
            score,
            status: RefineStatus::Accepted,
            converged: true,
        }
    }

    /// A result that leaves the seed where it is, with `status`.
    #[inline]
    pub(crate) fn unmoved(seed_xy: [f32; 2], score: f32, status: RefineStatus) -> Self {
        Self {
            status,
            converged: false,
            ..Self::accepted(seed_xy, score)
        }
    }
}

/// Inputs shared by refinement methods.
///
/// Callers pass whichever sources the active refiner requires:
/// - [`CenterOfMassRefiner`] reads `response`; it ignores `image`.
/// - [`SaddlePointRefiner`] reads `image`; it ignores `response`.
///
/// Passing `None` for a required source causes the refiner to return
/// [`RefineStatus::Rejected`] without moving the seed.
#[derive(Copy, Clone, Debug, Default)]
#[non_exhaustive]
pub struct RefineContext<'a> {
    /// Grayscale image view. Required by the SaddlePoint refiner.
    pub image: Option<ImageView<'a>>,
    /// Dense ChESS response map. Required by the CenterOfMass refiner.
    pub response: Option<&'a ResponseMap>,
    /// Where `response` (the fine frame) sits relative to `image` (the
    /// coarse frame): the identity unless the response was computed on an
    /// upscaled copy of the image or on a tile of it. Seeds and results are
    /// always in the image's frame.
    pub response_frame: FrameMap,
}

impl<'a> RefineContext<'a> {
    /// Construct a [`RefineContext`] with the given image and response, both
    /// in one frame.
    #[inline]
    pub fn new(image: Option<ImageView<'a>>, response: Option<&'a ResponseMap>) -> Self {
        Self {
            image,
            response,
            response_frame: FrameMap::IDENTITY,
        }
    }
}

/// Trait implemented by the built-in subpixel refiners.
///
/// # Stability
///
/// This trait is **sealed** via a private supertrait bound and cannot
/// be implemented outside this crate. The built-in implementors are
/// [`CenterOfMassRefiner`], [`SaddlePointRefiner`], and the [`Refiner`]
/// dispatcher. It is not a public extension point.
pub trait CornerRefiner: private::Sealed {
    /// Half-width of the patch the refiner needs around the seed,
    /// in input-image pixels. The caller must ensure the seed is at
    /// least this many pixels away from every image border before
    /// calling [`refine`](CornerRefiner::refine); violating this
    /// contract yields [`RefineStatus::OutOfBounds`].
    fn radius(&self) -> i32;
    /// Attempt to refine the subpixel position of a corner candidate.
    ///
    /// `seed_xy` is the initial `[x, y]` position in input-image pixels
    /// (origin at the top-left corner of the top-left pixel). Returns a
    /// [`RefineResult`] whose `status` indicates whether the position was
    /// updated.
    fn refine(&mut self, seed_xy: [f32; 2], ctx: RefineContext<'_>) -> RefineResult;
}

/// Selects an image refiner: a refiner that reads only the image, so it
/// refines the peaks of either detector.
///
/// Each variant carries the configuration of its refiner;
/// [`Refiner::from_kind`] builds the refiner. The center-of-mass
/// refiner is not an image refiner: it is the ChESS detector's own
/// localizer on its response map
/// ([`ChessParams::center_of_mass`](crate::ChessParams::center_of_mass)).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum RefinerKind {
    /// Quadratic surface fit on the image patch.
    SaddlePoint(SaddlePointConfig),
}

/// Runtime refiner with reusable scratch buffers.
///
/// Built from a [`RefinerKind`] via [`Refiner::from_kind`], or from the
/// ChESS localizer as `Refiner::CenterOfMass(CenterOfMassRefiner::new(cfg))`.
/// Implements [`CornerRefiner`] by dispatching to the selected refiner.
/// Reuse across many candidates on the same frame to amortize
/// allocation; scratch buffers are sized at construction and are not
/// reallocated on each call.
#[derive(Debug)]
#[non_exhaustive]
pub enum Refiner {
    /// Weighted centroid on the ChESS response map (the ChESS localizer).
    CenterOfMass(CenterOfMassRefiner),
    /// Quadratic surface fit on the image patch.
    SaddlePoint(SaddlePointRefiner),
}

impl Refiner {
    /// Construct the image refiner `kind` selects, allocating scratch
    /// buffers at the configured size.
    pub fn from_kind(kind: RefinerKind) -> Self {
        match kind {
            RefinerKind::SaddlePoint(cfg) => Refiner::SaddlePoint(SaddlePointRefiner::new(cfg)),
        }
    }
}

impl CornerRefiner for Refiner {
    #[inline]
    fn radius(&self) -> i32 {
        match self {
            Refiner::CenterOfMass(r) => r.radius(),
            Refiner::SaddlePoint(r) => r.radius(),
        }
    }

    #[inline]
    fn refine(&mut self, seed_xy: [f32; 2], ctx: RefineContext<'_>) -> RefineResult {
        match self {
            Refiner::CenterOfMass(r) => r.refine(seed_xy, ctx),
            Refiner::SaddlePoint(r) => r.refine(seed_xy, ctx),
        }
    }
}

impl private::Sealed for CenterOfMassRefiner {
    fn fork(&self) -> Refiner {
        Refiner::CenterOfMass(Self::fork(self))
    }
    fn cost_ns(&self) -> u32 {
        20
    }
}
impl private::Sealed for SaddlePointRefiner {
    fn fork(&self) -> Refiner {
        Refiner::SaddlePoint(Self::fork(self))
    }
    fn cost_ns(&self) -> u32 {
        210
    }
}
impl private::Sealed for Refiner {
    fn fork(&self) -> Refiner {
        match self {
            Refiner::CenterOfMass(r) => private::Sealed::fork(r),
            Refiner::SaddlePoint(r) => private::Sealed::fork(r),
        }
    }
    fn cost_ns(&self) -> u32 {
        match self {
            Refiner::CenterOfMass(r) => r.cost_ns(),
            Refiner::SaddlePoint(r) => r.cost_ns(),
        }
    }
}

#[cfg(test)]
pub(crate) mod test_fixtures {
    /// Mildly-blurred synthetic chessboard centred at `offset`. Used
    /// across the per-refiner test modules.
    pub(crate) fn synthetic_checkerboard(
        size: usize,
        offset: (f32, f32),
        dark: u8,
        bright: u8,
    ) -> Vec<u8> {
        let mut img = vec![0u8; size * size];
        let ox = offset.0;
        let oy = offset.1;
        for y in 0..size {
            for x in 0..size {
                let xf = x as f32 - ox;
                let yf = y as f32 - oy;
                let dark_quad = (xf >= 0.0 && yf >= 0.0) || (xf < 0.0 && yf < 0.0);
                img[y * size + x] = if dark_quad { dark } else { bright };
            }
        }
        let mut blurred = img.clone();
        for y in 1..(size - 1) {
            for x in 1..(size - 1) {
                let mut acc = 0u32;
                for ky in -1..=1 {
                    for kx in -1..=1 {
                        acc +=
                            img[(y as i32 + ky) as usize * size + (x as i32 + kx) as usize] as u32;
                    }
                }
                blurred[y * size + x] = (acc / 9) as u8;
            }
        }
        blurred
    }
}
