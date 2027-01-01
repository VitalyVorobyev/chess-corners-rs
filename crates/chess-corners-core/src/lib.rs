#![cfg_attr(feature = "simd", feature(portable_simd))]
#![warn(missing_docs)]
#![doc = include_str!("../README.md")]

mod detect;
mod frame;
mod imageview;
mod orientation;
mod par;
mod refine;

pub use crate::detect::chess::detect::find_corners;
pub use crate::detect::chess::response::{chess_response_u8, Roi};
pub use crate::detect::{AxisEstimate, Corner, CornerDescriptor};
pub use crate::imageview::ImageView;
pub use crate::orientation::{describe_corners, OrientationMethod};
pub use crate::refine::SaddlePointRefiner;

/// The parts that the `chess-corners` crate builds its pipeline from, and that
/// tests and benches measure. There is no compatibility promise: anything here
/// can change in a patch release. `chess-corners` therefore depends on one
/// exact version of this crate.
#[doc(hidden)]
pub mod internal {
    pub use crate::detect::at_fallback_position;
    pub use crate::detect::chess::detect::{localize_peaks, search_peaks, NMS_RADIUS};
    pub use crate::detect::chess::response::{
        chess_response_u8_into, chess_response_u8_patch_into,
    };
    pub use crate::detect::chess::ring::RING_RADIUS;
    pub use crate::detect::{merge_corners, MERGE_RADIUS};
    pub use crate::frame::FrameMap;
    pub use crate::orientation::{fit_axes_at_point, TwoAxisFit};
    pub use crate::refine::{
        CenterOfMassRefiner, CornerRefiner, RefineContext, RefineResult, RefineStatus, Refiner,
    };
}

/// Dense response map in row-major layout, from [`chess_response_u8`].
#[derive(Clone, Debug, Default)]
pub struct ResponseMap {
    pub(crate) w: usize,
    pub(crate) h: usize,
    pub(crate) data: Vec<f32>,
    /// Half-open rectangle `[x0, y0, x1, y1]` of the map whose rings lie
    /// inside the image, when the map is an ROI of the image's response; the
    /// rest of the map is zero. `None` for a whole-image map, whose rings
    /// leave the image within a ring radius of the map's border.
    pub(crate) valid: Option<[usize; 4]>,
}

impl ResponseMap {
    /// A whole-image map of `w * h` values.
    #[cfg(test)]
    pub(crate) fn new(w: usize, h: usize, data: Vec<f32>) -> Self {
        assert_eq!(data.len(), w * h);
        Self {
            w,
            h,
            data,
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

    /// Response value at an integer coordinate.
    #[inline]
    pub fn at(&self, x: usize, y: usize) -> f32 {
        self.data[y * self.w + x]
    }
}
