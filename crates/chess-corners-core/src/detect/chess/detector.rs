//! The ChESS detector over reusable response maps.

use super::{
    detect::{detect_peaks_from_response_with_refine_radius, refine_corners, search_peaks},
    response::{chess_response_u8_into, chess_response_u8_patch_into, Roi},
};
use crate::detect::Corner;
use crate::frame::FrameMap;
use crate::imageview::ImageView;
use crate::refine::{CornerRefiner, RefineContext};
use crate::{ChessParams, ResponseMap};

/// Reusable scratch for [`ChessDetector`]: the response maps its methods
/// return. A map's allocation is kept and reused while the frames (or
/// patches) fit in it.
#[derive(Debug, Default)]
#[non_exhaustive]
pub struct ChessBuffers {
    /// Dense ChESS response from the most recent
    /// [`ChessDetector::compute_response`] call.
    pub response: ResponseMap,
    /// Response of the most recent
    /// [`ChessDetector::compute_response_patch`] call. Separate from
    /// `response`, so patches do not shrink the full-frame map between two
    /// frames.
    patch: ResponseMap,
}

/// The ChESS detector in three stages that share [`ChessBuffers`]: the dense
/// response ([`Self::compute_response`]), its peaks
/// ([`Self::detect_corners`]), and their subpixel positions
/// ([`Self::localize_peaks`]).
///
/// The free functions [`chess_response_u8`](crate::chess_response_u8),
/// [`detect_peaks_from_response_with_refine_radius`] and
/// [`refine_corners_on_image`](crate::refine_corners_on_image) run the same
/// stages without buffers.
#[derive(Debug, Default, Clone, Copy)]
pub struct ChessDetector;

impl ChessDetector {
    /// Compute the dense response of `view` into `buffers`.
    pub fn compute_response<'a>(
        &self,
        view: ImageView<'_>,
        params: &ChessParams,
        buffers: &'a mut ChessBuffers,
    ) -> &'a ResponseMap {
        let map = &mut buffers.response;
        chess_response_u8_into(view.data, view.width, view.height, params, map);
        map
    }

    /// Compute the dense response over the sub-rectangle
    /// `[x0..x1) × [y0..y1)` of `base`, where the ROI is given as the
    /// tuple `(x0, y0, x1, y1)`. The returned response is sized to
    /// the ROI; any [`Corner`] positions produced from it by
    /// [`Self::detect_corners`] are **patch-local** (origin = ROI's
    /// top-left), and the caller is responsible for shifting them
    /// back into base-image coordinates by adding `(x0, y0)`.
    ///
    /// The rings of pixels near the ROI's border read `base` outside the
    /// ROI, so the values are those of the full-frame response.
    pub fn compute_response_patch<'a>(
        &self,
        base: ImageView<'_>,
        roi: (i32, i32, i32, i32),
        params: &ChessParams,
        buffers: &'a mut ChessBuffers,
    ) -> &'a ResponseMap {
        let (x0, y0, x1, y1) = roi;
        let roi_obj = Roi::new(
            x0.max(0) as usize,
            y0.max(0) as usize,
            x1.max(0) as usize,
            y1.max(0) as usize,
        );
        let map = &mut buffers.patch;
        match roi_obj {
            Some(roi) => {
                chess_response_u8_patch_into(base.data, base.width, base.height, params, roi, map);
            }
            None => *map = ResponseMap::default(),
        }
        map
    }

    /// Extract the peaks of `response`, on integer pixels: threshold,
    /// non-maximum suppression and cluster filter.
    ///
    /// `refine_border` is the patch half-width of the refiner that will
    /// place the peaks: it keeps that margin around each of them, on top of
    /// the suppression radius. Pass `0` when none runs.
    pub fn detect_corners(
        &self,
        response: &ResponseMap,
        params: &ChessParams,
        refine_border: i32,
    ) -> Vec<Corner> {
        detect_peaks_from_response_with_refine_radius(response, params, refine_border)
    }

    /// [`Self::detect_corners`] with the number of local maxima above the
    /// threshold it dropped because fewer than `min_cluster_size` neighbours
    /// have a positive response.
    #[doc(hidden)]
    pub fn detect_corners_counting_isolated(
        &self,
        response: &ResponseMap,
        params: &ChessParams,
        refine_border: i32,
    ) -> (Vec<Corner>, usize) {
        search_peaks(response, params, refine_border)
    }

    /// Margin (in **base-image pixels**) inside the border of an ROI where
    /// [`Self::compute_response_patch`] + [`Self::detect_corners`] return no
    /// peak: an ROI must reach this far past the area it is meant to search,
    /// except where it ends at the image border. It is the suppression
    /// radius.
    #[allow(deprecated)] // `nms_radius` is a setting until 3.0.
    pub fn roi_border(&self, params: &ChessParams) -> i32 {
        (params.nms_radius as i32).max(0)
    }

    /// Give `peaks`, as [`Self::detect_corners`] returned them for
    /// `response`, their final position with `refiner`, in the frame of
    /// `image`.
    ///
    /// `frame` places the response (the fine frame) relative to `image` (the
    /// coarse frame), so the peaks may come from an upscaled copy of `image`
    /// or from a tile of it: they are mapped to `image` first, an image
    /// refiner fits `image`'s own pixels, and the center of mass reads the
    /// response where it is.
    ///
    /// A peak `refiner` does not accept is dropped. With a `fallback`, a peak
    /// `refiner` rejects or does not converge on takes `fallback`'s result
    /// instead, as in
    /// [`refine_corners_on_image_with_fallback`](crate::refine_corners_on_image_with_fallback);
    /// the facade passes the center-of-mass localizer, so an image refiner
    /// then never costs a corner the center of mass would have kept.
    pub fn localize_peaks(
        &self,
        mut peaks: Vec<Corner>,
        response: &ResponseMap,
        image: ImageView<'_>,
        frame: FrameMap,
        refiner: &mut dyn CornerRefiner,
        fallback: Option<&mut dyn CornerRefiner>,
    ) -> Vec<Corner> {
        for c in &mut peaks {
            [c.x, c.y] = frame.to_coarse([c.x, c.y]);
        }
        let mut ctx = RefineContext::new(Some(image), Some(response));
        ctx.response_frame = frame;
        refine_corners(peaks, ctx, refiner, fallback)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chess_corners_testutil::aa_chessboard;

    /// Buffers work before any explicit initialisation, and a second frame
    /// on the same buffers gives what fresh ones give.
    #[test]
    fn buffers_support_first_use_and_reuse() {
        const SIZE: usize = 33;
        let params = ChessParams::default();
        let mut reused = ChessBuffers::default();
        for offset in [(16.4, 16.1), (16.7, 16.2)] {
            let img = aa_chessboard(SIZE, 6, offset, 30, 230);
            let view = ImageView::from_u8_slice(SIZE, SIZE, &img).expect("view");
            let peaks = |buffers: &mut ChessBuffers| -> Vec<[u32; 3]> {
                let response = ChessDetector.compute_response(view, &params, buffers);
                ChessDetector
                    .detect_corners(response, &params, 0)
                    .iter()
                    .map(|c| [c.x, c.y, c.strength].map(f32::to_bits))
                    .collect()
            };
            let found = peaks(&mut reused);
            assert!(!found.is_empty());
            assert_eq!(found, peaks(&mut ChessBuffers::default()));
        }
    }
}
