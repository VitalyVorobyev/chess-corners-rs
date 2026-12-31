//! The diagnostics of [`crate::ChessDetector`] as JavaScript objects.

// The bindings offer the Radon detector and the deprecated settings until 3.0.
#![allow(deprecated)]

use chess_corners::diagnostics as rs;
use wasm_bindgen::prelude::*;

/// What one detection did, stage by stage. `toString()` gives a table.
///
/// `corners` is the `found` of the last search less `mergedDuplicates`.
#[wasm_bindgen]
pub struct DetectionReport(pub(crate) rs::DetectionReport);

#[wasm_bindgen]
impl DetectionReport {
    /// The search of the whole image. With a pyramid it runs on the smallest
    /// level, and what it finds only says where `windowSearch` looks.
    #[wasm_bindgen(getter)]
    pub fn search(&self) -> SearchReport {
        SearchReport(self.0.search)
    }

    /// The search at full resolution, in a window around each corner that
    /// `search` found. `undefined` without a pyramid, when the image is too
    /// small for one, and when `search` found nothing. Neighbouring windows
    /// overlap, so it may count a corner more than once.
    #[wasm_bindgen(getter, js_name = windowSearch)]
    pub fn window_search(&self) -> Option<SearchReport> {
        self.0.window_search.map(SearchReport)
    }

    /// Corners dropped because a stronger one lies within `mergeRadius`.
    #[wasm_bindgen(getter, js_name = mergedDuplicates)]
    pub fn merged_duplicates(&self) -> usize {
        self.0.merged_duplicates
    }

    /// Corners the detector returns.
    #[wasm_bindgen(getter)]
    pub fn corners(&self) -> usize {
        self.0.corners
    }

    /// The report as a table.
    #[wasm_bindgen(js_name = toString)]
    pub fn to_js_string(&self) -> String {
        self.0.to_string()
    }
}

/// One search for corners in a response map. `found` is `candidates` less the
/// four `removed*` counts.
#[wasm_bindgen]
pub struct SearchReport(rs::SearchReport);

#[wasm_bindgen]
impl SearchReport {
    /// Width of the searched response map, in pixels.
    #[wasm_bindgen(getter)]
    pub fn width(&self) -> usize {
        self.0.width
    }

    /// Height of the searched response map, in pixels.
    #[wasm_bindgen(getter)]
    pub fn height(&self) -> usize {
        self.0.height
    }

    /// Pixels of the searched map per input pixel: below 1 with a pyramid,
    /// above 1 with `upscale` and with Radon's `imageUpsample`.
    #[wasm_bindgen(getter)]
    pub fn scale(&self) -> f32 {
        self.0.scale
    }

    /// The strongest response anywhere in the map. When it is above the
    /// threshold without any candidate, it lies too close to the image border.
    #[wasm_bindgen(getter, js_name = strongestResponse)]
    pub fn strongest_response(&self) -> f32 {
        self.0.strongest_response
    }

    /// The response a candidate must exceed: the config's `threshold` with
    /// ChESS, that fraction of the strongest response with Radon. In
    /// `windowSearch`, Radon candidates pass the threshold of their own window;
    /// this one, taken from the strongest corner, is then applied to what is
    /// left.
    #[wasm_bindgen(getter)]
    pub fn threshold(&self) -> f32 {
        self.0.threshold
    }

    /// Local maxima of the response above the threshold (with Radon in
    /// `windowSearch`: above that of their window).
    #[wasm_bindgen(getter)]
    pub fn candidates(&self) -> usize {
        self.0.candidates
    }

    /// Candidates dropped because fewer than `detection.minClusterSize`
    /// neighbours have a positive response.
    #[wasm_bindgen(getter, js_name = removedIsolated)]
    pub fn removed_isolated(&self) -> usize {
        self.0.removed_isolated
    }

    /// Radon candidates dropped because the image around them is an edge and
    /// not a corner. Always 0 for ChESS.
    ///
    /// @deprecated Only the deprecated Radon detector counts it.
    #[wasm_bindgen(getter, js_name = removedNotSaddle)]
    pub fn removed_not_saddle(&self) -> usize {
        self.0.removed_not_saddle
    }

    /// ChESS candidates dropped because the refiner found no corner there.
    /// Always 0 for Radon. `thorough()` keeps them at their center of mass
    /// instead; see `atFallbackPosition`.
    #[wasm_bindgen(getter, js_name = removedByRefiner)]
    pub fn removed_by_refiner(&self) -> usize {
        self.0.removed_by_refiner
    }

    /// Radon corners dropped because they passed the threshold of their window
    /// but not that of the whole image. Always 0 for ChESS and without a
    /// pyramid.
    ///
    /// @deprecated Only the deprecated Radon detector counts it.
    #[wasm_bindgen(getter, js_name = removedBelowFrameThreshold)]
    pub fn removed_below_frame_threshold(&self) -> usize {
        self.0.removed_below_frame_threshold
    }

    /// Candidates that are left.
    #[wasm_bindgen(getter)]
    pub fn found(&self) -> usize {
        self.0.found
    }

    /// How many of `found` the image refiner did not place, because it
    /// rejected them or did not converge. Their position is less accurate.
    #[wasm_bindgen(getter, js_name = atFallbackPosition)]
    pub fn at_fallback_position(&self) -> usize {
        self.0.at_fallback_position
    }
}

/// The response map a detector searches, and where its pixels lie on the input
/// image: map position `p` is input position `origin + p / scale`, in x and
/// in y.
#[wasm_bindgen]
pub struct SearchedResponse(pub(crate) rs::SearchedResponse);

#[wasm_bindgen]
impl SearchedResponse {
    /// The response, `width * height` values, row by row. Every read copies
    /// the map.
    #[wasm_bindgen(getter)]
    pub fn map(&self) -> js_sys::Float32Array {
        self.0.map.data().into()
    }

    /// Width of the map, in pixels.
    #[wasm_bindgen(getter)]
    pub fn width(&self) -> usize {
        self.0.map.width()
    }

    /// Height of the map, in pixels.
    #[wasm_bindgen(getter)]
    pub fn height(&self) -> usize {
        self.0.map.height()
    }

    /// Pixels of the map per input pixel.
    #[wasm_bindgen(getter)]
    pub fn scale(&self) -> f32 {
        self.0.scale
    }

    /// Input coordinate, in x and in y, of the map's pixel 0.
    #[wasm_bindgen(getter)]
    pub fn origin(&self) -> f32 {
        self.0.origin
    }
}
