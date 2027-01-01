//! `#[wasm_bindgen]` wrappers for `ChessConfig`, `DetectionParams` and
//! `DetectionStrategy`.

// The bindings offer the deprecated settings until 3.0.
#![allow(deprecated)]

use std::rc::Rc;

use chess_corners::{
    CenterOfMassConfig as RsCenterOfMassConfig, ChessConfig as RsChessConfig,
    ChessRing as RsChessRing, DetectionParams as RsDetectionParams,
    DetectionStrategy as RsDetectionStrategy, OnRefinerReject as RsOnRefinerReject,
};
use wasm_bindgen::prelude::*;

use super::refiners::CenterOfMassConfig;
use super::{cell, Cell, ChessRing, OnRefinerReject};

// ---------------------------------------------------------------------------
// ChessConfig
// ---------------------------------------------------------------------------

/// Settings of the ChESS detector. Mirrors [`chess_corners::ChessConfig`].
///
/// All fields are stored as shared `Rc<RefCell<…>>` cells. The
/// `strategy.chess` getter hands back a wrapper over the same cells, so
/// `cfg.strategy.chess.onRefinerReject = OnRefinerReject.KeepCenterOfMass`
/// propagates without a round-trip.
#[wasm_bindgen]
#[derive(Clone, Debug)]
pub struct ChessConfig {
    ring: Cell<RsChessRing>,
    center_of_mass: Cell<RsCenterOfMassConfig>,
    on_refiner_reject: Cell<RsOnRefinerReject>,
}

#[wasm_bindgen]
impl ChessConfig {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self::from_value(RsChessConfig::default())
    }

    /// Sampling ring of the detector.
    ///
    /// @deprecated 3.0 keeps the canonical ring only; for blurred boards lower the
    /// threshold instead.
    #[wasm_bindgen(getter)]
    pub fn ring(&self) -> ChessRing {
        (*self.ring.borrow()).into()
    }
    #[wasm_bindgen(setter)]
    pub fn set_ring(&mut self, v: ChessRing) {
        *self.ring.borrow_mut() = v.into();
    }

    /// Center-of-mass localizer used when no image refiner is set. Returns
    /// a wrapper that shares its cell with this config; edits propagate
    /// without a round-trip.
    ///
    /// @deprecated 3.0 fixes its radius at 2: where another value finds more
    /// corners on real images, it adds false ones, or another preset finds more.
    #[wasm_bindgen(getter, js_name = centerOfMass)]
    pub fn center_of_mass(&self) -> CenterOfMassConfig {
        CenterOfMassConfig::from_cell(Rc::clone(&self.center_of_mass))
    }
    #[wasm_bindgen(setter, js_name = centerOfMass)]
    pub fn set_center_of_mass(&mut self, v: &CenterOfMassConfig) {
        // Copy into the existing cell so observers of this config see it.
        *self.center_of_mass.borrow_mut() = *v.share_cell().borrow();
    }

    /// What happens to a corner the image refiner rejects or does not
    /// converge on. Ignored when no image refiner is set.
    #[wasm_bindgen(getter, js_name = onRefinerReject)]
    pub fn on_refiner_reject(&self) -> OnRefinerReject {
        (*self.on_refiner_reject.borrow()).into()
    }
    #[wasm_bindgen(setter, js_name = onRefinerReject)]
    pub fn set_on_refiner_reject(&mut self, v: OnRefinerReject) {
        *self.on_refiner_reject.borrow_mut() = v.into();
    }
}

impl Default for ChessConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl ChessConfig {
    fn from_value(value: RsChessConfig) -> Self {
        Self {
            ring: cell(value.ring),
            center_of_mass: cell(value.center_of_mass),
            on_refiner_reject: cell(value.on_refiner_reject),
        }
    }

    /// Copy every cell-backed field's content from `other` into this
    /// config's cells. Cell-sharing observers (any clone of `self`)
    /// see the update.
    fn copy_from(&self, other: &ChessConfig) {
        *self.ring.borrow_mut() = *other.ring.borrow();
        *self.center_of_mass.borrow_mut() = *other.center_of_mass.borrow();
        *self.on_refiner_reject.borrow_mut() = *other.on_refiner_reject.borrow();
    }

    fn snapshot(&self) -> RsChessConfig {
        let mut s = RsChessConfig::default();
        s.ring = *self.ring.borrow();
        s.center_of_mass = *self.center_of_mass.borrow();
        s.on_refiner_reject = *self.on_refiner_reject.borrow();
        s
    }
}

// ---------------------------------------------------------------------------
// DetectionParams (NMS / clustering knobs)
// ---------------------------------------------------------------------------

/// Non-maximum-suppression and peak-clustering thresholds.
/// Mirrors [`chess_corners::DetectionParams`]; lives on
/// [`DetectorConfig`](crate::DetectorConfig)'s `detection` field.
///
/// Cell-backed so the `detection` getter returns a wrapper sharing the
/// parent's cells; edits chained as `cfg.detection.nmsRadius = 3`
/// propagate without a round-trip.
///
/// @deprecated 3.0 fixes `nmsRadius` and `minClusterSize` at 2: where another value
/// finds more corners on real images, it adds false ones, or another preset finds
/// more.
#[wasm_bindgen]
#[derive(Clone, Debug)]
pub struct DetectionParams {
    nms_radius: Cell<u32>,
    min_cluster_size: Cell<u32>,
}

#[wasm_bindgen]
impl DetectionParams {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self::from_value(RsDetectionParams::default())
    }

    #[wasm_bindgen(getter, js_name = nmsRadius)]
    pub fn nms_radius(&self) -> u32 {
        *self.nms_radius.borrow()
    }
    #[wasm_bindgen(setter, js_name = nmsRadius)]
    pub fn set_nms_radius(&mut self, v: u32) {
        *self.nms_radius.borrow_mut() = v;
    }

    #[wasm_bindgen(getter, js_name = minClusterSize)]
    pub fn min_cluster_size(&self) -> u32 {
        *self.min_cluster_size.borrow()
    }
    #[wasm_bindgen(setter, js_name = minClusterSize)]
    pub fn set_min_cluster_size(&mut self, v: u32) {
        *self.min_cluster_size.borrow_mut() = v;
    }
}

impl Default for DetectionParams {
    fn default() -> Self {
        Self::new()
    }
}

impl DetectionParams {
    pub(crate) fn from_value(value: RsDetectionParams) -> Self {
        Self {
            nms_radius: cell(value.nms_radius),
            min_cluster_size: cell(value.min_cluster_size),
        }
    }

    /// Copy every cell-backed field's content from `other` into this
    /// config's cells. Cell-sharing observers (any clone of `self`) see
    /// the update.
    pub(crate) fn copy_from(&self, other: &DetectionParams) {
        *self.nms_radius.borrow_mut() = *other.nms_radius.borrow();
        *self.min_cluster_size.borrow_mut() = *other.min_cluster_size.borrow();
    }

    pub(crate) fn snapshot(&self) -> RsDetectionParams {
        let mut s = RsDetectionParams::default();
        s.nms_radius = *self.nms_radius.borrow();
        s.min_cluster_size = *self.min_cluster_size.borrow();
        s
    }
}

// ---------------------------------------------------------------------------
// DetectionStrategy (tagged wrapper, mirrors RsDetectionStrategy)
// ---------------------------------------------------------------------------

/// The detector and its own settings. Mirrors
/// [`chess_corners::DetectionStrategy`].
#[wasm_bindgen]
#[derive(Clone, Debug)]
pub struct DetectionStrategy {
    chess: ChessConfig,
}

#[wasm_bindgen]
impl DetectionStrategy {
    /// ChESS with the given [`ChessConfig`].
    /// JS: `DetectionStrategy.fromChess(c)`.
    #[wasm_bindgen(js_name = fromChess)]
    pub fn from_chess(strategy: &ChessConfig) -> Self {
        Self {
            chess: strategy.clone(),
        }
    }

    /// ChESS with its default settings. Equivalent to
    /// `DetectionStrategy.fromChess(new ChessConfig())`.
    #[wasm_bindgen(js_name = defaultChess)]
    pub fn default_chess() -> Self {
        Self {
            chess: ChessConfig::default(),
        }
    }

    /// Discriminant tag: `"chess"`.
    #[wasm_bindgen(getter)]
    pub fn kind(&self) -> String {
        "chess".into()
    }

    /// The settings of the ChESS detector, sharing their cells with this
    /// strategy.
    #[wasm_bindgen(getter)]
    pub fn chess(&self) -> ChessConfig {
        self.chess.clone()
    }
    #[wasm_bindgen(setter)]
    pub fn set_chess(&mut self, v: &ChessConfig) {
        // Copy v's contents into this strategy's chess cells so
        // cell-sharing observers see the update.
        self.chess.copy_from(v);
    }
}

impl Default for DetectionStrategy {
    fn default() -> Self {
        Self::default_chess()
    }
}

impl DetectionStrategy {
    pub(crate) fn from_value(value: RsDetectionStrategy) -> Self {
        match value {
            RsDetectionStrategy::Chess(c) => Self {
                chess: ChessConfig::from_value(c),
            },
            _ => Self::default_chess(),
        }
    }

    /// Copy every cell-backed field's content from `other` into this
    /// strategy's cells. Cell-sharing observers see the update.
    pub(crate) fn copy_from(&self, other: &DetectionStrategy) {
        self.chess.copy_from(&other.chess);
    }

    pub(crate) fn snapshot(&self) -> RsDetectionStrategy {
        RsDetectionStrategy::Chess(self.chess.snapshot())
    }
}
