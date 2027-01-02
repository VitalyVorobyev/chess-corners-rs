//! The detector configuration as JavaScript objects.

use chess_corners as rs;
use wasm_bindgen::prelude::*;

/// Conversions between a JavaScript enum and the Rust one with the same variants.
///
/// A Rust variant missing from the list (the library is newer than these
/// bindings) is an error, never another variant.
macro_rules! convert_enum {
    ($name:ident { $($variant:ident),+ }) => {
        impl From<$name> for rs::$name {
            fn from(value: $name) -> Self {
                match value {
                    $($name::$variant => Self::$variant,)+
                }
            }
        }

        impl TryFrom<rs::$name> for $name {
            type Error = JsError;

            fn try_from(value: rs::$name) -> Result<Self, JsError> {
                #[allow(unreachable_patterns, reason = "the Rust enum is non-exhaustive")]
                match value {
                    $(rs::$name::$variant => Ok(Self::$variant),)+
                    other => Err(unknown_variant(&other)),
                }
            }
        }
    };
}

convert_enum!(SearchScale {
    Half,
    Full,
    Double,
    Triple,
    Quadruple
});
convert_enum!(OnReject {
    Drop,
    KeepCenterOfMass
});
convert_enum!(OrientationMethod { RingFit, DiskFit });

fn unknown_variant(value: &dyn std::fmt::Debug) -> JsError {
    JsError::new(&format!("{value:?} is not known to these bindings"))
}

/// Resolution at which corners are searched, relative to the image. A higher
/// one finds smaller squares and costs time in proportion to its pixels.
// No variant is 0, which is what JavaScript passes for `undefined`.
#[wasm_bindgen]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SearchScale {
    /// Search a half-resolution copy, then the full resolution in a small
    /// window around each corner found there. An image whose shorter side is
    /// below 256 px is searched as by `Full`.
    Half = 1,
    /// Search the image as it is.
    Full = 2,
    /// Search a copy enlarged 2 times.
    Double = 3,
    /// Search a copy enlarged 3 times.
    Triple = 4,
    /// Search a copy enlarged 4 times.
    Quadruple = 5,
}

/// What happens to a corner the image refiner rejects or does not converge
/// on.
#[wasm_bindgen]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnReject {
    /// Drop a rejected corner, and keep a non-converged one at its first fit.
    Drop = 0,
    /// Give both kinds of corner their center-of-mass position. The refiner
    /// then filters no noise: on a noisy image raise the threshold.
    KeepCenterOfMass = 1,
}

/// How the directions of the two grid axes are fitted at each corner.
#[wasm_bindgen]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OrientationMethod {
    /// Fit a model of the corner to the 16 samples of the detector's ring.
    RingFit = 0,
    /// Fit every pixel within 5.5 or 8 px. More accurate on overexposed
    /// squares, unknown blur and strong perspective, at several times the
    /// cost.
    DiskFit = 1,
}

/// The saddle-point refiner, an immutable value.
///
/// It fits a quadratic surface to the pixels around a corner and moves the patch
/// until the saddle point of the surface lies at its centre.
#[wasm_bindgen]
#[derive(Clone, Copy, Debug)]
pub struct SaddlePoint {
    radius: i32,
    on_reject: OnReject,
}

#[wasm_bindgen]
impl SaddlePoint {
    /// `new SaddlePoint(2)` or `new SaddlePoint(2, OnReject.KeepCenterOfMass)`;
    /// `onReject` is `OnReject.Drop` by default.
    #[wasm_bindgen(constructor)]
    pub fn new(
        radius: i32,
        #[wasm_bindgen(js_name = onReject)] on_reject: Option<OnReject>,
    ) -> Self {
        Self {
            radius,
            on_reject: on_reject.unwrap_or(OnReject::Drop),
        }
    }

    /// Half-size of the patch in image pixels, `1..=255`. The patch must hold the
    /// corner and nothing else: 3 suits plain boards, 2 small squares, and 1
    /// sharp ChArUco boards with squares below about 18 px.
    #[wasm_bindgen(getter)]
    pub fn radius(&self) -> i32 {
        self.radius
    }

    #[wasm_bindgen(getter, js_name = onReject)]
    pub fn on_reject(&self) -> OnReject {
        self.on_reject
    }
}

impl From<SaddlePoint> for rs::SaddlePoint {
    fn from(refiner: SaddlePoint) -> Self {
        Self::new(refiner.radius).with_on_reject(refiner.on_reject.into())
    }
}

#[wasm_bindgen]
extern "C" {
    /// The value assigned to `cfg.refiner`. A `SaddlePoint` parameter would take
    /// the object away from the caller.
    #[wasm_bindgen(typescript_type = "SaddlePoint | null | undefined")]
    pub type OptionalRefiner;

    #[wasm_bindgen(method, getter)]
    fn radius(this: &OptionalRefiner) -> i32;

    #[wasm_bindgen(method, getter, js_name = onReject)]
    fn on_reject(this: &OptionalRefiner) -> OnReject;
}

/// What to detect, and how.
///
/// Start from `DetectorConfig.fast()`, `.balanced()` (the default) or
/// `.thorough()` and change the fields your images need, by assignment or with a
/// `with*` method, which returns a changed copy.
#[wasm_bindgen]
#[derive(Clone, Debug, Default)]
pub struct DetectorConfig(pub(crate) rs::DetectorConfig);

#[wasm_bindgen]
impl DetectorConfig {
    /// The default config, `DetectorConfig.balanced()`.
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self::default()
    }

    /// Search at half resolution: the fastest level on large images, for
    /// chessboard squares of 14 px and more, ChArUco squares of 80 px and more.
    /// See
    /// <https://vitalyvorobyev.github.io/chess-corners-rs/book/using-the-detector.html#which-config-do-i-need>.
    pub fn fast() -> Self {
        Self(rs::DetectorConfig::fast())
    }

    /// Search at full resolution: the default level, for chessboard squares of
    /// 7 px and more, PuzzleBoard squares of 20 px and more, ChArUco squares of
    /// 40 px and more.
    pub fn balanced() -> Self {
        Self(rs::DetectorConfig::balanced())
    }

    /// Search at double resolution: the slowest level, for chessboard squares of
    /// 5 px and more, ChArUco squares of 20 px and more. It finds smaller
    /// squares; its positions are better only beside markers and dots, and on
    /// small squares.
    pub fn thorough() -> Self {
        Self(rs::DetectorConfig::thorough())
    }

    /// Parse a config from JSON in the shape of
    /// `schemas/detector_config.json` in the npm package.
    ///
    /// A missing key has its value in `DetectorConfig.balanced()`, and `null` is
    /// none. Throws a `SyntaxError` when the text is not JSON, and an `Error` that
    /// names the unknown key or the wrong value otherwise. Values out of range are
    /// rejected by `ChessDetector.withConfig` and `applyConfig`.
    #[wasm_bindgen(js_name = fromJson)]
    pub fn from_json(json: &str) -> Result<DetectorConfig, JsValue> {
        // The host's parser reports a syntax error better.
        js_sys::JSON::parse(json)?;
        serde_json::from_str(json)
            .map(Self)
            .map_err(|e| JsError::new(&format!("invalid DetectorConfig JSON: {e}")).into())
    }

    /// The config as JSON, for `fromJson`.
    #[wasm_bindgen(js_name = toJson)]
    pub fn to_json(&self) -> Result<String, JsError> {
        Ok(serde_json::to_string(&self.0)?)
    }

    #[wasm_bindgen(js_name = withThreshold)]
    pub fn with_threshold(&self, threshold: f32) -> Self {
        Self(self.0.with_threshold(threshold))
    }

    #[wasm_bindgen(js_name = withScale)]
    pub fn with_scale(&self, scale: SearchScale) -> Self {
        Self(self.0.with_scale(scale.into()))
    }

    #[wasm_bindgen(js_name = withRefiner)]
    pub fn with_refiner(&self, refiner: &SaddlePoint) -> Self {
        Self(self.0.with_refiner(rs::SaddlePoint::from(*refiner)))
    }

    /// Keep every corner at the center of mass of the detector's response.
    #[wasm_bindgen(js_name = withoutRefiner)]
    pub fn without_refiner(&self) -> Self {
        Self(self.0.without_refiner())
    }

    #[wasm_bindgen(js_name = withOrientation)]
    pub fn with_orientation(&self, method: OrientationMethod) -> Self {
        Self(self.0.with_orientation(method.into()))
    }

    /// Skip the fit of the axes: the four axis values of each corner are `NaN`.
    #[wasm_bindgen(js_name = withoutOrientation)]
    pub fn without_orientation(&self) -> Self {
        Self(self.0.without_orientation())
    }

    /// A corner needs a response above it. Lower it to get fainter corners, raise
    /// it to get fewer false ones.
    #[wasm_bindgen(getter)]
    pub fn threshold(&self) -> f32 {
        self.0.threshold
    }

    #[wasm_bindgen(setter)]
    pub fn set_threshold(&mut self, threshold: f32) {
        self.0.threshold = threshold;
    }

    #[wasm_bindgen(getter)]
    pub fn scale(&self) -> Result<SearchScale, JsError> {
        self.0.scale.try_into()
    }

    #[wasm_bindgen(setter)]
    pub fn set_scale(&mut self, scale: SearchScale) {
        self.0.scale = scale.into();
    }

    /// Places each corner on the image. `undefined` keeps it at the center of
    /// mass of the detector's response, and so does assigning `null`.
    #[wasm_bindgen(getter)]
    pub fn refiner(&self) -> Result<Option<SaddlePoint>, JsError> {
        match self.0.refiner {
            None => Ok(None),
            Some(rs::ImageRefiner::SaddlePoint(refiner)) => Ok(Some(SaddlePoint {
                radius: refiner.radius,
                on_reject: refiner.on_reject.try_into()?,
            })),
            Some(other) => Err(unknown_variant(&other)),
        }
    }

    #[wasm_bindgen(setter)]
    pub fn set_refiner(&mut self, refiner: OptionalRefiner) {
        let none = refiner.is_undefined() || refiner.is_null();
        self.0.refiner = (!none).then(|| {
            rs::SaddlePoint::new(refiner.radius())
                .with_on_reject(refiner.on_reject().into())
                .into()
        });
    }

    /// `undefined` skips the fit of the axes, the largest cost per corner.
    #[wasm_bindgen(getter)]
    pub fn orientation(&self) -> Result<Option<OrientationMethod>, JsError> {
        self.0.orientation.map(TryInto::try_into).transpose()
    }

    #[wasm_bindgen(setter)]
    pub fn set_orientation(&mut self, orientation: Option<OrientationMethod>) {
        self.0.orientation = orientation.map(Into::into);
    }
}
