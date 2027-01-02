//! The error for a configuration of an older version.

use chess_corners_core::OrientationMethod;
use serde::{de::Error, Deserialize, Deserializer, Serialize, Serializer};

use super::{DetectorConfig, ImageRefiner, SearchScale};

/// Each key that only 2.x configurations have, and what to write instead. The
/// one list behind the errors of every binding.
const REMOVED: &[(&str, &str)] = &[
    (
        "strategy",
        "leave it out, and write its `on_refiner_reject` as `on_reject` of the refiner. In place \
         of `radon` and its `threshold`, start from the preset `thorough`; for sharp ChArUco boards with squares of 8 \
         to 14 px, use the scale `quadruple` and the refiner radius 1",
    ),
    (
        "detection",
        "leave it out, because its values are constants now",
    ),
    (
        "multiscale",
        "in place of a pyramid with `levels` 2, write `\"scale\": \"half\"`, unless `upscale` is \
         set; otherwise leave it out. In place of 3 or more levels, the full resolution is then \
         searched, which finds more corners and takes longer",
    ),
    (
        "upscale",
        "in place of a factor of 2, 3 or 4, write `\"scale\": \"double\"`, `\"triple\"` or \
         `\"quadruple\"`; in place of `disabled`, leave it out",
    ),
    ("orientation_method", "the key is `orientation` now"),
    (
        "merge_radius",
        "leave it out, because it is a constant now: 3 px",
    ),
    (
        "uncertainty",
        "leave it out. Corners have no position covariance; use one constant, about 0.05 px per \
         axis",
    ),
    (
        "det_margin",
        "leave it out, because it is a constant now: 0.001",
    ),
    (
        "max_offset",
        "leave it out, because it is a constant now: 1.5 px",
    ),
    (
        "min_abs_det",
        "leave it out, because the limit on `det_margin` covers it",
    ),
];

/// Where the whole conversion is described.
const GUIDE: &str = "https://vitalyvorobyev.github.io/chess-corners-rs/book/migrating-to-3.0.html";

/// What the derives make of [`DetectorConfig`], as functions of a private type.
/// On `DetectorConfig` itself they would be public, and a call such as
/// `DetectorConfig::deserialize(…)` would reach them instead of the traits.
#[derive(Serialize, Deserialize)]
#[serde(remote = "DetectorConfig", rename = "DetectorConfig")]
#[serde(default = "DetectorConfig::default", deny_unknown_fields)]
struct Derived {
    threshold: f32,
    scale: SearchScale,
    refiner: Option<ImageRefiner>,
    orientation: Option<OrientationMethod>,
}

impl Serialize for DetectorConfig {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        Derived::serialize(self, serializer)
    }
}

/// The derived deserialization, whose error is replaced when it is about a key
/// of an older version.
impl<'de> Deserialize<'de> for DetectorConfig {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Derived::deserialize(deserializer).map_err(|error| {
            let message = error.to_string();
            let unknown = message.split_once("unknown field `");
            let key = unknown.and_then(|(_, rest)| rest.split('`').next());
            match REMOVED.iter().find(|entry| Some(entry.0) == key) {
                Some((key, instead)) => D::Error::custom(format_args!(
                    "this is a configuration of chess-corners 2.x, which has other keys than 3.0. \
                     `{key}`: {instead}. For the other keys see {GUIDE}"
                )),
                None => error,
            }
        })
    }
}
