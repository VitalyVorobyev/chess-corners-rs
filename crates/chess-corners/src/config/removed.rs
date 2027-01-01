//! Config keys and values of older versions, and what replaces them.

use serde::{de::Error, Deserialize, Deserializer, Serialize, Serializer};
use serde_path_to_error::{Deserializer as Tracked, Track};

use super::DetectorConfig;

/// Each removed key or enum value by its path in the document, the version
/// that removed it, and what to do instead.
const REMOVED: &[(&str, &str, &str)] = &[
    (
        "uncertainty",
        "3.0",
        "corners have no position covariance; use one constant, about 0.05 px per axis",
    ),
    (
        "strategy.radon",
        "3.0",
        "start from the preset `thorough`; for sharp ChArUco boards with squares of 8 to 14 px, \
         also set `upscale` to 4 and the refiner's `radius` to 1",
    ),
];

/// What to tell a user whose config has a removed key or value at `path`, or
/// `None` for any other path. The one list behind the errors of every binding.
#[doc(hidden)]
pub fn removed_setting_note(path: &str) -> Option<String> {
    let (path, version, instead) = REMOVED.iter().find(|entry| entry.0 == path)?;
    Some(format!("`{path}` was removed in {version}: {instead}"))
}

impl Serialize for DetectorConfig {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        Self::serialize(self, serializer)
    }
}

/// The derived deserialization, whose error is replaced when it is about a
/// removed key or value.
impl<'de> Deserialize<'de> for DetectorConfig {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let mut track = Track::new();
        Self::deserialize(Tracked::new(deserializer, &mut track)).map_err(|error| {
            // The path of an unknown key ends with it, that of an unknown
            // enum value ends before it.
            let mut path = track.path().to_string();
            let message = error.to_string();
            if let Some((_, rest)) = message.split_once("unknown variant `") {
                path.extend([".", rest.split('`').next().unwrap_or_default()]);
            }
            removed_setting_note(&path).map_or(error, D::Error::custom)
        })
    }
}
