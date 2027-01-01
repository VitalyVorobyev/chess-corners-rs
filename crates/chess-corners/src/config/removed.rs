//! Config keys of older versions, and what replaces them.

use serde::{de::Error, Deserialize, Deserializer, Serialize, Serializer};

use super::DetectorConfig;

/// Each removed key, the version that removed it, and what to do instead.
const REMOVED_KEYS: &[(&str, &str, &str)] = &[(
    "uncertainty",
    "3.0",
    "corners have no position covariance; use one constant, about 0.05 px per axis",
)];

/// What to tell a user whose config has the removed key `key`, or `None` for
/// any other key. The one list behind the errors of every binding.
#[doc(hidden)]
pub fn removed_key_note(key: &str) -> Option<String> {
    let (key, version, instead) = REMOVED_KEYS.iter().find(|entry| entry.0 == key)?;
    Some(format!("`{key}` was removed in {version}: {instead}"))
}

impl Serialize for DetectorConfig {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        Self::serialize(self, serializer)
    }
}

/// The derived deserialization, whose "unknown field" error is replaced when
/// it names a removed key.
impl<'de> Deserialize<'de> for DetectorConfig {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Self::deserialize(deserializer).map_err(|error| {
            let message = error.to_string();
            let key = message
                .split_once("unknown field `")
                .and_then(|(_, rest)| rest.split('`').next());
            match key.and_then(removed_key_note) {
                Some(note) => D::Error::custom(note),
                None => error,
            }
        })
    }
}
