//! Dict-deserialization helpers, shared enums, and JSON utilities.

// `ChessRing` is deprecated in the facade.
#![allow(deprecated)]

use std::collections::BTreeSet;

use chess_corners::{
    removed_setting_note, ChessRing as RsChessRing, OnRefinerReject as RsOnRefinerReject,
    OrientationMethod as RsOrientationMethod,
};
use pyo3::exceptions::{PyOverflowError, PyRuntimeError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyString};

use super::ConfigError;

// ---------------------------------------------------------------------------
// Helpers for dict → field deserialization with unknown-key rejection.
// ---------------------------------------------------------------------------

pub(crate) fn config_error(msg: impl Into<String>) -> PyErr {
    ConfigError::new_err(msg.into())
}

pub(crate) fn require_dict<'py>(
    value: &Bound<'py, PyAny>,
    path: &str,
) -> PyResult<Bound<'py, PyDict>> {
    value
        .cast::<PyDict>()
        .cloned()
        .map_err(|_| config_error(format!("{path} must be an object")))
}

/// For an externally-tagged enum that has both unit variants (serialised by
/// serde as a bare string, e.g. `"single_scale"`) and payload variants
/// (serialised as `{"pyramid": {...}}`), accept either encoding on the
/// input side.
///
/// Returns:
/// - `Ok(None)` — `value` is a dict; the caller parses it normally.
/// - `Ok(Some(tag))` — `value` is the string `tag`, matched a unit-variant name.
/// - `Err(ConfigError)` — bare string that doesn't match any unit tag, or
///   a payload-only variant name used as a bare string.
pub(crate) fn accept_dict_or_bare_string<'py>(
    value: &Bound<'py, PyAny>,
    unit_tags: &[&str],
    payload_tags: &[&str],
    path: &str,
) -> PyResult<Option<String>> {
    if value.is_instance_of::<PyDict>() {
        return Ok(None);
    }
    if value.is_instance_of::<PyString>() {
        let s: String = value.extract()?;
        if unit_tags.contains(&s.as_str()) {
            return Ok(Some(s));
        }
        if payload_tags.contains(&s.as_str()) {
            return Err(config_error(format!(
                "{path}: \"{s}\" requires a payload — use {{\"{}\":{{...}}}} instead",
                s
            )));
        }
        let all: Vec<&str> = unit_tags
            .iter()
            .chain(payload_tags.iter())
            .copied()
            .collect();
        return Err(config_error(format!(
            "{path}: got bare string \"{s}\", expected one of: {}",
            all.join(", ")
        )));
    }
    Err(config_error(format!("{path} must be an object or string")))
}

/// What to tell a user whose config has the removed `name`, a key or an enum
/// value, under `path`.
pub(crate) fn removed_note(path: &str, name: &str) -> Option<String> {
    match path {
        "config" => removed_setting_note(name),
        _ => removed_setting_note(&format!("{path}.{name}")),
    }
}

pub(crate) fn reject_unknown_keys(
    dict: &Bound<'_, PyDict>,
    allowed: &[&str],
    path: &str,
) -> PyResult<()> {
    let allowed: BTreeSet<&str> = allowed.iter().copied().collect();
    let mut unknown: Vec<String> = Vec::new();
    for key in dict.keys().iter() {
        let s: String = key.extract()?;
        if !allowed.contains(s.as_str()) {
            unknown.push(s);
        }
    }
    if !unknown.is_empty() {
        unknown.sort();
        if let Some(note) = unknown.iter().find_map(|key| removed_note(path, key)) {
            return Err(config_error(note));
        }
        return Err(config_error(format!(
            "{path} has unknown keys: {}",
            unknown.join(", ")
        )));
    }
    Ok(())
}

/// An integer type a config key converts to, with its range.
pub(crate) trait ConfigInt: TryFrom<i128> {
    const MIN: i128;
    const MAX: i128;
}

macro_rules! config_int {
    ($($t:ty),+) => {
        $(impl ConfigInt for $t {
            const MIN: i128 = <$t>::MIN as i128;
            const MAX: i128 = <$t>::MAX as i128;
        })+
    };
}
config_int!(u8, u32, i32, usize);

/// The integer at `key`, or `None` when the key is absent. A value of
/// another type, or outside the range of `T`, is a `ConfigError` naming the
/// key.
pub(crate) fn extract_int<T: ConfigInt>(
    dict: &Bound<'_, PyDict>,
    key: &str,
    path: &str,
) -> PyResult<Option<T>> {
    let Some(value) = dict.get_item(key)? else {
        return Ok(None);
    };
    if value.is_instance_of::<PyBool>() || !value.is_instance_of::<PyInt>() {
        return Err(config_error(format!("{path}.{key} must be an integer")));
    }
    // An integer beyond `i128` fails to extract and is out of range too.
    let converted = value.extract::<i128>().ok().and_then(|v| v.try_into().ok());
    converted.map(Some).ok_or_else(|| {
        config_error(format!(
            "{path}.{key} must be in {}..={}, got {value}",
            T::MIN,
            T::MAX
        ))
    })
}

/// The number at `key` as `f32`, or `None` when the key is absent. A value
/// of another type, or beyond the `f32` range, is a `ConfigError` naming
/// the key.
pub(crate) fn extract_float(
    dict: &Bound<'_, PyDict>,
    key: &str,
    path: &str,
) -> PyResult<Option<f32>> {
    let Some(value) = dict.get_item(key)? else {
        return Ok(None);
    };
    let path = format!("{path}.{key}");
    if value.is_instance_of::<PyBool>()
        || !(value.is_instance_of::<PyFloat>() || value.is_instance_of::<PyInt>())
    {
        return Err(config_error(format!("{path} must be a number")));
    }
    to_f32(&value, &path).map(Some)
}

/// Convert a Python number to `f32`; `path` names the field in errors.
pub(crate) fn to_f32(value: &Bound<'_, PyAny>, path: &str) -> PyResult<f32> {
    let out_of_range = || config_error(format!("{path} is out of range: {value}"));
    let wide = value.extract::<f64>().map_err(|e| {
        if e.is_instance_of::<PyOverflowError>(value.py()) {
            out_of_range()
        } else {
            config_error(format!("{path} must be a number"))
        }
    })?;
    let narrow = wide as f32;
    if wide.is_finite() && !narrow.is_finite() {
        return Err(out_of_range());
    }
    Ok(narrow)
}

pub(crate) fn extract_string(
    dict: &Bound<'_, PyDict>,
    key: &str,
    path: &str,
) -> PyResult<Option<String>> {
    let Some(value) = dict.get_item(key)? else {
        return Ok(None);
    };
    if !value.is_instance_of::<PyString>() {
        return Err(config_error(format!("{path}.{key} must be a string")));
    }
    Ok(Some(value.extract::<String>()?))
}

// ---------------------------------------------------------------------------
// Enums.
// ---------------------------------------------------------------------------

/// Error for a core variant these bindings do not know (the library is
/// newer than the bindings). Never mapped silently to another variant.
pub(crate) fn unknown_variant(kind: &str, value: &dyn std::fmt::Debug) -> PyErr {
    PyRuntimeError::new_err(format!(
        "unsupported {kind} {value:?}: not known to these chess_corners bindings"
    ))
}

/// A Python enum mirroring a core enum, with its config-string form.
///
/// Each variant is listed once as `(Python variant, Python name, core
/// variant, config string)`; the macro derives every conversion from that
/// list: Python → core (`From`), core → Python (`from_rs`), core → config
/// string (`config_str`) and config string → core (`parse`).
/// A core variant missing from the list is an error, never a default.
macro_rules! py_enum {
    (
        $(#[$attr:meta])*
        $name:ident, $rs:path,
        [$( ($variant:ident, $py_name:literal, $rs_variant:ident, $config:literal) ),+ $(,)?]
    ) => {
        $(#[$attr])*
        #[pyclass(eq, eq_int, module = "chess_corners", from_py_object)]
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum $name {
            $(
                #[pyo3(name = $py_name)]
                $variant,
            )+
        }

        impl From<$name> for $rs {
            fn from(v: $name) -> Self {
                match v {
                    $( $name::$variant => <$rs>::$rs_variant, )+
                }
            }
        }

        impl $name {
            /// The Python enum of a core value; an error for a core variant
            /// these bindings do not know.
            pub(crate) fn from_rs(v: $rs) -> PyResult<Self> {
                // The source enums are `#[non_exhaustive]`: the wildcard arm
                // catches variants added to the library after these bindings.
                #[allow(unreachable_patterns)]
                match v {
                    $( <$rs>::$rs_variant => Ok($name::$variant), )+
                    other => Err(unknown_variant(stringify!($name), &other)),
                }
            }

            /// The config (JSON / dict) string of a core value; an error for
            /// a core variant these bindings do not know.
            pub(crate) fn config_str(v: $rs) -> PyResult<&'static str> {
                Ok(match Self::from_rs(v)? {
                    $( $name::$variant => $config, )+
                })
            }

            /// Parse a config string; `path` names the field in errors.
            pub(crate) fn parse(value: &str, path: &str) -> PyResult<$rs> {
                parse_enum(value, path, &[$( ($config, <$rs>::$rs_variant), )+])
            }
        }
    };
}

py_enum!(
    /// ChESS detector sampling-ring choice.
    /// `CANONICAL` is the radius-5 ring of the paper; `BROAD` is the
    /// radius-10 ring. Deprecated: 3.0 keeps the canonical ring only.
    ChessRing,
    RsChessRing,
    [
        (Canonical, "CANONICAL", Canonical, "canonical"),
        (Broad, "BROAD", Broad, "broad"),
    ]
);

py_enum!(
    /// What the detector does with a corner the image refiner rejects
    /// or does not converge on. `DROP` *(default)* drops a rejected corner
    /// and keeps a non-converged one at its integer-grid fit;
    /// `KEEP_CENTER_OF_MASS` gives either the center-of-mass position.
    /// Ignored when no image refiner is set.
    OnRefinerReject,
    RsOnRefinerReject,
    [
        (Drop, "DROP", Drop, "drop"),
        (
            KeepCenterOfMass,
            "KEEP_CENTER_OF_MASS",
            KeepCenterOfMass,
            "keep_center_of_mass"
        ),
    ]
);

py_enum!(
    /// Orientation-fit method used to estimate the two grid axes at
    /// each detected corner.
    ///
    /// `RING_FIT` *(default)* — fits the parametric two-axis chessboard
    /// intensity model to the 16-sample ring via Gauss-Newton. Suitable for
    /// the full range of standard chessboard images.
    ///
    /// `DISK_FIT` — fits every pixel within 5.5 or 8 px of the corner. Handles
    /// overexposed squares, print gain, unknown blur and strong perspective,
    /// where `RING_FIT` is off by a few degrees. Several times the cost of
    /// `RING_FIT` per corner.
    OrientationMethod,
    RsOrientationMethod,
    [
        (RingFit, "RING_FIT", RingFit, "ring_fit"),
        (DiskFit, "DISK_FIT", DiskFit, "disk_fit"),
    ]
);

fn parse_enum<E>(value: &str, path: &str, allowed: &[(&str, E)]) -> PyResult<E>
where
    E: Copy,
{
    for (name, variant) in allowed {
        if *name == value {
            return Ok(*variant);
        }
    }
    let allowed_str = allowed
        .iter()
        .map(|(n, _)| *n)
        .collect::<Vec<_>>()
        .join(", ");
    Err(config_error(format!(
        "{path} must be one of: {allowed_str}"
    )))
}

// ---------------------------------------------------------------------------
// Shared json helpers.
// ---------------------------------------------------------------------------

pub(crate) fn json_dumps(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    indent: Option<i64>,
    sort_keys: bool,
) -> PyResult<String> {
    let json = py.import("json")?;
    let kwargs = PyDict::new(py);
    if let Some(i) = indent {
        kwargs.set_item("indent", i)?;
    }
    kwargs.set_item("sort_keys", sort_keys)?;
    let result = json.call_method("dumps", (obj,), Some(&kwargs))?;
    result.extract::<String>()
}

pub(crate) fn json_loads<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyAny>> {
    let json = py.import("json")?;
    json.call_method1("loads", (text,))
}
