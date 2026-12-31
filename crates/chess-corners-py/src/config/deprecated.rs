//! The `DeprecationWarning`s of the config classes, raised at the caller's line.

use std::ffi::CString;
use std::fmt::Display;

use pyo3::exceptions::PyDeprecationWarning;
use pyo3::prelude::*;

/// Where the book says what replaces the Radon detector.
const REPLACING_RADON: &str = "https://vitalyvorobyev.github.io/chess-corners-rs/book/part-02-using-the-detector.html#213-replacing-the-radon-detector";

pub(crate) fn warn(py: Python<'_>, message: &str) -> PyResult<()> {
    let message = CString::new(message)?;
    PyErr::warn(py, &py.get_type::<PyDeprecationWarning>(), &message, 1)
}

/// The Radon detector is used.
pub(crate) fn warn_radon(py: Python<'_>) -> PyResult<()> {
    warn(
        py,
        &format!(
            "the Radon detector is deprecated: use DetectorConfig.thorough(); {REPLACING_RADON} \
             says what to set for small squares"
        ),
    )
}

/// The setting `name`, which 3.0 fixes at `constant`, is read or set.
pub(crate) fn warn_constant(py: Python<'_>, name: &str, constant: impl Display) -> PyResult<()> {
    warn(
        py,
        &format!(
            "{name} is deprecated: 3.0 fixes it at {constant}; where another value finds more \
             corners on real images, it adds false ones, or another preset finds more"
        ),
    )
}

/// [`warn_constant`] for a parsed config, which may repeat the constants:
/// `to_dict()` writes every setting.
pub(crate) fn warn_unless_constant<T: PartialEq + Display>(
    py: Python<'_>,
    name: &str,
    value: T,
    constant: T,
) -> PyResult<()> {
    if value == constant {
        return Ok(());
    }
    warn_constant(py, name, constant)
}

/// The ChESS sampling ring is read or set.
pub(crate) fn warn_ring(py: Python<'_>) -> PyResult<()> {
    warn(
        py,
        "ring is deprecated: 3.0 keeps the canonical ring only; for blurred boards lower the \
         threshold instead",
    )
}
