//! Native Python bindings for the chess-corners detector.
//!
//! Exposes a typed [`config::DetectorConfig`] mirroring the Rust
//! facade tree (strategy-typed `ChessConfig` / `RadonConfig`,
//! image refiner, tagged `MultiscaleConfig` / `UpscaleConfig`
//! classes) plus a [`Detector`] PyClass that wraps the facade's
//! reusable buffers.

mod config;
mod diagnostics;

use ::chess_corners as chess_corners_rs;
use numpy::{
    ndarray::{Array1, Array2, Array3},
    IntoPyArray, PyReadonlyArray2,
};
use pyo3::exceptions::{PyDeprecationWarning, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyModule};

use crate::config::{
    warn_deprecated, CenterOfMassConfig, ChessConfig, ChessRing, ConfigError, DetectionParams,
    DetectionStrategy, DetectorConfig, ImageRefiner, MultiscaleConfig, OnRefinerReject,
    OrientationMethod, PeakFitMode, RadonConfig, SaddlePointConfig, Uncertainty, UpscaleConfig,
};
use crate::diagnostics::{to_array, DetectionReport, SearchReport, SearchedResponse};

/// Run `f` on the pixels, width and height of `image`, a C-contiguous `uint8`
/// array of shape `(H, W)`, without the GIL.
fn with_image<T: Send>(
    image: &Bound<'_, PyAny>,
    f: impl FnOnce(&[u8], u32, u32) -> Result<T, chess_corners_rs::ChessError> + Send,
) -> PyResult<T> {
    let array = image
        .extract::<PyReadonlyArray2<u8>>()
        .map_err(|_| PyTypeError::new_err("image must be a uint8 numpy array of shape (H, W)"))?;
    let view = array.as_array();
    let pixels = view.as_slice().ok_or_else(|| {
        PyValueError::new_err("image must be a C-contiguous uint8 array of shape (H, W)")
    })?;
    let (height, width) = view.dim();
    let width =
        u32::try_from(width).map_err(|_| PyValueError::new_err("image width exceeds u32::MAX"))?;
    let height = u32::try_from(height)
        .map_err(|_| PyValueError::new_err("image height exceeds u32::MAX"))?;
    image
        .py()
        .detach(|| f(pixels, width, height))
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Detected chessboard corners with per-corner response and optional axis orientation.
///
/// Built by [`Detector::detect`]. Access coordinates via [`Self::xy`],
/// per-corner response via [`Self::response`], and axis orientations via
/// [`Self::angles`] and [`Self::fit_std_errors`]. Both are
/// `None` when orientation estimation was disabled for the run.
/// [`Self::position_covariance`] holds each corner's 2×2 position
/// covariance and [`Self::noise_sigma`] the image noise level behind it.
#[pyclass(module = "chess_corners")]
pub struct Detections {
    n: usize,
    orientation_on: bool,
    xy: Py<PyAny>,
    response: Py<PyAny>,
    angles: Option<Py<PyAny>>,
    fit_std_errors: Option<Py<PyAny>>,
    position_covariance: Py<PyAny>,
    noise_sigma: Option<f32>,
}

#[pymethods]
impl Detections {
    /// `(N, 2)` float32 array of corner coordinates `(x, y)` in image pixels.
    #[getter]
    fn xy(&self, py: Python<'_>) -> Py<PyAny> {
        self.xy.clone_ref(py)
    }

    /// `(N,)` float32 array of per-corner response values.
    #[getter]
    fn response(&self, py: Python<'_>) -> Py<PyAny> {
        self.response.clone_ref(py)
    }

    /// `(N, 2)` float32 array of axis angles (radians) when orientation
    /// estimation is enabled, `None` otherwise.
    #[getter]
    fn angles(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.angles.as_ref().map(|a| a.clone_ref(py))
    }

    /// `(N, 2)` float32 array of the residual-based least-squares standard
    /// error of each axis fit, in radians, when orientation estimation is
    /// enabled, `None` otherwise. A fit-quality score for ranking and gating
    /// axes (larger means a less reliable axis), not a calibrated error
    /// bound; independent of the noise level and `Uncertainty`.
    #[getter]
    fn fit_std_errors(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.fit_std_errors.as_ref().map(|s| s.clone_ref(py))
    }

    /// `(N, 2, 2)` float32 array of per-corner position covariance in px²
    /// (`[[xx, xy], [xy, yy]]`). Rows are `NaN` for corners without one:
    /// every localizer reports it under `Uncertainty.propagated()`; none
    /// does under `Uncertainty.off()` (the default), and on upscaled input
    /// only an image refiner does.
    ///
    /// Deprecated, see `Uncertainty`. Reading it raises a
    /// `DeprecationWarning`.
    #[getter]
    fn position_covariance(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        warn_deprecated(py)?;
        Ok(self.position_covariance.clone_ref(py))
    }

    /// Image noise σ in gray levels that `position_covariance` was computed
    /// with: the known `noise_sigma` of `Uncertainty.propagated(...)`, or
    /// the per-image estimate (what `estimate_noise_sigma` returns for the
    /// same image). `None` when no corner has a covariance (`Uncertainty.off()`,
    /// the default; upscaled input without an image refiner) or the estimate
    /// declined.
    ///
    /// Deprecated, see `Uncertainty`. Reading it raises a
    /// `DeprecationWarning`.
    #[getter]
    fn noise_sigma(&self, py: Python<'_>) -> PyResult<Option<f32>> {
        warn_deprecated(py)?;
        Ok(self.noise_sigma)
    }

    fn __len__(&self) -> usize {
        self.n
    }

    fn __repr__(&self) -> String {
        let orient = if self.orientation_on { "on" } else { "off" };
        format!("Detections(n={}, orientation={})", self.n, orient)
    }
}

#[allow(deprecated)]
fn build_detections(
    py: Python<'_>,
    mut corners: Vec<chess_corners_rs::CornerDescriptor>,
    noise_sigma: Option<f32>,
) -> PyResult<Detections> {
    corners.sort_by(|a, b| {
        b.response
            .total_cmp(&a.response)
            .then_with(|| a.x.total_cmp(&b.x))
            .then_with(|| a.y.total_cmp(&b.y))
    });

    let n = corners.len();
    // Orientation is a global config: either all corners have axes or none do.
    // Empty result → treat as orientation-on with (0, 2) arrays.
    let orientation_on = n == 0 || corners[0].axes.is_some();

    let mut xy_data = Vec::with_capacity(n * 2);
    let mut resp_data = Vec::with_capacity(n);
    let mut cov_data = Vec::with_capacity(n * 4);
    let mut angles_data = if orientation_on {
        Vec::with_capacity(n * 2)
    } else {
        Vec::new()
    };
    let mut std_errors_data = if orientation_on {
        Vec::with_capacity(n * 2)
    } else {
        Vec::new()
    };

    for corner in corners {
        xy_data.push(corner.x);
        xy_data.push(corner.y);
        resp_data.push(corner.response);
        match corner.position_covariance {
            Some(c) => cov_data.extend_from_slice(&[c.xx, c.xy, c.xy, c.yy]),
            None => cov_data.extend_from_slice(&[f32::NAN; 4]),
        }
        if orientation_on {
            match corner.axes {
                Some(axes) => {
                    angles_data.push(axes[0].angle);
                    angles_data.push(axes[1].angle);
                    std_errors_data.push(axes[0].fit_std_error);
                    std_errors_data.push(axes[1].fit_std_error);
                }
                None => {
                    // Guard: orientation is global so this branch is unreachable
                    // in well-formed output, but NaN is safer than panicking.
                    angles_data.extend_from_slice(&[f32::NAN; 2]);
                    std_errors_data.extend_from_slice(&[f32::NAN; 2]);
                }
            }
        }
    }

    let xy = Array2::from_shape_vec((n, 2), xy_data)
        .map_err(|e| PyValueError::new_err(format!("xy array: {e}")))?
        .into_pyarray(py)
        .into_any()
        .unbind();

    let response = Array1::from_vec(resp_data)
        .into_pyarray(py)
        .into_any()
        .unbind();

    let (angles, fit_std_errors) = if orientation_on {
        let a = Array2::from_shape_vec((n, 2), angles_data)
            .map_err(|e| PyValueError::new_err(format!("angles array: {e}")))?
            .into_pyarray(py)
            .into_any()
            .unbind();
        let s = Array2::from_shape_vec((n, 2), std_errors_data)
            .map_err(|e| PyValueError::new_err(format!("fit_std_errors array: {e}")))?
            .into_pyarray(py)
            .into_any()
            .unbind();
        (Some(a), Some(s))
    } else {
        (None, None)
    };

    let position_covariance = Array3::from_shape_vec((n, 2, 2), cov_data)
        .map_err(|e| PyValueError::new_err(format!("position_covariance array: {e}")))?
        .into_pyarray(py)
        .into_any()
        .unbind();

    Ok(Detections {
        n,
        orientation_on,
        xy,
        response,
        angles,
        fit_std_errors,
        position_covariance,
        noise_sigma,
    })
}

/// Resolve the optional `cfg` argument into a Rust facade `DetectorConfig`.
/// Accepts a typed [`DetectorConfig`] or `None` (uses defaults). Any other
/// type raises `TypeError`.
fn resolve_config(
    py: Python<'_>,
    cfg: Option<&Bound<'_, PyAny>>,
) -> PyResult<chess_corners_rs::DetectorConfig> {
    let Some(cfg) = cfg else {
        return Ok(chess_corners_rs::DetectorConfig::default());
    };
    if cfg.is_none() {
        return Ok(chess_corners_rs::DetectorConfig::default());
    }
    if let Ok(typed) = cfg.cast::<DetectorConfig>() {
        return Ok(typed.borrow().to_inner(py));
    }
    Err(PyTypeError::new_err("cfg must be a DetectorConfig"))
}

/// Parse the `roi` argument, `(x0, y0, x1, y1)`.
fn extract_roi(roi: &Bound<'_, PyAny>) -> PyResult<chess_corners_rs::Roi> {
    let bounds: [i64; 4] = roi
        .extract()
        .map_err(|_| PyTypeError::new_err("roi must be four integers (x0, y0, x1, y1)"))?;
    bounds
        .map(usize::try_from)
        .into_iter()
        .collect::<Result<Vec<_>, _>>()
        .ok()
        .and_then(|b| chess_corners_rs::Roi::new(b[0], b[1], b[2], b[3]))
        .ok_or_else(|| {
            let [x0, y0, x1, y1] = bounds;
            PyValueError::new_err(format!(
                "roi must satisfy 0 <= x0 < x1 and 0 <= y0 < y1, got ({x0}, {y0}, {x1}, {y1})"
            ))
        })
}

/// Stateful chessboard-corner detector with reusable scratch buffers.
///
/// Mirrors the Rust [`chess_corners::Detector`]. Build once, then call
/// [`Self::detect`] in a loop to amortise pyramid / upscale buffer
/// allocations across frames.
#[pyclass]
pub struct Detector {
    inner: chess_corners_rs::Detector,
}

#[pymethods]
impl Detector {
    /// Build a detector. `cfg` may be `None` (use defaults) or a
    /// typed [`DetectorConfig`]. Raises `ConfigError` (a `ValueError`) if
    /// the config is invalid.
    #[new]
    #[pyo3(signature = (cfg=None))]
    fn new(py: Python<'_>, cfg: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let cfg = resolve_config(py, cfg)?;
        let inner = chess_corners_rs::Detector::new(cfg)
            .map_err(|e| ConfigError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }

    /// Detect chessboard corners in `image`. Returns a [`Detections`] object
    /// with named array fields. `image` must be a C-contiguous `uint8` array
    /// of shape `(H, W)`.
    ///
    /// `roi=(x0, y0, x1, y1)`, four integers, searches only that part of the
    /// image: the result has the corners with `x0 <= x < x1` and
    /// `y0 <= y < y1` that the whole image gives, in full-image coordinates.
    /// Radon's threshold is a fraction of the strongest response, so without
    /// the strongest corner an ROI can add weaker ones. The part of the ROI
    /// outside the image is ignored. Raises `ValueError` unless
    /// `0 <= x0 < x1` and `0 <= y0 < y1`.
    #[pyo3(signature = (image, roi=None))]
    #[allow(deprecated)]
    fn detect(
        &mut self,
        py: Python<'_>,
        image: &Bound<'_, PyAny>,
        roi: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Detections> {
        let roi = roi.map(extract_roi).transpose()?;
        let corners = with_image(image, |img, w, h| match roi {
            Some(roi) => self.inner.detect_u8_roi(img, w, h, roi),
            None => self.inner.detect_u8(img, w, h),
        })?;
        build_detections(py, corners, self.inner.last_noise_sigma())
    }

    /// Return a snapshot of the current detector configuration.
    ///
    /// The returned [`DetectorConfig`] is an independent copy — mutating it
    /// does not affect the live detector. Pass it back to
    /// [`Self::apply_config`] after editing.
    fn config(&self, py: Python<'_>) -> PyResult<DetectorConfig> {
        DetectorConfig::from_rs(py, *self.inner.config())
    }

    /// Replace the detector configuration.
    ///
    /// Equivalent to `Detector(cfg)` but reuses the existing pyramid and
    /// upscale scratch buffers (they are resized lazily on the next
    /// [`Self::detect`] call). Raises `ConfigError` (a `ValueError`) if the
    /// config is invalid; the detector then keeps its current one.
    fn apply_config(&mut self, py: Python<'_>, cfg: &Bound<'_, PyAny>) -> PyResult<()> {
        let cfg = resolve_config(py, Some(cfg))?;
        self.inner
            .set_config(cfg)
            .map_err(|e| ConfigError::new_err(e.to_string()))
    }

    /// Detect corners in `image` and return a [`DetectionReport`]: how many
    /// candidates there were, and how many each stage dropped.
    fn detection_report(&self, image: &Bound<'_, PyAny>) -> PyResult<DetectionReport> {
        with_image(image, |img, w, h| {
            self.inner.diagnostics().report_u8(img, w, h)
        })
        .map(DetectionReport)
    }

    /// The response map the detector searches in `image`, as a
    /// [`SearchedResponse`].
    fn response_map(&self, py: Python<'_>, image: &Bound<'_, PyAny>) -> PyResult<SearchedResponse> {
        let response = with_image(image, |img, w, h| {
            self.inner.diagnostics().response_map_u8(img, w, h)
        })?;
        Ok(SearchedResponse::new(py, response))
    }

    /// Deprecated: use `response_map()`. The ChESS response at input
    /// resolution, whatever the config searches.
    #[pyo3(warn(
        message = "Detector.chess_response() is deprecated: use Detector.response_map(), the map \
                   the detector searches",
        category = PyDeprecationWarning
    ))]
    #[allow(deprecated)]
    fn chess_response(&self, py: Python<'_>, image: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let map = with_image(image, |img, w, h| {
            self.inner.diagnostics().chess_response_u8(img, w, h)
        })?;
        Ok(to_array(&map).into_pyarray(py).into_any().unbind())
    }

    /// Deprecated: use `response_map()`. The Radon response, whatever the
    /// strategy and pyramid of the config.
    #[pyo3(warn(
        message = "Detector.radon_heatmap() is deprecated: use Detector.response_map(), the map \
                   the detector searches",
        category = PyDeprecationWarning
    ))]
    #[allow(deprecated)]
    fn radon_heatmap(&self, py: Python<'_>, image: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let map = with_image(image, |img, w, h| {
            self.inner.diagnostics().radon_heatmap_u8(img, w, h)
        })?;
        Ok(to_array(&map).into_pyarray(py).into_any().unbind())
    }
}

/// Estimate the standard deviation of the pixel noise of `image`, in gray
/// levels: the per-image estimate the detector uses to express position
/// covariances under `Uncertainty.propagated()` without a known
/// `noise_sigma`. `image` must
/// be a C-contiguous `uint8` array of shape `(H, W)`. Returns `None` when
/// the image is smaller than 4×4 or has too few structure-free areas.
///
/// Deprecated: it serves only the position covariance. Raises a
/// `DeprecationWarning`.
#[pyfunction]
#[allow(deprecated)]
fn estimate_noise_sigma(py: Python<'_>, image: &Bound<'_, PyAny>) -> PyResult<Option<f32>> {
    warn_deprecated(py)?;
    with_image(image, chess_corners_rs::estimate_noise_sigma_u8)
}

#[pymodule(name = "_native")]
fn native_module(py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("ConfigError", py.get_type::<ConfigError>())?;

    m.add_class::<Detections>()?;
    m.add_class::<DetectionReport>()?;
    m.add_class::<SearchReport>()?;
    m.add_class::<SearchedResponse>()?;
    m.add_class::<ChessRing>()?;
    m.add_class::<OnRefinerReject>()?;
    m.add_class::<PeakFitMode>()?;
    m.add_class::<OrientationMethod>()?;
    m.add_class::<Uncertainty>()?;

    m.add_class::<CenterOfMassConfig>()?;
    m.add_class::<SaddlePointConfig>()?;
    m.add_class::<DetectionParams>()?;
    m.add_class::<MultiscaleConfig>()?;
    m.add_class::<UpscaleConfig>()?;
    m.add_class::<ImageRefiner>()?;
    m.add_class::<ChessConfig>()?;
    m.add_class::<RadonConfig>()?;
    m.add_class::<DetectionStrategy>()?;
    m.add_class::<DetectorConfig>()?;
    m.add_class::<Detector>()?;
    m.add_function(wrap_pyfunction!(estimate_noise_sigma, m)?)?;

    Ok(())
}
