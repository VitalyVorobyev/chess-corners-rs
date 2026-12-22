"""Type stubs for the chess_corners public surface.

These stubs mirror the runtime classes exposed by the compiled
``_native`` extension. Every public surface class lists its
attributes, classmethod factories, and serialization helpers so IDEs
and type checkers can offer accurate autocompletion.
"""

from __future__ import annotations

from enum import Enum
from os import PathLike
from typing import Any, Optional, TextIO, Union

import numpy as np

class ConfigError(ValueError): ...

# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class ChessRing(Enum):
    CANONICAL = ...
    BROAD = ...

class OnRefinerReject(Enum):
    DROP = ...
    KEEP_CENTER_OF_MASS = ...

class PeakFitMode(Enum):
    PARABOLIC = ...
    GAUSSIAN = ...

class OrientationMethod(Enum):
    RING_FIT = ...
    DISK_FIT = ...

class Uncertainty:
    """Which position uncertainty each corner reports, and the image noise
    level behind it. An immutable value, compared by value.

    ``Uncertainty.off()`` (the default) reports no covariance and makes no
    noise estimate. ``Uncertainty.propagated(noise_sigma=None)`` propagates
    image noise through the localizer and adds its systematic error,
    including a per-localizer floor measured on real images that usually
    dominates the covariance there. ``noise_sigma`` is the known image noise
    in gray levels (rounding included); ``None`` estimates it from each
    image. A negative or non-finite ``noise_sigma`` is rejected when the
    ``Detector`` is built."""

    @classmethod
    def off(cls) -> "Uncertainty": ...
    @classmethod
    def propagated(cls, noise_sigma: float | None = None) -> "Uncertainty": ...
    @property
    def kind(self) -> str:
        """``"off"`` or ``"propagated"``."""
        ...
    @property
    def noise_sigma(self) -> float | None:
        """The known noise σ in gray levels, or ``None`` when it is
        estimated per image (or the variant is ``off``)."""
        ...
    def to_dict(self) -> dict[str, Any]:
        """``{"off": None}``, ``{"propagated": {"noise": "estimate"}}`` or
        ``{"propagated": {"noise": {"known": sigma}}}``."""
        ...
    @classmethod
    def from_dict(cls, data: dict[str, Any] | str) -> "Uncertainty":
        """Parse a :meth:`to_dict` value or the bare string ``"off"``. Any
        other shape raises :class:`ConfigError`."""
        ...
    def __eq__(self, other: object) -> bool: ...
    def __repr__(self) -> str: ...

# ---------------------------------------------------------------------------
# Leaf tuning configs
# ---------------------------------------------------------------------------

class CenterOfMassConfig:
    radius: int
    def __init__(self) -> None: ...
    def to_dict(self) -> dict[str, Any]: ...
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CenterOfMassConfig": ...
    def to_json(self, *, indent: int | None = ..., sort_keys: bool = ...) -> str: ...
    @classmethod
    def from_json(cls, text: str) -> "CenterOfMassConfig": ...
    def pretty(self, *, indent: int = ..., sort_keys: bool = ...) -> str: ...
    def print(self, *, file: TextIO | None = ..., indent: int = ..., sort_keys: bool = ...) -> None: ...

class SaddlePointConfig:
    radius: int
    det_margin: float
    max_offset: float
    min_abs_det: float
    def __init__(self) -> None: ...
    def to_dict(self) -> dict[str, Any]: ...
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SaddlePointConfig": ...
    def to_json(self, *, indent: int | None = ..., sort_keys: bool = ...) -> str: ...
    @classmethod
    def from_json(cls, text: str) -> "SaddlePointConfig": ...
    def pretty(self, *, indent: int = ..., sort_keys: bool = ...) -> str: ...
    def print(self, *, file: TextIO | None = ..., indent: int = ..., sort_keys: bool = ...) -> None: ...

# ---------------------------------------------------------------------------
# DetectionParams (shared NMS / clustering knobs)
# ---------------------------------------------------------------------------

class DetectionParams:
    nms_radius: int
    min_cluster_size: int
    def __init__(self) -> None: ...
    def to_dict(self) -> dict[str, Any]: ...
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DetectionParams": ...
    def to_json(self, *, indent: int | None = ..., sort_keys: bool = ...) -> str: ...
    @classmethod
    def from_json(cls, text: str) -> "DetectionParams": ...
    def pretty(self, *, indent: int = ..., sort_keys: bool = ...) -> str: ...
    def print(self, *, file: TextIO | None = ..., indent: int = ..., sort_keys: bool = ...) -> None: ...

# ---------------------------------------------------------------------------
# MultiscaleConfig (tagged class)
# ---------------------------------------------------------------------------

class MultiscaleConfig:
    kind: str
    # Pyramid-only fields raise AttributeError on the single_scale variant.
    levels: int
    min_size: int
    refinement_radius: int
    def __init__(self) -> None: ...
    @classmethod
    def single_scale(cls) -> "MultiscaleConfig": ...
    @classmethod
    def pyramid_default(cls) -> "MultiscaleConfig":
        """``pyramid()`` with every argument at its default."""
        ...
    @classmethod
    def pyramid(
        cls, *, levels: int = ..., min_size: int = ..., refinement_radius: int = ...
    ) -> "MultiscaleConfig": ...
    def to_dict(self) -> dict[str, Any]: ...
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MultiscaleConfig": ...
    def to_json(self, *, indent: int | None = ..., sort_keys: bool = ...) -> str: ...
    @classmethod
    def from_json(cls, text: str) -> "MultiscaleConfig": ...
    def pretty(self, *, indent: int = ..., sort_keys: bool = ...) -> str: ...
    def print(self, *, file: TextIO | None = ..., indent: int = ..., sort_keys: bool = ...) -> None: ...

# ---------------------------------------------------------------------------
# UpscaleConfig (tagged class)
# ---------------------------------------------------------------------------

class UpscaleConfig:
    kind: str
    # `factor` raises AttributeError on the disabled variant.
    factor: int
    def __init__(self) -> None: ...
    @classmethod
    def disabled(cls) -> "UpscaleConfig": ...
    @classmethod
    def fixed(cls, factor: int) -> "UpscaleConfig": ...
    def to_dict(self) -> dict[str, Any]: ...
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "UpscaleConfig": ...
    def to_json(self, *, indent: int | None = ..., sort_keys: bool = ...) -> str: ...
    @classmethod
    def from_json(cls, text: str) -> "UpscaleConfig": ...
    def pretty(self, *, indent: int = ..., sort_keys: bool = ...) -> str: ...
    def print(self, *, file: TextIO | None = ..., indent: int = ..., sort_keys: bool = ...) -> None: ...

# ---------------------------------------------------------------------------
# Image refiner (immutable tagged value)
# ---------------------------------------------------------------------------

class ImageRefiner:
    """Subpixel refinement of each corner on the input image, replacing the
    detector's own localizer. An immutable value, compared by value.

    On the ChESS detector it replaces the center of mass, starts from the
    integer peak and drops corners it rejects. On the Radon detector it
    starts from the peak fit and keeps the peak fit where it does not
    converge. The saddle-point refiner reports a position covariance."""

    @classmethod
    def saddle_point(cls, cfg: SaddlePointConfig | None = None) -> "ImageRefiner": ...
    @property
    def kind(self) -> str:
        """``"saddle_point"``."""
        ...
    @property
    def payload(self) -> SaddlePointConfig:
        """A fresh ``SaddlePointConfig`` copy."""
        ...
    def to_dict(self) -> dict[str, Any]:
        """``{"saddle_point": {...}}``."""
        ...
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ImageRefiner":
        """Parse a :meth:`to_dict` value. Any other shape raises
        :class:`ConfigError`."""
        ...
    def __eq__(self, other: object) -> bool: ...

# ---------------------------------------------------------------------------
# Per-strategy configs
# ---------------------------------------------------------------------------

class ChessConfig:
    ring: ChessRing
    center_of_mass: CenterOfMassConfig
    on_refiner_reject: OnRefinerReject
    def __init__(self) -> None: ...
    def to_dict(self) -> dict[str, Any]: ...
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ChessConfig": ...
    def to_json(self, *, indent: int | None = ..., sort_keys: bool = ...) -> str: ...
    @classmethod
    def from_json(cls, text: str) -> "ChessConfig": ...
    def pretty(self, *, indent: int = ..., sort_keys: bool = ...) -> str: ...
    def print(self, *, file: TextIO | None = ..., indent: int = ..., sort_keys: bool = ...) -> None: ...

class RadonConfig:
    ray_radius: int
    image_upsample: int
    response_blur_radius: int
    peak_fit: PeakFitMode
    def __init__(self) -> None: ...
    def to_dict(self) -> dict[str, Any]: ...
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RadonConfig": ...
    def to_json(self, *, indent: int | None = ..., sort_keys: bool = ...) -> str: ...
    @classmethod
    def from_json(cls, text: str) -> "RadonConfig": ...
    def pretty(self, *, indent: int = ..., sort_keys: bool = ...) -> str: ...
    def print(self, *, file: TextIO | None = ..., indent: int = ..., sort_keys: bool = ...) -> None: ...

# ---------------------------------------------------------------------------
# Strategy dispatch
# ---------------------------------------------------------------------------

class DetectionStrategy:
    kind: str
    chess: ChessConfig | None
    radon: RadonConfig | None
    def __init__(self) -> None: ...
    @classmethod
    def from_chess(cls, strategy: ChessConfig) -> "DetectionStrategy": ...
    @classmethod
    def from_radon(cls, strategy: RadonConfig) -> "DetectionStrategy": ...
    def to_dict(self) -> dict[str, Any]: ...
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DetectionStrategy": ...
    def to_json(self, *, indent: int | None = ..., sort_keys: bool = ...) -> str: ...
    @classmethod
    def from_json(cls, text: str) -> "DetectionStrategy": ...
    def pretty(self, *, indent: int = ..., sort_keys: bool = ...) -> str: ...
    def print(self, *, file: TextIO | None = ..., indent: int = ..., sort_keys: bool = ...) -> None: ...

# ---------------------------------------------------------------------------
# Top-level detector config
# ---------------------------------------------------------------------------

class DetectorConfig:
    strategy: DetectionStrategy
    threshold: float
    detection: DetectionParams
    multiscale: MultiscaleConfig
    upscale: UpscaleConfig
    orientation_method: Optional[OrientationMethod]
    merge_radius: float
    uncertainty: Uncertainty
    refiner: Optional[ImageRefiner]
    def __init__(self) -> None:
        """The default configuration, :meth:`balanced`."""
        ...
    @classmethod
    def fast(cls) -> "DetectorConfig":
        """ChESS seeded at half resolution: the fastest level, for squares of
        about 14 px and up.

        It finds at least 99% of the corners of synthetic chessboards with
        squares of 14 px or more, sharp or under Gaussian blur of σ 1.5 px.
        ChArUco boards need larger squares: on real ones it finds 98%, 82%,
        5% and 3% of the corners at squares of 87, 43, 22 and 11 px, so use
        :meth:`balanced` for ChArUco squares below about 80 px. The
        position error is about 0.014 px RMS per axis on sharp images and
        0.025 px under that blur. The detector scans a quarter of the pixels,
        plus a small window around each corner."""
        ...
    @classmethod
    def balanced(cls) -> "DetectorConfig":
        """ChESS at full resolution: the default level, for squares of about
        7 px and up.

        It finds at least 99% of the corners of synthetic chessboards with
        squares of 7 px or more, sharp or under Gaussian blur of σ 1.5 px.
        ChArUco boards need larger squares: on real ones it finds 99%, 100%,
        82% and 3% of the corners at squares of 87, 43, 22 and 11 px. The
        position error is about 0.014 px RMS per axis on sharp images and
        0.025 px under that blur. The detector scans every pixel once."""
        ...
    @classmethod
    def thorough(cls) -> "DetectorConfig":
        """ChESS at double resolution: the slowest level, for squares of about
        5 px and up.

        It finds at least 99% of the corners of synthetic chessboards with
        squares of 5 px or more, sharp or under Gaussian blur of σ 1.5 px.
        ChArUco boards need larger squares: on real ones it finds 96%, 100%,
        100% and 80% of the corners at squares of 87, 43, 22 and 11 px. The
        position error is about 0.014 px RMS per axis on sharp images and
        0.035 px under that blur: the extra work finds smaller squares, not
        better positions. The detector processes 4 times the pixels of
        :meth:`balanced`."""
        ...
    @classmethod
    def chess(cls) -> "DetectorConfig":
        """The ChESS detector alone: single-scale, with no image refiner."""
        ...
    @classmethod
    def chess_multiscale(cls) -> "DetectorConfig":
        """Three-level coarse-to-fine ChESS preset without an image refiner.

        .. deprecated:: 2.2.0
            Use :meth:`balanced`, or :meth:`fast` for chessboards with
            squares of 14 px or more. To keep this exact config, use
            ``chess().with_multiscale(MultiscaleConfig.pyramid_default())``.
            Raises a ``DeprecationWarning``."""
        ...
    @classmethod
    def radon(cls) -> "DetectorConfig":
        """Whole-image Radon detector preset, with the saddle-point refiner at
        its default radius."""
        ...
    @classmethod
    def radon_multiscale(cls) -> "DetectorConfig":
        """Two-level coarse-to-fine Radon preset, with the saddle-point refiner
        at its default radius."""
        ...
    def with_threshold(self, threshold: float) -> "DetectorConfig": ...
    def with_multiscale(self, multiscale: MultiscaleConfig) -> "DetectorConfig": ...
    def with_upscale(self, upscale: UpscaleConfig) -> "DetectorConfig": ...
    def with_orientation_method(self, method: OrientationMethod) -> "DetectorConfig": ...
    def without_orientation(self) -> "DetectorConfig": ...
    def with_merge_radius(self, radius: float) -> "DetectorConfig": ...
    def with_uncertainty(self, uncertainty: Uncertainty) -> "DetectorConfig": ...
    def with_refiner(self, refiner: ImageRefiner) -> "DetectorConfig": ...
    def without_refiner(self) -> "DetectorConfig": ...
    def with_chess(self, **kwargs: Any) -> "DetectorConfig": ...
    def with_radon(self, **kwargs: Any) -> "DetectorConfig": ...
    def with_detection(self, **kwargs: Any) -> "DetectorConfig": ...
    def to_dict(self) -> dict[str, Any]: ...
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DetectorConfig": ...
    def to_json(self, *, indent: int | None = ..., sort_keys: bool = ...) -> str: ...
    @classmethod
    def from_json(cls, text: str) -> "DetectorConfig": ...
    @classmethod
    def from_json_file(
        cls, path: Union[str, PathLike[str]]
    ) -> "DetectorConfig": ...
    def pretty(self, *, indent: int = ..., sort_keys: bool = ...) -> str: ...
    def print(self, *, file: TextIO | None = ..., indent: int = ..., sort_keys: bool = ...) -> None: ...

# ---------------------------------------------------------------------------
# Detections
# ---------------------------------------------------------------------------

class Detections:
    """Detected chessboard corners with per-corner response and optional orientation."""

    @property
    def xy(self) -> np.ndarray:
        """``(N, 2)`` float32 array of corner coordinates ``(x, y)`` in image pixels."""
        ...

    @property
    def response(self) -> np.ndarray:
        """``(N,)`` float32 array of per-corner response values."""
        ...

    @property
    def angles(self) -> np.ndarray | None:
        """``(N, 2)`` float32 array of axis angles (radians), or ``None`` when
        orientation estimation was disabled."""
        ...

    @property
    def fit_std_errors(self) -> np.ndarray | None:
        """``(N, 2)`` float32 array of the residual-based least-squares
        standard error of each axis fit, in radians, or ``None`` when
        orientation estimation was disabled. A fit-quality score for ranking
        and gating axes (larger means a less reliable axis), not a calibrated
        error bound; independent of the noise level and ``Uncertainty``."""
        ...

    @property
    def position_covariance(self) -> np.ndarray:
        """``(N, 2, 2)`` float32 array of per-corner position covariance in px²
        (``[[xx, xy], [xy, yy]]``). Rows are ``NaN`` for corners without one:
        every localizer reports it under ``Uncertainty.propagated()``; none
        does under ``Uncertainty.off()`` (the default), and on upscaled input
        only an image refiner does. The covariance includes a
        per-localizer floor measured on real images that usually dominates
        it there; weighting by it has not been shown to beat uniform
        weighting on real data."""
        ...

    @property
    def noise_sigma(self) -> float | None:
        """Image noise σ in gray levels that ``position_covariance`` was
        computed with: the known ``noise_sigma`` of
        ``Uncertainty.propagated(...)``, otherwise the per-image estimate
        (what ``estimate_noise_sigma`` returns for the same image). ``None``
        when no corner has a covariance (``Uncertainty.off()``, the default;
        upscaled input without an image refiner) or the estimate declined."""
        ...

    def __len__(self) -> int: ...
    def __repr__(self) -> str: ...

# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------

class Detector:
    def __init__(self, cfg: DetectorConfig | None = ...) -> None: ...
    def detect(self, image: np.ndarray) -> Detections: ...
    def config(self) -> DetectorConfig: ...
    def apply_config(self, cfg: DetectorConfig | None) -> None: ...
    def chess_response(self, image: np.ndarray) -> np.ndarray:
        """Return the intermediate dense ChESS response map.

        Opt-in diagnostic evidence for debugging and visualization —
        the per-pixel ChESS response computed internally — not part of
        the normal detection result returned by :meth:`detect`.
        """
        ...
    def radon_heatmap(self, image: np.ndarray) -> np.ndarray:
        """Return the intermediate dense Radon-response heatmap.

        Opt-in diagnostic evidence for debugging and visualization —
        the per-pixel Radon response computed internally — not part of
        the normal detection result returned by :meth:`detect`.
        """
        ...

def estimate_noise_sigma(image: np.ndarray) -> Optional[float]:
    """Standard deviation of the pixel noise of a ``(H, W)`` ``uint8`` image,
    in gray levels: the per-image estimate the detector uses for position
    covariances under ``Uncertainty.propagated()`` without a known
    ``noise_sigma``. ``None`` when
    the image is smaller than 4×4 or has too few structure-free areas."""
    ...

__all__: list[str]
