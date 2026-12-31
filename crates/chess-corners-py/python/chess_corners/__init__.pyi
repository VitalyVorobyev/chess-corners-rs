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
from typing_extensions import deprecated  # every type checker ships it; not needed at runtime

class ConfigError(ValueError): ...

# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class ChessRing(Enum):
    """.. deprecated:: 2.4.0
        3.0 keeps ``CANONICAL`` only; for blurred boards lower the threshold
        instead."""

    CANONICAL = ...
    BROAD = ...

class OnRefinerReject(Enum):
    DROP = ...
    KEEP_CENTER_OF_MASS = ...

class PeakFitMode(Enum):
    """.. deprecated:: 2.4.0
        It serves only the deprecated Radon detector."""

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
    ``Detector`` is built.

    .. deprecated:: 2.3.0
        The position covariance does not tell accurate corners from
        inaccurate ones. Use one constant: the localization error of the
        saddle-point refiner is about 0.05 px per axis on real images.
        Reprojection residuals are larger; take their scale from your own
        fit. :meth:`propagated`, a config
        that contains it, and reading an ``uncertainty``,
        ``position_covariance`` or ``noise_sigma`` attribute raise a
        ``DeprecationWarning``."""

    @classmethod
    def off(cls) -> "Uncertainty": ...
    @classmethod
    @deprecated(
        "the position covariance does not tell accurate corners from inaccurate ones; "
        "use one constant: the localization error of the saddle-point refiner is about 0.05 px per axis on real images"
    )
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
    @deprecated("3.0 fixes it at 2: where another value finds more corners on real images, it adds false ones, or another preset finds more")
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
    @property
    @deprecated("3.0 fixes it at 0.001: where another value finds more corners on real images, it adds false ones, or another preset finds more")
    def det_margin(self) -> float: ...
    @det_margin.setter
    @deprecated("3.0 fixes it at 0.001: where another value finds more corners on real images, it adds false ones, or another preset finds more")
    def det_margin(self, value: float) -> None: ...
    @property
    @deprecated("3.0 fixes it at 1.5 px: where another value finds more corners on real images, it adds false ones, or another preset finds more")
    def max_offset(self) -> float: ...
    @max_offset.setter
    @deprecated("3.0 fixes it at 1.5 px: where another value finds more corners on real images, it adds false ones, or another preset finds more")
    def max_offset(self, value: float) -> None: ...
    @property
    @deprecated("3.0 fixes it at 0.0001: where another value finds more corners on real images, it adds false ones, or another preset finds more")
    def min_abs_det(self) -> float: ...
    @min_abs_det.setter
    @deprecated("3.0 fixes it at 0.0001: where another value finds more corners on real images, it adds false ones, or another preset finds more")
    def min_abs_det(self, value: float) -> None: ...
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
    @deprecated("3.0 fixes nms_radius and min_cluster_size at 2: where another value finds more corners on real images, it adds false ones, or another preset finds more")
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
    @property
    @deprecated("3.0 fixes it at 2: where another value finds more corners on real images, it adds false ones, or another preset finds more; for one level use MultiscaleConfig.single_scale()")
    def levels(self) -> int: ...
    @levels.setter
    @deprecated("3.0 fixes it at 2: where another value finds more corners on real images, it adds false ones, or another preset finds more; for one level use MultiscaleConfig.single_scale()")
    def levels(self, value: int) -> None: ...
    @property
    @deprecated("3.0 fixes it at 128: where another value finds more corners on real images, it adds false ones, or another preset finds more")
    def min_size(self) -> int: ...
    @min_size.setter
    @deprecated("3.0 fixes it at 128: where another value finds more corners on real images, it adds false ones, or another preset finds more")
    def min_size(self, value: int) -> None: ...
    @property
    @deprecated("3.0 fixes it at 3: where another value finds more corners on real images, it adds false ones, or another preset finds more")
    def refinement_radius(self) -> int: ...
    @refinement_radius.setter
    @deprecated("3.0 fixes it at 3: where another value finds more corners on real images, it adds false ones, or another preset finds more")
    def refinement_radius(self, value: int) -> None: ...
    def __init__(self) -> None: ...
    @classmethod
    def single_scale(cls) -> "MultiscaleConfig": ...
    @classmethod
    @deprecated("start from DetectorConfig.fast(), which searches a pyramid of two levels")
    def pyramid_default(cls) -> "MultiscaleConfig":
        """``pyramid()`` with every argument at its default."""
        ...
    @classmethod
    @deprecated("start from DetectorConfig.fast(), which searches a pyramid of two levels; for one level use single_scale()")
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
    integer peak and drops corners it rejects. On the deprecated Radon
    detector it starts from the peak fit and keeps the peak fit where it does
    not converge. The saddle-point refiner reports a position covariance."""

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
    @property
    @deprecated("3.0 keeps the canonical ring only; for blurred boards lower the threshold instead")
    def ring(self) -> ChessRing: ...
    @ring.setter
    @deprecated("3.0 keeps the canonical ring only; for blurred boards lower the threshold instead")
    def ring(self, value: ChessRing) -> None: ...
    @property
    @deprecated("3.0 fixes its radius at 2: where another value finds more corners on real images, it adds false ones, or another preset finds more")
    def center_of_mass(self) -> CenterOfMassConfig: ...
    @center_of_mass.setter
    @deprecated("3.0 fixes its radius at 2: where another value finds more corners on real images, it adds false ones, or another preset finds more")
    def center_of_mass(self, value: CenterOfMassConfig) -> None: ...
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
    """.. deprecated:: 2.4.0
        Use :meth:`DetectorConfig.thorough`. Creating one raises a
        ``DeprecationWarning``."""

    ray_radius: int
    image_upsample: int
    response_blur_radius: int
    peak_fit: PeakFitMode
    @deprecated("use DetectorConfig.thorough(); section 2.1.3 of the book says what to set for small squares")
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
    @property
    @deprecated("use DetectorConfig.thorough(); section 2.1.3 of the book says what to set for small squares")
    def radon(self) -> RadonConfig | None: ...
    def __init__(self) -> None: ...
    @classmethod
    def from_chess(cls, strategy: ChessConfig) -> "DetectionStrategy": ...
    @classmethod
    @deprecated("use DetectorConfig.thorough(); section 2.1.3 of the book says what to set for small squares")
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
    @property
    @deprecated("3.0 fixes nms_radius and min_cluster_size at 2: where another value finds more corners on real images, it adds false ones, or another preset finds more")
    def detection(self) -> DetectionParams: ...
    @detection.setter
    @deprecated("3.0 fixes nms_radius and min_cluster_size at 2: where another value finds more corners on real images, it adds false ones, or another preset finds more")
    def detection(self, value: DetectionParams) -> None: ...
    multiscale: MultiscaleConfig
    upscale: UpscaleConfig
    orientation_method: Optional[OrientationMethod]
    @property
    @deprecated("3.0 fixes it at 3 px: where another value finds more corners on real images, it adds false ones, or another preset finds more")
    def merge_radius(self) -> float: ...
    @merge_radius.setter
    @deprecated("3.0 fixes it at 3 px: where another value finds more corners on real images, it adds false ones, or another preset finds more")
    def merge_radius(self, value: float) -> None: ...
    @property
    @deprecated(
        "the position covariance does not tell accurate corners from inaccurate ones; "
        "use one constant: the localization error of the saddle-point refiner is about 0.05 px per axis on real images"
    )
    def uncertainty(self) -> Uncertainty: ...
    @uncertainty.setter
    def uncertainty(self, value: Uncertainty) -> None: ...
    refiner: Optional[ImageRefiner]
    def __init__(self) -> None:
        """The default configuration, :meth:`balanced`."""
        ...
    @classmethod
    def fast(cls) -> "DetectorConfig":
        """ChESS seeded at half resolution: the fastest level on large
        images, for chessboard squares of 14 px and more, ChArUco squares of
        80 px and more. See
        https://vitalyvorobyev.github.io/chess-corners-rs/book/part-02-using-the-detector.html#21-which-config-do-i-need"""
        ...
    @classmethod
    def balanced(cls) -> "DetectorConfig":
        """ChESS at full resolution: the default level, for chessboard squares
        of 7 px and more, PuzzleBoard squares of 20 px and more, ChArUco
        squares of 40 px and more."""
        ...
    @classmethod
    def thorough(cls) -> "DetectorConfig":
        """ChESS at double resolution: the slowest level, for chessboard
        squares of 5 px and more, ChArUco squares of 20 px and more. It finds
        smaller squares; its positions are better only beside markers and
        dots, and on small squares."""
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
            squares of 14 px or more. Raises a ``DeprecationWarning``."""
        ...
    @classmethod
    @deprecated("use DetectorConfig.thorough(); section 2.1.3 of the book says what to set for small squares")
    def radon(cls) -> "DetectorConfig":
        """Radon detector.

        .. deprecated:: 2.4.0
            Use :meth:`thorough`. Raises a ``DeprecationWarning``.
            https://vitalyvorobyev.github.io/chess-corners-rs/book/part-02-using-the-detector.html#213-replacing-the-radon-detector
            says what to set for small squares."""
        ...
    @classmethod
    @deprecated("use DetectorConfig.thorough(); section 2.1.3 of the book says what to set for small squares")
    def radon_multiscale(cls) -> "DetectorConfig":
        """Radon seeded at half resolution.

        .. deprecated:: 2.4.0
            Use :meth:`thorough`. Raises a ``DeprecationWarning``."""
        ...
    def with_threshold(self, threshold: float) -> "DetectorConfig": ...
    def with_multiscale(self, multiscale: MultiscaleConfig) -> "DetectorConfig": ...
    def with_upscale(self, upscale: UpscaleConfig) -> "DetectorConfig": ...
    def with_orientation_method(self, method: OrientationMethod) -> "DetectorConfig": ...
    def without_orientation(self) -> "DetectorConfig": ...
    @deprecated("3.0 fixes it at 3 px: where another value finds more corners on real images, it adds false ones, or another preset finds more")
    def with_merge_radius(self, radius: float) -> "DetectorConfig": ...
    @deprecated(
        "the position covariance does not tell accurate corners from inaccurate ones; "
        "use one constant: the localization error of the saddle-point refiner is about 0.05 px per axis on real images"
    )
    def with_uncertainty(self, uncertainty: Uncertainty) -> "DetectorConfig": ...
    def with_refiner(self, refiner: ImageRefiner) -> "DetectorConfig": ...
    def without_refiner(self) -> "DetectorConfig": ...
    def with_chess(self, **kwargs: Any) -> "DetectorConfig":
        """Change ``on_refiner_reject``. The other two arguments, ``ring`` and
        ``center_of_mass``, are deprecated and raise a ``DeprecationWarning``."""
        ...
    @deprecated("use DetectorConfig.thorough(); section 2.1.3 of the book says what to set for small squares")
    def with_radon(self, **kwargs: Any) -> "DetectorConfig": ...
    @deprecated("3.0 fixes nms_radius and min_cluster_size at 2: where another value finds more corners on real images, it adds false ones, or another preset finds more")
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
    @deprecated(
        "the position covariance does not tell accurate corners from inaccurate ones; "
        "use one constant: the localization error of the saddle-point refiner is about 0.05 px per axis on real images"
    )
    def position_covariance(self) -> np.ndarray:
        """``(N, 2, 2)`` float32 array of per-corner position covariance in px²
        (``[[xx, xy], [xy, yy]]``). Rows are ``NaN`` for corners without one:
        every localizer reports it under ``Uncertainty.propagated()``; none
        does under ``Uncertainty.off()`` (the default), and on upscaled input
        only an image refiner does."""
        ...

    @property
    @deprecated("it serves only the deprecated position covariance")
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
    def detect(
        self, image: np.ndarray, roi: tuple[int, int, int, int] | None = ...
    ) -> Detections:
        """Detect the corners of a C-contiguous ``(H, W)`` ``uint8`` image.

        ``roi=(x0, y0, x1, y1)`` searches only that part of the image: the
        result has the corners with ``x0 <= x < x1`` and ``y0 <= y < y1`` that
        the whole image gives, in full-image coordinates. With Radon a few can
        differ; the section on regions of interest in the book lists the limits.
        The part of the ROI outside the image is ignored. Raises ``ValueError``
        unless ``0 <= x0 < x1`` and ``0 <= y0 < y1``.
        """
        ...
    def config(self) -> DetectorConfig: ...
    def apply_config(self, cfg: DetectorConfig | None) -> None: ...
    def detection_report(self, image: np.ndarray) -> DetectionReport:
        """Detect corners in ``image`` and report how many candidates there
        were, and how many each stage dropped. ``print()`` the result."""
        ...
    def response_map(self, image: np.ndarray) -> SearchedResponse:
        """The response map the detector searches in ``image``: ChESS or Radon,
        at the resolution the config searches."""
        ...
    @deprecated("use Detector.response_map(), the map the detector searches")
    def chess_response(self, image: np.ndarray) -> np.ndarray:
        """The ChESS response at input resolution, whatever the config searches.

        .. deprecated:: 2.3.0
            Use :meth:`response_map`. Raises a ``DeprecationWarning``."""
        ...
    @deprecated("use Detector.response_map(), the map the detector searches")
    def radon_heatmap(self, image: np.ndarray) -> np.ndarray:
        """The Radon response, whatever the strategy and pyramid of the config.

        .. deprecated:: 2.3.0
            Use :meth:`response_map`. Raises a ``DeprecationWarning``."""
        ...

# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

class DetectionReport:
    """What one detection did, stage by stage. ``str()`` gives a table.

    ``corners`` is the ``found`` of the last search less
    ``merged_duplicates``."""

    @property
    def search(self) -> SearchReport:
        """The search of the whole image. With a pyramid it runs on the
        smallest level, and what it finds only says where ``window_search``
        looks."""
        ...
    @property
    def window_search(self) -> SearchReport | None:
        """The search at full resolution, in a window around each corner that
        ``search`` found. ``None`` without a pyramid, when the image is too
        small for one, and when ``search`` found nothing. Neighbouring windows
        overlap, so it may count a corner more than once."""
        ...
    @property
    def merged_duplicates(self) -> int:
        """Corners dropped because a stronger one lies within ``merge_radius``."""
        ...
    @property
    def corners(self) -> int:
        """Corners the detector returns."""
        ...
    def __str__(self) -> str: ...
    def __repr__(self) -> str: ...

class SearchReport:
    """One search for corners in a response map. ``found`` is ``candidates``
    less the four ``removed_*`` counts."""

    @property
    def width(self) -> int:
        """Width of the searched response map, in pixels."""
        ...
    @property
    def height(self) -> int:
        """Height of the searched response map, in pixels."""
        ...
    @property
    def scale(self) -> float:
        """Pixels of the searched map per input pixel: below 1 with a pyramid,
        above 1 with ``upscale`` and with Radon's ``image_upsample``."""
        ...
    @property
    def strongest_response(self) -> float:
        """The strongest response anywhere in the map. When it is above the
        threshold without any candidate, it lies too close to the image
        border."""
        ...
    @property
    def threshold(self) -> float:
        """The response a candidate must exceed: the config's ``threshold``
        with ChESS, that fraction of the strongest response with Radon. In
        ``window_search``, Radon candidates pass the threshold of their own
        window; this one, taken from the strongest corner, is then applied to
        what is left."""
        ...
    @property
    def candidates(self) -> int:
        """Local maxima of the response above the threshold (with Radon in
        ``window_search``: above that of their window)."""
        ...
    @property
    def removed_isolated(self) -> int:
        """Candidates dropped because fewer than ``detection.min_cluster_size``
        neighbours have a positive response."""
        ...
    @property
    @deprecated("only the deprecated Radon detector counts it")
    def removed_not_saddle(self) -> int:
        """Radon candidates dropped because the image around them is an edge
        and not a corner. Always 0 for ChESS."""
        ...
    @property
    def removed_by_refiner(self) -> int:
        """ChESS candidates dropped because the refiner found no corner there.
        Always 0 for Radon. ``thorough()`` keeps them at their center of mass
        instead; see ``at_fallback_position``."""
        ...
    @property
    @deprecated("only the deprecated Radon detector counts it")
    def removed_below_frame_threshold(self) -> int:
        """Radon corners dropped because they passed the threshold of their
        window but not that of the whole image. Always 0 for ChESS and without
        a pyramid."""
        ...
    @property
    def found(self) -> int:
        """Candidates that are left."""
        ...
    @property
    def at_fallback_position(self) -> int:
        """How many of ``found`` the image refiner did not place, because it
        rejected them or did not converge. Their position is less accurate."""
        ...
    def __str__(self) -> str: ...
    def __repr__(self) -> str: ...

class SearchedResponse:
    """The response map a detector searches, and where its pixels lie on the
    input image: map position ``p`` is input position ``origin + p / scale``,
    in x and in y."""

    @property
    def map(self) -> np.ndarray:
        """``(H, W)`` float32 array of the response."""
        ...
    @property
    def scale(self) -> float:
        """Pixels of the map per input pixel."""
        ...
    @property
    def origin(self) -> float:
        """Input coordinate, in x and in y, of the map's pixel 0."""
        ...
    def __repr__(self) -> str: ...

@deprecated("it serves only the deprecated position covariance")
def estimate_noise_sigma(image: np.ndarray) -> Optional[float]:
    """Standard deviation of the pixel noise of a ``(H, W)`` ``uint8`` image,
    in gray levels: the per-image estimate the detector uses for position
    covariances under ``Uncertainty.propagated()`` without a known
    ``noise_sigma``. ``None`` when
    the image is smaller than 4×4 or has too few structure-free areas."""
    ...

__all__: list[str]
