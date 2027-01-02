"""Type stubs for the public classes of ``chess_corners``."""

from __future__ import annotations

from enum import Enum
from os import PathLike
from typing import Any

import numpy as np

__version__: str

class ConfigError(ValueError): ...

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

class SearchScale(Enum):
    """Resolution at which corners are searched, relative to the image. A
    higher one finds smaller squares and costs time in proportion to its
    pixels."""

    HALF = "half"
    """Search a half-resolution copy, then the full resolution in a small window
    around each corner found there. An image whose shorter side is below 256 px
    is searched as by ``FULL``."""
    FULL = "full"
    DOUBLE = "double"
    TRIPLE = "triple"
    QUADRUPLE = "quadruple"

class OnReject(Enum):
    """What happens to a corner the image refiner rejects or does not converge
    on."""

    DROP = "drop"
    """Drop a rejected corner, and keep a non-converged one at its first fit."""
    KEEP_CENTER_OF_MASS = "keep_center_of_mass"
    """Give both kinds of corner their center-of-mass position. The refiner then
    filters no noise: on a noisy image raise the threshold."""

class OrientationMethod(Enum):
    """How the directions of the two grid axes are fitted at each corner."""

    RING_FIT = "ring_fit"
    """Fit a model of the corner to the 16 samples of the detector's ring."""
    DISK_FIT = "disk_fit"
    """Fit every pixel within 5.5 or 8 px. More accurate on overexposed squares,
    unknown blur and strong perspective, at several times the cost."""

class SaddlePoint:
    """The saddle-point refiner, an immutable value. It fits a quadratic surface
    to the pixels around a corner and moves the patch until the saddle point of
    the surface lies at its centre."""

    def __init__(self, radius: int, on_reject: OnReject = ...) -> None:
        """``on_reject`` is ``OnReject.DROP`` by default."""
        ...
    @property
    def radius(self) -> int:
        """Half-size of the patch in image pixels, ``1..=255``. The patch must
        hold the corner and nothing else: ``3`` suits plain boards, ``2`` small
        squares, and ``1`` sharp ChArUco boards with squares below about
        18 px."""
        ...
    @property
    def on_reject(self) -> OnReject: ...
    def __eq__(self, other: object) -> bool: ...
    def __hash__(self) -> int: ...

class DetectorConfig:
    """What to detect, and how. Start from a preset and change the fields your
    images need, by assignment or with a ``with_*`` method, which returns a
    changed copy.

    See https://vitalyvorobyev.github.io/chess-corners-rs/book/using-the-detector.html#which-config-do-i-need"""

    threshold: float
    """A corner needs a response above it. Lower it to get fainter corners, raise
    it to get fewer false ones."""
    scale: SearchScale
    refiner: SaddlePoint | None
    """Places each corner on the image. ``None`` keeps it at the center of mass of
    the detector's response."""
    orientation: OrientationMethod | None
    """``None`` skips the fit of the axes, the largest cost per corner."""

    def __init__(
        self,
        *,
        threshold: float = ...,
        scale: SearchScale = ...,
        refiner: SaddlePoint | None = ...,
        orientation: OrientationMethod | None = ...,
    ) -> None:
        """An argument left out has its value in :meth:`balanced`; ``None`` is
        none."""
        ...
    @classmethod
    def fast(cls) -> DetectorConfig:
        """Search at half resolution: the fastest level on large images, for
        chessboard squares of 14 px and more, ChArUco squares of 80 px and
        more."""
        ...
    @classmethod
    def balanced(cls) -> DetectorConfig:
        """Search at full resolution: the default level, for chessboard squares of
        7 px and more, PuzzleBoard squares of 20 px and more, ChArUco squares of
        40 px and more."""
        ...
    @classmethod
    def thorough(cls) -> DetectorConfig:
        """Search at double resolution: the slowest level, for chessboard squares
        of 5 px and more, ChArUco squares of 20 px and more. It finds smaller
        squares; its positions are better only beside markers and dots, and on
        small squares."""
        ...
    def with_threshold(self, threshold: float) -> DetectorConfig: ...
    def with_scale(self, scale: SearchScale) -> DetectorConfig: ...
    def with_refiner(self, refiner: SaddlePoint) -> DetectorConfig: ...
    def without_refiner(self) -> DetectorConfig: ...
    def with_orientation(self, method: OrientationMethod) -> DetectorConfig: ...
    def without_orientation(self) -> DetectorConfig: ...
    def to_dict(self) -> dict[str, Any]: ...
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DetectorConfig:
        """Raises :class:`ConfigError` for an unknown key or value. A missing key
        has its value in :meth:`balanced`."""
        ...
    def to_json(self, *, indent: int | None = ..., sort_keys: bool = ...) -> str: ...
    @classmethod
    def from_json(cls, text: str) -> DetectorConfig: ...
    @classmethod
    def from_json_file(cls, path: str | PathLike[str]) -> DetectorConfig: ...
    def __eq__(self, other: object) -> bool: ...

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
        error bound."""
        ...

    def __len__(self) -> int: ...
    def __repr__(self) -> str: ...

# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------

class Detector:
    """Finds corners and keeps its buffers between images.

    One thread at a time can use it: a call while another thread is in a method
    raises ``RuntimeError``. Give each thread a detector of its own; ``detect``
    releases the GIL, so they run in parallel."""

    def __init__(self, cfg: DetectorConfig | None = ...) -> None: ...
    def detect(
        self, image: np.ndarray, roi: tuple[int, int, int, int] | None = ...
    ) -> Detections:
        """Detect the corners of a C-contiguous ``(H, W)`` ``uint8`` image.

        ``roi=(x0, y0, x1, y1)`` searches only that part of the image: the
        result has the corners with ``x0 <= x < x1`` and ``y0 <= y < y1`` that
        the whole image gives, in full-image coordinates.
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
        """The response map the detector searches in ``image``, at
        the resolution the config searches."""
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
        """The search of the whole image. At ``SearchScale.HALF`` it runs
        on the half-resolution copy, and what it finds only says where
        ``window_search`` looks."""
        ...
    @property
    def window_search(self) -> SearchReport | None:
        """The search at full resolution, in a window around each corner that
        ``search`` found. ``None`` at the other scales, when the image is too
        small, and when ``search`` found nothing. Neighbouring windows
        overlap, so it may count a corner more than once."""
        ...
    @property
    def merged_duplicates(self) -> int:
        """Corners dropped because a stronger one lies within 3 px."""
        ...
    @property
    def corners(self) -> int:
        """Corners the detector returns."""
        ...
    def __str__(self) -> str: ...
    def __repr__(self) -> str: ...

class SearchReport:
    """One search for corners in a response map. ``found`` is ``candidates``
    less the two ``removed_*`` counts."""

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
        """Pixels of the searched map per input pixel."""
        ...
    @property
    def strongest_response(self) -> float:
        """The strongest response anywhere in the map. When it is above the
        threshold without any candidate, it lies too close to the image
        border."""
        ...
    @property
    def threshold(self) -> float:
        """The response a candidate must exceed: the config's
        ``threshold``."""
        ...
    @property
    def candidates(self) -> int:
        """Local maxima of the response above the threshold."""
        ...
    @property
    def removed_isolated(self) -> int:
        """Candidates dropped because fewer than 2 neighbours have a positive response."""
        ...
    @property
    def removed_by_refiner(self) -> int:
        """Candidates dropped because the refiner found no corner there.
        ``thorough()`` keeps them at their center of mass
        instead; see ``at_fallback_position``."""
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

__all__: list[str]
