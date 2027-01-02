"""Chessboard corner detection with subpixel accuracy.

Build a :class:`Detector` from a :class:`DetectorConfig` once and call
:meth:`Detector.detect` for each image; the detector reuses its buffers.
"""

from enum import Enum

from ._native import (
    ConfigError,
    DetectionReport,
    Detections,
    Detector,
    DetectorConfig,
    SaddlePoint,
    SearchReport,
    SearchedResponse,
    __version__,
)


class SearchScale(Enum):
    """Resolution at which corners are searched, relative to the image."""

    HALF = "half"
    FULL = "full"
    DOUBLE = "double"
    TRIPLE = "triple"
    QUADRUPLE = "quadruple"


class OnReject(Enum):
    """What happens to a corner the image refiner rejects or does not converge on."""

    DROP = "drop"
    KEEP_CENTER_OF_MASS = "keep_center_of_mass"


class OrientationMethod(Enum):
    """How the directions of the two grid axes are fitted at each corner."""

    RING_FIT = "ring_fit"
    DISK_FIT = "disk_fit"


__all__ = [
    "ConfigError",
    "DetectionReport",
    "Detections",
    "Detector",
    "DetectorConfig",
    "OnReject",
    "OrientationMethod",
    "SaddlePoint",
    "SearchReport",
    "SearchScale",
    "SearchedResponse",
]
