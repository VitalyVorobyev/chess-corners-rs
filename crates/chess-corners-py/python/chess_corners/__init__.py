"""Chessboard corner detection with subpixel accuracy.

Build a :class:`Detector` from a :class:`DetectorConfig` once and call
:meth:`Detector.detect` for each image; the detector reuses its buffers.
"""

from ._native import (
    ConfigError,
    DetectionReport,
    Detections,
    Detector,
    DetectorConfig,
    OnReject,
    OrientationMethod,
    SaddlePoint,
    SearchReport,
    SearchedResponse,
    SearchScale,
)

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
