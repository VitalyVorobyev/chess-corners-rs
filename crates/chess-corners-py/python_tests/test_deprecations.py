"""What warns and what must not.

Code that starts from a preset and uses only the settings that stay sees no
DeprecationWarning; every deprecated one warns once, at the caller's line.
"""

import json
import warnings

import numpy as np
import pytest

import chess_corners
from chess_corners import DetectorConfig, ImageRefiner, MultiscaleConfig, UpscaleConfig


def _board(size: int = 128, cell: int = 16) -> np.ndarray:
    return np.where((np.indices((size, size)) // cell).sum(axis=0) % 2, 40, 200).astype(np.uint8)


def test_the_settings_that_stay_never_warn(capsys):
    window = chess_corners.SaddlePointConfig()
    img = _board()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        window.radius = 1
        configs = [
            DetectorConfig(),
            DetectorConfig.fast(),
            DetectorConfig.balanced().with_threshold(100.0),
            DetectorConfig.chess().with_orientation_method(chess_corners.OrientationMethod.DISK_FIT),
            DetectorConfig.fast().with_multiscale(MultiscaleConfig.single_scale()),
            DetectorConfig.balanced().without_refiner().without_orientation(),
            DetectorConfig.thorough()
            .with_upscale(UpscaleConfig.fixed(4))
            .with_refiner(ImageRefiner.saddle_point(window))
            .with_chess(on_refiner_reject=chess_corners.OnRefinerReject.DROP),
        ]
        for cfg in configs:
            detector = chess_corners.Detector(cfg)
            detections = detector.detect(img)
            assert len(detections) > 0
            repr(detections), detections.xy, detections.fit_std_errors
            report = detector.detection_report(img)
            repr(report), str(report)
            detector.apply_config(detector.config())
            assert DetectorConfig.from_dict(cfg.to_dict()).to_json() == cfg.to_json()
            repr(cfg), str(cfg), cfg.pretty()
            cfg.print()
            cfg.threshold, cfg.upscale, cfg.refiner, cfg.orientation_method
            cfg.multiscale.kind, cfg.strategy.kind, cfg.strategy.chess.on_refiner_reject


def _set(target, name, value):
    setattr(target, name, value)


@pytest.mark.parametrize(
    ("use", "message"),
    [
        (lambda: DetectorConfig.radon(), "thorough"),
        (lambda: DetectorConfig.radon_multiscale(), "thorough"),
        (lambda: DetectorConfig().with_radon(ray_radius=3), "thorough"),
        (lambda: chess_corners.RadonConfig(), "thorough"),
        (lambda: DetectorConfig.from_dict({"strategy": {"radon": {}}}), "thorough"),
        (lambda: MultiscaleConfig.pyramid(levels=3), "fast"),
        (lambda: MultiscaleConfig.pyramid(levels=1), r"single_scale\(\)"),
        (
            lambda: MultiscaleConfig.from_dict({"pyramid": {"levels": 1, "min_size": 64}}),
            r"single_scale\(\)",
        ),
        (lambda: _set(DetectorConfig.fast().multiscale, "levels", 1), r"single_scale\(\)"),
        (lambda: MultiscaleConfig.pyramid_default(), "fast"),
        (lambda: DetectorConfig.fast().multiscale.levels, "fixes it at 2"),
        (lambda: _set(DetectorConfig.fast().multiscale, "min_size", 64), "fixes it at 128"),
        (
            lambda: MultiscaleConfig.from_dict({"pyramid": {"levels": 3}}),
            "levels is deprecated",
        ),
        (lambda: DetectorConfig().merge_radius, "fixes it at 3"),
        (lambda: _set(DetectorConfig(), "merge_radius", 2.0), "fixes it at 3"),
        (lambda: DetectorConfig().with_merge_radius(2.0), "fixes it at 3"),
        (lambda: DetectorConfig.from_json('{"merge_radius": 2.0}'), "fixes it at 3"),
        (lambda: DetectorConfig().detection, "nms_radius at 2"),
        (lambda: DetectorConfig().with_detection(nms_radius=3), "nms_radius at 2"),
        (
            lambda: DetectorConfig.from_dict({"detection": {"min_cluster_size": 1}}),
            "min_cluster_size is deprecated",
        ),
        (lambda: DetectorConfig().strategy.chess.ring, "canonical ring only"),
        (
            lambda: DetectorConfig().with_chess(ring=chess_corners.ChessRing.BROAD),
            "canonical ring only",
        ),
        (lambda: chess_corners.CenterOfMassConfig(), "fixes it at 2"),
        (lambda: chess_corners.SaddlePointConfig().max_offset, r"fixes it at 1\.5"),
        (
            lambda: _set(chess_corners.SaddlePointConfig(), "det_margin", 0.0),
            r"fixes it at 0\.001",
        ),
        (
            lambda: chess_corners.SaddlePointConfig.from_dict({"min_abs_det": 0.0}),
            r"fixes it at 0\.0001",
        ),
        (
            lambda: chess_corners.Detector().detection_report(_board()).search.removed_not_saddle,
            "only the deprecated Radon detector",
        ),
    ],
)
def test_every_deprecated_use_warns_once_at_the_callers_line(use, message):
    with pytest.warns(DeprecationWarning, match=message) as caught:
        use()
    assert [w.filename for w in caught] == [__file__]


def test_a_config_that_repeats_the_constants_does_not_warn():
    data = json.loads(DetectorConfig.fast().to_json())
    assert data["merge_radius"] == 3.0 and data["multiscale"]["pyramid"]["levels"] == 2
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        DetectorConfig.from_dict(data)
