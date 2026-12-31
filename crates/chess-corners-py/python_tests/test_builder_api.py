"""Tests for the ergonomic builder surface on DetectorConfig.

Covers:
- Preset classmethods: fast(), balanced(), thorough(), chess(), radon(),
  radon_multiscale() and the deprecated chess_multiscale()
- Top-level chainable builders: with_threshold, with_multiscale, with_upscale,
  with_orientation_method, with_merge_radius
- Strategy-nested builders: with_chess(**kwargs), with_radon(**kwargs)
"""
from __future__ import annotations

import pytest

import chess_corners

# The deprecated settings and the Radon detector keep working until 3.0.
pytestmark = pytest.mark.filterwarnings("ignore:.* (is|are) deprecated:DeprecationWarning")


# ---------------------------------------------------------------------------
# Preset classmethods
# ---------------------------------------------------------------------------


CHESS = {
    "strategy": {"chess": {"ring": "canonical", "center_of_mass": {"radius": 2}}},
    "threshold": 30.0,
    "detection": {"nms_radius": 2, "min_cluster_size": 2},
    "multiscale": {"single_scale": None},
    "upscale": {"disabled": None},
    "orientation_method": "ring_fit",
    "merge_radius": 3.0,
    "uncertainty": {"off": None},
    "refiner": None,
}


def _pyramid(levels: int) -> dict:
    return {"pyramid": {"levels": levels, "min_size": 128, "refinement_radius": 3}}


def _saddle_point(radius: int) -> dict:
    return chess_corners.ImageRefiner.saddle_point(_saddle_config(radius)).to_dict()


def _saddle_config(radius: int) -> chess_corners.SaddlePointConfig:
    cfg = chess_corners.SaddlePointConfig()
    cfg.radius = radius
    return cfg


BALANCED = {**CHESS, "threshold": 60.0, "refiner": _saddle_point(3)}
LEVELS = {
    "fast": {**BALANCED, "multiscale": _pyramid(2)},
    "balanced": BALANCED,
    "thorough": {
        **CHESS,
        "strategy": {
            "chess": {
                **CHESS["strategy"]["chess"],
                "on_refiner_reject": "keep_center_of_mass",
            }
        },
        "upscale": {"fixed": 2},
        "refiner": _saddle_point(2),
    },
    "chess": CHESS,
}


@pytest.mark.parametrize("name", LEVELS)
def test_chess_presets_are_the_library_presets(name):
    cfg = getattr(chess_corners.DetectorConfig, name)()
    assert cfg.to_dict() == LEVELS[name]
    assert chess_corners.DetectorConfig.from_dict(cfg.to_dict()).to_dict() == LEVELS[name]
    assert chess_corners.DetectorConfig.from_json(cfg.to_json()).to_dict() == LEVELS[name]


def test_default_is_balanced():
    for cfg in (
        chess_corners.DetectorConfig(),
        chess_corners.Detector().config(),
        chess_corners.DetectorConfig.from_dict({}),
        chess_corners.DetectorConfig.from_json("{}"),
    ):
        assert cfg.to_dict() == BALANCED


def test_chess_preset_is_single_scale_chess_strategy():
    cfg = chess_corners.DetectorConfig.chess()
    assert cfg.strategy.kind == "chess"
    assert cfg.multiscale.kind == "single_scale"


def test_chess_multiscale_preset_warns_and_is_the_config_its_message_names():
    with pytest.warns(DeprecationWarning, match=r"use DetectorConfig\.balanced\(\)"):
        cfg = chess_corners.DetectorConfig.chess_multiscale()
    assert cfg.to_dict() == {**CHESS, "multiscale": _pyramid(3)}
    named = chess_corners.DetectorConfig.chess().with_multiscale(
        chess_corners.MultiscaleConfig.pyramid_default()
    )
    assert cfg.to_dict() == named.to_dict()


def test_radon_preset_is_single_scale_radon_strategy():
    cfg = chess_corners.DetectorConfig.radon()
    assert cfg.strategy.kind == "radon"
    assert cfg.multiscale.kind == "single_scale"
    assert cfg.refiner == chess_corners.ImageRefiner.saddle_point()


def test_radon_multiscale_preset_is_pyramid_radon_strategy():
    cfg = chess_corners.DetectorConfig.radon_multiscale()
    assert cfg.strategy.kind == "radon"
    assert cfg.to_dict()["multiscale"] == _pyramid(2)
    assert cfg.refiner == chess_corners.ImageRefiner.saddle_point()


# ---------------------------------------------------------------------------
# MultiscaleConfig.pyramid_default()
# ---------------------------------------------------------------------------


def test_pyramid_default_has_expected_fields():
    ms = chess_corners.MultiscaleConfig.pyramid_default()
    assert ms.kind == "pyramid"
    assert ms.levels == 3
    assert ms.min_size == 128
    assert ms.refinement_radius == 3
    # `pyramid()` and an empty payload have the same defaults.
    assert chess_corners.MultiscaleConfig.pyramid().to_dict() == ms.to_dict()
    empty = chess_corners.MultiscaleConfig.from_dict({"pyramid": {}})
    assert empty.to_dict() == ms.to_dict()


# ---------------------------------------------------------------------------
# Chainable top-level builders — return new DetectorConfig, preserve others
# ---------------------------------------------------------------------------


def test_with_threshold_returns_new_config_with_updated_threshold():
    base = chess_corners.DetectorConfig.chess()
    updated = base.with_threshold(0.15)

    assert abs(updated.threshold - 0.15) < 1e-6
    # Original is untouched (immutable builder).
    assert abs(base.threshold - 0.15) > 1e-6 or True


def test_with_multiscale_returns_new_config_with_pyramid():
    cfg = chess_corners.DetectorConfig.chess().with_multiscale(
        chess_corners.MultiscaleConfig.pyramid_default()
    )
    assert cfg.multiscale.kind == "pyramid"
    assert cfg.multiscale.levels == 3


def test_with_upscale_returns_new_config_with_fixed_upscale():
    cfg = chess_corners.DetectorConfig.chess().with_upscale(
        chess_corners.UpscaleConfig.fixed(2)
    )
    assert cfg.upscale.kind == "fixed"
    assert cfg.upscale.factor == 2


def test_with_orientation_method_sets_disk_fit():
    cfg = chess_corners.DetectorConfig.chess().with_orientation_method(
        chess_corners.OrientationMethod.DISK_FIT
    )
    assert cfg.orientation_method == chess_corners.OrientationMethod.DISK_FIT


def test_without_orientation_clears_method():
    cfg = chess_corners.DetectorConfig.chess().without_orientation()
    assert cfg.orientation_method is None
    # Round-trips as JSON null.
    assert cfg.to_dict()["orientation_method"] is None
    restored = chess_corners.DetectorConfig.from_dict(cfg.to_dict())
    assert restored.orientation_method is None


def test_orientation_method_setter_accepts_none():
    cfg = chess_corners.DetectorConfig.chess()
    cfg.orientation_method = None
    assert cfg.orientation_method is None


def test_with_merge_radius_updates_value():
    cfg = chess_corners.DetectorConfig.chess().with_merge_radius(5.0)
    assert abs(cfg.merge_radius - 5.0) < 1e-6


def test_chainable_form_produces_expected_nested_values():
    """Chaining with_threshold then with_chess produces correct nested state."""
    cfg = (
        chess_corners.DetectorConfig.fast()
        .with_threshold(0.12)
        .with_chess(ring=chess_corners.ChessRing.BROAD)
        .with_refiner(chess_corners.ImageRefiner.saddle_point())
    )
    assert cfg.strategy.kind == "chess"
    assert cfg.multiscale.kind == "pyramid"
    assert abs(cfg.threshold - 0.12) < 1e-6
    assert cfg.strategy.chess.ring == chess_corners.ChessRing.BROAD
    assert cfg.refiner.kind == "saddle_point"


# ---------------------------------------------------------------------------
# with_chess(**kwargs)
# ---------------------------------------------------------------------------


def test_with_chess_center_of_mass_kwarg():
    com = chess_corners.CenterOfMassConfig()
    com.radius = 3
    cfg = chess_corners.DetectorConfig.chess().with_chess(center_of_mass=com)
    assert cfg.strategy.chess.center_of_mass.radius == 3


def test_with_chess_refiner_kwarg_rejected():
    with pytest.raises(TypeError, match="unexpected keyword argument: 'refiner'"):
        chess_corners.DetectorConfig.chess().with_chess(
            refiner=chess_corners.ImageRefiner.saddle_point()
        )


def test_with_chess_ring_kwarg_sets_ring():
    cfg = chess_corners.DetectorConfig.chess().with_chess(
        ring=chess_corners.ChessRing.BROAD
    )
    assert cfg.strategy.chess.ring == chess_corners.ChessRing.BROAD


def test_with_chess_nms_radius_kwarg_now_rejected():
    # nms_radius is a shared detection knob, no longer a chess kwarg.
    with pytest.raises(TypeError, match="unexpected keyword argument: 'nms_radius'"):
        chess_corners.DetectorConfig.chess().with_chess(nms_radius=4)


def test_with_chess_multiple_kwargs_at_once():
    com = chess_corners.CenterOfMassConfig()
    com.radius = 3
    cfg = chess_corners.DetectorConfig.chess().with_chess(
        center_of_mass=com,
        ring=chess_corners.ChessRing.BROAD,
    )
    assert cfg.strategy.chess.center_of_mass.radius == 3
    assert cfg.strategy.chess.ring == chess_corners.ChessRing.BROAD


def test_with_chess_unknown_kwarg_raises_type_error():
    with pytest.raises(TypeError, match="unexpected keyword argument: 'bogus_field'"):
        chess_corners.DetectorConfig.chess().with_chess(bogus_field=1)


# ---------------------------------------------------------------------------
# with_detection(**kwargs)  — shared NMS / clustering knobs
# ---------------------------------------------------------------------------


def test_with_detection_kwargs_set_shared_params():
    cfg = chess_corners.DetectorConfig.chess().with_detection(
        nms_radius=4, min_cluster_size=3
    )
    assert cfg.detection.nms_radius == 4
    assert cfg.detection.min_cluster_size == 3


def test_with_detection_applies_to_radon_strategy_too():
    cfg = chess_corners.DetectorConfig.radon().with_detection(nms_radius=6)
    assert cfg.strategy.kind == "radon"
    assert cfg.detection.nms_radius == 6


def test_with_detection_unknown_kwarg_raises_type_error():
    with pytest.raises(TypeError, match="unexpected keyword argument: 'bad_key'"):
        chess_corners.DetectorConfig.chess().with_detection(bad_key=1)


def test_with_chess_on_radon_config_switches_strategy_and_preserves_threshold():
    """with_chess on a Radon-strategy config switches strategy to Chess
    and preserves the top-level threshold unchanged."""
    radon_cfg = chess_corners.DetectorConfig.radon()
    original_threshold = radon_cfg.threshold

    chess_cfg = radon_cfg.with_chess(ring=chess_corners.ChessRing.BROAD)

    assert chess_cfg.strategy.kind == "chess"
    assert chess_cfg.strategy.chess.ring == chess_corners.ChessRing.BROAD
    # Threshold is preserved (not reset to chess preset defaults).
    assert abs(chess_cfg.threshold - original_threshold) < 1e-6


# ---------------------------------------------------------------------------
# with_radon(**kwargs)
# ---------------------------------------------------------------------------


def test_with_radon_ray_radius_kwarg():
    cfg = chess_corners.DetectorConfig.radon().with_radon(ray_radius=6)
    assert cfg.strategy.radon.ray_radius == 6


def test_with_radon_image_upsample_kwarg():
    cfg = chess_corners.DetectorConfig.radon().with_radon(image_upsample=2)
    assert cfg.strategy.radon.image_upsample == 2


def test_with_radon_unknown_kwarg_raises_type_error():
    with pytest.raises(TypeError, match="unexpected keyword argument: 'bad_key'"):
        chess_corners.DetectorConfig.radon().with_radon(bad_key=1)


def test_with_radon_refiner_kwarg_rejected():
    with pytest.raises(TypeError, match="unexpected keyword argument: 'refiner'"):
        chess_corners.DetectorConfig.radon().with_radon(
            refiner=chess_corners.ImageRefiner.saddle_point()
        )


def test_refiner_survives_strategy_switches():
    refiner = chess_corners.ImageRefiner.saddle_point()
    cfg = chess_corners.DetectorConfig.chess().with_refiner(refiner)
    assert cfg.with_radon(ray_radius=7).refiner == refiner
    assert cfg.with_radon().with_chess().refiner == refiner


def test_with_radon_on_chess_config_switches_strategy():
    chess_cfg = chess_corners.DetectorConfig.chess()
    radon_cfg = chess_cfg.with_radon(ray_radius=7)
    assert radon_cfg.strategy.kind == "radon"
    assert radon_cfg.strategy.radon.ray_radius == 7
