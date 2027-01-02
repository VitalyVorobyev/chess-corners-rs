"""`DetectorConfig`: its fields, its JSON form and its errors."""

from __future__ import annotations

import copy
import json
import pickle

import pytest

from chess_corners import (
    ConfigError,
    Detector,
    DetectorConfig,
    OnReject,
    OrientationMethod,
    SaddlePoint,
    SearchScale,
)

CLONES = [copy.copy, copy.deepcopy, lambda value: pickle.loads(pickle.dumps(value))]

CONFIGS = [
    DetectorConfig.fast(),
    DetectorConfig.balanced(),
    DetectorConfig.thorough(),
    DetectorConfig(
        threshold=12.5,
        scale=SearchScale.QUADRUPLE,
        refiner=None,
        orientation=None,
    ),
    DetectorConfig(
        refiner=SaddlePoint(1, on_reject=OnReject.KEEP_CENTER_OF_MASS),
        orientation=OrientationMethod.DISK_FIT,
    ),
]


def test_the_default_is_balanced():
    cfg = DetectorConfig()
    assert cfg == DetectorConfig.balanced() == Detector().config()
    assert cfg.threshold == 60.0
    assert cfg.scale == SearchScale.FULL
    assert cfg.refiner == SaddlePoint(3, OnReject.DROP)
    assert cfg.orientation == OrientationMethod.RING_FIT


def test_constructor_arguments_are_the_fields():
    cfg = DetectorConfig(threshold=30.0, refiner=None)
    assert (cfg.threshold, cfg.refiner) == (30.0, None)
    assert cfg.scale == SearchScale.FULL
    assert cfg.orientation == OrientationMethod.RING_FIT
    with pytest.raises(TypeError):
        DetectorConfig(30.0)
    with pytest.raises(TypeError):
        DetectorConfig(merge_radius=3.0)


def test_fields_are_assignable():
    cfg = DetectorConfig()
    cfg.threshold = 30.0
    cfg.scale = SearchScale.DOUBLE
    cfg.refiner = SaddlePoint(2, OnReject.KEEP_CENTER_OF_MASS)
    assert cfg == DetectorConfig.thorough()
    cfg.refiner = None
    cfg.orientation = None
    assert (cfg.refiner, cfg.orientation) == (None, None)
    with pytest.raises(AttributeError):
        cfg.merge_radius = 2.0
    with pytest.raises(TypeError):
        cfg.scale = "double"


def test_builders_return_a_changed_copy():
    base = DetectorConfig()
    assert (
        base.with_threshold(30.0)
        .with_scale(SearchScale.DOUBLE)
        .with_refiner(SaddlePoint(2, OnReject.KEEP_CENTER_OF_MASS))
        == DetectorConfig.thorough()
    )
    assert base.without_refiner().refiner is None
    assert base.without_orientation().orientation is None
    disk = base.with_orientation(OrientationMethod.DISK_FIT)
    assert disk.orientation == OrientationMethod.DISK_FIT
    assert base == DetectorConfig.balanced()


def test_a_refiner_is_an_immutable_value():
    refiner = SaddlePoint(radius=2)
    assert (refiner.radius, refiner.on_reject) == (2, OnReject.DROP)
    assert refiner == SaddlePoint(2) != SaddlePoint(1)
    assert len({refiner, SaddlePoint(2), SaddlePoint(1)}) == 2
    with pytest.raises(AttributeError):
        refiner.radius = 3
    with pytest.raises(TypeError):
        SaddlePoint()


def test_the_dict_form():
    assert DetectorConfig.thorough().to_dict() == {
        "threshold": 30.0,
        "scale": "double",
        "refiner": {"saddle_point": {"radius": 2, "on_reject": "keep_center_of_mass"}},
        "orientation": "ring_fit",
    }


@pytest.mark.parametrize("cfg", CONFIGS, ids=repr)
def test_round_trips(cfg, tmp_path):
    assert DetectorConfig.from_dict(cfg.to_dict()) == cfg
    assert DetectorConfig.from_json(cfg.to_json(indent=2)) == cfg
    path = tmp_path / "config.json"
    path.write_text(cfg.to_json())
    assert DetectorConfig.from_json_file(path) == cfg
    assert DetectorConfig.from_json_file(str(path)) == cfg
    assert eval(repr(cfg)) == cfg
    detector = Detector(cfg)
    assert detector.config() == cfg


def test_an_absent_key_is_the_default_and_null_is_none():
    assert DetectorConfig.from_dict({}) == DetectorConfig()
    bare = DetectorConfig().without_refiner().without_orientation()
    assert DetectorConfig.from_dict({"refiner": None, "orientation": None}) == bare


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"noise_sigma": 1.5}, "unknown field `noise_sigma`"),
        ({"refiner": {"saddle_point": {"radius": 2, "r": 1}}}, "unknown field `r`"),
        ({"refiner": {"saddle_point": {}}}, "missing field `radius`"),
        ({"refiner": {"saddle_point": {"radius": 2**40}}}, "invalid value"),
        ({"refiner": "center_of_mass"}, "unknown variant `center_of_mass`"),
        ({"scale": "quintuple"}, "unknown variant `quintuple`"),
        ({"threshold": "high"}, "invalid type"),
    ],
)
def test_a_wrong_key_or_value_is_named(data, message):
    with pytest.raises(ConfigError, match=message):
        DetectorConfig.from_dict(data)
    with pytest.raises(ConfigError, match=message):
        DetectorConfig.from_json(json.dumps(data))


def test_a_dict_of_an_older_version_says_what_to_do():
    with pytest.raises(ConfigError, match="chess-corners 2.x.*`multiscale`: .*/migrating-to-3.0"):
        DetectorConfig.from_dict({"multiscale": "single_scale", "merge_radius": 3.0})


@pytest.mark.parametrize(
    ("cfg", "message"),
    [
        (DetectorConfig(threshold=-1.0), "threshold must be"),
        (DetectorConfig(threshold=float("nan")), "threshold must be"),
        (DetectorConfig(refiner=SaddlePoint(0)), "saddle_point radius"),
    ],
)
def test_the_detector_rejects_an_invalid_config(cfg, message):
    with pytest.raises(ConfigError, match=message):
        Detector(cfg)
    detector = Detector()
    with pytest.raises(ConfigError, match=message):
        detector.apply_config(cfg)
    assert detector.config() == DetectorConfig()


@pytest.mark.parametrize(
    ("enum", "names"),
    [
        (SearchScale, ["half", "full", "double", "triple", "quadruple"]),
        (OnReject, ["drop", "keep_center_of_mass"]),
        (OrientationMethod, ["ring_fit", "disk_fit"]),
    ],
)
def test_the_enums_have_the_json_names_as_values(enum, names):
    assert [(m.name, m.value) for m in enum] == [(n.upper(), n) for n in names]


def test_a_config_returns_the_members_themselves():
    cfg = DetectorConfig()
    for scale in SearchScale:
        cfg.scale = scale
        assert cfg.scale is scale is SearchScale(cfg.to_dict()["scale"])
    for method in OrientationMethod:
        assert cfg.with_orientation(method).orientation is method
    for on_reject in OnReject:
        assert cfg.with_refiner(SaddlePoint(1, on_reject)).refiner.on_reject is on_reject


def test_only_a_member_of_the_right_enum_is_accepted():
    cfg = DetectorConfig()
    for wrong in ("double", 2, None, OnReject.DROP):
        with pytest.raises(TypeError, match="expected a member of SearchScale"):
            cfg.scale = wrong
        with pytest.raises(TypeError, match="expected a member of SearchScale"):
            DetectorConfig(scale=wrong)
    with pytest.raises(TypeError, match="expected a member of OnReject"):
        SaddlePoint(2, "drop")
    with pytest.raises(TypeError, match="expected a member of OrientationMethod"):
        cfg.with_orientation(None)
    assert cfg == DetectorConfig()


@pytest.mark.parametrize("clone", CLONES)
@pytest.mark.parametrize("cfg", CONFIGS, ids=repr)
def test_configs_can_be_copied_and_pickled(clone, cfg):
    copied = clone(cfg)
    assert copied == cfg
    assert clone(cfg.refiner) == cfg.refiner
    copied.threshold += 1
    assert copied != cfg


def test_config_error_has_the_public_name():
    assert (ConfigError.__module__, ConfigError.__qualname__) == ("chess_corners", "ConfigError")
    assert issubclass(ConfigError, ValueError)
