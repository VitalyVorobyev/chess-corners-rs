from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import chess_corners

EXAMPLE_PATH = (
    Path(__file__).resolve().parents[1] / "examples" / "run_with_full_config.py"
)
CODE_EXAMPLE_PATH = (
    Path(__file__).resolve().parents[1] / "examples" / "run_with_code_config.py"
)


SAMPLE_CONFIG = {
    "threshold": 45.0,
    "scale": "triple",
    "refiner": {"saddle_point": {"radius": 1, "on_reject": "keep_center_of_mass"}},
    "orientation": "disk_fit",
}


def _load_example_module(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_full_config_example_parser_is_lazy_about_pillow():
    before = {name for name in sys.modules if name == "PIL" or name.startswith("PIL.")}
    module = _load_example_module(EXAMPLE_PATH)
    after = {name for name in sys.modules if name == "PIL" or name.startswith("PIL.")}

    assert before == after

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tmp:
        json.dump(SAMPLE_CONFIG, tmp)
        tmp_path = Path(tmp.name)
    try:
        cfg = module.load_chess_config(tmp_path)
    finally:
        tmp_path.unlink(missing_ok=True)

    assert cfg.to_dict() == SAMPLE_CONFIG


def test_full_config_example_rejects_unknown_keys():
    module = _load_example_module(EXAMPLE_PATH)

    try:
        module.build_chess_config({"params": {"unexpected": 1}})
    except module.ConfigError as exc:
        assert "unknown field `params`" in str(exc)
    else:
        raise AssertionError("expected ConfigError for unknown config keys")


def test_code_config_example_is_lazy_about_pillow_and_builds_a_valid_config():
    before = {name for name in sys.modules if name == "PIL" or name.startswith("PIL.")}
    module = _load_example_module(CODE_EXAMPLE_PATH)
    after = {name for name in sys.modules if name == "PIL" or name.startswith("PIL.")}

    assert before == after

    expected = chess_corners.DetectorConfig.balanced().with_threshold(100.0)
    cfg = module.build_chess_config()
    assert cfg == expected
    chess_corners.Detector(cfg)


def test_public_package_exposes_py_typed():
    package_root = Path(chess_corners.__file__).resolve().parent
    assert (package_root / "py.typed").is_file()
