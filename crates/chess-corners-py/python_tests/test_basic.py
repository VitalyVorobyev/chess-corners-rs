import copy
import importlib.metadata
import pickle
import threading

import numpy as np
import pytest

import chess_corners


def _checkerboard(square_size: int = 16, squares: int = 8) -> np.ndarray:
    grid = (np.indices((squares, squares)).sum(axis=0) % 2).astype(np.uint8)
    board = np.kron(grid, np.ones((square_size, square_size), dtype=np.uint8)) * 255
    return board


def test_detector_basic():
    img = _checkerboard(square_size=16, squares=8)
    cfg = chess_corners.DetectorConfig()
    cfg.threshold = 0.1

    detector = chess_corners.Detector(cfg)
    result = detector.detect(img)
    assert isinstance(result, chess_corners.Detections)
    assert result.xy.dtype == np.float32
    assert result.xy.ndim == 2
    assert result.xy.shape[1] == 2
    assert result.response.dtype == np.float32
    assert result.response.ndim == 1
    assert len(result) > 0
    assert result.xy.shape[0] == len(result)


def test_detect_without_orientation_yields_nan_axes():
    img = _checkerboard(square_size=16, squares=8)
    base = chess_corners.DetectorConfig()
    base.threshold = 0.1

    # Orientation on: angles and fit_std_errors are finite (N, 2) arrays.
    on = chess_corners.Detector(base).detect(img)
    assert len(on) > 0
    assert on.angles is not None and on.fit_std_errors is not None
    assert on.angles.shape == (len(on), 2)
    assert on.fit_std_errors.shape == (len(on), 2)
    assert np.isfinite(on.angles).all()
    assert np.isfinite(on.fit_std_errors).all()
    assert np.isfinite(on.xy).all()
    assert np.isfinite(on.response).all()

    # Orientation off: same corner count; angles and fit_std_errors are None.
    off_cfg = base.without_orientation()
    off = chess_corners.Detector(off_cfg).detect(img)
    assert len(off) == len(on)
    assert off.angles is None
    assert off.fit_std_errors is None
    assert np.isfinite(off.xy).all()
    assert np.isfinite(off.response).all()


def test_detector_rejects_wrong_dtype():
    img = _checkerboard(square_size=16, squares=8).astype(np.float32)
    detector = chess_corners.Detector()
    with pytest.raises(TypeError):
        detector.detect(img)


def test_detection_report_matches_detect():
    img = _checkerboard(square_size=16, squares=20)
    for preset in ("fast", "balanced", "thorough"):
        detector = chess_corners.Detector(getattr(chess_corners.DetectorConfig, preset)())
        report = detector.detection_report(img)
        assert report.corners == len(detector.detect(img)) > 0, preset
        last = report.window_search or report.search
        assert report.corners == last.found - report.merged_duplicates, preset
        for search in filter(None, (report.search, report.window_search)):
            removed = search.removed_isolated + search.removed_by_refiner
            assert search.found == search.candidates - removed, preset
        assert (report.window_search is not None) == (report.search.scale < 1)
        assert str(report).splitlines()[-1].split() == ["corners", str(report.corners)]


def test_detection_report_on_a_blank_image():
    report = chess_corners.Detector().detection_report(np.full((64, 80), 128, np.uint8))
    assert (report.corners, report.search.candidates) == (0, 0)
    assert (report.search.width, report.search.height) == (80, 64)
    assert report.search.strongest_response < report.search.threshold


def test_response_map_is_the_searched_one():
    img = _checkerboard(square_size=16, squares=20)
    for preset, scale, origin in (
        ("fast", 0.5, 0.5),
        ("balanced", 1.0, 0.0),
        ("thorough", 2.0, -0.25),
    ):
        detector = chess_corners.Detector(getattr(chess_corners.DetectorConfig, preset)())
        response = detector.response_map(img)
        assert (response.scale, response.origin) == (scale, origin), preset
        assert response.map.dtype == np.float32
        assert response.map.shape == tuple(int(n * scale) for n in img.shape), preset
        search = detector.detection_report(img).search
        assert search.strongest_response == response.map.max(), preset


def test_invalid_cfg_type_raises_type_error():
    with pytest.raises(TypeError):
        # Plain dicts aren't accepted at the FFI boundary; they must
        # be converted to a DetectorConfig first via DetectorConfig.from_dict().
        chess_corners.Detector({"threshold": 2.0})


def test_detector_config_roundtrip():
    """config() / apply_config() round-trip and buffer reuse."""
    img = _checkerboard(square_size=16, squares=8)

    cfg = chess_corners.DetectorConfig(threshold=0.1)
    detector = chess_corners.Detector(cfg)

    # Snapshot the live config and verify it reflects the applied threshold.
    snapshot = detector.config()
    assert abs(snapshot.threshold - 0.1) < 1e-6

    # Mutate the snapshot and apply it back.
    snapshot.threshold = 0.0
    detector.apply_config(snapshot)

    # The updated config should be reflected in a new snapshot.
    updated = detector.config()
    assert abs(updated.threshold - 0.0) < 1e-6

    # Detector must still produce a valid result after apply_config.
    result = detector.detect(img)
    assert isinstance(result, chess_corners.Detections)
    assert result.xy.dtype == np.float32


@pytest.mark.parametrize("preset", ["fast", "balanced", "thorough"])
def test_roi_returns_the_whole_image_corners_inside_it(preset):
    img = np.pad(_checkerboard(square_size=20, squares=14), 30)
    detector = chess_corners.Detector(getattr(chess_corners.DetectorConfig, preset)())
    x0, y0, x1, y1 = roi = (95, 60, 215, 190)

    whole = detector.detect(img, roi=None)
    x, y = whole.xy.T
    inside = (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
    found = detector.detect(img, roi=roi)

    assert 20 < len(found) == inside.sum() < len(whole)

    def rows(xy):
        return xy[np.lexsort(xy.round(1).T)]

    np.testing.assert_allclose(rows(found.xy), rows(whole.xy[inside]), atol=1e-3)
    # Bounds beyond the image, and any sequence of integers.
    everything = detector.detect(img, np.array([0, 0, 10_000, 10_000]))
    np.testing.assert_allclose(rows(everything.xy), rows(whole.xy), atol=1e-3)
    assert len(detector.detect(img, [5000, 0, 6000, 50])) == 0


@pytest.mark.parametrize(
    ("roi", "error"),
    [
        ((10, 10, 10, 50), ValueError),
        ((10, 50, 40, 20), ValueError),
        ((-1, 0, 40, 40), ValueError),
        ((0, 0, 40), TypeError),
        ((0.0, 0.0, 40.0, 40.0), TypeError),
        ("0040", TypeError),
        (7, TypeError),
    ],
)
def test_invalid_roi_is_rejected(roi, error):
    with pytest.raises(error, match="roi must"):
        chess_corners.Detector().detect(_checkerboard(), roi=roi)


def test_version_is_that_of_the_package():
    assert chess_corners.__version__ == importlib.metadata.version("chess_corners")


@pytest.mark.parametrize("orientation", [True, False])
def test_detections_can_be_copied_and_pickled(orientation):
    cfg = chess_corners.DetectorConfig()
    if not orientation:
        cfg.orientation = None
    found = chess_corners.Detector(cfg).detect(_checkerboard())
    assert len(found) > 0
    for clone in (copy.copy(found), copy.deepcopy(found), pickle.loads(pickle.dumps(found))):
        assert repr(clone) == repr(found)
        for field in ("xy", "response", "angles", "fit_std_errors"):
            np.testing.assert_array_equal(getattr(clone, field), getattr(found, field))
    assert copy.copy(found).xy is found.xy
    assert copy.deepcopy(found).xy is not found.xy


def test_concurrent_use_of_one_detector_is_explained():
    detector = chess_corners.Detector(chess_corners.DetectorConfig.thorough())
    image = np.zeros((3000, 3000), np.uint8)
    thread = threading.Thread(target=detector.detect, args=(image,))
    thread.start()
    with pytest.raises(RuntimeError, match="in use by another thread"):
        while thread.is_alive():
            detector.config()
    thread.join()
    detector.config()
