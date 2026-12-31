import numpy as np
import pytest

import chess_corners

# The deprecated settings and the Radon detector keep working until 3.0.
pytestmark = pytest.mark.filterwarnings("ignore:.* (is|are) deprecated:DeprecationWarning")


def _checkerboard(square_size: int = 16, squares: int = 8) -> np.ndarray:
    grid = (np.indices((squares, squares)).sum(axis=0) % 2).astype(np.uint8)
    board = np.kron(grid, np.ones((square_size, square_size), dtype=np.uint8)) * 255
    return board


def test_detector_basic():
    img = _checkerboard(square_size=16, squares=8)
    cfg = chess_corners.DetectorConfig()
    cfg.threshold = 0.1
    cfg.detection.min_cluster_size = 1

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
    base.detection.min_cluster_size = 1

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


def test_image_refiner_variant_and_payload():
    """ImageRefiner is a tagged value; `payload` returns the active tuning."""

    scfg = chess_corners.SaddlePointConfig()
    scfg.max_offset = 2.0
    refiner = chess_corners.ImageRefiner.saddle_point(scfg)
    assert refiner.kind == "saddle_point"
    assert isinstance(refiner.payload, chess_corners.SaddlePointConfig)
    assert refiner.payload.max_offset == pytest.approx(2.0)

    assert refiner != chess_corners.ImageRefiner.saddle_point()
    assert chess_corners.ImageRefiner.saddle_point() == chess_corners.ImageRefiner.saddle_point()


def test_image_refiner_is_settable():
    assert chess_corners.DetectorConfig().refiner.payload.radius == 3
    cfg = chess_corners.DetectorConfig.chess()
    assert cfg.refiner is None
    cfg = cfg.with_refiner(chess_corners.ImageRefiner.saddle_point())
    assert cfg.refiner.kind == "saddle_point"
    cfg.refiner = None
    assert cfg.refiner is None
    assert cfg.with_refiner(chess_corners.ImageRefiner.saddle_point()).without_refiner().refiner is None


def test_chess_center_of_mass_is_mutated_in_place():
    cfg = chess_corners.DetectorConfig()
    cfg.strategy.chess.center_of_mass.radius = 3
    assert cfg.strategy.chess.center_of_mass.radius == 3
    back = chess_corners.DetectorConfig.from_json(cfg.to_json())
    assert back.strategy.chess.center_of_mass.radius == 3


def test_config_roundtrip_and_print_helpers():
    cfg = chess_corners.DetectorConfig.fast()
    cfg.strategy.chess.ring = chess_corners.ChessRing.BROAD
    cfg.threshold = 4.5
    saddle = chess_corners.SaddlePointConfig()
    saddle.max_offset = 2.0
    cfg.refiner = chess_corners.ImageRefiner.saddle_point(saddle)

    encoded = cfg.to_json()
    decoded = chess_corners.DetectorConfig.from_json(encoded)

    assert decoded.to_dict() == cfg.to_dict()
    assert "threshold" in str(cfg)
    assert "_native" not in chess_corners.__all__


def test_detector_constructor_signature():
    import inspect

    sig = inspect.signature(chess_corners.Detector)
    assert "cfg" in sig.parameters

    cfg = chess_corners.DetectorConfig()
    assert isinstance(cfg.strategy.chess, chess_corners.ChessConfig)
    assert isinstance(
        cfg.strategy.chess.center_of_mass, chess_corners.CenterOfMassConfig
    )


def test_detection_report_matches_detect():
    img = _checkerboard(square_size=16, squares=20)
    for preset in ("fast", "balanced", "thorough", "chess", "radon", "radon_multiscale"):
        detector = chess_corners.Detector(getattr(chess_corners.DetectorConfig, preset)())
        report = detector.detection_report(img)
        assert report.corners == len(detector.detect(img)) > 0, preset
        last = report.window_search or report.search
        assert report.corners == last.found - report.merged_duplicates, preset
        for search in filter(None, (report.search, report.window_search)):
            removed = (
                search.removed_isolated
                + search.removed_not_saddle
                + search.removed_by_refiner
                + search.removed_below_frame_threshold
            )
            assert search.found == search.candidates - removed, preset
        assert (report.window_search is not None) == (report.search.scale < 1 or preset == "radon_multiscale")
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
        ("radon", 2.0, 0.0),
        ("radon_multiscale", 1.0, 0.5),
    ):
        detector = chess_corners.Detector(getattr(chess_corners.DetectorConfig, preset)())
        response = detector.response_map(img)
        assert (response.scale, response.origin) == (scale, origin), preset
        assert response.map.dtype == np.float32
        assert response.map.shape == tuple(int(n * scale) for n in img.shape), preset
        search = detector.detection_report(img).search
        assert search.strongest_response == response.map.max(), preset


def test_deprecated_response_maps():
    img = _checkerboard(square_size=16, squares=8)
    detector = chess_corners.Detector()
    with pytest.warns(DeprecationWarning, match="response_map"):
        response = detector.chess_response(img)
    assert (response.dtype, response.shape) == (np.float32, img.shape)
    assert response.max() > 0.0
    with pytest.warns(DeprecationWarning, match="response_map"):
        heatmap = detector.radon_heatmap(img)
    assert (heatmap.dtype, heatmap.shape) == (np.float32, (2 * img.shape[0], 2 * img.shape[1]))
    assert heatmap.max() > 0.0


def test_typed_config_passes_through_ffi_directly():
    """Native typed `DetectorConfig` reaches the detector without JSON serialization."""

    img = _checkerboard(square_size=16, squares=8)
    cfg = chess_corners.DetectorConfig()
    cfg.threshold = 0.1
    scfg = chess_corners.SaddlePointConfig()
    scfg.max_offset = 1.75
    cfg.refiner = chess_corners.ImageRefiner.saddle_point(scfg)

    result = chess_corners.Detector(cfg).detect(img)
    assert isinstance(result, chess_corners.Detections)
    assert result.xy.dtype == np.float32


def test_invalid_cfg_type_raises_type_error():
    with pytest.raises(TypeError):
        # Plain dicts aren't accepted at the FFI boundary; they must
        # be converted to a DetectorConfig first via DetectorConfig.from_dict().
        chess_corners.Detector({"merge_radius": 2.0})


def test_unknown_top_level_keys_rejected():
    with pytest.raises(chess_corners.ConfigError, match="unknown keys"):
        chess_corners.DetectorConfig.from_dict({"unexpected": 1})


def test_descriptor_mode_on_top_level_rejected():
    with pytest.raises(chess_corners.ConfigError, match="descriptor_mode"):
        chess_corners.DetectorConfig.from_dict(
            {"descriptor_mode": "canonical"}
        )


def test_refiner_on_top_level_rejects_non_image_refiners():
    with pytest.raises(chess_corners.ConfigError, match="refiner"):
        chess_corners.DetectorConfig.from_dict(
            {"refiner": {"center_of_mass": {}}}
        )


def test_detection_strategy_factory_and_accessor():
    """`from_radon` factory builds a radon-variant strategy with the right tag."""

    cfg = chess_corners.DetectorConfig()
    cfg.strategy = chess_corners.DetectionStrategy.from_radon(
        chess_corners.RadonConfig()
    )

    assert cfg.strategy.kind == "radon"
    assert cfg.strategy.chess is None
    assert cfg.strategy.radon is not None
    assert isinstance(cfg.strategy.radon, chess_corners.RadonConfig)


def test_multiscale_tagged_class_single_scale():
    cfg = chess_corners.DetectorConfig.chess()
    ms = cfg.multiscale
    assert ms.kind == "single_scale"
    with pytest.raises(AttributeError):
        _ = ms.levels
    with pytest.raises(AttributeError):
        _ = ms.min_size


def test_multiscale_tagged_class_pyramid():
    """Multiscale pyramid variant exposes its tuning fields."""

    cfg = chess_corners.DetectorConfig.fast()
    ms = cfg.multiscale
    assert ms.kind == "pyramid"
    assert ms.levels == 2
    assert ms.min_size == 128
    assert ms.refinement_radius == 3


def test_multiscale_factories():
    single = chess_corners.MultiscaleConfig.single_scale()
    assert single.kind == "single_scale"

    pyramid = chess_corners.MultiscaleConfig.pyramid(
        levels=4, min_size=96, refinement_radius=2
    )
    assert pyramid.kind == "pyramid"
    assert pyramid.levels == 4
    assert pyramid.min_size == 96
    assert pyramid.refinement_radius == 2


def test_detector_config_roundtrip():
    """config() / apply_config() round-trip and buffer reuse."""
    img = _checkerboard(square_size=16, squares=8)

    cfg = chess_corners.DetectorConfig.chess()
    cfg.threshold = 0.1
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


def test_radon_multiscale_classmethod():
    """DetectorConfig.radon_multiscale() builds a valid radon+multiscale config."""

    img = _checkerboard(square_size=16, squares=8)
    cfg = chess_corners.DetectorConfig.radon_multiscale()

    # Config shape checks.
    assert cfg.strategy.kind == "radon"
    assert cfg.multiscale.kind == "pyramid"

    # End-to-end: detector must produce at least some corners.
    cfg.threshold = 0.05
    result = chess_corners.Detector(cfg).detect(img)
    assert isinstance(result, chess_corners.Detections)
    assert result.xy.dtype == np.float32
    assert len(result) > 0, "radon_multiscale detector returned no corners"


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
