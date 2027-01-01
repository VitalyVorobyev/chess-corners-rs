# Part XIII: Migrating from 2.x to 3.0

3.0 removes what 2.x deprecated. Every configuration that remains finds the same
corners as in 2.4, bit for bit. A program that compiles against 2.4 without
deprecation warnings and saves no configurations needs only the new version number.
Exceptions are C and C++ programs, which must be rebuilt, and the items marked † below,
which gave no warning.

Each table lists the old item and what to use instead.

## 13.1 Position covariance and noise estimate

A corner no longer carries a covariance. Wherever you used it, take one constant:
about 0.05 px per axis ([Part VIII](part-08-position-error.md) says what it covers).
Position, response, axes and their `fit_std_error` are unchanged.

| 2.x | 3.0 |
|---|---|
| **Rust**: `CornerDescriptor::position_covariance`, `PositionCovariance` | nothing; use one constant |
| `DetectorConfig::uncertainty`, `with_uncertainty`, `Uncertainty`, `NoiseLevel` | delete the call |
| `estimate_noise_sigma_u8`, `Detector::last_noise_sigma`, `ChessError::InvalidNoiseSigma` | nothing |
| `chess-corners-core`: `Refiner::with_covariance`, and `position_covariance` and `noise_covariance_per_unit_variance` of `Corner` and `RefineResult` | nothing; use one constant |
| **Python**: `Detections.position_covariance` | nothing; use one constant |
| `DetectorConfig.uncertainty`, `with_uncertainty`, `Uncertainty` | delete the call |
| `estimate_noise_sigma`, `Detections.noise_sigma` | nothing |
| **JavaScript**: `ChessDetector.positionCovariance()` | nothing; use one constant |
| `DetectorConfig.uncertainty`, `withUncertainty`, `Uncertainty` | delete the call |
| `estimateNoiseSigma`, `estimateNoiseSigmaRgba`, `ChessDetector.noiseSigma()` | nothing |
| **C**: `position_covariance` and `has_position_covariance` of `cc_corner`, `cc_covariance` | nothing; use one constant |
| `uncertainty`, `has_noise_sigma` and `noise_sigma` of `cc_config`, `cc_uncertainty_t` | delete the assignment |
| `cc_estimate_noise_sigma_u8`, `noise_sigma` and `has_noise_sigma` of `cc_result` | nothing |
| **C++**: `Corner::position_covariance`, `Covariance` | nothing; use one constant |
| `Config::uncertainty`, `Uncertainty` | delete the assignment |
| `estimate_noise_sigma`, the `noise_sigma` argument of `detect` | delete the argument |
| **CLI output**: `position_covariance`, `noise_sigma` | nothing |

## 13.2 The Radon detector

ChESS is the only detector. In the
[benchmark on real images](https://github.com/VitalyVorobyev/chess-corners-rs/blob/main/docs/reference/real-benchmark.md#radon-against-chess),
`thorough()` finds more corners than `radon()` in seven of eight classes of images, and
equals it in the eighth with the settings below. What to use instead depends on the board:

| Your images | Instead of `radon()` |
|-------------|----------------------|
| Chessboard, PuzzleBoard | `thorough()`. For squares below about 8 px also `threshold` 15 and refiner radius 1. On PuzzleBoard squares of 5 px, `radon()` finds 82% of the corners, `thorough()` 60%, and 94% with these two settings. |
| Sharp ChArUco, squares of about 8 to 14 px | `thorough()` with `upscale` 4 and refiner radius 1 ([code](part-02-using-the-detector.md#212-charuco-boards-need-larger-squares)). At 11 px both find 99% of the corners; `radon()` adds 16 false corners per 100, this config 1.4. It returns more corners inside the markers, though. Use it nowhere else: it adds false corners and loses blurred ones. |
| Evenly blurred ChArUco without white insets | **Nothing equal**, see below. |
| Any, with `radon_multiscale()` | `thorough()`, about as fast: 26.0 against 27.7 ms on the 2048×1536 sample image ([release 2.3.0](https://github.com/VitalyVorobyev/chess-corners-rs/blob/v2.3.0/README.md#performance)). |

Take the `threshold` of the new preset, too. Radon's was a fraction of the strongest
response in the frame, such as 0.28; that of ChESS is an absolute floor, such as 30.

**Where you lose corners.** On evenly blurred ChArUco boards without white squares
printed inside the black ones, `radon()` finds 2 to 18 points more than
`thorough()` with `upscale` 4 and radius 1: with squares of about 11 px from a blur of σ 0.5 px on, with 15 px from
σ 1 px. This was seen with blur added to images of one board; a board with white
insets shows the reverse. On rendered chessboards of 4 to 6 px with strong blur
`radon()` finds more too, which photographs with added blur do not confirm. The
remedy is better focus or more pixels per square.

| 2.x | 3.0 |
|---|---|
| **Rust**: `DetectorConfig::radon`, `radon_multiscale` | `DetectorConfig::thorough`, see above |
| `with_radon`, `radon_detector_params`, `DetectionStrategy::Radon`, `RadonConfig`, `PeakFitMode` | delete the call |
| `ChessError::RadonThresholdAboveOne` | delete the match arm |
| `diagnostics`: `radon_heatmap_u8`, `radon_heatmap_image`, and the methods `radon_heatmap` and `radon_heatmap_u8` | `response_map_u8`, `response_map` |
| `SearchReport::removed_not_saddle`, `removed_below_frame_threshold` | nothing; they were 0 for ChESS |
| `chess-corners-core`: `RadonDetector`, `RadonDetectorParams`, `RadonBuffers`, `RadonResponseView`, `radon_response_u8`, `detect_peaks_from_radon`, the feature `radon-sat-u32` | `ChessDetector` with `ChessParams` |
| `chess-corners-core`: the trait `DenseDetector` † | the same methods on `ChessDetector` itself: delete the import |
| `DenseDetector::refine_peaks_on_image`, `refine_peaks_on_image_with_fallback` † | the functions `refine_corners_on_image`, `refine_corners_on_image_with_fallback` |
| `DenseDetector::retain_frame_peaks` † | delete the call; it changed nothing for ChESS |
| **Python**: `DetectorConfig.radon`, `radon_multiscale` | `DetectorConfig.thorough`, see above |
| `with_radon`, `RadonConfig`, `PeakFitMode`, `DetectionStrategy.from_radon` and `.radon` | delete the call |
| `Detector.radon_heatmap` | `Detector.response_map` |
| `removed_not_saddle`, `removed_below_frame_threshold` of a report | nothing |
| **JavaScript**: `DetectorConfig.radon`, `radonMultiscale` | `DetectorConfig.thorough`, see above |
| `withRadon`, `RadonConfig`, `PeakFitMode`, and `fromRadon`, `defaultRadon`, `radon`, `useRadon` and `useChess` † of `DetectionStrategy` | delete the call |
| `diagnosticsRadonHeatmap*` | `diagnosticsResponseMap`, `diagnosticsResponseMapRgba` |
| `removedNotSaddle`, `removedBelowFrameThreshold` of a report | nothing |
| **C**: `cc_config_radon`, `cc_config_radon_multiscale` | `cc_config_thorough`, see above |
| `CC_STRATEGY_RADON`, `cc_peak_fit_t`, and `ray_radius`, `image_upsample`, `response_blur_radius` and `peak_fit` of `cc_config` | delete the assignment |
| **C++**: `Config::radon`, `radon_multiscale` | `Config::thorough`, see above |
| **CLI**: `"strategy": {"radon": …}` in a config file | `--level thorough`, or the configuration above |

## 13.3 Other functions

| 2.x | 3.0 |
|---|---|
| `chess_multiscale` in Rust, Python, C and C++, `chessMultiscale` and `ChessDetector.multiscale()` in JavaScript | `balanced`, or `fast` for chessboards with squares of 14 px or more |
| **Rust**: `upscale_bilinear_u8`, `UpscaleBuffers`, `rescale_descriptors_to_input` | `DetectorConfig::with_upscale`, which also maps the corners back |
| `chess_response_u8` of `Detector::diagnostics()` | `response_map_u8` |
| **Python**: `Detector.chess_response` | `Detector.response_map` |
| **JavaScript**: `diagnosticsResponse`, `diagnosticsResponseRgba` with their `Width` and `Height` | `diagnosticsResponseMap`, `diagnosticsResponseMapRgba` |

The response map is the one that the configuration searches, so it can have another size
than the image. Take the map's `scale` into account.

## 13.4 Saved configurations

Two parts of the JSON form are gone, and loading one fails in every binding with an error
that names it.

**`uncertainty`.** 2.x wrote it into every file, also when it was `"off"`. Delete the key.

```text
`uncertainty` was removed in 3.0: corners have no position covariance; use one constant, about 0.05 px per axis
```

**`strategy` with `"radon"`.** Start from a new preset instead of editing the file, because
`threshold` and `detection` were set for Radon as well.

```text
`strategy.radon` was removed in 3.0: start from the preset `thorough`; for sharp ChArUco boards with squares of 8 to 14 px, also set `upscale` to 4 and the refiner's `radius` to 1
```

## 13.5 C and C++: ABI version 11

`cc_config`, `cc_corner` and `cc_result` have fewer fields, and `cc_abi_version()` returns
11. Rebuild against the new header. A C++ program built against the 2.x header throws on
the version check instead of reading a stale layout.

---

Next: [Part II](part-02-using-the-detector.md) walks through the API on every binding.
