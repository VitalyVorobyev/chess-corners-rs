# Migrating from 2.x to 3.0

3.0 has one detector and a configuration of four fields. Almost every program has to
change the lines that build [its configuration](#the-configuration), and every
[saved configuration](#saved-configurations) has to be rewritten once.

The corners do not change: `fast()`, `balanced()`, `thorough()` and every other
configuration that remains finds the same corners as in 2.4, bit for bit. A program that
uses a preset as it is, with at most another `threshold` and no orientation fit, needs only
the new version number (C and C++ programs must be [rebuilt](#c-and-c-abi-version-11)).

Each table lists the old item and what to use instead. Items marked † gave no deprecation
warning in 2.4.

## Coming from 1.x

Go straight to 3.0 with two guides: first the one
[from 1.x to 2.0](https://github.com/VitalyVorobyev/chess-corners-rs/blob/v2.4.0/book/src/part-12-migrating-to-2.0.md),
then this one. In the older guide, skip what concerns the position covariance, the noise level
and the Radon detector, because 3.0 removes them.

## Position covariance and noise estimate

A corner no longer carries a covariance. Wherever you used it, take one constant:
about 0.05 px per axis ([Position error](subpixel-refinement.md#position-error) says what it covers).
Position, response, axes and their `fit_std_error` are unchanged.

| 2.x | 3.0 |
|---|---|
| **Rust**: `CornerDescriptor::position_covariance`, `PositionCovariance` | nothing; use one constant |
| `DetectorConfig::uncertainty`, `with_uncertainty`, `Uncertainty`, `NoiseLevel` | delete the call |
| `estimate_noise_sigma_u8`, `Detector::last_noise_sigma`, `ChessError::InvalidNoiseSigma` | nothing |
| `chess-corners-core`: `position_covariance` and `noise_covariance_per_unit_variance` of `Corner` | nothing; use one constant |
| **Python**: `Detections.position_covariance` | nothing; use one constant |
| `DetectorConfig.uncertainty`, `with_uncertainty`, `Uncertainty` | delete the call |
| `estimate_noise_sigma`, `Detections.noise_sigma` | nothing |
| **JavaScript**: `ChessDetector.positionCovariance()` | nothing; use one constant |
| `DetectorConfig.uncertainty`, `withUncertainty`, `Uncertainty` | delete the call |
| `estimateNoiseSigma`, `estimateNoiseSigmaRgba`, also as `estimate_noise_sigma` and `estimate_noise_sigma_rgba`, `ChessDetector.noiseSigma()` | nothing |
| **C**: `position_covariance` and `has_position_covariance` of `cc_corner`, `cc_covariance` | nothing; use one constant |
| `uncertainty`, `has_noise_sigma` and `noise_sigma` of `cc_config`, `cc_uncertainty_t`, `CC_UNCERTAINTY_OFF`, `CC_UNCERTAINTY_PROPAGATED` | delete the assignment |
| `cc_estimate_noise_sigma_u8`, `noise_sigma` and `has_noise_sigma` of `cc_result` | nothing |
| **C++**: `Corner::position_covariance`, `Covariance` | nothing; use one constant |
| `Config::uncertainty`, `Uncertainty` | delete the assignment |
| `estimate_noise_sigma`, the `noise_sigma` argument of `detect` | delete the argument |
| **CLI output**: `position_covariance`, `noise_sigma` | nothing |

## The Radon detector

ChESS is the only detector. In the
[benchmark on real images](https://github.com/VitalyVorobyev/chess-corners-rs/blob/main/docs/reference/real-benchmark.md#radon-against-chess),
`thorough()` finds more corners than `radon()` in seven of eight classes of images, and
equals it in the eighth with the settings below. What to use instead depends on the board:

| Your images | Instead of `radon()` |
|-------------|----------------------|
| Chessboard, PuzzleBoard | `thorough()`. For squares below about 8 px also `threshold` 15 and refiner radius 1. On PuzzleBoard squares of 5 px, `radon()` finds 82% of the corners, `thorough()` 60%, and 94% with these two settings. |
| Sharp ChArUco, squares of about 8 to 14 px | `thorough()` with the scale `Quadruple` and refiner radius 1 ([code](using-the-detector.md#charuco-boards-need-larger-squares)). At 11 px both find 99% of the corners; `radon()` adds 16 false corners per 100, this config 1.4. It returns more corners inside the markers, though. Use it nowhere else: it adds false corners and loses blurred ones. |
| Evenly blurred ChArUco without white insets | **Nothing equal**, see below. |
| Any, with `radon_multiscale()` | `thorough()`, about as fast: 26.0 against 27.7 ms on the 2048×1536 sample image ([release 2.3.0](https://github.com/VitalyVorobyev/chess-corners-rs/blob/v2.3.0/README.md#performance)). |

Take the `threshold` of the new preset, too. Radon's was a fraction of the strongest
response in the frame, such as 0.28; that of ChESS is an absolute floor, such as 30.

**Where you lose corners.** On evenly blurred ChArUco boards without white squares
printed inside the black ones, `radon()` finds 2 to 18 points more than
`thorough()` with the scale `Quadruple` and radius 1: with squares of about 11 px from a blur of σ 0.5 px on, with 15 px from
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
| `chess-corners-core`: `RadonDetector`, `RadonDetectorParams`, `RadonBuffers`, `RadonResponseView`, `radon_response_u8`, `detect_peaks_from_radon`, the feature `radon-sat-u32`, the trait `DenseDetector` † | the [three functions](#chess-corners-core-and-box-image-pyramid) that are left |
| **Python**: `DetectorConfig.radon`, `radon_multiscale` | `DetectorConfig.thorough`, see above |
| `with_radon`, `RadonConfig`, `PeakFitMode`, `DetectionStrategy.from_radon` and `.radon` | delete the call |
| `Detector.radon_heatmap` | `Detector.response_map` |
| `removed_not_saddle`, `removed_below_frame_threshold` of a report | nothing |
| **JavaScript**: `DetectorConfig.radon`, `radonMultiscale` | `DetectorConfig.thorough`, see above |
| `withRadon`, `RadonConfig`, `PeakFitMode`, and `fromRadon`, `defaultRadon`, `radon`, `useRadon` and `useChess` † of `DetectionStrategy` | delete the call |
| `diagnosticsRadonHeatmap`, `diagnosticsRadonHeatmapRgba`, `diagnosticsRadonHeatmapWidth`, `diagnosticsRadonHeatmapHeight`, `diagnosticsRadonHeatmapScale` | `diagnosticsResponseMap`, `diagnosticsResponseMapRgba` |
| `removedNotSaddle`, `removedBelowFrameThreshold` of a report | nothing |
| **C**: `cc_config_radon`, `cc_config_radon_multiscale` | `cc_config_thorough`, see above |
| `CC_STRATEGY_RADON`, `cc_peak_fit_t`, `CC_PEAK_FIT_PARABOLIC`, `CC_PEAK_FIT_GAUSSIAN`, and `ray_radius`, `image_upsample`, `response_blur_radius` and `peak_fit` of `cc_config` | delete the assignment |
| **C++**: `Config::radon`, `radon_multiscale` | `Config::thorough`, see above |
| **CLI**: `"strategy": {"radon": …}` in a config file | `--level thorough`, or the configuration above |

## The configuration

`strategy`, `multiscale`, `upscale`, `detection` and `merge_radius` are gone, and what
happens to a rejected corner is a setting of the refiner. Four fields are left:

| Field | Values |
|---|---|
| `threshold` | as before |
| `scale` | `Half`, `Full`, `Double`, `Triple`, `Quadruple`: the resolution at which corners are searched |
| `refiner` | `SaddlePoint` with `radius` and `on_reject`, or none |
| `orientation` | `RingFit`, `DiskFit`, or none |

```rust
// 2.x
let mut window = SaddlePointConfig::default();
window.radius = 1;
let cfg = DetectorConfig::thorough()
    .with_upscale(UpscaleConfig::Fixed(4))
    .with_refiner(ImageRefiner::SaddlePoint(window))
    .with_orientation_method(OrientationMethod::DiskFit);

// 3.0
let cfg = DetectorConfig::thorough()
    .with_scale(SearchScale::Quadruple)
    .with_refiner(SaddlePoint::new(1).with_on_reject(OnReject::KeepCenterOfMass))
    .with_orientation(OrientationMethod::DiskFit);
```

Three things to watch, because a program that compiles can still find other corners:

- **Changing the radius of `thorough()`.** `thorough()` keeps the corners its refiner
  rejects. In 2.x that stayed when you set another refiner. Now it is part of the refiner,
  so a new one drops them unless you say `KeepCenterOfMass`, as above.
- **The radius has no default.** `ImageRefiner::saddle_point()` and
  `SaddlePointConfig::default()` had radius 2, not the 3 of `balanced()`. Write
  `SaddlePoint::new(2)` for the same corners.
- **Plain JavaScript ignores an old field name.** `cfg.orientationMethod = …` sets nothing;
  the field is `cfg.orientation`. TypeScript reports it.

| 2.x † | 3.0 |
|---|---|
| `multiscale`: single scale, or a pyramid with 1 level | delete the call |
| `multiscale`: a pyramid with 2 levels, as in `fast()` | `scale` `Half` |
| `multiscale`: a pyramid with 3 or more levels | delete the call. The full resolution is then searched, which finds more corners and takes longer. `Half` can find far fewer than 2.x did: 3 instead of 82 on `testimages/small.png`, where `Full` finds 163 |
| `upscale` 2, 3, 4 | `scale` `Double`, `Triple`, `Quadruple` |
| `upscale` together with a pyramid | `scale` `Double`, `Triple` or `Quadruple`: at least as many corners, in more time |
| `on_refiner_reject` of the ChESS strategy | `on_reject` of the refiner |
| `orientation_method` | `orientation` |
| The preset `chess()` | `balanced()` with `threshold` 30 and no refiner |
| `strategy`, `DetectionStrategy`, `ChessConfig`, `cc_strategy_t`, `CC_STRATEGY_CHESS` | delete the call; ChESS is the only detector |

If your code enlarges the image itself, set `scale` instead. The corners then move a little: the refiner reads
your image, not the enlarged copy, so its window covers more of the board. On sharp ChArUco squares below about
20 px use radius 1, so that the window does not reach the markers.

These settings are constants now, with the values of `fast()`, `balanced()` and `thorough()`:

| 2.x | 3.0 |
|---|---|
| `nms_radius`, `min_cluster_size` of `detection`; `DetectionParams`, `with_detection` (`withDetection`) | 2 and 2 |
| `merge_radius` (`mergeRadius`), `with_merge_radius` (`withMergeRadius`) | 3 px |
| `levels`, `min_size`, `refinement_radius` of the pyramid | 2, 128 px and 3 px |
| `max_offset`, `det_margin`, `min_abs_det` of the saddle point | 1.5 px and 0.001; the third had no effect of its own |
| `radius` of `center_of_mass` | 2 |
| `ring`, `ChessRing`; `chess_ring`, `cc_chess_ring_t`, `CC_CHESS_RING_CANONICAL`, `CC_CHESS_RING_BROAD` in C | the canonical one. In place of the broad ring lower the `threshold` |

The names in each language:

| 2.x † | 3.0 |
|---|---|
| **Rust**: `with_multiscale`, `with_upscale`, `MultiscaleConfig`, `UpscaleConfig` | `with_scale`, `SearchScale` |
| `with_chess`, `OnRefinerReject` | `OnReject`, in the refiner |
| `ImageRefiner::SaddlePoint(cfg)`, `SaddlePointConfig` | `SaddlePoint::new(radius)` |
| `with_orientation_method` | `with_orientation` |
| `ChessError::Upscale`, `UpscaleError` | `ChessError::ImageTooLarge` |
| `ChessError`: `InvalidCenterOfMassRadius`, `InvalidMergeRadius`, `InvalidSaddlePointValue`, `UnreachableClusterSize`, `ZeroPyramidLevels` | delete the match arm |
| `DetectorConfig::chess_params` | nothing |
| **Python**: `MultiscaleConfig`, `UpscaleConfig`, `with_multiscale`, `with_upscale` | `SearchScale`, `with_scale` |
| `ImageRefiner.saddle_point(cfg)`, `SaddlePointConfig` | `SaddlePoint(radius, on_reject)` |
| `OnRefinerReject`, `with_chess` | `OnReject`, in the refiner |
| `with_orientation_method` | `with_orientation` |
| `pretty()`, `print()` of a config | `to_json(indent=2)`, `print(cfg)` |
| `OrientationMethod.RING_FIT == 0`, `int(…)` | the enums are classes of `enum.Enum`, with the names in JSON as values: `"ring_fit"` |
| **JavaScript**: `MultiscaleConfig`, `UpscaleConfig`, `withMultiscale`, `withUpscale` | `SearchScale`, `withScale` |
| `ImageRefiner.saddlePointWith(cfg)`, `SaddlePointConfig` | `new SaddlePoint(radius, onReject)` |
| `OnRefinerReject`, `withChess`, `cfg.strategy.chess.onRefinerReject` | `OnReject`, in the refiner |
| `orientationMethod`, `withOrientationMethod` | `orientation`, `withOrientation` |
| **C, C++**: `multiscale`, `pyramid_levels`, `upscale_factor` | `scale`, one of `CC_SCALE_*`. None is `0`, so a `cc_config` filled with zeros is an error |
| `refiner_radius` `0` for the default | write `2` |
| `on_refiner_reject`, `cc_on_refiner_reject_t`, `CC_ON_REFINER_REJECT_DROP`, `CC_ON_REFINER_REJECT_KEEP_CENTER_OF_MASS` | `on_reject`, `CC_ON_REJECT_*` |
| `orientation_method` | `orientation`, with the same constants |
| `CC_ERR_UPSCALE` | `CC_ERR_INVALID_CONFIG` for an unknown scale |
| `cc_config_chess`, `Config::chess` | `cc_config_balanced` with `threshold` 30 and `CC_IMAGE_REFINER_NONE` |
| **CLI**: `--upscale-factor`, `--pyramid-levels` | `--scale` |
| `--refiner none`, `--refiner saddle_point` | `--no-refiner`, `--refiner-radius 2` |
| `--on-refiner-reject` | `--on-reject` |
| `--pyramid-min-size`, `--refinement-radius`, `--merge-radius`, `--chess-ring`, `--nms-radius`, `--min-cluster-size` | delete the flag |

## Saved configurations

Every complete configuration file of 2.x has keys that 3.0 does not know, and 2.x wrote all
of them. Such a file no longer loads. This is the whole change for `thorough()`:

```json
{
  "strategy": {
    "chess": {
      "ring": "canonical",
      "center_of_mass": { "radius": 2 },
      "on_refiner_reject": "keep_center_of_mass"
    }
  },
  "threshold": 30.0,
  "detection": { "nms_radius": 2, "min_cluster_size": 2 },
  "multiscale": "single_scale",
  "upscale": { "fixed": 2 },
  "refiner": {
    "saddle_point": {
      "radius": 2, "det_margin": 0.001, "max_offset": 1.5, "min_abs_det": 0.0001
    }
  },
  "orientation_method": "ring_fit",
  "merge_radius": 3.0,
  "uncertainty": "off"
}
```

becomes

```json
{
  "threshold": 30.0,
  "scale": "double",
  "refiner": { "saddle_point": { "radius": 2, "on_reject": "keep_center_of_mass" } },
  "orientation": "ring_fit"
}
```

| Key of 2.x | 3.0 |
|---|---|
| `threshold` | the same |
| `strategy.chess.on_refiner_reject` | `refiner.saddle_point.on_reject`, with the same values |
| `strategy.chess.ring`, `strategy.chess.center_of_mass` | delete |
| `strategy.radon` | start from a [new preset](#the-radon-detector), because `threshold` and `detection` were set for Radon as well |
| `detection`, `merge_radius` | delete |
| `multiscale`: `"single_scale"`, or a pyramid with `levels` 1 | delete |
| `multiscale`: a pyramid with `levels` 2 | `"scale": "half"`, unless `upscale` is set |
| `multiscale`: a pyramid with `levels` 3 or more | delete. The full resolution is then searched, which finds more corners and takes longer |
| `upscale`: `"disabled"` | delete |
| `upscale`: `{"fixed": 2}`, `3`, `4` | `"scale": "double"`, `"triple"`, `"quadruple"` |
| `refiner.saddle_point.radius` | the same. It is required. Where only the radius is missing, 2.x used 2; in a file without `refiner` it used 3 |
| `refiner.saddle_point`: `max_offset`, `det_margin`, `min_abs_det` | delete |
| `"refiner": null` | the same |
| `orientation_method` | `orientation`, with the same values |
| `uncertainty` | delete |

A partial file without any of the deleted keys still loads, and by itself it means the same. Laid over
another configuration it can mean something else, because a `refiner` now carries `on_reject`:
`{"refiner": {"saddle_point": {"radius": 2}}}` over `thorough()` kept its rejected corners in 2.x and
drops them now. Write `on_reject` in such a file.

If the file came from a preset, load the preset instead. `chess()` is
`{"threshold": 30.0, "refiner": null}`.

Loading an old file fails in every binding with an error that names the first old key and
what replaces it, such as:

```text
this is a configuration of chess-corners 2.x, which has other keys than 3.0.
`multiscale`: in place of a pyramid with `levels` 2, write `"scale": "half"`, unless
`upscale` is set; otherwise leave it out. In place of 3 or more levels, the full
resolution is then searched, which finds more corners and takes longer.
For the other keys see
https://vitalyvorobyev.github.io/chess-corners-rs/book/migrating-to-3.0.html
```

## Other functions and results

| 2.x | 3.0 |
|---|---|
| `chess_multiscale` in Rust, Python and C++, `cc_config_chess_multiscale` in C, `chessMultiscale` and `ChessDetector.multiscale()` in JavaScript | `balanced`, or `fast` for chessboards with squares of 14 px or more |
| **Rust**: `upscale_bilinear_u8`, `UpscaleBuffers`, `rescale_descriptors_to_input` | `DetectorConfig::with_scale`, which also maps the corners back |
| `chess_response_u8` in `diagnostics`, and the method of `Detector::diagnostics()` | `response_map_u8` |
| **Python**: `Detector.chess_response` | `Detector.response_map` |
| **JavaScript**: `diagnosticsResponse`, `diagnosticsResponseRgba`, `diagnosticsResponseWidth`, `diagnosticsResponseHeight` | `diagnosticsResponseMap`, `diagnosticsResponseMapRgba` |
| `default_detector_config_json`, `defaultDetectorConfigJson` † | `new DetectorConfig().toJson()` |
| `detect_rgba` † | `detectRgba` |
| `diagnostics_response`, `diagnostics_response_rgba`, `diagnostics_response_width`, `diagnostics_response_height`, `diagnostics_radon_heatmap`, `diagnostics_radon_heatmap_rgba`, `diagnostics_radon_heatmap_width`, `diagnostics_radon_heatmap_height`, `diagnostics_radon_heatmap_scale` | `diagnosticsResponseMap`, `diagnosticsResponseMapRgba` |
| An error caught as a string, such as `e.includes(…)` † | every error is an `Error`: `e.message` |
| **CLI**: `board.multiscale.corners.json` and `.png`, the default output with a pyramid † | `board.corners.json` and `.png`, at every scale |

The response map is the one that the configuration searches, so it can have another size
than the image. Take the map's `scale` into account.

The npm package uses WebAssembly SIMD and needs Chrome 91, Firefox 89, Safari 16.4, Node 16.4 or newer.
In an older browser `init()` rejects with a `WebAssembly.CompileError`. Its
[README](https://github.com/VitalyVorobyev/chess-corners-rs/blob/main/crates/chess-corners-wasm/README.md)
says how to build a package without SIMD.

## C and C++: ABI version 11

`cc_config`, `cc_corner` and `cc_result` have fewer fields, the status codes after
`CC_ERR_DIMENSION_MISMATCH` have other values, and `cc_abi_version()` returns 11. Rebuild
against the new header. A C++ program built against the 2.x header throws on the version
check instead of reading a stale layout.

The vcpkg port is gone; CMake can build the library from a git tag
([how](c-and-cpp.md#installing)).

## chess-corners-core and box-image-pyramid

Skip this section if you depend on `chess-corners` only.

`chess-corners-core` has one function per stage: `chess_response_u8`, `find_corners`,
`describe_corners`. Together they give the corners of `chess-corners` at the scale `Full`.

| 2.x † | 3.0 |
|---|---|
| `find_corners_u8`, `detect_corners_from_response`, `detect_corners_from_response_with_refiner` | `find_corners`, which also merges corners within 3 px of each other, then `describe_corners` |
| `ChessDetector`, `ChessBuffers` | the three functions; `chess_corners::Detector` to reuse buffers |
| `ChessParams`, `CenterOfMassConfig`, `SaddlePointConfig`, `RefinerKind` | the threshold is an argument; `SaddlePointRefiner::new(radius)` |
| `chess_response_u8(img, w, h, &params)` | `chess_response_u8(image)` with an `ImageView` |
| `describe_corners(img, w, h, radius, corners, method)` | `describe_corners(image, &corners, method)` with an `ImageView` |
| `ImageView::from_u8_slice` | `ImageView::new` |
| `Corner::strength` | `Corner::response` |
| `CenterOfMassRefiner` | `find_corners` with the refiner `None` |
| `chess_response_u8_patch` | `chess_response_u8`, or `Detector::detect_u8_roi` of `chess-corners` |
| `detect_peaks_from_response_with_refine_radius`, `refine_corners_on_image`, `refine_corners_on_image_with_fallback`, `merge_corners_simple`, `CornerRefiner`, `Refiner`, `RefineContext`, `RefineResult`, `RefineStatus`, `fit_axes_at_point`, `AxisFitResult`, `FrameMap` | nothing public |
| `ImageView::with_origin`, `origin`, `supports_patch`, `sample`, `sample_bilinear`; `ResponseMap::new`, `data_mut` | nothing |
| `box-image-pyramid`: the fields `width`, `height` and `data` of `ImageView` | the methods of the same names |
| `box-image-pyramid`: `ImageBuffer` | nothing; no public function used it |

## Cargo features

Cargo reports an error for a feature that no longer exists. Results never depended on features.

| 2.x | 3.0 |
|---|---|
| `simd` | delete, and use stable Rust. The default build is faster: in a `balanced()` frame, `simd` took 1.3 to 1.5 times as long on every CPU measured |
| `par_pyramid`; `box-image-pyramid`: `rayon` | delete. Threads in the pyramid saved at most about 0.25 ms of a frame, or made it slower. `rayon` of `chess-corners` stays |
| `chess-corners-core`: `std` | delete; it did nothing |
