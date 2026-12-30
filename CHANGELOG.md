# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `box-image-pyramid`: `PyramidBuffers`, `Pyramid` and `PyramidLevel` implement
  `Debug`.
- **A detection report** for "it found nothing" and "it found too many": the size of the
  searched image, the strongest response and the threshold, and how many corner candidates
  each stage dropped. `Detector::diagnostics().report_u8(..)` in Rust,
  `Detector.detection_report(..)` in Python, `diagnosticsReport(..)` in JavaScript,
  `--report` in the CLI. The book reads two reports line by line (Part II).
- The response map that the active configuration searches, with its scale:
  `diagnostics().response_map_u8(..)`, `response_map(..)`, `diagnosticsResponseMap(..)`.
- **Detection in a region of interest from Python, JavaScript, C and C++.** It
  returns the corners the whole image gives there, in full-image coordinates.
  - Python: `Detector.detect(image, roi=(x0, y0, x1, y1))`.
  - JavaScript: `detectRoi(pixels, width, height, x0, y0, x1, y1)`, and
    `detectRgbaRoi` for RGBA pixels.
  - C: `cc_detector_detect_u8_roi`. C++: `Detector::detect` with a `Roi`. An empty
    ROI is the new status `CC_ERR_INVALID_ROI`.
- **A detector for C and C++ that keeps its buffers between images** and accepts
  padded rows (a row stride in bytes): `cc_detector_create`,
  `cc_detector_detect_u8` and `cc_detector_destroy` in C, the move-only
  `chess_corners::Detector` in C++. `cc_abi_version` stays `10`.

### Changed

- **The default ChESS `threshold` is now `60`, up from `30`,** in
  `DetectorConfig::balanced()` (the default) and `fast()`, on every binding, in
  the CLI, and in a JSON config without a `threshold` key. `thorough()`,
  `chess()` and the Radon presets are unchanged.
  - Fewer false corners: `testimages/mid.png` gives exactly its 77 corners
    instead of 80, and a busy texture without a board gives 45 to 52% fewer.
  - Faint corners are lost. With pixel noise of σ 5, `balanced()` finds 98%
    instead of 99% of the corners at a contrast of 30 gray levels, and 73%
    instead of 93% at 20. Blur adds to the loss: at a contrast of 40 it finds
    96.0% instead of 97.6% under a blur of σ 1.5 px (89% instead of 94% on 7 px
    squares), and 54% instead of 76% at σ 2.5 px. On sharp boards with a contrast
    of 40, and at full contrast (160) up to σ 1.5 px, recall changes by at most
    0.1%; at full contrast and σ 2.5 px, 8 px squares lose 1.6%.
  - On the dim, defocused `testimages/small.png`, `balanced()` finds 110 instead
    of 117 of the 120 scored corners, and 5 instead of 12 of the 28 corners too
    blurred, faint or close to the border to score.
  - To go back: `DetectorConfig::balanced().with_threshold(30.0)`, or
    `"threshold": 30.0` in JSON.
- The Radon detector is faster, with the same results bit for bit. On an Apple
  M4 Pro, a `radon()` frame of the three test images (720×540, 1024×576,
  2048×1536) takes 11, 18 and 91 ms on one thread instead of 14, 30 and 160 ms,
  and 2.9, 4.3 and 21 ms with `rayon` instead of 4.6, 17 and 82 ms.
  `radon_multiscale()` takes about 15 to 35% less time on one thread.
- `box-image-pyramid`: the default build is faster, most of all on x86-64 and on
  Rust 1.91. The results are the same bit for bit.
- `box-image-pyramid`: the features `rayon` and `par_pyramid` together use threads
  only for levels of a million pixels or more. Below that, threads range from
  about 13% faster to several times slower, depending on the machine.
- `box-image-pyramid`: `PyramidBuffers` keeps its memory when the image size changes.
- `OrientationMethod::DiskFit` runs on every corner. It used to cover the 80
  strongest corners of an image and return the `RingFit` angles for the rest and
  for clean corners. It now accounts for overexposed (clipped) pixels, edges
  shifted by print gain or the camera's tone curve, and unknown blur. On an overexposed
  ChArUco set the median axis error of the two cameras falls from 3.3° and 2.2° to
  0.4°. A `balanced()` frame with 584 corners takes 8 ms instead of 17 ms, one with
  1,734 corners about 40 ms instead of 33 ms. On squares below about 15 px with
  strong blur, `RingFit` leaves fewer corners far off (13 px, blur σ 3 px: 4.9%
  more than 20° off, `DiskFit` 8.8%).
- The scale of `fit_std_error` depends on the method: `DiskFit` now reports values
  3 to 5 times smaller than `RingFit`, and no 10° minimum. If you gate on it, start
  at about 3° for `DiskFit` and 15° for `RingFit`. 3° rejected none of 30,658
  correct corners in three real image sets, and 4.8% on a hard synthetic set.
  `RingFit`, the default, is unchanged in angles and errors.

### Fixed

- **Detection in a region of interest follows the whole config.**
  `Detector::detect_u8_roi` and `detect_roi` ignored `multiscale` and `upscale`,
  so `thorough()` lost its double resolution there and `fast()` its pyramid. They
  now return the corners that whole-image detection returns inside the ROI, those
  next to its edge included. With Radon a few can differ; the section on regions of
  interest in Part II of the book lists the limits.
  - Every config costs more on a small ROI, because the detector also reads the
    pixels around it: `balanced()` 18 to 30% at 32 px and 6 to 10% at 100 to
    300 px (2 to 40 µs), `fast()` up to 2 times, `radon()` 1.1 to 1.8 times.
    `thorough()` takes about 5 to 10 times longer, because it now searches at
    double resolution.
  - To search an ROI at the input resolution as before, set
    `MultiscaleConfig::SingleScale` and `UpscaleConfig::Disabled`.

### Deprecated

- `box-image-pyramid`: the feature `simd` has no effect and will be removed in 3.0.
- The older response maps, which ignore the pyramid, and for ChESS also the upscaling: use
  the response map above. In Rust `DetectorDiagnostics::{chess_response_u8,
  radon_heatmap_u8, radon_heatmap}` and the free `radon_heatmap_u8` and
  `radon_heatmap_image`; in Python `chess_response` and `radon_heatmap`, which now raise a
  `DeprecationWarning`; in JavaScript `diagnosticsResponse*` (not `diagnosticsResponseMap*`)
  and `diagnosticsRadonHeatmap*`. They return the same values as before.
- **The position covariance and the image-noise estimate behind it.** They keep
  working in 2.x, off by default as before, and will be removed in 3.0. On five
  real calibration sets 97 to 99% of the reported variance is a constant, and σ
  does not tell accurate corners from inaccurate ones: its rank correlation with
  held-out reprojection residuals is at most 0.04 on four sets, and 0.15 on the one
  it was fitted on.
  - Instead, use one constant for all corners: the localization error of the
    saddle-point refiner is about 0.05 px per axis on real images. Reprojection
    residuals are larger, because they also hold target, lens and per-view error;
    take their scale from the residual RMS of your own fit.
  - Rust: `Uncertainty`, `NoiseLevel`, `PositionCovariance`,
    `DetectorConfig::uncertainty` and `with_uncertainty`,
    `CornerDescriptor::position_covariance`, `Detector::last_noise_sigma`,
    `estimate_noise_sigma_u8` and `ChessError::InvalidNoiseSigma`. In
    `chess-corners-core` also `position_covariance` and
    `noise_covariance_per_unit_variance` on `Corner` and `RefineResult`,
    `Refiner::with_covariance` and `DenseDetector::attach_peak_covariance`.
  - Python raises a `DeprecationWarning` when the covariance is switched on, or
    when `DetectorConfig.uncertainty`, `Detections.position_covariance`,
    `Detections.noise_sigma` or `estimate_noise_sigma` is used.
  - C and C++ compilers warn about `cc_estimate_noise_sigma_u8`, and C++ also about
    `Uncertainty::propagated` and `estimate_noise_sigma`. The rest of the C header
    and the TypeScript declarations say it in comments. The C ABI is unchanged.
  - The CLI prints a warning when the config switches it on.

### Documentation

- The book has a new section, "Which config do I need?" (Part II), with one
  line of code for each common case and steps for "it found nothing" and "it
  found too many". The configuration reference after it gives the unit of each
  setting, the detector it applies to, and whether to change it.
- The quick starts for Rust, Python, JavaScript and C use `balanced()` without
  other settings. The preset docs state the smallest ChArUco squares.
- `OnRefinerReject::KeepCenterOfMass` also keeps false corners from image noise,
  as a detection without an image refiner does. Its documentation now says so and
  names the remedy, a higher `threshold`.

## Past releases

Detailed notes for prior releases live under `docs/changelog/`.

- [2.2.1](docs/changelog/2.2.1.md) — 2026-12-22
- [2.2.0](docs/changelog/2.2.0.md) — 2026-12-22
- [2.1.1](docs/changelog/2.1.1.md) — 2026-12-07
- [2.1.0](docs/changelog/2.1.0.md) — 2026-10-29
- [2.0.0](docs/changelog/2.0.0.md) — 2026-10-29
- [1.7.1](docs/changelog/1.7.1.md) — 2026-10-29
- [1.7.0](docs/changelog/1.7.0.md) — 2026-10-29
- [1.6.0](docs/changelog/1.6.0.md) — 2026-10-24
- [1.5.0](docs/changelog/1.5.0.md) — 2026-10-22
- [1.4.0](docs/changelog/1.4.0.md) — 2026-10-22
- [1.3.1](docs/changelog/1.3.1.md) — 2026-10-19
- [1.3.0](docs/changelog/1.3.0.md) — 2026-10-03
- [1.2.0](docs/changelog/1.2.0.md) — 2026-07-23
- [1.1.0](docs/changelog/1.1.0.md) — 2026-07-22
- [1.0.0](docs/changelog/1.0.0.md) — 2026-07-02
- [0.11.0](docs/changelog/0.11.0.md) — 2026-05-17
- [0.10.0](docs/changelog/0.10.0.md) — 2026-05-14
- [0.9.0](docs/changelog/0.9.0.md) — 2026-05-10
- [0.8.0](docs/changelog/0.8.0.md) — 2026-04-28
- [0.7.0](docs/changelog/0.7.0.md) — 2026-04-26
- [0.6.0](docs/changelog/0.6.0.md)
- [0.5.0](docs/changelog/0.5.0.md)
- [0.4.2](docs/changelog/0.4.2.md)
- [0.4.1](docs/changelog/0.4.1.md)
- [0.4.0](docs/changelog/0.4.0.md)
- [0.3.2](docs/changelog/0.3.2.md)
- [0.3.1](docs/changelog/0.3.1.md)
- [0.3.0](docs/changelog/0.3.0.md)
- [0.2.1](docs/changelog/0.2.1.md)
- [0.2.0](docs/changelog/0.2.0.md)
- [0.1.2](docs/changelog/0.1.2.md)
