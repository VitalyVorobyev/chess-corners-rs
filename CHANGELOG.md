# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `Eq` and `Hash` for the enums and `SaddlePoint` of a `DetectorConfig`.
- Python: `copy` and `pickle` of configs and `Detections`, and `chess_corners.__version__`.
- JavaScript: the types accept the `Uint8ClampedArray` of a canvas.

### Removed

- The position covariance with its `Uncertainty` setting, and the image noise estimate, in the
  core crate, the facade, the CLI output and every binding. Positions, responses, axes and
  `fit_std_error` are unchanged, bit for bit. To weight corners, use one constant: about 0.05 px
  per axis. [Migration](book/src/migrating-to-3.0.md#position-covariance-and-noise-estimate).
- Every setting that no image needed at another value, with `strategy` and the preset `chess()`.
  [Migration](book/src/migrating-to-3.0.md#the-configuration).
- The Radon detector with its presets, settings, heatmaps and the feature `radon-sat-u32`, in the core
  crate, the facade and every binding. Use `thorough()`; on evenly blurred ChArUco boards without white
  insets nothing equals it. [Migration](book/src/migrating-to-3.0.md#the-radon-detector).
- What 2.2 and 2.3 deprecated: the `chess_multiscale` presets, the stand-alone upscaling functions and the
  `chess_response` maps; and the core trait `DenseDetector`.
  [Migration](book/src/migrating-to-3.0.md#other-functions-and-results).
- JavaScript: `detect_rgba`, in favour of `detectRgba`, and `defaultDetectorConfigJson` with its snake_case
  name, in favour of `new DetectorConfig().toJson()`.
- From `chess-corners-core`, everything but one function per stage (`chess_response_u8`, `find_corners`,
  `describe_corners`) and its types; from `box-image-pyramid`, `ImageBuffer` and the fields of `ImageView`,
  now methods. [Migration](book/src/migrating-to-3.0.md#chess-corners-core-and-box-image-pyramid).
- The feature `simd`, and with it the need for nightly Rust: the default build is 1.3 to 1.5 times as
  fast, measured on four x86-64 and two ARM CPUs. Also `par_pyramid` and the feature `rayon` of
  `box-image-pyramid`, because threads in the pyramid gained next to nothing in a whole frame, and
  `std` of `chess-corners-core`, which did nothing.
  [Migration](book/src/migrating-to-3.0.md#cargo-features).
- The vcpkg port. CMake can build the library from a git tag
  ([book](book/src/c-and-cpp.md#installing)).

### Changed

- **`DetectorConfig` has four fields in every language**: `threshold`, `scale`, `refiner` and `orientation`.
  `scale` (`Half`, `Full`, `Double`, `Triple`, `Quadruple`) replaces `multiscale` and `upscale`, and
  `on_reject` of the refiner replaces `on_refiner_reject`. The presets find the same corners, bit for bit.
  A new refiner on `thorough()` now drops the corners it rejects unless you set `on_reject`.
- **Saved 2.x configs no longer load.** The error says what to do;
  [the book](book/src/migrating-to-3.0.md#saved-configurations) lists every key.
- The npm package uses WebAssembly SIMD: a `balanced()` frame is 2.8 to 4.3 times as fast in Node, with the same
  corners. It needs Chrome 91, Firefox 89, Safari 16.4, Node 16.4 or newer. For older ones build it with
  `RUSTFLAGS="-C target-feature=-simd128"`.
- The [book](book/src/introduction.md) is shorter, and its addresses name the subject instead of a part number.
  The old ones redirect.
- Python: `OrientationMethod` and the new enums are classes of `enum.Enum`. They no longer equal a number.
- Python: the error for using one `Detector` in two threads at a time says so.
- JavaScript: every error is an `Error`; most were strings.
- `chess-corners-core`: `chess_response_u8` and `describe_corners` take an `ImageView`, `ImageView::from_u8_slice`
  is `new`, and `Corner::strength` is `response`.
- CLI: the default output is `<image>.corners.json` and `.png` at every scale, and an error names the image that
  cannot be read.
- C ABI version 11: `cc_config`, `cc_corner` and `cc_result` have fewer fields. Rebuild C and C++
  programs.

### Fixed

- An image too large for the memory that the platform can address gives `ChessError::ImageTooLarge`, also in
  WebAssembly, where a 9000×9000 image at four times the resolution ended in `unreachable`.
- The published crates, wheels and the source distribution contain the licence text.

## Past releases

Detailed notes for prior releases live under `docs/changelog/`.

- [2.4.0](docs/changelog/2.4.0.md) — 2027-01-01
- [2.3.0](docs/changelog/2.3.0.md) — 2026-12-31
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
