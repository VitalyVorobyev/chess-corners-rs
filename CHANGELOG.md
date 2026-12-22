# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `DetectorConfig::validate` checks a config without building a detector, and
  `ChessError` has a variant for each value it rejects.
- `chess-corners-core`: `FrameMap` maps positions between an image and a scaled
  copy of it, `RefineContext::response_frame` says where a response map sits
  relative to the image, and `DenseDetector::localize_peaks` refines peaks
  found on such a copy in the image itself.

### Changed

- `Detector::new` and `Detector::set_config` (and the Python, WASM and C
  bindings and the CLI) reject configs that could only fail or return no
  corners: a negative or non-finite `threshold`, a Radon `threshold` above
  `1`, a pyramid with `levels = 0`, a negative or non-finite `merge_radius`, a
  `min_cluster_size` larger than the suppression window holds, a negative
  center-of-mass radius, a saddle-point radius below `1`, and negative or
  non-finite saddle-point values. In particular, a ChESS config switched to
  Radon needs its own threshold: `cfg.with_radon(|_| {}).with_threshold(0.28)`.
- Python: `Detector(cfg)` and `Detector.apply_config(cfg)` raise `ConfigError`,
  a subclass of the `ValueError` they raised before.
- The CLI accepts `merge_radius`, `refinement_radius` and `min_size` of `0`,
  as the library does.
- ChESS detection is several times faster in builds without the nightly `simd`
  feature, which includes the Python wheels and default Cargo builds: a
  single-scale frame takes about a third to a seventh of the time on Apple
  Silicon. The corners are unchanged, bit for bit. The npm package gains less.

- With `upscale`, the image refiner now fits the input image instead of the
  upscaled copy. On synthetic boards with the saddle-point refiner at 2×,
  position error falls by about half on blurred and defocused images and by
  15% on low-contrast ones, where 5–6% of the corners are no longer lost.
  These corners also report a position covariance.
- With `upscale`, `merge_radius` is in input pixels, as documented; it was in
  upscaled pixels. Boards with squares of about 3 px need a smaller value
  (`1.5`).
- Multiscale detection finds more corners, mainly on small squares, and can
  report more false ones on textured images.

### Fixed

- Multiscale detection lost corners in three ways: an image refiner could
  reject a corner on the coarse level, the search window in the full image was
  off-centre, and the window's margin was larger than needed.
- A very large `refinement_radius` overflowed. It now searches the whole
  image.
- With the `par_pyramid` and `simd` features together, up to 15 columns at the
  right edge of each reduced pyramid level repeated the left edge of the image.
- Multiscale detection on an image whose short side is below the pyramid's
  `min_size` (128 in the presets) returned no corners. It now detects at full
  resolution, like the single-scale presets.
- Images smaller than the ChESS sampling ring, empty ones included, caused a
  panic; they now have no corners.
- `Detector::detect_u8_roi` and `detect_roi` misread ROI bounds of 2³¹ and
  above. Every bound is now clamped to the image.
- A small `merge_radius` could exhaust memory. Merging now needs memory
  proportional to the number of corners only.
- Python: `from_dict` and `from_json` wrapped integers outside a field's range
  (`levels: 256` became `0`). They now raise `ConfigError` naming the key, as
  they do for numbers beyond the 32-bit float range.
- WASM: the RGBA entry points and `diagnosticsResponse` trapped on a buffer
  whose length does not match the image size. They now throw an error, and
  sizes whose product exceeds 32 bits are rejected everywhere.
- The `radon-sat-u32` feature rejected images above about 16 megapixels. It
  now accepts any image up to 16.8 million pixels on the longer side of the
  Radon working image.

## Past releases

Detailed notes for prior releases live under `docs/changelog/`.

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
