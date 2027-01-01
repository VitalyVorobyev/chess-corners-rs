# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Removed

- The position covariance with its `Uncertainty` setting, and the image noise estimate, in the
  core crate, the facade, the CLI output and every binding. Positions, responses, axes and
  `fit_std_error` are unchanged, bit for bit. To weight corners, use one constant: about 0.05 px
  per axis. [Migration](book/src/part-13-migrating-to-3.0.md#131-position-covariance-and-noise-estimate).
- The Radon detector with its presets, settings, heatmaps and the feature `radon-sat-u32`, in the core
  crate, the facade and every binding. Use `thorough()`; on evenly blurred ChArUco boards without white
  insets nothing equals it. [Migration](book/src/part-13-migrating-to-3.0.md#132-the-radon-detector).
- What 2.2 and 2.3 deprecated: the `chess_multiscale` presets, the stand-alone upscaling functions and the
  `chess_response` maps; and the core trait `DenseDetector`, whose methods are now on `ChessDetector`.
  [Migration](book/src/part-13-migrating-to-3.0.md#133-other-functions).

### Changed

- **A saved config with the key `uncertainty` or the strategy `radon` no longer loads.** 2.x wrote
  `uncertainty` into every file; delete it. The error names the setting and says what to do.
- C ABI version 11: `cc_config`, `cc_corner` and `cc_result` have fewer fields. Rebuild C and C++
  programs.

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
