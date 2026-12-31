# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Deprecated

All of this works unchanged until 3.0, which removes it. A
[benchmark on real images](docs/reference/real-benchmark.md) showed that ChESS matches or beats Radon on
images as photographed. No other value of the settings below wins: where one finds more corners, it adds too many
false ones, or another preset finds still more.

- The Radon detector: `radon()`, `radon_multiscale()`, the Radon strategy with its settings, the
  `radon-sat-u32` feature and the Radon items of `chess-corners-core`. Use `thorough()`; for sharp ChArUco
  squares of about 8 to 14 px, and only there, with `upscale` 4 and refiner radius 1. Evenly blurred ChArUco
  boards have no equal replacement:
  [Replacing the Radon detector](book/src/part-02-using-the-detector.md#213-replacing-the-radon-detector).
- Settings that become constants. Remove them from your code; the value in brackets is the one that stays:
  `nms_radius` (2), `min_cluster_size` (2), `merge_radius` (3), the pyramid's `levels` (2), `min_size` (128) and
  `refinement_radius` (3), the saddle point's `max_offset` (1.5), `det_margin` (0.001) and `min_abs_det` (0.0001),
  `center_of_mass.radius` (2). For a pyramid, start from `fast()`; instead of
  one level, use the single scale.
- The broad ring, `ChessRing::Broad`, and with it the `ring` setting. On strongly blurred images lower the
  threshold to 30 instead.

## Past releases

Detailed notes for prior releases live under `docs/changelog/`.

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
