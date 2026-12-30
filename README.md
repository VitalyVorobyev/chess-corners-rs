<h1>
  <a href="https://vitavision.dev/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="book/src/img/vv-favicon-dark.svg">
      <img src="book/src/img/vv-favicon-light.svg" alt="vitavision.dev" height="48" align="left">
    </picture>
  </a>
  &nbsp;chess-corners-rs
</h1>

Part of the [vitavision.dev](https://vitavision.dev/) computer-vision atlas.

[![CI](https://github.com/VitalyVorobyev/chess-corners-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/VitalyVorobyev/chess-corners-rs/actions/workflows/ci.yml)
[![Security audit](https://github.com/VitalyVorobyev/chess-corners-rs/actions/workflows/audit.yml/badge.svg)](https://github.com/VitalyVorobyev/chess-corners-rs/actions/workflows/audit.yml)
[![Docs](https://github.com/VitalyVorobyev/chess-corners-rs/actions/workflows/docs.yml/badge.svg)](https://vitalyvorobyev.github.io/chess-corners-rs/)
[![Live demo](https://img.shields.io/badge/demo-live-2ea44f)](https://vitavision.dev/labs/chess-corners/)

Rust workspace for detecting chessboard X-junctions: the points where
four alternating dark and bright cells meet. The main crate returns
subpixel corner positions plus a local two-axis descriptor that can be
used by calibration, pose-estimation, and overlay pipelines.

![](book/src/img/mid_chess.png)

The public Rust API, Python package, WebAssembly package, and CLI all
use the same `DetectorConfig` schema.

## What Ships

| Stage | Options | More detail |
|-------|---------|-------------|
| Detector | `ChESS` ring response, `Radon` ray-sum response | [ChESS](book/src/part-03-chess-detector.md) · [atlas](https://vitavision.dev/atlas/chess-corners), [Radon](book/src/part-04-radon-detector.md) · [atlas](https://vitavision.dev/atlas/duda-radon-corners) |
| Subpixel localization | Each detector's own localizer (ChESS center of mass, Radon peak fit), plus an optional `SaddlePoint` image refiner for either | [Localization](book/src/part-05-refiners.md) |
| Scale handling | Single-scale or coarse-to-fine 2× pyramid | [Multiscale](book/src/part-07-multiscale-and-pyramids.md) |
| Uncertainty | Per-corner position covariance (noise plus each localizer's systematic error), or `Off` | [Uncertainty](book/src/part-08-uncertainty.md) |
| Benchmarks | Synthetic sweeps and pipeline timings | [Benchmarks](book/src/part-09-benchmarks.md) |

Workspace crates:

```text
chess-corners-py       PyO3 bindings         pip: chess-corners
chess-corners-wasm     wasm-bindgen          npm: @vitavision/chess-corners
       │
       ▼
chess-corners          public Rust API, CLI, multiscale pipeline
       │
       ▼
chess-corners-core     low-level detectors, refiners, descriptors

box-image-pyramid      standalone u8 2× pyramid builder
```

`chess-corners` is the compatibility boundary. `chess-corners-core`
contains lower-level primitives for callers that need raw response maps
or custom pipelines. `box-image-pyramid` has no chess-specific
dependencies.

## Rust Quick Start

```toml
[dependencies]
chess-corners = "2.2"
image = "0.25"
```

Upgrading from 1.x? See [Migrating from 1.x to 2.0](book/src/part-12-migrating-to-2.0.md).

```rust
use chess_corners::{Detector, DetectorConfig};
use image::ImageReader;

let img = ImageReader::open("board.png")?.decode()?.to_luma8();

let cfg = DetectorConfig::balanced(); // the default; also fast() and thorough()

let mut detector = Detector::new(cfg)?;
let corners = detector.detect(&img)?;

for c in &corners {
    println!("({:.2}, {:.2})  response={:.1}", c.x, c.y, c.response);
}
```

`fast()`, `balanced()` and `thorough()` trade run time for how small the
board's squares may be.
**[Choosing a level](book/src/part-02-using-the-detector.md#21-choosing-a-level)**
shows which one your images need.

Switching detector families is a config change; the image refiner
applies to either:

```rust
let cfg = DetectorConfig::radon();
let mut detector = Detector::new(cfg)?;
let corners = detector.detect(&img)?;
```

## Output

Each Rust detection is a `CornerDescriptor`:

| Field | Meaning |
|-------|---------|
| `x`, `y` | Subpixel position in input-image pixels |
| `response` | Raw detector response at the detected peak |
| `axes` | `Option` of two local grid-axis directions, each with `fit_std_error`, the standard error of its fit in radians (a fit-quality score, not a calibrated error bound); `None` when the orientation fit is disabled |
| `position_covariance` | `Option` of the 2×2 position covariance in px² (image noise plus the localizer's systematic error); `None` under `Uncertainty::Off` (the default; select `Uncertainty::Propagated { noise }` to report it), and on upscaled input for a corner no image refiner placed ([Uncertainty](book/src/part-08-uncertainty.md)) |

The two axes are not forced to be orthogonal. This lets the descriptor
represent perspective warp and lens distortion instead of collapsing the
corner to a right-angle model. See
[Part III §3.4](book/src/part-03-chess-detector.md#34-corner-descriptors)
for the convention and derivation.

The orientation fit is the dominant per-corner cost, and it is
optional. A pipeline that recovers board geometry from corner
*positions* alone can disable it with
`DetectorConfig::without_orientation()`, which skips the fit and leaves
each descriptor's `axes` as `None`.

![Projective-warp orientation overlays](book/src/img/readme_warp_overlays.png)

Reproduce the overlay with:

```bash
python tools/render_readme_warp_overlays.py
```

## Performance

`fast()` takes 10 to 30% less time than `balanced()`, `thorough()` 3 to 7 times
as long as `balanced()`, and `radon()` 3 to 6 times as long as `thorough()`.

<!-- level-timings:begin -->
| Preset | small.png (720×540) | mid.png (1024×576) | large.png (2048×1536) |
|--------|---:|---:|---:|
| `fast()` | 0.16 ms, 3 corners | 0.48 ms, 77 corners | 3.85 ms, 548 corners |
| `balanced()` | 0.97 ms, 163 corners | 0.67 ms, 77 corners | 4.49 ms, 584 corners |
| `thorough()` | 3.75 ms, 193 corners | 4.85 ms, 85 corners | 27.56 ms, 588 corners |
| `radon()` | 13.77 ms, 72 corners | 29.92 ms, 77 corners | 156.11 ms, 279 corners |
| `radon_multiscale()` | 4.92 ms, 61 corners | 10.97 ms, 77 corners | 44.77 ms, 279 corners |

Time of one `Detector::detect_u8` call, orientation fit included: median of 14 calls in a release build of 2.2.1 on Apple M4 Pro, 1 thread, crate features: `image`. A configuration that finds fewer corners also does less work on them.
<!-- level-timings:end -->

`small.png` is a ChArUco board with squares of about 41 px. That is below the
80 px `fast()` needs on such boards, so it finds almost nothing there.

[Part IX](book/src/part-09-benchmarks.md) covers accuracy under blur and noise,
where the time goes, the feature flags, and how to measure on your machine.

## Python

```bash
python -m pip install chess-corners
```

```python
import numpy as np
import chess_corners

img = np.zeros((128, 128), dtype=np.uint8)

cfg = chess_corners.DetectorConfig.balanced()

detector = chess_corners.Detector(cfg)
det = detector.detect(img)
print(det.xy.shape)      # (N, 2) float32
print(det.response.shape) # (N,)  float32
```

`detect()` returns a `Detections` object with named arrays:

- `det.xy` — `(N, 2)` float32, subpixel corner positions (x, y) in input pixels
- `det.response` — `(N,)` float32, raw detector response at each peak
- `det.angles` — `(N, 2)` float32, `[axis0_angle, axis1_angle]` in radians `[0, π)`, or `None` when orientation is disabled
- `det.fit_std_errors` — `(N, 2)` float32, the standard error of each axis fit in radians (a fit-quality score: larger means a less reliable axis; not a calibrated error bound), or `None` when orientation is disabled
- `det.position_covariance` — `(N, 2, 2)` float32, each corner's position covariance in px²; rows are `NaN` for corners without one (`Uncertainty.off()`, the default — select `cfg.with_uncertainty(Uncertainty.propagated())` to report it — or upscaled input without an image refiner). The covariance includes a per-localizer floor measured on real images that usually dominates it there; weighting by it has not been shown to beat uniform weighting on real data

With `cfg.without_orientation()`, `det.angles` and `det.fit_std_errors` are `None`.

## JavaScript / WebAssembly

```bash
wasm-pack build crates/chess-corners-wasm --target web
```

```js
import init, { ChessDetector, DetectorConfig } from '@vitavision/chess-corners';

await init();

const cfg = DetectorConfig.balanced();
const detector = ChessDetector.withConfig(cfg);
const imageData = ctx.getImageData(0, 0, width, height);
const corners = detector.detect_rgba(imageData.data, width, height);
```

See [`crates/chess-corners-wasm/README.md`](crates/chess-corners-wasm/README.md)
for typed configuration and browser examples.

## CLI

```bash
cargo run -p chess-corners --release --bin chess-corners -- \
    run config/chess_cli_config_example.json
```

For a config file without a `detector` block, `--level fast|balanced|thorough`
selects the detector.

The CLI loads an image and JSON config, runs the detector, then writes
a JSON summary and optional overlay PNG. It reads PNG, JPEG, TIFF, BMP,
WebP and GIF input images. Useful config examples:

- [`config/chess_algorithm_config_example.json`](config/chess_algorithm_config_example.json)
  — a `DetectorConfig`, shared by Rust, Python and JavaScript.
- [`config/chess_cli_config_example.json`](config/chess_cli_config_example.json)
  — CLI input/output fields with the `DetectorConfig` under `detector`.

Every loader rejects an unknown key, at any level, with an error that
names it.

## Feature Flags

| Feature | Effect |
|---------|--------|
| `image` | `image::GrayImage` entry points, no image-format codecs |
| `rayon` | Parallel response/refinement work |
| `simd` | Explicit `std::simd` response kernels; nightly only. The ChESS response is vectorized without it |
| `par_pyramid` | With `rayon`: parallel pyramid construction for images above about 4 megapixels |
| `tracing` | Structured diagnostic spans |
| `cli` | Builds the `chess-corners` binary |
| `radon-sat-u32` | Uses `u32` Radon SATs, half the memory of the default `i64` |

The `image` feature only wires up in-memory buffer types
(`GrayImage`, `ImageBuffer`, `Luma`) — it does not enable any
image-format codec, so `chess-corners` itself never decodes or
encodes a file. If your own code calls `image::open` or
`ImageReader::decode`, declare the formats you need on your own
`image` dependency:

```toml
image = { version = "0.25", features = ["png", "jpeg"] }
```

Feature flags should affect performance or observability, not the
numerical output. Deterministic ordering is part of the public contract.
The stable scalar/autovectorized build is the supported, portable
baseline — correct on every target and fast enough for typical use; it
needs Rust 1.91 or newer. Only `simd` requires a nightly toolchain.

## Diligence Statement

This project uses AI coding assistants as implementation tools. The
author validates algorithmic behavior and numerical results before
release through formatting, linting, tests, documentation builds, the
book, and binding checks.

## References

- ChESS detector — Bennett, S. & Lasenby, J. (2014). *ChESS — Quick and
  Robust Detection of Chess-board Features*. Computer Vision and Image
  Understanding, 118:197–210.
  [arXiv:1301.5491](https://arxiv.org/abs/1301.5491).
- Radon detector — Duda, A. & Frese, U. (2018). *Accurate Detection and
  Localization of Checkerboard Corners for Calibration*. BMVC.

Further reading on the vitavision.dev atlas:
[chess-corners](https://vitavision.dev/atlas/chess-corners) ·
[duda-radon-corners](https://vitavision.dev/atlas/duda-radon-corners).

## Pre-PR Quality Gates

```bash
python3 tools/check_doc_versions.py
cargo fmt --all --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-features
cargo doc --workspace --no-deps --all-features
mdbook build book
```
