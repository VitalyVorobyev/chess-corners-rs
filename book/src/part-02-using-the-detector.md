# Part II: Using the library

This chapter is a walk through the public API on every binding
target. Code-first; algorithms are covered in
[Part III (ChESS)](part-03-chess-detector.md),
[Part IV (Radon)](part-04-radon-detector.md), and
[Part V (subpixel localization)](part-05-refiners.md).

## 2.1 Choosing a level

The detector comes in three levels. They differ in how small the board's
squares may be in the image:

![The same chessboard with 20, 10 and 5 px squares, detected by each level](img/levels_square_size.png)

| Level | Looks for corners at | Smallest chessboard square | Smallest ChArUco square | Run time | False corners |
|-------|----------------------|---------------------------:|------------------------:|----------|--------------:|
| `fast()` | half resolution | 14 px | 80 px | 10–30% less than `balanced()` | 90 |
| `balanced()` (default) | full resolution | 7 px | 40 px | the reference | 1200 |
| `thorough()` | double resolution | 5 px | 20 px | 3–7 times `balanced()` | 5200 |

Every level then refines the position of each corner on the image itself.
Start with `balanced()`. Take `thorough()` when your squares are too small for
it, and `fast()` when they are large enough and either run time or false
corners matter.

At the chessboard sizes a level finds at least 99% of the corners of every
synthetic board tested (aligned, rotated and sheared), sharp or under a
Gaussian blur of σ 1.5 px; at σ 2.5 px the sizes are 14, 10 and 8 px. False
corners are counted per megapixel of a busy texture without a board. They
compare the levels and do not predict your scene.

**Measuring your squares.** Open the image with the smallest board at its
original resolution and count the pixels between two neighbouring corners where
the board looks smallest: at its far side, along the direction it is tilted.
Keep some margin, because the sizes were measured without perspective. If a
square is close to a limit, take the slower level.

### 2.1.1 ChArUco boards need larger squares

ChESS compares 16 pixels on a ring of radius 5 px around each candidate
([Part III](part-03-chess-detector.md#31-rings-and-sampling-geometry)). A
ChArUco board has a marker in every white square. If the marker's black border
falls inside the ring, the ring no longer sees four plain squares and the
corner is lost. The white gap between corner and marker must therefore be at
least 5 px for `balanced()`, 10 px for `fast()`, whose ring covers twice as
much of the image, and 2.5 px for `thorough()`. The table assumes a gap of 1/8
of a square (markers 3/4 as wide as the squares); larger markers need larger
squares.

Corners found on a real ChArUco board of that shape, by square size:

| | 87 px | 43 px | 22 px | 11 px |
|--|--:|--:|--:|--:|
| `fast()` | 98% | 82% | 5% | 3% |
| `balanced()` | 99% | 100% | 82% | 3% |
| `thorough()` | 96% | 100% | 100% | 80% |
| `radon()` | 59% | 81% | 98% | 99% |

At 11 px the positions of `thorough()` are off by 0.15 to 0.27 px RMS per axis:
enough to detect the board, poor for calibration.

### 2.1.2 A slower level is not more accurate

On sharp synthetic boards all three levels place corners to 0.014 px RMS per
axis. Two other things change that:

- **The saddle-point refiner**, which every level uses. Without it
  (`DetectorConfig::chess()`) the error is 0.054 px.
- **The image.** At a blur of σ 1.5 px the error is 0.025 px for `fast()` and
  `balanced()` and 0.035 px for `thorough()`, whose refiner uses a smaller
  window. On a sharp but dim board (40 gray levels between dark and light,
  noise σ 5) it is about 0.13 px for every level. Focus and light improve a
  calibration; a slower level does not.

### 2.1.3 When to use Radon

`DetectorConfig::radon()` runs a different detector
([Part IV](part-04-radon-detector.md)) with a smaller footprint than the ChESS
ring. Use it where `thorough()` reaches its limit: ChArUco squares of about 10
to 20 px, and chessboard squares below 8 px that are also badly blurred. For
6 px squares at a blur of σ 2.5 px, on the hardest pose, it finds 84% of the
corners and `thorough()` 10%. It has three costs:

- It takes 3 to 6 times as long as `thorough()`.
- It reports false corners: 3800 per megapixel on the same texture, and along
  the edges of large blurred squares (0.4 per real corner at 48 px and
  σ 1.5 px).
- It misses blurred corners on large ChArUco squares, as the table shows.

On chessboard squares of 8 px and more, `radon_multiscale()` finds the same
corners in a fraction of the time, with 1400 false corners per megapixel of
texture and almost none along edges.

### 2.1.4 Missing and false corners

If `thorough()` still misses corners:

- **The squares are too small.** Try `radon()`, move the camera closer or use a
  higher resolution. A lower `threshold` does not help, and an `upscale` factor
  above 2 loses blurred corners.
- **The squares are large but blurred.** Try `balanced()`: at 87 px in the
  table above it finds more than `thorough()`. Then improve the focus.
- **The contrast is below about 40 gray levels.** Lower `threshold`: to `30`
  for `balanced()` and `fast()`, which start at `60`, and below `30` for
  `thorough()`, which starts there. At a contrast of 20 gray levels and noise
  σ 5, `balanced()` finds 73% of the corners at `60` and 93% at `30`. Blur makes
  it worse: at a contrast of 40 and a blur of σ 2.5 px it finds 54% and 76%.

If false corners matter, use the fastest level your squares allow and raise
`threshold`. At `100` the counts in the table fall to 16, 320 and 54. On boards
of normal contrast this costs nothing, except 3% of the corners on blurred 5 px
squares; on the dim board above, `thorough()` loses one corner in nine. No
setting removes every false corner, so match the corners to the board's grid
before you use them. `thorough()` keeps a `threshold` of `30` to find small and
faint corners, and with it reports the letters of a printed caption. The corners
inside ChArUco markers are real corners and
are reported too.

## 2.2 Configuration shape

`DetectorConfig` has one place for every knob. Cross-cutting fields
sit at the top level; detector-specific fields are nested inside the
active strategy variant.

| Top-level field       | Type                                                                                                                                              |
|-----------------------|---------------------------------------------------------------------------------------------------------------------------------------------------|
| `strategy`            | `DetectionStrategy::Chess(ChessConfig)` or `DetectionStrategy::Radon(RadonConfig)` — selects the detector and carries its tuning.                  |
| `threshold`           | A single `f32`. ChESS reads it as an absolute floor on the raw response (default `60`; `30` in `thorough()` and `chess()`); Radon reads it as a fraction in `[0, 1]` of the per-frame maximum (default `0.28`). See [Part III §3.3.1](part-03-chess-detector.md#331-thresholding-and-nms) and [Part IV §4.4](part-04-radon-detector.md#44-peak-fit-pipeline). |
| `detection`           | `DetectionParams { nms_radius, min_cluster_size }` — shared NMS and cluster-filter knobs honoured by both detectors.                              |
| `multiscale`          | `MultiscaleConfig::SingleScale` or `MultiscaleConfig::Pyramid { levels, min_size, refinement_radius }`. Honoured by both detectors.                |
| `upscale`             | `UpscaleConfig::Disabled` or `UpscaleConfig::Fixed(factor)` (`factor ∈ {2, 3, 4}`). Pre-pipeline bilinear upscaling for low-resolution inputs.    |
| `refiner`             | `Option<ImageRefiner>`: `ImageRefiner::SaddlePoint(_)` (default, radius 3) refines the corners of either detector on the image; `None` keeps the detector's own subpixel localizer ([Part V](part-05-refiners.md)). |
| `orientation_method`  | `OrientationMethod::RingFit` (default) or `DiskFit`. Drives the two-axis descriptor fit on both detectors; `without_orientation()` skips the fit and leaves each descriptor's `axes` as `None`. |
| `merge_radius`        | Duplicate-suppression distance (input-image pixels, also with `upscale`) for the final merge step; `0` turns merging off.                         |
| `uncertainty`         | `Off` (default: no `position_covariance`, and no noise estimate) or `Propagated { noise }` (every localizer reports one; positions unchanged). `noise` is `NoiseLevel::Estimate` (estimate per image) or `NoiseLevel::Known(σ)`, the image's pixel-noise σ in gray levels; it turns each covariance into px² ([Part VIII](part-08-uncertainty.md)). |

Inside `DetectionParams` (set via `DetectorConfig.detection`):

| Field               | Meaning                                                                                                          |
|---------------------|------------------------------------------------------------------------------------------------------------------|
| `nms_radius`        | Non-maximum-suppression window half-radius, in input-image pixels. ChESS preset default: `2`; Radon preset default: `4`. |
| `min_cluster_size`  | Minimum positive-response neighbours inside the NMS window. Default: `2` for both presets.                      |

Inside `ChessConfig`:

| Field               | Meaning                                                                                                          |
|---------------------|------------------------------------------------------------------------------------------------------------------|
| `ring`              | `ChessRing::Canonical` (r=5, paper default) or `ChessRing::Broad` (r=10, wider support window). Descriptors always sample at this same radius. |
| `center_of_mass`    | `CenterOfMassConfig { radius }` — the ChESS subpixel localizer, a response-weighted centroid around each peak. Replaced by an image refiner when `refiner` is set. |

Inside `RadonConfig`:

| Field                  | Meaning                                                                                       |
|------------------------|-----------------------------------------------------------------------------------------------|
| `ray_radius`           | Half-length of each ray (working-resolution pixels). Paper default at `image_upsample = 2` is `4`. |
| `image_upsample`       | `1` (no supersample) or `2` (paper default). Values ≥ 3 are clamped to 2.                       |
| `response_blur_radius` | Half-size of the box blur applied to the response map. `0` disables blurring.                  |
| `peak_fit`             | `PeakFitMode::Parabolic` or `Gaussian` for the 3-point subpixel peak fit on the response map — the Radon localizer. An image refiner starts from it and keeps it where it does not converge. |

A preset sets every field. Besides the levels and the Radon presets of
[§2.1](#21-choosing-a-level) there is `DetectorConfig::chess()`: ChESS at full
resolution with no image refiner. Every other preset refines the corners with
the saddle-point fit.

Three guarantees follow from this shape:

1. **One place per knob.** `cfg.strategy.chess.ring = ChessRing::Broad`
   is the only way to request the wider ChESS sampling ring. There is
   no parallel top-level "broad" flag.
2. **Every combination is valid.** Each detector's own localizer is
   tuned inside its strategy config; the image refiner is one
   detector-independent stage that reads only the image, so every
   `ImageRefiner` works with both detectors and survives a strategy
   switch.
3. **Enum-with-payload everywhere a knob has an "on/off + tuning"
   shape.** `MultiscaleConfig`, `UpscaleConfig`, and `ImageRefiner`
   share the same encoding, so the JSON shape and the binding surface
   stay symmetric across all of them. (`threshold` is a plain number —
   a single scalar carries no tuning, so it needs no tag.)

## 2.3 Rust

Add the facade crate:

```toml
[dependencies]
chess-corners = "2.2"
image = "0.25"          # optional, for GrayImage integration
```

### 2.3.1 Single-scale ChESS detection from an image file

```rust
use chess_corners::{Detector, DetectorConfig};
use image::io::Reader as ImageReader;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let img = ImageReader::open("board.png")?.decode()?.to_luma8();

    let cfg = DetectorConfig::default();  // the balanced() preset
    let mut detector = Detector::new(cfg)?;
    let corners = detector.detect(&img)?;

    println!("found {} corners", corners.len());
    Ok(())
}
```

`corners` is a `Vec<CornerDescriptor>` with subpixel positions and
per-corner intensity-fit metadata (Part I §1.4).

### 2.3.2 Radon detector instead of ChESS

```rust
use chess_corners::{Detector, DetectorConfig};

let cfg = DetectorConfig::radon();           // Radon detector
let mut detector = Detector::new(cfg)?;
let corners = detector.detect(&img)?;
```

`DetectorConfig::radon()` builds a `DetectionStrategy::Radon(RadonConfig)`
with the paper's published defaults and refines its peaks with the
saddle-point fit. The output type is the same `Vec<CornerDescriptor>`.

To switch an existing ChESS config with `with_radon`, set the threshold
too: `cfg.with_radon(|_| {}).with_threshold(0.28)`. The ChESS value is an
absolute floor, and `Detector::new` rejects a Radon threshold above `1`.
`DetectorConfig::validate` runs the same check without building a
detector.

[§2.1.3](#213-when-to-use-radon) says when Radon is worth its cost.

### 2.3.3 Choosing the image refiner

Each detector places its corners with its own localizer (ChESS center
of mass, Radon peak fit). An image refiner refines them on the image,
for either detector. Every preset but `chess()` sets the saddle-point one:

```rust
use chess_corners::{DetectorConfig, ImageRefiner};

let cfg = DetectorConfig::chess().with_refiner(ImageRefiner::saddle_point());
let cfg = DetectorConfig::radon().without_refiner();
```

Each refiner variant carries its tuning struct inline:

```rust
use chess_corners::{ImageRefiner, SaddlePointConfig};

// The per-refiner config structs are `#[non_exhaustive]`: start from
// `Default` and set only the fields you care about.
let mut f = SaddlePointConfig::default();
f.max_offset = 2.0;
let refiner = ImageRefiner::SaddlePoint(f);
```

`without_refiner()` goes back to the detector's own localizer, whose
tuning lives in the strategy config
(`.with_chess(|c| c.center_of_mass.radius = 3)`). See
[Part V](part-05-refiners.md) for where each refiner starts and what it
does with a corner it cannot refine.

### 2.3.4 Raw buffer API

If your pixels come from a camera SDK, FFI, or GPU pipeline, skip
the `image` crate and feed a packed `&[u8]`:

```rust
use chess_corners::{Detector, DetectorConfig};

fn detect(img: &[u8], width: u32, height: u32) -> Result<(), chess_corners::ChessError> {
    // ChESS reads `threshold` as an absolute floor on the raw response;
    // this preset's is 30, raised here to suppress more textured-region noise.
    let cfg = DetectorConfig::chess()
        .with_threshold(60.0);

    let mut detector = Detector::new(cfg)?;
    let corners = detector.detect_u8(img, width, height)?;
    println!("found {} corners", corners.len());
    Ok(())
}
```

Requirements:

- `img` is `width * height` bytes, row-major.
- `0` is black, `255` is white.

If your buffer has a stride or is interleaved RGB, copy the
luminance channel to a packed buffer first. The facade does not
resample stride; the only supported layout is tightly packed.

### 2.3.5 Inspecting corners

```rust
for c in &corners {
    match &c.axes {
        Some([a0, a1]) => println!(
            "({:.2}, {:.2})  response={:.1}  axes=({:.2}, {:.2}) rad",
            c.x, c.y, c.response, a0.angle, a1.angle,
        ),
        None => println!(
            "({:.2}, {:.2})  response={:.1}  (orientation skipped)",
            c.x, c.y, c.response,
        ),
    }
}
```

The `axes` field is `Option<[AxisEstimate; 2]>`. `Some([a0, a1])`
gives **two** directions, both in radians and not assumed orthogonal,
with `a0.fit_std_error` / `a1.fit_std_error` the standard errors of their fits in radians (a fit-quality score: larger means a less reliable axis; not a calibrated error bound). It is
`None` when the orientation fit was disabled with
`without_orientation()` (see
[Part VI §6.5](part-06-orientation-methods.md#65-choosing-a-method)).
See [Part III §3.4](part-03-chess-detector.md#34-corner-descriptors)
for the fit and the polarity convention.

### 2.3.6 Detecting inside a region of interest

`Detector::detect_u8_roi` / `Detector::detect_roi` restrict detection
to a rectangular `Roi` of a larger image instead of scanning the
whole frame:

```rust
use chess_corners::{Detector, DetectorConfig, Roi};

let roi = Roi::new(100, 100, 400, 400).expect("valid roi");
let corners = detector.detect_roi(&img, roi)?;
```

Returned corner coordinates are in the full input-image pixel frame,
not ROI-local. This path is single-scale only — the active config's
`multiscale` and `upscale` sections do not apply — and supports both
ChESS and Radon. An out-of-range `roi` is clamped to the image bounds
rather than erroring.

## 2.4 Python

Install from PyPI:

```bash
python -m pip install chess-corners
```

```python
import numpy as np
import chess_corners

img = np.zeros((128, 128), dtype=np.uint8)

cfg = chess_corners.DetectorConfig.balanced()
cfg.threshold = 100.0  # ChESS: absolute floor on the raw response (default 60)

detector = chess_corners.Detector(cfg)
det = detector.detect(img)
print(det.xy.shape)       # (N, 2) float32
print(det.response.shape) # (N,)  float32
```

`Detector(cfg).detect(image)` accepts a 2D `uint8` array shaped
`(H, W)` and returns a `Detections` object with named arrays:

- `det.xy` — `(N, 2)` float32, subpixel corner positions (x, y) in input pixels
- `det.response` — `(N,)` float32, raw detector response at each peak
- `det.angles` — `(N, 2)` float32, `[axis0_angle, axis1_angle]` in radians `[0, π)`, or `None` when orientation is disabled
- `det.fit_std_errors` — `(N, 2)` float32, the standard error of each axis fit in radians (a fit-quality score: larger means a less reliable axis; not a calibrated error bound), or `None` when orientation is disabled
- `det.position_covariance` — `(N, 2, 2)` float32, each corner's position covariance in px²; rows are `NaN` for corners without one (under `Uncertainty.off()`, the default, or on upscaled input without an image refiner; `cfg.with_uncertainty(chess_corners.Uncertainty.propagated())` reports it, or `Uncertainty.propagated(noise_sigma=σ)` with a known noise level)
- `det.noise_sigma` — the image noise σ (gray levels) behind `position_covariance`, supplied or estimated; `None` when no corner has a covariance

When the orientation fit is skipped (`cfg.without_orientation()`),
`det.angles` and `det.fit_std_errors` are `None`.

The Python `DetectorConfig` mirrors the Rust type field-for-field and
supports `to_dict()`, `from_dict()`, `to_json()`, `from_json()`,
`pretty()`, and `print()`. The factory methods are the presets of §2.2:
`fast()`, `balanced()`, `thorough()`, `chess()`, `radon()`, and
`radon_multiscale()`.

`cfg.threshold` is a plain `float` — assign it directly. The tagged
enum classes follow a common idiom: `MultiscaleConfig.single_scale()` /
`.pyramid(...)`, `UpscaleConfig.disabled()` / `.fixed(k)`,
`ImageRefiner.saddle_point(...)`. Orientation can be turned off entirely
with `cfg.without_orientation()`, after which `det.angles` and
`det.fit_std_errors` are `None`.

Nested getters (`cfg.strategy`, `cfg.strategy.chess`, `cfg.threshold`,
`cfg.multiscale`, …) all return the live shared object held by the
parent — direct attribute assignment is enough:

```python
cfg.strategy.chess.ring = chess_corners.ChessRing.BROAD
cfg.strategy.chess.center_of_mass.radius = 3
```

For chainable single-expression edits, use the `with_chess(**kwargs)` /
`with_radon(**kwargs)` builders, which return a new config with only
the named fields replaced:

```python
cfg = cfg.with_chess(ring=chess_corners.ChessRing.BROAD)
```

The Radon strategy is selected the same way; the image refiner is
top-level and survives the switch:

```python
cfg = chess_corners.DetectorConfig.radon().without_refiner()
```

## 2.5 JavaScript / WebAssembly

Build the wasm package from source:

```bash
wasm-pack build crates/chess-corners-wasm --target web
```

Or consume the published npm package `@vitavision/chess-corners`. Usage
from a web app:

```js
import init, {
  ChessDetector,
  ChessConfig,
  ChessRing,
  DetectionStrategy,
  DetectorConfig,
  ImageRefiner,
  MultiscaleConfig,
} from '@vitavision/chess-corners';

await init();

// Build a typed configuration tree.
const cfg = DetectorConfig.balanced();
cfg.threshold = 100.0; // ChESS: absolute floor on the raw response (default 60)
cfg.multiscale = MultiscaleConfig.pyramid(2, 128, 3); // levels, minSize, refinementRadius

const chess = new ChessConfig();
chess.ring = ChessRing.Broad;
cfg.strategy = DetectionStrategy.fromChess(chess);

// Refine the corners on the image (works with either detector).
const detector = ChessDetector.withConfig(cfg.withRefiner(ImageRefiner.saddlePoint()));

// From a canvas (webcam frame, loaded image, etc.)
const imageData = ctx.getImageData(0, 0, width, height);
const corners = detector.detect_rgba(imageData.data, width, height);

// corners is Float32Array, stride 7 per corner — same layout as Python.
// (After cfg.withoutOrientation(), the four axis values are NaN per corner.)
// detector.positionCovariance() then returns the position covariance of
// the same corners, stride 3 ([xx, xy, yy] in px²; NaN when absent).
for (let i = 0; i < corners.length; i += 7) {
    console.log(`(${corners[i].toFixed(2)}, ${corners[i + 1].toFixed(2)})`);
}

// Raw response map, for heatmap visualisation (opt-in diagnostic).
const response = detector.diagnostics_response_rgba(imageData.data, width, height);
```

`ChessDetector` reads and writes its full configuration through the
typed tree — `detector.getConfig()` returns an independent
`DetectorConfig` snapshot and `detector.applyConfig(cfg)` commits
edits. The factory functions on the tagged classes follow the same
`with*` idiom: `cfg.withRefiner(ImageRefiner.saddlePoint())` (or `ImageRefiner.saddlePointWith(spCfg)`) /
`cfg.withoutRefiner()`, `MultiscaleConfig.singleScale()`,
`MultiscaleConfig.pyramid(levels, minSize, refinementRadius)`, `UpscaleConfig.disabled()`,
`UpscaleConfig.fixed(factor)`.

## 2.6 CLI

```bash
cargo run -p chess-corners --release --bin chess-corners -- \
    run config/chess_cli_config_example.json
```

The CLI:

- Loads the image at the config's `image` field. Supported input
  formats are PNG, JPEG, TIFF, BMP, WebP and GIF.
- Runs the detector configured by the `detector` object: `strategy`
  picks ChESS or Radon, `multiscale` single-scale or the pyramid, and
  `refiner` the image refiner (`null` keeps the detector's own
  localizer).
- Writes a JSON summary and a PNG overlay with one mark per corner.

The config file holds the run's I/O settings at the top level and the
`DetectorConfig` under `detector`, in the same schema as the Rust,
Python and JavaScript APIs. Every key except `image` is optional; an
omitted `detector` is the default config, `balanced()`, and so is every key
omitted inside it. In particular an omitted `refiner` is the saddle-point
refiner with radius 3, and `null` is none. An unknown key at either
level is an error that names it.

```json
{
  "image": "testimages/mid.png",
  "output_json": null,
  "output_png": null,
  "log_level": "info",
  "detector": {
    "strategy": {
      "chess": {
        "ring": "canonical",
        "center_of_mass": { "radius": 2 }
      }
    },
    "refiner": null,
    "threshold": 30.0,
    "detection": { "nms_radius": 2, "min_cluster_size": 2 },
    "multiscale": "single_scale",
    "upscale": "disabled",
    "orientation_method": "ring_fit",
    "merge_radius": 3.0
  }
}
```

Example configs under `config/`:

- `chess_algorithm_config_example.json` — a `DetectorConfig` on its
  own, the value of a CLI file's `detector` key.
- `chess_cli_config_example.json` — a complete CLI config.

The JSON summary echoes the configuration under `detector`, next to
the image size and the corners.

In JSON, `threshold` is written as a bare number (ChESS: absolute
response floor; Radon: fraction of the per-frame maximum; when omitted it
is the ChESS default `60`, so a Radon config must set it), and
`orientation_method` may be `null` to skip the orientation fit — in
which case each corner record in the output JSON carries `axes: null`.

`--level fast|balanced|thorough` selects the detector configuration of a
file that has no `detector` block. With a `detector` block it is an error,
because each of the two names a whole configuration.

Per-flag overrides (applied on top of the JSON or the level):

- `--threshold <v>` (ChESS: absolute response floor; Radon: fraction of the per-frame max)
- `--chess-ring canonical|broad`
- `--refiner none|saddle_point` (`saddle_point` with its default radius, 2)
- `--pyramid-levels <n>` (1 = single-scale)
- `--upscale-factor 0|2|3|4`

Overlay examples on the sample images in `testdata/`:

![](img/small_chess.png)

![](img/mid_chess.png)

![](img/large_chess.png)

## 2.7 Radon heatmap (visualization)

The Radon detector computes a dense `(max_α S_α − min_α S_α)²`
response heatmap as an intermediate step. The heatmap is exposed
across all wrappers for visualization, debugging, and downstream
tooling — useful when tuning `ray_radius`, `image_upsample`, or the
threshold floor.

The heatmap is returned at *working resolution*: the input is
optionally upscaled (`DetectorConfig.upscale`) and then internally
supersampled by the Radon detector (`RadonConfig.image_upsample`,
default 2). The working-to-input scale factor is therefore
`upscale_factor * image_upsample`. Multiply input-pixel coordinates by
this factor to land on heatmap pixels.

Rust:

```rust,no_run
use chess_corners::diagnostics::radon_heatmap_u8;
use chess_corners::DetectorConfig;

# fn run(img: &[u8], width: u32, height: u32) {
let cfg = DetectorConfig::radon();
let map = radon_heatmap_u8(img, width, height, &cfg);
println!("heatmap {}×{}, max = {:.1}",
    map.width(), map.height(),
    map.data().iter().copied().fold(f32::NEG_INFINITY, f32::max));
# }
```

Python:

```python
import chess_corners
import numpy as np

cfg = chess_corners.DetectorConfig.radon()
detector = chess_corners.Detector(cfg)
heatmap = detector.radon_heatmap(img)  # (H', W') float32
print(heatmap.shape, heatmap.dtype, float(heatmap.max()))
```

WebAssembly (JS):

```js
import init, { ChessDetector, DetectorConfig } from '@vitavision/chess-corners';

await init();
const det = ChessDetector.withConfig(DetectorConfig.radon());

const heatmap = det.diagnostics_radon_heatmap(grayPixels, width, height);
const w = det.diagnostics_radon_heatmap_width();
const h = det.diagnostics_radon_heatmap_height();
const scale = det.diagnostics_radon_heatmap_scale();  // working-to-input factor
console.log('heatmap', w, 'x', h, 'scale', scale);
```

The heatmap is independent from corner detection: calling it does not
require the active strategy to be Radon, and it does not return
corners.

---

In this part we focused on the public faces of the detector: the
`image` helper, the raw buffer API, the CLI, and the Python and JS
bindings. In the next parts we will look under the hood at how the
ChESS response is computed, how the detector turns responses into
subpixel corners, and how the multiscale pipeline is structured.

---

Next: [Part III](part-03-chess-detector.md) describes the ChESS
response kernel, the detection pipeline, and the corner descriptor
fit. [Part IV](part-04-radon-detector.md) covers the Radon detector.
