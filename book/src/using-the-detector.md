# Using the library

Choose a config first, then go to your language: [Rust](#rust), [Python](#python),
[JavaScript](#javascript), the [command line](#command-line), or [C and C++](c-and-cpp.md).

## Which config do I need?

Start with `DetectorConfig::balanced()`, the default. Whether you need another
config depends on the size of a square in pixels ([how to measure
it](#the-three-levels)), on the kind of board, and on whether the image is sharp.
Choose by all three: a wrong choice gives no error, only fewer corners or wrong
ones.

| Square | Chessboard | PuzzleBoard | ChArUco, sharp | ChArUco, blurred |
|--------|------------|-------------|----------------|------------------|
| 40 px or more | `balanced()` | `balanced()` | `balanced()` | `balanced()` |
| 20 to 40 px | `balanced()` | `balanced()` | `thorough()` | `thorough()` |
| 14 to 20 px | `balanced()` | `thorough()` | `thorough()`, refiner radius 1 | `thorough()`, refiner radius 1; loses corners from a blur of about σ 1 px |
| 8 to 14 px | `balanced()` | `thorough()` | `thorough()`, scale `Quadruple`, refiner radius 1 | none is good: improve the focus |
| 5 to 8 px | `thorough()`, `threshold` 15, refiner radius 1 | the same as for a chessboard | none is good: move closer | none is good: move closer |

- **With `thorough()`, set the radius as `SaddlePoint::new(1)` with `KeepCenterOfMass`**
  ([example](#charuco-boards-need-larger-squares)). Without it the refiner drops the
  corners it rejects, which `thorough()` keeps.
- **The scale `Quadruple` belongs in its one cell.** On ChArUco squares of 87 px it loses 18
  points of recall against `thorough()`, on blurred boards 28 to 32 points, and on
  other sharp boards of small squares it adds 20 to 170 false corners per 100 real
  ones.
- **The dots of a PuzzleBoard lie close to its corners**, so small squares need
  `thorough()`. On photographs with squares of 11 to 20 px it finds 2 points more than
  `balanced()` with 37% less error, and adds 1.6 false corners per 100.
- **Do not take a slower level for blur** on chessboards and PuzzleBoards, nor on ChArUco
  squares of 40 px or more. On defocused photographs `thorough()` finds 15.5 points fewer
  than `balanced()` on PuzzleBoard squares of 20 to 40 px, and 12.5 fewer on ChArUco
  squares of 40 to 80 px. Chessboard squares must be 10 px at a blur of σ 2.5 px and 20 px at σ 5 px.

Some cases need one more change:

| Your case | Use | Why |
|-----------|-----|-----|
| Best positions, for calibration | the config of the table | On a plain chessboard a slower level is not more accurate. Beside markers and dots, and on small squares, `thorough()` is ([more](#what-limits-the-accuracy)). |
| Sharp PuzzleBoard with squares of 20 to 40 px; or `thorough()` is too slow for smaller ones, or for sharp ChArUco squares of 20 to 40 px | `balanced()`, refiner radius 2 | The smaller window stays clear of dots and markers: on photographs the error falls by 29 to 83%. Not for faint or blurred images, where it loses corners and accuracy. `thorough()` has radius 2 already. |
| Real-time video | `fast()` `.without_orientation()` | Chessboard squares of 14 px or more, ChArUco 80 px; with smaller ones, `balanced().without_orientation()`. `fast()` does not save time on every image ([more](#the-three-levels)). Keep the axes if you use them. Create one `Detector` and use it for every frame, so that its buffers are allocated once. |
| Cluttered background | `.with_threshold(100.0)` | It costs no corners at normal contrast. If your squares are large enough, `fast()` reports still fewer false corners. |
| It found nothing, or too little | | Follow [these steps](#it-found-nothing). |
| It found too many | | Follow [these steps](#it-found-too-many). |

The names are the same in Python, camelCase in JavaScript
(`withThreshold`, `withoutOrientation`), and `cc_config_balanced()` and so on in
C. Numbers about photographs come from a
[benchmark on real images](https://github.com/VitalyVorobyev/chess-corners-rs/blob/main/docs/reference/real-benchmark.md),
all others in this section from synthetic boards with exactly known corners.

### The three levels

![The same chessboard with 20, 10 and 5 px squares, detected by each level](img/levels_square_size.png)

| Level | Looks for corners at | Smallest chessboard square | Smallest ChArUco square | Run time | False corners |
|-------|----------------------|---------------------------:|------------------------:|----------|--------------:|
| `fast()` | half resolution | 14 px | 80 px | 0.7 times `balanced()` at 1024×576, 0.8 at 2048×1536 | 90 |
| `balanced()` (default) | full resolution | 7 px | 40 px | the reference | 1200 |
| `thorough()` | double resolution | 5 px | 20 px | 5–8 times `balanced()` | 5200 |

At these chessboard sizes a level finds at least 99% of the corners of every
board tested (aligned, rotated and sheared), sharp or under a Gaussian blur of
σ 1.5 px; at σ 2.5 px the sizes are 14, 10 and 8 px. False corners are counted
per megapixel of a busy texture without a board. They compare the levels and do
not predict your scene.

The run times were [measured on three sample images](accuracy-and-speed.md#run-time-of-the-detector).
The levels do the same work on each corner they find, so `fast()` gains most where the image
is large and the corners are few. On small photographs with many corners it took up to 1.4
times as long as `balanced()`.

**Measuring your squares.** Open the image with the smallest board at its
original resolution. Count the pixels between two neighbouring corners where
the board looks smallest: at its far side, along the direction it is tilted.
The sizes were measured without perspective, so keep some margin.

### ChArUco boards need larger squares

ChESS compares 16 pixels on a [ring of radius 5 px](chess-detector.md#the-ring) around each
candidate. If the black border of a ChArUco marker falls inside the ring, the corner is lost.
The white gap between corner and marker must be at least 5 px for `balanced()`,
10 px for `fast()` and 2.5 px for `thorough()`. The level table assumes a gap of
1/8 of a square (markers 3/4 as wide as the squares); larger markers need larger
squares.

Corners found on photographs of a ChArUco board of that shape, by square size:

| | 87 px | 43 px | 22 px | 11 px |
|--|--:|--:|--:|--:|
| `fast()` | 99% | 81% | 5% | 3% |
| `balanced()` | 100% | 99% | 82% | 3% |
| `thorough()` | 98% | 100% | 100% | 80% |
| `thorough()`, scale `Quadruple` | 80% | 99% | 100% | 99% |

A larger copy makes the ring smaller in the scene. It then fits beside a small
marker, and no longer sees corners that are blurred or belong to large squares.

The marker also disturbs the saddle-point refiner, which fits a surface to the
pixels around the corner: 5×5 in `thorough()`, 7×7 in the other two. Where that
window reaches the marker, the fitted corner is pulled toward it, and nothing in
the output shows this. On squares below about 18 px, set the radius to 1 (3×3
pixels). This is the config for sharp ChArUco squares of 8 to 14 px:

```rust
use chess_corners::{DetectorConfig, OnReject, SaddlePoint, SearchScale};

let tiny_charuco = DetectorConfig::thorough()
    .with_scale(SearchScale::Quadruple)
    .with_refiner(SaddlePoint::new(1).with_on_reject(OnReject::KeepCenterOfMass));
```

Position error on the same board, px RMS per axis. The reference is the position
found in the full-resolution image, of which the smaller ones are reduced copies:

| | 43 px | 22 px | 11 px |
|--|--:|--:|--:|
| `thorough()` | 0.021 | 0.040 | 0.22 |
| `thorough()`, radius 1 | 0.014 | 0.019 | 0.053 |

Do not use radius 1 with `balanced()` or `fast()`, which then lose corners, nor on
blurred plain chessboards, where it roughly doubles the error. These reduced
images are sharp. From a blur of σ 1.5 px on, the gap of a 10 to 16 px square is
no longer visible: on synthetic boards the error is 0.2 px or more at either
radius, and only larger squares help.

### Very small squares

On chessboards and PuzzleBoards with squares below about 8 px, `thorough()` needs two
changes: a `threshold` of 15, and a refiner radius of 1, whose smaller window stays
clear of the neighbouring corners and dots. On PuzzleBoard squares of 5 px `thorough()`
finds 60% of the corners, and 94% with both.

**There is no good configuration for chessboard squares of 4 px or less.** At
4 px, `thorough()` finds every corner of a sharp board but none on some poses at
a blur of σ 1.5 px. Move the camera closer or use a higher resolution.

### What limits the accuracy

On sharp synthetic boards all three levels place corners to 0.014 px RMS per
axis. What changes that:

- **The saddle-point refiner.** Every preset uses it. Without it the error is
  0.054 px.
- **Blur.** At σ 1.5 px the error is 0.025 px for `fast()` and `balanced()`, and
  0.035 px for `thorough()`, whose refiner uses a smaller window. At σ 5 px it is
  0.11 px for `balanced()`. A refiner radius of 5 halves that, on chessboard
  squares of 12 px or more (ChArUco 40 px). Use it only for defocused images in
  even light: where the brightness changes by 30% over 240 px, radius 5 gains
  nothing at σ 2.5 px and loses accuracy at σ 1.5 px.
- **Contrast.** With 40 gray levels between dark and light and noise of σ 5, the
  error is about 0.13 px for every level.
- **Markers, dots and small squares.** On sharp photographs `thorough()` has 28 to 85%
  less error than `balanced()` on ChArUco squares of 11 to 40 px and PuzzleBoard squares of
  11 to 20 px, because of its smaller refiner window. `balanced()` with a refiner radius of 2
  gains as much on the corners that it finds.

So on a plain chessboard better focus and light improve a calibration, and a slower
level does not. On blurred photographs of ChArUco boards with squares of 40 to
80 px, `thorough()` even has 45% more error.
[Position error](subpixel-refinement.md#position-error) says how large the error is on real
images and how to weight the corners in a fit.

### It found nothing

Or it misses corners. The [report](#reading-the-report) says at which stage. Go through
these steps in order:

1. **Use the plain preset.** Remove every other setting.
2. **Check the pixels.** The detector needs 8-bit gray, row by row, without
   padding. The buffer length is checked, but a swapped width and height is not.
   Scale 16-bit images so that they use the whole range from 0 to 255.
3. **Measure the squares** and compare them with [the tables](#which-config-do-i-need). If
   they are too small, change the config as the first one says.
4. **If the squares are blurred**, use `balanced()`, not `thorough()`, wherever the
   table does not ask for `thorough()`. Then improve the focus.
5. **If dark and light differ by about 40 gray levels or less**, lower
   `threshold`: to `30` for `balanced()` and `fast()`, and below `30` for
   `thorough()`, which starts there. At a
   contrast of 20 gray levels and noise of σ 5, `balanced()` finds 73% of the corners,
   and 93% with `30`. Blur and low contrast together cost more: at a contrast of 40 and
   a blur of σ 2.5 px it finds 54%, and 76% with `30`.
6. **Look at the [response map](#report-and-response-map).** If the corners are
   peaks below the threshold, go back to step 5. If not, the squares are too small or
   too blurred.

### Reading the report

The report counts the corner candidates after each stage. Print it with `--report` on
the command line, or [from your program](#report-and-response-map). This is `balanced()`
on `testimages/mid.png`, read with Pillow's `convert("L")` and divided by 16, as when
only the high byte of a 12-bit image is read:

```text
search of the whole image
  pixels                        1024x576
  pixels per input pixel               1
  strongest response                56.2
  threshold                         60.0
  candidates                           0
  - isolated                           0
  - rejected by the refiner            0
  = found                              0
    at a fallback position             0
merged duplicates                      0
corners                                0
```

- **pixels, pixels per input pixel**: the size of the searched image. A swapped width
  and height shows here. At scale 0.5 (`fast()`) the squares are half as large.
- **strongest response, threshold**: a candidate is a local peak above the threshold.
  Nothing reaches it here, the image is too dark (step 2): the original reaches
  887 and gives 77 corners. Blur (step 4) and low contrast (step 5) look the same. A
  strong response without candidates is too close to the border.
- **isolated**: almost no positive response around the peak. On a board, the squares
  are too small (step 3): with `mid.png` at 5 px per square (Pillow's `reduce(8)`),
  `balanced()` drops 33 of 41 candidates here and returns 5 corners, `thorough()` 77.
  Noise and texture end here too; on them `thorough()` adds false corners.
- **rejected by the refiner**: texture, or a faint or blurred corner.
- **search around each of them** (`fast()` only): the search at full resolution around
  the first finds. The windows overlap, so many **merged duplicates** are normal.

### It found too many

1. **Draw the corners on the image, and print the [report](#reading-the-report).**
   The corners inside ChArUco markers are real corners, and every configuration
   reports them:

   ![A ChArUco board with its corners, some of them inside the markers](img/large_chess.png)
2. **Use the first level your squares allow**, in the order `fast()`, `balanced()`,
   `thorough()`. A scale above `Double` adds false corners on most boards.
3. **Raise `threshold`** to `100`. The counts in the [level table](#the-three-levels) fall to
   16, 320 and 54, and `thorough()` drops most letters of a printed caption. This costs
   nothing at normal contrast, except 3% of the corners on
   blurred 5 px squares; on a dim board (40 gray levels, noise σ 5) `thorough()` loses one
   corner in nine. For `balanced()`, `150` leaves 40, but loses 15% of the corners of the
   dim board. Do not raise it on a board that is both dim and blurred.
4. **Search only where the board is**, with a [region of interest](#region-of-interest).
5. **Match the corners to the board's grid** before you use them. No setting
   removes every false corner.

This is the command line's report of `thorough()` on `testimages/mid.png`, a board with 77
corners (Pillow converts to gray differently and gives one corner more):

```text
search of the whole image
  pixels                       2048x1152
  pixels per input pixel               2
  strongest response               975.2
  threshold                         30.0
  candidates                          87
  - isolated                           1
  - rejected by the refiner            0
  = found                             86
    at a fallback position             4
merged duplicates                      1
corners                               85
```

- **pixels per input pixel** is 2: on the upscaled image, texture and print are large
  enough to look like corners. This is step 2: `balanced()` finds the 77.
- **threshold** is 30, and the strongest response over 30 times higher. That leaves room
  for step 3: `100` gives 80 corners.
- **rejected by the refiner** is 0 because `thorough()` keeps those corners at their
  less accurate center of mass, and counts them **at a fallback position**. With `100`
  all 4 are gone. Only the grid removes the other false corners.

## Configuration reference

A config has four fields, and a preset sets them all:

| Preset | `threshold` | `scale` | Refiner `radius` | Refiner `on_reject` |
|---|--:|---|--:|---|
| `fast()` | 60 | `Half` | 3 | `Drop` |
| `balanced()` | 60 | `Full` | 3 | `Drop` |
| `thorough()` | 30 | `Double` | 2 | `KeepCenterOfMass` |

The `orientation` of all three is `RingFit`. This is what the fields do:

| Field | Meaning | Change it? |
|-------|---------|------------|
| `threshold` | The absolute [response](chess-detector.md#the-response) a corner must exceed. Higher gives fewer corners. | Yes |
| `scale` | [Resolution](search-scales.md) at which corners are searched: `Half`, `Full`, `Double`, `Triple` or `Quadruple`. A higher one finds smaller squares, and above `Double` loses blurred corners. Positions are in pixels of the input image at every scale. | Through a preset; `Quadruple` for small ChArUco squares only ([table](#which-config-do-i-need)) |
| `refiner` | [Places each corner](subpixel-refinement.md) on the image. `None` keeps the detector's own position. | See its two fields |
| its `radius` | Half-size of its window in pixels of the input image. | 2 for sharp PuzzleBoards and ChArUco boards with squares [below about 40 px](#which-config-do-i-need), 1 for [small ChArUco squares](#charuco-boards-need-larger-squares), 5 for [defocused images](#what-limits-the-accuracy) |
| its `on_reject` | Whether a corner that the refiner rejects is dropped or keeps its center-of-mass position. | No |
| `orientation` | How the two axes are fitted. `None` skips the fit, the largest cost per corner. | `RingFit` to find a board, `DiskFit` when you use the angles themselves, `None` if you do not use the axes ([more](corner-axes.md#choosing-a-method)) |

Every language and the command line read the same JSON. This is `balanced()`:

```json
{
  "threshold": 60.0,
  "scale": "full",
  "refiner": { "saddle_point": { "radius": 3, "on_reject": "drop" } },
  "orientation": "ring_fit"
}
```

An omitted key takes its value from `balanced()`, except that a refiner needs its
`radius`. `null` for `refiner` or `orientation` is none. An unknown key is an error.
[`schemas/detector_config.json`](https://github.com/VitalyVorobyev/chess-corners-rs/blob/main/schemas/detector_config.json)
is the JSON Schema.

## What a corner contains

| Field | Meaning |
|---|---|
| `x`, `y` | Position in pixels of the input image. Whole numbers are pixel centres: to draw on a canvas or in SVG, where they are pixel edges, add 0.5. |
| `response` | How strongly the pixel looks like a corner: the unnormalized [ChESS response](chess-detector.md#the-response) at the peak. It grows with contrast and sharpness, and is not a probability. |
| `axes` | The two grid lines through the corner, each with its `angle` and `fit_std_error`, both in radians. `None` with `without_orientation()`. |

The two axes need not be perpendicular: perspective and lens distortion turn them separately.
[Axis convention](corner-axes.md#axis-convention) says which axis is which, and
[Fit error](corner-axes.md#fit-error) what `fit_std_error` is good for.

If you recover the board from the positions alone, switch the axes off: their fit is the
largest cost per corner.

## Rust

```toml
[dependencies]
chess-corners = "3.0"
# The image formats that your code decodes:
image = { version = "0.25", features = ["png", "jpeg"] }
```

```rust
use chess_corners::{Detector, DetectorConfig};
use image::ImageReader;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let img = ImageReader::open("board.png")?.decode()?.to_luma8();

    let mut detector = Detector::new(DetectorConfig::balanced())?;
    let corners = detector.detect(&img)?;

    for c in &corners {
        println!("({:.2}, {:.2})  response {:.1}", c.x, c.y, c.response);
        if let Some([a, b]) = c.axes {
            println!("  axes at {:.2} and {:.2} rad", a.angle, b.angle);
        }
    }
    Ok(())
}
```

For video, keep the `Detector` and call `detect` for each frame.

### Another config

Take a preset, and change a field with a `with_*` method:

```rust
use chess_corners::{DetectorConfig, SaddlePoint};

let small_squares = DetectorConfig::thorough();
let video = DetectorConfig::fast().without_orientation();
let clutter = DetectorConfig::balanced().with_threshold(100.0);
let defocused = DetectorConfig::balanced().with_refiner(SaddlePoint::new(5));
```

A new refiner drops the corners it rejects. `thorough()` keeps them, so give it
`SaddlePoint::new(radius).with_on_reject(OnReject::KeepCenterOfMass)`.
`DetectorConfig::validate` checks a config without building a detector.

### Pixels without the `image` crate

Pass a packed buffer of `width * height` bytes, row by row, with `0` for black and `255`
for white:

```rust
use chess_corners::{ChessError, Detector, DetectorConfig};

fn detect(pixels: &[u8], width: u32, height: u32) -> Result<(), ChessError> {
    let mut detector = Detector::new(DetectorConfig::balanced())?;
    let corners = detector.detect_u8(pixels, width, height)?;
    println!("found {} corners", corners.len());
    Ok(())
}
```

If your rows have padding or the pixels are RGB, copy the gray values to a packed buffer
first.

### Cargo features

| Feature | Effect |
|---|---|
| `image` | On by default. `detect` for `image::GrayImage`. It adds no image format: list those you decode on your own `image` dependency, as above. |
| `rayon` | Splits large images and many corners over threads. |
| `tracing` | Emits [`tracing` spans](accuracy-and-speed.md#tracing). |
| `cli` | Builds the `chess-corners` binary. |
| `schemars` | Implements `JsonSchema` for `DetectorConfig`. |

No feature changes a result. All of them build on stable Rust 1.91 or newer.

## Python

```bash
python -m pip install chess-corners
```

`detect` takes a C-contiguous `uint8` array of shape `(H, W)`:

```python
import numpy as np
import chess_corners

img = np.zeros((128, 128), dtype=np.uint8)

cfg = chess_corners.DetectorConfig.balanced()
detector = chess_corners.Detector(cfg)
det = detector.detect(img)
print(det.xy.shape)        # (N, 2): x, y
print(det.response.shape)  # (N,)
if det.angles is not None:           # None after without_orientation()
    print(det.angles.shape)          # (N, 2): the angle of each axis
    print(det.fit_std_errors.shape)  # (N, 2): the error of each fit
```

All arrays are `float32`, and the rows are sorted by falling response.

Assign to a field of the config, or use a `with_*` method, which returns a changed copy:

```python
cfg = chess_corners.DetectorConfig.balanced()
cfg.threshold = 100.0

video = chess_corners.DetectorConfig.fast().without_orientation()

window = chess_corners.SaddlePoint(5)
defocused = chess_corners.DetectorConfig.balanced().with_refiner(window)
```

`to_json()`, `from_json()`, `to_dict()` and `from_dict()` convert a config, and
`print(cfg)` shows it.

One thread at a time can use a `Detector`. Give each thread its own; `detect` releases the GIL,
so they run in parallel.

## JavaScript

The npm package `@vitavision/chess-corners` runs in Chrome 91, Firefox 89, Safari 16.4,
Node 16.4 or newer.

```js
import init, { ChessDetector, DetectorConfig } from '@vitavision/chess-corners';

await init();

const detector = ChessDetector.withConfig(DetectorConfig.balanced());

// From a canvas (webcam frame, loaded image, etc.)
const imageData = ctx.getImageData(0, 0, width, height);
const corners = detector.detectRgba(imageData.data, width, height);

// corners is a Float32Array with 7 values per corner: x, y, response, then
// angle and fit error of each axis (NaN after withoutOrientation()).
for (let i = 0; i < corners.length; i += 7) {
    console.log(`(${corners[i].toFixed(2)}, ${corners[i + 1].toFixed(2)})`);
}
```

In Node, `init` cannot fetch the module, so read it from the package:

```js
import { readFile } from 'node:fs/promises';

const wasm = new URL(import.meta.resolve('@vitavision/chess-corners/chess_corners_wasm_bg.wasm'));
await init({ module_or_path: await readFile(wasm) });
```

A detector keeps its buffers for the next image. JavaScript does not see that memory, so call
`detector.free()` when you no longer need it. Every error is thrown as an `Error`.

Methods and fields of the config are in camelCase:

```js
const video = DetectorConfig.fast().withoutOrientation();
const clutter = DetectorConfig.balanced().withThreshold(100.0);
```

`detector.getConfig()` returns a copy of the current config, and
`detector.applyConfig(cfg)` sets a new one. The
[package README](https://github.com/VitalyVorobyev/chess-corners-rs/blob/main/crates/chess-corners-wasm/README.md)
covers JSON, older browsers and building from source.

## Command line

```bash
cargo install chess-corners --features cli
chess-corners run config.json
```

It reads a PNG, JPEG, TIFF, BMP, WebP or GIF image and writes the corners and the full
configuration as JSON, and a PNG with one mark per corner. The file names the image and
holds a `DetectorConfig` under `detector`, in the [JSON form above](#configuration-reference):

```json
{
  "image": "testimages/mid.png",
  "output_json": null,
  "output_png": null,
  "log_level": "info",
  "detector": {
    "threshold": 60.0
  }
}
```

Only `image` is required. Without output names the results of `board.png` are
`board.corners.json` and `board.corners.png` beside it. Each run
has one of two sources for its configuration:

- the `detector` block of the file, or
- `--level fast|balanced|thorough` for a file without one. Both together are an error, and
  neither means `balanced()`.

Flags then change single settings: `--threshold`, `--scale`, `--refiner-radius`,
`--on-reject`, or `--no-refiner`. `--report` prints the [report](#reading-the-report).

## Report and response map

Two calls show what the detector does to one image: the report counts what each stage
dropped, and the response map shows what the detector sees. Each runs the detection again
with buffers of its own, so use them for finding a problem and not on every frame.

The map has the resolution that the configuration searches: half for `fast()`, double for
`thorough()`. `scale` is the number of map pixels per input pixel, and a map position `p`
is the input position `origin + p / scale`, in x and in y.

Rust:

```rust
use chess_corners::{Detector, DetectorConfig};

let detector = Detector::new(DetectorConfig::fast())?;

let report = detector.diagnostics().report_u8(img, width, height)?;
println!("{report}");
println!("{} candidates, {} corners", report.search.candidates, report.corners);

let response = detector.diagnostics().response_map_u8(img, width, height)?;
let map = &response.map;
println!("{}x{} at scale {}", map.width(), map.height(), response.scale);
let [x, y] = response.to_input([10.0, 20.0]); // map position to input pixels
```

Python:

```python
detector = chess_corners.Detector(chess_corners.DetectorConfig.fast())

report = detector.detection_report(img)
print(report)
print(report.search.candidates, report.corners)

response = detector.response_map(img)
print(response.map.shape, response.scale)      # (H', W') float32 array
x = response.origin + 10.0 / response.scale    # map position to input pixels
```

JavaScript:

```js
const detector = ChessDetector.withConfig(DetectorConfig.fast());

const report = detector.diagnosticsReportRgba(imageData.data, width, height);
console.log(report.toString());
console.log(report.search.candidates, report.corners);

const response = detector.diagnosticsResponseMapRgba(imageData.data, width, height);
const values = response.map;                   // Float32Array, row by row
console.log(response.width, response.height, response.scale);
```

## Region of interest

If you know where the board is, for example from the previous video frame, search
only there. This saves time and avoids false corners elsewhere:

| Language | Call |
|---|---|
| Rust | `detector.detect_roi(&img, Roi::new(x0, y0, x1, y1).unwrap())`, or `detect_u8_roi` for a raw buffer |
| Python | `detector.detect(img, roi=(x0, y0, x1, y1))` |
| JavaScript | `detector.detectRoi(pixels, width, height, x0, y0, x1, y1)`, or `detectRgbaRoi` |
| C++ | `detector.detect(pixels, width, height, chess_corners::Roi{x0, y0, x1, y1})` |
| C | `cc_detector_detect_u8_roi(detector, pixels, width, height, stride, x0, y0, x1, y1, &result)` |

The bounds are whole, non-negative pixels. You get the corners with `x0 <= x < x1` and
`y0 <= y < y1`, in coordinates of the full image, and the part of the ROI beyond
the right and bottom border is ignored.

The corners are those of the whole image, for the config you use. Cropping the image
yourself loses the corners near the edge of the crop; an ROI does not, because the
detector reads the pixels around it. Where there is no real corner, as in noise or print,
the axes can also differ: rounding decides them.
