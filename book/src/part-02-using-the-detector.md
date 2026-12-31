# Part II: Using the library

This part starts with the choice of a configuration ([§2.1](#21-which-config-do-i-need)),
lists every setting ([§2.2](#22-configuration-reference)), and then shows the
API in Rust, Python, JavaScript and on the command line. C and C++ are in
[Part X](part-10-cpp-bindings.md).

<a id="21-choosing-a-level"></a>

## 2.1 Which config do I need?

Start with `DetectorConfig::balanced()`, the default. Whether you need another
config depends on the size of a square in pixels ([§2.1.1](#211-the-three-levels)
says how to measure it), on the kind of board, and on whether the image is sharp.
Choose by all three: a wrong choice gives no error, only fewer corners or wrong
ones.

| Square | Chessboard | PuzzleBoard | ChArUco, sharp | ChArUco, blurred |
|--------|------------|-------------|----------------|------------------|
| 40 px or more | `balanced()` | `balanced()` | `balanced()` | `balanced()` |
| 20 to 40 px | `balanced()` | `balanced()` | `thorough()` | `thorough()` |
| 14 to 20 px | `balanced()` | `thorough()` | `thorough()`, refiner radius 1 | `thorough()`, refiner radius 1; loses corners from a blur of about σ 1 px |
| 8 to 14 px | `balanced()` | `thorough()` | `thorough()`, `upscale` 4, refiner radius 1 | none is good: improve the focus |
| 5 to 8 px | `thorough()`, `threshold` 15, refiner radius 1 | the same as for a chessboard | none is good: move closer | none is good: move closer |

- **`upscale` 4 belongs in its one cell.** On ChArUco squares of 87 px it loses 18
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
- The numbers come from the [benchmark on real images](https://github.com/VitalyVorobyev/chess-corners-rs/blob/main/docs/reference/real-benchmark.md).
  [§2.1.2](#212-charuco-boards-need-larger-squares) explains the ChArUco columns and
  [§2.1.3](#213-replacing-the-radon-detector) the small squares.

Some cases need one more change:

| Your case | Use | Why |
|-----------|-----|-----|
| Best positions, for calibration | the config of the table | On a plain chessboard a slower level is not more accurate. Beside markers and dots, and on small squares, `thorough()` is ([§2.1.4](#214-accuracy)). |
| Sharp PuzzleBoard with squares of 20 to 40 px; or `thorough()` is too slow for smaller ones, or for sharp ChArUco squares of 20 to 40 px | `balanced()` `.with_refiner(ImageRefiner::saddle_point())` | It sets the refiner radius to 2, not 3. The smaller window stays clear of dots and markers: on photographs the error falls by 29 to 83%. Not for faint or blurred images, where it loses corners and accuracy. `thorough()` has radius 2 already. |
| Real-time video | `fast()` `.without_orientation()` | Chessboard squares of 14 px or more, ChArUco 80 px; with smaller ones, `balanced().without_orientation()`. `fast()` does not save time on every image ([§2.1.1](#211-the-three-levels)). Keep the axes if you use them. Create one `Detector` and use it for every frame, so that its buffers are allocated once. |
| Cluttered background | `.with_threshold(100.0)` | It costs no corners at normal contrast. If your squares are large enough, `fast()` reports still fewer false corners. |
| It found nothing, or too little | | Follow [§2.1.5](#215-it-found-nothing). |
| It found too many | | Follow [§2.1.6](#216-it-found-too-many). |

The names are the same in Python, camelCase in JavaScript
(`withThreshold`, `withoutOrientation`), and `cc_config_balanced()` and so on in
C. Percentages in this section are from synthetic boards with exactly known
corners unless it says otherwise.

### 2.1.1 The three levels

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

The run times are ratios from [§9.8](part-09-benchmarks.md#98-whole-pipeline-run-time),
measured on three sample images. The levels do the same work on each corner they
find, so `fast()` gains most where the image is large and the corners are few. On small
photographs with many corners it took up to 1.4 times as long as `balanced()`.

**Measuring your squares.** Open the image with the smallest board at its
original resolution. Count the pixels between two neighbouring corners where
the board looks smallest: at its far side, along the direction it is tilted.
The sizes were measured without perspective, so keep some margin.

### 2.1.2 ChArUco boards need larger squares

ChESS compares 16 pixels on a ring of radius 5 px around each candidate
([Part III](part-03-chess-detector.md#31-rings-and-sampling-geometry)). If the
black border of a ChArUco marker falls inside the ring, the corner is lost. The
white gap between corner and marker must be at least 5 px for `balanced()`,
10 px for `fast()` and 2.5 px for `thorough()`. The level table assumes a gap of
1/8 of a square (markers 3/4 as wide as the squares); larger markers need larger
squares.

Corners found on a real ChArUco board of that shape, by square size
([benchmark](https://github.com/VitalyVorobyev/chess-corners-rs/blob/main/docs/reference/real-benchmark.md)):

| | 87 px | 43 px | 22 px | 11 px |
|--|--:|--:|--:|--:|
| `fast()` | 99% | 81% | 5% | 3% |
| `balanced()` | 100% | 99% | 82% | 3% |
| `thorough()` | 98% | 100% | 100% | 80% |
| `thorough()`, `upscale` 4 | 80% | 99% | 100% | 99% |

A larger factor makes the ring smaller in the scene. It then fits beside a small
marker, and no longer sees corners that are blurred or belong to large squares.

The marker also disturbs the saddle-point refiner, which fits a surface to the
pixels around the corner: 5×5 in `thorough()`, 7×7 in the other two. Where that
window reaches the marker, the fitted corner is pulled toward it, and nothing in
the output shows this. On squares below about 18 px, set the radius to 1 (3×3
pixels). This is the config for sharp ChArUco squares of 8 to 14 px:

```rust
use chess_corners::{DetectorConfig, ImageRefiner, SaddlePointConfig, UpscaleConfig};

let mut window = SaddlePointConfig::default();
window.radius = 1;
let tiny_charuco = DetectorConfig::thorough()
    .with_upscale(UpscaleConfig::Fixed(4))
    .with_refiner(ImageRefiner::SaddlePoint(window));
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

<a id="213-very-small-squares-and-radon"></a>

### 2.1.3 Replacing the Radon detector

`DetectorConfig::radon()` runs another detector
([Part IV](part-04-radon-detector.md)), which looks at a smaller area than the
ChESS ring. **It is deprecated**, works unchanged until 3.0, and is then removed. In
the [benchmark on real images](https://github.com/VitalyVorobyev/chess-corners-rs/blob/main/docs/reference/real-benchmark.md#radon-against-chess),
`thorough()` finds more corners in seven of eight classes of images, and equals it in
the eighth with the settings below. What to use instead depends on the board:

| Your images | Instead of `radon()` |
|-------------|----------------------|
| Chessboard, PuzzleBoard | `thorough()`. For squares below about 8 px also `threshold` 15 and refiner radius 1. On PuzzleBoard squares of 5 px, `radon()` finds 82% of the corners, `thorough()` 60%, and 94% with these two settings. |
| Sharp ChArUco, squares of about 8 to 14 px | `thorough()` with `upscale` 4 and refiner radius 1 ([code](#212-charuco-boards-need-larger-squares)). At 11 px both find 99% of the corners; `radon()` adds 16 false corners per 100, this config 1.4. It returns more corners inside the markers, though. Use it nowhere else: it adds false corners and loses blurred ones. |
| Evenly blurred ChArUco without white insets | **Nothing equal**, see below. |
| Any, with `radon_multiscale()` | `thorough()`, about as fast: 26.0 against 27.7 ms on the 2048×1536 sample image ([release 2.3.0](https://github.com/VitalyVorobyev/chess-corners-rs/blob/v2.3.0/README.md#performance)). |

**Where you lose corners.** On evenly blurred ChArUco boards without white squares
printed inside the black ones, `radon()` finds 2 to 18 points more than
`thorough()` with `upscale` 4 and radius 1: with squares of about 11 px from a blur of σ 0.5 px on, with 15 px from
σ 1 px. This was seen with blur added to images of one board; a board with white
insets shows the reverse. On rendered chessboards of 4 to 6 px with strong blur
`radon()` finds more too, which photographs with added blur do not confirm. The
remedy is better focus or more pixels per square.

**There is no good configuration for chessboard squares of 4 px or less.** At
4 px, `thorough()` finds every corner of a sharp board but none on some poses at
a blur of σ 1.5 px. Move the camera closer or use a higher resolution.

### 2.1.4 Accuracy

On sharp synthetic boards all three levels place corners to 0.014 px RMS per
axis. What changes that:

- **The saddle-point refiner.** Every preset but `DetectorConfig::chess()` uses
  it. Without it the error is 0.054 px.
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
  11 to 20 px. The reason is its smaller refiner window, which stays clear of what lies next
  to the corner. `balanced()` with a refiner radius of 2 gains as much on the corners
  that it finds.

So on a plain chessboard better focus and light improve a calibration, and a slower
level does not. On the blurred ChArUco boards of the benchmark, with squares of 40 to
80 px, `thorough()` even has 45% more error.

### 2.1.5 It found nothing

Or it misses corners. The [report](#reading-the-report) says at which stage. Go through
these steps in order:

1. **Use the plain preset.** Remove every other setting.
2. **Check the pixels.** The detector needs 8-bit gray, row by row, without
   padding. The buffer length is checked, but a swapped width and height is not.
   Scale 16-bit images so that they use the whole range from 0 to 255.
3. **Measure the squares** and compare them with the tables. If they are too
   small, change the config as the table in [§2.1](#21-which-config-do-i-need) says.
4. **If the squares are blurred**, use `balanced()`, not `thorough()`, wherever the
   table does not ask for `thorough()`.
   Then improve the focus.
5. **If dark and light differ by about 40 gray levels or less**, lower
   `threshold`: to `30` for `balanced()` and `fast()`, and below `30` for
   `thorough()`, which starts there. At a
   contrast of 20 gray levels and noise of σ 5, `balanced()` finds 73% of the corners,
   and 93% with `30`. Blur and low contrast together cost more: at a contrast of 40 and
   a blur of σ 2.5 px it finds 54%, and 76% with `30`.
6. **Look at the [response map](#27-report-and-response-map).** If the corners are
   peaks below the threshold, go back to step 5. If not, the squares are too small or
   too blurred.

#### Reading the report

The report counts the corner candidates after each stage. Print it with `--report` in
the CLI, or with the calls in [§2.7](#27-report-and-response-map). This is `balanced()`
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
- **search around each of them** (pyramid only): the search at full resolution around
  the first finds. The windows overlap, so many **merged duplicates** are normal.

### 2.1.6 It found too many

1. **Draw the corners on the image, and print the [report](#reading-the-report).**
   The corners inside ChArUco markers are real corners, and every configuration
   reports them.
2. **Use the first level your squares allow**, in the order `fast()`, `balanced()`,
   `thorough()`. A factor of `upscale` above 2 adds false corners on most boards.
3. **Raise `threshold`** to `100`. The counts in the level table fall to 16, 320
   and 54, and `thorough()` drops most letters of a printed caption. This costs
   nothing at normal contrast, except 3% of the corners on
   blurred 5 px squares; on the dim board of §2.1.4, `thorough()` loses one corner
   in nine. For `balanced()`, `150` leaves 40, but loses 15% of the corners of the
   dim board. Do not raise it on a board that is both dim and blurred.
4. **Search only where the board is**, with a
   [region of interest](#28-detecting-inside-a-region-of-interest).
5. **Match the corners to the board's grid** before you use them. No setting
   removes every false corner.

This is the CLI's report of `thorough()` on `testimages/mid.png`, a board with 77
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

## 2.2 Configuration reference

A preset sets every field:

| Preset | `threshold` | `multiscale` | `upscale` | Refiner radius |
|--------|--:|--|--|--|
| `fast()` | 60 | 2 levels | off | 3 |
| `balanced()` | 60 | off | off | 3 |
| `thorough()` | 30 | off | 2× | 2 |
| `chess()` | 30 | off | off | no refiner |

All other fields are the same in every preset, except that `thorough()` sets
`on_refiner_reject` to `KeepCenterOfMass`.

| Field | Unit, default | Meaning | Change it? |
|-------|---------------|---------|------------|
| `threshold` | absolute response, 60 | A candidate must exceed it. Higher gives fewer corners. | Yes |
| `upscale` | factor 2, 3 or 4 | Search on an enlarged copy. A factor above 2 loses blurred corners. | 4 for small ChArUco squares only ([§2.1](#21-which-config-do-i-need)) |
| `refiner` | saddle point, `radius` 3 px of the input image | Refines each corner on the image. `None` keeps the detector's own position. | `radius` 2 for sharp PuzzleBoards and ChArUco boards with squares below about 40 px ([§2.1](#21-which-config-do-i-need)), 1 for small ChArUco squares ([§2.1.2](#212-charuco-boards-need-larger-squares)), 5 for defocused images ([§2.1.4](#214-accuracy)) |
| `orientation_method` | `RingFit` | How the two axes are fitted. `without_orientation()` skips the fit. | `RingFit` to find a board, `DiskFit` when you use the angles themselves, off if you do not use the axes ([Part VI](part-06-orientation-methods.md#65-choosing-a-method)) |
| `multiscale` | off | Search on a half-resolution copy, then refine on the image. | Through a preset: `fast()` has it on |
| `strategy.chess.on_refiner_reject` (`with_chess`) | `Drop` | Whether a corner the refiner rejects is dropped or keeps its center-of-mass position. | No |

**Deprecated.** These settings work until 3.0, which fixes them at the values of the
presets. Leave them alone: where another value finds more corners on real images, it adds
false ones, or another preset finds more.

| Field | 3.0 fixes it at | Meaning |
|-------|-----------------|---------|
| `detection.nms_radius` | 2 px of the searched image | A corner must be the strongest within this distance. |
| `detection.min_cluster_size` | 2 | Neighbours with a positive response that a corner needs. |
| `merge_radius` | 3 px of the input image | Corners closer than this become one. |
| `multiscale`: `levels`, `min_size`, `refinement_radius` | 2 levels; 128 px; 3 px of the smaller copy | The size of the pyramid, and of the search around a corner found on the smaller copy. |
| `refiner`: `max_offset`, `det_margin`, `min_abs_det` | 1.5 px; 0.001; 0.0001 | When the refiner rejects a corner ([Part V](part-05-refiners.md#55-saddlepoint-image-refiner)). |
| `strategy.chess.center_of_mass.radius` | 2 px of the searched image | Window of the detector's own localizer. |
| `strategy.chess.ring` | `Canonical` | Ring radius 5 px of the searched image, or 10 px with `Broad`. For blurred boards lower the `threshold` instead. |

Also deprecated: the Radon detector with its own settings
([§2.1.3](#213-replacing-the-radon-detector)), whose presets are in
[Part IV](part-04-radon-detector.md#why-these-defaults), and `uncertainty`
([Part VIII](part-08-uncertainty.md)).

**`ImageRefiner::saddle_point()` has radius 2**, not the 3 of `balanced()`.
Setting it on `balanced()` makes the window smaller.

The JSON form has the same fields. An omitted key takes its value from
`balanced()`, and an unknown key is an error.
[`schemas/detector_config.json`](https://github.com/VitalyVorobyev/chess-corners-rs/blob/main/schemas/detector_config.json)
is its JSON Schema.

## 2.3 Rust

Add the facade crate:

```toml
[dependencies]
chess-corners = "2.4"
image = { version = "0.25", features = ["png", "jpeg"] }  # to read the file
```

### 2.3.1 Detection from an image file

```rust
use chess_corners::{Detector, DetectorConfig};
use image::ImageReader;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let img = ImageReader::open("board.png")?.decode()?.to_luma8();

    let mut detector = Detector::new(DetectorConfig::balanced())?;
    let corners = detector.detect(&img)?;

    println!("found {} corners", corners.len());
    Ok(())
}
```

`corners` is a `Vec<CornerDescriptor>` with subpixel positions and
their axes ([Part I §1.4](part-01-orientation.md#14-the-cornerdescriptor-output)).
For video, keep the `Detector` and call `detect` for each frame.

### 2.3.2 Another configuration

Take a preset, and change a field with a `with_*` method if
[§2.1](#21-which-config-do-i-need) tells you to:

```rust
use chess_corners::DetectorConfig;

let small_squares = DetectorConfig::thorough();
let video = DetectorConfig::fast().without_orientation();
let clutter = DetectorConfig::balanced().with_threshold(100.0);
```

`DetectorConfig::validate` checks a config without building a detector.

### 2.3.3 Tuning the image refiner

The tuning structs are `#[non_exhaustive]`: start from `Default` and set the
fields you need. This is the radius for defocused images of
[§2.1.4](#214-accuracy):

```rust
use chess_corners::{DetectorConfig, ImageRefiner, SaddlePointConfig};

let mut saddle = SaddlePointConfig::default();
saddle.radius = 5;
let cfg = DetectorConfig::balanced().with_refiner(ImageRefiner::SaddlePoint(saddle));
```

`without_refiner()` keeps the detector's own localizer.
[Part V](part-05-refiners.md) describes both.

### 2.3.4 Raw buffer API

If your pixels come from a camera SDK, FFI, or GPU pipeline, skip
the `image` crate and feed a packed `&[u8]`:

```rust
use chess_corners::{Detector, DetectorConfig};

fn detect(img: &[u8], width: u32, height: u32) -> Result<(), chess_corners::ChessError> {
    let mut detector = Detector::new(DetectorConfig::balanced())?;
    let corners = detector.detect_u8(img, width, height)?;
    println!("found {} corners", corners.len());
    Ok(())
}
```

`img` is `width * height` bytes, row by row, with `0` for black and `255` for
white. If your rows have padding or the pixels are RGB, copy the gray values to a
packed buffer first.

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

The Python `DetectorConfig` has the fields of
[§2.2](#22-configuration-reference) and the same presets. Assign to a field, or
use a `with_*` method, which returns a changed copy:

```python
cfg = chess_corners.DetectorConfig.balanced()
cfg.threshold = 100.0

video = chess_corners.DetectorConfig.fast().without_orientation()

saddle = chess_corners.SaddlePointConfig()
saddle.radius = 5
defocused = chess_corners.DetectorConfig.balanced().with_refiner(
    chess_corners.ImageRefiner.saddle_point(saddle)
)
```

`to_json()`, `from_json()`, `to_dict()` and `from_dict()` convert a config, and
`print()` shows it.

## 2.5 JavaScript / WebAssembly

Install the npm package `@vitavision/chess-corners`, or build it from source
with `wasm-pack build crates/chess-corners-wasm --target web`.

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

The config has the fields of [§2.2](#22-configuration-reference) and the same
presets, in camelCase:

```js
const video = DetectorConfig.fast().withoutOrientation();
const clutter = DetectorConfig.balanced().withThreshold(100.0);
```

`detector.getConfig()` returns a copy of the current config, and
`detector.applyConfig(cfg)` sets a new one. The
[package README](https://github.com/VitalyVorobyev/chess-corners-rs/blob/main/crates/chess-corners-wasm/README.md)
covers the typed tree, JSON and the diagnostics.

## 2.6 CLI

```bash
cargo run -p chess-corners --release --bin chess-corners -- \
    run config/chess_cli_config_example.json
```

The CLI:

- Loads the image at the config's `image` field. Supported input
  formats are PNG, JPEG, TIFF, BMP, WebP and GIF.
- Runs the detector with the configuration under `detector`.
- Writes a JSON summary and a PNG overlay with one mark per corner.

The config file holds the run's I/O settings at the top level and the
`DetectorConfig` under `detector`, in the JSON form of
[§2.2](#22-configuration-reference). Only `image` is required. Without
`detector` the CLI uses `balanced()`.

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

`config/chess_algorithm_config_example.json` is a `DetectorConfig` on its own,
the value of a `detector` key. It sets only what differs from `balanced()`:

```json
{
  "threshold": 100.0,
  "orientation_method": null
}
```

The config for sharp ChArUco squares of 8 to 14 px in JSON:

```json
{
  "threshold": 30.0,
  "upscale": { "fixed": 4 },
  "refiner": { "saddle_point": { "radius": 1 } },
  "strategy": { "chess": { "on_refiner_reject": "keep_center_of_mass" } }
}
```

`"orientation_method": null` skips the orientation fit, and each corner in the
output then has `"axes": null`. `"refiner": null` is no image refiner. The output
JSON repeats the full configuration under `detector`.

`--level fast|balanced|thorough` selects the detector configuration of a
file that has no `detector` block. With a `detector` block it is an error,
because each of the two names a whole configuration.

Per-flag overrides (applied on top of the JSON or the level):

- `--threshold <v>` (absolute response floor)
- `--refiner none|saddle_point` (`saddle_point` with its default radius, 2)
- `--upscale-factor 0|2|3|4`

`--report` prints how many corner candidates there were and how many each stage dropped
([§2.1.5](#reading-the-report)). A warning names every deprecated setting the config
uses, and the help text the deprecated flags.

Overlay examples on the sample images in `testimages/`:

![](img/small_chess.png)

![](img/mid_chess.png)

![](img/large_chess.png)

## 2.7 Report and response map

`diagnostics()` answers two questions about one image and the detector's own
configuration: what each stage dropped, and what the response looks like. Each call
runs the detection again with buffers of its own, so use it for finding a problem and
not on every frame. [§2.1.5](#215-it-found-nothing) and
[§2.1.6](#216-it-found-too-many) read two reports line by line.

The response map is the one the configuration searches: at half resolution for
`fast()`, at double resolution for `thorough()`. `scale` is the number of
map pixels per input pixel, and a map position `p` is the input position
`origin + p / scale`, in x and in y.

Rust:

```rust
use chess_corners::{Detector, DetectorConfig};

let detector = Detector::new(DetectorConfig::fast())?;

let report = detector.diagnostics().report_u8(img, width, height)?;
println!("{report}");
println!("{} candidates, {} corners", report.search.candidates, report.corners);

let response = detector.diagnostics().response_map_u8(img, width, height)?;
println!("{}x{} at scale {}", response.map.width(), response.map.height(), response.scale);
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

## 2.8 Detecting inside a region of interest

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
detector reads the pixels around it. With `upscale`, a pyramid and a `threshold` of 20
or less, fewer than 1 corner in 3,000 differs. The deprecated settings can change a few
corners too:

- **Radon.** Its `threshold` is a fraction of the strongest response in the searched
  pixels. An ROI without the strongest corner can add weaker ones. Rarely it loses a
  corner close to the threshold: on synthetic boards with noise of σ 12, 2 corners in
  65,000, and up to 0.3% with `upscale`.
- **A `merge_radius` near or above the corner spacing.** Which corners merge then
  depends on corners outside the ROI.

Where there is no real corner, as in noise or print, the axes can also differ:
rounding decides them.

---

Next: [Part III](part-03-chess-detector.md) describes the ChESS
response kernel, the detection pipeline, and the corner descriptor
fit.
