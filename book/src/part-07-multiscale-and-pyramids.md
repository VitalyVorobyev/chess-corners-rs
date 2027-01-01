# Part VII: Multiscale pipeline

Parts II–V treated detection mostly as a single-scale operation: one
call, one image, one response map. When the board's squares are large, most
of that work is unnecessary: the corners are still there in an image of half
the size, which has a quarter of the pixels. The multiscale detector finds
them there and returns to the full image only for a small window around each
one.

`DetectorConfig::fast()` searches this way; its `scale` is `SearchScale::Half`. The
scales `Double`, `Triple` and `Quadruple` go the other way and search an enlarged
copy, for squares that are too small for the detector at the image's own resolution.

This part describes the pyramid crate ([§7.1](#71-image-pyramids)), the search from
half resolution ([§7.2](#72-coarse-to-fine-detection)) and the search on an enlarged
copy ([§7.3](#73-detection-on-an-enlarged-copy)).

---

## 7.1 Image pyramids

The pyramid builder itself lives in the standalone
`crates/box-image-pyramid` crate. The `chess-corners` facade depends on
it for its half-resolution level and does not re-export its types: to build a
pyramid of your own, add `box-image-pyramid` as a dependency.

The builder is intentionally narrow: no color, no arbitrary scaling;
just fixed 2x downsampling on `u8` grayscale images.

### 7.1.1 Image views and buffers

Two basic types represent images:

- `ImageView<'a>` – a borrowed view:

  ```rust
  pub struct ImageView<'a> {
      pub data: &'a [u8],
      pub width: usize,
      pub height: usize,
  }
  ```

  - `ImageView::new(width, height, data)` validates that
    `width * height == data.len()` and returns a view on success.

- `ImageBuffer` – an owned buffer:

  ```rust
  pub struct ImageBuffer {
      pub width: usize,
      pub height: usize,
      pub data: Vec<u8>,
  }
  ```

  It is used as backing storage for pyramid levels and exposes
  `as_view()` to obtain an `ImageView<'_>`.

These types keep the pyramid crate decoupled from any particular image
crate. When you call `Detector::detect` on an `image::GrayImage`, the
`chess-corners` facade converts from `image::GrayImage` to the
raw-slice pyramid API internally.

### 7.1.2 Pyramid structures and parameters

An image pyramid is represented as:

- `PyramidLevel<'a>` – a single level with:

  ```rust
  pub struct PyramidLevel<'a> {
      pub img: ImageView<'a>,
      pub scale: f32, // relative to base (e.g. 1.0, 0.5, 0.25, ...)
  }
  ```

  With pixel centres at whole coordinates, position \\(x\\) in a level is
  \\((x + 0.5)/\mathrm{scale} - 0.5\\) in the base image: a pixel lies at
  the centre of the block it averages. The same holds for \\(y\\).

- `Pyramid<'a>` – a top‑down collection where `levels[0]` is
  the base image (scale 1.0), and subsequent levels are downsampled
  copies:

  ```rust
  pub struct Pyramid<'a> {
      pub levels: Vec<PyramidLevel<'a>>,
  }
  ```

The shape of the pyramid is controlled by:

```rust
pub struct PyramidParams {
    pub num_levels: u8,
    pub min_size: usize,
}
```

- `num_levels` – maximum number of levels (including the base).
- `min_size` – smallest allowed dimension (width or height) for any
  level; once a level would fall below this size, construction stops.

The actual type is `#[non_exhaustive]`, so external code should start
from `PyramidParams::default()` and mutate the public fields.

The default is `num_levels = 1`, `min_size = 128`: no downsampling.

### 7.1.3 Reusable buffers

To avoid frequent allocations, `PyramidBuffers` holds the owned
buffers for non‑base levels:

```rust
pub struct PyramidBuffers {
    levels: Vec<ImageBuffer>,
}
```

Typical usage:

1. Construct a `PyramidBuffers` once, often using
   `PyramidBuffers::with_capacity(num_levels)` to pre‑reserve space.
2. For each frame, call the pyramid builder with a base `ImageView`
   and the same buffers. They are resized as needed and keep their
   memory, so frames of alternating sizes do not allocate again.

The [`Detector`](https://docs.rs/chess-corners) struct in the
`chess-corners` facade owns a `PyramidBuffers` internally; building it
once and calling `detect`/`detect_u8` repeatedly reuses the same
buffers across frames.

### 7.1.4 Building the pyramid

The core builder is:

```rust
pub fn build_pyramid<'a>(
    base: ImageView<'a>,
    params: &PyramidParams,
    buffers: &'a mut PyramidBuffers,
) -> Pyramid<'a>
```

It takes the base image as level 0, then repeatedly:

1. halves the width and height (integer division by 2, so an odd last
   row or column is dropped),
2. checks against `min_size` and `num_levels`,
3. ensures the appropriate buffer exists in `PyramidBuffers`,
4. calls `downsample_2x_box` to fill the next level.

If `num_levels == 0` or either side of the base image is already smaller
than `min_size`, the function returns a pyramid with no levels. The
detector then searches the full image ([§7.2](#72-coarse-to-fine-detection)).

### 7.1.5 The downsampling kernel

The downsampling kernel is a simple 2×2 **box filter**:

- for each output pixel, average the corresponding 2×2 block in the
  source image (with a small rounding tweak to keep values in 0–255),
- write the result into the next level’s `ImageBuffer`.

The kernel is one plain loop that the compiler vectorizes, on stable Rust
too. With the features `par_pyramid` and `rayon` together, a level of a
million pixels or more is split over threads. Below that, threads range from
about 13% faster to several times slower, depending on the machine. The
result is the same bit for bit.

Level \\(L\\) is therefore the average over blocks of
\\(2^L \times 2^L\\) base pixels, apart from rounding to whole gray levels
at each step. Such an average weakens fine periodic texture but does not
remove it: stripes at 3/8 cycle per pixel appear in level 1 as stripes at
1/8 cycle per input pixel, with 0.38 of their amplitude. For the detector
this costs little: on real images, `fast()` with a wider filter gained at
most 1.8 points of recall in its best class of images, lost up to 1.1 in its
worst, and moved no corner that both find. If you use the pyramid on its own
and need such texture suppressed, use a resampling crate with a wider kernel.

---

## 7.2 Coarse-to-fine detection

On each `detect` / `detect_u8` call with `SearchScale::Half`
(`crates/chess-corners/src/multiscale.rs`):

1. **Halve the image.** If the shorter side of the copy would be below 128 px, the
   detector searches the full image instead, as with `SearchScale::Full`. On such small
   images there is little to save.
2. **Search the copy** with the detector's own localizer to get the seeds. The
   image refiner does not run: a seed only places a window, so a rejection
   here would lose a corner that the full image resolves.
3. **Search around each seed** in the full image:
   - Pixel `c` of the copy covers pixels `2c` and `2c + 1`, so its centre is at
     `2·(c + 0.5) − 0.5`.
   - A window around that point, clamped to the image, holds every peak up to 2.5 px
     away, with the margin that the suppression window and the refiner's patch need at
     its edge. A larger window costs more and may pick up a neighbouring corner; a
     smaller one misses the corner if the seed is off.
   - `ChessDetector::compute_response_patch` computes the response inside the window.
     Its rings read pixels beyond the window, so only the suppression and the refiner
     need the margin. Along the image border the margin is the same as for a full frame.
   - The peaks are detected and localized as in a full frame, with the image refiner
     when one is set.
4. **Merge.** Of two corners within 3 px of each other only the stronger one is kept.
   This removes the duplicates that overlapping windows find, and keeps the corners of
   squares of 4 px and more apart.
5. **Describe.** The axes of the merged corners are fitted on the full image, unless the
   config switches the fit off.

With the `rayon` feature the seeds are processed in parallel, each worker with its own
scratch, and the results are collected in seed order, so the output is the same.

**Why one level and not more.** Each further level doubles the smallest square that is
found. It saves little, since the first already leaves a quarter of the pixels to scan,
and costs much: with a level at quarter resolution `fast()` loses 73 points of recall on
ChArUco squares of 43 px on
[real images](https://github.com/VitalyVorobyev/chess-corners-rs/blob/main/docs/reference/real-benchmark.md#pyramid),
and 25 on blurred ones of 40 to 80 px.

---

## 7.3 Detection on an enlarged copy

With `SearchScale::Double`, `Triple` or `Quadruple` the detector searches a copy of the
input enlarged \\(k = 2, 3, 4\\) times by bilinear interpolation, so that the
ChESS ring (5 px) fits squares it does not fit at the input's own
resolution. Interpolation adds no information, though: a refiner window on
the enlarged copy covers `k` times fewer input pixels and fits the
interpolation as well as the corner. The stages therefore split:

| Stage | Pixels it reads |
|-------|-----------------|
| Response, peaks, the detector's own localizer | enlarged copy |
| Image refiner | input |
| Merging | input coordinates |
| Orientation fit | enlarged copy, at the final position |

Each peak is mapped to the input, `x = (x' + 0.5) / k − 0.5`, before the
image refiner runs. Without an image refiner, or for a peak that
`OnReject::KeepCenterOfMass` keeps, the center of mass is computed on
the enlarged response and mapped the same way.

## 7.4 Buffer reuse across frames

`Detector` owns the copies and its scratch buffers, so calling
`detector.detect(&img)` (or `detector.detect_u8(...)`) repeatedly does
not re-allocate. Build the detector once at start-up and feed
successive frames to it.

---

Next: [Part VIII](part-08-position-error.md) — how far off a corner
is, and how to weight corners in a fit.
