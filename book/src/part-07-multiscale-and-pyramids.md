# Part VII: Multiscale pipeline

Parts II–V treated detection mostly as a single-scale operation: one
call, one image, one response map. In practice, frames vary in scale
and blur — a chessboard can occupy a small fraction of a large sensor,
or sit far enough from the camera that the corner pattern is heavily
blurred. For those cases the `chess-corners` crate offers a
coarse-to-fine multiscale detector built on top of fixed 2× image
pyramids.

This part describes:

- the `DenseDetector` trait that abstracts over the two detectors,
- how the pyramid utilities work,
- how the coarse-to-fine detector uses them,
- how to pick a multiscale configuration.

The multiscale path is available for **both** the ChESS and Radon
detectors. The `multiscale: MultiscaleConfig` field sits at the top
level of `DetectorConfig` and is honoured symmetrically by both.
`MultiscaleConfig::SingleScale` skips the pyramid entirely;
`MultiscaleConfig::Pyramid { levels, min_size, refinement_radius }`
enables it. See
[Part IV §4.7](part-04-radon-detector.md#47-coarse-to-fine-radon) for
the Radon-specific preset and when to prefer it over single-scale
Radon.

---

## 7.0 The `DenseDetector` trait

The multiscale orchestrator in `crates/chess-corners/src/multiscale.rs`
is generic over a `DenseDetector` implementor. Two zero-sized marker
types in `chess-corners-core` satisfy the trait:

- `ChessDetector` — drives the ChESS ring-based response.
- `RadonDetector` — drives the whole-image Duda-Frese Radon response.

```rust
// chess-corners-core public API (simplified)
pub trait DenseDetector {
    type Params;
    type Buffers: Default;
    type Response<'a> where Self: 'a, Self::Buffers: 'a;

    fn compute_response<'a>(
        &self,
        view: ImageView<'_>,
        params: &Self::Params,
        buffers: &'a mut Self::Buffers,
    ) -> Self::Response<'a>;

    fn detect_corners(
        &self,
        response: &Self::Response<'_>,
        params: &Self::Params,
        refine_border: i32,
    ) -> Vec<Corner>;

    fn compute_response_patch<'a>(
        &self,
        base: ImageView<'_>,
        roi: (usize, usize, usize, usize),
        params: &Self::Params,
        buffers: &'a mut Self::Buffers,
    ) -> Self::Response<'a>;
}
```

`DenseDetector` and its two implementors are public re-exports of
`chess-corners-core`, so the trait is available to downstream crates
that want to extend the pipeline with a custom response kernel.
Subpixel image-domain refinement (saddle-point) is
**not** part of the trait — it runs detector-agnostically via
`chess_corners_core::refine_corners_on_image`.

The `chess-corners` facade routes the active `DetectorConfig::strategy`
variant to the corresponding `DenseDetector` implementor at the start of
each `detect` call; neither the user nor the multiscale code needs to
branch on the strategy explicitly.

---

## 7.1 Image pyramids

The pyramid builder itself lives in the standalone
`crates/box-image-pyramid` crate. The `chess-corners` facade depends on
it for multiscale detection and re-exports the main configuration and
buffer types (`PyramidParams`, `PyramidBuffers`, `ImageBuffer`) for
convenience.

The builder is intentionally narrow: no color, no arbitrary scaling;
just fixed 2x downsampling on `u8` grayscale images, with optional
SIMD/`rayon` acceleration when `par_pyramid` is enabled.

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

The default is `num_levels = 1`, `min_size = 128`. If you need more
coarse-to-fine help on small or blurred boards, `num_levels = 2` or
`num_levels = 3` is a common starting point.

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
   and the same buffers. The code automatically resizes or reuses
   internal buffers as needed.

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

1. halves the width and height (integer division by 2),
2. checks against `min_size` and `num_levels`,
3. ensures the appropriate buffer exists in `PyramidBuffers`,
4. calls `downsample_2x_box` to fill the next level.

If `num_levels == 0` or either side of the base image is already smaller
than `min_size`, the function returns a pyramid with no levels. The
detector treats that like a pyramid with only the base level and runs
single-scale ([§7.2.2](#722-multiscale-workflow-under-detectordetect)).

### 7.1.5 Downsampling and feature combinations

The downsampling kernel is a simple 2×2 **box filter**:

- for each output pixel, average the corresponding 2×2 block in the
  source image (with a small rounding tweak to keep values in 0–255),
- write the result into the next level’s `ImageBuffer`.

Depending on features:

- without `par_pyramid`, downsampling always uses the scalar
  single-thread path even if `rayon` / `simd` are enabled elsewhere.
- with `par_pyramid` but no `rayon`/`simd`, `downsample_2x_box_scalar`
  runs in a single thread.
- with `par_pyramid` + `simd`, `downsample_2x_box_simd` uses portable
  SIMD to process multiple pixels at once.
- with `par_pyramid` + `rayon`, `downsample_2x_box_parallel_scalar`
  splits work over rows; with both `rayon` and `simd`,
  `downsample_2x_box_parallel_simd` combines row-level parallelism with
  SIMD inner loops.

As with the core ChESS response, all paths are designed to produce
identical results except for small rounding differences; they only
differ in performance.

---

## 7.2 Coarse-to-fine detection

The multiscale detector is implemented in
`crates/chess-corners/src/multiscale.rs`. Its job is to:

- optionally build a pyramid from the base image,
- run the active `DenseDetector` on the **smallest** level to find
  coarse corner candidates,
- detect again around each coarse corner in the base image, using small
  ROIs,
- merge near‑duplicate refined corners,
- convert them into `CornerDescriptor` values in base‑image
  coordinates.

### 7.2.1 Coarse-to-fine parameters

Multiscale settings are expressed through `MultiscaleConfig`, the
value at `DetectorConfig.multiscale`:

```rust
pub enum MultiscaleConfig {
    SingleScale,
    Pyramid {
        levels: u8,
        min_size: usize,
        /// ROI radius at the coarse level.
        refinement_radius: u32,
    },
}
```

- `levels` – maximum number of levels (including base).
- `min_size` – smallest allowed dimension; stops halving once a level
  would fall below this size.
- `refinement_radius` – radius of the ROI around each coarse corner in
  **coarse-level** pixels; converted to base-level pixels internally.

The top-level `DetectorConfig.merge_radius` (in input-image pixels)
controls duplicate suppression after refinement.

`DetectorConfig::chess_multiscale()` constructs the preset
`MultiscaleConfig::pyramid_default()` — equivalent to
`MultiscaleConfig::pyramid(3, 128, 3)` — which is a reasonable
starting point:

- 3 pyramid levels with minimum size 128,
- ROI radius 3 at the coarse level (scaled up at the base; with 3 levels this is ≈12 px at full resolution).

### 7.2.2 Multiscale workflow under `Detector::detect`

The [`Detector`](https://docs.rs/chess-corners) struct in
`chess-corners` owns a `PyramidBuffers` internally. The multiscale
pipeline is opt-in via `DetectorConfig.multiscale =
MultiscaleConfig::Pyramid { … }`; with
`MultiscaleConfig::SingleScale` the detector takes the single-scale
path. Both the ChESS and Radon strategies are routed through the same
coarse-to-fine orchestrator via the `DenseDetector` trait. The
pipeline on each `detect` / `detect_u8` call is:

1. **Build the pyramid** using the multiscale settings and the
   detector's owned buffers.
2. **Single‑scale special case** – if the pyramid has no level below the
   base image (`levels = 1`, or an image too small to halve):
   - run the active detector on the base image to get `Corner` values,
     exactly as `MultiscaleConfig::SingleScale` does,
   - merge and convert them with `describe_corners`,
   - return descriptors directly.
3. **Coarse detection**:
   - take the smallest level in the pyramid (`pyramid.levels.last()`),
   - run the detector there with its own localizer to get the seeds. The
     image refiner does not run: a seed only places an ROI, so a rejection
     here would lose a corner that the base image resolves.
   - if there are no seeds, return an empty set.
4. **ROI detection** — for each seed:
   - project it into the base image. Pixel `c` of a level at scale `1/k`
     covers base pixels `k·c` to `k·c + k`, so its centre is at
     `k·(c + 0.5) − 0.5`,
   - carve an ROI around that point (§7.3.3) and clamp it to the image,
   - compute the response inside the ROI with
     `DenseDetector::compute_response_patch`. Its rings read base-image
     pixels beyond the ROI, so only the suppression window and the refiner's
     patch need a margin inside the ROI's edge. Along the image border the
     margin is the same as for a full frame,
   - detect and localize the peaks as in a full frame, with the image
     refiner when one is set.
5. **Merging and describing**:
   - run `merge_corners_simple` with `merge_radius` to combine corners
     whose positions are within `merge_radius` of each other, keeping the
     stronger one.
   - convert merged `Corner` values into `CornerDescriptor`s using
     `describe_corners` with `params.ring_radius()`.

The final `describe_corners` step honours the top-level
`orientation_method`: with the orientation fit disabled
(`without_orientation()`) it is skipped, and every returned descriptor
carries `axes = None`.

When the `rayon` feature is enabled, the ROI step processes the seeds
in parallel, each worker with its own scratch, and
collects the results in seed order, so the output is the same as the
straightforward loop used without it.

### 7.2.3 Detection on an upscaled image

With `DetectorConfig.upscale` set to `Fixed(k)`, the steps above run on a
copy of the input enlarged `k` times by bilinear interpolation, so that the
ChESS ring (5 px) fits squares it does not fit at the input's own
resolution. Interpolation adds no information, though: a refiner window on
the enlarged copy covers `k` times fewer input pixels and fits the
interpolation as well as the corner. The stages therefore split:

| Stage | Pixels it reads |
|-------|-----------------|
| Response, peaks, the detector's own localizer | upscaled copy |
| Image refiner (`refiner`), noise estimate, position covariance | input |
| Merging (`merge_radius`) | input coordinates |
| Orientation fit | upscaled copy, at the final position |

Each peak is mapped to the input, `x = (x' + 0.5) / k − 0.5`, before the
image refiner runs. Without an image refiner, or for a peak that
`OnRefinerReject::KeepCenterOfMass` keeps, the center of mass is computed on
the enlarged response and mapped the same way; such a corner has no position
covariance ([Part VIII](part-08-uncertainty.md)).

Squares of about 3 px need a smaller `merge_radius` than the default of
`3.0`, or neighbouring corners merge: use half a square.

### 7.2.4 Buffer reuse across frames

`Detector` owns the pyramid and upscale scratch buffers, so calling
`detector.detect(&img)` (or `detector.detect_u8(...)`) repeatedly does
not re-allocate. Build the detector once at start-up and feed
successive frames to it.

---

## 7.3 Choosing multiscale configs

The behavior of the multiscale detector is driven primarily by
`MultiscaleConfig` (the value at `DetectorConfig.multiscale`) plus the
top-level `DetectorConfig.merge_radius`:

- `levels`,
- `min_size`,
- `refinement_radius`,
- `merge_radius` (top-level field).

Here are some practical guidelines and starting points. These apply
equally to both detectors.

### 7.3.1 Single-scale vs multiscale

- **Single-scale**:
  - Set `cfg.multiscale = MultiscaleConfig::SingleScale`.
  - The detector runs once at the base resolution and skips coarse
    refinement.
  - This is a good choice when:
    - the chessboard occupies a large portion of the frame,
    - the board is reasonably sharp, and
    - you want maximum recall at a fixed scale.

- **Multiscale**:
  - Use `levels` in the range 2–4 for most use cases.
  - More levels mean:
    - coarser initial detection on a smaller image,
    - more refinement work at the base level,
    - a different seed/refine tradeoff that should be measured on the
      target image set.

As a rule of thumb, start with `levels = 3` and adjust only if your
measurements show a recall or latency problem.

### 7.3.2 `min_size` and pyramid coverage

`min_size` limits how small the smallest level can be. If the short side
of the base image is below `2 * min_size`, no second level fits and the
detector runs single‑scale regardless of `levels`, also when the image is
smaller than `min_size` itself.

Recommendations:

- Choose `min_size` so that the smallest level still has a few pixels
  per square on the chessboard. If your board is already small in the
  base image, a too‑aggressive `min_size` may collapse the pyramid and
  give you no coarse‑to‑fine benefit.
- For high-resolution inputs (for example 4K), `min_size` values around
  128 or 256 are useful starting points, but they are not universal.

### 7.3.3 ROI radius

`refinement_radius` is specified in **coarse-level pixels** and
converted to base-level pixels using the pyramid scale. Internally,
the code raises it where needed so that peaks are found up to 2.5 base
pixels from the projected seed, after the margin the ROI's edge needs for:

- the NMS window,
- the refiner's patch,
- for Radon, the peak fit.

Larger ROIs:

- cost more to process (bigger patches),
- can recover from slightly off coarse positions,
- may pick up nearby corners if multiple corners are close together.

Smaller ROIs:

- are faster,
- assume coarse positions are already fairly accurate.

The default `refinement_radius = 3` is a reasonable compromise. Increase it
if you see coarse corners that consistently refine to the wrong
locations; decrease it if performance is tight and coarse positions
are already good.

### 7.3.4 Merge radius

`merge_radius` controls the distance (in input pixels) used to merge
refined corners. If two corners fall within this radius of each other,
only the stronger one is kept. `0` turns merging off.

Guidelines:

- Values around 1.5–2.5 pixels are useful starting points for ordinary
  printed calibration boards.
- If your detector tends to produce duplicate corners around the same
  junction (e.g., because the ROI refinement finds multiple close
  maxima), increase `merge_radius`.
- If you need to preserve nearby but distinct corners (e.g., very
  fine grids), consider decreasing it slightly.

### 7.3.5 Putting it together

Some example presets:

- **Default multiscale** (good starting point, ChESS):

  - `DetectorConfig::chess_multiscale()` — `MultiscaleConfig::pyramid_default()`:
    3 levels, `min_size = 128`, `refinement_radius = 3`, `merge_radius = 3.0`.

  ```rust
  use chess_corners::DetectorConfig;
  let cfg = DetectorConfig::chess_multiscale();
  ```

- **Custom pyramid depth**:

  ```rust
  use chess_corners::{DetectorConfig, MultiscaleConfig};
  let cfg = DetectorConfig::chess_multiscale()
      .with_multiscale(MultiscaleConfig::pyramid(4, 64, 4));
  ```

- **Coarse-to-fine Radon** (blurry / low-contrast large frames):

  - `DetectorConfig::radon_multiscale()` — a 2-level pyramid with the
    Radon response kernel.
  - See [Part IV §4.7](part-04-radon-detector.md#47-coarse-to-fine-radon).

- **Fast single-scale** (ChESS, sharp calibration boards):

  - `DetectorConfig::chess()` — no pyramid, minimal memory.

- **Robust small-board detection**:

  - `pyramid_levels = 3–4`, `pyramid_min_size` tuned to a handful of
    pixels per square (e.g., 64–128), `refinement_radius = 4–5`,
    `merge_radius = 2.0–3.0`.

Once you’ve chosen parameters that work well for your dataset, you can
encode them in your `DetectorConfig` for library use or in a CLI config
JSON for batch experiments.

---

Next: [Part VIII](part-08-uncertainty.md) — what the per-corner
position covariance describes, where it holds, and how to use it.
