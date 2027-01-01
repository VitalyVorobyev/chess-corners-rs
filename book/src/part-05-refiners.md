# Part V: Subpixel localization

A detector's response peaks are not yet corner positions: ChESS finds
them on integer pixels. Calibration, pose estimation and homography fitting need
positions to a small fraction of a pixel, so every corner goes through
a subpixel localization step.

The library splits that step in two layers:

1. **The detector's own localizer**, which works on the detector's
   response map and is always there: the ChESS **center of mass**
   (§5.3). The deprecated Radon detector has a **peak fit** instead (§5.4).
2. An optional **image refiner**, which works on the input image
   around each corner: **SaddlePoint** (§5.5), set on
   `DetectorConfig::refiner`.

## 5.1 Why two layers

A response map is a smoothed picture of "corner-ness". Its maximum
sits near the corner, but how near depends on the response shape, not
on the corner: blur, board rotation and the corner's offset from the
pixel grid all bend the response, and a localizer that only looks at
the response inherits that bias. The image itself still holds the
exact geometry — two edges crossing — so a fit on the pixels can
remove it.

![Refined positions of one corner over 600 noise draws, for both localizers](img/refiner_scatter.png)

The figure repeats one synthetic corner under 600 draws of white noise. Each dot is a
refined position relative to the true corner (`+`); the cross marks the mean of the
cloud. The center of mass scatters by 0.017 px but lands 0.10 px beside the corner, and
no number of frames brings it back. The saddle-point fit on the image scatters by
0.020 px around the corner itself ([Part VIII](part-08-position-error.md) says how large
the error is on real images). The center of mass is cheap and needs nothing but the map
the detector already computed; the image refiner adds a fraction of a microsecond per corner. Every
preset but `DetectorConfig::chess()` sets it.

Where the image refiner starts, and what happens to a corner it cannot refine,
follows the detector:

- **ChESS** — the image refiner *replaces* the center of mass. It
  starts from the integer response peak; a corner it rejects is dropped,
  and a corner it does not converge on keeps the integer-grid fit.
  `ChessConfig::on_refiner_reject` set to
  `OnRefinerReject::KeepCenterOfMass` gives both kinds of corner their
  center-of-mass position instead. The corners the image refiner converges
  on are the same either way. On cluttered or blurred boards the refiner
  rejects real corners as well as clutter, so keeping them preserves the
  center of mass's recall while every corner it can fit gets the image
  refiner's accuracy. The refiner then filters nothing: false corners from
  image noise stay, unmarked, as they do without a refiner, and a grid
  finder may label one in place of a true corner. Remove them with a higher
  `threshold`. `Drop` is no substitute, because noise often looks like a
  small saddle that the refiner accepts.
- **Radon** (deprecated) — the image refiner runs *on top of* the peak fit. It
  starts from the peak-fit position, and a corner it does not refine to
  convergence keeps its peak-fit position; no corner is dropped.

```rust
use chess_corners::{DetectorConfig, ImageRefiner};

// ChESS with its center of mass.
let cfg = DetectorConfig::chess();
// ChESS with saddle-point refinement in place of the center of mass.
let cfg = DetectorConfig::chess().with_refiner(ImageRefiner::saddle_point());
// The other way round: a level without its refiner.
let cfg = DetectorConfig::balanced().without_refiner();
```

In JSON the refiner is the top-level
`"refiner"` key: `null` for none, or `{"saddle_point": {...}}`; an absent
key is the default, a saddle point with radius 3.

## 5.2 The refiner trait

Below the facade, every localizer that refines one seed at a time is a
`CornerRefiner` in `chess-corners-core`:

```rust
pub trait CornerRefiner {
    /// Half-width of the patch the refiner reads around the seed.
    fn radius(&self) -> i32;

    /// Refine one seed. `ctx` exposes the image and/or response map.
    fn refine(&mut self, seed_xy: [f32; 2], ctx: RefineContext<'_>) -> RefineResult;
}
```

A `RefineResult` carries the refined `(x, y)`, a refiner-specific
`score`, and a `RefineStatus`:

- `Accepted` — refined position is inside `radius`-sized support and
  below the refiner's rejection thresholds.
- `OutOfBounds` — the patch would read past the image border.
- `IllConditioned` — the refiner's local system was singular or too
  eccentric (edge rather than corner), or the center-of-mass window
  holds no positive response.
- `Rejected` — the refined offset exceeded the refiner's
  `max_offset`, or a per-refiner score threshold fired.

The trait is sealed; the built-in implementations are
`CenterOfMassRefiner`, `SaddlePointRefiner` and the `Refiner` enum that
dispatches over them. Core's `RefinerKind` selects an image refiner
(`RefinerKind::SaddlePoint`); the center of mass is configured on
`ChessParams::center_of_mass`. The pipeline holds one `Refiner` with
its scratch buffers and reuses it across seeds — no per-corner
allocation.

## 5.3 Center of mass (ChESS)

The ChESS localizer. Operates on the ChESS response map and computes
the response-weighted centroid of a `(2r + 1)²` window around the
integer peak:

\\[
x_r = \frac{\sum_{p \in W} x_p \cdot R_p}{\sum_p R_p}, \qquad
y_r = \frac{\sum_{p \in W} y_p \cdot R_p}{\sum_p R_p}
\\]

`R_p = max(R(x, y), 0)` clips negative responses so one strong
negative pixel can't push the centroid outside the window. A window with
no positive response has no centroid and returns `IllConditioned`; the
detector's seeds are positive response peaks, so it never hits this.

| Property         | Value                                           |
|------------------|-------------------------------------------------|
| Input            | ChESS response map                              |
| Config           | `ChessConfig::center_of_mass` (`radius`)        |
| `radius`         | 2 (5×5 window); changing it is deprecated       |
| Typical cost     | ~20 ns per corner                              |
| Strengths        | Cheapest option in the benchmark; closed-form   |
| Weaknesses       | Centroid bias when the response is asymmetric;  |
|                  | fails when `radius` crosses neighboring corners |

Keep it when throughput matters more than sub-0.1 px accuracy. When an
image refiner is set it does not run.

## 5.4 Peak fit (Radon)

The localizer of the deprecated Radon detector is part of peak detection itself: a closed-form
3-point fit through the response maximum and its neighbours along each
axis, on the supersampled response map (`RadonConfig::peak_fit`,
Gaussian by default, parabolic as the alternative).
[Part IV §4.4](part-04-radon-detector.md#44-peak-fit-pipeline)
describes it. Because Radon peaks arrive already subpixel, an image
refiner on Radon starts from the peak fit and keeps it as a fallback.

## 5.5 SaddlePoint (image refiner)

Fits a 2D quadratic `f(x, y) = a·x² + b·x·y + c·y² + d·x + e·y + g`
to a `(2r + 1)²` image patch and returns the saddle point (the
critical point where `∇f = 0`). The six coefficients come from a
linear least-squares fit. A quadratic fitted off-centre puts the
saddle partway back toward the window centre, so the refiner moves the
window — Newton steps, refitting on the patch resampled bilinearly at
each position — until the fitted saddle is within 0.001 px of the window
centre; re-centred, the window is point-symmetric about the corner and
that pull vanishes. Where this does not converge it returns the single
fit; on ChESS that single fit is the corner's
position, on Radon the corner keeps its peak-fit position instead.

The determinant of the Hessian is `4·a·c − b²`. A true X‑junction is a
saddle, so the Hessian should be indefinite (`det < 0`). The refiner
rejects:

- `|det| < min_abs_det` — flat patch.
- `det > -det_margin` — the quadratic is a bowl or ridge, not a saddle.
- `‖offset‖ > max_offset` — refined point outside the patch.

The limits are 0.0001, 0.001 and 1.5 px. The settings that change them are
deprecated: where another value finds more corners on real images, it adds false ones, or
another preset finds more.

| Property         | Value                                           |
|------------------|-------------------------------------------------|
| Input            | Image                                           |
| Config           | `ImageRefiner::SaddlePoint(SaddlePointConfig)`  |
| Default `radius` | 2 (5×5 patch); `fast()` and `balanced()` set 3  |
| Typical cost     | ~0.2 µs per corner                              |
| Strengths        | Lowest error of the geometric refiners, sharp or blurred, synthetic or real |
| Weaknesses       | Biased by illumination gradients and asymmetric lens blur (0.02–0.10 px); on ~5 px cells with strong shear and blur, the window holds neighbouring corners and the re-centred position can be worse than a single fit |

The default choice for calibration-grade work: in Part IX's synthetic
sweeps it has the lowest mean error of the built-in refiners on every
clean, blurred and noisy row up to `σ_noise = 8`, and is within 0.003 px
of (or below) `cv2.cornerSubPix` on the blurred rows.

## 5.6 Picking a localizer and refiner

The measurement-driven comparison lives in Part IX. In short:

- `SaddlePoint` has the lowest mean error of the built-in refiners on
  clean and blurred synthetic frames and on real calibration images, and
  is the default choice for calibration-grade work.
- With no image refiner, the center of mass costs almost nothing beyond
  detection.

Switching is a single-line change —
`cfg.with_refiner(ImageRefiner::saddle_point())` or
`cfg.without_refiner()` — and the comparison numbers in Part IX come
from running every localizer on the same fixture at a single build.

---

Next, [Part VI](part-06-orientation-methods.md) covers the orientation
methods that produce the `axes` descriptor field.
