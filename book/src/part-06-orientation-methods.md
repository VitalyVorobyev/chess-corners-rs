# Part VI: Orientation methods

Both the [ChESS detector](part-03-chess-detector.md) and the
[Radon detector](part-04-radon-detector.md) produce a list of corner
candidates with subpixel positions. The descriptor pipeline lifts each
position to a richer record that includes two grid-axis directions and
the standard error of each axis fit. The "orientation method" is the
algorithm that fits those axes from local image evidence — and because
both detectors feed the same descriptor pipeline, the orientation
method is detector-agnostic.

This chapter covers the two methods exposed by the public API, when to
use each, and how each one works step by step.

## 6.1 API surface

The `orientation_method` field on `DetectorConfig` (and the
`OrientationMethod` enum) selects which algorithm runs:

| Method       | JSON key     | Notes                                                                        |
|--------------|--------------|------------------------------------------------------------------------------|
| `RingFit`    | `"ring_fit"` | **Default.** Fits 16 samples on a ring. Fast.                                |
| `DiskFit`    | `"disk_fit"` | Fits every pixel within 5.5 or 8 px. More accurate, several times the cost.  |
| *(disabled)* | `null`       | Skip the fit entirely. `without_orientation()` (Rust/Python), `withoutOrientation()` (JS), `CC_ORIENTATION_NONE` (C). Each descriptor's `axes` is then `None`. |

`RingFit` and `DiskFit` produce the same `AxisFitResult` shape:
`(theta1, theta2, fit_std_error_theta1, fit_std_error_theta2, amp, rms)`.
They differ in the image evidence they use and in the failure modes they
handle.

Both report, per axis, the residual-based least-squares standard error
of their own fit (`AxisEstimate::fit_std_error`, radians):

\\[
\mathrm{SE}(\theta_k) = \sqrt{\left[(J^\top J)^{-1}\right]_{\theta_k\theta_k}
\cdot \frac{\mathrm{SSR}}{N - P}}
\\]

for a fit of \\(P\\) parameters to \\(N\\) values: 4 to 16 for
`RingFit`, 6 to about 95 or 220 for `DiskFit`. It is a fit-quality score for
ranking and gating axes, not a calibrated error bound and not a weight for a
least-squares fit, because it does not see the bias of the fit. That bias is most of
the error of `RingFit`: 16 samples locate an edge only through the few that straddle
it, which puts the angle off by up to 2° on clean 20 px cells. `DiskFit` removes most
of it, but its error is still about twice its standard error on real images. `π` means
no information.

The scale depends on the method: `DiskFit` reports values 3 to 5 times smaller
than `RingFit` on the same image. Gate at about 3° with `DiskFit` and 15° with
`RingFit` to begin with. On three real image sets with 30,658 correct corners
and 64 false ones, where a square meets the outer edge of the board:

| Gate | Correct corners rejected | False ones passed |
|---|---|---|
| `RingFit`, 15° | 0% | 81% |
| `DiskFit`, 15° | 0% | 100% |
| `DiskFit`, 3° | 0% | 0% |

On a hard synthetic set (small, blurred, noisy squares) 3° rejects 4.8% of the
correct corners.

Disabling skips the stage altogether — see [§6.5](#65-choosing-a-method).

## 6.2 RingFit

`RingFit` samples 16 pixel values on a ring of radius \\(r\\) around the
corner center and fits the parametric two-axis chessboard intensity
model

\\[
I(\varphi) = \mu + A \cdot \tanh\bigl(\beta \sin(\varphi - \theta_1)\bigr) \cdot \tanh\bigl(\beta \sin(\varphi - \theta_2)\bigr)
\\]

via Gauss-Newton, seeded from the 2nd-harmonic orientation of the ring
samples. The slope \\(\beta\\) is fixed; the four free parameters are
\\(\mu, A, \theta_1, \theta_2\\). Each axis reports the standard error
of §6.1 from the final Gauss-Newton normal matrix.

`RingFit` is enough to tell the two board directions apart, which is what
grid building needs. It is the default because it is fast.

## 6.3 Where the ring fit is wrong

In each figure the true axes are dashed blue, the ring fit is red and the disk
fit is green.

### Overexposure and print gain

![Overexposed corner](img/orientation_overexposed.png)

Bright squares above the sensor's range are cut off at 255. The visible edge,
halfway between black and 255, then lies inside the dark squares: every dark
square looks smaller than it is. At 5 px from the corner a shift of 0.25 px is
an angle of 3°, and it has opposite signs for the two axes, so the dark sector
between them comes out too narrow. More samples on the same ring would not
help, because at one radius a shifted edge and a turned edge look the same.

Ink that spreads on paper, and the tone curve of a camera, shift the edges in
the same way without clipping.

### Narrow projective skew

![Narrow projective skew](img/orientation_skew.png)

With 30° between the axes, few of the 16 samples, 22.5° apart, fall into the
narrow sectors. The error depends on where they fall: 1.5° to 10° over all
rotations of this corner.

### Sharp edges

![Sharp corner](img/orientation_sharp.png)

An edge narrower than the distance between two samples can move without
changing any of them much. In addition the slope \\(\beta\\) of the model is
fixed for a moderate blur.

## 6.4 DiskFit, step by step

`DiskFit` uses all pixels in a disk, so it sees each edge at several distances
from the corner. That separates a shifted edge from a turned one.

**Model.** Let \\(a, b\\) be the signed distances of a pixel to the two axes,
divided by the blur \\(\sigma\\), let \\(\varphi\\) be the normal density,
\\(h(x) = \operatorname{erf}(x/\sqrt 2)\\) the profile of a blurred edge, and
\\(\rho = \cos(\theta_1 - \theta_2)\\). Then

\\[
I = \mu + A\,q(a, b) - 2D\,\bigl(\varphi(a) + \varphi(b)\bigr)
\\]

\\[
q(a,b) = h(a)\,h(b) + 4\,\varphi(a)\,\varphi(b)
\left(\rho + \tfrac{\rho^2}{2}\,ab + \tfrac{\rho^3}{6}\,(a^2-1)(b^2-1)\right)
\\]

The product \\(h(a)h(b)\\) is the blurred corner when the axes are
perpendicular. The second term is the start of the series for skewed axes, where
the blur mixes the two edges. \\(D\\) moves all edges toward the bright or the
dark squares by \\(\sigma D/A\\) px, to first order.

**Clipping.** A pixel at 255 says only that the scene is at least that bright.
It is left out of the sum while the model predicts more than 255, and counts as
an ordinary pixel otherwise. Pixels at 0 are treated alike. In an image of pure
black and white, with fewer than 12 gray pixels in the disk, all pixels count.

**Start.** Over the angle around the corner, the second harmonic of the image
gives the middle of the dark sector and the fourth its width. Both are sums over
the disk, so there is no search.

**Solve.** At most eight damped Gauss-Newton steps find
\\(\mu, A, \theta_1, \theta_2, \sigma, D\\). Weak priors
(\\(\sigma \approx 0.8 \pm 0.4\\) px, \\(D/A \approx 0 \pm 0.5\\)) matter
only where the pixels say little.

**Disk size.** The first disk has a radius of 5.5 px, which suits squares down to
about 5 px. The solve is then repeated with 8 px, because a longer edge fixes its
direction better. The larger disk is used if its residual is no more than 15%
(plus 0.5 gray levels) above the first one, and discarded if it reaches the next
corners. At the image border the pixels inside the image are used.

## 6.5 Choosing a method

Axis error in degrees, median / 90th percentile, at the positions found by
`balanced()`:

| Images | `RingFit` | `DiskFit` |
|---|---|---|
| Overexposed ChArUco board, 70–100 px squares, two cameras | 3.4 / 5.8 and 2.5 / 4.5 | 0.4 / 1.1 and 0.4 / 1.1 |
| Synthetic, 5–40 px, axes 30–90° apart, blur σ 0–2.5 px, noise σ 0–10 | 2.1 / 12.1 | 0.3 / 5.0 |
| … of these, blur σ ≤ 0.7 px | 1.5 / 10.8 | 0.2 / 0.7 |

Use `RingFit` to find a board, and `DiskFit` when you use the angles themselves.
Overexposed squares are the cause of the 3° of `RingFit` in the first row.

`RingFit` is also the safer choice for squares below about 15 px with strong blur,
where the disk reaches the neighbouring corners. On 13 px squares with a blur of
σ = 3 px, 8.8% of the corners of `DiskFit` are more than 20° off, against 4.9% of
`RingFit`; at 18 px both have about 6%.

`DiskFit` costs 9–15 µs per corner and `RingFit` 1.5–3.5 µs, the upper ends on
small, skewed or noisy corners (Apple M4 Pro, one thread). A `balanced()` frame of
`large.png` with 584 corners takes 8.0 ms instead of 3.8 ms.

A third option is to compute no orientation at all. The fit — `RingFit`
or `DiskFit` — is the dominant per-corner cost, so if your pipeline
recovers board geometry from corner *positions* alone (grid topology,
then a global homography) and never reads the per-corner axes, call
`without_orientation()` (Rust/Python), `withoutOrientation()` (JS), or
set `CC_ORIENTATION_NONE` (C). Detection and subpixel refinement still
run unchanged; each descriptor's `axes` comes back `None`, and the fit's
cost disappears.

The figures in §6.3 come from `tools/render_orientation_overlays.py`.

---

Next: [Part VII](part-07-multiscale-and-pyramids.md) covers the
multiscale pipeline that drives the detector across a 2× box-filter
image pyramid.
