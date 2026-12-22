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
| `RingFit`    | `"ring_fit"` | **Default.** 16-sample ring Gauss-Newton fit.                                |
| `DiskFit`    | `"disk_fit"` | Full-disk crossing-line estimator. Falls back to `RingFit` on weak evidence. |
| *(disabled)* | `null`       | Skip the fit entirely. `without_orientation()` (Rust/Python), `withoutOrientation()` (JS), `CC_ORIENTATION_NONE` (C). Each descriptor's `axes` is then `None`. |

`RingFit` and `DiskFit` produce the same `AxisFitResult` shape:
`(theta1, theta2, fit_std_error_theta1, fit_std_error_theta2, amp, rms)`.
They differ in the image evidence they use and in the failure modes they
handle.

Both report, per axis, the residual-based least-squares standard error
of their own fit (`AxisEstimate::fit_std_error`, radians):

\\[
\mathrm{SE}(\theta_k) = \sqrt{\left[(J^\top J)^{-1}\right]_{\theta_k\theta_k}
\cdot \frac{\mathrm{SSR}}{N - 4}}
\\]

over the \\(N\\) observations of that fit (16 ring samples for
`RingFit`, the support-disk pixels for `DiskFit`), with parameters
\\(\mu, A, \theta_1, \theta_2\\). It is a fit-quality score for
ranking and gating axes, not a calibrated error bound: the angle error of
both methods is dominated by a deterministic bias of the fit (set by the
board rotation, the blur and the cell size; up to about 2° on clean
corners) that the residual does not see. It is the same quantity for
both methods, so one gate applies to both. `π` means no information.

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

`RingFit` is suitable for the full range of standard chessboard images.
It is the default and should be left in place unless you have a
specific reason to switch.

## 6.3 When the ring fit isn't enough

Three synthetic-patch cases motivate `DiskFit` and explain the
lazy-gate logic. In each figure, ground truth is dashed white, the
ring fit is red, and the disk fit is green.

### Clean orthogonal corner

![Clean orthogonal corner](img/orientation_clean.png)

The 16-sample ring sits squarely on the four sectors of a canonical
chessboard crossing. Both methods recover the axes within ~0.1°. The
disk fit's **lazy gate** detects this case from the ring's
contrast-relative residual (\\(\text{rel\_rms} < 0.04\\)) and short-circuits
to the ring fit, so you pay no extra cost on the easy corners.

### Narrow projective skew

![Narrow projective skew](img/orientation_skew.png)

When projective warp pulls the two axes close together (here only 30°
between them), the ring loses discriminative power: most ring samples
sit in the two wide sectors and only a few sit in the narrow band
between the lines. The 2nd-harmonic seed pulls the ring fit toward
near-orthogonal axes, so it spreads the recovered angles outward
(8.8° error). The disk fit looks at every pixel in the support disk —
including the narrow-sector evidence the ring barely touches — and
recovers both axes within 1°.

### Sharp transition

![Sharp transition with low blur](img/orientation_sharp.png)

The ring fit's parametric model fixes the tanh slope \\(\beta = 4\\),
which matches a moderate edge width. On a sharp transition
(\\(w = 0.35\\) px) the model cannot make its predicted intensity drop
fast enough at the edge: the residual inflates and the angle estimate
biases (5.2° error). The disk fit sweeps four widths
\\(\{0.35, 0.70, 1.40, 2.80\}\\) px and picks the one that minimises
the relative residual, recovering both axes within 1.6°.

## 6.4 DiskFit, step by step

`DiskFit` models a corner as two crossing transition lines through the
detected center. The intensity at every pixel \\(p\\) in a support disk
around the center is fitted to

\\[
I(p) = \mu + A \cdot \tanh\!\Bigl(\frac{d_0(p)}{w}\Bigr) \cdot \tanh\!\Bigl(\frac{d_1(p)}{w}\Bigr)
\\]

where \\(d_0(p), d_1(p)\\) are the signed perpendicular distances from
\\(p\\) to the two lines and \\(w\\) is a discrete edge width drawn from
\\(\{0.35, 0.70, 1.40, 2.80\}\\) px. Recovering the corner means picking
the line pair \\((\theta_0, \theta_1)\\) and width \\(w\\) that best
reconstruct the disk's pixel intensities.

The disk fit runs on at most 80 corners per image. When a frame has more, the
80 with the highest detector response get it and every other corner gets
`RingFit`. This keeps the cost bounded on frames full of weak candidates.

For each of those corners the pipeline runs in seven steps:

1. **Lazy-disk gate.** If the ring fit's relative residual
   `rms / max(amp, 1)` is below `0.04` and its axes are near-orthogonal
   (separation in `[70°, 110°]`), return the ring fit unchanged. Most
   chessboard corners pass this gate. The expensive disk pipeline only
   runs on suspect corners — extreme skew, blur, or low contrast — that
   fail one of these conditions.

2. **Disk extraction.** Sample a support disk of radius `1.6·r`
   (capped at 8 px) around `(cx, cy)`. Exclude the inner 1 px and any
   pixels outside the image. Require ≥ 64 valid pixels. For each pixel
   store its signed offset from the center, intensity, and 3×3 Sobel
   gradient (magnitude and direction).

3. **Candidate generation.** Build up to 64 candidate line directions
   from three sources, dropping any new candidate within 1°–4° of an
   existing one:

   - up to 8 peaks of a 72-bin gradient-direction histogram (smoothed
     with `[0.25, 0.5, 0.25]`, pruned at 12% of the dominant peak);
   - both ring-fit seed angles ± `{0°, 4°, 8°}`;
   - a coarse 30°-spaced global grid as a deterministic safety net.

   Histogram peaks find the truly observable lines; seed offsets cover
   the easy case; the global grid catches degenerate gradient
   distributions.

4. **Pair pruning.** Form all candidate pairs whose angular separation
   lies in `[12°, 89.5°]`. Score each pair by Gaussian-weighted
   per-pixel gradient alignment (`σ = 4°` around each candidate angle).
   Keep the top 24 by score; force-include the pair closest to the
   ring-fit seed and the pair of the two strongest single-candidate
   alignments so high-evidence seeds are never dropped.

5. **Closed-form fit per pair × width.** For each surviving pair and
   each width, compute `q_p = tanh(d₀_p/w) · tanh(d₁_p/w)` for every
   disk pixel and solve the OLS regression `I_p − μ̂ ≈ A · q_p` for
   amplitude `A` directly from sufficient statistics. The residual
   `SSR` falls out of the same statistics — no second pass over the
   disk. The objective is `rel_rms − 1.25·edge_score`, with
   \\( \text{rel\_rms} = \mathrm{rms} / \max(|A|, 1) \\). Keep the top 2 fits by deterministic
   comparator (objective, then `rel_rms`, then `edge_score`, then
   narrower `w`, then smaller angles).

6. **Local refinement.** Around each top-2 seed, grid-search angle
   perturbations at step sizes `{1°, 0.5°, 0.25°}` (3×3 grid per step,
   24 trials per seed). Width is held fixed.

7. **Acceptance.** Replace the ring fit only when the disk fit clears
   minimum amplitude (`A ≥ 10`), correlation (`≥ 0.74`), and edge
   support (`≥ 0.035`), AND one of:

   - `rel_rms` beats the ring fit by absolute margin (`≥ 0.03`) or
     ratio (`≤ 92%`);
   - axis separation is strongly non-orthogonal (`< 55°`);
   - axis separation is `≥ 75°` AND `w ≤ 0.7` px (sharp orthogonal);
   - the disk axes disagree with the ring axes by `> 12°` and edge
     support is `≥ 0.18`.

   When accepted, each axis reports the standard error of §6.1 over
   the disk pixels, from one Jacobian pass at the accepted angles and
   width (the width is a discrete choice, not a fit parameter). When
   rejected but the disk and ring axes disagreed by more than 12°, the
   ring fit's standard error is raised to at least 10° to flag the
   ambiguity.

## 6.5 Choosing a method

`RingFit` costs 1 to 3 µs per corner. `DiskFit` costs the same where its lazy
gate passes, and 100 to 200 µs where the full disk fit runs, so up to about
15 ms per frame. Switch to `DiskFit` for boards seen under strong perspective;
otherwise leave the default in place. On frames with more than 80 corners,
false ones included, raise `threshold` so that the board's corners are among
the 80 strongest (§6.4).

A third option is to compute no orientation at all. The fit — `RingFit`
or `DiskFit` — is the dominant per-corner cost, so if your pipeline
recovers board geometry from corner *positions* alone (grid topology,
then a global homography) and never reads the per-corner axes, call
`without_orientation()` (Rust/Python), `withoutOrientation()` (JS), or
set `CC_ORIENTATION_NONE` (C). Detection and subpixel refinement still
run unchanged; each descriptor's `axes` comes back `None`, and the fit's
cost disappears.

For the per-method precision/cost trade-off on the synthetic bench,
see the orientation bench `REPORT.md` in `tools/orientation_bench/`.
The patch overlays in §6.3 are reproducible via
`tools/render_orientation_overlays.py`.

---

Next: [Part VII](part-07-multiscale-and-pyramids.md) covers the
multiscale pipeline that drives the detector across a 2× box-filter
image pyramid.
