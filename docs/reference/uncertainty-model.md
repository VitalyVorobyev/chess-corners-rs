# Position covariance and noise estimate

Both are deprecated and go in 3.0 ([decision](../DECISIONS.md#the-position-covariance-goes-in-30)).
The [held-out test](#held-out-test-on-five-real-sets) is the reason. The other sections say how far
the feature can be trusted until then; what it computes is in
[book Part VIII](../../book/src/part-08-uncertainty.md). σ̂₀² is the mean squared error divided by the
predicted variance: 1 is calibrated, above 1 is overconfident.

## Held-out test on five real sets

Does the reported σ say anything true about real corners? The scripts of
this test are not in the repository; the setup below is what is needed to
repeat it.

**Setup.** The shipped default config (saddle point, radius 3), with the
noise estimated per image. Four public sets: kuka_1, DS8 (3 cameras),
opencv_stereo (2) and stereo (2). The fifth is the private stereo ChArUco
set (2 cameras); the floor was fitted on it, so it is not independent. Per
camera, 5 folds over the views (view `i` in fold `i mod 5`): OpenCV
calibrates k1 k2 p1 p2 k3 on four folds, PnP places each held-out view, and
its residual `e` is the test error. Both localizers are scored on the same
corners.

- *Rank*: Spearman(σ, |e|) over the corners of a camera, averaged over the
  cameras of a set. The 95% interval comes from 2000 resamples of the views.
- *Proxy*: edge width / contrast, which needs no covariance.
- *σ̂₀*: the root of the variance factor, against the full `e`.
- *Constant*: the floor of 0.053 px for every corner, nothing else.
- *Repaired*: the noise term plus a floor that grows with the edge width,
  fitted once on the ChArUco set.

**Rule, fixed beforehand.** The covariance stays if, shipped or repaired,
(A) the rank interval is above 0 on at least 4 of 5 sets and the mean rank
is at least .05 above the proxy's, or (B) σ̂₀ is within a factor of 1.5 of 1
on at least 4 of 5 sets.

| Set | rank, shipped [95%] | rank, repaired [95%] | rank, proxy | σ̂₀ shipped / repaired / constant |
|---|---|---|---|---|
| kuka_1 | −.005 [−.109, .093] | +.013 [−.159, .178] | +.052 | 2.05 / 1.75 / 2.06 |
| DS8 | +.043 [.001, .084] | +.042 [.000, .085] | +.054 | 1.81 / 1.52 / 1.82 |
| opencv_stereo | +.024 [−.037, .100] | −.026 [−.100, .048] | +.002 | 2.39 / 1.97 / 2.40 |
| stereo | +.036 [−.007, .075] | −.025 [−.065, .017] | +.009 | 2.20 / 2.12 / 2.22 |
| private ChArUco | +.154 [.127, .190] | +.286 [.266, .309] | +.273 | 5.36 / 4.07 / 5.49 |

**Verdict: both conditions fail**, shipped and repaired.

- *σ does not rank corners.* The center of mass does worse: −.164, −.153,
  +.148, −.144 and −.216, in the order of the table.
- *The test can see a signal of useful size.* With noise of 0.1 px added to
  a random 25% of the corners and to their σ, the rank interval is above 0
  on all five sets; with 0.05 px, on four.
- *The per-corner part adds nothing to the scale.* The constant alone gives
  the same σ̂₀. All are above 1 because `e` also holds target, lens and
  per-view error, which no corner covariance describes. The scale of
  reprojection residuals has to come from the residuals of the fit.
- *The constant is about right for the corner alone.* After removing a
  per-view cubic field and each corner's target error, estimated from the
  other views, σ̂₀ over the five sets is .68–1.35 for the shipped σ and
  .69–1.40 for the constant. This residual was added after the rule was
  fixed: it is exploratory and did not decide.

Weighting did not help downstream either: not in calibration-rs, and in calib-targets-rs switching the
covariance on changes no detection on 517 images.

## Where the constants come from

- **Gain and spread by edge width**: `fit_systematic.py` on noise-free corners of
  `optical_chessboard` and `synth.py` (squares 6–12 px, rotations 0–45°, 60° shear, blur σ 0.3–3,
  ~70 k corners per localizer).
- **Floor**: `real_validation/fit_floor.py` on the [private stereo ChArUco set](real-benchmark.md#what-a-calibration-residual-can-tell).
  It makes σ̂₀² of the local remainder 1 on the harder of two corner sets:

| localizer | floor px, all / with blurred corners | shipped |
|---|---|---|
| CenterOfMass | 0.074 / 0.074 | 0.074 |
| SaddlePoint (both seeds) | 0.038 / 0.053 | 0.053 |
| Radon peak fit | 0.045 / — | 0.045 |

The floors do not transfer. With the target error taken from the other camera of the same rig,
σ̂₀² of SaddlePoint is 1.85 on one camera and 5.51 on the other. Models without the edge width (one constant
gain, or noise plus a floor) rank corners worse for most localizers.

## Where σ is wrong on synthetic boards

σ̂₀² with the noise level supplied, 189 conditions of both generators:

| localizer | median / 90th pct / max | worst conditions |
|---|---|---|
| SaddlePoint, radius 2 | 0.30 / 0.94 / 2.2 | ±15% shading |
| SaddlePoint, radius 3 | 0.225 / 0.80 / 6.6 | ±15% shading (2.2–6.6) |
| CenterOfMass | 0.41 / 0.93 / 1.7 | 8° rotation, blur σ 0.5 |
| Radon peak fit | 0.80 / 2.09 / 9.3 | 45° at blur σ 1.5–2.5, coma, decentred defocus |

The harness is `sigma0_sweep` in `uncertainty_eval.rs`. The book quotes other medians (0.14, 0.37 and
0.64) from `render_uncertainty_overlays.py`, which has fewer conditions with unusual optics; both are
right for their mix.

**Asymmetry term, not shipped.** Fitting a brightness ramp to a 9×9 patch and adding the implied bias
to Σ fixes strong shading on synthetic boards (σ̂₀² 1.7–2.6 → 0.4–0.5). On the real stereo ChArUco
set it lowered Spearman(σ, |error|) by 0.05–0.06, and by 0.08–0.15 cross-fold, and weighting by it raised
the cross-fold error by 0.7% / 2.0% (all corners / blurred included). As a position correction it was
worse on 3 of 4 real sets, and a spread over several radii cannot see shading.

## Noise estimate

White noise on synthetic boards (256², squares 5–12 px, blur σ 0–2.5): the worst relative error is
at most +12% at σₙ 1, 4.0% at σₙ 2 and 4, and 2.2% at σₙ 8 up to a rotation of 22.5°. On sharp boards
at σₙ 8 it reads +24% at 30° and +106% at 45°, because every window holds an edge. It declines on
some boards with small sharp squares, mostly at σₙ ≤ 2.

**Correlated noise (UQ-25).** What matters to the saddle-point fit is the noise in the band of its
5×5 slope kernel, σ_J. With σ_J supplied, σ̂₀² is 0.85–1.15 on white, Bayer and JPEG boards; with the
per-pixel σ it is 1.6–3.1 on Bayer. Estimate / σ_J at corners, then σ̂₀² with the estimate (squares 8–12 px,
blur σ 1):

| noise | σ 1 | σ 2 | σ 4 | σ 8 |
|---|---|---|---|---|
| white | 0.96–0.98 (declines on 8 px), 0.77–0.91 | 0.96–1.0, 0.88–1.03 | 1.0, 0.97–1.01 | 1.0, 1.0 |
| Bayer | 3.0–3.6, 0.10–0.22 | 1.85–1.95, 0.31–0.34 | 0.92–1.02, 1.1–1.3 | 0.49–0.53, 3.9–4.8 |
| JPEG q90 | declines | declines | declines | 1.10, 0.80–0.83 |
| JPEG q75 | declines | declines | declines | declines |

On Bayer images it reads the demosaicing pattern along edges, 4.15–4.20 gray levels whatever the true σ.
4×4 windows do not contain σ_J: 98% of it lies outside what they can see. A coarser estimator (3×3
binning) is within ±4% on flat noise but reads board structure as noise, 5–100× σ_J. On such images the
caller supplies σ.
