# The position covariance: held-out test on five real sets

Releases 2.x could report a covariance with each corner: the image noise propagated through the
localizer, plus a constant floor. This test is why 3.0 has none
([decision](../DECISIONS.md#the-position-covariance-goes-in-30)).

Does the reported σ say anything true about real corners? The scripts of
this test are not in the repository; the setup below and release 2.4 are
what is needed to repeat it.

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
- *σ̂₀*: the root of the mean of `e²/σ²`. 1 is calibrated, above 1 is
  overconfident.
- *Constant*: the floor of 0.053 px for every corner, nothing else. It is the
  value that makes σ̂₀ 1 for the [error of the corner alone](real-benchmark.md#what-a-calibration-residual-can-tell)
  on the ChArUco set, blurred corners included; without them it is 0.038 px.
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
