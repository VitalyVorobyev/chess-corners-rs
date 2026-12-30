# Orientation σ: what `AxisEstimate::sigma` can be

Evidence study for `UQ-06`: one definition of the per-axis orientation σ for
RingFit and DiskFit, and whether it can be a calibrated 1σ in 2.0.

**Verdict.** No candidate is a calibrated 1σ on either generator, for either
method. The angle error is dominated by deterministic (noise-free) error of
the fits, up to 2° on clean, large cells and 4° on 6-px cells, which no
per-corner noise or residual term predicts. Under the pre-registered rule the
field is a **score**: rename it in 2.0. The definition to ship is the
**residual-scaled least-squares standard error**,
\\(\sqrt{[(J^\top J)^{-1}]_{\theta\theta}\,\mathrm{SSR}/(N-4)}\\), for both
methods. For RingFit that is today's value without the lookup table. For
DiskFit it replaces the heuristic and fixes its ranking: pooled Spearman
against |error| goes from 0.34 / 0.46 / −0.13 to 0.42 / 0.49 / 0.55
(optical / synth.py / real). It needs no noise estimate, so it stays
independent of `Uncertainty`.

## Pre-registered rule

Written before any result was computed (`z = wrap_π(θ̂ − θ) / σ̂` per axis;
constants fitted on `optical_chessboard` only and judged on `synth.py`):

- **R1, calibrated 1σ.** On both generators and for both methods: pooled
  P(|z|<1) in [0.55, 0.80], P(|z|<2) ≥ 0.88, robust std(z) (1.4826·median|z|)
  in [0.75, 1.33], and at least 75% of condition cells with P(|z|<1) in
  [0.45, 0.90].
- **R2, ranking.** Pooled Spearman(σ̂, |err|) at most 0.05 below the best
  candidate on either generator (in-cell mean likewise).
- **R3, cost.** At most +10% of the method's per-corner fit cost.
- **Decision.** If a candidate passes R1–R3, ship it as a calibrated `sigma`
  (prefer one without the noise estimate unless the noise-propagated one is
  ≥ 15 pp better in cells or ≥ 0.05 better in Spearman). If none passes R1,
  the field is a score: rename it, and ship the definition with the best
  minimum-over-generators pooled Spearman; ties (within 0.02) go to one
  formula for both methods, then to the cheaper, then to no noise estimate.

## Method

For each
true corner the default ChESS detector finds within 1 px (12 px from the
border), it runs `fit_axes_at_point` for both methods **at the detected
position** (no top-80 DiskFit cap) and records the undirected angle error
against the true axis pair, the shipped σ, and the ingredients of each
candidate at the reported axes: \\(J\\) over the 16 bilinear ring samples
(RingFit, \\(\beta = 4\\)) or the support-disk pixels (DiskFit, the edge width
whose heuristic reproduces the shipped σ), with parameters
\\((\mu, A, \theta_1, \theta_2)\\).

| Generator | Grid | Corners |
|---|---|---|
| `optical_chessboard` (affine, exact optics) | cell 6/10/20 px × Gaussian PSF σ 0.5/1/1.5/2.5 × rotation 0/15/30/45° × axis angle 90/60/40° × noise σₙ 0/1/2/4/8 (2 seeds) | 86 814 |
| `tools/refiner_robustness/synth.py` (12× supersampled) | same cells, blurs, rolls, noises × {fronto, perspective (tilt 40°/25°, f = 1.2·width)}; plus ramp / wave illumination and vignetting at cell 10, blur 1 and 2.5 | 78 046 |
| private stereo ChArUco set (54 images, cells 70–100 px) | truth: per corner, the Jacobian of a homography fitted to the ChArUco corners within two cells (fit residual median 0.15 px) | 13 084 |

Candidates (DiskFit's 10° minimum on its disagreement fallback is kept on
all of them):

| | Definition | Needs σₙ |
|---|---|---|
| `cur` | shipped: RingFit GN covariance × residual × lookup table (1.0–1.25); DiskFit `(1.5°|3° + min(8·rel_rms, 6°))·0.55` | no |
| `b` | \\(\sqrt{c_{\theta\theta}\,s^2}\\), \\(c = (J^\top J)^{-1}\\), \\(s^2 = \mathrm{SSR}/(N-4)\\) | no |
| `a` | \\(\sqrt{[(J^\top J)^{-1} J^\top D J (J^\top J)^{-1}]_{\theta\theta}}\,\sigma_{pix}\\), \\(D\\) = bilinear weight energy per ring sample (identity on the disk), \\(\sigma_{pix}^2 = \sigma_n^2 + 1/12\\) (oracle) | yes |
| `a_est` | `a` with the detector's noise estimate (declines on 15% of the synthetic images) | yes |
| `X+f` | \\(\sqrt{X^2 + f^2}\\), floor fitted on optical to pooled P(\|z\|<1) = 0.683: `b+f` ring 2.20°, disk 1.70°; `a+f` ring 2.77°, disk 2.27° | — |

Harness checks. The shipped σ is reproduced to 1% from the recomputed
ingredients for 94% of RingFit rows (the rest are mis-converged fits, median
axis separation 36°, where re-solving μ and A at the reported angles differs
from the Gauss–Newton state; dividing the shipped σ by the lookup factor
instead gives the same Spearman) and 99.98% of DiskFit rows. Where the error
is pure noise (cell 20, square, rotation 0°/45°, blur 1–1.5), `a` is exactly
calibrated: std(z) 0.98–0.99 and P(|z|<1) 0.67–0.69 at σₙ 2, 4, 8; `b`
reaches that at σₙ 8 (std 0.98), and `cur` stays conservative (0.54–0.78).

## Results

Pooled over all conditions (R1 fails for every row):

| Gen. | Method | σ̂ | robust std(z) | P(\|z\|<1) | P(\|z\|<2) | cells in band | Spearman pooled | Spearman in-cell | median σ̂ |
|---|---|---|---|---|---|---|---|---|---|
| optical | RingFit | cur | 1.31 | 0.53 | 0.76 | 21% | 0.367 | 0.082 | 1.66° |
| optical | RingFit | b | 1.65 | 0.47 | 0.68 | 24% | 0.372 | 0.092 | 1.34° |
| optical | RingFit | b+f | 0.83 | 0.68 | 0.86 | 22% | 0.372 | 0.092 | 2.57° |
| optical | RingFit | a | 4.83 | 0.25 | 0.40 | 27% | 0.333 | 0.129 | 0.37° |
| optical | RingFit | a+f | 0.81 | 0.68 | 0.84 | 20% | 0.333 | 0.129 | 2.79° |
| optical | DiskFit | cur | 0.92 | 0.62 | 0.82 | 19% | 0.344 | 0.093 | 1.74° |
| optical | DiskFit | b | 1.88 | 0.44 | 0.63 | 23% | 0.417 | 0.102 | 0.95° |
| optical | DiskFit | b+f | 0.70 | 0.68 | 0.87 | 17% | 0.417 | 0.102 | 1.95° |
| optical | DiskFit | a+f | 0.65 | 0.68 | 0.87 | 16% | 0.353 | 0.130 | 2.28° |
| synth.py | RingFit | cur | 0.90 | 0.67 | 0.86 | 49% | 0.427 | 0.181 | 1.90° |
| synth.py | RingFit | b | 1.10 | 0.60 | 0.81 | 46% | 0.427 | 0.183 | 1.54° |
| synth.py | RingFit | b+f | 0.55 | 0.79 | 0.93 | 31% | 0.427 | 0.183 | 2.68° |
| synth.py | RingFit | a+f | 0.55 | 0.76 | 0.91 | 34% | 0.302 | 0.210 | 2.79° |
| synth.py | DiskFit | cur | 0.76 | 0.70 | 0.85 | 50% | 0.458 | 0.193 | 1.59° |
| synth.py | DiskFit | b | 1.28 | 0.54 | 0.74 | 48% | 0.486 | 0.225 | 1.22° |
| synth.py | DiskFit | b+f | 0.52 | 0.77 | 0.91 | 37% | 0.486 | 0.225 | 2.10° |
| synth.py | DiskFit | a+f | 0.49 | 0.75 | 0.90 | 39% | 0.378 | 0.198 | 2.29° |
| real | RingFit | cur | 2.96 | 0.20 | 0.50 | — | 0.035 | 0.069 | 1.36° |
| real | RingFit | b | 3.67 | 0.15 | 0.39 | — | 0.035 | 0.068 | 1.09° |
| real | RingFit | a_est | 42.1 | 0.01 | 0.03 | — | −0.170 | 0.206 | 0.11° |
| real | DiskFit | cur | 1.96 | 0.43 | 0.61 | — | −0.130 | −0.091 | 1.25° |
| real | DiskFit | b | 4.16 | 0.17 | 0.35 | — | 0.549 | 0.529 | 0.64° |
| real | DiskFit | a_est | 38.1 | 0.02 | 0.03 | — | 0.490 | 0.581 | 0.08° |

`a_est` tracks `a` on the synthetic sets (Spearman 0.31–0.42) and a single
scale `cur·k` (ring k = 1.62, disk 1.22) calibrates the pool but not the
cells (23% / 22% in band), like the floors. On real data "in-cell" is per
image, the truth carries its own error (the homography fit), so z there is an
upper bound and only the ranking is meaningful.

### Why nothing calibrates

The error does not shrink with the noise. P(|z|<1) is flat across σₙ for
`cur`, `b` and the floored candidates (optical RingFit `cur`: 0.53, 0.53, 0.53, 0.53, 0.55 at σₙ
0–8). It moves with geometry instead: by rotation 0.58 / 0.59 / 0.34 / 0.62
(0/15/30/45°), by axis angle 0.30 / 0.37 / 0.77 (40/60/90°). Noise-free
RingFit on 20-px square cells, maximum |error|:

| blur | 0° | 15° | 30° | 45° |
|---|---|---|---|---|
| 0.5 | 0.00° | 1.99° | 2.14° | 0.00° |
| 1.0 | 0.01° | 0.27° | 1.13° | 0.02° |
| 1.5 | 0.03° | 0.77° | 0.67° | 0.07° |
| 2.5 | 0.04° | 1.27° | 0.94° | 0.13° |

The 16-sample ring and the fixed-sharpness model localise an edge between
samples only through the samples that straddle it, so the angle is biased
by an amount set by the board rotation, the blur and the cell size (with
6-px cells the ring also crosses the neighbouring cells: up to 4.5° median
error at 15–30° rotation).
Both generators show it. A noise-propagated σ (`a`) describes the noise part
exactly (above) but that part is small; a residual term (`b`) sees part of
the model mismatch, which is why it ranks better pooled; neither knows the
sign or size of the bias, so no per-corner value covers it cell by cell.
This is the same situation as the bias-dominated position refiners (`UQ-04`).

### Gating, as calib-targets-rs uses it

Gate `σ̂ ≤ 15°` (the chessboard admission rule), gross error = |err| > 5°:

| Gen. | Method | σ̂ | rejected | gross among kept | gross among rejected | AUC(σ̂ → gross) | gate rejecting as many as `cur` at 15° |
|---|---|---|---|---|---|---|---|
| optical | RingFit | cur | 1.97% | 18.2% | 92% | 0.706 | 15.0° |
| optical | RingFit | b | 1.07% | 18.8% | 100% | 0.709 | 8.2° |
| optical | RingFit | a+f | 0.58% | 19.2% | 100% | 0.687 | 4.8° |
| optical | DiskFit | cur | 0.90% | 13.9% | 85% | 0.640 | 15.0° |
| optical | DiskFit | b | 0.50% | 14.1% | 100% | 0.730 | 10.0° |
| synth.py | RingFit | cur | 0.17% | 11.0% | 96% | 0.782 | 14.9° |
| synth.py | RingFit | b | 0.14% | 11.0% | 98% | 0.782 | 12.2° |
| synth.py | DiskFit | cur | 0.17% | 11.0% | 95% | 0.781 | 14.9° |
| synth.py | DiskFit | b | 0.14% | 11.0% | 98% | 0.803 | 12.2° |
| real | RingFit | cur / b / a_est | 0% | 11.7% | — | 0.567 / 0.567 / 0.612 | — |
| real | DiskFit | cur / b / a_est | 0% | 8.9% | — | 0.540 / 0.739 / 0.780 | — |

`b` rejects only gross errors and detects them at least as well as `cur`
(AUC); at the same 15° it rejects about half as many corners, and a gate of
8–12° rejects the same share. No real corner reaches 15° under any
definition.

### Real data

DiskFit's own fit was accepted on 39% of the real corners, with 0.68° median
error where RingFit has 2.69° on the same corners; on the other 61% it
returns the RingFit result (3.16° median error). The shipped DiskFit σ puts
the two on different scales (median 1.30° on the accurate disk fits, 1.14°
on the ring fallbacks) and therefore anti-ranks (Spearman −0.13); `b` puts both on one scale (0.55). RingFit's
3° real-data error is not predicted by any candidate (Spearman ≈ 0.03).

### Cost

Per corner, release, one thread, noisy optical boards (the machine was loaded,
so ±30%): RingFit 1.2–2.0 µs; DiskFit 1.2 µs
when the lazy gate skips the disk, 135–215 µs when it runs. `b` adds nothing
to RingFit (the solver already holds \\((J^\top J)^{-1}\\) and the residual;
it drops the table lookup). For DiskFit it is one Jacobian pass over the
~200 disk pixels at the final angles and width, 2.7–3.8 µs in f64 in the
harness: under 2% of the disk fit, and only on accepted disk fits. `a` costs
the same plus the frame noise estimate (< 0.1 ms per frame).

## Decision

By the rule: R1 fails for every candidate on both generators, so the field
is a score. Minimum-over-generators pooled Spearman: RingFit `b` 0.372 vs
`cur` 0.367 (tie), `a` 0.302; DiskFit `b` 0.417 vs `cur` 0.344, `a` 0.353.
`b` is one formula for both methods, wins DiskFit by 0.07, costs < 2%, and
needs no noise estimate. **Ship `b`, as a score, named `fit_std_error`.** A floor
does not change the ranking and calibrates only the pool, so none is added.

2.0 API consequence (breaking; renamed directly in 2.0 with a migration
note, no deprecation in 1.x):

- Rename `AxisEstimate::sigma` to `fit_std_error` and document it as "the
  residual-based least-squares standard error of the fit for `angle`,
  radians; ranks and gates axes, not a calibrated error bound: the ring/disk
  discretisation bias (up to ~2° on clean corners) is not in it". Same rename
  for `AxisFitResult::sigma_theta{1,2}`, `AxisEstimate::new`, Python
  `Detections.sigmas`, WASM and the C ABI field.
- RingFit: drop the lookup table (`ring_fit/uncertainty.rs`). Values are divided by
  1.0–1.25.
- DiskFit: replace `sigma_for_fit` by the disk Jacobian standard error; keep
  the 10° minimum on the disagreement fallback; per-axis values now differ.
- Values stay radians, `π` stays the no-information value, and the field is
  still computed whenever orientation is on, independent of `Uncertainty`.

Shipped in 2.0 as above; the tables here were measured on the 1.x values. The ring fit used to keep each
standard error on its pre-canonicalisation axis, so on the 1–5% of
corners where canonicalisation swaps the axes the two values were
exchanged; 2.0 fixes that.

Rejected: `a` (noise-propagated) would tie the axes to the noise estimate
and the `Uncertainty` tier (calib-targets-rs switches the tier off when it
has no noise level, so its axes would lose σ), is 4–5× smaller than the
error, and ranks worse pooled. Keeping `cur` keeps DiskFit's anti-ranking on
real data.

## Downstream: calib-targets-rs

| Where | Value | Use | Under `b` |
|---|---|---|---|
| `calib-targets-chessboard` `pipeline/mod.rs` `axis_admission_sigma`, used in `pipeline/{mod,inputs,recover}.rs` | `max(σ₀, σ₁) ≤ axis_align_tol_rad` = 15° (0.262 rad) | corners above it keep their position but lose their axes | keep 15° (admits ~1% more on hard synthetic boards, all of them non-gross) or ~10° (×0.65) to keep today's rejection; decide on their regression set, where this gate is load-bearing |
| `projective-grid` `TopologicalParams::max_axis_sigma_rad` (`topological/axis.rs`) | 0.6 rad (34°) | backstop: axis uninformative at or above it | no change (only degenerate fits reach it) |
| `projective-grid` `cluster/mod.rs` `vote_weight` | `strength / (1 + σ)` | axis-histogram vote | no change: σ ≈ 0.01–0.05 rad moves weights < 5% |
| `projective-grid` `cluster/mod.rs` `effective_tol_rad` | `tol + min(k·min(σ, 10°), 3°)`, `cluster_sigma_k = 0` in the chessboard | sigma-widened cluster tolerance | disabled; if enabled, `k` scales with the same ×0.65 |
| `calib-targets-core` `corner.rs` | `σ = π` no information, `σ = 0` for a bare angle | sentinels | no change |

Under `a`: ×0.3 on the admission gate (4.8° to match), and no σ at all when
the tier is off. Under a rename only (`cur` kept): no threshold change. The
calib-targets adapter (`calib-targets-chessboard/src/corner.rs`
`adapt_chess_corner`) maps the field one-to-one, so the rename is one line
there.

## Axis accuracy (UQ-47)

The study above found RingFit 2.9° off on the real set. This section says why, and
what replaced the DiskFit measured above. The tables above describe the old one.

**Cause: overexposure.** On that set the bright squares are clipped at 255. The visible
edges lie 0.25–0.35 px inside the dark squares, all along the squares. On a ring of 5 px
this narrows the dark sector between the axes by 5–7°, half of it on each axis:

| Error of RingFit, real set | Camera 1 | Camera 2 |
|---|---|---|
| Median / p90 per axis | 3.4° / 5.8° | 2.5° / 4.5° |
| Width of the dark sector, median | −6.6° | −4.7° |
| Common rotation of both axes, median ± sd | 0.03° ± 0.59° | 0.16° ± 0.57° |

The reference is not the cause: edges measured at 10–30 px from the corner agree with
the homography directions to 0.06° (median). Position errors cancel, because they turn
the two ends of an axis in opposite directions. Excluding clipped pixels from a
disk fit of 5 px, with nothing else changed, lowers the error on camera 1 from 3.2° to
0.7°. An independent renderer (`synth.py`) gives RingFit 6.7° at twice the exposure and
2.8° behind a gamma curve, against 0.6° without either.

The fixed sharpness and the 16 samples are a second, smaller cause: up to 2° without
noise (table above) on perpendicular axes; the median is 4.5° with axes 45° apart and 9°
with axes 30° apart.

The edges are shifted on other real boards too, where few or no pixels are clipped. Against
the direction to the neighbouring corners, a fit without a free edge offset is 0.9–2.1° off
on five sets (two stereo rigs, one robot camera) and 3.0° on `small.png`; with one it is
0.6–1.5° and 1.2° off. The offset lowered the median by more than 0.1° on 44 of 52 images
of the five sets and raised it on 2.

**DiskFit now** models clipping, edge offset and blur
([book §6.4](../../book/src/part-06-orientation-methods.md#64-diskfit-step-by-step)) and runs
on every corner. Per-axis error, median / p90, and share of corners more than 20° off:

| Set | RingFit | DiskFit before | DiskFit now |
|---|---|---|---|
| Real, camera 1 (tuning) | 3.41° / 5.76° | 2.17° / 5.32° | 0.38° / 1.12° |
| Real, camera 2 (judging) | 2.53° / 4.54° | 1.36° / 4.34° | 0.35° / 1.08° |
| Synthetic, tuning, 65 339 corners | 2.00° / 12.7°, 2.5% | 1.00° / 8.3°, 1.7% | 0.19° / 2.5°, 0.1% |
| Synthetic, judging, 131 239 corners | 2.06° / 12.1°, 2.9% | 1.21° / 10.8°, 5.3% | 0.34° / 5.0°, 0.8% |
| Synthetic with ±0.35–0.6 px print gain | 4.24° / 7.7° | 3.74° / 7.7° | 0.54° / 1.6° |

"Before" is the fit called for each corner. The detector used it for 80 corners of a frame
only, so what it returned was 3.3° and 2.2° off on the two cameras.

The synthetic sets cover squares of 5–40 px, axes 90–30° apart, blur σ 0–2.5 and noise
σ 0–10. The judging set has other rotations, sizes and seeds, and perspective. No constant was fitted
to the judging sets, but variants were compared on them, so they are not strictly held out.
`synth.py` was run only on the finished fit: medians on 8–40 px squares are 0.1–0.7° for
Gaussian blur, defocus, coma, uneven light and JPEG (RingFit 0.5–3.6°), and 0.8–1.4° behind a
gamma curve (2.8–2.9°). It is worse than RingFit there on 8 px squares with coma (0.66° against
0.54°) and in the p90 of 8–12 px squares with a defocus radius of 3.5 px (10° against 8°).

**Why RingFit stays the default.** The rule, fixed before the first run: on the real set a
median of at most 1° and a p90 of at most 2.5°; on synthetic boards no condition (square,
skew, blur, noise, rotation) with a median more than 10% or 0.1° worse; no more wrong axes;
a `balanced` frame of `large.png` at most 5% slower.

| Part of the rule | Result |
|---|---|
| Real set | met |
| Wrong axes | fewer overall (table above), but more in one of the 23 and one of the 28 combinations of square and skew: 14 instead of 6 of 2 901 (8 px, 30°) and 20 instead of 7 of 6 000 (9 px, 20°) |
| No condition worse | **not met**: 34 of 1 106 on the tuning set, 196 of 2 232 on the judging set |
| Frame time | **not met**: 8.0 ms instead of 3.8 ms (584 corners) |

On the judging set 163 of the 196 worse conditions are squares below 10 px with a blur of
σ ≥ 1.2, where the disk reaches the next corners. Most others are axes 30° apart, or rotations
of 0° and 45°, where the errors of the ring cancel by symmetry. No disk radius avoids them:
with the best of five radii for each condition, 39 remain on the judging set, with or without
the offset parameter.

Two cheaper variants fail as well. The 5.5 px disk alone makes a frame 26% slower and just
misses the real-set limit on camera 2 (0.61° / 2.57°). The same disk without the offset parameter is worse in 0 of
379 and 1 of 460 conditions once rotations are pooled, but it is the fit that is up to 3° off
on real boards that are not clipped.

**Scale of `fit_std_error`.** The definition is the same with 6 parameters. RingFit's values
are unchanged bit for bit. DiskFit's median is 0.24–0.25° on the real set (before: 0.49° and 0.61°;
RingFit: 0.81° and 1.06°) and 0.33–0.43° on synthetic boards (before: 0.7–0.9°; RingFit: 1.6°). Its rank correlation
with the error is 0.44–0.51 on the real set (before: 0.53–0.59) and 0.69–0.74 on synthetic boards
(before: 0.65). A gate at 15°, as calib-targets-rs uses, rejects almost nothing with DiskFit (at most 0.02%; before: about 2%);
the share of accepted corners more than 5° off falls from 18–22% to 5–11% on synthetic boards.

A gate has to follow the method. DS8, kuka_1 and stereo, `balanced`, 30 658 correct corners and
64 junctions of a square with the outer edge of the board:

| Gate | RingFit: correct rejected / junctions passed | DiskFit: correct rejected / junctions passed |
|---|---|---|
| 3° | 1.80% / 0% | 0.00% / 0% |
| 5° | 0.07% / 0% | 0.00% / 23% |
| 8° | 0.00% / 0% | 0.00% / 89% |
| 15° | 0.00% / 81% | 0.00% / 100% |

On a hard synthetic set (182 965 corners; squares 6–60 px, tilt to 65°, blur σ to 5, noise σ to 10)
DiskFit at 3° rejects 4.8% of the correct corners. In the same set its weak spot is strong blur on
squares below about 15 px: at 13 px and blur σ 3, 8.8% are more than 20° off (RingFit 4.9%), at
18 px 6.0% (5.8%). Its median is still the lower one there (3.6° against 6.0°).

**Black-and-white images.** Without gray pixels every pixel would leave the fit as clipped. With
fewer than 12 gray pixels in the disk, clipped pixels therefore count as gray. On 34 930 corners of
seven kinds of clipped or 0/255 board with squares of 10 px and more, and on 28 237 that
the three presets find on 0/255 boards, none is left
without axes.
