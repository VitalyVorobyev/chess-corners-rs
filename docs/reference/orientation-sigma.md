# Orientation: the fit score and the accuracy of the axes

Evidence for two [decisions](../DECISIONS.md): `fit_std_error` is a score and not a 1σ, and
RingFit is the default although DiskFit is more accurate. The harnesses are not in the tree.

## Why `fit_std_error` is a score

`fit_std_error` is the residual-based standard error of the fit,
\\(\sqrt{[(J^\top J)^{-1}]_{\theta\theta}\,\mathrm{SSR}/(N-p)}\\), with \\(p = 4\\) parameters for
RingFit and 6 for DiskFit. The question was whether this, or something else computed from one
corner, can be a calibrated 1σ.

Setup: corners that the default ChESS detector finds within 1 px. Synthetic: `optical_chessboard`
(squares of 6, 10 and 20 px, blur σ 0.5–2.5, rotation 0–45°, axes 90–40° apart, σₙ 0–8; 86 814
corners) and `tools/refiner_robustness/synth.py` (perspective and uneven light; 78 046). Real:
the private stereo ChArUco set (54 images, squares of 70–100 px; 13 084), with the axes of a
homography fitted to the corners within two squares as reference. A 1σ would need robust std(z) near 1
and P(|z|<1) near 0.68, in the pool and in the single conditions ("in band" is
0.45 to 0.90 for P). RingFit:

| Data | Candidate | robust std(z) | P(\|z\|<1) | conditions in band | Spearman with the error | median |
|---|---|---|---|---|---|---|
| optical | `fit_std_error` | 1.65 | 0.47 | 24% | 0.372 | 1.34° |
| optical | the same, plus a fitted floor of 2.20° | 0.83 | 0.68 | 22% | 0.372 | 2.57° |
| optical | noise propagation | 4.83 | 0.25 | 27% | 0.333 | 0.37° |
| `synth.py` | `fit_std_error` | 1.10 | 0.60 | 46% | 0.427 | 1.54° |
| `synth.py` | the same, plus a fitted floor of 2.20° | 0.55 | 0.79 | 31% | 0.427 | 2.68° |
| real | `fit_std_error` | 3.67 | 0.15 | — | 0.035 | 1.09° |
| real | noise propagation, estimated noise | 42.1 | 0.01 | — | −0.170 | 0.11° |

A floor calibrates the pool but not the conditions, because the error does not come from noise.
RingFit without noise on 20 px squares, maximum |error| by rotation:

| blur σ | 0° | 15° | 30° | 45° |
|---|---|---|---|---|
| 0.5 | 0.00° | 1.99° | 2.14° | 0.00° |
| 1.0 | 0.01° | 0.27° | 1.13° | 0.02° |
| 1.5 | 0.03° | 0.77° | 0.67° | 0.07° |
| 2.5 | 0.04° | 1.27° | 0.94° | 0.13° |

An edge between two of the 16 ring samples is placed only by the samples that straddle it. The
bias depends on rotation, blur and square size, and no value from one corner knows its sign or size.

## Axis accuracy (UQ-47)

**Cause of the 3° of RingFit: overexposure.** On the real set the bright squares are clipped at
255. The visible edges lie 0.25–0.35 px inside the dark squares, which on a ring of 5 px narrows
the dark sector by 5–7°, half of it on each axis. The reference is not the cause:
edges measured 10–30 px from the corner agree with it to 0.06° in the median. Leaving out the clipped pixels of a 5 px disk
lowers the error on camera 1 from 3.2° to 0.7°. Boards with few or no clipped pixels have shifted
edges too: against the direction to the neighbouring corners, a fit without an edge offset is 0.9–2.1°
off on five real sets, and 0.6–1.5° with one.

[DiskFit](../../book/src/part-06-orientation-methods.md#64-diskfit-step-by-step) models clipping,
edge offset and blur. Error per axis, median / p90, and share of corners more than 20° off:

| Set | RingFit | DiskFit |
|---|---|---|
| Real, camera 1 (tuning) | 3.41° / 5.76° | 0.38° / 1.12° |
| Real, camera 2 (judging) | 2.53° / 4.54° | 0.35° / 1.08° |
| Synthetic, tuning, 65 339 corners | 2.00° / 12.7°, 2.5% | 0.19° / 2.5°, 0.1% |
| Synthetic, judging, 131 239 corners | 2.06° / 12.1°, 2.9% | 0.34° / 5.0°, 0.8% |
| Synthetic with ±0.35–0.6 px print gain | 4.24° / 7.7° | 0.54° / 1.6° |

The synthetic sets cover squares of 5–40 px, axes 90–30° apart, blur σ 0–2.5 and noise σ 0–10. The
judging set has other rotations, sizes and seeds, and perspective. No constant was fitted to it, but
variants were compared on it, so it is not strictly held out.

### Why RingFit stays the default

The rule, fixed before the first run:

| Part of the rule | Result |
|---|---|
| Real set: median at most 1°, p90 at most 2.5° | met |
| No more axes far off | fewer overall, but more in one of the 23 and one of the 28 combinations of square and skew: 14 instead of 6 of 2 901 (8 px, 30°) and 20 instead of 7 of 6 000 (9 px, 20°) |
| No synthetic condition with a median more than 10% or 0.1° worse | **not met**: 34 of 1 106 on the tuning set, 196 of 2 232 on the judging set |
| A `balanced` frame of `large.png` at most 5% slower | **not met**: 8.0 ms instead of 3.8 ms (584 corners) |

On the judging set 163 of the 196 worse conditions are squares below 10 px with a blur of σ ≥ 1.2,
where the disk reaches the next corners. No disk radius avoids them: with the best of five radii for each
condition, 39 remain.

Two cheaper variants fail as well. The 5.5 px disk alone makes a frame 26% slower and just misses the
real-set limit on camera 2 (0.61° / 2.57°). Without the offset parameter it is up to 3° off on real
boards that are not clipped.

### A gate has to follow the method

The median score of DiskFit is 0.24–0.25° on the real set, that of RingFit 0.81° and 1.06°. A gate at one value
therefore means different things. DS8, kuka_1 and stereo, `balanced`, 30 658 correct corners and 64
junctions of a square with the outer edge of the board:

| Gate | RingFit: correct rejected / junctions passed | DiskFit: correct rejected / junctions passed |
|---|---|---|
| 3° | 1.80% / 0% | 0.00% / 0% |
| 5° | 0.07% / 0% | 0.00% / 23% |
| 8° | 0.00% / 0% | 0.00% / 89% |
| 15° | 0.00% / 81% | 0.00% / 100% |

The correct corners of 12 real sets stay below 12.6° with RingFit. The 33 false corners that
calib-targets-rs labels on the outer edge of DS8 without its gate at 15° score 14–18°, against a median of
10.6° over all 64 junctions: they are the worst of their kind.

On a hard synthetic set (182 965 corners; squares 6–60 px, tilt to 65°, blur σ to 5, noise σ to 10)
DiskFit at 3° rejects 4.8% of the correct corners.

**Weak spot of DiskFit**, from the same set: strong blur on squares below about 15 px. With blur σ 3,
8.8% of the corners on 13 px squares are more than 20° off (RingFit 4.9%), and 6.0% on 18 px squares
(5.8%). The median over the corners is still lower: at 13 px, the worse of the two axes of a corner is
3.6° off against 6.0°.

**Black-and-white images.** With fewer than 12 gray pixels in the disk, clipped pixels count as gray;
otherwise none would be left to fit. Of 34 930 corners on seven kinds of clipped or 0/255 boards with
squares of 10 px and more, and 28 237 that the three presets find on 0/255 boards, none is left without
axes.
