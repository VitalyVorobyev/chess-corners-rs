# Refiner accuracy

Why the re-centred SaddlePoint is the default refiner, what still limits it, and
what was tried instead. The decisions are in [`DECISIONS.md`](../DECISIONS.md).
1 mpx is 0.001 px. "Bias" is the error of the noise-free estimate; σₙ is white noise
in gray levels.

## Re-centring

A single quadratic fit is pulled toward its window centre: it reports 0.70 of the
corner's offset on a sharp corner and 0.94 at blur σ 2.5. The refiner therefore moves
the window until the fitted saddle lies at its centre.

Setup: chessboard corners with exact positions, 41×41 px, squares of 8 px aligned with
the grid, 25 subpixel phases, 200 noise draws each, seed at the rounded truth.
Single fit → re-centred, RMS in px:

| contrast | blur σ | bias | scatter at σₙ = 2 |
|---|---|---|---|
| 40/200 | 0 | 0.119 → 0.000 | 0.015 → 0.019 |
| 40/200 | 0.8 | 0.090 → 0.004 | 0.019 → 0.021 |
| 40/200 | 1.5 | 0.044 → 0.004 | 0.033 → 0.030 |
| 40/200 | 2.5 | 0.024 → 0.003 | 0.072 → 0.061 |
| 90/150 | 0 | 0.119 → 0.001 | 0.040 → 0.049 |
| 90/150 | 1.5 | 0.036 → 0.014 | 0.087 → 0.079 |

- Sheared to 60°, the bias is at most 0.010 px up to blur σ 1.5. It was up to 0.150.
- At least 99.98% of the corners on squares of 8–12 px converge while the scatter is
  below 0.3 px. The rest keep the single fit.

This table blurs the image after pixel sampling. The harness now blurs before it
([below](#rotated-boards-and-image-formation)) and gives a bias of 0.000 / 0.002 / 0.006 /
0.007 px at blur σ 0 / 0.8 / 1.5 / 2.5. It takes about 4 s:

```sh
cargo test -p chess-corners-core --release --test refiner_bias_precision \
    -- --ignored --nocapture
```

### Squares of 5 px

**Sheared and blurred (UQ-11).** With 40–60° shear and blur σ ≥ 1.5 the re-centred
position can be worse than the single fit: 0.289 against 0.192 px RMS at 60° and blur
2.5. The window holds parts of the neighbouring corners, and a fit centred on the true
corner is itself 0.1–0.25 px off. No test on one patch separates these corners from those
of larger squares: drift from the single fit, gain, change of curvature and interpolation
error were tried, and each misses the 60° case or makes squares of 8 px and more worse.
`radius: 1` helps (0.104 px instead of 0.415 at 40° and blur 1.5) but is worse on blurred
8 px squares.

**Center of mass without blur (UQ-14).** The ChESS ring is as large as the square, and a
single pixel can hold the whole positive response. The accepted corner is then the
whole-pixel seed, for up to 100% of the accepted corners at blur 0.

## Other optics and real images

The boards above are point-symmetric, and any re-centred estimator is unbiased there. An
independent generator (`tools/refiner_robustness/synth.py`) breaks the symmetry. Setup:
10 px squares, 40/200, Gaussian blur σ 1 and σₙ 2 unless stated, 3 boards × 16 draws. Total RMS in
px, bias in parentheses. cSP-11 is `cv2.cornerSubPix` with an 11×11 window, RC-Förstner is
Förstner re-centred on its own estimate:

| condition | CoM | Förstner | SaddlePoint | Radon | cSP-11 | RC-Förstner |
|---|---|---|---|---|---|---|
| baseline | .099 (.097) | .209 (.202) | **.022 (.008)** | .066 (.050) | .035 (.020) | .095 (.048) |
| blur σ 2.0 | .062 (.057) | .494 (.477) | **.039 (.007)** | .250 (.121) | .071 (.013) | .525 (.336), 64% converge |
| defocus disk / decentred | .114 / .117 | .168 / .184 | **.019 / .023** | .058 / .083 | .034 / .061 | .072 / .127 |
| coma (mean shift included) | .112 (.110) | .313 | **.080 (.077)** | .221 | .194 | .395 |
| vignetting 40% / ramp ±20% | .103 / .101 | .212 / .209 | **.033 / .027** | .068 / .066 | .056 / .044 | .115 / .101 |
| shading ±5% / ±15% per 5 squares | .106 / .145 | .211 / .221 | **.040** / .103 | .066 / **.073** | .060 / .152 | .116 / .213 |
| perspective + distortion | .127 | .258 | **.023 (.010)** | .172 | .154 (78% match) | .132 |
| Poisson-Gauss / Bayer / gamma | .101 / .090 / .097 | .219 / .258 / .369 | **.033 / .027 / .022** | .083 / .100 / .076 | .050 / .043 / .038 | .140 / .152 / .169 |
| JPEG q90 / q75 | .100 / .101 | .217 / .238 | **.024 / .032** | .075 / .103 | .039 / .053 | .121 / .186 |
| combined A / B | .129 / .123 | .448 / .208 | **.105 / .041** | .349 / .101 | .282 / .078 | .643 / .173 |

SaddlePoint is best in 18 of 19 conditions. Strong shading is the exception: it is biased by
about 0.07 px per 1%/px of brightness gradient, and Radon's peak fit is insensitive. Most of the coma
error is one shift of the whole image, which a calibration absorbs (0.077 px, 0.008 without
the mean).

Real images, residual of `cv2.calibrateCamera` in px, fitted / 2-fold cross-validated, on
corners that every method finds. Stereo: 20 views per camera, 11×7 chessboard, squares of ~40 px.
Table: 27 views per camera, 22×22 ChArUco, squares of ~90 px.

| set | CoM | Förstner | SaddlePoint | Radon | cSP-11 | RC-Förstner |
|---|---|---|---|---|---|---|
| stereo L | .262/.264 | .246/.250 | **.159/.165** | .163/.170 | .189/.195 | .209/.216 |
| stereo R | .272/.280 | .229/.239 | **.156/.169** | .165/.178 | .203/.215 | .212/.222 |
| table cam1 | .385/.387 | .436/.436 | **.355/.355** | .359/.360 | .356/.356 | .377/.377 |
| table cam2 | .365/.366 | .406/.408 | **.348/.349** | .353/.354 | .349/.349 | .360/.361 |

The residual also holds board and lens error, so it orders the methods but does not size
their errors. [Splitting it up](real-benchmark.md#what-a-calibration-residual-can-tell) does that for one set.

**Förstner** fails because of its model. Its response to a shift of the corner collapses with
blur (gain 0.73, 0.53, 0.22, −0.09 at blur σ 0.5, 1, 1.5, 2; SaddlePoint stays at 0.70–0.94).
Re-centring removes ~75% of its bias (0.202 → 0.048 px) and leaves 6× SaddlePoint's.
The estimators of this comparison are no longer in the tree (last at `b377547`).

## Rotated boards and image formation

Noise-free RMS error of SaddlePoint in mpx by rotation, 8 px squares, 25 subpixel phases:

| radius 2 | 0° | 2° | 5° | 8° | 15° | 30° | 45° |
|---|---|---|---|---|---|---|---|
| sharp | 0.1 | 7.5 | 17.8 | 20.5 | 8.6 | 2.6 | 9.9 |
| blur after sampling, σ 1.5 | 3.8 | 9.1 | 15.6 | 13.3 | 3.8 | 2.6 | 3.3 |
| lens σ 0.25 | 0.2 | 2.3 | 4.8 | 5.6 | 1.8 | 2.3 | 9.7 |
| lens σ 0.5 | 0.1 | 0.2 | 0.3 | 0.5 | 1.3 | 5.4 | 8.9 |
| lens σ 1.0 | 1.2 | 1.3 | 1.8 | 2.4 | 4.2 | 7.1 | 7.8 |
| lens σ 1.5 | 1.9 | 2.0 | 2.3 | 2.7 | 3.8 | 5.5 | 5.9 |
| lens σ 2.5 | 1.8 | 1.8 | 1.9 | 2.1 | 2.5 | 3.5 | 3.9 |

| radius 3 | 0° | 2° | 5° | 8° | 15° | 30° | 45° |
|---|---|---|---|---|---|---|---|
| sharp | 0.1 | 7.2 | 14.4 | 12.7 | 0.7 | 1.0 | 6.7 |
| lens σ 0.5 | 0.1 | 0.1 | 0.1 | 0.3 | 0.6 | 1.9 | 5.2 |
| lens σ 1.0 | 0.1 | 0.2 | 0.4 | 0.6 | 1.3 | 3.3 | 4.3 |
| lens σ 1.5 | 0.8 | 0.9 | 1.1 | 1.4 | 2.1 | 3.6 | 4.1 |

**Sampling aliasing.** The error of sharp boards at 2–8° is in the pixels, not in the
refiner. It depends on the subpixel phase, with zero mean and an amplitude of ≈ 35 mpx at 8°. Fed with
exact pixel-area values, the same iteration has an error of 0.00 mpx at every angle. Other
radii, pre-smoothing, Gaussian weights and cubic resampling leave 12.8 mpx or more at 8°. A blur
applied after pixel sampling keeps the aliasing; a lens blur before it removes it from
σ ≈ 0.5 px. That is why tests use `optical_chessboard`.

**Bilinear resampling.** Under a lens blur, 5–9 mpx remain at 30–45° with radius 2, about half
of it with radius 3. The two-pixel kernel is not symmetric about the sample point.

### Cubic re-centring, rejected

A 4-point Lagrange resampler removes that remainder: at most 2.5 mpx at every angle. With
noise little of the gain is left. Total RMS per axis, bilinear → cubic, in mpx, on the same
8-bit images (squares of 8 and 12 px, 40/200, 25 phases × 200 draws). The rule asked for −20% in the
pooled rows and no condition above +5%, at both radii:

| condition | σₙ | radius 2 | radius 3 |
|---|---|---|---|
| 30–45°, lens σ 0.5–1.5, pooled | 1 | 9.9 → 7.4 (−26%) | 6.9 → 6.1 (−12%) |
| 30–45°, lens σ 0.5–1.5, pooled | 2 | 15.0 → 13.9 (−8%) | 11.6 → 11.4 (−2%) |
| 30°, sharp | 1 | 5.8 → 10.1 (+75%) | 5.3 → 6.0 (+13%) |

Real images and frame time were not measured, because the synthetic test had already failed.

## Window size per corner, rejected

On 11 px ChArUco squares the radius-2 window holds marker bits. The fitted gradient then
barely changes when the window moves (slope 3 instead of 18), so the bits' small asymmetry
moves the fixed point by 0.4 px. On a plain board the slope falls with the radius too, but the
extra pixels more than make up for it.

**The cue that sees it** is the position scatter that pixel noise causes, `‖G⁻¹‖²/Σx²`, with
`G` that slope. A larger window has the smaller scatter on plain corners and the larger one
where a marker enters. Radius 1 was taken when it won by 1.25 in σ:

| Data | Change of the error |
|---|---|
| Real ChArUco set, 11–14 px | −54% (`thorough`), −60% (`radon`) |
| Synthetic ChArUco, 10–16 px, blur σ 0–2.5; the rule asked for −20% | −19% (`thorough`), −16% (`radon`), −15% (`radon_multiscale`) |
| The same, up to σ 0.7 / from σ 1.5 | −33 to −57% / at most −4% |
| Chessboards, worst condition | +0.4% |

It costs 4% of a `balanced` frame. From σ 1.5 the gap between marker and corner is no longer
resolved, and those boards hold most of the remaining error. Falling back to the detector's own
position there does not help: it is as far off. Edge width as a cue saturates with blur;
residual and point asymmetry overlap with plain corners.
