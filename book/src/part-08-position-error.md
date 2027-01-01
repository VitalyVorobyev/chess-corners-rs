# Part VIII: Position error

A program that uses the corners, such as a camera calibration, has to know how
far to trust them. In short: with the saddle-point refiner of every preset but
`chess()`, a corner is off by **about 0.05 px per axis** on real images, and one
number for all corners is enough. This Part shows where the error comes from, when
it is larger, and how to use it in a fit.

## 8.1 Noise and bias

A position is wrong in two ways. Image noise scatters it from frame to frame. And
the localizer's model of a corner differs from the real intensity pattern, which
moves the position by the same amount in every frame: a **bias**. The
[figure in Part V](part-05-refiners.md#51-why-two-layers) shows both.

Averaging frames removes the scatter, but not the bias, which depends on blur,
contrast, rotation and where the corner sits relative to the pixel grid. This is
the RMS error in px without any noise, on synthetic 8 px cells aligned with the
pixel grid:

| Lens blur σ (px) | 0 | 0.8 | 1.5 | 2.5 |
|---|--:|--:|--:|--:|
| `CenterOfMass` | 0.085 | 0.057 | 0.061 | 0.063 |
| `SaddlePoint` | 0.000 | 0.002 | 0.006 | 0.007 |

These corners look the same after half a turn: straight edges and a symmetric blur.
`SaddlePoint` centres its window on the corner
([§5.5](part-05-refiners.md#55-saddlepoint-image-refiner)), so nothing in such a
pattern can pull it to one side. Real corners are not that symmetric.

## 8.2 On real images

On sharp, well-lit images noise hardly matters: at a noise σ of 0.14 to 1.9 gray
levels, as in five real calibration sets, it moves a saddle-point corner by 0.001 to
0.01 px. What is left is the corner's own pattern: blur, shading, print.

The residual of a calibration is much larger than that, because most of it is not the
detector's. On a stereo set with an accurate ChArUco target, per axis and with
`SaddlePoint`:

| Part of the residual | Size |
|---|--:|
| Lens model and target, the same for every localizer | 0.23 px |
| Common to all corners of a view, largest on defocused views | 0.06 px |
| The corner alone | 0.04 px |

The last row holds for the 70% of the corners that are easiest to see; with the
blurred ones it is about 0.05 px.
[§9.6](part-09-benchmarks.md#96-accuracy-on-real-calibration-images) compares the
localizers.

## 8.3 Where the error is larger

- **Uneven light and asymmetric lens blur** break the symmetry. `SaddlePoint` moves by
  about 0.07 px for each percent of brightness change per pixel, 0.02–0.10 px in the
  conditions tested. A larger window collects more of the gradient. Blur that is the same
  over the whole image shifts all corners alike, which a calibration absorbs.
- **Small, sheared, blurred cells.** With 5 px cells, a shear of 40–60° and a blur σ of
  1.5 px or more, the window also covers the neighbouring corners and can move toward them.
- **`CenterOfMass` on a board rotated by a few degrees.** Its error changes with the angle.
- **Strong noise.** When the scatter reaches about 0.3 px, some corners land more than half a
  pixel away.

## 8.4 Weights in a least-squares fit

Give all corners the same weight. The error that differs between corners is small beside
what they share, and leaving out or down-weighting the blurred ones removes geometry
without removing a bias.

If your solver wants a standard deviation, use 0.05 px per axis. Two things it does not tell:

- **How large the residuals will be.** They also hold lens, target and per-view error.
  Take their scale from the fit itself: \\( \sqrt{\mathrm{SSR} / (2N - p)} \\) for
  \\( N \\) corners and \\( p \\) parameters. In a fit with weight 1
  per corner, scale the standard errors of the parameters by it, too.
- **Which corners are wrong.** For a mislabelled corner or one on clutter, use a robust
  loss and look at the residuals.

---

Next: [Part IX](part-09-benchmarks.md) — measured accuracy and
throughput for both detectors, every refiner, and the full multiscale
pipeline.
