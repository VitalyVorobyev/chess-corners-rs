# Subpixel positions and their error

A peak of the response lies on a whole pixel. Calibration, pose estimation and homography
fits need positions to a few hundredths of a pixel, so each peak goes through a second step.

## Why the image is read again

The response map is a smoothed picture of "corner-ness". Its maximum lies near the corner,
but how near depends on the shape of the response: blur, the rotation of the board and the
place of the corner between the pixels all bend it, and a method that looks only at the
response inherits that error. The image itself still holds the exact geometry, two edges
that cross.

![Refined positions of one corner over 600 noise draws, for both localizers](img/refiner_scatter.png)

The figure repeats one synthetic corner under 600 draws of white noise. Each dot is a
refined position relative to the true corner (`+`); the cross marks the mean of the
cloud. The **center of mass** of the response scatters by 0.017 px but lands 0.10 px beside
the corner, and no number of frames brings it back. The **saddle point** of the image
scatters by 0.020 px around the corner itself.

So every preset places its corners at the saddle point, for a fraction of a microsecond per
corner. [Accuracy and speed](accuracy-and-speed.md#accuracy-on-synthetic-corners) compares
the two with OpenCV.

## The center of mass

Without a refiner (`without_refiner()`), a corner lies at the mean position of the 5×5
pixels \\(W\\) around its peak, weighted by their response. Negative responses count as 0,
so that no single one can push the mean out of the window:

\\[
x = \frac{\sum_{p \in W} x_p \max(R_p, 0)}{\sum_{p \in W} \max(R_p, 0)}, \qquad
y = \frac{\sum_{p \in W} y_p \max(R_p, 0)}{\sum_{p \in W} \max(R_p, 0)}
\\]

It costs next to nothing, because the map is already there. It is off where the response is
not symmetric, and fails where a neighbouring corner reaches into the window.

## The saddle point

Seen as a landscape, brightness at a chessboard corner is a mountain pass: it rises toward
the two bright squares and falls toward the two dark ones. The corner is the saddle point
between them. The refiner fits a quadratic surface

\\[
f(x, y) = a x^2 + b x y + c y^2 + d x + e y + g
\\]

to the \\((2r+1)^2\\) pixels around the peak by linear least squares, where \\(r\\) is the
`radius`, and takes the point where its gradient is zero.

**One fit is not enough.** If the window is not centred on the corner, it holds more of some
squares than of others, and that pulls the saddle back toward the centre of the window. The
refiner therefore moves the window onto the saddle it found and fits again, with pixels
interpolated bilinearly, until the two agree to 0.001 px. The window then looks the same
after half a turn, and nothing pulls to one side. The moves are Newton steps, so a corner
needs few of them. If they do not settle, the corner keeps the position of the first fit.

**The radius.** The window must hold the corner and nothing else. A larger one averages out
more noise and blur; a smaller one stays clear of markers, dots and the next corners.
The presets use 3 (7×7 pixels) for `fast()` and `balanced()` and 2 for `thorough()`.
[Which config do I need?](using-the-detector.md#which-config-do-i-need) says when 1, 2 or 5
is better.

### Rejected corners

The refiner rejects a peak when

- the surface is no clear saddle, \\(4ac - b^2 > -0.001\\): the spot is flat, a bowl, or a
  ridge;
- the saddle lies more than 1.5 px from the peak, in x or in y;
- the window leaves the image.

With `OnReject::Drop` such a corner is gone. That removes texture, but on cluttered or
blurred boards also real corners. With `OnReject::KeepCenterOfMass`, as in `thorough()`,
these corners and those that did not settle get their center of mass instead. The others
are the same either way.

Keeping them has a price: the refiner then filters nothing, and false corners from noise
stay, unmarked. A grid finder may take one for a true corner. Remove them with a higher
`threshold`; `Drop` is no substitute, because noise often looks like a small saddle, which
the refiner accepts.

```rust
use chess_corners::{DetectorConfig, OnReject, SaddlePoint};

// A 5×5 window; rejected corners are dropped.
let cfg = DetectorConfig::balanced().with_refiner(SaddlePoint::new(2));
// The same, keeping them at the center of mass.
let keep = SaddlePoint::new(2).with_on_reject(OnReject::KeepCenterOfMass);
let cfg = DetectorConfig::balanced().with_refiner(keep);
// The center of mass for every corner.
let cfg = DetectorConfig::balanced().without_refiner();
```

## Position error

How far can a program trust a corner? With the saddle point, a position is off by **about
0.05 px per axis** on real images, and one number for all corners is enough.

### Noise and bias

A position is wrong in two ways. Image noise scatters it from frame to frame. And
the localizer's model of a corner differs from the real intensity pattern, which
moves the position by the same amount in every frame: a **bias**. The figure above shows
both. Averaging frames removes the scatter, but not the bias, which depends on blur,
contrast, rotation and where the corner sits between the pixels. This is
the RMS error in px without any noise, on synthetic 8 px cells aligned with the
pixel grid:

| Lens blur σ (px) | 0 | 0.8 | 1.5 | 2.5 |
|---|--:|--:|--:|--:|
| Center of mass | 0.085 | 0.057 | 0.061 | 0.063 |
| Saddle point | 0.000 | 0.002 | 0.006 | 0.007 |

These corners look the same after half a turn: straight edges and a symmetric blur. Real
corners are not that symmetric.

### On real images

On sharp, well-lit images noise hardly matters: at a noise σ of 0.14 to 1.9 gray
levels, as in five real calibration sets, it moves a saddle-point corner by 0.001 to
0.01 px. What is left is the corner's own pattern: blur, shading, print.

The residual of a calibration is much larger than that, because most of it is not the
detector's. On a stereo set with an accurate ChArUco target, per axis and with the saddle
point:

| Part of the residual | Size |
|---|--:|
| Lens model and target, the same for every localizer | 0.23 px |
| Common to all corners of a view, largest on defocused views | 0.06 px |
| The corner alone | 0.04 px |

The last row holds for the 70% of the corners that are easiest to see; with the
blurred ones it is about 0.05 px.
[Accuracy on real images](accuracy-and-speed.md#accuracy-on-real-images) compares the
localizers.

### Where the error is larger

- **Uneven light and asymmetric lens blur** break the symmetry. The saddle point moves by
  about 0.07 px for each percent of brightness change per pixel, 0.02–0.10 px in the
  conditions tested. A larger window collects more of the gradient. Blur that is the same
  over the whole image shifts all corners alike, which a calibration absorbs.
- **Small, sheared, blurred cells.** With 5 px cells, a shear of 40–60° and a blur σ of
  1.5 px or more, the window also covers the neighbouring corners and can move toward them.
- **The center of mass on a board rotated by a few degrees.** Its error changes with the
  angle.
- **Strong noise.** When the scatter reaches about 0.3 px, some corners land more than half a
  pixel away.

### Weights in a least-squares fit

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
