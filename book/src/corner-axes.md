# The axes of a corner

Besides its position, a corner has two directions: those of the grid lines that cross there.
They tell a grid finder where to look for the next corner, and which corners cannot be
neighbours. The detector fits both for every corner, as `axes`.

## Axis convention

A chessboard corner looks the same after half a turn, so a single grid line has no start and
no end. What can be told apart are the dark and the bright squares. The two axes are
therefore reported as a pair:

- `axes[0].angle` lies in \\([0, \pi)\\),
- `axes[1].angle` lies in \\((\alpha, \alpha + \pi)\\), where \\(\alpha\\) is `axes[0].angle`,
- turning from axis 0 to axis 1 crosses a **dark** square.

Angles are in radians and grow from the x axis toward the y axis. Since y points down in an
image, that is clockwise on the screen. From one corner of a board to the next, dark and
bright change places, and so do the two axes: a grid finder can use this to tell neighbours
from false corners.

The axes need not be perpendicular: perspective and lens distortion turn them separately.
The convention is the same for both methods and in every language.

## Choosing a method

| `orientation` | How | Use it |
|---|---|---|
| `RingFit`, the default | fits a model to 16 samples on a ring | to find a board |
| `DiskFit` | fits every pixel within 5.5 or 8 px | when you use the angles themselves |
| `None` | no fit; `axes` is `None` | when you use only the positions |

Axis error in degrees, median / 90th percentile, at the positions found by
`balanced()`:

| Images | `RingFit` | `DiskFit` |
|---|---|---|
| Overexposed ChArUco board, 70–100 px squares, two cameras | 3.4 / 5.8 and 2.5 / 4.5 | 0.4 / 1.1 and 0.4 / 1.1 |
| Synthetic, 5–40 px, axes 30–90° apart, blur σ 0–2.5 px, noise σ 0–10 | 2.1 / 12.1 | 0.3 / 5.0 |
| … of these, blur σ ≤ 0.7 px | 1.5 / 10.8 | 0.2 / 0.7 |

`RingFit` is good enough to tell the two directions of a board apart. It is also the safer
choice for squares below about 15 px with strong blur, where the disk reaches the
neighbouring corners. On 13 px squares with a blur of σ = 3 px, 8.8% of the corners of
`DiskFit` are more than 20° off, against 4.9% of `RingFit`; at 18 px both have about 6%.

`DiskFit` costs 9–15 µs per corner and `RingFit` 1.5–3.5 µs, the upper ends on
small, skewed or noisy corners (Apple M4 Pro, one thread). A `balanced()` frame of
`large.png` with 584 corners takes 8.0 ms instead of 3.8 ms.

Either is the largest cost per corner. If your program recovers the board from the positions
alone, by grid topology and then a homography, switch the fit off with
`without_orientation()`. Positions and responses stay the same.

## Fit error

`fit_std_error` says how well the model describes the image around a corner. It is the
standard error of the angle in a least-squares fit of \\(P\\) parameters to \\(N\\) pixel
values \\(s_i\\), with the Jacobian \\(J\\) of the model \\(I\\) at the solution:

\\[
\mathrm{SE}(\theta_k) = \sqrt{\left[(J^\top J)^{-1}\right]_{\theta_k\theta_k}
\cdot \frac{\mathrm{SSR}}{N - P}},
\qquad \mathrm{SSR} = \sum_i \bigl(s_i - I_i\bigr)^2
\\]

`RingFit` fits 4 parameters to 16 values, `DiskFit` 6 to about 95 or 220. The value is at
most \\(\pi\\), which means no information: the ring is flat, or the fit failed.

Use it to rank corners and to reject unreliable ones, **not as an error bound and not as a
weight** in a least-squares fit, because it does not see the bias of the fit. That bias is most of
the error of `RingFit`: 16 samples locate an edge only through the few that straddle
it, which puts the angle off by up to 2° on clean 20 px cells. `DiskFit` removes most
of it, but its error is still about twice its standard error on real images.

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

## RingFit

Walk once around a corner, along the ring of the
[ChESS detector](chess-detector.md#the-ring). The brightness switches between dark and
bright four times, each time you cross a grid line. `RingFit` reads the 16 samples of the
ring, interpolated around the refined position, and fits a smooth version of this square
wave. With \\(\varphi\\) the direction of a sample:

\\[
I(\varphi) = \mu + A \cdot \tanh\bigl(\beta \sin(\varphi - \theta_1)\bigr) \cdot \tanh\bigl(\beta \sin(\varphi - \theta_2)\bigr)
\\]

Each \\(\tanh\\) is close to +1 on one side of its grid line and to −1 on the other, so the
product is +1 in two opposite squares and −1 in the other two. The fit finds the mean
brightness \\(\mu\\), the amplitude \\(A\\) and the two directions \\(\theta_1\\) and
\\(\theta_2\\). The slope \\(\beta = 4\\) is fixed and stands for a moderate blur.

The model is not linear in the angles, so the fit needs a start and then improves it:

1. The second harmonic of the samples, the part that repeats every half turn, points to the
   middle of a square. The axes start 45° to either side of it.
2. At most 6 Gauss–Newton steps follow. An angle moves by at most 0.5 rad per step, and the
   fit stops when the steps become smaller than \\(10^{-4}\\).
3. A start with perpendicular axes can lead a strongly skewed corner to a wrong solution.
   If the residual is above 12% of the amplitude, or the axes are less than 65° apart, the
   fit is repeated from the best pair of directions on a grid with steps of 8°, and the
   result with the smaller residual is kept.

## Where the ring fit is wrong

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

With 30° between the axes, few of the 16 samples, about 22° apart, fall into the
narrow sectors. The error depends on where they fall: 1.5° to 10° over all
rotations of this corner.

### Sharp edges

![Sharp corner](img/orientation_sharp.png)

An edge narrower than the distance between two samples can move without
changing any of them much. In addition the slope \\(\beta\\) of the model is
fixed for a moderate blur.

## DiskFit

`DiskFit` uses all pixels in a disk, so it sees each edge at several distances
from the corner. That separates a shifted edge from a turned one.

**Model.** Let \\(a, b\\) be the signed distances of a pixel to the two axes,
divided by the blur \\(\sigma\\), let \\(\varphi\\) be the normal density,
\\(h(x) = \operatorname{erf}(x/\sqrt 2)\\) the profile of a blurred edge, and
\\(\rho = \cos(\theta_1 - \theta_2)\\). Then

\\[
I = \mu + A q(a, b) - 2D \bigl(\varphi(a) + \varphi(b)\bigr)
\\]

\\[
q(a,b) = h(a) h(b) + 4 \varphi(a) \varphi(b)
\left(\rho + \tfrac{\rho^2}{2} ab + \tfrac{\rho^3}{6} (a^2-1)(b^2-1)\right)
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
(plus 0.5 gray levels) above the first one and it keeps at least 60% of the
amplitude, and discarded otherwise, because it then reaches the next corners. At the image border the pixels inside the image are used.
