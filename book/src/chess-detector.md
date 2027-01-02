# The ChESS response and detection

A chessboard corner is not the kind of corner that a general detector looks for. Harris or
FAST accept any point where the brightness changes in two directions: the corner of a desk,
a letter, a speck of dirt. At a chessboard corner two edges *cross*, and opposite squares
have the same brightness. ChESS (Chess-board Extraction by Subtraction and Summation,
[Bennett & Lasenby, 2014](https://arxiv.org/abs/1301.5491), CVIU 118:197–210) tests for
exactly that. It gives every pixel a number, the **response**, that is high at such a
crossing and negative on edges, lines and dots. The corners are the peaks of this map.

## The ring

Around each pixel, ChESS reads 16 pixels on a ring of radius 5 px. These are their offsets
\\((dx, dy)\\), clockwise from the top:

| | | | |
|---|---|---|---|
| (0, −5) | (2, −5) | (3, −3) | (5, −2) |
| (5, 0) | (5, 2) | (3, 3) | (2, 5) |
| (0, 5) | (−2, 5) | (−3, 3) | (−5, 2) |
| (−5, 0) | (−5, −2) | (−3, −3) | (−2, −5) |

The radius decides which squares can be seen. The whole ring has to lie on the four squares
that meet at the corner, so a square must be larger than 5 px, and nothing else, such as a
marker, may reach into the ring. It is also why blur hurts: a blur as wide as the ring
leaves it evenly gray. The [search scales](search-scales.md) change the size of the ring in
the scene by resizing the image.

## The response

Let \\(s_0 \dots s_{15}\\) be the samples on the ring in the order above, so that
\\(s_k\\) and \\(s_{k+8}\\) lie opposite each other and \\(s_{k+4}\\) lies a quarter
turn further. The response is built from three parts:

- At a corner, opposite samples are alike, and samples a quarter turn apart differ. The
  **sum response** measures this:

  \\[
  SR = \sum_{k=0}^{3} \left| (s_k + s_{k+8}) - (s_{k+4} + s_{k+12}) \right|
  \\]

- On an edge, opposite samples differ. The **difference response** measures that, to be
  subtracted:

  \\[
  DR = \sum_{k=0}^{7} \left| s_k - s_{k+8} \right|
  \\]

- On a line or a dot, the centre has another brightness than its surroundings. At a corner
  the mean \\(\mu_n\\) of the ring equals the mean \\(\mu_l\\) of the centre, taken over the
  pixel and its four neighbours.

Together:

\\[
R = SR - DR - 16 \left| \mu_n - \mu_l \right|
\\]

For ideal patterns through the centre, with \\(d\\) gray levels between dark and light,
the formula gives (the ranges are over four rotations, 0°, 11°, 30° and 45°):

| Pattern | \\(SR\\) | \\(DR\\) | \\(16 \lvert \mu_n - \mu_l \rvert\\) | \\(R\\) |
|---|--:|--:|--:|--:|
| Chessboard corner | 6 to 8 \\(d\\) | 0 | 0 | 6 to 8 \\(d\\) |
| Edge | 0 | 7 to 8 \\(d\\) | 0 | −8 to −7 \\(d\\) |
| Line, 3 px wide | 2 to 4 \\(d\\) | 0 | 12 to 14 \\(d\\) | −12 to −8 \\(d\\) |
| Dot of radius 3 px | 0 | 0 | 16 \\(d\\) | −16 \\(d\\) |
| Flat area | 0 | 0 | 0 | 0 |

The response is in gray levels and not normalized: it grows with the contrast \\(d\\), and
blur makes it smaller. With 8-bit pixels it is at most \\(8 \cdot 255 = 2040\\).

Pixels closer than 5 px to the image border have no complete ring and get the response 0.
A peak also needs room for the neighbourhood and the refiner's window described below, so
`balanced()` finds none within 10 px of the border.

## From the response to corners

### The threshold

ChESS as published accepts every positive response. But paper grain, fabric and JPEG
ringing produce small positive values everywhere, so that a threshold near 0 covers a
textured image with thousands of false corners. The detector therefore requires
\\(R\\) above `threshold`, an absolute floor: 60 in `fast()` and `balanced()`, 30 in
`thorough()`. Useful values run from about 30, for faint or dim images, to 300. By the table
above, a perfectly sharp corner passes 60 from a contrast of 8 to 10 gray levels on; a
blurred one needs more.

The floor is absolute, not a share of the strongest response in the image. A glare or a
second, closer board thus cannot hide the corners of a dim one.

### Peaks

A corner raises the response of several pixels around it, of which one should remain. A
candidate must be the maximum of its 5×5 neighbourhood (**non-maximum suppression**), and
at least 2 of the other 24 pixels there must have a positive response. A real corner has
such a neighbourhood; a single bright pixel is noise.

### Positions, duplicates, axes

Each peak is then [placed between the pixels](subpixel-refinement.md). Of corners within
3 px of each other in the input image only the strongest stays, and the
[axes](corner-axes.md) are fitted to those that are left.

The [report](using-the-detector.md#reading-the-report) counts what each of these stages
drops. To run the stages on their own, use the crate
[`chess-corners-core`](../api/chess_corners_core/index.html): `chess_response_u8`,
`find_corners` and `describe_corners`.
