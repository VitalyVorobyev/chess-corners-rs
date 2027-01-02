<p align="center">
  <a href="https://vitavision.dev/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="img/vv-favicon-dark.svg">
      <img src="img/vv-favicon-light.svg" alt="vitavision.dev" height="64">
    </picture>
  </a>
</p>

# Introduction

`chess-corners` finds the corners of a chessboard in a grayscale image: the points
where two dark and two bright squares meet. It gives the position of each corner to a
small fraction of a pixel, and the directions of the two grid lines that cross there.

![A chessboard with its 77 corners and the two axes of each](img/mid_chess.png)

This is the first step of a camera calibration, of the pose estimation of a rig or
fixture, and of an alignment against a printed board in robotics or AR. The same code
runs in Rust, Python, JavaScript (WebAssembly), C, C++ and on the command line, with the
same settings. The same image always gives the same corners, in the same order.

## When to use it

- **Instead of a general corner detector** such as Harris, Shi–Tomasi or FAST. Those
  accept every corner, and often edges and texture. The ChESS detector responds to the
  crossing of a chessboard only and rejects edges, lines and dots.
- **Under a board finder.** The library returns corners, not a board: it does not say
  which corner is which. Match the corners to the grid of your board, and decode the
  markers of a ChArUco board, with another library, such as
  [calib-targets-rs](https://github.com/VitalyVorobyev/calib-targets-rs).
- **Not for markers with an ID** such as AprilTag or ArUco on their own.

## How to read this book

[Using the library](using-the-detector.md) is enough to get corners from your images. It
starts with the one decision that matters,
[which config to use](using-the-detector.md#which-config-do-i-need), and shows what to do
when corners are missing or there are too many.

The chapters under "How it works" explain the method, for choosing settings with
understanding. Underneath is the ChESS response of
[Bennett and Lasenby (2014)](https://arxiv.org/abs/1301.5491). The
[vitavision.dev atlas](https://vitavision.dev/atlas/chess-corners) has a short overview of
it. [Accuracy and speed](accuracy-and-speed.md) has the measurements.

## Packages

| Package | For |
|---|---|
| [`chess-corners`](../api/chess_corners/index.html) on crates.io | Rust programs, and the command line |
| [`chess-corners`](https://pypi.org/project/chess-corners/) on PyPI | Python |
| [`@vitavision/chess-corners`](https://www.npmjs.com/package/@vitavision/chess-corners) on npm | browsers and Node |
| [`chess-corners-capi`](c-and-cpp.md), built from source | C and C++ |
| [`chess-corners-core`](../api/chess_corners_core/index.html) on crates.io | Rust programs that need a stage on its own, such as the response map |
| [`box-image-pyramid`](../api/box_image_pyramid/index.html) on crates.io | the pyramid that halves 8-bit images; it knows nothing about chessboards |

The links of the Rust crates lead to their API reference.
