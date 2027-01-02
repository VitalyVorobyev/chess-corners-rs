# The search scales

The [ring](chess-detector.md#the-ring) of the detector has a fixed radius of 5 px. Squares
smaller than that are invisible to it. And where the squares are large, a full-size search
is wasteful: the corners are still there in an image of half the size, which has a quarter
of the pixels. So the detector can search a resized copy of the image, and the ring covers
more or less of the scene. The `scale` of a config says which:

| `SearchScale` | Searches | Radius of the ring in input pixels | Preset |
|---|---|--:|---|
| `Half` | a copy of half the size, then windows of the image | 10, then 5 | `fast()` |
| `Full` | the image | 5 | `balanced()` |
| `Double` | a copy enlarged 2 times | 2.5 | `thorough()` |
| `Triple`, `Quadruple` | a copy enlarged 3 or 4 times | 1.7, 1.25 | |

Positions are in pixels of the input image at every scale.

## From half resolution

1. **Halve the image.** Each pixel of the copy is the mean of 2×2 pixels. If the
   shorter side of the image is below 256 px, the detector searches the full image instead,
   because there is little to save.
2. **Search the copy.** Each corner found there is only a seed: it says where to
   look. The refiner does not run yet, since a seed that it rejected here could be a good
   corner in the full image.
3. **Search around each seed** in the full image, in a window that holds every peak up to
   2.5 px away. A larger window costs more and may pick up a neighbouring corner; a smaller
   one misses the corner if the seed is off. The corners found here are placed as in a
   search of the whole image.
4. **Merge.** Neighbouring windows overlap and find the same corner twice. Of two
   corners within 3 px of each other only the stronger stays.

A corner found this way is one that `Full` finds too, at the same position. What gets lost
is a corner that the copy does not show: a small square, or a marker close by.

**Why one halving and not more.** Each further one doubles the smallest square that is
found. It saves little, since the first already leaves a quarter of the pixels to search,
and costs much: with a level at quarter resolution `fast()` loses 73 points of recall on
ChArUco squares of 43 px on
[real images](https://github.com/VitalyVorobyev/chess-corners-rs/blob/main/docs/reference/real-benchmark.md#pyramid),
and 25 on blurred ones of 40 to 80 px.

**Why the plain mean.** It lets some fine texture through as a coarser pattern. Wider filters
that suppress it gained at most 1.8 points of recall in the best class of these images, lost
up to 1.1 in the worst, and moved no corner. The crate
[`box-image-pyramid`](../api/box_image_pyramid/index.html), which halves the image, can be
used on its own.

## On an enlarged copy

An enlarged copy, made by bilinear interpolation, lets the ring fit squares that are too
small for it in the image. It contains no new information, though. A refiner that read the
copy would fit the interpolation as much as the corner, in a window that covers fewer real
pixels. So the stages read different images:

| Stage | Reads |
|-------|-------|
| Response and peaks | the copy |
| Saddle point | the **input** |
| Center of mass, where it is used | the response of the copy |
| Merging | positions in the input |
| Axes | the copy, at the final position |

In a copy enlarged \\(k\\) times, a pixel \\(x'\\) lies at \\(x = (x' + 0.5) / k - 0.5\\) in
the input. The shift by half a pixel is there because whole numbers are pixel centres; a
plain division would be off by up to half a pixel.

The price is time, \\(k^2\\) times as many pixels to search, and more false corners: enlarged
texture and print look like corners. Above `Double` the ring is so small that blurred
corners disappear inside it. [Which config do I need?](using-the-detector.md#which-config-do-i-need)
says where each scale pays.
