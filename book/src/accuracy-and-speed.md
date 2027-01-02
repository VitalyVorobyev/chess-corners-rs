# Accuracy and speed

How far the detector is from the true corners, how long it takes, and how to measure both
on your machine. Times are from a MacBook Pro M4 and a release build; take the order of the
methods from them, not the absolute values.

## Accuracy on synthetic corners

On a photograph nobody knows where a corner really is. So the comparisons here use rendered
corners with a known position:

1. A 45×45 px image of a chessboard with cells of a given size is rendered around a true
   corner. Each pixel is the mean of 8×8 samples in its area, as on a sensor, so the corner
   can lie anywhere between the pixels.
2. A Gaussian blur σ and Gaussian noise σ are added.
3. The corner takes 36 positions, a 6×6 grid within one pixel.
4. Each method starts at the pixel nearest to the true corner. Its error is the distance
   from its result to the truth.

![The fixture: cell sizes, blur and noise, with the true corner in red](img/bench/synth_grid.png)

A smooth model such as \\(\tanh(x)\tanh(y)\\) would be easier to differentiate, but it has no
sharp edges and does not look like a photographed print:

![A board with sharp cells and a smooth saddle](img/bench/synth_modes.png)

The figures compare the two positions that the detector can report, the
[saddle point](subpixel-refinement.md#the-saddle-point) (with radius 2) and the
[center of mass](subpixel-refinement.md#the-center-of-mass), with OpenCV's
`cv2.cornerSubPix` and its window of 11×11 pixels.

### Clean corners

This is the share of the 36 positions whose error is below a value, for cells of 8 px
without blur and noise. Each curve has 36 steps.

![Error CDF on clean data, cell = 8 px](img/bench/error_cdf_clean.png)

- **Saddle point**: 0.045 px mean, 0.06 px worst. What remains is mostly the fixture, whose
  8×8 samples place the edges to 1/8 px.
- **`cv2.cornerSubPix`**: 0.067 px mean, 0.13 px at the 95th percentile.
- **Center of mass**: 0.08 px mean, 0.12 px at the 95th percentile.

### Blur

In this figure and the next two, a line is the mean error and the shading above it reaches
to the 95th percentile.

![Accuracy vs Gaussian blur σ](img/bench/accuracy_vs_blur.png)

The mean error of every method stays below 0.10 px up to a blur of σ 2.5 px. The saddle point
stays at about 0.045 px throughout. `cv2.cornerSubPix` reaches the same level at σ 0.7 px and is
then within 0.003 px of it, slightly lower at σ 1 and 2.5 px.

### Noise

![Accuracy vs additive noise σ](img/bench/accuracy_vs_noise.png)

Here the cells have a blur of σ 0.7 px. The error of every method grows with noise. The
saddle point has the lowest mean error from σ 1 to 12 gray levels: at σ 8 it is 0.074 px,
against 0.086 px for `cv2.cornerSubPix`; at σ 12, 0.100 px against 0.106 px for the center
of mass.

### Small cells

![Accuracy vs cell size](img/bench/accuracy_vs_cell.png)

Two methods break down where the neighbouring corners come into view:

- **`cv2.cornerSubPix`** is 3 to 4 px off at cells of 5 and 6 px, because its window of 11×11 pixels
  covers the next corners. A smaller `winSize`, such as `(2, 2)` at 5 px, avoids this.
- **The center of mass** is 0.4 px off at cells of 5 px, where the ring of the detector
  crosses into the next cells. At 6 px it has recovered.

The saddle point with its window of 5×5 pixels has the same error at every size from 5 to
10 px.

## Accuracy on real images

A rendered corner has straight edges, a symmetric blur and even light. On a photograph there
is no truth, and the residual of a calibration mostly measures the lens model and the
target, not the detector. On a stereo calibration set with an accurate ChArUco target, the
residual of a rig calibration was therefore split into a smooth term over each camera's
image (the lens), a displacement in space per target corner (the target), a smooth term per
view, and the error left at each corner. The first three are
[the same for every localizer](subpixel-refinement.md#on-real-images). The last ranks them:

| Localizer | Corner-local error, RMS per axis | Error over the saddle point, blurred corners included |
|-----------|---------------------------------:|-------------------------------------------------:|
| Saddle point                        | 0.040 px | — |
| `cv2.cornerSubPix`, 11×11 window    | 0.045 px | +0.16 px |
| Center of mass                      | 0.103 px | +0.07 px |

The first column covers about 70% of the board corners, without the most
blurred ones. The second includes those, as
\\(\sqrt{\text{rms}^2 - \text{rms}_{SP}^2}\\) per axis. The saddle point is the best here
too. This is one data set, one camera type and one target: take the
sizes as indicative and the order as the finding.

Whole detectors agree as well. On the public
[Stereo Chessboard](https://www.kaggle.com/datasets/danielwe14/stereocamera-chessboard-pictures)
images (2 × 20 frames, 77 corners each), `cv2.findChessboardCornersSB` is on average 0.21 px from
the corners of this library, and `cv2.cornerHarris` with `cornerSubPix` 0.24 px. Neither is the
truth.

## Run time of the detector

[The three levels](using-the-detector.md#the-three-levels) differ in what they find and in
their time:

<!-- level-timings:begin -->
| Preset | small.png (720×540) | mid.png (1024×576) | large.png (2048×1536) |
|--------|---:|---:|---:|
| `fast()` | 0.14 ms, 3 corners | 0.38 ms, 77 corners | 3.08 ms, 548 corners |
| `balanced()` | 0.74 ms, 163 corners | 0.57 ms, 77 corners | 3.68 ms, 584 corners |
| `thorough()` | 3.43 ms, 193 corners | 4.59 ms, 85 corners | 25.96 ms, 588 corners |

Time of one `Detector::detect_u8` call, orientation fit included: median of 86 calls in a release build of 2.3.0 on Apple M4 Pro, 1 thread, crate features: `image`. A configuration that finds fewer corners also does less work on them.
<!-- level-timings:end -->

The presets take turns in this measurement. Calling `fast()` or `balanced()` repeatedly on the
same image takes 20 to 35% less time.

`small.png` shows why corners and time belong together. It is a ChArUco board with squares of
about 41 px, below the 80 px that `fast()` needs on such boards, so `fast()` finds almost
nothing there. And its lower rows are out of focus:

![The corners that balanced() finds on small.png](img/small_chess.png)

What the corners are, compared with the reference corners of each board:

| Preset | small.png, 120 corners | mid.png, 77 corners | large.png, 373 corners |
|--------|---:|---:|---:|
| `fast()` | 0 found, 0 false | 77 found, 0 false | 370 found, 0 false |
| `balanced()` | 110 found, 1 false | 77 found, 0 false | 372 found, 1 false |
| `thorough()` | 109 found, 6 false | 77 found, 8 false | 371 found, 3 false |

The rest lie inside the ArUco markers of the two ChArUco boards. Another 28
corners of `small.png` and 4 of `large.png` are too blurred, too faint or too
close to the border to place by eye and are not scored. Seven of the eight false corners of
`thorough()` on `mid.png` are letters of the printed caption, the eighth is on the edge of the
sheet. At a `threshold` of `30`, `balanced()` returns 3 false corners on
`mid.png`. On `small.png` it then finds 117 of the 120 corners instead of 110,
and 12 of the 28 unscored ones instead of 5.

### Where the time goes

In a frame of these images:

- **The axes** take from a quarter to over half, and more with more corners.
  `without_orientation()` saves it.
- **The response** takes most of the rest, because it visits every pixel.
- **Threshold and peaks** take about a sixth of a frame without axes.
- **The refiner** takes a few percent. Per corner, without the detection:

| Method | Time per corner | Mean error on clean corners |
|---|---:|---:|
| Center of mass | ~16 ns | 0.08 px |
| Saddle point | ~180 ns | 0.045 px |
| `cv2.cornerSubPix` | ~2.7 µs | 0.07 px |

![Throughput vs accuracy](img/bench/throughput_vs_accuracy.png)

The [performance page](https://vitalyvorobyev.github.io/chess-corners-rs/performance/)
has the time of each stage for every level. As a whole, `cv2.findChessboardCornersSB`, which also
orders the corners into a grid, takes ~115 ms per frame of the Stereo Chessboard images, about 30
times as long as this detector.

### Threads

The feature `rayon` pays off on large images. On small ones the threads can cost more than they
save. The default build uses one thread, and the compiler vectorizes its loops.

### Tracing

With the feature `tracing`, the library emits spans with the time of each step: in every
frame `describe_corners` and `merge_corners`, and with the scale `Half` also
`build_pyramid`, `coarse_detect` (the search of the half-resolution copy), `refine` (the
search around the seeds) and `merge`. Collect them with a `tracing` subscriber, or print one
JSON object per line from the command line:

```bash
cargo run -p chess-corners --release --features cli,tracing --bin chess-corners -- \
    run config/chess_cli_config_example.json --json-trace
```

To find out why corners are missing, use the
[report](using-the-detector.md#reading-the-report) instead.

## Measure it yourself

From the root of the repository. Recall, false corners, error and run time of each level:

```sh
cargo run --release -p chess-corners --example levels_report -- --out levels.json

# Write its run times to the README, this chapter and the performance page.
# Measure on an idle machine.
python3 tools/render_level_timings.py levels.json
```

The figures of this chapter:

```sh
cargo run --release -p chess-corners --example bench_sweep \
    > book/src/img/bench/bench_sweep.json
python tools/book/opencv_subpix_sweep.py \
    --out book/src/img/bench/opencv_subpix_sweep.json
python tools/book/synth_examples.py      # the two figures of the fixture
python tools/book/plot_benchmark.py      # all others
```

Benchmarks of the whole detector and of single stages, and a profile:

```sh
# With threads: add --features rayon
cargo bench -p chess-corners --bench chess_pipeline
cargo bench -p chess-corners --bench levels
cargo bench -p chess-corners-core --bench chess_response
cargo bench -p chess-corners-core --bench refiners
tools/profile.sh chess testimages/large.png
```

`cargo test -p chess-corners --test level_contract` checks the recall, the error and the false
corners of each level against fixed bounds, on rendered boards and on the three images, so that a
change that costs accuracy fails.
