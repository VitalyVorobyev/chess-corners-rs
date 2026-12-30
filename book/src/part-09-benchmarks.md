# Part IX: Benchmarks and performance

This chapter measures what the library does on controlled synthetic
fixtures and on real calibration frames. It covers the localizers and
refiners of [Part V](part-05-refiners.md), the full detector pipeline with
and without optional features, and a comparison against OpenCV's
corner pipeline. All plots are reproducible from the commands at the
end of the chapter.

All absolute numbers are measured on a MacBook Pro M4 with a release
build of the current tree. Hardware changes absolute timings. Treat
the relative ordering as a property of these fixtures and this
implementation, not as a promise for every camera dataset.

## 9.1 The benchmark fixture

Every accuracy plot in this chapter uses one synthetic fixture, kept
identical between `crates/chess-corners/examples/bench_sweep.rs` (Rust
refiners) and `tools/book/opencv_subpix_sweep.py` (OpenCV). For each
measurement condition:

1. Render a 45×45 grayscale image of a periodic checkerboard with a
   given cell size `c` and a chosen true corner position
   `(x₀, y₀)`. The renderer samples each output pixel at 8×8
   sub-pixel positions inside the pixel footprint and averages the
   samples to produce the gray value. That anti-aliasing step is
   what lets the corner land at a continuous sub-pixel offset
   instead of being quantized to half-pixels by the rasterizer.
2. Apply a Gaussian blur of standard deviation `σ_blur`.
3. Add independent Gaussian noise of standard deviation `σ_noise`
   to every pixel, seeded per offset for reproducibility.
4. Place the true corner `(x₀, y₀)` on a 6×6 regular grid of
   sub-pixel offsets inside one cell — 36 offsets total per condition.
5. Seed each refiner at `round(x₀, y₀)` so the starting error is
   at most ±0.5 px in each axis. Measure Euclidean distance from
   the refined position to the true corner.

![Benchmark fixture samples](img/bench/synth_grid.png)

The red cross in each panel is the true corner. The 36 sub-pixel
offsets cover one full cell period, so each refiner sees the same
range of phase offsets within a cell. That is the only source of
within-condition variability on clean data — `σ_noise = 0` means the
36 error values for a refiner at a given `(cell, blur)` setting are
fully deterministic. This matters for the CDF plot in §9.2.

This rendering mode is what we call "hard cells" elsewhere in this
book: sharp ink/paper step edges, softened by a Gaussian PSF, sampled
by pixels. It is what a camera produces when it images a printed
checkerboard. A common alternative fixture uses a smooth saddle
`tanh(x)·tanh(y)` model, which is easier to differentiate analytically
but has no sharp edges and does not resemble sensor output.

![Hard cells vs tanh saddle](img/bench/synth_modes.png)

We use hard cells as the primary fixture.

## 9.2 Accuracy on clean cells

The figure below is the empirical CDF of Euclidean refinement errors
on the clean fixture (cell = 8 px, no blur, no noise). Each curve has
exactly 36 points — one per sub-pixel offset — so it rises in steps
of `1 / 36 ≈ 0.028`. The stair pattern is not noise; it is the
empirical distribution of a deterministic 36-sample grid, the
standard way to draw an ECDF.

![Error CDF on clean data, cell = 8 px](img/bench/error_cdf_clean.png)

Reading the CDF:

- **SaddlePoint** has the lowest error on clean data: 0.045 px mean,
  0.06 px worst. It refits on a patch re-centred at its own estimate,
  so it carries no pull toward the seed pixel; what remains is this
  fixture's 1/8 px supersampling of the edges.
- **cv2.cornerSubPix** follows, with mean around 0.06 px and `p95`
  around 0.12–0.13 px.
- **CenterOfMass** lands around 0.08 px mean / 0.12 px `p95`.

## 9.3 Accuracy vs blur

Log-y axis. The shaded band at 0.05–0.10 px marks the error range
where a refiner is usable without per-scene tuning.

![Accuracy vs Gaussian blur σ](img/bench/accuracy_vs_blur.png)

- Every refiner stays inside the plotted 0.05–0.10 px band up to
  `σ_blur = 2.5 px` on this fixture.
- **SaddlePoint** stays at about 0.045 px at every `σ_blur` from 0 to
  2.5 px, the lowest of the built-in refiners. `cv2.cornerSubPix` falls
  from 0.067 px to the same level by `σ_blur = 1` and is within 0.003 px
  of `SaddlePoint` on the blurred rows (slightly lower at `σ_blur = 1`
  and 2.5).

The Radon detector is not shown on this plot because it is a detector,
not a refiner; detector-level recall and precision are measured separately.

## 9.4 Accuracy vs additive noise

Log-y axis, same shaded band as §9.3.

![Accuracy vs additive noise σ](img/bench/accuracy_vs_noise.png)

Mean error grows with noise for every refiner. Among all plotted
series, including `cv2.cornerSubPix`, `SaddlePoint` has the lowest mean
error at every `σ_noise` from 1 to 12 gray levels (0.074 px at 8, against
0.086 px for `cv2.cornerSubPix`; 0.100 px at 12, against 0.106 px for
`CenterOfMass`); the two tie at `σ_noise = 0`.

## 9.5 Accuracy vs cell size

Largest operational plot. Two refiners break on small cells:

![Accuracy vs cell size](img/bench/accuracy_vs_cell.png)

- **cv2.cornerSubPix** uses a default `winSize = (5, 5)`, which
  means an 11×11 search window. At cell size 5–6 px the window
  crosses into the two neighboring corners and `cornerSubPix`
  collapses to around 3 px mean error. Passing a smaller `winSize`
  (e.g. `(2, 2)` at cell = 5) fixes this, but the default is easy
  to overlook.
- **CenterOfMass** uses the ChESS response ring at radius 5. At
  cell = 5 the ring crosses cell boundaries and the response-map
  centroid is biased by the neighbor corners, giving ~0.4 px mean
  error. At cell = 6 the crossover is minimal and the refiner
  recovers.

**SaddlePoint** looks at a 2 px local neighborhood and is
cell-size-agnostic down to 4 px. For dense targets (ChArUco, compact
calibration boards) pick it.

## 9.6 Accuracy on real calibration images

The synthetic fixtures have exact truth but idealised optics: straight
edges, a symmetric blur, uniform light. On real images there is no
truth, and a calibration residual mostly measures the lens model and
the target, not the detector. On a real stereo calibration set with an
accurate ChArUco target, the residual of a rig calibration was split
into a smooth term over each camera's image (lens model), a 3-D
displacement per target corner (target error), a smooth term per view,
and the error left at each corner. The first three are the same for
every localizer; the last ranks them
([Part VIII §8.4.2](part-08-uncertainty.md#842-real-calibration-images)):

| Localizer | Corner-local error, RMS per axis | Error over SaddlePoint, blurred corners included |
|-----------|---------------------------------:|-------------------------------------------------:|
| Radon + `ImageRefiner::SaddlePoint` | 0.038 px | — |
| `SaddlePoint`                       | 0.040 px | — |
| `cv2.cornerSubPix`, 11×11 window    | 0.045 px | +0.16 px |
| Radon peak fit                      | 0.056 px | — |
| `CenterOfMass`                      | 0.103 px | +0.07 px |

The first column covers the corners every localizer finds, about 70%
of the board corners; the Radon detector misses the most blurred ones.
The second adds them for the ChESS refiners and `cornerSubPix` (error
over SaddlePoint, \\(\sqrt{\text{rms}^2 - \text{rms}_{SP}^2}\\) per
axis). The synthetic ranking holds on real data. This is one dataset, one camera type and
one target; treat the sizes as indicative and the ordering as the
finding.

## 9.7 Throughput vs accuracy

Log-log axes. Two orders of magnitude separate the fastest refiner
(CenterOfMass at ~16 ns/corner) from `cv2.cornerSubPix` (~2.7 µs/corner).

![Throughput vs accuracy](img/bench/throughput_vs_accuracy.png)

The Pareto frontier, fast-to-slow:

| Refiner             | Time / corner | Clean-data mean error | Notes                                                                 |
|---------------------|---------------|-----------------------|-----------------------------------------------------------------------|
| `CenterOfMass`      | ~16 ns        | 0.08 px               | Unmatched throughput; fails at cell ≤ 5 (see §9.5).                   |
| `SaddlePoint`       | ~180 ns       | 0.045 px              | Lowest mean error among the built-in refiners on every row.           |
| `cv2.cornerSubPix`  | ~2.7 µs       | 0.07 px               | OpenCV's iterative gradient refiner.                                  |

The times are the refinement alone, under the default
`Uncertainty::Off`. Under `Uncertainty::Propagated` each refiner also
computes its
position covariance, which brings it to about 0.5 µs per corner
([Part VIII §8.2.1](part-08-uncertainty.md#821-cost)).

A measurement loop that includes fixture construction in the timed
region reports ~300 µs for `cv2.cornerSubPix`; the refinement-only
value (~2.7 µs) is what the table above quotes. See
`tools/book/opencv_subpix_sweep.py` for the exact measurement
boundaries.

## 9.8 Whole-pipeline run time

[Which config do I need?](part-02-using-the-detector.md#21-which-config-do-i-need) compares what the
levels cost and find. `fast()` takes 10 to 30% less time than `balanced()`: past
the search, both do the same work on every corner. `thorough()` takes 3 to 7
times as long as `balanced()`, and `radon()` 3 to 6 times as long as
`thorough()`.

<!-- level-timings:begin -->
| Preset | small.png (720×540) | mid.png (1024×576) | large.png (2048×1536) |
|--------|---:|---:|---:|
| `fast()` | 0.16 ms, 3 corners | 0.48 ms, 77 corners | 3.85 ms, 548 corners |
| `balanced()` | 0.97 ms, 163 corners | 0.67 ms, 77 corners | 4.49 ms, 584 corners |
| `thorough()` | 3.75 ms, 193 corners | 4.85 ms, 85 corners | 27.56 ms, 588 corners |
| `radon()` | 13.77 ms, 72 corners | 29.92 ms, 77 corners | 156.11 ms, 279 corners |
| `radon_multiscale()` | 4.92 ms, 61 corners | 10.97 ms, 77 corners | 44.77 ms, 279 corners |

Time of one `Detector::detect_u8` call, orientation fit included: median of 14 calls in a release build of 2.2.1 on Apple M4 Pro, 1 thread, crate features: `image`. A configuration that finds fewer corners also does less work on them.
<!-- level-timings:end -->

`small.png` is a ChArUco board with squares of about 41 px. That is below the
80 px `fast()` needs on such boards, so it finds almost nothing there.

What those corners are, compared with the reference corners of each board:

| Preset | small.png, 120 corners | mid.png, 77 corners | large.png, 373 corners |
|--------|---:|---:|---:|
| `fast()` | 0 found, 0 false | 77 found, 0 false | 370 found, 0 false |
| `balanced()` | 110 found, 1 false | 77 found, 0 false | 372 found, 1 false |
| `thorough()` | 109 found, 6 false | 77 found, 8 false | 371 found, 3 false |

The rest lie inside the ArUco markers of the two ChArUco boards. Another 28
corners of `small.png` and 4 of `large.png` are too blurred, too faint or too
close to the border to place by eye and are not scored. Seven of the eight false corners of `thorough()` on
`mid.png` are letters of the printed caption, the eighth is on the edge of the
sheet. At a `threshold` of `30`, `balanced()` returns 3 false corners on
`mid.png`. On `small.png` it then finds 117 of the 120 corners instead of 110,
and 12 of the 28 unscored ones instead of 5.

The presets take turns here. Calling `fast()` or `balanced()` repeatedly on the
same image takes 20 to 35% less time. The stage times on the performance page
are measured that way, so they add up to less than the times above.

Where the time goes in a ChESS frame of the three test images (default
features, saddle-point refiner):

- **The orientation fit** takes from a quarter to over half of the frame and grows with
  the number of corners. `without_orientation()` removes it.
- **The response** takes most of the rest: every pixel is visited.
- **Thresholding and suppression** take about a sixth of the frame without
  orientation.
- **The refiner** takes a few percent, about 0.2 µs per corner.

A Radon frame is almost all response.

The [performance page](https://vitalyvorobyev.github.io/chess-corners-rs/performance/)
has the stage times of each configuration.

**Feature flags:**

- The default build is the one to start from: the compiler vectorizes the
  ChESS response on stable Rust.
- `rayon` pays off on large images. On small ones the threads can cost more
  than they save.
- `simd` needs nightly Rust and is not a general speedup: on Apple Silicon a
  ChESS frame takes about 10% longer with it, a Radon frame about 10% less.
  Measure it on your target first.

### 9.8.1 How the Radon pipeline uses threads

With the `rayon` feature:

1. **The 2× upsampling and the response** run row-parallel.
2. **The four cumulative sums** are built in parallel with each other. Each is
   serial inside, because every entry depends on the one before it.
3. **The box blur, suppression and the peak fit** run row-parallel, with the
   results concatenated in row order, so the output is deterministic.

`merge_corners_simple` hashes candidates by grid cell, with cells the size of
the merge radius. Its time is close to linear in the number of candidates and
its memory does not depend on the image size, which matters where Radon emits
thousands of candidates.

The test `crates/chess-corners/tests/level_contract.rs` bounds recall,
RMS subpixel error and false corners on boards with exactly known
corners, for ChESS at half, full and double resolution and for the
Radon presets, and checks the three test images against their reference
corners, so a change that costs accuracy fails at `cargo test`.

## 9.9 Comparison with OpenCV

OpenCV ships two reference paths standard in calibration pipelines:

- `cv2.cornerSubPix` — iterative gradient-based refiner, covered in
  §9.2–9.7 above as one of the refiner candidates.
- `cv2.findChessboardCornersSB` — a complete chessboard detector.
  Not a direct refiner comparison, but a useful reference for
  whole-pipeline accuracy on real calibration frames.

On the public
[Stereo Chessboard](https://www.kaggle.com/datasets/danielwe14/stereocamera-chessboard-pictures)
dataset (2 × 20 frames, 77 corners each):

- Pairwise distance, `findChessboardCornersSB` vs our ChESS +
  default refiner: mean 0.21 px.
- Pairwise distance, `cv2.cornerHarris + cornerSubPix` vs ChESS:
  mean 0.24 px.

Neither reference is ground truth; both pipelines have their own
sub-pixel biases on real imagery. The useful takeaway is that on
real calibration frames the three methods agree to within about
0.25 px, consistent with the distributions in §9.2–9.5.

On the same dataset `findChessboardCornersSB` takes ~115 ms per frame, about
30 times as long as the ChESS detector.

## 9.10 Tracing and diagnostics

Build with the `tracing` feature to emit JSON spans for each pipeline
step. Named spans:

- `single_scale` — single-scale path body.
- `coarse_detect` — response computation + candidate extraction.
- `refine` — per-seed refinement (carries `seeds` count).
- `merge` — cross-level duplicate suppression.
- `build_pyramid` — pyramid construction.
- `radon_detect` — Radon path only.

Capture traces via the CLI's `--json-trace` flag: one JSON object per
line, with each span's busy time on its close event.

When a frame returns fewer corners than expected:

1. Check the `coarse_detect` span's candidate count. If it is zero
   or very low, the detector failed to seed and no refinement ran:
   see [Part II §2.1.5](part-02-using-the-detector.md#215-it-found-nothing).
2. If seeds are present but most `refine` results are rejected,
   the image refiner's thresholds are firing. Swap it via
   `DetectorConfig::refiner` (`None` keeps the detector's own
   localizer) or relax the specific rejection (e.g. raise
   `SaddlePointConfig.max_offset`).
3. If accuracy is fine but the frame takes too long, skip the orientation fit
   when you do not use the axes, or take a faster level (§9.8).

## 9.11 Reproducing every plot and table

```sh
# Cross-refiner accuracy sweep (Rust), feeds all Part IX plots
cargo run --release -p chess-corners --example bench_sweep \
    > book/src/img/bench/bench_sweep.json

# Same fixture, OpenCV cornerSubPix
python tools/book/opencv_subpix_sweep.py \
    --out book/src/img/bench/opencv_subpix_sweep.json

# Fixture panels (synth_grid.png, synth_modes.png)
python tools/book/synth_examples.py

# All accuracy + throughput plots
python tools/book/plot_benchmark.py

# Integration test that gates refiner accuracy on CI
cargo test --release -p chess-corners --test refiner_benchmark \
    -- --nocapture --test-threads=1

# Recall, RMS error and false-corner bounds per configuration
cargo test -p chess-corners --test level_contract -- --nocapture

# Run time, recall, false corners and localization error of the same
# configurations, as one JSON document
cargo run --release -p chess-corners --example levels_report -- --out levels.json

# Write its run times to every published table: the README, §9.8 and the
# performance page. Measure on an idle machine.
python3 tools/render_level_timings.py levels.json

# Criterion benchmarks (default features); the
# *_pipeline benches time the whole detector on the three test images
cargo bench -p chess-corners        --bench radon_pipeline
cargo bench -p chess-corners        --bench chess_pipeline
cargo bench -p chess-corners        --bench levels
cargo bench -p chess-corners-core   --bench refiners
cargo bench -p chess-corners-core   --bench radon_response

# Same benches under SIMD + rayon
cargo bench -p chess-corners        --bench radon_pipeline --features rayon,simd
cargo bench -p chess-corners-core   --bench radon_response --features rayon,simd

# Save a baseline before optimizing, then re-run with --baseline <name>
cargo bench --workspace -- --save-baseline before
cargo bench --workspace -- --baseline before

# Flamegraph / samply harness for hot-path profiling.
# Outputs under testdata/out/profiles/.
tools/profile.sh chess  testimages/large.png
tools/profile.sh radon  testimages/large.png
tools/profile.sh refiner saddle  testimages/mid.png
tools/profile.sh samply chess testimages/large.png
```

---

Next: [Part X](part-10-cpp-bindings.md) — using the detector from
C and C++ through the stable C ABI.
