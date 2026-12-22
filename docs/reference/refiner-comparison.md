# Refiner comparison — accuracy and throughput

This document reports the results of the unified cross-refiner
benchmark at
[`crates/chess-corners/tests/refiner_benchmark.rs`](../../crates/chess-corners/tests/refiner_benchmark.rs).
It measures the refiners shipped by this workspace on a common
synthetic fixture and reports both subpixel accuracy and per-corner
throughput so they can be compared at a glance.

## Reproducing

```sh
cargo test --release -p chess-corners --test refiner_benchmark \
    -- --nocapture --test-threads=1
```

## Fixture

- Anti-aliased chessboard, rendered at 8× supersampling then box-
  averaged to preserve subpixel corner positions.
- Image size 45×45, corner near the center, 6×6 = 36 subpixel
  offsets on an 8×8 grid inside a cell.
- Blur and additive Gaussian noise are layered on top for robustness
  sweeps. Photometric jitter is held fixed (`dark=30, bright=230`).

## Accuracy

Euclidean pixel error against the ground-truth subpixel corner. All
36 offsets accepted by every refiner in every condition. The best
mean per condition is **bolded**.

| condition        | CenterOfMass       | SaddlePoint          |
|------------------|--------------------|----------------------|
| clean (cell=8)   | 0.080 / 0.123      | **0.045** / 0.059    |
| clean (cell=5)   | 0.390 / 0.707      | **0.045** / 0.059    |
| blur σ=1.5       | 0.056 / 0.124      | **0.044** / 0.065    |
| noise σ=5        | 0.078 / 0.164      | **0.058** / 0.126    |
| noise σ=10       | **0.091** / 0.178  | **0.091** / 0.179    |

Cells are `mean / worst` px; accept rate is 36/36 for every refiner in
every condition. In this fixture, `SaddlePoint` has the lowest mean
error on every row, tied with `CenterOfMass` at noise σ=10. Its
remaining ~0.045 px on the clean rows is the fixture's own floor:
8× supersampling quantizes the rendered edge positions to 1/8 px, and
on an exact pixel-area rendering the same refiner is within 0.001 px (see
[`refiner-accuracy.md`](refiner-accuracy.md)).

The `SaddlePoint` rows are identical between `clean (cell=5)` and
`clean (cell=8)` because it only examines a 2–3 px neighbourhood of the
corner, which looks the same at both cell sizes.

## Throughput

Release build, per refinement on the 45×45 fixture. Warm-up call
precedes the timed loop.

| refiner        | time/call | throughput      | what it costs                                                                 |
|----------------|-----------|-----------------|-------------------------------------------------------------------------------|
| CenterOfMass   | 0.016 µs  | ≈60 M corners/s | 5×5 weighted moment over the ChESS response map                               |
| SaddlePoint    | 0.18 µs   | ≈5 M corners/s  | 5×5 quadratic LS on 4–6 integer-centred patches, re-centred by bilinear blend |

## Per-refiner takeaways

- **SaddlePoint** — 0.18 µs in this harness and the lowest mean on
  every row (0.045 px clean, 0.044 px at blur σ=1.5). It refits on a
  patch re-centred at its own estimate, so it carries no pull toward the
  seed pixel. The default choice for calibration pipelines.
- **CenterOfMass** — the fastest, but **only when the ChESS ring
  matches the cell size**. At cell=5 with the default radius-5 ring,
  the ring crosses into neighbouring cells and the response centroid
  is dragged off the true corner (mean 0.39 px vs 0.08 px at cell=8).
  Caveat: the benchmark uses the *default* CoM config (radius 2 on
  the response map) — tuning it for small cells will help, but the
  sensitivity is real.

## Notes on the measurement

- **Timing** — 400 deterministic refinements per subpixel offset per
  refiner, averaged. Warm-up call before the timed loop.
- **Accuracy** — one sample per offset (refiners are deterministic),
  36 offsets per condition.
- **Noise/blur recipe** — blur is a separable Gaussian; noise is
  additive PCG+Box-Muller Gaussian, seeded deterministically.

## Follow-up ideas

- Wire `tools/synthimages.py` output (full-image OpenCV renders with
  pose, blur, noise, vignetting, JSON ground truth) into a Rust
  integration benchmark to validate the comparison on realistic
  camera-like imagery in addition to the synthetic fixture.
