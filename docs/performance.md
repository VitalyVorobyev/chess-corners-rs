# Performance

How to measure, what is gated, and what is already known. Published numbers are in Part IX
of the [book](../book/src/part-09-benchmarks.md) and on the performance page.

## Measure

| Question | Tool |
|---|---|
| Did one stage change? | `cargo bench -p <crate> --bench <name>` ([list](architecture.md#tests-and-benches-by-stage)) |
| Did a branch change the gated benches? | `python3 tools/perf/gate.py run base`, then `run pr`, then `check base pr` (needs `critcmp`) |
| Where does the time go? | `tools/profile.sh chess\|radon\|refiner\|samply <image>`; output in `testdata/out/profiles/` |
| What did a change do to speed and accuracy together? | `cargo run --release -p chess-corners --example levels_report -- --out levels.json` |
| The same on real images? | [`tools/corner_bench`](../tools/corner_bench/README.md), on your own images; results in [real-benchmark](reference/real-benchmark.md) |

Rules that prevented wrong conclusions here:

- Use an idle machine and alternate the two builds. The Radon kernel moves by a few percent
  from code layout alone.
- Name the features. `profile.sh` turns on `simd,rayon,par_pyramid`; users and wheels do not.
- Measure soft and hard edges. Synthetic step edges force the slow path of both orientation
  fits: RingFit takes 2.6 µs there and 0.73 µs on a soft corner.
- Report a kernel gain together with the whole frame.

After a change of run time, `tools/render_level_timings.py levels.json` rewrites the published
tables, and `scripts/gen-perf-data.sh` the data of the performance page.

## Gates

- **Accuracy blocks.** `level_contract.rs` and `determinism.rs` run in `cargo test`.
- **Speed is reported.** `bench-gate.yml` compares Criterion medians of the pull request and
  its merge base on one runner and lists changes above 2%. It never fails a pull request. It runs
  on nightly x86-64 only, so nothing automatic guards vectorization on Rust 1.91 or on ARM.
- **The default ChESS kernel is gated only through `levels`.** The kernel benches run with
  `simd`, which is a different kernel (PERF-21).
- Nobody measures the tail (p95).

`tools/perf/baseline-metrics.json` is a snapshot for reference; the gate does not read it.

## Findings that still hold

**ChESS response** (`compute_row_range`). The plain loops depend on auto-vectorization, about
10× over a loop per pixel. Two things break it silently:

- Keep one binding per row slice, all cut to the same length. An array of slices indexed in
  the loop keeps the bounds checks and is 3× slower.
- Keep `f32` out of the integer loops. A fused loop is as fast on NEON, but has 4 lanes
  instead of 8 on SSE2.

On Apple Silicon this kernel is 1.3–1.7× faster than the nightly `simd` one. In WebAssembly it
is 4× faster with `simd128`, which the npm build does not enable.

**Pyramid** (`downsample_row`). The plain loop over blocks of 16 outputs is vectorized on NEON,
SSE2 and Rust 1.91. A loop over the whole row is 3–6× slower on baseline x86-64. Full pyramid with reused buffers, in µs (M4 Pro, and the range over four
x86-64 runner CPUs at the baseline target):

| Input | M4 Pro | with threads | x86-64 | with threads, relative |
|---|---|---|---|---|
| 640×480 | 5 | same | 9–15 | 1.00 |
| 1920×1080 | 33 | same | 60–124 | 1.00 |
| 4032×3024 | 201 | 0.60 (noisy) | 388–749 | 0.69–0.82 |

"With threads" is `rayon` plus `par_pyramid`, timed on three of the four x86-64 CPUs: only levels from 2²⁰ pixels are split, into jobs of
2¹⁶. Below that, threads range from about 13% faster to several times slower, depending on the
machine: one job per row takes 0.86–5× the plain time at 1920×1080 and 3–20× at 640×480.

**Rayon.** A job holds at least 40 000 pixels, or about 20 µs of refinement. One job per row
cost more than it saved below 512².

**Suppression.** Scanning the map dominates, not the neighbourhood: radius 1 to 8 costs only
2×. Improve the scan.

**Radon response.** With the default 2× upsampling the summed-area tables take 9–11% of a
single-threaded `radon()` frame and 11–19% with `rayon`; sampling the rays takes most of the
rest (`testimages/`, Apple M4 Pro, stable, 1.91 and nightly). Fill the column and diagonal
tables a row at a time (the row above plus the pixels): that loop vectorizes and stays in
cache, where a walk down the columns makes the frame of `large.png` 1.7× as long. With `rayon`
the four tables are four jobs. Filling them in turn takes 2.5–3× as long to build them, and
splitting each into bands with a carried row 1.3–1.4× as long. `radon-sat-u32` takes 6–12%
off a single-threaded frame.

At 2× upsampling the buffers hold 164 bytes per input pixel, 128 of them tables;
`radon-sat-u32` halves the tables.

**Orientation.** RingFit costs 1.5–3.5 µs per corner, DiskFit 9–15 µs, half or more of it on the
larger of its two disks (about 220 pixels). Its loops work on blocks of eight `f32` so that
the compiler vectorizes them; a branch per pixel defeats that.

**Covariance.** About 50 µs per frame for the noise level, 0.35–0.5 µs per ChESS corner,
2.6 µs per Radon peak.

**Allocation.** Nothing is allocated per corner in a kernel. The response map is reused and
rewritten in full, so do not clear it first (4% of the response time). The pyramid allocates
two small vectors per seed; computing the seed's window costs far more.
