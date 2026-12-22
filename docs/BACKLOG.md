# Backlog

Open tasks. [`ROADMAP.md`](ROADMAP.md) says which of them are for the current
and the next release; design detail lives in the linked `design/` docs. Closed
rows are in [`BACKLOG-ARCHIVE.md`](BACKLOG-ARCHIVE.md).

**Legend.** ID `<WS>-NN`, with `WS` a prefix used here or in the archive. IDs
are never reused: take the next one free in both files. Priority `P0` (blocker)
to `P3` (nice to have). **Milestone** is a release from the ROADMAP, or `—` for
none. **Deps** lists prerequisite IDs, which may be closed.

| Status | Meaning |
|--------|---------|
| `todo` | not started |
| `in-progress` | being worked on |
| `blocked` | waits for something named in the row |
| `parked` | not worth doing on present evidence; the row or the ROADMAP says why |
| `done`, `wontfix` | closed: move the row to the archive in the same change |

## PERF — profiling & optimization  ·  [design](design/perf-profiling.md)

| ID | Pri | Status | Milestone | Deps | Task |
|----|-----|--------|-----------|------|------|
| PERF-13 | P3 | todo | — | PERF-12 | Optional further optimizations if profiling justifies: Radon angular sampling @up=2; NMS O(W·H) scan; rayon 2D tiling for ChESS; SIMD prefix-sum for Radon SAT. |
| PERF-15 | P2 | todo | — | — | Re-measure the book's whole-pipeline tables (Part IX 9.8 ChESS, 9.8.1 Radon, incl. the 1920×1080 synthetic column and response-only rows) and the README snapshot on a quiet machine with the Criterion `chess_pipeline` / `radon_pipeline` benches under each feature set, and point the book's reproduce block at them. `tools/perf_bench.py` (broken: needed `config/config.json` and `testdata/*.png`) was removed with its `tools/trace/` helpers in `SOLID-07`; the reproduce block names the Criterion pipeline benches. A 1.6.0 attempt at load 3–7 gave inconsistent numbers (small frame slower than mid with `simd`, multiscale 30–140% slower than the 1.5.0 table, far above the measured `PERF-14` cost), so the tables were left as they were. `PERF-20` has since made ChESS frames 3–7× faster without `simd`, so those rows are now wrong, not only old. |
| PERF-21 | P2 | todo | — | PERF-20 | Decide on `compute_row_range_simd`, which the default kernel beats on aarch64: measure both natively on x86-64 and remove the explicit kernel if it is dominated there too. The gated `chess_response` ids run with `--features simd`; the default kernel, whose speed depends on auto-vectorization, is gated only end to end through `levels`: gate its kernel ids as well. Also measure an npm build with `simd128` (response 4× faster under Node). |

## API — public API  ·  [design](design/api-v2.0.md)

| ID | Pri | Status | Milestone | Deps | Task |
|----|-----|--------|-----------|------|------|
| API-14 | P2 | todo | 2.3 | API-10 | ROI detection in Python, WASM and C/C++. The facade has it (`Detector::detect_u8_roi`): single-scale, coordinates in the full image. |
| API-15 | P2 | todo | 2.3 | — | Images with a row stride, without a copy, in the facade and the bindings. Today every entry point needs `width * height` contiguous bytes; Python rejects a sliced array. |
| API-16 | P2 | todo | 3.0 | — | Move `DetectorConfig::threshold` into `ChessConfig` and `RadonConfig`. One field holds an absolute response for ChESS and a fraction of the frame maximum for Radon; 2.2 rejects a Radon threshold above 1, but the types should rule it out. Breaking: config types, JSON, every binding. |
| API-17 | P2 | todo | 3.0 | API-13 | Remove what 2.2 deprecated: `DetectorConfig::chess_multiscale()` in every binding (C `cc_config_chess_multiscale()`, C++ `Config::chess_multiscale()`), WASM `ChessDetector.multiscale()`, `upscale_bilinear_u8`, `UpscaleBuffers`, `rescale_descriptors_to_input`. |

## CPP — C and C++ bindings, vcpkg  ·  [design](design/cpp-vcpkg-bindings.md)

| ID | Pri | Status | Milestone | Deps | Task |
|----|-----|--------|-----------|------|------|
| CPP-05 | P3 | in-progress | — | CPP-04 | Overlay vcpkg port (`ports/chess-corners/`). Manifest targets `1.1.0` (not yet bumped for `1.2.0`/`1.3.0`) with the real source-tarball SHA512, so it is installable. Still **never install-verified**: cross-platform `vcpkg install` (both linkages) and the registry PR remain open — see `ports/README.md`. |
| CPP-08 | P2 | todo | 2.3 | — | A reusable detector handle in the C ABI, and its C++ wrapper. `cc_detect_u8` is stateless, so it allocates the detector's buffers for every frame; Rust and Python keep them in `Detector`. |

## DEBT — design hardening

| ID | Pri | Status | Milestone | Deps | Task |
|----|-----|--------|-----------|------|------|
| DEBT-06 | P2 | parked | — | — | Parked (post-1.0). py/wasm config duplication is largely inherent to PyO3 vs wasm-bindgen; a shared codegen layer isn't worth its complexity before 1.0. Revisit if a third binding or a schema change forces it. |
| DEBT-07 | P3 | parked | — | — | Parked (post-1.0, likely wontfix). Strategy-dispatch parallel `match` arms — only two variants and new detectors are out of scope, so refactoring dispatch now is YAGNI. |
| DEBT-08 | P3 | parked | — | — | Parked (optional). Splitting `detect/radon/response.rs` by variant can hurt shared-math readability; defer unless the file grows further. |

## SOLID — DRY / cohesion cleanup

| ID | Pri | Status | Milestone | Deps | Task |
|----|-----|--------|-----------|------|------|
| SOLID-02 | P3 | todo | — | — | Evaluate `Refiner` enum dispatch boilerplate (`refine/mod.rs`) — refactor or accept. |

## SKILL — reusable tooling  ·  continuous  ·  user-level, project-agnostic

| ID | Pri | Status | Milestone | Deps | Task |
|----|-----|--------|-----------|------|------|
| SKILL-02 | P3 | todo | — | SKILL-01 | Candidate `rust-docs-site` skill — assemble a unified Pages site from the M4 pattern. |
| SKILL-03 | P3 | todo | — | — | Candidate `repo-knowledge-base` skill — restructure a `docs/` folder from the M1 pattern. |

## DOCS — knowledge base

| ID | Pri | Status | Milestone | Deps | Task |
|----|-----|--------|-----------|------|------|
| DOCS-02 | P3 | todo | — | — | Keep `design/algorithms-index.md` current as algorithms change (recurring). |
| DOCS-03 | P3 | todo | — | — | Tracing/profiling cookbook examples (pair with book Part IX). |
| DOCS-04 | P3 | todo | — | — | Worked `no_std` examples for `chess-corners-core`. |

## UQ — accuracy-aware detection  ·  [roadmap](ROADMAP.md#post-10-program-accuracy-aware-detection-uq-)

| ID | Pri | Status | Milestone | Deps | Task |
|----|-----|--------|-----------|------|------|
| UQ-08 | P2 | todo | — | UQ-05 | Realistic ground truth: calib-synth / etendue renders, and an end-to-end check that calibration-rs reaches σ̂₀ ≈ 1 with detector covariances. |
| UQ-11 | P3 | todo | — | UQ-07 | Re-centred SaddlePoint is worse than the single fit on 5-px cells with 40–60° shear and blur ≥ 1.5 (60°, blur 2.5: 0.29 vs 0.19 px RMS; noise-free bias 0.21 → 0.26 at 40/200, 0.27 → 0.50 at 90/150). Non-convergence there already falls back to the single fit; the remaining loss is at converged corners whose true position is not a fixed point (weak signal, neighbouring corners in the window). No per-patch guard tested separates them from cell ≥ 8 corners (see `reference/refiner-accuracy.md`); remaining options: pick `radius: 1` from a cell-size estimate, or document the regime. |
| UQ-13 | P3 | parked | — | UQ-03 | `estimate_noise_sigma_u8` over-reads on dense sharp rotated boards at high noise (cell 6, σ 8: +106% at 45°, +24% at 30°), which over-states the covariance (conservative). Find a structure statistic that separates this case, or decline there. |
| UQ-14 | P3 | parked | — | UQ-09 | CenterOfMass returns `Accepted` at the integer seed when one pixel carries all positive response in its window (up to 100% of accepted truth-seeded corners at cell 5, blur 0). The result is a valid centroid but carries no subpixel information. The detector's `min_cluster_size` makes it rare there; decide whether a minimum-support criterion is worth it. |
| UQ-16 | P2 | parked | — | UQ-15 | Re-centre SaddlePoint with a 4-point Lagrange cubic resampler (reproduces cubics, so the resampling kernel's third moment is 0) instead of bilinear, which leaves 5–9 mpx noise-free error at 30–45° under a lens blur of 0.5–1 px. Prototype (16 cached integer-centred fits, derivative-weight Newton slope, covariance with 7×7 tap overlaps; checked against finite differences): end-to-end worst \|ln σ̂₀²\| on the lens-blur grid (σ ≥ 0.8) 1.06 → 0.23 at f = 0.002, every angle ≤ 1.3 mpx at lens σ 0.75–1.5. Costs: 2.5× per corner as prototyped (≈ 600 vs 240 ns; needs a perf pass, e.g. computing the 16 fits from shared separable row sums), predicted σ +4–6%, worse with ideally sharp optics (30°: σ̂₀² 1.1 → 3.2; 60° shear: 1.2 → 2.0 at σₙ 1). Once it lands, re-run the `UQ-15` floor minimax: the floor should shrink toward ~0.002–0.003 px, removing most of the grid-aligned under-confidence. Prototype prototype on branch `proto/uq-16-cubic-resampler` (not for merge). |
| UQ-30 | P2 | in-progress | — | — | Absolute validation data with detector-separable truth: repeated captures (precision), a precision target on a stage or physically based renders. Absorbs `UQ-08`. Progress ([real-data-validation](reference/real-data-validation.md)): on a stereo ChArUco set, stage poses repeat only to ~0.1 mm (unusable as constraints); removing a smooth lens term and a 3-D per-corner target term (same for every localizer, repeatable across folds and cameras) leaves a remainder that resolves the ranking (SaddlePoint specific error ≤ 0.03 px/axis; 1.5.0 σ̂₀² ≈ 10 on it vs 910 raw); a per-view common error (~0.06 px/axis, defocus) remains. Harness `tools/refiner_robustness/real_validation/` takes any localizer's covariance. |
| UQ-31 | P3 | todo | — | — | WASM `rgba_to_gray` truncates instead of rounding (some gray levels low by one; noise estimate ~3% high). Changes `detectRgba` output. |
| UQ-32 | P3 | parked | — | UQ-25 | Noise estimate in SaddlePoint's slope band for correlated noise: a coarse-band estimator calibrates flat and sparse boards (±4%) but needs a noise anchor that is not the quietest windows (dense boards, clipped cells and real images read 5–100× high). |
| UQ-33 | P2 | todo | 2.3 | — | Radon detects ~70% of the corners of the real stereo ChArUco set; the misses are the blurred corners (larger image radius, twice SaddlePoint's predicted σ), which ChESS finds ([real-data-validation](reference/real-data-validation.md)). Measure Radon's recall against blur on real and synthetic frames and find the stage that drops them (threshold, NMS, cluster size). The threshold is one candidate: it is a fraction (0.28) of the strongest corner in the frame, so one sharp corner raises the bar for blurred ones. At 0.08 the peak fit finds .75 instead of .59 of the corners (full resolution, 2 px tolerance, truth as in `real_validation/levels.py`) but reports 6× as many detections, so a lower constant is not the fix. |
| UQ-35 | P3 | parked | — | UQ-21 | The coarse-to-fine frame threshold anchors on the strongest seeded peak, not the frame maximum; equal on the test images, but a frame whose strongest corner is not seeded keeps weaker peaks. |
| UQ-45 | P1 | todo | — | UQ-44 | Second real calibration dataset with different optics (another camera / lens, ideally a ChArUco or chessboard target with known flatness), run through `real_validation/` (`detect.py`, `calibrate.py`, `ablation.py`, `crossfloor.py`). Decide the floors on two rigs: refit, or make the floor depend on an observable (edge width, noise). |
| UQ-47 | P2 | todo | 2.3 | UQ-06 | RingFit axis accuracy on real images: on the stereo ChArUco set (cells 70–100 px) RingFit's axes are off by 2.9° median (p90 5.2°) against the board-predicted directions, DiskFit's own fit by 0.68°; DiskFit's lazy gate returns the RingFit result for 61% of those corners. No σ definition predicts the RingFit error (Spearman ≈ 0.03). Find the cause (ring radius 5 on large, sharp corners; fixed model sharpness β = 4; print artefacts at the corner) and whether the lazy gate should run the disk there ([orientation-sigma](reference/orientation-sigma.md)). |
| UQ-48 | P3 | todo | — | UQ-24 | SaddlePoint covariance under strong local shading: σ̂₀² is 1.1–2.2 at window radius 2 and 2.2–6.6 at radius 3 on the ±15% shading wave; it holds on boards and on the real set at both radii ([numbers](reference/uncertainty-model.md)). The illumination-asymmetry term tried before ranked real corners worse. Look for an observable that sees the gradient, or make the systematic term depend on the radius. |

## ALGO, RADON, PY — detectors and the Python package

| ID | Pri | Status | Milestone | Deps | Task |
|----|-----|--------|-----------|------|------|
| ALGO-04 | P2 | todo | 2.3 | ALGO-03 | Refiner window on small ChArUco squares: at 11 px squares the 5×5 SaddlePoint window reaches the marker border. Against full-resolution positions scaled down, the corners it accepts are off by 0.27 px RMS per axis (95th percentile 0.74 px), the center-of-mass positions of the ones it rejects by 0.15 px (0.46 px). Find a test that rejects such fits, or a smaller window for them. |
| ALGO-05 | P3 | todo | — | ALGO-03 | Coarse-to-fine detection loses corners near the image border that single-scale finds: the ring and suppression margin (7 px) applies on the coarse level, so nothing is seeded within about 14 px of the border at ½ and 28 px at ¼. Seed them from the next finer level, or search the border strip directly. |
| ALGO-06 | P3 | todo | — | ALGO-03 | The default `merge_radius` of 3 input pixels merges neighbouring corners on 3 px cells, which `upscale` can resolve (sharp recall .38, against .82 with `1.5`). Decide whether the default should depend on `upscale`. |
| PY-01 | P3 | todo | — | — | Python batch processing with `PyramidBuffers` reuse across frames. |
| RADON-04 | P3 | todo | — | ALGO-02 | Low-res ChArUco (4–6 px cells): try tuning Radon `ray_radius` with `upscale: Fixed(2)` to keep its 71–92% recall within 0.5 px at lower than its ~3.7× cost over default Radon. Untested. |
| RADON-05 | P2 | todo | 2.3 | — | Compute the Radon response without summed-area tables, to save their memory and the pass that builds them. Measure first: with the default 2× upsampling, sampling the rays costs more than building the tables ([findings](design/perf-profiling.md#findings)). |
