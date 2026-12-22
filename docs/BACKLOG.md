# Backlog

Task registry for the program in [`ROADMAP.md`](ROADMAP.md). Design detail
lives in the linked `design/` docs; this file is the task list.

**Legend.** ID `<WS>-NN`, `WS ∈ {PERF, API, SITE, CPP, DEBT, DOCS, SWEEP, SOLID, UQ}`
(+ carried-over `ML/ALGO/PY`). Priority `P0`(blocker)–`P3`(nice-to-have).
Status `todo | in-progress | blocked | done | wontfix`. **Milestone** links to
the ROADMAP; **Deps** lists prerequisite IDs.

**Status.** All milestone work (M1–M6) is done; the 1.0 surface is hardened and
coherent. **`1.1.0` shipped to every channel**: `chess-corners`,
`chess-corners-core` and `box-image-pyramid` at `1.1.0` plus
`chess-corners-ml` at `0.13.0` on crates.io, `chess-corners` `1.1.0` on PyPI,
and `@vitavision/chess-corners` `1.1.0` on npm — which also cleared the
`DEBT-11` residual that had left npm stranded at `0.11.2` through the whole
1.0.0 cycle. The release carried the `image` codec-free dependency fix for
\#68 (`DEBT-09`) and the ONNX runtime bump + MSRV `1.91` (`DEBT-10`).
`cargo-semver-checks` is now a genuinely blocking CI gate: flipping it off
advisory exposed that its `package:` filter had always been malformed, so the
job had never actually checked anything. `1.2.0` (facade ROI detection) and
`1.3.0` (detector-config JSON Schema + WASM JSON config path) have since
shipped on every channel, followed by `1.3.1` (maintenance), `1.4.0`
(saddle-point position covariance, `UQ-00`), `1.5.0` (per-corner position
covariance on the detector output, `UQ-05`) and `1.6.0` (per-localizer position
covariance behind `Uncertainty`, Radon refiner choice, public noise estimate,
Radon false-detection fixes), `1.7.0`, `1.7.1`, `2.0.0`, `2.1.0` and `2.1.1`, the
current version (`chess-corners-ml` is no longer released). One residual remains open — `CPP-05`, the vcpkg port, which carries
a real SHA512 but still targets `1.1.0` and has never been install-verified on
any platform. Everything under *Post-1.0 / future*
is `P2`/`P3`, off the release-critical path. The pre-release campaign on
`release/v1.0.0-prep` is folded into this
state.

## PERF — profiling & optimization  ·  M2  ·  [design](design/perf-profiling.md)

| ID | Pri | Status | Milestone | Deps | Task |
|----|-----|--------|-----------|------|------|
| PERF-13 | P3 | todo | — | PERF-12 | Optional further optimizations if profiling justifies: Radon angular sampling @up=2; NMS O(W·H) scan; rayon 2D tiling for ChESS; SIMD prefix-sum for Radon SAT. |
| PERF-15 | P2 | todo | 1.6.x | — | Re-measure the book's whole-pipeline tables (Part IX 9.8 ChESS, 9.8.1 Radon, incl. the 1920×1080 synthetic column and response-only rows) and the README snapshot on a quiet machine with the Criterion `chess_pipeline` / `radon_pipeline` benches under each feature set, and point the book's reproduce block at them. `tools/perf_bench.py` (broken: needed `config/config.json` and `testdata/*.png`) was removed with its `tools/trace/` helpers in `SOLID-07`; the reproduce block names the Criterion pipeline benches. A 1.6.0 attempt at load 3–7 gave inconsistent numbers (small frame slower than mid with `simd`, multiscale 30–140% slower than the 1.5.0 table, far above the measured `PERF-14` cost), so the tables were left as they were. |
| PERF-21 | P2 | todo | — | PERF-20 | Decide on `compute_row_range_simd`, which the default kernel beats on aarch64: measure both natively on x86-64 and remove the explicit kernel if it is dominated there too. The gated `chess_response` ids run with `--features simd`; the default kernel, whose speed depends on auto-vectorization, is gated only end to end through `levels`: gate its kernel ids as well. Also measure an npm build with `simd128` (response 4× faster under Node). |

## CPP — C++ bindings via vcpkg  ·  M5 (dep M3)  ·  [design](design/cpp-vcpkg-bindings.md)

| ID | Pri | Status | Milestone | Deps | Task |
|----|-----|--------|-----------|------|------|
| CPP-05 | P3 | in-progress | M5 | CPP-04 | Overlay vcpkg port (`ports/chess-corners/`). Manifest targets `1.1.0` (not yet bumped for `1.2.0`/`1.3.0`) with the real source-tarball SHA512, so it is installable. Still **never install-verified**: cross-platform `vcpkg install` (both linkages) and the registry PR remain open — see `ports/README.md`. |

## DEBT — design hardening before the freeze  ·  M6

| ID | Pri | Status | Milestone | Deps | Task |
|----|-----|--------|-----------|------|------|
| DEBT-06 | P2 | todo | — | — | Parked (post-1.0). py/wasm config duplication is largely inherent to PyO3 vs wasm-bindgen; a shared codegen layer isn't worth its complexity before 1.0. Revisit if a third binding or a schema change forces it. |
| DEBT-07 | P3 | todo | — | — | Parked (post-1.0, likely wontfix). Strategy-dispatch parallel `match` arms — only two variants and new detectors are out of scope, so refactoring dispatch now is YAGNI. |
| DEBT-08 | P3 | todo | — | — | Parked (optional). Splitting `detect/radon/response.rs` by variant can hurt shared-math readability; defer unless the file grows further. |

## SOLID — DRY / cohesion cleanup  ·  M2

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
| DOCS-07 | P3 | todo | — | — | AGENTS.md §6 ("default settings must reproduce existing behavior unless the user opts in") conflicts with CLAUDE.md's rule to drop strictly dominated alternatives; #83 made re-centred SaddlePoint the default by decision. Reconcile: a default may change when the old behaviour is dominated, with a CHANGELOG note (Codex review, #83). |

## UQ — accuracy-aware detection  ·  post-1.0  ·  [roadmap](ROADMAP.md#post-10-program-accuracy-aware-detection-uq-)

| ID | Pri | Status | Release | Deps | Task |
|----|-----|--------|---------|------|------|
| UQ-08 | P2 | todo | ongoing | UQ-05 | Realistic ground truth: calib-synth / etendue renders, and an end-to-end check that calibration-rs reaches σ̂₀ ≈ 1 with detector covariances. |
| UQ-11 | P3 | todo | 1.6.0+ | UQ-07 | Re-centred SaddlePoint is worse than the single fit on 5-px cells with 40–60° shear and blur ≥ 1.5 (60°, blur 2.5: 0.29 vs 0.19 px RMS; noise-free bias 0.21 → 0.26 at 40/200, 0.27 → 0.50 at 90/150). Non-convergence there already falls back to the single fit; the remaining loss is at converged corners whose true position is not a fixed point (weak signal, neighbouring corners in the window). No per-patch guard tested separates them from cell ≥ 8 corners (see `reference/refiner-accuracy.md`); remaining options: pick `radius: 1` from a cell-size estimate, or document the regime. |
| UQ-13 | P3 | todo | 1.6.0+ | UQ-03 | `estimate_noise_sigma_u8` over-reads on dense sharp rotated boards at high noise (cell 6, σ 8: +106% at 45°, +24% at 30°), which over-states the covariance (conservative). Find a structure statistic that separates this case, or decline there. |
| UQ-14 | P3 | todo | 1.6.0+ | UQ-09 | CenterOfMass returns `Accepted` at the integer seed when one pixel carries all positive response in its window (up to 100% of accepted truth-seeded corners at cell 5, blur 0). The result is a valid centroid but carries no subpixel information. The detector's `min_cluster_size` makes it rare there; decide whether a minimum-support criterion is worth it. |
| UQ-16 | P2 | todo | 1.6.0 | UQ-15 | Re-centre SaddlePoint with a 4-point Lagrange cubic resampler (reproduces cubics, so the resampling kernel's third moment is 0) instead of bilinear, which leaves 5–9 mpx noise-free error at 30–45° under a lens blur of 0.5–1 px. Prototype (16 cached integer-centred fits, derivative-weight Newton slope, covariance with 7×7 tap overlaps; checked against finite differences): end-to-end worst \|ln σ̂₀²\| on the lens-blur grid (σ ≥ 0.8) 1.06 → 0.23 at f = 0.002, every angle ≤ 1.3 mpx at lens σ 0.75–1.5. Costs: 2.5× per corner as prototyped (≈ 600 vs 240 ns; needs a perf pass, e.g. computing the 16 fits from shared separable row sums), predicted σ +4–6%, worse with ideally sharp optics (30°: σ̂₀² 1.1 → 3.2; 60° shear: 1.2 → 2.0 at σₙ 1). Once it lands, re-run the `UQ-15` floor minimax: the floor should shrink toward ~0.002–0.003 px, removing most of the grid-aligned under-confidence. Prototype prototype on branch `proto/uq-16-cubic-resampler` (not for merge). |
| UQ-30 | P2 | in-progress | ongoing | — | Absolute validation data with detector-separable truth: repeated captures (precision), a precision target on a stage or physically based renders. Absorbs `UQ-08`. Progress ([real-data-validation](reference/real-data-validation.md)): on a stereo ChArUco set, stage poses repeat only to ~0.1 mm (unusable as constraints); removing a smooth lens term and a 3-D per-corner target term (same for every localizer, repeatable across folds and cameras) leaves a remainder that resolves the ranking (SaddlePoint specific error ≤ 0.03 px/axis; 1.5.0 σ̂₀² ≈ 10 on it vs 910 raw); a per-view common error (~0.06 px/axis, defocus) remains. Harness `tools/refiner_robustness/real_validation/` takes any localizer's covariance. |
| UQ-31 | P3 | todo | 1.6.0 | — | WASM `rgba_to_gray` truncates instead of rounding (some gray levels low by one; noise estimate ~3% high). Changes `detectRgba` output. |
| UQ-32 | P3 | todo | — | UQ-25 | Noise estimate in SaddlePoint's slope band for correlated noise: a coarse-band estimator calibrates flat and sparse boards (±4%) but needs a noise anchor that is not the quietest windows (dense boards, clipped cells and real images read 5–100× high). |
| UQ-33 | P2 | todo | 1.6.0+ | — | Radon detects ~70% of the corners of the real stereo ChArUco set; the misses are the blurred corners (larger image radius, twice SaddlePoint's predicted σ), which ChESS finds ([real-data-validation](reference/real-data-validation.md)). Measure Radon's recall against blur on real and synthetic frames and find the stage that drops them (threshold, NMS, cluster size). |
| UQ-35 | P3 | todo | 1.6.0+ | UQ-21 | The coarse-to-fine frame threshold anchors on the strongest seeded peak, not the frame maximum; equal on the test images, but a frame whose strongest corner is not seeded keeps weaker peaks. |
| UQ-45 | P1 | todo | 1.7.0 | UQ-44 | Second real calibration dataset with different optics (another camera / lens, ideally a ChArUco or chessboard target with known flatness), run through `real_validation/` (`detect.py`, `calibrate.py`, `ablation.py`, `crossfloor.py`). Decide the floors on two rigs: refit, or make the floor depend on an observable (edge width, noise). |
| UQ-47 | P2 | todo | — | UQ-06 | RingFit axis accuracy on real images: on the stereo ChArUco set (cells 70–100 px) RingFit's axes are off by 2.9° median (p90 5.2°) against the board-predicted directions, DiskFit's own fit by 0.68°; DiskFit's lazy gate returns the RingFit result for 61% of those corners. No σ definition predicts the RingFit error (Spearman ≈ 0.03). Find the cause (ring radius 5 on large, sharp corners; fixed model sharpness β = 4; print artefacts at the corner) and whether the lazy gate should run the disk there ([orientation-sigma](reference/orientation-sigma.md)). |
| UQ-48 | P3 | todo | — | UQ-24 | SaddlePoint covariance under strong local shading: σ̂₀² is 1.1–2.2 at window radius 2 and 2.2–6.6 at radius 3 on the ±15% shading wave; it holds on boards and on the real set at both radii ([numbers](reference/uncertainty-model.md)). The illumination-asymmetry term tried before ranked real corners worse. Look for an observable that sees the gradient, or make the systematic term depend on the radius. |

## Post-1.0 / future (not blocking 1.0)

Carried-over and nice-to-have work, none on the 1.0 critical path. Together with
the scattered `P3` `todo` items above (`PERF-13`, `SOLID-02`, `SKILL-02/03`,
`DOCS-02..05`, `DEBT-06..08`), all deferred until after the 1.0 release.

| ID | Pri | Status | Deps | Task |
|----|-----|--------|------|------|
| ALGO-01 | P3 | todo | — | Adaptive per-corner refiner selection by local image context. |
| ALGO-04 | P2 | todo | ALGO-03 | Refiner window on small ChArUco squares: at 11 px squares the 5×5 SaddlePoint window reaches the marker border. Against full-resolution positions scaled down, the corners it accepts are off by 0.27 px RMS per axis (95th percentile 0.74 px), the center-of-mass positions of the ones it rejects by 0.15 px (0.46 px). Find a test that rejects such fits, or a smaller window for them. |
| ALGO-05 | P3 | todo | ALGO-03 | Coarse-to-fine detection loses corners near the image border that single-scale finds: the ring and suppression margin (7 px) applies on the coarse level, so nothing is seeded within about 14 px of the border at ½ and 28 px at ¼. Seed them from the next finer level, or search the border strip directly. |
| ALGO-06 | P3 | todo | ALGO-03 | The default `merge_radius` of 3 input pixels merges neighbouring corners on 3 px cells, which `upscale` can resolve (sharp recall .38, against .82 with `1.5`). Decide whether the default should depend on `upscale`. |
| PY-01 | P3 | todo | — | Python batch processing with `PyramidBuffers` reuse across frames. |
| RADON-04 | P3 | todo | ALGO-02 | Low-res ChArUco (4–6 px cells): try tuning Radon `ray_radius` with `upscale: Fixed(2)` to keep its 71–92% recall within 0.5 px at lower than its ~3.7× cost over default Radon. Untested. |
