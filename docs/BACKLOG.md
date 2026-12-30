# Backlog

Open tasks. [`ROADMAP.md`](ROADMAP.md) says which of them are next.

- Priority: `P1` is needed, `P2` is worth doing, `P3` is optional.
- When a task is closed, delete its row. If the result binds future work, add it to
  [`DECISIONS.md`](DECISIONS.md).
- IDs are never reused, because code and commits refer to them. Before you take a number, check
  it: `git log --oneline -S'UQ-49' -- docs`.

## Accuracy

| ID | Pri | Problem | Done when |
|---|---|---|---|
| UQ-30 | P3 | Real-data truth is limited: stage poses repeat to about 0.1 mm, and a common error of about 0.06 px per axis and view remains ([data](reference/real-data-validation.md)). | A set with repeated captures, a better target or physical renders separates detector error from it. |
| UQ-50 | P3 | SaddlePoint rejects strongly overexposed corners. On a rendered corner (blur σ 1) whose bright squares are at 1.5× full scale, `balanced` finds it at 11 of 18 rotations and center of mass at 18; at 1.8×, 3 and 10. | Clipped pixels are treated as missing in the refiner, or the book says to lower the exposure. |
| UQ-11 | P3 | Re-centring is worse than the single fit on 5 px squares with 40–60° shear and blur ≥ 1.5 (0.29 against 0.19 px RMS). No test on one patch separates these corners. | A cell-size cue picks radius 1, or the book states the limit. |
| UQ-14 | P3 | On 5 px squares without blur, center of mass can return the whole-pixel peak as an accepted corner, because one pixel holds all the positive response. Rare: `min_cluster_size` rejects most of them. | Such a corner is rejected, or the refiner's docs state the limit. |

## Detection

| ID | Pri | Problem | Done when |
|---|---|---|---|
| RADON-05 | P2 | The four summed-area tables of the Radon response take 25–48% of a single-threaded frame, up to 74% with `rayon`, and 78% of the buffers. Most of the time is the column table, which is filled column by column. Filled row by row it gives the same corners in 62–88% of the frame time, 35–73% with `rayon` ([findings](performance.md#findings-that-still-hold)). | The column table is filled row by row. Then running sums over one row replace the tables if they gain more, or are rejected with numbers. |
| ALGO-05 | P3 | With a pyramid, corners within about 14 px of the border at ½ and 28 px at ¼ are not seeded. | They are found, at no measurable cost for the frame. |
| ALGO-06 | P3 | The default `merge_radius` of 3 input px merges neighbours on 3 px squares, which `upscale` resolves (recall .38 against .82 at 1.5). | Decided whether the default follows `upscale`. |
| RADON-04 | P3 | On 4–6 px ChArUco squares upscaled Radon finds 71–92% within 0.5 px, at 3.7× the cost of default Radon. A smaller `ray_radius` is untested. | Measured; adopted or dropped. |

## API and bindings

| ID | Pri | Problem | Done when |
|---|---|---|---|
| API-14 | P2 | `detect_u8_roi` exists in Rust only. | Python, WASM and C/C++ have it, with full-image coordinates. |
| API-15 | P2 | Images with a row stride must be copied first; Python rejects a sliced array. | The facade and the bindings accept a stride. |
| CPP-09 | P3 | The detection report and the searched response map (`diagnostics` in Rust) are not in C. | `cc_detection_report` and its C++ wrapper return the counts, or C users do not need them. |
| CPP-08 | P2 | `cc_detect_u8` allocates the detector's buffers for every frame. | A reusable detector handle in C, with a C++ wrapper. |
| API-16 | P2 | 3.0: `threshold` is an absolute response for ChESS and a fraction for Radon, in one field. | Each strategy config has its own, in JSON and every binding. |
| API-17 | P2 | 3.0: remove what 2.2 deprecated: `chess_multiscale()` in every binding, WASM `ChessDetector.multiscale()`, `upscale_bilinear_u8`, `UpscaleBuffers`, `rescale_descriptors_to_input`; and what 2.3 deprecated: `radon_heatmap_u8`, `radon_heatmap_image`, the `chess_response*` and `radon_heatmap*` methods of the diagnostics in Rust, Python and WASM. | Removed, with a migration note. |
| API-18 | P2 | 3.0: remove the position covariance and the noise estimate. Whole files: core `uncertainty.rs`, `uncertainty_eval.rs`, `noise.rs`, `tests/noise_estimate.rs`; facade `config/uncertainty.rs`, `noise.rs`, `tests/position_covariance.rs`, `benches/noise_estimate.rs`; the Python and WASM `config/uncertainty.rs`, the Python test, `tests/covariance.cpp`; `reference/uncertainty-model.md` except its held-out test; in `tools/`: `render_uncertainty_overlays.py` (two other render scripts import its helpers), `ablation`, `crossfloor`, `export_uq24`, `fit_systematic`, `fit_floor`. Parts: the peak-fit covariance in `detect/radon/`, the covariance in both refiners, `ChessError::InvalidNoiseSigma`, the C fields (new ABI version), the uncertainty benches and their gate, the demo's uncertainty view, book §8.1–8.6 with four images (Part V shows one of them). About 6,400 lines in whole files and 1,100 in shared ones. `sensitivity` in `saddle_point.rs` stays: convergence uses it. | Removed, with a migration note. |
| CPP-05 | P3 | The vcpkg port packages 1.1.0 and was never installed ([port](releasing.md#vcpkg-port)). | Installed on three systems with both linkages at the current version. |
| PY-01 | P3 | Python has no batch call. `Detector` already keeps its buffers between frames. | A batch call beats a Python loop by a useful margin, or the row is dropped. |
| UQ-31 | P3 | WASM `rgba_to_gray` truncates; some gray levels are one too low. | It rounds, and the changelog says that `detectRgba` output changes. |

## Performance and code

| ID | Pri | Problem | Done when |
|---|---|---|---|
| PERF-21 | P2 | The nightly ChESS kernel is slower than the default one on Apple Silicon and probably on x86-64 (250 against 331 Mpix/s, but kernel against whole frame). The default kernel is gated only through `levels`. | Both kernels are measured on x86-64, the slower one is removed, the default is gated directly, and an npm build with `simd128` is measured. |
| SOLID-02 | P3 | The `Refiner` enum dispatch in `refine/mod.rs` repeats itself. | Simplified, or accepted. |
| DOCS-03 | P3 | No example shows how to use the `tracing` spans. | One example, linked from Part IX of the book. |
