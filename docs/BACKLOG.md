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
| UQ-45 | P1 | The covariance floors come from one stereo rig and do not transfer between its cameras. | A second real set with other optics went through `real_validation/`, and the floors are refitted or depend on something observable. |
| UQ-08 | P2 | Nobody has shown that detector covariances give σ̂₀ ≈ 1 in a real calibration-rs run. | An end-to-end run on rendered or real data reports σ̂₀ with and without them. |
| UQ-30 | P2 | Real-data truth is limited: stage poses repeat to about 0.1 mm, and a common error of about 0.06 px per axis and view remains ([data](reference/real-data-validation.md)). | A set with repeated captures, a better target or physical renders separates detector error from it. |
| UQ-33 | P2 | Radon finds about 70% of the corners of the real ChArUco set and misses the blurred ones, which ChESS finds. A lower threshold is not the fix: 0.08 instead of 0.28 finds .75 instead of .59, with six times as many detections. | The stage that drops them is known, and recall rises without more false corners. |
| UQ-47 | P2 | RingFit axes are off by 2.9° median (p90 5.2°) on real 70–100 px squares; DiskFit's own fit by 0.68°, but its gate returns RingFit for 61% of them ([data](reference/orientation-sigma.md)). | The cause is known (ring radius, fixed edge sharpness or print), and the default axes on that set are better. |
| ALGO-04 | P2 | At 11 px ChArUco squares the 5×5 SaddlePoint window reaches the marker border. Accepted corners are off by 0.27 px RMS per axis, the center of mass of rejected ones by 0.15 px. | Such fits are rejected or use a smaller window, with no loss on chessboards. |
| UQ-16 | P2 | Bilinear re-centring leaves 5–9 mpx of error at 30–45° under a lens blur of 0.5–1 px. A Lagrange cubic removes most of it at 2.5× the cost, but is worse for ideally sharp optics ([data](reference/refiner-accuracy.md#rotated-boards-and-image-formation)). Prototype: branch `proto/uq-16-cubic-resampler`. | Merged or rejected on whole-frame cost and real-data error; if merged, the floors are refitted. |
| UQ-11 | P3 | Re-centring is worse than the single fit on 5 px squares with 40–60° shear and blur ≥ 1.5 (0.29 against 0.19 px RMS). No test on one patch separates these corners. | A cell-size cue picks radius 1, or the book states the limit. |
| UQ-32 | P3 | No noise estimate for demosaiced or JPEG images. Waits for a user who cannot supply `NoiseLevel::Known`. | An estimate within 25% on real images of both kinds. |
| UQ-48 | P3 | Under ±15% local shading, SaddlePoint's σ̂₀² is 2.2–6.6 at radius 3 and 1.1–2.2 at radius 2. | σ̂₀² ≤ 2 at both, without ranking real corners worse. |
| UQ-14 | P3 | On 5 px squares without blur, center of mass can return the whole-pixel peak as an accepted corner, because one pixel holds all the positive response. Rare: `min_cluster_size` rejects most of them. | Such a corner is rejected, or the refiner's docs state the limit. |

## Detection

| ID | Pri | Problem | Done when |
|---|---|---|---|
| RADON-05 | P2 | The Radon response builds four summed-area tables, which cost memory and a pass. At the default 2× upsampling the ray sampling costs more, so measure first ([findings](performance.md#findings-that-still-hold)). | A version without tables is faster on whole frames, or the idea is rejected with numbers. |
| ALGO-05 | P3 | With a pyramid, corners within about 14 px of the border at ½ and 28 px at ¼ are not seeded. | They are found, at no measurable cost for the frame. |
| ALGO-06 | P3 | The default `merge_radius` of 3 input px merges neighbours on 3 px squares, which `upscale` resolves (recall .38 against .82 at 1.5). | Decided whether the default follows `upscale`. |
| RADON-04 | P3 | On 4–6 px ChArUco squares upscaled Radon finds 71–92% within 0.5 px, at 3.7× the cost of default Radon. A smaller `ray_radius` is untested. | Measured; adopted or dropped. |

## API and bindings

| ID | Pri | Problem | Done when |
|---|---|---|---|
| API-14 | P2 | `detect_u8_roi` exists in Rust only. | Python, WASM and C/C++ have it, with full-image coordinates. |
| API-15 | P2 | Images with a row stride must be copied first; Python rejects a sliced array. | The facade and the bindings accept a stride. |
| CPP-08 | P2 | `cc_detect_u8` allocates the detector's buffers for every frame. | A reusable detector handle in C, with a C++ wrapper. |
| API-16 | P2 | 3.0: `threshold` is an absolute response for ChESS and a fraction for Radon, in one field. | Each strategy config has its own, in JSON and every binding. |
| API-17 | P2 | 3.0: remove what 2.2 deprecated: `chess_multiscale()` in every binding, WASM `ChessDetector.multiscale()`, `upscale_bilinear_u8`, `UpscaleBuffers`, `rescale_descriptors_to_input`. | Removed, with a migration note. |
| CPP-05 | P3 | The vcpkg port packages 1.1.0 and was never installed ([port](releasing.md#vcpkg-port)). | Installed on three systems with both linkages at the current version. |
| PY-01 | P3 | Python has no batch call. `Detector` already keeps its buffers between frames. | A batch call beats a Python loop by a useful margin, or the row is dropped. |
| UQ-31 | P3 | WASM `rgba_to_gray` truncates; some gray levels are one too low. | It rounds, and the changelog says that `detectRgba` output changes. |

## Performance and code

| ID | Pri | Problem | Done when |
|---|---|---|---|
| PERF-21 | P2 | The nightly ChESS kernel is slower than the default one on Apple Silicon and probably on x86-64 (250 against 331 Mpix/s, but kernel against whole frame). The default kernel is gated only through `levels`. | Both kernels are measured on x86-64, the slower one is removed, the default is gated directly, and an npm build with `simd128` is measured. |
| PERF-13 | P3 | Radon ray sampling dominates at 2× upsampling. | A profile shows a gain worth the code, or the row is dropped. |
| SOLID-02 | P3 | The `Refiner` enum dispatch in `refine/mod.rs` repeats itself. | Simplified, or accepted. |
| DOCS-03 | P3 | No example shows how to use the `tracing` spans. | One example, linked from Part IX of the book. |
