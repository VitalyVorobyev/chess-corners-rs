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
| UQ-50 | P3 | SaddlePoint rejects strongly overexposed corners. On a rendered corner (blur σ 1) whose bright squares are at 1.5× full scale, `balanced` finds it at 11 of 18 rotations and center of mass at 18; at 1.8×, 3 and 10. | Clipped pixels are treated as missing in the refiner, or the book says to lower the exposure. |
| UQ-14 | P3 | On 5 px squares without blur, center of mass can return the whole-pixel peak as an accepted corner, because one pixel holds all the positive response. Rare: the minimum of two positive neighbours rejects most of them. | Such a corner is rejected, or the refiner's docs state the limit. |

## Detection

| ID | Pri | Problem | Done when |
|---|---|---|---|
| ALGO-05 | P3 | At the scale `Half`, corners within about 14 px of the border are not seeded. Searching strips along the border at full resolution would gain `fast()` 0.6–2.9 points of recall on real images (a private measurement, not in the [report](reference/real-benchmark.md)). | They are found, at no measurable cost for the frame. |

## API and bindings

| ID | Pri | Problem | Done when |
|---|---|---|---|
| API-15 | P2 | Images with a row stride are copied first: by the caller in Rust and Python, which rejects a sliced array, and by the detector handle in C, which copies all rows even for a small ROI (1920×1080, ROI of 100 px: 56 instead of 24 µs). | The facade and the bindings accept a stride without a copy. |
| CPP-09 | P3 | The detection report and the searched response map (`diagnostics` in Rust) are not in C. | `cc_detection_report` and its C++ wrapper return the counts, or C users do not need them. |
| PY-01 | P3 | Python has no batch call. `Detector` already keeps its buffers between frames. | A batch call beats a Python loop by a useful margin, or the row is dropped. |
| UQ-31 | P3 | WASM `rgba_to_gray` truncates; some gray levels are one too low. | It rounds, and the changelog says that `detectRgba` output changes. |

## Performance and code

| ID | Pri | Problem | Done when |
|---|---|---|---|
| PERF-21 | P2 | The nightly ChESS kernel is slower than the default one on Apple Silicon and probably on x86-64 (250 against 331 Mpix/s, but kernel against whole frame). The default kernel is gated only through `levels`. | Both kernels are measured on x86-64, the slower one is removed, the default is gated directly, and an npm build with `simd128` is measured. |
| PERF-25 | P2 | `par_pyramid` does nothing without `rayon`. Folding it into `rayon` is no way out: on a busy M4 Pro the threaded half level of a 12-megapixel image took 1 to 25 ms and one thread 0.2 ms, in a frame of 14 ms when less busy. On x86-64 threads save at most 0.25 ms. | Before 3.0: the threads and both features of the pyramid are removed, or a whole frame shows a gain. |
| SOLID-02 | P3 | The `Refiner` enum dispatch in `refine/mod.rs` repeats itself. | Simplified, or accepted. |
| DOCS-03 | P3 | No example shows how to use the `tracing` spans. | One example, linked from Part IX of the book. |
