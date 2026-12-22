# Roadmap

What is happening now, next and later. IDs such as `UQ-33` are rows of
[`BACKLOG.md`](BACKLOG.md); closed ones are in
[`BACKLOG-ARCHIVE.md`](BACKLOG-ARCHIVE.md), with the milestones `M1`–`M6` that
led to 1.0. What shipped in each release is in the
[changelog](../CHANGELOG.md).

The released version is 2.1.1. Fixes for 1.x go to the `release/1.7` branch.

## Now: 2.2.0

Good results from the default configuration, and one choice to make between
speed and small squares.

- **Three levels**, `fast`, `balanced` and `thorough`, in every binding and the
  CLI. `balanced` is the default (`API-13`).
- **No silent empty results.** A config that can only fail or find nothing is an
  error, and an image too small for the pyramid is searched at full resolution.
- **Refinement on the input image**, also with `upscale`, and fewer corners lost
  on the multiscale path (`ALGO-03`, `UQ-34`). The Radon presets refine too
  (`UQ-22`).
- **A faster ChESS kernel on stable Rust**: frames take a third to a seventh of
  the time, with the same corners (`PERF-20`).
- **One benchmark** for the speed and accuracy of the same configurations
  (`PERF-19`).
- **A guide to [choosing a level](../book/src/part-02-using-the-detector.md#21-choosing-a-level)**,
  the one place that gives this advice.

All of it is implemented. Before the tag, the run times in the README, Part IX
and the performance page have to be measured on an idle machine (`PERF-15`).

## Next: 2.3

| Item | Task |
|---|---|
| Detection in a region of interest from Python, WASM and C (Rust has it) | `API-14` |
| A C detector handle that keeps its buffers between frames | `CPP-08` |
| Images with a row stride, without a copy | `API-15` |
| Radon without summed-area tables | `RADON-05` |
| Radon's recall on blurred corners, and its threshold relative to the strongest corner of the frame | `UQ-33` |
| RingFit's axis error of about 3° on real images | `UQ-47` |
| A refiner window that fits small ChArUco squares | `ALGO-04` |

## Later: 3.0

Breaking changes, collected here so that they land together. No date is set.

- The threshold moves into each strategy's config, so that a ChESS threshold
  cannot reach Radon (`API-16`).
- The items deprecated in 2.2 go: `chess_multiscale`, `upscale_bilinear_u8`,
  `UpscaleBuffers`, `rescale_descriptors_to_input` and WASM
  `ChessDetector.multiscale()` (`API-17`).

Everything else open in the backlog has no release yet. That includes the vcpkg
port, which targets 1.1.0 and has never been install-tested (`CPP-05`).

## Parked

<a id="post-10-program-accuracy-aware-detection-uq-"></a>

**Uncertainty research** (`UQ-13`, `UQ-16`, `UQ-32`). On the real calibration
set, weighting by the covariance brought no benefit over uniform weighting: no
variant lowered the held-out error by the 0.5% set in advance, and some raised
it ([measurements](reference/uncertainty-model.md#end-to-end-calibration-uq-38)).
Covariances stay available and off by default. A second real dataset
(`UQ-45`) or an end-to-end check in calibration-rs (`UQ-08`) could reopen this.
The program's goals, history and known gaps are in the
[archive](BACKLOG-ARCHIVE.md#post-10-program-accuracy-aware-detection-uq-).

**Two edge cases.** `UQ-14` is rare in the detector; `UQ-35` changes nothing on
the test images.

## Not planned

- **An automatic level picker, or a level stored in the config.** A level is a
  constructor that returns an ordinary config; nothing remembers which one it
  was.
- **A lower Radon threshold.** At 0.08 instead of 0.28 it finds .75 instead of
  .59 of the corners on the real set at full resolution, for 6 times as many
  detections. `UQ-33` looks for a better rule.
- **`rayon` in the published wheels**, until whole frames are measured
  again: the ChESS kernel is now about 10× faster on one thread.
- **Stable-Rust SIMD crates.** None matched the nightly `std::simd` path without
  losing speed or exactness (`PERF-11`).
- **New detector algorithms, board fitting and calibration.** The last two
  belong to downstream libraries.
