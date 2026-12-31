# Architecture

Which crate and file does what, and in which pixel frame. The reasons are in
[`DECISIONS.md`](DECISIONS.md); the formulas are in the [book](../book/src/).

## Crates

```
chess-corners-py   chess-corners-wasm   chess-corners-capi      unpublished; each wraps the facade
                          |
                    chess-corners                               config, pyramid, upscaling, CLI
                     |          |
     chess-corners-core    box-image-pyramid                    neither depends on the other
```

- The facade is the crate for users. The public root of `chess-corners-core` is also
  covered by semver.
- `box-image-pyramid` knows nothing about chessboards and is usable alone.
- `chess-corners-testutil` (test images) has no dependencies and appears only in
  `[dev-dependencies]`. `xtask` writes the JSON schema.
- `simd` needs nightly; everything else builds on the MSRV in `Cargo.toml`.

## Where configuration is lowered

`DetectorConfig` is the only config users see. Each conversion exists once:

| From | To | Place |
|---|---|---|
| strategy | detector type, core params, border and ring | `dispatch_strategy` in `chess-corners/src/multiscale.rs` |
| `refiner` | core refiner | `core_image_refiner`, same file |
| other fields | `ChessParams`, `RadonDetectorParams` | `chess_params()` and `radon_detector_params()` in `config/detection.rs` |
| any field | range check | `DetectorConfig::validate`, called by `Detector::new` and `set_config` |

A new field goes through these, then into Python (with its `.pyi`), WASM, C (`cc_config`),
the C++ header and the JSON schema.

## Pipeline

`detect/`, `refine/`, `orientation/`, `noise.rs` and `uncertainty.rs` are in
`crates/chess-corners-core/src/`; `multiscale.rs` and `upscale.rs` in
`crates/chess-corners/src/`.

| Stage | Code | Reads |
|---|---|---|
| 1. Upscale, optional | `upscale.rs` | input |
| 2. Pyramid, optional | `box-image-pyramid/src/pyramid.rs` | working image |
| 3. Response | `detect/chess/response.rs`, `detect/radon/response.rs` | working image or a level |
| 4. Threshold, suppression, cluster size; Radon adds a saddle test | `detect/{chess,radon}/detect.rs` | response map |
| 5. The detector's own localizer | `refine/center_of_mass.rs`; the peak fit in `detect/radon/` | response map |
| 6. Image refiner, optional | `refine/saddle_point.rs` | **input** |
| 7. Merge duplicates | `detect/merge.rs` | corner positions |
| 8. Noise level and covariance, optional, deprecated | `noise.rs`, `uncertainty.rs` | **input** |
| 9. Axes and descriptor | `orientation/` | working image |

The working image is the upscaled copy, or the input when `upscale` is off.

With a pyramid, stages 3–5 run on the smallest level to find seeds. They then run in a
window around each seed in the working image; the levels between are not searched. When the
image is too small to halve, detection is single-scale.

What the code does not make obvious:

- `Detector::diagnostics()` runs this same pipeline and counts what each stage drops.
  A stage that drops corners adds its count to `SearchReport`; `tests/diagnostics.rs`
  checks that the counts add up to the number of corners.
- A corner that SaddlePoint rejects is dropped with ChESS, unless `on_reject` keeps the
  center of mass. Radon always keeps its peak fit.
- The Radon threshold is a fraction of the strongest peak. Windows are searched
  separately, so `retain_frame_peaks` applies it again over all of them.
- DiskFit solves twice, on a disk of 5.5 px and on one of 8 px. It keeps the second result
  unless the residual shows that the larger disk reaches other corners.
- `detect_u8_roi` runs all stages on a crop with a margin that covers what they read
  (`roi.rs`), so it returns the corners of the whole image. The crop starts on a multiple of
  the coarsest pyramid pixel and keeps the whole image's number of levels. A stage that
  reads farther has to widen the margin; `tests/roi.rs` compares the two.

## Coordinate frames

Integer coordinates are pixel centres, in every frame. A scale change therefore needs the
half-pixel shift, which `FrameMap` (`frame.rs`) applies:

```
fine = (coarse + 0.5) * scale - 0.5
```

Use it for every new mapping; a plain multiplication is wrong by up to half a pixel. To draw
a corner on a canvas whose origin is the edge of the first pixel, add 0.5.

| Value | Frame |
|---|---|
| Results, `merge_radius`, SaddlePoint radius and `max_offset`, covariance | input pixels |
| ChESS ring and suppression radii, pyramid `min_size` and `refinement_radius` | working image or level |
| Radon radii | working image or level, times `image_upsample` |

The Radon detector is deprecated.

Two consequences. `upscale` halves the ring's footprint on the board but not the refiner
window's. And Radon has a second, internal upsampling, independent of `upscale`.

## Tests and benches by stage

| Stage | Bench | Test that pins the result |
|---|---|---|
| Pyramid | `box-image-pyramid`: `pyramid_perf` | unit tests in the crate |
| ChESS response, suppression | core: `chess_response`, `nms_scaling` | unit tests in `response.rs` |
| Radon response | core: `radon_response` | `tests/radon_pipeline.rs` |
| Localizers, covariance | core: `refiners` | `tests/position_covariance.rs`, `on_refiner_reject.rs` |
| Orientation | core: `descriptor_fit` | `tests/orientation_slot_parity.rs` |
| Upscale, noise | facade: `upscale`, `noise_estimate` | `tests/upscale_pipeline.rs` |
| Whole frame | facade: `levels`, `chess_pipeline`, `radon_pipeline` | `tests/level_contract.rs`, `snapshot_regression.rs`, `determinism.rs` |

`level_contract.rs` is the accuracy gate: recall, RMS error and false corners of each level
on boards with exactly known corners.
