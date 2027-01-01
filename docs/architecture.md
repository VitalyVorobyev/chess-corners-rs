# Architecture

Which crate and file does what, and in which pixel frame. The reasons are in
[`DECISIONS.md`](DECISIONS.md); the formulas are in the [book](../book/src/).

## Crates

```
chess-corners-py   chess-corners-wasm   chess-corners-capi      unpublished; each wraps the facade
                          |
                    chess-corners                               config, search scales, CLI
                     |          |
     chess-corners-core    box-image-pyramid                    neither depends on the other
```

- The facade is the crate for users. The root of `chess-corners-core`, one function per stage, is
  covered by semver too. Its hidden module `internal` is not: only the facade, tests and benches
  use it, and the facade depends on one exact version of core.
- `box-image-pyramid` knows nothing about chessboards and is usable alone.
- `chess-corners-testutil` (test images) has no dependencies and appears only in
  `[dev-dependencies]`. `xtask` writes the JSON schema.
- `simd` needs nightly; everything else builds on the MSRV in `Cargo.toml`.

## Where configuration is lowered

`DetectorConfig` is the only config users see. `chess-corners/src/multiscale.rs` lowers it to
the core detector and refiners, once per frame. `DetectorConfig::validate`, called by
`Detector::new` and `set_config`, checks what the types still allow: the threshold and the
refiner's radius.

What is not a setting is a constant beside the code that uses it: the suppression radius and the
cluster size in `detect/chess/detect.rs`, the ring in `detect/chess/ring.rs`, the refiner's limits
in `refine/saddle_point.rs`, the merge distance in `detect/merge.rs`, and in `multiscale.rs` the
smallest half-resolution level and the search window.

A new field goes through these, then into Python (with its `.pyi`), WASM, C (`cc_config`),
the C++ header and the JSON schema.

## Pipeline

`detect/`, `refine/` and `orientation/` are in `crates/chess-corners-core/src/`;
`multiscale.rs` and `upscale.rs` in `crates/chess-corners/src/`.

| Stage | Code | Reads |
|---|---|---|
| 1. Upscale, from the scale `Double` on | `upscale.rs` | input |
| 2. Half-resolution level, at the scale `Half` | `box-image-pyramid/src/pyramid.rs` | working image |
| 3. Response | `detect/chess/response.rs` | working image or its half |
| 4. Threshold, suppression, cluster size | `detect/chess/detect.rs` | response map |
| 5. The detector's own localizer | `refine/center_of_mass.rs` | response map |
| 6. Image refiner, optional | `refine/saddle_point.rs` | **input** |
| 7. Merge duplicates | `detect/merge.rs` | corner positions |
| 8. Axes and descriptor | `orientation/` | working image |

The working image is the enlarged copy, or the input at the scales `Half` and `Full`.

At the scale `Half`, stages 3–5 run on the half-resolution level to find seeds, and then in a
window around each seed in the input. An image too small to halve is searched as at `Full`.

What the code does not make obvious:

- `Detector::diagnostics()` runs this same pipeline and counts what each stage drops.
  A stage that drops corners adds its count to `SearchReport`; `tests/diagnostics.rs`
  checks that the counts add up to the number of corners.
- A corner that SaddlePoint rejects is dropped, unless `on_reject` keeps the
  center of mass.
- DiskFit solves twice, on a disk of 5.5 px and on one of 8 px. It keeps the second result
  unless the residual shows that the larger disk reaches other corners.
- `detect_u8_roi` runs all stages on a crop with a margin that covers what they read
  (`roi.rs`), so it returns the corners of the whole image. With a half-resolution
  level the crop starts on an even pixel, and it has such a level when the whole image has one. A stage that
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
| Results, merge distance, SaddlePoint radius and its limit | input pixels |
| ChESS ring and suppression radii, smallest level, search window | working image or level |

So the scale `Double` halves the ring's footprint on the board but not the refiner window's.

## Tests and benches by stage

| Stage | Bench | Test that pins the result |
|---|---|---|
| Pyramid | `box-image-pyramid`: `pyramid_perf` | unit tests in the crate |
| ChESS response, suppression | core: `chess_response`, `nms_scaling` | unit tests in `response.rs` |
| Localizers | core: `refiners` | `tests/on_reject.rs` |
| Orientation | core: `descriptor_fit` | `tests/orientation_slot_parity.rs` |
| Upscale | facade: `levels` (`thorough`) | `tests/upscale_pipeline.rs` |
| Whole frame | facade: `levels`, `chess_pipeline` | `tests/level_contract.rs`, `snapshot_regression.rs`, `determinism.rs` |

`level_contract.rs` is the accuracy gate: recall, RMS error and false corners of each level
on boards with exactly known corners.
