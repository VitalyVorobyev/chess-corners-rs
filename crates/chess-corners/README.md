# chess-corners

Ergonomic chessboard corner detector on top of `chess-corners-core`.

This crate is the public Rust API:

- `DetectorConfig` with presets for the size of your squares, a single numeric
  `threshold`, an optional image refiner (`ImageRefiner`) and optional upscaling
  (`UpscaleConfig`)
- single-scale and coarse-to-fine multiscale detection through a single
  `Detector` struct that reuses pyramid and scratch buffers across
  frames
- optional `image::GrayImage` helpers
- optional CLI binary

`chess-corners-core` and `box-image-pyramid` remain available as
lower-level sharp tools, but `chess-corners` is the intended
compatibility boundary.

## Quick start

```rust
use chess_corners::{Detector, DetectorConfig};
use image::ImageReader;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let img = ImageReader::open("board.png")?.decode()?.to_luma8();

    let mut detector = Detector::new(DetectorConfig::balanced())?;
    let corners = detector.detect(&img)?;
    println!("found {} corners", corners.len());
    Ok(())
}
```

`Detector` owns the pyramid and upscale scratch buffers, so calling
`detector.detect(&img)` repeatedly on successive frames does not
re-allocate.

## Presets

[Which config do I need?](https://vitalyvorobyev.github.io/chess-corners-rs/book/part-02-using-the-detector.html#21-which-config-do-i-need)
lists the common cases with one line of code each.

- `DetectorConfig::fast()`, `balanced()` (the default) and `thorough()` are the
  ChESS detector at three levels, for chessboard squares of 14, 7 and 5 px and
  more, and ChArUco squares of 80, 40 and 20 px and more. PuzzleBoard squares
  below 20 px need `thorough()`.
- `DetectorConfig::chess()` is ChESS at full resolution without an image
  refiner. Every other preset refines the corners with the saddle-point fit.
- `DetectorConfig::radon()` and `DetectorConfig::radon_multiscale()` are deprecated.
  [Replacing the Radon detector](https://vitalyvorobyev.github.io/chess-corners-rs/book/part-02-using-the-detector.html#213-replacing-the-radon-detector)
  says what to use instead.

## Public config shape

Start from a preset and change what your images need:

```rust
use chess_corners::DetectorConfig;

let cfg = DetectorConfig::balanced()
    .with_threshold(100.0) // absolute response floor
    .without_orientation();
```

The
[configuration reference](https://vitalyvorobyev.github.io/chess-corners-rs/book/part-02-using-the-detector.html#22-configuration-reference)
gives the unit of every field and says which ones to leave alone.

`MultiscaleConfig`, `UpscaleConfig` and `ImageRefiner` use the same
enum-with-payload shape, so the JSON and binding surface stays uniform.

`Detector::new` and `Detector::set_config` reject values that make no
sense, such as a negative threshold; `DetectorConfig::validate` runs
the same check on its own.

## Descriptor output

Each detection is a `CornerDescriptor` with:

- `x`, `y` — subpixel position.
- `response` — raw unnormalized detector response (the ChESS paper's
  score).
- `axes` — `Some([axis0, axis1])` carries the two local grid axes, each
  with `fit_std_error`: the residual-based least-squares standard error of
  the axis fit in radians, `√([(JᵀJ)⁻¹]θθ · SSR / (N − 4))` over the ring
  samples (`RingFit`) or disk pixels (`DiskFit`). It is a fit-quality
  score for ranking and gating (larger means a less reliable axis), not a
  calibrated error bound. Axes are not assumed
  orthogonal; `axis0.angle ∈ [0, π)` and `axis1.angle ∈
  (axis0.angle, axis0.angle + π)`, with the CCW arc between them
  spanning a dark sector. It is `None` when the orientation fit is
  disabled.

The orientation fit is the dominant per-corner cost. If a downstream
stage recovers board geometry from corner positions alone, disable it
with `DetectorConfig::without_orientation()`: detection still runs and
every descriptor's `axes` comes back `None`.

## Subpixel localization

The detector places its corners at the center of mass of its response
map. An image refiner (`DetectorConfig::refiner`) places them more accurately
on the image. Every preset but `chess()` sets the saddle-point one, and
`without_refiner()` removes it. Its setting is the radius of its window:

```rust
use chess_corners::{DetectorConfig, ImageRefiner, SaddlePointConfig};

// `SaddlePointConfig` is `#[non_exhaustive]`: start from `Default` and
// set the fields you need.
let mut saddle = SaddlePointConfig::default();
saddle.radius = 5; // for defocused images
let cfg = DetectorConfig::balanced().with_refiner(ImageRefiner::SaddlePoint(saddle));
```

The image refiner replaces the center of mass, starts from the
integer peak and drops a corner it rejects, unless
`ChessConfig::on_refiner_reject` is `OnRefinerReject::KeepCenterOfMass`,
which gives the corners it rejects or does not converge on their
center-of-mass position.

## CLI config shape

The CLI config holds application fields (`image`, `output_json`,
`output_png`, `log_level`) at the top level and a `DetectorConfig`
under `detector`. An unknown key at either level is an error that
names it. Without a `detector` block, `--level fast|balanced|thorough`
selects the configuration (the default is `balanced`); with one, `--level` is
an error. The other flags override single settings. `--report` prints how
many corner candidates there were and how many each stage dropped. The CLI reads PNG,
JPEG, TIFF, BMP, WebP and GIF input images.

See:

- `config/chess_algorithm_config_example.json` for a `DetectorConfig`
  on its own. An omitted key takes its value from `balanced()`.
- `config/chess_cli_config_example.json` for a complete CLI runner
  input (I/O fields + `detector`).

## Examples

- Single-scale: `cargo run -p chess-corners --example single_scale_image -- testimages/mid.png`
- Multiscale: `cargo run -p chess-corners --example multiscale_image -- testimages/large.png`

## Feature flags

- `image` (default): `image::GrayImage` integration, no image-format codecs
- `rayon`: parallel response/refinement
- `simd`: explicit `std::simd` response kernels (nightly only); the ChESS response is vectorized without it
- `par_pyramid`: with `rayon`, parallel pyramid construction for images above about 4 megapixels
- `tracing`: structured spans
- `cli`: build the `chess-corners` binary

`image` only wires up in-memory buffer types (`GrayImage`,
`ImageBuffer`, `Luma`) — it enables no image-format codec, so this
crate never decodes or encodes a file itself. If your code calls
`image::open` or `ImageReader::decode`, declare the formats you need
on your own `image` dependency:

```toml
image = { version = "0.25", features = ["png", "jpeg"] }
```

The stable scalar/autovectorized build is the supported, portable
baseline — correct and fast enough for typical use. It requires Rust
**1.91** or newer (`rust-version` in `Cargo.toml`). The `simd` feature
uses `std::simd` and is the only feature that needs a nightly
toolchain; every other feature builds on stable.
