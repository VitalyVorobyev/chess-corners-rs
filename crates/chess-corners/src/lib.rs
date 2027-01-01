#![warn(missing_docs)]
//! Ergonomic chessboard-corner detector over `chess-corners-core`.
//!
//! # Overview
//!
//! This crate is the high-level entry point. It finds corners with **ChESS**
//! (Chess-board Extraction by Subtraction and Summation), a dense
//! ring-difference response with non-maximum suppression and a
//! center-of-mass subpixel localizer.
//!
//! An optional image refiner ([`ImageRefiner`], set on
//! [`DetectorConfig::refiner`]) then places each corner on the input image.
//! Every preset but [`DetectorConfig::chess`] sets it.
//!
//! The [`Detector`] struct ties together the detector, the
//! orientation fit, and the multiscale / upscale scratch buffers
//! behind a single `detect` call. It returns subpixel
//! [`CornerDescriptor`] values in full-resolution input coordinates.
//! In most applications you start from one of three levels,
//! [`DetectorConfig::fast`], [`DetectorConfig::balanced`] (the default) or
//! [`DetectorConfig::thorough`], optionally tweak its fields, build a
//! [`Detector`], and call [`Detector::detect`]. [Which config do I
//! need?](https://vitalyvorobyev.github.io/chess-corners-rs/book/part-02-using-the-detector.html#21-which-config-do-i-need)
//! lists the common cases.
//!
//! A second detector, Radon, is deprecated; [Replacing the Radon
//! detector](https://vitalyvorobyev.github.io/chess-corners-rs/book/part-02-using-the-detector.html#213-replacing-the-radon-detector)
//! says what to use instead.
//!
//! Building a [`Detector`] once and calling [`Detector::detect`] in a
//! loop reuses the pyramid, response, and upscale scratch buffers
//! across frames — no per-frame allocation.
//!
//! # Quick start
//!
//! ## Using `image` (default)
//!
//! The default feature set includes integration with the `image`
//! crate. This example reads from disk and is marked `no_run`:
//!
//! ```no_run
//! use chess_corners::{Detector, DetectorConfig};
//! use image::ImageReader;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let img = ImageReader::open("board.png")?
//!     .decode()?
//!     .to_luma8();
//!
//! let mut detector = Detector::new(DetectorConfig::balanced())?;
//! let corners = detector.detect(&img)?;
//! println!("found {} corners", corners.len());
//!
//! for c in &corners {
//!     // `axes` is `None` when the orientation fit was skipped
//!     // (see `DetectorConfig::without_orientation`).
//!     if let Some(axes) = c.axes {
//!         println!(
//!             "corner at ({:.2}, {:.2}), response {:.1}, axes [{:.2}, {:.2}] rad",
//!             c.x, c.y, c.response, axes[0].angle, axes[1].angle,
//!         );
//!     }
//! }
//! # Ok(()) }
//! ```
//!
//! ## Raw grayscale buffer
//!
//! If you already have an 8-bit grayscale buffer, call
//! [`Detector::detect_u8`]:
//!
//! ```
//! use chess_corners::{Detector, DetectorConfig};
//!
//! // 8×8 black/white checkerboard of 16-pixel squares (128×128).
//! let mut img = vec![0u8; 128 * 128];
//! for y in 0..128 {
//!     for x in 0..128 {
//!         if ((x / 16) + (y / 16)) % 2 == 0 {
//!             img[y * 128 + x] = 255;
//!         }
//!     }
//! }
//!
//! let mut detector = Detector::new(DetectorConfig::default())?;
//! let corners = detector.detect_u8(&img, 128, 128)?;
//! assert!(!corners.is_empty());
//! # Ok::<(), chess_corners::ChessError>(())
//! ```
//!
//! ## Python and JavaScript bindings
//!
//! The workspace also ships bindings that wrap this facade:
//!
//! - `crates/chess-corners-py` (PyO3 / maturin) exposes a
//!   `chess_corners.Detector` class whose `detect(image)` method
//!   accepts a 2D `uint8` NumPy array and returns a `Detections`
//!   structure-of-arrays object with named fields: `.xy` (`(N, 2)`
//!   float32), `.response` (`(N,)` float32), `.angles` (`(N, 2)`
//!   float32, or `None` when orientation is disabled) and `.fit_std_errors`
//!   (`(N, 2)` float32, or `None` when orientation is disabled). See its
//!   README for usage and configuration details.
//! - `crates/chess-corners-wasm` (wasm-bindgen / wasm-pack) exposes
//!   the same surface to JavaScript / TypeScript via the
//!   `@vitavision/chess-corners` npm package.
//!
//! # Configuration
//!
//! Start from a preset and change what your images need: the acceptance
//! [`threshold`](DetectorConfig::threshold), the factor of
//! [`upscale`](DetectorConfig::upscale), the
//! [`refiner`](DetectorConfig::refiner) and its radius, and the
//! [`orientation_method`](DetectorConfig::orientation_method). To drive the
//! stages yourself, lower a config with [`DetectorConfig::chess_params`] and
//! call the stage functions of the `chess-corners-core` crate, which you add
//! as a dependency of your own.
//!
//! When corners are missing or there are too many,
//! [`Detector::diagnostics`] reports what each stage of a detection
//! dropped and returns the response map it searched. The
//! [`diagnostics`] module carries a weaker stability promise than the
//! facade root. For deeper internals (ring offsets, SAT views, scalar
//! reference paths) depend on `chess-corners-core` directly.
//!
//! # Features
//!
//! - `image` *(default)* – enables [`Detector::detect`] and
//!   `image::GrayImage` integration.
//! - `rayon` – parallelizes response computation over image rows, the
//!   refinement of large corner sets, and the multiscale per-seed
//!   refinement.
//! - `simd` – explicit portable-SIMD response kernels (requires a nightly
//!   compiler). Without it the compiler already vectorizes the ChESS
//!   response, so measure before switching toolchains for it.
//! - `par_pyramid` – together with `rayon`, builds the pyramid of images
//!   above about 4 megapixels in parallel.
//! - `tracing` – emits structured spans for multiscale detection,
//!   suitable for use with `tracing-subscriber` or JSON tracing from
//!   the CLI.
//! - `cli` – builds the `chess-corners` binary shipped with this
//!   crate; it is not required when using the library as a
//!   dependency.
//!
//! The library API is stable across feature combinations; features
//! only affect performance and observability, not numerical results.
//!
//! # Minimum supported Rust version
//!
//! The default (stable) build requires Rust **1.91** or newer, as
//! declared by `rust-version` in `Cargo.toml`. The optional `simd`
//! feature uses `portable_simd` and therefore requires a **nightly**
//! toolchain; every other feature builds on stable.
//!
//! # References
//!
//! - Bennett, Lasenby. *ChESS: A Fast and Accurate Chessboard Corner
//!   Detector*. CVIU 2014.
//! - Duda, Frese. *Accurate Detection and Localization of Checkerboard
//!   Corners for Calibration*. BMVC 2018.

mod config;
mod deprecated;
mod detector;
pub mod diagnostics;
mod error;
mod multiscale;
mod radon;
mod roi;
mod upscale;

// The crate root surfaces the stable facade: the detector, its
// configuration and result types, and errors. Diagnostic outputs are reachable via [`diagnostics`];
// the pipeline stages and deeper internals via a direct `chess-corners-core` dependency.
pub use crate::config::{
    ChessConfig, DetectionStrategy, DetectorConfig, ImageRefiner, MultiscaleConfig, OnRefinerReject,
};
pub use crate::error::ChessError;

// For the Python binding, which reads the config tree itself.
#[doc(hidden)]
pub use crate::config::removed_key_note;

// Optional pre-pipeline integer upscaling, applied by [`Detector`].
pub use crate::upscale::{UpscaleConfig, UpscaleError};
pub use chess_corners_core::{
    AxisEstimate, CornerDescriptor, OrientationMethod, Roi, SaddlePointConfig,
};

// Primary detector entry point.
pub use crate::detector::Detector;

// Re-exporting a deprecated item counts as using it.
#[allow(deprecated)]
pub use crate::{
    config::{ChessRing, DetectionParams, RadonConfig},
    deprecated::{rescale_descriptors_to_input, upscale_bilinear_u8, UpscaleBuffers},
};
#[allow(deprecated)]
pub use chess_corners_core::{CenterOfMassConfig, PeakFitMode};
