#![warn(missing_docs)]
//! Minimal image pyramid using 2x box-filter downsampling.
//!
//! This crate provides a simple, efficient image pyramid for u8 grayscale
//! images. Each level is produced by a 2x2 box-filter downsample (averaging
//! four pixels into one). It is designed for real-time pipelines where you
//! need coarse-to-fine processing without pulling in a full image processing
//! library.
//!
//! # Key features
//!
//! - **Reusable buffers**: construct a [`PyramidBuffers`] once and reuse it
//!   across frames to avoid repeated allocations.
//! - **Fast on stable Rust**: one plain loop that the compiler vectorizes.
//! - **Optional threads**: with the features `rayon` and `par_pyramid` together,
//!   levels of a million pixels or more are computed in parallel. Only images
//!   above about 4 megapixels have such a level.
//!
//! The feature `simd` has no effect and will be removed in 3.0.
//!
//! # Aliasing
//!
//! Level `L` is the average over blocks of 2^L x 2^L base pixels, apart from
//! rounding to whole gray levels at each step. Such an average weakens fine
//! detail but does not remove it, and what is left shows up as a coarser
//! pattern. For example, stripes at 3/8 cycle per pixel appear in level 1 as
//! stripes at 1/8 cycle per input pixel, with 0.38 of their amplitude (-8 dB).
//! If fine periodic texture must be suppressed, use a resampling crate with a
//! wider kernel.
//!
//! # Example
//!
//! ```
//! use box_image_pyramid::{ImageView, PyramidParams, PyramidBuffers, build_pyramid};
//!
//! let pixels = vec![128u8; 256 * 256];
//! let base = ImageView::new(256, 256, &pixels).unwrap();
//!
//! let mut params = PyramidParams::default();
//! params.num_levels = 3;
//! params.min_size = 32;
//! let mut buffers = PyramidBuffers::new();
//! let pyramid = build_pyramid(base, &params, &mut buffers);
//!
//! assert_eq!(pyramid.levels.len(), 3);
//! assert_eq!(pyramid.levels[0].img.width, 256);
//! assert_eq!(pyramid.levels[1].img.width, 128);
//! assert_eq!(pyramid.levels[2].img.width, 64);
//! ```

mod imageview;
mod pyramid;

pub use imageview::{ImageBuffer, ImageView};
pub use pyramid::{build_pyramid, Pyramid, PyramidBuffers, PyramidLevel, PyramidParams};
