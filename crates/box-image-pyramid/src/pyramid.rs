//! Image pyramid construction using fixed 2x box-filter downsampling.
//!
//! The API is allocation-friendly: construct a [`PyramidBuffers`] once, then
//! reuse it to build pyramids for successive frames without re-allocating
//! intermediate levels.

use crate::imageview::{ImageBuffer, ImageView};
#[cfg(feature = "tracing")]
use tracing::instrument;

/// Reusable backing storage for pyramid construction.
///
/// Typically you construct a [`PyramidBuffers`] once (for example with
/// [`PyramidBuffers::with_capacity`]) and reuse it across frames by
/// passing a mutable reference into [`build_pyramid`]. The internal level
/// buffers are resized on demand to match the requested pyramid shape. They
/// keep their memory when a frame gets smaller, so frames of alternating
/// sizes do not allocate either.
#[derive(Debug, Default)]
pub struct PyramidBuffers {
    levels: Vec<ImageBuffer>,
}

impl PyramidBuffers {
    /// Create an empty buffer set.
    pub fn new() -> Self {
        Self { levels: Vec::new() }
    }

    /// Create a buffer set with capacity reserved for `num_levels`.
    pub fn with_capacity(num_levels: u8) -> Self {
        Self {
            levels: Vec::with_capacity(num_levels.saturating_sub(1) as usize),
        }
    }

    fn ensure_level_shape(&mut self, idx: usize, w: usize, h: usize) {
        if idx >= self.levels.len() {
            self.levels.resize_with(idx + 1, || ImageBuffer::new(w, h));
        }

        let level = &mut self.levels[idx];
        level.width = w;
        level.height = h;
        level.data.resize(w.saturating_mul(h), 0);
    }
}

/// A single level of a [`Pyramid`].
#[derive(Debug)]
#[non_exhaustive]
pub struct PyramidLevel<'a> {
    /// Image data for this level. Level 0 borrows the caller-supplied
    /// base; subsequent levels are views into [`PyramidBuffers`].
    pub img: ImageView<'a>,
    /// Scale of this level relative to the base image. Level 0 is
    /// always `1.0`; each subsequent level is half the previous
    /// (i.e. `0.5`, `0.25`, …).
    ///
    /// With pixel centres at whole coordinates, position `x` in this level is
    /// `(x + 0.5) / scale - 0.5` in the base image, and the same for `y`. It
    /// is not `x / scale`: a pixel lies at the centre of the block it averages.
    /// The mapping also holds for odd sizes, where a level drops the last row
    /// or column of the level above.
    ///
    /// ```
    /// use box_image_pyramid::{build_pyramid, ImageView, PyramidBuffers, PyramidParams};
    ///
    /// // A ramp: the gray level is four times the x coordinate.
    /// let pixels: Vec<u8> = (0..63 * 8).map(|i| (4 * (i % 63)) as u8).collect();
    /// let base = ImageView::new(63, 8, &pixels).unwrap();
    /// let mut params = PyramidParams::default();
    /// params.num_levels = 3;
    /// params.min_size = 1;
    /// let mut buffers = PyramidBuffers::new();
    /// let pyramid = build_pyramid(base, &params, &mut buffers);
    ///
    /// for level in &pyramid.levels {
    ///     for x in 0..level.img.width {
    ///         let x_base = (x as f32 + 0.5) / level.scale - 0.5;
    ///         assert_eq!(f32::from(level.img.data[x]), 4.0 * x_base);
    ///     }
    /// }
    /// ```
    pub scale: f32,
}

/// A top-down image pyramid produced by [`build_pyramid`].
///
/// `levels[0]` is the base (full resolution, `scale = 1.0`). Each
/// subsequent level is a 2× box-filter downsample of the previous.
/// The number of levels is determined by [`PyramidParams::num_levels`]
/// and [`PyramidParams::min_size`]; it is zero when the base image itself
/// is smaller than `min_size` (see [`build_pyramid`]).
#[derive(Debug)]
#[non_exhaustive]
pub struct Pyramid<'a> {
    /// Ordered pyramid levels from base (index 0) to coarsest. Can be
    /// empty.
    pub levels: Vec<PyramidLevel<'a>>,
}

/// Parameters controlling pyramid generation.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct PyramidParams {
    /// Maximum number of levels (including the base).
    pub num_levels: u8,
    /// Smallest width and height of any level, the base included: building
    /// stops before a level would fall below it.
    pub min_size: usize,
}

impl Default for PyramidParams {
    fn default() -> Self {
        Self {
            num_levels: 1,
            min_size: 128,
        }
    }
}

/// Build a top-down image pyramid using fixed 2x downsampling.
///
/// The base image is level 0. Each subsequent level is a 2x downsampled copy
/// (box filter) written into `buffers`. An odd last row or column is dropped.
/// Construction stops when:
/// - either dimension would fall below `min_size`, or
/// - `num_levels` is reached.
///
/// Both limits apply to the base image too: when `num_levels` is `0`, or the
/// base image is itself smaller than `min_size` in either dimension, the
/// returned pyramid has no levels.
#[cfg_attr(
    feature = "tracing",
    instrument(
        level = "info",
        skip(base, params, buffers),
        fields(levels = params.num_levels, min_size = params.min_size)
    )
)]
pub fn build_pyramid<'a>(
    base: ImageView<'a>,
    params: &PyramidParams,
    buffers: &'a mut PyramidBuffers,
) -> Pyramid<'a> {
    if params.num_levels == 0 || base.width < params.min_size || base.height < params.min_size {
        return Pyramid { levels: Vec::new() };
    }

    let (mut w, mut h) = (base.width, base.height);
    let mut built = 0;
    for _ in 1..params.num_levels {
        w /= 2;
        h /= 2;
        if w.min(h) < params.min_size.max(1) {
            break;
        }

        buffers.ensure_level_shape(built, w, h);
        let (done, rest) = buffers.levels.split_at_mut(built);
        let src = done.last().map_or(base, ImageBuffer::as_view);
        downsample_2x_box(src, &mut rest[0]);
        built += 1;
    }

    let mut levels = Vec::with_capacity(built + 1);
    levels.push(PyramidLevel {
        img: base,
        scale: 1.0,
    });
    let mut scale = 1.0;
    for buffer in &buffers.levels[..built] {
        scale *= 0.5;
        levels.push(PyramidLevel {
            img: buffer.as_view(),
            scale,
        });
    }

    Pyramid { levels }
}

/// 2x downsample with a 2x2 box filter into a pre-allocated destination.
fn downsample_2x_box(src: ImageView<'_>, dst: &mut ImageBuffer) {
    debug_assert_eq!(src.width / 2, dst.width);
    debug_assert_eq!(src.height / 2, dst.height);

    let fill_row = |(y, dst_row): (usize, &mut [u8])| {
        let rows = &src.data[2 * y * src.width..][..2 * src.width];
        let (row0, row1) = rows.split_at(src.width);
        downsample_row(row0, row1, dst_row);
    };

    // Smaller levels gain little on some machines and lose several times over on
    // others: starting the threads costs more than the work.
    #[cfg(all(feature = "par_pyramid", feature = "rayon"))]
    if dst.data.len() >= 1 << 20 {
        use rayon::prelude::*;

        const JOB_PIXELS: usize = 1 << 16;
        dst.data
            .par_chunks_exact_mut(dst.width)
            .with_min_len(JOB_PIXELS.div_ceil(dst.width))
            .enumerate()
            .for_each(fill_row);
        return;
    }

    dst.data
        .chunks_exact_mut(dst.width)
        .enumerate()
        .for_each(fill_row);
}

/// The compiler vectorizes this loop on the baseline targets (NEON, SSE2) and
/// on Rust 1.91. That depends on its shape: fixed blocks, pixel pairs read as
/// 16-bit words, and narrowing in a second pass. Measure on both architectures
/// before changing it.
fn downsample_row(row0: &[u8], row1: &[u8], dst_row: &mut [u8]) {
    const BLOCK: usize = 16;

    let blocks = row0
        .as_chunks::<{ 2 * BLOCK }>()
        .0
        .iter()
        .zip(row1.as_chunks::<{ 2 * BLOCK }>().0);
    for (dst, (top, bottom)) in dst_row.as_chunks_mut::<BLOCK>().0.iter_mut().zip(blocks) {
        let mut averages = [0u16; BLOCK];
        for (i, average) in averages.iter_mut().enumerate() {
            let (x0, x1) = (2 * i, 2 * i + 1);
            *average = average_2x2([top[x0], top[x1]], [bottom[x0], bottom[x1]]);
        }
        for (dst, average) in dst.iter_mut().zip(averages) {
            *dst = average as u8;
        }
    }

    let done = dst_row.len() / BLOCK * BLOCK;
    let pairs = row0[2 * done..]
        .as_chunks::<2>()
        .0
        .iter()
        .zip(row1[2 * done..].as_chunks::<2>().0);
    for (dst, (top, bottom)) in dst_row[done..].iter_mut().zip(pairs) {
        *dst = average_2x2(*top, *bottom) as u8;
    }
}

#[inline(always)]
fn average_2x2(top: [u8; 2], bottom: [u8; 2]) -> u16 {
    let (top, bottom) = (u16::from_le_bytes(top), u16::from_le_bytes(bottom));
    let sum = (top & 0xff) + (top >> 8) + (bottom & 0xff) + (bottom >> 8);
    (sum + 2) >> 2
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One level, straight from the definition.
    fn reference_downsample(src: &ImageBuffer) -> ImageBuffer {
        let mut dst = ImageBuffer::new(src.width / 2, src.height / 2);
        for y in 0..dst.height {
            for x in 0..dst.width {
                let at = |dx, dy| u32::from(src.data[(2 * y + dy) * src.width + 2 * x + dx]);
                let sum = at(0, 0) + at(1, 0) + at(0, 1) + at(1, 1);
                dst.data[y * dst.width + x] = ((sum + 2) / 4) as u8;
            }
        }
        dst
    }

    fn noise(width: usize, height: usize) -> ImageBuffer {
        let mut img = ImageBuffer::new(width, height);
        let mut state = 0x9e37_79b9_u32;
        for p in &mut img.data {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            *p = (state >> 24) as u8;
        }
        img
    }

    /// Every level, for odd and even sizes and for row lengths on both sides of
    /// any vector width, with buffers that still hold the previous frame.
    #[test]
    fn levels_match_reference_at_odd_and_even_sizes() {
        let params = PyramidParams {
            num_levels: u8::MAX,
            min_size: 1,
        };
        let mut buffers = PyramidBuffers::new();
        for width in 1..140 {
            for height in [1, 2, 3, 6, 9, 32, 37] {
                let mut expected = noise(width, height);
                let base = expected.clone();
                let pyramid = build_pyramid(base.as_view(), &params, &mut buffers);
                assert_eq!(pyramid.levels.len(), width.min(height).ilog2() as usize + 1);
                for level in &pyramid.levels[1..] {
                    expected = reference_downsample(&expected);
                    assert_eq!(level.img.width, expected.width);
                    assert_eq!(level.img.height, expected.height);
                    assert_eq!(level.img.data, expected.data, "{width}x{height}");
                }
            }
        }
    }

    /// Large enough for the parallel path, when the features enable it.
    #[test]
    fn large_level_matches_reference() {
        let base = noise(2051, 2049);
        let params = PyramidParams {
            num_levels: 2,
            min_size: 1,
        };
        let mut buffers = PyramidBuffers::new();
        let pyramid = build_pyramid(base.as_view(), &params, &mut buffers);
        assert!(pyramid.levels[1].img.data == reference_downsample(&base).data);
    }

    #[test]
    fn alternating_sizes_reuse_the_same_memory() {
        let params = PyramidParams {
            num_levels: 3,
            min_size: 8,
        };
        let (large, small) = (noise(128, 96), noise(50, 70));
        let mut buffers = PyramidBuffers::new();
        build_pyramid(large.as_view(), &params, &mut buffers);
        let memory = |buffers: &PyramidBuffers| -> Vec<_> {
            let levels = buffers.levels.iter();
            levels
                .map(|l| (l.data.as_ptr(), l.data.capacity()))
                .collect()
        };
        let first = memory(&buffers);
        assert_eq!(first.len(), 2);
        for img in [&small, &large, &small] {
            build_pyramid(img.as_view(), &params, &mut buffers);
            assert_eq!(memory(&buffers), first);
        }
    }

    #[test]
    fn build_pyramid_single_level() {
        let img = ImageBuffer::new(64, 64);
        let params = PyramidParams {
            num_levels: 1,
            min_size: 16,
        };
        let mut buffers = PyramidBuffers::new();
        let pyramid = build_pyramid(img.as_view(), &params, &mut buffers);
        assert_eq!(pyramid.levels.len(), 1);
        assert_eq!(pyramid.levels[0].scale, 1.0);
    }

    #[test]
    fn build_pyramid_multiple_levels() {
        let img = ImageBuffer::new(128, 128);
        let params = PyramidParams {
            num_levels: 4,
            min_size: 16,
        };
        let mut buffers = PyramidBuffers::new();
        let pyramid = build_pyramid(img.as_view(), &params, &mut buffers);
        assert_eq!(pyramid.levels.len(), 4);
        assert_eq!(pyramid.levels[0].img.width, 128);
        assert_eq!(pyramid.levels[1].img.width, 64);
        assert_eq!(pyramid.levels[2].img.width, 32);
        assert_eq!(pyramid.levels[3].img.width, 16);
        assert!((pyramid.levels[3].scale - 0.125).abs() < 1e-6);
    }

    #[test]
    fn build_pyramid_stops_at_min_size() {
        let img = ImageBuffer::new(64, 64);
        let params = PyramidParams {
            num_levels: 10,
            min_size: 32,
        };
        let mut buffers = PyramidBuffers::new();
        let pyramid = build_pyramid(img.as_view(), &params, &mut buffers);
        assert_eq!(pyramid.levels.len(), 2); // 64 -> 32, stops before 16
    }
}
