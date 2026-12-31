//! Dense ChESS response computation for 8-bit grayscale inputs.
use super::ring::RingOffsets;
use crate::uncertainty::{PixelGradients, PixelTile};
use crate::{ChessParams, ResponseMap};

#[cfg(feature = "rayon")]
use rayon::prelude::*;

#[cfg(feature = "simd")]
use core::simd::Simd;

#[cfg(feature = "simd")]
use std::simd::prelude::{SimdFloat, SimdInt, SimdUint};

#[cfg(feature = "simd")]
const LANES: usize = 16;

#[cfg(feature = "simd")]
type U8s = Simd<u8, LANES>;

#[cfg(feature = "simd")]
type I16s = Simd<i16, LANES>;

#[cfg(feature = "simd")]
type I32s = Simd<i32, LANES>;

#[cfg(feature = "simd")]
type F32s = Simd<f32, LANES>;

#[cfg(feature = "tracing")]
use tracing::instrument;

/// Least number of pixels in one parallel job: the kernel spends tens of
/// microseconds on it, so that it outweighs scheduling the job.
#[cfg(feature = "rayon")]
const PIXELS_PER_JOB: usize = 40_000;

/// Rectangular region of interest with half-open coordinate semantics
/// `[x0, x1) × [y0, y1)`.
///
/// Coordinates are in image-pixel space relative to the
/// [`ImageView`](crate::ImageView)'s `origin` offset. The invariants
/// `x0 < x1` and `y0 < y1` are enforced by [`Roi::new`], which returns
/// `None` when they are violated.
#[derive(Clone, Copy, Debug)]
pub struct Roi {
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
}

impl Roi {
    /// Create a new ROI. Returns `None` if `x0 >= x1` or `y0 >= y1`.
    pub fn new(x0: usize, y0: usize, x1: usize, y1: usize) -> Option<Self> {
        if x0 < x1 && y0 < y1 {
            Some(Self { x0, y0, x1, y1 })
        } else {
            None
        }
    }

    /// Left edge of the ROI (inclusive).
    #[inline]
    pub fn x0(&self) -> usize {
        self.x0
    }
    /// Top edge of the ROI (inclusive).
    #[inline]
    pub fn y0(&self) -> usize {
        self.y0
    }
    /// Right edge of the ROI (exclusive).
    #[inline]
    pub fn x1(&self) -> usize {
        self.x1
    }
    /// Bottom edge of the ROI (exclusive).
    #[inline]
    pub fn y1(&self) -> usize {
        self.y1
    }
}

/// Half-open pixel ranges `(x0, y0, x1, y1)` whose full ring of radius `r`
/// lies inside a `w × h` image, or `None` when no pixel qualifies
/// (`w <= 2r` or `h <= 2r`).
#[inline]
fn ring_interior(w: usize, h: usize, r: usize) -> Option<(usize, usize, usize, usize)> {
    (w > 2 * r && h > 2 * r).then(|| (r, r, w - r, h - r))
}

/// Compute the dense ChESS response for an 8-bit grayscale image.
///
/// The response at each valid pixel center is computed from a 16‑sample ring
/// around the pixel and a 5‑pixel cross at the center. For a given center
/// `c`, let `s[0..16)` be the ring samples in the canonical order:
///
/// - `SR` (sum of “square” responses) compares four opposite quadrants on
///   the ring:
///
///   ```text
///   SR = sum_{k=0..3} | (s[k] + s[k+8]) - (s[k+4] + s[k+12]) |
///   ```
///
/// - `DR` (sum of “difference” responses) enforces edge‑like structure:
///
///   ```text
///   DR = sum_{k=0..7} | s[k] - s[k+8] |
///   ```
///
/// - `μₙ` is the mean of all 16 ring samples.
/// - `μₗ` is the local mean of the 5‑pixel cross at the center
///   (`c`, `north`, `south`, `east`, `west`).
///
/// The final ChESS response is:
///
/// ```text
/// R = SR - DR - 16 * |μₙ - μₗ|
/// ```
///
/// where high positive values correspond to chessboard‑like corners.
///
/// # Score contract
///
/// `R` is the **unnormalized** ChESS response defined by Bennett and
/// Lasenby (2014). The units are 8-bit pixel sums — not normalized
/// to `[0, 1]`, not divided by a local scale, not divided by the
/// scene max. Every term is linear in the pixel values, so with 8-bit
/// input `R` is bounded by `SR − DR − 16·MR ∈ [−24·255, 8·255]`
/// (≈ `[−6120, 2040]`); in practice chessboard corners produce scores
/// well below that upper bound.
///
/// The paper's acceptance criterion is simply `R > 0`. That is what
/// [`ChessParams`]`::default()` encodes via `threshold = 0.0`
/// combined with a strict comparison in
/// [`crate::detect_corners_from_response`]. The `threshold` field is an
/// **absolute floor layered on top** of the paper's score — a
/// convenience for trading off sensitivity vs false positives, not part
/// of the score definition.
///
/// # Implementation strategy
///
/// Internally the image is processed row‑by‑row, but only pixels whose
/// full ring lies inside the image bounds are evaluated; border pixels
/// are left at zero in the returned [`ResponseMap`]. An image too small to
/// hold one ring (`w` or `h` at most twice the ring radius, zero included)
/// gives an all-zero map.
///
/// Each row is evaluated in blocks of up to 128 pixels, straight along the
/// 16 ring rows and the 5 cross rows: the integer sums in 16-bit arithmetic
/// first, then the final expression in `f32`. The loops are plain safe Rust
/// that the compiler auto-vectorizes for the target's baseline instruction
/// set, on stable toolchains too.
///
/// - With the `rayon` feature, the rows are processed in parallel.
/// - With the `simd` feature (nightly), the row kernel uses explicit
///   16-lane portable SIMD vectors instead.
///
/// Every feature combination returns the same values, bit for bit.
///
/// # Panics
///
/// Panics if `img.len() != w * h`.
#[cfg_attr(
    feature = "tracing",
    instrument(level = "info", skip(img, params), fields(w, h))
)]
pub fn chess_response_u8(img: &[u8], w: usize, h: usize, params: &ChessParams) -> ResponseMap {
    assert_eq!(
        img.len(),
        w * h,
        "chess_response_u8: img.len() ({}) must equal w*h ({w} * {h} = {})",
        img.len(),
        w * h,
    );
    let mut map = ResponseMap::default();
    chess_response_u8_into(img, w, h, params, &mut map);
    map
}

/// [`chess_response_u8`] written into `map`, whose allocation is reused.
/// The previous size and contents of `map` do not matter.
pub(crate) fn chess_response_u8_into(
    img: &[u8],
    w: usize,
    h: usize,
    params: &ChessParams,
    map: &mut ResponseMap,
) {
    let source = ResponseSource::new(img, w, h, params);
    source.prepare(map, w, h, None);
    // `max(1)`: an empty map has no rows, and the chunk size must not be 0.
    let row_len = w.max(1);
    #[cfg(feature = "rayon")]
    {
        let min_rows = PIXELS_PER_JOB.div_ceil(row_len);
        if h >= 2 * min_rows && rayon::current_num_threads() > 1 {
            map.data
                .par_chunks_mut(row_len)
                .with_min_len(min_rows)
                .enumerate()
                .for_each(|(y, row)| source.write_row(0, y, row));
            return;
        }
    }
    for (y, row) in map.data.chunks_mut(row_len).enumerate() {
        source.write_row(0, y, row);
    }
}

/// Compute the ChESS response only inside a rectangular ROI of the image.
///
/// The ROI is given in image coordinates [x0, x1) × [y0, y1) via [`Roi`]. The
/// returned [`ResponseMap`] has width (x1 - x0) and height (y1 - y0), with
/// coordinates relative to (x0, y0).
///
/// Pixels where the ChESS ring would go out of bounds (w.r.t. the *full*
/// image) are left at 0.0, and the detector ignores them. Every other pixel
/// has its full-frame response, up to the ROI's edge: the rows go through the
/// same kernel as in [`chess_response_u8`], one after the other, so the
/// values are equal bit for bit.
///
/// # Panics
///
/// Panics if `img.len() != img_w * img_h` (the *full* image, not the ROI).
#[cfg_attr(
    feature = "tracing",
    instrument(
        level = "debug",
        skip(img, params),
        fields(img_w, img_h, roi_w = roi.x1 - roi.x0, roi_h = roi.y1 - roi.y0)
    )
)]
pub fn chess_response_u8_patch(
    img: &[u8],
    img_w: usize,
    img_h: usize,
    params: &ChessParams,
    roi: Roi,
) -> ResponseMap {
    assert_eq!(
        img.len(),
        img_w * img_h,
        "chess_response_u8_patch: img.len() ({}) must equal img_w*img_h ({img_w} * {img_h} = {})",
        img.len(),
        img_w * img_h,
    );
    let mut map = ResponseMap::default();
    chess_response_u8_patch_into(img, img_w, img_h, params, roi, &mut map);
    map
}

/// [`chess_response_u8_patch`] written into `map`, whose allocation is
/// reused. The previous size and contents of `map` do not matter.
pub(crate) fn chess_response_u8_patch_into(
    img: &[u8],
    img_w: usize,
    img_h: usize,
    params: &ChessParams,
    roi: Roi,
    map: &mut ResponseMap,
) {
    // Clamp ROI to the image bounds
    let (x0, x1) = (roi.x0.min(img_w), roi.x1.min(img_w));
    let (y0, y1) = (roi.y0.min(img_h), roi.y1.min(img_h));
    let (patch_w, patch_h) = if x0 < x1 && y0 < y1 {
        (x1 - x0, y1 - y0)
    } else {
        (0, 0)
    };

    let source = ResponseSource::new(img, img_w, img_h, params);
    let (gx0, gy0, gx1, gy1) = source.interior;
    let [vx0, vx1] = [gx0, gx1].map(|x| x.clamp(x0, x1) - x0);
    let [vy0, vy1] = [gy0, gy1].map(|y| y.clamp(y0, y1) - y0);
    source.prepare(map, patch_w, patch_h, Some([vx0, vy0, vx1, vy1]));
    for (py, row) in map.data.chunks_mut(patch_w.max(1)).enumerate() {
        source.write_row(x0, y0 + py, row);
    }
}

/// An image with the ring its ChESS response samples: evaluates any run of
/// response pixels along an image row.
struct ResponseSource<'a> {
    img: &'a [u8],
    w: usize,
    ring: RingOffsets,
    /// Half-open pixel ranges `(x0, y0, x1, y1)` where the ring fits in the
    /// image; empty when it fits nowhere.
    interior: (usize, usize, usize, usize),
}

impl<'a> ResponseSource<'a> {
    fn new(img: &'a [u8], w: usize, h: usize, params: &ChessParams) -> Self {
        let ring = params.ring();
        Self {
            img,
            w,
            ring,
            interior: ring_interior(w, h, ring.radius() as usize).unwrap_or_default(),
        }
    }

    /// Give `map` the size `w × h`, keeping its allocation when it is large
    /// enough, and its [`ResponseMap::valid`] rectangle, which a reused map
    /// still has from its last use. The pixel values are unspecified until
    /// [`Self::write_row`] has written every row.
    fn prepare(&self, map: &mut ResponseMap, w: usize, h: usize, valid: Option<[usize; 4]>) {
        let len = w * h;
        if map.data.capacity() < len {
            // Fresh zeroed pages are cheaper than growing, which would copy
            // the old values.
            map.data = vec![0.0; len];
        } else {
            map.data.resize(len, 0.0);
        }
        (map.w, map.h) = (w, h);
        map.chess_ring = Some(self.ring);
        map.valid = valid;
    }

    /// Write the response of the image pixels `(x.., y)` to every element of
    /// `row`: 0 where the ring does not fit in the image.
    fn write_row(&self, x: usize, y: usize, row: &mut [f32]) {
        let (x0, y0, x1, y1) = self.interior;
        let (start, end) = if (y0..y1).contains(&y) {
            let clamp = |bound: usize| bound.clamp(x, x + row.len()) - x;
            (clamp(x0), clamp(x1))
        } else {
            (0, 0)
        };
        row[..start].fill(0.0);
        row[end..].fill(0.0);
        if start < end {
            let ring = self.ring.offsets();
            #[cfg(feature = "simd")]
            let kernel = compute_row_range_simd;
            #[cfg(not(feature = "simd"))]
            let kernel = compute_row_range;
            kernel(self.img, self.w, y, ring, &mut row[start..end], x + start);
        }
    }
}

/// The 5-pixel cross of the ChESS local mean `μₗ`.
const CROSS: [(i32, i32); 5] = [(0, 0), (0, -1), (0, 1), (1, 0), (-1, 0)];

/// The pixels the ChESS response at one pixel reads — the 16 ring samples,
/// then the 5-pixel cross — as index offsets into a [`PixelTile`] and a
/// [`PixelGradients`] support, so [`Self::add_gradient`] needs no
/// per-pixel address arithmetic.
pub(crate) struct ResponseStencil {
    tile: [isize; 21],
    grads: [isize; 21],
}

impl ResponseStencil {
    /// The stencil of `ring` for `tile` and `grads` (their row strides).
    pub(crate) fn new(ring: &[(i32, i32); 16], tile: &PixelTile, grads: &PixelGradients) -> Self {
        let offsets = |side: usize| {
            core::array::from_fn(|k| {
                let (dx, dy) = if k < 16 { ring[k] } else { CROSS[k - 16] };
                dy as isize * side as isize + dx as isize
            })
        };
        Self {
            tile: offsets(tile.side()),
            grads: offsets(grads.side()),
        }
    }

    /// Add `scale·∂R/∂I` of the ChESS response `R` at pixel `(x, y)` to
    /// `grads`, for every pixel `R` reads (all in `tile`). `R` is
    /// piecewise linear in the pixels; each `|·|` term contributes the sign
    /// of its argument (0 where it is exactly 0).
    #[inline]
    pub(crate) fn add_gradient(
        &self,
        tile: &PixelTile,
        x: i32,
        y: i32,
        scale: [f32; 2],
        grads: &mut PixelGradients,
    ) {
        let (data, at) = (tile.data(), tile.index(x, y) as isize);
        let px = |k: usize| data[(at + self.tile[k]) as usize] as i32;
        let s: [i32; 16] = core::array::from_fn(px);
        let mut coef = [0i32; 16];
        for k in 0..4 {
            let sg = ((s[k] + s[k + 8]) - (s[k + 4] + s[k + 12])).signum();
            coef[k] += sg;
            coef[k + 8] += sg;
            coef[k + 4] -= sg;
            coef[k + 12] -= sg;
        }
        for k in 0..8 {
            let sd = (s[k] - s[k + 8]).signum();
            coef[k] -= sd;
            coef[k + 8] += sd;
        }
        // 80·(μₙ − μₗ) = 5·Σ ring − 16·Σ cross, exactly in integers.
        let sm = (5 * s.iter().sum::<i32>() - 16 * (16..21).map(px).sum::<i32>()).signum();
        // R −= 16·|μₙ − μₗ|: −sign/1 per ring sample, +16·sign/5 per cross
        // pixel. A zero coefficient adds a signed zero, which leaves every
        // gradient as it is, so every ring pixel is added.
        let at = grads.index(x, y) as isize;
        for k in 0..16 {
            let c = (coef[k] - sm) as f32;
            grads.add_at((at + self.grads[k]) as usize, [scale[0] * c, scale[1] * c]);
        }
        if sm != 0 {
            let c = 3.2 * sm as f32;
            for &offset in &self.grads[16..] {
                grads.add_at((at + offset) as usize, [scale[0] * c, scale[1] * c]);
            }
        }
    }
}

/// Pixels per block of [`compute_row_range`]: its scratch stays in L1, and a
/// full-width row pays the per-block setup rarely enough.
const BLOCK: usize = 128;

/// Index in a `w`-wide image of the pixel at `offset` from `(x, y)`, which
/// must lie inside the image.
#[inline]
fn offset_index(w: usize, x: usize, y: usize, (dx, dy): (i32, i32)) -> usize {
    (y as isize + dy as isize) as usize * w + (x as isize + dx as isize) as usize
}

/// Write the ChESS response of the pixels `(x_start.., y)` to `dst_row`. The
/// ring and the cross of every such pixel must lie inside the image.
///
/// `R = SR − DR − 16·|μₙ − μₗ|` is `SR − DR`, the ring sum and the cross sum
/// (all exact in `i16`: at most 2040, 4080 and 1275 in magnitude) combined in
/// `f32`. The compiler vectorizes the loops over `i` because
/// - every slice of a block has the length `n`, visibly (`[..n]` on separate
///   bindings, not on an array of slices), so no bounds check stays inside;
/// - a loop reads four or five rows and writes local arrays, which cannot
///   overlap the image;
/// - no `f32` appears in the integer loops, which would halve their lanes.
fn compute_row_range(
    img: &[u8],
    w: usize,
    y: usize,
    ring: &[(i32, i32); 16],
    dst_row: &mut [f32],
    x_start: usize,
) {
    let ring = ring.map(|offset| offset_index(w, x_start, y, offset));
    let cross = CROSS.map(|offset| offset_index(w, x_start, y, offset));
    let mut contrast = [0i16; BLOCK]; // SR − DR
    let mut ring_sum = [0i16; BLOCK];
    let mut cross_sum = [0i16; BLOCK];

    for (block, dst) in dst_row.chunks_mut(BLOCK).enumerate() {
        let n = dst.len();
        let row = |start: usize| &img[start + block * BLOCK..][..n];
        let contrast = &mut contrast[..n];
        let ring_sum = &mut ring_sum[..n];
        let cross_sum = &mut cross_sum[..n];
        contrast.fill(0);
        ring_sum.fill(0);

        // Four ring samples a quarter turn apart hold one term of SR and two
        // of DR.
        for k in 0..4 {
            let (a, b) = (row(ring[k]), row(ring[k + 4]));
            let (c, d) = (row(ring[k + 8]), row(ring[k + 12]));
            for i in 0..n {
                let [a, b, c, d] = [a[i], b[i], c[i], d[i]].map(i16::from);
                let (ac, bd) = (a + c, b + d);
                contrast[i] += (ac - bd).abs() - (a - c).abs() - (b - d).abs();
                ring_sum[i] += ac + bd;
            }
        }

        let (c, n0, s0) = (row(cross[0]), row(cross[1]), row(cross[2]));
        let (e, w0) = (row(cross[3]), row(cross[4]));
        for i in 0..n {
            let [c, n0, s0, e, w0] = [c[i], n0[i], s0[i], e[i], w0[i]].map(i16::from);
            cross_sum[i] = c + n0 + s0 + e + w0;
        }

        for i in 0..n {
            let mu_n = f32::from(ring_sum[i]) / 16.0;
            let mu_l = f32::from(cross_sum[i]) / 5.0;
            dst[i] = f32::from(contrast[i]) - 16.0 * (mu_n - mu_l).abs();
        }
    }
}

#[cfg(feature = "simd")]
fn compute_row_range_simd(
    img: &[u8],
    w: usize,
    y: usize,
    ring: &[(i32, i32); 16],
    dst_row: &mut [f32],
    x_start: usize,
) {
    let x_end = x_start + dst_row.len();

    // Index of each ring sample's pixel for the center (0, y).
    let ring_bases = ring.map(|(dx, dy)| (y as isize + dy as isize) * w as isize + dx as isize);

    let mut x = x_start;

    while x + LANES <= x_end {
        // Gather ring samples for LANES pixels starting at x
        let mut s: [I16s; 16] = [I16s::splat(0); 16];

        for k in 0..16 {
            let base = (ring_bases[k] + x as isize) as usize;

            // SAFETY: x range + radius guarantees we stay in bounds
            let v_u8 = U8s::from_slice(&img[base..base + LANES]);
            s[k] = v_u8.cast::<i16>();
        }

        // Sum of ring values (for neighbor mean)
        let mut sum_ring_v = I32s::splat(0);
        for &v in &s {
            sum_ring_v += v.cast::<i32>();
        }

        // SR
        let mut sr_v = I32s::splat(0);
        for k in 0..4 {
            let a = s[k].cast::<i32>() + s[k + 8].cast::<i32>();
            let b = s[k + 4].cast::<i32>() + s[k + 12].cast::<i32>();
            sr_v += (a - b).abs();
        }

        // DR
        let mut dr_v = I32s::splat(0);
        for k in 0..8 {
            let a = s[k].cast::<i32>();
            let b = s[k + 8].cast::<i32>();
            dr_v += (a - b).abs();
        }

        // Local mean of the 5-pixel cross for all LANES centers at once.
        // Center/north/south lie at the lane columns; east/west are the
        // same rows shifted by +/-1 column. Every term is therefore a
        // contiguous LANES-wide run, so the cross reduces to five slice
        // loads with no per-lane gather.
        let row_c = y * w + x;
        let c_v = U8s::from_slice(&img[row_c..row_c + LANES]).cast::<i16>();
        let n_v = U8s::from_slice(&img[row_c - w..row_c - w + LANES]).cast::<i16>();
        let s_v = U8s::from_slice(&img[row_c + w..row_c + w + LANES]).cast::<i16>();
        let e_v = U8s::from_slice(&img[row_c + 1..row_c + 1 + LANES]).cast::<i16>();
        let w_v = U8s::from_slice(&img[row_c - 1..row_c - 1 + LANES]).cast::<i16>();

        // Sum of the five 0..=255 samples fits in i16 (<= 1275) and is
        // exact in f32, so casting the integer sum and dividing by 5.0
        // reproduces `compute_row_range` bit-for-bit.
        let local_sum = c_v + n_v + s_v + e_v + w_v;

        let mu_n = sum_ring_v.cast::<f32>() / F32s::splat(16.0);
        let mu_l = local_sum.cast::<f32>() / F32s::splat(5.0);
        let mr = (mu_n - mu_l).abs();

        // R = SR - DR - 16*MR, lane-wise in the same operation order as the
        // portable kernel (plain mul/sub, no fused multiply-add), stored to the
        // contiguous output run.
        let resp = sr_v.cast::<f32>() - dr_v.cast::<f32>() - F32s::splat(16.0) * mr;
        let px = x - x_start;
        resp.copy_to_slice(&mut dst_row[px..px + LANES]);

        x += LANES;
    }

    // Tail: fewer than LANES pixels
    compute_row_range(img, w, y, ring, &mut dst_row[x - x_start..], x);
}

#[cfg(test)]
#[allow(deprecated)]
mod tests {
    use super::*;
    use crate::detect::chess::ring::RING5;

    fn idx(w: usize, x: usize, y: usize) -> usize {
        y * w + x
    }

    #[test]
    #[should_panic(expected = "chess_response_u8: img.len()")]
    fn chess_response_u8_panics_on_dimension_mismatch() {
        let img = vec![0u8; 10];
        let params = ChessParams::default();
        let _ = chess_response_u8(&img, 4, 4, &params);
    }

    #[test]
    #[should_panic(expected = "chess_response_u8_patch: img.len()")]
    fn chess_response_u8_patch_panics_on_dimension_mismatch() {
        let img = vec![0u8; 10];
        let params = ChessParams::default();
        let roi = Roi::new(0, 0, 2, 2).unwrap();
        let _ = chess_response_u8_patch(&img, 4, 4, &params, roi);
    }

    /// An image with no room for one ring has no valid centre: the map keeps
    /// the image (or patch) size and is all zero.
    #[test]
    fn images_smaller_than_the_ring_give_a_zero_map() {
        for (use_radius10, r) in [(false, 5usize), (true, 10)] {
            let params = ChessParams {
                use_radius10,
                ..ChessParams::default()
            };
            for (w, h) in [
                (0, 0),
                (0, 64),
                (64, 0),
                (1, 1),
                (4, 4),
                (r, 100),
                (8, 100),
                (100, 8),
                (2 * r, 100),
                (100, 2 * r),
            ] {
                let img: Vec<u8> = (0..w * h).map(|i| (i * 37 % 251) as u8).collect();
                let map = chess_response_u8(&img, w, h, &params);
                assert_eq!((map.width(), map.height()), (w, h));
                assert_eq!(map.data(), vec![0.0; w * h], "{w}x{h}, r={r}");
                if let Some(roi) = Roi::new(0, 0, w, h) {
                    let patch = chess_response_u8_patch(&img, w, h, &params, roi);
                    assert_eq!((patch.width(), patch.height()), (w, h));
                    assert_eq!(patch.data(), map.data(), "patch {w}x{h}, r={r}");
                }
            }
            // One pixel more and exactly one centre is evaluated.
            let side = 2 * r + 1;
            let mut img = vec![0u8; side * side];
            img[r * side + r] = 200;
            let map = chess_response_u8(&img, side, side, &params);
            assert_eq!(map.data().iter().filter(|v| **v != 0.0).count(), 1);
            assert!(map.at(r, r) < 0.0);
        }
    }

    #[test]
    fn response_matches_manual_ring_layout() {
        let params = ChessParams::default();
        let w = 11usize;
        let h = 11usize;
        let cx = 5usize;
        let cy = 5usize;
        let mut img = vec![0u8; w * h];

        // Populate the 16 ring samples with the sequence 0..15.
        for (i, (dx, dy)) in RING5.iter().enumerate() {
            let x = (cx as i32 + dx) as usize;
            let y = (cy as i32 + dy) as usize;
            img[idx(w, x, y)] = i as u8;
        }

        // Fill the 5-pixel cross used in the local mean with distinct values.
        for (dx, dy, v) in [
            (0, 0, 10u8),
            (0, -1, 20u8),
            (0, 1, 30u8),
            (1, 0, 40u8),
            (-1, 0, 50u8),
        ] {
            let x = (cx as i32 + dx) as usize;
            let y = (cy as i32 + dy) as usize;
            img[idx(w, x, y)] = v;
        }

        let resp = chess_response_u8(&img, w, h, &params);
        let center = resp.at(cx, cy);

        // Expected value computed from the ring/cross assignments above.
        let expected = -392.0_f32;
        assert!(
            (center - expected).abs() < 1e-3,
            "expected center response {expected}, got {center}"
        );

        for (i, v) in resp.data().iter().enumerate() {
            if i == idx(w, cx, cy) {
                continue;
            }
            assert!(
                v.abs() < 1e-6,
                "non-center response should stay zero (idx={i}, val={v})"
            );
        }
    }

    /// The response at one pixel, straight from the definition: the
    /// reference every row kernel must match bit for bit.
    fn reference_response_at(img: &[u8], w: usize, x: i32, y: i32, ring: &[(i32, i32); 16]) -> f32 {
        let px = |(dx, dy): (i32, i32)| img[(y + dy) as usize * w + (x + dx) as usize];
        let s = ring.map(|offset| i32::from(px(offset)));

        let mut sr = 0i32;
        for k in 0..4 {
            let a = s[k] + s[k + 8];
            let b = s[k + 4] + s[k + 12];
            sr += (a - b).abs();
        }
        let mut dr = 0i32;
        for k in 0..8 {
            dr += (s[k] - s[k + 8]).abs();
        }
        let mu_n = s.iter().sum::<i32>() as f32 / 16.0;
        let [c, n, s0, e, w0] = CROSS.map(|offset| f32::from(px(offset)));
        let mu_l = (c + n + s0 + e + w0) / 5.0;
        let mr = (mu_n - mu_l).abs();

        (sr as f32) - (dr as f32) - 16.0 * mr
    }

    /// Bits of the reference response over the image pixels
    /// `[x0, x1) × [y0, y1)`: 0 where the ring does not fit in the image.
    fn reference_bits(
        img: &[u8],
        (w, h): (usize, usize),
        params: &ChessParams,
        (x0, y0, x1, y1): (usize, usize, usize, usize),
    ) -> Vec<u32> {
        let r = params.ring_radius() as usize;
        let ring = params.ring().offsets();
        let mut bits = Vec::with_capacity((x1 - x0) * (y1 - y0));
        for y in y0..y1 {
            for x in x0..x1 {
                let inside = x >= r && y >= r && x + r < w && y + r < h;
                let value = if inside {
                    reference_response_at(img, w, x as i32, y as i32, ring)
                } else {
                    0.0
                };
                bits.push(value.to_bits());
            }
        }
        bits
    }

    fn bits(map: &ResponseMap) -> Vec<u32> {
        map.data().iter().map(|v| v.to_bits()).collect()
    }

    fn both_rings() -> [ChessParams; 2] {
        [false, true].map(|use_radius10| ChessParams {
            use_radius10,
            ..ChessParams::default()
        })
    }

    /// Noise over the whole range, the two extreme values at random, and
    /// blocks of the two extremes.
    fn test_images(w: usize, h: usize) -> [Vec<u8>; 3] {
        let mut state = (w * 7919 + h) as u64 + 1;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 24) as u8
        };
        let noise = (0..w * h).map(|_| next()).collect();
        let extremes = (0..w * h).map(|_| if next() < 128 { 0 } else { 255 });
        let extremes = extremes.collect();
        let blocks = (0..w * h).map(|i| ((i % w / 6 + i / w / 6) % 2) as u8 * 255);
        [noise, extremes, blocks.collect()]
    }

    /// Every row length from one pixel to past two blocks, so every block
    /// and vector remainder, through both entry points.
    #[test]
    fn response_is_bit_identical_to_the_reference() {
        for params in both_rings() {
            let r = params.ring_radius() as usize;
            for interior in 1..=2 * BLOCK + 19 {
                let (w, h) = (2 * r + interior, 2 * r + 2);
                for img in test_images(w, h) {
                    let expected = reference_bits(&img, (w, h), &params, (0, 0, w, h));
                    let full = chess_response_u8(&img, w, h, &params);
                    assert_eq!(bits(&full), expected, "{w}x{h}, r={r}");

                    let rect = (interior % (r + 3), 1, w - interior % 3, h);
                    let expected = reference_bits(&img, (w, h), &params, rect);
                    let roi = Roi::new(rect.0, rect.1, rect.2, rect.3).unwrap();
                    let patch = chess_response_u8_patch(&img, w, h, &params, roi);
                    assert_eq!(bits(&patch), expected, "{w}x{h}, r={r}, {rect:?}");
                }
            }
        }
    }

    /// Every ring of the two extreme values, against a dark and a bright
    /// cross: the extremes of each 16-bit sum.
    #[test]
    fn extreme_rings_are_bit_identical_to_the_reference() {
        for params in both_rings() {
            let r = params.ring_radius() as usize;
            let side = 2 * r + 1;
            let ring = params.ring().offsets();
            for center in [0u8, 255] {
                let mut img = vec![center; side * side];
                for mask in 0..1u32 << 16 {
                    for (k, &offset) in ring.iter().enumerate() {
                        img[offset_index(side, r, r, offset)] = (mask >> k & 1) as u8 * 255;
                    }
                    let mut actual = [f32::NAN];
                    compute_row_range(&img, side, r, ring, &mut actual, r);
                    let expected = reference_response_at(&img, side, r as i32, r as i32, ring);
                    assert_eq!(actual[0].to_bits(), expected.to_bits(), "ring {mask:#018b}");
                }
            }
        }
    }

    /// A map written before, larger or smaller and full of garbage, gives
    /// the same response as a new one and keeps its allocation when it can.
    #[test]
    fn reused_maps_hold_no_stale_values() {
        let params = ChessParams::default();
        let mut map = ResponseMap::default();
        for (w, h) in [(70, 40), (31, 17), (9, 60), (70, 40), (0, 0), (90, 50)] {
            let [img, ..] = test_images(w, h);
            map.data.fill(f32::NAN);
            let (capacity, before) = (map.data.capacity(), map.data.as_ptr());
            chess_response_u8_into(&img, w, h, &params, &mut map);
            assert_eq!((map.width(), map.height()), (w, h));
            assert_eq!(
                bits(&map),
                reference_bits(&img, (w, h), &params, (0, 0, w, h))
            );
            if w * h <= capacity {
                assert_eq!(map.data.as_ptr(), before);
            }

            let Some(roi) = Roi::new(2, 1, w.max(3), h.max(2)) else {
                unreachable!()
            };
            map.data.fill(f32::NAN);
            chess_response_u8_patch_into(&img, w, h, &params, roi, &mut map);
            let expected = if w * h == 0 {
                Vec::new()
            } else {
                reference_bits(&img, (w, h), &params, (2, 1, w, h))
            };
            assert_eq!(bits(&map), expected, "patch of {w}x{h}");
        }
    }
}
