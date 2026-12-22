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

#[inline]
fn ring_from_params(params: &ChessParams) -> (RingOffsets, &'static [(i32, i32); 16]) {
    let ring = params.ring();
    (ring, ring.offsets())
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
/// - Without any features, `chess_response_u8` uses a straightforward
///   nested `for y { for x { ... } }` scalar loop and relies on the
///   compiler’s auto‑vectorization in release builds.
/// - With the `rayon` feature, the work is split into independent row
///   slices and processed in parallel using `rayon::par_chunks_mut`.
/// - With the `simd` feature, the inner loop over `x` is rewritten to
///   operate on `LANES` pixels at a time using portable SIMD vectors
///   (currently 16 lanes of `u8`). The ring samples and the 5‑pixel
///   local-mean cross are gathered into SIMD registers, `SR`/`DR`/`μₙ`/`μₗ`
///   are accumulated in vector lanes, and the final response is stored a
///   full vector at a time.
/// - With both `rayon` and `simd` enabled, each row is processed in
///   parallel *and* each row uses the SIMD‑accelerated inner loop.
///
/// All feature combinations produce the same output values (within a
/// small tolerance for floating‑point rounding), and differ only in
/// performance characteristics.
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
    // rayon path compiled only when feature is enabled
    #[cfg(feature = "rayon")]
    {
        compute_response_parallel(img, w, h, params)
    }
    #[cfg(not(feature = "rayon"))]
    {
        compute_response_sequential(img, w, h, params)
    }
}

/// Always uses the scalar implementation (no rayon, no SIMD); the
/// golden reference for the SIMD-equivalence tests.
#[cfg(all(test, feature = "simd"))]
fn chess_response_u8_scalar(img: &[u8], w: usize, h: usize, params: &ChessParams) -> ResponseMap {
    compute_response_sequential_scalar(img, w, h, params)
}

/// Compute the ChESS response only inside a rectangular ROI of the image.
///
/// The ROI is given in image coordinates [x0, x1) × [y0, y1) via [`Roi`]. The
/// returned [`ResponseMap`] has width (x1 - x0) and height (y1 - y0), with
/// coordinates relative to (x0, y0).
///
/// Pixels where the ChESS ring would go out of bounds (w.r.t. the *full*
/// image) are left at 0.0, and the detector ignores them. Every other pixel
/// has its full-frame response, up to the ROI's edge.
///
/// Internally this reuses the same scalar, SIMD, and optional `rayon` row
/// kernels as [`chess_response_u8`], so ROI refinement benefits from the same
/// feature combinations as the full-frame response path.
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
    let Roi { x0, y0, x1, y1 } = roi;

    // Clamp ROI to the image bounds
    let x0 = x0.min(img_w);
    let y0 = y0.min(img_h);
    let x1 = x1.min(img_w);
    let y1 = y1.min(img_h);

    if x1 <= x0 || y1 <= y0 {
        return ResponseMap {
            w: 0,
            h: 0,
            data: Vec::new(),
            chess_ring: None,
            valid: None,
        };
    }

    let patch_w = x1 - x0;
    let patch_h = y1 - y0;
    let (ring_kind, ring) = ring_from_params(params);
    let mut map = ResponseMap {
        w: patch_w,
        h: patch_h,
        data: vec![0.0f32; patch_w * patch_h],
        chess_ring: Some(ring_kind),
        valid: Some([0; 4]),
    };

    // Safe region for ring centers in *global* image coordinates
    let Some((gx0, gy0, gx1, gy1)) = ring_interior(img_w, img_h, ring_kind.radius() as usize)
    else {
        return map;
    };
    let [vx0, vx1] = [gx0, gx1].map(|x| x.clamp(x0, x1) - x0);
    let [vy0, vy1] = [gy0, gy1].map(|y| y.clamp(y0, y1) - y0);
    map.valid = Some([vx0, vy0, vx1, vy1]);

    for py in 0..patch_h {
        let gy = y0 + py;
        if gy < gy0 || gy >= gy1 {
            continue;
        }

        // Global x-range where the ring is valid on this row.
        let row_gx0 = x0.max(gx0);
        let row_gx1 = x1.min(gx1);
        if row_gx0 >= row_gx1 {
            continue;
        }

        let row = &mut map.data[py * patch_w..(py + 1) * patch_w];
        let rel_start = row_gx0 - x0;
        let rel_end = row_gx1 - x0;
        let dst_row = &mut row[rel_start..rel_end];

        #[cfg(feature = "simd")]
        {
            compute_row_range_simd(img, img_w, gy as i32, ring, dst_row, row_gx0, row_gx1);
        }

        #[cfg(not(feature = "simd"))]
        {
            compute_row_range_scalar(img, img_w, gy as i32, ring, dst_row, row_gx0, row_gx1);
        }
    }

    map
}

#[cfg(not(feature = "rayon"))]
fn compute_response_sequential(
    img: &[u8],
    w: usize,
    h: usize,
    params: &ChessParams,
) -> ResponseMap {
    let (ring_kind, ring) = ring_from_params(params);
    let mut map = ResponseMap {
        w,
        h,
        data: vec![0.0f32; w * h],
        chess_ring: Some(ring_kind),
        valid: None,
    };

    // only evaluate where full ring fits
    let Some((x0, y0, x1, y1)) = ring_interior(w, h, ring_kind.radius() as usize) else {
        return map;
    };

    for y in y0..y1 {
        let row = &mut map.data[y * w..(y + 1) * w];
        let dst_row = &mut row[x0..x1];

        #[cfg(feature = "simd")]
        {
            compute_row_range_simd(img, w, y as i32, ring, dst_row, x0, x1);
        }

        #[cfg(not(feature = "simd"))]
        {
            compute_row_range_scalar(img, w, y as i32, ring, dst_row, x0, x1);
        }
    }

    map
}

#[cfg(all(test, feature = "simd"))]
fn compute_response_sequential_scalar(
    img: &[u8],
    w: usize,
    h: usize,
    params: &ChessParams,
) -> ResponseMap {
    let (ring_kind, ring) = ring_from_params(params);
    let mut map = ResponseMap {
        w,
        h,
        data: vec![0.0f32; w * h],
        chess_ring: Some(ring_kind),
        valid: None,
    };

    // only evaluate where full ring fits
    let Some((x0, y0, x1, y1)) = ring_interior(w, h, ring_kind.radius() as usize) else {
        return map;
    };

    for y in y0..y1 {
        let row = &mut map.data[y * w..(y + 1) * w];
        let dst_row = &mut row[x0..x1];
        compute_row_range_scalar(img, w, y as i32, ring, dst_row, x0, x1);
    }

    map
}

#[cfg(feature = "rayon")]
fn compute_response_parallel(img: &[u8], w: usize, h: usize, params: &ChessParams) -> ResponseMap {
    let (ring_kind, ring) = ring_from_params(params);
    let mut map = ResponseMap {
        w,
        h,
        data: vec![0.0f32; w * h],
        chess_ring: Some(ring_kind),
        valid: None,
    };

    // only evaluate where full ring fits
    let Some((x0, y0, x1, y1)) = ring_interior(w, h, ring_kind.radius() as usize) else {
        return map;
    };

    // Parallelize over rows. We keep the exact same logic and write
    // each row's slice independently.
    let rows = map.data.par_chunks_mut(w).enumerate();
    rows.for_each(|(y, row)| {
        if !(y0..y1).contains(&y) {
            return;
        }
        let y_i = y as i32;

        let dst_row = &mut row[x0..x1];

        #[cfg(feature = "simd")]
        {
            compute_row_range_simd(img, w, y_i, ring, dst_row, x0, x1);
        }

        #[cfg(not(feature = "simd"))]
        {
            compute_row_range_scalar(img, w, y_i, ring, dst_row, x0, x1);
        }
    });

    map
}

// Fallback stub: when the `rayon` feature is off, `chess_response_u8` takes
// the sequential branch directly and never calls `compute_response_parallel`.
// The stub keeps the name defined so no `#[cfg]` guards are needed at call
// sites that are themselves already gated on `#[cfg(feature = "rayon")]`.
#[cfg(not(feature = "rayon"))]
#[cfg_attr(not(feature = "rayon"), allow(dead_code))]
fn compute_response_parallel(img: &[u8], w: usize, h: usize, params: &ChessParams) -> ResponseMap {
    compute_response_sequential(img, w, h, params)
}

/// Low-level ChESS response at a single pixel center.
///
/// This is the scalar reference implementation used by both the sequential
/// and SIMD paths:
///
/// - gathers 16 ring samples around `(x, y)` using the offsets defined in
///   [`crate::ring`],
/// - computes `SR`, `DR`, the ring mean `μₙ`, and the 5‑pixel local mean
///   `μₗ`, and
/// - returns `R = SR - DR - 16 * |μₙ - μₗ|` as a `f32`.
///
/// Callers are responsible for ensuring that `(x, y)` is far enough from the
/// image border so that all ring and 5‑pixel cross accesses are in‑bounds.
#[inline(always)]
fn chess_response_at_u8(img: &[u8], w: usize, x: i32, y: i32, ring: &[(i32, i32); 16]) -> f32 {
    // gather ring samples into i32
    let mut s = [0i32; 16];
    for k in 0..16 {
        let (dx, dy) = ring[k];
        let xx = (x + dx) as usize;
        let yy = (y + dy) as usize;
        s[k] = img[yy * w + xx] as i32;
    }

    // SR
    let mut sr = 0i32;
    for k in 0..4 {
        let a = s[k] + s[k + 8];
        let b = s[k + 4] + s[k + 12];
        sr += (a - b).abs();
    }

    // DR
    let mut dr = 0i32;
    for k in 0..8 {
        dr += (s[k] - s[k + 8]).abs();
    }

    // neighbor mean
    let sum_ring: i32 = s.iter().sum();
    let mu_n = sum_ring as f32 / 16.0;

    // local mean (5 px cross)
    let c = img[(y as usize) * w + (x as usize)] as f32;
    let n = img[((y - 1) as usize) * w + (x as usize)] as f32;
    let s0 = img[((y + 1) as usize) * w + (x as usize)] as f32;
    let e = img[(y as usize) * w + ((x + 1) as usize)] as f32;
    let w0 = img[(y as usize) * w + ((x - 1) as usize)] as f32;
    let mu_l = (c + n + s0 + e + w0) / 5.0;

    let mr = (mu_n - mu_l).abs();

    (sr as f32) - (dr as f32) - 16.0 * mr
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

// The scalar row kernel is the production path when SIMD is off; in a
// SIMD build the dense paths use `compute_row_range_simd`, so the scalar
// kernel survives only as the golden reference behind the
// `#[cfg(all(test, feature = "simd"))]` scalar response above.
#[cfg(any(not(feature = "simd"), test))]
fn compute_row_range_scalar(
    img: &[u8],
    w: usize,
    y: i32,
    ring: &[(i32, i32); 16],
    dst_row: &mut [f32],
    x_start: usize,
    x_end: usize,
) {
    for (offset, x) in (x_start..x_end).enumerate() {
        dst_row[offset] = chess_response_at_u8(img, w, x as i32, y, ring);
    }
}

#[cfg(feature = "simd")]
fn compute_row_range_simd(
    img: &[u8],
    w: usize,
    y: i32,
    ring: &[(i32, i32); 16],
    dst_row: &mut [f32],
    x_start: usize,
    x_end: usize,
) {
    let y_usize = y as usize;

    // Precompute row bases for each ring sample to avoid recomputing (y+dy)*w.
    let mut ring_bases: [isize; 16] = [0; 16];
    for k in 0..16 {
        let (dx, dy) = ring[k];
        let yy = (y + dy) as usize;
        ring_bases[k] = (yy * w) as isize + dx as isize;
    }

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
        // loads (the same bytes the scalar path read per lane) with no
        // per-lane gather.
        let row_c = y_usize * w + x;
        let c_v = U8s::from_slice(&img[row_c..row_c + LANES]).cast::<i16>();
        let n_v = U8s::from_slice(&img[row_c - w..row_c - w + LANES]).cast::<i16>();
        let s_v = U8s::from_slice(&img[row_c + w..row_c + w + LANES]).cast::<i16>();
        let e_v = U8s::from_slice(&img[row_c + 1..row_c + 1 + LANES]).cast::<i16>();
        let w_v = U8s::from_slice(&img[row_c - 1..row_c - 1 + LANES]).cast::<i16>();

        // Sum of the five 0..=255 samples fits in i16 (<= 1275) and is
        // exact in f32, so casting the integer sum and dividing by 5.0
        // reproduces the scalar `(c + n + s0 + e + w0) / 5.0` bit-for-bit.
        let local_sum = c_v + n_v + s_v + e_v + w_v;

        let mu_n = sum_ring_v.cast::<f32>() / F32s::splat(16.0);
        let mu_l = local_sum.cast::<f32>() / F32s::splat(5.0);
        let mr = (mu_n - mu_l).abs();

        // R = SR - DR - 16*MR, lane-wise in the same operation order as the
        // scalar path (plain mul/sub, no fused multiply-add), stored to the
        // contiguous output run.
        let resp = sr_v.cast::<f32>() - dr_v.cast::<f32>() - F32s::splat(16.0) * mr;
        let px = x - x_start;
        resp.copy_to_slice(&mut dst_row[px..px + LANES]);

        x += LANES;
    }

    // Tail: scalar for remaining pixels
    while x < x_end {
        let px = x - x_start;
        let resp = chess_response_at_u8(img, w, x as i32, y, ring);
        dst_row[px] = resp;
        x += 1;
    }
}

#[cfg(test)]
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
                #[cfg(feature = "simd")]
                assert_eq!(
                    chess_response_u8_scalar(&img, w, h, &params).data(),
                    map.data()
                );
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

    #[cfg(feature = "simd")]
    #[test]
    fn simd_matches_scalar_reasonably() {
        let params = ChessParams::default();
        let img = image::GrayImage::from_fn(256, 256, |x, y| image::Luma([(x ^ y) as u8]));
        let w = img.width() as usize;
        let h = img.height() as usize;

        let ref_map = chess_response_u8_scalar(img.as_raw(), w, h, &params);
        let simd_map = chess_response_u8(img.as_raw(), w, h, &params);

        let eps = 1e-3_f32;
        for (a, b) in ref_map.data().iter().zip(simd_map.data().iter()) {
            assert!((a - b).abs() <= eps, "diff: {a} vs {b}");
        }
    }

    #[cfg(all(feature = "simd", feature = "rayon"))]
    #[test]
    fn simd_parallel_matches_scalar() {
        let params = ChessParams::default();
        let img = image::GrayImage::from_fn(192, 192, |x, y| {
            image::Luma([(x.wrapping_mul(7) ^ y) as u8])
        });
        let w = img.width() as usize;
        let h = img.height() as usize;

        let ref_map = chess_response_u8_scalar(img.as_raw(), w, h, &params);
        let simd_map = chess_response_u8(img.as_raw(), w, h, &params);

        let eps = 1e-3_f32;
        for (a, b) in ref_map.data().iter().zip(simd_map.data().iter()) {
            assert!((a - b).abs() <= eps, "diff: {a} vs {b}");
        }
    }
}
