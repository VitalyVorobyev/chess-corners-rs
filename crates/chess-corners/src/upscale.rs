//! The enlarged copy of the input that [`SearchScale::Double`] and above
//! search.
//!
//! A corner of a small square has no room for the detector's sampling ring of
//! radius 5 px; on an enlarged copy it has.
//!
//! [`SearchScale::Double`]: crate::SearchScale::Double

use chess_corners_core::ImageView;

use crate::ChessError;

/// Bilinear upscaling by an integer factor into `buffer`, which
/// grows on demand and keeps its allocation.
///
/// Uses the half-pixel-center convention (consistent with OpenCV's
/// `INTER_LINEAR` and `box-image-pyramid`'s downsampler).
pub(crate) fn upscale_bilinear<'a>(
    src: ImageView<'_>,
    factor: u32,
    buffer: &'a mut Vec<u8>,
) -> Result<ImageView<'a>, ChessError> {
    let (src_w, src_h, src) = (src.width(), src.height(), src.data());
    let k = factor as usize;
    let pixels = src.len().checked_mul(k * k);
    if pixels.is_none_or(|n| n > isize::MAX as usize) {
        return Err(ChessError::ImageTooLarge {
            width: src_w,
            height: src_h,
            upscale: factor,
        });
    }
    let (dst_w, dst_h) = (src_w * k, src_h * k);
    buffer.resize(dst_w * dst_h, 0);

    if src.is_empty() {
        return Ok(ImageView::from_u8_slice(dst_w, dst_h, &[]).expect("dims match"));
    }

    let inv_k = 1.0f32 / factor as f32;
    let max_x = src_w as i32 - 1;
    let max_y = src_h as i32 - 1;

    // Precompute per-column (x0, x1, wx). The pattern is periodic with
    // period k, so we only need k entries; but for clarity we compute
    // one per output column.
    let mut xw: Vec<(usize, usize, f32)> = Vec::with_capacity(dst_w);
    for x_out in 0..dst_w {
        let xf = (x_out as f32 + 0.5) * inv_k - 0.5;
        let x0 = xf.floor() as i32;
        let wx = xf - x0 as f32;
        let x0c = x0.clamp(0, max_x) as usize;
        let x1c = (x0 + 1).clamp(0, max_x) as usize;
        xw.push((x0c, x1c, wx));
    }

    for y_out in 0..dst_h {
        let yf = (y_out as f32 + 0.5) * inv_k - 0.5;
        let y0 = yf.floor() as i32;
        let wy = yf - y0 as f32;
        let y0c = y0.clamp(0, max_y) as usize;
        let y1c = (y0 + 1).clamp(0, max_y) as usize;
        let row0 = y0c * src_w;
        let row1 = y1c * src_w;
        let dst_row = y_out * dst_w;

        for (x_out, &(x0, x1, wx)) in xw.iter().enumerate().take(dst_w) {
            let i00 = src[row0 + x0] as f32;
            let i10 = src[row0 + x1] as f32;
            let i01 = src[row1 + x0] as f32;
            let i11 = src[row1 + x1] as f32;
            let top = i00 + (i10 - i00) * wx;
            let bot = i01 + (i11 - i01) * wx;
            let v = top + (bot - top) * wy;
            // Round-half-away-from-zero then clamp to u8.
            let rounded = v + 0.5;
            buffer[dst_row + x_out] = rounded.clamp(0.0, 255.0) as u8;
        }
    }

    Ok(ImageView::from_u8_slice(dst_w, dst_h, buffer).expect("dims match"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn upscale(src: &[u8], w: usize, h: usize, factor: u32) -> (usize, usize, Vec<u8>) {
        let mut buffer = Vec::new();
        let src = ImageView::from_u8_slice(w, h, src).unwrap();
        let view = upscale_bilinear(src, factor, &mut buffer).unwrap();
        (view.width(), view.height(), view.data().to_vec())
    }

    #[test]
    fn a_uniform_image_stays_uniform() {
        for (w, h) in [(8, 6), (1, 1), (0, 3)] {
            for factor in 2..=4 {
                let k = factor as usize;
                let expected = (w * k, h * k, vec![42; w * h * k * k]);
                assert_eq!(upscale(&vec![42; w * h], w, h, factor), expected);
            }
        }
    }

    #[test]
    fn a_gradient_stays_monotonic() {
        let src: Vec<u8> = (0..3).flat_map(|_| (0..8).map(|i| i * 10)).collect();
        let (w, _, out) = upscale(&src, 8, 3, 2);
        for row in out.chunks(w) {
            assert!(row.is_sorted(), "{row:?}");
        }
    }

    #[test]
    fn the_buffer_is_reused_across_calls() {
        let mut buffer = Vec::new();
        let mut address = |value: u8| {
            let src = [value; 16];
            let src = ImageView::from_u8_slice(4, 4, &src).unwrap();
            let view = upscale_bilinear(src, 2, &mut buffer).unwrap();
            view.data().as_ptr()
        };
        assert_eq!(address(10), address(200));
    }
}
