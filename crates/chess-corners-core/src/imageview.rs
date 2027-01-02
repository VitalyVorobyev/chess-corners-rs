/// A borrowed 8-bit grayscale image: `width * height` bytes, row by row.
#[derive(Copy, Clone, Debug)]
pub struct ImageView<'a> {
    pub(crate) data: &'a [u8],
    pub(crate) width: usize,
    pub(crate) height: usize,
}

impl<'a> ImageView<'a> {
    /// A view of `data`, or `None` if `data.len() != width * height`.
    pub fn new(width: usize, height: usize, data: &'a [u8]) -> Option<Self> {
        if width.checked_mul(height)? != data.len() {
            return None;
        }
        Some(Self {
            data,
            width,
            height,
        })
    }

    /// The pixels, row by row.
    #[inline]
    pub fn data(&self) -> &'a [u8] {
        self.data
    }

    /// Width in pixels.
    #[inline]
    pub fn width(&self) -> usize {
        self.width
    }

    /// Height in pixels.
    #[inline]
    pub fn height(&self) -> usize {
        self.height
    }

    /// Whether the square of half-size `radius` around the pixel `(cx, cy)`
    /// lies inside the image.
    #[inline]
    pub(crate) fn supports_patch(&self, cx: i32, cy: i32, radius: i32) -> bool {
        cx - radius >= 0
            && cy - radius >= 0
            && cx + radius < self.width as i32
            && cy + radius < self.height as i32
    }
}

#[cfg(test)]
mod tests {
    use super::ImageView;

    #[test]
    fn a_view_needs_width_times_height_bytes() {
        assert!(ImageView::new(5, 2, &[0; 10]).is_some());
        for (w, h) in [(4, 4), (2, 4), (usize::MAX, 2)] {
            assert!(ImageView::new(w, h, &[0; 10]).is_none(), "{w}x{h}");
        }
    }
}
