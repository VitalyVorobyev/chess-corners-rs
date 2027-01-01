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
}

/// The owned pixels of one pyramid level.
#[derive(Clone, Debug)]
pub(crate) struct ImageBuffer {
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) data: Vec<u8>,
}

impl ImageBuffer {
    /// A black image.
    pub(crate) fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            data: vec![0; width.saturating_mul(height)],
        }
    }

    pub(crate) fn as_view(&self) -> ImageView<'_> {
        ImageView::new(self.width, self.height, &self.data).unwrap()
    }
}
