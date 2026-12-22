//! Pixel-coordinate map between two samplings of one image.

/// The map between the pixel frame of an image and that of a copy of it
/// sampled `scale` times finer, or of a tile cut out of that copy.
///
/// Both frames put pixel centres on integers, so resampling about the image
/// corner shifts the coordinates by half a pixel:
/// `fine = (coarse + 0.5)·scale − 0.5`. A tile's own coordinates start at its
/// top-left pixel, `origin` in the fine image.
///
/// The detector uses it for an upscaled image (fine) and its input
/// (coarse), and for a pyramid's base image (fine) and one of its levels
/// (coarse). [`FrameMap::IDENTITY`], the default, maps every position to
/// itself exactly.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameMap {
    scale: f32,
    origin: [i32; 2],
}

impl FrameMap {
    /// The map between an image and itself.
    pub const IDENTITY: Self = Self {
        scale: 1.0,
        origin: [0, 0],
    };

    /// The map to a copy sampled `scale` (`> 0`) times finer.
    #[inline]
    pub const fn new(scale: f32) -> Self {
        Self {
            scale,
            origin: [0, 0],
        }
    }

    /// The same map with the fine frame starting at pixel `origin` of the
    /// fine image.
    #[inline]
    pub const fn with_origin(self, origin: [i32; 2]) -> Self {
        Self { origin, ..self }
    }

    /// Position in the coarse frame of the fine position `xy`.
    #[inline]
    pub fn to_coarse(&self, xy: [f32; 2]) -> [f32; 2] {
        let inv = 1.0 / self.scale;
        let shift = 0.5 * (1.0 - inv);
        [0, 1].map(|i| (xy[i] + self.origin[i] as f32) * inv - shift)
    }

    /// Position in the fine frame of the coarse position `xy`.
    #[inline]
    pub fn to_fine(&self, xy: [f32; 2]) -> [f32; 2] {
        let shift = 0.5 * (self.scale - 1.0);
        [0, 1].map(|i| xy[i] * self.scale + shift - self.origin[i] as f32)
    }

    /// The tile origin, when both frames have the same pixel size.
    #[inline]
    pub(crate) fn translation(&self) -> Option<[i32; 2]> {
        (self.scale == 1.0).then_some(self.origin)
    }
}

impl Default for FrameMap {
    fn default() -> Self {
        Self::IDENTITY
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_pixel_areas_onto_each_other() {
        // Coarse pixel 0 covers fine pixels 0..k, whose centre is (k − 1)/2.
        for (k, centre) in [(2.0, 0.5), (3.0, 1.0), (4.0, 1.5), (8.0, 3.5)] {
            let map = FrameMap::new(k);
            assert_eq!(map.to_fine([0.0, 1.0]), [centre, centre + k]);
            let tile = map.with_origin([10, 20]);
            let fine = tile.to_fine([7.25, 9.5]);
            let back = tile.to_coarse(fine);
            assert!((back[0] - 7.25).abs() < 1e-5 && (back[1] - 9.5).abs() < 1e-5);
        }
    }

    #[test]
    fn identity_is_exact() {
        for v in [0.0f32, 1e-6, 0.1, 1234.567] {
            assert_eq!(FrameMap::IDENTITY.to_coarse([v, v]), [v, v]);
            assert_eq!(FrameMap::IDENTITY.to_fine([v, v]), [v, v]);
        }
    }
}
