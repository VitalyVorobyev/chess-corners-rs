//! The fit of the two grid axes at each corner.

use super::{disk_fit, ring_fit, OrientationMethod, TwoAxisFit};
use crate::detect::chess::ring::RING;
use crate::detect::{AxisEstimate, Corner, CornerDescriptor};
use crate::imageview::ImageView;
#[cfg(feature = "rayon")]
use rayon::prelude::*;
#[cfg(feature = "tracing")]
use tracing::instrument;

/// Fit the directions of the two grid axes at each of `corners`, whose
/// positions are pixels of `image`.
///
/// Returns one descriptor per corner, in input order, with the conventions
/// documented on [`CornerDescriptor`]. A corner's axes depend on the image
/// around it, not on the other corners.
///
/// With `method` `None` the fit, which is the largest cost per corner, is
/// skipped and every descriptor has `axes: None`.
#[cfg_attr(
    feature = "tracing",
    instrument(
        level = "info",
        skip(image, corners),
        fields(corners = corners.len(), method = ?method)
    )
)]
pub fn describe_corners(
    image: ImageView<'_>,
    corners: Vec<Corner>,
    method: Option<OrientationMethod>,
) -> Vec<CornerDescriptor> {
    let describe = |c: Corner| CornerDescriptor {
        x: c.x,
        y: c.y,
        response: c.strength,
        axes: method.map(|method| {
            let fit = fit_axes_at_point(image, c.x, c.y, method);
            [
                AxisEstimate::new(fit.theta1, fit.fit_std_error_theta1),
                AxisEstimate::new(fit.theta2, fit.fit_std_error_theta2),
            ]
        }),
    };

    #[cfg(feature = "rayon")]
    {
        corners.into_par_iter().map(describe).collect()
    }
    #[cfg(not(feature = "rayon"))]
    {
        corners.into_iter().map(describe).collect()
    }
}

/// Fit the two axes at the position `(cx, cy)` of `image`.
///
/// [`OrientationMethod::RingFit`] samples the 16 points of the ChESS ring;
/// [`OrientationMethod::DiskFit`] chooses its own support.
pub fn fit_axes_at_point(
    image: ImageView<'_>,
    cx: f32,
    cy: f32,
    method: OrientationMethod,
) -> TwoAxisFit {
    match method {
        OrientationMethod::RingFit => {
            let samples = RING.map(|(dx, dy)| {
                let (x, y) = (cx + dx as f32, cy + dy as f32);
                sample_bilinear(image.data, image.width, image.height, x, y)
            });
            ring_fit::fit_ring(&samples)
        }
        OrientationMethod::DiskFit => disk_fit::fit(image, cx, cy),
    }
}

fn sample_bilinear(img: &[u8], w: usize, h: usize, x: f32, y: f32) -> f32 {
    if w == 0 || h == 0 {
        return 0.0;
    }

    let max_x = (w - 1) as f32;
    let max_y = (h - 1) as f32;
    let xf = x.clamp(0.0, max_x);
    let yf = y.clamp(0.0, max_y);

    let x0 = xf.floor() as usize;
    let y0 = yf.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);

    let wx = xf - x0 as f32;
    let wy = yf - y0 as f32;

    let i00 = img[y0 * w + x0] as f32;
    let i10 = img[y0 * w + x1] as f32;
    let i01 = img[y1 * w + x0] as f32;
    let i11 = img[y1 * w + x1] as f32;

    let i0 = i00 * (1.0 - wx) + i10 * wx;
    let i1 = i01 * (1.0 - wx) + i11 * wx;
    i0 * (1.0 - wy) + i1 * wy
}
