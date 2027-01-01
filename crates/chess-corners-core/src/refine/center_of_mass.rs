//! Center-of-mass refiner: 5×5 weighted centroid on the response map.
//!
//! The library default subpixel refiner. Operates on the dense ChESS
//! response map (not the image intensity patch); cheapest of the
//! built-in refiners.

use super::{CornerRefiner, RefineContext, RefineResult, RefineStatus, Refiner};

/// Half-width of the centroid window, in pixels of the response map.
const RADIUS: i32 = 2;

/// Center-of-mass subpixel refiner.
///
/// Computes a response-weighted centroid in a 5×5 window around the seed
/// position on the ChESS response map. Only positive response values
/// contribute to the centroid; a window with no positive response returns
/// [`RefineStatus::IllConditioned`] at the unchanged seed. The cheapest
/// built-in refiner.
#[derive(Clone, Copy, Debug, Default)]
pub struct CenterOfMassRefiner;

impl CornerRefiner for CenterOfMassRefiner {
    #[inline]
    fn radius(&self) -> i32 {
        RADIUS
    }

    fn refine(&mut self, seed_xy: [f32; 2], ctx: RefineContext<'_>) -> RefineResult {
        let resp = match ctx.response {
            Some(r) => r,
            None => return RefineResult::unmoved(seed_xy, 0.0, RefineStatus::Rejected),
        };

        let [x, y] = ctx
            .response_frame
            .to_fine(seed_xy)
            .map(|v| v.round() as i32);
        let r = RADIUS;

        let mut sx = 0.0;
        let mut sy = 0.0;
        let mut sw = 0.0;

        let w = resp.w as i32;
        let h = resp.h as i32;

        if x < r || y < r || x >= w - r || y >= h - r {
            return RefineResult::unmoved(seed_xy, 0.0, RefineStatus::OutOfBounds);
        }

        for dy in -r..=r {
            let yy = (y + dy).clamp(0, h - 1) as usize;
            for dx in -r..=r {
                let xx = (x + dx).clamp(0, w - 1) as usize;
                let w_px = resp.at(xx, yy).max(0.0);
                sx += (xx as f32) * w_px;
                sy += (yy as f32) * w_px;
                sw += w_px;
            }
        }

        if sw > 0.0 {
            let xy = [sx / sw, sy / sw];
            RefineResult::accepted(ctx.response_frame.to_coarse(xy), sw)
        } else {
            // No positive response in the window: there is no mass to
            // take a centroid of, so the seed cannot be refined.
            RefineResult::unmoved(seed_xy, 0.0, RefineStatus::IllConditioned)
        }
    }

    fn fork(&self) -> Refiner {
        Refiner::CenterOfMass(Self)
    }

    fn cost_ns(&self) -> u32 {
        20
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ResponseMap;

    #[test]
    fn center_of_mass_matches_expected_centroid() {
        let mut resp = ResponseMap::new(7, 7, vec![0.0; 49]);
        resp.data[3 * 7 + 3] = 10.0;
        resp.data[3 * 7 + 4] = 5.0;
        resp.data[4 * 7 + 3] = 5.0;
        resp.data[4 * 7 + 4] = 2.0;

        let ctx = RefineContext::new(None, Some(&resp));
        let res = CenterOfMassRefiner.refine([3.0, 3.0], ctx);
        assert_eq!(res.status, RefineStatus::Accepted);

        let mut sx = 0.0;
        let mut sy = 0.0;
        let mut sw = 0.0;
        for dy in -2..=2 {
            for dx in -2..=2 {
                let xx = (3 + dx) as usize;
                let yy = (3 + dy) as usize;
                let w_px = resp.at(xx, yy).max(0.0);
                sx += xx as f32 * w_px;
                sy += yy as f32 * w_px;
                sw += w_px;
            }
        }
        let expected = [sx / sw, sy / sw];
        assert!((res.x - expected[0]).abs() < 1e-4);
        assert!((res.y - expected[1]).abs() < 1e-4);
    }

    #[test]
    fn window_without_positive_response_is_ill_conditioned() {
        // Zero and negative response everywhere in the window; a positive
        // value just outside it must not count.
        let mut resp = ResponseMap::new(7, 7, vec![-3.0; 49]);
        resp.data[3 * 7 + 3] = 0.0;
        resp.data[3 * 7 + 6] = 50.0;

        let ctx = RefineContext::new(None, Some(&resp));
        let res = CenterOfMassRefiner.refine([3.2, 2.9], ctx);
        assert_eq!(res.status, RefineStatus::IllConditioned);
        assert_eq!([res.x, res.y], [3.2, 2.9]);
        assert_eq!(res.score, 0.0);
    }
}
