//! Corner merging: spatial-index and naive-fallback implementations.
use super::Corner;

#[cfg(feature = "tracing")]
use tracing::instrument;

/// Corners within this distance of each other are one, in pixels.
pub const MERGE_RADIUS: f32 = 3.0;

/// Merge corners within a given radius, keeping the strongest response.
///
/// Each corner joins the **first** kept corner within `radius` of it,
/// replacing that corner (position included) when it is stronger; a corner
/// with no kept corner within `radius` is kept itself. A `radius` that is
/// not finite or not positive disables merging and returns every corner.
///
/// The result, order included, is that of testing each corner against every
/// kept corner in turn. Kept corners are indexed by position, so the
/// expected cost is `O(N)` in the number of corners, and memory is `O(N)`
/// whatever the radius or the extent of the corner cloud.
#[cfg_attr(feature = "tracing", instrument(level = "info", skip(corners)))]
pub fn merge_corners(corners: &mut Vec<Corner>, radius: f32) -> Vec<Corner> {
    let n = corners.len();
    if n == 0 {
        return Vec::new();
    }
    if !radius.is_finite() || radius <= 0.0 {
        return std::mem::take(corners);
    }

    let r2 = radius * radius;
    // The index needs finite cells, and a radius whose square overflows
    // reaches past its 3×3 neighbourhood.
    if !r2.is_finite() || corners.iter().any(|c| !(c.x + c.y).is_finite()) {
        return merge_corners_naive(corners, r2);
    }

    let mut index = CellIndex::new(n, radius);
    let mut out: Vec<Corner> = Vec::with_capacity(n);
    for c in corners.drain(..) {
        let first = index.neighbours(&c).filter(|&i| within(&c, &out[i], r2));
        match first.min() {
            Some(i) if c.strength > out[i].strength => {
                index.remove(i, &out[i]);
                index.insert(i, &c);
                out[i] = c;
            }
            Some(_) => {}
            None => {
                index.insert(out.len(), &c);
                out.push(c);
            }
        }
    }
    out
}

/// Whether `a` and `b` are within the merge radius of each other.
#[inline]
fn within(a: &Corner, b: &Corner, r2: f32) -> bool {
    let dx = a.x - b.x;
    let dy = a.y - b.y;
    dx * dx + dy * dy <= r2
}

/// Hash index of kept corners by square grid cell: `buckets` hold the heads
/// of chains linked through `next`, one link per kept corner.
///
/// Cells that share a bucket share a chain. A lookup therefore yields a
/// superset of the corners in the cells it visits, possibly with repeats,
/// and callers test the distance themselves.
struct CellIndex {
    inv_cell: f64,
    /// `64 − log2(buckets.len())`: a hash's top bits select its bucket.
    shift: u32,
    buckets: Vec<u32>,
    next: Vec<u32>,
}

impl CellIndex {
    /// End of a chain.
    const NIL: u32 = u32::MAX;

    /// Index for up to `n ≥ 1` kept corners and merge radius `radius`.
    fn new(n: usize, radius: f32) -> Self {
        // Slightly wider than the radius, so that two corners `within`
        // accepts lie in the same or adjacent cells despite the rounding of
        // the squared distance. The floor covers radii so small that their
        // square underflows to zero, as does that of nearby differences.
        let cell = (f64::from(radius) * 1.001).max(1e-18);
        let buckets = (2 * n).next_power_of_two();
        Self {
            inv_cell: 1.0 / cell,
            shift: 64 - buckets.trailing_zeros(),
            buckets: vec![Self::NIL; buckets],
            next: vec![Self::NIL; n],
        }
    }

    #[inline]
    fn cell(&self, c: &Corner) -> [i64; 2] {
        [c.x, c.y].map(|v| (f64::from(v) * self.inv_cell).floor() as i64)
    }

    #[inline]
    fn bucket(&self, [cx, cy]: [i64; 2]) -> usize {
        let hash = (cx as u64)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add((cy as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F));
        (hash >> self.shift) as usize
    }

    /// Kept corners in the 3×3 cells around `c`, in no particular order.
    fn neighbours<'a>(&'a self, c: &Corner) -> impl Iterator<Item = usize> + 'a {
        let [cx, cy] = self.cell(c);
        (-1..=1)
            .flat_map(move |dy| (-1..=1).map(move |dx| [dx, dy]))
            .flat_map(move |[dx, dy]| {
                let cell = [cx.wrapping_add(dx), cy.wrapping_add(dy)];
                self.chain(self.buckets[self.bucket(cell)])
            })
    }

    /// The corners linked from `head` on.
    fn chain(&self, head: u32) -> impl Iterator<Item = usize> + '_ {
        let link = |i: u32| (i != Self::NIL).then_some(i as usize);
        std::iter::successors(link(head), move |&i| link(self.next[i]))
    }

    /// Add kept corner `i` at the position of `c`.
    fn insert(&mut self, i: usize, c: &Corner) {
        let bucket = self.bucket(self.cell(c));
        self.next[i] = self.buckets[bucket];
        self.buckets[bucket] = i as u32;
    }

    /// Remove kept corner `i`, inserted at the position of `c`.
    fn remove(&mut self, i: usize, c: &Corner) {
        let bucket = self.bucket(self.cell(c));
        let previous = self
            .chain(self.buckets[bucket])
            .find(|&j| self.next[j] == i as u32);
        match previous {
            Some(j) => self.next[j] = self.next[i],
            None => self.buckets[bucket] = self.next[i],
        }
    }
}

/// Naive O(N²) merge: the definition of the result, and the fallback for
/// inputs [`CellIndex`] cannot hold (non-finite coordinates, or a radius
/// whose square overflows).
fn merge_corners_naive(corners: &mut Vec<Corner>, r2: f32) -> Vec<Corner> {
    let mut out: Vec<Corner> = Vec::new();
    'outer: for c in corners.drain(..) {
        for o in &mut out {
            if within(&c, o, r2) {
                if c.strength > o.strength {
                    *o = c;
                }
                continue 'outer;
            }
        }
        out.push(c);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_corners_prefers_stronger_entries() {
        let mut corners = vec![
            Corner::new(10.0, 10.0, 1.0),
            Corner::new(11.0, 11.0, 5.0),
            Corner::new(20.0, 20.0, 3.0),
        ];
        let merged = merge_corners(&mut corners, 2.5);
        assert_eq!(merged.len(), 2);
        assert!(merged.iter().any(|c| (c.x - 11.0).abs() < 1e-6
            && (c.y - 11.0).abs() < 1e-6
            && (c.strength - 5.0).abs() < 1e-6));
        assert!(merged
            .iter()
            .any(|c| (c.x - 20.0).abs() < 1e-6 && (c.y - 20.0).abs() < 1e-6));
    }

    /// Cheap LCG so we can run a deterministic randomized equivalence
    /// test without pulling in `rand` as a dev-dep.
    fn lcg(state: &mut u64) -> u32 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (*state >> 33) as u32
    }

    fn rand_corners(seed: u64, n: usize, span: f32) -> Vec<Corner> {
        let mut state = seed.wrapping_add(0x9E3779B97F4A7C15);
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let rx = lcg(&mut state) as f32 / u32::MAX as f32;
            let ry = lcg(&mut state) as f32 / u32::MAX as f32;
            let rs = lcg(&mut state) as f32 / u32::MAX as f32;
            out.push(Corner::new(rx * span, ry * span, rs * 100.0));
        }
        out
    }

    fn bits(corners: &[Corner]) -> Vec<[u32; 3]> {
        corners
            .iter()
            .map(|c| [c.x, c.y, c.strength].map(f32::to_bits))
            .collect()
    }

    fn assert_matches_naive(corners: &[Corner], radius: f32, what: &str) {
        let indexed = merge_corners(&mut corners.to_vec(), radius);
        let naive = merge_corners_naive(&mut corners.to_vec(), radius * radius);
        assert_eq!(bits(&indexed), bits(&naive), "{what}, radius={radius}");
    }

    /// Radii down to where their square underflows and up to where it
    /// overflows.
    const RADII: [f32; 12] = [
        1e-30, 1e-20, 1e-6, 1e-3, 0.1, 0.5, 1.0, 2.5, 6.0, 40.0, 1e4, 1e20,
    ];

    /// The result equals the naive scan's bit for bit, order included.
    #[test]
    fn merge_matches_naive_scan_on_random_corners() {
        for seed in [1u64, 7, 42, 123, 1729] {
            for n in [1usize, 2, 16, 256, 1024] {
                for span in [1e-19f32, 0.01, 50.0, 3000.0] {
                    let mut corners = rand_corners(seed, n, span);
                    // Negative coordinates and exact duplicates too.
                    for c in corners.iter_mut().step_by(3) {
                        c.x -= 0.5 * span;
                        c.y -= 0.5 * span;
                    }
                    let copies: Vec<Corner> = corners.iter().step_by(5).cloned().collect();
                    corners.extend(copies);
                    for radius in RADII {
                        assert_matches_naive(
                            &corners,
                            radius,
                            &format!("seed={seed}, n={n}, span={span}"),
                        );
                    }
                }
            }
        }
    }

    /// Corners spaced by the merge radius itself, where the distance test
    /// and the cell boundaries both sit on rounding ties.
    #[test]
    fn merge_matches_naive_scan_at_the_radius() {
        let mut state = 99u64;
        for radius in [1e-3f32, 0.1, 0.3, 1.0, 3.0] {
            for offset in [0.0f32, 0.05, 700.3, 2047.9] {
                let corners: Vec<Corner> = (0..600)
                    .map(|_| {
                        let mut at = || offset + (lcg(&mut state) % 24) as f32 * radius;
                        let (x, y) = (at(), at());
                        Corner::new(x, y, (lcg(&mut state) % 100) as f32)
                    })
                    .collect();
                assert_matches_naive(&corners, radius, &format!("offset={offset}"));
            }
        }
    }

    /// Memory follows the number of corners, not the area they span in
    /// units of the radius.
    #[test]
    fn tiny_radius_on_a_large_frame_keeps_every_corner() {
        let corners = vec![
            Corner::new(0.0, 0.0, 1.0),
            Corner::new(4000.0, 3000.0, 2.0),
            Corner::new(4000.0, 3000.0, 3.0),
        ];
        for radius in [1e-3, f32::MIN_POSITIVE] {
            let merged = merge_corners(&mut corners.clone(), radius);
            assert_eq!(
                bits(&merged),
                bits(&[corners[0].clone(), corners[2].clone()])
            );
        }
    }

    #[test]
    fn merge_corners_handles_empty_and_zero_radius() {
        let mut empty: Vec<Corner> = Vec::new();
        let merged = merge_corners(&mut empty, 1.0);
        assert!(merged.is_empty());

        let mut few = vec![Corner::new(1.0, 1.0, 1.0), Corner::new(1.5, 1.5, 2.0)];
        // Zero radius is a no-op merge — every input survives.
        let merged = merge_corners(&mut few, 0.0);
        assert_eq!(merged.len(), 2);
    }
}
