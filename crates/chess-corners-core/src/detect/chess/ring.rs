//! The 16-sample ring of the ChESS detector.

/// Largest distance of a ring sample from the centre, along x or y, in pixels.
pub(crate) const RING_RADIUS: usize = 5;

/// Offsets of the ring samples, clockwise from the top: the FAST-16 pattern
/// scaled to radius 5 and rounded, as in the paper.
pub(crate) const RING: [(i32, i32); 16] = [
    (0, -5),
    (2, -5),
    (3, -3),
    (5, -2),
    (5, 0),
    (5, 2),
    (3, 3),
    (2, 5),
    (0, 5),
    (-2, 5),
    (-3, 3),
    (-5, 2),
    (-5, 0),
    (-5, -2),
    (-3, -3),
    (-2, -5),
];
