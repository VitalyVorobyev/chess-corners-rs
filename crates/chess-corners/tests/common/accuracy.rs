//! Boards with exactly known corners, board-free textures, and the scorer
//! that compares detections with the truth. Shared by
//! `examples/levels_report.rs` and `tests/level_contract.rs` via `#[path]`.
//!
//! Truth and detections use the same coordinates: pixel centres on integers.

use chess_corners::{CornerDescriptor, Detector, DetectorConfig};
use chess_corners_testutil::{add_gaussian_noise, optical_chessboard, textured_image, Lattice};

/// Corners closer than this to the image border are not scored: a detector
/// seeding at quarter resolution cannot reach them.
pub const MARGIN: f32 = 40.0;
/// A detection within this distance of a true corner may be matched to it, px.
pub const MATCH_RADIUS: f32 = 1.0;
/// Pixel noise on the textures, gray levels.
pub const TEXTURE_NOISE: f32 = 2.0;

/// Lens blur, contrast and pixel noise.
#[derive(Clone, Copy, Debug)]
pub struct Condition {
    pub name: &'static str,
    /// Gaussian lens PSF σ, px (the pixel aperture comes on top).
    pub blur: f32,
    /// Pixel noise σ, gray levels.
    pub noise: f32,
    pub dark: u8,
    pub bright: u8,
}

const fn condition(
    name: &'static str,
    blur: f32,
    noise: f32,
    (dark, bright): (u8, u8),
) -> Condition {
    Condition {
        name,
        blur,
        noise,
        dark,
        bright,
    }
}

pub const SHARP: Condition = condition("sharp", 0.7, 2.0, (40, 200));
pub const BLURRED: Condition = condition("blurred", 1.5, 3.0, (40, 200));
pub const DEFOCUSED: Condition = condition("defocused", 2.5, 3.0, (40, 200));
pub const LOW_CONTRAST: Condition = condition("low_contrast", 0.7, 5.0, (100, 140));

/// Board pose in the image plane.
#[derive(Clone, Copy, Debug)]
pub struct Pose {
    pub name: &'static str,
    /// Angle of the first lattice axis from the image x axis, degrees.
    pub rotation: f32,
    /// Angle between the lattice axes, degrees (90: square cells).
    pub axis_angle: f32,
    /// Position of one corner within its pixel, px.
    pub phase: (f32, f32),
}

const fn pose(name: &'static str, rotation: f32, axis_angle: f32, phase: (f32, f32)) -> Pose {
    Pose {
        name,
        rotation,
        axis_angle,
        phase,
    }
}

/// A board on the pixel grid shows every corner at the same subpixel phase,
/// so it appears three times; an oblique one sweeps all phases by itself.
pub const POSES: [Pose; 6] = [
    pose("aligned_a", 0.0, 90.0, (0.1, 0.35)),
    pose("aligned_b", 0.0, 90.0, (0.5, 0.8)),
    pose("aligned_c", 0.0, 90.0, (0.85, 0.05)),
    pose("rotated_12", 12.0, 90.0, (0.3, 0.6)),
    pose("rotated_45", 45.0, 90.0, (0.7, 0.2)),
    pose("sheared", 20.0, 65.0, (0.9, 0.4)),
];

/// A rendered board and all its corners in and just around the image.
pub struct Board {
    /// Image side, px.
    pub size: usize,
    pub image: Vec<u8>,
    pub corners: Vec<(f32, f32)>,
}

/// Render a `size × size` image of the board with `cell`-px cells. The noise
/// differs between boards and is the same on every run.
pub fn render_board(size: usize, cell: u32, condition: &Condition, pose: &Pose) -> Board {
    let centre = (size / 2) as f32;
    let lattice = Lattice::new(cell as f32, (centre + pose.phase.0, centre + pose.phase.1))
        .rotated(pose.rotation.to_radians())
        .with_axis_angle(pose.axis_angle.to_radians());
    let mut image = optical_chessboard(
        size,
        &lattice,
        condition.blur,
        condition.dark,
        condition.bright,
    );
    let seed = u64::from(cell)
        ^ u64::from(condition.blur.to_bits()) << 8
        ^ u64::from(pose.phase.0.to_bits()) << 32
        ^ u64::from(condition.dark);
    add_gaussian_noise(&mut image, condition.noise, seed);
    Board {
        size,
        image,
        corners: lattice.corners_within(size, -MATCH_RADIUS),
    }
}

/// `size × size` board-free texture `seed` with pixel noise.
pub fn render_texture(size: usize, seed: u64) -> Vec<u8> {
    let mut image = textured_image(size, size, seed);
    add_gaussian_noise(&mut image, TEXTURE_NOISE, seed);
    image
}

/// Detect on a square image.
pub fn detect(config: &DetectorConfig, image: &[u8], size: usize) -> Vec<CornerDescriptor> {
    Detector::new(*config)
        .expect("valid config")
        .detect_u8(image, size as u32, size as u32)
        .expect("image matches its size")
}

/// Detections compared with the truth, over one or more boards.
#[derive(Clone, Debug, Default)]
pub struct Score {
    /// True corners scored.
    pub truth: usize,
    /// Unmatched detections in the scored area, duplicates included.
    pub false_corners: usize,
    /// Detection minus truth for every matched corner, px.
    pub errors: Vec<[f64; 2]>,
}

impl Score {
    /// Score the detections on one board.
    pub fn of(board: &Board, detections: &[CornerDescriptor]) -> Self {
        let scored = MARGIN..=(board.size as f32 - 1.0 - MARGIN);
        let inside = |x: f32, y: f32| scored.contains(&x) && scored.contains(&y);
        let assigned = match_one_to_one(&board.corners, detections);
        let mut score = Self::default();
        for (&(x, y), detection) in board.corners.iter().zip(&assigned.of_corner) {
            if inside(x, y) {
                score.truth += 1;
                if let Some(d) = detection.map(|i| &detections[i]) {
                    score.push_error((x, y), d);
                }
            }
        }
        score.false_corners = detections
            .iter()
            .zip(&assigned.detection_used)
            .filter(|(d, &used)| !used && inside(d.x, d.y))
            .count();
        score
    }

    /// Record that `detection` is the true corner `(x, y)`.
    pub fn push_error(&mut self, (x, y): (f32, f32), detection: &CornerDescriptor) {
        self.errors.push([
            f64::from(detection.x) - f64::from(x),
            f64::from(detection.y) - f64::from(y),
        ]);
    }

    pub fn merge(&mut self, other: &Self) {
        self.truth += other.truth;
        self.false_corners += other.false_corners;
        self.errors.extend_from_slice(&other.errors);
    }

    pub fn recall(&self) -> f64 {
        self.errors.len() as f64 / self.truth as f64
    }

    /// False corners per true corner.
    pub fn false_rate(&self) -> f64 {
        self.false_corners as f64 / self.truth as f64
    }

    /// RMS error per axis, px. Only matched corners count, so the value is at
    /// most `MATCH_RADIUS / √2` and flatters a detector with low recall.
    pub fn rms_per_axis(&self) -> Option<f64> {
        let sum: f64 = self.errors.iter().map(|e| e[0] * e[0] + e[1] * e[1]).sum();
        self.mean_of(sum / 2.0).map(f64::sqrt)
    }

    /// Mean signed error along x and y, px.
    pub fn mean_offset(&self) -> Option<[f64; 2]> {
        let x = self.mean_of(self.errors.iter().map(|e| e[0]).sum())?;
        let y = self.mean_of(self.errors.iter().map(|e| e[1]).sum())?;
        Some([x, y])
    }

    /// Median error distance, px.
    pub fn median(&self) -> Option<f64> {
        self.percentile(0.5)
    }

    /// 95th percentile of the error distance, px.
    pub fn p95(&self) -> Option<f64> {
        self.percentile(0.95)
    }

    fn percentile(&self, fraction: f64) -> Option<f64> {
        let mut distances: Vec<f64> = self.errors.iter().map(|e| e[0].hypot(e[1])).collect();
        distances.sort_by(f64::total_cmp);
        let rank = (fraction * distances.len() as f64).ceil() as usize;
        distances.get(rank.checked_sub(1)?).copied()
    }

    fn mean_of(&self, sum: f64) -> Option<f64> {
        (!self.errors.is_empty()).then_some(sum / self.errors.len() as f64)
    }
}

pub struct Assignment {
    /// Per true corner, the index of its detection.
    pub of_corner: Vec<Option<usize>>,
    pub detection_used: Vec<bool>,
}

/// Pair corners and detections within [`MATCH_RADIUS`], closest pairs first,
/// each used at most once.
pub fn match_one_to_one(corners: &[(f32, f32)], detections: &[CornerDescriptor]) -> Assignment {
    let mut by_y: Vec<usize> = (0..corners.len()).collect();
    by_y.sort_by(|&a, &b| corners[a].1.total_cmp(&corners[b].1));
    let mut pairs = Vec::new();
    for (i, d) in detections.iter().enumerate() {
        let first = by_y.partition_point(|&c| corners[c].1 < d.y - MATCH_RADIUS);
        for &c in &by_y[first..] {
            let (x, y) = corners[c];
            if y > d.y + MATCH_RADIUS {
                break;
            }
            let distance = (x - d.x).hypot(y - d.y);
            if distance <= MATCH_RADIUS {
                pairs.push((distance, c, i));
            }
        }
    }
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0).then((a.1, a.2).cmp(&(b.1, b.2))));
    let mut out = Assignment {
        of_corner: vec![None; corners.len()],
        detection_used: vec![false; detections.len()],
    };
    for (_, c, i) in pairs {
        if out.of_corner[c].is_none() && !out.detection_used[i] {
            out.of_corner[c] = Some(i);
            out.detection_used[i] = true;
        }
    }
    out
}
