//! The images in `testimages/` with the reference corners of their boards
//! (`tests/fixtures/<image>.txt`), for `tests/level_contract.rs` and
//! `examples/levels_report.rs`.
//!
//! The reference is a model of the whole board: a homography with cubic lens
//! terms, plus the measured line spacing on `large`, fitted to the corners of
//! three localizers (OpenCV's `cornerSubPix`, the saddle-point refiner and the
//! Radon peak fit). Every corner was then checked by eye. The marker outlines
//! follow from the same model and the decoded marker IDs.

use std::path::Path;

use chess_corners::CornerDescriptor;
use image::{DynamicImage, ImageReader};

use crate::accuracy::{match_one_to_one, Score};

pub const PHOTOS: [&str; 3] = ["small", "mid", "large"];

/// A detection this close to a corner of unknown position is not scored, px.
const IGNORE_RADIUS: f32 = 2.0;

pub struct Photo {
    pub name: &'static str,
    pub image: DynamicImage,
    corners: Vec<(f32, f32)>,
    /// Corners whose position cannot be judged by eye.
    ignored: Vec<(f32, f32)>,
    /// Outlines of the ArUco markers, vertices in order.
    markers: Vec<[(f32, f32); 4]>,
}

/// Detections compared with the board of a [`Photo`].
pub struct PhotoScore {
    /// Recall, error and false corners of the board.
    pub board: Score,
    /// Detections inside markers: neither board corners nor counted as false.
    pub in_markers: usize,
}

impl Photo {
    pub fn load(name: &'static str) -> Self {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let path = root.join(format!("../../testimages/{name}.png"));
        let image = ImageReader::open(&path)
            .unwrap_or_else(|e| panic!("open {}: {e}", path.display()))
            .decode()
            .unwrap_or_else(|e| panic!("decode {}: {e}", path.display()));
        let mut photo = Self {
            name,
            image,
            corners: Vec::new(),
            ignored: Vec::new(),
            markers: Vec::new(),
        };
        photo.read_reference(&root.join(format!("tests/fixtures/{name}.txt")));
        photo
    }

    fn read_reference(&mut self, path: &Path) {
        let text = std::fs::read_to_string(path)
            .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        for line in text.lines().filter(|l| !l.starts_with('#')) {
            let (kind, numbers) = line.split_once(' ').expect("a kind and numbers");
            let numbers: Vec<f32> = numbers
                .split(' ')
                .map(|n| n.parse().expect("a number"))
                .collect();
            let points: Vec<(f32, f32)> = numbers.chunks(2).map(|p| (p[0], p[1])).collect();
            match kind {
                "corner" => self.corners.push(points[0]),
                "ignore" => self.ignored.push(points[0]),
                "marker" => self.markers.push(points.try_into().expect("four vertices")),
                _ => panic!("{}: unknown kind {kind}", path.display()),
            }
        }
    }

    pub fn score(&self, detections: &[CornerDescriptor]) -> PhotoScore {
        let assigned = match_one_to_one(&self.corners, detections);
        let mut out = PhotoScore {
            board: Score {
                truth: self.corners.len(),
                ..Score::default()
            },
            in_markers: 0,
        };
        for (corner, detection) in self.corners.iter().zip(&assigned.of_corner) {
            if let Some(i) = *detection {
                out.board.push_error(*corner, &detections[i]);
            }
        }
        for (d, &used) in detections.iter().zip(&assigned.detection_used) {
            let near = |&(x, y): &(f32, f32)| (x - d.x).hypot(y - d.y) <= IGNORE_RADIUS;
            if used || self.ignored.iter().any(near) {
                continue;
            }
            if self.markers.iter().any(|m| contains(m, (d.x, d.y))) {
                out.in_markers += 1;
            } else {
                out.board.false_corners += 1;
            }
        }
        out
    }
}

/// Whether `p` lies inside a convex quadrilateral.
fn contains(quad: &[(f32, f32); 4], p: (f32, f32)) -> bool {
    let side = |i: usize| {
        let (a, b) = (quad[i], quad[(i + 1) % 4]);
        (b.0 - a.0) * (p.1 - a.1) - (b.1 - a.1) * (p.0 - a.0)
    };
    (0..4).all(|i| side(i) > 0.0) || (0..4).all(|i| side(i) < 0.0)
}
