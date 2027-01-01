//! Accuracy of [`OrientationMethod::DiskFit`] on rendered boards with known
//! axes, through the public API.

use chess_corners_core::internal::fit_axes_at_point;
use chess_corners_core::{describe_corners, Corner, ImageView, OrientationMethod};
use chess_corners_testutil::{add_gaussian_noise, line_delta, optical_chessboard, Lattice};

const SIZE: usize = 121;

/// Generate a synthetic chessboard corner image of `size × size` pixels.
/// The intensity model is `128 + 80·tanh(d0/width)·tanh(d1/width)` where
/// `d0`, `d1` are signed perpendicular distances to the two crossing lines.
fn synthetic_corner(size: usize, theta0: f32, theta1: f32, width: f32) -> Vec<u8> {
    let cx = (size / 2) as f32;
    let cy = cx;
    let (s0, c0) = theta0.sin_cos();
    let (s1, c1) = theta1.sin_cos();
    let mut img = vec![0u8; size * size];
    for y in 0..size {
        for x in 0..size {
            let dx = x as f32 - cx;
            let dy = y as f32 - cy;
            let d0 = -s0 * dx + c0 * dy;
            let d1 = -s1 * dx + c1 * dy;
            let q = (d0 / width).tanh() * (d1 / width).tanh();
            let val = 128.0 + 80.0 * q;
            img[y * size + x] = val.round().clamp(0.0, 255.0) as u8;
        }
    }
    img
}

/// Max angular error between two axis pairs — tests both direct and swapped.
fn pair_err(a0: f32, a1: f32, b0: f32, b1: f32) -> f32 {
    let direct = line_delta(a0, b0).max(line_delta(a1, b1));
    let swapped = line_delta(a0, b1).max(line_delta(a1, b0));
    direct.min(swapped)
}

/// Worst axis error, in degrees, of `method` over the corners of a board
/// that lie at least `margin` px inside the image.
fn worst_error(img: &[u8], lattice: &Lattice, margin: f32, method: OrientationMethod) -> f32 {
    let view = ImageView::from_u8_slice(SIZE, SIZE, img).expect("view dims match buffer");
    let (t1, t2) = (lattice.rotation, lattice.rotation + lattice.axis_angle);
    let corners = lattice.corners_within(SIZE, margin);
    assert!(corners.len() >= 4, "too few corners: {}", corners.len());
    corners
        .iter()
        .map(|&(x, y)| {
            let fit = fit_axes_at_point(view, x, y, method);
            pair_err(fit.theta1, fit.theta2, t1, t2).to_degrees()
        })
        .fold(0.0, f32::max)
}

fn board(cell: f32, rotation_deg: f32, axis_angle_deg: f32) -> Lattice {
    Lattice::new(cell, (60.3, 60.7))
        .rotated(rotation_deg.to_radians())
        .with_axis_angle(axis_angle_deg.to_radians())
}

#[test]
fn disk_fit_is_accurate_across_rotation_skew_and_blur() {
    for rotation in [0.0, 17.0, 33.0] {
        for (axis_angle, blur, limit) in [
            (90.0, 0.6, 0.3),
            (90.0, 1.5, 0.3),
            (55.0, 0.6, 0.5),
            (55.0, 1.5, 0.6),
            (35.0, 0.8, 0.8),
        ] {
            let lattice = board(24.0, rotation, axis_angle);
            let img = optical_chessboard(SIZE, &lattice, blur, 40, 215);
            let err = worst_error(&img, &lattice, 10.0, OrientationMethod::DiskFit);
            assert!(
                err < limit,
                "rotation {rotation}°, axes {axis_angle}° apart, blur {blur}: {err:.2}° ≥ {limit}°"
            );
        }
    }
}

/// On 5–6 px squares the larger disk reaches the neighbouring corners and is
/// off by tens of degrees, so the result must come from the smaller one.
#[test]
fn disk_fit_handles_small_squares() {
    for (cell, axis_angle, limit) in [(5.0, 90.0, 1.5), (6.0, 70.0, 2.0)] {
        for rotation in [0.0, 17.0, 33.0] {
            let lattice = board(cell, rotation, axis_angle);
            let img = optical_chessboard(SIZE, &lattice, 0.6, 40, 215);
            let err = worst_error(&img, &lattice, 10.0, OrientationMethod::DiskFit);
            assert!(
                err < limit,
                "{cell} px, axes {axis_angle}° apart, rotation {rotation}°: {err:.2}°"
            );
        }
    }
}

/// An image of pure black and white has no gray pixel to fit. Hard edges
/// hide up to half a pixel, which bounds the accuracy of any method.
#[test]
fn disk_fit_handles_black_and_white_images() {
    for cell in [12.0, 16.0, 30.0] {
        for rotation in [0.0f32, 3.0, 45.0] {
            let lattice = board(cell, rotation, 90.0);
            let mut img = optical_chessboard(SIZE, &lattice, 0.0, 0, 255);
            for v in &mut img {
                *v = if *v > 127 { 255 } else { 0 };
            }
            let view = ImageView::from_u8_slice(SIZE, SIZE, &img).unwrap();
            for (x, y) in lattice.corners_within(SIZE, 10.0) {
                let fit = fit_axes_at_point(view, x, y, OrientationMethod::DiskFit);
                let se = fit.fit_std_error_theta1.max(fit.fit_std_error_theta2);
                assert!(se < 0.1, "{cell} px, {rotation}°: standard error {se}");
            }
            let err = worst_error(&img, &lattice, 10.0, OrientationMethod::DiskFit);
            assert!(err < 8.0, "{cell} px, {rotation}°: {err:.2}°");
        }
    }
}

#[test]
fn disk_fit_handles_noise_and_low_contrast() {
    let lattice = board(24.0, 17.0, 75.0);
    for (dark, bright, noise, limit) in [(40, 215, 10.0, 3.0), (110, 140, 2.0, 3.5)] {
        let mut img = optical_chessboard(SIZE, &lattice, 1.0, dark, bright);
        add_gaussian_noise(&mut img, noise, 7);
        let err = worst_error(&img, &lattice, 10.0, OrientationMethod::DiskFit);
        assert!(err < limit, "levels {dark}..{bright}: {err:.2}° ≥ {limit}°");
    }
}

/// Overexposure cuts the bright squares off at 255 and moves the visible
/// edges into the dark squares. The ring fit turns both axes toward each
/// other; the disk fit must not.
#[test]
fn disk_fit_is_not_turned_by_overexposure() {
    for rotation in [3.0, 17.0, 33.0] {
        let lattice = board(24.0, rotation, 90.0);
        let mut img = optical_chessboard(SIZE, &lattice, 0.9, 20, 215);
        for v in &mut img {
            *v = (f32::from(*v) * 2.0).min(255.0) as u8;
        }
        let ring = worst_error(&img, &lattice, 10.0, OrientationMethod::RingFit);
        let disk = worst_error(&img, &lattice, 10.0, OrientationMethod::DiskFit);
        assert!(ring > 4.0, "the image must be hard: ring {ring:.2}°");
        assert!(disk < 0.6, "rotation {rotation}°: disk {disk:.2}°");
    }
}

/// A tone curve moves every edge toward the dark squares without clipping.
#[test]
fn disk_fit_absorbs_a_tone_curve() {
    for rotation in [3.0, 17.0, 33.0] {
        let lattice = board(24.0, rotation, 90.0);
        let mut img = optical_chessboard(SIZE, &lattice, 0.9, 20, 235);
        for v in &mut img {
            *v = (255.0 * (f32::from(*v) / 255.0).powf(1.0 / 2.2)).round() as u8;
        }
        let ring = worst_error(&img, &lattice, 10.0, OrientationMethod::RingFit);
        let disk = worst_error(&img, &lattice, 10.0, OrientationMethod::DiskFit);
        assert!(ring > 2.0, "the image must be hard: ring {ring:.2}°");
        assert!(disk < 1.5, "rotation {rotation}°: disk {disk:.2}°");
    }
}

/// The support disk may leave the image; the pixels inside are enough.
#[test]
fn disk_fit_works_at_the_image_border() {
    let lattice = Lattice::new(24.0, (3.3, 2.7)).rotated(8f32.to_radians());
    let img = optical_chessboard(SIZE, &lattice, 0.8, 40, 215);
    let view = ImageView::from_u8_slice(SIZE, SIZE, &img).unwrap();
    let fit = fit_axes_at_point(view, 3.3, 2.7, OrientationMethod::DiskFit);
    let err = pair_err(
        fit.theta1,
        fit.theta2,
        lattice.rotation,
        lattice.rotation + lattice.axis_angle,
    )
    .to_degrees();
    assert!(err < 1.0, "border corner: {err:.2}°");
}

#[test]
fn disk_fit_reports_no_information_without_a_corner() {
    let img = vec![90u8; SIZE * SIZE];
    let view = ImageView::from_u8_slice(SIZE, SIZE, &img).unwrap();
    for (x, y) in [(60.0, 60.0), (-3.0, 60.0), (60.0, 1e9), (f32::NAN, 60.0)] {
        let fit = fit_axes_at_point(view, x, y, OrientationMethod::DiskFit);
        assert_eq!(fit.amp, 0.0, "at ({x}, {y})");
        assert_eq!(fit.fit_std_error_theta1, core::f32::consts::PI);
        assert_eq!(fit.fit_std_error_theta2, core::f32::consts::PI);
    }
}

/// The axes of a corner do not depend on how many other corners there are,
/// nor on their strengths.
#[test]
fn axes_do_not_depend_on_the_other_corners() {
    let lattice = board(10.0, 17.0, 60.0);
    let img = optical_chessboard(SIZE, &lattice, 0.8, 40, 215);
    let corners: Vec<Corner> = lattice
        .corners_within(SIZE, 8.0)
        .into_iter()
        .enumerate()
        .map(|(i, (x, y))| Corner::new(x, y, 1000.0 - i as f32))
        .collect();
    assert!(corners.len() > 100);
    let image = ImageView::from_u8_slice(SIZE, SIZE, &img).expect("view dims match buffer");
    for method in [OrientationMethod::RingFit, OrientationMethod::DiskFit] {
        let all = describe_corners(image, corners.clone(), Some(method));
        for (corner, together) in corners.iter().zip(&all) {
            let alone = describe_corners(image, vec![corner.clone()], Some(method));
            let angles = |d: &chess_corners_core::CornerDescriptor| {
                d.axes.unwrap().map(|a| a.angle.to_bits())
            };
            assert_eq!(angles(&alone[0]), angles(together), "{method:?}");
        }
    }
}

/// Both methods put the same line into `axes[0]`: downstream code compares
/// the slot order of neighbouring corners.
#[test]
fn canonical_axes_match_across_methods() {
    let size = 41usize;
    let cx = 20.0f32;
    let cy = 20.0f32;
    let width = 0.7f32;

    // Axis-0 sweeps the full directional cycle (mod π); a few separations
    // probe the off-orthogonal regime where the disk fit is most active.
    let mut violations: Vec<String> = Vec::new();
    let mut total = 0usize;
    for sep_deg in [60.0_f32, 90.0, 120.0] {
        for axis0_deg in (0..180).step_by(10) {
            let theta0 = (axis0_deg as f32).to_radians();
            let theta1 = theta0 + sep_deg.to_radians();
            let img = synthetic_corner(size, theta0, theta1, width);
            let view = ImageView::from_u8_slice(size, size, &img).expect("view dims match buffer");

            let ring = fit_axes_at_point(view, cx, cy, OrientationMethod::RingFit);
            let disk = fit_axes_at_point(view, cx, cy, OrientationMethod::DiskFit);

            // (1) Same unordered axis set (mod π).
            let set_err = pair_err(disk.theta1, disk.theta2, ring.theta1, ring.theta2);
            if set_err > 0.20 {
                violations.push(format!(
                    "set: axis0={axis0_deg}° sep={sep_deg}° \
                     ring=({:.3},{:.3}) disk=({:.3},{:.3}) err={:.3} rad",
                    ring.theta1, ring.theta2, disk.theta1, disk.theta2, set_err
                ));
                total += 1;
                continue;
            }

            // (2) axes[0] agrees mod π — the slot-parity invariant.
            let axis0_err = line_delta(ring.theta1, disk.theta1);
            if axis0_err > 0.10 {
                violations.push(format!(
                    "axis0 flip: axis0={axis0_deg}° sep={sep_deg}° \
                     ring.theta1={:.3} disk.theta1={:.3} err={:.3} rad",
                    ring.theta1, disk.theta1, axis0_err
                ));
            }
            total += 1;
        }
    }

    assert!(
        violations.is_empty(),
        "{} of {} corners had RingFit/DiskFit canonical convention \
         disagreements:\n{}",
        violations.len(),
        total,
        violations.join("\n"),
    );
}
