use chess_corners_core::internal::{chess_response_u8_patch_into, search_peaks};
use chess_corners_core::{chess_response_u8, ImageView, ResponseMap, Roi};

fn patch_response(img: &[u8], w: usize, h: usize, roi: Roi) -> ResponseMap {
    let view = ImageView::new(w, h, img).unwrap();
    let mut map = ResponseMap::default();
    chess_response_u8_patch_into(view, roi, &mut map);
    map
}

#[test]
fn response_on_uniform_image_is_zero() {
    let w = 16usize;
    let h = 16usize;
    let img = vec![7u8; w * h];

    let resp = chess_response_u8(ImageView::new(w, h, &img).unwrap());
    assert_eq!(resp.width(), w);
    assert_eq!(resp.height(), h);
    assert!(resp.data().iter().all(|v| v.abs() < 1e-6));
}

#[test]
fn patch_response_matches_full_map_slice() {
    let img = image::GrayImage::from_fn(64, 48, |x, y| image::Luma([(x * 7 + y * 13) as u8]));
    let w = img.width() as usize;
    let h = img.height() as usize;

    let full = chess_response_u8(ImageView::new(w, h, &img).unwrap());

    let roi = Roi::new(5, 7, 37, 29).unwrap();
    let patch = patch_response(img.as_raw(), w, h, roi);

    assert_eq!(patch.width(), roi.x1() - roi.x0());
    assert_eq!(patch.height(), roi.y1() - roi.y0());

    for py in 0..patch.height() {
        for px in 0..patch.width() {
            let gx = roi.x0() + px;
            let gy = roi.y0() + py;
            let full_val = full.at(gx, gy);
            let patch_val = patch.at(px, py);
            assert!(
                (full_val - patch_val).abs() <= 1e-3,
                "mismatch at ({gx},{gy}) -> ({px},{py}): {full_val} vs {patch_val}"
            );
        }
    }
}

/// Peaks of an ROI's response are exactly the full-frame peaks that lie the
/// NMS and refiner margin inside the ROI: none is lost to the ring radius,
/// and no slope at the ROI edge passes for a maximum. Along the image border
/// the ROI keeps the full-frame margin.
#[test]
fn patch_peaks_are_the_full_frame_peaks_inside_it() {
    let (w, h) = (96usize, 80usize);
    let refine_radius = 2;
    let mut found = 0;
    for seed in 1..=6 {
        let img = chess_corners_testutil::textured_image(w, h, seed);
        let margin = 2.0 + refine_radius as f32;
        let peaks = |resp: &ResponseMap, (x0, y0): (usize, usize)| -> Vec<[u32; 3]> {
            let (peaks, _) = search_peaks(resp, 0.0, refine_radius);
            peaks
                .iter()
                .map(|c| [c.x + x0 as f32, c.y + y0 as f32, c.response].map(f32::to_bits))
                .collect()
        };
        let view = ImageView::new(w, h, &img).unwrap();
        let full = peaks(&chess_response_u8(view), (0, 0));
        for (y0, y1) in [(0, 30), (17, 49), (50, h), (0, h)] {
            for (x0, x1) in [(0, 25), (13, 41), (30, 60), (70, w), (0, w)] {
                let roi = Roi::new(x0, y0, x1, y1).unwrap();
                let patch = patch_response(&img, w, h, roi);
                // An ROI edge on the image border needs no margin of its own.
                let inside = |v: f32, lo: usize, hi: usize, size: usize| {
                    (lo == 0 || v >= lo as f32 + margin) && (hi == size || v < hi as f32 - margin)
                };
                let expected: Vec<_> = full
                    .iter()
                    .copied()
                    .filter(|p| {
                        inside(f32::from_bits(p[0]), x0, x1, w)
                            && inside(f32::from_bits(p[1]), y0, y1, h)
                    })
                    .collect();
                found += expected.len();
                assert_eq!(peaks(&patch, (x0, y0)), expected, "{roi:?}");
            }
        }
    }
    assert!(found > 100, "{found} peaks compared");
}
