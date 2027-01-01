//! The public stages of `chess-corners-core` give the corners of the facade at
//! full scale, bit for bit.

use chess_corners::{Detector, DetectorConfig, SaddlePoint};
use chess_corners_core::{
    chess_response_u8, describe_corners, find_corners, CornerDescriptor, ImageView,
    SaddlePointRefiner,
};

fn bits(corners: &[CornerDescriptor]) -> Vec<Vec<u32>> {
    let values = |c: &CornerDescriptor| {
        let axes = c.axes.into_iter().flatten();
        let axes = axes.flat_map(|a| [a.angle, a.fit_std_error]);
        let all = [c.x, c.y, c.response].into_iter().chain(axes);
        all.map(f32::to_bits).collect()
    };
    corners.iter().map(values).collect()
}

#[test]
fn core_stages_match_the_facade() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../testimages/mid.png");
    let img = image::open(path).expect("test image").to_luma8();
    let (w, h) = (img.width() as usize, img.height() as usize);
    let view = ImageView::from_u8_slice(w, h, &img).expect("size matches");
    let response = chess_response_u8(&img, w, h);

    for radius in [None, Some(2), Some(3)] {
        let mut cfg = DetectorConfig::balanced().without_refiner();
        if let Some(radius) = radius {
            cfg = cfg.with_refiner(SaddlePoint::new(radius));
        }
        let mut refiner = radius.map(SaddlePointRefiner::new);
        let corners = find_corners(view, &response, cfg.threshold, refiner.as_mut());
        let corners = describe_corners(view, corners, cfg.orientation);

        let expected = Detector::new(cfg).unwrap().detect(&img).unwrap();
        assert!(expected.len() > 20);
        assert_eq!(bits(&corners), bits(&expected), "{radius:?}");
    }
}
