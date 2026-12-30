//! Coarse-to-fine detection on a grayscale image: the `fast` level.
//!
//! Usage:
//!   cargo run -p chess-corners --example multiscale_image -- path/to/image.png

use chess_corners::{Detector, DetectorConfig};
use image::ImageReader;
use std::env;
use std::error::Error;
use std::path::PathBuf;

fn main() -> Result<(), Box<dyn Error>> {
    let img_path = env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("testimages/large.png"));

    let img = ImageReader::open(&img_path)?.decode()?.to_luma8();

    let mut detector = Detector::new(DetectorConfig::fast())?;
    let corners = detector.detect(&img)?;
    println!("image: {}", img_path.display());
    println!("multiscale: {:?}", detector.config().multiscale);
    println!("found {} corners", corners.len());

    Ok(())
}
