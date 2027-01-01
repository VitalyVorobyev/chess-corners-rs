# chess-corners-core

The ChESS chessboard-corner detector, one function per stage.

Most programs want the `chess-corners` crate: it has presets, searches at
several resolutions and keeps its buffers between images. Use this crate
when you need the stages themselves, such as the response map, with few
dependencies.

1. `chess_response_u8` computes how much each pixel looks like a
   chessboard corner.
2. `find_corners` takes the maxima of that map above a threshold and
   gives them subpixel positions: the center of mass of the response or,
   more accurately, the saddle point of the image (`SaddlePointRefiner`).
3. `describe_corners` fits the directions of the two grid axes at each
   corner.

```rust
use chess_corners_core::{
    chess_response_u8, describe_corners, find_corners, ImageView, OrientationMethod,
    SaddlePointRefiner,
};

// 8×8 squares of 16 pixels.
let (w, h) = (128, 128);
let pixels: Vec<u8> = (0..w * h)
    .map(|i| if (i % w / 16 + i / w / 16) % 2 == 0 { 230 } else { 30 })
    .collect();

let image = ImageView::from_u8_slice(w, h, &pixels).expect("w * h pixels");
let response = chess_response_u8(&pixels, w, h);
let mut refiner = SaddlePointRefiner::new(3);
let corners = find_corners(image, &response, 60.0, Some(&mut refiner));
let corners = describe_corners(image, corners, Some(OrientationMethod::RingFit));

assert_eq!(corners.len(), 7 * 7);
// The edge between two squares lies between the pixels 15 and 16.
assert!((corners[0].x - 15.5).abs() < 0.01 && (corners[0].y - 15.5).abs() < 0.01);
```

Coordinates are pixels of the image, with integer values at pixel centres.

## Features

None is on by default, and none changes a result.

- `rayon` – splits the response of a large image, and the refinement and
  the axes of many corners, over threads.
- `simd` – an explicit `portable_simd` kernel for the response. It needs a
  nightly compiler. Without it the compiler vectorizes the response itself.
- `tracing` – emits `tracing` spans for the stages.
- `schemars` – implements `JsonSchema` for `OrientationMethod`.

Without `simd` the crate builds on stable Rust **1.91** or newer.

## Reference

Bennett, Lasenby, *ChESS: A Fast and Accurate Chessboard Corner Detector*,
CVIU 2014.
