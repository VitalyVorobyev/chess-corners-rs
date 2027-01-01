//! Threshold -> NMS -> cluster-filter peak extraction.
//!
//! Isolates stage 1 of ChESS detection
//! ([`detect_peaks_from_response_with_refine_radius`]) on a fixed dense
//! response map, so the time is that of the scan, the 5×5 local-max window
//! and the positive-neighbour count.
//!
//! ```text
//! cargo bench -p chess-corners-core --bench nms_scaling
//! ```

use chess_corners_core::{chess_response_u8, detect_peaks_from_response_with_refine_radius};
use chess_corners_testutil::synth_chessboard;
use criterion::{criterion_group, criterion_main, Criterion, Throughput};
use std::hint::black_box;

fn bench_nms_scaling(c: &mut Criterion) {
    const SIDE: usize = 1024;
    let img = synth_chessboard(SIDE, SIDE);
    let resp = chess_response_u8(&img, SIDE, SIDE);

    let mut group = c.benchmark_group("nms_scaling");
    group.throughput(Throughput::Elements((SIDE * SIDE) as u64));
    // Threshold 0 accepts every positive response, so the most pixels reach
    // the suppression window.
    group.bench_function("radius_2", |b| {
        b.iter(|| {
            let peaks = detect_peaks_from_response_with_refine_radius(black_box(&resp), 0.0, 0);
            black_box(peaks.len())
        });
    });
    group.finish();
}

criterion_group!(benches, bench_nms_scaling);
criterion_main!(benches);
