//! Microbenchmark for the dense ChESS response kernel (PERF-01).
//!
//! Isolates [`chess_response_u8`] — the per-pixel 16-sample ring gather
//! plus SR/DR/MR accumulation — on synthetic chessboards at 256², 512²,
//! and 1024². Throughput is reported in pixels/second. The feature `rayon`
//! splits this entry point over threads; leave it off to measure the kernel.

use chess_corners_core::{chess_response_u8, ImageView};
use chess_corners_testutil::synth_chessboard;
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use std::hint::black_box;

fn bench_chess_response_kernel(c: &mut Criterion) {
    let sides: &[usize] = &[256, 512, 1024];

    let mut group = c.benchmark_group("chess_response_kernel");
    for &side in sides {
        let img = synth_chessboard(side, side);
        let view = ImageView::new(side, side, &img).expect("view dims match buffer");
        // Throughput in pixels lets criterion print Mpix/s directly.
        group.throughput(Throughput::Elements((side * side) as u64));
        group.bench_with_input(
            BenchmarkId::from_parameter(format!("{side}x{side}")),
            &view,
            |b, &view| {
                b.iter(|| {
                    let resp = chess_response_u8(black_box(view));
                    black_box(resp.data().len())
                });
            },
        );
    }
    group.finish();
}

criterion_group!(benches, bench_chess_response_kernel);
criterion_main!(benches);
