//! End-to-end latency of the speed/accuracy levels.
//!
//! Times `Detector::detect_u8` for `DetectorConfig::fast()`, `balanced()` and
//! `thorough()` on `testimages/{small,mid,large}.png` (skipped with a stderr note when a file
//! is missing). `examples/levels_report.rs` reports the accuracy of the same
//! configurations.

use chess_corners::Detector;
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use std::hint::black_box;

mod common;
use common::load_test_image;

#[path = "../tests/common/levels.rs"]
mod levels;

fn bench_levels(c: &mut Criterion) {
    let mut group = c.benchmark_group("levels");
    for image in ["small.png", "mid.png", "large.png"] {
        let Some((data, w, h)) = load_test_image(image) else {
            eprintln!("skipping levels/{image}: testimage not found");
            continue;
        };
        group.throughput(Throughput::Elements(u64::from(w) * u64::from(h)));
        for (level, config) in levels::levels() {
            let mut detector = Detector::new(config).unwrap();
            group.bench_function(BenchmarkId::new(level, image), |b| {
                b.iter(|| black_box(detector.detect_u8(&data, w, h).unwrap().len()));
            });
        }
    }
    group.finish();
}

criterion_group!(benches, bench_levels);
criterion_main!(benches);
