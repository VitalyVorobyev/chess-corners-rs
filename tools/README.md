# Tools

Scripts that regenerate published figures and tables, check a release, measure speed, or repeat the
evidence in [`docs/reference/`](../docs/reference/). None is needed to use the crates. From the
repository root:

```bash
uv venv .venv && source .venv/bin/activate
uv pip install -r tools/requirements.txt maturin
maturin develop --release -m crates/chess-corners-py/Cargo.toml   # scripts that call the detector
```

Every script has `--help`; its docstring says what it reads and writes.

| Path | Purpose |
|------|---------|
| `check_doc_versions.py` | Install-snippet versions in the docs against the workspace version (CI; `--fix` rewrites). |
| `profile.sh` | `cargo-flamegraph` / `samply` wrapper for the hot paths. |
| `corner_bench/` | Recall, false corners and localization of any `DetectorConfig` on real images from a manifest; see its [README](corner_bench/README.md) and the [results](../docs/reference/real-benchmark.md). |
| `perf/` | Criterion regression gate of `bench-gate.yml`; see its [README](perf/README.md). |
| `render_level_timings.py` | Writes a `levels_report` JSON to the run-time tables of the README, the book and the performance page. |
| `render_book_overlays.py` | `{small,mid,large}_chess.png`: detector overlays of the test images. |
| `render_level_overlays.py` | Book, usage: what each level finds. |
| `render_orientation_overlays.py` | Book, axes: where the ring fit is wrong. |
| `render_refiner_scatter.py` | Book, subpixel positions: bias and scatter of both localizers. |
| `synth_board.py` | Module: the synthetic boards of the two scripts for levels and localizers. |
| `render_readme_warp_overlays.py` | The warp overlay of the README. |
| `book/opencv_subpix_sweep.py` | Book, accuracy: `cv2.cornerSubPix` on the fixture of the `bench_sweep` example. |
| `book/synth_examples.py` | Book, accuracy: samples of that fixture. |
| `book/plot_benchmark.py` | Book, accuracy: the accuracy and throughput plots. |
| `refiner_robustness/synth.py` | Module: independent board generator with any lens blur, illumination and distortion. |
| `refiner_robustness/real_validation/common.py` | Module: data layout and helpers of the scripts below, which need a private data set. |
| `refiner_robustness/real_validation/{detect,calibrate,analyze}.py` | Split a [calibration residual](../docs/reference/real-benchmark.md#what-a-calibration-residual-can-tell) into lens, board and localizer. |
| `refiner_robustness/real_validation/levels.py` | The recall and error tables for ChArUco boards in the book. For new measurements use `corner_bench/`. |
