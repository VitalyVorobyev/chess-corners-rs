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
| `render_level_timings.py` | Writes a `levels_report` JSON to the run-time tables of the README, book Part IX and the performance page. |
| `render_book_overlays.py` | `{small,mid,large}_chess.png`: detector overlays of the test images. |
| `render_level_overlays.py` | Part II: what each level finds. |
| `render_radon_saddle_overlay.py` | Part IV: the saddle test of the Radon detector. |
| `render_orientation_overlays.py` | Part VI: the orientation methods. |
| `render_uncertainty_overlays.py` | Part VIII figures; its board renderer is used by the two scripts for Parts II and IV. |
| `render_readme_warp_overlays.py` | The warp overlay of the README. |
| `book/opencv_subpix_sweep.py` | Part IX: `cv2.cornerSubPix` on the fixture of the `bench_sweep` example. |
| `book/synth_examples.py` | Part IX: samples of that fixture. |
| `book/plot_benchmark.py` | Part IX: the accuracy and throughput plots. |
| `refiner_robustness/synth.py` | Module: independent board generator with any lens blur, illumination and distortion. |
| `refiner_robustness/export_uq24.py` | Exports its boards for the tests in `uncertainty_eval.rs`. |
| `refiner_robustness/fit_systematic.py` | Fits the gain and spread tables of the position covariance. |
| `refiner_robustness/real_validation/common.py` | Module: data layout and helpers of the scripts below, which need a private data set. |
| `refiner_robustness/real_validation/{detect,calibrate,analyze}.py` | Split a [calibration residual](../docs/reference/real-benchmark.md#what-a-calibration-residual-can-tell) into lens, board and localizer. |
| `refiner_robustness/real_validation/levels.py` | The recall and error tables of book §2.1.2. For new measurements use `corner_bench/`. |
| `refiner_robustness/real_validation/fit_floor.py` | Fits the floor of the position covariance. |
| `refiner_robustness/real_validation/ablation.py` | Scores simpler covariance models on the records of `uncertainty_eval.rs`. |
