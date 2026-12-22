# Part XI: Contributing

The workspace is a practical reference implementation rather than a
one-off experiment. Contributions are welcome in three forms.

**Bug reports and feature requests.** Issues with reproduction steps
and sample data are the most useful. Small synthetic fixtures that
expose a failure mode are especially helpful because they can be
added directly to the test suite.

**Tests, benchmarks, and datasets.** The Python helpers under `tools/`
and the images in `testdata/` are designed for rerunning accuracy and
performance experiments after code changes. Extending them, or
contributing new datasets, is a good way to validate improvements.
The benchmark fixture in [Part IX §9.1](part-09-benchmarks.md#91-the-benchmark-fixture)
has its own knobs and regression gates.

**Algorithms.** ChESS and the Duda-Frese Radon detector are two
points in the design space. The detector and refiner traits
(`DenseDetector`, `CornerRefiner`) are sealed, so a new detector, refiner or
orientation method is added inside `chess-corners-core`, as a pull request.
Compare it with the shipped ones using
`crates/chess-corners/examples/bench_sweep.rs` (refiners) or `levels_report.rs`
(whole detectors), and describe larger proposals in `docs/design/` first.

Pre-PR quality gates (also enforced in CI):

```bash
python3 tools/check_doc_versions.py
cargo fmt --all --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-features
cargo doc --workspace --no-deps --all-features
mdbook build book
```

See `CLAUDE.md` for the full set of workspace conventions, including
the layering rules between the core, facade, and pyramid crates.

---

Next: [Part XII](part-12-migrating-to-2.0.md) — updating code written
for 1.x.
