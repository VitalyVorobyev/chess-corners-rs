# Contributing

Thanks for your interest in improving `chess-corners-rs`!

## What helps

- **Bug reports and feature requests** with steps to reproduce and an image. A small synthetic
  image that shows the problem is the best of all, because it can go straight into the tests.
- **Tests, benchmarks and data sets.** The [book](book/src/accuracy-and-speed.md#measure-it-yourself)
  says how to repeat the accuracy and speed measurements, and [`tools/README.md`](tools/README.md)
  lists the scripts. New images that the detector handles badly are welcome.
- **Algorithms.** A new refiner or orientation method goes into `chess-corners-core`. Compare it
  with the present ones, with `crates/chess-corners/examples/bench_sweep.rs` (refiners) or
  `levels_report.rs` (whole detectors). [`docs/DECISIONS.md`](docs/DECISIONS.md) says what has been
  tried. Open an issue before a larger change.

## Development workflow

[`AGENTS.md`](AGENTS.md) has the structure of the workspace, its rules, and the checks for
each kind of change. Run these before a pull request; CI runs them too:

```bash
python3 tools/check_doc_versions.py
cargo fmt --all --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-features
cargo test -p chess-corners                 # default features
cargo doc --workspace --no-deps --all-features
cargo run -p xtask -- emit-schemas --check
mdbook build book
```

## MSRV (Minimum Supported Rust Version)

The workspace declares `rust-version = "1.91"` (stable) in `Cargo.toml`. The
`msrv` job in CI builds it with all features and runs the tests on Rust 1.91.
Please do not introduce dependencies or language features that raise the MSRV
beyond 1.91 without a discussion first.

## Submitting changes

- Prefer small, focused pull requests.
- Include tests when fixing bugs or adding user-visible behavior.
- Keep the public API surface stable; if you believe a breaking change is
  needed, please open an issue first to discuss the design.

If you are unsure about anything, opening a draft PR or a discussion issue is
very welcome.
