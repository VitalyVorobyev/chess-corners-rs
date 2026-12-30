# chess-corners

Rules for people and coding agents. `CLAUDE.md` imports this file.

chess-corners-rs finds chessboard corners in grayscale images with subpixel
accuracy. It is a Rust library with Python, WebAssembly and C/C++ bindings.
In order of priority: correct, deterministic, fast, small API.

Finding the board, decoding markers and calibrating cameras belong to downstream
libraries (calib-targets-rs, calibration-rs), not here.

## Judgement

- **Question the request, also when it comes from the owner.** If it duplicates a
  concept, leaks an internal, adds a worse alternative to something that exists,
  or widens the API without need, say so and offer the better design before
  building it.
- **Measure, then conclude.** Claims about speed or accuracy need numbers from
  this code on this data. State the acceptance rule before an experiment and do
  not move it afterwards. "It does not help" is a result: record it in
  [`docs/DECISIONS.md`](docs/DECISIONS.md) so that nobody tries it again.
- **One definition per concept.** A default, a unit or a conversion exists in one
  place. The facade lowers its config to core parameters once.
- **Make misuse impossible to express**: an enum with a payload instead of a flag
  with companion fields, `Option` instead of a magic value.
- **No knob without a user who needs it.** Prefer a better default, a preset or a
  diagnostic. If one method is never better than another at equal cost, remove it
  everywhere: core, facade, bindings, docs, tests, tools.
- A missing corner is a nuisance; a false or misplaced corner can ruin a
  calibration. Weigh detection changes accordingly.
- Leave the code smaller or clearer than you found it.

## Structure

| Crate | Role | Published |
|---|---|---|
| `chess-corners-core` | Response, detection, refinement, orientation. Few dependencies. | crates.io |
| `box-image-pyramid` | 2× box pyramid for 8-bit images. Knows nothing about chessboards. | crates.io |
| `chess-corners` | Facade: `Detector`, `DetectorConfig`, multiscale, upscaling, CLI. | crates.io |
| `chess-corners-py`, `-wasm`, `-capi` | Bindings, built on the facade. | PyPI, npm, source |
| `chess-corners-testutil`, `xtask` | Test fixtures; repository chores. | no |

Dependencies point from the bindings to the facade to core and the pyramid, never
back. Pipeline, coordinate frames and file map:
[`docs/architecture.md`](docs/architecture.md).

Invariants:

- The same input gives the same output, bit for bit, with or without `rayon` and
  `simd`. Parallel stages collect in input order; there is no final sort.
- No heap allocation per corner. Buffers live in the detector and are reused.
- Coordinates are pixels of the original input image, with integer values at pixel
  centres. Add 0.5 to draw on a canvas or in SVG.
- `DenseDetector` and `CornerRefiner` are sealed. A new detector or refiner is a
  variant in core.
- Hot loops reject with `Option` or a status enum; they do not panic or allocate.
- The default build works on stable Rust (`rust-version` in `Cargo.toml`). The
  `simd` feature needs nightly.

## Compatibility

- The published crates follow semver, and CI runs `cargo-semver-checks`. Removal
  means `#[deprecated]` in a minor release and deletion in the next major one.
- A default may change its output in a minor release if measurements justify it.
  The changelog says what changes, what it costs, and gives a way back in one line.
- `cargo-semver-checks` does not see the C ABI: any layout change bumps
  `cc_abi_version`.
- A new facade function reaches Python, WASM and C in the same release, or the
  backlog says why not.
- A new dependency needs a reason in the pull request. Core stays minimal.

## Before a pull request

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-features
cargo test -p chess-corners                 # default features
cargo doc --workspace --no-deps --all-features
cargo run -p xtask -- emit-schemas --check  # without --check to regenerate
mdbook build book
```

All of them pass without warnings. Also, when it changed:

| Changed | Run |
|---|---|
| Python | `maturin develop --release -m crates/chess-corners-py/Cargo.toml`, then `pytest crates/chess-corners-py/python_tests` |
| WASM | `wasm-pack build crates/chess-corners-wasm --target web` |
| C | `cargo run -p chess-corners-capi --bin generate-ffi-header --features generate-header -- --check` |
| A hot path | its bench, compared with `main` ([`docs/performance.md`](docs/performance.md)) |
| A default, threshold or score | the accuracy report, and the bounds in `level_contract.rs` and `snapshot_regression.rs` |

Use `uv` for Python, with the repository's `.venv`.

An algorithm change comes with tests on patches with a known subpixel position,
and at the hard cases: image border, low contrast, noise, blur.

GitHub often has no macOS runner, so macOS jobs run weekly and on demand. On a Mac,
the commands above replace them.

## Writing

Public text is the README files, the book, rustdoc, binding docs and the changelog.

- It says what the code does and when to use it. It never says how the code came to
  be: no task IDs, no version or phase names for a method, no "ported from", no
  speed-up stories about a feature that is new to the reader.
- Teach: show the problem, with a picture where one helps, then the method, then the
  formulas. A list of steps alone does not explain an algorithm.
- Every number comes from a run that can be repeated. Say on what it was measured.
- Correct a wrong statement in the change that finds it. Prefer deleting to adding.
- Real images from private data sets, their file names and per-image results stay
  out of the repository and out of pull requests. Aggregates are fine.
- The book is organized by topic, not by source file. Images live in
  `book/src/img/` and are produced by `tools/render_*.py`. Formulas use `\\( \\)`
  and `\\[ \\]`, not code blocks.
- A user-visible change adds one short entry under `[Unreleased]` in `CHANGELOG.md`.

## Planning

[`docs/ROADMAP.md`](docs/ROADMAP.md) says what comes next,
[`docs/BACKLOG.md`](docs/BACKLOG.md) lists open tasks, and
[`docs/DECISIONS.md`](docs/DECISIONS.md) says what was settled and why. Read the
decisions before proposing an algorithm or an API. A finished task leaves the
backlog in the pull request that finishes it.

Release steps: [`docs/releasing.md`](docs/releasing.md).

## Working with agents

The main session decides, briefs, reviews and merges. Three agents do the rest:

| Agent | Job |
|---|---|
| `implementer` | Turns a decided change into a pull request |
| `researcher` | Answers one question by experiment, with the rule fixed in advance |
| `reviewer` | Tries to break a change to an algorithm, a default or a public API |

Do small edits in the main session. Delegate work that floods the context (long
builds, sweeps, wide searches) or that can run in parallel.

A brief contains the goal, what is already known or ruled out, the limits, the
acceptance test and the wanted report. The agent knows nothing else. Give a
reviewer the brief and the diff, never the author's conclusions.

For agents that write:

- One worktree, one branch from `origin/main`, one pull request. Do not merge, tag,
  close issues or answer review bots.
- Create a `.venv` inside the worktree and set `VIRTUAL_ENV` to it. Otherwise
  `maturin develop` replaces the package in the main checkout.
- Stage files by name. `git add -A` and `git commit -a` turn the raw test images
  into LFS pointers and break CI.
- Other agents build on the same machine. Compare timings only between interleaved
  runs.
- Run `cargo clean` in the worktree when done.
- If the brief is wrong or needs a new public API decision, finish what does not
  depend on it and report the rest.

Commit prefixes: `feat:`, `fix:`, `refactor:`, `perf:`, `docs:`, `test:`, `ci:`,
`chore:`. There are no required checks on `main`: read the results before merging.
