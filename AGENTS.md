# AGENTS.md — chess-corners

The rules for everyone who works in this repository, people and coding agents
alike. This file is the only copy: `CLAUDE.md` imports it.

**chess-corners-rs** is a high-performance Rust implementation of the ChESS
(Chess-board Extraction by Subtraction and Summation) corner detector, with a
Radon detector for small and blurred squares. It finds chessboard corners with
subpixel accuracy, and has Python (PyO3/maturin), WebAssembly
(wasm-bindgen/wasm-pack) and C/C++ bindings. It prioritizes:

* **Determinism**: same inputs, same outputs.
* **Performance**: CPU-friendly, minimal allocations, SIMD-friendly.
* **Correctness and robustness**: blur, glare, low contrast, partial boards.
* **API stability**: a small, well-documented public API in `chess-corners`.

## 1) Engineering principles & critical review

Hold every change to a high design bar, and actively keep this workspace
from drifting back into undisciplined, copy-paste "agentic slop." Apply
these principles by default — not only when explicitly asked:

- **SOLID** — one responsibility per type/module; extend behavior through
  the detector / refiner / orientation traits, not by editing parallel
  match arms; depend on trait abstractions (`DenseDetector`, the refiner
  traits), not concretions.
- **DRY / single source of truth** — one canonical definition per concept.
  Lower config to core params in exactly one place; never let a
  threshold's or parameter's meaning be duplicated or diverge across
  crates.
- **KISS & YAGNI** — choose the simplest design that meets the actual
  requirement; do not add config knobs, enum variants, or abstraction
  layers for hypothetical future needs.
- **Make illegal states unrepresentable** — push invariants into the type
  system (enum-with-payload over a discriminator + parallel fields;
  `Option` / newtypes over magic sentinels) so misuse fails to compile.
- **Least astonishment & orthogonality** — APIs do what their names say;
  keep independent concerns independent (orientation is a cross-cutting
  stage, not a sub-mode of one detector).
- **Minimal, honest public surface** — expose only what callers need; keep
  diagnostics and internals out of the stable API (see *Public surface
  hygiene*, §8).

**Be critical of every proposal — including the user's.** Treat a request
as the start of a design discussion, not an instruction to implement
verbatim. Before coding, review it against the principles above and the
existing architecture; if it would introduce duplication, leak internals,
add a dominated alternative, widen the public surface needlessly, or
otherwise degrade the design, **say so and offer the cleaner alternative**
rather than building it as-stated. When the better design needs a breaking
change, propose it with its semver cost stated: the published crates are
past 1.0 and `cargo-semver-checks` blocks unplanned breaks (§10).
Every change should leave the workspace's design and style better than it
found them.

When trade-offs conflict (speed vs accuracy, stability vs cleanup), preserve
correctness and backwards compatibility first, change a default only as §4,
*Compatibility*, allows, and add tests and (if needed) a benchmark to justify
the change.

---

## 2) Architecture

### Goals

* Fast and reliable subpixel chessboard-corner detection.
* A single clear corner-strength score (`response`) plus a two-axis
  orientation estimate with a fit-quality score.
* Clear separation between candidate generation, refinement, and
  orientation / descriptor estimation.

### Non-goals (unless explicitly requested)

* Board topology / grid fitting, ChArUco decoding, or full camera
  calibration (downstream concerns).
* Non-deterministic outputs.
* Adding bulky dependencies to `chess-corners-core`.

### Crates and layering

```
chess-corners-py     (PyO3 bindings, module name: chess_corners)
chess-corners-wasm   (wasm-bindgen bindings, npm package: @vitavision/chess-corners)
chess-corners-capi   (C ABI: cbindgen header, cc_config/cc_result, panic-trapped boundary)
       ↓
chess-corners        (high-level facade, multiscale pipeline, CLI)
       ↓
chess-corners-core   (low-level core: response, detection, refinement, orientation)

box-image-pyramid      (standalone u8 pyramid, 2x box-filter downsample)
chess-corners-testutil (dev-only shared test fixtures)
xtask                  (repository chores, such as regenerating the config schema)
```

`chess-corners`, `chess-corners-core` and `box-image-pyramid` are published to
crates.io. The others have `publish = false` and no crates.io semver contract:
`-py` ships as a Python wheel, `-wasm` as an npm package, and `-capi` as a
generated header plus a static or dynamic library, through CMake and vcpkg.

* `chess-corners` may depend on `chess-corners-core` and `box-image-pyramid`.
* `chess-corners-core` must not depend on `chess-corners`.
* `box-image-pyramid` must not depend on any chess-specific crate, so that other
  projects can use it.
* `chess-corners-capi` depends only on the facade. Its header is generated (§3).
* `chess-corners-testutil` is a leaf without dependencies, used through
  `[dev-dependencies]` only.

Core algorithms and hot paths go in `chess-corners-core`, pyramid construction
and its buffers in `box-image-pyramid`, and convenience wrappers, builders,
user-friendly enums and feature gating in `chess-corners`.

### API exposure

* `chess-corners` re-exports only what users need.
* `chess-corners-core` is public but a “sharp tools” crate:
  * everything public is exported from the crate root and covered by semver,
    including the low-level stage API (`ChessParams`, `RadonDetectorParams`,
    `RefinerKind`). There is no unstable namespace: keep internals `pub(crate)`.
  * the facade lowers its `DetectorConfig` onto these types; it does not
    re-export them.
* The `DenseDetector` and `CornerRefiner` traits are **sealed**: add a detector
  or refiner in-crate, as a new variant, never through a downstream `impl`.

### Pipeline

1. **Response** (`core/src/detect/chess/response.rs`,
   `core/src/detect/radon/response.rs`) — dense per-pixel cornerness: the ChESS
   16-sample ring, or the Radon detector, behind the `DenseDetector` trait.
2. **Detection** (`core/src/detect/`) — threshold → non-maximum suppression →
   cluster filter. Radon adds a 3-point Gaussian peak fit.
3. **Refinement** (`core/src/refine/`) — each detector's own localizer (ChESS
   center of mass, Radon peak fit), then one detector-independent image refiner
   on the input image, `DetectorConfig::refiner`: SaddlePoint in every preset but
   `DetectorConfig::chess()`, or `None` (§6).
4. **Orientation** (`core/src/orientation/`) — a two-axis grid-direction fit per
   corner, shared by both detectors. `RingFit` (default) is a Gauss-Newton fit to
   16 ring samples; `DiskFit` is a full-disk crossing-line estimator that falls
   back to `RingFit`; or none. Each axis has a `fit_std_error`, the least-squares
   standard error of the fit in radians: a fit-quality score, not a calibrated 1σ.
5. **Descriptors** (`core/src/orientation/descriptor.rs`) — the output
   `CornerDescriptor { x, y, response, axes, position_covariance }`. The
   covariance is opt-in (`DetectorConfig::uncertainty`).

`core/` stands for `crates/chess-corners-core/`. The full stage map is in
[`docs/design/algorithms-index.md`](docs/design/algorithms-index.md).

**Configuration.** `DetectorConfig::fast()`, `balanced()` and `thorough()` are
the speed/accuracy levels; `default()` is `balanced()`. Both detectors share
`threshold`, `detection`, `multiscale`, `upscale`, `refiner`,
`orientation_method`, `merge_radius` and `uncertainty`. Tuning for one detector
lives in the `DetectionStrategy` payload: `ChessConfig` has the center-of-mass
settings, `RadonConfig` the peak-fit mode.

**Multiscale.** `DetectorConfig::multiscale` (`SingleScale`, or
`Pyramid { levels, min_size, refinement_radius }`) selects coarse-to-fine
detection, with `PyramidBuffers` reused from frame to frame.

**Upscaling.** `DetectorConfig::upscale` runs an integer bilinear upscale
(`crates/chess-corners/src/upscale.rs`) ahead of the pyramid, for squares too
small for the 5 px ring. Output coordinates are always in the pixels of the
original input.

### Feature flags

| Feature | Crate | Effect |
|---------|-------|--------|
| `std` | core (default) | Standard-library support |
| `rayon` | core, facade | Parallel response computation and per-corner refinement |
| `simd` | core, facade | Portable SIMD (nightly only) |
| `image` | facade (default) | `image::GrayImage` integration |
| `tracing` | core, facade | Structured logging spans |
| `radon-sat-u32` | core | `u32` Radon summed-area table (half the memory; exact up to a 16.8-million-pixel side) instead of the default `i64` |
| `schemars` | core, facade | Derive `JsonSchema` for the detector config types (used by `xtask emit-schemas`) |
| `par_pyramid` | facade, box-image-pyramid | SIMD/rayon in pyramid downsampling |
| `cli` | facade | CLI-only deps (clap, anyhow, log, serde_json, tracing-subscriber) and image codecs |

---

## 3) Build, test, and quality gates

**Toolchain:** nightly, pinned in `rust-toolchain.toml` (the `simd` feature needs
`portable_simd`). The default build supports stable Rust from **1.91**
(`rust-version` in `Cargo.toml`).

### Commands

```bash
# Build
cargo build --workspace
cargo build --release

# Test (default features)
cargo test --workspace

# Test (all features, requires nightly)
cargo test --workspace --all-features

# Test individual crates
cargo test -p chess-corners-core
cargo test -p chess-corners

# Test specific feature combinations
cargo test -p chess-corners-core --features rayon
cargo test -p chess-corners --no-default-features --features simd    # nightly only

# Lint (fmt on stable; clippy on nightly because --all-features enables `simd`)
cargo fmt --all --check
cargo clippy --workspace --all-targets --all-features -- -D warnings

# Python bindings (dev build) — `maturin develop` does NOT accept a
# pyproject.toml via `-m`; that flag wants a Cargo.toml. Either cd in:
(cd crates/chess-corners-py && maturin develop --release)
# …or pass the manifest path explicitly:
maturin develop --release -m crates/chess-corners-py/Cargo.toml

# WASM bindings (build npm package)
wasm-pack build crates/chess-corners-wasm --target web

# Run examples
cargo run -p chess-corners --example single_scale_image -- testimages/mid.png
cargo run -p chess-corners --example multiscale_image -- testimages/large.png

# CLI
cargo run -p chess-corners --release --bin chess-corners -- run config/chess_cli_config_example.json
```

### Before a pull request (mandatory)

Run every gate and fix every warning and error before opening or updating a pull
request. CI runs the same checks; local is faster.

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-features
cargo doc --workspace --no-deps --all-features
mdbook build book
cargo run -p xtask -- emit-schemas --check
```

* `cargo doc` warnings (broken intra-doc links, missing docs on public items,
  links to private items) are blocking.
* `emit-schemas --check` fails when `schemas/detector_config.json` has drifted
  from the Rust config types or their docs. Fix it with
  `cargo run -p xtask -- emit-schemas`.
* Do not introduce warnings. Avoid `#[allow(...)]` unless the pull request
  justifies it.
* Look at rewritten book chapters with `mdbook serve book`.
* Spot-check the minimal builds too (`cargo test -p chess-corners-core`,
  `cargo test -p chess-corners`). After touching hot-path code, run its bench if
  the task or CI asks for it.

When a binding or the surface it exposes changes, also:

* Python: build and install the package (see *Python workflow*), then
  `pytest crates/chess-corners-py/python_tests`.
* WASM: `wasm-pack build crates/chess-corners-wasm --target web`.
* C: `cargo run -p chess-corners-capi --bin generate-ffi-header --features generate-header -- --check`,
  which fails when the committed header has drifted.

### Python workflow

For Python package work in this repository:

* prefer **`uv`** over raw `pip` / ad hoc virtualenv commands
* use the repo-root **`.venv`** (git-ignored; create it with `uv venv .venv` if missing) for local Python verification unless told otherwise
* run Python commands through `uv run --python .venv/bin/python ...`
* install Python packages into that venv with `uv pip install --python .venv/bin/python ...`
* quick dev loop: `uv run --python .venv/bin/python maturin develop --release -m crates/chess-corners-py/Cargo.toml` (editable install into the venv)
* build the Python wheel with `uv run --python .venv/bin/python maturin build -m crates/chess-corners-py/Cargo.toml ...`

When updating Python bindings, examples, or docs, verify the **installed wheel**
when practical, not only the source tree import.

### CI matrix

- Pull requests: ubuntu × stable, nightly, and ARM ubuntu on nightly for the SIMD kernels
- Pushes to `main`, and manual runs on any branch (`gh workflow run ci.yml --ref <branch>`):
  the same plus windows, macos × stable, nightly
- A pull request that changes only documentation runs the docs build alone. Tags run only
  the publishing workflows
- `fmt` runs on stable only; `clippy` runs on nightly only (`--all-features` enables the nightly-only `simd` feature)
- SIMD tests run on nightly only
- Python wheel smoke test on Linux (manylinux 2014, Python 3.10+)
- WASM build smoke test on Linux (wasm-pack, `--target web`)
- npm publish triggered by `wasm-v*` tags

---

## 4) Coding conventions

### Determinism

* Avoid nondeterministic iteration ordering in outputs.
* If parallelism is enabled, final output ordering must be deterministic (sort by stable keys).

### Allocations / hot path

* No per-corner heap allocations in refinement/detection loops.
* Reuse scratch buffers (caller-provided scratch structs or internal reusable buffers).
* Prefer stack-fixed small matrices (e.g., nalgebra static sizes) for tiny solves.

### Error handling

* Use `Option` for “reject/invalid/out-of-bounds” in hot paths.
* If diagnostics matter, return a small `Status` enum + score.

### Compatibility

* `chess-corners` is the compatibility boundary. Keep its public API stable.
* `box-image-pyramid` should remain a small, stable API for the fixed 2x grayscale pyramid use case.
* A default may change its output when measurements show that the new one is
  better. Such a change needs an entry in `CHANGELOG.md` that says what
  changes, and a way back in one line. For example, `DetectorConfig::chess()`
  is the default of 2.1.
* If the new behavior is a trade-off and not an improvement, make it a config
  value (a real need, not a speculative knob — see KISS and YAGNI in §1).

---

## 5) Performance rules

Ground performance and algorithm conclusions in **measured data** (benches,
flamegraphs), not assertion.

When modifying detection/refinement:

* Avoid repeated expensive ops in loops (`sqrt`, `atan2`, normalization) unless needed.
* Keep memory access contiguous and cache-friendly.
* If adding SIMD, keep a scalar fallback and ensure correctness matches.

Any change that could affect performance should include at least one of:

* a micro-benchmark, or
* a timing log in tests/examples (behind a feature flag), or
* a clear complexity/perf rationale in the PR description.

---

## 6) Subpixel refinement: required design pattern

Each detector keeps the localizer that works on its own response map
(ChESS center of mass: `ChessParams::center_of_mass` /
`ChessConfig::center_of_mass`; Radon peak fit: `peak_fit`). Image
refiners are selected via core's `RefinerKind` (facade:
`DetectorConfig::refiner: Option<ImageRefiner>`, lowered in one place in
`crates/chess-corners/src/multiscale.rs`) and dispatched through the `CornerRefiner` trait in
`chess-corners-core`. As of the v1.0 surface,
**`CornerRefiner` is sealed**: downstream crates cannot add their own
refiners. "Pluggable" therefore means *choose among the built-ins* — a
new refiner is added as an in-crate variant, not via a downstream `impl`.

**Trait shape:**

* Input: image / response view + initial point + params (+ optional context like orientation)
* Output: `RefineResult`: refined point + score + status (accepted/rejected/out-of-bounds/ill-conditioned)

The built-in refiners:

* **CenterOfMass** (the ChESS localizer; response-map centroid)
* **SaddlePoint** (image refiner; quadratic Hessian fit; the default, with radius 3)

**Rule:** a change to a default refiner or its parameters follows §4, *Compatibility*.

Each refiner must:

* define acceptance criteria clearly
* output a meaningful score (used for filtering/ranking)
* avoid heap allocations per call

---

## 7) Testing policy

Every algorithmic change must include tests.

Minimum expectations:

* Unit tests for refiners on synthetic patches with known subpixel offsets.
* Edge-case tests:

  * near image borders
  * low-contrast patches
  * noisy/blurred patches
  * partial data / missing neighbors
* Regression tests that catch unintended changes to the default pipeline's output (`crates/chess-corners/tests/snapshot_regression.rs`, `level_contract.rs`).

If you change thresholds/scoring:

* document the rationale and adjust tests accordingly.

---

## 8) Documentation

When adding/changing:

* public types
* configuration params / thresholds
* algorithm behavior

You must update:

* rustdoc for affected items
* README/usage docs (at least in `chess-corners`)
* a minimal example snippet showing how to use the new feature/config

Guidance docs should include:

* when to use which option (trade-offs)
* default values and why they’re chosen

### Public surface hygiene (critical)

Public surfaces — anything that appears in `cargo doc`, the book, the
README, the CHANGELOG, or binding type stubs — describe **what the
code does**, not how it got there. The user has rejected this kind of
content multiple times and considers it a quality issue, not a style
preference. Banned from public surfaces:

- **Lineage names** as method/variant/field labels: `Baseline`, `V1`,
  `V6`, `v6a`, `Phase N`, "previously known as X". Public enum
  variants should describe what the method does (`RingFit`, `DiskFit`),
  never its development chronology.
- **Origin notes**: "ports the Python prototype `disk_sector_py`",
  "based on the bench branch", "originally written in NumPy".
- **Optimization narratives for brand-new features**: "10× faster
  than the internal prototype", "Phase 1–5 perf wins delivered". For
  a feature that did not previously ship, internal speedup history
  is invisible to users — drop it from the changelog.
- **Phase / sprint references**: "Phase 1", "Phase 2 blur sweep
  showed".

Rule of thumb: if a user of this API needs to know X to use the API
correctly, X is public. Otherwise X is internal context — it can live
in commit messages, internal comments inside `.rs` files (so long as
they don't render in `cargo doc`), or `tools/orientation_bench/REPORT.md`-style
historical records, but not in user-facing docs.

When the user pushes back on dev-history terms, do not just remove
the called-out example — sweep the entire change for the same pattern.

### Decisive cleanup

When removing a public-API entity (enum variant, function, type),
sweep ALL of:

- Rust enum + dispatcher arms.
- Rust public re-exports (`pub use`) in facade and crate roots.
- Python bindings (`crates/chess-corners-py/src/config/`, Python tests,
  `crates/chess-corners-py/python/chess_corners/__init__.py`).
- WASM bindings (`crates/chess-corners-wasm/src/config/` — and its
  parametrised tests; renumber discriminants to stay contiguous if
  no external pin is found).
- README, book chapters, CHANGELOG bullets.
- Bench tooling (`tools/orientation_bench/{variants,runner,status_plots,
  __main__,README}.{py,md}`).
- Test files (delete obsolete coverage, rename function names that
  encoded the dropped lineage).

If a method A is strictly dominated by method B at equivalent cost,
drop A — even if it has been there for a while. In the published crates
that removal is semver-major: mark A `#[deprecated]` in a minor release
and remove it in the next major. Diagnostic-only paths
("kept for comparison") that no longer feed active development go too.

### Book (mdBook)

- Source: `book/src/`. Built output: `book/book/` (gitignored).
- Chapter files follow `part-NN-<topic>.md`. Inserting a chapter
  mid-stream means renaming subsequent files (`git mv`) and updating
  ALL cross-references — every chapter has both prose mentions
  ("see Part VI") and link targets (`part-06-...md`). Use targeted
  search-and-replace and verify with grep before declaring done.
- Images live in `book/src/img/`. Render scripts live as
  `tools/render_*_overlays.py` and emit there. Existing renderers
  (`tools/render_book_overlays.py`, `tools/synthimages.py`) demonstrate
  the convention.
- Math rendering is enabled (`[output.html] mathjax-support = true`
  in `book/book.toml`). Use `\\[ ... \\]` for display math and
  `\\(...\\)` for inline. Inside math blocks, use single-backslash
  LaTeX commands (`\theta_1`, `\tanh`, `\frac{a}{b}`). Do NOT put
  equations inside ```text fences — they look like ASCII output, not
  math.
- **Topical organization, not file-organization.** A concept that is
  shared across multiple components (orientation methods consumed by
  both ChESS and Radon detectors) gets its own chapter, not a
  sub-section under one of the detectors. Default to placing
  cross-cutting concerns in their own Part.
- **Algorithm chapters need motivating illustrations**, not just
  step-listings. The user explicitly rejected formal step-listings
  alone — they want the failure modes that motivate the algorithm
  shown visually first, then the formal description. Build the
  visualization tooling (Python wheel via maturin develop, render
  script, save PNG to `book/src/img/`) rather than skipping the
  illustration.
- Each chapter ends with `---` and a `Next: [Part X](...)` link.

### Changelog

- `CHANGELOG.md` keeps `[Unreleased]` inline plus a "Past releases"
  link index. Per-version notes live under `docs/changelog/X.Y.Z.md`.
  When cutting a release, move the released `[Unreleased]` content
  into a new file under `docs/changelog/` and add a link to the index.
- User-facing entries describe **user-visible** changes only. Drop
  internal optimization narratives, lineage references, architecture
  details that don't touch the user's API. Brand-new features get
  one bullet describing what they do — their internal architecture
  is not changelog content.

---

## 9) Dependency policy

* `chess-corners-core`: keep dependencies minimal. Avoid heavy crates.
* `chess-corners`: may add ergonomic or optional deps, but prefer feature-gating.

Any new dependency must be justified in the PR description and be license-compatible.

---

## 10) Versioning and releases (practical guidance)

Because multiple crates are published:

* Avoid breaking changes in `chess-corners` without a major bump and clear migration notes.
* `chess-corners-core` may evolve faster, but breaking changes still require semver discipline.
* `box-image-pyramid` is also a published crate; keep its API narrow and semver-clean because other projects may depend on it directly.
* If `chess-corners` re-exports `core` types, consider whether that couples versions tightly.
* `cargo-semver-checks` does not cover the C ABI: a layout change to `cc_config` or `cc_corner` bumps `cc_abi_version`.

---

## 11) Pull requests and commits

* Keep PRs focused (one feature/fix at a time).
* Include: summary, tests run, and any perf notes.
* If behavior changes: state it explicitly and provide a config/flag or migration notes.

Suggested commit prefixes:

* `feat:`, `fix:`, `refactor:`, `perf:`, `docs:`, `test:`

---

## 12) Planning and knowledge base

The internal knowledge base is under [`docs/`](docs/README.md). It is not
published, so design rationale is welcome there. Read it before large work:

* [`docs/ROADMAP.md`](docs/ROADMAP.md) — what is in the current release, what is
  next and what is later. The doc sweep and SOLID/DRY cleanup run continuously.
* [`docs/BACKLOG.md`](docs/BACKLOG.md) — open tasks (`<WS>-NN` IDs, priority,
  status, deps). Keep it in sync with the roadmap; when a task closes, move its
  row to [`docs/BACKLOG-ARCHIVE.md`](docs/BACKLOG-ARCHIVE.md).
* [`docs/design/`](docs/README.md) — the algorithm index and one design document
  per workstream.

## 13) Subagents

Route verbose, mechanical and long-running work to subagents. Read
[`docs/process/subagent-workflow.md`](docs/process/subagent-workflow.md) first:
it says when to dispatch, to which agent, how to brief it, and how to keep the
main context small.
