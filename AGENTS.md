# AGENTS.md — chess-corners

This repository contains **three published crates**:

* **`chess-corners`** — the *public*, user-facing API crate (stable surface, ergonomic types).
* **`chess-corners-core`** — a *low-level*, performance-oriented core crate (almost internal; minimal deps; sharper edges).
* **`box-image-pyramid`** — a small standalone crate for fixed 2x grayscale pyramid construction with reusable buffers.

The remaining crates — **`chess-corners-py`**, **`chess-corners-wasm`**, **`chess-corners-capi`**, and **`chess-corners-testutil`** — are **not** published to crates.io (`publish = false`) and carry no crates.io semver contract. `-py` and `-wasm` ship as a Python wheel and an npm package; `-capi` is the C-ABI marshalling layer (a `cbindgen`-generated header + static/dynamic lib) distributed to C/C++ consumers via CMake / vcpkg; `-testutil` is a dev-only, zero-dependency crate of shared test fixtures consumed via other crates' `[dev-dependencies]`. **`xtask`** holds repository chores such as regenerating the config schema.

The codebase prioritizes:

* **Determinism** (same inputs → same outputs)
* **Performance** (CPU-friendly; minimal allocations; SIMD-friendly)
* **Correctness & robustness** (blur, glare, low contrast, partial boards)
* **API stability** (small, well-documented public API in `chess-corners`)

These rules apply to automated agents (Codex, Claude Code, etc.).

**Before large work, read the knowledge base** under
[`docs/`](docs/README.md): `docs/ROADMAP.md` (now, next and later),
`docs/BACKLOG.md` (open tasks), and the per-workstream RFCs plus the
algorithm index in `docs/design/`. Route verbose / mechanical /
long-running work to subagents per
[`docs/process/subagent-workflow.md`](docs/process/subagent-workflow.md).

---

## 1) Layering rules (most important)

### Dependency direction

* `chess-corners` **may depend on** `chess-corners-core` and `box-image-pyramid`.
* `chess-corners-core` **must not depend on** `chess-corners`.
* `box-image-pyramid` **must not depend on** chess-specific crates.

### Where code goes

* **Core algorithms / hot path** → `chess-corners-core`
* **Standalone grayscale pyramid construction / reusable pyramid buffers** → `box-image-pyramid`
* **Convenience wrappers, builders, user-friendly enums, feature gating, docs** → `chess-corners`

### API exposure

* `chess-corners` should re-export only what users need.
* `chess-corners-core` is public but a “sharp tools” crate:

  * fewer stability guarantees; prefer `pub(crate)` where possible
  * minimal dependencies
  * everything public is exported from the crate root and covered by
    semver, including the low-level stage API (`ChessParams`,
    `RadonDetectorParams`, `RefinerKind`). There is no unstable
    namespace: keep internals `pub(crate)`.
  * the facade lowers its `DetectorConfig` onto these types; it does not
    re-export them.
* The `DenseDetector` and `CornerRefiner` traits are **sealed** — they
  are not external extension points. Add a detector or refiner in-crate
  (a new variant), never via a downstream `impl`.

---

## 2) Project goals and non-goals

### What this crate does

`chess-corners` detects chessboard **corners** with subpixel accuracy.
It does **not** do board topology / grid fitting, ChArUco decoding, or
camera calibration — those are downstream concerns. The pipeline:

1. **Response** — dense per-pixel cornerness (the ChESS 16-sample ring,
   or the Radon SAT detector), behind the `DenseDetector` trait.
2. **Detection** — threshold → non-maximum suppression → cluster filter
   (Radon adds a 3-point Gaussian peak fit).
3. **Refinement** — each detector's own localizer (ChESS center of
   mass, Radon peak fit), then one detector-independent image refiner on
   the input image, `DetectorConfig::refiner`: SaddlePoint in every preset
   but `DetectorConfig::chess()`, or `None` (see §6).
4. **Orientation** — two-axis grid-direction fit per corner (`RingFit`
   default, `DiskFit`, or none) with a per-axis `fit_std_error`, a
   fit-quality score.
5. **Descriptors** — the output
   `CornerDescriptor { x, y, response, axes, position_covariance }`; the
   covariance is opt-in (`DetectorConfig::uncertainty`).

An optional coarse-to-fine **multiscale pyramid** and an optional
integer **upscale** stage wrap the per-scale pipeline; both detectors
run under the same orchestrator. Users choose between three
speed/accuracy levels, `DetectorConfig::fast()`, `balanced()` and
`thorough()`; `DetectorConfig::default()` is `balanced()`. See
`docs/design/algorithms-index.md` for the full stage map.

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

---

## 3) Build, test, and quality gates

**Toolchain:** nightly is pinned via `rust-toolchain.toml` (the `simd`
feature needs nightly `portable_simd`). The default/stable build has an
MSRV of **Rust 1.91** (`rust-version` in `Cargo.toml`).

Before opening a PR, run the full gate sequence (CLAUDE.md is canonical):

* `cargo fmt --all --check`
* `cargo clippy --workspace --all-targets --all-features -- -D warnings`
* `cargo test --workspace --all-features`
* `cargo doc --workspace --no-deps --all-features` (broken intra-doc
  links and missing docs on public items are blocking)
* `mdbook build book`
* `cargo run -p xtask -- emit-schemas --check` (the committed config schema
  matches the Rust types)

When the bindings change, also:

* Python: `(cd crates/chess-corners-py && maturin develop --release)`
  (run inside the `.venv`, see *Python workflow*) then
  `pytest crates/chess-corners-py/python_tests`
* WASM: `wasm-pack build crates/chess-corners-wasm --target web`
* C: `cargo run -p chess-corners-capi --bin generate-ffi-header --features generate-header -- --check`

Minimal builds are still worth a spot check (`cargo test -p
chess-corners-core`, `cargo test -p chess-corners`). If benches exist
and you touched hot-path code, run the relevant bench target (only if
requested or CI requires it).

**Do not** introduce new warnings. Avoid `#[allow(...)]` unless justified in the PR.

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
  value (a real need, not a speculative knob — see CLAUDE.md KISS/YAGNI).

---

## 5) Performance rules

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

## 8) Documentation expectations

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

**Public-surface hygiene (critical):** anything that renders in
`cargo doc`, the book, the README, the CHANGELOG, or binding type stubs
describes *what the code does*, not how it got there. No lineage names
(`V1`, `Baseline`, “Phase N”), origin notes, or optimization narratives
for brand-new features. Internal context belongs in commit messages or
non-rendered `.rs` comments. CLAUDE.md is canonical on this; the user
treats violations as a quality issue, so sweep the whole change.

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

## 11) PR/commit expectations (for agents)

* Keep PRs focused (one feature/fix at a time).
* Include: summary, tests run, and any perf notes.
* If behavior changes: state it explicitly and provide a config/flag or migration notes.

Suggested commit prefixes:

* `feat:`, `fix:`, `refactor:`, `perf:`, `docs:`, `test:`

---

## 12) If you’re unsure

When trade-offs conflict (speed vs accuracy, stability vs cleanup):

* Preserve correctness + backwards compatibility first.
* Change a default only as §4, *Compatibility*, allows.
* Add tests and (if needed) a benchmark to justify the change.
