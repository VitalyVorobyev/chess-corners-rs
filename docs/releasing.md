# Releasing

One version covers all crates, the wheel and the npm package. Publishing starts from tags and
uses OIDC, so there are no tokens to manage. `semver-checks.yml` compares every pull request
with the last version on crates.io.

## Release

1. **Open the release pull request.**
   - In the root `Cargo.toml`, set `[workspace.package].version` and the versions of the three
     path dependencies. That of `chess-corners-core` is exact (`=X.Y.Z`), because the facade uses
     its `internal` module; so a fix in core needs a release of both crates. Run `cargo update --workspace`.
   - Move `[Unreleased]` from `CHANGELOG.md` to `docs/changelog/X.Y.Z.md` and add it to the
     index in `CHANGELOG.md`.
   - Run `python3 tools/check_doc_versions.py --fix`. It updates `chess-corners = "X.Y"` and
     the git tags of the C++ snippets in the READMEs, the book and `docs/`.
   - After the version bump, regenerate the timing tables in `README.md`, the book and the
     performance page. They name the version and give the fastest call, so the machine need not be idle. Review the diff:

     ```sh
     cargo run --release -p chess-corners --example levels_report -- --timing-only --seconds 180 --out levels.json
     python3 tools/render_level_timings.py levels.json
     ```
   - Update the status in [`ROADMAP.md`](ROADMAP.md).
   - If `cc_config` or a result struct changed since the last release, check that
     `cc_abi_version` was bumped (below).
2. **Merge it, then tag the merge commit twice.**

   ```sh
   git tag -a vX.Y.Z -m "vX.Y.Z" <merge-commit>
   git tag -a wasm-vX.Y.Z -m "wasm-vX.Y.Z" <merge-commit>
   git push origin vX.Y.Z wasm-vX.Y.Z
   ```

   | Tag | Workflow | Result |
   |---|---|---|
   | `v*` | `publish-crates.yml` | three crates on crates.io |
   | `v*` | `release-pypi.yml` | wheels and sdist on PyPI |
   | `v*` | `docs.yml` | GitHub Pages |
   | `wasm-v*` | `release-npm.yml` | `@vitavision/chess-corners` on npm |

   Without the `wasm-v` tag npm is skipped and nothing reports it.
3. **Check the registries.** A failed job can be run again: crates that are already published
   are skipped.
4. **Create the GitHub Release by hand.** The notes are the changelog text and a "Packages"
   list with links to crates.io (three), PyPI and npm.

   ```sh
   gh release create vX.Y.Z --verify-tag --title vX.Y.Z --notes-file notes.md
   ```

`box-image-pyramid-v*` publishes that crate alone. A fix for 1.x starts from the tag `v1.7.1`,
which is the last 1.x release.

## C ABI

A change to the layout or meaning of a C struct bumps the number returned by `cc_abi_version`
(`crates/chess-corners-capi/src/lib.rs`), `CHESS_CORNERS_ABI_VERSION` in `chess_corners.hpp` and
the test `abi_version_is_stable`. `cargo-semver-checks` does not see this. A new function or status code leaves the number as it is. The generated header is
checked with:

```sh
cargo run -p chess-corners-capi --bin generate-ffi-header --features generate-header -- --check
```

## Site

`docs.yml` publishes `.github/pages/` at the root, the book under `/book/` and the rustdoc under
`/api/`. `/demo/` redirects to vitavision.dev. It runs for `v*` tags only, so the site describes
the released version; to publish a correction, start it by hand. `scripts/build-site.sh` builds
the same tree locally.

The numbers and pictures of the performance page are committed. CI does not regenerate them:
run `scripts/gen-perf-data.sh` and commit the result.
