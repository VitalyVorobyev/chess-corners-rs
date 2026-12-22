# chess-corners-rs — internal knowledge base

This directory is the **internal** knowledge base for the workspace: planning,
design rationale, decisions, and reference notes. It is *not* published — the
public docs are the [book](../book/) (`book/src/`), the rustdoc API reference,
the README, and the CHANGELOG.

> **Internal vs published.** Because `docs/` is not published, design
> *rationale* and trade-off history are welcome here. The `AGENTS.md`
> "no dev-history on public surfaces" rule binds only the book, README,
> rustdoc, and CHANGELOG — not these files.

## Start here

| If you want… | Read |
|--------------|------|
| What is happening now, next and later | [`ROADMAP.md`](ROADMAP.md) |
| The open tasks | [`BACKLOG.md`](BACKLOG.md) |
| A closed task, or what milestone `M3` was | [`BACKLOG-ARCHIVE.md`](BACKLOG-ARCHIVE.md) |
| What shipped in a release | [`../CHANGELOG.md`](../CHANGELOG.md) |
| A map of every algorithm and how they connect | [`design/algorithms-index.md`](design/algorithms-index.md) |
| How the crates are layered | [`design/architecture.md`](design/architecture.md) |

## Layout

```
docs/
  README.md          ← you are here (KB index)
  ROADMAP.md         ← now, next, later; what is parked or not planned
  BACKLOG.md         ← open tasks (IDs, priority, status, deps)
  BACKLOG-ARCHIVE.md ← closed tasks, milestones M1–M6, the UQ program
  design/            ← architecture + per-workstream design docs / RFCs
    architecture.md          crate layering & data flow
    algorithms-index.md      atomic-algorithm map + DAG
    api-v1.0.md              public API stabilization RFC
    api-v2.0.md              2.0 API: refinement stage, uncertainty tier, removals
    cpp-vcpkg-bindings.md    C++/vcpkg binding design
    site-architecture.md     GitHub Pages site design
    perf-profiling.md        performance method, findings
    uncertainty-v2.md        position-uncertainty error model (1.6)
  reference/         ← current comparative notes
    detector-comparison.md   ChESS vs Radon
    refiner-comparison.md    refiner accuracy/throughput
    refiner-accuracy.md      refiner bias vs precision, covariance calibration
    refiner-robustness.md    refiners beyond one synthetic generator
    real-data-validation.md  localizers on a real calibration set
    uncertainty-model.md     evidence for the shipped position covariance
    asymmetry-term.md        an error term that was tested and not shipped
    orientation-sigma.md     what the per-axis orientation σ can be (UQ-06)
  process/           ← how we work
    review-workflow.md       release review pipeline
    subagent-workflow.md     subagent dispatch guide
  decisions/         ← architecture decision records (ADRs)
  changelog/         ← per-version release notes (indexed by ../CHANGELOG.md)
```

## Conventions

- **Design docs** live in `design/<name>.md`. A design doc is the place for
  rationale, alternatives considered, and open questions; the corresponding
  work is tracked as `<WS>-NN` tasks in `BACKLOG.md`.
- **ADRs** in `decisions/` are numbered and immutable once accepted; supersede
  rather than edit.
- **Tasks** use `<WS>-NN` IDs (see the `BACKLOG.md` legend). Every item under
  *Next* and *Later* in the ROADMAP names its task. When a task closes, its row
  gets an outcome and moves to `BACKLOG-ARCHIVE.md`; IDs are never reused.
- **Changelog**: `[Unreleased]` stays inline in the root `CHANGELOG.md`;
  released notes move under `changelog/X.Y.Z.md`.
