# Internal documentation

For maintainers. Not published: the public documents are the [book](../book/src/),
the rustdoc, the README and the CHANGELOG. The rules for changes are in
[`AGENTS.md`](../AGENTS.md).

| Question | File |
|---|---|
| What is next, and what is not planned? | [`ROADMAP.md`](ROADMAP.md) |
| Which tasks are open? | [`BACKLOG.md`](BACKLOG.md) |
| Why is it like this? Has this idea been tried? | [`DECISIONS.md`](DECISIONS.md) |
| Where does each stage live, and in which pixel frame does it work? | [`architecture.md`](architecture.md) |
| How do I measure speed, and what is already known? | [`performance.md`](performance.md) |
| How do I release, or change the site or the vcpkg port? | [`releasing.md`](releasing.md) |
| What are the measurements behind a decision? | [`reference/`](reference/) |
| How do we work with subagents and review a release? | [`process/`](process/) |

A closed task leaves `BACKLOG.md`. If its result binds future work, write it to
`DECISIONS.md`. Git history keeps the rest, including the former design documents,
decision records and task archive (last in the tree at `b377547`).
