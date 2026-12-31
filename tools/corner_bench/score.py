"""Tables of the corner benchmark. One command per table; the same input gives the same output.

    python score.py MANIFEST OUT reference [CAPTURE ...]
    python score.py MANIFEST OUT data
    python score.py MANIFEST OUT sensitivity CELL --configs a,b,c     does the reference decide recall?
    python score.py MANIFEST OUT MEASURE CELL --configs a,b,c [--by STRATUM]

CELL is a `cell` or `id` of the manifest, with an optional scale and role: `rig-charuco@4/judging`.
The first config is the baseline of the differences. MEASURE: recall, false, labels, error, axes,
locking, scatter, held-out, time. README.md says what each can and cannot see.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import cell as C
import measures as M
import reference as R
from stats import table


def data_table(manifest: dict, out: Path) -> str:
    """Images, resampling units, scored corners per capture and the share in every stratum."""
    lines = ["| capture | role | images | units | readable | exact | unreadable | " + " | ".join(f"{k} {tuple(v[1:-1])} %" for k, v in C.STRATA.items()) + " |", "|" + "---|" * (7 + len(C.STRATA))]
    for c in manifest.values():
        units = len({i["view"] for i in c["images"]})
        if c["target"]["kind"] == "none":
            lines.append(f"| {c['id']} | {c['role']} | {len(c['images'])} | {units} | none |" + " |" * (2 + len(C.STRATA)))
            continue
        ref = R.load(c, out)
        for s in c["scales"]:
            r = [C.at_scale(ref[i["view"], i["cam"]], s, True) for i in c["images"]]
            r = {k: np.concatenate([x[k] for x in r]) for k in ("readable", "exact", *C.STRATA)}
            inside = r["border"] >= C.MARGIN
            ok = inside & r["readable"]
            shares = [" / ".join(f"{100 * x / ok.sum():.0f}" for x in np.histogram(r[k][ok], [*v[:-1], 1e9])[0]) for k, v in C.STRATA.items()]
            lines.append(f"| {c['id']}@{s} | {c['role']} | {len(c['images'])} | {units} | {ok.sum()} | {(ok & r['exact']).sum()} | {(inside & ~r['readable']).sum()} | " + " | ".join(shares) + " |")
    return "\n".join(lines)


def sensitivity_table(captures: list[dict], scale: int, names: list[str], out: Path) -> str:
    """Recall in percent under other ways to make the reference and to match."""
    stored = {c["id"]: R.load(c, out) for c in captures}

    def rebuilt(**kw):
        refs = {c["id"]: R.build(c, out, **kw) for c in captures}
        for i, ref in refs.items():  # keep the readable corners and strata of the stored fit
            for key, r in ref.items():
                old = stored[i][key]
                j = R.lookup(old["ids"], r["ids"])
                r["fit"] = np.where(j[:, None] >= 0, old["fit"][j], np.nan)
        return refs

    variants = {"as scored": {}, **{f"radius {r} px": {"radius": C.radii(r)} for r in (1, 1.5, 3)}, "cameras alone": {"use_pattern": False}}
    for order in (0, 1, 3):
        variants[f"cameras alone, correction of degree {order}"] = {"use_pattern": False, "refs": rebuilt(order=order)}
    for n in R.LOCALIZERS:
        rest = [m for m in R.LOCALIZERS if m != n]
        variants[f"cameras alone, poses without {n}"] = {"use_pattern": False, "refs": rebuilt(localizers=rest)}
    lines = ["| reference | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for title, kw in variants.items():
        cell = C.load_cell(captures, scale, names, out, **kw)
        ok = cell.scored()
        lines.append(f"| {title} | " + " | ".join(f"{100 * np.isfinite(cell.found[n][ok, 0]).mean():.2f}" for n in names) + " |")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("manifest", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("measure", choices=["reference", "data", "sensitivity", "recall", "false", "labels", "error", "axes", "locking", "scatter", "held-out", "time"])
    p.add_argument("cell", nargs="*")
    p.add_argument("--configs", default="balanced", help="names of stored configs, the baseline first")
    p.add_argument("--by", choices=list(C.STRATA), help="recall, error: one column per stratum")
    p.add_argument("--order", type=int, default=2, help="scatter: degree of the motion that is taken out")
    p.add_argument("--model", choices=["pose", "smooth"], default="pose", help="held-out: what is fitted to one half")
    p.add_argument("--corners", choices=["exact", "blurred", "all"], default="all", help="scatter, held-out: which common corners")
    p.add_argument("--radius", type=float, default=C.RADIUS, help="match radius, px; its limit in squares widens in proportion, up to 0.12")
    a = p.parse_args()
    manifest = R.load_manifest(a.manifest)

    if a.measure == "reference":
        for c in [manifest[i] for i in a.cell] or manifest.values():
            if c["target"]["kind"] != "none":
                C.build_reference(c, a.out)
                print(c["id"], flush=True)
        return
    if a.measure == "data":
        print(data_table(manifest, a.out))
        return
    if len(a.cell) != 1:
        p.error("one CELL is needed")
    names = a.configs.split(",")
    captures, scale = C.select(manifest, a.cell[0])
    if a.measure == "sensitivity":
        print(sensitivity_table(captures, scale, names, a.out))
        return
    if a.measure == "time":
        print(table(M.timing(captures, scale, names, a.out), names[0]))
        return
    radius = C.radii(a.radius)
    cell = C.load_cell(captures, scale, names, a.out, radius=radius)
    if captures[0]["target"]["kind"] == "none" and a.measure != "false":
        p.error("a cell without a board has false corners only")
    measure = {
        "recall": lambda: M.recall(cell, a.by),
        "false": lambda: M.false_corners(cell),
        "labels": lambda: M.labels(cell),
        "error": lambda: M.error(cell, a.by),
        "axes": lambda: M.axis_angles(cell),
        "locking": lambda: M.locking(cell),
        "scatter": lambda: M.repeat_scatter(cell, a.order, a.corners),
        "held-out": lambda: M.held_out(cell, manifest, a.model, a.corners),
    }[a.measure]()
    size = f"; match radius {radius[0]:g} px or {radius[1]:.3f} squares, median {np.median(np.minimum(radius[0], radius[1] * cell.ref['square'])):.2f} px" if cell.ref else ""
    print(f"{cell.name}: {len(cell.images)} images, {len(cell.clusters)} resampling units{size}\n")
    print(table(measure, names[0]))
    if len(names) > 1:
        print("\n(share of the variance in one of the poses that differ); a hint: one pose decides, or too few differ")


if __name__ == "__main__":
    main()
