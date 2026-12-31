"""The measures: each returns, per config, sums over the resampling units that `stats.table` turns
into values with intervals. What each one can and cannot see: README.md."""
from __future__ import annotations

import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import geometry as G
import reference as R
from cell import FALSE, KINDS, MARGIN, STRATA, Cell, expand
from stats import Column

ANGLE_OFF = 10.0  # degrees; an axis farther off than this is no use to a grid finder



def stratum_masks(cell: Cell, by: str | None) -> dict[str, np.ndarray]:
    """`{label: corners}`; without `by` the readable and the unreadable corners, by border also the
    strip that is not scored."""
    inside = cell.ref["border"] >= MARGIN
    if by is None:
        return {"readable": cell.scored(), "unreadable": inside & ~cell.ref["readable"]}
    edges = STRATA[by]
    v = cell.ref[by]
    strip = {f"border 0-{MARGIN:g}, not scored": cell.ref["readable"] & (v < MARGIN)} if by == "border" else {}
    return strip | {f"{by} {lo:g}-{hi:g}": cell.scored() & (v >= lo) & (v < hi) for lo, hi in itertools.pairwise(edges)}


def common(cell: Cell, corners: str = "all") -> np.ndarray:
    """Scored corners that every config of the cell found: `all`, `exact` (true position known well)
    or `blurred` (the others)."""
    use = cell.scored() & np.all([np.isfinite(f[:, 0]) for f in cell.found.values()], 0)
    return use & {"all": True, "exact": cell.ref["exact"], "blurred": ~cell.ref["exact"]}[corners]


def recall(cell: Cell, by: str | None = None) -> dict[str, list[Column]]:
    """Share of the corners with a detection within the match radius, by stratum, in percent."""
    out = {}
    for n in cell.configs:
        hit = np.isfinite(cell.found[n][:, 0])
        out[n] = [Column(f"{k} ({m.sum()})", cell.sums(100.0 * (hit & m)), cell.sums(m * 1.0), "points") for k, m in stratum_masks(cell, by).items() if m.any()]
    return out


def false_corners(cell: Cell) -> dict[str, list[Column]]:
    """Detections that are no corner of the board, per image: all, then by place."""
    images = cell.sums(np.ones(len(cell.images)), per_image=True)
    out = {}
    for n in cell.configs:
        f = cell.false[n].astype(float)
        columns = [Column("false/image", cell.sums(f[:, : len(FALSE)].sum(1), True), images, "count")]
        out[n] = columns + [Column(k, cell.sums(f[:, i], True), images, "count") for i, k in enumerate(KINDS)]
    return out


def labels(cell: Cell) -> dict[str, list[Column]]:
    """Corners that calib-targets labelled, right and wrong, per image."""
    images = cell.sums(np.ones(len(cell.images)), per_image=True)
    return {n: [Column(k, cell.sums(cell.labels[n][:, i].astype(float), True), images, "count") for i, k in enumerate(("right", "wrong"))] for n in cell.configs}


def error(cell: Cell, by: str | None = None) -> dict[str, list[Column]]:
    """RMS distance per axis to the pattern fit, on exact corners all configs found."""
    use, out = common(cell, "exact"), {}
    masks = {"all": use} if by is None else {k: m & use for k, m in stratum_masks(cell, by).items()}
    for n in cell.configs:
        e = np.nan_to_num(cell.found[n] - cell.ref["xy"])
        out[n] = [Column(f"rms {k} ({m.sum()})", cell.sums((e**2).sum(1) * m), cell.sums(2.0 * m), "rms") for k, m in masks.items() if m.any()]
        out[n] += [Column(f"mean {a}", cell.sums(e[:, i] * use), cell.sums(use * 1.0), "px") for i, a in enumerate("xy")]
    return out


def axis_angles(cell: Cell) -> dict[str, list[Column]]:
    """Error of the two axis angles against the grid directions of the reference, modulo 180 degrees."""
    use = cell.scored() & np.all([np.isfinite(a).all(1) for a in cell.axes.values()], 0)
    step = cell.ref["step"]
    truth = np.stack([np.arctan2(step[:, 1, i], step[:, 0, i]) for i in (0, 1)], 1)
    out = {}
    for n in cell.configs:
        a = np.nan_to_num(cell.axes[n])
        wrap = lambda d: np.degrees(np.abs((d + np.pi / 2) % np.pi - np.pi / 2))
        pairs = np.stack([wrap(a - truth), wrap(a[:, ::-1] - truth)])
        e = pairs[pairs.max(2).argmin(0), np.arange(len(a))]
        good = e.max(1) <= ANGLE_OFF
        out[n] = [
            Column(f"rms of those within {ANGLE_OFF:g} deg", cell.sums((e**2).sum(1) * (use & good)), cell.sums(2.0 * (use & good)), "rms"),
            Column(f"farther off, % ({use.sum()})", cell.sums(100.0 * (use & ~good)), cell.sums(use * 1.0), "points"),
        ]
    return out


def locking(cell: Cell) -> dict[str, list[Column]]:
    """How far positions are pulled toward pixel centres, px (negative: toward pixel edges).

    `phase` needs corners at all phases: mean cos(2 pi x) / pi of the positions alone, shown next
    to that of the reference. `pull` needs the reference: the part of the error that follows
    -sin(2 pi x).
    """
    use, out = common(cell, "exact"), {}
    ref = cell.ref["xy"]

    def columns(p, name):
        w = cell.sums(2.0 * use)
        f = [cell.sums(fn(2 * np.pi * np.nan_to_num(p)).sum(1) * use) for fn in (np.cos, np.sin)]
        return [Column(f"{name} cos", f[0] / np.pi, w, "px"), Column(f"{name} sin", f[1] / np.pi, w, "px")]

    for n in cell.configs:
        e = np.nan_to_num(cell.found[n] - ref)
        s = np.sin(2 * np.pi * ref)
        pull = Column("pull", cell.sums(-(e * s).sum(1) * use), cell.sums((s**2).sum(1) * use), "px")
        out[n] = [pull, *columns(cell.found[n], "phase"), *columns(ref, "phase of reference")]
    return out


def repeat_scatter(cell: Cell, order: int = 2, corners: str = "all") -> dict[str, list[Column]]:
    """Scatter per axis of one position between runs of the same poses.

    Between two runs the board moved a little. A polynomial of degree `order` in the image position
    takes that motion out of the differences, per image and config; the rest is the scatter of two
    positions.
    """
    use = common(cell, corners)
    index = {}
    for n, (image, i) in enumerate(zip(cell.ref["image"], cell.ref["ids"])):
        if use[n]:
            capture, view, cam, cluster = cell.images[image]
            index.setdefault((view, cam, cluster), {}).setdefault(capture, {})[tuple(i)] = n
    sums = {n: np.zeros((2, len(cell.clusters))) for n in cell.configs}
    for (_, _, cluster), runs in index.items():
        for a, b in itertools.combinations(sorted(runs), 2):
            ids = sorted(runs[a].keys() & runs[b].keys())
            ia, ib = np.array([runs[a][i] for i in ids], int), np.array([runs[b][i] for i in ids], int)
            A = R.smooth_basis(cell.ref["geo"][ia], cell.ref["geo"].max(0) + 1, order)
            if len(ids) < 2 * A.shape[1]:
                continue
            for n in cell.configs:
                d = cell.found[n][ia] - cell.found[n][ib]
                r = d - A @ np.linalg.lstsq(A, d, rcond=None)[0]
                sums[n][:, cluster] += (r**2).sum() / 2, 2.0 * (len(ids) - A.shape[1])
    pairs = int(sums[cell.configs[0]][1].sum() / 2)
    if not pairs:
        raise SystemExit(f"{cell.name}: no image with enough {corners} corners was taken twice in the same pose (`poses` of the manifest)")
    return {n: [Column(f"scatter, {corners}, order {order} ({pairs})", *s, "rms")] for n, s in sums.items()}


def folds(ids: np.ndarray) -> np.ndarray:
    """Two halves of the board in blocks of 2x2 corners, so that both hold corners of either polarity."""
    return (ids[:, 0] // 2 + ids[:, 1] // 2) % 2


def _held_out(job):
    cv2.setNumThreads(1)
    rig, cover, square, seen = job
    total = np.zeros(2)
    for fold in (0, 1):
        fit = {c: (R.board_xyz(i[folds(i) == fold], square), p[folds(i) == fold]) for c, (i, p) in seen.items()}
        fit = {c: v for c, v in fit.items() if len(v[0]) >= 8}
        if not fit:
            continue
        pose = G.fit_pose(rig, fit, cover)
        for c in fit:
            i, p = seen[c]
            test = folds(i) != fold
            r = p[test] - G.project(rig[c], pose, R.board_xyz(i[test], square), cover)
            total += np.nansum(r**2), 2.0 * test.sum()
    return total


def held_out(cell: Cell, manifest: dict, model: str, corners: str = "all") -> dict[str, list[Column]]:
    """RMS residual per axis of corners that did not take part in the fit, on corners all configs found.

    `pose`: one rig pose per view, from half the corners. `smooth`: per image, a polynomial of
    degree 2 for the deviation from the reference; it takes up pose, camera and offset errors.
    """
    use, out = common(cell, corners), {}
    of_image = cell.ref["image"]
    groups: dict[tuple, list[int]] = {}
    for n, (capture, view, cam, _) in enumerate(cell.images):
        groups.setdefault((capture, view), []).append(n)
    with ProcessPoolExecutor() as pool:
        for name in cell.configs:
            num, den, jobs, where = np.zeros(len(cell.clusters)), np.zeros(len(cell.clusters)), [], []
            for (capture, view), images in groups.items():
                c, seen = manifest[capture], {}
                for image in images:
                    k = use & (of_image == image)
                    if k.sum() >= 24:
                        seen[cell.images[image][2]] = (cell.ref["ids"][k], cell.found[name][k], cell.ref["geo"][k])
                cluster = cell.images[images[0]][3]
                if model == "pose" and seen:
                    if not c.get("cameras"):
                        raise SystemExit(f"{capture}: no rig file, use --model smooth")
                    jobs.append((G.load_rig(expand(c["cameras"])), c["cover_mm"], c["target"]["square_mm"], {k: v[:2] for k, v in seen.items()}))
                    where.append(cluster)
                for ids, p, geo in seen.values() if model == "smooth" else ():
                    A, d, f = R.smooth_basis(geo, geo.max(0) + 1, 2), p - geo, folds(ids)
                    for fold in (0, 1):
                        r = (d - A @ np.linalg.lstsq(A[f == fold], d[f == fold], rcond=None)[0])[f != fold]
                        num[cluster] += (r**2).sum()
                        den[cluster] += r.size
            for cluster, s in zip(where, pool.map(_held_out, jobs)):
                num[cluster] += s[0]
                den[cluster] += s[1]
            if not den.any():
                raise SystemExit(f"{cell.name}: no image has enough {corners} corners")
            out[name] = [Column(f"held-out, {model}, {corners} ({int(den.sum() / 2)})", num, den, "rms")]
    return out


def timing(captures: list[dict], scale: int, names: list[str], out: Path) -> dict[str, list[Column]]:
    """Milliseconds per image: the mean over images of the least and of the median time."""
    rows = {n: [] for n in names}
    for c in captures:
        ms = json.loads((out / "timing" / f"{c['id']}@{scale}.json").read_text())["ms"]
        for n in names:
            rows[n] += [((c["poses"], r["view"]), r["min"], r["median"]) for r in ms[n]]
    clusters = {k: i for i, k in enumerate(sorted({r[0] for r in rows[names[0]]}))}
    result = {}
    for n in names:
        at = np.array([clusters[r[0]] for r in rows[n]])
        sums = [np.bincount(at, [r[i] for r in rows[n]], len(clusters)) for i in (1, 2)]
        result[n] = [Column(k, s, np.bincount(at, minlength=len(clusters)) * 1.0, "ms") for k, s in zip(("min", "median"), sums)]
    return result
