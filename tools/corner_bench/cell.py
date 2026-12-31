"""One cell of the benchmark: every visible corner of its captures and what each config did with it."""
from __future__ import annotations

import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

import pattern
import reference as R

MARGIN = 8.0  # px from the image border to a scored corner
RADIUS = 2.0  # largest match radius, px
RADIUS_REL = 0.088  # and in squares: half way to the nearest corner of a ChArUco marker
READABLE = {"r2": 0.8, "sd": 0.1}  # least share of variance explained, largest position error of the pattern fit
RASTER = 64  # px per square in the board pictures of the runner
KINDS = ("misplaced", "marker", "board", "off", "unreadable")
FALSE = KINDS[:4]  # what counts; next to an unreadable corner nobody can tell
STRATA = {
    "square": [0, 15, 25, 40, 60, np.inf],
    "blur": [0, 1, 2, 4, np.inf],
    "contrast": [0, 40, 80, 160, np.inf],
    "border": [MARGIN, 16, 40, np.inf],
    "tilt": [0, 20, 40, 90],
}


def build_reference(capture: dict, out: Path) -> dict:
    """Geometry of `reference.build` plus the pattern fit; stored in `out/reference`."""
    ref = R.build(capture, out)
    raster = (out / "boards" / f"{capture['id']}.png", RASTER)
    window = capture.get("fit_window", pattern.WINDOW)
    jobs = [(R.folder(capture) / i["path"], raster, ref[i["view"], i["cam"]], window) for i in capture["images"]]
    with ProcessPoolExecutor() as pool:
        for i, fits in zip(capture["images"], pool.map(pattern.fit_image, jobs)):
            ref[i["view"], i["cam"]]["fit"] = fits
    path = out / "reference" / f"{capture['id']}.pkl"
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(pickle.dumps((R.sources(capture, out), ref)))
    return ref


def at_scale(ref: dict, s: int, use_pattern: bool) -> dict:
    """The board corners of one image in the image reduced `s` times, with their properties."""
    f = dict(zip(pattern.FIELDS, ref["fit"].T))
    square = np.sqrt(np.abs(np.linalg.det(ref["step"]))) / s
    with np.errstate(invalid="ignore"):
        readable = (f["r2"] >= READABLE["r2"]) & (f["sd"] <= READABLE["sd"]) & (np.hypot(f["dx"], f["dy"]) <= 0.12 * square * s)
    shift = np.where(readable[:, None], np.stack([f["dx"], f["dy"]], 1), 0.0) if use_pattern else 0.0
    sv = np.linalg.svd(ref["step"], compute_uv=False)
    xy = (ref["xy"] + shift + 0.5) / s - 0.5
    size = np.array(ref["size"]) // s
    c = ref["corner"]
    out = {
        "ids": ref["ids"], "xy": xy, "geo": (ref["xy"] + 0.5) / s - 0.5, "step": ref["step"] / s, "square": square,
        "blur": f["blur"] / s, "contrast": f["contrast"], "readable": readable, "exact": readable & (f["blur"] <= pattern.EXACT * square * s),
        "tilt": np.degrees(np.arccos(sv[:, 1] / sv[:, 0])), "border": np.min(np.column_stack([xy, size - 1 - xy]), 1),
    }
    return {k: v[c] for k, v in out.items()} | {"size": size}


def radii(px: float) -> tuple[float, float]:
    """The match radius, px, and its limit in squares, which widens with it up to where `misplaced` ends."""
    return px, min(RADIUS_REL * px / RADIUS, 0.12)


def match(ref: np.ndarray, det: np.ndarray, radius: np.ndarray) -> np.ndarray:
    """Index of the detection of every reference corner or -1: closest pairs first, each used once."""
    out = np.full(len(ref), -1)
    if len(ref) == 0 or len(det) == 0:
        return out
    near = cKDTree(det).query_ball_point(ref, radius)
    pairs = [(float(np.hypot(*(det[i] - ref[c]))), c, i) for c, hits in enumerate(near) for i in hits]
    used = set()
    for _, c, i in sorted(pairs):
        if out[c] < 0 and i not in used:
            out[c] = i
            used.add(i)
    return out


def false_kind(ref: dict, det: np.ndarray, target: dict) -> np.ndarray:
    """`KINDS` index of unmatched detections, from their place on the board."""
    if len(det) == 0:
        return np.zeros(0, int)
    if len(ref["xy"]) == 0:
        return np.full(len(det), KINDS.index("off"))
    _, n = cKDTree(ref["xy"]).query(det)
    offset = np.linalg.solve(ref["step"][n], (det - ref["xy"][n])[:, :, None])[:, :, 0]
    at = ref["ids"][n] + offset
    d = np.abs(offset)
    inside = np.all((at > 0) & (at < (target["cols"], target["rows"])), 1)
    if target["kind"] == "charuco":
        # A marker, or the white inset of a black square: the middle part of any square.
        cell = np.abs(at - np.floor(at) - 0.5).max(1)
        code = cell <= max(target["marker_rel"], target.get("inner_square_rel") or 0) / 2 + 0.02
    else:  # A dot, 1/3 square wide, in the middle of an edge.
        q = np.abs(at - np.rint(at))
        code = np.hypot(q.max(1) - 0.5, q.min(1)) <= 1 / 6 + 0.02
    close = d.max(1) <= 0.12
    unreadable = ~ref["readable"][n] & (d.max(1) <= 0.5)
    return np.select([~inside, unreadable, close, code], [KINDS.index(k) for k in ("off", "unreadable", "misplaced", "marker")], KINDS.index("board"))


@dataclass
class Cell:
    name: str
    configs: list[str]
    clusters: list = field(default_factory=list)  # resampling units: a pose, with all cameras and repeats
    images: list = field(default_factory=list)  # (capture, view, camera, cluster index)
    ref: dict = field(default_factory=dict)  # arrays over corners
    found: dict = field(default_factory=dict)  # config -> (corners, 2) px, NaN if missed
    axes: dict = field(default_factory=dict)  # config -> (corners, 2) rad
    false: dict = field(default_factory=dict)  # config -> (images, KINDS) counts
    labels: dict = field(default_factory=dict)  # config -> (images, [right, wrong]) counts

    def scored(self) -> np.ndarray:
        return self.ref["readable"] & (self.ref["border"] >= MARGIN)

    def sums(self, values: np.ndarray, per_image: bool = False) -> np.ndarray:
        """Sum of `values` over the corners (or images) of each cluster."""
        of_image = np.array([i[3] for i in self.images])
        index = of_image if per_image else of_image[self.ref["image"]]
        return np.bincount(index, values, len(self.clusters))


def load_cell(captures: list[dict], scale: int, names: list[str], out: Path, use_pattern: bool = True, radius=(RADIUS, RADIUS_REL), raws=None, refs=None) -> Cell:
    """Match every config of `names` with the reference. `raws[config][capture id]` and
    `refs[capture id]` replace what is stored."""
    cell = Cell(f"{captures[0].get('cell', captures[0]['id'])}@{scale}", list(names))
    cell.clusters = sorted({(c["poses"], i["view"]) for c in captures for i in c["images"]})
    index = {c: n for n, c in enumerate(cell.clusters)}
    rows, found, axes = [], {n: [] for n in names}, {n: [] for n in names}
    cell.false, cell.labels = {n: [] for n in names}, {n: [] for n in names}
    binaries, configs = set(), set()
    for capture in captures:
        negative = capture["target"]["kind"] == "none"
        ref_of = {} if negative else refs[capture["id"]] if refs else R.load(capture, out)
        det = {n: raws[n][capture["id"]] if raws and n in raws else R.load_raw(out, capture, scale, n) for n in names}
        for i in capture["images"]:
            key = (i["view"], i["cam"])
            image = len(cell.images)
            cell.images.append((capture["id"], *key, index[capture["poses"], i["view"]]))
            binaries |= {det[n][key]["binary"] for n in names}
            configs |= {(n, det[n][key]["config"]) for n in names}
            if negative:
                for n in names:
                    cell.false[n].append(np.bincount([KINDS.index("off")] * len(det[n][key]["corners"]), minlength=len(KINDS)))
                    cell.labels[n].append([0, 0])
                continue
            ref = at_scale(ref_of[key], scale, use_pattern)
            near = np.minimum(radius[0], radius[1] * ref["square"])
            inside = ref["border"] >= 0
            rows.append({k: v[inside] for k, v in ref.items() if k != "size"} | {"image": np.full(inside.sum(), image)})
            for n in names:
                c = det[n][key]["corners"]
                m = match(ref["xy"], c[:, :2], near)
                padded = np.vstack([c, np.full((1, c.shape[1]), np.nan)])[m]
                found[n].append(padded[inside, :2])
                axes[n].append(padded[inside][:, [3, 5]])
                rest = np.setdiff1d(np.arange(len(c)), m)
                cell.false[n].append(np.bincount(false_kind(ref, c[rest, :2], capture["target"]), minlength=len(KINDS)))
                labels = det[n][key]["labels"]
                j = R.lookup(ref["ids"], R.grid_ids(labels, capture["target"]["square_mm"]))
                known = np.flatnonzero(j >= 0)
                right, judged = np.zeros(len(j), bool), np.ones(len(j), bool)
                right[known] = np.hypot(*(labels[known, 2:4] - ref["xy"][j[known]]).T) <= near[j[known]]
                judged[known] = ref["readable"][j[known]]
                cell.labels[n].append([np.sum(right & judged), np.sum(~right & judged)])
    if len(binaries) > 1:
        raise SystemExit("the stored detections come from different builds: run `detect` again for all configs")
    if len(configs) > len(names):
        raise SystemExit("a name stands for different configs in different captures: run `detect` again for all captures")
    if rows:
        cell.ref = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
        cell.found = {n: np.concatenate(found[n]) for n in names}
        cell.axes = {n: np.concatenate(axes[n]) for n in names}
    cell.false = {n: np.array(v) for n, v in cell.false.items()}
    cell.labels = {n: np.array(v) for n, v in cell.labels.items()}
    return cell


def select(manifest: dict[str, dict], name: str) -> tuple[list[dict], int]:
    """Captures of `cell` or `capture id`, with an optional `@scale` and `/role`."""
    name, _, role = name.partition("/")
    name, _, scale = name.partition("@")
    chosen = [c for c in manifest.values() if name in (c["id"], c.get("cell")) and role in ("", c["role"])]
    if not chosen:
        raise SystemExit(f"no capture for {name!r}; cells: {', '.join(sorted({c.get('cell', c['id']) for c in manifest.values()}))}")
    return chosen, int(scale or 1)


def expand(path: str) -> Path:
    return Path(os.path.expandvars(path))
