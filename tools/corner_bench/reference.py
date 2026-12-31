"""Where every board corner of a capture is, whatever a detector finds.

The cameras come from another target, or, where a capture has no rig file, from
its own corners. One pose per view is fitted to labelled corners. So that no
compared config is favoured, an observation is the mean of the positions of three
localizers (`LOCALIZERS`), each run without the others; two must agree on it.
A smooth correction per camera, common to all views of a capture, then takes up
the disagreement between the cameras' own target and the board.
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import geometry as G

LOCALIZERS = ("chess15", "chess15_saddle", "radon_peak")  # center of mass, saddle point, peak fit
AGREE = 1.0  # px between localizers of one observation
ORDER = 2  # total degree of the correction per camera
ENOUGH = 8  # corners for the pose of a view
LOST = 3.0  # px, median residual of a pose that found a wrong minimum
AROUND = 1.5  # squares beyond the image border that are kept, to place detections on the board


KEYS = {
    "capture": {"id", "cell", "poses", "role", "root", "target", "cameras", "cover_mm", "fit_window", "scales", "images"},
    "target": {"kind", "rows", "cols", "square_mm", "marker_rel", "dictionary", "inner_square_rel"},
    "image": {"view", "cam", "path"},
}


def load_manifest(path) -> dict[str, dict]:
    captures = json.loads(Path(path).read_text())["captures"]
    for c in captures:
        for kind, entries in (("capture", [c]), ("target", [c["target"]]), ("image", c["images"])):
            unknown = set().union(*entries) - KEYS[kind]
            if unknown:
                raise SystemExit(f"{c['id']}: unknown keys in {kind}: {', '.join(sorted(unknown))}")
        if len({(i["view"], i["cam"]) for i in c["images"]}) < len(c["images"]):
            raise SystemExit(f"{c['id']}: two images of the same view and camera")
    return {c["id"]: {"scales": [1], "cover_mm": 0.0, "poses": c["id"], **c} for c in captures}


def folder(capture: dict) -> Path:
    path = Path(os.path.expandvars(capture["root"]))
    if "$" in str(path):
        raise SystemExit(f"{path}: environment variable not set")
    return path


def load_raw(out: Path, capture: dict, scale: int, name: str) -> dict[tuple, dict]:
    """`{(view, cam): image record}` of one config; `corners` and `labels` become arrays."""
    data = json.loads((out / "raw" / f"{capture['id']}@{scale}" / f"{name}.json").read_text())
    images = {}
    for r in data["images"]:
        labels = r["labels"] if isinstance(r["labels"], list) else []
        r["corners"] = np.array(r["corners"], float).reshape(-1, 10)
        r["labels"] = np.array(labels, float).reshape(-1, 5)
        r["binary"], r["config"] = data["binary"], json.dumps([data["config"], data["variant"]])
        images[r["view"], r["cam"]] = r
    return images


def grid_ids(labels: np.ndarray, square: float) -> np.ndarray:
    return np.rint(labels[:, :2] / square).astype(int)


def observations(raws: list[dict], square: float) -> dict[tuple, tuple]:
    """`{(view, cam): (ids, pixels)}`: mean position of the localizers that labelled a corner.
    All but one of them have to; only `sensitivity` runs with less than three."""
    out, need = {}, max(1, len(raws) - 1)
    for key in raws[0]:
        seen: dict[tuple, list] = {}
        for raw in raws:
            r = raw[key]["labels"]
            for i, xy in zip(grid_ids(r, square), r[:, 2:4]):
                seen.setdefault(tuple(i), []).append(xy)
        good = {i: np.mean(p, 0) for i, p in seen.items() if len(p) >= need and np.ptp(p, axis=0).max() <= AGREE}
        if len(good) >= 6:
            out[key] = (np.array(list(good)), np.array(list(good.values())))
    return out


def smooth_basis(px: np.ndarray, size, order: int) -> np.ndarray:
    u, v = (np.clip(px, 0, np.array(size) - 1) / (np.array(size) - 1) * 2 - 1).T
    return np.stack([u**i * v**j for i in range(order + 1) for j in range(order + 1 - i)], 1)


def fit_smooth(px: np.ndarray, r: np.ndarray, size, order: int) -> np.ndarray:
    """Coefficients of a polynomial for the residuals r; outliers beyond 4 robust sigmas are left out."""
    A = smooth_basis(px, size, order)
    keep = np.ones(len(r), bool)
    for _ in range(5):
        c = np.linalg.lstsq(A[keep], r[keep], rcond=None)[0]
        d = np.hypot(*(r - A @ c).T)
        keep = d <= 4 * max(np.median(d) / 1.18, 0.02)
    return c


def board_xyz(ids: np.ndarray, square: float) -> np.ndarray:
    return np.column_stack([ids * square, np.zeros(len(ids))])


def _pose(args):
    cv2.setNumThreads(1)
    return G.fit_pose(*args)


def self_calibrate(obs: dict, square: float, size) -> dict[tuple, tuple]:
    """`{(view, cam): (K, dist, r, t)}` from the corners themselves, each camera and view on its own."""
    models = {}
    for cam in sorted({c for _, c in obs}):
        keys = [k for k in obs if k[1] == cam]
        X = [board_xyz(obs[k][0], square).astype(np.float32) for k in keys]
        px = [obs[k][1].astype(np.float32) for k in keys]
        f = 10.0 * size[0]
        K = np.array([[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1.0]])
        _, K, dist, r, t = cv2.calibrateCamera(X, px, size, K, None, flags=cv2.CALIB_USE_INTRINSIC_GUESS)
        models |= {k: (K, dist, r[i], t[i]) for i, k in enumerate(keys)}
    return models


def build(capture: dict, out: Path, order: int = ORDER, localizers=LOCALIZERS) -> dict[tuple, dict]:
    """Per image, for the points of the board's grid in and just around it: `ids` (column, row),
    `corner` (false on the outline of the board), `xy` and `step`, the pixels per
    square along the columns and rows."""
    square, scale = capture["target"]["square_mm"], 1
    raws = [load_raw(out, capture, scale, n) for n in localizers]
    size = {k: tuple(r["size"]) for k, r in raws[0].items()}
    obs = observations(raws, square)
    rows, cols = capture["target"]["rows"], capture["target"]["cols"]
    grid = np.array([(c, r) for r in range(rows + 1) for c in range(cols + 1)])
    corner = np.all((grid > 0) & (grid < (cols, rows)), 1)
    views, cams = sorted({v for v, _ in size}), sorted({c for _, c in size})
    correction = {c: np.zeros((len(smooth_basis(np.zeros((1, 2)), (2, 2), order)[0]), 2)) for c in cams}

    if capture.get("cameras"):
        rig = G.load_rig(os.path.expandvars(capture["cameras"]))
        poses: dict = {}

        def place(key, X):
            if key[0] not in poses:
                return np.full((len(X), 2), np.nan)
            return G.project(rig[key[1]], poses[key[0]], X, capture["cover_mm"])
    else:
        models = self_calibrate(obs, square, next(iter(size.values())))

        def place(key, X):
            if key not in models:
                return np.full((len(X), 2), np.nan)
            K, dist, r, t = models[key]
            return cv2.projectPoints(X, r, t, K, dist)[0][:, 0]

    with ProcessPoolExecutor() as pool:
        for _ in range(3 if capture.get("cameras") else 1):
            if capture.get("cameras"):
                todo, jobs = [], []
                for v in views:
                    seen = {}
                    for c in cams:
                        if (v, c) in obs:
                            ids, px = obs[v, c]
                            seen[c] = (board_xyz(ids, square), px - smooth_basis(px, size[v, c], order) @ correction[c])
                    if sum(len(X) for X, _ in seen.values()) >= ENOUGH:
                        todo.append(v)
                        jobs.append((rig, seen, capture["cover_mm"], poses.get(v)))
                poses.update(zip(todo, pool.map(_pose, jobs)))
                for v, job in zip(todo, jobs):
                    off = np.concatenate([np.hypot(*(place((v, c), X) - px).T) for c, (X, px) in job[1].items()])
                    if not np.median(off) <= LOST:
                        raise SystemExit(f"{capture['id']}, view {v}: the pose misses its corners by {np.median(off):.1f} px")
            for c in cams:
                keys = [k for k in obs if k[1] == c]
                if not keys:
                    continue
                px = np.concatenate([obs[k][1] for k in keys])
                r = px - np.concatenate([place(k, board_xyz(obs[k][0], square)) for k in keys])
                correction[c] = fit_smooth(px, r, size[keys[0]], order)

    result = {}
    for key, wh in size.items():
        X = board_xyz(grid, square)
        rigid = place(key, X)
        h = 0.05 * square
        step = np.stack([(place(key, X + d) - place(key, X - d)) / 0.1 for d in ([h, 0, 0], [0, h, 0])], 2)
        xy = rigid + smooth_basis(np.nan_to_num(rigid), wh, order) @ correction[key[1]]
        margin = AROUND * np.nan_to_num(np.abs(step).sum((1, 2)))
        keep = np.all((xy > -margin[:, None]) & (xy < np.array(wh) - 1 + margin[:, None]), 1) & np.isfinite(step).all((1, 2))
        result[key] = {"size": wh, "ids": grid[keep], "corner": corner[keep], "xy": xy[keep], "step": step[keep]}
    empty = [k for k, r in result.items() if not r["corner"].any()]
    if empty:
        print(f"{capture['id']}: without a pose or a visible corner, not scored: {empty}", file=sys.stderr)
    return result


def sources(capture: dict, out: Path) -> str:
    """Hash of all that a stored reference was made from: manifest entry, cameras, board picture,
    corners of the localizers (whatever build found them) and the code."""
    entry = {k: v for k, v in capture.items() if k not in ("cell", "poses", "role", "scales")}
    h = hashlib.sha256(json.dumps(entry, sort_keys=True).encode())
    files = [Path(__file__).with_name(f"{n}.py") for n in ("reference", "pattern", "geometry")] + [out / "boards" / f"{capture['id']}.png"]
    for path in files + ([Path(os.path.expandvars(capture["cameras"]))] if capture.get("cameras") else []):
        h.update(path.read_bytes())
    for n in LOCALIZERS:
        raw = (out / "raw" / f"{capture['id']}@1" / f"{n}.json").read_bytes()
        h.update(raw[raw.index(b'"images":') : raw.rindex(b'"key":')])
    return h.hexdigest()


def load(capture: dict, out: Path) -> dict[tuple, dict]:
    path = out / "reference" / f"{capture['id']}.pkl"
    made_from, ref = pickle.loads(path.read_bytes()) if path.exists() else (None, {})
    if made_from != sources(capture, out):
        raise SystemExit(f"{path}: missing or made from other inputs, run `score.py MANIFEST OUT reference {capture['id']}`")
    return ref


def lookup(ids: np.ndarray, wanted: np.ndarray) -> np.ndarray:
    """Index in `ids` of every wanted id, or -1."""
    index = {tuple(i): n for n, i in enumerate(ids)}
    return np.array([index.get(tuple(i), -1) for i in wanted], int)
