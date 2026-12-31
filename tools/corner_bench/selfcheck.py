"""Does the benchmark measure what it says? Exits with 1 if a check fails.

    python selfcheck.py MANIFEST OUT --repeat CELL --hires CELL [--config balanced]

`--repeat` names a cell with at least two captures of the same poses and a rig file, `--hires` a
ChArUco cell with the scale 4. The configs `balanced` and `radon` of the runner's presets must be
stored for both. Overlays for the eye go to OUT/overlays.
"""
from __future__ import annotations

import argparse
import copy
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

import cell as C
import measures as M
import reference as R
from stats import compare

HERE = Path(__file__).resolve().parent
RUNNER = HERE / "runner/target/release/corner-bench-runner"
MID = HERE.parents[1] / "testimages/mid.png"
failed = []


def check(what: str, value: float, low: float, high: float) -> None:
    ok = low <= value <= high
    if not ok:
        failed.append(what)
    print(f"{'ok  ' if ok else 'FAIL'} {what}: {value:.4g} (expected {low:.4g} to {high:.4g})")


def inject(raws: dict, fault) -> dict:
    """The stored detections of every capture after `fault(rng, record)` changed them."""
    raws = copy.deepcopy(raws)
    rng = np.random.default_rng(7)
    for images in raws.values():
        for key in sorted(images):
            fault(rng, images[key])
    return raws


def pull(rng, r):
    xy = r["corners"][:, :2]
    xy -= 0.05 * np.sin(2 * np.pi * xy)


def drop(rng, r):
    r["corners"] = r["corners"][rng.random(len(r["corners"])) >= 0.02]


def add(rng, r):
    new = np.full((10, r["corners"].shape[1]), np.nan)
    new[:, :2] = rng.random((10, 2)) * (np.array(r["size"]) - 1)
    r["corners"] = np.vstack([r["corners"], new])


def noise(rng, r):
    r["corners"][:, :2] += rng.normal(0, 0.1, (len(r["corners"]), 2))


def turn(rng, r):
    r["corners"][:, [3, 5]] += np.radians(3) * rng.choice([-1, 1], (len(r["corners"]), 2))


def mislabel(rng, r):
    if len(r["labels"]):
        r["labels"][0, :2] = r["labels"][-1, :2]


def truth_shift(cell: C.Cell) -> float:
    """Mean offset of the localizer that is closest to the truth, px: the larger one of two frames."""
    use = M.common(cell, "exact")
    step, square = cell.ref["step"][use], np.median(cell.ref["square"][use])
    e = [(cell.found[n] - cell.ref["xy"])[use] for n in R.LOCALIZERS]
    return min(max(np.hypot(*d.mean(0)), square * np.hypot(*np.linalg.solve(step, d[:, :, None])[:, :, 0].mean(0))) for d in e)


def detect_presets(captures: list[dict], out: Path) -> Path:
    """Run the presets over `captures` in a folder of their own."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps({"captures": captures}))
    (out / "presets.json").write_bytes(subprocess.run([RUNNER, "presets"], check=True, capture_output=True).stdout)
    subprocess.run([RUNNER, "detect", out / "manifest.json", out / "presets.json", out], check=True, capture_output=True)
    return out


def overlay(captures: list[dict], scale: int, name: str, out: Path) -> None:
    """Three images of a cell: corners of the reference (green found, yellow missed, blue unreadable)
    and the detections that match none of them (red)."""
    for capture in captures[:1]:
        images = capture["images"]
        raw = R.load_raw(out, capture, scale, name)
        for i in (images[0], images[len(images) // 2], images[-1]):
            image = cv2.imread(str(R.folder(capture) / i["path"]), cv2.IMREAD_GRAYSCALE)
            h, w = (d // scale for d in image.shape)
            if scale > 1:
                image = cv2.resize(image[: h * scale, : w * scale], (w, h), interpolation=cv2.INTER_AREA)
            zoom = max(1, round(1600 / w))
            image = cv2.cvtColor(cv2.resize(image, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)

            def draw(xy, colour, size):
                for p in np.rint((xy + 0.5) * zoom * 8).astype(int):  # pixel centres lie at +0.5
                    cv2.circle(image, tuple(map(int, p)), size * 8, colour, 1, cv2.LINE_AA, 3)

            det = raw[i["view"], i["cam"]]["corners"][:, :2]
            m = np.full(0, -1)
            if capture["target"]["kind"] != "none":
                ref = C.at_scale(R.load(capture, out)[i["view"], i["cam"]], scale, True)
                m = C.match(ref["xy"], det, np.minimum(C.RADIUS, C.RADIUS_REL * ref["square"]))
                draw(ref["xy"][ref["readable"] & (m >= 0)], (0, 220, 0), 5)
                draw(ref["xy"][ref["readable"] & (m < 0)], (0, 220, 255), 5)
                draw(ref["xy"][~ref["readable"]], (255, 120, 0), 5)
                draw(det[m[m >= 0]], (0, 220, 0), 1)
            draw(det[np.setdiff1d(np.arange(len(det)), m)], (0, 0, 255), 4)
            path = out / "overlays" / f"{capture['id']}@{scale}-{name}-{i['view']}-{i['cam']}.png"
            path.parent.mkdir(exist_ok=True)
            cv2.imwrite(str(path), image)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("manifest", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--repeat", required=True)
    p.add_argument("--hires", required=True)
    p.add_argument("--config", default="balanced", help="config that gets the injected faults")
    a = p.parse_args()
    manifest = R.load_manifest(a.manifest)

    print("known results")
    mid = {"id": "mid", "root": str(MID.parent), "target": {"kind": "none"}, "images": [{"view": "0", "cam": 0, "path": MID.name}]}
    out = detect_presets([mid], a.out / "selfcheck")
    check("corners of balanced() on mid.png", len(R.load_raw(out, mid, 1, "balanced")["0", 0]["corners"]), 77, 77)
    captures, _ = C.select(manifest, a.hires)
    # The published value: 1 px radius, 40 px margin, every projected corner, no pattern fit.
    cell = C.load_cell(captures, 4, ["radon"], a.out, use_pattern=False, radius=(1.0, np.inf))
    use = cell.ref["border"] >= 40
    check("recall of radon() at 1/4 scale as published, %", 100 * np.isfinite(cell.found["radon"][use, 0]).mean(), 97.5, 98.5)
    cell = C.load_cell(captures, 4, ["radon"], a.out)
    print(f"     the same as scored here, %: {100 * np.isfinite(cell.found['radon'][cell.scored(), 0]).mean():.2f}")

    print("\ntruth against the localizers: a shift that all of them share is an error of the truth.")
    print("Fixed to the board or to the image, it would cancel in the other frame.")
    for c in manifest.values():
        if c["target"]["kind"] != "none":
            cell = C.load_cell([c], 1, R.LOCALIZERS, a.out)
            check(f"{c['id']}, {M.common(cell, 'exact').sum()} corners: least mean shift, px", truth_shift(cell), 0, 0.02)
    cell.ref["xy"] = cell.ref["xy"] + cell.ref["step"] @ [0.006, 0]
    want = 0.006 * np.median(cell.ref["square"])
    check("the last one with a truth moved by 0.006 squares on the board: shift, px", truth_shift(cell), want - 0.02, want + 0.02)

    print("\na config against itself")
    captures, scale = C.select(manifest, a.repeat)
    raws = {c["id"]: R.load_raw(a.out, c, scale, a.config) for c in captures}

    def cell_with(fault=None):
        other = copy.deepcopy(raws) if fault is None else inject(raws, fault)
        return C.load_cell(captures, scale, ["base", "other"], a.out, raws={"base": raws, "other": other})

    def differences(measure):
        return [compare(o, b) for o, b in zip(measure["other"], measure["base"], strict=True)]

    same = cell_with()
    measures = [M.recall(same), M.recall(same, "blur"), M.false_corners(same), M.labels(same), M.error(same), M.axis_angles(same), M.locking(same),
                M.repeat_scatter(same), M.held_out(same, manifest, "pose"), M.held_out(same, manifest, "smooth")]
    parts = [d for m in measures for r in differences(m) for d in (r.diff, *r.diff_interval)]
    check(f"largest of {len(parts)} differences", np.nanmax(np.abs(parts)), 0, 0)

    print("\ninjected faults")
    cell = cell_with(drop)
    d = differences(M.recall(cell))[0]
    base = compare(M.recall(cell)["base"][0], M.recall(cell)["base"][0]).value
    check("2% of the corners dropped: recall, points", d.diff, -0.02 * base - 0.3, -0.02 * base + 0.3)
    cell = cell_with(add)
    m = M.false_corners(cell)
    d = differences(m)
    check("10 random points per image: false and unreadable ones per image", d[0].diff + d[5].diff, 9.5, 10)

    cell = cell_with(pull)
    d = differences(M.locking(cell))
    check("0.05 px toward pixel centres: pull, px", d[0].diff, 0.045, 0.055)
    check("0.05 px toward pixel centres: phase alone, px", d[1].diff, 0.04, 0.06)
    check("0.05 px toward pixel centres: sine component, px", d[2].diff, -0.005, 0.005)

    cell = cell_with(noise)

    def added(measure):  # what has to be added in quadrature to the baseline
        o, b = (c[0].value(np.ones((1, len(cell.clusters))))[0] for c in (measure["other"], measure["base"]))
        return np.sqrt(max(o**2 - b**2, 0))

    for order in (1, 2, 3):
        check(f"0.1 px noise: added scatter, degree {order}, px", added(M.repeat_scatter(cell, order)), 0.09, 0.11)
    check("0.1 px noise: added error, px", added(M.error(cell)), 0.09, 0.11)
    for model in ("pose", "smooth"):
        check(f"0.1 px noise: added held-out residual, {model}, px", added(M.held_out(cell, manifest, model)), 0.09, 0.115)
    check("axes turned by 3 degrees: added error, degrees", added(M.axis_angles(cell := cell_with(turn))), 2.5, 3.5)
    d = differences(M.labels(cell_with(mislabel)))
    n = np.mean([len(r["labels"]) > 0 for c in raws.values() for r in c.values()])
    check("one wrong label per labelled image: wrong per image", d[1].diff, n - 0.1, n)

    for c in {c["cell"]: c for c in manifest.values() if "cell" in c}.values():
        for s in c["scales"]:
            overlay([c], s, a.config, a.out)
    print(f"\noverlays: {a.out / 'overlays'}")
    print(f"\n{len(failed)} checks failed" if failed else "\nall checks passed")
    return bool(failed)


if __name__ == "__main__":
    raise SystemExit(main())
