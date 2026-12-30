#!/usr/bin/env python3
"""Regenerate the ``book/src/img/{small,mid,large}_chess.png`` overlays
from ``testimages/{small,mid,large}.png`` with a user-selected absolute
ChESS threshold.

Run from the workspace root:

    python tools/render_book_overlays.py --threshold 5.0

The script:

1. Builds the ``chess-corners`` CLI in release mode if it is missing.
2. For each of the three test images, writes a temporary CLI config JSON
   that sets ``threshold = absolute`` with the chosen threshold value and
   invokes the CLI's ``run`` subcommand.
3. Draws each corner with its two axes over the image and saves the
   overlay under ``book/src/img/``.

Single-scale only (``multiscale = single_scale``) — matches the paper's
contract and avoids the coarse-to-fine seed loss observed on low-
contrast scenes.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

WORKSPACE = Path(__file__).resolve().parents[1]
TESTIMAGES = WORKSPACE / "testimages"
BOOK_IMG = WORKSPACE / "book" / "src" / "img"
CLI = WORKSPACE / "target" / "release" / "chess-corners"
AXIS_COLORS = ("#17a2b8", "#ff8c42")  # teal, orange

IMAGES = [
    ("small", "small_chess.png"),
    ("mid", "mid_chess.png"),
    ("large", "large_chess.png"),
]


def build_cli() -> None:
    if CLI.exists():
        return
    print("[build] chess-corners CLI not found; building release binary...")
    subprocess.run(
        [
            "cargo",
            "build",
            "--release",
            "-p",
            "chess-corners",
            "--features",
            "image cli",
        ],
        cwd=WORKSPACE,
        check=True,
    )


def detection_config(image_path: Path, threshold: float, output_json: Path) -> dict:
    return {
        "image": str(image_path),
        "output_json": str(output_json),
        "output_png": None,
        "log_level": "warn",
        "detector": {
            "strategy": {
                "chess": {
                    "ring": "canonical",
                    "center_of_mass": {},
                }
            },
            "refiner": None,
            "threshold": float(threshold),
            "detection": {"nms_radius": 2, "min_cluster_size": 2},
            "multiscale": "single_scale",
            "upscale": "disabled",
            "orientation_method": "ring_fit",
            "merge_radius": 3.0,
        },
    }


def arrow_length(xy: np.ndarray) -> float:
    """Just under half the median spacing keeps neighbouring arrows apart."""
    nearest = np.empty(len(xy))
    for i, p in enumerate(xy):
        d = np.hypot(*(xy - p).T)
        d[i] = np.inf
        nearest[i] = d.min()
    return max(6.0, 0.45 * float(np.median(nearest)))


def draw(image_path: Path, corners: list[dict], out: Path) -> None:
    xy = np.array([(c["x"], c["y"]) for c in corners])
    response = np.array([c["response"] for c in corners])
    length = arrow_length(xy)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.imshow(cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE), cmap="gray")
    for k, label in enumerate(("axis 0 (line ∈ [0,π))", "axis 1 (dark-CCW)")):
        angle = np.array([c["axes"][k]["angle"] for c in corners])
        ax.quiver(
            *xy.T,
            np.cos(angle) * length,
            np.sin(angle) * length,
            angles="xy",
            scale_units="xy",
            scale=1,
            color=AXIS_COLORS[k],
            width=0.002,
            label=label,
        )
    ax.scatter(
        *xy.T,
        s=18,
        facecolors="none",
        edgecolors=plt.get_cmap("viridis")(
            (response - response.min()) / np.ptp(response)
        ),
        linewidths=0.7,
        label="chess-corners",
    )
    ax.set_title(f"ChESS corners: {len(corners)} detected (two-axis)")
    ax.set_axis_off()
    ax.legend(loc="lower right", framealpha=0.8, fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=180, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def run_one(stem: str, overlay_name: str, threshold: float, tmp_dir: Path) -> int:
    image_path = TESTIMAGES / f"{stem}.png"
    if not image_path.exists():
        raise SystemExit(f"missing test image: {image_path}")

    cfg_path = tmp_dir / f"{stem}.json"
    det_path = tmp_dir / f"{stem}.corners.json"
    overlay_path = BOOK_IMG / overlay_name

    cfg_path.write_text(
        json.dumps(detection_config(image_path, threshold, det_path), indent=2)
    )

    subprocess.run([str(CLI), "run", str(cfg_path)], cwd=WORKSPACE, check=True)

    corners = json.loads(det_path.read_text())["corners"]
    draw(image_path, corners, overlay_path)
    return len(corners)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.0,
        help="Absolute ChESS threshold. 0.0 = paper's contract (any R > 0). "
        "Larger values suppress sensor-noise detections in flat regions.",
    )
    parser.add_argument(
        "--tmp",
        type=Path,
        default=Path("/tmp/chess-corners-overlays"),
        help="Scratch directory for CLI configs + detection JSONs.",
    )
    args = parser.parse_args()

    args.tmp.mkdir(parents=True, exist_ok=True)
    BOOK_IMG.mkdir(parents=True, exist_ok=True)
    build_cli()

    print(f"[render] absolute threshold = {args.threshold}")
    for stem, overlay_name in IMAGES:
        count = run_one(stem, overlay_name, args.threshold, args.tmp)
        print(f"  {stem}.png -> {count} corners -> {BOOK_IMG / overlay_name}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
