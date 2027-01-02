#!/usr/bin/env python3
"""Render ``book/src/img/{small,mid,large}_chess.png``: the corners that the
default configuration finds in ``testimages/``, with their two axes.

Run from anywhere, with the Python bindings installed::

    python tools/render_book_overlays.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import chess_corners
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

WORKSPACE = Path(__file__).resolve().parents[1]
TESTIMAGES = WORKSPACE / "testimages"
BOOK_IMG = WORKSPACE / "book" / "src" / "img"
AXIS_COLORS = ("#17a2b8", "#ff8c42")  # teal, orange

def arrow_length(xy: np.ndarray) -> float:
    """Just under half the median spacing keeps neighbouring arrows apart."""
    nearest = np.empty(len(xy))
    for i, p in enumerate(xy):
        d = np.hypot(*(xy - p).T)
        d[i] = np.inf
        nearest[i] = d.min()
    return max(6.0, 0.45 * float(np.median(nearest)))


def draw(image: np.ndarray, corners: chess_corners.Detections, out: Path) -> None:
    xy, response = corners.xy, corners.response
    length = arrow_length(xy)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.imshow(image, cmap="gray")
    for k, label in enumerate(("axis 0 (line ∈ [0,π))", "axis 1 (across a dark square)")):
        angle = corners.angles[:, k]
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
        label="corner, color: response",
    )
    ax.set_title(f"Default configuration: {len(xy)} corners with two axes")
    ax.set_axis_off()
    ax.legend(loc="lower right", framealpha=0.8, fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=180, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    detector = chess_corners.Detector()
    for stem in ("small", "mid", "large"):
        image = np.asarray(Image.open(TESTIMAGES / f"{stem}.png").convert("L"))
        corners = detector.detect(image)
        draw(image, corners, BOOK_IMG / f"{stem}_chess.png")
        print(f"{stem}.png: {len(corners.xy)} corners")


if __name__ == "__main__":
    main()
