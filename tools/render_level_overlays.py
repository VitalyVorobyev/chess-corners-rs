#!/usr/bin/env python3
"""Render ``book/src/img/levels_square_size.png`` for Part II of the book.

The same synthetic chessboard at three square sizes (columns), detected by the
three speed/accuracy levels (rows). Each panel shows the same number of
squares, so smaller squares appear with coarser pixels. Corners are known
exactly; a corner is found when a detection lies within 1 px of it.

Run from the workspace root, with the Python bindings installed in the active
environment (``cd crates/chess-corners-py && maturin develop --release``) plus
``numpy``, ``matplotlib``, ``scipy`` and ``opencv-python``::

    python tools/render_level_overlays.py

Deterministic: fixed seed.
"""
from __future__ import annotations

import argparse

import numpy as np
from render_uncertainty_overlays import AQUA, BOOK_IMG, INK2, ORANGE, Board, lattice, plt, quantize

import chess_corners as cc

LEVELS = [
    ("fast()", cc.DetectorConfig.fast),
    ("balanced()", cc.DetectorConfig.balanced),
    ("thorough()", cc.DetectorConfig.thorough),
]
SQUARES_PX = [20, 10, 5]
IMAGE_PX = 320  # `fast` needs 256 px for its half-resolution level
VISIBLE_SQUARES = 8
ROTATION_DEG = 12.0
LENS_BLUR_PX = 0.7
NOISE = 2.0
MATCH_PX = 1.0


def scene(square: int) -> tuple[np.ndarray, np.ndarray, float, float]:
    """The image, the visible corners, and the visible range ``lo..hi`` of
    both image axes, in pixel-edge coordinates."""
    board = Board(
        lattice(square, rotation_deg=ROTATION_DEG),
        np.array([IMAGE_PX / 2 + 0.3, IMAGE_PX / 2 - 0.2]),
    )
    image = quantize(
        board.render(IMAGE_PX, IMAGE_PX, LENS_BLUR_PX), NOISE, np.random.default_rng(square)
    )
    half = VISIBLE_SQUARES * square // 2
    lo, hi = IMAGE_PX // 2 - half, IMAGE_PX // 2 + half
    # Keep the markers clear of the panel border.
    corners = board.corners(IMAGE_PX, IMAGE_PX, margin=lo + 0.3 * square)
    return image, corners, lo, hi


def is_found(corners: np.ndarray, detections: np.ndarray) -> np.ndarray:
    if len(detections) == 0:
        return np.zeros(len(corners), dtype=bool)
    distance = np.linalg.norm(corners[:, None] - detections[None], axis=2)
    return distance.min(axis=1) <= MATCH_PX


def main() -> None:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    scenes = [scene(square) for square in SQUARES_PX]
    fig, axes = plt.subplots(3, 3, figsize=(7.6, 8.3), layout="constrained")
    for row, (name, preset) in zip(axes, LEVELS):
        detector = cc.Detector(preset().without_orientation())
        row[0].set_ylabel(name, fontsize=13, family="monospace")
        for ax, (image, corners, lo, hi) in zip(row, scenes):
            found = is_found(corners, detector.detect(image).xy)
            ax.imshow(
                image,
                cmap="gray",
                vmin=0,
                vmax=255,
                interpolation="nearest",
                extent=(0, IMAGE_PX, IMAGE_PX, 0),
            )
            # Detector coordinates are pixel centres; the axes count pixel edges.
            shown = corners + 0.5
            ax.scatter(*shown[found].T, s=42, c=AQUA, edgecolors="white", linewidths=1.2)
            ax.scatter(*shown[~found].T, s=42, c=ORANGE, marker="X", edgecolors="white", linewidths=0.8)
            ax.set(xlim=(lo, hi), ylim=(hi, lo), xticks=[], yticks=[])
            ax.grid(False)
            ax.set_xlabel(f"{found.sum()} of {len(corners)} found", color=INK2)
            print(f"{name}: {(hi - lo) // VISIBLE_SQUARES} px squares, {found.sum()}/{len(corners)}")
    for ax, square in zip(axes[0], SQUARES_PX):
        ax.set_title(f"{square} px squares", fontsize=12)
    handles = [
        plt.Line2D([], [], marker="o", ls="", ms=7, color=AQUA, label="corner found"),
        plt.Line2D([], [], marker="X", ls="", ms=7, color=ORANGE, label="corner missed"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=2, frameon=False)
    fig.savefig(BOOK_IMG / "levels_square_size.png", dpi=130)


if __name__ == "__main__":
    main()
