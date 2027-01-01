#!/usr/bin/env python3
"""Render ``book/src/img/refiner_scatter.png`` for Part V of the book.

One synthetic corner under many draws of white noise, localized by the center
of mass of the response and by the saddle-point refiner. The cloud's centre
against the true corner is the bias, its spread the effect of the noise.

Run from the workspace root, with the Python bindings installed in the active
environment (``cd crates/chess-corners-py && maturin develop --release``) plus
``numpy`` and ``matplotlib``::

    python tools/render_refiner_scatter.py

Deterministic: fixed seed.
"""
from __future__ import annotations

import argparse

import numpy as np
from synth_board import AQUA, BLUE, BOOK_IMG, INK, Board, lattice, note, plt, quantize

import chess_corners as cc

TRUTH = np.array([24.30, 23.80])
SQUARE_PX, ROTATION_DEG, LENS_BLUR_PX, NOISE = 8.0, 20.0, 1.5, 2.0
DRAWS = 600
HALF_RANGE_PX = 0.2
UNREFINED = cc.DetectorConfig(threshold=30.0, refiner=None)
LOCALIZERS = [
    ("Center of mass", UNREFINED, AQUA),
    ("SaddlePoint", UNREFINED.with_refiner(cc.SaddlePoint(2)), BLUE),
]


def errors(config: cc.DetectorConfig, images: list[np.ndarray]) -> np.ndarray:
    """Error of the detection nearest the true corner, one row per image."""
    detector = cc.Detector(config.without_orientation())
    found = (detector.detect(image).xy - TRUTH for image in images)
    return np.array([e[np.linalg.norm(e, axis=1).argmin()] for e in found])


def main() -> None:
    argparse.ArgumentParser(description=__doc__.split("\n\n")[0]).parse_args()
    board = Board(lattice(SQUARE_PX, rotation_deg=ROTATION_DEG), TRUTH)
    clean = board.render(48, 48, LENS_BLUR_PX)
    rng = np.random.default_rng(1)
    images = [quantize(clean, NOISE, rng) for _ in range(DRAWS)]

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.9), sharex=True, sharey=True)
    for ax, (name, config, color) in zip(axes, LOCALIZERS):
        e = errors(config, images)
        bias = np.linalg.norm(e.mean(0))
        scatter = np.sqrt(e.var(0, ddof=1).mean())
        print(f"{name}: bias {bias:.3f} px, scatter {scatter:.3f} px per axis")
        ax.scatter(*e.T, s=6, color=color, alpha=0.35, lw=0)
        ax.plot(0, 0, marker="+", color=INK, ms=14, mew=1.8, ls="none", label="true corner")
        ax.plot(*e.mean(0), marker="x", color=INK, ms=8, mew=1.8, ls="none", label="cloud centre")
        ax.set(title=name, xlabel="x error (px)", aspect="equal")
        ax.set(xlim=(-HALF_RANGE_PX, HALF_RANGE_PX), ylim=(HALF_RANGE_PX, -HALF_RANGE_PX))
        note(ax, f"bias {bias:.3f} px\nscatter {scatter:.3f} px per axis", y=0.97, va="top")
    axes[0].set_ylabel("y error (px)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.suptitle(
        f"One corner, {DRAWS} noise draws ({SQUARE_PX:g} px squares rotated {ROTATION_DEG:g}°, "
        f"lens blur σ {LENS_BLUR_PX} px, noise σ {NOISE:g})",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(BOOK_IMG / "refiner_scatter.png", dpi=130)


if __name__ == "__main__":
    main()
