#!/usr/bin/env python3
"""Render synthetic-patch overlays for the orientation methods chapter.

Outputs three PNGs to ``book/src/img/`` showing how `RingFit` and
`DiskFit` behave on three illustrative cases:

- ``orientation_overexposed.png`` — bright squares clipped at 255; the
  visible edges lie inside the dark squares and turn the ring fit.
- ``orientation_skew.png`` — axes 30° apart; most ring samples miss the
  narrow sectors.
- ``orientation_sharp.png`` — an edge between two ring samples is hidden
  from the ring fit; the disk has pixels on every part of it.

Run from the workspace root after building the wheel into a venv::

    uv venv .venv-overlay
    source .venv-overlay/bin/activate
    uv pip install maturin numpy scipy matplotlib pillow
    (cd crates/chess-corners-py && maturin develop --release)
    python tools/render_orientation_overlays.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter

import chess_corners as cc

WORKSPACE = Path(__file__).resolve().parents[1]
BOOK_IMG = WORKSPACE / "book" / "src" / "img"

PATCH_SIZE = 41
PATCH_CENTER = PATCH_SIZE / 2
SUPERSAMPLING = 8

GT_COLOR = "#3aa0ff"
RING_COLOR = "#ff5a5a"
DISK_COLOR = "#37c46a"


def synthetic_corner(
    theta0: float, theta1: float, blur: float, exposure: float = 1.0
) -> np.ndarray:
    """Two crossing edges seen through a Gaussian lens blur (px), averaged
    over each pixel. ``exposure`` scales the light; 8-bit values clip."""
    s = SUPERSAMPLING
    t = (np.arange(PATCH_SIZE * s) + 0.5) / s - 0.5 - PATCH_CENTER
    dx, dy = np.meshgrid(t, t)
    d0 = -np.sin(theta0) * dx + np.cos(theta0) * dy
    d1 = -np.sin(theta1) * dx + np.cos(theta1) * dy
    scene = np.where(d0 * d1 > 0, 208.0, 48.0)
    image = gaussian_filter(scene, blur * s).reshape(PATCH_SIZE, s, PATCH_SIZE, s).mean((1, 3))
    return np.clip(np.rint(image * exposure), 0, 255).astype(np.uint8)


def detect(patch: np.ndarray, method) -> np.ndarray | None:
    """Return ``[x, y, axis0, axis1]`` of the corner closest to the patch
    center (axes in radians), or None."""
    detector = cc.Detector(cc.DetectorConfig.balanced().with_orientation_method(method))
    corners = detector.detect(np.ascontiguousarray(patch))
    if len(corners) == 0:
        return None
    cx0, cy0 = PATCH_CENTER, PATCH_CENTER
    xy = corners.xy
    dists = (xy[:, 0] - cx0) ** 2 + (xy[:, 1] - cy0) ** 2
    i = int(np.argmin(dists))
    return np.array([xy[i, 0], xy[i, 1], *corners.angles[i]], dtype=np.float64)


def err_deg(theta_fit: float, theta_gt: float) -> float:
    """Undirected angular error in degrees (lines are mod π)."""
    delta = (theta_fit - theta_gt + np.pi / 2) % np.pi - np.pi / 2
    return float(np.abs(np.degrees(delta)))


def best_pair_err(fit: np.ndarray, gt0: float, gt1: float) -> float:
    a0, a1 = float(fit[2]), float(fit[3])
    direct = max(err_deg(a0, gt0), err_deg(a1, gt1))
    swapped = max(err_deg(a0, gt1), err_deg(a1, gt0))
    return min(direct, swapped)


def draw_line(ax, cx: float, cy: float, theta: float, length: float, **kwargs):
    c, s = float(np.cos(theta)), float(np.sin(theta))
    ax.plot(
        [cx - length * c, cx + length * c],
        [cy - length * s, cy + length * s],
        **kwargs,
    )


def render_case(
    name: str,
    theta0_deg: float,
    theta1_deg: float,
    blur: float,
    title: str,
    exposure: float = 1.0,
) -> None:
    theta0, theta1 = np.deg2rad(theta0_deg), np.deg2rad(theta1_deg)
    patch = synthetic_corner(theta0, theta1, blur, exposure)

    ring = detect(patch, cc.OrientationMethod.RING_FIT)
    disk = detect(patch, cc.OrientationMethod.DISK_FIT)

    fig, ax = plt.subplots(figsize=(4.0, 4.4))
    ax.imshow(patch, cmap="gray", interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])

    line_len = PATCH_SIZE * 0.46

    # Ground truth (dashed blue)
    draw_line(ax, PATCH_CENTER, PATCH_CENTER, theta0, line_len,
              color=GT_COLOR, linestyle="--", linewidth=1.3, zorder=5, label="ground truth")
    draw_line(ax, PATCH_CENTER, PATCH_CENTER, theta1, line_len,
              color=GT_COLOR, linestyle="--", linewidth=1.3, zorder=5)

    # RingFit (red)
    if ring is not None:
        rx, ry = float(ring[0]), float(ring[1])
        draw_line(ax, rx, ry, float(ring[2]), line_len,
                  color=RING_COLOR, linewidth=1.6, label="RingFit")
        draw_line(ax, rx, ry, float(ring[3]), line_len,
                  color=RING_COLOR, linewidth=1.6)

    # DiskFit (green)
    if disk is not None:
        dx_, dy_ = float(disk[0]), float(disk[1])
        draw_line(ax, dx_, dy_, float(disk[2]), line_len,
                  color=DISK_COLOR, linewidth=1.6, label="DiskFit")
        draw_line(ax, dx_, dy_, float(disk[3]), line_len,
                  color=DISK_COLOR, linewidth=1.6)

    # Per-method axis-pair error
    parts = [title]
    if ring is not None:
        parts.append(f"RingFit error: {best_pair_err(ring, theta0, theta1):.1f}°")
    if disk is not None:
        parts.append(f"DiskFit error: {best_pair_err(disk, theta0, theta1):.1f}°")
    ax.set_title("\n".join(parts), fontsize=9)

    ax.legend(loc="upper right", fontsize=7, framealpha=0.85)
    ax.set_xlim(-0.5, PATCH_SIZE - 0.5)
    ax.set_ylim(PATCH_SIZE - 0.5, -0.5)

    out = BOOK_IMG / f"orientation_{name}.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


def main() -> None:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    BOOK_IMG.mkdir(parents=True, exist_ok=True)

    render_case(
        "overexposed",
        theta0_deg=10.0, theta1_deg=100.0, blur=1.0, exposure=1.8,
        title="Overexposed corner (bright squares clip at 255)",
    )
    render_case(
        "skew",
        theta0_deg=20.0, theta1_deg=50.0, blur=0.7,
        title="Narrow projective skew (axes 30° apart)",
    )
    render_case(
        "sharp",
        theta0_deg=30.0, theta1_deg=120.0, blur=0.4,
        title="Sharp orthogonal corner (low blur)",
    )


if __name__ == "__main__":
    main()
