"""Module: exact synthetic chessboards, and the colours of the book figures.

``Board.render`` forms an image as a camera does: straight edges, Gaussian lens
blur, exact integration over each pixel. The corner positions are known.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

WORKSPACE = Path(__file__).resolve().parents[1]
BOOK_IMG = WORKSPACE / "book" / "src" / "img"

# Palette: categorical slots, text inks and surface.
BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#d9d8d4"
SURFACE = "#fcfcfb"

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "font.size": 10,
        "axes.titlesize": 11,
    }
)


@dataclass(frozen=True)
class Board:
    """An infinite chessboard: board coordinates ``(u, v)`` (cell units) map
    to detector pixel coordinates by ``p = origin + A @ (u, v)``. Corners sit
    at integer ``(u, v)``. Pixel ``i`` covers ``[i - 0.5, i + 0.5]``, so a
    detector coordinate of ``i`` is that pixel's centre."""

    a: np.ndarray  # 2×2, columns = the two lattice vectors in px
    origin: np.ndarray  # 2, a corner position in px
    dark: float = 40.0
    light: float = 200.0

    def render(self, w: int, h: int, psf: float, rows: int | None = None) -> np.ndarray:
        """The board as a camera forms it: the hard pattern blurred by a
        Gaussian lens PSF of σ ``psf`` px, then integrated over each pixel's
        unit square (the same formation as ``optical_chessboard`` in the
        Rust test fixtures).

        Each pixel is the pattern weighted by the PSF-blurred pixel aperture
        ``h(x)·h(y)``. Across an image row the pattern is piecewise constant,
        so the ``x`` integral is exact (differences of the antiderivative of
        ``h``); down the rows, split at horizontal edges, it uses ``rows``
        midpoint samples per pixel,
        by default ``max(16, ⌈16/σ⌉)``, within 0.02 gray levels of the exact
        value."""
        ap = _Aperture(psf)
        rows = rows or max(16, int(np.ceil(16.0 / psf)))
        inv = np.linalg.inv(self.a)
        ox, oy = self.origin
        # The row integral is continuous in y except across horizontal
        # edges, where the whole row changes sign: split the y range there
        # and place the midpoints within each piece.
        lo, hi = -ap.reach, h - 1 + ap.reach
        cuts = [lo, hi]
        for r in (0, 1):
            if abs(inv[r, 0]) < 1e-12:  # u_r depends on y only
                u0, u1 = inv[r, 1] * (lo - oy), inv[r, 1] * (hi - oy)
                k = np.arange(np.ceil(min(u0, u1)), np.floor(max(u0, u1)) + 1)
                cuts.extend(oy + k / inv[r, 1])
        cuts = np.unique(np.clip(cuts, lo, hi))
        ys, dys = [], []
        for y0, y1 in zip(cuts[:-1], cuts[1:]):
            n = max(1, int(np.ceil((y1 - y0) * rows)))
            dy = (y1 - y0) / n
            ys.append(y0 + (np.arange(n) + 0.5) * dy)
            dys.append(np.full(n, dy))
        ys, dys = np.concatenate(ys), np.concatenate(dys)
        xlo, xhi = -ap.reach, w - 1 + ap.reach
        cols = np.arange(w, dtype=float)
        across = np.empty((len(ys), w))
        for i, y in enumerate(ys):
            # Edge crossings of this row: u_r(x) = inv[r, 0]·(x − ox) + c_r.
            xs = [np.array([xlo, xhi])]
            for r in (0, 1):
                slope, c = inv[r, 0], inv[r, 1] * (y - oy)
                if abs(slope) < 1e-12:
                    continue
                u0, u1 = slope * (xlo - ox) + c, slope * (xhi - ox) + c
                k = np.arange(np.ceil(min(u0, u1)), np.floor(max(u0, u1)) + 1)
                xs.append(ox + (k - c) / slope)
            bp = np.sort(np.concatenate(xs))
            mid = 0.5 * (bp[1:] + bp[:-1]) - ox
            u = inv[0, 0] * mid + inv[0, 1] * (y - oy)
            v = inv[1, 0] * mid + inv[1, 1] * (y - oy)
            light = np.where((np.floor(u) + np.floor(v)) % 2 == 0, 1.0, 0.0)
            cum = ap.cumulative(bp[None, :] - cols[:, None])
            across[i] = (np.diff(cum, axis=1) * light).sum(1)
        down = ap.density(ys[None, :] - np.arange(h, dtype=float)[:, None]) * dys[None, :]
        cover = down @ across
        return self.dark + (self.light - self.dark) * cover

    def corners(self, w: int, h: int, margin: float) -> np.ndarray:
        inv = np.linalg.inv(self.a)
        box = np.array([[0, 0], [w, 0], [0, h], [w, h]], float) - self.origin
        uv = box @ inv.T
        lo, hi = np.floor(uv.min(0)) - 1, np.ceil(uv.max(0)) + 1
        uu, vv = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1))
        pts = np.stack([uu.ravel(), vv.ravel()], 1) @ self.a.T + self.origin
        keep = (
            (pts[:, 0] >= margin)
            & (pts[:, 0] <= w - 1 - margin)
            & (pts[:, 1] >= margin)
            & (pts[:, 1] <= h - 1 - margin)
        )
        return pts[keep]


def lattice(cell: float, axis_angle_deg: float = 90.0, rotation_deg: float = 0.0) -> np.ndarray:
    """Lattice vectors of length ``cell`` px, ``axis_angle_deg`` apart."""
    r = np.deg2rad(rotation_deg)
    t = np.deg2rad(rotation_deg + axis_angle_deg)
    return cell * np.array([[np.cos(r), np.cos(t)], [np.sin(r), np.sin(t)]])


def _erf(x: np.ndarray) -> np.ndarray:
    """Error function, absolute error below 1.5e-7 (Abramowitz & Stegun
    7.1.26)."""
    t = 1.0 / (1.0 + 0.3275911 * np.abs(x))
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    return np.copysign(1.0 - poly * np.exp(-x * x), x)


def _cdf(t: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + _erf(t / np.sqrt(2.0)))


def _pdf(t: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * t * t) / np.sqrt(2.0 * np.pi)


class _Aperture:
    """One axis of a unit pixel aperture blurred by a Gaussian PSF of σ px:
    ``h(t) = Φ((t + ½)/σ) − Φ((t − ½)/σ)``, truncated at ``½ + 5σ``."""

    def __init__(self, sigma: float):
        self.sigma = sigma
        self.reach = 0.5 + 5.0 * sigma

    def density(self, t: np.ndarray) -> np.ndarray:
        s = self.sigma
        return _cdf((t + 0.5) / s) - _cdf((t - 0.5) / s)

    def cumulative(self, t: np.ndarray) -> np.ndarray:
        """``∫ h`` up to ``t``, from ``∫ Φ = τΦ(τ) + φ(τ)``."""
        s = self.sigma

        def psi(u):
            return u * _cdf(u) + _pdf(u)

        return s * (psi((t + 0.5) / s) - psi((t - 0.5) / s))


def quantize(img: np.ndarray, noise: float, rng: np.random.Generator) -> np.ndarray:
    noisy = img + rng.normal(0.0, noise, img.shape) if noise > 0 else img
    return np.clip(np.rint(noisy), 0, 255).astype(np.uint8)


def note(ax, text: str, y: float = 0.03, va: str = "bottom") -> None:
    ax.text(
        0.03,
        y,
        text,
        transform=ax.transAxes,
        fontsize=9,
        color=INK2,
        va=va,
        bbox=dict(facecolor=SURFACE, edgecolor="none", alpha=0.85, pad=2),
    )
