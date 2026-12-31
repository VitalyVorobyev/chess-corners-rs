"""Values with bootstrap intervals.

The resampling unit is a cluster: one pose of the board, with all its cameras and all repeated runs
of that pose. Corners of one image share their pose, light and focus, and repeated runs share even
the pixels a corner falls on, so neither counts as independent. Differences are paired: both configs
see the same resampled clusters.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SAMPLES = 4000
SEED = 1


@dataclass
class Column:
    """`num / den` summed over clusters; for `rms` the root of it.

    `unit`: `rms` differences are in percent of the baseline; `points`, `count`, `px`, `ms` in the unit itself.
    """

    title: str
    num: np.ndarray
    den: np.ndarray
    unit: str

    def value(self, weights: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            v = weights @ self.num / (weights @ self.den)
        return np.sqrt(v) if self.unit == "rms" else v


@dataclass
class Result:
    value: float
    interval: tuple[float, float]
    diff: float
    diff_interval: tuple[float, float]


def weights(clusters: int) -> np.ndarray:
    """Row 0 is the sample itself, the others are resamples."""
    draws = np.random.default_rng(SEED).multinomial(clusters, np.full(clusters, 1 / clusters), SAMPLES)
    return np.vstack([np.ones(clusters), draws]).astype(float)


def compare(column: Column, base: Column) -> Result:
    w = weights(len(column.num))
    v, b = column.value(w), base.value(w)
    with np.errstate(divide="ignore", invalid="ignore"):
        d = 100 * (v / b - 1) if column.unit == "rms" else v - b
    d = np.where(v == b, 0.0, d)
    ends = lambda x: tuple(np.nanpercentile(x[1:], [2.5, 97.5])) if np.isfinite(x[1:]).any() else (np.nan, np.nan)
    return Result(v[0], ends(v), d[0], ends(d))


def table(measure: dict[str, list[Column]], base: str) -> str:
    """Markdown: per config `value [95% interval]`, and `difference [95% interval]` to `base`."""
    digits = {"points": 2, "count": 2, "rms": 4, "px": 4, "ms": 3}
    titles = [c.title for c in measure[base]]
    lines = ["| config | " + " | ".join(titles) + " |", "|---|" + "---|" * len(titles)]
    for name, columns in measure.items():
        cells = []
        for c, b in zip(columns, measure[base], strict=True):
            r, n = compare(c, b), digits[c.unit]
            text = f"{r.value:.{n}f} [{r.interval[0]:.{n}f}, {r.interval[1]:.{n}f}]"
            if name != base:
                m, unit = (1, "%") if c.unit == "rms" else (n, "")
                text += f"; {r.diff:+.{m}f}{unit} [{r.diff_interval[0]:+.{m}f}, {r.diff_interval[1]:+.{m}f}]"
            cells.append(text)
        lines.append(f"| {name}{' (base)' if name == base else ''} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
