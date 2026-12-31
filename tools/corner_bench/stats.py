"""Values with bootstrap intervals.

The resampling unit is a cluster: one pose of the board, with all its cameras and all repeated runs
of that pose. Corners of one image share their pose, light and focus, and repeated runs share even
the pixels a corner falls on, so neither counts as independent. Differences are paired: both configs
see the same resampled clusters.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import t as student

SAMPLES = 4000
SEED = 1
HINT = 0.35, 5  # a result is a hint if one pose holds this share of the variance, or if fewer poses differ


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

    def influence(self) -> np.ndarray:
        """First-order part of every cluster in the value; for `rms` relative to it."""
        n, d = self.num.sum(), self.den.sum()
        with np.errstate(divide="ignore", invalid="ignore"):
            return (self.num / n - self.den / d) / 2 if self.unit == "rms" else (self.num - n / d * self.den) / d


@dataclass
class Result:
    value: float
    interval: tuple[float, float]
    diff: float
    diff_interval: tuple[float, float]
    share: float  # of the variance of the difference in its most influential cluster
    differ: int  # clusters in which the two configs differ

    @property
    def hint(self) -> bool:
        return self.differ > 0 and not (self.share < HINT[0] and self.differ >= HINT[1])


def weights(clusters: int) -> np.ndarray:
    """Row 0 is the sample itself, the others are resamples."""
    draws = np.random.default_rng(SEED).multinomial(clusters, np.full(clusters, 1 / clusters), SAMPLES)
    return np.vstack([np.ones(clusters), draws]).astype(float)


def compare(column: Column, base: Column) -> Result:
    """Percentile intervals, stretched about the estimate: resampling n clusters underestimates the
    variance by (n-1)/n, and the variance itself is only known to n-1 degrees of freedom."""
    w = weights(len(column.num))
    v, b = column.value(w), base.value(w)
    with np.errstate(divide="ignore", invalid="ignore"):
        d = 100 * (v / b - 1) if column.unit == "rms" else v - b
    d = np.where(v == b, 0.0, d)
    n = np.sum((column.den > 0) | (base.den > 0))
    stretch = student.ppf(0.975, n - 1) / 1.96 * np.sqrt(n / (n - 1)) if n > 1 else np.nan

    def ends(x):
        return tuple(x[0] + stretch * (np.nanpercentile(x[1:], [2.5, 97.5]) - x[0])) if np.isfinite(x[1:]).any() else (np.nan, np.nan)

    z = (column.influence() - base.influence()) ** 2
    differ = int(np.sum(~np.isclose(column.num * base.den, base.num * column.den, rtol=1e-9, atol=0)))
    return Result(v[0], ends(v), d[0], ends(d), z.max() / z.sum() if z.any() else 0.0, differ)


def table(measure: dict[str, list[Column]], base: str) -> str:
    """Markdown: per config `value [95% interval]`, and `difference [95% interval]` to `base` with the
    largest share of one pose in its variance and the number of poses that differ."""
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
                text += f" ({r.share:.0%} in one of {r.differ}){' hint' if r.hint else ''}" if r.differ else ""
            cells.append(text)
        lines.append(f"| {name}{' (base)' if name == base else ''} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
