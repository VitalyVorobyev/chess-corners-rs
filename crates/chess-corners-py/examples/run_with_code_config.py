#!/usr/bin/env python3
"""Run the chess_corners detector with a config defined in code."""

from __future__ import annotations

import argparse
from pathlib import Path

import chess_corners
import numpy as np


class ConfigError(ValueError):
    """Raised when the example image cannot be loaded."""


def load_grayscale_image(path: Path) -> np.ndarray:
    from PIL import Image

    try:
        with Image.open(path) as image:
            gray = image.convert("L")
            array = np.asarray(gray, dtype=np.uint8)
    except OSError as exc:
        raise ConfigError(f"failed to read image {path}: {exc}") from exc

    return np.ascontiguousarray(array)


def build_chess_config() -> chess_corners.DetectorConfig:
    # Start from a preset and change only what your images need. A higher
    # threshold reports fewer corners on a cluttered background.
    cfg = chess_corners.DetectorConfig.balanced()
    cfg.threshold = 100.0
    return cfg


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run chess_corners on a user-provided image using a detector "
            "configuration defined in Python code."
        )
    )
    parser.add_argument("image", type=Path, help="Input image path.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = build_chess_config()
    image = load_grayscale_image(args.image)
    corners = chess_corners.Detector(cfg).detect(image)

    print(f"image: {args.image}")
    print(f"image shape: height={image.shape[0]}, width={image.shape[1]}")
    print("effective config:")
    print(cfg.pretty())
    print(f"detected corners: {len(corners)}")

    if len(corners) > 0:
        i = int(np.argmax(corners.response))
        x, y = corners.xy[i]
        print(f"strongest corner: x={x:.3f}, y={y:.3f}, response={corners.response[i]:.3f}")
        # Both are None when the config skips the orientation fit.
        if corners.angles is not None and corners.fit_std_errors is not None:
            for axis, (angle, error) in enumerate(
                zip(corners.angles[i], corners.fit_std_errors[i])
            ):
                print(f"  axis{axis}: {angle:.4f} rad (fit standard error {error:.4f})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
