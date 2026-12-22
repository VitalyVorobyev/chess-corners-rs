#!/usr/bin/env python3
"""Run the chess_corners detector with a complete canonical JSON config."""

from __future__ import annotations

import argparse
from pathlib import Path

import chess_corners
import numpy as np


class ConfigError(ValueError):
    """Raised when the example JSON configuration is invalid."""


def load_grayscale_image(path: Path) -> np.ndarray:
    from PIL import Image

    try:
        with Image.open(path) as image:
            gray = image.convert("L")
            array = np.asarray(gray, dtype=np.uint8)
    except OSError as exc:
        raise ConfigError(f"failed to read image {path}: {exc}") from exc

    return np.ascontiguousarray(array)


def build_chess_config(data: object) -> chess_corners.DetectorConfig:
    try:
        return chess_corners.DetectorConfig.from_dict(data)
    except chess_corners.ConfigError as exc:
        raise ConfigError(str(exc)) from exc


def load_chess_config(path: Path) -> chess_corners.DetectorConfig:
    try:
        return chess_corners.DetectorConfig.from_json_file(path)
    except chess_corners.ConfigError as exc:
        raise ConfigError(str(exc)) from exc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run chess_corners on a user-provided image using a complete canonical "
            "JSON detector configuration."
        )
    )
    parser.add_argument("image", type=Path, help="Input image path.")
    parser.add_argument("config", type=Path, help="Path to detector config JSON.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_chess_config(args.config)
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
