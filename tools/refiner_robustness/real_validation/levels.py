"""Recall and run time of the speed/accuracy levels on real images.

Usage: python levels.py <dataset_root> [--tolerance PX]

Truth: each camera is calibrated once from OpenCV's ChArUco detections at full
resolution (free pose per view), and every inner corner of the board is
projected into every view, including the ones OpenCV did not find. The images
are then box-downsampled by 1, 2, 4 and 8, which shrinks the board's squares
while keeping real optics and noise, and every configuration runs on every
image.

Prints markdown tables: recall (projected corners with a detection within
``--tolerance`` px, one-to-one, in the downsampled image) and the median time
per image. Corners within ``MARGIN`` px of the border are not scored. There is
no false-corner column: the marker bits are real corners. Aggregates only;
nothing is written.

The target is a ChArUco board: the marker border sits 1/8 square from each
corner, inside the ChESS ring (5 px radius) for squares under 40 px, so ChESS
needs larger squares here than on a plain chessboard.

The levels mirror ``crates/chess-corners/tests/common/levels.rs``; synthetic
counterpart: ``crates/chess-corners/examples/levels_report.rs``. A pyramid level
is never smaller than 128 px, so at 1/8 (256 x 192) the ChESS and Radon
pyramids run single-scale.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

import calibrate as K
import common as C

SCALES = (1, 2, 4, 8)
MARGIN = 40.0  # px in the downsampled image, as in the synthetic report


def configs() -> dict:
    import chess_corners as cc

    def saddle(cfg, radius: int):
        sp = cc.SaddlePointConfig()
        sp.radius = radius
        cfg.refiner = cc.ImageRefiner.saddle_point(sp)
        return cfg

    fast = saddle(cc.DetectorConfig.chess(), 3)
    fast.multiscale = cc.MultiscaleConfig.pyramid(levels=2, min_size=128, refinement_radius=3)
    thorough = saddle(cc.DetectorConfig.chess(), 2)
    thorough.upscale = cc.UpscaleConfig.fixed(2)
    thorough = thorough.with_chess(on_refiner_reject=cc.OnRefinerReject.KEEP_CENTER_OF_MASS)
    named = {
        "fast": fast,
        "balanced": saddle(cc.DetectorConfig.chess(), 3),
        "thorough": thorough,
        "chess": cc.DetectorConfig.chess(),
        "chess_multiscale": cc.DetectorConfig.chess_multiscale(),
        "radon": cc.DetectorConfig.radon(),
        "radon_multiscale": cc.DetectorConfig.radon_multiscale(),
        "radon+saddle_point": saddle(cc.DetectorConfig.radon(), 2),
        "radon_multiscale+saddle_point": saddle(cc.DetectorConfig.radon_multiscale(), 2),
    }
    return {name: cc.Detector(cfg.without_orientation()) for name, cfg in named.items()}


def load(root: Path, cam: str) -> list[np.ndarray]:
    files = [f for f in sorted((root / cam).glob("*.png")) if C.parse_token(f.name)]
    return [cv2.imread(str(f), cv2.IMREAD_GRAYSCALE) for f in files]


def board_truth(images: list[np.ndarray]) -> tuple[list[np.ndarray], list[int], float]:
    """Projection of all 441 corners into every calibrated view, the indices
    of those views, and the calibration's RMS residual per axis (px)."""
    detector = cv2.aruco.CharucoDetector(C.board())
    X = C.board_points()
    views, objs, pts = [], [], []
    for i, img in enumerate(images):
        xy, ids, _, _ = detector.detectBoard(img)
        if ids is not None and len(ids) >= 30:
            views.append(i)
            objs.append(X[ids.ravel()])
            pts.append(xy.reshape(-1, 2).astype(np.float64))
    h, w = images[0].shape
    f = 10.0 * w  # long lens; cv_calib refines it
    K0 = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
    Km, D, rv, tv = K.cv_calib(objs, pts, (w, h), K0)
    intr = C.intr_from_cv(Km, D)

    def project(X, r, t):
        T = C.rt_to_T(r, t)
        return C.project(X @ T[:3, :3].T + T[:3, 3], intr)

    residual = np.concatenate([project(o, r, t) - p for o, p, r, t in zip(objs, pts, rv, tv)])
    truth = [project(X, r, t) for r, t in zip(rv, tv)]
    return truth, views, float(np.sqrt((residual**2).mean()))


def found(xy: np.ndarray, ref: np.ndarray, tolerance: float) -> int:
    """Reference corners with a detection of their own within ``tolerance``."""
    j = C.match(xy, ref, tolerance)
    return len(np.unique(j[j >= 0]))


def square_px(ref: np.ndarray) -> float:
    """Median side of the projected squares along the board rows."""
    n = C.NSQ - 1
    grid = ref.reshape(n, n, 2)
    return float(np.median(np.linalg.norm(np.diff(grid, axis=1), axis=2)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("--tolerance", type=float, default=1.0, help="match radius, px in the downsampled image")
    args = ap.parse_args()

    detectors = configs()
    hits = {(n, s): 0 for n in detectors for s in SCALES}
    times = {(n, s): [] for n in detectors for s in SCALES}
    total = dict.fromkeys(SCALES, 0)
    squares = {s: [] for s in SCALES}
    for cam in C.CAMS:
        images = load(args.root, cam)
        truth, views, residual = board_truth(images)
        print(f"{cam}: {len(views)} of {len(images)} views calibrated, residual {residual:.3f} px per axis", flush=True)
        for i, ref_full in zip(views, truth):
            for s in SCALES:
                h, w = (d // s for d in images[i].shape)
                img = images[i]
                if s > 1:
                    img = cv2.resize(img[: h * s, : w * s], (w, h), interpolation=cv2.INTER_AREA)
                ref = (ref_full + 0.5) / s - 0.5
                squares[s].append(square_px(ref))
                ref = ref[np.all((ref >= MARGIN) & (ref <= np.array([w, h]) - 1 - MARGIN), axis=1)]
                total[s] += len(ref)
                for name, det in detectors.items():
                    t0 = time.perf_counter()
                    out = det.detect(img)
                    times[name, s].append(time.perf_counter() - t0)
                    hits[name, s] += found(np.asarray(out.xy, dtype=np.float64), ref, args.tolerance)

    head = "| config | " + " | ".join(f"1/{s} ({np.median(squares[s]):.0f} px)" for s in SCALES) + " |"
    rule = "|---|" + "---:|" * len(SCALES)
    print(f"\nRecall within {args.tolerance} px, by scale (square side); corners scored: {list(total.values())}\n")
    print(head, rule, sep="\n")
    for n in detectors:
        print(f"| {n} | " + " | ".join(f"{hits[n, s] / total[s]:.3f}" for s in SCALES) + " |")
    print("\nMedian time per image, ms\n")
    print(head, rule, sep="\n")
    for n in detectors:
        print(f"| {n} | " + " | ".join(f"{1e3 * np.median(times[n, s]):.2f}" for s in SCALES) + " |")


if __name__ == "__main__":
    main()
