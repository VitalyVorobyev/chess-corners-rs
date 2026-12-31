"""Where a board corner appears in an image.

Pixels have their centres at integers. The board frame is in mm: a corner of the
grid is `(column, row, 0) * square`, z = 0 is the printed pattern. Poses are 4x4
matrices `target_from_source` in mm.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

COVER_INDEX = 1.5  # refractive index of the transparent cover


@dataclass
class Camera:
    """OpenCV's pinhole model, tilted sensor included, at a place in the rig."""

    K: np.ndarray
    dist: np.ndarray  # OpenCV's 14 coefficients
    cam_from_rig: np.ndarray


def from_rt(rt: np.ndarray) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = Rotation.from_rotvec(rt[:3]).as_matrix()
    m[:3, 3] = rt[3:]
    return m


def to_rt(m: np.ndarray) -> np.ndarray:
    return np.concatenate([Rotation.from_matrix(m[:3, :3]).as_rotvec(), m[:3, 3]])


def load_rig(path: str) -> dict[int, Camera]:
    """Cameras of a rig file of vision-calibration; its lengths are metres."""
    with open(path) as f:
        data = json.load(f)
    rig = {}
    for i, (c, pose) in enumerate(zip(data["cameras"], data["cam_se3_rig"], strict=True)):
        k, d, s = c["intrinsics"], c["distortion"], c["sensor"]
        m = np.eye(4)
        m[:3, :3] = Rotation.from_quat(pose["rotation"]).as_matrix()  # x, y, z, w
        m[:3, 3] = np.array(pose["translation"]) * 1e3
        K = np.array([[k["fx"], k.get("skew", 0.0), k["cx"]], [0, k["fy"], k["cy"]], [0, 0, 1.0]])
        tilt = (s.get("tilt_x", 0.0), s.get("tilt_y", 0.0))
        rig[i] = Camera(K, np.array([d["k1"], d["k2"], d["p1"], d["p2"], d["k3"], *[0.0] * 7, *tilt]), m)
    return rig


def through_cover(eye: np.ndarray, X: np.ndarray, thickness: float) -> np.ndarray:
    """Where the ray from the board point X to the eye leaves the cover."""
    if thickness == 0:
        return X
    side = np.sign(eye[2])
    lateral = X[:, :2] - eye[:2]
    d = np.maximum(np.hypot(*lateral.T), 1e-9)
    h = abs(eye[2]) - thickness
    m = d * h / (h + thickness / COVER_INDEX)  # lateral distance travelled in air
    with np.errstate(all="ignore"):  # a solver may try an eye inside the cover; its residual is then NaN
        for _ in range(6):  # Newton on Snell's law
            a, b = np.hypot(m, h), np.hypot(d - m, thickness)
            f = m / a - COVER_INDEX * (d - m) / b
            m = m - f / (h**2 / a**3 + COVER_INDEX * thickness**2 / b**3)
    out = np.empty_like(X)
    out[:, :2] = eye[:2] + lateral * (m / d)[:, None]
    out[:, 2] = side * thickness
    return out


def project(cam: Camera, rig_from_board: np.ndarray, X: np.ndarray, thickness: float) -> np.ndarray:
    """Pixels of board points; NaN behind the camera and where the distortion folds back."""
    m = cam.cam_from_rig @ rig_from_board
    p = through_cover(np.linalg.inv(m)[:3, 3], X, thickness) @ m[:3, :3].T + m[:3, 3]
    out = cv2.projectPoints(p, np.zeros(3), np.zeros(3), cam.K, cam.dist)[0][:, 0]
    r = np.linspace(0, 3, 3001)
    k1, k2, k3 = cam.dist[[0, 1, 4]]
    fold = 1 + 3 * k1 * r**2 + 5 * k2 * r**4 + 7 * k3 * r**6 <= 0
    limit = r[np.argmax(fold)] if fold.any() else np.inf
    with np.errstate(divide="ignore", invalid="ignore"):
        ok = (p[:, 2] > 0) & (np.hypot(p[:, 0] / p[:, 2], p[:, 1] / p[:, 2]) < limit)
    out[~ok] = np.nan
    return out


def fit_pose(rig: dict[int, Camera], seen: dict[int, tuple], thickness: float, start=None, scale: float = 0.5) -> np.ndarray:
    """The rig pose that explains `{camera: (board points, pixels)}`; Cauchy loss of `scale` px."""
    if start is None:
        k = max(seen, key=lambda c: len(seen[c][0]))
        X, px = seen[k]
        _, r, t, _ = cv2.solvePnPRansac(X, px, rig[k].K, rig[k].dist, reprojectionError=5.0, iterationsCount=500)
        start = np.linalg.inv(rig[k].cam_from_rig) @ from_rt(np.concatenate([r.ravel(), t.ravel()]))

    def residual(rt):
        r = np.concatenate([project(rig[c], from_rt(rt), X, thickness) - px for c, (X, px) in seen.items()])
        return np.nan_to_num(r, nan=100.0).ravel()

    return from_rt(least_squares(residual, to_rt(start), loss="cauchy", f_scale=scale, x_scale=[1e-3] * 3 + [0.1] * 3).x)
