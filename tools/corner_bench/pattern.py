"""What the printed pattern looks like around a corner: blur, contrast, visibility and, independent
of every detector, the position.

The ideal board is mapped into the image by the reference, blurred by a Gaussian and by the pixel
aperture, and fitted to the pixels within `WINDOW` squares of the corner by least squares, with an
offset, a gradient, a contrast and a shift as free parameters. No detector or refiner works like
this: it uses the whole neighbourhood and knows the marker bits and puzzle dots. Where the light
falls off, the contrast changes across a full window and pulls the shift, so its gradient is fitted
too. That is for the position of exact corners only: with more blur or in a narrow window it adds
more error than it removes.
"""
from __future__ import annotations

import cv2
import numpy as np

WINDOW = 0.45  # half side of the fitted patch, in squares; `fit_window` of the manifest replaces it
EXACT = 0.04  # largest blur, in squares, at which the position of the fit does not depend on the window
FIELDS = ("dx", "dy", "blur", "contrast", "r2", "sd")


def local_map(xy, ids, near_ids, near_xy) -> np.ndarray:
    """Quadratic map from pixel offsets to board offsets in squares, from the 3x3 grid points around."""
    p = near_xy - xy
    s = np.abs(p).max()
    x, y = (p / s).T
    A = np.stack([x, y, x * x, x * y, y * y], 1)
    c = np.linalg.lstsq(A, (near_ids - ids).astype(float), rcond=None)[0]
    return c / np.array([s, s, s * s, s * s, s * s])[:, None]


def render(raster, centre, coef, offsets, half, margin, ss, shift):
    """The ideal pattern on a grid of `ss` samples per pixel, before the blur."""
    n = (2 * (half + margin) + 1) * ss
    g = (np.arange(n) + 0.5) / ss - 0.5 - half - margin
    x, y = np.meshgrid(g + offsets[0] - shift[0], g + offsets[1] - shift[1])
    A = (x, y, x * x, x * y, y * y)
    cell = raster[1]
    u = (centre[0] + sum(a * c for a, c in zip(A, coef[:, 0]))) * cell - 0.5
    v = (centre[1] + sum(a * c for a, c in zip(A, coef[:, 1]))) * cell - 0.5
    return cv2.remap(raster[0], u.astype(np.float32), v.astype(np.float32), cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)


def fit_corner(image: np.ndarray, raster, xy, ids, near_ids, near_xy, square_px: float, window: float = WINDOW):
    """`FIELDS` for one corner; NaN where less than 60% of the patch is in the image.

    `raster` is (board picture 0..1, pixels per square); `r2` is the share of the variance that the
    pattern explains beyond a plane, `sd` the standard error of the position in px.
    """
    half = int(np.clip(round(window * square_px), 4, 45))
    x0, y0 = np.rint(xy).astype(int)
    g = np.arange(-half, half + 1)
    px, py = (a.ravel() for a in np.meshgrid(g, g))
    inside = (px + x0 >= 0) & (py + y0 >= 0) & (px + x0 < image.shape[1]) & (py + y0 < image.shape[0])
    if inside.mean() < 0.6 or not (0 <= x0 < image.shape[1] and 0 <= y0 < image.shape[0]):
        return np.full(6, np.nan)
    patch = image[py[inside] + y0, px[inside] + x0].astype(float)
    plane = np.stack([np.ones_like(patch), px[inside] / half, py[inside] / half], 1)
    flat = patch - plane @ np.linalg.lstsq(plane, patch, rcond=None)[0]
    total = max((flat**2).sum(), 1e-9)
    coef = local_map(xy, ids, near_ids, near_xy)
    offsets = (x0 - xy[0], y0 - xy[1])

    def fit(sharp, margin, ss, sigma, shading=False):
        t = cv2.GaussianBlur(sharp, (0, 0), sigma * ss, borderType=cv2.BORDER_REPLICATE)
        t = cv2.resize(t, None, fx=1 / ss, fy=1 / ss, interpolation=cv2.INTER_AREA)
        k = slice(margin - 1, len(t) - margin + 1)
        t = t[k, k]
        tx, ty = (t[1:-1, 2:] - t[1:-1, :-2]) / 2, (t[2:, 1:-1] - t[:-2, 1:-1]) / 2
        A = np.column_stack([plane] + [a.ravel()[inside] for a in (t[1:-1, 1:-1], -tx, -ty)])
        if shading:
            A = np.column_stack([A, A[:, 3:4] * plane[:, 1:]])
        N = A.T @ A + 1e-9 * np.eye(A.shape[1])
        c = np.linalg.solve(N, A.T @ patch)
        return ((patch - A @ c) ** 2).sum(), c, N

    sigmas = np.geomspace(0.35, max(0.3 * square_px, 3.0), 8)
    ratio = sigmas[1] / sigmas[0]
    fine = int(np.clip(round(60 / square_px), 3, 5))
    shift = np.zeros(2)
    for step in range(7):
        ss = fine if step else 2
        margin = int(np.ceil(2.5 * sigmas[-1])) + 1
        sharp = render(raster, ids, coef, offsets, half, margin, ss, shift)
        fits = [fit(sharp, margin, ss, s) for s in sigmas]
        rss, c, N = min(fits, key=lambda f: f[0])
        sigma, b = sigmas[int(np.argmin([f[0] for f in fits]))], c[3]
        if b < 1e-6:  # no trace of the pattern, or its negative
            return np.full(6, np.nan)
        move = np.clip(c[4:] / b, -1.5, 1.5)
        shift = shift + move
        if step >= 3 and np.abs(move).max() < 0.002:
            break
        ratio **= 0.5
        sigmas = sigma * np.array([1 / ratio, 1, ratio])
    var = rss / max(len(patch) - 7, 1) * np.linalg.inv(N)
    for _ in range(4 if window == WINDOW and sigma <= EXACT * square_px else 0):
        c = fit(render(raster, ids, coef, offsets, half, margin, ss, shift), margin, ss, sigma, True)[1]
        move = np.clip(c[4:6] / max(c[3], 0.1 * b), -1.5, 1.5)
        shift = shift + move
        if np.abs(move).max() < 0.002:
            break
    return np.array([*shift, sigma, b, 1 - rss / total, np.sqrt((var[4, 4] + var[5, 5]) / 2) / b])


def fit_image(job) -> np.ndarray:
    """`(corners of the board in `ref`, FIELDS)`; `ref` is one image of `reference.build`."""
    path, raster, ref, window = job
    cv2.setNumThreads(1)
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    raster = (cv2.imread(str(raster[0]), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255, raster[1])
    at = {tuple(i): n for n, i in enumerate(ref["ids"])}
    out = np.full((len(ref["ids"]), len(FIELDS)), np.nan)
    for n in np.flatnonzero(ref["corner"]):
        c, r = ref["ids"][n]
        near = [at[k] for k in ((c + i, r + j) for i in (-1, 0, 1) for j in (-1, 0, 1)) if k in at]
        if len(near) == 9:
            square = np.sqrt(abs(np.linalg.det(ref["step"][n])))
            out[n] = fit_corner(image, raster, ref["xy"][n], ref["ids"][n], ref["ids"][near], ref["xy"][near], square, window)
    return out
