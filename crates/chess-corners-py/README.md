# chess_corners (Python)

Python-first bindings for the `chess-corners` detector.

The installed package is a mixed Rust/Python package:

- `chess_corners` is the public API, with type hints and docstrings.
- `chess_corners._native` is the private PyO3 extension module that runs the detector.

## Quick start

```python
import numpy as np
import chess_corners

img = np.zeros((128, 128), dtype=np.uint8)

cfg = chess_corners.DetectorConfig.balanced()
detector = chess_corners.Detector(cfg)
det = detector.detect(img)
print(det.xy.shape, det.xy.dtype)  # (N, 2) float32
if det.angles is not None:
    print(det.angles.shape)        # (N, 2) float32
print(cfg)
```

`balanced()` is for chessboard squares of 7 px and more, PuzzleBoard squares of
20 px and more, and ChArUco squares of 40 px and more.
**[Which config do I need?](https://vitalyvorobyev.github.io/chess-corners-rs/book/using-the-detector.html#which-config-do-i-need)**
lists the other cases: smaller squares, video, a cluttered background, missing
corners.

`Detector(cfg).detect(image)` returns a `Detections` object with named
arrays:

- `det.xy` — `(N, 2)` float32, subpixel corner positions (x, y) in input pixels
- `det.response` — `(N,)` float32, raw detector response at each peak
- `det.angles` — `(N, 2)` float32, `[axis0_angle, axis1_angle]` in radians, axis 0 in `[0, π)` and axis 1 up to π further, or `None` when orientation is disabled
- `det.fit_std_errors` — `(N, 2)` float32, the residual-based least-squares standard error of each axis fit in radians: a fit-quality score for ranking and gating axes (larger means a less reliable axis), not a calibrated error bound; `None` when orientation is disabled

Turning from `axis0_angle` to `axis1_angle` (by less than π, clockwise on the
screen) crosses a **dark** sector of the corner; the two grid axes are **not**
assumed to be orthogonal, so this output correctly captures projective
warp and lens distortion.

The orientation fit is the dominant per-corner cost, and it is
optional. A pipeline that recovers board geometry from corner
*positions* alone can skip it with `cfg.without_orientation()`; in that
case `det.angles` and `det.fit_std_errors` are `None`.

When corners are missing or there are too many, `print(detector.detection_report(img))`
shows how many candidates each stage dropped, and `detector.response_map(img)` returns the
response the detector searches. The book
[reads two reports line by line](https://vitalyvorobyev.github.io/chess-corners-rs/book/using-the-detector.html#reading-the-report).

Input requirements:

- `image` must be a 2D `uint8` NumPy array with shape `(H, W)`
- it must be C-contiguous

`detector.detect(image, roi=(x0, y0, x1, y1))` searches only that part of the
image. It returns the corners with `x0 <= x < x1` and `y0 <= y < y1`, in
full-image coordinates.

The rows are sorted deterministically by `response` descending, then `x`, then `y`.

One thread at a time can use a `Detector`; a call while another thread is in a method raises
`RuntimeError`. Give each thread a detector of its own. `detect` releases the GIL, so they run in
parallel.

## Configuration

A `DetectorConfig` has four fields. Start from a preset:

| Preset | Searches at | Chessboard squares | ChArUco squares |
|--------|-------------|-------------------:|----------------:|
| `fast()` | half resolution | 14 px and more | 80 px and more |
| `balanced()` (the default) | full resolution | 7 px and more | 40 px and more |
| `thorough()` | double resolution | 5 px and more | 20 px and more |

`fast()` saves time on large images; on small ones with many corners it
can be slower than `balanced()`. PuzzleBoard squares below 20 px need
`thorough()`.

```python
from chess_corners import DetectorConfig, OnReject, OrientationMethod, SaddlePoint, SearchScale

# Assign to a field, or use a `with_*` method, which returns a changed copy.
cfg = DetectorConfig.balanced()
cfg.threshold = 100.0  # cluttered background
cfg = DetectorConfig.fast().without_orientation()  # video

# Or give the fields by name. This is thorough():
cfg = DetectorConfig(
    threshold=30.0,
    scale=SearchScale.DOUBLE,
    refiner=SaddlePoint(radius=2, on_reject=OnReject.KEEP_CENTER_OF_MASS),
    orientation=OrientationMethod.RING_FIT,
)
```

| Field | Values |
|-------|--------|
| `threshold` | The absolute response a corner must exceed. Higher gives fewer corners. |
| `scale` | `SearchScale.HALF`, `FULL`, `DOUBLE`, `TRIPLE` or `QUADRUPLE`. Positions are in input pixels at every scale. |
| `refiner` | `SaddlePoint(radius, on_reject=OnReject.DROP)`, or `None` to leave corners at the center of mass of the detector's response |
| `orientation` | `OrientationMethod.RING_FIT` or `DISK_FIT`, or `None` to skip the fit |

The [configuration reference](https://vitalyvorobyev.github.io/chess-corners-rs/book/using-the-detector.html#configuration-reference)
says what each field does and when to change it.

## JSON

`to_dict()`, `from_dict()`, `to_json()`, `from_json()` and `from_json_file()` convert a config.
Rust, Python, JavaScript and the CLI read the same JSON:

```json
{
  "threshold": 100.0,
  "scale": "double",
  "refiner": { "saddle_point": { "radius": 2, "on_reject": "keep_center_of_mass" } },
  "orientation": null
}
```

An absent key takes the value of `balanced()`, and `null` is none.

An unknown key is a `ConfigError` that names the key; for a value of the wrong type the
error gives its position. `Detector(cfg)` and `apply_config(cfg)` raise `ConfigError` for values that make no
sense, such as a negative threshold.

## Example runners

This example loads the config from JSON:

```bash
uv run --python .venv/bin/python python crates/chess-corners-py/examples/run_with_full_config.py \
  testimages/mid.png \
  config/chess_algorithm_config_example.json
```

This one builds the config in Python:

```bash
uv run --python .venv/bin/python python crates/chess-corners-py/examples/run_with_code_config.py \
  testimages/mid.png
```

Both examples use Pillow only for image loading:

```bash
uv pip install --python .venv/bin/python Pillow
```
