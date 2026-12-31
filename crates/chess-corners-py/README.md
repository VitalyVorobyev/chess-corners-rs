# chess_corners (Python)

Python-first bindings for the `chess-corners` detector.

The installed package is a mixed Rust/Python package:

- `chess_corners` is a pure-Python public API with type hints, docstrings, JSON helpers, and readable config objects.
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
**[Which config do I need?](https://vitalyvorobyev.github.io/chess-corners-rs/book/part-02-using-the-detector.html#21-which-config-do-i-need)**
lists the other cases: smaller squares, video, a cluttered background, missing
corners.

`Detector(cfg).detect(image)` returns a `Detections` object with named
arrays:

- `det.xy` — `(N, 2)` float32, subpixel corner positions (x, y) in input pixels
- `det.response` — `(N,)` float32, raw detector response at each peak
- `det.angles` — `(N, 2)` float32, `[axis0_angle, axis1_angle]` in radians `[0, π)`, or `None` when orientation is disabled
- `det.fit_std_errors` — `(N, 2)` float32, the residual-based least-squares standard error of each axis fit in radians: a fit-quality score for ranking and gating axes (larger means a less reliable axis), not a calibrated error bound; `None` when orientation is disabled

Rotating CCW from `axis0_angle` toward `axis1_angle` (by less than π)
traverses a **dark** sector of the corner; the two grid axes are **not**
assumed to be orthogonal, so this output correctly captures projective
warp and lens distortion.

The orientation fit is the dominant per-corner cost, and it is
optional. A pipeline that recovers board geometry from corner
*positions* alone can skip it with `cfg.without_orientation()`; in that
case `det.angles` and `det.fit_std_errors` are `None`.

When corners are missing or there are too many, `print(detector.detection_report(img))`
shows how many candidates each stage dropped, and `detector.response_map(img)` returns the
response the detector searches. The book
[reads two reports line by line](https://vitalyvorobyev.github.io/chess-corners-rs/book/part-02-using-the-detector.html#reading-the-report).

Input requirements:

- `image` must be a 2D `uint8` NumPy array with shape `(H, W)`
- it must be C-contiguous

`detector.detect(image, roi=(x0, y0, x1, y1))` searches only that part of the
image. It returns the corners with `x0 <= x < x1` and `y0 <= y < y1`, in
full-image coordinates.

The rows are sorted deterministically by `response` descending, then `x`, then `y`.

## Public config API

Start from a preset:

| Preset | Searches | Chessboard squares | ChArUco squares |
|--------|----------|-------------------:|----------------:|
| `fast()` | half resolution first | 14 px and more | 80 px and more |
| `balanced()` (the default) | full resolution | 7 px and more | 40 px and more |
| `thorough()` | double resolution | 5 px and more | 20 px and more |

`chess()` has the detector's own subpixel localizer and no image refiner.
`fast()` saves time on large images; on small ones with many corners it
can be slower than `balanced()`. PuzzleBoard squares below 20 px need
`thorough()`. For smaller squares see
[Which config do I need?](https://vitalyvorobyev.github.io/chess-corners-rs/book/part-02-using-the-detector.html#21-which-config-do-i-need)

Assign to a field, or use a `with_*` method, which returns a changed copy:

```python
cfg = chess_corners.DetectorConfig.balanced()
cfg.threshold = 100.0  # cluttered background

cfg = chess_corners.DetectorConfig.fast().without_orientation()  # video
```

The [configuration reference](https://vitalyvorobyev.github.io/chess-corners-rs/book/part-02-using-the-detector.html#22-configuration-reference)
gives the unit of every field and says which ones to leave alone.

Every preset but `chess()` places the corners with an image refiner,
`ImageRefiner.saddle_point(cfg=None)`. Set it with `with_refiner(...)` or
`cfg.refiner = ...`, and clear it with `without_refiner()` or `cfg.refiner = None`:
the corners then stay at the center of mass of the detector response. The refiner
drops corners it rejects, unless
`with_chess(on_refiner_reject=OnRefinerReject.KEEP_CENTER_OF_MASS)` gives the
corners it rejects or does not converge on their center-of-mass position.

`cfg.refiner.payload` is a copy of its settings; rebuild the refiner to change
them. The default radius of `SaddlePointConfig` is 2, while `fast()` and
`balanced()` use 3:

```python
scfg = chess_corners.SaddlePointConfig()
scfg.radius = 5  # for defocused images
cfg.refiner = chess_corners.ImageRefiner.saddle_point(scfg)

assert cfg.refiner.kind == "saddle_point"
assert cfg.refiner.payload.radius == 5
```

Tagged classes:

- `MultiscaleConfig`: `MultiscaleConfig.single_scale()`, or the pyramid of
  `DetectorConfig.fast()`; read `cfg.multiscale.kind`.
- `UpscaleConfig`: `UpscaleConfig.disabled()` /
  `UpscaleConfig.fixed(factor)`; read `cfg.upscale.kind` and (when
  `fixed`) `factor`.
- `ImageRefiner`: `saddle_point()`; read `cfg.refiner.kind` and
  `cfg.refiner.payload`.

Enums:

- `OnRefinerReject`: `DROP`, `KEEP_CENTER_OF_MASS`
- `OrientationMethod`: `RING_FIT`, `DISK_FIT`; disable the fit entirely
  with `cfg.without_orientation()` (then `det.angles` and
  `det.fit_std_errors` are `None`)

## Deprecated

Using one of these raises a `DeprecationWarning` that names the replacement. They
work until 3.0:

- the Radon detector: `radon()`, `radon_multiscale()`, `with_radon()`,
  `RadonConfig`. Use `thorough()`; [Replacing the Radon
  detector](https://vitalyvorobyev.github.io/chess-corners-rs/book/part-02-using-the-detector.html#213-replacing-the-radon-detector)
  says what to set for small squares.
- settings that become constants: `merge_radius`, `detection`, the numbers of the
  pyramid, `strategy.chess.ring` and `strategy.chess.center_of_mass`, and
  `det_margin`, `max_offset` and `min_abs_det` of `SaddlePointConfig`.
- the position covariance: `uncertainty`, `position_covariance`, `noise_sigma`.

## JSON helpers and printing

Every public config object supports:

- `to_dict()`
- `from_dict(...)`
- `to_json()`
- `from_json(...)`
- `pretty()`
- `print()`

Example:

```python
cfg = chess_corners.DetectorConfig.fast()
text = cfg.to_json(indent=2)
restored = chess_corners.DetectorConfig.from_json(text)

print(restored)
restored.print()
```

If `rich` is installed, `.print()` uses it automatically and the config objects
also expose a Rich render hook.

## JSON schema

Rust, Python, JavaScript and the CLI read the same JSON. A config needs only the
keys that differ from `DetectorConfig.balanced()`:

```json
{ "threshold": 100.0, "orientation_method": null }
```

Every key is optional, and an absent key takes the value of
`DetectorConfig.balanced()`. So an absent `refiner` is the saddle-point refiner
with radius 3; `null` is none.

Unknown keys, and integers outside a field's range, are rejected with a
`ConfigError` that names the key. `Detector(cfg)` and `apply_config(cfg)`
raise `ConfigError` for values that make no sense, such as a negative
threshold.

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
