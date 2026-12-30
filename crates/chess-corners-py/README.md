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

`balanced()` is for chessboard squares of 7 px and more, and ChArUco squares of
40 px and more.
**[Which config do I need?](https://vitalyvorobyev.github.io/chess-corners-rs/book/part-02-using-the-detector.html#21-which-config-do-i-need)**
lists the other cases: smaller squares, video, a cluttered background, missing
corners.

`Detector(cfg).detect(image)` returns a `Detections` object with named
arrays:

- `det.xy` — `(N, 2)` float32, subpixel corner positions (x, y) in input pixels
- `det.response` — `(N,)` float32, raw detector response at each peak
- `det.angles` — `(N, 2)` float32, `[axis0_angle, axis1_angle]` in radians `[0, π)`, or `None` when orientation is disabled
- `det.fit_std_errors` — `(N, 2)` float32, the residual-based least-squares standard error of each axis fit in radians: a fit-quality score for ranking and gating axes (larger means a less reliable axis), not a calibrated error bound; `None` when orientation is disabled
- `det.position_covariance` — `(N, 2, 2)` float32, each corner's position covariance in px²; rows are `NaN` for corners without one (every localizer reports it under `Uncertainty.propagated()`, selected with `cfg.with_uncertainty(chess_corners.Uncertainty.propagated())`, or `Uncertainty.propagated(noise_sigma=1.2)` when the image noise is known; none does under the default `Uncertainty.off()`, and on upscaled input only an image refiner does); `chess_corners.estimate_noise_sigma(img)` returns the per-image noise estimate used when no `noise_sigma` is given. The covariance includes a per-localizer floor measured on real images that usually dominates it there; weighting by it has not been shown to beat uniform weighting on real data
- `det.noise_sigma` — the image noise σ (gray levels) behind `position_covariance`: the known `noise_sigma` when given, otherwise the per-image estimate; `None` when no corner has a covariance

Rotating CCW from `axis0_angle` toward `axis1_angle` (by less than π)
traverses a **dark** sector of the corner; the two grid axes are **not**
assumed to be orthogonal, so this output correctly captures projective
warp and lens distortion.

The orientation fit is the dominant per-corner cost, and it is
optional. A pipeline that recovers board geometry from corner
*positions* alone can skip it with `cfg.without_orientation()`; in that
case `det.angles` and `det.fit_std_errors` are `None`.

Input requirements:

- `image` must be a 2D `uint8` NumPy array with shape `(H, W)`
- it must be C-contiguous

The rows are sorted deterministically by `response` descending, then `x`, then `y`.

## Public config API

`DetectorConfig` is strategy-typed: detector-specific tuning lives
inside a `DetectionStrategy` variant. Top-level fields are
`threshold`, `detection`, `multiscale`, `upscale`, `orientation_method`,
`merge_radius`, `uncertainty` and `refiner`.

Start from a preset:

| Preset | Detector | Chessboard squares | ChArUco squares |
|--------|----------|-------------------:|----------------:|
| `fast()` | ChESS at half resolution | 14 px and more | 80 px and more |
| `balanced()` (the default) | ChESS at full resolution | 7 px and more | 40 px and more |
| `thorough()` | ChESS at double resolution | 5 px and more | 20 px and more |
| `radon()` | Radon | small and badly blurred | 10 to 20 px |

`radon_multiscale()` is a faster Radon for chessboard squares of 8 px and more,
and `chess()` is ChESS with its own subpixel localizer and no image refiner.

Assign to a field, or use a `with_*` method, which returns a changed copy:

```python
cfg = chess_corners.DetectorConfig.balanced()
cfg.threshold = 100.0  # cluttered background

cfg = chess_corners.DetectorConfig.fast().without_orientation()  # video
```

Start Radon from `radon()`. It reads `threshold` as a fraction of the frame's
maximum response, so `Detector` rejects a ChESS config whose strategy was only
switched to Radon. The [configuration reference](https://vitalyvorobyev.github.io/chess-corners-rs/book/part-02-using-the-detector.html#22-configuration-reference)
gives the unit of every field and says which ones to leave alone.

Each detector has its own localizer: the center of mass on
the ChESS response (tuned by `cfg.strategy.chess.center_of_mass`) or the
peak fit on the Radon response. `cfg.refiner` replaces it with an image
refiner, which every preset but `chess()` sets: `ImageRefiner.saddle_point(cfg=None)`, set with `with_refiner(...)` / `cfg.refiner = ...` and cleared with
`without_refiner()` / `cfg.refiner = None`. It is independent of the
detector, so it survives `with_chess` / `with_radon`.

On ChESS the refiner starts from the integer peak and drops corners it
rejects, unless `with_chess(on_refiner_reject=OnRefinerReject.KEEP_CENTER_OF_MASS)`
gives the corners it rejects or does not converge on their center-of-mass position; on Radon it starts from the peak fit and keeps the peak fit where
it does not converge. `ImageRefiner.saddle_point()` reports a position
covariance under `Uncertainty.propagated()` with either detector. Its
tuning is reachable via the `payload` property
(a copy; rebuild the refiner to change it). The default radius of
`SaddlePointConfig` is 2, while `fast()` and `balanced()` use 3:

```python
scfg = chess_corners.SaddlePointConfig()
scfg.radius = 5  # for defocused images
cfg.refiner = chess_corners.ImageRefiner.saddle_point(scfg)

assert cfg.refiner.kind == "saddle_point"
assert cfg.refiner.payload.radius == 5
```

Tagged classes:

- `MultiscaleConfig`: `MultiscaleConfig.single_scale()` /
  `MultiscaleConfig.pyramid(levels=, min_size=, refinement_radius=)`;
  read `cfg.multiscale.kind` and (when `pyramid`) `levels`,
  `min_size`, `refinement_radius`.
- `UpscaleConfig`: `UpscaleConfig.disabled()` /
  `UpscaleConfig.fixed(factor)`; read `cfg.upscale.kind` and (when
  `fixed`) `factor`.
- `ImageRefiner`: `saddle_point()`; read `cfg.refiner.kind` and
  `cfg.refiner.payload`.

Enums:

- `ChessRing`: `CANONICAL`, `BROAD`
- `PeakFitMode`: `PARABOLIC`, `GAUSSIAN`
- `OrientationMethod`: `RING_FIT`, `DISK_FIT`; disable the fit entirely
  with `cfg.without_orientation()` (then `det.angles` and
  `det.fit_std_errors` are `None`)

`ChessRing.BROAD` uses the wider radius-10 detector sampling pattern.
Descriptors always sample at the detector ring radius.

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

For Radon, start from the output of `DetectorConfig.radon().to_json()`.

Every key is optional, and an absent key takes the value of
`DetectorConfig.balanced()`. So an absent `refiner` is the saddle-point refiner
with radius 3; `null` is none.

Unknown keys, and integers outside a field's range, are rejected with a
`ConfigError` that names the key. `Detector(cfg)` and `apply_config(cfg)`
raise `ConfigError` for values that make no sense, such as a Radon
threshold above `1`.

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
