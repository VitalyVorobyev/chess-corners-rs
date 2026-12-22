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

cfg = chess_corners.DetectorConfig.balanced()  # the default; also fast() and thorough()
cfg.threshold = 60.0  # ChESS: absolute floor on the raw response (default 30)

detector = chess_corners.Detector(cfg)
det = detector.detect(img)
print(det.xy.shape, det.xy.dtype)  # (N, 2) float32
if det.angles is not None:
    print(det.angles.shape)        # (N, 2) float32
print(cfg)
```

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

| Preset | Detector |
|--------|----------|
| `DetectorConfig.fast()` | ChESS seeded at half resolution, for chessboard squares of about 14 px and up |
| `DetectorConfig.balanced()` | ChESS at full resolution, for 7 px and up; the default |
| `DetectorConfig.thorough()` | ChESS at double resolution (4× the pixels), for 5 px and up |
| `DetectorConfig.chess()` | ChESS at full resolution without an image refiner |
| `DetectorConfig.radon()`, `DetectorConfig.radon_multiscale()` | Radon, single-scale or on a 2-level pyramid |

A slower level finds smaller squares; it does not place corners more
accurately. ChArUco boards need larger squares than plain chessboards.

```python
cfg = chess_corners.DetectorConfig.balanced()
cfg.threshold = 60.0  # plain float; ChESS = absolute response floor (default 30), Radon = fraction of per-frame max (default 0.28)
cfg.merge_radius = 3.0

# Enable the coarse-to-fine pyramid (both detectors honour this):
cfg.multiscale = chess_corners.MultiscaleConfig.pyramid(
    levels=3, min_size=128, refinement_radius=3,
)

# Detector-specific knobs live inside the strategy. Nested getters
# return the live shared object, so direct attribute assignment
# propagates back to `cfg` — no rebuild needed:
cfg.strategy.chess.ring = chess_corners.ChessRing.BROAD
cfg.detection.nms_radius = 2
cfg.detection.min_cluster_size = 2

# Switch the active strategy by assigning a new one:
cfg.strategy = chess_corners.DetectionStrategy.from_radon(
    chess_corners.RadonConfig()
)
```

For one-shot configuration, the chainable `with_chess(**kwargs)` /
`with_radon(**kwargs)` builders return a new config with only the
named fields replaced:

```python
cfg = (
    chess_corners.DetectorConfig.balanced()
    .with_chess(ring=chess_corners.ChessRing.BROAD)
    .with_detection(nms_radius=2, min_cluster_size=2)
    .with_refiner(chess_corners.ImageRefiner.saddle_point())
)
```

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
(a copy; rebuild the refiner to change it):

```python
scfg = chess_corners.SaddlePointConfig()
scfg.max_offset = 2.0
cfg.refiner = chess_corners.ImageRefiner.saddle_point(scfg)

assert cfg.refiner.kind == "saddle_point"
assert cfg.refiner.payload.max_offset == 2.0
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

## Canonical JSON schema

The same algorithm config schema is used by Rust, Python, docs, and the CLI:

```json
{
  "strategy": {
    "chess": {
      "ring": "broad",
      "center_of_mass": { "radius": 2 }
    }
  },
  "refiner": {
    "saddle_point": {
      "radius": 3,
      "det_margin": 0.001,
      "max_offset": 2.0,
      "min_abs_det": 0.0001
    }
  },
  "threshold": 60.0,
  "detection": { "nms_radius": 3, "min_cluster_size": 1 },
  "multiscale": {
    "pyramid": {
      "levels": 3,
      "min_size": 96,
      "refinement_radius": 4
    }
  },
  "upscale": "disabled",
  "orientation_method": "ring_fit",
  "merge_radius": 2.5
}
```

Switch to the Radon strategy by replacing the `strategy` object and setting the threshold (a fraction of the frame's maximum response) and the shared detection params:

```json
{
  "strategy": {
    "radon": {
      "ray_radius": 4,
      "image_upsample": 2,
      "response_blur_radius": 1,
      "peak_fit": "gaussian"
    }
  },
  "threshold": 0.28,
  "detection": { "nms_radius": 4, "min_cluster_size": 2 }
}
```

Every key is optional, and an absent key takes the value of
`DetectorConfig.balanced()`. So an absent `refiner` is the saddle-point refiner
with radius 3; `null` is none.

Unknown keys, and integers outside a field's range, are rejected with a
`ConfigError` that names the key. `Detector(cfg)` and `apply_config(cfg)`
raise `ConfigError` for values that make no sense, such as a Radon
threshold above `1`.

## Example runners

For a complete Pillow-based example that loads the full config from JSON, run:

```bash
uv run --python .venv/bin/python python crates/chess-corners-py/examples/run_with_full_config.py \
  testimages/mid.png \
  config/chess_algorithm_config_example.json
```

For a complete Pillow-based example that defines the entire config directly in
Python code and only takes the image path as an argument, run:

```bash
uv run --python .venv/bin/python python crates/chess-corners-py/examples/run_with_code_config.py \
  testimages/mid.png
```

Both examples use Pillow only for image loading:

```bash
uv pip install --python .venv/bin/python Pillow
```
