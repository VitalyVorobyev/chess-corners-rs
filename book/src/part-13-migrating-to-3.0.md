# Part XIII: Migrating from 2.x to 3.0

3.0 removes what 2.x deprecated. Every configuration that remains finds the same
corners as in 2.4, bit for bit. A program that compiles against 2.4 without
deprecation warnings and saves no configurations needs only the new version number;
C and C++ programs must be rebuilt.

Each table lists the old item and what to use instead.

## 13.1 Position covariance and noise estimate

A corner no longer carries a covariance. Wherever you used it, take one constant:
about 0.05 px per axis ([Part VIII](part-08-position-error.md) says what it covers).
Position, response, axes and their `fit_std_error` are unchanged.

| 2.x | 3.0 |
|---|---|
| **Rust**: `CornerDescriptor::position_covariance`, `PositionCovariance` | nothing; use one constant |
| `DetectorConfig::uncertainty`, `with_uncertainty`, `Uncertainty`, `NoiseLevel` | delete the call |
| `estimate_noise_sigma_u8`, `Detector::last_noise_sigma`, `ChessError::InvalidNoiseSigma` | nothing |
| `chess-corners-core`: `Refiner::with_covariance`, and `position_covariance` and `noise_covariance_per_unit_variance` of `Corner` and `RefineResult` | nothing; use one constant |
| **Python**: `Detections.position_covariance` | nothing; use one constant |
| `DetectorConfig.uncertainty`, `with_uncertainty`, `Uncertainty` | delete the call |
| `estimate_noise_sigma`, `Detections.noise_sigma` | nothing |
| **JavaScript**: `ChessDetector.positionCovariance()` | nothing; use one constant |
| `DetectorConfig.uncertainty`, `withUncertainty`, `Uncertainty` | delete the call |
| `estimateNoiseSigma`, `estimateNoiseSigmaRgba`, `ChessDetector.noiseSigma()` | nothing |
| **C**: `position_covariance` and `has_position_covariance` of `cc_corner`, `cc_covariance` | nothing; use one constant |
| `uncertainty`, `has_noise_sigma` and `noise_sigma` of `cc_config`, `cc_uncertainty_t` | delete the assignment |
| `cc_estimate_noise_sigma_u8`, `noise_sigma` and `has_noise_sigma` of `cc_result` | nothing |
| **C++**: `Corner::position_covariance`, `Covariance` | nothing; use one constant |
| `Config::uncertainty`, `Uncertainty` | delete the assignment |
| `estimate_noise_sigma`, the `noise_sigma` argument of `detect` | delete the argument |
| **CLI output**: `position_covariance`, `noise_sigma` | nothing |

## 13.2 Saved configurations

The key `uncertainty` is gone from the JSON form, and 2.x wrote it into every file, also
when it was `"off"`. Delete it. Until then loading fails in every binding with

```text
`uncertainty` was removed in 3.0: corners have no position covariance; use one constant, about 0.05 px per axis
```

## 13.3 C and C++: ABI version 11

`cc_config`, `cc_corner` and `cc_result` have fewer fields, and `cc_abi_version()` returns
11. Rebuild against the new header. A C++ program built against the 2.x header throws on
the version check instead of reading a stale layout.

---

Next: [Part II](part-02-using-the-detector.md) walks through the API on every binding.
