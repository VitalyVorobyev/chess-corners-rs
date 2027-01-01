# Design of 3.0

Everything here is implemented. 3.0 adds no
features. It makes the library smaller and makes wrong configurations impossible to write.

## The config

In 2.4 `DetectorConfig` has 24 settings. Six are left:

```rust
pub struct DetectorConfig {
    pub threshold: f32,
    pub scale: SearchScale,                     // Half | Full | Double | Triple | Quadruple
    pub refiner: Option<ImageRefiner>,          // SaddlePoint(SaddlePoint { radius, on_reject })
    pub orientation: Option<OrientationMethod>, // RingFit | DiskFit
}
```

There is one detector, so there is no strategy to choose, and `threshold` has one meaning.
The presets `fast`, `balanced` and `thorough` keep their names. `chess()` goes; it is
`balanced()` with threshold 30 and no refiner.

The reasons are in [`DECISIONS.md`](DECISIONS.md):
[one enum for the search scale](DECISIONS.md#one-enum-says-at-which-resolution-corners-are-searched) and
[a radius without a default](DECISIONS.md#the-refiners-radius-has-no-default-of-its-own).
What happens to a rejected corner is a setting of the refiner that rejects it, and stays, because
`thorough()`, calib-targets-rs and calibration-rs all keep such corners.

### What goes

The [benchmark on real images](reference/real-benchmark.md#verdicts) made the checks.

| Setting | Result | In 3.0 |
|---|---|---|
| `uncertainty`, its noise level | [Does not tell good corners from bad ones](DECISIONS.md#the-position-covariance-goes-in-30) | Removed |
| The Radon strategy with `ray_radius`, `image_upsample`, `response_blur_radius`, `peak_fit` | [Decided by the owner](DECISIONS.md#the-radon-detector-goes-in-30) | Removed |
| `ring` | The broad ring brings more false corners than corners | Removed |
| `nms_radius`, `min_cluster_size`, `merge_radius` | No other value wins | 2, 2, 3 px |
| `multiscale`: `levels`, `min_size`, `refinement_radius` | No other value wins | 2, 128, 3 |
| `refiner`: `max_offset`, `det_margin`, `min_abs_det` | No other value passes | [1.5 px at every radius](DECISIONS.md#the-saddle-points-radius-stays-3-in-fast-and-balanced) and 0.001 |
| `center_of_mass.radius` | No other value passes | 2 |

`threshold`, the scales `Triple` and `Quadruple`, `on_reject` and both orientation methods stay by
judgement; [`DECISIONS.md`](DECISIONS.md) gives the reasons.

## The corner

| Field | In 3.0 |
|---|---|
| `x`, `y`, `response` | Unchanged |
| `axes`: angle and `fit_std_error` | Unchanged. The score [rejects false corners](DECISIONS.md#fit_std_error-stays-it-rejects-false-corners) |
| `position_covariance` | Removed |

Both orientation methods stay. `RingFit` is fast and good enough to find a board;
`DiskFit` is for users of the angles themselves. One method that does both would have
to be as accurate as `DiskFit` within 5% of the time of a `balanced()` frame.

## Core

`chess-corners-core` has one way in for a program that wants the detector without the facade:
`chess_response_u8`, `find_corners`, `describe_corners` and their types. Everything else that the
facade, tests and benches use is in `chess_corners_core::internal`, which is hidden from the
documentation and has no compatibility promise. The facade therefore depends on one exact
version of core.

Features that did not help are deleted: `simd`, which made frames slower, and `std` in core, which did nothing. `par_pyramid`,
which does nothing without `rayon`, is open (`PERF-25`).

## Order of work

1. The covariance. Done.
2. The Radon detector, and everything deprecated before the config settings. Done.
3. The config, in core, facade and bindings together, with the JSON schema and the C
   header. All of 3.0 shares `cc_abi_version` 11. Done.
4. Core: the exports that only the facade needs, and the features that do nothing. Done.
   [Part XIII](../book/src/part-13-migrating-to-3.0.md) of the book lists every removed item.
5. calib-targets-rs and calibration-rs build against a release candidate before the
   release. Both offer the covariance as an option today and have to drop it first.
