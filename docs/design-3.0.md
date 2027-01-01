# Design of 3.0

A proposal. What goes is deprecated in 2.x; the new shape is not implemented, and a point
marked *check* depends on a measurement that is still to be made. 3.0 adds no features. It makes the library
smaller and makes wrong configurations impossible to write.

## The config

Today `DetectorConfig` has 24 settings, most of them deprecated. Six are left:

```rust
pub struct DetectorConfig {
    pub threshold: f32,
    pub scale: SearchScale,                     // Half | Full | Upscaled { factor }, 2 to 4
    pub refiner: Option<ImageRefiner>,          // SaddlePoint { radius, on_reject }
    pub orientation: Option<OrientationMethod>, // RingFit | DiskFit
}
```

There is one detector, so there is no strategy to choose, and `threshold` has one meaning.
The presets `fast`, `balanced` and `thorough` keep their names. `chess()` goes; it is
`balanced()` with threshold 30 and no refiner.

**One setting for the search scale.** `multiscale` and `upscale` say at which resolution
the detector searches: half, full or double. As two fields they can ask for an enlarged
copy that is then reduced again.
*Check:* no case measured so far is better with both.

**The refiner radius has no default of its own.** `SaddlePointConfig::default()` has
radius 2, while the default config uses 3. In 3.0 a preset or the caller gives it.

**`on_refiner_reject` moves into the refiner.** It says what happens to a corner that the
refiner rejects, but it sits in the ChESS config. It stays, because `thorough()`,
calib-targets-rs and calibration-rs all keep such corners.

### What goes

The [benchmark on real images](reference/real-benchmark.md#verdicts) made the checks.

| Setting | Result | In 3.0 |
|---|---|---|
| `uncertainty`, its noise level | [Does not tell good corners from bad ones](DECISIONS.md#the-position-covariance-goes-in-30) | Removed [API-18] |
| The Radon strategy with `ray_radius`, `image_upsample`, `response_blur_radius`, `peak_fit` | [Decided by the owner](DECISIONS.md#the-radon-detector-goes-in-30) | Removed |
| `ring` | The broad ring brings more false corners than corners | Removed |
| `nms_radius`, `min_cluster_size`, `merge_radius` | No other value wins | 2, 2, 3 px |
| `multiscale`: `levels`, `min_size`, `refinement_radius` | No other value wins | 2, 128, 3 |
| `refiner`: `max_offset`, `det_margin`, `min_abs_det` | No other value passes | 1.5 px at the default radius, 0.001, 0.0001. Whether the 1.5 px grow with the radius is [open](BACKLOG.md#accuracy) [UQ-51] |
| `center_of_mass.radius` | No other value passes | 2 |

`threshold`, `upscale` 3 and 4, `on_refiner_reject` and both orientation methods stay by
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

`chess-corners-core` exports parts that only the facade needs. They become private or
`#[doc(hidden)]`: `FrameMap`, `RefineContext`, `RefinerKind`, the localizer
`CenterOfMassRefiner`, the response-patch functions and the methods that count
rejected candidates. What stays public is one way in: parameters, an image view, a
detector, corners. Neither downstream project depends on core directly.

Features that do nothing are deleted: `simd` in `box-image-pyramid`, `std` in core.
So is everything deprecated in 2.x. [API-17]

## Order of work

1. The covariance, about 6,700 lines. It touches the most files, so it goes first.
2. The Radon detector: core, facade, bindings, Part IV of the book, benches, demo.
3. The config, in core, facade and bindings together, with the JSON schema and a new
   `cc_abi_version`.
4. A migration page: old field, new field, one line each. An old JSON config must fail
   with a message that names the new field.
5. calib-targets-rs and calibration-rs build against a release candidate before the
   release. Both offer the covariance as an option today and have to drop it first.
