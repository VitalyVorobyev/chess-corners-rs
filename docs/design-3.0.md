# Design of 3.0

A proposal. Nothing here is implemented, and a point marked *check* depends on a
measurement that is still to be made. 3.0 adds no features. It makes the library
smaller and makes wrong configurations impossible to write.

## The config

Today `DetectorConfig` has 24 settings. The [config guide](../book/src/part-02-using-the-detector.md#22-configuration-reference)
tells users to leave 11 of them alone. The target is 11 in all:

```rust
pub struct DetectorConfig {
    pub detector: DetectorKind,               // Chess(ChessConfig) | Radon(RadonConfig)
    pub scale: SearchScale,                   // Pyramid { levels } | Full | Upscaled { factor }
    pub refiner: Option<ImageRefiner>,        // SaddlePoint { radius, on_reject }
    pub orientation: Option<OrientationMethod>, // RingFit | DiskFit
    pub merge_radius: f32,
}
pub struct ChessConfig { pub threshold: f32, pub min_cluster_size: u32, pub ring: ChessRing }
pub struct RadonConfig { pub threshold: f32, pub ray_radius: u32 }
```

The presets keep their names: `fast`, `balanced`, `thorough`, `radon`,
`radon_multiscale`. `chess()` goes; it is `balanced()` with threshold 30 and no refiner.

**Each detector has its own threshold.** One field means a response of 60 for ChESS and
a fraction of 0.28 for Radon. A config that switches from ChESS to Radon and keeps the
number is rejected; the other way round it lets almost everything through. With the
threshold inside the detector's config there is nothing to keep. [API-16]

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

| Setting | Why it can go | Check before removal |
|---|---|---|
| `uncertainty`, its noise level | [Does not tell good corners from bad ones](DECISIONS.md#the-position-covariance-goes-in-30) | Done. [API-18] |
| `refiner`: `max_offset`, `det_margin`, `min_abs_det` | Limits of the fit. calibration-rs offers them in a form, filled with the default values | No user sets another value |
| `center_of_mass.radius` | Has no effect with a refiner, except for corners that keep their center of mass | Nobody sets another value; becomes a constant |
| `multiscale`: `min_size`, `refinement_radius` | Follow from the image size and the ring | None: become constants |
| `nms_radius` | 2 for ChESS and 4 for Radon in every preset. calib-targets-rs sets it to 2, the default | None: a constant per detector |
| `min_cluster_size` for Radon | Set for ChESS only, by calib-targets-rs (1 instead of 2) | Radon keeps recall and false corners at 2 on small squares |
| `peak_fit`, `response_blur_radius` | No downstream code sets them; the refiner replaces the peak fit's position | Positions of `radon()` do not change with either |
| `image_upsample` | Doubles the image inside Radon, as `upscale` does outside | `radon()` with `Upscaled { factor: 2 }` and no doubling of its own finds the same corners, at the same cost. Otherwise it becomes a constant |

A setting that fails its check stays, and the reason goes to `DECISIONS.md`.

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

1. The checks in the table, on 2.x, in one experiment with the rule of each row.
2. The covariance, about 7,500 lines. It touches the most files, so it goes first.
3. The config, in core, facade and bindings together, with the JSON schema and a new
   `cc_abi_version`.
4. A migration page: old field, new field, one line each. An old JSON config must fail
   with a message that names the new field.
5. calib-targets-rs and calibration-rs build against a release candidate before the
   release. Both offer the covariance as an option today and have to drop it first.
