# Roadmap

Released: 2.2.1. Task IDs are rows of [`BACKLOG.md`](BACKLOG.md); settled
questions are in [`DECISIONS.md`](DECISIONS.md).

The aim is a finished library: good results without configuration, a config that
fits on one page, and an API that no longer changes. 2.3 improves the defaults and
settles the open research. 3.0 removes what 2.3 proves unnecessary.

## Next: 2.3

In this order:

1. **Defaults a new user can trust.** Fewer false corners from the default
   configuration, checked against hand-labelled real images. A page that answers
   "which config do I need?" by case. Counts per detection stage in the diagnostics,
   so that "it found nothing" has an explanation.
2. **Fields that mean what they say.** Outliers of the opt-in refiner and of
   upscaling (issue #161). The ranking of the position covariance (issue #136). Axes
   that are 3° off on real images (`UQ-47`).
3. **Integration.** Detection in a region of interest from Python, WASM and C
   (`API-14`). A C detector that keeps its buffers and accepts a row stride
   (`CPP-08`).
4. **Accuracy on hard images.** Small ChArUco squares (`ALGO-04`), blurred corners
   with Radon (`UQ-33`), cubic re-centring (`UQ-16`).

## Then: 3.0

One breaking release that makes the library smaller. No date.

- **Config.** `threshold`, `nms_radius` and `min_cluster_size` move into each
  strategy, so that switching to Radon cannot keep a ChESS value (`API-16`). Knobs
  that no measured case needs go.
- **Corner.** Each field has to be used by someone and be right on real images. The
  position covariance, the uncertainty settings and the axis `fit_std_error` have to
  earn their place. One orientation method, if one is enough.
- **Leftovers.** Everything deprecated in 2.x (`API-17`), features that do nothing,
  and the parts of core that only the facade uses.

## Later

No release assigned: images with a row stride without a copy (`API-15`), Radon
without summed-area tables (`RADON-05`, only if measurements favour it), and the
vcpkg port (`CPP-05`), which is installed and tested, or deleted, before 3.0.

A second real calibration set (`UQ-45`) or an end-to-end check in calibration-rs
(`UQ-08`) matters only if the covariance stays.

## Not planned

- An automatic level picker, or a level stored in the config.
- A choice of pyramid kernels.
- A lower Radon threshold: it finds more corners, but six times as many detections.
- New detectors, board fitting, calibration.
