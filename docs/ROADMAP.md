# Roadmap

Released: 2.4.0. Task IDs are rows of [`BACKLOG.md`](BACKLOG.md); settled
questions are in [`DECISIONS.md`](DECISIONS.md).

The aim is a finished library: good results without configuration, a config that
fits on one page, and an API that no longer changes. 2.3 gave the defaults, the guide
and the answers to the open research. 3.0 removes what that research proved unnecessary.

## Next: 3.0

One breaking release that makes the library smaller. No date.
[`design-3.0.md`](design-3.0.md) is the proposal. What goes is deprecated in 2.x first; the
[benchmark on real images](reference/real-benchmark.md) decided which settings.

- **Config.** From 24 settings to 6. What never won becomes a constant.
- **Detector.** ChESS is the only one; the Radon detector goes.
- **Corner.** The position covariance, the uncertainty settings and the noise estimate
  go (`API-18`). Position, response, axes and their `fit_std_error` stay.
- **Leftovers.** Everything deprecated in 2.x (`API-17`), features that do nothing,
  and the parts of core that only the facade uses.

## Later

No release assigned: images with a row stride without a copy (`API-15`) and the
vcpkg port (`CPP-05`), which is installed and tested, or deleted, before 3.0.

## Not planned

- An automatic level picker, or a level stored in the config.
- A choice of pyramid kernels.
- New detectors, board fitting, calibration.
