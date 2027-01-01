# Roadmap

Released: 2.4.0. Task IDs are rows of [`BACKLOG.md`](BACKLOG.md); settled
questions are in [`DECISIONS.md`](DECISIONS.md).

The aim is a finished library: good results without configuration, a config that
fits on one page, and an API that no longer changes. 2.3 gave the defaults, the guide
and the answers to the open research. 3.0 removes what that research proved unnecessary.

## Next: 3.0

One breaking release that makes the library smaller. No date.
[`design-3.0.md`](design-3.0.md) is the design; the
[benchmark on real images](reference/real-benchmark.md) decided which settings go.

- **Config.** From 24 settings to 6. What never won is a constant. Done.
- **Detector.** ChESS is the only one; the Radon detector is removed. Done.
- **Corner.** Position, response, axes and their `fit_std_error`. The position covariance,
  its settings and the noise estimate are removed. Done.
- **Core.** One function per stage is public; what only the facade uses is internal. Features that
  did nothing and the vcpkg port are removed. Done.

## Later

No release assigned: images with a row stride without a copy (`API-15`).

## Not planned

- An automatic level picker, or a level stored in the config.
- A choice of pyramid kernels.
- New detectors, board fitting, calibration.
