# Real-data validation of corner localization

Real calibration images have no ground truth, and the calibration residual mixes the
localizer's error with target and lens error. This study uses the structure of one data set to
remove what is not the detector's. Open question: backlog row UQ-30.

## Data

A private stereo ChArUco set (aggregates only): an accurate 22×22 target with 1.35 mm squares, ~90 px
per square; two 2048×1536 monochrome cameras on a fixed rig (~24° convergence, focal length
~21 500 px); white squares saturated. 27 poses per camera from a two-axis stage (each axis at 0, ±9°,
±14°) and two ±5 mm Z steps. A detection belongs to the target corner within 2 px. Measured with the
Python bindings 1.5.0 and default configs; the scripts still give the same table.

Two corner sets: **all**, the 9 478 observations that every localizer finds, and **chess**, 13 433, which
adds the ~30% that Radon misses. Those are mostly blurred. cSP-11 is `cv2.cornerSubPix` with an 11×11
window.

```sh
cd tools/refiner_robustness/real_validation
python detect.py <dataset_root>
python calibrate.py <dataset_root> --set all     # or --set chess
python analyze.py --set all
```

`levels.py`, in the same place, measures recall and run time of the presets at 1 to 1/8 scale.

## The stage cannot supply the poses

A rigid model of the stage misses the poses of the rig calibration by 5.04 px RMS. The offsets between
settings of the first axis are 5–130 µm and 0.3–1.8 mrad, and 1 px is ≈ 15 µm on the target: the stage
repeats to ~0.1 mm (~7 px). To separate localizers it would need 0.1–0.5 µm. The rig itself holds: one
shared transform between the cameras costs 0.002 px over free poses.

## Decomposition of the residual

The residual of the rig calibration is split into

- **smooth**: a cubic B-spline over the image, per camera (5×4 basis functions). Lens-model error.
- **board**: a 3-D displacement of each target corner, over all views and both cameras. Target error,
  4.2 µm RMS in-plane and 2.0 µm out-of-plane. It repeats between folds of the views (variance explained 0.98)
  and between the cameras (0.89).
- **remainder**: the rest. "Cross-fold" takes the first two terms from the other fold of the views.
- **per view**: a cubic fitted to the remainder of each view and camera. What it leaves is the **local
  remainder**, the error at the scale of one corner.

RMS px per point, set **all**:

| localizer | total | smooth | board | remainder | cross-fold | per view | local remainder |
|---|---|---|---|---|---|---|---|
| CenterOfMass | .3780 | .190 | .265 | .1680 | .1787 | .085 | .1451 |
| SaddlePoint | .3536 | .190 | .265 | .0992 | .1061 | .082 | .0567 |
| Radon peak fit | .3589 | .191 | .265 | .1156 | .1239 | .084 | .0798 |
| Radon + SaddlePoint | **.3531** | .190 | .265 | **.0974** | **.1043** | .081 | **.0535** |
| cSP-11 | .3547 | .190 | .265 | .1036 | .1110 | .082 | .0631 |

- **~90% of the residual variance is lens and target error**, the same for every localizer.
- **About 0.06 px per axis is common to all corners of a view** (0.08 px per point), 3.5× what such a fit
  takes from white noise. It is largest in the defocused Z-step views (0.19 px). No term of a single corner
  can describe it.
- **SaddlePoint's own error is at most 0.030 px per axis**: its remainder differs from that of cSP-11 by
  0.042 px per point, and common error cancels in the difference. This assumes that the errors of the two
  are not anti-correlated.
- **Blurred corners widen the gaps.** On **chess** the remainder is .124 px for SaddlePoint, .166 for
  CenterOfMass and .232 for cSP-11.
- **Marker bits do not matter at this scale.** The asymmetry of the pattern around a corner explains
  ≤ 1.1% of the variance of the board term.

## Limits

One data set, one type of camera, one target. The split between smooth and board depends on the basis;
the remainder does not. On **chess** the blur bias of a localizer repeats per corner, so part of it is
counted as target error.
