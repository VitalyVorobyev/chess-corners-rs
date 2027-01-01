# Corner detection on real images

What the presets and settings do on photographs of calibration targets, and which settings earned their place. Synthetic
boards have exact corners but no glare, defocus or clutter; here the corners are real, and their positions had to be
measured first. The images are private, so there are aggregates only. The tool,
[`tools/corner_bench`](../../tools/corner_bench/README.md), runs on any images. Settings have their names of 2.4;
[book Part XIII](../../book/src/part-13-migrating-to-3.0.md#133-the-configuration) has the new ones.

## How it was measured

**Reference corners.** The cameras were calibrated on ring grids, so no chessboard corner took part. (The ChArUco board
of 87 px squares has no such calibration; its cameras were calibrated from its own corners.) Each view got one board
pose, fitted robustly to labelled corners. Such an observation is the mean of center of mass, saddle point and Radon's
peak fit, of which two must agree within 1 px, so the localizers under test do help to find the pose. The final position
does not come from them: the printed pattern, blurred and shaded, is fitted to all pixels around the corner, which no
detector does. For a reduced image the reference comes from the full resolution.

**Measures.** *Recall*: share of readable corners, 8 px or more from the border, with a detection within 2 px or 0.088
squares, whichever is less. *False corners*: detections without a corner, per 100 scored corners; those on marker bits,
which are real X-corners, are counted apart. On images of ring grids from the same cameras every detection is false.
*Error*: RMS px per axis on corners sharp enough for the reference (blur σ up to 0.04 squares) that both compared
configs find.

**Intervals** are 95%, from a bootstrap over board poses, widened for their small number. A dagger † marks a **hint**:
one pose holds 35% of the variance or more, or fewer than five poses differ.

**The rule** was fixed before the settings were compared. A setting stays if, in at least one class of images, it beats
the best alternative by 1 point of recall or 5% of error with an interval that excludes zero, without more false
corners, and with the same sign on tuning images. The limit for error is 10% where the reference is weaker, and the
PuzzleBoards and the blurred ChArUco give only hints about error. Tuning used other recordings: one of the blurred
PuzzleBoard kind and one of the ChArUco with insets.

| Class | Square, px | Images |
|---|---|---|
| ChArUco 87, 43, 22, 11 px | as named | sharp, high contrast; one board at full size and reduced to 1/2, 1/4, 1/8 |
| ChArUco with insets | 25–40 | sharp, small images; white squares printed inside the black ones |
| PuzzleBoard | 11–20 | sharp, small images |
| Blurred ChArUco | 40–80 | sharp to defocused in one frame; 66% of the corners have blur σ above 2 px |
| Blurred PuzzleBoard | 20–40 | the same, 60% |

## Presets

Recall in % and false corners per 100 for `balanced()`. For the others the difference in recall, in points, and in false
corners where it exceeds 1 per 100. The last rows count detections per ring image.

| Class | balanced: recall | false | fast | thorough | radon |
|---|--:|--:|---|---|---|
| ChArUco 87 px | 99.7 | 0.2 | −0.6 [−0.8, −0.5] | −1.6 [−2.3, −0.8]; false +1.1 [0.7, 1.6]† | −41.6 [−48.5, −34.0] |
| ChArUco 43 px | 99.4 | 0.1 | −18.5 [−23.5, −13.2] | +0.6 [0.4, 0.8]† | −19.5 [−25.4, −13.4] |
| ChArUco 22 px | 81.7 | 3.0 | −76.5 [−82.2, −71.0]; false −3.0 [−4.5, −1.5] | +18.1 [12.8, 23.0]; false −2.6 [−3.9, −1.3] | +15.7 [10.9, 20.1]; false −1.2 [−2.5, 0.1] |
| ChArUco 11 px | 2.8 | 3.8 | 0.0 | +77.4 [71.5, 83.7]; false +4.7 [2.8, 6.6] | +95.7 [94.1, 97.3]; false +6.4 [4.6, 8.3] |
| ChArUco with insets | 93.7 | 0.2 | −65.8 [−70.2, −61.3] | +6.3 [3.6, 9.7]†; false +1.9 [1.3, 2.6] | −8.3 [−11.7, −4.2]†; false +9.2 [7.5, 10.9] |
| PuzzleBoard | 98.0 | 0.2 | −3.7 [−4.2, −3.3] | +2.0 [1.5, 2.7]†; false +1.6 [1.4, 1.9]† | −17.4 [−19.3, −15.4]†; false +19.8 [14.1, 25.7] |
| Blurred ChArUco | 73.0 | 0.1 | −18.1 [−25.7, −9.9] | −12.5 [−15.1, −10.5]; false +1.6 [1.0, 2.1] | −53.7 [−54.3, −53.1]† |
| Blurred PuzzleBoard | 82.5 | 0.1 | −1.7 [−2.1, −1.3] | −15.5 [−17.3, −14.0] | −62.4 [−64.3, −60.2]; false +1.1 [0.9, 1.4] |
| Rings, blurred images | | 47 | 14 | 46 | 42 |
| Rings, small sharp images | | 403 | 7 | 117 | 247 |
| Rings, large images at full, 1/2, 1/4 size | | 1.2, 0.6, 2.5 | 0, 0.1, 0.1 | 622, 25, 13 | 94, 30, 157 |

`radon_multiscale()` finds as much as `radon()` or up to 3.4 points less, with fewer false corners.

Error of `balanced()` in px, and the change on corners both find; run time on one thread relative to `balanced()`. At 87 px
the reference is not independent enough to judge the error; empty times were not measured.

| | ChArUco 87 | 43 | 22 | 11 px | ChArUco, insets | PuzzleBoard | Blurred ChArUco | Blurred PuzzleBoard |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| error, balanced, px | | 0.025 | 0.091 | 0.41 | 0.050 | 0.058 | 0.064 | 0.048 |
| thorough, % | | −8 [−12, −4] | −85 [−86, −82] | −52 [−58, −45]† | −28 [−33, −24]† | −37 [−42, −32]† | +45 [37, 51] | −12 [−15, −10]† |
| radon, % | | −8 [−12, −4] | −85 [−86, −82] | −53 [−59, −46]† | −23 [−26, −20]† | −37 [−44, −31]† | −15 [−17, −14] | −13 [−14, −12] |
| time, fast | 0.79 | 0.76 | 0.24 ‡ | 0.99 | | 1.37 | | 1.19 |
| time, thorough | 7.4 | 3.5 | 2.7 | 7.8 | | 1.8 | | 3.1 |
| time, thorough, factor 4 | 28.6 | 12.4 | 4.7 | 13.2 | | 5.4 | | 10.1 |
| time, radon | 26.7 | 11.7 | 7.8 | 13.9 | | 7.5 | | 8.9 |

‡ Says nothing about speed: `fast()` finds only 5% of the corners here.

`fast()` has the error of `balanced()` to within 1%. The others differ from it mainly because they refine in a window of
radius 2, not 3; see [below](#refiner-and-radius). On the blurred ChArUco, `radon()` is compared on the few sharp corners it
finds. `fast()` saves time on large images and costs some on small ones with many corners.

## Upscaling

Recall of `thorough()` with other factors, in points. It uses factor 2.

| Class | 2 against none | 3 against 2 | 4 against 2 | false per 100, 4 against 2 |
|---|---|---|---|---|
| ChArUco 87 px | −1.7 [−2.4, −0.9] | −11.4 [−14.9, −7.8] | −18.3 [−23.2, −13.2] | +21.4 [13.3, 29.8] |
| ChArUco 43 px | +0.2 [0.1, 0.3]† | −0.1 [−0.1, 0.0] | −0.8 [−1.1, −0.4]† | +0.3 [0.1, 0.5] |
| ChArUco 22 px | +17.4 [12.2, 22.4] | +0.1 [0.0, 0.2]† | +0.1 [0.0, 0.2]† | −0.3 [−0.6, 0.0] |
| ChArUco 11 px | +76.2 [70.4, 82.5] | +15.9 [10.7, 21.2] | +18.5 [13.1, 23.6] | −7.6 [−9.4, −5.7] |
| ChArUco with insets | +5.6 [2.9, 8.9]† | −0.1 [−0.1, 0.0] | −0.4 [−0.6, −0.1] | +168 [127, 214] |
| PuzzleBoard | +0.8 [0.5, 1.3]† | 0.0 | −0.1 [−0.1, 0.0] | +20.2 [18.3, 22.3] |
| Blurred ChArUco | −22.1 [−26.3, −18.8] | −18.3 [−19.0, −17.6] | −28.2 [−29.2, −27.1] | +1.0 [0.0, 2.0] |
| Blurred PuzzleBoard | −26.0 [−29.4, −23.1] | −20.7 [−21.7, −19.5] | −31.7 [−33.4, −29.6] | 0.0† |

A larger factor shrinks the ring in the scene. That lets it fit beside a small marker, and makes it blind to blurred
corners.

## Threshold

`balanced()` with a lower ChESS threshold, against its 60:

| Class | recall, 45 | recall, 30 | false corners, 30 |
|---|---|---|---|
| Blurred ChArUco | +4.3 [3.7, 5.1] | +8.8 [7.5, 10.4] | +2.2 per 100 [1.3, 3.2]† |
| Blurred PuzzleBoard | +4.9 [4.3, 5.7] | +9.4 [8.1, 11.0] | +0.3 per 100 [0.2, 0.4] |
| All sharp classes | at most +0.1 | at most +0.1 | at most +0.5 per 100 |
| Rings: blurred / large images | | | 47 to 92 / 1.2 to 70 per image |

## Refiner and radius

Change of the error; negative is better. A radius of 2 means a window of 5×5 pixels.

| Class | Saddle point against center of mass | `balanced()`, radius 3 to 2 | `fast()`, 3 to 2 | `thorough()`, 2 to 1 |
|---|---|---|---|---|
| ChArUco 43 px | −78% [−80, −76] | +4% [−3, 11] | +8% [1, 15]† | +15% [13, 17] |
| ChArUco 22 px | −93% [−94, −92]† | −83% [−85, −80]† | −84% [−87, −79] | −44% [−57, −17]† |
| ChArUco 11 px | −37% [−47, −27] | −56% [−63, −49] | −56% [−63, −49] | −78% [−83, −73]† |
| ChArUco with insets | −71% [−73, −69] | −29% [−34, −25]† | −30% [−33, −26] | +25% [12, 39] |
| PuzzleBoard | −79% [−82, −76] | −36% [−40, −31]† | −35% [−40, −31]† | +2% [−1, 5] |
| Blurred ChArUco | +5% [−5, 13] | **+45% [37, 51]** | **+48% [41, 52]** | +62% [56, 71]† |
| Blurred PuzzleBoard | −46% [−50, −42] | −12% [−15, −10]† | −12% [−14, −10]† | +34% [27, 40]† |

On the two blurred classes radius 2 instead of 3 also costs `balanced()` 1.0 and 1.4 points of recall and `fast()` 0.7
and 1.6; `balanced()` then returns 30 instead of 47 and 203 instead of 403† corners per ring image. At 11 px the gain
rests on the 3% of corners that these presets find. Radius 1 wins below about 18 px on the short side of a ChArUco
square.

These photographs have little noise. **Synthetic** chessboards show what radius 2 costs `balanced()` on faint and
blurred images. Squares of 14 px and more, blur σ 0.7 px where none is named:

| Synthetic images | Recall, radius 3 and 2 | Error, px, radius 3 and 2 |
|---|---|---|
| Sharp, contrast 160 gray levels, noise σ 2 | 100%, 100% | 0.014, 0.014 |
| Blur σ 2.5 px, contrast 160, noise σ 3 | 100%, 100% | 0.039, 0.061 |
| Contrast 40, noise σ 5 | 99.6%, 97.3% | 0.134, 0.138 |
| Contrast 30, noise σ 5 | 98.5%, 93.7% | 0.177, 0.183 |
| Contrast 20, noise σ 5 | 76%, 67% | 0.257, 0.265 |

On plain sharp boards both radii are equally accurate. So the gain on the sharp photographs comes from what lies next to
the corner: markers, dots, or the next squares. A window of 7×7 pixels reaches it, one of 5×5 less so.

Source of the synthetic table: `cargo run --release -p chess-corners --example levels_report -- --accuracy-only`, once as
it is and once with the radius of `balanced()` set to 2 in `crates/chess-corners/src/config/detection.rs`.

## Pyramid

Three filters were tried in place of the 2×2 mean. Recall of `fast()` in its best and its worst class: +0.8 [0.4, 1.2]
and −1.1 [−1.6, −0.6] with [1 3 3 1]/8; +0.5† and −0.5 [−0.9, −0.2] with a Lanczos filter of 8 taps; +1.8 [1.0, 2.8]†
and −0.9 [−1.2, −0.7] with a Kaiser filter of 32. None moves a corner that both find. In copies reduced to 1/5 and 1/6,
which the rule did not include, the Lanczos filter gives `radon_multiscale()` 4.5 [3.2, 5.9] and 9.8 [6.5, 13.3] points.

A third level costs `fast()` 73 [67, 79] points at 43 px and 25 [12, 40] on the blurred ChArUco. With `min_size` 64 it
gains 33 [30, 37] on the ChArUco with insets, and is still 32 below `balanced()`.

## Radon against ChESS

`thorough()` finds more than `radon()` in seven of the eight classes. The eighth, sharp ChArUco of 11 px, needs factor 4
and radius 1. Against `radon()` with radius 1 that gives the same recall (98.9 and 98.8%; Radon −0.2 [−0.5, 0.2]),
errors of 0.037 and 0.041 px (Radon +13% [7, 19]) and 1.4 and 16 false corners per 100. But it returns 123 corners per
100 inside markers, Radon 44; at 15 px both return 75.

No image was both small and evenly blurred. So Gaussian blur, and noise of 2–3 gray levels, were added to reduced
images. Recall in %, and the difference to `radon()` with radius 1 in points; ChESS is `thorough()` with the settings
named:

| Images; ChESS settings | Radon, ChESS, difference at a blur σ of … px |
|---|---|
| ChArUco 11 px; factor 4, radius 1 | **0.5**: 97.6, 94.6, −3.0 [−4.7, −1.4]. **0.75**: 94.2, 87.4, −6.8 [−9.9, −3.8]. **1.0**: 89.6, 74.6, −15.0 [−19.2, −10.9] |
| The same board, 15 px | **0.5**: 98.4, 99.5, +1.2 [0.6, 1.7]. **1.0**: 95.0, 92.9, −2.1 [−3.4, −1.0]. **1.5**: 88.9, 70.9, −17.9 [−21.4, −14.5] |
| ChArUco with insets, 10 px; factor 4, radius 1 | **0.5**: 7.4, 98.8, +91.4 [87.8, 94.9] |
| The same board, 15 px | **1.0**: 53.6, 98.0, +44.4 [38.5, 50.9]. **1.5**: 10.7, 54.6, +43.9 [39.0, 48.6] |
| PuzzleBoard 8 px; no change | **0**: 82.8, 98.6, +15.9 [13.8, 17.7]†. **2.0**: 65.1, 77.5, +12.3 [9.9, 14.8] |
| PuzzleBoard 5 px; no change | **0**: 82.2, 59.9, −22.2 [−26.0, −18.3]. **1.0**: 74.4, 69.2, −5.3 [−7.6, −2.8] |
| PuzzleBoard 5 px; threshold 15, radius 1 | **0**: 82.2, 93.5, +11.4 [9.7, 13.1]. **2.0**: 32.9, 43.9, +11.0 [9.6, 12.4] |

- **Nothing replaces Radon** on evenly blurred ChArUco without insets: at 11 px from σ 0.5 on, at 15 px from σ 1. This
  rests on blur added to images of one board. The board with insets reverses it: Radon's threshold is a fraction of the
  strongest response in the frame, and there it rejects most corners.
- Rendered chessboards of 4 to 6 px with σ 2 to 2.5 px favour Radon too: at 5 px and σ 2, 98% against 82%. The
  photographed PuzzleBoards with added blur do not confirm it.
- Factor 4 with radius 1 is for **sharp ChArUco of about 8 to 14 px only**. Elsewhere it does harm: it adds false
  corners, loses blurred ones, or both.
- With real blur, in the blurred classes reduced to 1/2 and 1/3, Radon finds 7–13% of the corners with σ 1–2 px,
  `thorough()` 65–95%.

## Verdicts

*Rule*: the rule above. *Check*: a pass condition written for that setting beforehand. *Judgement*: decided for the
reason given, where the rule fails or does not fit. A verdict says what is to happen, not what a release already does.

| Setting | Verdict | Decided by | Reason |
|---|---|---|---|
| `upscale` 2 | keep | rule | +76 points at 11 px |
| `upscale` 3, 4 | keep | judgement, **against the rule** | +18.5 points at 11 px, but the tuning images lose 1.5†; they have no small squares |
| ChESS `threshold` | keep, default 60 | judgement, **against the rule** | recall is bought with false corners; only the user can weigh them |
| `RingOffsets::Broad` | deprecate | rule | +1.3 [1.0, 1.6] points on blurred ChArUco come with +2.0 false per 100; at strong blur, threshold 30 finds more in two of three sets |
| `min_cluster_size` for ChESS | constant 2 | rule | 1 adds 2.6 points and 2.7 false per 100 at 22 px. In calib-targets, whose local search sets 1, a separate check found the same labels and positions with 2, so nobody needs 1 |
| `nms_radius`, `merge_radius`, pyramid `levels`, `min_size`, `refinement_radius` | constants 2, 3, 2, 128, 3 | rule | no other value wins |
| Saddle-point refiner | keep, on | rule | error −71% and −78% |
| Its `radius` | keep; default stays 3 in `fast()` and `balanced()` | judgement, **against the rule** | 2 gains only where markers, dots or small squares lie next to the corner, and loses faint and blurred corners; a default has to hold up on images nobody has looked at |
| `max_offset`, `det_margin`, `min_abs_det`, center-of-mass `radius`; Radon's `min_cluster_size` | constants | check | no other value passes, each tried at the preset's own `radius` |
| `on_refiner_reject` | keep | judgement, **against the study** | kept corners are poor (0.3–0.8 px), but `thorough()` loses 13 points at 11 px without them, and downstream code uses it |
| `RingFit`, `DiskFit` | keep both | judgement | median axis error 1.2° against 0.3° when sharp; from blur σ 2 px on, `DiskFit` has 2–4 times as many axes off by more than 10°, at 2–5 times the total time |
| `fast()` and the pyramid | keep, with the 2×2 mean | judgement; filter: rule | never more recall than `balanced()`, but faster on large images; no filter passes |
| Radon detector and both presets | deprecate, then remove | the project owner, knowing the losses above; not the rule | ChESS matches or beats it in every class as photographed, at 11 px with factor 4 and radius 1 |

## What a calibration residual can tell

The residual of a calibration is not the error of the localizer. On the 87 px ChArUco set it was split into lens (a
smooth function of the image), board (a shift of each corner, common to all views) and remainder. The saddle point's
0.354 px RMS per point split into 0.190 px lens, 0.265 px board and 0.099 px remainder.

- Lens and board, about 90% of that variance, are the same for all localizers. Only the remainder differs: 0.099 px for
  the saddle point, 0.104 for `cv2.cornerSubPix` (11×11), 0.116 for Radon's peak and 0.168 for center of mass. With
  blurred corners included it is 0.124 for the saddle point, 0.166 for center of mass and 0.232 for `cornerSubPix`.
- About 0.06 px per axis is common to all corners of a view. No model of a single corner can describe it.
- **The saddle point's own error is at most 0.030 px per axis**: it differs from `cornerSubPix` by 0.042 px per point,
  if their errors are not anti-correlated.
- The stage that moved the board repeats to about 0.1 mm, or 7 px, so its settings cannot serve as truth.

Source: `detect.py`, `calibrate.py` and `analyze.py` in `tools/refiner_robustness/real_validation`. The split between
lens and board depends on the functions chosen for them, the remainder does not.

## Limits

- Few boards and cameras, fewer than 30 poses per class. One ChArUco board supplies four of the eight classes, and its
  reduced images are sharper and cleaner than those of a camera that sees squares so small.
- Preset comparisons on judging images had been seen before the measures were made final. Not planned beforehand: Radon
  against factors 3 and 4, factor 4 with radius 1, all added blur and noise, the blurred classes at 1/2 and 1/3, and the
  pyramid at 1/5 and 1/6.
- Hundreds of pairs were compared. No verdict rests on a single interval that nearly touches zero.
- An error at full size shares its pixels with the reference, so noise that moves both is invisible.
- With default settings, calib-targets labels no corner of the 11 px ChArUco with any detector.
