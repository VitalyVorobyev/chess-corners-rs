# Detector evidence

Measurements behind the thresholds of ChESS and Radon and the detectors that were not
adopted. The decisions are in [`DECISIONS.md`](../DECISIONS.md);
[the book](../../book/src/part-02-using-the-detector.md#21-which-config-do-i-need) says which
detector to use.

## ChESS threshold

Threshold 60 instead of 30, `balanced()`:

| Data | At 30 | At 60 |
|---|---|---|
| `mid.png`, 77 corners | 80 returned; the three extras have a response of at most 56 | 77 returned, under four gray conversions; true corners start at 434 |
| `small.png`, 120 scored corners | 117 found | 110 found |
| `small.png`, 28 corners too blurred to score | 12 returned | 5 returned |
| Texture | | 45% fewer corners |
| Recall, noise σ 5, contrast 30 / 20 gray levels | 99% / 93% | 98% / 73% |
| Recall, contrast 40, blur σ 1.5 / 2.5 px | 97.6% / 76% | 96.0% / 54% |
| Recall, contrast 40, blur σ 1.5 px, 7 px squares | 94% | 89% |
| Recall, full contrast, blur σ 2.5 px, 8 px squares | 88.2% | 86.6% |
| Real stereo ChArUco set | | recall changes by at most 0.1 points |

`thorough()` at 60 would lose 4% of the corners of the real set at 87 px squares, and 27 of 109
on `small.png`. At 30 it returns 85 corners on `mid.png`; seven extras are caption letters with
responses up to 180, which no safe threshold removes.

Repeat with `levels_on_the_test_images` in `tests/level_contract.rs` and `levels_report`.

## Noise peaks kept by `KeepCenterOfMass`

calib-targets-rs runs at threshold 15 and gives some noise peaks a grid label. On 384 simulated
boards (blur up to 3 px, noise σ up to 10) every labelled corner more than 3 px off was such a
peak, never a misplaced true corner. Their number:

| | 2.1 | 2.2 | no-saddle peaks dropped | threshold 60 |
|---|---|---|---|---|
| no refiner | 86 | 86 | 86 | 7 |
| SaddlePoint | 61 | 77 | 46 | 7 |
| `upscale` 2 | 232 | 233 | 233 | 32 |
| `upscale` 2, SaddlePoint | 241 | 228 | 245 | 32 |

Most noise converges under `upscale`, so dropping the peaks without a saddle does not help
there; a mark on fallback corners would miss 63%. Threshold 60 loses no true corner without
`upscale`. With it, 0.7% are lost, all at blur σ above 2 px, yet the grids label 98% of the
corners instead of 81%.

## Radon threshold

The rays reach 2 input px, so the response falls to 0.31 of a sharp corner's at blur σ 1 px,
0.11 at σ 1.5 and 0.03 at σ 2.5, and with the square of the contrast. One sharp corner in the
frame removes everything below 0.28. On the real ChArUco set at 87 px squares 41% of the corners
are lost this way; 55% of them have no response peak within 1 px either, so no threshold returns
those. At 22 and 11 px the real recall is 98 and 99%.

Alternatives, on 320 synthetic conditions (ChArUco 10–20 px, chessboards 4–8 px; blur σ 0–2.5,
noise σ 0–10, uneven light, uneven blur, texture beside the board). The rule asked for 5 points
more recall where it is below 90%, no condition with more false corners, and no other loss above
0.5 points:

| Alternative | Gain in recall | Why rejected |
|---|---|---|
| Strongest response of a neighbourhood as reference | +16 to +18 points | more false corners in 230 or more conditions, up to 5 per board corner beside texture |
| The same, with tests for point symmetry and for the residual of the quadratic fit | +7.4 points, 36% fewer false corners overall | 16 conditions get more false corners, 6 of the 68 good ones lose more than 0.5 points (up to 7.7), the real set at 11 px loses 0.8 |
| Its strictest variant | 3.7 points | below 5 points |
| `ray_radius` 8 | real recall at 87 px from 59 to 75% | falls from 99 to 44% at 11 px |

## X-corner response, evaluated, not adopted

A 3×3 blur, a 16-sample circular X score at a radius of about half a square, a 2×2 average,
suppression and mean shift. Chessboards with squares of 3–8 px, lens blur σ 0.5–1.5, noise σ 0–5,
match within 1 px:

| Squares | X-corner | ChESS + SaddlePoint |
|---|---|---|
| 3–4 px | recall 49–95%, 4–33 false per frame, 0.33–0.62 px RMS | upscaled 2×: 88–100%, under 0.5 false, 0.06–0.09 px, same time |
| 5 px | no false corners on the board outline | upscaled 2×: 2–7 false per frame there; `threshold` ≈ 150 or 3× upscaling avoids them |
| 6–8 px | same recall | 0.03 px RMS, about a quarter of the time |

Real ChArUco frames reduced to squares of 4–6 px:

| | X-corner | default Radon | Radon, `upscale` 2 |
|---|---|---|---|
| Found within 1 px | 81–88% | 64–73% | |
| Found within 0.5 px | 67–76% | | 71–92% |
| Time against default Radon | 0.7× | 1 | about 3.7× |

Its RMS there is 1.6–1.9× Radon's (0.33–0.37 px). The radius has to match the square size: the
default of 3 has 15% recall on 3 px squares. To repeat the ChESS runs on 3 px squares, set
`merge_radius: 1.5`. The X-corner code is not in the repository.
