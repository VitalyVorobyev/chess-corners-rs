# Decisions

Decisions in force, and ideas that were tried and rejected. Read the matching
group before you propose a change. Each entry says why and what would reopen it.
When a decision changes, edit its entry. Old task IDs are in brackets, because
code comments and [`reference/`](reference/) use them.

σ̂₀² is the mean squared error divided by the predicted variance: 1 is calibrated,
above 1 is overconfident.

## API

### A public core type is stable; there is no "unstable" namespace
`chess_corners_core::unstable` once held `ChessParams`, while stable functions at
the crate root required it. The stable API could not be called without an unstable
type. Export a type from the root, or make it `pub(crate)`. [DEBT-01, DEBT-02]

### `DenseDetector` and `CornerRefiner` are sealed
Their methods can then change in a minor release, as `localize_peaks` did in 2.2.
Refiners dispatch through the `Refiner` enum.
Reopens if a user needs a refiner of their own. [API-06]

### Refinement is one optional stage, not a list of all localizers
Each detector keeps the localizer that reads its own response map, inside its
strategy config. `DetectorConfig::refiner` holds image refiners only.
Rejected: one enum with `CenterOfMass` and `PeakFit` too. Half of its variants would
be invalid for either detector. `ImageRefiner` stays an enum with a single variant,
so that a second refiner is not a breaking change. [UQ-19]

### A level is a constructor and nothing remembers it
`fast()`, `balanced()` and `thorough()` return ordinary configs. A stored level could
contradict the fields next to it.
Rejected: an automatic picker. The right level depends on the square size in pixels
and on the marker gap of ChArUco boards, which are unknown before detection.
Evidence: the limits in [book §2.1](../book/src/part-02-using-the-detector.md#21-choosing-a-level).

### A corner has one score
`contrast` and `fit_rms` were removed from `CornerDescriptor`: three scores that must
not be compared with each other invite misuse. New evidence about a detection goes to
`chess_corners::diagnostics`, which promises less stability. [API-01]

### Unknown config keys are errors at every level
A 1.x `refiner` key inside `strategy` was silently ignored by the npm package.
Consequences: every config struct has `deny_unknown_fields`; `fromJson` parses with
`serde_json`, because `serde-wasm-bindgen` ignores that attribute (+26 KB gzip); the
CLI nests the detector under `"detector"`, because serde's `flatten` does not work
with it. [API-12]

### Cargo features never change results
Behaviour is runtime config; features choose speed, integrations and logging. This
lets a test compare feature sets bit for bit.

### Output order comes from the construction, not from a final sort
Parallel stages collect in input order, so corners come in scan order, or in seed
order under a pyramid. A sort would change the order for every user. Do not replace an
ordered `collect()` with a channel or a reduction. `tests/determinism.rs` guards it.

### `chess-corners-core` needs `std`
The `std` feature is reserved and changes nothing. Do not advertise `no_std`.

## Algorithms

### SaddlePoint, re-centred until it converges, is the default refiner
A single quadratic fit is pulled toward its window centre by 0.12 px RMS on sharp
corners. Re-centring removes it (≤ 0.004 px, axis-aligned). It has the lowest error in 18
of 19 synthetic conditions and on all four real sets. The exception is strong shading
(±15% over 5 squares), where Radon's peak fit is better: 0.073 against 0.103 px.
Evidence: [refiner-robustness](reference/refiner-robustness.md),
[refiner-accuracy](reference/refiner-accuracy.md). [UQ-07, UQ-22, UQ-23]

### The default ChESS threshold is 60; `thorough()` and `chess()` keep 30
At 30, `balanced()` returned 80 corners on `mid.png`, which has 77. The three extras are
paper and board-edge texture with a response of at most 56; the true corners start at
434. At 60 it returns the 77 under four gray conversions, and 45% fewer corners on texture.
The cost is faint corners. At noise σ 5, recall falls from 99% to 98% at a contrast of 30
gray levels and from 93% to 73% at 20. Blur adds to the loss. At a contrast of 40 recall falls
from 97.6% to 96.0% at blur σ 1.5 px (94% to 89% on 7 px squares) and from 76% to 54% at
σ 2.5 px. At full contrast and σ 2.5 px, 8 px squares fall from 88.2% to 86.6%. On `small.png`
117 of the 120 scored corners become 110, and 12 of the 28 corners too blurred to score become 5.
On the real stereo ChArUco set recall changes by at most 0.1 points.
`thorough()` stays at 30 because it exists for small and faint corners: at 60 it loses 4% of
the corners on that set at 87 px squares, and 27 of 109 on `small.png`. It therefore returns
85 on `mid.png`; seven extras are caption letters with responses up to 180, which no safe
threshold removes. `chess()` stays at 30 as the 2.1 default.
Reopens if users lose corners on dim images, or with a threshold that follows the image's
noise or contrast.
Evidence: `levels_on_the_test_images` in `tests/level_contract.rs`, and `levels_report`.

### The detector may run on an upscaled copy; the refiner never does
Fitting the input's own pixels lowered the error at 2× and blur σ 1.5 from 0.060 to
0.035 px, and raised recall on low contrast from .943 to .999. Interpolated pixels have
correlated noise, so a corner localized on the copy gets no covariance. [ALGO-03]

### Pyramid seeds skip the image refiner
A seed only places a search window. When the refiner rejected a seed, the corner was
lost. This fix and the centring of the window on the projected seed raised three-level
recall on 6–10 px squares from .06 to .30. [ALGO-03]

### `KeepCenterOfMass` keeps noise peaks; the threshold removes them
At threshold 15, calib-targets-rs gives some noise peaks a grid label. On 384 simulated
boards (blur up to 3 px, noise σ up to 10) every labelled corner more than 3 px off was
such a peak, never a misplaced true corner. Their number:

| | 2.1 | 2.2 | no-saddle peaks dropped | threshold 60 |
|---|---|---|---|---|
| no refiner | 86 | 86 | 86 | 7 |
| SaddlePoint | 61 | 77 | 46 | 7 |
| `upscale` 2 | 232 | 233 | 233 | 32 |
| `upscale` 2, SaddlePoint | 241 | 228 | 245 | 32 |

2.2 moved non-converged peaks to the center of mass, where a grid accepts them as often
as without a refiner. Dropping peaks without a saddle does not help under `upscale`, where
most noise converges; a mark on fallback corners would miss 63% there. Threshold 60 loses no
true corner without `upscale`; with it, 0.7%, all at blur σ above 2 px, yet the grids label
98% of the corners instead of 81%. [#161]

### A Radon peak must be a saddle in the image
Without the test, sharp boards near 45° give peaks beside edges with a third of a real
corner's response. A curvature ratio of 0.2 separates them (corners ≥ 0.66, edges
≤ 0.14). The price is recall on sheared 4–6 px squares at blur σ ≥ 1.5: .63 → .09 in the
worst case. False corners cost users more than missed ones. [UQ-20]

### The Radon threshold is a fraction of the frame's strongest response
It is the stage that drops blurred corners. The rays reach 2 input px, so the response falls
to 0.31 of a sharp corner's at blur σ 1 px, 0.11 at σ 1.5 and 0.03 at σ 2.5, and with the
square of the contrast. One sharp corner in the frame removes everything below 0.28. On the
real ChArUco set at 87 px squares the lost corners (41%) are below the threshold; 55% of them
have no response peak within 1 px either, so no threshold returns those. Evenly blurred or dim
frames are not affected, and at 22 and 11 px the real recall is 98 and 99%.
Rejected, on 320 synthetic conditions in Radon's range (ChArUco 10–20 px, chessboards
4–8 px; blur σ 0–2.5, noise σ 0–10, uneven light, uneven blur, texture beside the board). The
rule asked for 5 points more recall where it is below 90%, no condition with more false
corners, and no other loss above 0.5 points:
- The strongest response of a neighbourhood as reference: +16 to +18 points, but more
  false corners in 230 or more conditions, up to 5 per board corner beside texture.
- The same with tests for point symmetry and for the residual of the quadratic fit: +7.4
  points and 36% fewer false corners overall, but 16 conditions get more, 6 of the 68 good
  conditions lose more than 0.5 points (up to 7.7), and the real set at 11 px loses 0.8. The
  strictest variant gains 3.7 points.
- `ray_radius` 8: real recall at 87 px rises from 59 to 75%, and falls from 99 to 44% at 11 px.
ChESS finds the corners of larger squares faster. Reopens if users need Radon on small ChArUco
squares in uneven light, where a threshold of 0.14 is the present answer. [UQ-33]

### `radon_multiscale` has two levels
At quarter resolution a peak can lie farther from its corner than the search window
reaches. Three levels matched 4 of 72 corners on `small.png`, two levels 61. [UQ-21]

### `fit_std_error` stays: it rejects false corners
It is a score, not a 1σ. It does not predict the angle error (Spearman about .03 on real
images), which is mostly fit bias (up to 2° without noise) that no value from one corner can
see; noise propagation and fitted floors were tried too. But calib-targets-rs gates on it at
15°. Without the gate, it labelled 33 false corners on the outer board edge of the DS8 set and
lost 3 of 80 synthetic ChArUco boards. Correct corners stay below 12.6° on 12 real sets; those
false ones score 14–18°. They are the worst of their kind: over all 64 junctions on the outer
edge that `balanced` finds on DS8, kuka_1 and stereo, the median is 10.6° with RingFit, and 81%
pass the gate, which so catches the worst fifth. None of the 30 658 correct corners there exceeds
8°, and every junction does; a lower gate was not tried in calib-targets-rs.
The scale depends on the method. DiskFit passes every junction at 15°, and at 3° none of the
junctions and all of the correct corners (4.8% rejected on a hard synthetic set). A change of
scale breaks the gate.
Rejected as replacements, each because it failed on some set: the response, the response
relative to the frame, and the angle between the axes.
Evidence for the calibration: [orientation-sigma](reference/orientation-sigma.md). [UQ-06]

### RingFit is the default orientation, DiskFit the accurate one
RingFit to find a board, DiskFit when the angles themselves are used. Overexposed squares and
print gain shift every edge; on a ring of one radius that looks like a rotation. RingFit is
therefore 2.5–3.4° off on the real ChArUco set. DiskFit models both and has 0.4°, but it doubles
the frame time (3.8 → 8.0 ms with 584 corners) and leaves more corners far off on squares below
about 15 px with strong blur, so it failed a rule fixed in advance for a new default.
Rejected: a fit on one small disk (still +26% per frame), and a cap on the number of corners
that get DiskFit, which made a corner's angle depend on the others.
Reopens if DiskFit gets below 2.5 µs per corner, or if a user of the default needs angles
better than 3°. Evidence: [axis accuracy](reference/orientation-sigma.md#axis-accuracy-uq-47). [UQ-47]

### The position covariance goes in 3.0
Deprecated in 2.3 with the noise estimate that serves it. Until 3.0 both work and are off by
default. Measured with held-out reprojection residuals (5 folds over the views) on five real
sets, with the default saddle point:

- It does not rank corners: Spearman −.005, .043, .024 and .036 on four public sets, .154 on the
  private ChArUco set that its floors were fitted on. Edge blur over contrast does better on average.
- σ has almost no spread: 97–99% of the variance is the constant floor of 0.053 px. That constant
  alone does as well: against full held-out reprojection residuals, σ̂₀ is 1.81–5.36 for the
  reported σ and 1.82–5.49 for the constant. Both are above 1 because those residuals also hold
  target, lens and per-view error.
- Center of mass ranks the wrong way on four of the five sets [#136]. Its model assumes that the
  centroid follows the corner with gain 1; real gains are .72–.91.
- Weighting a calibration by it brought no gain, here [UQ-38] or in calibration-rs. In
  calib-targets-rs, switching it on changes no detection on 517 images.

Rejected repairs: a floor proportional to the edge width, which did not transfer to other
cameras; noise plus a constant floor [UQ-36]; floors refitted across cameras [UQ-37, UQ-44].
What a user needs is one constant: the localization error of the saddle point, about 0.05 px per
axis. With per-view and target error removed as well (exploratory, not the rule fixed beforehand),
σ̂₀ on all five sets is .69–1.40 for the constant and .68–1.35 for the reported σ. Image noise
moves a corner by .001–.01 px at the noise of these sets (0.14–1.9 gray levels, high contrast).
The scale of reprojection residuals comes from the user's own fit, not from this constant.
Reopens only for a real rig with a noise σ above about 7 gray levels.
Evidence: [held-out test on five sets](reference/uncertainty-model.md#held-out-test-on-five-real-sets).

### Accuracy tests need boards blurred before pixel sampling
Blurring a finished rendering keeps the aliasing of its sharp edges. That aliasing is a
7–35 mpx error at rotations of 2–8° which no estimator can remove, and it was once
mistaken for a refiner bias. Use `optical_chessboard` from `chess-corners-testutil`.
Evidence: [rotated boards](reference/refiner-accuracy.md#rotated-boards-and-image-formation). [UQ-15]

## Performance

### Stable Rust is the baseline; `std::simd` is the only explicit SIMD
`wide` ran at half the speed of the nightly path on NEON. `pulp` cannot express the
pyramid's rounding shift bit for bit. Since then the plain ChESS loops vectorize by
themselves and beat the nightly kernel on Apple Silicon, so a SIMD crate would have to
beat those. PERF-21 decides whether the nightly kernel stays. [PERF-11, PERF-20]

### The pyramid has one kernel, the 2×2 box
`L` levels are one 2^L × 2^L area average, apart from rounding. The box does alias: a pattern at
3/8 cycle per pixel folds to 1/8 with 0.38 of its amplitude (−8 dB). That does not limit detection,
because a coarse corner only places a search window and the position comes from the input image.
Rejected: a kernel option with wider filters. General resampling crates have them, but
even with a box filter they take 12–59× the run time here. Reopens with an image where
aliasing adds or loses corners at a coarse level.

### The pyramid keeps its threads and loses its explicit SIMD
The rule, fixed before measuring: a path stays only if it beats the plain loop by more than 10% at
1920×1080 or 4032×3024 on aarch64 or x86-64. `std::simd`, which gathered lane by lane, was 7–16×
slower everywhere. `rayon` gains 18–31% at 4032×3024 on x86-64. On smaller levels it ranges from
about 13% faster to several times slower, depending on the machine, so only levels from a million
pixels use it. The `simd` feature stays as a no-op until 3.0.
Evidence: [performance](performance.md#findings-that-still-hold).

### The Radon response keeps its summed-area tables
Summing each ray directly can gain at most the time the tables take: 9–11% of a
single-threaded `radon()` frame on the test images, below the 15% set in advance
(11–19% with `rayon`). Reopens where memory is short: the tables are 32 of the 41 bytes
the Radon buffers hold per working pixel (78%). [RADON-05]

### Published wheels are built without `rayon`
The single-threaded kernel became about 10× faster, so the old gain no longer holds.
Reopens when whole frames are measured with and without `rayon`.

### The bench gate reports and does not block
Shared runners differ by up to 13% on identical code; the budget is 2%. Reopens with a
dedicated runner. [PERF-08]

## Bindings

### C and C++ use a plain C ABI, not `cxx`
A library, a header and a CMake config fit vcpkg and serve other languages too. `cxx`
would ship its own runtime and compile C++ inside the Rust build. Ergonomics live in the
hand-written `chess_corners.hpp`.

### `cc_config` is a flat struct without reserved padding
Every layout change bumps `cc_abi_version`, and the C++ header checks it on each call.
Tags are `uint32_t`, because an unknown Rust enum value would be undefined behaviour.
Zero means "off" for uncertainty, so zeroed memory is safe there.

### Python config classes are native PyO3 types in a private module
Users import `chess_corners`; `chess_corners._native` may change. Both alternatives
shipped once: mirroring Rust's internal structs leaked their layout, and Python
dataclasses with JSON across the boundary duplicated the validation. `test_stub_parity.py`
keeps the type stub equal to the runtime.

### Config wrappers are written by hand in each binding
Most of the duplication comes from PyO3 and wasm-bindgen themselves; a generator would
cost more than it saves. Reopens if config changes keep missing a binding. [DEBT-06]

### A binding does not translate an unknown Rust variant into another one
A silent default makes a wrong setting look valid. Python raises. C traps for the newer
tags, but strategy, ring, peak fit, orientation and upscale still fall back, and so do
the WASM getters. Do not add fallbacks. [UQ-42]

## Research that said no

### ML refiner
151 µs per corner against 0.18 µs for SaddlePoint. Error 0.64–0.90 px on boards rotated
by 0.3 rad, against at most 0.057 px. It won one condition of 16 (noise σ 12), by
0.007 px. A new attempt has to beat SaddlePoint on rotated boards first. [ML-04]

### Förstner refiner
Less accurate than SaddlePoint in 18 of 19 conditions and on every real set. Re-centring
removes 75% of its bias, but leaves 6× SaddlePoint's and fails to converge at blur σ 2.
The gradient model is the limit, not the window. [UQ-23, UQ-46]

### Cubic re-centring for SaddlePoint
Bilinear re-centring leaves an error of 5–9 mpx at radius 2 and 2–5 mpx at radius 3 on
boards rotated 30–45° under a lens blur of σ 0.5–1. A 4-point Lagrange resampler removes
most of it, but not of the total error: that falls by 26% at noise σ 1 and 8% at σ 2 with
radius 2, by 12% and 2% with radius 3 (the rule asked for 20% in all four). Sharp boards
at 30° get worse by 75% (radius 2) and 13% (radius 3) at noise σ 1. The prototype also
took 2.5× the time per corner. Reopens if a real rig shows corner scatter below 0.01 px,
where this error would matter.
Evidence: [refiner-accuracy](reference/refiner-accuracy.md#cubic-re-centring-rejected). [UQ-16]

### X-corner response for low resolution
On 3–8 px chessboard squares ChESS (upscaled 2× below 6 px) matches or beats its recall
with a fraction of the error. On ChArUco it beats default Radon within 1 px, but not
upscaled Radon within 0.5 px. It also needs the square size in advance.
Evidence: [detector-comparison](reference/detector-comparison.md#x-corner-response-evaluated-not-adopted). [ALGO-02]

### Asymmetry term for uneven illumination
Fits a brightness ramp to the patch and adds the implied bias to the covariance. It fixes
strong shading on synthetic boards (σ̂₀² 1.7–2.6 → 0.4–0.5). On the real set it ranked
errors worse (Spearman −0.05 to −0.15), and weighting by it raised the error by up to 2%.
As a position correction it was worse on three of four real sets. The spread between
several window radii cannot see shading at all. Reopens with real shaded images.
Evidence: [uncertainty-model](reference/uncertainty-model.md). [UQ-26, UQ-27]

### Noise estimate for demosaiced and JPEG images
4×4 windows do not contain the frequency band that matters to the refiner. A coarser
estimator reads board structure as noise, 5–100× too high. Callers pass
`NoiseLevel::Known`. It also reads up to twice too high on dense, sharp, rotated boards
with strong noise, which is the safe direction.
Evidence: [refiner-robustness](reference/refiner-robustness.md#noise-estimate-on-correlated-noise-uq-25). [UQ-13, UQ-25]

### Choosing the refiner or its window per corner
One image refiner is left and the level sets its window; users with sharp ChArUco
squares below about 20 px set radius 1
([book §2.1.2](../book/src/part-02-using-the-detector.md#212-charuco-boards-need-larger-squares)).

- **The failure.** On 11 px squares the radius-2 window holds marker bits. The fitted
  gradient then barely changes when the window moves (slope 3 instead of 18), so the bits'
  small asymmetry moves the fixed point by 0.4 px. On a plain board the slope falls with the
  radius too, but the extra pixels more than make up for it.
- **The cue that sees it.** The position scatter that pixel noise causes, `‖G⁻¹‖²/Σx²` with
  `G` that slope: a larger window has the smaller one on plain corners and the larger one
  where a marker enters. Taking radius 1 when it wins by 1.25 in σ cut the error on the real
  set at 11–14 px by 54% (`thorough`) and 60% (`radon`), made no chessboard condition more than
  0.4% worse, and cost 4% of a `balanced` frame.
- **Why it was not adopted.** The rule, fixed before the first run, also asked for 20% on
  synthetic squares of 10–16 px at blur σ 0–2.5: 19%, 16% and 15% (`thorough`, `radon`,
  `radon_multiscale`). It gained 33–57% up to σ 0.7 and at most 4% from σ 1.5, where the gap
  is no longer resolved; those boards hold most of the remaining error. Falling back to the
  detector's own position there does not help: it is as far off.
- **Cues that do not work.** Edge width saturates with blur. Residual and point asymmetry
  overlap with plain corners.

Reopens with a reason to score sharp and blurred boards apart, or a user who cannot set
the radius. [ALGO-01, ALGO-04]
