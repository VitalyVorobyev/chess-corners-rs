# Decisions

Decisions in force, and ideas that were tried and rejected. Read the matching
group before you propose a change. Each entry says why and what would reopen it.
When a decision changes, edit its entry. Old task IDs are in brackets, because
code comments and [`reference/`](reference/) use them.

## API

### Core has a public path and one internal module
The root of `chess-corners-core` is stable: one function per stage and the types these take and
return. What the facade, tests and benches need besides is in `chess_corners_core::internal`, hidden and
without a promise, so the facade depends on `=X.Y.Z` of core.
An earlier module `unstable` held the detector's parameters while stable functions
required them. So no public signature may mention an internal type. [DEBT-01, DEBT-02]

### A user cannot supply a refiner
The trait `CornerRefiner` is internal, and refiners dispatch through the `Refiner` enum.
Reopens if a user needs a refiner of their own. [API-06]

### Refinement is one optional stage, not a list of all localizers
`DetectorConfig::refiner` holds image refiners only. The detector's own localizer, the center of
mass of its response map, has no setting.
Rejected: one enum with `CenterOfMass` too. `None` already means it. `ImageRefiner` stays an enum with a single variant,
so that a second refiner is not a breaking change. [UQ-19]

### A level is a constructor and nothing remembers it
`fast()`, `balanced()` and `thorough()` return ordinary configs. A stored level could
contradict the fields next to it.
Rejected: an automatic picker. The right level depends on the square size in pixels
and on the marker gap of ChArUco boards, which are unknown before detection.
Evidence: the limits in [the book](../book/src/using-the-detector.md#the-three-levels).

### A corner has one score
`contrast` and `fit_rms` were removed from `CornerDescriptor`: three scores that must
not be compared with each other invite misuse. New evidence about a detection goes to
`chess_corners::diagnostics`, which promises less stability. [API-01]

### One enum says at which resolution corners are searched
`SearchScale` is `Half`, `Full`, `Double`, `Triple` or `Quadruple`. Five plain values cannot express a
wrong factor and have the same form in every language. 2.x had a pyramid and an upscaling factor, which
could ask for an enlarged copy that is then halved again. On real images the two together never found more
corners than the better one alone, or placed them better; on squares of 22 px they lost 10 points of recall
against upscaling alone. At 43 px they returned 1 false corner in the whole set and upscaling at threshold
100 returned 2, at equal recall, which does not justify a sixth value.
Evidence: [upscaling](reference/real-benchmark.md#upscaling).

### The refiner's radius has no default of its own
The constructor takes it and JSON requires it. In 2.x it was 2 while the presets used 3, so setting the
refiner on `balanced()` silently changed the window.

### Unknown config keys are errors at every level
A 1.x `refiner` key inside `strategy` was silently ignored by the npm package.
Consequences: every config struct has `deny_unknown_fields`; `fromJson` parses with
`serde_json`, because `serde-wasm-bindgen` ignores that attribute; the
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
Do not advertise `no_std`.

## Algorithms

### SaddlePoint, re-centred until it converges, is the default refiner
A single quadratic fit is pulled toward its window centre by 0.12 px RMS on sharp
corners. Re-centring removes it (≤ 0.004 px, axis-aligned). It has the lowest error in 18
of 19 synthetic conditions and on all four real sets. The exception is strong shading
(±15% over 5 squares), where the peak fit of the removed Radon detector was better: 0.073 against 0.103 px.
Evidence: [re-centring](reference/refiner-accuracy.md#re-centring),
[other optics and real images](reference/refiner-accuracy.md#other-optics-and-real-images). [UQ-07, UQ-22, UQ-23]

### The saddle point's radius stays 3 in `fast()` and `balanced()`
By judgement, against the rule of the benchmark. On sharp real images with squares of 11 to 40 px, radius 2
lowers the error by 29–84%, but on plain sharp boards both give 0.014 px: the gain comes from markers, dots and
small squares next to the corner, which a window of 7×7 pixels reaches. The smaller window pays on blurred and
faint images: +45–48% error on the real blurred ChArUco, and on synthetic boards with noise σ 5 a recall of 97.3%
instead of 99.6% at a contrast of 40 gray levels and 67% instead of 76% at 20. A default has to hold up on
images nobody has looked at; the [book](../book/src/using-the-detector.md#which-config-do-i-need) says
when to set 2.
The saddle point may move a corner by at most 1.5 px on each axis, at every radius; this is a constant. At
radius 2 the first fit is noisier, so some faint corners leave that box, although 97–100% of them converge inside
it. On real images a limit of 2.5 px brings back 1.1–1.6 points of recall on blurred boards, with 35% more false
corners on blurred ring grids. Every other rule fails in the same way, with 15–35% more: 2 px, 0.75 × radius,
radius + 0.5, and testing only the converged position. On `small.png`, 2.5 px returns 114 corners inside markers
instead of 32. With `KeepCenterOfMass` a wider limit gives the better position, but it changes fewer than 1% of the
corners, and on squares of 11 px it adds 1–2 false corners per 100.
The limit is in pixels of the image the refiner reads. A caller that enlarges the image itself doubles the seed's
error but not the limit, and keeps more unrefined corners; the scales from `Double` on do not have this problem.
Reopens with a test that tells a noisy first fit from a wrong corner.
Evidence: [refiner and radius](reference/real-benchmark.md#refiner-and-radius). [UQ-51]

### The default threshold is 60; `thorough()` keeps 30
At 30, `balanced()` returned three false corners on `mid.png`, which has 77: paper and
board-edge texture. At 60 it returns the 77 and 45% fewer corners on texture. The cost is faint
corners: at noise σ 5, recall falls from 99% to 98% at a contrast of 30 gray levels and from 93%
to 73% at 20, and blur adds to the loss. On the real stereo ChArUco set recall changes by at most
0.1 points. `thorough()` stays at 30 because it exists for small and faint corners; at 60 it loses
4% of them on that set at 87 px squares.
It stays a setting, by judgement: in the benchmark no other value passes the rule, because recall is
bought with false corners, and only the user can weigh them.
Reopens if users lose corners on dim images, or with a threshold that follows the image's
noise or contrast.
Evidence: [ChESS threshold](reference/detector-comparison.md#chess-threshold),
[real images](reference/real-benchmark.md#threshold).

### The detector may run on an upscaled copy; the refiner never does
Fitting the input's own pixels lowered the error at 2× and blur σ 1.5 from 0.060 to
0.035 px, and raised recall on low contrast from .943 to .999. Interpolated pixels have
correlated noise. [ALGO-03]
On real images, scale 2 with radius 2 was compared with a fit of radius 4 on a 2× copy. Its error is 8–38%
higher on sharp squares of 11–40 px, by at most 0.009 px, and 6% lower on blurred ChArUco and on squares of 87 px.
Both decode the same public PuzzleBoard images and label about the same number of corners. On rendered ChArUco boards
without blur, scale 2 gave 12 wrong ids, all on squares of 11 px, and the copy none.
`Triple` and `Quadruple` stay by judgement, against the rule of the benchmark: they add 18.5 points of recall
on ChArUco squares of 11 px, but lose 1.5 on the tuning images, which have no small squares.
Evidence: [upscaling](reference/real-benchmark.md#upscaling).

### Corners merge within 3 input pixels, at every scale

The alternative, 3 px of the enlarged copy, keeps what the merge removes there: on ChArUco mostly corners
of marker bits. On real boards with squares of 4 to 20 px it found at most 0.2 points more corners, and at 11 px
squares false corners rose by 14–15% at `Double` and from 1.4 to 5.2 per 100 at `Quadruple`. On rendered ChArUco boards
calib-targets-rs read up to 1% fewer right labels. It wins only where true corners are closer than
3 px: +4.5 points on rendered 5 px squares tilted by 65°.
Reopens with real images of boards whose neighbouring corners are less than 3 px apart.

### Pyramid seeds skip the image refiner
A seed only places a search window. When the refiner rejected a seed, the corner was
lost. This fix and the centring of the window on the projected seed raised three-level
recall on 6–10 px squares from .06 to .30. [ALGO-03]

### `KeepCenterOfMass` keeps noise peaks; the threshold removes them
At threshold 15, calib-targets-rs gives some noise peaks a grid label. On 384 simulated boards every
labelled corner more than 3 px off was such a peak, never a misplaced true corner. 2.2 moved
non-converged peaks to the center of mass, where a grid accepts them as often as without a refiner
(77 instead of 61 with SaddlePoint). Threshold 60 leaves 7 and loses no true corner at full
resolution; at double, 32 are left and 0.7% are lost.
Rejected: dropping peaks without a saddle, and a mark on fallback corners. At double resolution most
noise converges, so the first does not help and the second would miss 63%.
`on_reject` stays a setting, by judgement: the corners it keeps are 0.3–0.8 px off, but
without them `thorough()` loses 13 points of recall on ChArUco squares of 11 px, and downstream code uses it.
Evidence: [noise peaks](reference/detector-comparison.md#noise-peaks-kept-by-keepcenterofmass). [#161]

### The Radon detector goes in 3.0
Removed by the project owner, who knew the losses; the rule of the benchmark did not decide
it. On images as photographed, ChESS matches or beats it in every class, on ChArUco squares of 11 px with
the scale `Quadruple` and radius 1. Nothing equals it on evenly blurred ChArUco boards without white insets: there
it finds 2–18 points more, at 11 px from an added blur of σ 0.5 px, at 15 px from σ 1 px.
Reopens with photographs, not added blur, of boards that need it.
Evidence: [Radon against ChESS](reference/real-benchmark.md#radon-against-chess). What users do instead:
[the book](../book/src/migrating-to-3.0.md#the-radon-detector).

### Settings that never won are constants
On the searched image: suppression radius 2, at least 2 positive neighbours, and a center of mass over 5×5
pixels. At half resolution: one level of at least 128 px, and a search window of 3 of its pixels. On the input:
a merge distance of 3 px, and the saddle point's limits of 1.5 px and 0.001; a second limit of 0.0001 on its
determinant rejected nothing that the first did not. In the benchmark no other value passed. The ring of radius
10 is gone too: it added 1.3 points of recall on blurred ChArUco with 2 false corners per 100, and at strong blur
threshold 30 found more in two of three sets.
Reopens per setting, with a class of images where another value wins without more false corners.
Evidence: [verdicts](reference/real-benchmark.md#verdicts).

### `fit_std_error` stays: it rejects false corners
It is a score, not a 1σ. It does not predict the angle error (Spearman about .03 on real images),
which is mostly fit bias that no value from one corner can see. But calib-targets-rs gates on it at
15°. Without the gate, it labelled 33 false corners on the outer board edge of the DS8 set and lost
3 of 80 synthetic ChArUco boards. With RingFit the gate catches the worst fifth of the junctions
there and no correct corner; a gate of 8° would catch all of them, but was not tried in
calib-targets-rs. The scale depends on the method: DiskFit passes every junction at 15° and none at
3°. A change of scale breaks the gate.
Rejected as replacements, each because it failed on some set: the response, the response relative to
the frame, and the angle between the axes.
Evidence: [orientation-sigma](reference/orientation-sigma.md). [UQ-06]

### RingFit is the default orientation, DiskFit the accurate one
RingFit to find a board, DiskFit when the angles themselves are used. Overexposed squares and
print gain shift every edge; on a ring of one radius that looks like a rotation. RingFit is
therefore 2.5–3.4° off on the real ChArUco set. DiskFit models both and has 0.4°, but it doubles
the frame time (3.8 → 8.0 ms with 584 corners) and leaves more corners far off on squares below
about 15 px with strong blur, so it failed a rule fixed in advance for a new default.
Rejected: a fit on one small disk (still +26% per frame), and a cap on the number of corners
that get DiskFit, which made a corner's angle depend on the others.
Both stay, by judgement: on sharp real corners the median axis error is 1.2° against 0.3°, but from blur
σ 2 px on, DiskFit has 2–4 times as many axes off by more than 10°
([benchmark](reference/real-benchmark.md#verdicts)).
Reopens if DiskFit gets below 2.5 µs per corner, or if a user of the default needs angles
better than 3°. Evidence: [axis accuracy](reference/orientation-sigma.md#axis-accuracy-uq-47). [UQ-47]

### The position covariance goes in 3.0
Removed together with the noise estimate that served it.
On held-out reprojection residuals of five real sets it did not rank corners (Spearman at most .043
on the four public sets), and 97–99% of the variance was a constant floor of 0.053 px. Center of mass
ranked the wrong way on four of the five [#136]. Weighting a calibration by it brought no gain, here [UQ-38] or in
calibration-rs.
What a user needs is one constant: the localization error of the saddle point, about 0.05 px per
axis. The scale of reprojection residuals comes from the user's own fit.
Rejected repairs: a floor proportional to the edge width, noise plus a constant floor [UQ-36], and
floors refitted across cameras [UQ-37, UQ-44].
Reopens only for a real rig with a noise σ above about 7 gray levels: at the 0.14–1.9 of these sets,
noise moves a corner by .001–.01 px. The implementation is in the 2.x releases.
Evidence: [held-out test on five sets](reference/position-covariance.md).

### Accuracy tests need boards blurred before pixel sampling
Blurring a finished rendering keeps the aliasing of its sharp edges. That aliasing is a
7–35 mpx error at rotations of 2–8° which no estimator can remove, and it was once
mistaken for a refiner bias. Use `optical_chessboard` from `chess-corners-testutil`.
Evidence: [rotated boards](reference/refiner-accuracy.md#rotated-boards-and-image-formation). [UQ-15]

## Performance

### Stable Rust only; no explicit SIMD
The compiler vectorizes the plain ChESS loops. The nightly `std::simd` kernel had to make a `balanced()`
frame 10% faster on most x86-64 CPUs to stay. It made it 40–49% slower on all four measured (two Intel, two
AMD), 27% on Neoverse-V3 and 32% on M4 Pro, and lost with `target-cpu=x86-64-v3` too. It summed in 32 bits,
which halves the lanes; with 16-bit sums it still lost by 8–15% on x86-64. Of the SIMD crates, `wide` ran at half
the speed of that kernel on NEON, and `pulp` cannot express the pyramid's rounding shift bit for bit.
Reopens with a kernel that beats the plain loops in whole frames on stable Rust. [PERF-11, PERF-20, PERF-21]

### The pyramid has one kernel, the 2×2 box
`L` levels are one 2^L × 2^L area average, apart from rounding. The box does alias: a pattern at
3/8 cycle per pixel folds to 1/8 with 0.38 of its amplitude (−8 dB). That does not limit detection,
because a coarse corner only places a search window and the position comes from the input image.
Aliasing is real but costs little here. On real images three wider filters changed the recall of `fast()`
by at most +1.8 points in its best class and −1.1 in its worst, none passed the rule, and none moved a
corner that both find. General resampling crates have such filters, but even with a box filter they take 12–59×
the run time here. Reopens with images where a filter wins by the rule.
Evidence: [pyramid](reference/real-benchmark.md#pyramid).

### The pyramid is one plain loop
It needs neither explicit SIMD nor threads. `std::simd`, which gathered lane by lane, was 7–16× slower.
Threads on levels from a million pixels can save at most about 0.25 ms of a frame on x86-64, and on M4 Pro
`fast()` with them was 3–9% slower at 12 megapixels. On smaller levels they range from about 13% faster to
several times slower. Reopens when a whole frame shows a gain. [PERF-25]

### Published wheels are built without `rayon`
The single-threaded kernel became about 10× faster, so the old gain no longer holds.
Reopens when whole frames are measured with and without `rayon`.

### The bench gate reports and does not block
Shared runners differ by up to 13% on identical code; the budget is 2%. Reopens with a
dedicated runner. [PERF-08]

## Bindings

### C and C++ use a plain C ABI, not `cxx`
A library, a header and a CMake config serve other languages too. `cxx`
would ship its own runtime and compile C++ inside the Rust build. Ergonomics live in the
hand-written `chess_corners.hpp`. There is no vcpkg port: the one we had was never installed, and CMake
builds the library from a git tag.

### `cc_config` is a flat struct without reserved padding
Every layout change bumps `cc_abi_version`, and the C++ header checks it on each call.
Tags are `uint32_t`, because an unknown Rust enum value would be undefined behaviour. No scale tag is
zero, so that a struct filled with zeros is an error and not a detector without a threshold.

### Python config classes are native PyO3 types in a private module
Users import `chess_corners`; `chess_corners._native` may change. Both alternatives
shipped once: mirroring Rust's internal structs leaked their layout, and Python
dataclasses with JSON across the boundary duplicated the validation. `test_stub_parity.py`
keeps the type stub equal to the runtime.

### The npm package needs WebAssembly `simd128`
It makes a `balanced()` frame 2.8–4.3× faster in Node on x86-64 and M4 Pro, with bit-identical corners on 303 images
and 2.7% more gzipped bytes. It excludes browsers before Chrome 91, Firefox 89 and Safari 16.4.
Rejected: a second package without it, because nobody asked and one flag builds it from source.
Reopens if a user has to support an older browser.

### Config wrappers are written by hand in each binding
Four flat fields are one file per binding; a generator would cost more than it saves. The config holds
plain values, so nothing is shared between a config and its parts. Reopens if config changes keep missing a
binding. [DEBT-06]

### A binding does not translate an unknown Rust variant into another one
A silent default makes a wrong setting look valid. Python and JavaScript raise. A C preset returns an invalid
config. [UQ-42]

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
Evidence: [X-corner](reference/detector-comparison.md#x-corner-response-evaluated-not-adopted). [ALGO-02]

### Asymmetry term for uneven illumination
Fits a brightness ramp to the patch and corrects the position by the bias it implies. Strong
shading moves every localizer, but this correction was worse on three of four real sets, and as
an error estimate it ranked real corners worse (Spearman −0.05 to −0.15). The spread between
several window radii cannot see shading at all. Reopens with real shaded images. [UQ-26, UQ-27]

### Choosing the refiner or its window per corner
One image refiner is left and the level sets its window; users with sharp ChArUco
squares below about 20 px set radius 1
([the book](../book/src/using-the-detector.md#charuco-boards-need-larger-squares)).
On 11 px squares the radius-2 window holds marker bits, which move the position by 0.4 px. The scatter
that pixel noise causes shows it: taking radius 1 where that scatter is smaller cut the error on the real
set at 11–14 px by 54–60%. The rule also asked for 20% on synthetic squares of 10–16 px, and the gain
was 15–19%, at most 4% from blur σ 1.5, where the gap between marker and corner is no longer resolved.
Edge width, fit residual and point asymmetry do not work as cues.
Reopens with a reason to score sharp and blurred boards apart, or a user who cannot set
the radius.
Evidence: [window size](reference/refiner-accuracy.md#window-size-per-corner-rejected). [ALGO-01, ALGO-04]
