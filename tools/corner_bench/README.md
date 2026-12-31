# Corner benchmark

Measures how well a `DetectorConfig` finds and locates corners on real images of calibration
targets. Synthetic images are exact but kind; these are not, so the difficulty is to know where the
corners really are. The images stay outside the repository: a manifest names them. What came out for
the presets and settings is in [real-benchmark](../../docs/reference/real-benchmark.md).

## Run it

For your own data you need images of a ChArUco board or PuzzleBoard and a [manifest](#manifest). With
fewer than five poses every difference is only a hint. Best add a rig file from another target, a second run of the same poses (for
`scatter`), and images without any chessboard, whose detections are all false.

```bash
cd tools/corner_bench
(cd runner && cargo build --release --locked)     # detector = this checkout
M=/data/bench/manifest.json; OUT=/data/bench/out   # OUT gets everything that is written

BENCH=runner/target/release/corner-bench-runner
$BENCH presets > $OUT/presets.json                 # the presets and what the reference needs
$BENCH boards $M $OUT
$BENCH detect $M $OUT/presets.json $OUT
uv run score.py $M $OUT reference                  # once per data set, minutes
uv run selfcheck.py $M $OUT --repeat rig-puzzle --hires hires-charuco
```

Then one command per table:

```bash
$BENCH detect $M my_configs.json $OUT              # a list like the output of `presets`
uv run score.py $M $OUT data
uv run score.py $M $OUT recall rig-puzzle --configs balanced,mine --by blur
uv run score.py $M $OUT error hires-charuco@4/judging --configs balanced,mine
$BENCH time $M my_configs.json $OUT 15 rig-puzzle-a && uv run score.py $M $OUT time rig-puzzle-a --configs balanced,mine
```

`detect` skips what is stored for the same binary, config, target and images. After a rebuild
everything is run again, and the scorer refuses to compare detections of two builds, or a name that
stands for two configs. It also refuses a reference that was made from other inputs or other code.

**Memory.** `detect` holds one image per thread, and the corners of one config for these images. The
rest is on disk, so more configs or images do not need more. A run that is stopped leaves `.part`
files, which nothing reads; start it again and it continues with the configs that are not complete.
What a thread needs depends on the detector. On images of 3 and 12 megapixels, `radon()` takes about
1 and 4 GB, `thorough()` 0.13 and 0.5 GB, and with `upscale` 4 0.5 and 1.9 GB. Set
`RAYON_NUM_THREADS` so that this fits. The scorer loads all configs of a command: compare a few at a
time.

The runner is not part of the repository's workspace: it takes calib-targets from crates.io and
replaces the chess-corners it depends on with this checkout. It does not compile if the version no
longer fits. After a new version of the crates, update its `Cargo.lock`.

A variant of the detector that an environment variable chooses runs with
`$BENCH --set NAME=VALUE detect ...`. Its outputs are called `balanced+VALUE` and so on, and one
command compares them: `--configs balanced,balanced+VALUE`. A build that does not read the variable
gives the same corners under both names. `time` has no variants, because it compares configs that take
turns in one process.

## Where the corners are

1. **Cameras** come from another target, such as a ring grid, so that no corner took part in them.
   Without a rig file, each camera is calibrated from its own corners.
2. **One pose per view** of the whole rig, fitted with a Cauchy loss to labelled corners. An
   observation is the mean of three localizers with one vote each: center of mass, saddle point and
   Radon's peak fit. At least two have to be within 1 px of each other.
3. **A quadratic polynomial per camera**, common to all views of a capture, takes up what is left
   between the rings and the board.
4. **The pattern fit** moves each corner to where the picture shows it. The printed board, marker
   bits and puzzle dots included, is mapped into the image, blurred, and fitted to all pixels within
   0.45 squares by least squares, together with a gradient of the light and, for exact corners (see
   below), of the contrast. No detector works like this, so it favours none. If the markers
   were not printed exactly where the squares are, the fit has to stop short of them:
   `fit_window`, then without the gradient of the contrast. The self-check looks for a shift against
   all three localizers, the trace of it.

The pattern fit also gives the blur (σ of a Gaussian, px) and the contrast (gray levels), and says
whether a corner is **readable**: the pattern explains at least 80% of the variance, and the position
has a standard error of at most 0.1 px and lies within 0.12 squares of step 3. The others are
occluded, out of focus or in glare. They are listed apart and count neither as missed nor as false.

A corner is **scored** if it is readable and at least 8 px from the image border. A detection
**matches** it within 2 px or 0.088 squares, whichever is less: half way to the nearest corner of a
ChArUco marker. Pairs are one to one, the closest first. `--radius` changes both limits in
proportion, up to 0.12 squares; the head of a table gives the radius that results.

A readable corner is **exact** if the blur is at most 0.04 squares. Up to there, another window moves
the pattern fit by at most 0.05 px RMS per axis; with more blur soon by several tenths. `error` and
`locking` use exact corners only. `scatter` and `held-out` take `--corners exact`, `blurred` or `all`.

`sensitivity` repeats the recall with other radii, without step 4, with other polynomials, and with
the poses fitted without each of the localizers. If the order of two configs depends on it, the
reference decides and not the detector.

## What each measure can see

| Measure | Says | Does not say |
|---|---|---|
| `recall` | Share of scored corners that have a match, by square size, blur, contrast, border distance (with the strip that is not scored) or tilt | How good the position is within the radius. A corner displaced by more than the radius is missed *and* false |
| `false` | Unmatched detections per image: `misplaced` (within 0.12 squares of a corner, duplicates too), `marker` (in a marker, an inset or on a puzzle dot), elsewhere on the `board`, `off` the board. For a target without corners, all detections | Marker bits are real X-corners; a grid finder rejects most. `off` includes objects beside the board |
| `labels` | Corners that calib-targets labels from this config, right and wrong | Its own filters take part, with the strength floor off |
| `error` | RMS distance to the pattern fit at exact corners. At a reduced scale the truth comes from the full resolution, with its error divided by the scale | At scale 1 both use the same pixels: noise that moves both is invisible, and so is a bias that both share. A bias in blurred corners: only `held-out` sees it. A second detection beside a corner can only lower the error, so read `misplaced` with it |
| `scatter` | Noise, from two runs of the same poses, after a smooth motion per image is taken out | A bias that repeats. If the board hardly moves between the runs, a bias that depends on the place in the pixel repeats too, and only noise is left |
| `held-out` | Error at corners that did not take part in the pose (`--model pose`) or in a smooth fit per image (`--model smooth`) | Everything common to all configs stays in it, camera and print errors above all, and hides differences. `smooth` cannot see a bias that varies slowly over the image |
| `locking` | `pull` toward pixel centres, px, from the error against the reference. `phase` does the same from the positions alone | `phase` is only valid if the corners cover all phases; compare it with the columns of the reference |
| `axes` | Error of the two angles against the grid directions of the reference; how many are off by more than 10° | Which of the two axes comes first |
| `time` | Least and median time per image, one thread, the configs taking turns | Anything while other programs run |

`error`, `scatter`, `held-out`, `locking` and `axes` use the corners that *all* configs of the command
found: with other configs beside it, a config gets another number.

Intervals are 95%, from a bootstrap over poses of the board. All cameras, and all captures with the
same `poses`, are resampled together, because they show the same scene. With n poses, both ends are
stretched about the estimate by t(0.975, n-1) / 1.96 · sqrt(n / (n-1)). Differences to the first
config are paired; for an RMS they are in percent. `(27% in one of 16)` says that 16 poses differ and
that one of them makes up 27% of the variance. From 35% on, or with fewer than 5 poses, no interval is
reliable, and the difference is marked as a hint.

## Manifest

```json
{"captures": [{
  "id": "rig-puzzle-a",
  "cell": "rig-puzzle",
  "poses": "rig",
  "role": "tuning",
  "root": "$BENCH_DATA/session-1",
  "target": {"kind": "puzzleboard", "rows": 20, "cols": 30, "square_mm": 5.0},
  "cameras": "$BENCH_DATA/rig.json",
  "cover_mm": 1.5,
  "scales": [1, 2],
  "images": [{"view": "00", "cam": 0, "path": "00/left.png"}]
}]}
```

Unknown keys are an error. `cell`, `cover_mm`, `fit_window`, `cameras` and `scales` may be left out; without
`poses`, every capture has its own.

- `cell`: captures that are scored together. `poses`: captures with the same value and `view` show the
  board in the same pose. `role`: free text to select by, as in `rig-puzzle/tuning`.
- `target`: `puzzleboard`; `charuco` with `marker_rel`, `dictionary` and, for white squares inside the
  black ones, `inner_square_rel`; `none` for images without a chessboard corner. `rows` and `cols`
  count squares.
- `cameras`: rig file of vision-calibration (`cameras` and `cam_se3_rig`, metres), or null.
  `cover_mm`: thickness of a transparent cover with a refractive index of 1.5.
- `fit_window`: half side of the window of the pattern fit, in squares, instead of 0.45. For a ChArUco
  board whose markers are not registered with the squares: a little less than the marker's distance
  from the corner, such as 0.11 for `marker_rel` 0.75.
- `scales`: the images are also reduced by the mean of `s`×`s` pixels.
