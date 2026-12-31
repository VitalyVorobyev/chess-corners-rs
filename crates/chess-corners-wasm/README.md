# @vitavision/chess-corners

WebAssembly bindings for the [ChESS corner detector](https://github.com/VitalyVorobyev/chess-corners-rs). Detect chessboard corners with subpixel accuracy directly in the browser.

> Previously published as **`chess-corners-wasm`** on npm (≤ 0.6.x). The
> package was renamed to `@vitavision/chess-corners` in 0.7.0; the
> legacy name is deprecated. Migrate by replacing your dependency name.
> Snake_case method names from earlier releases remain available as
> compatibility aliases; new code should prefer camelCase.

## Installation

```bash
npm install @vitavision/chess-corners
```

## Building from source

Requires [wasm-pack](https://rustwasm.github.io/wasm-pack/installer/):

```bash
wasm-pack build crates/chess-corners-wasm --target web
```

The npm-ready package is generated in `crates/chess-corners-wasm/pkg/`
under the `@vitavision/chess-corners` name (the published name is set
by the release workflow; locally `wasm-pack` derives it from the Rust
crate name `chess-corners-wasm`).

To target a bundler (Webpack, Vite, etc.) instead:

```bash
wasm-pack build crates/chess-corners-wasm --target bundler
```

## Usage

### Initialization

```js
import init, { ChessDetector } from '@vitavision/chess-corners';

// Initialize the WASM module (required once before any API calls).
await init();
```

### Detect corners from an image file

```js
// The default config, DetectorConfig.balanced().
const detector = new ChessDetector();

// Load an image onto a canvas to get pixel data.
const canvas = document.createElement('canvas');
const ctx = canvas.getContext('2d');
const img = new Image();
img.src = 'board.png';
await img.decode();
canvas.width = img.width;
canvas.height = img.height;
ctx.drawImage(img, 0, 0);

const imageData = ctx.getImageData(0, 0, img.width, img.height);

// detectRgba accepts RGBA pixels from canvas and converts to grayscale internally.
const corners = detector.detectRgba(imageData.data, img.width, img.height);

// corners is a Float32Array with stride 7 per corner:
//   [x, y, response,
//    axis0_angle, axis0_fitStdError, axis1_angle, axis1_fitStdError, ...]
for (let i = 0; i < corners.length; i += 7) {
    const x = corners[i];
    const y = corners[i + 1];
    const response = corners[i + 2];
    const axis0_angle = corners[i + 3]; // radians, in [0, PI)
    const axis1_angle = corners[i + 5]; // radians, in (axis0, axis0 + PI)
    console.log(`Corner at (${x.toFixed(2)}, ${y.toFixed(2)}), strength=${response.toFixed(1)}`);
}
```

The default is for chessboard squares of 7 px and more, PuzzleBoard squares of
20 px and more, and ChArUco squares of 40 px and more.
**[Which config do I need?](https://vitalyvorobyev.github.io/chess-corners-rs/book/part-02-using-the-detector.html#21-which-config-do-i-need)**
lists the other cases: smaller squares, video, a cluttered background, missing
corners.

### Webcam streaming

```js
import init, { ChessDetector, DetectorConfig } from '@vitavision/chess-corners';

await init();

// Seeded at half resolution, which saves time on large frames, for chessboard
// squares of 14 px and more (ChArUco: 80 px), and without the axes. Drop withoutOrientation() if you use them.
const cfg = DetectorConfig.fast().withoutOrientation();
const detector = ChessDetector.withConfig(cfg);

const video = document.querySelector('video');
const canvas = document.createElement('canvas');
const ctx = canvas.getContext('2d');

function processFrame() {
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    ctx.drawImage(video, 0, 0);
    const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);

    // Reuses internal buffers across frames automatically.
    const corners = detector.detectRgba(imageData.data, canvas.width, canvas.height);
    drawCorners(corners); // your rendering logic

    requestAnimationFrame(processFrame);
}

processFrame();
```

### Why corners are missing, or too many

`diagnosticsReport` counts what each stage of a detection dropped, and
`diagnosticsResponseMap` returns the response the detector searches. Both run the
detection again, so use them for finding a problem and not on every frame.

```js
const report = detector.diagnosticsReportRgba(imageData.data, width, height);
console.log(report.toString());

// Render the response as a heatmap on a canvas of the map's size.
const response = detector.diagnosticsResponseMapRgba(imageData.data, width, height);
const values = response.map; // Float32Array, row by row; every read copies it
const out = ctx.createImageData(response.width, response.height);
const max = values.reduce((a, b) => Math.max(a, b), 0);
for (let i = 0; i < values.length; i++) {
    const v = Math.max(0, 255 * values[i] / max);
    out.data[4 * i] = v;           // R
    out.data[4 * i + 2] = 255 - v; // B
    out.data[4 * i + 3] = 255;     // A
}
ctx.putImageData(out, 0, 0);
```

The book [reads two reports line by line](https://vitalyvorobyev.github.io/chess-corners-rs/book/part-02-using-the-detector.html#reading-the-report).

## Typed configuration

Every detector knob is reachable through a typed `DetectorConfig` tree.
Construct one with a preset and tweak only the fields you need:

| Preset | Searches | Chessboard squares | ChArUco squares |
|--------|----------|-------------------:|----------------:|
| `fast()` | half resolution first | 14 px and more | 80 px and more |
| `balanced()` (the default) | full resolution | 7 px and more | 40 px and more |
| `thorough()` | double resolution | 5 px and more | 20 px and more |

`chess()` has the detector's own subpixel localizer and no image refiner.
`fast()` saves time on large images; on small ones with many corners it can be
slower than `balanced()`. PuzzleBoard squares below 20 px need `thorough()`.

```ts
import init, {
  ChessDetector,
  DetectorConfig,
  ImageRefiner,
  SaddlePointConfig,
} from '@vitavision/chess-corners';

await init();

// Assign to a field, or use a `with*` method, which returns a changed copy.
const cfg = DetectorConfig.balanced();
cfg.threshold = 100.0; // cluttered background
const video = DetectorConfig.fast().withoutOrientation();

// The saddle-point refiner with a wider window, for defocused images.
const sp = new SaddlePointConfig();
sp.radius = 5;
const defocused = DetectorConfig.balanced().withRefiner(ImageRefiner.saddlePointWith(sp));

const detector = ChessDetector.withConfig(cfg);
```

The [configuration reference](https://vitalyvorobyev.github.io/chess-corners-rs/book/part-02-using-the-detector.html#22-configuration-reference)
gives the unit of every field and says which ones to leave alone.

`ImageRefiner` is an immutable value: `ImageRefiner.saddlePoint()` (default
tuning, radius 2, while `fast()` and `balanced()` use 3) or `ImageRefiner.saddlePointWith(cfg)` (a copy of a
`SaddlePointConfig`). Its `kind` is `"saddle_point"`; `saddlePointConfig`
returns a copy of the payload. `cfg.refiner` is the current refiner or
`undefined`. The refiner replaces the center of mass of the detector response,
starts from the integer response peak and drops the corners it rejects, unless
`cfg.strategy.chess.onRefinerReject = OnRefinerReject.KeepCenterOfMass` gives
them, and the corners it does not converge on, their center-of-mass position.
JSON: `"refiner"` is `null` for none, or `{"saddle_point": {...}}`; an absent key
is the default, a saddle-point refiner with radius 3.

### Nested edits propagate

Getters return wrappers that share storage with the parent, so chained
mutation works without a round-trip:

```ts
cfg.strategy.chess.onRefinerReject = OnRefinerReject.KeepCenterOfMass;
cfg.multiscale = MultiscaleConfig.singleScale();
```

`getConfig()` returns an independent snapshot whose cells are detached
from the live detector. Use `applyConfig()` to commit edits made on the
snapshot:

```ts
const snapshot = detector.getConfig();
snapshot.threshold = 100.0;
detector.applyConfig(snapshot);
```

### JSON configuration and schema

A config can also be read and written as JSON, for example by a
schema-driven settings form. The package ships the JSON Schema
(draft 2020-12) of that JSON at `schemas/detector_config.json`; the
descriptions, defaults and numeric bounds come from the Rust docs.

```ts
import init, { DetectorConfig, ChessDetector, default_detector_config_json } from '@vitavision/chess-corners';

await init();
const json = JSON.parse(default_detector_config_json()); // plain object, snake_case keys
json.threshold = 100.0;
json.orientation_method = null;                           // skip the orientation fit
const cfg = DetectorConfig.fromJson(JSON.stringify(json)); // throws Error on bad JSON
const detector = ChessDetector.withConfig(cfg);
const roundTrip = JSON.parse(cfg.toJson());
```

Every key is optional; omitted fields take their defaults, so `'{}'` is
`DetectorConfig.balanced()`.
An unknown key at any level throws an `Error` that names it
(``unknown field `noise_sigma`, ...``). In a bundler the schema file can be imported from
`@vitavision/chess-corners/schemas/detector_config.json`; the package has
no `exports` map, so any deep import path works.

## API Reference

### `ChessDetector`

| Method | Description |
|--------|-------------|
| `new ChessDetector()` | Create detector with the default config, `DetectorConfig.balanced()` |
| `ChessDetector.multiscale()` | Deprecated; use `new ChessDetector()`, or `ChessDetector.withConfig(DetectorConfig.fast())` for chessboards with squares of 14 px or more |
| `ChessDetector.withConfig(cfg)` | Create detector seeded from a typed `DetectorConfig` |
| `detector.getConfig()` | Snapshot the live configuration as a `DetectorConfig` |
| `detector.applyConfig(cfg)` | Replace the configuration with the given `DetectorConfig` |
| `detect(pixels, w, h)` | Detect corners from grayscale `Uint8Array` |
| `detectRgba(pixels, w, h)` | Detect corners from RGBA `Uint8Array` |
| `detectRoi(pixels, w, h, x0, y0, x1, y1)` | Search only the rectangle `x0 <= x < x1`, `y0 <= y < y1` of a grayscale image; coordinates stay those of the full image |
| `detectRgbaRoi(pixels, w, h, x0, y0, x1, y1)` | The same for an RGBA image |

#### Diagnostics

| Method | Description |
|--------|-------------|
| `diagnosticsReport(pixels, w, h)` | `DetectionReport`: corner candidates and what each stage dropped. `toString()` gives a table |
| `diagnosticsReportRgba(pixels, w, h)` | The same for RGBA pixels |
| `diagnosticsResponseMap(pixels, w, h)` | `SearchedResponse`: the response map the detector searches, as `map`, `width`, `height`, `scale` and `origin` |
| `diagnosticsResponseMapRgba(pixels, w, h)` | The same for RGBA pixels |

A map position `p` is the input position `origin + p / scale`, in x and in y.

### Deprecated

These work until 3.0; the type declarations name the replacement of each:

- the Radon detector: `radon()`, `radonMultiscale()`, `withRadon()`,
  `RadonConfig`. Use `thorough()`; [Replacing the Radon
  detector](https://vitalyvorobyev.github.io/chess-corners-rs/book/part-02-using-the-detector.html#213-replacing-the-radon-detector)
  says what to set for small squares.
- settings that become constants: `mergeRadius`, `detection`, the numbers of the
  pyramid, `strategy.chess.ring` and `strategy.chess.centerOfMass`, and
  `detMargin`, `maxOffset` and `minAbsDet` of `SaddlePointConfig`.
- the position covariance: `Uncertainty`, `withUncertainty()`,
  `estimateNoiseSigma()`.
- the other response maps: `diagnosticsResponse`, `diagnosticsResponseRgba` and
  `diagnosticsRadonHeatmap*`. Use `diagnosticsResponseMap`.

### Output format

**Corners** (all four `detect` methods): `Float32Array` with stride 7 per corner:

| Offset | Field | Description |
|--------|-------|-------------|
| `i + 0` | `x` | Subpixel x coordinate |
| `i + 1` | `y` | Subpixel y coordinate |
| `i + 2` | `response` | ChESS response strength |
| `i + 3` | `axis0_angle` | First grid axis, radians in `[0, π)` |
| `i + 4` | `axis0_fitStdError` | residual-based least-squares standard error of the `axis0_angle` fit in radians: a fit-quality score (larger is less reliable), not a calibrated error bound |
| `i + 5` | `axis1_angle` | Second grid axis, radians in `(axis0, axis0 + π)` |
| `i + 6` | `axis1_fitStdError` | standard error of the `axis1_angle` fit in radians (see `axis0_fitStdError`) |

Rotating CCW from `axis0_angle` toward `axis1_angle` traverses a **dark** sector of the corner. The two grid axes are not assumed orthogonal, so the layout can represent projective warp instead of forcing a right-angle model.

The orientation fit is the dominant per-corner cost, and it is optional. When it is skipped — `const bare = cfg.withoutOrientation()` — the four axis values (`axis0_angle`, `axis0_fitStdError`, `axis1_angle`, `axis1_fitStdError`) are `NaN` for every corner and the stride stays 7. Skip it when a downstream stage recovers board geometry from corner positions alone.

## Binary size

~415 KB raw, ~169 KB gzipped (single-scale, no parallelism, no SIMD; default features, no `--features` flags; includes the JSON config path). Reproduce with:

```bash
wasm-pack build crates/chess-corners-wasm --target web --release
```

then measure `crates/chess-corners-wasm/pkg/*.wasm` directly and with `gzip -c <file>.wasm | wc -c`.

## License

MIT
