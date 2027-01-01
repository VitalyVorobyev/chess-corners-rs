// Typed wrapper over the raw @vitavision/chess-corners WASM API.
//
// A single persistent `ChessDetector` is reused across frames so its pyramid
// scratch buffers survive (the multiscale path reallocates only when the
// multiscale settings change). Each detect rebuilds a typed `DetectorConfig`
// from the UI settings and commits it via `applyConfig`.

import init, {
  ChessDetector,
  DetectorConfig,
  OrientationMethod,
} from "@vitavision/chess-corners";

import type {
  DetectedCorner,
  DetectorSettings,
  HeatmapData,
  Preset,
} from "../types/chess-corners";

let detector: ChessDetector | null = null;
let initialized = false;
let loading: Promise<void> | null = null;

/**
 * Load the WASM module once. The promise is shared: a second `init()` while the
 * first is in flight (React StrictMode double-runs effects) would instantiate a
 * second module and strand the first detector on a replaced instance, which
 * traps with `unreachable` on its first call.
 */
export function initialize(): Promise<void> {
  loading ??= init().then(() => {
    detector = new ChessDetector();
    initialized = true;
  });
  return loading;
}

export function isReady(): boolean {
  return initialized;
}

// ---------------------------------------------------------------------------
// Config construction
// ---------------------------------------------------------------------------

export function defaultThreshold(preset: Preset): number {
  return DetectorConfig[preset]().threshold;
}

/** The library default, `balanced()`. */
export function defaultSettings(): DetectorSettings {
  return {
    preset: "balanced",
    threshold: defaultThreshold("balanced"),
    orientation: "ringFit",
  };
}

function buildConfig(s: DetectorSettings): DetectorConfig {
  return DetectorConfig[s.preset]()
    .withThreshold(s.threshold)
    .withOrientationMethod(s.orientation === "diskFit" ? OrientationMethod.DiskFit : OrientationMethod.RingFit);
}

// ---------------------------------------------------------------------------
// Detection
// ---------------------------------------------------------------------------

const CORNER_STRIDE = 7;

function parseCorners(flat: Float32Array): DetectedCorner[] {
  const out: DetectedCorner[] = [];
  for (let o = 0; o + CORNER_STRIDE <= flat.length; o += CORNER_STRIDE) {
    out.push({
      x: flat[o]!,
      y: flat[o + 1]!,
      response: flat[o + 2]!,
      axes: [
        { angle: flat[o + 3]!, fitStdError: flat[o + 4]! },
        { angle: flat[o + 5]!, fitStdError: flat[o + 6]! },
      ],
    });
  }
  return out;
}

export interface DetectResult {
  corners: DetectedCorner[];
  /** Dense response/heatmap, only present when `computeHeatmap` was true. */
  heatmap: HeatmapData | null;
  /** Wall-clock time for the `detect` call itself, in milliseconds. */
  timeMs: number;
}

/**
 * Apply `settings` to the persistent detector and detect corners in an RGBA
 * frame. When `computeHeatmap` is true, additionally compute the response map
 * the detector searches, for overlay rendering.
 */
export function detect(
  rgba: Uint8Array,
  width: number,
  height: number,
  settings: DetectorSettings,
  computeHeatmap: boolean,
): DetectResult {
  if (!detector) throw new Error("Detector not initialized");
  detector.applyConfig(buildConfig(settings));

  const t0 = performance.now();
  const flat = detector.detectRgba(rgba, width, height);
  const timeMs = performance.now() - t0;
  const corners = parseCorners(flat);

  let heatmap: HeatmapData | null = null;
  if (computeHeatmap) {
    const response = detector.diagnosticsResponseMapRgba(rgba, width, height);
    heatmap = { data: response.map, width: response.width, height: response.height };
    response.free();
  }

  return { corners, heatmap, timeMs };
}
