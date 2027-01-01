// Demo-internal domain types for the chess-corners WASM detector.
//
// `detect` / `detectRgba` return a flat `Float32Array` with stride 7 per
// corner: `[x, y, response, axis0_angle, axis0_fitStdError, axis1_angle,
// axis1_fitStdError]`. The demo parses that into the structured shapes below
// (see `lib/detector.ts`).

/** One orientation axis: undirected angle (radians) + the standard error of its fit. */
export interface Axis {
  /** Undirected axis angle in radians (image frame: x right, y down). */
  angle: number;
  /**
   * Least-squares standard error of the `angle` fit, in radians: a
   * fit-quality score, not a calibrated error bound.
   */
  fitStdError: number;
}

/** A single detected corner with subpixel position and two orientation axes. */
export interface DetectedCorner {
  /** Image x in pixels. */
  x: number;
  /** Image y in pixels. */
  y: number;
  /** Detector response / strength at this corner. */
  response: number;
  /** The two estimated orientation axes. */
  axes: [Axis, Axis];
}

/** Dense detector response/heatmap at working resolution (row-major). */
export interface HeatmapData {
  data: Float32Array;
  width: number;
  height: number;
}

/** A library preset. */
export type Preset = "fast" | "balanced" | "thorough";

/** Two-axis orientation-fit method. */
export type OrientationKind = "ringFit" | "diskFit";

/** UI-facing detector configuration, mapped to the library's `DetectorConfig`. */
export interface DetectorSettings {
  preset: Preset;
  /** Acceptance threshold: an absolute response floor. */
  threshold: number;
  orientation: OrientationKind;
}
