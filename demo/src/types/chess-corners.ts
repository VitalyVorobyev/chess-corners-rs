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
  /** Position covariance in px², or `null` when the corner has none. */
  covariance: PositionCovariance | null;
}

/** Symmetric 2×2 position covariance `[[xx, xy], [xy, yy]]`, in px². */
export interface PositionCovariance {
  xx: number;
  xy: number;
  yy: number;
}

/** Dense detector response/heatmap at working resolution (row-major). */
export interface HeatmapData {
  data: Float32Array;
  width: number;
  height: number;
}

/** A library preset: the three ChESS levels, or Radon. */
export type Preset = "fast" | "balanced" | "thorough" | "radon";

/** Two-axis orientation-fit method. */
export type OrientationKind = "ringFit" | "diskFit";

/** Position-uncertainty tier. */
export type UncertaintyKind = "off" | "propagated";

/** UI-facing detector configuration, mapped to the typed WASM config tree. */
export interface DetectorSettings {
  preset: Preset;
  /** Acceptance threshold. ChESS: absolute response floor. Radon: fraction of the frame's maximum response. */
  threshold: number;
  orientation: OrientationKind;
  uncertainty: UncertaintyKind;
  /** Pixel-noise σ in gray levels supplied by the user; `null` lets the detector estimate it per image. */
  noiseSigma: number | null;
}
