// The documented calls, type-checked against the built package:
//   tsc --strict --noEmit --target es2022 --module nodenext --lib esnext,dom types.ts
import init, {
  ChessDetector,
  DetectorConfig,
  OnReject,
  OrientationMethod,
  SaddlePoint,
  SearchScale,
} from "../pkg/chess_corners_wasm.js";

export async function documented(wasm: BufferSource, imageData: ImageData) {
  await init();
  await init({ module_or_path: wasm });

  const cfg = DetectorConfig.balanced();
  cfg.threshold = 100.0;
  cfg.scale = SearchScale.Double;
  cfg.refiner = null;
  cfg.refiner = undefined;
  cfg.refiner = new SaddlePoint(2, OnReject.KeepCenterOfMass);
  cfg.orientation = OrientationMethod.DiskFit;
  cfg.orientation = null;
  // @ts-expect-error: a field of 2.x
  cfg.orientationMethod = OrientationMethod.DiskFit;

  const detector = ChessDetector.withConfig(cfg);
  const { data, width, height } = imageData;
  const corners: Float32Array[] = [
    detector.detect(new Uint8Array(width * height), width, height),
    detector.detectRgba(data, width, height),
    detector.detectRgba(new Uint8Array(data), width, height),
    detector.detectRgbaRoi(data, width, height, 0, 0, 9, 9),
  ];
  const report: string = detector.diagnosticsReportRgba(data, width, height).toString();
  const map: Float32Array = detector.diagnosticsResponseMapRgba(data, width, height).map;
  detector.free();
  return { corners, report, map };
}
