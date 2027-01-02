// Node smoke test of the built wasm package.
//
// Usage (after `wasm-pack build crates/chess-corners-wasm --target web`):
//   node crates/chess-corners-wasm/tests/smoke.mjs [pkg-dir]
//
// It calls the real module: the Rust unit tests have no JavaScript host.
import { readFileSync } from "node:fs";
import assert from "node:assert/strict";
import { fileURLToPath, pathToFileURL } from "node:url";
import path from "node:path";

const here = path.dirname(fileURLToPath(import.meta.url));
const pkg = path.resolve(process.argv[2] ?? path.join(here, "..", "pkg"));
const mod = await import(pathToFileURL(path.join(pkg, "chess_corners_wasm.js")).href);
const {
  default: init,
  DetectorConfig,
  ChessDetector,
  OnReject,
  OrientationMethod,
  SaddlePoint,
  SearchScale,
} = mod;
const wasm = readFileSync(path.join(pkg, "chess_corners_wasm_bg.wasm"));

/** Whether a function of the module has a local variable of the vector type. */
function usesSimd(module) {
  let at = 8; // behind the magic number and the version
  const number = () => {
    let value = 0;
    for (let unit = 1; ; unit *= 128) {
      const byte = module[at++];
      value += (byte & 127) * unit;
      if (byte < 128) return value;
    }
  };
  while (at < module.length) {
    const section = module[at++];
    const size = number();
    if (section !== 10) {
      at += size;
      continue;
    }
    // The code section: for each function its size, its groups of locals as
    // (count, type), and its instructions.
    for (let functions = number(); functions > 0; functions--) {
      const bodySize = number();
      const end = at + bodySize;
      for (let groups = number(); groups > 0; groups--) {
        number();
        if (module[at++] === 0x7b) return true; // v128
      }
      at = end;
    }
  }
  return false;
}

// Without SIMD the package is several times slower and otherwise the same, so
// no other test notices.
assert.ok(
  usesSimd(wasm),
  "the module has no SIMD: was RUSTFLAGS set? It replaces the flags in .cargo/config.toml",
);

await init({ module_or_path: wasm });

const throwsWith = (fn, needle) => {
  assert.throws(fn, (e) => {
    assert.ok(e instanceof Error, `expected an Error, got ${typeof e}`);
    assert.ok(e.message.includes(needle), `message ${JSON.stringify(e.message)} lacks ${JSON.stringify(needle)}`);
    return true;
  });
};

// The JSON form, which every binding shares.
const defaultJson = new DetectorConfig().toJson();
const defaults = JSON.parse(defaultJson);
assert.deepEqual(defaults, {
  threshold: 60,
  scale: "full",
  refiner: { saddle_point: { radius: 3, on_reject: "drop" } },
  orientation: "ring_fit",
});
assert.deepEqual(JSON.parse(DetectorConfig.fast().toJson()), { ...defaults, scale: "half" });
assert.deepEqual(JSON.parse(DetectorConfig.thorough().toJson()), {
  ...defaults,
  threshold: 30,
  scale: "double",
  refiner: { saddle_point: { radius: 2, on_reject: "keep_center_of_mass" } },
});
// A 32-bit float prints as it was written.
assert.equal(JSON.parse(DetectorConfig.fromJson('{"threshold": 0.28}').toJson()).threshold, 0.28);
for (const cfg of [DetectorConfig.balanced(), new ChessDetector().getConfig()]) {
  assert.equal(cfg.toJson(), defaultJson);
}
const presets = ["fast", "balanced", "thorough"];
for (const name of presets) {
  // Also without the optional stages: those are explicit nulls, because a
  // missing key reads back as the default.
  const cfg = DetectorConfig[name]();
  for (const c of [cfg, cfg.withoutRefiner().withoutOrientation()]) {
    const json = c.toJson();
    assert.equal(DetectorConfig.fromJson(json).toJson(), json, name);
  }
}
const bare = JSON.parse(new DetectorConfig().withoutRefiner().withoutOrientation().toJson());
assert.deepEqual([bare.refiner, bare.orientation], [null, null]);
assert.equal(DetectorConfig.fromJson("{}").toJson(), defaultJson);

// Fields and builders, over every enum value.
{
  const cfg = new DetectorConfig();
  cfg.threshold = 30;
  cfg.scale = SearchScale.Double;
  const refiner = new SaddlePoint(2, OnReject.KeepCenterOfMass);
  cfg.refiner = refiner;
  assert.equal(cfg.toJson(), DetectorConfig.thorough().toJson());
  // The assignment left the refiner usable, and the field returns a copy.
  assert.equal(refiner.radius, 2);
  assert.deepEqual([cfg.refiner.radius, cfg.refiner.onReject], [2, OnReject.KeepCenterOfMass]);
  const built = new DetectorConfig().withThreshold(30).withScale(SearchScale.Double).withRefiner(refiner);
  assert.equal(built.toJson(), cfg.toJson());
  assert.equal(refiner.radius, 2);
  assert.equal(new SaddlePoint(1).onReject, OnReject.Drop);

  cfg.refiner = undefined;
  cfg.orientation = undefined;
  assert.deepEqual([cfg.refiner, cfg.orientation], [undefined, undefined]);
  cfg.refiner = refiner;
  cfg.refiner = null;
  assert.equal(cfg.refiner, undefined);
  for (const [member, name] of [
    ["Half", "half"],
    ["Full", "full"],
    ["Double", "double"],
    ["Triple", "triple"],
    ["Quadruple", "quadruple"],
  ]) {
    cfg.scale = SearchScale[member];
    assert.equal(cfg.scale, SearchScale[member]);
    assert.equal(JSON.parse(cfg.toJson()).scale, name);
  }
  for (const [member, name] of [["RingFit", "ring_fit"], ["DiskFit", "disk_fit"]]) {
    cfg.orientation = OrientationMethod[member];
    assert.equal(cfg.orientation, OrientationMethod[member]);
    assert.equal(JSON.parse(cfg.withOrientation(OrientationMethod[member]).toJson()).orientation, name);
  }
  // A misspelt enum member is `undefined`.
  throwsWith(() => (cfg.scale = SearchScale.Quintuple), "enum");
  throwsWith(() => cfg.withScale(undefined), "enum");
}

// Errors are real JS errors with a useful message.
assert.throws(() => DetectorConfig.fromJson("{not json"), SyntaxError);
throwsWith(() => DetectorConfig.fromJson('{"threshold": "high"}'), "expected f32");
throwsWith(() => DetectorConfig.fromJson('{"scale": "quintuple"}'), "unknown variant `quintuple`");
throwsWith(() => DetectorConfig.fromJson('{"treshold": 1.5}'), "unknown field `treshold`");
throwsWith(() => DetectorConfig.fromJson('{"refiner": {"saddle_point": {}}}'), "missing field `radius`");
throwsWith(
  () => DetectorConfig.fromJson('{"strategy": {"chess": {}}, "merge_radius": 3}'),
  "a configuration of chess-corners 2.x",
);

// A board with ±4 gray levels of noise.
const size = 128;
const board = new Uint8Array(size * size);
let seed = 1;
for (let y = 0; y < size; y++) {
  for (let x = 0; x < size; x++) {
    seed = (seed * 1103515245 + 12345) % 2147483648;
    const noise = (seed / 2147483648 - 0.5) * 8;
    const bright = (Math.floor(x / 16) + Math.floor(y / 16)) % 2 === 0;
    board[y * size + x] = Math.round((bright ? 200 : 40) + noise);
  }
}
const rgba = new Uint8Array(size * size * 4);
for (let i = 0; i < size * size; i++) {
  rgba.set([board[i], board[i], board[i], 255], 4 * i);
}

// Every entry point checks its buffer length, including sizes whose product
// wraps to zero in 32 bits, and leaves the detector usable.
{
  const det = ChessDetector.withConfig(new DetectorConfig().withoutRefiner());
  const wrap = 65536;
  const empty = new Uint8Array(0);
  throwsWith(() => det.detect(board, size + 1, size), "length mismatch");
  throwsWith(() => det.detect(empty, wrap, wrap), "length mismatch");
  throwsWith(() => det.detectRgba(board, size, size), "RGBA buffer holds");
  throwsWith(() => det.detectRgba(empty, wrap, wrap), "RGBA buffer holds");
  assert.ok(det.detectRgba(rgba, size, size).length > 0);
  for (const name of ["diagnosticsReport", "diagnosticsResponseMap"]) {
    throwsWith(() => det[name](board, size + 1, size), "length mismatch");
    throwsWith(() => det[`${name}Rgba`](board, size, size), "RGBA buffer holds");
  }
  // Pixels of a canvas come as a clamped array.
  assert.deepEqual(det.detectRgba(new Uint8ClampedArray(rgba), size, size), det.detectRgba(rgba, size, size));
  // An image smaller than the detector's ring has no corners.
  assert.equal(det.detect(new Uint8Array(16), 4, 4).length, 0);
}

// A search that WebAssembly cannot address is an error, and does not trap.
{
  const det = ChessDetector.withConfig(new DetectorConfig().withScale(SearchScale.Quadruple));
  throwsWith(() => det.detect(new Uint8Array(9000 * 9000), 9000, 9000), "image too large");
  assert.ok(det.detect(board, size, size).length > 0);
}

// The report counts what `detect` returns; the response map is the searched one.
{
  const side = 320;
  const large = new Uint8Array(side * side).map((_, i) =>
    (Math.floor((i % side) / 20) + Math.floor(Math.floor(i / side) / 20)) % 2 ? 40 : 200,
  );
  for (const [name, scale, origin] of [
    ["fast", 0.5, 0.5],
    ["balanced", 1, 0],
    ["thorough", 2, -0.25],
  ]) {
    const det = ChessDetector.withConfig(DetectorConfig[name]());
    const report = det.diagnosticsReport(large, side, side);
    assert.equal(report.corners, det.detect(large, side, side).length / 7, name);
    assert.ok(report.corners > 0, name);
    const { search, windowSearch } = report;
    const last = windowSearch ?? search;
    assert.equal(report.corners, last.found - report.mergedDuplicates, name);
    const removed = search.removedIsolated + search.removedByRefiner;
    assert.equal(search.found, search.candidates - removed, name);
    assert.ok(last.atFallbackPosition <= last.found && search.strongestResponse > search.threshold, name);
    assert.ok(report.toString().includes("  candidates "), name);

    const response = det.diagnosticsResponseMap(large, side, side);
    assert.deepEqual([response.scale, response.origin], [scale, origin], name);
    assert.deepEqual([response.width, response.height], [side * scale, side * scale], name);
    assert.deepEqual([search.width, search.height, search.scale], [side * scale, side * scale, scale], name);
    const map = response.map;
    assert.equal(map.length, response.width * response.height, name);
    assert.equal(map.reduce((a, b) => Math.max(a, b)), search.strongestResponse, name);
  }
  const det = new ChessDetector();
  assert.equal(det.diagnosticsReportRgba(rgba, size, size).corners, det.detectRgba(rgba, size, size).length / 7);
  assert.equal(det.diagnosticsResponseMapRgba(rgba, size, size).width, size);
  const blank = det.diagnosticsReport(new Uint8Array(size * size).fill(128), size, size);
  assert.deepEqual([blank.corners, blank.search.candidates, blank.windowSearch], [0, 0, undefined]);
}

// An ROI gives the corners of the whole image inside it, for gray and RGBA
// pixels and every level.
for (const name of presets) {
  const det = ChessDetector.withConfig(DetectorConfig[name]());
  const [x0, y0, x1, y1] = [size / 4, size / 8, size - 8, size - 20];
  const points = (corners) => {
    const xy = [];
    for (let i = 0; i < corners.length; i += 7) xy.push([corners[i], corners[i + 1]]);
    return xy;
  };
  const whole = points(det.detect(board, size, size));
  const inside = whole.filter(([x, y]) => x >= x0 && x < x1 && y >= y0 && y < y1);
  const close = ([ax, ay], [bx, by]) => Math.hypot(ax - bx, ay - by) < 1e-3;
  const found = points(det.detectRoi(board, size, size, x0, y0, x1, y1));
  assert.ok(found.length > 0 && found.length < whole.length, name);
  assert.equal(found.length, inside.length, name);
  assert.ok(inside.every((c) => found.some((f) => close(f, c))), name);
  assert.deepEqual(
    points(det.detectRgbaRoi(rgba, size, size, 0, 0, 9999, 9999)),
    points(det.detectRgba(rgba, size, size)),
    name,
  );
  assert.equal(det.detectRoi(board, size, size, size, 0, size + 9, 9).length, 0);
  throwsWith(() => det.detectRoi(board, size, size, 9, 0, 9, 9), "ROI must");
  throwsWith(() => det.detectRoi(board, size, size, -5, 0, 9, 9), "[-5, 0, 9, 9]");
  throwsWith(() => det.detectRoi(board, size + 1, size, 0, 0, 9, 9), "length mismatch");
  throwsWith(() => det.detectRgbaRoi(board, size, size, 0, 0, 9, 9), "RGBA buffer holds");
}

// An invalid config throws at construction and by `applyConfig`, which then
// keeps the current one.
for (const [json, needle] of [
  ['{"threshold": -1}', "threshold"],
  ['{"refiner": {"saddle_point": {"radius": 0}}}', "radius"],
]) {
  const cfg = DetectorConfig.fromJson(json);
  throwsWith(() => ChessDetector.withConfig(cfg), needle);
  const det = new ChessDetector();
  throwsWith(() => det.applyConfig(cfg), needle);
  assert.equal(det.getConfig().toJson(), defaultJson);
}

console.log("chess-corners-wasm smoke test: ok");
