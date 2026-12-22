#!/usr/bin/env python3
"""Write the measured run times of the detector levels to every published table.

Measure on an idle machine, then run this from anywhere::

    cargo run --release -p chess-corners --example levels_report -- --out levels.json
    python3 tools/render_level_timings.py levels.json

It rewrites the block between the ``level-timings`` markers in ``README.md``
and in Part IX of the book, and the ``level_timings`` entry of the performance
page's ``data.json``. All three carry the same numbers and state the CPU, the
crate features, the threads and the statistic. Review the diff and commit it.

``--root DIR`` writes to another checkout, for a trial run.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
MARKDOWN = ("README.md", "book/src/part-09-benchmarks.md")
PAGE_DATA = ".github/pages/performance/data.json"
BEGIN, END = "<!-- level-timings:begin -->", "<!-- level-timings:end -->"

# On an idle machine the median stays closer to the minimum than this.
BUSY_RATIO = 1.25

# Preset -> its name in the report.
PRESETS = {
    "fast()": "fast",
    "balanced()": "balanced",
    "thorough()": "thorough",
    "radon()": "radon+saddle_point",
    "radon_multiscale()": "radon_multiscale+saddle_point",
}


def level_timings(report: dict) -> dict:
    """The published part of a ``levels_report`` document."""
    if "timing" not in report:
        raise SystemExit("error: the report has no timing part (--accuracy-only?)")
    environment, timing = report["environment"], report["timing"]
    if not environment.get("cpu"):
        raise SystemExit("error: the report does not name the CPU; set environment.cpu")
    rows = [r for r in timing["rows"] if r["orientation"]]
    if any(r["median_ms"] > BUSY_RATIO * r["min_ms"] for r in rows):
        print("warning: medians far above minimums; was the machine busy?", file=sys.stderr)
    images = {r["image"]: {"width": r["width"], "height": r["height"]} for r in rows}
    cell = {(r["config"], r["image"]): r for r in rows}
    return {
        "cpu": environment["cpu"],
        "features": environment["features"],
        "threads": environment["detector_threads"],
        "crate_version": environment["crate_version"],
        "repetitions": timing["repetitions"],
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "images": images,
        "presets": {
            preset: {
                image: {
                    "median_ms": cell[config, image]["median_ms"],
                    "corners": cell[config, image]["corners"],
                }
                for image in images
            }
            for preset, config in PRESETS.items()
        },
    }


def markdown(t: dict) -> str:
    threads = "1 thread" if t["threads"] == 1 else f"{t['threads']} threads"
    features = ", ".join(f"`{f}`" for f in t["features"]) or "none"
    header = [f"{name} ({i['width']}×{i['height']})" for name, i in t["images"].items()]
    lines = [
        "| Preset | " + " | ".join(header) + " |",
        "|--------|" + "---:|" * len(header),
    ]
    for preset, cells in t["presets"].items():
        times = [f"{c['median_ms']:.2f} ms, {c['corners']} corners" for c in cells.values()]
        lines.append(f"| `{preset}` | " + " | ".join(times) + " |")
    lines += [
        "",
        f"Time of one `Detector::detect_u8` call, orientation fit included: median of "
        f"{t['repetitions']} calls in a release build of {t['crate_version']} on {t['cpu']}, "
        f"{threads}, crate features: {features}. A configuration that finds fewer corners also "
        f"does less work on them.",
    ]
    return "\n".join(lines)


def replace_block(text: str, block: str, path: Path) -> str:
    if text.count(BEGIN) != 1 or text.count(END) != 1:
        raise SystemExit(f"error: {path} must contain one {BEGIN} and one {END}")
    head, rest = text.split(BEGIN)
    return f"{head}{BEGIN}\n{block}\n{END}{rest.split(END)[1]}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("report", type=Path, help="JSON written by the levels_report example")
    parser.add_argument("--root", type=Path, default=WORKSPACE, help="checkout to update")
    args = parser.parse_args()

    timings = level_timings(json.loads(args.report.read_text(encoding="utf-8")))
    # Compute every file before writing any, so an error changes nothing.
    updated = {}
    for name in MARKDOWN:
        path = args.root / name
        updated[path] = replace_block(path.read_text(encoding="utf-8"), markdown(timings), path)
    path = args.root / PAGE_DATA
    data = json.loads(path.read_text(encoding="utf-8"))
    data["level_timings"] = timings
    updated[path] = json.dumps(data, indent=2) + "\n"
    for path, text in updated.items():
        path.write_text(text, encoding="utf-8", newline="\n")
        print(f"updated {path}")


if __name__ == "__main__":
    main()
