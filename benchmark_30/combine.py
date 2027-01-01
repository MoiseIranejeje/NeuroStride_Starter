"""Combine the three 10-seed benchmark batches into one report. Standard library only.

  python benchmark_30/combine.py <batch_a folder> <batch_b folder> <batch_c folder> [--out report.md]

Each folder is results/go2_knee_extension_probe/benchmark_30_a (then _b, _c) and must
hold the episodes.csv, summary.json and manifest.json that the probe wrote.
The script refuses missing, repeated or unexpected walks, so failures cannot be dropped.
"""
import argparse
import csv
import json
import math
import statistics as st
from pathlib import Path

MODES = ("baseline", "fixed04")
BATCHES = (range(9001, 9011), range(9011, 9021), range(9021, 9031))
WEIGHTS = {"gait": "6469d8960db7aa6a6d6442f6b6ccc19974e466c7ff319edfd22e4b8579c81442",
           "yaw": "5c6a97b8d2a15f6cf71ffec612938ba430462b602ae09b5a213fdc9baee51530"}
TOP = "mean_visual_top_height_after_075s_m"


def finished(r):
    return r["stop"] == "completed" and float(r["duration_s"]) >= 8 - .002


def reasons(r):
    """Which of the five v1 checks a walk missed."""
    checks = ((finished(r), "stopped early"), (float(r["forward_m"]) >= 1.5, "under 1.5 m"),
              (abs(float(r["sideways_m"])) <= .25, "over 25 cm sideways"),
              (float(r["minimum_root_height_m"]) >= .18, "body under 18 cm"),
              (float(r["max_abs_yaw_deg"]) <= 10, "over 10 deg heading"))
    return [text for ok, text in checks if not ok]


def load(folder, seeds):
    folder = Path(folder)
    with open(folder / "episodes.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    keys = [(r["mode"], int(r["seed"])) for r in rows]
    if sorted(keys) != sorted((m, s) for m in MODES for s in seeds):
        raise SystemExit(f"{folder}: need both settings once on each of seeds {seeds[0]} to {seeds[-1]}")
    if any(float(r["command_mps"]) != .45 for r in rows):
        raise SystemExit(f"{folder}: wrong speed")
    for r in rows:
        if (r["pass_10deg"] == "True") != (not reasons(r)):
            raise SystemExit(f"{folder}: pass mark disagrees with the five checks for {r['mode']} {r['seed']}")
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    for name, sha in WEIGHTS.items():
        if manifest[name]["sha256"] != sha:
            raise SystemExit(f"{folder}: {name} weights are not the frozen originals")
    for s in json.loads((folder / "summary.json").read_text(encoding="utf-8")):
        n = sum(r["pass_10deg"] == "True" for r in rows if r["mode"] == s["mode"])
        if s["n"] != len(seeds) or s["pass_10_count"] != n:
            raise SystemExit(f"{folder}: summary.json disagrees with episodes.csv")
    return rows


def rate(k, n):
    """Count, percentage and 95% Wilson interval."""
    z, p = 1.959964, k / n
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    low, high = (max(0, (mid - half) / (1 + z * z / n)), min(1, (mid + half) / (1 + z * z / n)))
    return f"{k}/{n} = {100 * p:.0f}% ({100 * low:.0f} to {100 * high:.0f}%)"


def column(rows, key, scale=1.0):
    return [abs(float(r[key])) * scale for r in rows if r[key]]


def report(batches):
    rows = [r for b in batches for r in b]
    by = {m: [r for r in rows if r["mode"] == m] for m in MODES}
    lines = ["| Measure | Baseline | +0.04 rad |", "| --- | --- | --- |"]

    def add(name, f):
        lines.append(f"| {name} | {f(by['baseline'])} | {f(by['fixed04'])} |")
    add("Pass rate (95% range)", lambda g: rate(sum(r["pass_10deg"] == "True" for r in g), len(g)))
    add("Fall rate (95% range)", lambda g: rate(sum(r["stop"].startswith("low torso") for r in g), len(g)))
    add("Other early stops", lambda g: sum(not finished(r) and not r["stop"].startswith("low torso") for r in g))
    for name, key, scale, digits in (("Heading error, peak, degrees", "max_abs_yaw_deg", 1, 2),
                                     ("Final sideways error, cm", "sideways_m", 100, 2),
                                     ("Peak sideways drift, cm", "peak_cross_track_m", 100, 2),
                                     ("Top height, cm", TOP, 100, 2), ("Forward distance, m", "forward_m", 1, 3)):
        add(f"{name}: mean (min to max)", lambda g: "{:.{d}f} ({:.{d}f} to {:.{d}f})".format(
            st.mean(column(g, key, scale)), min(column(g, key, scale)), max(column(g, key, scale)), d=digits))
    lines += ["", "Passes per batch (baseline, +0.04 rad): " + "; ".join(
        ", ".join(str(sum(r["pass_10deg"] == "True" for r in b if r["mode"] == m)) for m in MODES) for b in batches), ""]
    failed = [r for r in rows if reasons(r)]
    lines += [f"Failed walks: {len(failed)} of {len(rows)}"]
    lines += [f"- {r['mode']} {r['seed']}: {', '.join(reasons(r))} (stop: {r['stop']})" for r in failed]
    lines += ["", "| Seed | Pass | Peak heading deg | Final sideways cm | Peak drift cm | Top height cm | Forward m |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    look = {(r["mode"], int(r["seed"])): r for r in rows}
    for s in (s for b in BATCHES for s in b):
        pair = [look[m, s] for m in MODES]
        cells = [" / ".join("yes" if r["pass_10deg"] == "True" else "NO" for r in pair)]
        for key, scale in (("max_abs_yaw_deg", 1), ("sideways_m", 100), ("peak_cross_track_m", 100), (TOP, 100), ("forward_m", 1)):
            cells.append(" / ".join(f"{float(r[key]) * scale:.2f}" if r[key] else "n/a" for r in pair))
        lines.append(f"| {s} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs=3)
    ap.add_argument("--out")
    args = ap.parse_args()
    text = report([load(f, s) for f, s in zip(args.folders, BATCHES)])
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
