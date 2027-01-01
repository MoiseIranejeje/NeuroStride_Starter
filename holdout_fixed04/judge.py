"""Apply the rules in PROTOCOL.md to an episodes.csv. Standard library only.

  python holdout_fixed04/judge.py gate    <episodes.csv>   # setup check, seeds 7601-7603
  python holdout_fixed04/judge.py verdict <episodes.csv>   # ten new seeds
"""
import csv
import sys
from pathlib import Path

PUBLISHED = Path(__file__).resolve().parents[1] / "dashboard/src/evidence/extension_scan-episodes.csv"
MODES = ("baseline", "fixed04")
GATE_SEEDS = {7601, 7602, 7603}
HOLDOUTS = (set(range(7701, 7711)), set(range(7801, 7811)))  # reserved, fallback
SPEED, SECONDS = 0.45, 8.0
TOP = "mean_visual_top_height_after_075s_m"
GATE_TOLERANCE = {"sideways_m": .02, "peak_cross_track_m": .02, "forward_m": .05,
                  "max_abs_yaw_deg": 1.0, TOP: .005}
EPS = 1e-9


def load(path):
    rows = {}
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["mode"] not in MODES:
                continue
            key = (r["mode"], int(r["seed"]))
            if key in rows:
                sys.exit(f"Duplicate walk {key}")
            if abs(float(r["command_mps"]) - SPEED) > EPS:
                sys.exit(f"Wrong speed in {key}")
            rows[key] = r
    return rows


def require(rows, seeds):
    if set(rows) != {(m, s) for m in MODES for s in seeds}:
        sys.exit(f"Need exactly {len(seeds) * 2} walks: both settings on seeds {sorted(seeds)}")


def num(row, key):
    return float(row[key])


def passed(row):
    return row["pass_10deg"] == "True"


def finished(row):
    return row["stop"] == "completed" and num(row, "duration_s") >= SECONDS - .002


def gate(path):
    new, old = load(path), load(PUBLISHED)
    require(new, GATE_SEEDS)
    ok = True
    for key in sorted(new):
        a, b = new[key], old[key]
        bad = [] if passed(a) == passed(b) and finished(a) else ["pass/finish"]
        for k, tol in GATE_TOLERANCE.items():
            if not a[k] or abs(num(a, k) - num(b, k)) > tol + EPS:
                bad.append(f"{k}: {a[k]} vs published {b[k]}")
        ok &= not bad
        print(*key, "MATCH" if not bad else "MISMATCH " + "; ".join(bad))
    print("GATE PASSED" if ok else "GATE FAILED: do not run the new seeds")
    return ok


def verdict(path):
    rows = load(path)
    seeds = sorted({s for _, s in rows})
    if set(seeds) not in HOLDOUTS:
        sys.exit(f"Seeds {seeds} are not a registered holdout set")
    require(rows, set(seeds))
    print("| Seed | Pass base / +0.04 | Final sideways cm | Peak drift cm | Top height cm | Peak yaw deg | Forward m | Stop |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    drift, height, closer = [], [], 0
    for s in seeds:
        b, f = rows["baseline", s], rows["fixed04", s]
        both = finished(b) and finished(f)
        if both:
            drift.append(num(f, "peak_cross_track_m") - num(b, "peak_cross_track_m"))
            height.append(num(f, TOP) - num(b, TOP))
            closer += abs(num(f, "sideways_m")) < abs(num(b, "sideways_m"))

        def pair(k, scale=1, digits=2):
            return " / ".join(f"{num(r, k) * scale:.{digits}f}" if r[k] else "n/a" for r in (b, f))
        print(f"| {s} | {'yes' if passed(b) else 'NO'} / {'yes' if passed(f) else 'NO'} | "
              f"{pair('sideways_m', 100)} | {pair('peak_cross_track_m', 100)} | {pair(TOP, 100)} | "
              f"{pair('max_abs_yaw_deg')} | {pair('forward_m')} | {b['stop']} / {f['stop']} |")
    nb = sum(passed(rows["baseline", s]) for s in seeds)
    nf = sum(passed(rows["fixed04", s]) for s in seeds)
    mean = lambda v: sum(v) / len(v) if v else float("nan")
    taller = sum(d > 0 for d in height)
    rules = [
        (f"1 Reliable: {nf}/10 passes vs baseline {nb}/10", nf >= 9 and nf >= nb),
        (f"2 No extra drift: mean peak change {mean(drift) * 100:+.2f} cm over {len(drift)} finished pairs",
         bool(drift) and mean(drift) <= EPS),
        (f"3 Taller: mean {mean(height) * 100:+.2f} cm, gain on {taller}/10",
         bool(height) and mean(height) >= .005 - EPS and taller >= 9),
    ]
    print()
    for text, ok in rules:
        print(("PASS " if ok else "FAIL ") + text)
    holds = all(ok for _, ok in rules)
    print("VERDICT:", "HOLDS UP" if holds else "DOES NOT HOLD UP, keep baseline")
    print(f"Separate claim, ends closer to the line: {closer}/10,", "supported" if closer >= 9 else "not supported")
    return holds


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("gate", "verdict"):
        sys.exit(__doc__)
    if sys.argv[1] == "gate":
        sys.exit(0 if gate(sys.argv[2]) else 1)
    verdict(sys.argv[2])
