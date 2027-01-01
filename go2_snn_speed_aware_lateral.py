"""NeuroStride | sideways correction whose strength depends on walking speed.

go2_snn_lateral_tracking.py tried ONE correction strength (gain) for both 0.35
and 0.55 m/s and missed its 15% gate. Here each speed gets its own gain:

  yaw_rate = clamp(yaw_SNN(heading_error) - gain(speed) * sideways_distance, +/- cap)

'diagnose' runs that correction as a plain formula (CLASSICAL, not spiking), to
find out whether it is worth copying into a spiking network. The walk, physics,
scoring, limits and gates all come from go2_snn_lateral_tracking.py. The V6
walking and yaw5 steering checkpoints are only read, never written.

  python go2_snn_speed_aware_lateral.py diagnose --seeds 7001 7002 7003 7004 7005 --speeds 0.35 0.55

Rules fixed before the first run: speed_aware/PROTOCOL.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import go2_snn_lateral_tracking as lat

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "go2_snn_speed_aware_lateral"
GAINS = tuple(0.25 * i for i in range(9))  # 0 to 2 (rad/s) per metre
REQUIRED_RATIO = 0.85                      # same 15% gate as the earlier sweep


def is_safe(row):
    """Same per-walk limits as go2_snn_lateral_tracking.sweep."""
    return bool(row["pass_15deg"]
                and row["max_abs_yaw_deg"] <= (10 if row["command_mps"] >= .50 else 12))


def pick_gains(rows):
    """Per speed: the gain with the smallest mean peak sideways error, among
    gains where every walk was safe. None if no gain was safe."""
    table, chosen = [], {}
    for speed in sorted({r["command_mps"] for r in rows}):
        for gain in sorted({r["lateral_gain"] for r in rows}):
            group = [r for r in rows if r["command_mps"] == speed and r["lateral_gain"] == gain]
            table.append(dict(
                command_mps=speed, lateral_gain=gain, walks=len(group),
                safe_walks=sum(is_safe(r) for r in group),
                mean_peak_cross_track_m=float(np.mean([r["peak_cross_track_m"] for r in group])),
                mean_abs_final_Y_m=float(np.mean([abs(r["sideways_m"]) for r in group])),
                worst_yaw_deg=float(max(r["max_abs_yaw_deg"] for r in group))))
        safe = [t for t in table if t["command_mps"] == speed and t["safe_walks"] == t["walks"]]
        chosen[speed] = min(safe, key=lambda t: t["mean_peak_cross_track_m"]) if safe else None
    return table, chosen


def judge(table, chosen):
    baseline = {t["command_mps"]: t for t in table if t["lateral_gain"] == 0.0}
    safe = all(chosen.values())
    ratio = None
    if safe:
        ratio = (np.mean([c["mean_peak_cross_track_m"] for c in chosen.values()])
                 / np.mean([b["mean_peak_cross_track_m"] for b in baseline.values()]))
    gates = dict(
        safe_at_every_speed=safe,
        some_correction_used=bool(safe and any(c["lateral_gain"] > 0 for c in chosen.values())),
        peak_error_cut_by_15pct=bool(safe and ratio <= REQUIRED_RATIO))
    return dict(passed=all(gates.values()), gates=gates,
                peak_error_change_pct=None if ratio is None else float(100 * (ratio - 1)),
                gain_by_speed={str(s): (c and c["lateral_gain"]) for s, c in chosen.items()})


def diagnose(seeds, speeds, seconds):
    from go2_first_terrain_pilot import build_terrain
    episodes = OUT / "diagnose_episodes.csv"
    if episodes.exists():
        raise FileExistsError(f"{episodes} already holds a run. Move it away first.")
    torch.set_num_threads(1)
    lat.OUT = OUT  # recordings go to this experiment's own folder
    base = lat.fast.prepare_base()
    yaw_net, selected = lat.load_yaw_model()
    lat.yaw.YAW_LIMIT = float(selected["cap_rad_s"])
    world = build_terrain(0.0)
    rows = []
    for speed in speeds:
        for gain in GAINS:
            for seed in seeds:
                r = lat.rollout(world, base, yaw_net, selected,
                                "diagnostic" if gain else "baseline",
                                seed, speed, seconds, lateral_gain=gain)
                r["replay"] = Path(r["replay"]).name
                rows.append(dict(lateral_gain=gain, **r))
                print(f"speed={speed:.2f} gain={gain:.2f} seed={seed}: "
                      f"finalY={r['sideways_m']:+.3f}m peak={r['peak_cross_track_m']:.3f}m "
                      f"yaw={r['max_abs_yaw_deg']:.2f}deg safe={is_safe(r)}", flush=True)
    lat.write_csv(rows, episodes)
    table, chosen = pick_gains(rows)
    lat.write_csv(table, OUT / "diagnose_by_gain.csv")
    verdict = judge(table, chosen)
    verdict.update(seeds=seeds, speeds=speeds, seconds=seconds,
                   frozen_sha256=dict(
                       walking_v6=lat.model_hash(lat.ss.BASE_WEIGHTS),
                       yaw5=lat.model_hash(lat.YAW_WEIGHTS)))
    (OUT / "diagnose_verdict.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    print(json.dumps(verdict, indent=2))
    print("GATES PASSED: training the spiking head is allowed." if verdict["passed"]
          else "GATES NOT PASSED: do not train the spiking head.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    d = sub.add_parser("diagnose", help="Formula only: is a correction per speed worth learning?")
    d.add_argument("--seeds", nargs="+", type=int, default=[7001, 7002, 7003, 7004, 7005])
    d.add_argument("--speeds", nargs="+", type=float, default=[0.35, 0.55])
    d.add_argument("--seconds", type=float, default=8.0)
    args = ap.parse_args()
    diagnose(args.seeds, args.speeds, args.seconds)


if __name__ == "__main__":
    main()
