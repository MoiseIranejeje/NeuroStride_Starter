"""NeuroStride | sideways correction whose strength depends on walking speed.

go2_snn_lateral_tracking.py tried ONE correction strength (gain) for both 0.35
and 0.55 m/s and missed its 15% gate. Here each speed gets its own gain:

  yaw_rate = clamp(yaw_SNN(heading_error) - gain(speed) * sideways_distance, +/- cap)

'diagnose' runs that correction as a plain formula (CLASSICAL, not spiking), to
find out whether it is worth copying into a spiking network. The walk, physics,
scoring, limits and gates all come from go2_snn_lateral_tracking.py. The V6
walking and yaw5 steering checkpoints are only read, never written.

  python go2_snn_speed_aware_lateral.py diagnose --seeds 7001 7002 7003 7004 7005 --speeds 0.35 0.55
  python go2_snn_speed_aware_lateral.py train
  python go2_snn_speed_aware_lateral.py test --seeds 7101 7102 7103 7104 7105 7106 7107 7108 7109 7110

'train' refuses to run unless the diagnostic passed. It teaches a spiking network
with two inputs, sideways distance and commanded speed, to copy the formula
(supervised imitation, NOT reinforcement learning).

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
CHECKPOINT = OUT / "speed_aware_lateral_spiking_head.pt"
TRAIN_SEED = 20270102
SPEED_CENTRE, SPEED_SCALE = 0.45, 0.10     # m/s, network input scale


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


class AtSpeed:
    """The two-input head with its speed input filled in, so that the unchanged
    lat.lateral_neural_command can drive it with distance alone."""

    def __init__(self, net, speed):
        self.net, self.speed = net, speed

    def __call__(self, x):
        speed = torch.as_tensor(self.speed, dtype=torch.float32).reshape(-1, 1)
        scaled = ((speed - SPEED_CENTRE) / SPEED_SCALE).expand(len(x), 1)
        return self.net(torch.cat([x, scaled], dim=1))


def make_head():
    from train_go2_snn_v1 import Go2SpikingActor
    # Same spiking design as the yaw and lateral heads, with a second input.
    return Go2SpikingActor(feature_dim=2, population=5, hidden=64, steps=12)


def formula(distance, speed, gain_by_speed):
    """Training labels: gain changes linearly between the diagnosed speeds."""
    speeds = sorted(gain_by_speed)
    gain = np.interp(speed, speeds, [gain_by_speed[s] for s in speeds])
    cap = lat.LATERAL_COMMAND_LIMIT
    return np.clip(-gain * distance, -cap, cap).astype(np.float32)


def read_gains():
    verdict = json.loads((OUT / "diagnose_verdict.json").read_text(encoding="utf-8"))
    if not verdict["passed"]:
        raise RuntimeError("The diagnostic did not pass its gates, so the head must not be trained.")
    return {float(s): float(g) for s, g in verdict["gain_by_speed"].items()}


def train(epochs=60, lr=.003, batch=128):
    gains = read_gains()
    torch.set_num_threads(4)
    torch.manual_seed(TRAIN_SEED)
    rng = np.random.default_rng(TRAIN_SEED)
    low, high = min(gains), max(gains)
    y = rng.uniform(-.35, .35, 6000).astype(np.float32)
    v = rng.uniform(low, high, 6000).astype(np.float32)
    grid_y, grid_v = (g.ravel().astype(np.float32) for g in
                      np.meshgrid(np.linspace(-.35, .35, 141), np.linspace(low, high, 5)))
    x, speed, target, xv, sv, tv = map(torch.from_numpy, (
        y, v, formula(y, v, gains), grid_y, grid_v, formula(grid_y, grid_v, gains)))
    net = make_head()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-5)
    best, history = float("inf"), []
    for epoch in range(1, epochs + 1):
        for group in opt.param_groups:
            group["lr"] = lr * (1 - .9 * (epoch - 1) / epochs)
        net.train()
        for ids in torch.from_numpy(rng.permutation(len(x))).split(batch):
            pred, rate = lat.lateral_neural_command(AtSpeed(net, speed[ids]), x[ids])
            loss = ((pred - target[ids]) / lat.LATERAL_COMMAND_LIMIT).square().mean() + 1e-6 * rate
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        with torch.inference_mode():
            pred, rate = lat.lateral_neural_command(AtSpeed(net, sv), xv)
            rmse = float((pred - tv).square().mean().sqrt())
            worst = float((pred - tv).abs().max())
        history.append(dict(epoch=epoch, rmse_rad_s=rmse, max_error_rad_s=worst, spike_rate=float(rate)))
        if rmse < best:
            best = rmse
            torch.save(dict(state_dict=net.state_dict(), gain_by_speed={str(k): g for k, g in gains.items()},
                            epoch=epoch, rmse_rad_s=rmse,
                            training="supervised imitation of -gain(speed) * distance, NOT reinforcement learning"),
                       CHECKPOINT)
        if epoch == 1 or epoch % 10 == 0:
            print(f"epoch {epoch:03d}: error {rmse:.4f} rad/s RMS, {worst:.4f} worst", flush=True)
    lat.write_csv(history, OUT / "training_history.csv")
    print(f"Saved {CHECKPOINT} (best {best:.4f} rad/s RMS)")


def load_head():
    cp = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    net = make_head()
    net.load_state_dict(cp["state_dict"])
    net.eval()
    return net, {float(s): g for s, g in cp["gain_by_speed"].items()}


def test(seeds, speeds, seconds):
    from go2_first_terrain_pilot import build_terrain
    episodes = OUT / "test_episodes.csv"
    if episodes.exists():
        raise FileExistsError(f"{episodes} already holds a run. Move it away first.")
    torch.set_num_threads(1)
    lat.OUT = OUT
    base = lat.fast.prepare_base()
    yaw_net, selected = lat.load_yaw_model()
    lat.yaw.YAW_LIMIT = float(selected["cap_rad_s"])
    head, gains = load_head()
    world = build_terrain(0.0)
    rows = []
    for speed in speeds:
        gain = float(np.interp(speed, sorted(gains), [gains[s] for s in sorted(gains)]))
        for seed in seeds:
            for mode in ("baseline", "diagnostic", "neural"):
                r = lat.rollout(world, base, yaw_net, selected, mode, seed, speed, seconds,
                                lateral_gain=0.0 if mode == "baseline" else gain,
                                lateral_net=AtSpeed(head, speed))
                r["replay"] = Path(r["replay"]).name
                rows.append(dict(r, safe=is_safe(r)))
                print(f"{mode:10s} speed={speed:.2f} seed={seed}: finalY={r['sideways_m']:+.3f}m "
                      f"peak={r['peak_cross_track_m']:.3f}m yaw={r['max_abs_yaw_deg']:.2f}deg "
                      f"safe={is_safe(r)}", flush=True)
    lat.write_csv(rows, episodes)
    summary = []
    for speed in speeds:
        for mode in ("baseline", "diagnostic", "neural"):
            g = [r for r in rows if r["mode"] == mode and r["command_mps"] == speed]
            summary.append(dict(
                command_mps=speed, mode=mode, walks=len(g), safe_walks=sum(r["safe"] for r in g),
                mean_peak_cross_track_m=float(np.mean([r["peak_cross_track_m"] for r in g])),
                mean_abs_final_Y_m=float(np.mean([abs(r["sideways_m"]) for r in g])),
                mean_peak_yaw_deg=float(np.mean([r["max_abs_yaw_deg"] for r in g])),
                mean_forward_m=float(np.mean([r["forward_m"] for r in g]))))
    lat.write_csv(summary, OUT / "test_summary.csv")
    peak = {m: np.mean([s["mean_peak_cross_track_m"] for s in summary if s["mode"] == m])
            for m in ("baseline", "diagnostic", "neural")}
    neural = [s for s in summary if s["mode"] == "neural"]
    rules = dict(safe_on_9_of_10_at_each_speed=all(s["safe_walks"] >= .9 * s["walks"] for s in neural),
                 peak_error_cut_by_15pct=bool(peak["neural"] <= REQUIRED_RATIO * peak["baseline"]))
    verdict = dict(works=all(rules.values()), rules=rules, seeds=seeds, speeds=speeds,
                   neural_peak_change_pct=float(100 * (peak["neural"] / peak["baseline"] - 1)),
                   formula_peak_change_pct=float(100 * (peak["diagnostic"] / peak["baseline"] - 1)))
    (OUT / "test_verdict.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=1), json.dumps(verdict, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    d = sub.add_parser("diagnose", help="Formula only: is a correction per speed worth learning?")
    d.add_argument("--seeds", nargs="+", type=int, default=[7001, 7002, 7003, 7004, 7005])
    d.add_argument("--speeds", nargs="+", type=float, default=[0.35, 0.55])
    d.add_argument("--seconds", type=float, default=8.0)
    sub.add_parser("train", help="Copy the formula into a spiking head, only if the gates passed")
    t = sub.add_parser("test", help="Baseline, formula and spiking head on the same starts")
    t.add_argument("--seeds", nargs="+", type=int, required=True)
    t.add_argument("--speeds", nargs="+", type=float, default=[0.35, 0.55])
    t.add_argument("--seconds", type=float, default=8.0)
    args = ap.parse_args()
    if args.stage == "train":
        train()
    else:
        (diagnose if args.stage == "diagnose" else test)(args.seeds, args.speeds, args.seconds)


if __name__ == "__main__":
    main()
