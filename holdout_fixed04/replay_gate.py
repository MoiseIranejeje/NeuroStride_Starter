"""Setup check, second version: compare the first 2 s of each old walk with the original.

  python holdout_fixed04/replay_gate.py <original replays folder> <new replays folder>
"""
import json
import sys
from pathlib import Path

import numpy as np

LIMIT, SECONDS = 1e-3, 2.0
ok = True
for mode in ("baseline", "fixed04"):
    for seed in (7601, 7602, 7603):
        a, b = (np.load(Path(d) / f"{mode}_v0.45_seed{seed}.npz", allow_pickle=False) for d in sys.argv[1:3])
        early = a["sim_time"] <= SECONDS + 1e-9
        n = int(early.sum())
        same_times = n > 90 and len(b["sim_time"]) >= n and np.allclose(a["sim_time"][:n], b["sim_time"][:n], atol=1e-9)
        gap = float(np.abs(a["qpos"][:n] - b["qpos"][:n]).max()) if same_times else float("inf")
        ra, rb = (json.loads(str(x["summary_json"])) for x in (a, b))
        good = gap <= LIMIT and ra["pass_10deg"] == rb["pass_10deg"] and rb["stop"] == "completed"
        ok &= good
        print(f"{mode} {seed} largest gap in first 2 s {gap:.1e} pass {ra['pass_10deg']}/{rb['pass_10deg']} {'MATCH' if good else 'MISMATCH'}")
print("GATE PASSED" if ok else "GATE FAILED: do not run the new seeds")
sys.exit(0 if ok else 1)
