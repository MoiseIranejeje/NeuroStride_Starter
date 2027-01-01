"""Walk the final test again and save every path for the website (dashboard/src/evidence/paths-9201-9210.json).

  python tall_walk/record_paths.py <folder with C_gentle_seed11.pt> <output folder>

Needs the original networks in results/. They are not in this repository.
Checks each walk against the saved final test and stops if it differs by more than 1 mm.
"""
import csv
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
NETWORK, OUT = (Path(p).resolve() for p in sys.argv[1:3])
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
import numpy as np  # noqa: E402
import go2_snn_path_aim as aim  # noqa: E402
import go2_tall_walk as tall  # noqa: E402
from go2_first_terrain_pilot import build_terrain  # noqa: E402

model, steering = build_terrain(0.0), tall.Steering()
frozen, _ = aim.load(need_aim=False)
student = tall.load(NETWORK / 'C_gentle_seed11.pt')
saved = {}
for r in csv.DictReader(open(ROOT / 'tall_walk/evidence/original-networks-same-starts.csv')):
    saved[r['mode'], int(r['seed'])] = float(r['sideways_m'])
for r in csv.DictReader(open(ROOT / 'tall_walk/evidence/round2.csv')):
    if r['seed'] == '11':
        saved['retrained', int(r['start'])] = float(r['sideways_m'])

OUT.mkdir(parents=True, exist_ok=True)
paths = {}
for name, mode in (('original', 'baseline'), ('taller', 'neural'), ('retrained', 'retrained')):
    paths[name] = {}
    for start in range(9201, 9211):
        record = []
        if mode == 'retrained':
            row, _ = tall.walk(model, steering, start, tall.TALL, student=student, recording=record)
            record = [r[2] for r in record]
        else:
            row, _ = aim.rollout(model, frozen, None, *aim.MODES[mode], start, recording=record)
        if abs(row['sideways_m'] - saved[mode, start]) > .001:
            sys.exit(f"{name} {start}: {row['sideways_m']} m, but the saved test says {saved[mode, start]} m")
        states = np.array(record)
        np.savez(OUT / f'{name}_{start}.npz', states=states)
        xy = states[:, :2] - states[0, :2]
        points = [*xy[::8], xy[-1]]  # every 0.16 s, and the last one
        paths[name][start] = [[round(float(a), 3), round(float(b), 3)] for a, b in points]
        print(name, start, 'matches', flush=True)
(OUT / 'paths-9201-9210.json').write_text(json.dumps(paths, separators=(',', ':')))
