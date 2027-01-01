"""Apply the rules in PROTOCOL.md.

  python tall_walk/judge.py <results table> [<results table> ...]
"""
import csv
import sys
from collections import defaultdict

import numpy as np

rows = [r for p in sys.argv[1:] for r in csv.DictReader(open(p, encoding='utf-8'))]
groups = defaultdict(lambda: defaultdict(list))
for r in rows:
    groups[r['setup']][int(r['seed'])].append(r)
print('setup          passed  by training seed      falls  sideways  worst  heading  height  forward  roll pitch  jump  spikes')
for setup, seeds in sorted(groups.items()):
    every = [r for s in seeds.values() for r in s]
    done = [r for r in every if r['stop'] == 'completed']
    col = lambda k: np.array([abs(float(r[k])) for r in done if r[k] != ''] or [np.nan])
    by = [sum(r['passed'] == 'True' for r in seeds[s]) for s in sorted(seeds)]
    print(f"{setup:13s} {sum(by):3d}/{len(every):<3d} {str(by):22s} {len(every) - len(done):3d} "
          f"{100 * col('sideways_m').mean():8.1f} {100 * col('sideways_m').max():6.1f} {col('peak_heading_deg').mean():8.1f} "
          f"{100 * col('top_height_m').mean():7.1f} {col('forward_m').mean():8.2f} {col('roll_rms_deg').mean():5.1f} "
          f"{col('pitch_rms_deg').mean():5.1f} {col('joint_jump_rad').mean():6.4f} {col('spike_rate').mean():6.3f}")
    reliable = sum(by) >= .9 * len(every) and min(by) >= 8
    tall = 100 * col('top_height_m').mean() >= 38.5
    straight = 100 * col('sideways_m').mean() <= 11.4
    print(f"{'':13s} reliable {reliable}  tall {tall}  straight {straight}  ->", 'MEETS THE GOAL' if reliable and tall and straight else 'does not meet the goal')
