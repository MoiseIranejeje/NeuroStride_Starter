"""Apply the rules in PROTOCOL.md.

  python path_aim/judge.py original <episodes.csv>
  python path_aim/judge.py fresh <episodes.csv> [<episodes.csv> ...]   (one file per walking network)
"""
import csv
import sys

import numpy as np

MODES = ('baseline', 'neural', 'extend', 'aim', 'aim_neural')


def read(path):
    table = {}
    for r in csv.DictReader(open(path, encoding='utf-8')):
        table[r['mode'], int(r['seed'])] = dict(
            p15=r['pass_15deg'] == 'True', p10=r['pass_10deg'] == 'True', done=r['stop'] == 'completed',
            peak=float(r['peak_cross_track_m']), y=abs(float(r['sideways_m'])), yaw=float(r['max_abs_yaw_deg']),
            x=float(r['forward_m']), top=float(r['mean_visual_top_height_m'] or 'nan'))
    return table


def describe(tables):
    for mode in MODES:
        g = [r for t in tables for (m, _), r in t.items() if m == mode]
        ok = [r for r in g if r['done']]
        mean = lambda k: np.mean([r[k] for r in ok]) if ok else float('nan')
        print(f"{mode:10s} walks {len(g):2d} | falls {len(g) - len(ok):2d} | pass15 {sum(r['p15'] for r in g):2d} | "
              f"pass10 {sum(r['p10'] for r in g):2d} | finished walks only: end off line {100 * mean('y'):5.1f} cm, "
              f"worst off line {100 * mean('peak'):5.1f} cm, top {100 * mean('top'):.2f} cm, "
              f"turn {mean('yaw'):4.1f} deg, forward {mean('x'):.2f} m")


def main():
    kind, paths = sys.argv[1], sys.argv[2:]
    tables = [read(p) for p in paths]
    describe(tables)
    if kind == 'original':
        t = tables[0]
        seeds = range(7801, 7811)
        passed = sum(t['aim', s]['p15'] for s in seeds)
        taller = sum(t['aim', s]['done'] and t['aim', s]['top'] - t['baseline', s]['top'] >= .015 for s in seeds)
        closer = sum(t['aim', s]['done'] and t['aim', s]['peak'] < t['neural', s]['peak'] for s in seeds)
        rules = [('1 reliable', passed), ('2 taller', taller), ('3 less drift than the height network', closer)]
        for name, n in rules:
            print(f'rule {name}: {n}/10 {"MET" if n >= 9 else "NOT MET"}')
        print('VERDICT:', 'IT WORKS' if all(n >= 9 for _, n in rules) else 'IT DOES NOT WORK RELIABLY')
    else:
        for p, t in zip(paths, tables):
            print(p, {m: f"{sum(r['p15'] for (k, _), r in t.items() if k == m)}/3" for m in MODES},
                  'mean worst off line, cm:', {m: round(100 * np.mean([r['peak'] for (k, _), r in t.items() if k == m])) for m in MODES})
        count = {m: sum(r['p15'] for t in tables for (k, _), r in t.items() if k == m) for m in MODES}
        ok = count['aim'] >= 20 and count['aim'] > count['neural']
        print('VERDICT:', 'IT CARRIES OVER' if ok else 'IT DOES NOT CARRY OVER', count)


main()
