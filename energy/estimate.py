"""Estimate the computing energy of one decision of the walking network, from the operations it does.

  python energy/estimate.py <results table> [<results table> ...]

Counts only. Nothing here is a measurement of a chip, and moving data to and from memory is left out.
"""
import csv
import sys
from collections import defaultdict

import numpy as np

INPUTS, OUTPUTS, CODES = 350, 12, 3
# picojoules for (multiply-and-add, add), 45 nm chip figures commonly quoted from Horowitz, ISSCC 2014
PRICES = {'32-bit float': (4.6, .9), '8-bit': (.3, .1)}
SIZE = {'C_gentle': (128, 16), 'N_standard': (128, 0), 'N_h64': (64, 0), 'N_h32': (32, 0),
        'L_lean': (128, 4), 'L_lean_h64': (64, 4)}


def operations(setup, events):
    """(multiply-and-adds, adds) in one decision."""
    hidden, steps = SIZE[setup]
    if not steps:  # standard network: every connection is used once
        return INPUTS * hidden + hidden * hidden + hidden * OUTPUTS, 0
    a, b, c = events
    spikes_arriving = (a + b) * hidden + c * OUTPUTS       # one add per spike per connection
    neurons = 2 * hidden * steps                           # leak: one multiply-and-add per neuron per step
    encoding = INPUTS * CODES                              # turning readings into spikes, about 3 + one add per step
    return neurons + 3 * encoding, spikes_arriving + encoding * steps


def energy(setup, events, price):
    mac, add = operations(setup, events)
    return (mac * PRICES[price][0] + add * PRICES[price][1]) / 1e6  # microjoules


def main():
    rows = [r for p in sys.argv[1:] for r in csv.DictReader(open(p, encoding='utf-8'))]
    groups = defaultdict(list)
    for r in rows:
        groups[r['setup']].append(r)
    table = {}
    for setup, g in groups.items():
        by = defaultdict(list)
        for r in g:
            by[r['seed']].append(r['passed'] == 'True')
        wins = [sum(v) for v in by.values()]
        done = [r for r in g if r['stop'] == 'completed']
        mean = lambda k: float(np.mean([abs(float(r[k])) for r in done])) if done else float('nan')
        meets = sum(wins) >= .9 * len(g) and min(wins) >= 8 and mean('top_height_m') >= .385 and mean('sideways_m') <= .114
        events = np.mean([[float(r[k]) for k in ('input_events', 'layer1_events', 'layer2_events')] for r in g], 0)
        mac, add = operations(setup, events)
        table[setup] = {p: energy(setup, events, p) for p in PRICES} | {'meets': meets}
        print(f"{setup:11s} passed {sum(wins)}/{len(g)} {wins} falls {len(g) - len(done)} sideways {100 * mean('sideways_m'):.1f} cm "
              f"top {100 * mean('top_height_m'):.1f} cm meets {meets} | spikes {events.round().astype(int).tolist()} "
              f"MAC {mac:,} add {add:,.0f} | " + ', '.join(f'{p} {table[setup][p]:.4f} uJ' for p in PRICES))
    def compare(question, spiking, standard):
        if spiking in table and standard in table:
            ratios = {p: table[spiking][p] / table[standard][p] for p in PRICES}
            fair = table[spiking]['meets'] and table[standard]['meets']
            print(f"{question}: {spiking} uses " + ', '.join(f'{v:.2f}x ({p})' for p, v in ratios.items()) + f" of {standard} ->",
                  'YES, LESS' if fair and max(ratios.values()) < 1 else 'NOT SHOWN')
    compare('Q1', 'C_gentle', 'N_standard')
    compare('Q2', 'L_lean', 'N_standard')
    compare('Q2', 'L_lean_h64', 'N_h64')
    first = '32-bit float'
    best = lambda names: min((n for n in names if n in table and table[n]['meets']), key=lambda n: table[n][first], default=None)
    s, n = best(['C_gentle', 'L_lean', 'L_lean_h64']), best(['N_standard', 'N_h64', 'N_h32'])
    if s and n:
        compare('Q3', s, n)


if __name__ == '__main__':
    main()
