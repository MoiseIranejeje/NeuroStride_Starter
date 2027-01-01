# Ten new starts: results

## Result: the +0.04 rad setting holds up

It met all three rules fixed in advance, on ten starts it had never been tested on. All 20 walks finished without a fall.

| Rule | Result | Met? |
| --- | --- | --- |
| 1. Passes at least 9 of 10, and no fewer than baseline | 10 of 10, baseline 10 of 10 | yes |
| 2. No extra peak sideways drift on average | 0.11 cm less | yes, narrowly |
| 3. At least 0.5 cm taller, on at least 9 of 10 starts | 0.76 cm taller, 10 of 10 starts | yes |
| Separate claim: ends closer to the line on at least 9 of 10 starts | 6 of 10 | **not supported** |

**What this means**
- The height gain is real and very steady: 95% interval 0.74 to 0.78 cm.
- It does not make the robot walk straighter. Peak drift was lower on 5 starts and higher on 5. The 95% interval for the average change, from 1.9 cm less to 1.7 cm more, includes zero, so a small increase is still possible.
- The smaller sideways error on the first three starts did not repeat reliably. That is the kind of lucky pattern a fresh test is meant to catch.
- Not part of the verdict: it also walked 18 cm farther in 8 s (2.50 m against 2.32 m, farther on all ten). Average peak yaw was 7.31° against 7.17°, with no clear difference.

### All 20 walks (baseline / +0.04)

| Seed | Pass base / +0.04 | Final sideways cm | Peak drift cm | Top height cm | Peak yaw deg | Forward m | Stop |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7701 | yes / yes | 10.92 / 13.17 | 12.53 / 13.70 | 35.88 / 36.60 | 7.40 / 6.65 | 2.33 / 2.48 | completed / completed |
| 7702 | yes / yes | 12.37 / 9.78 | 13.36 / 10.58 | 35.84 / 36.63 | 6.64 / 7.58 | 2.30 / 2.50 | completed / completed |
| 7703 | yes / yes | 7.40 / 10.83 | 9.61 / 12.39 | 35.83 / 36.61 | 8.36 / 7.28 | 2.32 / 2.53 | completed / completed |
| 7704 | yes / yes | 12.95 / 11.95 | 13.13 / 13.70 | 35.87 / 36.60 | 6.15 / 7.28 | 2.32 / 2.49 | completed / completed |
| 7705 | yes / yes | 11.96 / 10.08 | 12.46 / 10.56 | 35.86 / 36.60 | 6.91 / 7.13 | 2.32 / 2.50 | completed / completed |
| 7706 | yes / yes | 13.80 / 6.08 | 14.00 / 9.57 | 35.83 / 36.61 | 6.67 / 8.60 | 2.32 / 2.50 | completed / completed |
| 7707 | yes / yes | 10.79 / 9.52 | 11.33 / 10.07 | 35.83 / 36.63 | 7.48 / 7.59 | 2.35 / 2.51 | completed / completed |
| 7708 | yes / yes | 10.61 / 14.06 | 11.39 / 14.06 | 35.84 / 36.60 | 6.83 / 6.29 | 2.32 / 2.51 | completed / completed |
| 7709 | yes / yes | 9.02 / 10.42 | 10.05 / 12.55 | 35.86 / 36.60 | 7.92 / 6.99 | 2.33 / 2.51 | completed / completed |
| 7710 | yes / yes | 11.79 / 9.16 | 12.32 / 11.91 | 35.82 / 36.59 | 7.35 / 7.70 | 2.29 / 2.50 | completed / completed |

## Where this comes from

Run once on 2027-01-01 on a Windows 10 PC (Intel Core i3-1115G4) with Python 3.11.9, torch 2.15.0, mujoco 4.0.1, mujoco-menagerie 2026.11.3 and numpy 2.4.6. The rules are in [PROTOCOL.md](PROTOCOL.md). The setup check was replaced before this run, as its Deviations section explains.

- [All rows](evidence/holdout_windows_episodes.csv), with folder names shortened. The original file on the PC has SHA-256 `897a6c3512b2aa6e561b14dab6f0264e8caeeb7b2aeca26b5d7ccbda2bcd12e4`.
- [Output of judge.py](evidence/verdict.txt)
- Weights, SHA-256: walking `6469d8960db7aa6a6d6442f6b6ccc19974e466c7ff319edfd22e4b8579c81442`, steering `5c6a97b8d2a15f6cf71ffec612938ba430462b602ae09b5a213fdc9baee51530`.

The intervals are ordinary paired 95% t-intervals, worked out after the run to help read it. They did not decide the verdict. Limits: flat ground, one speed, small start changes, simulation only. Ten passes out of ten still allows a true failure rate of up to about 26%.
