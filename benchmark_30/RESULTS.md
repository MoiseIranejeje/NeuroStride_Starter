# Results

## 30-start benchmark: both settings pass 30 of 30

| Measure | Baseline | +0.04 rad |
| --- | --- | --- |
| Pass rate (95% range) | 30/30 = 100% (89 to 100%) | 30/30 = 100% (89 to 100%) |
| Fall rate (95% range) | 0/30 = 0% (0 to 11%) | 0/30 = 0% (0 to 11%) |
| Other early stops | 0 | 0 |
| Heading error, peak, degrees: mean (min to max) | 7.03 (5.95 to 8.32) | 7.46 (5.01 to 8.52) |
| Final sideways error, cm: mean (min to max) | 11.38 (7.86 to 15.12) | 10.41 (5.83 to 15.66) |
| Peak sideways drift, cm: mean (min to max) | 12.35 (10.10 to 15.72) | 11.67 (7.98 to 15.66) |
| Top height, cm: mean (min to max) | 35.85 (35.81 to 35.88) | 36.60 (36.57 to 36.63) |
| Forward distance, m: mean (min to max) | 2.320 (2.294 to 2.342) | 2.508 (2.491 to 2.538) |

Passes per batch (baseline, +0.04 rad): 10, 10; 10, 10; 10, 10

Failed walks: 0 of 60

**How to read it**
- No walk fell or failed, so the true failure rate of each setting could still be as high as about 11%.
- Pass rate cannot tell the two settings apart, or show that a later change is better. Compare later changes on sideways error, heading error and height as well.
- +0.04 rad is 0.76 cm taller and goes 19 cm farther. It turns slightly more: 0.43° more on average (95% range 0.09 to 0.77°).
- It ended closer to the line on 20 of 30 starts, by 1.0 cm on average. The 95% range, 2.0 cm less to 0.04 cm more, just includes no difference.
- All 60 walks ended on the same side of the line, so the drift is a steady bias, not random scatter. No walk stayed within 5° of its heading.
- This tests one trained walking network on 30 starting poses. It is not a pass rate across 30 separately trained networks.

Run on 2027-01-01 on cloud Linux with Python 3.11, torch 2.15.0, mujoco 4.0.1, mujoco-menagerie 2026.11.3 and numpy 2.4.6. The rules were saved first, in [README.md](README.md), which also logs the crashed attempt on the PC. Every row is in [evidence/](evidence/). The ranges for differences are paired 95% t-intervals worked out afterwards.

## All 60 walks (baseline / +0.04)

| Seed | Pass | Peak heading deg | Final sideways cm | Peak drift cm | Top height cm | Forward m |
| --- | --- | --- | --- | --- | --- | --- |
| 9001 | yes / yes | 6.31 / 8.20 | 12.30 / 5.83 | 13.22 / 9.04 | 35.81 / 36.63 | 2.30 / 2.50 |
| 9002 | yes / yes | 7.57 / 6.54 | 11.36 / 11.67 | 12.65 / 12.28 | 35.87 / 36.62 | 2.33 / 2.51 |
| 9003 | yes / yes | 7.61 / 7.05 | 8.82 / 11.63 | 10.37 / 12.31 | 35.87 / 36.60 | 2.33 / 2.50 |
| 9004 | yes / yes | 7.66 / 5.01 | 9.91 / 15.66 | 10.54 / 15.66 | 35.84 / 36.59 | 2.32 / 2.51 |
| 9005 | yes / yes | 6.28 / 7.33 | 13.03 / 11.09 | 13.32 / 12.14 | 35.83 / 36.58 | 2.32 / 2.51 |
| 9006 | yes / yes | 7.72 / 7.82 | 9.33 / 9.25 | 10.18 / 10.53 | 35.83 / 36.60 | 2.30 / 2.50 |
| 9007 | yes / yes | 6.95 / 7.15 | 13.15 / 9.88 | 15.26 / 12.52 | 35.85 / 36.60 | 2.32 / 2.50 |
| 9008 | yes / yes | 7.35 / 7.24 | 11.56 / 10.42 | 13.13 / 11.90 | 35.88 / 36.60 | 2.34 / 2.49 |
| 9009 | yes / yes | 7.05 / 7.43 | 11.54 / 9.20 | 12.30 / 11.73 | 35.82 / 36.62 | 2.31 / 2.52 |
| 9010 | yes / yes | 6.41 / 7.61 | 9.88 / 12.50 | 11.39 / 12.55 | 35.82 / 36.59 | 2.31 / 2.52 |
| 9011 | yes / yes | 6.76 / 7.02 | 13.52 / 11.97 | 13.91 / 12.58 | 35.84 / 36.59 | 2.29 / 2.50 |
| 9012 | yes / yes | 6.55 / 7.17 | 12.39 / 11.14 | 13.18 / 11.21 | 35.86 / 36.59 | 2.32 / 2.50 |
| 9013 | yes / yes | 6.16 / 7.06 | 11.79 / 10.27 | 12.03 / 11.42 | 35.86 / 36.61 | 2.34 / 2.49 |
| 9014 | yes / yes | 6.94 / 7.80 | 10.33 / 11.56 | 11.71 / 12.71 | 35.84 / 36.62 | 2.32 / 2.54 |
| 9015 | yes / yes | 7.03 / 6.92 | 9.67 / 12.32 | 10.70 / 12.41 | 35.87 / 36.61 | 2.33 / 2.51 |
| 9016 | yes / yes | 6.15 / 7.71 | 15.12 / 9.04 | 15.72 / 12.72 | 35.86 / 36.61 | 2.33 / 2.53 |
| 9017 | yes / yes | 7.31 / 7.67 | 10.19 / 10.23 | 11.39 / 11.27 | 35.83 / 36.58 | 2.30 / 2.50 |
| 9018 | yes / yes | 7.26 / 8.00 | 8.85 / 9.15 | 10.11 / 10.21 | 35.85 / 36.61 | 2.31 / 2.52 |
| 9019 | yes / yes | 7.39 / 6.87 | 12.03 / 13.29 | 12.44 / 13.73 | 35.83 / 36.60 | 2.32 / 2.53 |
| 9020 | yes / yes | 6.31 / 7.95 | 12.84 / 8.48 | 13.32 / 9.71 | 35.84 / 36.61 | 2.32 / 2.51 |
| 9021 | yes / yes | 6.98 / 7.24 | 11.78 / 10.16 | 12.71 / 11.34 | 35.82 / 36.59 | 2.30 / 2.51 |
| 9022 | yes / yes | 8.32 / 7.59 | 8.78 / 9.58 | 10.45 / 10.52 | 35.87 / 36.60 | 2.32 / 2.53 |
| 9023 | yes / yes | 7.47 / 8.24 | 7.86 / 6.27 | 10.10 / 7.98 | 35.86 / 36.60 | 2.34 / 2.50 |
| 9024 | yes / yes | 7.24 / 8.52 | 11.57 / 7.12 | 12.01 / 9.30 | 35.84 / 36.60 | 2.30 / 2.50 |
| 9025 | yes / yes | 5.95 / 7.40 | 14.10 / 9.74 | 14.85 / 11.21 | 35.83 / 36.60 | 2.32 / 2.50 |
| 9026 | yes / yes | 7.37 / 7.66 | 12.14 / 11.84 | 13.20 / 12.57 | 35.85 / 36.60 | 2.34 / 2.52 |
| 9027 | yes / yes | 7.36 / 8.22 | 12.59 / 11.04 | 13.48 / 13.54 | 35.85 / 36.61 | 2.34 / 2.50 |
| 9028 | yes / yes | 6.90 / 7.63 | 12.16 / 12.07 | 12.27 / 13.68 | 35.85 / 36.57 | 2.33 / 2.49 |
| 9029 | yes / yes | 7.88 / 8.38 | 9.68 / 6.82 | 11.09 / 8.15 | 35.87 / 36.60 | 2.33 / 2.51 |
| 9030 | yes / yes | 6.64 / 7.32 | 13.10 / 13.05 | 13.37 / 13.25 | 35.86 / 36.59 | 2.34 / 2.50 |
