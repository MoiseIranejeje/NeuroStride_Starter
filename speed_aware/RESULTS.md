# Results: it drifts less, but the spiking head missed its turning rule

Run on 2027-01-01 on Linux, original networks, both frozen. Rules: [PROTOCOL.md](PROTOCOL.md), committed before each run (`git log` shows the order). Every walk is in [`evidence/`](evidence).

## 1. Diagnostic: passed, narrowly

90 walks, starts 7001 to 7005. All three gates were met.

| Speed | Strength picked | Peak sideways error, before | After |
| --- | --- | --- | --- |
| 0.35 m/s | 1.0 | 8.3 cm | 8.1 cm |
| 0.55 m/s | 2.0 | 10.9 cm | 8.3 cm |
| **Average** | | **9.6 cm** | **8.2 cm (-15.2%, gate 15%)** |

- Nearly all of the gain is at 0.55 m/s. At 0.35 m/s, stronger correction does cut the error, but it turns the robot past the 12 degree limit.
- It passed only because strengths above the old sweep's maximum of 1.25 were tried. With the old range the cut would have been about 9%.

## 2. Spiking head on ten new starts: does not meet the rule

Trained because the gates passed. Tested once on starts 7101 to 7110.

| Speed | Mode | Safe | Peak sideways | Final sideways | Largest turn (average) |
| --- | --- | --- | --- | --- | --- |
| 0.35 | baseline | 10/10 | 8.8 cm | 5.6 cm | 10.2° |
| 0.35 | formula | 9/10 | 8.2 cm | 3.9 cm | 11.2° |
| 0.35 | **spiking head** | **5/10** | 7.7 cm | 2.9 cm | 11.7° |
| 0.55 | baseline | 10/10 | 13.0 cm | 12.4 cm | 5.5° |
| 0.55 | formula | 10/10 | 9.0 cm | 3.9 cm | 9.1° |
| 0.55 | **spiking head** | **10/10** | 8.5 cm | 3.4 cm | 8.6° |

| Rule | Needed | Result |
| --- | --- | --- |
| Peak sideways error, both speeds | at least 15% lower | 25.5% lower: met |
| Safe walks at each speed | at least 9 of 10 | 5 of 10 at 0.35 m/s: **not met** |

"Safe" means at most 12 degrees of turning at 0.35 m/s and 10 degrees at 0.55 m/s. The five misses turned 12.2 to 12.9 degrees. Nothing fell, and all 20 walks passed the 15 degree test. The baseline already turns about 10 degrees at 0.35 m/s, so there is little room to steer more.

So the head works at 0.55 m/s and not, by these rules, at 0.35 m/s.

## 3. Exploration: taller legs

Not judged. Starts 7001 to 7005, five walks per row and speed. `path aiming` is the spiking network from PR 6. Final sideways distance, with 15 degree passes:

| Legs | Top height | Steering | 0.35 m/s | 0.55 m/s |
| --- | --- | --- | --- | --- |
| +0.04 rad | 36.6 cm | none | 3.9 cm, 5/5 | 12.5 cm, 5/5 |
| | | speed-aware head | 2.7 cm, 5/5 | 5.4 cm, 5/5 |
| | | path aiming | 3.2 cm, 5/5 | 1.4 cm, 5/5 |
| +0.12 rad | 38.1 cm | none | 22.1 cm, 5/5 | 28.3 cm, 0/5 |
| | | speed-aware head | 13.0 cm, 5/5 | 20.0 cm, 5/5 |
| | | path aiming | 10.1 cm, 5/5 | 6.9 cm, 5/5 |
| height network | 39.4 cm | none | 64.2 cm, 0/5 | 56.3 cm, 0/5 |
| | | speed-aware head | 57.8 cm, 0/5 | 50.9 cm, 0/5 |
| | | path aiming | 28.1 cm, 1/5 | 14.2 cm, 5/5 |

The speed-aware head is too weak for the tallest stance: its output is capped at 0.15 rad/s, and the steering network turns the robot back towards straight ahead. Path aiming changes which heading the steering network aims for, so the two do not fight. That explanation fits the numbers but was not tested separately.

Both still turn the robot to make up for a slide. Neither removes the slide.

## Limits

Simulation, flat ground, one walking network. Starts 7101 to 7110 are now used. Other computers will differ by a few centimetres.

## Repeat it

```
python go2_snn_speed_aware_lateral.py diagnose
python go2_snn_speed_aware_lateral.py train
python go2_snn_speed_aware_lateral.py test --seeds 7101 7102 7103 7104 7105 7106 7107 7108 7109 7110
```

This needs the trained walking and steering networks in `results/`, which are not on GitHub. Versions used: torch 2.9.1, mujoco 4.0.1, mujoco-menagerie 2026.11.3, numpy 2.4.6.
