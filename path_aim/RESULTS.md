# Results: taller and on the line, on the original robot

Run once on 2027-01-01, on Linux, after the rules in [PROTOCOL.md](PROTOCOL.md) were committed (`0c8eba8`). All 170 walks are in [`evidence/`](evidence).

## Test A, the original robot: it works

Ten new starts, 7801 to 7810. All three rules were met on 10 of 10 starts.

| Mode | Passed (15°) | Passed (10°) | End off the line | Top height | Largest turn |
| --- | --- | --- | --- | --- | --- |
| `baseline` | 10/10 | 10/10 | 11.2 cm | 35.9 cm | 7.0° |
| `neural` (the setup that drifted) | 0/10 | 0/10 | 65.5 cm | 39.5 cm | 3.3° |
| `extend` (taller, no aiming) | 0/10 | 0/10 | 32.4 cm | 38.1 cm | 5.1° |
| **`aim`** | **10/10** | 0/10 | **12.5 cm** | **38.0 cm** | 10.9° |
| `aim_neural` (not judged) | 10/10 | 0/10 | 18.3 cm | 39.4 cm | 13.0° |

So the robot stands 2.2 cm taller than baseline and ends about as close to the line. Comparing `extend` with `aim` shows that the aiming makes the difference, since the legs are the same.

It does **not** pass the stricter 10° version. This is the price of the method: the robot still slides, and it stays on the line by facing a little to one side.

## Test B, eight other walking networks: it narrowly does not carry over

`aim` passed 19 of 24 walks. The rule asked for 20. `neural` passed 11.

Each cell is walks passed out of 3, with falls in brackets.

| Network | `baseline` | `neural` | `extend` | `aim` | `aim_neural` |
| --- | --- | --- | --- | --- | --- |
| 21 | 3 | 2 (1 fell) | 3 | 3 | 1 (2 fell) |
| 22 | 0 | 0 (3 fell) | 2 (1 fell) | 0 (3 fell) | 0 (3 fell) |
| 23 | 0 | 0 (3 fell) | 0 | 1 (2 fell) | 0 (3 fell) |
| 24 | 3 | 0 | 3 | 3 | 3 |
| 25 | 2 | 3 | 3 | 3 | 3 |
| 26 | 0 | 0 | 0 | 3 | 0 |
| 27 | 3 | 3 | 3 | 3 | 3 |
| 28 | 0 | 3 | 0 | 3 | 3 |
| **Total** | **11** | **11 (7 fell)** | **14 (1 fell)** | **19 (5 fell)** | **13 (8 fell)** |

- On six of the eight networks `aim` passed every walk.
- All five failures were falls, on networks 22 and 23. Those two also fell on every walk with the height network, but never in `baseline`.
- Aiming is not free: with the same legs, `extend` fell once and `aim` fell five times. On a shaky walking network, the extra turning can tip it over.

A likely reason is that no walking network here was ever trained with extended legs. Training one that way is the next thing to try. It has not been tested.

## Repeat it

```
python go2_snn_path_aim.py train
python go2_snn_path_aim.py test --modes baseline neural extend aim aim_neural --seeds 7801 7802 7803 7804 7805 7806 7807 7808 7809 7810 --tag repeat
python path_aim/judge.py original results/go2_snn_path_aim/repeat/episodes.csv
```

This needs the trained walking, steering and height networks in `results/`, which are not on GitHub. The path-aiming network takes about 20 seconds to train and writes only to `results/go2_snn_path_aim/`. Versions used: torch 2.9.1, mujoco 4.0.1, mujoco-menagerie 2026.11.3, numpy 2.4.6. Windows was not tested. Other computers will differ by a few centimetres.

Starts 7801 to 7810 are now used. A new claim needs new ones.
