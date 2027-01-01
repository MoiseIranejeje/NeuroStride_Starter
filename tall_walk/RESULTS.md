# Results: tall, straight, and repeatable

Run on 2027-01-01, on Linux, after the rules in [PROTOCOL.md](PROTOCOL.md) were committed (`9b3a03a`). Every walk is in [`evidence/`](evidence). Nothing fell in any of these runs of the retrained networks.

## Verdict (Round 2): the goal is met

`C_gentle` (plan steps 3 and 4) was trained again with five new training seeds and tested on ten new starts, 9201 to 9210. The original networks walked the same starts for comparison.

| | Passed v1 rule | Sideways at the end | Largest turn | Top height |
| --- | --- | --- | --- | --- |
| Original, normal height | 10/10 | 11.1 cm | 6.9° | 35.9 cm |
| Original + height network | 0/10 | 65.1 cm | 3.4° | 39.5 cm |
| Original + path aiming (+0.12 rad legs) | 0/10 | 12.1 cm | 11.0° | 38.0 cm |
| **`C_gentle`, five networks** | **50/50** | **3.0 cm** (worst 5.9) | 6.2° | **39.4 cm** |

All five networks passed 10 of 10.

## Round 1: what each plan step did

Five networks per setup, ten starts each (9101 to 9110).

| Setup | Passed | Per network | Sideways | Largest turn | Top height | Meets the goal |
| --- | --- | --- | --- | --- | --- | --- |
| `A_copy` | 50/50 | 10 10 10 10 10 | 7.8 cm | 5.5° | 39.7 cm | yes |
| `B_straight` (+ step 3) | 47/50 | 10 7 10 10 10 | 3.9 cm | 7.0° | 39.4 cm | no, one network had 7 |
| **`C_gentle` (+ step 4)** | **50/50** | 10 10 10 10 10 | **2.3 cm** | 5.9° | 39.4 cm | **yes** |
| `D_inputs` (+ step 5) | 50/50 | 10 10 10 10 10 | 5.2 cm | 6.8° | 39.4 cm | yes |
| `E_neurons` (+ step 6) | 50/50 | 10 10 10 10 10 | 3.2 cm | 6.1° | 39.4 cm | yes |
| `F_curriculum` (+ step 7) | 0/50 | 0 0 0 0 0 | 24.8 cm | 14.1° | 38.8 cm | no |

In plain words:

- **The biggest gain is not on the plan's list.** Even `A_copy` passes every walk at full height. It uses the teacher's own "stand taller" command and is trained while standing tall. Before, the knees were bent by a fixed amount that the walking network had never practised.
- **Step 3 halved the slide**, from 7.8 to 3.9 cm.
- **Step 4 made that dependable.** The one weak network of `B_straight` disappeared.
- **Steps 5 and 6 showed no clear extra gain here.** The walk was already passing every time, so this test cannot show much improvement.
- **Step 7 did worse.** See below.

Body rocking was about the same in all passing setups: roll 1.4° to 1.5°, pitch about 6°.

## Why did raising the body in small steps fail?

Partly because of how it was combined with step 5. Input scaling was set from the first round, when the robot was only at normal height, so tall postures fell outside the scaled range. That is a flaw in `F_curriculum` as built here, so 0/50 is not a fair verdict on curricula.

After Round 1 a second version was tried, `G_curriculum2`: steps 3, 4 and 7, with scaling set from teacher walks at every height. Three networks passed 20 of 30 walks (0, 10, 10). That is better, but still worse than practising at full height from the start. Both versions also get fewer practice walks at full height (2 or 3 rounds of 8), which is a likely reason. This check was exploratory.

## Other speeds (exploratory)

The five Round 2 networks walked three starts each at two other speeds: 15 of 15 passed at 0.35 m/s and 13 of 15 at 0.55 m/s. Both misses came from one network that turned more than 10°.

## Limits

- Simulation only, flat ground, short 8-second walks.
- The networks copy a pretrained non-spiking teacher. This is not reinforcement learning.
- "Five networks times ten starts" is closer to five independent trials than fifty, because walks by the same network are alike.
- Steering still uses the frozen yaw5 network, and heading comes from the simulator.
- Energy use has not been measured.

## Repeat it

```
bash go2_cpu_reference/rl-locomotion-learning-main/download_policy.sh
python go2_tall_walk.py train --setup C_gentle --seed 11
python go2_tall_walk.py test --setup C_gentle --seed 11 --starts 9201 9202 9203 9204 9205 9206 9207 9208 9209 9210 --tag repeat
```

One network takes about 4 minutes to train on one CPU core and is saved in `results/go2_tall_walk/`. The yaw5 steering network must be in `results/`. Used: torch 2.9.1, mujoco 4.0.1, mujoco-menagerie 2026.11.3, numpy 2.4.6. Windows was not tested.

Starts 9101 to 9110 and 9201 to 9210 are now used.
