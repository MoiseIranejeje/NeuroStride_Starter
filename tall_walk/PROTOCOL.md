# Can a retrained walking network stand tall without sliding?

**Status: run on 2027-01-01. See [RESULTS.md](RESULTS.md).** These rules were written before the runs they judge. Any deviation is added at the bottom.

## The idea in plain words

The walking network learns by copying a teacher, so there is no reward to add a penalty to. Checking the teacher showed that **it slides too**: asked to walk straight ahead, it ended about 18 cm to the left. Our network copied that.

The teacher also understands two commands we never used: "sidestep" and "stand at this height". So step 3 of the plan is done through the teacher's answers. During training, whenever the robot is off its line, the teacher is told to sidestep back. Our network copies those answers, but is not told the distance, so the correction has to become part of how it walks. Height uses the teacher's own height command instead of bending the knees by a fixed amount.

## Setups, each adding one plan step

| Setup | Added |
| --- | --- |
| `A_copy` | copies the teacher at full height (+0.15 m command) |
| `B_straight` | step 3: teacher steps back to the line, `-3 x metres`, at most 0.3 m/s |
| `C_gentle` | step 4: surrogate slope 4 to 2, learning rate 0.002 to 0.001, 8 to 16 time steps |
| `D_inputs` | step 5: the middle 90% of each input scaled to -2..2 |
| `E_neurons` | step 6: trainable threshold and leak per neuron |
| `F_curriculum` | step 7: normal height first, then up in small steps |

Every setup gets the same practice: 8 rounds of 4 walks. The network saved is always the last one, never the best one. Steering is the frozen yaw5 network. The original networks are not changed.

## What is run

**Round 1.** Six setups, training seeds 1 to 5, each tested on the same ten new starts, **9101 to 9110**: 300 walks. Flat ground, 0.45 m/s, 8 s.

**Round 2.** Picking the best of six can be luck. So the setup with the most passes in Round 1 (a tie goes to the smaller average sideways error) is trained again with five new training seeds, 11 to 15, and tested on ten other starts, **9201 to 9210**. Round 2 decides the verdict.

## Rules

A walk passes the v1 rule if it lasts 8 s, goes at least 1.5 m, ends within 25 cm of the line, keeps the body reference at or above 18 cm, and stays within 10° of straight ahead.

A setup **meets the goal** only if it is:

1. **Reliable:** at least 90% of walks pass, and every trained network passes at least 8 of 10.
2. **Tall:** average top height at least 38.5 cm (the original walks at 35.9).
3. **Straight:** average final sideways error at most 11.4 cm, which is what the original managed at normal height in the 30-start benchmark.

Averages use finished walks. Falls are counted and count as failures. Also reported: body roll and pitch, and how much joint targets jump between decisions, as measures of clean movement.

One trial run each of A, B, D and F (training seed 90, starts 7601 to 7603) was seen before these rules were written. They are not part of the results.

## Limits

Simulation, flat ground, one speed in the test. The setups are added in order, so each step is only judged on top of the ones before it.

## Deviations

None to the rules. Added after Round 1, and not judged: setup `G_curriculum2`, two other speeds, and the original networks on the Round 2 starts.
