# Can the robot stand taller and still hold its line?

**Status: run on 2027-01-01. See [RESULTS.md](RESULTS.md).** These rules were committed before the test was run and must not change after results are seen. Any deviation is added at the bottom.

## The idea in plain words

The steering network only sees which way the robot faces. Standing taller makes the robot slide sideways while still facing forward, so steering never reacts.

[`go2_snn_path_aim.py`](../go2_snn_path_aim.py) adds one small spiking network. It reads how far the robot is from its line and answers which way it should face: 10 cm to the left means aim 6° to the right, never more than 12°. The frozen steering network then turns the robot to that heading. The legs are also extended by 0.12 rad.

The network learned to copy the formula `clip(-60 x metres, +/-12)` degrees. That is supervised imitation, not reinforcement learning.

## How the settings were chosen

The numbers 60, 12 and 0.12 were picked after looking at four walking networks (the original, and three rebuilt ones) on starts 7601 to 7603 and 7611 to 7613. Some of the success there may be luck, so those results do not count as evidence.

## What is run

| Mode | Legs | Path aiming |
| --- | --- | --- |
| `baseline` | normal | no |
| `neural` | spiking height network (the published setup that drifted) | no |
| `extend` | +0.12 rad | no |
| `aim` (**the one being judged**) | +0.12 rad | yes |
| `aim_neural` | spiking height network | yes |

Flat ground, 0.45 m/s command, 8 s. A walk passes (`pass_15deg`) if it lasts 8 s, goes at least 1.5 m forward, ends within 25 cm of the line, never turns more than 15°, and the torso reference never drops below 18 cm. The study's stricter 10° version is reported too. `aim` often turned 10° to 12° while choosing the settings, so it is expected to miss that one on the original robot.

**Test A, the original robot:** original walking, steering and height networks, ten new starts (7801 to 7810).
It **works** only if all three hold on at least 9 of 10 starts:

1. `aim` passes.
2. `aim` stands at least 1.5 cm taller than `baseline`.
3. `aim` strays less from the line (`peak_cross_track_m`) than `neural`.

**Test B, other robots:** eight walking networks trained from scratch for this test with seed offsets 21 to 28, three starts each (7801 to 7803). None had been run with any of these modes when this was written.
It **carries over** only if `aim` passes at least 20 of 24 walks, and more walks than `neural`.

All walks are reported, falls included. Each test is run once.

## Limits

Simulation only, flat ground, one speed. The distance from the line comes from the simulator; a real robot would have to estimate it. Three starts on the same walking network are very alike, so Test B is closer to eight trials than to 24.

## Deviations

None. To save time, Test A was run as two halves of five starts and the tables joined.
