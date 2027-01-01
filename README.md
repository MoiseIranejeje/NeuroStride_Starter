# NeuroStride

**Can a simulated robot dog walk and steer using brain-inspired networks, and what breaks when you change how it stands?**

NeuroStride is a simulation study of the Unitree Go2 robot dog in the [MuJoCo](https://mujoco.org/) physics simulator. Its walking and steering decisions come from spiking neural networks (SNNs), which pass information as on/off pulses, loosely like biological neurons. It is a student project for TKS Iterate. No physical robot was used.

**Contents:** [Result](#the-result) · [How it works](#how-it-works) · [What you can reproduce](#what-you-can-reproduce) · [Install](#install) · [Check the numbers](#check-the-numbers) · [Rebuild the networks](#rebuild-the-networks) · [Limits](#limits) · [Repository map](#repository-map) · [Credits](#credits)

## The result

A third spiking network was added to raise the robot's body. The robot stood taller, went farther and turned less. It also **drifted much farther sideways, and failed every trial that the original controller had passed.**

| Mean of the same three starts | Original walk | With the height network |
| --- | ---: | ---: |
| Height of the top of the robot | 35.86 cm | 39.49 cm |
| Forward distance in 8 s | 2.31 m | 3.48 m |
| Largest turn from the starting heading | 7.58° | **3.19°** (better) |
| Final sideways error | 9.42 cm | **65.33 cm** (worse) |
| Full passes | 3 of 3 | **0 of 3** |

Nothing fell: all six walks lasted the full 8 seconds. Each height-network walk failed for one reason, which was ending more than 25 cm off its line.

These numbers come from one set of trained networks. [Retrained networks](#does-it-happen-again-with-retrained-networks) gave very different amounts of drift, and some fell.

![Path of both controllers from start 7601. The original controller stays within 25 cm of the line. The height network leaves that band after about 1.4 m and ends 66 cm to the side.](dashboard/public/media/go2-seed7601-trajectory.png)

**The lesson:** heading and position are different things. A robot can face almost straight ahead and still slide sideways. Measuring only the turn would have made this failure look like a success.

### Fixed leg settings cause it too

To find out whether the height *network* was to blame, the same robot also walked with its knees straightened by a fixed amount and no height network.

| Knee setting | Forward | Largest turn | Final sideways error | Passes |
| --- | ---: | ---: | ---: | ---: |
| Original (+0.00 rad) | 2.31 m | 7.58° | 9.42 cm | 3/3 |
| +0.04 rad | 2.53 m | 8.16° | 7.89 cm | 3/3 |
| +0.08 rad | 2.73 m | 6.61° | 16.62 cm | 3/3 |
| +0.12 rad | 3.01 m | 5.32° | 32.71 cm | 0/3 |
| +0.16 rad | 3.24 m | 4.16° | 46.34 cm | 0/3 |
| Height network (about +0.20 rad) | 3.48 m | 3.19° | 65.33 cm | 0/3 |
| +0.24 rad | 3.77 m | 3.51° | 91.32 cm | 0/3 |

Large fixed settings failed in the same way, so the change in posture is enough to cause the drift. The height network's command averaged 0.2007 rad on all three starts, and its drift falls between the fixed +0.16 and +0.24 results. It may be behaving much like a fixed setting. That is an inference, not something that has been tested.

### The small +0.04 setting, tested on new starts

On the first three starts, +0.04 rad looked straighter than the original walk. That could have been luck, so the pass rules were fixed in advance and both were tested on ten new starts, using the original networks.

- **Held up:** both passed 10 of 10, and +0.04 stood 0.76 cm taller, on every start.
- **Did not hold up:** walking straighter. It finished closer to the line on only 6 of 10 starts.

The method and all 20 walks are in [pull request 4](https://github.com/MoiseIranejeje/NeuroStride_Starter/pull/4).

### Does it happen again with retrained networks?

**Often, but the size varies a lot.** To see how much the result depends on training, on 1 January 2027 Claude (an AI assistant) trained 12 replacement gait networks with the scripts here, changing only the random seeds and, for half of them, the V2 starting network. Each gait then walked the same three starts with and without the height network. The steering and height networks were the same retrained pair throughout.

| What happened when the height network was added | Gaits, out of 12 |
| --- | ---: |
| Finished, but drifted too far on all three starts (34 to 170 cm on average) | 6 |
| Fell on at least one start | 4 |
| Passed all three starts | 2 |

- **Held up:** the robot always stood taller. In the 8 gaits that never fell, it also always went farther, and in 6 of them it drifted more than the original walk.
- **Did not hold up:** less turning. Among those 8 gaits, the height network reduced the turn in only 4.
- **New:** the original walk never fell in these tests, but it was not reliable either. It passed 13 of 36 walks, against 6 of 36 with the height network.

**Why results differ so much.** Small differences while training the gait network produce robots that lean and slide differently. Swapping in a different gait network changed the height-network drift from 19 cm to 99 cm. Swapping the steering network, the height network or the software versions changed it by less than 3 cm.

So the published 65 cm is one result from a wide range. Raising the body usually makes this controller worse at holding its line, but any single number depends on which gait network was trained. All 108 walks are in [`evidence/gait-retraining-episodes.csv`](evidence/gait-retraining-episodes.csv).

### Can the robot stand taller and still hold its line?

**On the original robot, yes, with a looser limit on turning. On other trained gaits, not reliably.**

Steering only sees which way the robot faces, so it never reacts to a sideways slide. A small extra spiking network, called path aiming, fixes that blind spot. It reads the distance from the line and tells the steering network to face slightly back towards it. The legs are straightened by a fixed +0.12 rad. The pass rules were set before the test.

**Original networks, ten new starts:**

| | Original walk | Height network | Path aiming, +0.12 rad |
| --- | ---: | ---: | ---: |
| Final sideways error | 11.2 cm | 65.5 cm | **12.5 cm** |
| Height of the top of the robot | 35.9 cm | 39.5 cm | 38.0 cm |
| Largest turn | 7.0° | 3.3° | 10.9° |
| Passes, turning up to 15° allowed | 10/10 | 0/10 | **10/10** |
| Passes, turning up to 10° allowed | 10/10 | 0/10 | **0/10** |

The rest of this page uses the 10° limit, and on this robot path aiming missed it every time. It holds the line by facing a little to one side, so it turns more.

**Eight newly trained gaits, three starts each:** path aiming passed 19 of 24 walks at the 15° limit, against 11 of 24 for both the original walk and the height network. The target set in advance was 20, so this **narrowly failed** the test. All five failures were falls, on two of the gaits. With the same legs and no aiming, the robot fell once, so aiming can tip over a shaky gait.

The distance from the line comes from the simulator. A real robot would have to estimate it. The method and all 170 walks are in [pull request 6](https://github.com/MoiseIranejeje/NeuroStride_Starter/pull/6).

## How it works

The simulator updates the physics 500 times a second. The controller makes 50 decisions a second. Each decision goes through these steps:

```
1. Sense    joint angles, body tilt, height and speed
2. Steer    "yaw" spiking network: heading error  -> how fast to turn
3. Walk     "gait" spiking network: sensors + turn -> 12 joint targets
4. Posture  optional: height spiking network or a fixed offset straightens the legs
5. Move     ordinary motor control turns joint targets into limited torques
```

**What a spiking neuron does here.** It keeps a running total of its input. The total leaks away a little at each step. When it crosses a threshold, the neuron sends a pulse and the total drops. Counting the pulses gives a number the robot can use.

**How the networks learned.** They learned by imitation, not by trial and error:

- The **gait network** copied a pretrained conventional network, the "teacher". It was then corrected on situations it got itself into, a method called DAgger. That matters because a small copying error moves the robot into positions the teacher never showed it. Versions V1 to V6 are successive rounds of this.
- The **yaw network** copied a tuned steering formula.
- The **path aiming network**, used only in the last experiment above, copied a simple formula: the farther off the line, the more to face back towards it.
- The **height network** copied this rule: if the body is low, straighten the legs more; if it is already rising, ease off.

The gait and yaw networks stayed frozen while posture was tested, so posture was the only thing changed on purpose.

**What counts as a pass.** A walk must meet all five conditions:

1. last the full 8 seconds
2. go at least 1.5 m forward
3. finish within 25 cm of the line sideways
4. keep the body reference point at least 18 cm high
5. never turn more than 10° from the starting heading (the path aiming test also reports a looser 15° limit)

**A note on words.** This is a *hybrid* controller. The spiking networks run as ordinary software, and conventional control drives the motors. No living neurons or special chips are involved, and energy use was not measured.

## What you can reproduce

> **The trained networks behind the published results are not in this repository.** The final gait network (V6), the yaw network (yaw5), the height network, the training data and the raw replays were saved under `results/`, which Git is set to ignore. The originals still exist in a private backup, and their fingerprints match the ones saved with the experiment. You cannot rerun the published walks from a clone. You can check the recorded numbers, or train replacements.

| What | From a fresh clone? |
| --- | --- |
| Check every published average against the 24 recorded rows | **Yes**, no install needed |
| Watch a clip of every recorded walk | **Yes**, in [`dashboard/public/media/episodes`](dashboard/public/media/episodes) |
| Rerun the published walks exactly | **No**, the trained networks are missing |
| Train replacement networks and repeat the experiment | **Yes**, but expect quite different numbers, as shown above |
| Run an early gait network (V2) that falls over | **Yes**, it is inside `NeuroStride_Go2_V2_Visual_Lab.zip` |
| Measure the robot standing still in each posture | **Yes** |
| Run the earlier Ant experiments | **Yes**, their trained networks are in [`training/`](training) |

## Install

You need 64-bit **Python 3.11**, Git, and about 6 GB of free disk space. No graphics card is needed.

**Windows (PowerShell)**

```powershell
git clone https://github.com/MoiseIranejeje/NeuroStride_Starter.git
cd NeuroStride_Starter
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements_go2.txt
```

If PowerShell refuses to run `Activate.ps1`, skip that line and type `.\.venv\Scripts\python.exe` wherever this page says `python`.

**Linux or macOS**

```bash
git clone https://github.com/MoiseIranejeje/NeuroStride_Starter.git
cd NeuroStride_Starter
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements_go2.txt
```

**Check that it works.** The first run downloads the robot model, so stay online. This stands the robot up in four postures, with no window and no trained network:

```bash
python go2_standing_height_calibration.py
```

The last line of measurements, for 0.24 rad, should show a top height of `0.4038` and a base height of `0.3158`. These are the reference heights used in the study.

`requirements_go2.txt` covers the robot dog scripts. Its main versions match a Python environment kept with the original networks. The earlier Ant experiments use [`requirements.txt`](requirements.txt) and [`requirements_m2.txt`](requirements_m2.txt), and all three files can be installed together.

## Check the numbers

Each row in these files is one walk. GitHub shows them as tables.

- [Height network study](dashboard/src/evidence/development-episodes.csv): `baseline`, `fixed16`, `fixed24`, `neural`
- [Fixed setting study](dashboard/src/evidence/extension_scan-episodes.csv): `baseline`, `fixed04`, `fixed08`, `fixed12`

Try one by hand. In the first file, the `neural` rows have `sideways_m` values of 0.65973, 0.67511 and 0.62499. Their mean is 0.6533 m, the 65.33 cm in the table above. Every one is over 0.25, which is why `pass_10deg` is `False`.

Both files contain the same three baseline walks, so the 24 rows describe 21 different walks. The [evidence guide](dashboard/ITERATE_EVIDENCE.md) explains each column and links the recordings.

## Rebuild the networks

> **Use a fresh clone.** These commands write to `results/`. In a folder that still holds the original networks, they would overwrite them.

**1. Download the teacher.** On Windows, run this in Git Bash, which comes with Git. The script checks that the files are the expected ones.

```bash
bash go2_cpu_reference/rl-locomotion-learning-main/download_policy.sh
```

**2. Train the gait network.** The V2 network comes from the zip. V1 is trained only to collect walks that need correcting. V3 to V6 are then trained in order, each starting from the version before.

```bash
python -m zipfile -e NeuroStride_Go2_V2_Visual_Lab.zip .
python go2_collect_teacher.py
python go2_collect_steering_v4.py
python train_go2_snn_v1.py
python go2_collect_dagger_v2.py
python train_go2_snn_v3.py
python train_go2_snn_v4.py
python go2_v5_steering.py train
python go2_collect_slope_v6.py
python go2_train_and_test_v6.py train
```

**3. Train the yaw and height networks.**

```bash
python go2_snn_yaw_distillation.py train
python go2_yaw5_fasttrack.py sweep
python go2_yaw5_fasttrack.py distill
python go2_snn_upright_walk.py train
```

**4. Repeat both studies.**

```bash
python go2_snn_upright_walk.py test --modes baseline fixed16 fixed24 neural --tag rebuilt
python go2_knee_extension_probe.py test --tag rebuilt
```

The whole sequence took between 3 and 10 minutes on a 4-core Linux computer. Results are saved as `episodes.csv` and `summary.json` in `results/go2_snn_upright_walk/rebuilt/` and `results/go2_knee_extension_probe/rebuilt/`. To watch a walk live, on a computer with a screen, add `--viewer` and choose one mode and one seed.

**Why the numbers differ.** Training involves many tiny calculations, and their rounding can change with the computer or even the number of processor threads used. Each network also learns from data produced by the one before, so small differences grow.

**If you have the original `results/` folder,** you can rerun the published walks. Always give a new `--tag`, because the default one overwrites the original results:

```bash
python go2_snn_upright_walk.py test --modes baseline neural --seeds 7601 --tag review_7601_a
```

**Do not expect an exact match.** With the original networks and the same package versions, a Linux computer gave:

| Start 7601, final sideways error | Published | Rerun on Linux |
| --- | ---: | ---: |
| Original walk | 9.52 cm | 13.80 cm |
| Height network | 65.97 cm | 66.24 cm |

A Windows computer gave 13.16 cm for the original walk. Computers round numbers very slightly differently, and each footstep magnifies the gap. So a few centimetres on one start means little, while the gap of about 50 cm between the two controllers is real for these networks.

## Limits

- **Three starts for the main result.** They were also used during development, so they are not an independent test. The +0.04 setting and path aiming were each tested on ten new starts.
- **Not exact across computers.** The same walk can end a few centimetres away on another computer.
- **One setting.** Flat ground at a requested speed of 0.45 m/s. The project also tried gentle slopes, but those results are not in this repository.
- **Cause unknown.** The drift follows posture, but why it goes sideways has not been measured. Foot slip and uneven forces are possible causes.
- **Depends on the trained gait.** Retrained gaits drifted by very different amounts, and some fell, as [described above](#does-it-happen-again-with-retrained-networks).
- **No claim** of energy savings, of beating conventional networks, or of working on a real robot.

The next useful step is to train a gait with straighter legs from the beginning, since none of these gaits practised that way. It may reduce the falls, but that has not been tested.

## Repository map

| Path | What it is |
| --- | --- |
| `go2_snn_upright_walk.py` | Main experiment: trains and tests the height network |
| `go2_knee_extension_probe.py` | Fixed knee settings |
| `go2_yaw5_fasttrack.py`, `go2_snn_yaw_distillation.py` | Steering network |
| `train_go2_snn_v1.py` to `go2_train_and_test_v6.py` | Gait network versions |
| `go2_collect_*.py` | Training data from the teacher and from corrected walks |
| [`dashboard/`](dashboard) | Results website, recorded data and clips ([guide](dashboard/README.md)) |
| `evidence/` | Every walk from the 12 retrained gaits |
| `go2_cpu_reference/` | Third-party project that supplies the teacher |
| [`README_M1.md`](README_M1.md), [`README_M2.md`](README_M2.md), `training/` | Earlier work: a simpler four-legged "Ant" robot and a conventional network |
| [V2 notes](README_NeuroStride_Go2_V2_Visual_Lab.md), [V3 notes](README_NeuroStride_Go2_V3.md) | Notes from earlier gait versions, when walking was not yet working |

## Credits

**Who did what**

- **Project author ([MoiseIranejeje](https://github.com/MoiseIranejeje)):** brought the ideas, guided the work, and judged the results. In the original study, the author personally ran the code and tests in PowerShell, rather than leaving that to an AI agent.
- **Code for the original study:** written by AI, mainly OpenAI Codex, under the author's direction.
- **Follow-up work on 1 January 2027:** the tests on new starts, the retraining, the path aiming network and this README were coded, run and written by Claude, an AI assistant, at the author's direction.

**What it builds on**

- **Teacher network and reference code:** [Ashfak-Kausik/rl-locomotion-learning](https://github.com/Ashfak-Kausik/rl-locomotion-learning), based on [walk-these-ways](https://github.com/Improbable-AI/walk-these-ways). The teacher was not trained in this project. The Go2 scripts also follow its sensor layout and starting joint pose.
- **Robot model:** Unitree Go2 from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie).
- **Background reading:** Jiang et al., [*Fully Spiking Neural Network for Legged Robots*](https://arxiv.org/html/2310.05022v2). This project does not reproduce that paper.

This repository does not have a licence file yet.
