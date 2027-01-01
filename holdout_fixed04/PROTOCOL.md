# Does the +0.04 rad leg setting hold up on ten new starts?

**Status: run on 2027-01-01. See [RESULTS.md](RESULTS.md).** The setup check was replaced before the run (see Deviations). This file was committed before any result on the new seeds existed.
The rules below must not change after results are seen. Any deviation is added at the bottom, with a date, and never by editing the rules.

## The idea in plain words

`fixed04` adds 0.04 rad (about 2.3°) to each knee target and takes 0.02 rad off each thigh target, so the robot stands slightly taller. Everything else, including both spiking networks, is unchanged.

It was picked *after* looking at seeds 7601, 7602 and 7603. When you choose the best of several options on the same data, some of its advantage may be luck. That is why it needs starts nobody has looked at. This is called a **holdout test**.

- **Seed:** a number that fixes the small random nudge to the joints (standard deviation 0.012 rad) and body height (up to ±5 mm) at the start. Same seed, same start.
- **Paired test:** both settings walk from the *same* ten starts, so we compare each start with itself. The difference then comes from the setting, not from an easier start.
- **Rules first:** the definition of success is written before the results, so it cannot be bent to fit them.

## What is run

| Item | Fixed value |
| --- | --- |
| Settings | `baseline`, `fixed04` |
| New seeds | 7701 to 7710 (reserved as the holdout in the script's own notes) |
| Walk | flat ground, 0.45 m/s command, 8 s |
| Total | 20 walks, all reported, including falls |

Seeds 7701 to 7710 appear in the repository only as that reservation, but local results are not on GitHub. Before running, search the local `results/` folder for them. If any was already run, use **7801 to 7810** for all ten instead and record that here. Choose by whether files exist, without opening their contents.

## Step 1: check the setup (the gate)

The robot networks are not on GitHub, so first show that the weights and software reproduce the published walks for seeds 7601 to 7603. Every one of the six walks must match the published row: same 10° pass result, final sideways position and peak sideways drift within 2 cm, forward distance within 5 cm, peak yaw within 1°, mean top height within 0.5 cm.

If the gate fails, **stop and do not run the new seeds**. Fix the versions or weights first.

## Step 2: the rules

A single walk passes, as in the earlier study, if it lasts 8 s, goes at least 1.5 m forward, ends within 25 cm sideways, keeps the torso reference at or above 18 cm, and stays within 10° of its starting heading (`pass_10deg`).

The setting **holds up** only if all three are true:

1. **Reliable:** `fixed04` passes at least 9 of 10, and at least as many as `baseline`.
2. **No extra drift:** the average paired change in peak sideways drift (`peak_cross_track_m`) is zero or lower.
3. **Taller:** the average paired gain in top height is at least 0.5 cm, with a gain on at least 9 of 10 starts. (It was about 0.75 cm on the first three.)

If any fails, it **does not hold up** and `baseline` stays the default.

**Separate claim, "it ends closer to the line":** supported only if final sideways error (`abs(sideways_m)`) is smaller on at least 9 of 10 starts. If the setting made no difference, that would happen by luck about 1% of the time (11 in 1024). This does not decide the main verdict.

Walks that stop early count as failed walks in rule 1. Rule 2 uses only starts where both walks finished, because a short walk has less time to drift. In rule 3 and the separate claim, an unfinished pair counts as no gain.

Also reported, without deciding anything: peak yaw, forward distance, and sideways error per metre, since `fixed04` walked farther in the earlier test.

## Commands (repository root, Windows PowerShell)

```powershell
.\.venv\Scripts\python.exe go2_knee_extension_probe.py test --modes baseline fixed04 --seeds 7601 7602 7603 --speeds 0.45 --seconds 8 --tag gate_fixed04
.\.venv\Scripts\python.exe holdout_fixed04\judge.py gate results\go2_knee_extension_probe\gate_fixed04\episodes.csv
# Only if the gate passes:
.\.venv\Scripts\python.exe go2_knee_extension_probe.py test --modes baseline fixed04 --seeds 7701 7702 7703 7704 7705 7706 7707 7708 7709 7710 --speeds 0.45 --seconds 8 --tag holdout_fixed04
.\.venv\Scripts\python.exe holdout_fixed04\judge.py verdict results\go2_knee_extension_probe\holdout_fixed04\episodes.csv
```

Files needed in `results/`: `go2_snn_v6/go2_snn_v6_best.pt` (walking) and `go2_yaw5_fasttrack/yaw5_spiking_controller.pt` (steering). The probe writes their SHA-256 fingerprints to `manifest.json`; keep that, the CSVs, and the Python, torch, mujoco and mujoco-menagerie versions as evidence.

## What ten starts can and cannot show

Ten is an initial check. Even 10 passes out of 10 is compatible with a true failure rate of up to about 26% (95% confidence, one-sided). It covers only flat ground, one speed and small start changes, in simulation.

## Deviations

**2027-01-01, setup check replaced, approved by Grace before any new seed was run.** Step 1 above failed on two computers (see Run log), because its 2 cm limit is tighter than different computers can achieve after 8 s. It is replaced by [`replay_gate.py`](replay_gate.py): on all six old walks, every recorded position and joint angle must stay within 0.001 (metres or radians) of the original recording for the first 2 s, the walk must finish, and its 10° pass result must be the same. The weights must still match the original SHA-256 values, and the four package versions must be the same.

This was chosen after seeing that Linux meets it, but before testing the Windows PC on it. The ten new seeds, and the three rules that decide the verdict, are unchanged. The 20 walks run once, on the Windows PC, if it passes, and those results alone decide the verdict.

## Run log

**Seed check, 2027-01-01.** No walk on seeds 7701 to 7710 exists in the local `results/` folder (replay names and the seed columns of matching tables were checked), so that set stands.

**Gate attempt 1, 2027-01-01: FAILED, so the new seeds were not run.** Cloud Linux, Python 3.11, with the original package versions: torch 2.15.0, mujoco 4.0.1, mujoco-menagerie 2026.11.3, numpy 2.4.6. Both weight files match the SHA-256 values in the original `manifest.json`. Four of six walks matched; both seed 7601 walks missed a tolerance ([rows](evidence/gate_attempt1_linux_episodes.csv)).

Cause found: the original study ran on Windows. Compared with the saved Windows replays, the Linux walk starts from the identical pose, differs by a tiny rounding amount from the first steps, and stays within a millionth for about 2 s. Each footstep then magnifies the gap to centimetres by 8 s. Repeating the run on Linux, or using one thread, gives exactly the same Linux result. So the weights and versions are right, and the remaining difference is the computer.

Next step: repeat the unchanged gate on Windows with the original environment. The tolerances stay as they are.

**Gate attempt 2, 2027-01-01: FAILED, so the new seeds were not run.** Windows 10 PC (Intel Core i3-1115G4), Python 3.11.9, same four package versions, same two weight files. Four of six walks matched, and the same two seed 7601 walks missed ([rows](evidence/gate_attempt2_windows_episodes.csv)). This PC is probably not the one that made the original results: the original manifest shows a different Windows account.

So matching Windows was not enough, and "the operating system" in attempt 1 was too narrow a cause. Two different computers with the right weights, code and versions both pass all six walks but miss the 2 cm limit on seed 7601. Checked on Linux for all six walks, the robot stays within 0.000001 (metres or radians) of the saved original for the first 2 s and only later drifts away.

**Replacement setup check, 2027-01-01: PASSED** on the Windows PC. The largest gap from the original recordings in the first 2 s was 0.0000006, and all six pass results matched.

**Ten new seeds, 2027-01-01:** all 20 walks were run once on the Windows PC, straight after that check. Nothing was rerun or left out.
