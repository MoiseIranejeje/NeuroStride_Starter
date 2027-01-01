# 30-start benchmark: baseline against +0.04 rad

**Status: run on 2027-01-01. See [RESULTS.md](RESULTS.md).** The rules and `combine.py` were committed before any of these walks were run.

This is Step 1 of the plan: an honest pass rate that later changes are compared against. It measures; it does not pick a winner by a new rule.

| Item | Fixed value |
| --- | --- |
| Settings | `baseline`, `fixed04` (+0.04 rad knees) |
| Seeds | 9001 to 9030, in three batches of ten |
| Walk | flat ground, 0.45 m/s, 8 s |
| Networks | original walking and steering weights, frozen; `combine.py` checks their SHA-256 |
| Total | 60 walks, each run once, all reported |

**Seed check:** no walk on 9001 to 9030 was found in the repository, the project's private files, or the seed columns and recording names in the PC's `results/` folder.

**A walk passes** if it meets all five v1 checks: lasts 8 s, goes at least 1.5 m forward, ends within 25 cm sideways, keeps the body at 18 cm or higher, and stays within 10° of its starting heading. This is the script's `pass_10deg`.

**Reported for each setting**
- Pass rate, out of 30, with a 95% range.
- Heading error: the largest turn away from the starting direction in each walk, in degrees. Mean, smallest and largest.
- Fall rate: walks stopped because the body dropped below 18 cm. Other early stops are counted separately.
- Sideways error, height and distance, and every failed walk by name.

The thresholds do not change after results are seen. If a batch crashes, that is reported, not quietly rerun.

## Commands (Windows PowerShell, from the repository folder)

This PC's `.venv` was made under another Windows account and does not start, so these use the working Python installed on 1 January 2027.

```powershell
cd C:\Users\Moise\Desktop\NeuroStride_Starter
$env:MENAGERIE_CACHE_DIR = "C:\Users\Moise\neurostride-menagerie-cache"
$py = "C:\Users\Moise\neurostride-venv311\Scripts\python.exe"

& $py go2_knee_extension_probe.py test --modes baseline fixed04 --seeds 9001 9002 9003 9004 9005 9006 9007 9008 9009 9010 --speeds 0.45 --seconds 8 --tag benchmark_30_a
& $py go2_knee_extension_probe.py test --modes baseline fixed04 --seeds 9011 9012 9013 9014 9015 9016 9017 9018 9019 9020 --speeds 0.45 --seconds 8 --tag benchmark_30_b
& $py go2_knee_extension_probe.py test --modes baseline fixed04 --seeds 9021 9022 9023 9024 9025 9026 9027 9028 9029 9030 --speeds 0.45 --seconds 8 --tag benchmark_30_c
```

Combine them (the first two lines fetch the script without changing other files):

```powershell
git fetch origin claude/project-thread-2sd6z6
git checkout FETCH_HEAD -- benchmark_30
$r = "results\go2_knee_extension_probe"
& $py benchmark_30\combine.py $r\benchmark_30_a $r\benchmark_30_b $r\benchmark_30_c --out $r\benchmark_30_report.md
```

Running a batch again with the same tag overwrites its tables. Use a new tag for a repeat.

## Run log

**2027-01-01, attempt 1 on the Windows PC: crashed before the first walk.** The PC ran out of memory while loading the robot model ("MemoryError: bad allocation"). No walk ran, no result folder was made, and batches b and c never started.

**Change before any walk:** the three batches run in the cloud instead (Linux, Python 3.11, the same four package versions, the same frozen weights, the same script, seeds and thresholds). That setup passed the 2-second check against the original recordings (`holdout_fixed04/replay_gate.py`). These cloud results are the benchmark. A later run of the commands above on a PC is a repeat: final positions can differ by a few centimetres, because rounding differs between computers.

**Cloud run, 2027-01-01:** all three batches ran once, with no crash or repeat.
