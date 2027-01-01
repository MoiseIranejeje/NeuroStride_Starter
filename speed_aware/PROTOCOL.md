# Does a sideways correction work better when its strength depends on speed?

These rules were committed before the diagnostic was run. Anything that changes later is listed at the bottom.

## Where the script came from

Step 2 of the plan names `go2_snn_speed_aware_lateral.py`, but that file was not in the repository, in the project folder on the PC, or in Google Drive. **This version was written by Claude for this test.** It reuses the walk, scoring, limits and 15% gate of `go2_snn_lateral_tracking.py`. If an earlier version turns up with different gates, this result does not answer that version.

## What is run

- Original walking (V6) and steering (yaw5) networks, both frozen. Normal leg setting.
- Flat ground, 8 seconds, starts 7001 to 7005, at 0.35 and 0.55 m/s.
- Nine correction strengths: 0 (baseline) to 2.0 in steps of 0.25 rad/s per metre. That is 90 walks, run once. The correction is a plain formula here, not a spiking network.

## Gates

A walk is safe if it passes the 15 degree test and its largest turn is at most 12 degrees at 0.35 m/s, or 10 degrees at 0.55 m/s. For each speed, the strength with the smallest average peak sideways error is picked, among strengths where all five walks are safe.

The spiking sideways head is trained **only if all three hold**:

1. Each speed has at least one strength where all five walks are safe.
2. The picked strength is above zero for at least one speed.
3. Averaged over both speeds, the picked strengths cut peak sideways error by at least 15% compared with strength 0.

## Test of the spiking head

Added after the diagnostic passed, and committed before the head was tested on any walk.

The diagnostic picked 1.0 at 0.35 m/s and 2.0 at 0.55 m/s. A spiking network with two inputs, sideways distance and speed, learns to copy that formula. It is then run **once** on ten new starts, 7101 to 7110, which `go2_snn_lateral_tracking.py` had reserved and nothing has used. Baseline and the plain formula run on the same starts.

The spiking head **works** only if both hold:

1. At least 9 of 10 walks are safe at each speed.
2. Averaged over both speeds, its peak sideways error is at least 15% below baseline.

## Known limits

- The strengths are picked and judged on the same five starts, so the measured cut is flattering. Passing only earns a fresh test, it does not prove the correction works.
- Starts 7001, 7003 and 7005 were already used in the earlier sweep.
- Simulation only. The sideways distance comes from the simulator.

## Deviations

None to the rules or the runs. The taller-leg walks in RESULTS.md were added after the test, as exploration, and are not judged.
