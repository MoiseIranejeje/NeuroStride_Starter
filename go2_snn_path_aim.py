r"""NeuroStride: walk tall AND stay on the line, using a spiking path-aiming network.

Why this exists
  The steering network (yaw5) only sees heading. A robot that slides sideways
  while facing forward looks perfect to it, so the slide is never corrected.

What is new
  One small spiking network reads the sideways distance from the starting line
  and answers "which way should I be facing?". Left of the line: aim a little
  right. The unchanged yaw5 network then turns the robot to that heading:

    sideways distance -> [NEW path-aiming SNN] -> wanted heading
    heading - wanted heading -> [frozen yaw5 SNN] -> turning command
    turning command -> [frozen V6 walking SNN] -> legs

  The legs are also extended a little so that the robot stands taller.

Scope
  The path-aiming SNN is trained by SUPERVISED imitation of a simple formula,
  clip(-gain * distance, +/- limit). It is not reinforcement learning. Mode
  'formula' runs that formula directly, for comparison only. The sideways
  distance is read from the simulator: a real Go2 would have to estimate it.
  The PD motor controller is unchanged and no existing checkpoint is written.

  python go2_snn_path_aim.py train
  python go2_snn_path_aim.py test --modes baseline aim --seeds 7601 7602 7603
"""
from __future__ import annotations

import argparse
from collections import deque
import json
import math
from pathlib import Path

import numpy as np
import torch

import go2_snn_upright_walk as upright

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results' / 'go2_snn_path_aim'
CHECKPOINT = OUT / 'spiking_path_aim_controller.pt'
TRAIN_SEED = 20270101

AIM_GAIN_DEG_PER_M = 60.0      # wanted heading change for each metre off the line
AIM_LIMIT_DEG = 12.0           # never aim further than this from straight ahead
DISTANCE_SCALE_M = 0.20        # network input scale
AIM_EXTENSION_RAD = 0.12       # leg extension used with path aiming

# mode: (path aiming, leg extension); 'height' means the spiking height network
MODES = {
    'baseline': (None, 0.0),
    'neural': (None, 'height'),
    'extend': (None, AIM_EXTENSION_RAD),
    'formula': ('formula', AIM_EXTENSION_RAD),
    'aim': ('network', AIM_EXTENSION_RAD),
    'aim_neural': ('network', 'height'),
}


def aim_formula(distance_m, gain=AIM_GAIN_DEG_PER_M, limit=AIM_LIMIT_DEG):
    """Training labels, and the 'formula' comparison. Never used by 'aim'."""
    return np.clip(-gain * np.asarray(distance_m, dtype=np.float32), -limit, limit)


def make_net():
    from go2_snn_yaw_distillation import make_yaw_net
    return make_yaw_net()  # one input, two layers of 64 LIF neurons, 12 spike steps


def aim_network(net, distance_m):
    """Wanted heading in degrees. Exactly zero on the line, by subtraction."""
    x = torch.as_tensor(distance_m, dtype=torch.float32).reshape(-1, 1) / DISTANCE_SCALE_M
    x = x.clamp(-3, 3)
    raw, spike_rate = net(x)
    neutral, _ = net(torch.zeros_like(x))
    return (AIM_LIMIT_DEG * (raw[:, 0] - neutral[:, 0])).clamp(-AIM_LIMIT_DEG, AIM_LIMIT_DEG), spike_rate


def train(epochs=40, lr=.003, batch=128):
    torch.manual_seed(TRAIN_SEED)
    rng = np.random.default_rng(TRAIN_SEED)
    x = torch.from_numpy(rng.uniform(-.6, .6, 4000).astype(np.float32))
    y = torch.from_numpy(aim_formula(x.numpy()))
    xv = torch.linspace(-.6, .6, 601)
    yv = torch.from_numpy(aim_formula(xv.numpy()))
    net = make_net()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-5)
    best, history = float('inf'), []
    OUT.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, epochs + 1):
        for group in opt.param_groups:
            group['lr'] = lr * (1 - .9 * (epoch - 1) / epochs)
        net.train()
        for ids in torch.from_numpy(rng.permutation(len(x))).split(batch):
            pred, rate = aim_network(net, x[ids])
            loss = ((pred - y[ids]) / AIM_LIMIT_DEG).square().mean() + 1e-6 * rate
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        with torch.inference_mode():
            pred, rate = aim_network(net, xv)
            rmse = float((pred - yv).square().mean().sqrt())
            worst = float((pred - yv).abs().max())
        history.append({'epoch': epoch, 'rmse_deg': rmse, 'max_error_deg': worst, 'spike_rate': float(rate)})
        if rmse < best:
            best = rmse
            torch.save({'state_dict': net.state_dict(), 'gain_deg_per_m': AIM_GAIN_DEG_PER_M,
                        'limit_deg': AIM_LIMIT_DEG, 'distance_scale_m': DISTANCE_SCALE_M,
                        'training': 'supervised imitation of clip(-gain * distance), NOT reinforcement learning'},
                       CHECKPOINT)
        if epoch == 1 or epoch % 10 == 0:
            print(f'epoch {epoch:03d}: error {rmse:.3f} deg RMS, {worst:.3f} deg worst', flush=True)
    upright._save_csv(history, OUT / 'training_history.csv')
    print(f'Saved {CHECKPOINT} (best {best:.3f} deg RMS)')


def load(gait=None, need_aim=True, need_height=True):
    """Frozen networks. 'gait' swaps in another trained walking network."""
    if gait:
        import go2_snn_self_steering as ss
        ss.BASE_WEIGHTS = Path(gait)
    frozen = upright.load_frozen(need_height)
    net = None
    if need_aim:
        cp = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
        if (cp['gain_deg_per_m'], cp['limit_deg'], cp['distance_scale_m']) != (
                AIM_GAIN_DEG_PER_M, AIM_LIMIT_DEG, DISTANCE_SCALE_M):
            raise ValueError('Path-aiming checkpoint was trained with other settings. Run train again.')
        net = make_net()
        net.load_state_dict(cp['state_dict'])
        net.eval()
    return frozen, net


def rollout(model, frozen, aim_net, aim, extension, seed, speed=.45, seconds=8.0,
            gain=AIM_GAIN_DEG_PER_M, limit=AIM_LIMIT_DEG, recording=None):
    """One walk. Same start, physics, timing and scoring as go2_snn_upright_walk.rollout."""
    import mujoco
    from go2_standing_height_calibration import visual_bounds
    ss, yaw5, base, yaw_net, yaw_cap, height_net, target_height = frozen
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, 'home'))
    data.qpos[7:19] = ss.DEFAULT_JOINT_POS
    data.qpos[2] = .30
    rng = np.random.default_rng(seed)
    data.qpos[7:19] += rng.normal(0, .012, 12)
    data.qpos[2] += float(rng.uniform(-.005, .005))
    mujoco.mj_forward(model, data)
    if [model.actuator(i).name for i in range(model.nu)] != list(ss.EXPECTED_ACTUATORS):
        raise RuntimeError('Go2 actuator order is different from trained policy')

    start = data.qpos[:2].copy()
    yaw_start = upright.roll_pitch_yaw(data.qpos[3:7])[2]
    command = ss.BASE_COMMAND.copy()
    command[0] = speed
    history = deque((np.zeros(ss.OBS_DIM, np.float32) for _ in range(ss.HISTORY_LEN)), maxlen=ss.HISTORY_LEN)
    prev_action = last_action = np.zeros(12)
    phase = current = peak_yaw = peak_cross = 0.0
    min_z, stop, tops, trace = float(data.qpos[2]), 'completed', [], []
    low, high = model.actuator_ctrlrange.T

    def heading_deg():
        d = upright.roll_pitch_yaw(data.qpos[3:7])[2] - yaw_start
        return math.degrees(math.atan2(math.sin(d), math.cos(d)))

    def distance_m():
        dx, dy = data.qpos[:2] - start
        return float(-math.sin(yaw_start) * dx + math.cos(yaw_start) * dy)

    for step in range(int(round(seconds / model.opt.timestep))):
        if step % ss.DECIMATION == 0:
            with torch.inference_mode():
                if aim == 'network':
                    wanted = float(aim_network(aim_net, [distance_m()])[0])
                elif aim == 'formula':
                    wanted = float(aim_formula(distance_m(), gain, limit))
                else:
                    wanted = 0.0
                turn, _ = yaw5.neural_command(yaw_net, [heading_deg() - wanted])
                command[2] = float(np.clip(turn[0].item(), -yaw_cap, yaw_cap))
                if extension == 'height':
                    desired = float(height_net(upright.height_features(
                        float(data.qpos[2]), float(data.qvel[2]), target_height))[0].item())
                else:
                    desired = extension
            change = float(np.clip(desired - current, -upright.EXTENSION_MAX_CHANGE_PER_STEP,
                                   upright.EXTENSION_MAX_CHANGE_PER_STEP))
            current = float(np.clip(current + change, 0, upright.MAX_KNEE_EXTENSION))
            phase = (phase + command[4] * model.opt.timestep * ss.DECIMATION) % 1.0
            history.append(ss.build_obs(data, command, prev_action, last_action, phase))
            actor, (mx, sx, my, sy) = base
            x = ss.local_features(np.stack(history).astype(np.float32)[None])[0]
            with torch.inference_mode():
                raw, _ = actor(torch.from_numpy(np.clip((x - mx) / sx, -5, 5).astype(np.float32)[None]))
            action = raw.squeeze(0).numpy() * sy + my
            if not np.isfinite(action).all() or np.max(np.abs(action)) > 12:
                stop = 'invalid SNN motor output'
                break
            prev_action, last_action = last_action, np.clip(action, -6, 6).astype(np.float64)
            target = ss.DEFAULT_JOINT_POS + last_action * ss.ACTION_SCALE + upright.extension_offsets(current)
            trace.append((data.time, data.qpos[0] - start[0], distance_m(), heading_deg(), wanted,
                          float(command[2]), data.qpos[2], current))
            if recording is not None:
                recording.append(data.qpos.copy())
        data.ctrl[:] = np.clip(ss.KP * (target - data.qpos[7:19]) - ss.KD * data.qvel[6:18], low, high)
        mujoco.mj_step(model, data)
        if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
            stop = 'nonfinite simulation state'
            break
        min_z = min(min_z, float(data.qpos[2]))
        peak_yaw = max(peak_yaw, abs(heading_deg()))
        peak_cross = max(peak_cross, abs(distance_m()))
        if min_z < .18:
            stop = 'low torso / possible fall'
            break
        if step % 50 == 0 and data.time >= .75:
            mujoco.mj_forward(model, data)
            tops.append(float(visual_bounds(model, data)[1][2]))

    dx, dy = map(float, data.qpos[:2] - start)
    full = stop == 'completed' and data.time >= seconds - .002
    pass15 = bool(full and dx >= 1.5 and abs(dy) <= .25 and peak_yaw <= 15)
    row = {'seed': int(seed), 'command_mps': speed, 'duration_s': round(float(data.time), 3),
           'forward_m': round(dx, 5), 'sideways_m': round(dy, 5), 'peak_cross_track_m': round(peak_cross, 5),
           'max_abs_yaw_deg': round(peak_yaw, 4), 'final_yaw_deg': round(heading_deg(), 3),
           'mean_visual_top_height_m': round(float(np.mean(tops)), 5) if tops else None,
           'minimum_root_height_m': round(min_z, 5),
           'pass_15deg': pass15, 'pass_10deg': bool(pass15 and peak_yaw <= 10), 'stop': stop}
    return row, np.array(trace)


def test(args):
    from go2_first_terrain_pilot import build_terrain
    torch.set_num_threads(1)
    aims, extensions = zip(*(MODES[m] for m in args.modes))
    frozen, net = load(args.gait, 'network' in aims, 'height' in extensions)
    model = build_terrain(0.0)
    out = OUT / args.tag
    if (out / 'episodes.csv').exists():
        raise FileExistsError(f'{out} already holds results. Choose another --tag.')
    rows = []
    for seed in args.seeds:
        for mode in args.modes:
            row, _ = rollout(model, frozen, net, *MODES[mode], seed, args.speed, args.seconds)
            rows.append({'mode': mode, **row})
            print(f"{mode:10s} seed={seed} forward={row['forward_m']:.2f}m sideways={row['sideways_m']:+.3f}m "
                  f"top={row['mean_visual_top_height_m'] or float('nan'):.3f}m yaw={row['max_abs_yaw_deg']:.1f}deg "
                  f"pass15={row['pass_15deg']} pass10={row['pass_10deg']} {row['stop']}", flush=True)
    upright._save_csv(rows, out / 'episodes.csv')
    import go2_snn_self_steering as ss
    import go2_yaw5_fasttrack as yaw5
    used = {'gait': ss.BASE_WEIGHTS, 'yaw': yaw5.NEW_WEIGHTS}
    if net is not None:
        used['path_aim'] = CHECKPOINT
    if 'height' in extensions:
        used['height'] = upright.POSTURE_CHECKPOINT
    upright._save_json({k: {'path': str(p), 'sha256': upright._hash(p)} for k, p in used.items()},
                       out / 'manifest.json')
    print('Saved', out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='stage', required=True)
    sub.add_parser('train', help='Train the path-aiming network (about a minute)')
    t = sub.add_parser('test', help='Walk in MuJoCo and score each walk')
    t.add_argument('--modes', nargs='+', choices=list(MODES), default=['baseline', 'neural', 'aim'])
    t.add_argument('--seeds', nargs='+', type=int, default=[7601, 7602, 7603])
    t.add_argument('--speed', type=float, default=.45)
    t.add_argument('--seconds', type=float, default=8.0)
    t.add_argument('--gait', help='Another go2_snn_v6_best.pt to walk with')
    t.add_argument('--tag', default='development')
    args = ap.parse_args()
    if args.stage == 'train':
        train()
    else:
        test(args)


if __name__ == '__main__':
    main()
