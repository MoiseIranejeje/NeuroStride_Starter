r"""NeuroStride: train a spiking walking network that stands tall and does not slide.

Plan steps 3 to 7. Each setup adds one step to the one before it:

  A_copy        copy the teacher as it is, straight at the full height
  B_straight    step 3: the teacher is asked to sidestep back whenever the robot
                is off its line, so copying it teaches the gait not to slide
  C_gentle      step 4: softer surrogate slope, lower learning rate, more time steps
  D_inputs      step 5: every input scaled to the same steady range
  E_neurons     step 6: each neuron learns its own threshold and leak
  F_curriculum  step 7: body raised in small steps instead of all at once

These networks learn by COPYING a teacher (supervised DAgger), so there is no
reward to change. Step 3 therefore changes the teacher's answers instead. The
teacher is the pretrained walk-these-ways network the earlier gaits copied; it
has its own "sidestep" and "body height" commands. During training only, it is
told to sidestep at -SIDESTEP_GAIN times the distance from the line. The student
never sees that distance, so at test time nothing measures it: the straighter
walk has to come from the gait itself.

Body height is raised by the teacher's own height command, not by adding a fixed
offset to the knees. Steering is the frozen yaw5 spiking network. The original
V6 and yaw networks are never written.

  python go2_tall_walk.py train --setup F_curriculum --seed 1
  python go2_tall_walk.py test  --setup F_curriculum --seed 1 --starts 7601 7602 7603
"""
from __future__ import annotations

import argparse
from collections import deque
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results' / 'go2_tall_walk'
TALL = 0.15              # teacher height command in metres; about 39.5 cm top height
SIDESTEP_GAIN = 3.0      # (m/s) per metre off the line, training labels only
SIDESTEP_LIMIT = 0.30
ROUNDS, EPISODES = 8, 4  # collect, learn, repeat
EPOCHS = 12
SECONDS = 8.0
HIDDEN = 128

_BASE = dict(straight=False, slope=4.0, lr=.002, steps=8, scaled=False, tunable=False, curriculum=False)
_ORDER = [('A_copy', {}), ('B_straight', dict(straight=True)), ('C_gentle', dict(slope=2.0, lr=.001, steps=16)),
          ('D_inputs', dict(scaled=True)), ('E_neurons', dict(tunable=True)), ('F_curriculum', dict(curriculum=True))]
SETUPS = {}
for _name, _change in _ORDER:
    _BASE = {**_BASE, **_change}
    SETUPS[_name] = _BASE
# Added after Round 1, to check why F_curriculum failed: C_gentle plus the same
# small steps, with inputs scaled from teacher walks at every height, not only the lowest.
SETUPS['G_curriculum2'] = {**SETUPS['C_gentle'], 'curriculum': True, 'scale_all_heights': True}

# Energy comparison (energy/PROTOCOL.md): everything else as in C_gentle.
SETUPS['N_standard'] = {**SETUPS['C_gentle'], 'standard': True}
SETUPS['N_h64'] = {**SETUPS['N_standard'], 'hidden': 64}
SETUPS['N_h32'] = {**SETUPS['N_standard'], 'hidden': 32}
# Lean spiking: 4 time steps, each input neuron answers a narrower range, and hidden spikes cost a little
SETUPS['L_lean'] = {**SETUPS['C_gentle'], 'steps': 4, 'width': .4, 'quiet': .01}
SETUPS['L_lean_h64'] = {**SETUPS['L_lean'], 'width': .7, 'hidden': 64}


class Spike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, v, slope):
        ctx.save_for_backward(v)
        ctx.slope = slope
        return (v >= 0).to(v.dtype)

    @staticmethod
    def backward(ctx, g):
        (v,) = ctx.saved_tensors
        return g / (1 + ctx.slope * v.abs()).square(), None


class WalkingSNN(nn.Module):
    """Same layout as the V6 walking network: population coding, two LIF layers, 12 joints."""
    def __init__(self, steps=8, slope=4.0, tunable=False, features=350, hidden=HIDDEN, width=1.6):
        super().__init__()
        self.steps, self.slope, self.width = steps, slope, width
        self.encoder = nn.Linear(features * 3, hidden)
        self.recurrent = nn.Linear(hidden, hidden)
        self.readout = nn.Linear(hidden, 12)
        self.register_buffer('centers', torch.linspace(-2.5, 2.5, 3))
        self.register_buffer('phases', torch.remainder(torch.arange(features * 3).float() * 0.61803398875, 1))
        nn.init.constant_(self.encoder.bias, .35)
        nn.init.constant_(self.recurrent.bias, .35)
        # threshold 0.8 and leak 0.7 are the fixed values used so far
        self.threshold = nn.Parameter(torch.full((2, hidden), .8), requires_grad=tunable)
        self.leak = nn.Parameter(torch.full((2, hidden), math.log(.7 / .3)), requires_grad=tunable)
        self.activity = None

    def forward(self, x):
        rates = torch.exp(-.5 * ((x.clamp(-4, 4).unsqueeze(-1) - self.centers) / self.width).square()).flatten(1)
        v1 = v2 = x.new_zeros((len(x), self.encoder.out_features))
        c1 = c2 = 0
        threshold, leak = self.threshold.clamp(.2, 2.), torch.sigmoid(self.leak)
        previous = torch.floor(self.phases.expand_as(rates))
        for t in range(self.steps):
            now = torch.floor(self.phases + (t + 1) * rates)
            m1 = leak[0] * v1 + self.encoder((now - previous).clamp(0, 1))
            previous = now
            s1 = Spike.apply(m1 - threshold[0], self.slope)
            v1 = m1 - threshold[0] * s1.detach()
            m2 = leak[1] * v2 + self.recurrent(s1)
            s2 = Spike.apply(m2 - threshold[1], self.slope)
            v2 = m2 - threshold[1] * s2.detach()
            c1, c2 = c1 + s1, c2 + s2
        self.activity = torch.cat((c1, c2), 1) / self.steps
        # spikes sent per decision: by the inputs, by layer 1, by layer 2
        self.events = (previous - torch.floor(self.phases)).sum(1), c1.sum(1), c2.sum(1)
        return self.readout(c2 / self.steps)


class StandardNet(nn.Module):
    """Ordinary network with the same inputs, layer sizes and outputs, for the energy comparison."""
    def __init__(self, features=350, hidden=HIDDEN):
        super().__init__()
        self.encoder = nn.Linear(features, hidden)
        self.recurrent = nn.Linear(hidden, hidden)
        self.readout = nn.Linear(hidden, 12)
        self.activity = None

    def forward(self, x):
        x = x.clamp(-4, 4)
        a = torch.relu(self.encoder(x))
        b = torch.relu(self.recurrent(a))
        self.activity = (torch.cat((a, b), 1) > 0).float()
        # values that are not zero, per decision: inputs, layer 1, layer 2
        self.events = (x != 0).sum(1), (a > 0).sum(1), (b > 0).sum(1)
        return self.readout(b)


def make_net(cfg):
    if cfg.get('standard'):
        return StandardNet(hidden=cfg.get('hidden', HIDDEN))
    return WalkingSNN(cfg['steps'], cfg['slope'], cfg['tunable'], width=cfg.get('width', 1.6), hidden=cfg.get('hidden', HIDDEN))


def input_scaling(x, scaled):
    """Centre and width of each input."""
    if not scaled:  # as in V1 to V6: mean and spread, with a fixed floor
        return x.mean(0), np.maximum(x.std(0), .05)
    low, high = np.percentile(x, (5, 95), axis=0)
    width = (high - low) / 4                 # the middle 90% of readings lands in -2..2
    return (low + high) / 2, np.where(width > 1e-3, width, 1.0)


class Steering:
    """The frozen yaw5 spiking network."""
    def __init__(self):
        import go2_snn_yaw_distillation as old
        import go2_yaw5_fasttrack as yaw5
        cp = torch.load(yaw5.NEW_WEIGHTS, map_location='cpu', weights_only=True)
        self.cap = float(cp['cap_rad_s'] if 'cap_rad_s' in cp else cp['command_limit_rad_s'])
        old.YAW_LIMIT = self.cap
        self.net = old.make_yaw_net()
        self.net.load_state_dict(cp['state_dict'])
        self.net.eval()
        self.command = yaw5.neural_command

    def __call__(self, heading_deg):
        return float(np.clip(self.command(self.net, [heading_deg])[0].item(), -self.cap, self.cap))


def angles(q):
    w, x, y, z = map(float, q)
    return (math.degrees(math.atan2(2 * (w*x + y*z), 1 - 2 * (x*x + y*y))),
            math.degrees(math.asin(max(-1., min(1., 2 * (w*y - z*x))))),
            math.degrees(math.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))))


def walk(model, steering, start, height, speed=.45, seconds=SECONDS, student=None, teacher=None,
         drive='student', straight=False, recording=None):
    """One walk. With a teacher, also returns its answer at every decision."""
    import mujoco
    import go2_collect_teacher as T
    from go2_snn_self_steering import local_features
    from go2_standing_height_calibration import visual_bounds
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, 'home'))
    data.qpos[7:19] = T.DEFAULT_JOINT_POS
    data.qpos[2] = .30
    rng = np.random.default_rng(start)
    data.qpos[7:19] += rng.normal(0, .012, 12)
    data.qpos[2] += float(rng.uniform(-.005, .005))
    mujoco.mj_forward(model, data)
    origin = data.qpos[:2].copy()
    command = T.BASE_COMMAND.copy()
    command[0] = speed
    blank = [np.zeros(T.OBS_DIM, np.float32)] * T.HISTORY_LEN
    seen, told = deque(blank, maxlen=T.HISTORY_LEN), deque(blank, maxlen=T.HISTORY_LEN)
    previous = last = np.zeros(12)
    low, high = model.actuator_ctrlrange.T
    phase = peak_yaw = peak_side = 0.0
    lowest, stop = float(data.qpos[2]), 'completed'
    xs, ys, tops, tilt, jumps, spikes, events = [], [], [], [], [], [], []
    for step in range(int(round(seconds / model.opt.timestep))):
        if step % T.DECIMATION == 0:
            side = float(data.qpos[1] - origin[1])
            command[2] = steering(angles(data.qpos[3:7])[2])
            command[3] = height * min(1., step / 500)  # rise over the first second
            phase = (phase + command[4] * model.opt.timestep * T.DECIMATION) % 1.
            seen.append(T.build_obs(data, command, previous, last, phase))
            features = local_features(np.stack(seen)[None])[0]
            action = None
            if teacher is not None:
                # The teacher alone is told to sidestep. The student's inputs keep zero there.
                asked = command.copy()
                if straight:
                    asked[1] = np.clip(-SIDESTEP_GAIN * side, -SIDESTEP_LIMIT, SIDESTEP_LIMIT)
                told.append(T.build_obs(data, asked, previous, last, phase))
                h = torch.from_numpy(np.concatenate(told)[None])
                with torch.inference_mode():
                    answer = teacher[0](torch.cat((h, teacher[1](h)), 1))[0].numpy()
                answer = np.clip(answer, -6, 6)
                xs.append(features)
                ys.append(answer)
                if drive == 'teacher':
                    action = answer
            if action is None:
                net, (mx, sx, my, sy) = student
                with torch.inference_mode():
                    action = net(torch.from_numpy(((features - mx) / sx).astype(np.float32)[None]))[0].numpy() * sy + my
                spikes.append(float(net.activity.mean()))
                events.append([float(e) for e in net.events])
            if not np.isfinite(action).all():
                stop = 'invalid motor output'
                break
            action = np.clip(action, -6, 6).astype(np.float64)
            jumps.append(float(np.abs((action - last) * T.ACTION_SCALE).mean()))
            previous, last = last, action
            target = T.DEFAULT_JOINT_POS + last * T.ACTION_SCALE
            if recording is not None:
                recording.append((data.time, side, data.qpos.copy()))
        data.ctrl[:] = np.clip(T.KP * (target - data.qpos[7:19]) - T.KD * data.qvel[6:18], low, high)
        mujoco.mj_step(model, data)
        if not np.isfinite(data.qpos).all():
            stop = 'nonfinite state'
            break
        roll, pitch, yaw = angles(data.qpos[3:7])
        tilt.append((roll, pitch))
        peak_yaw = max(peak_yaw, abs(yaw))
        peak_side = max(peak_side, abs(float(data.qpos[1] - origin[1])))
        lowest = min(lowest, float(data.qpos[2]))
        if lowest < .18:
            stop = 'fall'
            break
        if step % 50 == 0 and data.time >= 1.5:
            mujoco.mj_forward(model, data)
            tops.append(float(visual_bounds(model, data)[1][2]))
    dx, dy = map(float, data.qpos[:2] - origin)
    roll, pitch = np.sqrt(np.mean(np.square(tilt), 0))
    row = dict(start=int(start), height_command=height, speed=speed, seconds=round(float(data.time), 3),
               forward_m=round(dx, 4), sideways_m=round(dy, 4), peak_sideways_m=round(peak_side, 4),
               peak_heading_deg=round(peak_yaw, 2), lowest_body_m=round(lowest, 4),
               top_height_m=round(float(np.mean(tops)), 4) if tops else '',
               roll_rms_deg=round(float(roll), 2), pitch_rms_deg=round(float(pitch), 2),
               joint_jump_rad=round(float(np.mean(jumps)), 4),
               spike_rate=round(float(np.mean(spikes)), 4) if spikes else '',
               **({k: round(float(v), 2) for k, v in zip(('input_events', 'layer1_events', 'layer2_events'), np.mean(events, 0))} if events else {}),
               passed=bool(stop == 'completed' and dx >= 1.5 and abs(dy) <= .25 and peak_yaw <= 10), stop=stop)
    return row, (np.array(xs, np.float32), np.array(ys, np.float32))


def heights_for(round_, cfg):
    """Body heights to practise in this round."""
    if not cfg['curriculum']:
        return [TALL] * EPISODES
    # normal walking first, then up in steps; the last rounds are all tall
    target = TALL * min(1., round_ / (ROUNDS - 3))
    return [target] * (EPISODES - 1) + [target if round_ >= ROUNDS - 2 else max(0., target - TALL / 5)]


def checkpoint_path(setup, seed):
    return OUT / setup / f'seed{seed}' / 'walking_snn.pt'


def train(setup, seed):
    from go2_first_terrain_pilot import build_terrain
    from go2_heading_benchmark import load_teacher
    cfg, t0 = SETUPS[setup], time.time()
    path = checkpoint_path(setup, seed)
    if path.exists():
        raise FileExistsError(f'{path} exists. Choose another --seed.')
    torch.set_num_threads(1)
    torch.manual_seed(1000 + seed)
    rng = np.random.default_rng(1000 + seed)
    model, teacher, steering = build_terrain(0.0), load_teacher(), Steering()
    net = make_net(cfg)
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=cfg['lr'], weight_decay=1e-5)
    X, Y, stats, log = [], [], None, []
    for r in range(ROUNDS):
        rows = []
        for height in heights_for(r, cfg):
            # Round 0: the teacher walks. Later the student walks and the teacher corrects it.
            row, (x, y) = walk(model, steering, int(rng.integers(100_000, 999_999)), height,
                               float(rng.uniform(.35, .55)), teacher=teacher, straight=cfg['straight'],
                               student=None if r == 0 else (net, stats), drive='teacher' if r == 0 else 'student')
            rows.append(row)
            X.append(x)
            Y.append(y)
        x, y = np.concatenate(X), np.concatenate(Y)
        if r == 0:
            if cfg.get('scale_all_heights'):  # extra teacher walks, used for scaling only
                more = [walk(model, steering, int(rng.integers(100_000, 999_999)), h, teacher=teacher,
                             straight=cfg['straight'], drive='teacher')[1] for h in (TALL / 3, TALL * 2 / 3, TALL)]
                x, y = (np.concatenate([a, *b]) for a, b in zip((x, y), zip(*more)))
            stats = (*input_scaling(x, cfg['scaled']), y.mean(0), np.maximum(y.std(0), .05))
            stats = tuple(s.astype(np.float32) for s in stats)
            x, y = np.concatenate(X), np.concatenate(Y)
        mx, sx, my, sy = stats
        xt, yt = torch.from_numpy((x - mx) / sx), torch.from_numpy((y - my) / sy)
        epochs = EPOCHS * (3 if r == 0 else 1)
        total, k = epochs * math.ceil(len(xt) / 128), 0
        for _ in range(epochs):
            losses = []
            for ids in torch.from_numpy(rng.permutation(len(xt))).split(128):
                for g in opt.param_groups:
                    g['lr'] = cfg['lr'] * (.1 + .9 * (1 - k / total))
                k += 1
                loss = nn.functional.smooth_l1_loss(net(xt[ids]), yt[ids], beta=.5)
                if cfg.get('quiet'):  # small price per hidden spike
                    loss = loss + cfg['quiet'] * net.activity.mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 2.)
                opt.step()
                losses.append(float(loss.detach()))
        with torch.inference_mode():
            net(xt[torch.from_numpy(rng.choice(len(xt), min(1000, len(xt)), replace=False))])
            a = net.activity
            silent, nonstop = float((a.max(0)[0] == 0).float().mean()), float((a.min(0)[0] == 1).float().mean())
        log.append(dict(round=r, height=max(q['height_command'] for q in rows), loss=float(np.mean(losses)),
                        falls=sum(q['stop'] != 'completed' for q in rows),
                        mean_sideways_m=float(np.mean([q['sideways_m'] for q in rows])),
                        silent_neurons=silent, nonstop_neurons=nonstop))
        print(setup, seed, {k: round(v, 3) for k, v in log[-1].items()}, f'{time.time() - t0:.0f}s', flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model_state=net.state_dict(), stats=[torch.from_numpy(s) for s in stats], config=cfg,
                    setup=setup, seed=seed,
                    training='supervised copying of a teacher (DAgger), NOT reinforcement learning'), path)
    (path.parent / 'training_log.json').write_text(json.dumps(log, indent=1), encoding='utf-8')


def load(path):
    cp = torch.load(path, map_location='cpu', weights_only=True)
    c = cp['config']
    net = make_net(c)
    net.load_state_dict(cp['model_state'])
    net.eval()
    return net, tuple(s.numpy() for s in cp['stats'])


def test(setup, seed, starts, tag, height=TALL, speed=.45):
    import csv
    from go2_first_terrain_pilot import build_terrain
    torch.set_num_threads(1)
    path = checkpoint_path(setup, seed)
    out = path.parent / f'{tag}.csv'
    if out.exists():
        raise FileExistsError(f'{out} exists. Choose another --tag.')
    student, steering, model = load(path), Steering(), build_terrain(0.0)
    rows = [dict(setup=setup, seed=seed, **walk(model, steering, s, height, speed, student=student)[0]) for s in starts]
    with out.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    ok = [r for r in rows if r['stop'] == 'completed']
    mean = lambda k: float(np.mean([abs(r[k]) for r in ok])) if ok else float('nan')
    print(f"{setup:13s} seed {seed}: passed {sum(r['passed'] for r in rows)}/{len(rows)}, falls {len(rows) - len(ok)}, "
          f"sideways {100 * mean('sideways_m'):.1f} cm, heading {mean('peak_heading_deg'):.1f} deg, "
          f"top {100 * mean('top_height_m'):.1f} cm, forward {mean('forward_m'):.2f} m, "
          f"roll {mean('roll_rms_deg'):.1f}, pitch {mean('pitch_rms_deg'):.1f}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=['train', 'test'])
    ap.add_argument('--setup', choices=list(SETUPS), required=True)
    ap.add_argument('--seed', type=int, default=1, help='training seed')
    ap.add_argument('--starts', nargs='+', type=int, default=[7601, 7602, 7603])
    ap.add_argument('--height', type=float, default=TALL)
    ap.add_argument('--speed', type=float, default=.45)
    ap.add_argument('--tag', default='development')
    a = ap.parse_args()
    if a.stage == 'train':
        train(a.setup, a.seed)
    else:
        test(a.setup, a.seed, a.starts, a.tag, a.height, a.speed)


if __name__ == '__main__':
    main()
