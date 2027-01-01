"""Film the three walks from start 9201 side by side, for the website (dashboard/public/media/three-walks.mp4).

  python tall_walk/film_three_walks.py <folder made by record_paths.py> <output.mp4>

Each robot gets its own coloured target line, 1.15 m apart. Black shows the path of the body.
The robots did not walk together: these are three separate simulations drawn in one picture.
"""
import os
from pathlib import Path
import sys

import imageio
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RECORDED, VIDEO = (Path(p).resolve() for p in sys.argv[1:3])
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
from go2_first_terrain_pilot import build_terrain  # noqa: E402

WIDTH, HEIGHT = 1280, 720
COLOURS = dict(original=(0x25, 0x7d, 0xe0), taller=(0xf4, 0x72, 0x30), retrained=(0x00, 0xb8, 0x94))
LANES = dict(original=1.15, taller=0.0, retrained=-1.15)

m = build_terrain(0.0)
m.vis.global_.offwidth, m.vis.global_.offheight, m.vis.global_.fovy = WIDTH, HEIGHT, 24
floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, 'floor')
m.geom_matid[floor], m.geom_rgba[floor] = -1, [.80, .805, .815, 1]
m.vis.headlight.ambient[:], m.vis.headlight.diffuse[:] = .32, .22
states = {k: np.load(RECORDED / f'{k}_9201.npz')['states'] for k in LANES}
bodies = {k: mujoco.MjData(m) for k in LANES}
renderer = mujoco.Renderer(m, HEIGHT, WIDTH)
camera, options, perturb = mujoco.MjvCamera(), mujoco.MjvOption(), mujoco.MjvPerturb()


def box(scene, size, position, colour):
    mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_BOX, np.array(size, float),
                        np.array(position, float), np.eye(3).ravel(), np.array([*(c / 255 for c in colour), 1], np.float32))
    scene.ngeom += 1


def frame(i):
    for k, d in bodies.items():
        d.qpos[:] = states[k][i]
        d.qpos[1] += LANES[k]
        mujoco.mj_forward(m, d)
    camera.lookat[:] = [.30 * i * .02 + .75, .12, .05]
    camera.distance, camera.azimuth, camera.elevation = 6.6, 0, -30
    renderer.update_scene(bodies['taller'], camera, options)
    scene = renderer.scene
    scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
    for k in ('original', 'retrained'):
        mujoco.mjv_addGeoms(m, bodies[k], options, perturb, mujoco.mjtCatBit.mjCAT_DYNAMIC, scene)
    for k, lane in LANES.items():
        box(scene, [5, .011, .0015], [4, lane, .0015], COLOURS[k])
        path = states[k][:i + 1:8, :2] + [0, lane]
        for a, b in zip(path, path[1:]):
            g = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(),
                                np.array([.12, .13, .16, 1], np.float32))
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, .008, np.array([*a, .002]), np.array([*b, .002]))
            scene.ngeom += 1
    for x in np.arange(-1, 8, .5):
        box(scene, [.005, 6, .0005], [x, 0, .0005], (200, 204, 212))
    return renderer.render()


with imageio.get_writer(VIDEO, fps=25, quality=8, macro_block_size=8) as out:
    for i in range(0, 400, 2):
        picture = frame(i)
        out.append_data(picture)
    for _ in range(37):  # hold the last picture for 1.5 s
        out.append_data(picture)
