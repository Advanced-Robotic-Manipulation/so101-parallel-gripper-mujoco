"""Scene helpers for mujoco/scene_pick.xml: randomised object and target placement inside the reachable area."""
from __future__ import annotations

import math

import mujoco
import numpy as np

OBJECTS = ("cube", "cylinder", "ball")
REST_Z = {"cube": 0.02, "cylinder": 0.04, "ball": 0.03}

# region where a top-down grasp is kinematically reachable (see README, "Top-down reach is limited")
R_RANGE = (0.16, 0.26)
ANGLE_RANGE = (-math.radians(60), math.radians(60))


def _sample_xy(rng, taken, min_sep):
    for _ in range(500):
        r = rng.uniform(*R_RANGE)
        a = rng.uniform(*ANGLE_RANGE)
        p = np.array([r * math.cos(a), r * math.sin(a)])
        if all(np.linalg.norm(p - q) >= min_sep for q in taken):
            return p
    raise RuntimeError("no free spot")


def randomize_scene(m: mujoco.MjModel, d: mujoco.MjData, rng: np.random.Generator, min_sep: float = 0.10):
    """Place the free objects and the target pad at random, non-overlapping, reachable positions."""
    for sep in (min_sep, 0.9 * min_sep, 0.8 * min_sep, 0.7 * min_sep):
        try:
            return _randomize(m, d, rng, sep)
        except RuntimeError:
            continue
    raise RuntimeError("could not place the objects in the reachable area")


def _randomize(m, d, rng, min_sep):
    taken = []
    for name in OBJECTS:
        if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name) < 0:
            continue
        xy = _sample_xy(rng, taken, min_sep)
        taken.append(xy)
        j = m.body(name).jntadr[0]
        a = m.jnt_qposadr[j]
        yaw = rng.uniform(-math.pi, math.pi) if name != "ball" else 0.0
        d.qpos[a:a + 7] = [xy[0], xy[1], REST_Z[name], math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        d.qvel[m.jnt_dofadr[j]:m.jnt_dofadr[j] + 6] = 0
    tid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "target")
    if tid >= 0:
        xy = _sample_xy(rng, taken, min_sep)
        d.mocap_pos[m.body_mocapid[tid]] = [xy[0], xy[1], 0.0006]
    mujoco.mj_forward(m, d)


def object_on_target(m, d, name="cube", tol=0.025) -> bool:
    tid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "target")
    if tid < 0:
        return False
    p, t = d.xpos[m.body(name).id], d.mocap_pos[m.body_mocapid[tid]]
    return bool(np.linalg.norm(p[:2] - t[:2]) < tol and abs(p[2] - REST_Z[name]) < 0.01)
