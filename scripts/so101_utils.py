"""Small helpers shared by the verification / demo scripts (no dependencies beyond mujoco + numpy)."""
from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ROBOT_XML = ROOT / "mujoco" / "so101_parallel_gripper.xml"
SCENE_XML = ROOT / "mujoco" / "scene.xml"
PICK_XML = ROOT / "mujoco" / "scene_pick.xml"

ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
ACTUATORS = ARM_JOINTS + ["gripper"]
PINION_R = 0.0072  # m per rad of servo rotation, per finger


ROBOT_JOINTS = ARM_JOINTS + ["gripper", "left_finger", "right_finger"]


def reset_to_keyframe(model, data, name):
    """mj_resetDataKeyframe + put every non-robot joint (e.g. free objects) back at its default pose.
    The robot keyframes only list the 8 robot qpos; MuJoCo 3.3 pads the rest with zeros, 4.x with qpos0."""
    mujoco.mj_resetDataKeyframe(model, data, model.key(name).id)
    robot = {model.joint(n).id for n in ROBOT_JOINTS}
    for j in range(model.njnt):
        if j not in robot:
            a = model.jnt_qposadr[j]
            n = {0: 7, 1: 4, 2: 1, 3: 1}[int(model.jnt_type[j])]
            data.qpos[a:a + n] = model.qpos0[a:a + n]
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)


def min_jerk(q0, q1, T, t):
    """Minimum-jerk interpolation from q0 to q1 over T seconds, evaluated at time t."""
    s = np.clip(t / T, 0.0, 1.0)
    return q0 + (q1 - q0) * (10 * s**3 - 15 * s**4 + 6 * s**5)


def gripper_opening(model, data):
    """Distance between the two pad sites [m]."""
    return float(np.linalg.norm(data.site("left_pad").xpos - data.site("right_pad").xpos))


def qadr(model, names):
    return np.array([model.jnt_qposadr[model.joint(n).id] for n in names])


def ik_site(model, data, site, target_pos, target_x=None, target_z=None, q_init=None,
            joints=ARM_JOINTS, iters=300, damping=1e-3, tol=1e-4, restarts=0, seed=0):
    """Damped least-squares IK for a site (position + optional x/z axis alignment).
    Works on a scratch MjData; returns (arm joint vector [rad], residual). With restarts > 0 the solve is
    repeated from random joint configurations and the best solution is kept."""
    best = _ik_once(model, data, site, target_pos, target_x, target_z, q_init, joints, iters, damping, tol)
    rng = np.random.default_rng(seed)
    jr = model.jnt_range[[model.joint(n).id for n in joints]]
    base = (data.qpos if q_init is None else q_init).copy()
    for _ in range(restarts):
        if best[1] < tol:
            break
        qi = base.copy()
        qi[qadr(model, joints)] = rng.uniform(jr[:, 0], jr[:, 1])
        sol = _ik_once(model, data, site, target_pos, target_x, target_z, qi, joints, iters, damping, tol)
        if sol[1] < best[1]:
            best = sol
    return best


def _ik_once(model, data, site, target_pos, target_x, target_z, q_init, joints, iters, damping, tol):
    d = mujoco.MjData(model)
    d.qpos[:] = data.qpos if q_init is None else q_init
    adr = qadr(model, joints)
    dof = np.array([model.jnt_dofadr[model.joint(n).id] for n in joints])
    lo = model.jnt_range[[model.joint(n).id for n in joints], 0]
    hi = model.jnt_range[[model.joint(n).id for n in joints], 1]
    sid = model.site(site).id
    jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    for _ in range(iters):
        mujoco.mj_kinematics(model, d)
        mujoco.mj_comPos(model, d)
        R = d.site_xmat[sid].reshape(3, 3)
        err = [target_pos - d.site_xpos[sid]]
        mujoco.mj_jacSite(model, d, jp, jr, sid)
        J = [jp[:, dof]]
        if target_x is not None:
            err.append(0.3 * np.cross(R[:, 0], target_x))
            J.append(0.3 * jr[:, dof])
        if target_z is not None:
            err.append(0.3 * np.cross(R[:, 2], target_z))
            J.append(0.3 * jr[:, dof])
        e, J = np.concatenate(err), np.vstack(J)
        if np.linalg.norm(e) < tol:
            break
        dq = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(len(e)), e)
        d.qpos[adr] = np.clip(d.qpos[adr] + dq, lo, hi)
    return d.qpos[adr].copy(), float(np.linalg.norm(e))
