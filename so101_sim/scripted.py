"""Scripted pick-and-place expert for automatic demonstrations (used by scripts/collect_data.py).

Top-down grasp with the fingers aligned to the object (cube faces), lift, transport, place on the yellow target pad,
release, retreat. Waypoints are solved with IK; motion between them is minimum-jerk in joint space.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from .scene import REST_Z
from .utils import ARM_JOINTS, ik_site, min_jerk, qadr

GRASP_Z = {"cube": 0.02, "cylinder": 0.035, "ball": 0.03}     # TCP height for the grasp
TASKS = {"cube": "pick up the red cube and place it on the yellow pad",
         "cylinder": "pick up the blue cylinder and place it on the yellow pad",
         "ball": "pick up the green ball and place it on the yellow pad"}


class PlanningError(RuntimeError):
    pass


class PickPlaceExpert:
    def __init__(self, m: mujoco.MjModel, d: mujoco.MjData, obj: str = "cube", rng: np.random.Generator | None = None,
                 speed: float = 1.0):
        self.m, self.d, self.obj = m, d, obj
        rng = rng or np.random.default_rng()
        g_max = float(m.jnt_range[m.joint("gripper").id, 1])
        adr = qadr(m, ARM_JOINTS)
        bid = m.body(obj).id
        p_obj = d.xpos[bid].copy()
        tid = m.body("target").id
        p_tgt = d.mocap_pos[m.body_mocapid[tid]].copy()
        down = np.array([0, 0, -1.0])

        def cam_dir(p, yaw_obj=None):
            """Camera direction for a top-down grasp: radial, or aligned with the cube faces (closest to radial)."""
            radial = math.atan2(p[1], p[0])
            if yaw_obj is None:
                phi = radial
            else:
                k = round((radial - yaw_obj) / (math.pi / 2))
                phi = yaw_obj + k * math.pi / 2
            return np.array([math.cos(phi), math.sin(phi), 0.0])

        yaw = None
        if obj == "cube":
            q = d.xquat[bid]
            yaw = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
        c_grasp = cam_dir(p_obj, yaw)
        c_place = cam_dir(p_tgt)

        def ik(p, x_axis=None, z_axis=None, init=None):
            q, e = ik_site(m, d, "gripperframe", p, x_axis, z_axis, q_init=init, restarts=60, seed=int(rng.integers(1 << 30)))
            if e > 2e-3:
                raise PlanningError(f"IK failed for {np.round(p, 3)} (residual {e*1e3:.1f} mm)")
            full = d.qpos.copy()
            full[adr] = q
            return q, full

        zg = GRASP_Z[obj]
        g, gf = ik(np.r_[p_obj[:2], zg], down, c_grasp)
        pre, _ = ik(np.r_[p_obj[:2], zg + 0.03], down, c_grasp, gf)
        hover, _ = ik(np.r_[p_obj[:2], zg + 0.12], init=gf)          # come from above: never sweep through objects
        lift, _ = ik(np.r_[p_obj[:2], zg + 0.12], init=gf)
        place_z = zg + (REST_Z[obj] - p_obj[2]) + 0.003
        pl, plf = ik(np.r_[p_tgt[:2], place_z], down, c_place)
        ppre, _ = ik(np.r_[p_tgt[:2], place_z + 0.03], down, c_place, plf)
        plift, _ = ik(np.r_[p_tgt[:2], place_z + 0.12], init=plf)

        j = lambda T: T * rng.uniform(0.85, 1.2) / speed            # noqa: E731  timing variation
        start = d.ctrl.copy()
        open_ = g_max
        self.waypoints = [
            (start, 0.0), (np.r_[hover, open_], j(1.6)), (np.r_[pre, open_], j(1.2)), (np.r_[g, open_], j(1.0)),
            (np.r_[g, 0.0], j(1.8)),
            (np.r_[g, 0.0], 0.3), (np.r_[lift, 0.0], j(1.4)), (np.r_[plift, 0.0], j(1.8)), (np.r_[ppre, 0.0], j(1.1)),
            (np.r_[pl, 0.0], j(0.7)), (np.r_[pl, open_], j(1.6)), (np.r_[ppre, open_], j(0.7)),
            (np.r_[plift, open_], j(0.9)), (start, j(2.0)), (start, 0.5)]
        self.t_marks = []
        t = 0.0
        self.lift_done = sum(w[1] for w in self.waypoints[:7])        # end of the lift segment (for early abort)
        for i in range(1, len(self.waypoints)):
            T = self.waypoints[i][1]
            self.t_marks.append((t, self.waypoints[i - 1][0], self.waypoints[i][0], T))
            t += T
        self.duration = t

    def __call__(self, t: float) -> np.ndarray:
        for t0, a, b, T in self.t_marks[::-1]:
            if t >= t0:
                return min_jerk(a, b, T, t - t0) if T > 0 else b.copy()
        return self.waypoints[0][0].copy()
