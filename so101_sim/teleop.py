"""Smooth Cartesian (TCP) teleoperation of the 5-DOF SO-101 by resolved-rate inverse kinematics.

Why it does not jitter or jump
------------------------------
* No pose-level IK is ever solved.  The controller integrates a joint *reference* ``q_ref`` with
  ``q_ref += qdot * dt``; it can never switch between IK branches.
* Operator inputs are turned into velocity commands through an acceleration limit (trapezoidal
  profiles), so the commanded TCP velocity is continuous.
* Singularities are handled by damped least squares whose damping only grows when the smallest
  singular value of the task Jacobian becomes small (smooth slow-down at full reach).
* Joint limits, the floor and the workspace boundary are *soft*: the allowed speed towards a limit
  decreases linearly with the remaining distance, and the whole joint velocity is scaled uniformly,
  so the TCP decelerates along its path instead of being clipped (no direction change, no chatter).
* The target is anti-windup clamped to the reachable reference, so releasing or reversing a key
  responds immediately even after pushing against a limit.

Task space (5-DOF arm => 5 controlled DOF)
------------------------------------------
* TCP position (3, world frame or tool frame)                   - closed loop on the reference
* pitch: tilt of the approach axis in the arm plane (0 = level, +pi/2 = pointing down)  - closed loop
* tool roll rate about the approach axis (0 = no twist: a top-down gripper keeps its finger
  direction in the world while panning)                           - rate controlled
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import mujoco
import numpy as np

from .utils import ARM_JOINTS, PINION_R


@dataclass
class TeleopConfig:
    lin_speed: float = 0.10       # m/s     max TCP speed
    lin_accel: float = 0.40       # m/s^2   TCP acceleration limit
    ang_speed: float = 0.9        # rad/s   max pitch / roll rate
    ang_accel: float = 3.6        # rad/s^2
    grip_speed: float = 2.0       # rad/s   servo rate (= 14.4 mm/s per finger, the Robonine spec)
    grip_accel: float = 12.0      # rad/s^2
    fine_scale: float = 0.3       # speed factor while "fine" (Shift) is held
    joint_speed: float = 2.5      # rad/s   hard cap for every arm joint
    limit_band: float = 0.20      # rad     soft zone in front of a joint limit
    limit_margin: float = 0.02    # rad     closest approach to a joint limit
    stretch_margin: float = 0.30  # rad     elbow is kept this far from full arm extension (singularity)
    floor_z: float = 0.004        # m       lowest allowed height of any gripper point
    floor_band: float = 0.03      # m       soft zone above floor_z
    r_min: float = 0.12           # m       TCP distance from the base axis (keeps clear of the base)
    r_max: float = 0.40           # m
    z_max: float = 0.40           # m
    ws_band: float = 0.03         # m       soft zone at r_min / r_max / z_max
    clik_gain: float = 20.0       # 1/s     closed-loop correction on the reference kinematics
    max_task_err: float = 0.001   # m, rad  anti-windup clamp of the task target
    max_track_err: float = 0.20   # rad     q_ref is kept within this of the measured joints
    damping: float = 0.02         # max DLS damping (weighted units)
    sigma_thresh: float = 0.008   # damping only below this singular value (last-resort safety net)
    ang_weight: float = 0.15      # m/rad   weight of the angular rows in the damped solve


@dataclass
class TeleopCommand:
    """Operator input for one control step. Axes are in [-1, 1]."""
    lin: np.ndarray = field(default_factory=lambda: np.zeros(3))   # x, y, z
    pitch: float = 0.0             # + tilts the gripper down
    roll: float = 0.0              # + rotates the tool about its approach axis
    grip: float = 0.0              # + opens, - closes (hold)
    fine: bool = False
    tool_frame: bool = False       # interpret lin in the tool frame (approach, finger axis, camera-up)


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _quintic(q0, v0, q1, T, t):
    """Quintic from (q0, v0, a=0) to (q1, 0, 0) over T: continuous position, velocity and acceleration."""
    t = min(max(t, 0.0), T)
    d = q1 - q0
    a3 = (10 * d - 6 * v0 * T) / T**3
    a4 = (-15 * d + 8 * v0 * T) / T**4
    a5 = (6 * d - 3 * v0 * T) / T**5
    return q0 + v0 * t + a3 * t**3 + a4 * t**4 + a5 * t**5


class TcpTeleopController:
    """Call :meth:`step` once per physics step; it returns the 6-vector ``ctrl`` for the actuators."""

    def __init__(self, model: mujoco.MjModel, cfg: TeleopConfig | None = None, site: str = "gripperframe"):
        self.m, self.cfg = model, cfg or TeleopConfig()
        self.kin = mujoco.MjData(model)                      # scratch data for the reference kinematics
        jid = [model.joint(n).id for n in ARM_JOINTS]
        self.qadr = np.array([model.jnt_qposadr[j] for j in jid])
        self.dadr = np.array([model.jnt_dofadr[j] for j in jid])
        self.lo, self.hi = model.jnt_range[jid, 0].copy(), model.jnt_range[jid, 1].copy()
        self.g_adr = model.jnt_qposadr[model.joint("gripper").id]
        self.f_adr = [model.jnt_qposadr[model.joint(n).id] for n in ("left_finger", "right_finger")]
        self.g_max = float(model.jnt_range[model.joint("gripper").id, 1])
        self.sid = model.site(site).id
        self.flex_jid = model.joint("wrist_flex").id
        self.lo_joint, self.hi_joint = self.lo.copy(), self.hi.copy()
        self.q_stretch = self._find_stretch_angle()
        self.k_sign = 1.0
        self._jp, self._jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        self._guards = self._collect_guard_points()
        self.status = ""                                     # human-readable reason when slowed down
        self.reset_from_qpos(model.qpos0)

    # ------------------------------------------------------------------ setup
    def _collect_guard_points(self):
        """Body-frame vertices of the gripper's collision geometry (used to keep it above the floor)."""
        out = []
        for bname in ("parallel_gripper", "left_finger", "right_finger"):
            b = self.m.body(bname).id
            pts = []
            for g in range(self.m.ngeom):
                if self.m.geom_bodyid[g] != b or self.m.geom_contype[g] == 0 and self.m.geom_conaffinity[g] == 0:
                    continue
                if self.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                    mid = self.m.geom_dataid[g]
                    v = self.m.mesh_vert[self.m.mesh_vertadr[mid]:self.m.mesh_vertadr[mid] + self.m.mesh_vertnum[mid]]
                    R = np.zeros(9)
                    mujoco.mju_quat2Mat(R, self.m.geom_quat[g])
                    pts.append(v @ R.reshape(3, 3).T + self.m.geom_pos[g])
            if pts:
                out.append((b, np.vstack(pts)[::3]))
        return out

    def _find_stretch_angle(self):
        """Elbow angle at which upper and lower arm are collinear (full extension = singular)."""
        k, js, jw = self.kin, self.m.joint("shoulder_lift").id, self.m.joint("wrist_flex").id
        best = (-1.0, 0.0)
        for qe in np.linspace(self.lo[2], self.hi[2], 1001):
            k.qpos[:] = self.m.qpos0
            k.qpos[self.qadr[2]] = qe
            mujoco.mj_kinematics(self.m, k)
            mujoco.mj_comPos(self.m, k)
            mujoco.mj_fwdPosition(self.m, k)
            dist = np.linalg.norm(k.xanchor[jw] - k.xanchor[js])
            best = max(best, (dist, qe))
        return best[1]

    def reset_from_qpos(self, qpos):
        """Synchronise the reference with a robot state (call after every reset of the simulation)."""
        self.q = np.asarray(qpos)[self.qadr].astype(float).copy()
        # teleop bounds = joint limits + a soft stop before full extension on the current elbow branch
        self.lo, self.hi = self.lo_joint.copy(), self.hi_joint.copy()
        qe, m_ = self.q[2], self.cfg.stretch_margin
        if qe >= self.q_stretch:
            self.lo[2] = min(max(self.lo[2], self.q_stretch + m_), qe)
        else:
            self.hi[2] = max(min(self.hi[2], self.q_stretch - m_), qe)
        self.g = float(np.asarray(qpos)[self.g_adr])
        self.v = np.zeros(5)                                  # x y z pitch roll (internal, ramped)
        self.qdot = np.zeros(5)                               # last reference joint velocity
        self.gv = 0.0
        self.grip_goal = None
        self.home_traj = None
        self._fk()
        # orient the pitch axis so that +pitch tilts the gripper down
        rh = self.p.copy()
        rh[2] = 0
        rh /= max(np.linalg.norm(rh), 1e-9)
        self.k_sign = 1.0 if np.dot(self.kin.xaxis[self.flex_jid], np.cross([0, 0, 1.0], rh)) > 0 else -1.0
        self._fk()
        self.P = np.r_[self.p, self.pitch]
        self.q_home = self.q.copy()
        self.g_home = self.g

    # ------------------------------------------------------------------ kinematics of the reference
    def _fk(self):
        k = self.kin
        k.qpos[self.qadr] = self.q
        k.qpos[self.g_adr] = self.g
        k.qpos[self.f_adr] = PINION_R * self.g
        mujoco.mj_kinematics(self.m, k)
        mujoco.mj_comPos(self.m, k)
        R = k.site_xmat[self.sid].reshape(3, 3)
        self.p = k.site_xpos[self.sid].copy()
        self.R = R
        a = R[:, 0]                                           # approach
        kk = self.k_sign * k.xaxis[self.flex_jid]            # pitch axis (perpendicular to the arm plane)
        rhat = np.cross(kk, [0, 0, 1.0])                     # forward, horizontal, in the arm plane
        self.a, self.kaxis = a, kk
        self.pitch = math.atan2(-a[2], float(np.dot(a, rhat)))
        mujoco.mj_jacSite(self.m, k, self._jp, self._jr, self.sid)
        Jp, Jr = self._jp[:, self.dadr], self._jr[:, self.dadr]
        self.J = np.vstack([Jp, kk @ Jr, a @ Jr])

    def tcp_pose(self):
        """(position, pitch, approach vector) of the reference."""
        return self.p.copy(), self.pitch, self.a.copy()

    # ------------------------------------------------------------------ main step
    def go_home(self, duration=None):
        """Smooth joint-space return to the pose of the last reset (starts from the current velocity)."""
        dq = np.abs(self.q_home - self.q).max()
        T = duration or max(1.0, dq / 0.8)
        self.home_traj = (0.0, T, self.q.copy(), self.qdot.copy(), self.g, self.gv)

    def toggle_gripper(self):
        self.grip_goal = 0.0 if self.g > 0.5 * self.g_max else self.g_max

    def step(self, cmd: TeleopCommand, dt: float, q_meas=None):
        c = self.cfg
        # ---- scripted return to home (joint space, min-jerk)
        if self.home_traj is not None:
            t, T, q0, v0, g0, gv0 = self.home_traj
            t += dt
            q_new = _quintic(q0, v0, self.q_home, T, t)
            self.qdot = (q_new - self.q) / dt
            self.q = q_new
            g_new = float(_quintic(g0, gv0, self.g_home, T, t))
            self.gv = (g_new - self.g) / dt
            self.g = g_new
            self.v[:] = 0
            self.home_traj = None if t >= T else (t, T, q0, v0, g0, gv0)
            self._fk()
            self.P = np.r_[self.p, self.pitch]
            self.status = "homing"
            return np.r_[self.q, self.g]

        # ---- operator command -> smooth task velocity (acceleration limited)
        s_fine = c.fine_scale if cmd.fine else 1.0
        lin = np.clip(np.asarray(cmd.lin, float), -1, 1) * c.lin_speed * s_fine
        if cmd.tool_frame:
            lin = self.R @ lin
        tgt = np.r_[lin, np.clip(cmd.pitch, -1, 1) * c.ang_speed * s_fine, np.clip(cmd.roll, -1, 1) * c.ang_speed * s_fine]
        # vector acceleration limits (a per-axis limit would bend the path while ramping)
        dv = tgt - self.v
        for sl, amax in ((slice(0, 3), c.lin_accel), (slice(3, 5), c.ang_accel)):
            n = np.linalg.norm(dv[sl])
            if n > amax * dt:
                dv[sl] *= amax * dt / n
        self.v += dv

        # ---- soft workspace boundary on the commanded velocity (target based)
        v = self.v.copy()
        self.status = ""
        r_vec = self.P[:2]
        r = np.linalg.norm(r_vec)
        if r > 1e-6:
            rh = r_vec / r
            vr = float(np.dot(v[:2], rh))
            if vr > 0:
                f = np.clip((c.r_max - r) / c.ws_band, 0, 1)
            else:
                f = np.clip((r - c.r_min) / c.ws_band, 0, 1)
            if f < 1:
                v[:2] -= (1 - f) * vr * rh
                self.status = "workspace"
        if v[2] > 0:
            f = np.clip((c.z_max - self.P[2]) / c.ws_band, 0, 1)
            if f < 1:
                v[2] *= f
                self.status = "workspace"

        # ---- resolved-rate IK with closed-loop correction on position and pitch
        err = np.r_[self.P[:3] - self.p, _wrap(self.P[3] - self.pitch), 0.0]
        xdot = v + c.clik_gain * err
        W = np.diag([1, 1, 1, c.ang_weight, c.ang_weight])
        Jw = W @ self.J
        smin = np.linalg.svd(Jw, compute_uv=False)[-1]
        lam2 = 0.0 if smin >= c.sigma_thresh else (1 - (smin / c.sigma_thresh) ** 2) * c.damping ** 2
        Ainv = np.linalg.inv(Jw @ Jw.T + lam2 * np.eye(5))
        qdot = Jw.T @ (Ainv @ (W @ xdot))
        if lam2 > 0:
            self.status = "singularity"
            achieved = self.J @ (Jw.T @ (Ainv @ (W @ v)))       # task velocity the damped solve delivers
        else:
            achieved = v

        # ---- uniform scaling for joint limits, floor and joint speed (keeps the direction)
        s = 1.0
        for j in range(5):
            if qdot[j] > 0:
                room = self.hi[j] - c.limit_margin - self.q[j]
            elif qdot[j] < 0:
                room = self.q[j] - (self.lo[j] + c.limit_margin)
            else:
                continue
            allowed = c.joint_speed * np.clip(room / c.limit_band, 0.0, 1.0)
            if abs(qdot[j]) > allowed:
                s = min(s, allowed / abs(qdot[j]))
                self.status = "arm fully extended" if j == 2 and (
                    (qdot[j] < 0 and self.lo[2] > self.lo_joint[2]) or (qdot[j] > 0 and self.hi[2] < self.hi_joint[2])
                ) else f"joint limit: {ARM_JOINTS[j]}"
        sf = self._floor_scale(qdot)
        if sf < s:
            s, self.status = sf, "floor"
        vmax = np.abs(qdot).max()
        if vmax * s > c.joint_speed:
            s = c.joint_speed / vmax
        qdot *= s
        q_old = self.q.copy()
        self.q = np.clip(self.q + qdot * dt, self.lo, self.hi)
        if q_meas is not None:                                # do not wind up against a blocked robot
            qm = np.asarray(q_meas)[self.qadr]
            self.q = np.clip(self.q, qm - c.max_track_err, qm + c.max_track_err)
        self.qdot = (self.q - q_old) / dt
        # the internal velocity state follows the task velocity that was actually realised, so a stalled
        # robot (limit, floor, singularity) reverses immediately and the target never winds up
        progress = s * achieved
        progress[4] = s * v[4]
        self.v = progress
        self.P[:4] += progress[:4] * dt

        # ---- gripper (servo angle), acceleration limited, optional goal from toggle
        if cmd.grip != 0:
            self.grip_goal = None
            gt = float(np.clip(cmd.grip, -1, 1)) * c.grip_speed * s_fine
        elif self.grip_goal is not None:
            dist = self.grip_goal - self.g
            gt = math.copysign(min(c.grip_speed, math.sqrt(1.6 * c.grip_accel * abs(dist)), 8.0 * abs(dist)), dist)
            if abs(dist) < 1e-5:
                self.grip_goal, gt = None, 0.0
        else:
            gt = 0.0
        # brake before the end stops instead of hitting them at full speed (80 % of the decel budget)
        # (sqrt profile = constant deceleration, blended into an exponential final approach)
        room_up, room_dn = max(self.g_max - self.g, 0.0), max(self.g, 0.0)
        gt = min(gt, math.sqrt(1.6 * c.grip_accel * room_up), 8.0 * room_up + 1e-4)
        gt = max(gt, -math.sqrt(1.6 * c.grip_accel * room_dn), -8.0 * room_dn - 1e-4)
        self.gv += np.clip(gt - self.gv, -c.grip_accel * dt, c.grip_accel * dt)
        g_new = float(np.clip(self.g + self.gv * dt, 0.0, self.g_max))
        if g_new in (0.0, self.g_max):
            self.gv = 0.0
        self.g = g_new

        # ---- reference kinematics + anti-windup of the target
        self._fk()
        e = self.P[:3] - self.p
        n = np.linalg.norm(e)
        if n > c.max_task_err:
            self.P[:3] = self.p + e * (c.max_task_err / n)
        ep = _wrap(self.P[3] - self.pitch)
        if abs(ep) > c.max_task_err * 2:
            self.P[3] = self.pitch + math.copysign(c.max_task_err * 2, ep)
        return np.r_[self.q, self.g]

    def _floor_scale(self, qdot):
        """Largest s <= 1 such that every gripper point i satisfies  vz_i * s >= -k (z_i - floor_z).

        Uses the twist of each gripper body, so all points are evaluated every step (continuous in the
        state: no switching between candidate points, hence no velocity steps)."""
        c, k = self.cfg, self.kin
        kfl = c.lin_speed / c.floor_band
        s = 1.0
        jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        for b, pts in self._guards:
            R, x = k.xmat[b].reshape(3, 3), k.xpos[b]
            w = pts @ R.T + x
            low = w[:, 2] < c.floor_z + 4 * c.floor_band
            if not low.any():
                continue
            mujoco.mj_jacBody(self.m, k, jp, jr, b)
            v_b, om = jp[:, self.dadr] @ qdot, jr[:, self.dadr] @ qdot
            rel = w[low] - x
            vz = v_b[2] + om[0] * rel[:, 1] - om[1] * rel[:, 0]
            allowed = kfl * np.maximum(w[low, 2] - c.floor_z, 0.0)
            down = vz < -1e-12
            if down.any():
                s = min(s, float(np.min(allowed[down] / -vz[down])))
        return max(s, 0.0)
