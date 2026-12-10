#!/usr/bin/env python3
"""Headless evaluation of the keyboard TCP teleoperation (exit code 0 = all checks pass).

The controller is driven with *binary* key states, exactly as produced by the keyboard UI, and the full
physics is simulated. Writes docs/teleop_eval.md and docs/images/teleop_*.png.

Usage: python scripts/eval_teleop.py [--no-plots]
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run without installing the package
from so101_sim.teleop import TcpTeleopController, TeleopCommand, TeleopConfig  # noqa: E402
from so101_sim.utils import ARM_JOINTS, PICK_XML, ROOT, SCENE_XML, reset_to_keyframe  # noqa: E402

RESULTS, NOTES = [], []


def check(name, ok, value, criterion):
    RESULTS.append((name, bool(ok), value, criterion))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {value}   (criterion: {criterion})")


def cmd(x=0, y=0, z=0, pitch=0, roll=0, grip=0, fine=False, tool=False):
    return TeleopCommand(lin=np.array([x, y, z], float), pitch=pitch, roll=roll, grip=grip, fine=fine, tool_frame=tool)


class Session:
    """Physics + controller, logging everything needed for the metrics."""

    def __init__(self, xml=SCENE_XML, key="ready", cfg=None):
        self.m = mujoco.MjModel.from_xml_path(str(xml))
        self.d = mujoco.MjData(self.m)
        reset_to_keyframe(self.m, self.d, key)
        self.c = TcpTeleopController(self.m, cfg)
        self.c.reset_from_qpos(self.d.qpos)
        self.d.ctrl[:] = np.r_[self.c.q, self.c.g]
        self.dt = self.m.opt.timestep
        self.sid = self.m.site("gripperframe").id
        self.adr = np.array([self.m.jnt_qposadr[self.m.joint(n).id] for n in ARM_JOINTS])
        self.dadr = np.array([self.m.jnt_dofadr[self.m.joint(n).id] for n in ARM_JOINTS])
        self.log = []
        self.w0 = self.warnings()
        self.t_ctrl = []

    def warnings(self):
        return int(sum(self.d.warning[i].number for i in range(len(self.d.warning))))

    def run(self, command, T, tag=""):
        for _ in range(int(round(T / self.dt))):
            t0 = time.perf_counter()
            ctrl = self.c.step(command, self.dt, q_meas=self.d.qpos)
            self.t_ctrl.append(time.perf_counter() - t0)
            self.d.ctrl[:] = ctrl
            mujoco.mj_step(self.m, self.d)
            R = self.d.site_xmat[self.sid].reshape(3, 3)
            self.log.append(dict(t=self.d.time, tag=tag, ctrl=ctrl.copy(), q=self.d.qpos[self.adr].copy(),
                                 qd=self.d.qvel[self.dadr].copy(), p=self.d.site_xpos[self.sid].copy(),
                                 a=R[:, 0].copy(), cam=R[:, 2].copy(), pref=self.c.p.copy(), pitch=self.c.pitch,
                                 w=self.d.cvel[self.m.body("parallel_gripper").id][:3].copy(), status=self.c.status,
                                 g=self.d.qpos[self.m.jnt_qposadr[self.m.joint("gripper").id]]))
        return self

    def arr(self, k, tag=None):
        rows = self.log if tag is None else [r for r in self.log if r["tag"] == tag]
        return np.array([r[k] for r in rows])


def lowpass(x, n=25):
    k = np.ones(n) / n
    pad = np.pad(x, ((n // 2, n - 1 - n // 2), (0, 0)), mode="edge")
    return np.vstack([np.convolve(pad[:, i], k, mode="valid") for i in range(x.shape[1])]).T


def smoothness(s: Session, tag=None):
    """Return (max reference joint speed, max reference joint accel, HF ratio of measured joint velocity)."""
    ctrl = s.arr("ctrl", tag)[:, :5]
    dq = np.diff(ctrl, axis=0) / s.dt
    ddq = np.diff(dq, axis=0) / s.dt
    qd = s.arr("qd", tag)
    hf = np.sqrt(((qd - lowpass(qd)) ** 2).mean()) / max(np.abs(qd).max(), 1e-9)
    return np.abs(dq).max(), np.abs(ddq).max(), hf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()
    cfg = TeleopConfig()
    plots = {}

    # ------------------------------------------------------------ 1. single-axis moves in free space
    axes = {"+x": cmd(x=1), "-x": cmd(x=-1), "+y": cmd(y=1), "-y": cmd(y=-1), "+z": cmd(z=1), "-z": cmd(z=-1)}
    for name, c_ in axes.items():
        s = Session(key="teleop")
        s.run(cmd(), 0.3, "settle").run(c_, 1.2, "move").run(cmd(), 0.8, "stop")
        p = s.arr("p", "move")
        pref = s.arr("pref", "move")
        vmax_ref, amax_ref, hf = smoothness(s)
        d = pref[-1] - pref[0]
        u = d / np.linalg.norm(d)
        dev = np.linalg.norm((pref - pref[0]) - np.outer((pref - pref[0]) @ u, u), axis=1).max()
        axis_i = "xyz".index(name[1])
        expect = np.zeros(3)
        expect[axis_i] = 1 if name[0] == "+" else -1
        dir_err = math.degrees(math.acos(np.clip(u @ expect, -1, 1)))
        pitch = s.arr("pitch")
        cam = s.arr("cam")
        twist = math.degrees(math.acos(np.clip(np.dot(cam[0], cam[-1]) / (np.linalg.norm(cam[0]) * np.linalg.norm(cam[-1])), -1, 1)))
        v_tcp = np.linalg.norm(np.diff(s.arr("p"), axis=0), axis=1) / s.dt
        stop_drift = np.linalg.norm(s.arr("p", "stop")[-1] - s.arr("p", "stop")[-200])
        plots[name] = s
        check(f"move {name} (1.2 s key hold)",
              dev < 1e-3 and dir_err < 2 and abs(pitch[-1] - pitch[0]) < math.radians(0.5) and hf < 0.01
              and vmax_ref <= cfg.joint_speed + 1e-6 and stop_drift < 2e-4 and s.warnings() == s.w0,
              f"travel {np.linalg.norm(d)*1e3:.0f} mm, path deviation {dev*1e3:.2f} mm, direction error {dir_err:.2f} deg, "
              f"pitch drift {math.degrees(pitch[-1]-pitch[0]):.3f} deg, peak TCP speed {v_tcp.max()*1e3:.0f} mm/s, "
              f"joint-velocity HF ratio {hf*100:.2f} %, max ref joint speed {vmax_ref:.2f} rad/s",
              "straight (< 1 mm), < 2 deg off-axis, pitch drift < 0.5 deg, HF < 1 %, no jumps, stops within 0.2 mm")

    # ------------------------------------------------------------ 2. orientation keys
    for name, c_ in {"pitch +": cmd(pitch=1), "pitch -": cmd(pitch=-1), "roll +": cmd(roll=1), "roll -": cmd(roll=-1)}.items():
        s = Session(key="teleop")
        s.run(cmd(), 0.3, "settle").run(c_, 0.8, "move").run(cmd(), 0.6, "stop")
        p = s.arr("pref")
        drift = np.linalg.norm(p[-1] - p[0])
        _, _, hf = smoothness(s)
        dq = s.arr("ctrl")[-1, :5] - s.arr("ctrl")[0, :5]
        check(f"{name} (0.8 s hold)", drift < 1e-3 and hf < 0.01,
              f"TCP position change {drift*1e3:.2f} mm, joint change {np.round(dq, 3).tolist()} rad, HF ratio {hf*100:.2f} %",
              "TCP stays put (< 1 mm), HF < 1 %")

    # ------------------------------------------------------------ 3. pushing into limits, then reversing
    for name, push, back, key in (("reach (+x into full extension)", cmd(x=1), cmd(x=-1), "teleop"),
                                  ("floor (-z until the fingertips reach the table)", cmd(z=-1), cmd(z=1), "teleop"),
                                  ("height (+z to the top)", cmd(z=1), cmd(z=-1), "teleop"),
                                  ("pitch limit (pitch + until the wrist stops)", cmd(pitch=1), cmd(pitch=-1), "teleop"),
                                  ("wrist roll limit (roll +)", cmd(roll=1), cmd(roll=-1), "teleop"),
                                  ("base clearance (-x towards the base)", cmd(x=-1), cmd(x=1), "teleop")):
        s = Session(key=key)
        s.run(cmd(), 0.2, "settle").run(push, 6.0, "push").run(back, 0.6, "back")
        qd_end = s.arr("qd", "push")[-500:]
        ctrl_push = s.arr("ctrl", "push")[:, :5]
        jitter = np.abs(np.diff(ctrl_push[-500:], 2, axis=0)).max() / s.dt ** 2
        osc = np.sqrt((qd_end ** 2).mean())
        _, amax_ref, hf = smoothness(s, "push")
        cb = s.arr("ctrl", "back")[:, :5]
        moved_back = np.abs(cb[150] - cb[0]).max()             # joint motion within 0.3 s of reversing
        status = s.log[len(s.arr("t", "settle")) + len(ctrl_push) - 1]["status"]
        floor_ok = True
        if "floor" in name:
            con = [(s.m.geom(s.d.contact[i].geom1).name, s.m.geom(s.d.contact[i].geom2).name) for i in range(s.d.ncon)]
            floor_ok = not any("floor" in a or "floor" in b for a, b in con)
        check(f"push: {name}", osc < 2e-3 and jitter < 5.0 and moved_back > 1e-3 and floor_ok and s.warnings() == s.w0,
              f"stops with '{status}', residual |qvel| {osc:.1e} rad/s, ref accel at rest {jitter:.2e} rad/s^2, "
              f"max ref accel {amax_ref:.1f} rad/s^2, moved back {moved_back*1e3:.0f} mrad within 0.3 s of reversing"
              + ("" if floor_ok else ", FLOOR CONTACT"),
              "comes to rest without oscillation, reversal responds within 0.3 s" + (", no floor contact" if "floor" in name else ""))
        plots[f"push {name}"] = s

    # ------------------------------------------------------------ 4. tool frame + fine mode
    s = Session(key="teleop")
    s.run(cmd(), 0.2, "settle").run(cmd(x=1, tool=True), 1.0, "move")
    p = s.arr("pref", "move")
    d = (p[-1] - p[0]) / np.linalg.norm(p[-1] - p[0])
    ang = math.degrees(math.acos(np.clip(d @ s.arr("a", "move")[0], -1, 1)))
    check("tool frame: W moves along the approach axis", ang < 3, f"angle to approach axis {ang:.2f} deg", "< 3 deg")
    s = Session(key="teleop")
    s.run(cmd(), 0.2, "settle").run(cmd(y=1, fine=True), 2.0, "move")
    v = np.linalg.norm(np.diff(s.arr("p", "move"), axis=0), axis=1).max() / s.dt
    check("fine mode (Shift)", abs(v - cfg.lin_speed * cfg.fine_scale) < 0.005, f"peak speed {v*1e3:.1f} mm/s",
          f"{cfg.lin_speed*cfg.fine_scale*1e3:.0f} mm/s +/- 5")

    # ------------------------------------------------------------ 5. gripper keys
    s = Session(key="teleop")
    s.run(cmd(), 0.2, "settle").run(cmd(grip=-1), 3.0, "close").run(cmd(grip=1), 1.0, "open")
    g = s.arr("ctrl")[:, 5]
    gd = np.diff(g) / s.dt
    gdd = np.diff(gd) / s.dt
    gm = s.arr("g")
    c = s.c
    c.toggle_gripper()
    s.run(cmd(), 3.5, "toggle")
    check("gripper hold-to-close / open / toggle",
          np.abs(gd).max() <= cfg.grip_speed + 1e-6 and np.abs(gdd).max() <= cfg.grip_accel + 1e-3
          and abs(s.arr("g", "toggle")[-1] - (0.0 if gm[-1] > 2.6 else 5.2322)) < 0.02,
          f"max servo-command rate {np.abs(gd).max():.2f} rad/s ({np.abs(gd).max()*7.2:.1f} mm/s per finger), "
          f"max accel {np.abs(gdd).max():.1f} rad/s^2; toggle reached {s.arr('g', 'toggle')[-1]:.3f} rad",
          f"rate <= {cfg.grip_speed} rad/s, accel <= {cfg.grip_accel} rad/s^2, toggle reaches the end stop")

    # ------------------------------------------------------------ 6. fuzz: 120 s of random key mashing
    rng = np.random.default_rng(0)
    s = Session(key="teleop")
    t = 0.0
    while t < 120.0:
        T = rng.uniform(0.05, 1.0)
        k = rng.integers(-1, 2, size=6) * (rng.random(6) < 0.35)
        s.run(cmd(x=k[0], y=k[1], z=k[2], pitch=k[3], roll=k[4], grip=k[5], fine=rng.random() < 0.2,
                  tool=rng.random() < 0.3), T, "fuzz")
        if rng.random() < 0.02:
            s.c.go_home()
        t += T
    ctrl = s.arr("ctrl")
    q = s.arr("q")
    lo, hi = s.c.lo, s.c.hi
    vmax_ref, amax_ref, hf = smoothness(s)
    within = np.all(ctrl[:, :5] >= lo - 1e-9) and np.all(ctrl[:, :5] <= hi + 1e-9)
    track = np.abs(q - ctrl[:, :5]).max()
    print(f"   fuzz detail: finite={np.isfinite(ctrl).all()} within={within} vmax_ref={vmax_ref:.6f} hf={hf:.4f} "
          f"warnings={s.warnings()-s.w0} track={track:.3f} amax_ref={amax_ref:.1f}")
    check("fuzz: 120 s random key mashing", np.isfinite(ctrl).all() and within and vmax_ref <= cfg.joint_speed + 1e-6
          and hf < 0.02 and s.warnings() == s.w0 and track < 0.25 and amax_ref < 100,
          f"finite, joint limits respected, max ref joint speed {vmax_ref:.2f} rad/s, max ref accel {amax_ref:.0f} rad/s^2, "
          f"joint-velocity HF ratio {hf*100:.2f} %, max tracking error {track*1e3:.0f} mrad, warnings {s.warnings()-s.w0}",
          "no NaN / limit violations / warnings, ref speed <= cap, ref accel < 100 rad/s^2 (no spikes), HF < 2 %")
    plots["fuzz"] = s

    # ------------------------------------------------------------ 7. teleoperated pick by a key-tapping virtual operator
    s = Session(xml=PICK_XML, key="teleop")
    cube = s.m.body("cube").id
    phase, t_phase, lift0 = "tilt", 0.0, None
    for _ in range(int(25.0 / s.dt)):
        p_tcp = s.d.site_xpos[s.sid]
        target = s.d.xpos[cube].copy()
        e = target - p_tcp
        if phase == "tilt":                                   # point the gripper (almost) straight down
            c_ = cmd(pitch=1, fine=s.c.pitch > math.radians(80))
            if s.c.pitch > math.radians(88) or (s.c.status.startswith("joint limit") and s.c.pitch > math.radians(75)):
                phase = "align"
        elif phase == "align":
            keys = [np.sign(e[i]) if abs(e[i]) > 0.002 else 0 for i in range(2)]
            if np.linalg.norm(e[:2]) < 0.003:
                phase = "descend"
            c_ = cmd(x=keys[0], y=keys[1], fine=np.linalg.norm(e[:2]) < 0.02)
        elif phase == "descend":
            keys = [np.sign(e[i]) if abs(e[i]) > 0.002 else 0 for i in range(2)]
            c_ = cmd(x=keys[0], y=keys[1], z=-1 if e[2] < -0.002 else 0, fine=-e[2] < 0.03)
            if -e[2] < 0.002:
                phase, t_phase = "close", s.d.time
        elif phase == "close":
            c_ = cmd(grip=-1)
            if s.d.time - t_phase > 3.0:
                phase, t_phase, lift0 = "lift", s.d.time, s.d.xpos[cube][2]
        elif phase == "lift":                                 # tilt back when the wrist reaches its limit
            c_ = cmd(z=1, pitch=-1 if s.c.status.startswith("joint limit") else 0)
            if s.d.time - t_phase > 2.0:
                phase, t_phase = "hold", s.d.time
        else:
            c_ = cmd()
            if s.d.time - t_phase > 1.5:
                break
        s.run(c_, s.dt, phase)
    lifted = s.d.xpos[cube][2] - 0.02
    check("teleoperated pick of the cube (virtual operator tapping keys)", phase == "hold" and lifted > 0.08,
          f"final phase '{phase}', cube lifted {lifted*1e3:.0f} mm in {s.d.time:.1f} s", "cube lifted > 80 mm")
    plots["pick"] = s

    tc = np.array(s.t_ctrl)
    real_arm_checks(plots)
    NOTES.append(f"Controller cost: {tc.mean()*1e6:.0f} us mean, {np.percentile(tc, 99)*1e6:.0f} us p99 per 2 ms physics step "
                 f"(includes reference kinematics, Jacobian, SVD and floor guard).")
    if not args.no_plots:
        make_plots(plots)
    write_report()
    n_fail = sum(not r[1] for r in RESULTS)
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} checks passed")
    return 1 if n_fail else 0


def real_arm_checks(plots):
    """Real SO-101 mirroring, driven by a synthetic arm (12-bit quantised, noisy readings at 100 Hz)."""
    from so101_sim.real_arm import FakeArm, Real2SimMap, RealArmMirror, SyncReader
    # mapping
    mp = Real2SimMap(sign=[1, -1, 1, 1, -1], offset_deg=[10, 0, -5, 0, 0], grip_closed=95.0, grip_open=5.0)
    r = {"shoulder_pan.pos": 40.0, "shoulder_lift.pos": 30.0, "elbow_flex.pos": -5.0, "wrist_flex.pos": 0.0,
         "wrist_roll.pos": 90.0, "gripper.pos": 50.0}
    q = mp.to_sim(r, 5.2322)
    exp = [math.radians(30), -math.radians(30), 0.0, 0.0, -math.radians(90), 0.5 * 5.2322]
    check("real->sim mapping (sign, offset, inverted gripper range)", np.allclose(q, exp, atol=1e-9),
          f"{np.round(q, 4).tolist()}", f"{np.round(exp, 4).tolist()}")
    # mirroring
    m = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    d = mujoco.MjData(m)
    reset_to_keyframe(m, d, "teleop")
    fake = FakeArm(clock=lambda: d.time)
    reader = SyncReader(fake, clock=lambda: d.time, period=0.01)
    mirror = RealArmMirror(m, reader, Real2SimMap(), d.ctrl.copy())
    jid = [m.joint(n).id for n in ARM_JOINTS + ["gripper"]]
    adr = np.array([m.jnt_qposadr[j] for j in jid])
    dadr = np.array([m.jnt_dofadr[j] for j in jid])
    log = []
    for _ in range(int(20.0 / m.opt.timestep)):
        ctrl = mirror.step(m.opt.timestep)
        d.ctrl[:] = ctrl
        mujoco.mj_step(m, d)
        t = d.time - fake.t0
        truth = np.clip(np.r_[np.radians(fake.true_deg(t)), np.clip(fake.true_grip(t) / 100, 0, 1) * mirror.g_max],
                        mirror.lo, mirror.hi)
        log.append((d.time, d.qpos[adr].copy(), d.qvel[dadr].copy(), truth, ctrl.copy(), mirror.status))
    t = np.array([x[0] for x in log])
    q = np.array([x[1] for x in log])
    qd = np.array([x[2] for x in log])
    truth = np.array([x[3] for x in log])
    ctrl = np.array([x[4] for x in log])
    ss = t > 3.0                                                # after the initial sync
    best_lag, best_err = 0.0, 1e9
    for lag in np.arange(0, 0.2, 0.002):                        # latency = shift that best aligns sim with truth
        k = int(round(lag / m.opt.timestep))
        e = np.abs(q[ss][k:, :5] - truth[ss][:len(truth[ss]) - k, :5]).max() if k else np.abs(q[ss, :5] - truth[ss, :5]).max()
        if e < best_err:
            best_lag, best_err = lag, e
    err = np.abs(q[ss, :5] - truth[ss, :5]).max()
    hf = np.sqrt(((qd[ss, :5] - lowpass(qd[ss, :5])) ** 2).mean()) / np.abs(qd[ss, :5]).max()
    dctrl = np.abs(np.diff(ctrl[ss], axis=0)).max(axis=0) / m.opt.timestep
    check("real-arm mirroring (synthetic arm, 12-bit + noise, 100 Hz reads)",
          best_err < 0.02 and best_lag < 0.1 and hf < 0.01 and log[-1][5] == "mirroring",
          f"max joint error {math.degrees(err):.2f} deg (after removing {best_lag*1e3:.0f} ms latency: "
          f"{math.degrees(best_err):.2f} deg), joint-velocity HF ratio {hf*100:.2f} %, max ctrl rate "
          f"{dctrl[:5].max():.2f} rad/s, status '{log[-1][5]}'",
          "latency < 100 ms, < 1.2 deg error after latency, HF < 1 % (no quantisation chatter)")
    # resync after a jump (e.g. reconnect): speed limited, smooth
    mirror2 = RealArmMirror(m, SyncReader(FakeArm(clock=lambda: d.time), clock=lambda: d.time), Real2SimMap(),
                            np.r_[[1.0, -1.0, 1.0, -1.0, 2.0], 0.0])
    xs = np.array([mirror2.step(m.opt.timestep) for _ in range(1500)])
    v = np.diff(xs, axis=0) / m.opt.timestep
    check("real-arm resync after a 2.6 rad jump", np.abs(v[:, :5]).max() <= 4.0 + 1e-9 and np.isfinite(xs).all(),
          f"max sim target speed {np.abs(v[:, :5]).max():.2f} rad/s, reaches the real pose in "
          f"{np.argmax(np.abs(xs[:, :5] - xs[-1, :5]).max(axis=1) < 0.01) * m.opt.timestep:.2f} s",
          "speed limited to 4 rad/s, no jump")
    plots["real"] = (t, q, truth)


def make_plots(plots):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sub, grid = "#59636e", "#d0d7de"
    plt.rcParams.update({"axes.edgecolor": grid, "axes.labelcolor": sub, "xtick.color": sub, "ytick.color": sub,
                         "font.size": 9, "axes.titlesize": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#eaeef2"})
    cols = ["#0969da", "#cf222e", "#1a7f37", "#8250df", "#bf8700"]
    out = ROOT / "docs" / "images"
    fig, axs = plt.subplots(2, 3, figsize=(12, 6))
    for ax, name in zip(axs[0], ["+x", "+y", "-z"]):
        s = plots[name]
        t = s.arr("t")
        v = np.vstack([np.zeros(3), np.diff(s.arr("p"), axis=0) / s.dt])
        for i, lab in enumerate("xyz"):
            ax.plot(t, v[:, i] * 1e3, color=cols[i], lw=1.3, label=f"v{lab}")
        ax.set_title(f"TCP velocity, key {name} held 0.3-1.5 s")
        ax.set_ylabel("mm/s")
        ax.set_xlabel("time [s]")
        ax.legend(frameon=False, fontsize=8)
    for ax, name in zip(axs[1], ["+x", "+y", "-z"]):
        s = plots[name]
        t = s.arr("t")
        for j in range(5):
            ax.plot(t, s.arr("qd")[:, j], color=cols[j], lw=1.1, label=ARM_JOINTS[j])
        ax.set_title(f"joint velocities, key {name}")
        ax.set_ylabel("rad/s")
        ax.set_xlabel("time [s]")
    axs[1, 0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "teleop_axis_moves.png", dpi=110)
    plt.close(fig)

    keys = [k for k in plots if k.startswith("push")]
    fig, axs = plt.subplots(1, len(keys), figsize=(4 * len(keys), 3.4))
    for ax, k in zip(axs, keys):
        s = plots[k]
        t = s.arr("t")
        for j in range(5):
            ax.plot(t, s.arr("qd")[:, j], color=cols[j], lw=1.1, label=ARM_JOINTS[j])
        ax.set_title(k.replace("push ", "push: ")[:42], fontsize=9)
        ax.set_xlabel("time [s]")
        ax.set_ylabel("joint velocity [rad/s]")
    axs[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "teleop_limits.png", dpi=110)
    plt.close(fig)

    s = plots["fuzz"]
    t = s.arr("t")
    fig, axs = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
    for j in range(5):
        axs[0].plot(t, s.arr("q")[:, j], color=cols[j], lw=1.0, label=ARM_JOINTS[j])
        axs[1].plot(t, s.arr("qd")[:, j], color=cols[j], lw=0.8)
    axs[0].set_ylabel("joint [rad]")
    axs[1].set_ylabel("joint velocity [rad/s]")
    axs[1].set_xlabel("time [s]")
    axs[0].legend(frameon=False, fontsize=7, ncol=5)
    axs[0].set_title("120 s of random key mashing")
    fig.tight_layout()
    fig.savefig(out / "teleop_fuzz.png", dpi=110)
    plt.close(fig)

    t, q, truth = plots["real"]
    fig, axs = plt.subplots(2, 3, figsize=(12, 5.2), sharex=True)
    for i, ax in enumerate(axs.ravel()):
        ax.plot(t, np.degrees(truth[:, i]) if i < 5 else truth[:, i], color="#8c959f", lw=2.2, label="real arm (true)")
        ax.plot(t, np.degrees(q[:, i]) if i < 5 else q[:, i], color="#0969da", lw=1.1, label="simulation")
        ax.set_title((ARM_JOINTS + ["gripper (servo rad)"])[i])
        ax.set_ylabel("deg" if i < 5 else "rad")
    axs[0, 0].legend(frameon=False, fontsize=8)
    for ax in axs[1]:
        ax.set_xlabel("time [s]")
    fig.suptitle("Mirroring a (synthetic) real SO-101: quantised, noisy 100 Hz readings", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "teleop_real_arm.png", dpi=110)
    plt.close(fig)


def write_report():
    L = ["# Teleoperation evaluation", "", "Generated by `python scripts/eval_teleop.py` "
         f"(MuJoCo {mujoco.__version__}). The controller is driven with binary key states, exactly as by the keyboard UI, "
         "with full physics. The script exits non-zero if any check fails.", "",
         "| Check | Result | Measured | Criterion |", "|---|---|---|---|"]
    for name, ok, val, crit in RESULTS:
        L.append(f"| {name} | {'PASS' if ok else '**FAIL**'} | {val} | {crit} |")
    L += ["", "## Notes", ""] + [f"- {n}" for n in NOTES]
    L += ["", "## Plots", "", "![axis moves](images/teleop_axis_moves.png)", "", "![limits](images/teleop_limits.png)", "",
          "![fuzz](images/teleop_fuzz.png)", "", "![real arm](images/teleop_real_arm.png)", ""]
    (ROOT / "docs" / "teleop_eval.md").write_text("\n".join(L))


if __name__ == "__main__":
    sys.exit(main())
