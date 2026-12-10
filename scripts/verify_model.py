#!/usr/bin/env python3
"""Automated verification of the MuJoCo model (exit code 0 = every check passed).

Checks: compile + mass, kinematics against Robonine's drawing, stroke, self-collision, gravity hold,
smooth trajectory tracking of every joint, step responses, gripper rack coupling/symmetry/speed,
30 s random multi-joint motion, and pick-and-lift of three objects.

Writes docs/verification.md and docs/images/verify_*.png.
Usage: python scripts/verify_model.py [--no-plots]
"""
from __future__ import annotations

import argparse
import math
import sys
import time

import mujoco
import numpy as np

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run without installing the package
from so101_sim.utils import (reset_to_keyframe, ACTUATORS, ARM_JOINTS, PICK_XML, PINION_R, ROBOT_XML, ROOT, SCENE_XML,
                         gripper_opening, ik_site, min_jerk, qadr)

RESULTS: list[tuple[str, bool, str, str]] = []
NOTES: list[str] = []


def check(name, ok, value, criterion):
    RESULTS.append((name, bool(ok), value, criterion))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {value}   (criterion: {criterion})")


def lowpass(x, n):
    k = np.ones(n) / n
    return np.vstack([np.convolve(np.pad(c, (n // 2, n - 1 - n // 2), mode="edge"), k, mode="valid") for c in x.T]).T


def warnings_total(d):
    return int(sum(d.warning[i].number for i in range(len(d.warning))))


class Recorder:
    def __init__(self, m):
        self.m = m
        self.qa = qadr(m, ACTUATORS)
        self.va = np.array([m.jnt_dofadr[m.joint(n).id] for n in ACTUATORS])
        self.fl = m.jnt_qposadr[m.joint("left_finger").id]
        self.fr = m.jnt_qposadr[m.joint("right_finger").id]
        self.rows = []

    def log(self, d, ref):
        q = d.qpos[self.qa].copy()
        self.rows.append(dict(t=d.time, q=q, ref=np.array(ref, float), v=d.qvel[self.va].copy(),
                              fl=d.qpos[self.fl], fr=d.qpos[self.fr], open=gripper_opening(self.m, d),
                              ncon_self=self_contacts(self.m, d)))

    def arr(self, k):
        return np.array([r[k] for r in self.rows])


def self_contacts(m, d):
    n = 0
    for i in range(d.ncon):
        c = d.contact[i]
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        if b1 and b2 and m.body_rootid[b1] == m.body_rootid[b2] and c.dist < 0:
            n += 1
    return n


def run(m, d, ref_fn, T, rec=None):
    n = int(round(T / m.opt.timestep))
    for _ in range(n):
        ref = ref_fn(d.time)
        d.ctrl[:] = ref
        mujoco.mj_step(m, d)
        if rec is not None:
            rec.log(d, ref)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()
    imgdir = ROOT / "docs" / "images"
    imgdir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ 1. compile
    t0 = time.time()
    m = mujoco.MjModel.from_xml_path(str(ROBOT_XML))
    d = mujoco.MjData(m)
    check("model compiles", True, f"nq={m.nq} nv={m.nv} nu={m.nu} nbody={m.nbody} ngeom={m.ngeom} ({time.time()-t0:.2f}s)", "MjModel loads")
    moving = m.body_subtreemass[m.body("shoulder").id]
    grip = m.body_subtreemass[m.body("gripper").id]
    check("mass budget", 0.4 < moving < 0.8 and 0.12 < grip < 0.22,
          f"moving mass {moving*1e3:.0f} g, gripper assembly {grip*1e3:.0f} g", "0.4-0.8 kg moving, 120-220 g gripper")
    ok = all(m.body_mass[i] > 0 and np.all(m.body_inertia[i] > 0) for i in range(1, m.nbody) if m.body_jntnum[i] > 0
             and m.body(i).name != "gripper")
    check("positive mass/inertia on moving bodies", ok, "all > 0", "every jointed link has mass and inertia")

    # ------------------------------------------------------------------ 2. kinematics vs drawing
    reset_to_keyframe(m, d, "home")
    mujoco.mj_forward(m, d)
    pg = m.body("parallel_gripper").id
    Rpg, ppg = d.xmat[pg].reshape(3, 3), d.xpos[pg]
    j = m.joint("wrist_flex").id
    anchor, axis = d.xanchor[j], d.xaxis[j]
    approach = Rpg[:, 2]

    def dist_from_flex_axis(z_cad):
        p = ppg + Rpg @ np.array([0, 0, z_cad])
        return float(np.dot(p - anchor, approach))
    stock = dist_from_flex_axis(0.0786)
    custom = dist_from_flex_axis(m.site("gripperframe").pos[2] + 0.01355)
    check("mount: wrist-flex axis -> stock clamp tip", abs(stock * 1e3 - 192.0) < 1.5,
          f"{stock*1e3:.1f} mm", "192 mm +/- 1.5 (Robonine drawing 'SO-ARM101 with Parallel Gripper')")
    NOTES.append(f"With the custom fingers the fingertip is {custom*1e3:.1f} mm from the wrist-flex axis "
                 f"(custom fingers are {(custom-stock)*1e3:.1f} mm longer than the stock clamps).")
    check("wrist-roll axis = gripper approach axis", abs(abs(np.dot(d.xaxis[m.joint('wrist_roll').id], approach)) - 1) < 1e-6,
          "parallel", "horn bore coaxial with the drive-gear axis (CAD)")
    th_max = m.jnt_range[m.joint("gripper").id, 1]
    open_ = gripper_opening(m, d)
    reset_to_keyframe(m, d, "closed")
    mujoco.mj_forward(m, d)
    closed = gripper_opening(m, d)
    check("stroke (pad-to-pad)", abs(open_ - 2 * PINION_R * th_max) < 2e-4 and closed < 2e-4,
          f"open {open_*1e3:.2f} mm, closed {closed*1e3:.2f} mm, servo range {th_max:.4f} rad ({math.degrees(th_max):.0f} deg)",
          "open = 2 x 7.2 mm/rad x range, pads touch when closed")

    # ------------------------------------------------------------------ 3. static contacts
    ms = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    ds = mujoco.MjData(ms)
    bad = []
    for k in range(ms.nkey):
        mujoco.mj_resetDataKeyframe(ms, ds, k)
        mujoco.mj_forward(ms, ds)
        bad += [(ms.key(k).name, ms.geom(ds.contact[i].geom1).name, ms.geom(ds.contact[i].geom2).name)
                for i in range(ds.ncon) if ds.contact[i].dist < 0]
    check("no contacts in keyframes", not bad, f"{len(bad)} contacts in {ms.nkey} keyframes" + (f": {bad[:4]}" if bad else ""),
          "home/closed/ready are collision-free")

    # ------------------------------------------------------------------ 4. self-collision sampling
    rng = np.random.default_rng(0)
    qa = qadr(m, ACTUATORS)
    jr = m.jnt_range[[m.joint(n).id for n in ACTUATORS]]
    pairs = {}
    N = 3000
    for _ in range(N):
        q = rng.uniform(jr[:, 0], jr[:, 1])
        d.qpos[:] = 0
        d.qpos[qa] = q
        d.qpos[m.jnt_qposadr[m.joint("left_finger").id]] = d.qpos[m.jnt_qposadr[m.joint("right_finger").id]] = PINION_R * q[5]
        mujoco.mj_forward(m, d)
        seen = set()
        for i in range(d.ncon):
            c = d.contact[i]
            if c.dist < 0:
                seen.add(tuple(sorted((m.body(m.geom_bodyid[c.geom1]).name, m.body(m.geom_bodyid[c.geom2]).name))))
        for p in seen:
            pairs[p] = pairs.get(p, 0) + 1
    worst = max(pairs.values()) / N if pairs else 0
    txt = ", ".join(f"{a}/{b} {c/N*100:.0f}%" for (a, b), c in sorted(pairs.items(), key=lambda kv: -kv[1])[:6])
    check("no permanently overlapping collision geometry", worst < 0.5,
          f"{len(pairs)} body pairs ever touch in {N} random poses; most frequent: {txt or 'none'}",
          "no pair in contact in > 50 % of random poses")

    # ------------------------------------------------------------------ 5. gravity hold
    for key in ("home", "ready"):
        reset_to_keyframe(m, d, key)
        target = d.ctrl.copy()
        rec = Recorder(m)
        run(m, d, lambda t, c=target: c, 3.0, rec)
        q, v = rec.arr("q"), rec.arr("v")
        err = np.abs(q[-1] - target).max()
        vrms = np.sqrt((v[-500:] ** 2).mean())
        check(f"gravity hold '{key}'", err < 0.01 and vrms < 1e-3, f"steady error {err*1e3:.2f} mrad, |qvel| rms (last 1 s) {vrms:.1e} rad/s",
              "< 10 mrad, < 1e-3 rad/s")

    # ------------------------------------------------------------------ 6. smooth tracking per joint
    amp = {"shoulder_pan": 1.5, "shoulder_lift": 1.2, "elbow_flex": 1.2, "wrist_flex": 1.4, "wrist_roll": 2.5}
    track = {}
    for ji, jn in enumerate(ARM_JOINTS):
        reset_to_keyframe(m, d, "home")
        home = d.ctrl.copy()
        wp = [0.0, amp[jn], -amp[jn], 0.0]
        Tseg = 2.0

        def ref(t, wp=wp, ji=ji, home=home):
            r = home.copy()
            k = min(int(t // Tseg), len(wp) - 2)
            r[ji] = home[ji] + min_jerk(wp[k], wp[k + 1], Tseg, t - k * Tseg)
            return r
        rec = Recorder(m)
        w0 = warnings_total(d)
        run(m, d, ref, Tseg * 3 + 1.0, rec)
        q, r, v = rec.arr("q")[:, ji], rec.arr("ref")[:, ji], rec.arr("v")[:, ji]
        e = q - r
        hf = np.sqrt(((v - lowpass(v[:, None], 25)[:, 0]) ** 2).mean()) / np.abs(v).max()
        others = np.abs(rec.arr("q")[:, [i for i in range(5) if i != ji]] - home[[i for i in range(5) if i != ji]]).max()
        track[jn] = rec
        check(f"smooth tracking {jn} (+/-{amp[jn]} rad, 2 s segments)",
              np.abs(e).max() < 0.05 and abs(e[-1]) < 0.005 and hf < 0.01 and warnings_total(d) == w0,
              f"max err {np.abs(e).max()*1e3:.1f} mrad, final {abs(e[-1])*1e3:.2f} mrad, HF velocity ratio {hf*100:.2f} %, "
              f"other joints moved {others*1e3:.1f} mrad, self-contacts {rec.arr('ncon_self').max()}",
              "max < 50 mrad, final < 5 mrad, HF ratio < 1 %, no warnings")

    # gripper: full open -> close -> open, 3.5 s segments
    reset_to_keyframe(m, d, "home")
    home = d.ctrl.copy()
    # 5 s min-jerk stroke = 14 mm/s peak finger speed (Robonine spec); faster commands saturate the
    # 50 % torque limit exactly like the real servo does.
    Tg = 5.0
    wp = [th_max, 0.0, th_max]

    def gref(t):
        r = home.copy()
        k = min(int(t // Tg), 1)
        r[5] = min_jerk(wp[k], wp[k + 1], Tg, t - k * Tg)
        return r
    rec = Recorder(m)
    run(m, d, gref, 2 * Tg + 1.0, rec)
    track["gripper"] = rec
    q, r = rec.arr("q")[:, 5], rec.arr("ref")[:, 5]
    fl, fr = rec.arr("fl"), rec.arr("fr")
    coup = max(np.abs(fl - PINION_R * q).max(), np.abs(fr - PINION_R * q).max())
    sym = np.abs(fl - fr).max()
    v = rec.arr("v")[:, 5]
    hf = np.sqrt(((v - lowpass(v[:, None], 25)[:, 0]) ** 2).mean()) / np.abs(v).max()
    check("gripper open->close->open (5 s strokes, 14 mm/s peak)", np.abs(q - r).max() < 0.15 and abs(q[-1] - r[-1]) < 0.01 and hf < 0.01,
          f"max err {np.abs(q-r).max()*1e3:.0f} mrad, final {abs(q[-1]-r[-1])*1e3:.2f} mrad, HF ratio {hf*100:.2f} %",
          "max < 150 mrad, final < 10 mrad, HF < 1 %")
    check("rack & pinion coupling", coup < 2e-4 and sym < 1e-4,
          f"|finger - 7.2 mm/rad x servo| max {coup*1e6:.1f} um, left/right asymmetry max {sym*1e6:.1f} um",
          "< 0.2 mm coupling error, < 0.1 mm asymmetry")

    # ------------------------------------------------------------------ 7. step responses
    # reference: the unmodified official SO-101 MJCF under the identical test
    spec = mujoco.MjSpec.from_file(str(ROOT / "cad" / "so101_arm" / "mjcf_reference" / "so101_new_calib.xml"))
    spec.meshdir = ""
    for mesh in spec.meshes:      # arm meshes are shared with our model; the two jaw meshes live with the reference
        f = ROOT / "mujoco" / "assets" / "so101" / mesh.file
        mesh.file = str(f if f.exists() else ROOT / "cad" / "so101_arm" / "mjcf_reference" / "assets" / mesh.file)
    mo = spec.compile()
    mo.opt.integrator = m.opt.integrator
    ref_over = {}
    for ji, jn in enumerate(ARM_JOINTS):
        do = mujoco.MjData(mo)
        do.ctrl[:] = 0
        do.ctrl[ji] = 0.3
        qs = []
        for _ in range(750):
            mujoco.mj_step(mo, do)
            qs.append(do.qpos[ji])
        ref_over[jn] = max(0.0, (max(qs) - 0.3) / 0.3 * 100)
    steps = {}
    for ji, jn in enumerate(ACTUATORS):
        reset_to_keyframe(m, d, "home")
        tgt = d.ctrl.copy()
        step = -th_max if jn == "gripper" else 0.3
        tgt[ji] += step
        rec = Recorder(m)
        run(m, d, lambda t, c=tgt: c, 4.0 if jn == "gripper" else 1.5, rec)
        q, t, vv = rec.arr("q")[:, ji], rec.arr("t"), rec.arr("v")[:, ji]
        q0 = q[0] - (q[1] - q[0])
        prog = (q - q0) / step
        over = max(0.0, prog.max() - 1) * 100
        outside = np.where(np.abs(q - tgt[ji]) > 0.01)[0]
        ts = t[outside[-1]] if len(outside) else 0.0
        steps[jn] = rec
        sustained = np.sqrt((vv[-250:] ** 2).mean())
        if jn == "gripper":
            i10, i90 = np.argmax(prog > 0.1), np.argmax(prog > 0.9)
            speed = 0.8 * th_max * PINION_R / (t[i90] - t[i10])
            NOTES.append(f"Gripper full close from fully open: {ts:.2f} s to within 10 mrad; mean finger speed 10-90 % "
                         f"{speed*1e3:.1f} mm/s per finger (Robonine spec: 14 mm/s).")
        if jn == "gripper":
            check(f"step response {jn} (full close)", ts < 3.5 and sustained < 1e-3 and over < 2,
                  f"overshoot {over:.1f} %, settling (10 mrad) {ts:.3f} s, residual |qvel| {sustained:.1e}",
                  "settles < 3.5 s, overshoot < 2 %, no sustained oscillation")
        else:
            check(f"step response {jn} ({step:+.2f} rad)", ts < 1.0 and sustained < 1e-3 and over < ref_over[jn] + 10,
                  f"overshoot {over:.1f} % (official SO-101 model: {ref_over[jn]:.1f} %), settling (10 mrad) {ts:.3f} s, "
                  f"residual |qvel| {sustained:.1e}",
                  "settles < 1 s, no sustained oscillation, overshoot within 10 points of the official model")

    # ------------------------------------------------------------------ 8. random multi-joint motion
    reset_to_keyframe(m, d, "home")
    rng = np.random.default_rng(1)
    lo, hi = jr[:, 0] * 0.8, jr[:, 1] * 0.8
    lo[5], hi[5] = 0, th_max
    wps = [d.ctrl.copy()] + [rng.uniform(lo, hi) for _ in range(20)]
    Tw = 1.5

    def rref(t):
        k = min(int(t // Tw), len(wps) - 2)
        return min_jerk(wps[k], wps[k + 1], Tw, t - k * Tw)
    rec = Recorder(m)
    w0 = warnings_total(d)
    run(m, d, rref, Tw * 20, rec)
    q = rec.arr("q")
    coup = max(np.abs(rec.arr("fl") - PINION_R * q[:, 5]).max(), np.abs(rec.arr("fr") - PINION_R * q[:, 5]).max())
    vmax = np.abs(rec.arr("v")).max()
    check("30 s random multi-joint motion", np.isfinite(q).all() and warnings_total(d) == w0 and vmax < 10 and coup < 5e-4,
          f"finite, warnings {warnings_total(d)-w0}, max |qvel| {vmax:.2f} rad/s, max coupling error {coup*1e6:.0f} um, "
          f"steps with self-contact {np.mean(rec.arr('ncon_self') > 0)*100:.0f} %",
          "no NaN / warnings, |qvel| < 10 rad/s, coupling < 0.5 mm")

    # ------------------------------------------------------------------ 9. pick and lift
    mp_ = mujoco.MjModel.from_xml_path(str(PICK_XML))
    pick_logs = {}
    for obj, grasp_z in (("cube", 0.02), ("cylinder", 0.035), ("ball", 0.03)):
        dp = mujoco.MjData(mp_)
        reset_to_keyframe(mp_, dp, "home")
        mujoco.mj_forward(mp_, dp)
        bid = mp_.body(obj).id
        p_obj = dp.xpos[bid].copy()
        down, fwd = np.array([0, 0, -1.0]), np.array([1.0, 0, 0])
        # top-down grasp (fingers close along world y), pre-grasp 25 mm above; the lift is position-only
        # because a vertical gripper cannot reach high above the table (wrist-flex limit + 180 mm hand).
        above = p_obj * [1, 1, 0] + [0, 0, grasp_z]
        q_grasp, e2 = ik_site(mp_, dp, "gripperframe", above, down, fwd, restarts=60)
        dq = dp.qpos.copy()
        dq[qadr(mp_, ARM_JOINTS)] = q_grasp
        q_pre, e1 = ik_site(mp_, dp, "gripperframe", above + [0, 0, 0.025], down, fwd, q_init=dq, restarts=60)
        q_lift, e3 = ik_site(mp_, dp, "gripperframe", above + [0, 0, 0.12], q_init=dq, restarts=20)
        home = dp.ctrl.copy()
        seq = [(np.r_[q_pre, th_max], 2.5), (np.r_[q_grasp, th_max], 1.5), (np.r_[q_grasp, 0.0], 2.0),
               (np.r_[q_grasp, 0.0], 0.5), (np.r_[q_lift, 0.0], 2.0), (np.r_[q_lift, 0.0], 2.0)]
        t_marks, prev, tt = [], home, 0.0
        for tgt, T in seq:
            t_marks.append((tt, prev, tgt, T))
            prev, tt = tgt, tt + T

        def pref(t):
            for t0_, a, b, T in t_marks[::-1]:
                if t >= t0_:
                    return min_jerk(a, b, T, t - t0_)
        sid = mp_.site("gripperframe").id
        rel, hz, opn = [], [], []
        n = int(round(tt / mp_.opt.timestep))
        hold_start = sum(T for _, T in seq[:-1])
        for _ in range(n):
            dp.ctrl[:] = pref(dp.time)
            mujoco.mj_step(mp_, dp)
            hz.append(dp.xpos[bid][2])
            opn.append(gripper_opening(mp_, dp))
            if dp.time >= hold_start:
                rel.append(dp.site_xmat[sid].reshape(3, 3).T @ (dp.xpos[bid] - dp.site_xpos[sid]))
        rel = np.array(rel)
        slip = np.linalg.norm(rel - rel[0], axis=1).max()
        lift = hz[-1] - p_obj[2]
        # squeeze force: normal force of pad contacts on the object
        f6 = np.zeros(6)
        fn = {"left_finger": 0.0, "right_finger": 0.0}
        for i in range(dp.ncon):
            c = dp.contact[i]
            b = {mp_.geom_bodyid[c.geom1], mp_.geom_bodyid[c.geom2]}
            if bid in b:
                other = mp_.body((b - {bid}).pop()).name
                if other in fn:
                    mujoco.mj_contactForce(mp_, dp, i, f6)
                    fn[other] += f6[0]
        pick_logs[obj] = (np.arange(n) * mp_.opt.timestep, np.array(hz), np.array(opn))
        touch = {k: float(dp.sensor(f"{k.split('_')[0]}_pad_force").data[0]) for k in fn}
        tol_ok = all(abs(touch[k] - fn[k]) < 0.05 * fn[k] + 1.0 for k in fn)
        check(f"fingertip touch sensors ({obj})", tol_ok,
              f"sensor L/R {touch['left_finger']:.1f}/{touch['right_finger']:.1f} N vs pad contact normal force "
              f"{fn['left_finger']:.1f}/{fn['right_finger']:.1f} N", "within 5 % + 1 N")
        check(f"pick & lift {obj}", lift > 0.10 and slip < 0.003 and min(fn.values()) > 5 and max(e1, e2, e3) < 0.002,
              f"lifted {lift*1e3:.0f} mm, slip during 2 s hold {slip*1e3:.2f} mm, squeeze L/R {fn['left_finger']:.0f}/{fn['right_finger']:.0f} N, "
              f"IK residual {max(e1, e2, e3)*1e3:.2f} mm",
              "IK residual < 2 mm, lift > 100 mm, slip < 3 mm, both pads loaded")

    # ------------------------------------------------------------------ 10. speed
    mujoco.mj_resetDataKeyframe(m, d, 0)
    t0 = time.time()
    for _ in range(5000):
        mujoco.mj_step(m, d)
    NOTES.append(f"Simulation speed (robot only, 2 ms step, implicitfast): {5000*m.opt.timestep/(time.time()-t0):.0f}x real time.")

    if not args.no_plots:
        make_plots(track, steps, pick_logs, th_max, imgdir)
    write_report()
    n_fail = sum(not r[1] for r in RESULTS)
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} checks passed")
    return 1 if n_fail else 0


def make_plots(track, steps, pick_logs, th_max, imgdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, sub, grid = "#1f2328", "#59636e", "#d0d7de"
    plt.rcParams.update({"axes.edgecolor": grid, "axes.labelcolor": sub, "xtick.color": sub, "ytick.color": sub,
                         "axes.titlecolor": ink, "axes.titlesize": 10, "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": "#eaeef2", "grid.linewidth": 0.8})
    c_ref, c_meas, c_err = "#8c959f", "#0969da", "#cf222e"

    fig, axs = plt.subplots(6, 2, figsize=(11, 13), gridspec_kw={"width_ratios": [2.2, 1]})
    for i, jn in enumerate(ACTUATORS):
        rec = track[jn]
        t, q, r = rec.arr("t"), rec.arr("q")[:, i], rec.arr("ref")[:, i]
        axs[i, 0].plot(t, r, color=c_ref, lw=2.2, label="command (min-jerk)")
        axs[i, 0].plot(t, q, color=c_meas, lw=1.2, label="simulated joint")
        axs[i, 0].set_ylabel(f"{jn}\n[rad]")
        axs[i, 1].plot(t, (q - r) * 1e3, color=c_err, lw=1.0)
        axs[i, 1].set_ylabel("error [mrad]")
    axs[0, 0].legend(frameon=False, loc="upper right")
    axs[0, 0].set_title("Trajectory tracking, one joint at a time (others hold home)")
    axs[0, 1].set_title("Tracking error")
    axs[-1, 0].set_xlabel("time [s]")
    axs[-1, 1].set_xlabel("time [s]")
    fig.tight_layout()
    fig.savefig(imgdir / "verify_tracking.png", dpi=110)
    plt.close(fig)

    fig, axs = plt.subplots(2, 3, figsize=(11, 5.5))
    for ax, jn in zip(axs.ravel(), ACTUATORS):
        rec = steps[jn]
        i = ACTUATORS.index(jn)
        t, q, r = rec.arr("t"), rec.arr("q")[:, i], rec.arr("ref")[:, i]
        ax.plot(t, r, color=c_ref, lw=2.2)
        ax.plot(t, q, color=c_meas, lw=1.3)
        ax.set_title(f"step: {jn}")
        ax.set_xlabel("time [s]")
        ax.set_ylabel("[rad]")
    fig.tight_layout()
    fig.savefig(imgdir / "verify_steps.png", dpi=110)
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    rec = track["gripper"]
    t = rec.arr("t")
    axs[0].plot(t, rec.arr("ref")[:, 5] * PINION_R * 2e3, color=c_ref, lw=2.2, label="commanded opening")
    axs[0].plot(t, rec.arr("open") * 1e3, color=c_meas, lw=1.3, label="pad-to-pad distance")
    axs[0].set_ylabel("opening [mm]")
    axs[0].set_xlabel("time [s]")
    axs[0].legend(frameon=False)
    axs[0].set_title("Gripper open -> close -> open")
    axs[1].plot(t, (rec.arr("fl") - rec.arr("fr")) * 1e6, color=c_err, lw=1.0, label="left - right finger")
    axs[1].plot(t, (rec.arr("fl") - PINION_R * rec.arr("q")[:, 5]) * 1e6, color="#8250df", lw=1.0, label="left finger - 7.2 mm/rad x servo")
    axs[1].set_ylabel("[um]")
    axs[1].set_xlabel("time [s]")
    axs[1].legend(frameon=False)
    axs[1].set_title("Rack & pinion coupling error")
    fig.tight_layout()
    fig.savefig(imgdir / "verify_gripper.png", dpi=110)
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    cols = {"cube": "#cf222e", "cylinder": "#0969da", "ball": "#1a7f37"}
    for obj, (t, hz, opn) in pick_logs.items():
        axs[0].plot(t, hz * 1e3, color=cols[obj], lw=1.4, label=obj)
        axs[1].plot(t, opn * 1e3, color=cols[obj], lw=1.4, label=obj)
    axs[0].set_title("Object height during pick & lift")
    axs[0].set_ylabel("height [mm]")
    axs[1].set_title("Pad-to-pad distance")
    axs[1].set_ylabel("[mm]")
    for a in axs:
        a.set_xlabel("time [s]")
        a.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(imgdir / "verify_pick.png", dpi=110)
    plt.close(fig)


def write_report():
    L = ["# Verification report", "", "Generated by `python scripts/verify_model.py` "
         f"(MuJoCo {mujoco.__version__}). Every row is an automated check; the script exits non-zero if any fails.", "",
         "| Check | Result | Measured | Criterion |", "|---|---|---|---|"]
    for name, ok, val, crit in RESULTS:
        L.append(f"| {name} | {'PASS' if ok else '**FAIL**'} | {val} | {crit} |")
    L += ["", "## Notes", ""] + [f"- {n}" for n in NOTES]
    L += ["", "## Plots", "", "![tracking](images/verify_tracking.png)", "", "![steps](images/verify_steps.png)", "",
          "![gripper](images/verify_gripper.png)", "", "![pick](images/verify_pick.png)", ""]
    (ROOT / "docs" / "verification.md").write_text("\n".join(L))


if __name__ == "__main__":
    sys.exit(main())
