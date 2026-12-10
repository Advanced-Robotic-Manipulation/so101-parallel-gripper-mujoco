"""Keyboard TCP controller and real-arm mirroring (short versions of scripts/eval_teleop.py)."""
import math

import mujoco
import numpy as np

from so101_sim.real_arm import FakeArm, Real2SimMap, RealArmMirror, SyncReader
from so101_sim.teleop import TcpTeleopController, TeleopCommand
from so101_sim.utils import ARM_JOINTS, SCENE_XML, reset_to_keyframe


def _session(key="teleop"):
    m = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    d = mujoco.MjData(m)
    reset_to_keyframe(m, d, key)
    c = TcpTeleopController(m)
    c.reset_from_qpos(d.qpos)
    return m, d, c


def _run(m, d, c, cmd, T, log):
    for _ in range(int(T / m.opt.timestep)):
        ctrl = c.step(cmd, m.opt.timestep, q_meas=d.qpos)
        d.ctrl[:] = ctrl
        mujoco.mj_step(m, d)
        log.append((c.p.copy(), c.pitch, ctrl.copy()))


def test_straight_line_and_orientation_hold():
    m, d, c = _session()
    log = []
    _run(m, d, c, TeleopCommand(lin=np.array([0, 1.0, 0])), 1.0, log)
    p = np.array([x[0] for x in log])
    u = (p[-1] - p[0]) / np.linalg.norm(p[-1] - p[0])
    dev = np.linalg.norm((p - p[0]) - np.outer((p - p[0]) @ u, u), axis=1).max()
    assert dev < 1e-3 and abs(u[1]) > 0.999
    assert abs(log[-1][1] - log[0][1]) < math.radians(0.5)


def test_no_jumps_under_random_keys():
    m, d, c = _session()
    rng = np.random.default_rng(3)
    log = []
    for _ in range(40):
        k = rng.integers(-1, 2, size=6)
        _run(m, d, c, TeleopCommand(lin=k[:3].astype(float), pitch=k[3], roll=k[4], grip=k[5]), rng.uniform(0.05, 0.5), log)
    ctrl = np.array([x[2] for x in log])
    v = np.abs(np.diff(ctrl[:, :5], axis=0)).max() / m.opt.timestep
    assert np.isfinite(ctrl).all() and v <= c.cfg.joint_speed + 1e-6
    assert np.all(ctrl[:, :5] >= c.lo - 1e-9) and np.all(ctrl[:, :5] <= c.hi + 1e-9)


def test_floor_is_never_hit():
    m, d, c = _session()
    log = []
    _run(m, d, c, TeleopCommand(lin=np.array([0, 0, -1.0])), 4.0, log)
    floor = m.geom("floor").id
    assert not any(floor in (d.contact[i].geom1, d.contact[i].geom2) for i in range(d.ncon))
    assert c.status == "floor"


def test_real_to_sim_mapping():
    mp = Real2SimMap(sign=[1, -1, 1, 1, 1], offset_deg=[10, 0, 0, 0, 0], grip_closed=90, grip_open=10)
    r = {f"{j}.pos": 0.0 for j in ARM_JOINTS}
    r.update({"shoulder_pan.pos": 40.0, "shoulder_lift.pos": 30.0, "gripper.pos": 90.0})
    q = mp.to_sim(r, 5.0)
    assert np.allclose(q, [math.radians(30), -math.radians(30), 0, 0, 0, 0.0])


def test_real_arm_mirroring_is_smooth_and_accurate():
    m = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    d = mujoco.MjData(m)
    reset_to_keyframe(m, d, "teleop")
    fake = FakeArm(clock=lambda: d.time)
    mirror = RealArmMirror(m, SyncReader(fake, clock=lambda: d.time), Real2SimMap(), d.ctrl.copy())
    adr = [m.jnt_qposadr[m.joint(n).id] for n in ARM_JOINTS]
    errs = []
    for _ in range(int(8.0 / m.opt.timestep)):
        d.ctrl[:] = mirror.step(m.opt.timestep)
        mujoco.mj_step(m, d)
        if d.time > 3.0:
            truth = np.radians(fake.true_deg(d.time - fake.t0 - 0.056))      # ~56 ms latency
            errs.append(np.abs(d.qpos[adr] - truth).max())
    assert max(errs) < math.radians(1.5)
    assert mirror.status == "mirroring"
