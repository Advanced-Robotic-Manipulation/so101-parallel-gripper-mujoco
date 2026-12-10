"""Mirror a real LeRobot SO-101 (leader arm, or a follower moved by hand) in the simulation.

Pipeline:  Feetech bus (LeRobot, background thread, ~100 Hz)  ->  real2sim mapping (sign / offset per joint,
gripper closed/open)  ->  smooth follower (critically damped, speed limited)  ->  sim joint targets (ctrl).

Real-arm calibration is LeRobot's own (``lerobot-calibrate`` or automatically on first connect); joints are read
with ``use_degrees=True`` so that 0 deg is the middle of the calibrated range - the same zero as the simulation
(``so101_new_calib``). The small real->sim mapping file (sign, offset, gripper range) is created by the
``--calibrate-sim`` step of scripts/teleop.py.
"""
from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .utils import ARM_JOINTS

DEFAULT_MAP_DIR = Path.home() / ".config" / "so101_sim"


def _import_lerobot():
    """SO-101 classes across LeRobot 0.4.x layouts (upstream: so_leader/so_follower, Crab fork: so101_*)."""
    try:
        import lerobot.processor  # noqa: F401  (import order avoids a circular import in some 0.4.x builds)
    except Exception:
        pass
    try:
        from lerobot.teleoperators.so101_leader import SO101Leader, SO101LeaderConfig
    except ImportError:
        from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig
    try:
        from lerobot.robots.so101_follower import SO101Follower, SO101FollowerConfig
    except ImportError:
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    return SO101Leader, SO101LeaderConfig, SO101Follower, SO101FollowerConfig


# ------------------------------------------------------------------------------------------ mapping
@dataclass
class Real2SimMap:
    sign: list[float] = field(default_factory=lambda: [1.0] * 5)
    offset_deg: list[float] = field(default_factory=lambda: [0.0] * 5)   # real reading at the sim zero pose
    grip_closed: float = 0.0                                             # real gripper reading (0..100) when closed
    grip_open: float = 100.0                                             # ... when fully open
    calibrated: bool = False

    def to_sim(self, reading: dict[str, float], g_max: float) -> np.ndarray:
        """LeRobot reading (deg for arm joints, 0..100 for the gripper) -> sim [5 arm rad, gripper servo rad]."""
        arm = [self.sign[i] * math.radians(reading[f"{j}.pos"] - self.offset_deg[i]) for i, j in enumerate(ARM_JOINTS)]
        span = self.grip_open - self.grip_closed
        frac = (reading["gripper.pos"] - self.grip_closed) / span if abs(span) > 1e-6 else 0.0
        return np.r_[arm, np.clip(frac, 0.0, 1.0) * g_max]

    def save(self, path: Path, meta: dict | None = None):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({**self.__dict__, **(meta or {})}, indent=2))

    @classmethod
    def load(cls, path: Path) -> "Real2SimMap":
        d = json.loads(Path(path).read_text())
        return cls(**{k: d[k] for k in ("sign", "offset_deg", "grip_closed", "grip_open", "calibrated") if k in d})


def default_map_path(device: str, arm_id: str) -> Path:
    return DEFAULT_MAP_DIR / f"real2sim_{device}_{arm_id}.json"


# ------------------------------------------------------------------------------------------ devices
class _LeRobotDevice:
    def __init__(self, device: str, port: str, arm_id: str, calibrate: bool = True):
        Leader, LeaderCfg, Follower, FollowerCfg = _import_lerobot()
        if device == "leader":
            self.dev = Leader(LeaderCfg(port=port, id=arm_id, use_degrees=True))
            self.dev.connect(calibrate=calibrate)
            self.read = self.dev.get_action
        else:
            self.dev = Follower(FollowerCfg(port=port, id=arm_id, use_degrees=True, cameras={}))
            self.dev.connect(calibrate=calibrate)
            self.dev.bus.disable_torque()               # move the follower by hand
            self.read = lambda: {k: v for k, v in self.dev.get_observation().items() if k.endswith(".pos")}

    def close(self):
        try:
            self.dev.disconnect()
        except Exception:
            pass


class FakeArm:
    """Stand-in for a real arm (no hardware): smooth synthetic motion, 12-bit quantisation, read jitter."""

    def __init__(self, seed: int = 0, rate_hz: float = 60.0, clock=None):
        self.rng = np.random.default_rng(seed)
        self.clock = clock or time.perf_counter                # inject the sim clock for deterministic tests
        self.t0 = self.clock()
        self.rate = rate_hz
        self.amp = np.array([45, 20, 20, 30, 70.0])            # collision-free in scene.xml (checked)
        self.freq = np.array([0.11, 0.17, 0.13, 0.19, 0.23])
        self.base = np.array([0, -20, -20, 20, 0.0])

    def read(self, t: float | None = None) -> dict[str, float]:
        t = self.clock() - self.t0 if t is None else t
        deg = self.true_deg(t)
        q = 360.0 / 4096
        deg = np.round(deg / q) * q + self.rng.normal(0, 0.03, 5)          # encoder steps + noise
        g = self.true_grip(t)
        out = {f"{j}.pos": float(v) for j, v in zip(ARM_JOINTS, deg)}
        out["gripper.pos"] = float(np.clip(round(g * 4.096) / 4.096, 0, 100))
        return out

    def true_deg(self, t):
        return self.base + self.amp * np.sin(2 * np.pi * self.freq * t)

    def true_grip(self, t):
        return 50 + 50 * math.sin(2 * math.pi * 0.08 * t)

    def close(self):
        pass


class SyncReader:
    """Deterministic reader for tests: samples a device every ``period`` seconds of the given clock."""

    def __init__(self, dev, clock, period=0.01):
        self.dev, self.clock, self.period = dev, clock, period
        self._val, self._t, self.reads, self.errors, self.last_error = None, -1e9, 0, 0, ""

    def latest(self):
        now = self.clock()
        if now - self._t >= self.period - 1e-12:
            self._val, self._t = self.dev.read(), now
            self.reads += 1
        return dict(self._val), now - self._t

    def close(self):
        pass


class RealArmReader:
    """Reads the device on a background thread; ``latest()`` returns the newest reading (dict) and its age."""

    def __init__(self, device: str, port: str | None = None, arm_id: str = "so101", calibrate: bool = True,
                 rate_hz: float = 100.0):
        self.dev = FakeArm() if device == "fake" else _LeRobotDevice(device, port, arm_id, calibrate)
        self.period = 1.0 / rate_hz
        self._lock = threading.Lock()
        self._val, self._t, self.reads, self.errors = None, 0.0, 0, 0
        self.last_error = ""
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while not self._stop.is_set():
            t0 = time.perf_counter()
            try:
                v = self.dev.read()
                with self._lock:
                    self._val, self._t = v, time.perf_counter()
                    self.reads += 1
            except Exception as e:  # pragma: no cover - hardware errors
                self.errors += 1
                self.last_error = repr(e)
            time.sleep(max(0.0, self.period - (time.perf_counter() - t0)))

    def latest(self):
        with self._lock:
            return (None, math.inf) if self._val is None else (dict(self._val), time.perf_counter() - self._t)

    def close(self):
        self._stop.set()
        self.thread.join(timeout=1.0)
        self.dev.close()


# ------------------------------------------------------------------------------------------ smoothing
class SmoothFollower:
    """Critically damped 2nd-order tracking of the (noisy, quantised, ~100 Hz) real-arm targets with a speed limit.
    Produces C1-continuous joint targets for the simulated servos (no steps, no quantisation chatter)."""

    def __init__(self, x0: np.ndarray, omega: float = 40.0, vmax: np.ndarray | float = 4.0):
        self.x = np.asarray(x0, float).copy()
        self.v = np.zeros_like(self.x)
        self.omega = omega
        self.vmax = np.broadcast_to(np.asarray(vmax, float), self.x.shape).copy()

    def step(self, target: np.ndarray, dt: float) -> np.ndarray:
        w = self.omega
        a = w * w * (np.asarray(target) - self.x) - 2 * w * self.v
        self.v = np.clip(self.v + a * dt, -self.vmax, self.vmax)
        self.x = self.x + self.v * dt
        return self.x.copy()


class RealArmMirror:
    """reader + mapping + smoothing -> 6-vector ctrl for the simulation, clipped to the sim joint ranges."""

    def __init__(self, model, reader: RealArmReader, mapping: Real2SimMap, x0: np.ndarray):
        jid = [model.joint(n).id for n in ARM_JOINTS + ["gripper"]]
        self.lo, self.hi = model.jnt_range[jid, 0], model.jnt_range[jid, 1]
        self.g_max = float(self.hi[-1])
        self.reader, self.map = reader, mapping
        vmax = np.r_[[4.0] * 5, 2.5]                    # rad/s; gripper ~ servo no-load speed at the torque limit
        self.f = SmoothFollower(x0, vmax=vmax)
        self.target = np.asarray(x0, float).copy()
        self.status = "waiting for the real arm"

    def step(self, dt: float) -> np.ndarray:
        reading, age = self.reader.latest()
        if reading is not None:
            self.target = np.clip(self.map.to_sim(reading, self.g_max), self.lo, self.hi)
            lag = np.abs(self.target - self.f.x).max()
            self.status = ("stale data" if age > 0.25 else "syncing to the real arm" if lag > 0.3 else "mirroring")
        return self.f.step(self.target, dt)
