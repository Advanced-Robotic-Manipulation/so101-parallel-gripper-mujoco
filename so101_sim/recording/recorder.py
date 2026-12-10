"""Episode recorder: samples joint states, joint actions, TCP pose, pad forces and RGB frames, and writes them as a
LeRobot dataset or as ROS 2 bags.

Timing: ``prepare_timestep`` shortens the physics step slightly (never lengthens it) so that one frame period is an
integer number of steps; frames are therefore taken at exactly k / fps seconds of simulation time.

Semantics (LeRobot convention): a frame holds the observation at time t and the action that is applied from t on.
Call :meth:`Recorder.step` *before* ``mj_step`` with the ``ctrl`` you are about to apply.
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from ..utils import ACTUATORS, ARM_JOINTS
from .cameras import CameraRig, CameraSpec, parse_cameras

UNITS = ("rad", "deg", "lerobot")


def prepare_timestep(model: mujoco.MjModel, fps: int, base_dt: float = 0.002) -> int:
    """Set model.opt.timestep so that 1/fps is an integer number of steps (the step only ever gets shorter
    than base_dt, never longer); return steps per frame."""
    n = max(1, math.ceil((1.0 / fps) / base_dt - 1e-9))
    model.opt.timestep = (1.0 / fps) / n
    return n


@dataclass
class RecordingConfig:
    fmt: str                                   # "lerobot" | "ros2"
    out: Path                                  # dataset directory (user-defined)
    fps: int = 30
    cameras: list[CameraSpec] = field(default_factory=list)
    task: str = "pick up the red cube and place it on the yellow pad"
    units: str = "rad"                         # rad | deg (LeRobot use_degrees=True) | lerobot (-100..100, Crab)
    name_prefix: str = ""                      # e.g. "right_" for Crab-style names
    pad_force: bool = True
    ee_pose: bool = True
    video: bool = True                         # LeRobot: mp4 videos (True) or PNG images (False)
    repo_id: str = "local/so101_sim"
    robot_type: str = "so101_parallel_gripper"
    ros_backend: str = "auto"                  # auto | native | rosbags
    ros_storage: str = "sqlite3"               # sqlite3 | mcap
    ros_namespace: str = "/so101"
    ros_images: str = "raw"                    # raw (sensor_msgs/Image) | jpeg | png (sensor_msgs/CompressedImage)
    state_hz: float = 100.0                    # ROS 2: rate of the joint/TCP topics
    resume: bool = False


class Recorder:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, cfg: RecordingConfig,
                 context: mujoco.MjrContext | None = None, teleop: bool = False):
        if cfg.units not in UNITS:
            raise ValueError(f"units must be one of {UNITS}")
        self.m, self.d, self.cfg, self.teleop = model, data, cfg, teleop
        self.steps_per_frame = round((1.0 / cfg.fps) / model.opt.timestep)
        if abs(self.steps_per_frame * model.opt.timestep - 1.0 / cfg.fps) > 1e-9:
            raise ValueError("call prepare_timestep(model, fps) before creating the Recorder")
        self.steps_per_state = max(1, round((1.0 / cfg.state_hz) / model.opt.timestep))
        self.rig = CameraRig(model, cfg.cameras, context=context) if cfg.cameras else None
        jid = [model.joint(n).id for n in ACTUATORS]
        self.qadr = np.array([model.jnt_qposadr[j] for j in jid])
        self.dadr = np.array([model.jnt_dofadr[j] for j in jid])
        self.lo, self.hi = model.jnt_range[jid, 0], model.jnt_range[jid, 1]
        self.g_max = float(self.hi[-1])
        self.names = [f"{cfg.name_prefix}{n}.pos" for n in ACTUATORS]
        self.sid = model.site("gripperframe").id
        self.pad_sensors = [model.sensor(f"{s}_pad_force").id for s in ("left", "right")]
        self.recording = False
        self.frames = 0
        self._step = 0
        self.t0 = 0.0
        if cfg.fmt == "lerobot":
            from .lerobot_writer import LeRobotWriter
            self.writer = LeRobotWriter(cfg.out, cfg.repo_id, cfg.fps, self.lerobot_features(), cfg.robot_type,
                                        cfg.video, resume=cfg.resume)
        elif cfg.fmt == "ros2":
            from .rosbag_writer import RosbagWriter
            self.writer = RosbagWriter(cfg.out, self.dataset_info(), backend=cfg.ros_backend, storage=cfg.ros_storage,
                                       resume=cfg.resume)
        else:
            raise ValueError("fmt must be 'lerobot' or 'ros2'")

    # ------------------------------------------------------------------ description
    def unit_note(self):
        return {"rad": "arm joints [rad], gripper = servo angle [rad] (0 closed, %.4f open)" % self.g_max,
                "deg": "arm joints [deg], gripper [0..100] (0 closed, 100 open) - LeRobot use_degrees=True",
                "lerobot": "arm joints [-100..100] over the joint range, gripper [0..100] - LeRobot default / Crab"}[self.cfg.units]

    def lerobot_features(self) -> dict:
        f = {"observation.state": {"dtype": "float32", "shape": (6,), "names": self.names},
             "action": {"dtype": "float32", "shape": (6,), "names": self.names}}
        if self.cfg.pad_force:
            f["observation.pad_force"] = {"dtype": "float32", "shape": (2,), "names": ["left_pad_N", "right_pad_N"]}
        if self.cfg.ee_pose:
            f["observation.ee_pose"] = {"dtype": "float32", "shape": (7,),
                                        "names": ["x", "y", "z", "qw", "qx", "qy", "qz"]}
        for s in self.cfg.cameras:
            f[f"observation.images.{s.key}"] = {"dtype": "video" if self.cfg.video else "image",
                                                "shape": (s.height, s.width, 3), "names": ["height", "width", "channels"]}
        return f

    def dataset_info(self) -> dict:
        ns = self.cfg.ros_namespace.rstrip("/")
        return {"fps": self.cfg.fps, "state_hz": float(1.0 / (self.steps_per_state * self.m.opt.timestep)),
                "physics_timestep": float(self.m.opt.timestep), "joint_names": self.names, "units": self.cfg.units,
                "unit_note": self.unit_note(), "robot_type": self.cfg.robot_type,
                "cameras": [{**asdict(s), "intrinsics_fx_fy_cx_cy": list(self.rig.intrinsics(s.key))} for s in self.cfg.cameras],
                "topics": self.ros_topics(), "frame_id": "base", "namespace": ns, "image_encoding": self.cfg.ros_images}

    def ros_topics(self) -> dict[str, str]:
        ns = self.cfg.ros_namespace.rstrip("/")
        t = {f"{ns}/joint_states": "joint_state", f"{ns}/joint_commands": "joint_state", "/clock": "clock"}
        if self.teleop:
            t[f"{ns}/teleop_cmd"] = "twist"
        if self.cfg.ee_pose:
            t[f"{ns}/tcp_pose"] = "pose"
        if self.cfg.pad_force:
            t[f"{ns}/pad_force"] = "array"
        for s in self.cfg.cameras:
            if self.cfg.ros_images == "raw":
                t[f"{ns}/{s.key}/image_raw"] = "image"
            else:
                t[f"{ns}/{s.key}/image_raw/compressed"] = "compressed"
            t[f"{ns}/{s.key}/camera_info"] = "camera_info"
        return t

    # ------------------------------------------------------------------ conversions
    def convert(self, v6: np.ndarray) -> np.ndarray:
        v = np.asarray(v6, dtype=np.float64).copy()
        if self.cfg.units == "rad":
            return v.astype(np.float32)
        g = v[5] / self.g_max * 100.0
        if self.cfg.units == "deg":
            v[:5] = np.degrees(v[:5])
        else:
            v[:5] = (v[:5] - self.lo[:5]) / (self.hi[:5] - self.lo[:5]) * 200.0 - 100.0
        v[5] = g
        return v.astype(np.float32)

    def ee_pose(self):
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, self.d.site_xmat[self.sid])
        return np.r_[self.d.site_xpos[self.sid], q]

    # ------------------------------------------------------------------ episode lifecycle
    def start_episode(self):
        self.recording, self.frames, self._step = True, 0, 0
        self.t0 = self.d.time
        self.wall0_ns = time.time_ns()
        if self.cfg.fmt == "ros2":
            self.writer.start_episode(self.ros_topics())

    def step(self, action: np.ndarray, teleop_twist: np.ndarray | None = None):
        """Record (if due) the current observation and the action about to be applied. Call before mj_step."""
        if not self.recording:
            return
        k = self._step
        self._step += 1
        if self.cfg.fmt == "lerobot":
            if k % self.steps_per_frame == 0:
                self._lerobot_frame(action)
            return
        t_ns = self.wall0_ns + int(round((self.d.time - self.t0) * 1e9))
        ns = self.cfg.ros_namespace.rstrip("/")
        if k % self.steps_per_state == 0:
            w = self.writer
            w.write("/clock", "clock", t_ns)
            w.write(f"{ns}/joint_states", "joint_state", t_ns, "base", names=self.names,
                    position=self.convert(self.d.qpos[self.qadr]), velocity=self.d.qvel[self.dadr],
                    effort=self.d.actuator_force[:6])
            w.write(f"{ns}/joint_commands", "joint_state", t_ns, "base", names=self.names, position=self.convert(action))
            if self.cfg.ee_pose:
                p = self.ee_pose()
                w.write(f"{ns}/tcp_pose", "pose", t_ns, "base", position=p[:3], quat_wxyz=p[3:])
            if self.cfg.pad_force:
                w.write(f"{ns}/pad_force", "array", t_ns, label="left_pad_N,right_pad_N",
                        data=[self.d.sensordata[self.m.sensor_adr[s]] for s in self.pad_sensors])
            if teleop_twist is not None and self.teleop:
                w.write(f"{ns}/teleop_cmd", "twist", t_ns, "base", linear=teleop_twist[:3], angular=teleop_twist[3:6])
        if k % self.steps_per_frame == 0:
            if self.rig is not None:
                for key, img in self.rig.render(self.d).items():
                    s = next(c for c in self.cfg.cameras if c.key == key)
                    if self.cfg.ros_images == "raw":
                        self.writer.write(f"{ns}/{key}/image_raw", "image", t_ns, f"{key}_optical", image=img)
                    else:
                        self.writer.write(f"{ns}/{key}/image_raw/compressed", "compressed", t_ns, f"{key}_optical",
                                          image=img, encoding=self.cfg.ros_images)
                    self.writer.write(f"{ns}/{key}/camera_info", "camera_info", t_ns, f"{key}_optical",
                                      width=s.width, height=s.height, K=self.rig.intrinsics(key))
            self.frames += 1

    def _lerobot_frame(self, action):
        vals = {"observation.state": self.convert(self.d.qpos[self.qadr]), "action": self.convert(action)}
        if self.cfg.pad_force:
            vals["observation.pad_force"] = np.array([self.d.sensordata[self.m.sensor_adr[s]] for s in self.pad_sensors],
                                                     np.float32)
        if self.cfg.ee_pose:
            vals["observation.ee_pose"] = self.ee_pose().astype(np.float32)
        if self.rig is not None:
            for key, img in self.rig.render(self.d).items():
                vals[f"observation.images.{key}"] = img
        self.writer.add_frame(vals, self.cfg.task)
        self.frames += 1

    def save_episode(self, success: bool | None = None) -> dict:
        self.recording = False
        meta = {"task": self.cfg.task, "frames": self.frames, "duration_s": self.frames / self.cfg.fps, "success": success}
        if self.frames == 0:
            self.discard_episode()
            return meta
        if self.cfg.fmt == "lerobot":
            self.writer.save_episode()
        else:
            self.writer.save_episode(meta)
        return meta

    def discard_episode(self):
        if self.recording or self.frames:
            self.writer.discard_episode()
        self.recording, self.frames = False, 0

    @property
    def num_episodes(self) -> int:
        return self.writer.num_episodes

    def close(self):
        if self.recording:
            self.discard_episode()
        self.writer.close()
        if self.rig is not None:
            self.rig.close()


# ------------------------------------------------------------------ CLI helpers shared by the scripts
def add_recording_args(ap, required: bool):
    g = ap.add_argument_group("recording")
    g.add_argument("--format", choices=["lerobot", "ros2"], required=required,
                   help="dataset format" + ("" if required else " (omit to teleoperate without recording)"))
    g.add_argument("--out", type=Path, required=required, help="dataset directory to create (or extend with --resume)")
    g.add_argument("--fps", type=int, default=30, help="frame rate of the dataset (default 30)")
    g.add_argument("--resolution", default="vga", help="default camera resolution: preset or WxH (default vga = 640x480)")
    g.add_argument("--cameras", default="wrist_cam:wrist,overview:front",
                   help="comma list of mjcf_camera[:key][@resolution] (default 'wrist_cam:wrist,overview:front')")
    g.add_argument("--task", default="pick up the red cube and place it on the yellow pad", help="task / language instruction")
    g.add_argument("--units", choices=UNITS, default="rad", help="joint units in the dataset (default rad)")
    g.add_argument("--name-prefix", default="", help="prefix for joint names, e.g. 'right_'")
    g.add_argument("--crab", action="store_true",
                   help="Crab/HapticVLA conventions: units=lerobot, prefix right_, cameras right_arm_camera + main_camera, 640x480")
    g.add_argument("--no-video", action="store_true", help="LeRobot: store PNG frames instead of mp4 videos")
    g.add_argument("--no-pad-force", action="store_true", help="do not record the fingertip touch sensors")
    g.add_argument("--no-ee-pose", action="store_true", help="do not record the TCP pose")
    g.add_argument("--repo-id", default=None, help="LeRobot repo id (default: local/<out dir name>)")
    g.add_argument("--ros-backend", choices=["auto", "native", "rosbags"], default="auto")
    g.add_argument("--ros-storage", choices=["sqlite3", "mcap"], default="sqlite3")
    g.add_argument("--ros-images", choices=["raw", "jpeg", "png"], default="raw",
                   help="ROS 2: raw sensor_msgs/Image or sensor_msgs/CompressedImage (jpeg/png)")
    g.add_argument("--state-hz", type=float, default=100.0, help="ROS 2: rate of joint/TCP topics (default 100)")
    g.add_argument("--resume", action="store_true", help="append episodes to an existing dataset")
    return g


def config_from_args(a) -> RecordingConfig | None:
    if not a.format:
        return None
    if a.out is None:
        raise SystemExit("--out is required when --format is given: choose where to save the dataset")
    cams = a.cameras
    units, prefix = a.units, a.name_prefix
    if a.crab:
        units, prefix = "lerobot", "right_"
        if cams == "wrist_cam:wrist,overview:front":
            cams = "wrist_cam:right_arm_camera,overview:main_camera"
    out = a.out.expanduser().resolve()
    return RecordingConfig(fmt=a.format, out=out, fps=a.fps, cameras=parse_cameras(cams, a.resolution) if cams else [],
                           task=a.task, units=units, name_prefix=prefix, pad_force=not a.no_pad_force,
                           ee_pose=not a.no_ee_pose, video=not a.no_video, repo_id=a.repo_id or f"local/{out.name}",
                           ros_backend=a.ros_backend, ros_storage=a.ros_storage, ros_images=a.ros_images,
                           state_hz=a.state_hz, resume=a.resume)


def describe(cfg: RecordingConfig) -> str:
    cams = ", ".join(f"{c.mj_name}->{c.key} {c.width}x{c.height}" for c in cfg.cameras) or "none"
    return (f"recording {cfg.fmt} -> {cfg.out}  |  {cfg.fps} fps  |  cameras: {cams}  |  units: {cfg.units}  |  "
            f"task: '{cfg.task}'")


__all__ = ["Recorder", "RecordingConfig", "prepare_timestep", "add_recording_args", "config_from_args", "describe"]
