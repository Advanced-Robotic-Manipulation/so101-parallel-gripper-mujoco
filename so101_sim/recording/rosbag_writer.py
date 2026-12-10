"""ROS 2 bag writer: one rosbag2 directory per episode, standard message types.

Backends
--------
* ``native``  - ``rosbag2_py`` + ``rclpy`` from a sourced ROS 2 installation (Humble, Iron, Jazzy, ...).
                The bag is written by your own ROS 2 version, so ``ros2 bag play`` always accepts it.
* ``rosbags`` - the pure-Python `rosbags <https://gitlab.com/ternaris/rosbags>`_ library (no ROS needed).
                Writes rosbag2 metadata version 8 (ROS 2 Jazzy format).
* ``auto``    - native if ROS 2 is sourced, otherwise rosbags.

Serialisation and disk I/O run on a background thread so that recording does not stall the simulation.
"""
from __future__ import annotations

import json
import queue
import shutil
import threading
from pathlib import Path

import numpy as np


def encode_image(img: np.ndarray, fmt: str) -> tuple[bytes, str]:
    """JPEG/PNG bytes + the image_transport format string (decodes back to rgb8)."""
    import io
    from PIL import Image
    buf = io.BytesIO()
    if fmt == "jpeg":
        Image.fromarray(img).save(buf, format="JPEG", quality=90)
    else:
        Image.fromarray(img).save(buf, format="PNG", compress_level=1)
    return buf.getvalue(), f"rgb8; {fmt} compressed bgr8"


TYPES = {
    "joint_state": "sensor_msgs/msg/JointState",
    "image": "sensor_msgs/msg/Image",
    "compressed": "sensor_msgs/msg/CompressedImage",
    "camera_info": "sensor_msgs/msg/CameraInfo",
    "pose": "geometry_msgs/msg/PoseStamped",
    "twist": "geometry_msgs/msg/TwistStamped",
    "array": "std_msgs/msg/Float64MultiArray",
    "clock": "rosgraph_msgs/msg/Clock",
}


def native_available() -> bool:
    try:
        import rclpy.serialization  # noqa: F401
        import rosbag2_py  # noqa: F401
        return True
    except Exception:
        return False


# ------------------------------------------------------------------------------------------ backends
class _RosbagsBackend:
    name = "rosbags"

    def __init__(self, path: Path, storage: str):
        from rosbags.rosbag2 import StoragePlugin, Writer
        from rosbags.typesys import Stores, get_typestore
        self.ts = get_typestore(Stores.ROS2_HUMBLE)       # message definitions are identical in Jazzy
        plugin = StoragePlugin.MCAP if storage == "mcap" else StoragePlugin.SQLITE3
        self.w = Writer(path, version=8, storage_plugin=plugin)
        self.w.open()
        self.conns = {}
        T = self.ts.types
        self.Time, self.Header = T["builtin_interfaces/msg/Time"], T["std_msgs/msg/Header"]
        self.T = T

    def topic(self, name, kind):
        self.conns[name] = self.w.add_connection(name, TYPES[kind], typestore=self.ts)

    def _hdr(self, t_ns, frame):
        return self.Header(stamp=self.Time(sec=int(t_ns // 1_000_000_000), nanosec=int(t_ns % 1_000_000_000)), frame_id=frame)

    def build(self, kind, t_ns, frame, **f):
        T = self.T
        if kind == "joint_state":
            return T[TYPES[kind]](header=self._hdr(t_ns, frame), name=list(f["names"]),
                                  position=np.asarray(f["position"], np.float64),
                                  velocity=np.asarray(f.get("velocity", []), np.float64),
                                  effort=np.asarray(f.get("effort", []), np.float64))
        if kind == "image":
            img = f["image"]
            return T[TYPES[kind]](header=self._hdr(t_ns, frame), height=img.shape[0], width=img.shape[1], encoding="rgb8",
                                  is_bigendian=0, step=img.shape[1] * 3, data=img.reshape(-1).astype(np.uint8))
        if kind == "compressed":
            data, fmt = encode_image(f["image"], f["encoding"])
            return T[TYPES[kind]](header=self._hdr(t_ns, frame), format=fmt, data=np.frombuffer(data, np.uint8))
        if kind == "camera_info":
            fx, fy, cx, cy = f["K"]
            roi = T["sensor_msgs/msg/RegionOfInterest"](x_offset=0, y_offset=0, height=0, width=0, do_rectify=False)
            return T[TYPES[kind]](header=self._hdr(t_ns, frame), height=f["height"], width=f["width"],
                                  distortion_model="plumb_bob", d=np.zeros(5),
                                  k=np.array([fx, 0, cx, 0, fy, cy, 0, 0, 1.0]), r=np.eye(3).reshape(-1),
                                  p=np.array([fx, 0, cx, 0, 0, fy, cy, 0, 0, 0, 1.0, 0]), binning_x=0, binning_y=0, roi=roi)
        if kind == "pose":
            p, q = f["position"], f["quat_wxyz"]
            pose = T["geometry_msgs/msg/Pose"](position=T["geometry_msgs/msg/Point"](x=p[0], y=p[1], z=p[2]),
                                               orientation=T["geometry_msgs/msg/Quaternion"](x=q[1], y=q[2], z=q[3], w=q[0]))
            return T[TYPES[kind]](header=self._hdr(t_ns, frame), pose=pose)
        if kind == "twist":
            V3 = T["geometry_msgs/msg/Vector3"]
            lin, ang = f["linear"], f["angular"]
            tw = T["geometry_msgs/msg/Twist"](linear=V3(x=lin[0], y=lin[1], z=lin[2]), angular=V3(x=ang[0], y=ang[1], z=ang[2]))
            return T[TYPES[kind]](header=self._hdr(t_ns, frame), twist=tw)
        if kind == "array":
            dim = T["std_msgs/msg/MultiArrayDimension"](label=f["label"], size=len(f["data"]), stride=len(f["data"]))
            layout = T["std_msgs/msg/MultiArrayLayout"](dim=[dim], data_offset=0)
            return T[TYPES[kind]](layout=layout, data=np.asarray(f["data"], np.float64))
        if kind == "clock":
            return T[TYPES[kind]](clock=self.Time(sec=int(t_ns // 1_000_000_000), nanosec=int(t_ns % 1_000_000_000)))
        raise KeyError(kind)

    def write(self, name, kind, t_ns, msg):
        self.w.write(self.conns[name], t_ns, self.ts.serialize_cdr(msg, TYPES[kind]))

    def close(self):
        self.w.close()


class _NativeBackend:
    name = "native"

    def __init__(self, path: Path, storage: str):
        import rosbag2_py
        from rclpy.serialization import serialize_message
        self.rb, self.ser = rosbag2_py, serialize_message
        self.w = rosbag2_py.SequentialWriter()
        self.w.open(rosbag2_py.StorageOptions(uri=str(path), storage_id=storage),
                    rosbag2_py.ConverterOptions(input_serialization_format="cdr", output_serialization_format="cdr"))
        self.n = 0

    def topic(self, name, kind):
        try:                                               # Humble / Iron
            meta = self.rb.TopicMetadata(name=name, type=TYPES[kind], serialization_format="cdr")
        except TypeError:                                  # Jazzy and newer require an id
            meta = self.rb.TopicMetadata(id=self.n, name=name, type=TYPES[kind], serialization_format="cdr")
        self.n += 1
        self.w.create_topic(meta)

    def build(self, kind, t_ns, frame, **f):
        from builtin_interfaces.msg import Time
        from std_msgs.msg import Header
        stamp = Time(sec=int(t_ns // 1_000_000_000), nanosec=int(t_ns % 1_000_000_000))
        hdr = Header(stamp=stamp, frame_id=frame)
        if kind == "joint_state":
            from sensor_msgs.msg import JointState
            return JointState(header=hdr, name=list(f["names"]), position=[float(x) for x in f["position"]],
                              velocity=[float(x) for x in f.get("velocity", [])], effort=[float(x) for x in f.get("effort", [])])
        if kind == "image":
            from sensor_msgs.msg import Image
            img = f["image"]
            return Image(header=hdr, height=img.shape[0], width=img.shape[1], encoding="rgb8", is_bigendian=0,
                         step=img.shape[1] * 3, data=img.tobytes())
        if kind == "compressed":
            from sensor_msgs.msg import CompressedImage
            data, fmt = encode_image(f["image"], f["encoding"])
            return CompressedImage(header=hdr, format=fmt, data=data)
        if kind == "camera_info":
            from sensor_msgs.msg import CameraInfo
            fx, fy, cx, cy = (float(x) for x in f["K"])
            return CameraInfo(header=hdr, height=f["height"], width=f["width"], distortion_model="plumb_bob",
                              d=[0.0] * 5, k=[fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0],
                              r=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                              p=[fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0])
        if kind == "pose":
            from geometry_msgs.msg import Point, Pose, PoseStamped, Quaternion
            p, q = [float(x) for x in f["position"]], [float(x) for x in f["quat_wxyz"]]
            return PoseStamped(header=hdr, pose=Pose(position=Point(x=p[0], y=p[1], z=p[2]),
                                                     orientation=Quaternion(x=q[1], y=q[2], z=q[3], w=q[0])))
        if kind == "twist":
            from geometry_msgs.msg import Twist, TwistStamped, Vector3
            lin, ang = [float(x) for x in f["linear"]], [float(x) for x in f["angular"]]
            return TwistStamped(header=hdr, twist=Twist(linear=Vector3(x=lin[0], y=lin[1], z=lin[2]),
                                                        angular=Vector3(x=ang[0], y=ang[1], z=ang[2])))
        if kind == "array":
            from std_msgs.msg import Float64MultiArray, MultiArrayDimension, MultiArrayLayout
            dim = MultiArrayDimension(label=f["label"], size=len(f["data"]), stride=len(f["data"]))
            return Float64MultiArray(layout=MultiArrayLayout(dim=[dim], data_offset=0), data=[float(x) for x in f["data"]])
        if kind == "clock":
            from rosgraph_msgs.msg import Clock
            return Clock(clock=stamp)
        raise KeyError(kind)

    def write(self, name, kind, t_ns, msg):
        self.w.write(name, self.ser(msg), t_ns)

    def close(self):
        del self.w


# ------------------------------------------------------------------------------------------ writer
class RosbagWriter:
    """Episode-structured ROS 2 dataset:  <root>/episode_000000/ (rosbag2), ..., episodes.jsonl, dataset_info.json"""

    def __init__(self, root: Path, info: dict, backend: str = "auto", storage: str = "sqlite3", resume: bool = False):
        self.root = Path(root)
        if backend == "auto":
            backend = "native" if native_available() else "rosbags"
        if backend == "native" and not native_available():
            raise RuntimeError("--ros-backend native needs a sourced ROS 2 installation (rclpy, rosbag2_py)")
        if backend == "rosbags":
            try:
                import rosbags  # noqa: F401
            except ImportError as e:
                raise ImportError("pip install rosbags   (or source ROS 2 to use the native backend)") from e
        self.backend_name, self.storage = backend, storage
        index = self.root / "episodes.jsonl"
        if resume:
            if not (self.root / "dataset_info.json").exists():
                raise FileNotFoundError(f"--resume: no ROS 2 dataset at {self.root}")
            old = json.loads((self.root / "dataset_info.json").read_text())
            for k in ("fps", "cameras", "joint_names", "units"):
                if old.get(k) != info.get(k):
                    raise ValueError(f"--resume: '{k}' differs from the existing dataset ({old.get(k)} vs {info.get(k)})")
            self.episodes = [json.loads(line) for line in index.read_text().splitlines() if line.strip()] if index.exists() else []
        else:
            if self.root.exists() and any(self.root.iterdir()):
                raise FileExistsError(f"{self.root} exists and is not empty. Choose a new --out directory or pass --resume.")
            self.root.mkdir(parents=True, exist_ok=True)
            self.episodes = []
        self.info = {**info, "format": "rosbag2", "backend": backend, "storage": storage}
        (self.root / "dataset_info.json").write_text(json.dumps(self.info, indent=2))
        self.q: queue.Queue = queue.Queue(maxsize=256)
        self.err = None
        self.thread = None
        self.be = None

    @property
    def num_episodes(self):
        return len(self.episodes)

    # -- episode lifecycle (main thread)
    def start_episode(self, topics: dict[str, str]):
        self.ep_dir = self.root / f"episode_{len(self.episodes):06d}"
        if self.ep_dir.exists():
            shutil.rmtree(self.ep_dir)
        self.counts, self.err = {}, None
        ready = threading.Event()
        # the bag is opened, written and closed on the worker thread (sqlite connections are thread-bound)
        self.thread = threading.Thread(target=self._run, args=(topics, ready), daemon=True)
        self.thread.start()
        ready.wait()
        if self.err:
            self.thread.join()
            raise RuntimeError(f"cannot open bag {self.ep_dir}: {self.err}")

    def write(self, topic: str, kind: str, t_ns: int, frame: str = "", **fields):
        if self.err:
            raise RuntimeError(f"rosbag writer failed: {self.err}")
        self.q.put((topic, kind, t_ns, frame, fields))
        self.counts[topic] = self.counts.get(topic, 0) + 1

    def _run(self, topics, ready):
        try:
            be = _NativeBackend(self.ep_dir, self.storage) if self.backend_name == "native" else _RosbagsBackend(self.ep_dir, self.storage)
            for name, kind in topics.items():
                be.topic(name, kind)
        except Exception as e:
            self.err = repr(e)
            ready.set()
            return
        self.be = be
        ready.set()
        while True:
            item = self.q.get()
            if item is None:
                break
            if self.err:
                continue
            try:
                topic, kind, t_ns, frame, fields = item
                be.write(topic, kind, t_ns, be.build(kind, t_ns, frame, **fields))
            except Exception as e:  # pragma: no cover
                self.err = repr(e)
        try:
            be.close()
        except Exception as e:  # pragma: no cover
            self.err = self.err or repr(e)

    def _stop(self):
        self.q.put(None)
        self.thread.join()
        self.be = None
        if self.err:
            raise RuntimeError(f"rosbag writer failed: {self.err}")

    def save_episode(self, meta: dict):
        self._stop()
        rec = {"episode_index": len(self.episodes), "path": self.ep_dir.name, **meta, "message_counts": self.counts}
        self.episodes.append(rec)
        with open(self.root / "episodes.jsonl", "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        return rec

    def discard_episode(self):
        self._stop()
        shutil.rmtree(self.ep_dir, ignore_errors=True)

    def close(self):
        if self.be is not None:
            self.discard_episode()
        self.info["total_episodes"] = len(self.episodes)
        (self.root / "dataset_info.json").write_text(json.dumps(self.info, indent=2))
