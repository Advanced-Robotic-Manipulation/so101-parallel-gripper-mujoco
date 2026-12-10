"""Dataset recording round trips (ROS 2 via rosbags, LeRobot via the installed lerobot), cameras, timing."""
import json
import math

import mujoco
import numpy as np
import pytest

from so101_sim.recording import Recorder, RecordingConfig, parse_cameras, parse_resolution, prepare_timestep
from so101_sim.recording.cameras import CameraRig
from so101_sim.scene import object_on_target, randomize_scene
from so101_sim.scripted import PickPlaceExpert
from so101_sim.utils import PICK_XML, reset_to_keyframe


def test_resolution_presets():
    assert parse_resolution("vga") == (640, 480) and parse_resolution("hd") == (1280, 720)
    assert parse_resolution("800x600") == (800, 600)
    cams = parse_cameras("wrist_cam:right_arm_camera@256,overview", "vga")
    assert (cams[0].key, cams[0].width, cams[1].key, cams[1].width) == ("right_arm_camera", 256, "overview", 640)


@pytest.mark.parametrize("fps", [10, 15, 30, 60])
def test_frame_period_is_exact(fps):
    m = mujoco.MjModel.from_xml_path(str(PICK_XML))
    n = prepare_timestep(m, fps)
    assert abs(n * m.opt.timestep - 1 / fps) < 1e-12 and 0.0018 <= m.opt.timestep <= 0.002 + 1e-12


def test_wrist_camera_crop_keeps_geometry():
    """16:9 from the 4:3 IMX335 sensor must be a crop (same pixel scale), not a stretch."""
    m = mujoco.MjModel.from_xml_path(str(PICK_XML))
    d = mujoco.MjData(m)
    reset_to_keyframe(m, d, "ready")
    rig = CameraRig(m, parse_cameras("wrist_cam:a@640x480,wrist_cam:b@640x360,wrist_cam:c@480x480", "vga"))
    imgs = rig.render(d)

    def red_aspect(img):
        mask = (img[..., 0] > 150) & (img[..., 1] < 90) & (img[..., 2] < 90)
        ys, xs = np.nonzero(mask)
        return (xs.max() - xs.min() + 1) / (ys.max() - ys.min() + 1)
    a = red_aspect(imgs["a"])
    assert abs(red_aspect(imgs["b"]) - a) < 0.05 and abs(red_aspect(imgs["c"]) - a) < 0.05
    fx, fy, cx, cy = rig.intrinsics("b")
    assert abs(fx - fy) < 1e-6 * fx and abs(cx - 320) < 1 and abs(cy - 180) < 1
    rig.close()


def _record(cfg, episodes=1):
    m = mujoco.MjModel.from_xml_path(str(PICK_XML))
    prepare_timestep(m, cfg.fps)
    d = mujoco.MjData(m)
    rng = np.random.default_rng(0)
    rec = Recorder(m, d, cfg)
    saved = 0
    while saved < episodes:
        reset_to_keyframe(m, d, "teleop")
        randomize_scene(m, d, rng)
        try:
            ex = PickPlaceExpert(m, d, "cube", rng, speed=2.0)
        except RuntimeError:
            continue
        rec.start_episode()
        t0 = d.time
        for _ in range(int(ex.duration / m.opt.timestep)):
            ctrl = ex(d.time - t0)
            rec.step(ctrl)
            d.ctrl[:] = ctrl
            mujoco.mj_step(m, d)
        rec.save_episode(success=object_on_target(m, d))
        saved += 1
    rec.close()
    return ex.duration


@pytest.mark.parametrize("images,storage", [("raw", "sqlite3"), ("jpeg", "mcap")])
def test_ros2_roundtrip(tmp_path, images, storage):
    pytest.importorskip("rosbags")
    from rosbags.highlevel import AnyReader
    from rosbags.typesys import Stores, get_typestore
    cfg = RecordingConfig(fmt="ros2", out=tmp_path / "ds", fps=15, cameras=parse_cameras("wrist_cam:wrist@qvga", "qvga"),
                          ros_backend="rosbags", ros_storage=storage, ros_images=images)
    T = _record(cfg)
    info = json.loads((tmp_path / "ds" / "dataset_info.json").read_text())
    ep = json.loads((tmp_path / "ds" / "episodes.jsonl").read_text().splitlines()[0])
    assert ep["frames"] == math.floor(T * 15 + 1e-6) + 1 or abs(ep["frames"] - T * 15) <= 1
    with AnyReader([tmp_path / "ds" / ep["path"]], default_typestore=get_typestore(Stores.ROS2_HUMBLE)) as r:
        counts = {}
        for con, t, raw in r.messages():
            counts[con.topic] = counts.get(con.topic, 0) + 1
    img_topic = "/so101/wrist/image_raw" + ("" if images == "raw" else "/compressed")
    assert counts[img_topic] == ep["frames"] and counts["/so101/joint_states"] > 5 * ep["frames"]
    assert info["units"] == "rad" and len(info["joint_names"]) == 6


def test_lerobot_roundtrip(tmp_path):
    pytest.importorskip("lerobot")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    cfg = RecordingConfig(fmt="lerobot", out=tmp_path / "ds", fps=10, units="lerobot", name_prefix="right_",
                          cameras=parse_cameras("wrist_cam:right_arm_camera@qvga", "qvga"), video=False)
    _record(cfg)
    ds = LeRobotDataset("local/ds", root=tmp_path / "ds")
    assert ds.num_episodes == 1 and ds.fps == 10
    item = ds[0]
    assert tuple(item["observation.images.right_arm_camera"].shape) == (3, 240, 320)
    a = np.asarray(ds.hf_dataset["action"])
    assert a[:, :5].min() >= -100 - 1e-3 and a[:, :5].max() <= 100 + 1e-3 and a[:, 5].min() >= 0 and a[:, 5].max() <= 100
