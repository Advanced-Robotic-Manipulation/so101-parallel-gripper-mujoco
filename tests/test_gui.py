"""Teleop window smoke test (invisible window, scripted keys). Skipped without a display."""
import os
import sys

import mujoco
import pytest

from so101_sim.recording import RecordingConfig, parse_cameras, prepare_timestep
from so101_sim.utils import PICK_XML

glfw = pytest.importorskip("glfw")
if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
    pytest.skip("no display", allow_module_level=True)


def test_keyboard_teleop_window_records(tmp_path):
    pytest.importorskip("rosbags")
    from so101_sim.app import KeyScript, TeleopApp
    m = mujoco.MjModel.from_xml_path(str(PICK_XML))
    prepare_timestep(m, 30)
    d = mujoco.MjData(m)
    cfg = RecordingConfig(fmt="ros2", out=tmp_path / "ds", fps=30, cameras=parse_cameras("wrist_cam:wrist@qvga", "qvga"),
                          ros_backend="rosbags")
    try:
        app = TeleopApp(m, d, mode="keyboard", rec_cfg=cfg, visible=False, size=(640, 480))
    except RuntimeError as e:
        pytest.skip(f"no OpenGL window available: {e}")
    held = lambda f: {glfw.KEY_W} if 10 <= f < 50 else set()        # noqa: E731
    pressed = lambda f: {5: [glfw.KEY_ENTER], 60: [glfw.KEY_ENTER], 61: [glfw.KEY_ESCAPE]}.get(f, [])  # noqa: E731
    app.run(max_frames=80, script=KeyScript(held, pressed))
    assert (tmp_path / "ds" / "episode_000000").exists()
