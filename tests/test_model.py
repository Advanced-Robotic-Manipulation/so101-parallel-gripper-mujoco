"""The MJCF loads, keyframes are collision-free, the gripper stroke matches the CAD."""
import mujoco
import numpy as np
import pytest

from so101_sim.utils import PICK_XML, PINION_R, ROBOT_XML, SCENE_XML, gripper_opening, reset_to_keyframe


@pytest.mark.parametrize("xml", [ROBOT_XML, SCENE_XML, PICK_XML])
def test_loads(xml):
    m = mujoco.MjModel.from_xml_path(str(xml))
    assert m.nu == 6 and m.ncam >= 1


@pytest.mark.parametrize("key", ["home", "closed", "ready", "teleop"])
def test_keyframes_collision_free(key):
    m = mujoco.MjModel.from_xml_path(str(PICK_XML))
    d = mujoco.MjData(m)
    reset_to_keyframe(m, d, key)
    robot = m.body("base").id
    hits = [i for i in range(d.ncon) if d.contact[i].dist < 0 and robot in
            (m.body_rootid[m.geom_bodyid[d.contact[i].geom1]], m.body_rootid[m.geom_bodyid[d.contact[i].geom2]])]
    assert not hits


def test_stroke():
    m = mujoco.MjModel.from_xml_path(str(ROBOT_XML))
    d = mujoco.MjData(m)
    reset_to_keyframe(m, d, "home")
    th = m.jnt_range[m.joint("gripper").id, 1]
    assert abs(gripper_opening(m, d) - 2 * PINION_R * th) < 2e-4
    reset_to_keyframe(m, d, "closed")
    assert gripper_opening(m, d) < 2e-4


def test_gripper_closes_on_command():
    m = mujoco.MjModel.from_xml_path(str(ROBOT_XML))
    d = mujoco.MjData(m)
    reset_to_keyframe(m, d, "home")
    d.ctrl[5] = 0
    for _ in range(2000):
        mujoco.mj_step(m, d)
    assert gripper_opening(m, d) < 1e-3
    assert np.isfinite(d.qpos).all()
