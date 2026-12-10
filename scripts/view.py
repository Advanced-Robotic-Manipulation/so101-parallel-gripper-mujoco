#!/usr/bin/env python3
"""Open the model in the interactive MuJoCo viewer.

  python scripts/view.py                 # robot on a floor, 'home' keyframe
  python scripts/view.py --pick          # with the cube / cylinder / ball
  python scripts/view.py --key ready

In the viewer: right panel -> "Control" has one slider per actuator (5 arm joints + gripper servo, rad);
left panel -> "Rendering" -> enable "Camera" to switch to the wrist_cam view; group 3 shows collision
geometry, group 4 the touch-sensor zones.
"""
import argparse

import mujoco
import mujoco.viewer

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run without installing the package
from so101_sim.utils import reset_to_keyframe, PICK_XML, SCENE_XML

ap = argparse.ArgumentParser()
ap.add_argument("--pick", action="store_true")
ap.add_argument("--key", default="home")
a = ap.parse_args()
m = mujoco.MjModel.from_xml_path(str(PICK_XML if a.pick else SCENE_XML))
d = mujoco.MjData(m)
reset_to_keyframe(m, d, a.key)
mujoco.viewer.launch(m, d)
