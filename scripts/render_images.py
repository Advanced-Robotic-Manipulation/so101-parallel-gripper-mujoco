#!/usr/bin/env python3
"""Render the README images into docs/images/ (offscreen)."""
from __future__ import annotations

import mujoco
import numpy as np
import imageio.v3 as iio

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run without installing the package
from so101_sim.utils import reset_to_keyframe, PICK_XML, ROOT, SCENE_XML

OUT = ROOT / "docs" / "images"


def shot(m, d, path, lookat=None, dist=None, az=None, el=None, cam=None, groups=(0, 1, 2), size=(1200, 900), sites=()):
    r = mujoco.Renderer(m, size[1], size[0])
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = 0
    for g in groups:
        opt.geomgroup[g] = 1
    for s in sites:
        opt.sitegroup[s] = 1
    if cam is None:
        cam = mujoco.MjvCamera()
        cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = lookat, dist, az, el
    r.update_scene(d, camera=cam, scene_option=opt)
    iio.imwrite(OUT / path, r.render())
    r.close()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    m = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    d = mujoco.MjData(m)
    reset_to_keyframe(m, d, "home")
    mujoco.mj_forward(m, d)
    pg = d.xpos[m.body("parallel_gripper").id].copy()
    shot(m, d, "hero.png", [0.16, 0, 0.16], 0.72, 135, -18)
    shot(m, d, "gripper_closeup.png", pg, 0.30, 160, -22)
    shot(m, d, "gripper_collision.png", pg, 0.30, 160, -22, groups=(3,), sites=(4,))
    shot(m, d, "wrist_camera_home.png", cam="wrist_cam", size=(640, 480))
    reset_to_keyframe(m, d, "ready")
    mujoco.mj_forward(m, d)
    shot(m, d, "ready_pose.png", [0.16, 0, 0.12], 0.72, 135, -18)

    mp = mujoco.MjModel.from_xml_path(str(PICK_XML))
    dp = mujoco.MjData(mp)
    reset_to_keyframe(mp, dp, "ready")
    mujoco.mj_forward(mp, dp)
    shot(mp, dp, "wrist_camera_ready.png", cam="wrist_cam", size=(640, 480))
    print("images written to", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
