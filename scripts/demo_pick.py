#!/usr/bin/env python3
"""Pick-and-place demo: top-down grasp of the cube, lift, place it elsewhere, return home.

  python scripts/demo_pick.py                       # live, in the interactive MuJoCo viewer
  python scripts/demo_pick.py --record out.gif      # offscreen, overview camera + wrist-camera inset
  python scripts/demo_pick.py --record out.mp4
"""
from __future__ import annotations

import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run without installing the package
from so101_sim.utils import reset_to_keyframe, ARM_JOINTS, PICK_XML, ik_site, min_jerk, qadr


def plan(m, d):
    """Return a list of (target ctrl vector, duration) waypoints."""
    th = m.jnt_range[m.joint("gripper").id, 1]
    down, fwd = np.array([0, 0, -1.0]), np.array([1.0, 0, 0])
    adr = qadr(m, ARM_JOINTS)
    cube = d.xpos[m.body("cube").id].copy()
    place = np.array([0.12, 0.20, 0.02])

    def ik(p, axis=True, init=None, **kw):
        q, e = ik_site(m, d, "gripperframe", p, down if axis else None, fwd if axis else None, q_init=init, restarts=60, **kw)
        assert e < 2e-3, f"IK failed for {p}: residual {e*1e3:.1f} mm"
        full = d.qpos.copy()
        full[adr] = q
        return q, full

    g, gf = ik(cube * [1, 1, 0] + [0, 0, 0.02])
    pre, _ = ik(cube * [1, 1, 0] + [0, 0, 0.045], init=gf)
    lift, _ = ik(cube * [1, 1, 0] + [0, 0, 0.14], axis=False, init=gf)
    pg, pgf = ik(place + [0, 0, 0.0025])
    ppre, _ = ik(place + [0, 0, 0.025], init=pgf)
    plift, _ = ik(place + [0, 0, 0.14], axis=False, init=pgf)
    home = d.ctrl.copy()
    return [(home, 0.5), (np.r_[pre, th], 2.0), (np.r_[g, th], 1.2), (np.r_[g, 0], 1.6), (np.r_[g, 0], 0.3),
            (np.r_[lift, 0], 1.5), (np.r_[plift, 0], 2.0), (np.r_[ppre, 0], 1.2), (np.r_[pg, 0], 0.8),
            (np.r_[pg, th * 0.75], 1.4), (np.r_[ppre, th * 0.75], 0.8), (np.r_[plift, th * 0.75], 1.0),
            (home, 2.2), (home, 0.8)]


def controller(wps):
    marks, t = [], 0.0
    for i in range(1, len(wps)):
        marks.append((t, wps[i - 1][0], wps[i][0], wps[i][1]))
        t += wps[i][1]

    def ref(time_):
        for t0, a, b, T in marks[::-1]:
            if time_ >= t0:
                return min_jerk(a, b, T, time_ - t0)
        return wps[0][0]
    return ref, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", help="output .gif or .mp4 (offscreen)")
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--size", default="640x480")
    args = ap.parse_args()

    m = mujoco.MjModel.from_xml_path(str(PICK_XML))
    d = mujoco.MjData(m)
    reset_to_keyframe(m, d, "home")
    mujoco.mj_forward(m, d)
    ref, T = controller(plan(m, d))

    if not args.record:
        with mujoco.viewer.launch_passive(m, d) as v:
            while v.is_running():
                t0 = time.time()
                d.ctrl[:] = ref(d.time % (T + 1.0))
                mujoco.mj_step(m, d)
                v.sync()
                time.sleep(max(0.0, m.opt.timestep - (time.time() - t0)))
        return

    import imageio.v2 as imageio
    W, H = (int(x) for x in args.size.split("x"))
    r = mujoco.Renderer(m, H, W)
    rw = mujoco.Renderer(m, H // 3, W // 3)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.12, 0.07, 0.14]
    cam.distance, cam.azimuth, cam.elevation = 0.82, 212, -24
    frames, next_t = [], 0.0
    while d.time < T:
        d.ctrl[:] = ref(d.time)
        mujoco.mj_step(m, d)
        if d.time >= next_t:
            r.update_scene(d, camera=cam)
            img = r.render().copy()
            rw.update_scene(d, camera="wrist_cam")
            inset = rw.render()
            h, w = inset.shape[:2]
            img[8:8 + h, W - w - 8:W - 8] = inset
            img[6:8, W - w - 10:W - 6] = img[8 + h:10 + h, W - w - 10:W - 6] = 255
            img[6:10 + h, W - w - 10:W - w - 8] = img[6:10 + h, W - 8:W - 6] = 255
            frames.append(img)
            next_t += 1.0 / args.fps
    if args.record.endswith(".gif"):
        from PIL import Image          # one shared 128-colour palette keeps the GIF small (~2 MB)
        ims = [Image.fromarray(f) for f in frames]
        pick = np.linspace(0, len(ims) - 1, 10).astype(int)
        pal = Image.fromarray(np.vstack([frames[i] for i in pick])).quantize(colors=128, method=Image.Quantize.MEDIANCUT)
        q = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in ims]
        q[0].save(args.record, save_all=True, append_images=q[1:], duration=int(1000 / args.fps), loop=0, optimize=True)
    else:
        imageio.mimsave(args.record, frames, fps=args.fps, quality=7)
    print(f"wrote {args.record}: {len(frames)} frames, {T:.1f} s; cube final position {d.xpos[m.body('cube').id].round(3)}")


if __name__ == "__main__":
    main()
