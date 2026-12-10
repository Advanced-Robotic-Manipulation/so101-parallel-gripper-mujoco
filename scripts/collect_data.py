#!/usr/bin/env python3
"""Automatic data collection with the scripted pick-and-place expert (headless, no keyboard needed).

Every episode: random object/target placement -> scripted top-down pick -> place on the yellow pad.
Successful episodes are saved (failures too with --keep-failures).

Examples
  python scripts/collect_data.py --format lerobot --out ~/datasets/so101_pick_cube --episodes 50
  python scripts/collect_data.py --format ros2 --out /data/so101_bags --episodes 10 --fps 15 --resolution hd
  python scripts/collect_data.py --format lerobot --out ~/datasets/crab_sim --crab --episodes 20 --object random

On a Linux machine without a display, set MUJOCO_GL=egl (NVIDIA) or MUJOCO_GL=osmesa first.
For keyboard demonstrations use scripts/teleop.py with the same recording options.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run without installing the package
from so101_sim.recording import Recorder, add_recording_args, config_from_args, describe, prepare_timestep  # noqa: E402
from so101_sim.scene import REST_Z, object_on_target, randomize_scene  # noqa: E402
from so101_sim.scripted import TASKS, PickPlaceExpert, PlanningError  # noqa: E402
from so101_sim.utils import PICK_XML, reset_to_keyframe  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, default=10, help="number of episodes to save")
    ap.add_argument("--object", choices=["cube", "cylinder", "ball", "random"], default="cube")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--keep-failures", action="store_true", help="also save episodes where the object missed the pad")
    ap.add_argument("--speed", type=float, default=1.0, help="speed factor of the scripted motion")
    add_recording_args(ap, required=True)
    a = ap.parse_args()
    cfg = config_from_args(a)
    task_given = "--task" in sys.argv

    m = mujoco.MjModel.from_xml_path(str(PICK_XML))
    prepare_timestep(m, cfg.fps)
    d = mujoco.MjData(m)
    rng = np.random.default_rng(a.seed)
    rec = Recorder(m, d, cfg)
    print(describe(cfg))
    print(f"physics timestep {m.opt.timestep*1e3:.4f} ms ({rec.steps_per_frame} steps per frame)")
    saved, attempts, t_start = 0, 0, time.time()
    try:
        while saved < a.episodes:
            attempts += 1
            obj = a.object if a.object != "random" else ["cube", "cylinder", "ball"][int(rng.integers(3))]
            reset_to_keyframe(m, d, "teleop")
            randomize_scene(m, d, rng)
            try:
                expert = PickPlaceExpert(m, d, obj, rng, speed=a.speed)
            except PlanningError as e:
                print(f"  attempt {attempts}: {e}; re-sampling the scene")
                continue
            rec.cfg.task = cfg.task if task_given else TASKS[obj]
            rec.start_episode()
            t0, lifted_checked, aborted = d.time, False, False
            for _ in range(int(round(expert.duration / m.opt.timestep))):
                ctrl = expert(d.time - t0)
                rec.step(ctrl)
                d.ctrl[:] = ctrl
                mujoco.mj_step(m, d)
                if not lifted_checked and d.time - t0 >= expert.lift_done:
                    lifted_checked = True
                    if d.xpos[m.body(obj).id][2] < REST_Z[obj] + 0.05 and not a.keep_failures:
                        aborted = True                         # grasp failed: do not render the rest
                        break
            ok = (not aborted) and object_on_target(m, d, obj)
            if ok or a.keep_failures:
                meta = rec.save_episode(success=ok)
                saved += 1
                print(f"  episode {rec.num_episodes - 1:4d} saved: {obj:8s} success={ok}  {meta['frames']} frames "
                      f"({meta['duration_s']:.1f} s)   [{saved}/{a.episodes}]")
            else:
                rec.discard_episode()
                print(f"  attempt {attempts}: {obj} missed the pad, episode discarded")
    except KeyboardInterrupt:
        print("interrupted - finalising the dataset")
    finally:
        rec.close()
    print(f"done: {saved} episodes in {time.time()-t_start:.0f} s -> {cfg.out}")


if __name__ == "__main__":
    main()
