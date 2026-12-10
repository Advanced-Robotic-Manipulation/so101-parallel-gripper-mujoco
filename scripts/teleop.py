#!/usr/bin/env python3
"""Teleoperate the simulated SO-101 (and optionally record a dataset). See docs/TELEOP.md.

Input methods
  --input keyboard (default)   TCP control with the keyboard; joints follow through smooth IK
  --input real                 mirror a real LeRobot SO-101 connected over USB (leader arm or follower)
  --input fake                 synthetic "real arm" for testing the mirroring pipeline without hardware

Examples
  python scripts/teleop.py
  python scripts/teleop.py --format lerobot --out ~/datasets/so101_teleop --fps 30 --resolution vga
  python scripts/teleop.py --input real --port /dev/ttyACM0 --id my_leader --calibrate-sim
  python scripts/teleop.py --input real --port /dev/ttyACM0 --id my_leader --format ros2 --out /data/bags
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mujoco

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run without installing the package
from so101_sim.real_arm import Real2SimMap, RealArmReader, default_map_path  # noqa: E402
from so101_sim.recording import add_recording_args, config_from_args, describe, prepare_timestep  # noqa: E402
from so101_sim.utils import PICK_XML, SCENE_XML  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", choices=["keyboard", "real", "fake"], default="keyboard")
    ap.add_argument("--scene", choices=["pick", "empty"], default="pick", help="objects + target pad, or an empty floor")
    ap.add_argument("--no-randomize", action="store_true", help="keep the objects at their default positions")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--window", default="1400x900", help="window size WxH")
    real = ap.add_argument_group("real arm (--input real)")
    real.add_argument("--port", help="serial port of the arm, e.g. /dev/ttyACM0 (find it with `lerobot-find-port`)")
    real.add_argument("--device", choices=["leader", "follower"], default="leader",
                      help="SO-101 leader arm (default), or a follower that you move by hand (torque is disabled)")
    real.add_argument("--id", default="my_so101", help="LeRobot calibration id of the arm (same as for lerobot-calibrate)")
    real.add_argument("--calibrate-sim", action="store_true", help="run the real->sim alignment step in the viewer")
    real.add_argument("--mapping", type=Path, help="real->sim mapping file (default ~/.config/so101_sim/real2sim_<device>_<id>.json)")
    add_recording_args(ap, required=False)
    a = ap.parse_args()
    cfg = config_from_args(a)

    m = mujoco.MjModel.from_xml_path(str(PICK_XML if a.scene == "pick" else SCENE_XML))
    if cfg:
        prepare_timestep(m, cfg.fps)
        print(describe(cfg))
    d = mujoco.MjData(m)

    reader = mapping = map_path = None
    if a.input in ("real", "fake"):
        device = "fake" if a.input == "fake" else a.device
        if device != "fake" and not a.port:
            sys.exit("--port is required with --input real (run `lerobot-find-port` to find it)")
        map_path = (a.mapping or default_map_path(device, a.id if device != "fake" else "fake")).expanduser()
        if map_path.exists():
            mapping = Real2SimMap.load(map_path)
            print(f"real->sim mapping: {map_path}")
        else:
            mapping = Real2SimMap()
            if not a.calibrate_sim:
                print(f"WARNING: no real->sim mapping at {map_path}; using defaults. Run once with --calibrate-sim.")
        print(f"connecting to the {device} arm" + (f" on {a.port} (LeRobot id '{a.id}')" if a.port else "") + " ...")
        reader = RealArmReader(device, a.port, a.id)

    from so101_sim.app import TeleopApp
    w, h = (int(x) for x in a.window.lower().split("x"))
    app = TeleopApp(m, d, mode="keyboard" if a.input == "keyboard" else "real", rec_cfg=cfg, reader=reader,
                    mapping=mapping, map_path=map_path, calibrate_sim=a.calibrate_sim,
                    randomize=not a.no_randomize, seed=a.seed, size=(w, h))
    app.run()


if __name__ == "__main__":
    main()
