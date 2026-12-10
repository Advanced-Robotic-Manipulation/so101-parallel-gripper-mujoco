#!/usr/bin/env python3
"""Validate and summarise a recorded dataset (LeRobot or ROS 2). Exit code 0 = no problems found.

  python scripts/check_dataset.py /path/to/dataset

LeRobot datasets are loaded with the installed ``lerobot`` package (which also verifies frame timestamps);
ROS 2 datasets are read with ``rosbags`` (pure Python, no ROS needed).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np


def check_lerobot(root: Path) -> list[str]:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")              # local dataset: never contact the Hugging Face Hub
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    problems = []
    info = json.loads((root / "meta" / "info.json").read_text())
    if info.get("total_episodes", 0) == 0:
        return [f"{root}: dataset has no episodes"]
    repo = info.get("repo_id", f"local/{root.name}")
    ds = LeRobotDataset(repo, root=root)
    try:
        ds[0]
    except Exception as e:                    # e.g. torchcodec without a system FFmpeg -> use PyAV
        print(f"  (default video decoder failed: {type(e).__name__}; retrying with video_backend='pyav')")
        ds = LeRobotDataset(repo, root=root, video_backend="pyav")
    print(f"LeRobot dataset {root}")
    print(f"  codebase {info.get('codebase_version')}, robot_type {info.get('robot_type')}, fps {ds.fps}, "
          f"episodes {ds.num_episodes}, frames {ds.num_frames}")
    for k, f in ds.features.items():
        if k in ("timestamp", "frame_index", "episode_index", "index", "task_index"):
            continue
        print(f"  {k:32s} {f['dtype']:8s} {tuple(f['shape'])}  {f.get('names') if f['dtype'] not in ('video', 'image') else ''}")
    tasks = list(ds.meta.tasks.index) if hasattr(ds.meta.tasks, "index") else ds.meta.tasks
    print(f"  tasks: {tasks}")
    for idx in (0, len(ds) - 1):
        item = ds[idx]
        for k, f in ds.features.items():
            if f["dtype"] in ("video", "image"):
                img = item[k]
                shape = tuple(img.shape)
                exp = (3, f["shape"][0], f["shape"][1])
                if shape != exp:
                    problems.append(f"frame {idx} {k}: shape {shape}, expected {exp}")
                elif float(img.float().std()) < 1e-3:
                    problems.append(f"frame {idx} {k}: image is blank")
    eps = ds.meta.episodes
    lengths = [int(e["length"]) for e in eps] if eps is not None else []
    print(f"  episode lengths (frames): {lengths}")
    ts = np.asarray(ds.hf_dataset["timestamp"])
    fi = np.asarray(ds.hf_dataset["frame_index"])
    if not np.allclose(ts, fi / ds.fps, atol=1e-4):
        problems.append("timestamps are not frame_index / fps")
    a = np.asarray(ds.hf_dataset["action"])
    s = np.asarray(ds.hf_dataset["observation.state"])
    if not (np.isfinite(a).all() and np.isfinite(s).all()):
        problems.append("non-finite action/state values")
    print(f"  action range per joint: min {np.round(a.min(0), 3).tolist()} max {np.round(a.max(0), 3).tolist()}")
    return problems


def check_ros2(root: Path) -> list[str]:
    from rosbags.highlevel import AnyReader
    from rosbags.typesys import Stores, get_typestore
    problems = []
    info = json.loads((root / "dataset_info.json").read_text())
    idx = [json.loads(line) for line in (root / "episodes.jsonl").read_text().splitlines() if line.strip()] \
        if (root / "episodes.jsonl").exists() else []
    print(f"ROS 2 dataset {root}: {len(idx)} episodes, fps {info['fps']}, state {info['state_hz']:.1f} Hz, "
          f"backend {info.get('backend')}, storage {info.get('storage')}, units {info['units']}")
    ts = get_typestore(Stores.ROS2_HUMBLE)
    for ep in idx:
        bag = root / ep["path"]
        with AnyReader([bag], default_typestore=ts) as r:
            stamps, counts, shapes = {}, {}, {}
            for con, t, raw in r.messages():
                counts[con.topic] = counts.get(con.topic, 0) + 1
                stamps.setdefault(con.topic, []).append(t)
                if con.msgtype.endswith("Image") and con.topic not in shapes:
                    msg = r.deserialize(raw, con.msgtype)
                    if con.msgtype == "sensor_msgs/msg/Image":
                        img = np.asarray(msg.data, np.uint8).reshape(msg.height, msg.width, 3)
                    else:
                        import io
                        from PIL import Image
                        img = np.asarray(Image.open(io.BytesIO(bytes(msg.data))))
                    shapes[con.topic] = img.shape
                    if img.std() < 1e-3:
                        problems.append(f"{ep['path']} {con.topic}: blank image")
            line = []
            for topic, st in sorted(stamps.items()):
                st = np.asarray(st)
                if np.any(np.diff(st) < 0):
                    problems.append(f"{ep['path']} {topic}: timestamps not monotonic")
                rate = (len(st) - 1) / ((st[-1] - st[0]) * 1e-9) if len(st) > 1 else 0
                line.append(f"{topic} {counts[topic]} msgs @ {rate:.1f} Hz" + (f" {shapes[topic]}" if topic in shapes else ""))
            for cam in info["cameras"]:
                topic = f"{info['namespace']}/{cam['key']}/image_raw" + ("/compressed" if info.get("image_encoding", "raw") != "raw" else "")
                if topic not in counts:
                    problems.append(f"{ep['path']}: no messages on {topic}")
                elif abs(counts[topic] - ep["frames"]) > 0:
                    problems.append(f"{ep['path']}: {counts[topic]} images on {topic}, index says {ep['frames']}")
                elif shapes.get(topic, (0, 0))[:2] != (cam["height"], cam["width"]):
                    problems.append(f"{ep['path']}: {topic} is {shapes.get(topic)}, expected {cam['height']}x{cam['width']}")
            print(f"  {ep['path']}: '{ep['task']}', success={ep.get('success')}, {ep['frames']} frames")
            for x in line:
                print(f"     {x}")
    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", type=Path)
    root = ap.parse_args().dataset.expanduser().resolve()
    if (root / "meta" / "info.json").exists():
        problems = check_lerobot(root)
    elif (root / "dataset_info.json").exists():
        problems = check_ros2(root)
    else:
        sys.exit(f"{root}: not a LeRobot (meta/info.json) or ROS 2 (dataset_info.json) dataset")
    print("OK - no problems found" if not problems else "PROBLEMS:\n  " + "\n  ".join(problems))
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
