"""LeRobot dataset writer (format v3.0, LeRobot 0.4.x - the version used by the HapticVLA/Crab fork).

Uses the installed ``lerobot`` package itself, so the files are always what your LeRobot version expects.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


class LeRobotWriter:
    def __init__(self, root: Path, repo_id: str, fps: int, features: dict, robot_type: str, use_videos: bool,
                 resume: bool = False, image_writer_threads: int = 4):
        import os
        os.environ.setdefault("HF_HUB_OFFLINE", "1")    # local datasets only: never contact the Hugging Face Hub
        try:
            from lerobot.datasets.lerobot_dataset import LeRobotDataset
        except ImportError as e:  # pragma: no cover - depends on the environment
            raise ImportError("LeRobot is not installed. `pip install -e '.[lerobot]'` (LeRobot 0.4.3) or use the "
                              "environment of the HapticVLA/Crab repository.") from e
        self.root = Path(root)
        if resume:
            if not (self.root / "meta" / "info.json").exists():
                raise FileNotFoundError(f"--resume: no LeRobot dataset at {self.root}")
            self.ds = LeRobotDataset(repo_id, root=self.root)
            if self.ds.fps != fps:
                raise ValueError(f"--resume: dataset fps is {self.ds.fps}, requested {fps}")
            missing = set(features) - set(self.ds.features)
            if missing:
                raise ValueError(f"--resume: dataset lacks features {sorted(missing)}; use the same recording options")
            if image_writer_threads:
                self.ds.start_image_writer(num_processes=0, num_threads=image_writer_threads)
        else:
            if self.root.exists():
                raise FileExistsError(f"{self.root} already exists. Choose a new --out directory or pass --resume.")
            self.root.parent.mkdir(parents=True, exist_ok=True)
            self.ds = LeRobotDataset.create(repo_id=repo_id, fps=fps, features=features, robot_type=robot_type,
                                            root=self.root, use_videos=use_videos,
                                            image_writer_threads=image_writer_threads)

    @property
    def num_episodes(self) -> int:
        return self.ds.meta.total_episodes

    def add_frame(self, values: dict[str, np.ndarray], task: str):
        self.ds.add_frame({**values, "task": task})

    def save_episode(self):
        self.ds.save_episode()

    def discard_episode(self):
        self.ds.clear_episode_buffer()

    def close(self):
        if self.ds.episode_buffer is not None and self.ds.episode_buffer.get("size", 0) > 0:
            self.ds.clear_episode_buffer()
        self.ds.finalize()
        if getattr(self.ds, "image_writer", None) is not None:
            self.ds.stop_image_writer()
