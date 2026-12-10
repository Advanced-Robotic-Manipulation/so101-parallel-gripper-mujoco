"""Dataset recording (LeRobot v3.0 or ROS 2 bags) for the SO-101 parallel-gripper simulation."""
from .cameras import RESOLUTION_PRESETS, CameraRig, CameraSpec, parse_cameras, parse_resolution
from .recorder import Recorder, RecordingConfig, add_recording_args, config_from_args, describe, prepare_timestep

__all__ = ["RESOLUTION_PRESETS", "CameraRig", "CameraSpec", "parse_cameras", "parse_resolution", "Recorder",
           "RecordingConfig", "add_recording_args", "config_from_args", "describe", "prepare_timestep"]
