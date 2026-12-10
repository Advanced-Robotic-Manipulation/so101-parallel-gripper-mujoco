# Data collection

Record episodes of **joint actions** (servo targets for the 5 arm joints and the gripper), **joint states**,
**RGB frames** from any of the simulated cameras, plus the TCP pose and fingertip pad forces. Datasets are saved as a
**LeRobot dataset** (v3.0, the format of LeRobot 0.4.x used by HapticVLA/Crab) or as **ROS 2 bags**.

Three ways to produce episodes, all with the same recording options:

| Source | Command | Typical use |
|---|---|---|
| Scripted expert (automatic, headless) | `python scripts/collect_data.py ...` | many demonstrations quickly, randomised scenes |
| Keyboard teleoperation | `python scripts/teleop.py --format ... --out ...` | human demonstrations ([TELEOP.md](TELEOP.md), method 1) |
| Real SO-101 teleoperation | `python scripts/teleop.py --input real --port ... --format ... --out ...` | leader-arm demonstrations ([TELEOP.md](TELEOP.md), method 2) |

## Quick start

```bash
# 50 automatic pick-and-place episodes as a LeRobot dataset (2 cameras, 640x480, 30 fps)
python scripts/collect_data.py --format lerobot --out ~/datasets/so101_pick_cube --episodes 50

# the same as ROS 2 bags with JPEG-compressed images
python scripts/collect_data.py --format ros2 --out /data/so101_pick_bags --episodes 50 --ros-images jpeg

# keyboard teleop demonstrations (Enter = start/save episode, Backspace = discard, Esc = quit)
python scripts/teleop.py --format lerobot --out ~/datasets/so101_teleop --fps 30

# check what you recorded
python scripts/check_dataset.py ~/datasets/so101_pick_cube
```

## Where the data is saved

**You choose it with `--out DIR`, which is required.** `DIR` is created and must not exist yet. To add episodes to
an existing dataset, pass the same `--out` together with `--resume`: fps, cameras, units and the recorded fields
must match the first session.

LeRobot layout (v3.0):

```
DIR/
  meta/info.json, stats.json, tasks.parquet, episodes/...   # fps, features, per-episode metadata
  data/chunk-000/file-000.parquet                          # state, action, pad force, TCP pose, timestamps
  videos/observation.images.<camera>/chunk-000/file-000.mp4 # AV1 video per camera (PNG frames with --no-video)
```

ROS 2 layout (one bag per episode):

```
DIR/
  dataset_info.json          # fps, state rate, cameras + intrinsics, joint names, units, topics
  episodes.jsonl             # one line per episode: task, frames, duration, success, message counts
  episode_000000/            # rosbag2 (metadata.yaml + .db3 or .mcap)
  episode_000001/
```

## What is recorded

LeRobot features (one row per frame, at `--fps`):

| Key | Shape | Content |
|---|---|---|
| `action` | 6 | joint targets sent to the servos: `shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper` (`.pos`) |
| `observation.state` | 6 | measured joint positions, same order and units |
| `observation.images.<key>` | H×W×3 | RGB frame of each camera |
| `observation.pad_force` | 2 | normal force on the left / right fingertip pad [N]. Omit with `--no-pad-force`. |
| `observation.ee_pose` | 7 | TCP position [m] and orientation quaternion (w, x, y, z) in the robot base frame. Omit with `--no-ee-pose`. |

Each frame holds the observation at time *t* and the action applied from *t* on (the LeRobot convention).
Timestamps are exactly `frame_index / fps`: the physics step is shortened slightly (never lengthened) so that a
frame period is an integer number of steps.

ROS 2 topics (namespace `--ros-namespace`, default `/so101`):

| Topic | Type | Rate |
|---|---|---|
| `/so101/joint_states` | `sensor_msgs/JointState` (position, velocity, effort = servo torque) | `--state-hz` (default ≈100 Hz) |
| `/so101/joint_commands` | `sensor_msgs/JointState` (position = action) | `--state-hz` |
| `/so101/tcp_pose` | `geometry_msgs/PoseStamped` (frame `base`) | `--state-hz` |
| `/so101/pad_force` | `std_msgs/Float64MultiArray` [left, right] N | `--state-hz` |
| `/so101/teleop_cmd` | `geometry_msgs/TwistStamped`: keyboard TCP velocity command (keyboard teleop only) | `--state-hz` |
| `/so101/<camera>/image_raw` | `sensor_msgs/Image` (rgb8) | `--fps` |
| `/so101/<camera>/image_raw/compressed` | `sensor_msgs/CompressedImage`, with `--ros-images jpeg\|png` instead of raw | `--fps` |
| `/so101/<camera>/camera_info` | `sensor_msgs/CameraInfo` (pinhole intrinsics of the output image) | `--fps` |
| `/clock` | `rosgraph_msgs/Clock` | `--state-hz` |

Message timestamps are the wall-clock time at the start of the episode plus the simulation time.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--format lerobot\|ros2` | (required) | dataset format |
| `--out DIR` | (required) | where to save (see above) |
| `--fps N` | 30 | frames per second of the dataset (any integer: 10, 15, 30, 60, ...) |
| `--resolution R` | `vga` | default image size, a preset or `WxH` (see below) |
| `--cameras LIST` | `wrist_cam:wrist,overview:front` | cameras as `mjcf_camera[:key][@resolution]`, comma separated |
| `--task TEXT` | per object | language instruction stored with every frame |
| `--units rad\|deg\|lerobot` | `rad` | joint units (see below) |
| `--name-prefix P` | (none) | prefix of the joint names, e.g. `right_` |
| `--crab` | off | Crab/HapticVLA conventions: `--units lerobot`, prefix `right_`, cameras `right_arm_camera` (wrist) + `main_camera` (overview), 640×480 |
| `--no-video` | off | LeRobot: store PNG frames instead of AV1 videos |
| `--no-pad-force`, `--no-ee-pose` | off | drop these observations |
| `--repo-id ID` | `local/<out name>` | LeRobot repo id (used if you later push to the Hub) |
| `--ros-images raw\|jpeg\|png` | `raw` | ROS 2 image encoding |
| `--ros-storage sqlite3\|mcap` | `sqlite3` | rosbag2 storage plugin |
| `--ros-backend auto\|native\|rosbags` | `auto` | see [ROS 2 notes](#ros-2-notes) |
| `--state-hz F` | 100 | ROS 2 rate of the joint / TCP / force topics |
| `--resume` | off | append to an existing dataset |

`collect_data.py` only: `--episodes N`, `--object cube|cylinder|ball|random`, `--seed`, `--keep-failures` (also save
episodes where the object missed the pad, flagged `success: false` in ROS 2 metadata), `--speed`.

### Resolution presets

| Preset | Size | Note |
|---|---|---|
| `224` | 224×224 | ViT / ResNet input |
| `256` | 256×256 | SmolVLA input |
| `qvga` | 320×240 | |
| `vga` | 640×480 | LeRobot and Crab default |
| `svga` | 800×600 | |
| `xga` | 1024×768 | |
| `hd` | 1280×720 | 720p |
| `fhd` | 1920×1080 | 1080p |
| `5mp` | 2592×1944 | full IMX335 sensor |
| `WxH` | any | custom |

The wrist camera has the real IMX335 sensor geometry (4:3). Other aspect ratios (16:9, square) are produced as a
**centre crop**, like the crop modes of a real sensor, so objects are never stretched. The `overview` camera renders
any aspect natively. Different cameras can have different sizes, e.g.
`--cameras wrist_cam:wrist@vga,overview:front@256`.

### Joint units

| `--units` | Arm joints | Gripper | Matches |
|---|---|---|---|
| `rad` | radians, 0 = middle of the range | servo angle in rad (0 = closed, 5.2322 = open) | the MuJoCo model |
| `deg` | degrees, 0 = middle of the range | 0–100 (0 = closed, 100 = open) | LeRobot `use_degrees=True` |
| `lerobot` | −100…100 over the joint range | 0–100 | LeRobot default (`use_degrees=False`), Crab |

## Examples

```bash
# Crab-compatible dataset (names right_*.pos, cameras right_arm_camera + main_camera, -100..100 units)
python scripts/collect_data.py --format lerobot --out ~/datasets/crab_sim_pick --crab --episodes 100 --object random

# small square images for policy training, 10 fps, PNG frames
python scripts/collect_data.py --format lerobot --out ~/datasets/so101_256 --resolution 256 --fps 10 --no-video

# wrist camera only, full-HD crop, 15 fps, ROS 2 MCAP with JPEG images
python scripts/collect_data.py --format ros2 --out /data/so101_fhd --cameras wrist_cam@fhd --fps 15 \
       --ros-storage mcap --ros-images jpeg

# continue a dataset later
python scripts/collect_data.py --format lerobot --out ~/datasets/so101_pick_cube --episodes 50 --resume --seed 1

# real leader arm demonstrations, Crab conventions
python scripts/teleop.py --input real --port /dev/ttyACM0 --id my_leader \
       --format lerobot --out ~/datasets/crab_sim_teleop --crab --task "pick up the green ball and place it on the yellow pad"
```

## Using the data

LeRobot (training, visualisation):

```python
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset("local/so101_pick_cube", root="~/datasets/so101_pick_cube")
item = ds[0]          # dict: "action", "observation.state", "observation.images.wrist" (3xHxW float), ...
```

```bash
lerobot-dataset-viz --repo-id local/so101_pick_cube --root ~/datasets/so101_pick_cube --episode-index 0
```

ROS 2:

```bash
ros2 bag info /data/so101_pick_bags/episode_000000
ros2 bag play /data/so101_pick_bags/episode_000000      # then e.g. rviz2 / rqt_image_view
```

Python without ROS: `from rosbags.highlevel import AnyReader` (see `scripts/check_dataset.py`).

## Checking a dataset

```bash
python scripts/check_dataset.py DIR
```

It loads the dataset with the same libraries you will train with (LeRobot) or with `rosbags` (ROS 2), then checks:
* episode and frame counts;
* timestamps, plus message rates for bags;
* image sizes, and that no frame is blank;
* that all values are finite.

It prints a summary and exits with 1 if anything is wrong.

## ROS 2 notes

* **No ROS needed.** Without a ROS 2 installation the bags are written by the pure-Python `rosbags` package
  (`pip install -e ".[ros2]"`) in rosbag2 format version 8, the ROS 2 Jazzy format.
* **Native backend.** If ROS 2 is sourced (`source /opt/ros/<distro>/setup.bash`), `--ros-backend auto` uses the
  native `rosbag2_py` writer, so the bag is written by your own ROS 2 version. On **Humble** this is the safest
  choice for `ros2 bag play`. In a virtual environment, create it with `--system-site-packages` so that `rclpy`
  is visible ([SETUP_LINUX.md](SETUP_LINUX.md)).
* **Check once.** Run `ros2 bag info DIR/episode_000000` on the ROS machine after the first recording. The
  rosbags backend was tested by reading the bags back; the native backend uses the standard `rosbag2_py` API but
  could not be run on the development machine.

## Disk usage and speed (measured, 2 cameras, ~16 s episodes)

| Format | Size per episode | Scripted collection time per episode (Apple M-series) |
|---|---|---|
| LeRobot, AV1 video, 640×480 @ 30 fps | ~9 MB | ~12 s (includes video encoding) |
| LeRobot, PNG, 256×256 @ 10 fps | ~11 MB | ~10 s |
| ROS 2, raw images, 640×480 @ 15 fps | ~440 MB | ~5 s |
| ROS 2, JPEG images, 1280×720 @ 30 fps, MCAP | ~85 MB | ~25 s |

On a Linux machine without a display, set `MUJOCO_GL=egl` (NVIDIA) or `MUJOCO_GL=osmesa` before running
`collect_data.py`. Teleoperation always needs a display.
