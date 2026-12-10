# Setting up a Linux PC

Tested configurations: Python 3.10 (MuJoCo 3.17), Python 3.12 (MuJoCo 3.3.7 + LeRobot 0.4.3, MuJoCo 4.1). Any
x86-64 Linux with an OpenGL driver works; Ubuntu 22.04 / 24.04 with an NVIDIA GPU is the reference.

## 1. Get the code

```bash
git clone https://github.com/Advanced-Robotic-Manipulation/so101-parallel-gripper-mujoco.git
cd so101-parallel-gripper-mujoco
```

## 2. Python environment

The repository is a Python package (`so101_sim`) with optional extras:

| Extra | Installs | Needed for |
|---|---|---|
| (base) | `mujoco>=3.3`, numpy, glfw, matplotlib, imageio, pillow | the model, viewer, keyboard teleop, scripted collection, evaluations |
| `ros2` | `rosbags` | writing/reading ROS 2 bags without a ROS installation |
| `lerobot` | `lerobot==0.4.3` (+ PyTorch, about 2–3 GB) | LeRobot datasets, real-arm teleoperation |
| `test` | pytest | `pytest tests` |
| `build` | OpenCascade, trimesh, CoACD, ... | only to regenerate the model from CAD |

### "MuJoCo is already installed": check its version first

```bash
python3 -c "import mujoco; print(mujoco.__version__)"
```

* **Python package version ≥ 3.3:** you can install into that same environment (option B).
* **Older, or only a MuJoCo binary** (e.g. `~/.mujoco/mujoco-x.y`): use option A. The pip wheel contains the
  complete MuJoCo engine and ignores any system copy, so the two never conflict.

### Option A: new virtual environment (recommended)

```bash
sudo apt install -y python3-venv libgl1 libegl1          # Ubuntu; OpenGL runtime libraries
python3 -m venv ~/venvs/so101
source ~/venvs/so101/bin/activate
pip install -U pip
pip install -e ".[ros2,test]"              # add ,lerobot for LeRobot datasets / real-arm teleop
```

With [uv](https://docs.astral.sh/uv/): `uv venv ~/venvs/so101 && source ~/venvs/so101/bin/activate && uv pip install -e ".[ros2,test]"`.

### Option B: an existing environment that already has MuJoCo ≥ 3.3

```bash
conda activate <your-env>                  # or source <venv>/bin/activate
pip install -e ".[ros2,test]"              # keeps your mujoco if it is >= 3.3
```

### Option C: the HapticVLA / Crab environment (same LeRobot as the paper)

The [crab](https://github.com/Advanced-Robotic-Manipulation/crab) repository is a LeRobot 0.4.3 fork. Installing this
package into its environment makes recorded datasets use exactly the LeRobot code you train with:

```bash
conda activate <crab-env>                  # the environment where crab is installed (pip install -e crab)
pip install -e ".[ros2,test]"              # do NOT add the lerobot extra here
```

## 3. Check the installation

```bash
python -m pytest -q                        # about 15 s. LeRobot/ROS/GUI tests are skipped if not available.
python scripts/verify_model.py             # 30 model checks
python scripts/eval_teleop.py --no-plots   # 24 teleoperation checks
python scripts/teleop.py --input fake      # opens the window; Esc to quit
```

## 4. Display and rendering

| Task | Needs | Notes |
|---|---|---|
| `teleop.py`, `view.py`, `demo_pick.py` (live) | a desktop session (X11 or Wayland) | Run on the PC itself or over remote desktop/VNC. X forwarding (`ssh -X`) is too slow for OpenGL. Leave `MUJOCO_GL` unset. |
| `collect_data.py`, `verify_model.py`, `eval_teleop.py`, `render_images.py`, `demo_pick.py --record` | offscreen OpenGL only | Over SSH / without a display: `export MUJOCO_GL=egl` (NVIDIA driver with EGL, fast) or `export MUJOCO_GL=osmesa` (CPU, slow; `sudo apt install libosmesa6`) |

On Wayland, the window opens through XWayland by default. If it does not, try `export PYGLFW_LIBRARY_VARIANT=wayland`,
or log in with an "Xorg" session.

## 5. Real SO-101 (for real-arm teleoperation)

```bash
pip install -e ".[lerobot]"               # unless you use the Crab environment (option C)
sudo usermod -aG dialout $USER            # serial-port access; log out and in once
lerobot-find-port                         # identifies /dev/ttyACM*
```

Then follow [TELEOP.md, method 2](TELEOP.md#method-2-mirroring-a-real-lerobot-so-101): LeRobot calibration (once),
simulation alignment (once), teleoperate.

LeRobot video decoding uses `torchcodec`, which needs the system FFmpeg libraries: `sudo apt install -y ffmpeg`.
Video *encoding* during recording uses PyAV, whose wheel bundles its own FFmpeg.

## 6. ROS 2 (optional)

Bags can be written **without** ROS (`rosbags`, format of ROS 2 Jazzy). To let your installed ROS 2 write them
instead (recommended on Humble), make ROS visible to the environment:

```bash
source /opt/ros/humble/setup.bash                        # or jazzy
python3 -m venv --system-site-packages ~/venvs/so101-ros # same Python as ROS: 3.10 Humble, 3.12 Jazzy
source ~/venvs/so101-ros/bin/activate
pip install -e ".[ros2,test]"
python -c "import rclpy, rosbag2_py; print('native rosbag2 backend available')"
```

After the first recording, check the bag with `ros2 bag info <out>/episode_000000`.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `GLFW init failed` / `could not create a window` | No display. Run in a desktop session; for headless data collection use `collect_data.py` with `MUJOCO_GL=egl`. |
| `gladLoadGL error` or a black window with `MUJOCO_GL=egl` set | `unset MUJOCO_GL` before `teleop.py` (EGL is only for headless rendering). |
| `ImportError: lerobot` | `pip install -e ".[lerobot]"`, or activate the Crab environment |
| `Permission denied: '/dev/ttyACM0'` | `sudo usermod -aG dialout $USER` and re-login (temporary fix: `sudo chmod 666 /dev/ttyACM0`) |
| Real arm: status `stale data` | cable / power of the arm; check that no other program (e.g. `lerobot-teleoperate`) holds the port |
| Simulated joint moves the wrong way | `teleop.py --input real ... --calibrate-sim`, then flip the joint with keys 1–5 |
| LeRobot dataset loading: `Could not load libtorchcodec` | `sudo apt install ffmpeg`, or load with `LeRobotDataset(..., video_backend="pyav")` |
| Video encoding fails while saving an episode | Record with `--no-video` (PNG frames) or update `av` (`pip install -U "av>=15,<16"`) |
| `ros2 bag info` rejects a bag on Humble | Re-record with ROS 2 sourced (native backend, section 6), or with `--ros-backend native` |
| `FileExistsError: ... already exists` | `--out` must be a new directory; pass `--resume` to add episodes to an existing dataset |
| Teleop is not real-time | Record fewer / smaller cameras (`--resolution qvga`), or lower `--fps`. Data stays correct: frames follow simulation time. |
