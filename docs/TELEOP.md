# Teleoperation

There are two ways to drive the simulated SO-101:

| Method | Command | What you control |
|---|---|---|
| **1. Keyboard (TCP control)** | `python scripts/teleop.py` | The gripper tip (TCP). Every joint follows through smooth inverse kinematics. |
| **2. Real LeRobot SO-101** | `python scripts/teleop.py --input real --port /dev/ttyACM0 --id my_leader` | The simulated arm copies a real SO-101 connected over USB: a leader arm, or a follower that you move by hand. |

Both methods open the same window and can record datasets while you operate
(see [Recording while you teleoperate](#recording-while-you-teleoperate) and [DATA_COLLECTION.md](DATA_COLLECTION.md)).
Setting up a Linux PC is covered in [SETUP_LINUX.md](SETUP_LINUX.md).

Common options:

| Option | Meaning |
|---|---|
| `--scene pick` (default) / `--scene empty` | cube, cylinder, ball and a yellow target pad, or an empty floor |
| `--no-randomize`, `--seed N` | keep the objects at fixed positions / choose the randomisation seed |
| `--window 1920x1080` | window size |
| `--format lerobot\|ros2 --out DIR ...` | record a dataset (all recording options in [DATA_COLLECTION.md](DATA_COLLECTION.md)) |

## The window

* **Main view**: free camera (mouse), the scene's `overview` camera, or the wrist camera. Press **V** to cycle.
* **Bottom right**: live view of the IMX335 wrist camera (`wrist_cam`).
* **Top left**: status. Shows the TCP position and pitch, gripper opening, the active limit (if the motion is being
  slowed down), the real-arm status, and recording state with the number of episodes.
* **Bottom left**: key help. Press **F1** to hide or show it.
* **Mouse**: left drag rotates, right drag moves, wheel zooms (free camera only).

---

## Method 1: Keyboard TCP control

```bash
python scripts/teleop.py
```

### Keys

| Key | Action |
|---|---|
| **W / S** | TCP forward / back (away from / towards the robot base) |
| **A / D** | TCP left / right |
| **R / F** | TCP up / down |
| **Down / Up** | tilt the gripper tip down / up (pitch) |
| **Right / Left** | roll the gripper clockwise / counter-clockwise (seen from behind the gripper) |
| **E / Q** (hold) | open / close the gripper |
| **Space** | gripper fully open ↔ fully closed |
| **Shift** (hold) | fine motion: 30 % speed |
| **[ / ]** | slower / faster (×0.2 … ×2) |
| **T** | translation in the world frame ↔ tool frame. In the tool frame, W/S move along the gripper's approach axis, A/D along the finger axis and R/F towards the camera. |
| **H** | smooth return to the start pose |
| **Enter** | start recording / save the episode (the scene then resets) |
| **Backspace** | discard the episode and reset |
| **X** | reset / re-randomise the scene |
| **V** | cycle the main view |
| **F1** | show / hide help |
| **Esc** | quit (an unsaved episode is discarded; finished episodes are kept) |

Keys can be combined: for example W + R moves diagonally forward and up, and W + Shift creeps forward.

### How the motion behaves

The SO-101 has 5 arm joints, so the controller drives 5 quantities: the **TCP position** (x, y, z), the **pitch**
(tilt of the gripper's approach axis: 0° = level, 90° = pointing straight down) and the **roll** about the approach
axis. While you translate, pitch is held constant and the gripper does not twist about its approach axis. A gripper
pointing down therefore keeps its finger direction in the world while you slide sideways.

Smoothness is built in:

* **Velocity ramps.** Holding a key accelerates the TCP to 100 mm/s in 0.25 s, and releasing it decelerates over
  the same time. There are no velocity steps.
* **No IK jumps.** The joints are integrated from velocities (resolved-rate IK), so the solution can never
  switch to another branch.
* **Soft limits.** Near a joint limit, the floor, the workspace edge, or full arm extension, the arm *slows down
  smoothly and stops*. It is never clipped or made to jitter. The status line names the active limit, e.g.
  `joint limit: wrist_flex`, `floor`, `arm fully extended`, `workspace`. Pressing the opposite key moves away
  immediately.
* **The floor is a hard boundary.** No part of the gripper can be driven into the table. To grasp low objects,
  approach from above with the gripper pointing down.
* **Gripper.** The servo turns at up to 2 rad/s, i.e. 14 mm/s per finger (the real Robonine gripper's speed). It
  brakes before the end stops. When the fingers close on an object, the servo squeezes with its torque limit,
  about 100 N per finger.

Measured performance, in [teleop_eval.md](teleop_eval.md):
* straight-line moves deviate less than 0.01 mm and pitch drifts by 0.000°;
* every limit is approached without oscillation, and reversing responds within 0.3 s;
* 120 s of random key mashing produces no jumps (reference joint speed ≤ 2.5 rad/s, acceleration < 35 rad/s²);
* the controller needs about 0.13 ms per 2 ms physics step.

### Tips for picking

1. Press **Down** until the gripper points (almost) straight down. Pitch stops at about 90°, or earlier where the
   wrist reaches its limit.
2. Move above the object with **W/A/S/D**. Use the wrist-camera inset to centre it between the fingers, and
   **Shift** for the last centimetres.
3. Lower with **F**. The floor guard stops the fingertips just above the table.
4. Close with **Q** (hold) or **Space**, then lift with **R**.
5. A vertical gripper can only reach about 60 mm above the table. If lifting stops with `joint limit: wrist_flex`,
   press **Up** while holding **R** to tilt back and keep lifting.

---

## Method 2: Mirroring a real LeRobot SO-101

The simulated arm copies a real SO-101 plugged into the same computer. The real arm's joint angles are read with
LeRobot over the Feetech servo bus (about 100 Hz), mapped to the simulation, smoothed, and sent to the simulated
servos.

What you can connect:

| `--device` | Hardware | Notes |
|---|---|---|
| `leader` (default) | SO-101 **leader** arm (the teleoperation arm with the trigger) | The trigger drives the simulated parallel gripper |
| `follower` | SO-101 **follower**, e.g. the Crab right arm with the parallel gripper | Torque is switched **off** so you can move it by hand. Hold the arm before connecting. |

### Step 0: once per computer

```bash
pip install -e ".[lerobot]"          # or use the HapticVLA/Crab environment (see SETUP_LINUX.md)
lerobot-find-port                    # unplug/replug the arm when asked -> e.g. /dev/ttyACM0
sudo usermod -aG dialout $USER       # serial-port permission (log out and in once)
```

### Step 1: LeRobot calibration (once per arm)

This is LeRobot's own calibration. If the arm is already calibrated for your LeRobot / Crab setup with the same
`--id`, skip it: the existing file in `~/.cache/huggingface/lerobot/calibration/` is reused.

```bash
lerobot-calibrate --teleop.type=so101_leader --teleop.port=/dev/ttyACM0 --teleop.id=my_leader
# follower instead:
# lerobot-calibrate --robot.type=so101_follower --robot.port=/dev/ttyACM0 --robot.id=my_follower
```

LeRobot asks you to (a) put the arm in the **middle of its range** (the "zero" pose) and press Enter, then
(b) move every joint through its full range and press Enter. If no calibration exists, `teleop.py` starts this
procedure itself on the first connection.

### Step 2: simulation alignment (once per arm, about 1 minute)

The simulation uses the same zero as LeRobot (middle of the range), but the real arm's zero pose, joint directions
and gripper range are only known after this short step. Run it inside the viewer:

```bash
python scripts/teleop.py --input real --port /dev/ttyACM0 --id my_leader --calibrate-sim
```

The banner at the top of the window guides you through four steps:

1. **Zero pose.** The simulated arm is shown at its zero pose: upper arm vertical, forearm horizontal pointing
   forward, gripper level. Put the real arm in the same pose and press **Enter**.
2. **Gripper closed.** Close the real gripper (or squeeze the leader's trigger) completely and press **Enter**.
3. **Gripper open.** Open it completely and press **Enter**.
4. **Directions.** The simulated arm now follows the real one. Move each joint. If a simulated joint moves the
   *opposite* way, press its number to flip it: **1** shoulder_pan, **2** shoulder_lift, **3** elbow_flex,
   **4** wrist_flex, **5** wrist_roll. Press **Enter** to save, or **Esc** to cancel.

The result is saved to `~/.config/so101_sim/real2sim_<device>_<id>.json` (override with `--mapping FILE`) and
loaded automatically next time. Re-run `--calibrate-sim` after you re-calibrate the arm with LeRobot.

### Step 3: teleoperate (and record)

```bash
python scripts/teleop.py --input real --port /dev/ttyACM0 --id my_leader
python scripts/teleop.py --input real --port /dev/ttyACM0 --id my_leader \
       --format lerobot --out ~/datasets/so101_real_teleop          # with recording
```

On connection the simulated arm moves smoothly (at most 4 rad/s) to the real arm's pose. The status line shows
`syncing to the real arm` and then `mirroring`; `stale data` means no fresh reading for more than 0.25 s (check
the cable and power).

Behaviour:
* **Latency.** About 55 ms from the servo reading to the simulated arm, because of the smoothing filter that
  removes encoder quantisation (0.09°) and read jitter. Beyond that latency, the simulation matches the real
  motion to within 0.2° ([teleop_eval.md](teleop_eval.md), measured with a synthetic arm).
* **Out-of-range poses.** Targets outside the simulated joint range are clamped to it. Contacts in the
  simulation (table, objects) stop the simulated arm even though the real one keeps moving. The simulated arm
  catches up as soon as it is free.
* **Keys.** The motion keys are disabled; Enter / Backspace / X / V / F1 / Esc work as in method 1. **X**
  resets only the objects (the robot keeps following the real arm).

### Testing without hardware

```bash
python scripts/teleop.py --input fake                      # synthetic "real arm", same pipeline
python scripts/teleop.py --input fake --calibrate-sim      # try the alignment steps
```

The synthetic arm emits smooth motion with 12-bit quantisation and noise, like real servos.

---

## Recording while you teleoperate

Add the recording options from [DATA_COLLECTION.md](DATA_COLLECTION.md); `--out` (where to save) is required:

```bash
python scripts/teleop.py --format lerobot --out ~/datasets/so101_kb_pick --fps 30 --resolution vga \
       --task "pick up the red cube and place it on the yellow pad"
```

1. Press **Enter** to start an episode. `REC` appears in the status line.
2. Do the task.
3. Press **Enter** to save, or **Backspace** to discard. The scene resets and re-randomises for the next episode.
4. Press **Esc** when done; the dataset is finalised on exit.

Each frame stores the observation at time t (joint positions, TCP pose, fingertip pad forces, camera images) and the
**action** applied from t: the joint targets sent to the six servos. With the keyboard, these are the IK joint
targets; with a real arm, they are the mirrored real joint angles. ROS 2 bags additionally contain the keyboard
TCP velocity command on `/so101/teleop_cmd`.

## Programmatic use

```python
import mujoco, numpy as np
from so101_sim.teleop import TcpTeleopController, TeleopCommand
from so101_sim.utils import SCENE_XML, reset_to_keyframe

m = mujoco.MjModel.from_xml_path(str(SCENE_XML)); d = mujoco.MjData(m)
reset_to_keyframe(m, d, "teleop")
ctl = TcpTeleopController(m); ctl.reset_from_qpos(d.qpos)
cmd = TeleopCommand(lin=np.array([0, 1.0, 0]))         # "hold A": move left
for _ in range(500):
    d.ctrl[:] = ctl.step(cmd, m.opt.timestep, q_meas=d.qpos)
    mujoco.mj_step(m, d)
```

Tuning (speeds, accelerations, limit margins, floor clearance, workspace) lives in `so101_sim.teleop.TeleopConfig`.
