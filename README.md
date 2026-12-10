# SO-101 with parallel gripper and IMX335 wrist camera — MuJoCo model

A simulation-ready MuJoCo model of the **LeRobot SO-101 arm** fitted with the
[Robonine parallel gripper](https://github.com/roboninecom/SO-ARM100-101-102-Parallel-Gripper),
our **custom fingers**, and the **IMX335 5 MP USB wrist camera on its holder**. It is built directly from
the manufacturers' CAD, and every inertia is computed from the geometry and the real materials.

It also includes:
* **Keyboard teleoperation of the TCP**: every joint follows through smooth, jump-free IK
  ([docs/TELEOP.md](docs/TELEOP.md)).
* **Real-arm teleoperation**: the simulated arm mirrors a real LeRobot SO-101 plugged into the computer
  ([docs/TELEOP.md](docs/TELEOP.md#method-2-mirroring-a-real-lerobot-so-101)).
* **Data collection** of joint actions, joint states and RGB frames, at any resolution and frame rate, as
  **LeRobot** datasets or **ROS 2** bags. Episodes can come from a scripted expert, keyboard teleop or a real
  arm ([docs/DATA_COLLECTION.md](docs/DATA_COLLECTION.md)).
* **Linux deployment guide**: [docs/SETUP_LINUX.md](docs/SETUP_LINUX.md).

This is the manipulator we used in **HapticVLA** (IROS 2026): the right arm of the **Crab** bimanual
platform. See [**Advanced-Robotic-Manipulation/crab**](https://github.com/Advanced-Robotic-Manipulation/crab)
for the paper code, robot drivers and datasets, and the
[project page](https://advanced-robotic-manipulation.github.io/websites/hapticvla/).

<p align="center">
  <img src="docs/images/pick_demo.gif" width="560" alt="Pick-and-place demo with wrist-camera inset"><br>
  <sub>Top-down pick and place with the default controller; inset: the simulated IMX335 wrist camera.</sub>
</p>

<p align="center">
  <img src="docs/images/hero.png" width="49%" alt="Robot at the home keyframe">
  <img src="docs/images/gripper_closeup.png" width="49%" alt="Gripper, camera and custom fingers">
</p>

## What is in the model

| Component | Source | Modelled as |
|---|---|---|
| SO-101 follower arm, 5 STS3215 servos | [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) (`so101_new_calib`) | Official kinematics, joint limits and STS3215 actuator model; inertias recomputed |
| Parallel gripper (main frame, Ø6 guide rods, bearings, STS3215 drive, m0.8 z18 pinion) | Robonine STEP assembly `RB9.01.062.000` | Exact CAD placement; the drive servo is the actuated `gripper` joint |
| Custom fingers with integrated racks and flat 25 × 27 mm fingertip pads (where the Crab tactile arrays sit) | Our design (`cad/custom_fingers/`) | Replace Robonine's clamps and racks; two slide joints coupled to the servo by the rack and pinion |
| IMX335 5 MP USB camera, camera holder `RB9.01.062.070`, camera spacer `RB9.01.060.090` | Robonine STEP assembly | `wrist_cam` MuJoCo camera at the real lens pose and orientation |
| Fingertip tactile pads | Crab / HapticVLA | Per-pad `touch` force sensors (total normal force; the 10×10 taxels are not modelled individually) |

## Quick start

```bash
pip install -e ".[ros2,test]"     # add ",lerobot" for LeRobot datasets / real-arm teleop (setup: docs/SETUP_LINUX.md)

python scripts/teleop.py          # keyboard TCP teleoperation (keys: docs/TELEOP.md)
python scripts/collect_data.py --format lerobot --out ~/datasets/so101_demo --episodes 10   # scripted demos
python scripts/view.py            # plain MuJoCo viewer; Control panel = actuator sliders
python scripts/demo_pick.py       # scripted pick and place, live
python -m pytest -q               # test suite
python scripts/verify_model.py    # 30 model checks       (docs/verification.md)
python scripts/eval_teleop.py     # 24 teleop checks      (docs/teleop_eval.md)
```

Or, without the helper scripts: `python -m mujoco.viewer --mjcf=mujoco/scene.xml`.

Use it from Python:

```python
import mujoco
m = mujoco.MjModel.from_xml_path("mujoco/scene.xml")
d = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
d.ctrl[:] = [0, 0, 0, 0, 0, 2.6]          # 5 arm joints [rad] + gripper servo [rad]: half open
for _ in range(1000):
    mujoco.mj_step(m, d)
renderer = mujoco.Renderer(m, 480, 640)   # 640x480, like the Crab right_arm_camera stream
renderer.update_scene(d, camera="wrist_cam")
rgb = renderer.render()
```

## Files

```
mujoco/
  so101_parallel_gripper.xml   robot (generated; include it in your own scenes)
  scene.xml                    robot + floor + lights + 'overview' camera
  scene_pick.xml               scene.xml + cube (40 mm, 50 g), cylinder (Ø30x80, 60 g), ball (Ø60, 30 g)
  assets/so101/                official SO-101 meshes
  assets/gripper/              gripper, camera and finger meshes (CAD frame, metres) + collision/ pieces
  model_info.json              key numbers of the generated model
cad/
  assembly/so101_parallel_gripper_camera.step   complete robot, home pose, named + coloured parts (mm)
  assembly/so101_parallel_gripper_camera.glb    same pose as a coloured mesh (opens in any glTF viewer)
  robonine_parallel_gripper/   original Robonine STEP assembly + printable STLs (incl. camera holder/spacer)
  custom_fingers/              our fingers, as exported from the hermesbot URDF (hermesbot wrist frame)
  so101_arm/step/              SO-101 printed parts + STS3215 servo (STEP)
  so101_arm/mjcf_reference/    unmodified official SO-101 MJCF used as the template
scripts/
  build_model.py               regenerates the MJCF, meshes, collision pieces and docs/materials.md from cad/
  verify_model.py              automated verification (kinematics, collisions, actuation, grasping)
  export_cad_assembly.py       writes cad/assembly/* in the pose of a keyframe
  teleop.py                    keyboard or real-arm teleoperation, optional recording
  collect_data.py              automatic (scripted) data collection
  check_dataset.py             validate / summarise a recorded LeRobot or ROS 2 dataset
  eval_teleop.py               teleoperation smoothness / accuracy evaluation
  demo_pick.py, view.py, render_images.py
so101_sim/                     Python package
  teleop.py                    smooth TCP controller (resolved-rate IK, soft limits)
  app.py                       teleop window (GLFW): keyboard / real-arm input, HUD, recording keys
  real_arm.py                  LeRobot SO-101 reader, real->sim mapping, smoothing
  recording/                   cameras + resolution presets, LeRobot writer, ROS 2 bag writer
  scripted.py, scene.py, utils.py  scripted expert, scene randomisation, IK / helpers
tests/                         pytest suite (model, teleop, recording, GUI)
docs/
  TELEOP.md, DATA_COLLECTION.md, SETUP_LINUX.md
  verification.md, teleop_eval.md, materials.md, images/
```

## Model reference

### Joints and actuators

| Actuator / joint | Range | Unit | Notes |
|---|---|---|---|
| `shoulder_pan` | ±1.920 | rad | official SO-101 limits and zero ("new calibration": 0 = middle of range) |
| `shoulder_lift` | ±1.745 | rad | |
| `elbow_flex` | ±1.690 | rad | |
| `wrist_flex` | ±1.658 | rad | |
| `wrist_roll` | −2.744 … 2.841 | rad | at 0 the camera is on top and the fingers open horizontally when the gripper is level |
| `gripper` | 0 … 5.2322 | rad | **servo angle**; 0 = pads touching, 5.2322 = fully open (75.3 mm between pads) |
| `left_finger`, `right_finger` | 0 … 37.7 | mm | passive; coupled to the servo, `finger = 7.2 mm/rad × gripper` |

All six actuators are MuJoCo `position` servos using the official STS3215 parameters
(`kp = 998.22`, `kv = 2.731`, joint `damping = 0.6`, `armature = 0.028`, `frictionloss = 0.052`).
`qpos` has 8 entries: the 5 arm joints, `gripper`, `left_finger`, `right_finger`.

**Gripper.** The drive is an STS3215 turning an 18-tooth, module 0.8 pinion (pitch radius 7.2 mm) that
pushes both racks. In the model, `gripper` is the servo's rotation and the two fingers follow it through
`<equality><joint>` constraints. The coupling error stays below 0.06 mm in all tests, and the two fingers
stay symmetric to within 2 µm during the gripper sweep.
- **Opening (pad to pad):** 14.4 mm per rad of servo rotation.
- **Torque limit:** `forcerange = ±1.47 Nm`, i.e. the 50 % *Max Torque Limit* (500) from Robonine's
  assembly guide. That gives **≈ 102 N squeeze per finger** (measured; Robonine rates the gripper at
  120 N) and a full close in **2.3 s** (17 mm/s per finger; spec: 14 mm/s).
- **LeRobot range:** if your calibrated gripper value runs from 0 (closed) to 100 (open), the matching
  command is `ctrl = value / 100 × 5.2322`.

**Camera.** `wrist_cam` sits at the front of the M12 lens and looks along the optical axis, which is
tilted 30° towards the fingers by the holder. Its intrinsics are an IMX335 sensor
(2592 × 1944 px, 5.18 × 3.89 mm) behind a 3.6 mm lens, i.e. 71° × 57° field of view. Render it at
640 × 480 to match the Crab `observation.images.right_arm_camera` stream. If your lens differs,
change `CAM_FOCAL` in `scripts/build_model.py`.

**Sites, sensors and keyframes.**
- **Sites:** `gripperframe` is the TCP between the pads, with the same axis convention as the official
  SO-101 site (x = approach direction, z = towards the camera). `left_pad` / `right_pad` mark the pad
  surfaces.
- **Sensors:** `left_pad_force` and `right_pad_force` are `touch` sensors over the fingertip pads.
- **Keyframes:** `home` (arm at zero, gripper open), `closed`, `ready` (gripper pointing down), and `teleop`
  (central start pose for teleoperation and data collection: TCP at (0.24, 0, 0.10) m, pitched 60°).

**Physics options:** `timestep = 2 ms`, `implicitfast` integrator, elliptic friction cones,
`impratio = 10`. Collision geometry is CoACD convex decomposition of the frame, holder and finger bodies,
exact convex hulls of the (slightly tilted) fingertip pads, capsules for the rods, and the official arm
meshes. Fingertip pads use `condim = 4`, friction 1.0 and stiff contact parameters (≈ 0.2 mm
penetration at 100 N on a flat object).

### Materials and mass

Every link's mass, centre of mass and inertia tensor is integrated from the CAD geometry
(full table: [`docs/materials.md`](docs/materials.md)).

| Part class | Assumption |
|---|---|
| All 3D-printed parts (arm, gripper frame, camera holder and spacer, gear, custom fingers) | **black Bambu PLA Basic**, **25 % infill**, 0.8 mm solid skin (2 perimeters at 0.4 mm), ρ = 1240 kg/m³ (Bambu datasheet, ISO 1183) |
| Feetech STS3215 servos (6) | **55 g** each (datasheet) |
| IMX335 5 MP camera board with M12 lens, no cable | **15 g** (estimate: no datasheet net weight exists for the 32×32 board; 12–20 g is the plausible range) |
| The two metal parts: guide rods Ø6 × 125 mm | aluminium 6061 tube 6 × 1 mm, per Robonine's spec (5.3 g each). For solid steel rods set `ROD_DENSITY`/`ROD_ID` in `build_model.py` |
| Bearings, screws, nuts | steel, CAD volumes |

Result: **562 g** moving mass, of which **158 g** is the gripper assembly (camera, holder and fingers
included; Robonine quotes 170 g for their stock build).

## Verification

`python scripts/verify_model.py` runs 30 checks and exits non-zero if any fails. All pass with
MuJoCo 3.3.7 and 4.1.0 ([full report](docs/verification.md)). Highlights:

| Check | Result |
|---|---|
| Mount vs Robonine's dimensional drawing (wrist-flex axis → stock fingertip) | 191.7 mm vs 192 mm |
| Stroke | 75.3 mm open, 0.0 mm closed |
| Collisions in keyframes / permanently overlapping collision geometry | none / none |
| Holding against gravity (`home`, `ready`) | 0.7 / 0.5 mrad sag, no drift or oscillation |
| Smooth min-jerk tracking of every joint over large ranges | ≤ 6.3 mrad lag, no high-frequency content (< 0.1 %), no solver warnings |
| Gripper open → close → open at rated speed | 3 mrad max error, coupling error < 20 µm |
| 30 s random multi-joint motion | stable, no warnings, coupling error < 60 µm |
| Pick and lift of a cube, a cylinder and a ball | all lifted 120 mm, < 0.3 mm slip, 102 N per pad, touch sensors equal to the contact solver's force |

<p align="center"><img src="docs/images/verify_tracking.png" width="80%" alt="Per-joint tracking"></p>

`python scripts/eval_teleop.py` runs 24 teleoperation checks ([report](docs/teleop_eval.md)):
* straight keyboard moves deviate less than 0.01 mm from the line, with 0.000° pitch drift;
* the arm stops smoothly at every joint limit, at the floor and at full extension, and reverses within 0.3 s;
* 120 s of random key mashing produces no jumps;
* a teleoperated pick succeeds;
* real-arm mirroring has about 55 ms latency and 0.2° error beyond it.

`python -m pytest` also writes and reads back LeRobot (with LeRobot 0.4.3 itself) and ROS 2 datasets.

**Behaviour to be aware of**
- **Step commands overshoot.** A 0.3 rad step overshoots by 17–40 % and settles in < 0.35 s. This is
  inherited from the official SO-101 STS3215 actuator parameters: the unmodified official model shows
  16–34 % in the same test. Commands interpolated at the policy rate (as LeRobot does) track without
  overshoot.
- **Gripper speed is torque-limited.** Commands faster than ≈ 17 mm/s per finger saturate the 1.47 Nm
  limit, as on the real servo.
- **Top-down reach is limited.** With the long parallel gripper (180 mm from wrist-flex axis to TCP) and
  the ±95° wrist-flex limit, a vertical top-down grasp only reaches TCP heights of about 0–60 mm, at
  0.12–0.28 m from the base. Higher targets need a tilted gripper.

## How the model was derived

1. **Gripper and camera geometry.** All parts are read from Robonine's STEP assembly with OpenCascade,
   keeping their assembled positions. The CAD frame has its origin on the drive-gear axis, z along the
   approach direction, and x along the finger travel.
2. **Mount on the wrist.** The camera holder's horn boss (Ø21.8 mm, four Ø3.2 holes on a Ø14 circle)
   is coaxial with the drive gear, and its seating face is at z = −52 mm. That face is placed on the
   wrist-roll horn face of the official SO-101 `gripper` body (z = 0, where the original jaw seats).
   The resulting distance from wrist-flex axis to fingertip matches Robonine's drawing (191.7 vs 192 mm).
3. **Clocking.** The rotation of the gripper about the wrist-roll axis is set so that at
   `wrist_roll = 0` the camera points up and the fingers open horizontally, as in Robonine's drawing and
   renders. To clock it differently, change the `quat` of the `parallel_gripper` body (or `MOUNT_QUAT`
   in the build script).
4. **Custom fingers.** The hermesbot wrist mesh was registered to the Robonine main frame by ICP
   (median residual 0.03 mm), which gives `p_H = (z_A + 52 mm, x_A, y_A)`. The fingers are placed in the
   clamp slots with that transform. Their racks engage the pinion on the opposite sides from Robonine's
   racks, so positive servo rotation (axis −z) opens the gripper.
5. **Stroke.** The servo's zero is where the pads touch. Its range of 37.67 mm per finger divided by the
   7.2 mm pitch radius gives the 5.2322 rad gripper range.

To regenerate everything after changing CAD or parameters:

```bash
pip install -e ".[build]"
python scripts/build_model.py            # ~1 min (CoACD); --skip-collision reuses collision pieces
python scripts/verify_model.py
python scripts/export_cad_assembly.py    # STEP + GLB of the full robot
python scripts/render_images.py && python scripts/demo_pick.py --record docs/images/pick_demo.gif --fps 10 --size 480x360
```

## Compatibility

- **Python ≥ 3.10**, **MuJoCo ≥ 3.3** for all scenes and scripts (tested: Python 3.10 + MuJoCo 3.17,
  Python 3.12 + MuJoCo 3.3.7 + LeRobot 0.4.3, Python 3.12 + MuJoCo 4.1).
- `so101_parallel_gripper.xml` and `scene.xml` on their own also load in 3.1.6 and 3.2.7. Those versions
  reject the robot keyframes in scenes that add free bodies.
- MuJoCo 3.3 and 4.x fill free-body poses differently when resetting to these keyframes. Use
  `so101_sim.utils.reset_to_keyframe()` to get the same behaviour on both.

## Citation

If you use this model, please cite HapticVLA:

```bibtex
@inproceedings{gubernatorov2026hapticvla,
  title     = {HapticVLA: Contact-Rich Manipulation via Vision-Language-Action Model without Inference-Time Tactile Sensing},
  author    = {Gubernatorov, Konstantin and Sannikov, Mikhail and Mikhalchuk, Ilya and Kuznetsov, Egor and Artemov, Makar and Oluwatobi, Ogunwoye Faith and Fernando, Marcelino Julio and Asanov, Artem and Guo, Ziang and Tsetserukou, Dzmitry},
  booktitle = {2026 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
  pages     = {7111--7118},
  year      = {2026},
  doi       = {10.1109/IROS61738.2026.11777360}
}
```

## Credits and licences

Original work in this repository is licensed under the **Apache License 2.0** ([`LICENSE`](LICENSE)). That covers
the model integration, the custom fingers, the `so101_sim` package, the scripts and the documentation.

The SO-101 arm (meshes, STEP, reference MJCF, actuator parameters) is by
[TheRobotStudio](https://github.com/TheRobotStudio/SO-ARM100) (Apache-2.0). The parallel gripper,
camera holder, camera spacer and the camera/servo CAD are by [Robonine](https://robonine.com)
(CERN-OHL-P-2.0; documentation CC BY 4.0). Third-party files keep their licences: see
[`NOTICE.md`](NOTICE.md) and [`LICENSES/`](LICENSES/).
