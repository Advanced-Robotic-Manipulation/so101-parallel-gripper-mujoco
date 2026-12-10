"""Interactive teleoperation window: keyboard TCP control or real-arm mirroring, with optional recording.

Rendering and keyboard input use GLFW directly (held keys are polled every frame, which is what makes the
keyboard control smooth). Works on X11 and Wayland; needs a display (for headless data collection use
scripts/collect_data.py).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import glfw
import mujoco
import numpy as np

from .real_arm import Real2SimMap, RealArmMirror
from .recording import Recorder, RecordingConfig
from .recording.cameras import CameraRig
from .scene import object_on_target, randomize_scene
from .teleop import TcpTeleopController, TeleopCommand
from .utils import ARM_JOINTS, gripper_opening, reset_to_keyframe

K = glfw
HELD = {  # key: (channel, index/sign)
    K.KEY_W: ("lin", 0, 1), K.KEY_S: ("lin", 0, -1), K.KEY_A: ("lin", 1, 1), K.KEY_D: ("lin", 1, -1),
    K.KEY_R: ("lin", 2, 1), K.KEY_F: ("lin", 2, -1), K.KEY_DOWN: ("pitch", 0, 1), K.KEY_UP: ("pitch", 0, -1),
    K.KEY_RIGHT: ("roll", 0, 1), K.KEY_LEFT: ("roll", 0, -1), K.KEY_E: ("grip", 0, 1), K.KEY_Q: ("grip", 0, -1),
}
HELP_KEYBOARD = [
    ("W / S", "TCP forward / back  (tool frame: along the approach axis)"),
    ("A / D", "TCP left / right"),
    ("R / F", "TCP up / down"),
    ("Down / Up", "tilt the gripper down / up (pitch)"),
    ("Right / Left", "roll the gripper clockwise / counter-clockwise"),
    ("E / Q (hold)", "open / close the gripper"),
    ("Space", "toggle gripper fully open / closed"),
    ("Shift (hold)", "fine motion (30 % speed)"),
    ("[ / ]", "slower / faster"),
    ("T", "world frame <-> tool frame"),
    ("H", "smooth return to the start pose"),
]
HELP_COMMON = [
    ("Enter", "start recording / save episode (then the scene resets)"),
    ("Backspace", "discard the episode and reset"),
    ("X", "reset / re-randomise the scene"),
    ("V", "main view: free / overview / wrist camera"),
    ("mouse", "left drag rotate, right drag move, wheel zoom"),
    ("F1", "show / hide this help"),
    ("Esc", "quit (an unsaved episode is discarded)"),
]


@dataclass
class KeyScript:
    """For automated tests: per-frame held keys and key presses instead of the real keyboard."""
    held: callable          # frame -> set of glfw key codes
    pressed: callable       # frame -> list of glfw key codes


class TeleopApp:
    def __init__(self, model, data, mode: str = "keyboard", rec_cfg: RecordingConfig | None = None,
                 reader=None, mapping: Real2SimMap | None = None, map_path=None, calibrate_sim: bool = False,
                 randomize: bool = True, seed: int = 0, size=(1400, 900), visible: bool = True,
                 start_key: str = "teleop", realtime: bool = True):
        self.m, self.d, self.mode = model, data, mode
        self.rng = np.random.default_rng(seed)
        self.randomize = randomize and mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cube") >= 0
        self.start_key, self.realtime = start_key, realtime
        self.help, self.view, self.speed, self.tool_frame = True, 0, 1.0, False
        self.quit = False
        self.msg, self.msg_t = "", 0.0
        # --- window + GL context (the offscreen buffer must fit the recording cameras)
        if not glfw.init():
            raise RuntimeError("GLFW init failed - is a display available? (headless: use scripts/collect_data.py)")
        glfw.window_hint(glfw.SAMPLES, 4)
        glfw.window_hint(glfw.VISIBLE, glfw.TRUE if visible else glfw.FALSE)
        self.win = glfw.create_window(size[0], size[1], "SO-101 parallel gripper - teleop", None, None)
        if not self.win:
            glfw.terminate()
            raise RuntimeError("could not create a window")
        glfw.make_context_current(self.win)
        glfw.swap_interval(1)
        if rec_cfg and rec_cfg.cameras:
            ow, oh = CameraRig.required_offscreen(model, rec_cfg.cameras)
            model.vis.global_.offwidth = max(model.vis.global_.offwidth, ow)
            model.vis.global_.offheight = max(model.vis.global_.offheight, oh)
        self.ctx = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
        self.scn = mujoco.MjvScene(model, maxgeom=10000)
        self.opt, self.pert = mujoco.MjvOption(), mujoco.MjvPerturb()
        self.cam = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(model, self.cam)
        self.cam.lookat[:], self.cam.distance, self.cam.azimuth, self.cam.elevation = [0.15, 0.02, 0.1], 0.75, 205, -28
        self.fixed = mujoco.MjvCamera()
        self.fixed.type = mujoco.mjtCamera.mjCAMERA_FIXED
        self.cam_ids = {n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, n) for n in ("overview", "wrist_cam")}
        self._mouse = {"l": False, "r": False, "x": 0.0, "y": 0.0}
        glfw.set_key_callback(self.win, self._on_key)
        glfw.set_mouse_button_callback(self.win, self._on_button)
        glfw.set_cursor_pos_callback(self.win, self._on_cursor)
        glfw.set_scroll_callback(self.win, self._on_scroll)
        self._presses = []
        # --- scene + input source
        self.reset_scene(robot=True)
        self.ctrl_kb = TcpTeleopController(model) if mode == "keyboard" else None
        if self.ctrl_kb:
            self.ctrl_kb.reset_from_qpos(data.qpos)
            self.base_speed = (self.ctrl_kb.cfg.lin_speed, self.ctrl_kb.cfg.ang_speed)
        self.reader, self.map, self.map_path = reader, mapping or Real2SimMap(), map_path
        self.mirror = None
        if mode == "real":
            self.mirror = RealArmMirror(model, reader, self.map, data.ctrl.copy())
        self.calib_step = 0 if calibrate_sim else None
        self.rec = Recorder(model, data, rec_cfg, context=self.ctx, teleop=(mode == "keyboard")) if rec_cfg else None
        self.last_save = None

    # ------------------------------------------------------------------ callbacks
    def _on_key(self, win, key, scancode, action, mods):
        if action == glfw.PRESS:
            self._presses.append(key)

    def _on_button(self, win, button, action, mods):
        down = action == glfw.PRESS
        if button == glfw.MOUSE_BUTTON_LEFT:
            self._mouse["l"] = down
        elif button == glfw.MOUSE_BUTTON_RIGHT:
            self._mouse["r"] = down
        self._mouse["x"], self._mouse["y"] = glfw.get_cursor_pos(win)

    def _on_cursor(self, win, x, y):
        dx, dy = x - self._mouse["x"], y - self._mouse["y"]
        self._mouse["x"], self._mouse["y"] = x, y
        if self.view != 0 or not (self._mouse["l"] or self._mouse["r"]):
            return
        _, h = glfw.get_window_size(win)
        act = mujoco.mjtMouse.mjMOUSE_ROTATE_V if self._mouse["l"] else mujoco.mjtMouse.mjMOUSE_MOVE_V
        mujoco.mjv_moveCamera(self.m, act, dx / h, dy / h, self.scn, self.cam)

    def _on_scroll(self, win, xoff, yoff):
        if self.view == 0:
            mujoco.mjv_moveCamera(self.m, mujoco.mjtMouse.mjMOUSE_ZOOM, 0, -0.05 * yoff, self.scn, self.cam)

    # ------------------------------------------------------------------ scene / episodes
    def reset_scene(self, robot: bool):
        if robot:
            reset_to_keyframe(self.m, self.d, self.start_key)
        if self.randomize:
            randomize_scene(self.m, self.d, self.rng)
        mujoco.mj_forward(self.m, self.d)
        if robot and getattr(self, "ctrl_kb", None):
            self.ctrl_kb.reset_from_qpos(self.d.qpos)

    def _note(self, text):
        self.msg, self.msg_t = text, time.perf_counter()
        print(text)

    def _end_episode(self, save: bool):
        if not self.rec or not self.rec.recording:
            return
        if save:
            self._note("saving episode ...")
            self._draw()                                   # show the message while the writer works
            success = object_on_target(self.m, self.d) if self.randomize else None
            meta = self.rec.save_episode(success=success)
            self._note(f"episode {self.rec.num_episodes - 1} saved: {meta['frames']} frames, "
                       f"{meta['duration_s']:.1f} s, on target: {success}")
        else:
            self.rec.discard_episode()
            self._note("episode discarded")
        self.reset_scene(robot=(self.mode == "keyboard"))
        self._rebase = True

    def _handle_press(self, key):
        if self.calib_step is not None:
            return self._calib_press(key)
        if key == glfw.KEY_ESCAPE:
            self.quit = True
        elif key in (glfw.KEY_ENTER, glfw.KEY_KP_ENTER):
            if not self.rec:
                self._note("not recording: start teleop.py with --format and --out to record")
            elif self.rec.recording:
                self._end_episode(save=True)
            else:
                self.rec.start_episode()
                self._note(f"recording episode {self.rec.num_episodes} ...")
        elif key == glfw.KEY_BACKSPACE:
            self._end_episode(save=False)
        elif key == glfw.KEY_X:
            if self.rec and self.rec.recording:
                self.rec.discard_episode()
            self.reset_scene(robot=(self.mode == "keyboard"))
        elif key == glfw.KEY_V:
            self.view = (self.view + 1) % 3
        elif key == glfw.KEY_F1:
            self.help = not self.help
        elif self.ctrl_kb:
            if key == glfw.KEY_SPACE:
                self.ctrl_kb.toggle_gripper()
            elif key == glfw.KEY_H:
                self.ctrl_kb.go_home()
            elif key == glfw.KEY_T:
                self.tool_frame = not self.tool_frame
            elif key in (glfw.KEY_LEFT_BRACKET, glfw.KEY_RIGHT_BRACKET):
                self.speed = float(np.clip(self.speed * (0.7 if key == glfw.KEY_LEFT_BRACKET else 1 / 0.7), 0.2, 2.0))
                c = self.ctrl_kb.cfg
                c.lin_speed, c.ang_speed = self.base_speed[0] * self.speed, self.base_speed[1] * self.speed

    # ------------------------------------------------------------------ real-arm sim calibration
    CALIB_TEXT = [
        "Put the REAL arm in the pose shown here (all joints 0 = LeRobot middle pose), then press Enter",
        "Close the REAL gripper completely, then press Enter",
        "Open the REAL gripper completely, then press Enter",
        "Move the real arm: the sim follows. Wrong direction? press 1-5 to flip that joint. Enter = save, Esc = cancel",
    ]

    def _calib_press(self, key):
        reading, _ = self.reader.latest()
        if key == glfw.KEY_ESCAPE:
            self._note("sim calibration cancelled")
            self.calib_step = None
            return
        if reading is None:
            self._note("no data from the real arm yet")
            return
        if self.calib_step == 3 and glfw.KEY_1 <= key <= glfw.KEY_5:
            j = key - glfw.KEY_1
            self.map.sign[j] *= -1
            self._note(f"{ARM_JOINTS[j]} direction flipped (sign {self.map.sign[j]:+.0f})")
            return
        if key not in (glfw.KEY_ENTER, glfw.KEY_KP_ENTER):
            return
        if self.calib_step == 0:
            self.map.offset_deg = [float(reading[f"{j}.pos"]) for j in ARM_JOINTS]
        elif self.calib_step == 1:
            self.map.grip_closed = float(reading["gripper.pos"])
        elif self.calib_step == 2:
            self.map.grip_open = float(reading["gripper.pos"])
            if abs(self.map.grip_open - self.map.grip_closed) < 5:
                self._note("gripper open/closed readings are almost equal - repeat the closed/open steps")
                self.calib_step = 1
                return
        elif self.calib_step == 3:
            self.map.calibrated = True
            if self.map_path:
                self.map.save(self.map_path)
                self._note(f"sim calibration saved to {self.map_path}")
            self.calib_step = None
            return
        self.calib_step += 1

    # ------------------------------------------------------------------ control
    def _command(self, held) -> TeleopCommand:
        c = TeleopCommand(fine=glfw.KEY_LEFT_SHIFT in held or glfw.KEY_RIGHT_SHIFT in held, tool_frame=self.tool_frame)
        for key in held:
            if key in HELD:
                ch, i, sgn = HELD[key]
                if ch == "lin":
                    c.lin[i] += sgn
                else:
                    setattr(c, ch, getattr(c, ch) + sgn)
        return c

    def _control(self, held, dt):
        if self.mode == "keyboard":
            ctrl = self.ctrl_kb.step(self._command(held), dt, q_meas=self.d.qpos)
            twist = np.r_[self.ctrl_kb.v[:3], self.ctrl_kb.v[3] * self.ctrl_kb.kaxis] if self.rec else None
            return ctrl, twist
        if self.calib_step in (0, 1, 2):                 # hold the sim in the reference pose
            ref = np.zeros(6)
            ref[5] = 0.5 * self.mirror.g_max
            self.mirror.f.x[:] = ref
            self.mirror.f.v[:] = 0
            return ref, None
        return self.mirror.step(dt), None

    # ------------------------------------------------------------------ main loop
    def run(self, max_frames: int | None = None, script: KeyScript | None = None, sim_dt_per_frame: float = 1 / 60):
        frame = 0
        wall0, sim0 = time.perf_counter(), self.d.time
        self._rebase = False
        dt = self.m.opt.timestep
        try:
            while not glfw.window_should_close(self.win) and not self.quit:
                glfw.poll_events()
                presses, self._presses = self._presses, []
                if script:
                    presses += script.pressed(frame)
                    held = script.held(frame)
                else:
                    held = {k for k in list(HELD) + [glfw.KEY_LEFT_SHIFT, glfw.KEY_RIGHT_SHIFT]
                            if glfw.get_key(self.win, k) == glfw.PRESS}
                for key in presses:
                    self._handle_press(key)
                if self._rebase:
                    wall0, sim0, self._rebase = time.perf_counter(), self.d.time, False
                if self.realtime and script is None:
                    target = sim0 + (time.perf_counter() - wall0)
                else:
                    target = self.d.time + sim_dt_per_frame
                n = 0
                while self.d.time < target - 0.5 * dt and n < int(0.05 / dt):
                    ctrl, twist = self._control(held, dt)
                    if self.rec:
                        self.rec.step(ctrl, teleop_twist=twist)
                    self.d.ctrl[:] = ctrl
                    mujoco.mj_step(self.m, self.d)
                    n += 1
                if n == int(0.05 / dt):                     # computer too slow: run slower than real time
                    wall0, sim0 = time.perf_counter(), self.d.time
                self._draw()
                frame += 1
                if max_frames is not None and frame >= max_frames:
                    break
        finally:
            self.close()

    # ------------------------------------------------------------------ drawing
    def _status_lines(self):
        L, R = [], []
        L.append("mode"), R.append({"keyboard": "keyboard TCP control", "real": "real SO-101 mirror"}[self.mode])
        if self.mode == "keyboard":
            c = self.ctrl_kb
            p, pitch, _ = c.tcp_pose()
            L += ["TCP [mm]", "pitch", "frame / speed"]
            R += [f"{p[0]*1e3:6.0f} {p[1]*1e3:6.0f} {p[2]*1e3:6.0f}", f"{math.degrees(pitch):5.1f} deg",
                  f"{'tool' if self.tool_frame else 'world'} / x{self.speed:.2f}"]
            if c.status:
                L.append("limit"), R.append(c.status)
        else:
            reading, age = self.reader.latest()
            L += ["real arm", "reads / errors"]
            R += [self.mirror.status if self.calib_step is None else "sim calibration",
                  f"{self.reader.reads} / {self.reader.errors}"]
            if not self.map.calibrated:
                L.append("mapping"), R.append("DEFAULT (run --calibrate-sim)")
            if reading is not None and self.calib_step is not None:
                L.append("reading [deg]"), R.append(" ".join(f"{reading[f'{j}.pos']:6.1f}" for j in ARM_JOINTS)
                                                     + f"  g {reading['gripper.pos']:5.1f}")
                L.append("signs"), R.append(" ".join(f"{s:+.0f}" for s in self.map.sign))
        L.append("gripper"), R.append(f"{gripper_opening(self.m, self.d)*1e3:5.1f} mm")
        if self.rec:
            if self.rec.recording:
                L.append("REC"), R.append(f"episode {self.rec.num_episodes}  {self.rec.frames} frames  "
                                          f"{self.rec.frames / self.rec.cfg.fps:5.1f} s")
            else:
                L.append("dataset"), R.append(f"{self.rec.num_episodes} episodes - Enter to record")
        if self.msg and time.perf_counter() - self.msg_t < 4:
            L.append(""), R.append(self.msg)
        return "\n".join(L), "\n".join(R)

    def _draw(self):
        w, h = glfw.get_framebuffer_size(self.win)
        vp = mujoco.MjrRect(0, 0, w, h)
        if self.view == 0:
            cam = self.cam
        else:
            self.fixed.fixedcamid = self.cam_ids["overview" if self.view == 1 else "wrist_cam"]
            cam = self.fixed
        mujoco.mjv_updateScene(self.m, self.d, self.opt, self.pert, cam, mujoco.mjtCatBit.mjCAT_ALL, self.scn)
        mujoco.mjr_render(vp, self.scn, self.ctx)
        if self.view != 2:
            iw = int(w * 0.27)
            ih = int(iw * 3 / 4)
            rect = mujoco.MjrRect(w - iw - 12, 12, iw, ih)
            self.fixed.fixedcamid = self.cam_ids["wrist_cam"]
            mujoco.mjv_updateScene(self.m, self.d, self.opt, None, self.fixed, mujoco.mjtCatBit.mjCAT_ALL, self.scn)
            mujoco.mjr_render(rect, self.scn, self.ctx)
            mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT, rect, "wrist_cam", "", self.ctx)
        left, right = self._status_lines()
        mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT, vp, left, right, self.ctx)
        if self.calib_step is not None:
            mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_BIG, mujoco.mjtGridPos.mjGRID_TOP, vp,
                               f"SIM CALIBRATION {self.calib_step + 1}/4", self.CALIB_TEXT[self.calib_step], self.ctx)
        elif self.help:
            rows = (HELP_KEYBOARD if self.mode == "keyboard" else []) + HELP_COMMON
            mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, vp,
                               "\n".join(r[0] for r in rows), "\n".join(r[1] for r in rows), self.ctx)
        glfw.swap_buffers(self.win)

    def close(self):
        if self.rec:
            if self.rec.recording:
                self.rec.discard_episode()
                print("unsaved episode discarded")
            self.rec.close()
            print(f"dataset closed: {self.rec.num_episodes} episodes in {self.rec.cfg.out}")
            self.rec = None
        if self.reader:
            self.reader.close()
            self.reader = None
        if self.win:
            glfw.destroy_window(self.win)
            self.win = None
            glfw.terminate()
