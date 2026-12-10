"""Camera presets and an RGB rig that renders any MuJoCo camera at a requested resolution.

Cameras defined by real sensor intrinsics (``sensorsize``/``focal``, e.g. the IMX335 ``wrist_cam``) are
always rendered at their native aspect ratio and centre-cropped to the requested aspect, like the crop
modes of a real sensor. MuJoCo would otherwise stretch the image. Cameras defined by ``fovy`` render
natively at any aspect ratio.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

import mujoco
import numpy as np

RESOLUTION_PRESETS: dict[str, tuple[int, int]] = {
    "224": (224, 224),      # square, common ViT/ResNet input
    "256": (256, 256),      # square, SmolVLA input
    "qvga": (320, 240),
    "vga": (640, 480),      # LeRobot / Crab default
    "svga": (800, 600),
    "xga": (1024, 768),
    "hd": (1280, 720),      # 720p
    "fhd": (1920, 1080),    # 1080p
    "5mp": (2592, 1944),    # full IMX335 sensor
}


def parse_resolution(s: str) -> tuple[int, int]:
    s = s.strip().lower()
    if s in RESOLUTION_PRESETS:
        return RESOLUTION_PRESETS[s]
    m_ = re.fullmatch(r"(\d+)x(\d+)", s)
    if not m_:
        raise ValueError(f"unknown resolution '{s}'; use one of {', '.join(RESOLUTION_PRESETS)} or WxH")
    return int(m_.group(1)), int(m_.group(2))


@dataclass
class CameraSpec:
    mj_name: str          # camera name in the MJCF
    key: str              # name used in the dataset (observation.images.<key>, ROS topic namespace)
    width: int
    height: int


def parse_cameras(spec: str, default_res: str) -> list[CameraSpec]:
    """``"wrist_cam:wrist@vga,overview:front"`` -> list of CameraSpec. Key and resolution are optional."""
    out = []
    for item in [x.strip() for x in spec.split(",") if x.strip()]:
        res = default_res
        if "@" in item:
            item, res = item.split("@", 1)
        name, key = (item.split(":", 1) + [None])[:2]
        w, h = parse_resolution(res)
        out.append(CameraSpec(name, key or name.replace("_cam", ""), w, h))
    return out


class CameraRig:
    """Render a list of cameras. Uses its own offscreen renderers, or the GL context of an existing window."""

    def __init__(self, model: mujoco.MjModel, specs: list[CameraSpec], context: mujoco.MjrContext | None = None,
                 scene: mujoco.MjvScene | None = None):
        self.m, self.specs, self.ctx = model, specs, context
        self.plan = {}
        for s in specs:
            cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, s.mj_name)
            if cid < 0:
                names = [model.camera(i).name for i in range(model.ncam)]
                raise ValueError(f"camera '{s.mj_name}' not in model; available: {names}")
            self.plan[s.key] = (cid, *self._render_size(cid, s.width, s.height))
        need_w = max(p[1] for p in self.plan.values())
        need_h = max(p[2] for p in self.plan.values())
        if context is None:
            model.vis.global_.offwidth = max(model.vis.global_.offwidth, need_w)
            model.vis.global_.offheight = max(model.vis.global_.offheight, need_h)
            self._renderers = {}
        else:
            if need_w > context.offWidth or need_h > context.offHeight:
                raise ValueError(f"offscreen buffer {context.offWidth}x{context.offHeight} too small for {need_w}x{need_h}")
            self.scn = scene or mujoco.MjvScene(model, maxgeom=10000)
            self.opt = mujoco.MjvOption()
            self.cam = mujoco.MjvCamera()
            self.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED

    @staticmethod
    def required_offscreen(model, specs):
        rig_sizes = [CameraRig._render_size_static(model, mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, s.mj_name),
                                                   s.width, s.height) for s in specs]
        return max([r[0] for r in rig_sizes] + [1]), max([r[1] for r in rig_sizes] + [1])

    def _render_size(self, cid, w, h):
        return self._render_size_static(self.m, cid, w, h)

    @staticmethod
    def _render_size_static(m, cid, w, h):
        """(render_w, render_h, crop_x0, crop_y0) - native aspect for intrinsic cameras."""
        if m.cam_sensorsize[cid][0] <= 0:
            return w, h, 0, 0
        res = m.cam_resolution[cid]
        native = res[0] / res[1] if res[1] > 0 else m.cam_sensorsize[cid][0] / m.cam_sensorsize[cid][1]
        if abs(w / h - native) < 1e-3:
            return w, h, 0, 0
        if w / h > native:                     # wider than the sensor: crop top/bottom
            rh = int(math.ceil(w / native))
            return w, rh, 0, (rh - h) // 2
        rw = int(math.ceil(h * native))        # narrower: crop left/right
        return rw, h, (rw - w) // 2, 0

    def intrinsics(self, key: str) -> tuple[float, float, float, float]:
        """(fx, fy, cx, cy) in pixels of the *output* image (pinhole, no distortion)."""
        cid, rw, rh, x0, y0 = self.plan[key]
        m = self.m
        if m.cam_sensorsize[cid][0] > 0:
            fx = m.cam_intrinsic[cid][0] / m.cam_sensorsize[cid][0] * rw
            fy = m.cam_intrinsic[cid][1] / m.cam_sensorsize[cid][1] * rh
        else:
            fy = 0.5 * rh / math.tan(math.radians(m.cam_fovy[cid]) / 2)
            fx = fy
        return float(fx), float(fy), float(rw / 2 - x0), float(rh / 2 - y0)

    def render(self, data: mujoco.MjData) -> dict[str, np.ndarray]:
        out = {}
        for s in self.specs:
            cid, rw, rh, x0, y0 = self.plan[s.key]
            img = self._render_one(data, cid, rw, rh)
            out[s.key] = np.ascontiguousarray(img[y0:y0 + s.height, x0:x0 + s.width])
        return out

    def _render_one(self, data, cid, rw, rh):
        if self.ctx is None:
            r = self._renderers.get((rw, rh))
            if r is None:
                r = self._renderers[(rw, rh)] = mujoco.Renderer(self.m, rh, rw)
            r.update_scene(data, camera=cid)
            return r.render()
        self.cam.fixedcamid = cid
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self.ctx)
        rect = mujoco.MjrRect(0, 0, rw, rh)
        mujoco.mjv_updateScene(self.m, data, self.opt, None, self.cam, mujoco.mjtCatBit.mjCAT_ALL, self.scn)
        mujoco.mjr_render(rect, self.scn, self.ctx)
        buf = np.empty((rh, rw, 3), dtype=np.uint8)
        mujoco.mjr_readPixels(buf, None, rect, self.ctx)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_WINDOW, self.ctx)
        return buf[::-1]

    def close(self):
        for r in getattr(self, "_renderers", {}).values():
            r.close()
        self._renderers = {}
