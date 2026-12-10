#!/usr/bin/env python3
"""Build the MuJoCo model of the SO-101 arm with the Robonine parallel gripper,
custom fingers and the IMX335 5 MP wrist camera, directly from the CAD sources in ``cad/``.

Regenerates (never edit these by hand, edit this script and re-run it):
  mujoco/so101_parallel_gripper.xml        robot MJCF (included by the scene files)
  mujoco/assets/gripper/*.stl              visual meshes of the gripper, CAD frame, metres
  mujoco/assets/gripper/collision/*.stl    convex collision pieces (CoACD + exact pad hulls)
  docs/materials.md, mujoco/model_info.json  mass budget / material report

Usage:  python scripts/build_model.py [--skip-collision]
Requires: pip install -e ".[build]"   (mujoco trimesh numpy scipy cadquery-ocp coacd shapely mapbox_earcut)
"""
from __future__ import annotations

import argparse
import json
import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
CAD = ROOT / "cad"
MJ = ROOT / "mujoco"
GRIP_ASSETS = MJ / "assets" / "gripper"
SO101_ASSETS = MJ / "assets" / "so101"
STEP_FILE = CAD / "robonine_parallel_gripper" / "RB9.01.062.000 Gripper.STEP"
FINGER_DIR = CAD / "custom_fingers"
SO101_REF_XML = CAD / "so101_arm" / "mjcf_reference" / "so101_new_calib.xml"

# ----------------------------------------------------------------------------------------------
# Materials (SI units). Edit here, then re-run the script.
# ----------------------------------------------------------------------------------------------
PLA_DENSITY = 1240.0        # kg/m^3, Bambu PLA Basic (black), datasheet V2.0, ISO 1183
PLA_INFILL = 0.25           # 25 % infill for every 3D-printed part
PRINT_SHELL = 0.0008        # m, solid skin: 2 perimeters x 0.4 mm nozzle (= 4 top/bottom layers x 0.2 mm)
STEEL_DENSITY = 7850.0      # bearings, screws, nuts
ALU_DENSITY = 2700.0        # 6061 aluminium
POM_DENSITY = 1410.0        # servo horn (acetal)
STS3215_MASS = 0.055        # kg, Feetech STS3215 incl. horn (datasheet 55 g)
CAMERA_MASS = 0.015         # kg, IMX335 5 MP 32x32 UVC board + M12 lens, without cable (estimate)
# The two metal parts of the gripper: guide rods D6 x 125 mm.
# Robonine BOM/spec: "Aluminium/Carbon tubes D6x1x125mm". Set ROD_ID = 0 for solid rods and
# ROD_DENSITY = STEEL_DENSITY for steel rods.
ROD_DENSITY = ALU_DENSITY
ROD_OD, ROD_ID, ROD_LEN = 0.006, 0.004, 0.125

# ----------------------------------------------------------------------------------------------
# Geometry constants derived from the CAD (see README, "How the model was derived")
# ----------------------------------------------------------------------------------------------
PINION_PITCH_RADIUS = 0.0072      # spur gear m0.8, 18 teeth -> d = 14.4 mm
HORN_FACE_Z_CAD = -0.052          # camera-holder boss face that seats on the wrist-roll horn (CAD z, m)
# Mount: CAD frame (A) -> SO-101 'gripper' body frame (G).  x_G = y_A, y_G = x_A, z_G = -z_A.
# => camera on top and clamps opening horizontally when wrist_roll = 0 and the gripper is level.
MOUNT_QUAT = (0.0, math.sqrt(0.5), math.sqrt(0.5), 0.0)   # 180 deg about (1,1,0)/sqrt2
MOUNT_POS = (0.0, 0.0, HORN_FACE_Z_CAD)                    # = R * (0,0,+0.052)
# Custom fingers (cad/custom_fingers, hermesbot export).  hermesbot wrist frame H relates to the
# Robonine CAD frame A by  p_H = (z_A + 0.052, x_A, y_A)  (ICP-verified, median residual 0.03 mm).
FINGER_JOINT_ORIGINS_H = {"left": (0.0618, 0.06175, 0.0175), "right": (0.0618, -0.06325, -0.0175)}
FINGER_LIMIT_SLACK = 0.001       # finger slide limits never bind; the servo joint range sets the stroke
PAD_Z_MIN = 0.0533                # fingertip pad starts here (CAD z, m)
CAM_LENS_CENTER = (0.0, 0.05182, 0.00044)                # front of the M12 lens (CAD, m)
CAM_AXIS = (0.0, -0.5, math.sqrt(3) / 2)                 # optical axis (holder plate is tilted 30 deg)
# IMX335: 2592x1944 px, 2.0 um pitch -> 5.184 x 3.888 mm active area. Default lens: 3.6 mm M12.
CAM_SENSOR = (0.005184, 0.003888)
CAM_FOCAL = 0.0036
CAM_RES = (2592, 1944)


# ----------------------------------------------------------------------------------------------
# Mass properties
# ----------------------------------------------------------------------------------------------
@dataclass
class MassProps:
    m: float
    first: np.ndarray            # first moment  sum(m r)
    C: np.ndarray                # second moment sum(m r r^T) about the frame origin

    @staticmethod
    def zero():
        return MassProps(0.0, np.zeros(3), np.zeros((3, 3)))

    def __add__(self, o):
        return MassProps(self.m + o.m, self.first + o.first, self.C + o.C)

    @property
    def com(self):
        return self.first / self.m

    def inertia_com(self):
        c = self.com
        Cc = self.C - self.m * np.outer(c, c)
        return np.trace(Cc) * np.eye(3) - Cc

    def transformed(self, R, t):
        """Express in a parent frame: r' = R r + t."""
        first = R @ self.first + self.m * t
        C = R @ self.C @ R.T + np.outer(R @ self.first, t) + np.outer(t, R @ self.first) + self.m * np.outer(t, t)
        return MassProps(self.m, first, C)


def _volume_props(mesh: trimesh.Trimesh, density: float) -> MassProps:
    mp = trimesh.triangles.mass_properties(mesh.triangles, density=density)
    m, c, I = mp["mass"], np.asarray(mp["center_mass"]), np.asarray(mp["inertia"])
    Cc = 0.5 * np.trace(I) * np.eye(3) - I
    return MassProps(m, m * c, Cc + m * np.outer(c, c))


def _surface_props(mesh: trimesh.Trimesh, areal_density: float) -> MassProps:
    tri = mesh.triangles
    a = mesh.area_faces * areal_density
    s = tri.sum(axis=1)
    C = np.einsum("n,ni,nj->ij", a / 12.0, s, s) + np.einsum("n,nki,nkj->ij", a / 12.0, tri, tri)
    return MassProps(a.sum(), (a[:, None] * s / 3.0).sum(axis=0), C)


def printed_part(mesh: trimesh.Trimesh):
    """FDM part: solid skin of thickness PRINT_SHELL + PLA_INFILL in the core.
    m = rho * [f V + (1 - f) * min(A t, V)]; the skin mass is distributed over the surface."""
    V, A = abs(mesh.volume), mesh.area
    Vs = min(A * PRINT_SHELL, V)
    core = _volume_props(mesh, PLA_DENSITY * PLA_INFILL)
    skin = _surface_props(mesh, PLA_DENSITY * (1.0 - PLA_INFILL) * Vs / A)
    return core + skin, dict(volume_cm3=V * 1e6, area_cm2=A * 1e4, skin_fraction=Vs / V)


def fixed_mass(mesh: trimesh.Trimesh, mass: float) -> MassProps:
    """Uniform density over the convex hull, scaled to a known catalogue mass."""
    hull = mesh.convex_hull
    p = _volume_props(hull, 1.0)
    k = mass / p.m
    return MassProps(mass, p.first * k, p.C * k)


def solid(mesh: trimesh.Trimesh, density: float, hull=False) -> MassProps:
    return _volume_props(mesh.convex_hull if hull else mesh, density)


def tube_x(center, length, od, idia, density) -> MassProps:
    ro, ri = od / 2, idia / 2
    m = density * math.pi * (ro**2 - ri**2) * length
    Ixx = 0.5 * m * (ro**2 + ri**2)
    Iyy = m / 12.0 * (3 * (ro**2 + ri**2) + length**2)
    I = np.diag([Ixx, Iyy, Iyy])
    Cc = 0.5 * np.trace(I) * np.eye(3) - I
    c = np.asarray(center, float)
    return MassProps(m, m * c, Cc + m * np.outer(c, c))


def quat_to_mat(q):
    w, x, y, z = q
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def fmt(v, nd=6):
    return " ".join(f"{float(x):.{nd}g}" if abs(float(x)) > 1e-12 else "0" for x in np.ravel(v))


def inertial_elem(mp: MassProps):
    I = mp.inertia_com()
    return ET.Element("inertial", {
        "pos": fmt(mp.com), "mass": f"{mp.m:.6g}",
        "fullinertia": fmt([I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]])})


# ----------------------------------------------------------------------------------------------
# CAD extraction
# ----------------------------------------------------------------------------------------------
def extract_step_parts(step_path: Path, lin_defl=0.03, ang_defl=0.25):
    """Return a list of (product_name, trimesh in metres) for every leaf of the STEP assembly."""
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.collections import Sequence_TDF_Label
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPCAFControl import STEPCAFControl_Reader
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.TDataStd import TDataStd_Name
    from OCP.TDF import TDF_Label
    from OCP.TDocStd import TDocStd_Document
    from OCP.TopLoc import TopLoc_Location
    from OCP.XCAFDoc import XCAFDoc_DocumentTool

    def name(lab):
        a = TDataStd_Name()
        return a.Get().ToExtString() if lab.FindAttribute(TDataStd_Name.GetID_s(), a) else ""

    def to_trimesh(shape):
        import tempfile
        from OCP.StlAPI import StlAPI_Writer
        BRepMesh_IncrementalMesh(shape, lin_defl, False, ang_defl, True)
        with tempfile.TemporaryDirectory() as td:
            fn = str(Path(td) / "part.stl")
            w = StlAPI_Writer()
            w.ASCIIMode = False
            w.Write(shape, fn)
            m = trimesh.load(fn, process=True)
        m.apply_scale(1e-3)
        return m

    doc = TDocStd_Document(TCollection_ExtendedString("doc"))
    rd = STEPCAFControl_Reader()
    rd.SetNameMode(True)
    if rd.ReadFile(str(step_path)) != IFSelect_RetDone:
        raise RuntimeError(f"cannot read {step_path}")
    rd.Transfer(doc)
    st = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    out = []

    def walk(lab, loc):
        if st.IsAssembly_s(lab):
            cs = Sequence_TDF_Label()
            st.GetComponents_s(lab, cs)
            for i in range(1, cs.Length() + 1):
                c = cs.Value(i)
                ref = TDF_Label()
                st.GetReferredShape_s(c, ref)
                walk(ref, loc.Multiplied(st.GetLocation_s(c)))
        else:
            out.append((name(lab), to_trimesh(st.GetShape_s(lab).Moved(loc))))

    roots = Sequence_TDF_Label()
    st.GetFreeShapes(roots)
    for i in range(1, roots.Length() + 1):
        walk(roots.Value(i), TopLoc_Location())
    return out


def load_custom_finger(side: str) -> trimesh.Trimesh:
    """Custom finger (hermesbot export) expressed in the Robonine CAD frame, fully-open pose."""
    m = trimesh.load(FINGER_DIR / f"pg_finger_{side}_link.STL", process=True)
    v = m.vertices + np.asarray(FINGER_JOINT_ORIGINS_H[side])
    vA = np.c_[v[:, 1], v[:, 2], v[:, 0] + HORN_FACE_Z_CAD]   # cyclic permutation: handedness kept
    return trimesh.Trimesh(vA, m.faces, process=True)


def convex_pieces(mesh, threshold=0.05, max_hulls=16, seed=1):
    import coacd
    coacd.set_log_level("error")
    parts = coacd.run_coacd(coacd.Mesh(mesh.vertices, mesh.faces), threshold=threshold,
                            max_convex_hull=max_hulls, preprocess_resolution=60, resolution=2000, seed=seed)
    return [trimesh.Trimesh(v, f).convex_hull for v, f in parts]


# ----------------------------------------------------------------------------------------------
# Build
# ----------------------------------------------------------------------------------------------
@dataclass
class Report:
    rows: list = field(default_factory=list)      # (body, part, material, mass_g, note)

    def add(self, body, part, material, mp: MassProps, note=""):
        self.rows.append((body, part, material, mp.m * 1e3, note))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-collision", action="store_true", help="reuse existing collision meshes")
    args = ap.parse_args()
    GRIP_ASSETS.mkdir(parents=True, exist_ok=True)
    (GRIP_ASSETS / "collision").mkdir(exist_ok=True)
    rep = Report()

    # ---------------- 1. gripper parts from the Robonine STEP assembly ----------------
    print("reading STEP assembly ...")
    parts = extract_step_parts(STEP_FILE)

    def pick(pattern):
        found = [m for n, m in parts if re.search(pattern, n)]
        if not found:
            raise KeyError(pattern)
        return found

    holder = pick(r"Camera holder")[0]
    spacer = pick(r"Camera spacer")[0]
    camera = pick(r"IMX335")[0]
    frame = pick(r"Main frame")[0]
    servo = trimesh.util.concatenate([m for n, m in parts if "STS3215_Servo" in n and "Main Wheel" not in n]
                                     + pick(r"^00(22|50)"))
    horn = pick(r"Main Wheel")[0]
    horn_screw = pick(r"ISO 7045 - M3")[0]
    gear = pick(r"Gear for gripper")[0]
    bearings = pick(r"Bearing")
    fasteners = [m for n, m in parts if re.search(r"(screw|nut)", n, re.I) and "ISO 7045 - M3" not in n]
    rods = pick(r"Rod d6")
    fingers = {s: load_custom_finger(s) for s in ("left", "right")}

    # Camera: split the single CAD solid into board (green) and lens/holder (black) for rendering.
    n = np.asarray(CAM_AXIS)
    p0 = np.asarray(CAM_LENS_CENTER)
    cut = p0 - 0.0203 * n
    cam_lens = trimesh.intersections.slice_mesh_plane(camera, n, cut, cap=True)
    cam_board = trimesh.intersections.slice_mesh_plane(camera, -n, cut, cap=True)

    visual = {
        "camera_holder": holder, "camera_spacer": spacer, "camera_board": cam_board, "camera_lens": cam_lens,
        "main_frame": frame, "gripper_servo": servo, "servo_horn": trimesh.util.concatenate([horn, horn_screw]),
        "drive_gear": gear, "hardware": trimesh.util.concatenate(bearings + fasteners),
        "finger_left": fingers["left"], "finger_right": fingers["right"],
    }
    for k, m in visual.items():
        m.export(GRIP_ASSETS / f"{k}.stl")

    # ---------------- 2. finger travel from the pad geometry ----------------
    inner = {}
    for s, sgn in (("left", 1), ("right", -1)):
        v = fingers[s].vertices
        inner[s] = (sgn * v[v[:, 2] > PAD_Z_MIN, 0]).min()
    travel = 0.5 * (inner["left"] + inner["right"])         # pads touch at q = 0
    theta_max = round(travel / PINION_PITCH_RADIUS, 4)      # single source of truth for the stroke
    travel = theta_max * PINION_PITCH_RADIUS
    print(f"finger travel {travel*1e3:.2f} mm per side, max opening {2*travel*1e3:.1f} mm, "
          f"servo range {theta_max:.4f} rad ({math.degrees(theta_max):.1f} deg)")

    # ---------------- 3. collision geometry ----------------
    col = {}
    if not args.skip_collision:
        for f in (GRIP_ASSETS / "collision").glob("*.stl"):
            f.unlink()
        print("convex decomposition (CoACD) ...")
        col["frame"] = convex_pieces(frame, 0.05, 16)
        col["holder"] = convex_pieces(holder, 0.05, 16)
        col["camera"] = [camera.convex_hull]
        col["servo"] = [servo.convex_hull]
        for s in ("left", "right"):
            f = fingers[s]
            pad = trimesh.intersections.slice_mesh_plane(f, [0, 0, 1], [0, 0, PAD_Z_MIN], cap=True).convex_hull
            body = trimesh.intersections.slice_mesh_plane(f, [0, 0, -1], [0, 0, PAD_Z_MIN], cap=True)
            col[f"finger_{s}"] = convex_pieces(body, 0.04, 12)
            col[f"finger_{s}_pad"] = [pad]
        for k, pieces in col.items():
            for i, p in enumerate(pieces):
                p.export(GRIP_ASSETS / "collision" / f"{k}_{i:02d}.stl")
    else:
        for f in sorted((GRIP_ASSETS / "collision").glob("*.stl")):
            k = f.stem.rsplit("_", 1)[0]
            col.setdefault(k, []).append(None)

    # ---------------- 4. mass properties ----------------
    # gripper (welded to the wrist-roll output), CAD frame A
    grip = MassProps.zero()
    for nm, mesh in (("camera holder RB9.01.062.070", holder), ("camera spacer RB9.01.060.090", spacer),
                     ("main frame RB9.01.062.010", frame)):
        mp, info = printed_part(mesh)
        grip += mp
        rep.add("parallel_gripper", nm, "PLA 25 %", mp, f"V={info['volume_cm3']:.1f} cm3, skin {info['skin_fraction']*100:.0f} %")
    servo_body_mass = STS3215_MASS - POM_DENSITY * horn.volume - STEEL_DENSITY * horn_screw.convex_hull.volume
    mp = fixed_mass(servo, servo_body_mass); grip += mp
    rep.add("parallel_gripper", "Feetech STS3215 (gripper drive)", "catalogue", mp, "55 g incl. horn (horn on drive_gear)")
    mp = fixed_mass(camera, CAMERA_MASS); grip += mp
    rep.add("parallel_gripper", "IMX335 5 MP USB camera (32x32, M12 lens)", "catalogue", mp, "estimate, see README")
    for i, r in enumerate(rods):
        c = r.bounding_box.centroid
        mp = tube_x(c, ROD_LEN, ROD_OD, ROD_ID, ROD_DENSITY); grip += mp
        rep.add("parallel_gripper", f"guide rod D6x125 #{i+1}", "aluminium" if ROD_DENSITY == ALU_DENSITY else "steel", mp,
                f"tube {ROD_OD*1e3:.0f}x{(ROD_OD-ROD_ID)/2*1e3:.0f}" if ROD_ID else "solid")
    mp = sum((solid(b, STEEL_DENSITY) for b in bearings), MassProps.zero()); grip += mp
    rep.add("parallel_gripper", "2x bearing MF106ZZ", "steel", mp)
    mp = sum((solid(f, STEEL_DENSITY) for f in fasteners), MassProps.zero()); grip += mp
    rep.add("parallel_gripper", f"{len(fasteners)}x screws/nuts M2/M4", "steel", mp)

    gearmp, info = printed_part(gear)
    rep.add("drive_gear", "gear m0.8 z18 RB9.01.062.040", "PLA 25 %", gearmp, f"V={info['volume_cm3']:.2f} cm3")
    hornmp = solid(horn, POM_DENSITY) + solid(horn_screw, STEEL_DENSITY, hull=True)
    rep.add("drive_gear", "servo horn + M3 screw", "POM / steel", hornmp, "part of the 55 g servo")
    gear_body = gearmp + hornmp
    finger_mp = {}
    for s in ("left", "right"):
        finger_mp[s], info = printed_part(fingers[s])
        rep.add(f"{s}_finger", f"custom finger ({s}), integrated rack", "PLA 25 %", finger_mp[s],
                f"V={info['volume_cm3']:.1f} cm3, skin {info['skin_fraction']*100:.0f} %")

    # ---------------- 5. MJCF from the official SO-101 description ----------------
    tree = ET.parse(SO101_REF_XML, parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))
    root = tree.getroot()
    root.set("model", "so101_parallel_gripper")
    comp = root.find("compiler")
    comp.attrib = {"angle": "radian", "meshdir": "assets", "autolimits": "true"}
    root.insert(1, ET.Comment(
        " Generated by scripts/build_model.py - do not edit by hand. SO-101 follower (TheRobotStudio, Apache-2.0) "
        "+ Robonine parallel gripper (CERN-OHL-P-2.0) with custom fingers + IMX335 5 MP wrist camera. "))
    opt = ET.Element("option", {"timestep": "0.002", "integrator": "implicitfast", "cone": "elliptic", "impratio": "10"})
    root.insert(list(root).index(comp) + 1, opt)

    # defaults: rename class, add gripper classes
    for el in root.iter():
        for a in ("class", "childclass"):
            if el.get(a) == "so101_new_calib":
                el.set(a, "so101")
    defaults = root.findall("default")
    top = defaults[0]
    top.find("default").set("class", "so101")
    for d in defaults[1:]:            # merge the joints_properties defaults into the main class tree
        for sub in list(d):
            top.find("default").append(sub)
        root.remove(d)
    so101_cls = top.find("default")
    ET.SubElement(so101_cls, "default", {"class": "gripper_finger"}).extend([
        ET.Element("joint", {"type": "slide", "damping": "0.5", "frictionloss": "1.0", "armature": "0.0001"}),
    ])
    ET.SubElement(so101_cls, "default", {"class": "finger_pad"}).extend([
        ET.Element("geom", {"group": "3", "condim": "4", "friction": "1.0 0.02 0.0001", "solref": "0.004 1",
                            "solimp": "0.99 0.999 0.0005", "priority": "1"}),
    ])

    # assets: mesh paths + gripper meshes + materials
    asset = root.find("asset")
    for mesh in asset.findall("mesh"):
        if mesh.get("file") in ("wrist_roll_follower_so101_v1.stl", "moving_jaw_so101_v1.stl"):
            asset.remove(mesh)
            continue
        mesh.set("name", Path(mesh.get("file")).stem)
        mesh.set("file", "so101/" + mesh.get("file"))
    for mat in asset.findall("material"):
        asset.remove(mat)
    # name: (rgba, specular, shininess). Printed parts, fingers, servos and horn are black (matte with a slight sheen).
    mats = {"pla": ("0.06 0.06 0.06 1", 0.25, 0.3), "finger": ("0.06 0.06 0.06 1", 0.25, 0.3),
            "sts3215": ("0.025 0.025 0.025 1", 0.45, 0.5), "horn": ("0.04 0.04 0.04 1", 0.4, 0.5),
            "aluminium": ("0.78 0.79 0.8 1", 0.3, 0.5), "steel": ("0.6 0.6 0.62 1", 0.3, 0.5),
            "pcb": ("0.05 0.35 0.12 1", 0.1, 0.5), "lens": ("0.03 0.03 0.03 1", 0.3, 0.5)}
    for k, (rgba, spec, shin) in mats.items():
        ET.SubElement(asset, "material", {"name": k, "rgba": rgba, "specular": str(spec), "shininess": str(shin)})
    for k in visual:
        ET.SubElement(asset, "mesh", {"name": k, "file": f"gripper/{k}.stl"})
    col_names = []
    for f in sorted((GRIP_ASSETS / "collision").glob("*.stl")):
        ET.SubElement(asset, "mesh", {"name": f"col_{f.stem}", "file": f"gripper/collision/{f.name}"})
        col_names.append(f.stem)

    # arm geoms: map materials, recompute inertials with the material model
    body_of = {b.get("name"): b for b in root.iter("body")}
    for el in root.iter("geom"):
        mname = el.get("mesh", "")
        if el.get("material"):
            el.set("material", "sts3215" if mname.startswith("sts3215") else "pla")
    arm_bodies = ["base", "shoulder", "upper_arm", "lower_arm", "wrist"]
    for bn in arm_bodies:
        b = body_of[bn]
        acc = MassProps.zero()
        for g in b.findall("geom"):
            if g.get("class") != "visual":
                continue
            mesh = trimesh.load(SO101_ASSETS / f"{g.get('mesh')}.stl", process=True)
            R = quat_to_mat([float(x) for x in g.get("quat", "1 0 0 0").split()])
            t = np.array([float(x) for x in g.get("pos", "0 0 0").split()])
            if g.get("mesh").startswith("sts3215"):
                mp = fixed_mass(mesh, STS3215_MASS)
                rep.add(bn, f"Feetech STS3215 ({g.get('mesh')})", "catalogue", mp)
            else:
                mp, info = printed_part(mesh)
                rep.add(bn, g.get("mesh"), "PLA 25 %", mp, f"V={info['volume_cm3']:.1f} cm3, skin {info['skin_fraction']*100:.0f} %")
            acc += mp.transformed(R, t)
        old = b.find("inertial")
        idx = list(b).index(old)
        b.remove(old)
        b.insert(idx, inertial_elem(acc))

    # gripper body: strip the original SO-101 jaw, add the parallel gripper
    g = body_of["gripper"]
    for el in list(g):
        if el.tag in ("geom", "site", "inertial") or (el.tag == "body" and el.get("name") == "moving_jaw_so101_v1") \
                or el.tag is ET.Comment and "joint" not in (el.text or "").lower():
            g.remove(el)
    g.append(ET.Comment(" Robonine parallel gripper. Frame = Robonine CAD frame (origin: drive-gear axis, "
                        "z: approach direction, x: finger travel, y: towards the camera). "
                        "Re-clock the gripper on the wrist horn by editing this quat. "))
    pg = ET.SubElement(g, "body", {"name": "parallel_gripper", "pos": fmt(MOUNT_POS), "quat": fmt(MOUNT_QUAT)})
    pg.append(inertial_elem(grip))

    def vis(parent, mesh, material, **kw):
        ET.SubElement(parent, "geom", {"class": "visual", "mesh": mesh, "material": material, **kw})

    def colgeoms(parent, key, cls="collision", **kw):
        for nm in col_names:
            if re.fullmatch(rf"{key}_\d\d", nm):
                ET.SubElement(parent, "geom", {"class": cls, "type": "mesh", "mesh": f"col_{nm}", "name": nm, **kw})

    for mesh, mat in (("camera_holder", "pla"), ("camera_spacer", "pla"), ("camera_board", "pcb"),
                      ("camera_lens", "lens"), ("main_frame", "pla"), ("gripper_servo", "sts3215"), ("hardware", "steel")):
        vis(pg, mesh, mat)
    for i, r in enumerate(rods):
        c = r.bounding_box.centroid
        ET.SubElement(pg, "geom", {"class": "visual", "type": "cylinder", "size": f"{ROD_OD/2} {ROD_LEN/2}",
                                   "pos": fmt(c), "quat": fmt([math.sqrt(0.5), 0, math.sqrt(0.5), 0]), "material": "aluminium"})
        ET.SubElement(pg, "geom", {"class": "collision", "type": "capsule", "size": f"{ROD_OD/2} {ROD_LEN/2 - ROD_OD/2}",
                                   "pos": fmt(c), "quat": fmt([math.sqrt(0.5), 0, math.sqrt(0.5), 0]), "name": f"guide_rod_{i}"})
    for key in ("frame", "holder", "camera", "servo"):
        colgeoms(pg, key)

    # wrist camera (MuJoCo cameras look along -z, image-up = +y)
    zc = -np.asarray(CAM_AXIS)
    yc = np.array([0, 1.0, 0]) - np.dot([0, 1.0, 0], CAM_AXIS) * np.asarray(CAM_AXIS)
    yc /= np.linalg.norm(yc)
    xc = np.cross(yc, zc)
    ET.SubElement(pg, "camera", {"name": "wrist_cam", "pos": fmt(CAM_LENS_CENTER), "xyaxes": fmt(np.r_[xc, yc]),
                                 "sensorsize": fmt(CAM_SENSOR), "focal": fmt([CAM_FOCAL, CAM_FOCAL]),
                                 "resolution": fmt(CAM_RES)})
    pad_center_z = 0.5 * (PAD_Z_MIN + max(fingers["left"].vertices[:, 2]))
    # TCP between the pads; same axis convention as the official 'gripperframe' site (x = approach)
    ET.SubElement(pg, "site", {"name": "gripperframe", "pos": fmt([0, 0, pad_center_z]),
                               "xyaxes": "0 0 1 1 0 0", "group": "3", "size": "0.004"})

    # drive gear (the actuated servo joint).  Closed at q=0; positive opens the fingers.
    gb = ET.SubElement(pg, "body", {"name": "drive_gear", "quat": fmt([math.cos(theta_max / 2), 0, 0, math.sin(theta_max / 2)])})
    gb.append(inertial_elem(gear_body))
    ET.SubElement(gb, "joint", {"name": "gripper", "type": "hinge", "axis": "0 0 -1", "range": f"0 {theta_max}", "class": "sts3215"})
    vis(gb, "drive_gear", "pla")
    vis(gb, "servo_horn", "horn")

    for s, sgn in (("left", 1), ("right", -1)):
        fb = ET.SubElement(pg, "body", {"name": f"{s}_finger", "pos": fmt([-sgn * travel, 0, 0])})
        fb.append(inertial_elem(finger_mp[s]))
        ET.SubElement(fb, "joint", {"name": f"{s}_finger", "class": "gripper_finger", "axis": fmt([sgn, 0, 0]),
                                    "range": f"{-FINGER_LIMIT_SLACK} {travel + FINGER_LIMIT_SLACK:.5f}"})
        vis(fb, f"finger_{s}", "finger")
        colgeoms(fb, f"finger_{s}")
        colgeoms(fb, f"finger_{s}_pad", cls="finger_pad")
        ET.SubElement(fb, "site", {"name": f"{s}_pad", "group": "3", "size": "0.003",
                                   "pos": fmt([sgn * (inner[s]), 0, pad_center_z])})
        # volume over the fingertip pad (where the HapticVLA/Crab tactile array sits) for the touch sensor
        pad_half_h = 0.5 * (max(fingers[s].vertices[:, 2]) - PAD_Z_MIN)
        ET.SubElement(fb, "site", {"name": f"{s}_pad_touch", "type": "box", "group": "4", "rgba": "0.2 0.6 1 0.3",
                                   "size": fmt([0.0025, 0.0135, pad_half_h + 0.001]),
                                   "pos": fmt([sgn * (inner[s] + 0.001), 0, pad_center_z])})

    # actuators: keep the arm, replace the jaw servo
    act = root.find("actuator")
    for a in act.findall("position"):
        if a.get("name") == "gripper":
            a.attrib = {"class": "sts3215", "name": "gripper", "joint": "gripper",
                        "forcerange": "-1.47 1.47", "ctrlrange": f"0 {theta_max}"}
    act.insert(list(act).index(act.find("position[@name='gripper']")), ET.Comment(
        " gripper: STS3215 driving the m0.8/z18 pinion. ctrl = servo angle [rad], 0 = closed. "
        "forcerange 1.47 Nm = 50 % torque limit (Max Torque Limit 500, Robonine assembly guide) "
        "-> ~100 N squeeze per finger. "))
    eq = root.find("equality")
    for s in ("left", "right"):
        ET.SubElement(eq, "joint", {"name": f"{s}_finger_rack", "joint1": f"{s}_finger", "joint2": "gripper",
                                    "polycoef": f"0 {PINION_PITCH_RADIUS} 0 0 0", "solref": "0.004 1",
                                    "solimp": "0.95 0.99 0.001"})
    contact = ET.Element("contact")
    ET.SubElement(contact, "exclude", {"body1": "left_finger", "body2": "right_finger"})
    root.insert(list(root).index(eq) + 1, contact)

    # keyframes (qpos order: 5 arm joints, gripper, left_finger, right_finger)
    kf = ET.Element("keyframe")
    th = theta_max
    for name, arm, frac in (("home", [0, 0, 0, 0, 0], 1.0), ("closed", [0, 0, 0, 0, 0], 0.0),
                            ("ready", [0, -0.3, 0.3, 1.4, 0], 1.0),
                            # teleop start: TCP (0.24, 0, 0.10) m, pitched 60 deg, >= 0.39 rad from every pitch-joint limit
                            ("teleop", [0, -0.687, 0.467, 1.267, 0], 1.0)):
        q = arm + [frac * th, frac * travel, frac * travel]
        ET.SubElement(kf, "key", {"name": name, "qpos": fmt(q), "ctrl": fmt(arm + [frac * th])})
    root.append(kf)
    sens = ET.Element("sensor")
    sens.append(ET.Comment(" total normal force on each fingertip pad (the Crab gripper carries a 10x10 tactile "
                           "array there; individual taxels are not modelled) "))
    for s in ("left", "right"):
        ET.SubElement(sens, "touch", {"name": f"{s}_pad_force", "site": f"{s}_pad_touch"})
    root.insert(list(root).index(kf), sens)

    ET.indent(tree, space="  ")
    out = MJ / "so101_parallel_gripper.xml"
    tree.write(out, encoding="unicode", xml_declaration=False)
    print("wrote", out.relative_to(ROOT))

    # ---------------- 6. compile check + report ----------------
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(out))
    info = dict(
        nbody=m.nbody, njnt=m.njnt, nu=m.nu, ngeom=m.ngeom, neq=m.neq,
        finger_travel_m=travel, max_opening_m=2 * travel, servo_range_rad=theta_max,
        pinion_pitch_radius_m=PINION_PITCH_RADIUS,
        body_mass_kg={m.body(i).name: float(m.body_mass[i]) for i in range(1, m.nbody)},
        moving_mass_kg=float(m.body_subtreemass[m.body("shoulder").id]),
        gripper_assembly_mass_kg=float(m.body_subtreemass[m.body("gripper").id]),
        materials=dict(PLA_density=PLA_DENSITY, infill=PLA_INFILL, shell_m=PRINT_SHELL,
                       STS3215_kg=STS3215_MASS, camera_kg=CAMERA_MASS, rod_density=ROD_DENSITY,
                       rod_od=ROD_OD, rod_id=ROD_ID),
    )
    (MJ / "model_info.json").write_text(json.dumps(info, indent=2))
    write_materials_md(rep, m, info)
    print(json.dumps({k: v for k, v in info.items() if k != "body_mass_kg"}, indent=1))


def write_materials_md(rep: Report, m, info):
    L = ["# Mass budget and materials", "",
         "Generated by `scripts/build_model.py`. Every inertial in the MJCF is computed from the CAD geometry "
         "with the material model below (no values are copied from upstream URDF/MJCF files).", "",
         "| Material model | Value |", "|---|---|",
         f"| 3D-printed parts (SO-101 arm, gripper, holder, spacer, custom fingers) | Bambu PLA Basic (black), {PLA_INFILL*100:.0f} % infill, "
         f"{PRINT_SHELL*1e3:.1f} mm solid skin, rho = {PLA_DENSITY:.0f} kg/m3 (Bambu datasheet, ISO 1183) |",
         f"| Feetech STS3215 servo (x6) | {STS3215_MASS*1e3:.0f} g each (datasheet), uniform over the housing hull |",
         f"| IMX335 5 MP USB camera, 32x32 board + M12 lens | {CAMERA_MASS*1e3:.0f} g (estimate, no cable) |",
         f"| Guide rods D6x125 (the two metal parts) | {'aluminium 6061' if ROD_DENSITY == ALU_DENSITY else 'steel'} "
         f"{'tube ' + format(ROD_OD*1e3, '.0f') + 'x' + format((ROD_OD-ROD_ID)/2*1e3, '.0f') + ' mm' if ROD_ID else 'solid rod'} |",
         "| Bearings, screws, nuts | steel, CAD volume |", "",
         "Printed-part mass: `m = rho * (f*V + (1-f)*min(A*t, V))` with infill `f`, part volume `V`, surface area `A` and "
         "skin thickness `t`. The skin mass is placed on the surface and the infill mass in the volume when the inertia "
         "tensor is integrated.", "",
         "## Per part", "", "| Body | Part | Material | Mass [g] | Note |", "|---|---|---|---:|---|"]
    for r in rep.rows:
        L.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]:.1f} | {r[4]} |")
    L += ["", "## Per body (as compiled by MuJoCo)", "", "| Body | Mass [g] |", "|---|---:|"]
    for k, v in info["body_mass_kg"].items():
        L.append(f"| {k} | {v*1e3:.1f} |")
    L += ["", f"Moving mass (everything above the base): **{info['moving_mass_kg']*1e3:.0f} g**; "
          f"gripper assembly incl. camera, holder and fingers: **{info['gripper_assembly_mass_kg']*1e3:.0f} g**.", ""]
    (ROOT / "docs" / "materials.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
