#!/usr/bin/env python3
"""Export the complete robot as one CAD assembly, posed exactly like the MuJoCo model.

  cad/assembly/so101_parallel_gripper_camera.step   STEP AP214 assembly (mm), named + coloured parts:
        SO-101 printed parts and STS3215 servos as exact B-rep solids (TheRobotStudio STEP files),
        Robonine gripper / camera holder / IMX335 camera / hardware as exact solids (Robonine STEP),
        custom fingers as faceted solids (only STL is available for them).
  cad/assembly/so101_parallel_gripper_camera.glb    coloured mesh of the same pose (quick viewing)

Usage: python scripts/export_cad_assembly.py [--keyframe home]
"""
from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import mujoco
import numpy as np
import trimesh

from OCP.BRepBuilderAPI import BRepBuilderAPI_MakePolygon, BRepBuilderAPI_MakeFace, BRepBuilderAPI_Sewing, BRepBuilderAPI_MakeSolid
from OCP.collections import Sequence_TDF_Label
from OCP.gp import gp_Pnt, gp_Trsf, gp_Quaternion, gp_Vec
from OCP.IFSelect import IFSelect_RetDone
from OCP.Quantity import Quantity_Color, Quantity_TOC_RGB
from OCP.STEPCAFControl import STEPCAFControl_Reader, STEPCAFControl_Writer
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Reader
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDF import TDF_Label
from OCP.TDocStd import TDocStd_Document
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS
from OCP.TopAbs import TopAbs_SHELL
from OCP.TopExp import TopExp_Explorer
from OCP.XCAFDoc import XCAFDoc_ColorGen, XCAFDoc_DocumentTool

ROOT = Path(__file__).resolve().parents[1]
STEP_DIR = ROOT / "cad" / "so101_arm" / "step"
GRIPPER_STEP = ROOT / "cad" / "robonine_parallel_gripper" / "RB9.01.062.000 Gripper.STEP"
OUT = ROOT / "cad" / "assembly"

SO101_STEP = {
    "base_so101_v2": "Base_SO101", "base_motor_holder_so101_v1": "Base_motor_holder_SO101",
    "motor_holder_so101_base_v1": "Motor_holder_SO101_Base", "motor_holder_so101_wrist_v1": "Motor_holder_SO101_Wrist",
    "rotation_pitch_so101_v1": "Rotation_Pitch_SO101", "under_arm_so101_v1": "Under_arm_SO101",
    "upper_arm_so101_v1": "Upper_arm_SO101", "waveshare_mounting_plate_so101_v2": "WaveShare_Mounting_Plate_SO101",
    "wrist_roll_pitch_so101_v2": "Wrist_Roll_Pitch_SO101", "sts3215_03a_v1": "STS3215_03a", "sts3215_03a_no_horn_v1": "STS3215_03a",
}
COL = {"pla": (0.06, 0.06, 0.06), "servo": (0.025, 0.025, 0.025), "finger": (0.06, 0.06, 0.06),
       "alu": (0.78, 0.79, 0.8), "steel": (0.6, 0.6, 0.62), "pcb": (0.05, 0.35, 0.12), "horn": (0.04, 0.04, 0.04)}


def trsf(R, t_mm):
    q = trimesh.transformations.quaternion_from_matrix(np.vstack([np.c_[R, [0, 0, 0]], [0, 0, 0, 1]]))  # w x y z
    T = gp_Trsf()
    T.SetRotation(gp_Quaternion(q[1], q[2], q[3], q[0]))
    T.SetTranslationPart(gp_Vec(*map(float, t_mm)))
    return T


def read_step(path):
    r = STEPControl_Reader()
    assert r.ReadFile(str(path)) == IFSelect_RetDone, path
    r.TransferRoots()
    return r.OneShape()


def gripper_parts():
    """[(product name, prototype shape, TopLoc_Location in the gripper CAD frame)]"""
    doc = TDocStd_Document(TCollection_ExtendedString("in"))
    rd = STEPCAFControl_Reader()
    rd.SetNameMode(True)
    assert rd.ReadFile(str(GRIPPER_STEP)) == IFSelect_RetDone
    rd.Transfer(doc)
    st = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    out = []

    def name(lab):
        a = TDataStd_Name()
        return a.Get().ToExtString() if lab.FindAttribute(TDataStd_Name.GetID_s(), a) else ""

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
            out.append((name(lab), st.GetShape_s(lab), loc))
    roots = Sequence_TDF_Label()
    st.GetFreeShapes(roots)
    for i in range(1, roots.Length() + 1):
        walk(roots.Value(i), TopLoc_Location())
    return out


def mesh_to_solid(mesh_mm: trimesh.Trimesh):
    sew = BRepBuilderAPI_Sewing(1e-3)
    for tri in mesh_mm.triangles:
        poly = BRepBuilderAPI_MakePolygon(gp_Pnt(*tri[0]), gp_Pnt(*tri[1]), gp_Pnt(*tri[2]), True)
        f = BRepBuilderAPI_MakeFace(poly.Wire(), True)
        if f.IsDone():
            sew.Add(f.Face())
    sew.Perform()
    sewed = sew.SewedShape()
    mk = BRepBuilderAPI_MakeSolid()
    ex = TopExp_Explorer(sewed, TopAbs_SHELL)
    n = 0
    while ex.More():
        mk.Add(TopoDS.Shell(ex.Current()))
        n += 1
        ex.Next()
    return mk.Solid() if n else sewed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keyframe", default="home")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    xml = ROOT / "mujoco" / "so101_parallel_gripper.xml"
    spec = mujoco.MjSpec.from_file(str(xml))
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key(args.keyframe).id)
    mujoco.mj_forward(m, d)

    doc = TDocStd_Document(TCollection_ExtendedString("XmlOcaf"))
    st = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    ct = XCAFDoc_DocumentTool.ColorTool_s(doc.Main())
    top = st.NewShape()
    TDataStd_Name.Set_s(top, TCollection_ExtendedString("SO101 + Robonine parallel gripper + IMX335 camera"))
    protos = {}

    def add(key, shape_fn, name, color, T):
        if key not in protos:
            lab = st.AddShape(shape_fn(), False)
            TDataStd_Name.Set_s(lab, TCollection_ExtendedString(name))
            ct.SetColor(lab, Quantity_Color(*color, Quantity_TOC_RGB), XCAFDoc_ColorGen)
            protos[key] = lab
        comp = st.AddComponent(top, protos[key], TopLoc_Location(T))
        TDataStd_Name.Set_s(comp, TCollection_ExtendedString(name))

    # --- SO-101 arm: visual mesh geoms placed with the uncompiled (original mesh frame) geom pose
    n_arm = 0
    for b in spec.bodies:
        if b.name not in ("base", "shoulder", "upper_arm", "lower_arm", "wrist"):
            continue
        bid = m.body(b.name).id
        Rb, pb = d.xmat[bid].reshape(3, 3), d.xpos[bid]
        for g in b.geoms:
            if g.classname.name != "visual" or g.meshname not in SO101_STEP:
                continue
            Rg = np.zeros(9)
            mujoco.mju_quat2Mat(Rg, np.asarray(g.quat, float))
            R = Rb @ Rg.reshape(3, 3)
            t = (pb + Rb @ np.asarray(g.pos)) * 1e3
            step = SO101_STEP[g.meshname]
            add(step, lambda s=step: read_step(STEP_DIR / f"{s}.step"), step,
                COL["servo"] if step.startswith("STS") else COL["pla"], trsf(R, t))
            n_arm += 1

    # --- parallel gripper (exact Robonine solids), CAD frame = body 'parallel_gripper'
    pg = m.body("parallel_gripper").id
    Tpg = trsf(d.xmat[pg].reshape(3, 3), d.xpos[pg] * 1e3)
    th = d.qpos[m.jnt_qposadr[m.joint("gripper").id]]
    th_max = m.jnt_range[m.joint("gripper").id, 1]
    Tgear = trsf(trimesh.transformations.rotation_matrix(th_max - th, [0, 0, 1])[:3, :3], [0, 0, 0])
    n_grip = 0
    for nm, shape, loc in gripper_parts():
        if re.search(r"Clamp|Gear rack", nm):
            continue                                     # replaced by the custom fingers
        color = (COL["servo"] if "STS3215" in nm and "Main Wheel" not in nm else COL["pcb"] if "Camera Module" in nm
                 else COL["alu"] if "Rod" in nm else COL["horn"] if "Main Wheel" in nm
                 else COL["steel"] if re.search(r"screw|nut|Bearing|00(22|50)", nm, re.I) else COL["pla"])
        T = Tpg.Multiplied(loc.Transformation())
        if re.search(r"Gear for gripper|Main Wheel|ISO 7045 - M3", nm):
            T = Tpg.Multiplied(Tgear).Multiplied(loc.Transformation())
        add(("g", nm), lambda s=shape: s, nm, color, T)
        n_grip += 1

    # --- custom fingers (faceted solids from the STL), placed at the current finger joint value
    travel = m.jnt_range[m.joint("gripper").id, 1] * 0.0072
    for side, sgn in (("left", 1), ("right", -1)):
        q = d.qpos[m.jnt_qposadr[m.joint(f"{side}_finger").id]]
        mesh = trimesh.load(ROOT / "mujoco" / "assets" / "gripper" / f"finger_{side}.stl")
        mesh.apply_scale(1e3)
        T = Tpg.Multiplied(trsf(np.eye(3), [sgn * (q - travel) * 1e3, 0, 0]))
        add(f"finger_{side}", lambda mm=mesh: mesh_to_solid(mm), f"custom finger {side}", COL["finger"], T)

    st.UpdateAssemblies()
    w = STEPCAFControl_Writer()
    w.SetColorMode(True)
    w.SetNameMode(True)
    w.Transfer(doc, STEPControl_AsIs)
    out = OUT / "so101_parallel_gripper_camera.step"
    assert w.Write(str(out)) == IFSelect_RetDone
    print(f"wrote {out.relative_to(ROOT)}: {n_arm} arm parts, {n_grip} gripper parts, 2 custom fingers "
          f"({out.stat().st_size/1e6:.1f} MB)")

    # --- GLB of the same pose from the MuJoCo visual meshes
    scene = trimesh.Scene()
    for gid in range(m.ngeom):
        if m.geom_group[gid] != 2:
            continue
        R, p = d.geom_xmat[gid].reshape(3, 3), d.geom_xpos[gid]
        if m.geom_type[gid] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[gid]
            v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            f = m.mesh_face[m.mesh_faceadr[mid]:m.mesh_faceadr[mid] + m.mesh_facenum[mid]]
            tm = trimesh.Trimesh(v @ R.T + p, f, process=False)
        elif m.geom_type[gid] == mujoco.mjtGeom.mjGEOM_CYLINDER:
            r, h = m.geom_size[gid][:2]
            tm = trimesh.creation.cylinder(r, 2 * h, sections=24)
            tm.apply_transform(np.vstack([np.c_[R, p], [0, 0, 0, 1]]))
        else:
            continue
        rgba = m.mat_rgba[m.geom_matid[gid]] if m.geom_matid[gid] >= 0 else m.geom_rgba[gid]
        tm.visual.face_colors = (np.asarray(rgba) * 255).astype(np.uint8)
        scene.add_geometry(tm, node_name=m.geom(gid).name or f"geom{gid}")
    glb = OUT / "so101_parallel_gripper_camera.glb"
    scene.export(glb)
    print(f"wrote {glb.relative_to(ROOT)} ({glb.stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
