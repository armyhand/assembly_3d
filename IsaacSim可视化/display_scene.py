"""Render-only USD stage. Import after SimulationApp has started."""

import numpy as np
import omni.usd
from omni.kit.viewport.utility import get_active_viewport
from pxr import Gf, Sdf, UsdGeom, UsdLux

from blind.geometry import FLIP
from blind.kin import fk, links
from sim import scene


def geometry(stage, seed, recording):
    # Construct the original CAD in memory. Never attach it to any solver.
    # Only transfer display attributes to the GUI stage. Do not copy joints,
    # rigid bodies, collision meshes, contact reports or physics properties.
    original, _, info = scene.build(scene.PlantParams(seed=seed), first=7)
    if recording is not None:
        for key in ("origin", "R"):
            if not np.allclose(info[key], getattr(recording, key), atol=1e-8, rtol=0):
                raise ValueError(f"{key} 与归档不一致，请检查种子及工程版本。")
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    attrs = {
        "points", "extent", "faceVertexCounts", "faceVertexIndices", "subdivisionScheme",
        "size", "widths", "primvars:displayColor", "xformOpOrder",
    }
    for src in original.Traverse():
        if src.GetTypeName() not in ("Xform", "Cube", "Mesh", "Points"):
            continue
        if UsdGeom.Imageable(src).ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        dst = stage.DefinePrim(src.GetPath(), src.GetTypeName())
        for attr in src.GetAuthoredAttributes():
            name = attr.GetName()
            if name in attrs or name.startswith("xformOp:"):
                value = attr.Get()
                if name == "primvars:displayColor":
                    # The video palette is in display space. Use linear RGB in Kit.
                    value = [scene.vec(np.asarray(value[0]) ** 2.2)]
                if src.GetName() == "rail":
                    # Trim just the portion buried in the jaw back. Their flush
                    # faces would otherwise compete for the same display pixels.
                    if name == "xformOp:translate":
                        value[2] = -0.02875
                    elif name == "xformOp:scale":
                        value[2] = 0.0305
                dst.CreateAttribute(name, attr.GetTypeName(), custom=False).Set(value)
        if src.GetTypeName() == "Points":
            UsdGeom.Points(dst).SetWidthsInterpolation(UsdGeom.Tokens.constant)
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    dome = UsdLux.DomeLight.Define(stage, "/Lighting/Sky")
    dome.CreateIntensityAttr(440.0)
    key = UsdLux.DistantLight.Define(stage, "/Lighting/Key")
    key.CreateIntensityAttr(2100.0)
    key.CreateAngleAttr(6.0)
    key.AddRotateXYZOp().Set(Gf.Vec3f(32.0, -25.0, 25.0))
    return (info["origin"] + info["R"] @ [82.25, 82.25, 0.0]) * 0.001


class Mirror:
    def __init__(self, seed, recording, view):
        self.stage = stage = omni.usd.get_context().get_stage()
        self.viewport = get_active_viewport()
        if self.viewport is None:
            raise RuntimeError("未找到 Isaac Sim Viewport，请打开主视口。")
        self.center = geometry(stage, seed, recording)
        self.names = scene.NAMES

        def ops(path):
            prim = stage.GetPrimAtPath(path)
            return prim.GetAttribute("xformOp:translate"), prim.GetAttribute("xformOp:orient")

        self.pins = [ops(f"{scene.PINS}/{name}") for name in self.names]
        self.arm = [ops(f"{scene.ARM}/link_{i}") for i in range(8)]
        self.jaws = [ops(f"{scene.ARM}/finger_{i}") for i in range(2)]
        cam = UsdGeom.Camera.Define(stage, "/Observer")
        cam.CreateHorizontalApertureAttr(36.0)
        cam.CreateVerticalApertureAttr(20.25)
        cam.CreateFocalLengthAttr(42.0)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.001, 25.0))
        self.camera = cam
        self.transform = cam.AddTransformOp()
        self.hand = self.center + [0.0, 0.0, 0.055]
        self.view = view
        self.choose(view)

    def choose(self, view):
        self.view = view
        self.viewport.camera_path = self.camera.GetPath()
        self.position_camera()

    def position_camera(self):
        if self.view == "overview":
            target, delta = [0.29, -0.07, 0.284], [1.30, -2.19, 1.04]
        elif self.view == "board":
            target, delta = self.center + [0, 0, 0.012], [0.288, -0.288, 0.306]
        elif self.view == "side":
            target, delta = self.hand - [0, 0, 0.032], [0.145, -0.052, 0.02]
        else:
            target, delta = self.hand - [0, 0, 0.022], [0.12, -0.158, 0.082]
        target = Gf.Vec3d(*map(float, target))
        eye = target + Gf.Vec3d(*delta)
        mat = Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0, 0, 1))
        self.transform.Set(mat.GetInverse())

    def show(self, joints, poses):
        # Audit positions and slides are metres, FK returns millimetres.
        # PhysX uses [x,y,z,w] and USD takes the scalar quaternion part first.
        q = joints[:7].astype(float)
        p, r = fk(q)
        self.hand = p * 0.001
        with Sdf.ChangeBlock():
            for (pos, rot), row in zip(self.pins, poses):
                pos.Set(Gf.Vec3d(*map(float, row[:3])))
                rot.Set(Gf.Quatf(float(row[6]), *map(float, row[3:6])).GetNormalized())
            for (pos, rot), (x, R) in zip(self.arm, links(q)):
                pos.Set(Gf.Vec3d(*map(float, x * 0.001)))
                rot.Set(scene.quat(R))
            for i, (pos, rot) in enumerate(self.jaws):
                finger = self.hand + (1 - 2 * i) * r[:, 1] * joints[7 + i]
                pos.Set(Gf.Vec3d(*map(float, finger)))
                rot.Set(scene.quat(r @ FLIP))
            if self.view in ("follow", "side"):
                self.position_camera()
