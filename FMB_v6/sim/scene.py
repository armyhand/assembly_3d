"""Isaac Sim 5.1 / PhysX stage. Nothing in this module is a control observation.
Uses SI on the USD stage, mm in CAD and trajectory code. No camera prim or F/T sensor.
"""

import json
from dataclasses import dataclass

import numpy as np
from pxr import Gf, Usd, UsdLux, UsdShade, Vt
from pxr import PhysxSchema as Px
from pxr import UsdGeom as Geo
from pxr import UsdPhysics as Phys
from scipy.spatial.transform import Rotation

from blind.geometry import ASSETS, BOARD, EE_H, FLIP, RACK_Z, ROOT, catalogue, rack, rx, rz
from blind.kin import LIMIT, MODEL, SPEED, fk, ik, links

ARM = "/World/Kuka"
PINS = "/World/Inventory"
COOK_SCALE = 200.0
NAMES = ["AO", "Double", "Hexagonal", "L", "Oval", "Pentagon", "Rectangle", "Star", "Triple"]
PIGMENT = [
    (0.8, 0.35, 0.08),
    (0.81, 0.52, 0.06),
    (0.23, 0.59, 0.63),
    (0.78, 0.28, 0.16),
    (0.23, 0.44, 0.84),
    (0.075, 0.54, 0.42),
    (0.64, 0.36, 0.19),
    (0.95, 0.55, 0.09),
    (0.22, 0.62, 0.56),
]
BASE = (0.092, 0.106, 0.133)
STEEL = (0.51, 0.56, 0.63)
GEL = (0.035, 0.52, 0.64)
ORANGE = (1.0, 0.26, 0.018)


def quat(m, typ=Gf.Quatf):
    q = Rotation.from_matrix(m).as_quat()
    return typ(float(q[3]), *map(float, q[:3]))


def vec(v):
    return Gf.Vec3f(*map(float, v))


def pose(x, p, R=None):
    a = Geo.Xformable(x)
    a.AddTranslateOp().Set(Gf.Vec3d(*map(float, np.array(p) * 0.001)))
    if R is not None:
        a.AddOrientOp().Set(quat(R))


def collider(x, mat=None, mode=None, gap=0.000025):
    p = x.GetPrim()
    Phys.CollisionAPI.Apply(p)
    a = Px.PhysxCollisionAPI.Apply(p)
    a.CreateContactOffsetAttr(gap)
    a.CreateRestOffsetAttr(0.0)
    if mode is not None:
        Phys.MeshCollisionAPI.Apply(p).CreateApproximationAttr(mode)
        if mode == "convexHull":
            c = Px.PhysxConvexHullCollisionAPI.Apply(p)
            c.CreateHullVertexLimitAttr(255)
            c.CreateMinThicknessAttr(0.000005)
        if mode == "none":
            Px.PhysxTriangleMeshCollisionAPI.Apply(p).CreateWeldToleranceAttr(0.0)
    if mat is not None:
        UsdShade.MaterialBindingAPI.Apply(p).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")


def mesh(stage, path, tri_mm, color, hidden=False, scale=0.001):
    points, index = np.unique(np.ascontiguousarray(tri_mm).reshape(-1, 3), axis=0, return_inverse=True)
    points = (points * scale).astype(np.float32)
    m = Geo.Mesh.Define(stage, path)
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
    m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(tri_mm), 3, np.int32)))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(index.ravel().astype(np.int32)))
    m.CreateSubdivisionSchemeAttr("none")
    m.CreateDisplayColorAttr([vec(color)])
    m.CreateExtentAttr([vec(points.min(0)), vec(points.max(0))])
    if hidden:
        m.CreateVisibilityAttr("invisible")
    return m


def box(stage, path, pos, size, color, collision=False, mat=None):
    b = Geo.Cube.Define(stage, path)
    b.CreateSizeAttr(1.0)
    pose(b, pos)
    b.AddScaleOp().Set(vec(np.asarray(size) * 0.001))
    b.CreateDisplayColorAttr([vec(color)])
    if collision:
        collider(b, mat)
    return b


def rigid(stage, path, p, R, mass, com, inertia, comp=False):
    x = Geo.Xform.Define(stage, path)
    pose(x, p, R)
    prim = x.GetPrim()
    Phys.RigidBodyAPI.Apply(prim)
    rb = Px.PhysxRigidBodyAPI.Apply(prim)
    rb.CreateDisableGravityAttr(comp)  # closed-loop gravity compensation of the bare robot
    rb.CreateSolverPositionIterationCountAttr(12)
    rb.CreateSolverVelocityIterationCountAttr(3)
    rb.CreateAngularDampingAttr(0.012)
    rb.CreateLinearDampingAttr(0.0)
    rb.CreateMaxDepenetrationVelocityAttr(0.3)
    rb.CreateSleepThresholdAttr(1.0e-7 if not comp else 0.0)
    m = Phys.MassAPI.Apply(prim)
    m.CreateMassAttr(float(mass))
    m.CreateCenterOfMassAttr(vec(com))
    d, v = np.linalg.eigh(inertia)
    v[:, 2] *= np.sign(np.linalg.det(v))
    m.CreateDiagonalInertiaAttr(vec(d))
    m.CreatePrincipalAxesAttr(quat(v))
    return prim


def joint(stage, path, start, end, offset, axis, limits, value, linear=False):
    typ = "linear" if linear else "angular"
    j = (Phys.PrismaticJoint if linear else Phys.RevoluteJoint).Define(stage, path)
    j.CreateBody0Rel().SetTargets([start])
    j.CreateBody1Rel().SetTargets([end])
    j.CreateAxisAttr("XYZ"[int(np.argmax(np.abs(axis)))])
    R = rx(np.pi) if np.sum(axis) < 0 else np.eye(3)
    j.CreateLocalPos0Attr(vec(offset))
    j.CreateLocalPos1Attr(vec([0.0, 0.0, 0.0]))
    j.CreateLocalRot0Attr(quat(R))
    j.CreateLocalRot1Attr(quat(R))
    j.CreateLowerLimitAttr(float(limits[0]))
    j.CreateUpperLimitAttr(float(limits[1]))
    drive = Phys.DriveAPI.Apply(j.GetPrim(), typ)
    drive.CreateTypeAttr("force" if linear else "acceleration")
    # Angular USD drive gains use degrees. The tensor API accepts radians.
    drive.CreateStiffnessAttr(170000.0 if linear else float(180.0**2 * np.pi / 180.0))
    drive.CreateDampingAttr(200.0 if linear else float(2.0 * 180.0 * np.pi / 180.0))
    drive.CreateMaxForceAttr(35.0 if linear else 200.0)
    drive.CreateTargetPositionAttr(float(value))
    state = Px.JointStateAPI.Apply(j.GetPrim(), typ)
    state.CreatePositionAttr(float(value))
    state.CreateVelocityAttr(0.0)
    return j


def add_arm(stage, q, opening):
    root = Geo.Xform.Define(stage, ARM).GetPrim()
    Phys.ArticulationRootAPI.Apply(root)
    a = Px.PhysxArticulationAPI.Apply(root)
    a.CreateEnabledSelfCollisionsAttr(False)
    a.CreateSolverPositionIterationCountAttr(16)
    a.CreateSolverVelocityIterationCountAttr(4)
    a.CreateSleepThresholdAttr(0.0)
    assets = ASSETS / "iiwa14"
    visuals = (
        np.load(assets / "appearance.npz", allow_pickle=False)
        if (assets / "appearance.npz").exists()
        else None
    )
    for i, ((p, R), link) in enumerate(zip(links(q), MODEL["links"])):
        path = f"{ARM}/link_{i}"
        mass, com, I = link["mass"], np.array(link["com"]), np.array(link["inertia"])
        if i == 7:
            # Include adapter and motor (0.53 kg) at their own COM via parallel-axis theorem.
            add = 0.53
            c = np.array([0.0, 0.0, 0.105])
            new = (mass * com + add * c) / (mass + add)
            for mi, di in [(mass, com - new), (add, c - new)]:
                I += mi * ((di @ di) * np.eye(3) - np.outer(di, di))
            I += np.diag([0.00078, 0.00081, 0.00042])
            com = new
            mass += add
        rigid(stage, path, p, R, mass, com, I, True)
        stl = (assets / f"collision/link_{i}.stl").read_bytes()
        count = int.from_bytes(stl[80:84], "little")
        tris = np.frombuffer(
            stl, offset=84, count=count, dtype=[("n", "<3f4"), ("p", "<9f4"), ("x", "<u2")]
        )["p"].reshape(-1, 3, 3)
        color = ORANGE if i in (1, 3, 5) else BASE
        m = mesh(stage, path + "/shape", tris + link["mesh_shift"], color, visuals is not None, 1.0)
        collider(m, mode="convexHull", gap=0.0002)
        if visuals is not None:
            for key in visuals.files:
                if key.startswith(f"L{i}_"):
                    mesh(
                        stage,
                        path + "/" + key,
                        visuals[key] + link["mesh_shift"],
                        {"o": ORANGE, "s": STEEL, "b": BASE}[key[-1]],
                        scale=1.0,
                    )
        if i == 0:
            j = Phys.FixedJoint.Define(stage, ARM + "/base_joint")
            j.CreateBody1Rel().SetTargets([path])
            continue
        jj = MODEL["joints"][i - 1]
        lim = np.rad2deg(LIMIT[i - 1])
        j = joint(
            stage,
            f"{ARM}/A{i}",
            f"{ARM}/link_{i - 1}",
            path,
            jj["offset"],
            jj["axis"],
            [-lim, lim],
            np.rad2deg(q[i - 1]),
        )
        Px.PhysxJointAPI.Apply(j.GetPrim()).CreateMaxJointVelocityAttr(float(np.rad2deg(SPEED[i - 1])))
    wrist = ARM + "/link_7"
    box(stage, wrist + "/adapter", [0, 0, 64], [43, 45, 58], STEEL, True)
    box(stage, wrist + "/parallel_drive", [0, 0, 117], [46, 75, 48], BASE, True)
    box(stage, wrist + "/bar", [0, 0, 146], [28, 68, 10], STEEL, True)
    H, Rh = fk(q)
    for i, sign in enumerate([1, -1]):
        f = f"{ARM}/finger_{i}"
        rigid(
            stage,
            f,
            H + Rh[:, 1] * (sign * opening),
            Rh @ FLIP,
            0.090,
            [0, 0.012 * sign, -0.012],
            np.diag([0.00004, 0.000042, 0.000018]),
            True,
        )
        joint(
            stage,
            f"{ARM}/slide_{i}",
            wrist,
            f,
            [0, 0, EE_H * 0.001],
            [0, sign, 0],
            [0.003, 0.015],
            opening * 0.001,
            True,
        )
        box(stage, f + "/rail", [0, sign * 13, -22], [23, 14, 44], BASE, True)
        box(stage, f + "/back", [0, sign * 12.25, 0], [27, 15.5, 27], STEEL, True)
        # Only the hard backing collides via PhysX. The compliant skin is handled by sim.gel.
        box(stage, f + "/gel", [0, sign * 2.25, 0], [25, 4.5, 25], GEL)
        dots = Geo.Points.Define(stage, f + "/markers")
        dots.CreatePointsAttr(
            [
                vec([a, sign * 0.00015, b])
                for a in np.linspace(-0.0115, 0.0115, 20)
                for b in np.linspace(-0.0115, 0.0115, 20)
            ]
        )
        dots.CreateWidthsAttr([0.00033])
        dots.CreateDisplayColorAttr([vec((0.03, 0.04, 0.05))])


@dataclass(frozen=True)
class PlantParams:
    seed: int = 10
    hz: int = 1000
    jitter: float = 1.0
    mu_s: float = 0.30
    mu_d: float = 0.24
    sensor_noise: float = 1.0
    rack_noise: float = 1.0
    amplitude: float = 1.0
    skin_mu: float = 0.9
    drop_rate: float = 0.008
    encoder_bias: float = 0.000011


def build(params, first=7):
    stage = Usd.Stage.CreateInMemory()
    Geo.SetStageUpAxis(stage, Geo.Tokens.z)
    Geo.SetStageMetersPerUnit(stage, 1.0)
    Phys.SetStageKilogramsPerUnit(stage, 1.0)
    stage.SetTimeCodesPerSecond(params.hz)
    w = Geo.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(w.GetPrim())
    s = Phys.Scene.Define(stage, "/World/physics")
    s.CreateGravityDirectionAttr(vec([0, 0, -1]))
    s.CreateGravityMagnitudeAttr(9.81)
    api = Px.PhysxSceneAPI.Apply(s.GetPrim())
    api.CreateEnableGPUDynamicsAttr(False)
    api.CreateBroadphaseTypeAttr("MBP")
    api.CreateTimeStepsPerSecondAttr(int(params.hz))
    api.CreateSolverTypeAttr("TGS")
    api.CreateEnableEnhancedDeterminismAttr(True)
    api.CreateFrictionOffsetThresholdAttr(0.0001)
    api.CreateFrictionCorrelationDistanceAttr(0.00018)
    api.CreateBounceThresholdAttr(0.1)
    cfg = json.loads((ROOT / "configs/resin.json").read_text())
    mat = UsdShade.Material.Define(stage, "/World/ResinSLA")
    p = Phys.MaterialAPI.Apply(mat.GetPrim())
    p.CreateStaticFrictionAttr(params.mu_s)
    p.CreateDynamicFrictionAttr(params.mu_d)
    p.CreateRestitutionAttr(cfg["restitution"])
    p.CreateDensityAttr(cfg["density_kg_m3"])
    mat.GetPrim().SetCustomDataByKey("reference", cfg["reference"])
    mat.GetPrim().SetCustomDataByKey(
        "reference_modulus_Pa", float(cfg["tensile_modulus_Pa_reference_only"])
    )
    table = (0.14, 0.20, 0.27)
    box(stage, "/World/table", [465, -80, 208], [420, 660, 26], table, True)
    # Fixed bench and feet. The tray is preloaded at measured fixture
    # tolerances, no part follows a target until the pads actually grip it.
    box(stage, "/World/benchBase", [302, -71, -14], [1020, 805, 28], (0.22, 0.26, 0.30), False)
    for i, xy in enumerate([(286, -379), (644, -379), (286, 219), (644, 219)]):
        box(stage, f"/World/leg{i}", [*xy, 97.5], [35, 35, 195], STEEL, True)
    box(
        stage, "/World/stockTray", [467, -246, RACK_Z - 18.5], [210, 210, 37], (0.38, 0.47, 0.54), True, mat
    )
    rng = np.random.default_rng(params.seed + 4197)
    shift = params.jitter * rng.uniform([-1.8, -1.8, -0.4, -1.3], [1.8, 1.8, 0.4, 1.3])
    R = rz(np.deg2rad(shift[3]))
    c = np.array([82.25, 82.25, 0.0])
    origin = BOARD + shift[:3] + c - R @ c
    x = Geo.Xform.Define(stage, "/World/FMB_small")
    pose(x, origin, R)
    data = np.load(ASSETS / "plant.npz", allow_pickle=False)
    board = mesh(stage, "/World/FMB_small/resinBoard", data["board"], (0.58, 0.64, 0.71))
    collider(board, mat, "none")
    for i, xy in enumerate([(7, 7), (157.5, 7), (7, 157.5), (157.5, 157.5)]):
        leg = origin[2] - 20.0 - 221.0
        box(stage, f"/World/FMB_small/support_{i}", [*xy, -20.0 - leg * 0.5], [12, 12, leg], STEEL, True)
    Geo.Xform.Define(stage, PINS)
    cat = catalogue()
    for t in cat:
        k = t.kind
        path = f"{PINS}/{NAMES[k]}"
        d = rng.uniform(-1, 1, 3) * params.rack_noise * np.array([0.12, 0.12, 0.20])
        rigid(
            stage,
            path,
            rack(k) + [d[0], d[1], 0.035],
            rz(np.deg2rad(d[2])),
            t.mass,
            t.com * 0.001,
            data[f"{k}_inertia"],
        )
        mesh(stage, path + "/resin", data[f"{k}_mesh"], PIGMENT[k])
        for j in range(int(data[f"{k}_count"])):
            # PhysX hull cooking has an absolute plane tolerance. Cook in a
            # larger local frame then undo the scale on the child shape. The
            # world geometry, rigid mass, inertia and CAD clearance are unchanged.
            m = mesh(
                stage,
                path + f"/shape_{j}",
                data[f"{k}_convex_{j}"],
                PIGMENT[k],
                True,
                scale=0.001 * COOK_SCALE,
            )
            m.AddScaleOp().Set(vec([1.0 / COOK_SCALE] * 3))
            collider(m, mat, "convexHull")
    q = ik(rack(first) + [0, 0, 50.0], np.eye(3))
    add_arm(stage, q, 10.0)
    dome = UsdLux.DomeLight.Define(stage, "/World/ceiling")
    dome.CreateIntensityAttr(650.0)
    return stage, q, dict(origin=origin, R=R, offset=shift)
