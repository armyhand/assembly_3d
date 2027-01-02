"""Physical workpiece changes for out-of-catalogue tests only.

The controller keeps assets/catalogue.npz. The evaluator uses these same physical
profiles *after* completing blind control. Do not import this from blind/.
"""

import hashlib

import numpy as np
from scipy.spatial import cKDTree

from blind.geometry import ASSETS, catalogue, rz

# Positive angle about the centre, looking down from +Z. This is a machining
# sensitivity test, not a measured tolerance law for any resin or printer.
VARIANTS = {
    "quarter": (90, 1.0),
    "half": (180, 1.0),
    "clockwise": (-90, 1.0),
    "narrow05": (0, 0.995),
    "narrow10": (0, 0.990),
    "compound": (-90, 0.990),
}


def parameters(key):
    turn, scale = VARIANTS[key]
    return dict(name=key, yaw_deg=turn, opening_scale=scale)


def transformed_holes(tool, spec):
    # About each opening's local bounding-box centre (no inter-axis shrink).
    f = float(spec["opening_scale"])
    if f == 1:
        return tool.holes
    result = []
    for h in tool.holes:
        center = (h.min(0) + h.max(0)) / 2.0
        result.append(h + (f - 1) * (h - center))
    return tuple(result)


def transform_fixture(origin, R, shift, spec):
    c = np.array([82.25, 82.25, 0.0])
    V = R @ rz(np.deg2rad(spec["yaw_deg"]))
    return dict(origin=origin + (R - V) @ c, R=V, offset=shift + [0.0, 0.0, 0.0, spec["yaw_deg"]])


def normals(triangles):
    return np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])


def volume(tri):
    return np.sum(tri[:, 0] * np.cross(tri[:, 1], tri[:, 2])) / 6


def area(loop):
    return abs(np.sum(loop[:, 0] * np.roll(loop[:, 1], -1) - loop[:, 1] * np.roll(loop[:, 0], -1))) / 2


def check_edges(inverse):
    # Check every pair of non-adjacent projected edges for crossings or touches.
    # Crossings between top and bottom are accounted for by identical extrusion.
    ii = inverse.reshape(-1, 3)
    edges = np.stack((ii, np.roll(ii, -1, 1)), axis=-1).reshape(-1, 2)
    directed = np.unique(edges, axis=0)
    undirected, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    if len(directed) != len(edges) or not np.all(counts == 2):
        raise ValueError("mesh is not an oriented, watertight 2-manifold")
    return undirected


def check_planar(vertices, edges):
    top = edges[np.all(vertices[edges, 2] == 0.0, axis=1)]
    a, b = vertices[top[:, 0], :2], vertices[top[:, 1], :2]
    lo, hi = np.minimum(a, b), np.maximum(a, b)

    def cross(x, y):
        return x[..., 0] * y[..., 1] - x[..., 1] * y[..., 0]

    for i, (x, y) in enumerate(top):
        overlap = np.all((hi[i] >= lo[:i]) & (lo[i] <= hi[:i]), axis=1)
        candidates = np.flatnonzero(overlap & np.all((top[:i] != x) & (top[:i] != y), axis=1))
        if len(candidates):
            c, d = a[candidates], b[candidates]
            hit = (cross(b[i] - a[i], c - a[i]) * cross(b[i] - a[i], d - a[i]) <= 0.0) & (
                cross(d - c, a[i] - c) * cross(d - c, b[i] - c) <= 0.0
            )
            if hit.any():
                raise ValueError("crossing or touching projected board edges")
    return len(top)


def modified_board(spec, validate=True):
    with np.load(ASSETS / "plant.npz", allow_pickle=False) as cad:
        base = cad["board"]
        vertices, inverse = np.unique(base.reshape(-1, 3), axis=0, return_inverse=True)
        xy, columns = np.unique(vertices[:, :2], axis=0, return_inverse=True)
        tree = cKDTree(xy)
        delta = np.zeros_like(xy)
        used = set()
        increase = 0.0
        for t in catalogue():
            k = t.kind
            R, c = cad[f"{k}_rotation"][:2, :2], cad[f"{k}_centre"]
            for h, deformed in zip(t.holes, transformed_holes(t, spec)):
                d, idx = tree.query(h @ R.T + c)
                if max(d) > 1e-8 or len(set(idx)) != len(idx) or used.intersection(idx):
                    raise ValueError("ambiguous bore vertex")
                used.update(idx)
                delta[idx] = (deformed - h) @ R.T
                increase += 20 * (area(h) - area(deformed))
        if len(used) != 837:
            raise ValueError("mismatched FMB geometry")
        vertices[:, :2] += delta[columns.ravel()]
        tri = vertices[inverse].reshape(base.shape)
        if not (np.sum(normals(tri) * normals(base), axis=1) > 0).all():
            raise ValueError("flipped triangle")
        if abs(volume(tri) - volume(base) - increase) > 1.0e-6:
            raise ValueError("volume and bore area disagree")
        n = check_planar(vertices, check_edges(inverse)) if validate else None
        return tri, dict(
            physical_geometry=spec,
            volume_mm3=volume(tri),
            delta_mm3=increase,
            max_vertex_motion_mm=np.linalg.norm(delta, axis=1).max(),
            top_edges_checked=n,
            moved_xy=int(np.sum(np.linalg.norm(delta, axis=1) > 0.0)),
            sha256=hashlib.sha256(tri.tobytes()).hexdigest(),
        )


def configure(spec):
    from sim import plant, scene

    if parameters(spec["name"]) != spec:
        raise ValueError("geometry test definition mismatch")
    original = plant.build

    def modified(params, first):
        stage, q, info = original(params, first)
        t = transform_fixture(info["origin"], info["R"], info["offset"], spec)
        if spec["yaw_deg"]:
            panel = stage.GetPrimAtPath("/World/FMB_small")
            panel.GetAttribute("xformOp:translate").Set(scene.Gf.Vec3d(*map(float, t["origin"] * 0.001)))
            panel.GetAttribute("xformOp:orient").Set(scene.quat(t["R"]))
        if spec["opening_scale"] != 1.0:
            tri, check = modified_board(spec)
            path = "/World/FMB_small/resinBoard"
            # Preserve the exact triangle order; replace only points and indices.
            shape = scene.Geo.Mesh.Get(stage, path)
            points, index = np.unique(tri.reshape(-1, 3), axis=0, return_inverse=True)
            pts = np.ascontiguousarray(points * 0.001, dtype=np.float32)
            shape.GetPointsAttr().Set(scene.Vt.Vec3fArray.FromNumpy(pts))
            shape.GetFaceVertexIndicesAttr().Set(
                scene.Vt.IntArray.FromNumpy(index.ravel().astype(np.int32))
            )
            print("BOARD CHECK", check, flush=True)
        return stage, q, t

    plant.build = modified
