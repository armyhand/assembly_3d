"""Local collision partition of the remaining wide shoulder and gauge faces.

Each cell is an extrusion of an exact convex patch. Split the leading layer
so the numeric collision model can resolve a small contact next to a hole.
The original render geometry, part transforms, mass properties, pad model
and controller remain unchanged. No shape extends beyond the source CAD.
"""

import numpy as np
from scipy.spatial import ConvexHull

from blind.geometry import ASSETS, catalogue
from tools import shoulder_mesh, single_caps
from tools.precision_caps import COOK, patches
from tools.probe_layers import center
from tools.shoulder_mesh import extrude

MODEL = "bearing_prisms_v1"


def layers(tiles, thickness=0.46):
    out = []
    for tri in tiles:
        v = tri.reshape(-1, 3)
        poly = v[ConvexHull(v[:, :2]).vertices, :2]
        lo, hi = v[:, 2].min(), v[:, 2].max()
        if hi - lo <= thickness:
            raise ValueError("thin layer beyond source body")
        parts = [extrude(poly, lo, lo + thickness), extrude(poly, lo + thickness, hi)]
        error = sum(ConvexHull(a.reshape(-1, 3)).volume for a in parts) - ConvexHull(v).volume
        if abs(error) > 1.0e-7:
            raise ValueError("layer repartition changes volume")
        out.extend(parts)
    return out


def partition():
    with np.load(ASSETS / "plant.npz", allow_pickle=False) as data:
        for t in catalogue():
            if t.stem in shoulder_mesh.GRID:
                continue
            k = t.kind
            old = []
            total = 0.0
            for i in range(int(data[f"{k}_count"])):
                v = data[f"{k}_convex_{i}"].reshape(-1, 3)
                if np.isclose(v[:, 2].min(), -20.0) and np.isclose(v[:, 2].max(), -15.0):
                    old.append("shape_" + str(i))
                    total += ConvexHull(v).volume
            new = layers([extrude(a) for a in patches(t.shoulder)])
            if not old or abs(sum(ConvexHull(a.reshape(-1, 3)).volume for a in new) - total) > 1.0e-5:
                raise ValueError("shoulder volume differs from original")
            yield k, old, new
    for k, _, tiles in single_caps.shapes():
        yield k, ["face_" + str(i) for i in range(len(tiles))], layers(tiles)


def shapes():
    by_part = {}
    for k, old, new in partition():
        before, after = by_part.setdefault(k, ([], []))
        before.extend(old)
        after.extend(new)
    for k, (before, after) in by_part.items():
        yield k, before, after


def configure(model=MODEL):
    from sim import plant, scene

    if model != MODEL:
        raise ValueError("unknown bearing layout")
    base = plant.build

    def build(params, first):
        stage, q, info = base(params, first)
        resin = scene.UsdShade.Material.Get(stage, "/World/ResinSLA")
        for k, old, parts in shapes():
            path = f"{scene.PINS}/{scene.NAMES[k]}"
            for key in old:
                if not stage.RemovePrim(path + "/" + key):
                    raise RuntimeError("missing source bearing cell " + key)
            for j, tri in enumerate(parts):
                c = center(tri)
                m = scene.mesh(
                    stage, f"{path}/bearing_{j}", tri - c, scene.PIGMENT[k], True, scale=0.001 * COOK
                )
                scene.pose(m, c)
                m.AddScaleOp().Set(scene.vec([1.0 / COOK] * 3))
                scene.collider(m, resin, "convexHull")
            print("BEARING LAYERS", scene.NAMES[k], len(old), "->", len(parts), flush=True)
        return stage, q, info

    plant.build = build
