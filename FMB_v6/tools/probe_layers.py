"""Axial repartition of a probe's five contact lobes for shallow probing.

Each original lobe is tiled across the cap then divided into short prisms
near the leading face. The rest of the shaft is one further extrusion.
Use an origin near each patch and keep the original inertial body and CAD.
"""

import numpy as np
from scipy.spatial import ConvexHull

from tools import star_mesh
from tools.precision_caps import COOK
from tools.shoulder_mesh import extrude

MODEL = "probe_axial_v1"
DEPTHS = np.array([0.0, 0.24, 0.54, 0.94, 1.44, 2.04, 2.84, 20.0])


def center(tri):
    p = tri.reshape(-1, 3)
    return (p.min(0) + p.max(0)) * 0.5


def shapes():
    z = DEPTHS - 40.0
    for k, old, tiles in star_mesh.shapes():
        parts = []
        for original in tiles:
            v = original.reshape(-1, 3)
            poly = v[ConvexHull(v[:, :2]).vertices, :2]
            blocks = [extrude(poly, a, b) for a, b in zip(z[:-1], z[1:])]
            volume = sum(ConvexHull(t.reshape(-1, 3)).volume for t in blocks)
            if abs(volume - ConvexHull(v).volume) > 1e-7:
                raise ValueError("different volume after subdividing lobe")
            parts.extend(blocks)
        yield k, old, parts


def configure(model=MODEL):
    from sim import plant, scene

    if model != MODEL:
        raise ValueError("unknown axial probe layout")
    base = plant.build

    def build(params, first):
        stage, q, info = base(params, first)
        resin = scene.UsdShade.Material.Get(stage, "/World/ResinSLA")
        for k, old, tiles in shapes():
            path = f"{scene.PINS}/{scene.NAMES[k]}"
            for index in old:
                if not stage.RemovePrim(f"{path}/shape_{index}"):
                    raise RuntimeError("unexpected probe geometry")
            for j, tri in enumerate(tiles):
                c = center(tri)
                m = scene.mesh(
                    stage, f"{path}/probe_{j}", tri - c, scene.PIGMENT[k], True, scale=0.001 * COOK
                )
                scene.pose(m, c)
                m.AddScaleOp().Set(scene.vec([1.0 / COOK] * 3))
                scene.collider(m, resin, "convexHull")
            print("PROBE LAYERS", scene.NAMES[k], len(old), "->", len(tiles), flush=True)
        return stage, q, info

    plant.build = build
