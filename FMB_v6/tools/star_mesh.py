"""Partition only the five broad convex lobes of the FMB_small probe.

New vertical interfaces are internal. No change to a tooth, centre region,
handle, mass, inertia, contact offset or the supplied profile. Check every
replacement convex polytope after cooking with tools.check_tiles --star.
"""

import numpy as np
from scipy.spatial import ConvexHull

from blind.geometry import ASSETS
from tools.precision_caps import COOK
from tools.shoulder_mesh import extrude
from tools.single_caps import subdivide

MODEL = "five_probe_lobes_v1"


def shapes():
    with np.load(ASSETS / "plant.npz", allow_pickle=False) as data:
        k = 7
        old, tiles = [], []
        for i in range(int(data[f"{k}_count"])):
            v = data[f"{k}_convex_{i}"].reshape(-1, 3)
            if not np.allclose([v[:, 2].min(), v[:, 2].max()], [-40.0, -20.0]):
                continue
            c = ConvexHull(v[:, :2])
            if not 90.0 < c.volume < 100.0:
                continue
            old.append(i)
            part = list(subdivide(v[c.vertices, :2]))
            if abs(c.volume - sum(ConvexHull(a).volume for a in part)) > 1e-7:
                raise ValueError("different partition area")
            for a in part:
                if (a @ c.equations[:, :2].T + c.equations[:, 2]).max() > 1e-7:
                    raise ValueError("surface moved outside the CAD")
                tiles.append(extrude(a, -40.0, -20.0))
        if len(old) != 5:
            raise ValueError("unexpected tooth count")
        yield k, old, tiles


def configure(model=MODEL):
    from sim import plant, scene

    if model != MODEL:
        raise ValueError("unknown star layout")
    base = plant.build

    def build(params, first):
        stage, q, info = base(params, first)
        resin = scene.UsdShade.Material.Get(stage, "/World/ResinSLA")
        for k, old, tiles in shapes():
            path = f"{scene.PINS}/{scene.NAMES[k]}"
            for index in old:
                if not stage.RemovePrim(f"{path}/shape_{index}"):
                    raise RuntimeError("unexpected star geometry")
            for j, tri in enumerate(tiles):
                m = scene.mesh(stage, f"{path}/lobe_{j}", tri, scene.PIGMENT[k], True, scale=0.001 * COOK)
                m.AddScaleOp().Set(scene.vec([1.0 / COOK] * 3))
                scene.collider(m, resin, "convexHull")
            print("LOBE", scene.NAMES[k], len(old), "->", len(tiles), flush=True)
        return stage, q, info

    plant.build = build
