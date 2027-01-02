"""Refine broad tip faces when touching the support plate to establish a local datum.

All cuts stay within an original shaft. Preserve the concave L by starting
with the original convex decomposition. The original meshes of the star and
AO already have many smaller pieces and are not changed by this study.
"""

import numpy as np
from scipy.spatial import ConvexHull

from blind.geometry import ASSETS, catalogue
from tools.precision_caps import COOK, patches
from tools.shoulder_mesh import extrude, halfplane

MODEL = "single_axis_gauge_v1"
KEYS = ("hexagonal", "pentagon", "rectangular", "oval", "L_shaped")


def subdivide(q):
    """Avoid introducing short edges on an already convex patch of the L."""
    lo, hi = q.min(0), q.max(0)
    axis = int(np.argmax(hi - lo))
    width = hi[axis] - lo[axis]
    if width <= 7.5:
        yield q
        return
    cuts = lo[axis] + width * np.linspace(0.35, 0.65, 81)
    score = np.min(abs(cuts[:, None] - q[None, :, axis]), axis=1)
    score -= 0.15 * abs(cuts - np.median(cuts))
    x = cuts[np.argmax(score)]
    for side in [-1, 1]:
        sub = halfplane(q, axis, x, side)
        yield from subdivide(sub[ConvexHull(sub).vertices])


def shapes():
    with np.load(ASSETS / "plant.npz", allow_pickle=False) as data:
        for t in catalogue():
            if t.stem not in KEYS:
                continue
            k = t.kind
            old, pieces = [], []
            area = 0.0
            for i in range(int(data[f"{k}_count"])):
                v = data[f"{k}_convex_{i}"].reshape(-1, 3)
                if np.isclose(v[:, 2].min(), -40.0) and np.isclose(v[:, 2].max(), -20.0):
                    old.append(i)
                    c = ConvexHull(v[:, :2])
                    area += c.volume
                    if t.stem == "L_shaped":
                        pieces.extend(subdivide(v[c.vertices, :2]))
            if t.stem != "L_shaped":
                pieces = patches(t.tips[0] - t.h[:2])
            if not old or abs(sum(ConvexHull(q).volume for q in pieces) - area) > 1e-6:
                raise ValueError("Lost or duplicated material under gauge contact")
            yield k, old, [extrude(q, -40.0, -20.0) for q in pieces]


def configure(model=MODEL):
    from sim import plant, scene

    if model != MODEL:
        raise ValueError("Unknown single shaft layout")
    base = plant.build

    def build(params, first):
        stage, q, info = base(params, first)
        resin = scene.UsdShade.Material.Get(stage, "/World/ResinSLA")
        for k, old, tiles in shapes():
            path = f"{scene.PINS}/{scene.NAMES[k]}"
            for index in old:
                if not stage.RemovePrim(f"{path}/shape_{index}"):
                    raise RuntimeError("Unexpected gauge geometry")
            for j, tri in enumerate(tiles):
                m = scene.mesh(stage, f"{path}/face_{j}", tri, scene.PIGMENT[k], True, scale=0.001 * COOK)
                m.AddScaleOp().Set(scene.vec([1.0 / COOK] * 3))
                scene.collider(m, resin, "convexHull")
            print("GAUGE", scene.NAMES[k], len(old), "->", len(tiles), flush=True)
        return stage, q, info

    plant.build = build
