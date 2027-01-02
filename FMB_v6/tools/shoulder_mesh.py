"""Repartition the bearing plates of multi-shaft pegs, without changing their CAD.

Long cap faces spanning several through-holes can lead to sparse contact patches
in rigid convex vs. triangle collision. Clip the convex shoulder prism into a
regular grid. Only internal faces are added. No collision, pose, or force data
are sent to the controller. All units in this module are mm.
"""

import numpy as np
from scipy.spatial import ConvexHull

from blind.geometry import ASSETS, catalogue

GRID = {"double": (8, 4), "trible": (8, 8)}
MODEL = "multi_axis_tiles_v1"


def halfplane(v, axis, x, sign):
    if not len(v):
        return v
    h = sign * (v[:, axis] - x)
    if h.max() <= 1.0e-9:
        return np.empty((0, 2))
    if h.min() >= -1.0e-9:
        return v
    cells = []
    for j in range(len(v)):
        if (h[j - 1] < 0.0) != (h[j] < 0.0):
            d = h[j - 1] / (h[j - 1] - h[j])
            cells.append(v[j - 1] + d * (v[j] - v[j - 1]))
        if h[j] >= 0.0:
            cells.append(v[j])
    p = np.array(cells)
    return p[np.linalg.norm(p - np.roll(p, 1, axis=0), axis=1) > 1e-8]


def partition(tool):
    nx, ny = GRID[tool.stem]
    original = tool.shoulder
    hull = ConvexHull(original)
    poly = original[hull.vertices]
    # Do not silently fill concavities if an alternative CAD is substituted.
    area = np.abs(np.linalg.det(np.stack([original, np.roll(original, 1, axis=0)], axis=1)).sum()) / 2
    if abs(area - hull.volume) > 1.0e-6:
        raise ValueError("Shoulder is not convex")
    a, b = poly.min(0), poly.max(0)
    xs = np.linspace(a[0], b[0], nx + 1)
    ys = np.linspace(a[1], b[1], ny + 1)
    tiles = []
    for x0, x1 in zip(xs[:-1], xs[1:]):
        v = halfplane(halfplane(poly, 0, x0, 1), 0, x1, -1)
        for y0, y1 in zip(ys[:-1], ys[1:]):
            u = halfplane(halfplane(v, 1, y0, 1), 1, y1, -1)
            if len(u) >= 3:
                c = ConvexHull(u)
                if len(c.vertices) > 24 or c.volume < 0.001:
                    raise ValueError("Degenerate contact patch")
                tiles.append(u[c.vertices])
    if abs(sum(ConvexHull(v).volume for v in tiles) - area) > 1e-6:
        raise ValueError("Area changed in partition")
    return tiles


def extrude(q, lo=-20.0, hi=-15.0):
    p = np.vstack([np.c_[q, np.full(len(q), z)] for z in [lo, hi]])
    hull = ConvexHull(p)
    tri = p[hull.simplices]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    flip = (cross * hull.equations[:, :3]).sum(1) < 0.0
    tri[flip] = tri[flip, ::-1]
    return tri


def shapes():
    with np.load(ASSETS / "plant.npz", allow_pickle=False) as data:
        for t in catalogue():
            if t.stem not in GRID:
                continue
            k = t.kind
            old = []
            for i in range(int(data[f"{k}_count"])):
                v = data[f"{k}_convex_{i}"][:, :, 2]
                if np.isclose(v.min(), -20.0) and np.isclose(v.max(), -15.0):
                    old.append(i)
            if not old:
                raise ValueError("No matching bearing plate")
            yield k, old, [extrude(a) for a in partition(t)]


def configure(model=MODEL):
    from sim import plant, scene

    if model != MODEL:
        raise ValueError(f"Unknown bearing contact model {model}")
    base = plant.build

    def build(params, first):
        stage, q, info = base(params, first)
        resin = scene.UsdShade.Material.Get(stage, "/World/ResinSLA")
        for k, old, tiles in shapes():
            path = f"{scene.PINS}/{scene.NAMES[k]}"
            for index in old:
                if not stage.RemovePrim(f"{path}/shape_{index}"):
                    raise RuntimeError("Unexpected shoulder geometry")
            for j, tri in enumerate(tiles):
                m = scene.mesh(
                    stage, f"{path}/tile_{j}", tri, scene.PIGMENT[k], True, scale=0.001 * scene.COOK_SCALE
                )
                m.AddScaleOp().Set(scene.vec([1.0 / scene.COOK_SCALE] * 3))
                scene.collider(m, resin, "convexHull")
            print("BEARING", scene.NAMES[k], len(old), "->", len(tiles), flush=True)
        return stage, q, info

    plant.build = build
