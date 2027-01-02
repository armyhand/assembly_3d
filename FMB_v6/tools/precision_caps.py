"""Exact CAD subdivision for the five shafts carried by multi-axis parts.

More than one convex face now spans a typical 6 mm support. Projected
openings, inertia, mass, grip frame and controller geometry are unmodified.
"""

import numpy as np
from scipy.spatial import ConvexHull

from blind.geometry import ASSETS, catalogue
from tools.shoulder_mesh import extrude, halfplane

MODEL = "multi_axis_caps_precise_v2"


COOK = 200.0


def cuts(v):
    """Shift only internal grid lines, keeping them clear of CAD vertices.

    A uniform grid sometimes leaves an edge shorter than 0.1 mm, small
    enough for PhysX to discard a vertex. Each cut stays within 17% of
    one pitch from its regular position. The modest linear penalty
    prefers the original position when edge distances are similar.
    """
    c = np.linspace(v.min(), v.max(), 7)
    step = c[1] - c[0]
    for j in range(1, 6):
        candidates = np.linspace(c[j] - step * 0.17, c[j] + step * 0.17, 501)
        distance = abs(candidates[:, None] - v[None, :]).min(axis=1)
        c[j] = candidates[np.argmax(distance - 0.22 * abs(candidates - c[j]))]
    return c


def patches(poly):
    hull = ConvexHull(poly)
    area = abs(np.linalg.det(np.stack([poly, np.roll(poly, 1, axis=0)], axis=1)).sum()) / 2
    if abs(area - hull.volume) > 1e-6:
        raise ValueError("Expected a convex shaft")
    loop = poly[hull.vertices]
    xs, ys = cuts(loop[:, 0]), cuts(loop[:, 1])
    regions = []
    for x0, x1 in zip(xs[:-1], xs[1:]):
        strip = halfplane(halfplane(loop, 0, x0, 1), 0, x1, -1)
        for y0, y1 in zip(ys[:-1], ys[1:]):
            q = halfplane(halfplane(strip, 1, y0, 1), 1, y1, -1)
            if len(q) < 3:
                continue
            sub = ConvexHull(q)
            if sub.volume < 0.001 or len(sub.vertices) > 24:
                raise ValueError("degenerate end-cap cell")
            regions.append(q[sub.vertices])
    if abs(sum(ConvexHull(q).volume for q in regions) - area) >= 1e-6:
        raise ValueError("Changed shaft area")
    return regions


def shapes():
    with np.load(ASSETS / "plant.npz", allow_pickle=False) as data:
        for t in catalogue():
            if len(t.tips) <= 1:
                continue
            k = t.kind
            old = []
            for i in range(int(data[f"{k}_count"])):
                v = data[f"{k}_convex_{i}"][:, :, 2]
                if np.isclose(v.min(), -40.0) and np.isclose(v.max(), -20.0):
                    old.append(i)
            if not old:
                raise ValueError("Missing shaft")
            yield k, old, [extrude(a, -40.0, -20.0) for loop in t.tips for a in patches(loop - t.h[:2])]


def configure(model=MODEL):
    from sim import plant, scene

    if model != MODEL:
        raise ValueError("Unknown shaft layout")
    base = plant.build

    def build(params, first):
        stage, q, info = base(params, first)
        resin = scene.UsdShade.Material.Get(stage, "/World/ResinSLA")
        for k, old, tiles in shapes():
            path = f"{scene.PINS}/{scene.NAMES[k]}"
            for index in old:
                if not stage.RemovePrim(f"{path}/shape_{index}"):
                    raise RuntimeError("Unexpected shaft geometry")
            for j, tri in enumerate(tiles):
                m = scene.mesh(stage, f"{path}/cap_{j}", tri, scene.PIGMENT[k], True, scale=0.001 * COOK)
                m.AddScaleOp().Set(scene.vec([1.0 / COOK] * 3))
                scene.collider(m, resin, "convexHull")
            print("SHAFT", scene.NAMES[k], len(old), "->", len(tiles), flush=True)
        return stage, q, info

    plant.build = build
