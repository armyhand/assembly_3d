"""Bounds for each iiwa link derived from the public collision STLs.

Use the union of workpiece, table, legs, rack and all occupied cells as a
conservative workspace box. The fingers/adapter have a separate, tighter test.
"""

from functools import lru_cache

import numpy as np
from numba import njit

from .geometry import ASSETS
from .kin import MODEL, OFFSETS
from .motion import GuardStop


@lru_cache(None)
def link_bounds():
    out = []
    for i, link in enumerate(MODEL["links"]):
        data = (ASSETS / f"iiwa14/collision/link_{i}.stl").read_bytes()
        v = np.frombuffer(
            data,
            offset=84,
            count=int.from_bytes(data[80:84], "little"),
            dtype=[("n", "<3f4"), ("p", "<9f4"), ("x", "<u2")],
        )["p"]
        xyz = (v.reshape(-1, 3) + link["mesh_shift"]) * 1000
        lo, hi = xyz.min(0), xyz.max(0)
        out.append(np.r_[(lo + hi) / 2, (hi - lo) / 2])
    return np.array(out)


@njit(cache=True)
def _bounds(q, model, offsets):
    p = np.zeros(3)
    R = np.eye(3)
    b = np.empty((8, 6))
    for i in range(8):
        if i:
            j = i - 1
            p += R @ offsets[j]
            u = -q[j] if j == 3 else q[j]
            c = np.cos(u)
            s = np.sin(u)
            if j % 2:
                R = R @ np.array(((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c)))
            else:
                R = R @ np.array(((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0)))
        origin = p + R @ model[i, :3]
        rad = np.abs(R) @ model[i, 3:]
        b[i, :3] = origin - rad
        b[i, 3:] = origin + rad
    return b


@njit(cache=True)
def _chain(qs, model, offsets):
    lo = np.array([250.0, -415.0, -2.0])
    hi = np.array([680.0, 255.0, 329.0])
    prev = _bounds(qs[0], model, offsets)
    best = 1.0e6
    for n in range(1, len(qs)):
        curr = _bounds(qs[n], model, offsets)
        # For straight joint interpolation, a point on any link deviates from
        # its chord by at most L*(sum |dq|)^2/8, L bounds the full chain.
        pad = 1650.0 * np.sum(np.abs(qs[n] - qs[n - 1])) ** 2 / 8.0 + 1.0
        for i in range(8):
            gap = -1.0e6
            for j in range(3):
                gap = max(
                    gap, lo[j] - max(prev[i, 3 + j], curr[i, 3 + j]), min(prev[i, j], curr[i, j]) - hi[j]
                )
            best = min(best, gap - pad)
        prev = curr
    return best


def preview(qs):
    return float(_chain(np.ascontiguousarray(qs), link_bounds(), OFFSETS))


def segment(start, end):
    g = preview(np.stack((start, end)))
    if g <= 0:
        raise GuardStop("iiwa swept link envelope is not clear of workcell")
    return g
