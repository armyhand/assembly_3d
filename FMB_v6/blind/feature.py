"""A fixed downward feature per held CAD, independent of station and readings.

All dimensions in mm. H azimuth is the bisector of the leading corner or
outward normal of the selected arc. +X in the tilted frame is the scan axis.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .geometry import catalogue, ry, rz

# stem -> (H azimuth, inclination from vertical). Select one physical lobe
# even when the catalogue describes several interchangeable corners or shafts.
SPEC = {
    "star": (0, 0.47),
    "ao": (45, 0.455),
    "pentagon": (20, 0.455),
    "trible": (-60, 0.425),
    "double": (135, 0.455),
    "L_shaped": (45, 0.455),
    "hexagonal": (0, 0.47),
    "rectangular": (45, 0.455),
    "oval": (90, 0.47),
}
DEPTH = 0.64
SIDE_LIMIT = 0.28
CAP_BACK = 7.5
CAP_UP = 4.0
VERTICAL_RESERVE = 0.25
PIVOT = 2 * np.sin(np.deg2rad(1.30) / 2)
TOOLS = catalogue()


@dataclass(frozen=True)
class Feature:
    angle: int
    tilt: float
    Q: np.ndarray
    tip: np.ndarray
    index: int
    shaft: int
    width: float
    rest: np.ndarray
    gap: float
    protected: float
    other_shaft: float | None


def clip(v, depth, limit):
    """Boundary vertices of the clipped planar set, including edge crossings."""
    low = depth < limit
    cross = low != np.roll(low, -1)
    x = v[cross]
    t = (limit - depth[cross]) / (np.roll(depth, -1)[cross] - depth[cross])
    cut = x + t[:, None] * (np.roll(v, -1, axis=0)[cross] - x)
    return np.vstack([v[low], cut]), np.vstack([v[~low], cut]), int(cross.sum())


def lower_bound(v, tip, Q):
    # For both pivot axes include any point within the 15 mm lever guard.
    # A linear height minus a norm is concave, so testing vertices suffices.
    x = v - tip
    return float(np.min(x @ Q[2] - PIVOT * (np.linalg.norm(x, axis=1) + 15.0)) - VERTICAL_RESERVE)


@lru_cache(None)
def feature(kind):
    tool = TOOLS[kind]
    angle, tilt = SPEC[tool.stem]
    A = rz(-np.deg2rad(angle))
    Q = ry(tilt) @ A
    r = tool.rim
    j = int(np.argmin(r @ Q[2]))
    tip = r[j].copy()
    loops = np.split(r, np.cumsum([len(x) for x in tool.tips])[:-1])
    rest, other, chosen = [], [], []
    for i, v in enumerate(loops):
        back = (tip - v) @ A[0]
        cap, away, crossings = clip(v, back, CAP_BACK)
        if len(cap):
            if crossings != 2 or len(chosen):
                raise ValueError("nonunique leading feature in " + tool.stem)
            chosen.append(i)
            rest.append(cap + [0.0, 0.0, CAP_UP])
            cut, _, count = clip(v, (v - tip) @ Q[2], DEPTH + 0.12)
            if count != 2:
                raise ValueError("disconnected shallow projection")
            width = float(np.max(np.abs((cut - tip) @ Q[1])))
        else:
            other.append(float(np.min((v - tip) @ Q[2])))
        rest.append(away)
    # The axial derivative of the height exceeds the maximum possible
    # reduction from rotation, so only the lower faces of prisms are needed.
    rest = np.vstack(rest)
    gap = float(np.min((rest - tip) @ Q[2]))
    bound = lower_bound(rest, tip, Q)
    if bound < 3 * DEPTH or width > 11.5:
        raise ValueError("insufficient isolated cap clearance for " + tool.stem)
    return Feature(angle, tilt, Q, tip, j, chosen[0], width, rest, gap, bound, min(other, default=None))
