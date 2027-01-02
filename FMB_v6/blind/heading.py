"""v6 local direction forecast moved ahead of N1 to align a single CAD cap.

The short slide forecasts entry, not a wall point. Once inside, the local
proposal's outward travel (-inward normal) resolves ties. No posterior means
no numerical hit probability and only a geometric fallback is available.
"""

from functools import lru_cache

import numpy as np
from scipy.spatial import cKDTree

from .geometry import bounds

STEP = 0.75
BUDGET = 9.0
HEADINGS = np.arange(0.0, 360.0, 22.5)
DIRECTIONS = np.c_[np.cos(np.deg2rad(HEADINGS)), np.sin(np.deg2rad(HEADINGS))]


def snap(vector):
    return DIRECTIONS[np.argmax(DIRECTIONS @ vector)]


def directions(track, start, nominal, *, locked=False):
    """Reproduce v6 choose_direction on the 16 bounded .75 mm rays.

    A local proposal already constrained by a particular target normal is
    not allowed to turn into a different proposal. Other azimuths compete
    at the candidate stage. For coverage, use all reachable directions.
    """
    lo, hi = bounds(track.cell)
    lo = np.maximum(lo - 2.8, 4.0)
    hi = np.minimum(hi + 2.8, 160.5)
    wall = np.where(DIRECTIONS > 0.0, hi, lo)
    lengths = np.full_like(DIRECTIONS, np.inf)
    np.divide(wall - start, DIRECTIONS, out=lengths, where=np.abs(DIRECTIONS) > 1.0e-10)
    limits = np.clip(lengths.min(1), 0.0, BUDGET)
    distances = np.minimum(np.arange(STEP, BUDGET + 1.0e-8, STEP)[None, :], limits[:, None])
    paths = start + distances[:, :, None] * DIRECTIONS[:, None]
    metrics = np.zeros((len(DIRECTIONS), 4))
    support = track.posterior
    if support is not None:
        novel = cKDTree(np.asarray(track.points)).query(paths)[0] >= 0.5
        metrics = support.slide_metrics(paths, distances, novel, BUDGET)
    # Outside the posterior support use a geometric v6 spread proposal or
    # point back into the public working region from a coverage site. A
    # previously free sample is a hint only. No invented MAP here.
    guide = nominal
    if not locked:
        ctr = (lo + hi) * 0.5
        if track.pockets:
            pockets = np.array(track.pockets)
            ctr = pockets[np.argmin(np.linalg.norm(pockets - start, axis=1))]
        if np.linalg.norm(ctr - start) > 5.0:
            guide = (ctr - start) / np.linalg.norm(ctr - start)
    align = DIRECTIONS @ guide
    eligible = np.flatnonzero(limits >= STEP)
    ranking = sorted(eligible, key=lambda i: (metrics[i, 2], align[i]), reverse=True)
    for rank, i in enumerate(ranking, 1):
        if locked and nominal @ DIRECTIONS[i] < np.cos(np.pi / 16 + 1.0e-8):
            continue
        yield (
            DIRECTIONS[i],
            dict(
                deg=float(HEADINGS[i]),
                rank=rank,
                metrics=metrics[i].tolist(),
                mode="posterior" if metrics[i, 2] > 0.0 else "geometric",
                limit_mm=float(limits[i]),
                proposal_axis=bool(locked),
                alignment=float(align[i]),
                best_gain_mm=float(metrics[ranking[0], 2]),
            ),
        )


def supported(track):
    """Only a multi-contact pose may reject a path on predicted geometry."""
    m = track.selected
    if not (track.starts and m and m.n >= 4 and m.q85 < 0.50 and m.confidence >= 0.70):
        return None
    return m


@lru_cache(None)
def footprint(kind):
    from .feature import DEPTH, TOOLS, clip, feature

    f = feature(kind)
    v = TOOLS[kind].rim - f.tip
    # Actual section of the inclined extrusion at the commanded depth.
    # The extremal vertices of the clipped polygon and both interface
    # crossings matter when the leading arc can graze two sides.
    shaft = np.split(v, np.cumsum([len(z) for z in TOOLS[kind].tips])[:-1])[f.shaft]
    low, _, changes = clip(shaft, shaft @ f.Q[2], DEPTH)
    if changes != 2:
        raise ValueError("disconnected cap")
    w = low @ f.Q.T
    h = (DEPTH - w[:, 2]) / f.Q[2, 2]
    xy = w[:, :2] + h[:, None] * f.Q[:2, 2]
    ids = np.unique(np.argmax(xy @ DIRECTIONS.T, axis=0))
    return xy[ids]


def wall_window(track, tool, origin, direction, length):
    """Predict a physical first crossing, never add a point or a free sample.

    The leading cap must fit inside the inferred aperture before the end
    of the entry stroke. Its first outgoing crossing must be reachable in
    the certified corridor. A shallow glancing ray is a poor pivot on a
    round lobe. If support is weak, keep the original exploratory option.
    """
    from .manifold_v6 import _project

    m = supported(track)
    if m is None:
        return True, None
    # Remove the need to plan a rotor change on contact. All samples use
    # exactly the intended heading and the cutter from the public CAD.
    q = np.array([direction, [-direction[1], direction[0]]])
    s = np.r_[np.arange(0.0, length - 1e-8, STEP), length]
    dx = footprint(tool.kind) @ q
    path = origin + s[:, None, None] * direction + dx[None]
    profile = track.profiles[m.kind]
    field = _project(m.pose[None, :], path.reshape(-1, 2), profile.segments)[0]
    field = field.reshape(len(s), len(dx), 4)
    outer = field[np.arange(len(s)), field[:, :, 0].argmax(1)]
    free = np.flatnonzero((s <= BUDGET - 1.50) & (outer[:, 0] <= -0.10))
    if not len(free):
        return False, None
    i = free[0]
    exits = np.flatnonzero((s > s[i]) & (outer[:, 0] >= 0.0))
    if not len(exits):
        return False, None
    j = exits[0]
    incidence = float(-outer[j, 1:3] @ direction)
    if s[j] - s[i] < (1.50 if i else STEP) or incidence < 0.48:
        return False, None
    # Conservative screen for normal incidence. The live 0.48 mm support
    # check remains mandatory for *every* multi-shaft pivot.
    if len(tool.tips) > 1 and incidence < 0.90:
        return False, None
    est = path[j, np.argmax(field[j, :, 0])]
    if len(track.points) and np.min(np.linalg.norm(est - np.asarray(track.points), axis=1)) < 0.95:
        return False, None
    return True, dict(
        forecast_kind=m.kind,
        clear_at_mm=float(s[i]),
        first_exit_mm=float(s[j]),
        incidence=incidence,
        prior_count=m.n,
    )
