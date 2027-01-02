"""Conservative geometric motion certificates using measured poses and public CAD only.

World coordinates in mm, z relative to the measured horizontal plate when computing
projections. Nothing here can access the hidden board shape or physics engine.
"""

from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from .geometry import BOARD, catalogue, ry, rz, wrap
from .kin import LIMIT, ik
from .motion import GuardStop

# Directional separation is sufficient, not necessary. Each support bound is
# valid on the entire convex hull and the WHOLE line segment between its ends.
AZ = np.arange(32) * 2 * np.pi / 32
DIR = np.vstack(
    [
        np.column_stack((np.cos(AZ) * np.cos(a), np.sin(AZ) * np.cos(a), np.full_like(AZ, np.sin(a))))
        for a in np.deg2rad([0.0, 15.0, 30.0, 45.0, 60.0, 75.0])
    ]
    + [np.array([[0.0, 0.0, 1.0]])]
)
EYE = np.eye(3)
CAT = catalogue()
PIVOT = 2 * np.sin(np.deg2rad(1.30) / 2)


def prism(q, z0, z1):
    p = np.asarray(q)
    p = p[ConvexHull(p).vertices]
    return np.vstack([np.c_[p, np.full(len(p), z)] for z in [z0, z1]])


def box(lo, hi):
    return np.array(list(product(*zip(lo, hi))), float)


@lru_cache(None)
def solid(k):
    t = CAT[k]
    return tuple(prism(p - t.h[:2], -40.0, -20.0) for p in t.tips) + (
        prism(t.shoulder, -20.0, -15.0),
        box([-15.0, -6.0, -15.0], [15.0, 6.0, 15.0]),
    )


@lru_cache(None)
def jaws(opened):
    # Conservative union for each side over the actual slide stroke. Include
    # elastomer, backing, rails, crossbar, motor and flange adapter.
    reach = 10.4 if opened else 5.85
    bits = []
    for sign in [-1, 1]:
        for a, b in [
            ([-13.55, 3.0, -13.55], [13.55, reach + 20.05, 13.55]),
            ([-11.55, 9.0, 0.0], [11.55, reach + 20.05, 44.1]),
        ]:
            bits.append(box(a, b) * np.array([1.0, sign, 1.0]))
    return tuple(bits) + (
        box([-14, -34, 44], [14, 34, 54]),
        box([-23, -37.5, 54], [23, 37.5, 102]),
        box([-21.5, -22.5, 102], [21.5, 22.5, 160]),
    )


@dataclass
class Block:
    kind: int
    cell: int
    h: np.ndarray  # measured H in world XY, measured z relative to plate
    R: np.ndarray
    pad: float
    top: float
    supports: np.ndarray

    def record(self):
        return dict(
            kind=self.kind,
            cell=self.cell,
            H_relative_z=self.h,
            R=self.R,
            horizontal_guard_mm=self.pad,
            top_bound_mm=self.top,
        )


def block(match, R, h=None):
    t = CAT[match.kind]
    if h is None:
        h = np.r_[BOARD[:2] + match.pose[:2], -t.depth] + R @ t.h
    # combined held-part/seat uncertainty, clearance in the opening, drift after
    # unclamping and actuator reserve. Not claimed as a probabilistic guarantee.
    pad = max(1.60, 0.93 + 2 * match.pose_sigma + 2 * 17 * match.yaw_sigma)
    pieces = [h + c @ R.T for c in solid(t.kind)]
    supports = np.stack([(v @ DIR.T).max(0) for v in pieces])
    return Block(
        t.kind, match.cell, h, R, float(pad), float(max(v[:, 2].max() for v in pieces) + 0.55), supports
    )


def height(tool, placed):
    # Moving centre is above the worst oriented tool, not just its upright tip.
    rzmax = max(np.linalg.norm(x, axis=1).max() for x in solid(tool.kind))
    return float(max(55.0, max([o.top for o in placed] + [0.0]) + rzmax + 7.5))


def separates(bodies, pos, R, placed, sweep, length, *, pivot_tip=None, lateral=0.0, zreserve=0.55):
    """Maximum safe prefix of a linear sweep and all of its vertical approaches.

    For a direction n with n_z>=0, lifting the moving part cannot reduce
    min(n.X)-max(n.Y). Inflate the whole body for either pivot (they return
    individually), braking and optional unload relief. Obstacle layers stay
    separate. No direction proves clearance => infeasible, never guessed free.
    """
    if not placed:
        return float(length), 100.0
    nearby = [o for o in placed if np.linalg.norm(o.h[:2] - pos[:2]) <= 111.0 + length]
    if not nearby:
        return float(length), 100.0
    U = DIR @ R
    linear = np.minimum(DIR[:, :2] @ np.asarray(sweep), 0.0)
    radial = np.hypot(DIR[:, 0], DIR[:, 1])
    obs = np.vstack([o.supports + (o.pad + lateral) * radial + zreserve * DIR[:, 2] for o in nearby])
    high = max(o.top for o in nearby)
    all_gaps = []
    for part in bodies:
        # Radius includes uncertainty in the contact position within the
        # clipped leading section. Reject a requested pivot outside that ball.
        extra = (
            0.0 if pivot_tip is None else PIVOT * (np.linalg.norm(part - pivot_tip, axis=1).max() + 15.0)
        )
        if pos[2] + np.min(part @ R[2]) > high + zreserve + extra:
            continue
        plane = pos @ DIR.T + (part @ U.T).min(0) - extra
        gaps = plane[None, :] - obs
        if np.any(gaps.max(1) < 0.0):
            return -1.0, float(gaps.max(1).min())
        all_gaps.append(gaps)
    if not all_gaps:
        return float(length), 100.0
    gaps = np.vstack(all_gaps)
    if length > 0.0:
        loss = np.maximum(1.0e-12, -linear)
        max_len = np.max(gaps / loss, axis=1).min()
        length = min(length, max_len - 0.02)
    return float(length), float((gaps + linear * length).max(1).min())


def insertion_clearance(tool, xy, R, placed, lateral=0.0):
    pos = np.r_[BOARD[:2] + xy, -tool.depth - 0.33] + R @ tool.h
    return separates(
        solid(tool.kind) + jaws(True), pos, R, placed, (0.0, 0.0), 0.0, lateral=lateral, zreserve=0.58
    )[1]


def tap_clearance(tool, base, R, placed, v, plane):
    center = np.r_[base[:2] - v, base[2] - plane - 1.43]
    return (
        separates(solid(tool.kind) + jaws(False), center, R, placed, 2.0 * v, 1.0, zreserve=0.6)[0]
        >= 1.0 - 1.0e-7
    )


@lru_cache(None)
def faces(kind, tilt, depth):
    """v6 azimuth search on a 5 degree grid with physical support checks."""
    t = CAT[kind]
    pts = t.rim
    entries = []
    for i in range(72):
        local = i * np.pi / 36
        Q = ry(tilt) @ rz(-local)
        v = pts @ Q.T
        j = int(np.argmin(v[:, 2]))
        dz = v[:, 2] - v[j, 2]
        # Require a single connected low feature, even through tracking error.
        bands = 0
        for segment in np.split(dz, np.cumsum([len(x) for x in t.tips])[:-1]):
            mask = segment < depth + 0.34
            bands += int(np.sum((~mask) & np.roll(mask, -1))) + int(mask.all())
        if bands != 1:
            continue
        # Account for crossings *along* long edges, not just the vertices.
        near = v[dz <= depth + 0.12, 1].tolist()
        idx = 0
        for seq in t.tips:
            n = len(seq)
            a = dz[idx : idx + n] - (depth + 0.12)
            b = np.roll(a, -1)
            cross = (a <= 0) != (b <= 0)
            sy = v[idx : idx + n, 1]
            near.extend(
                (
                    sy[cross] + (np.roll(sy, -1)[cross] - sy[cross]) * a[cross] / (a[cross] - b[cross])
                ).tolist()
            )
            idx += n
        w = max(abs(np.asarray(near) - v[j, 1]))
        if w > 11.5:
            continue
        e = np.linalg.norm(v[j, :2])
        entries.append((float(w + 0.10 * e), i, Q, pts[j], float(w)))
    # Keep narrow, spatially distinct candidates. A second handle direction
    # can be essential even if the lowest local feature is slightly wider.
    result = []
    for s, i, Q, p, w in sorted(entries, key=lambda a: a[0]):
        if all(min(abs(i - h[1]), 72 - abs(i - h[1])) >= 6 for h in result):
            result.append((s, i, Q, p, w))
    return tuple(result)


def reachable(start, R, d, length, safe_z, plane):
    """Axial, sweep and high neutral-wrist paths, with a pivot reserve."""
    from profiles.retiming import inverse_batch

    start = start.copy()
    start[2] += plane
    end = start + np.r_[length * d, 0.0]
    high = np.array([start, end])
    high[:, 2] = safe_z + plane
    f = np.linspace(0, 1, 7)
    offsets = f[:, None] * np.r_[length * d, 0.0]
    above = start + offsets
    above[:, 2] = plane + safe_z
    low = start + offsets
    p = np.vstack([low, low + [0, 0, 9], (above + low) * 0.5, above])
    # Preview the full neutral->tilt branch at both ends, including high return.
    q = inverse_batch(p, np.broadcast_to(R, (len(p), 3, 3)))
    if np.min(LIMIT - np.abs(q[:14])) < 0.066 or np.min(LIMIT - np.abs(q)) < 0.035:
        return False
    if np.any(np.ptp(q, axis=0) > np.pi):
        return False
    rotations = Rotation.from_rotvec(f[:, None] * Rotation.from_matrix(R).as_rotvec()).as_matrix()
    u = inverse_batch(np.repeat(high, len(f), axis=0), np.tile(rotations, (2, 1, 1)))
    return bool(
        np.max(np.abs(np.diff(u.reshape(2, -1, 7), axis=1))) < np.pi and np.min(LIMIT - np.abs(u)) > 0.016
    )


@dataclass
class Pose:
    R: np.ndarray
    tip: np.ndarray
    tilt: float
    offset: float
    width: float
    height: float
    margin: float
    travel: float
    azimuth_id: int


def pose_options(tool, action, placed, plane, min_travel, fast=False):
    """Find an executable support, with default offsets on the v6 azimuth grid."""
    from .frontend import round_cluster
    from .probe import bound_ray

    limit = bound_ray(action)
    if limit < min_travel:
        return None, 0
    phi = np.arctan2(action.direction[1], action.direction[0])
    top = height(tool, placed)
    trials = 0
    opts = []
    # Robot reach and shallow single-feature contact restrict the original
    # abstract tilt set. Larger angles are tried when a broad cap needs them.
    tilts = (action.tilt, 0.525, 0.415, 0.36, 0.30, 0.255, 0.21, 0.175)
    if action.cell >= 0 and round_cluster(tool):
        # Reduce the vertical component of the normal to a tilted shaft.
        # Only existing shallow poses remain, with the *same* connected-cut,
        # clearance and kinematic tests, also in release look-ahead.
        tilts = (0.255, 0.21, 0.175)
    for tilt in dict.fromkeys(tilts):
        angles = (action.offset, -0.12, 0.12) if not fast else (action.offset,)
        variants = []
        for offset in dict.fromkeys(angles):
            g = phi + offset
            for s, i, Q, tip, width in faces(tool.kind, tilt, action.depth):
                wrist = abs(wrap(g - i * np.pi / 36))
                if wrist > 2.42:
                    continue
                score = s + 0.57 * wrist + 1.5 * abs(offset)
                variants.append((score, offset, i, rz(g) @ Q, tip, width))
        for score, offset, i, R, tip, width in sorted(variants, key=lambda x: x[0]):
            if opts and score >= opts[0][0]:
                break
            base = np.r_[BOARD[:2] + action.start, -action.depth] - R @ tip
            trials += 1
            try:
                # Cheap endpoint rejection before evaluating the swept support.
                q = ik(base + [0.0, 0.0, plane], R)
                if np.min(LIMIT - abs(q)) < 0.066:
                    continue
                travel, gap = separates(
                    solid(tool.kind) + jaws(False),
                    base,
                    R,
                    placed,
                    action.direction,
                    limit,
                    pivot_tip=tip,
                    lateral=1.03,
                    zreserve=0.75,
                )
                if travel < min_travel or gap < 0.0:
                    continue
                if not reachable(base, R, action.direction, travel, top, plane):
                    continue
            except (ValueError, GuardStop):
                continue
            pose = Pose(R, tip, tilt, offset, width, top, gap, travel, i)
            if fast or travel >= limit - 0.01:
                return pose, trials
            opts.append((score + 0.12 * (limit - travel), pose))
            opts.sort(key=lambda x: x[0])
            opts = opts[:1]
        if opts:
            return opts[0][1], trials
    return None, trials


def plan_probe(tool, a, placed, plane, required, fast=False):
    # Restrict the *physical* scan to a shallow connected feature. Apply the
    # same cap before posture selection and every release look-ahead check.
    # Keep datum taps and the v6 utility comparisons independent of this cap.
    if a.cell >= 0:
        a.depth = min(a.depth, 0.64)
    pose, count = pose_options(tool, a, placed, plane, required, fast)
    if pose is None:
        return False, count
    a.plan = pose
    a.tilt, a.offset, a.travel = pose.tilt, pose.offset, pose.travel
    return True, count
