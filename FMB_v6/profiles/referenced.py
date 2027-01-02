"""Differential shoulder test using independent touches on the existing board.

Two small, opposite lateral offsets intentionally leave the nominal profile
misaligned. The procedure only accepts taps which physically stop on the
same surface. It never uses a hidden board placement, peg pose or force.
"""

import numpy as np
from scipy.spatial import ConvexHull

from blind.geometry import BOARD, rz
from blind.motion import GuardStop
from profiles.gentle import GentleAssembler


def plane_height(y, local_z):
    """Height of a plane on the held solid at the line of action of a tactile load.

    r0 = F x M / |F|² is the closest point of the force line to the measured
    handle origin. Intersect r0 + lambda F with the given body plane. The
    reading is used only for near-vertical, stationary taps with a small free
    moment. It does not assert a unique point on a distributed contact patch.
    """
    u = y.R[:, 2]
    f = y.force
    m = y.moment
    if not (
        np.isfinite(np.r_[f, m, y.p, u, y.rms, y.slip]).all()
        and 0.15 < f[2] < 1.90
        and np.linalg.norm(f[:2]) < 0.39
        and u[2] > np.cos(np.deg2rad(1.30))
        and y.rms < 0.052
        and y.slip < 0.55
        and min(y.squeeze) > 0.31
        and abs(u @ f) > 0.12
    ):
        return None
    r0 = np.cross(f, m) / (f @ f)
    r = r0 + f * ((local_z - u @ r0) / (u @ f))
    if np.linalg.norm(r[:2]) > 30.0 or np.linalg.norm(m - np.cross(r, f)) > 1.8:
        return None
    return float(y.p[2] + r[2])


def footprint(tool, xy, rotation, jaws=False):
    pts = tool.vertices[:, :2]
    if jaws:
        pts = np.vstack([pts, [[-13.5, -25.5], [13.5, -25.5], [13.5, 25.5], [-13.5, 25.5]]])
    hull = ConvexHull(pts)
    return xy + pts[hull.vertices] @ rotation[:2, :2].T


def projection_gap(a, b):
    """Positive projection gap is a conservative planar separation."""
    vectors = np.concatenate([np.roll(p, 1, axis=0) - p for p in (a, b)])
    normals = vectors[:, [1, 0]] * [1.0, -1.0]
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    x = a @ normals.T
    y = b @ normals.T
    return float(max(np.max(y.min(0) - x.max(0)), np.max(x.min(0) - y.max(0))))


def tap_offsets(tool, p, R, placed):
    """Select an opposed pair away from placed parts using *estimated* footprints."""
    here = footprint(tool, p[:2], R, True)
    best = None
    for radius in (2.20, 1.70, 1.30):
        for a in np.arange(12) * np.pi / 12:
            v = radius * np.array([np.cos(a), np.sin(a)])
            # Include the whole transfer between the two taps, not only endpoints.
            q = np.vstack((here + v, here - v))
            sweep = q[ConvexHull(q).vertices]
            margin = min([projection_gap(sweep, g) for g in placed] + [8.0])
            if margin < 1.6:
                continue
            utility = min(margin, 4.0) + 0.40 * radius
            if best is None or utility > best[0]:
                best = utility, v, margin
    if best is None:
        raise GuardStop("no clear corridor for reference taps")
    return best[1], best[2]


def robust_height(ys, z):
    values = [plane_height(y, z) for y in ys[-5:]]
    x = np.array([v for v in values if v is not None])
    if len(x) < 4 or np.ptp(x) > 0.045:
        return None
    return float(np.median(x)), float(1.4826 * np.median(np.abs(x - np.median(x))))


class ReferencedAssembler(GentleAssembler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.placed = []
        self.zero = None
        self.seat_bank = []
        self.checks = None

    def run(self, match, limit=22, design=None):
        tool = self.m.tool
        self.zero = None
        trial = super().run(match, limit, design)
        if trial.success:
            R = rz(trial.yaw)
            pos = BOARD[:2] + trial.xy + (R @ tool.h)[:2]
            self.placed.append(footprint(tool, pos, R))
        return trial

    def _tap(self, where):
        m = self.m
        m.phase = "GAUGE_ALIGN"
        m.move(where, speed=6.0)
        m.hold(4)
        m.phase = "GAUGE_TOUCH"
        contact = False
        for _ in range(78):
            y = m.step(m.pos - [0.0, 0.0, 0.9 * m.dt])
            if y.force[2] > 0.245 or np.linalg.norm(y.force) > 0.41:
                contact = True
                break
        stationary = m.hold(8)
        available = robust_height(stationary, -m.tool.h[2]) if contact else None
        m.phase = "GAUGE_WITHDRAW"
        m.move(where, speed=3.0)
        m.hold(5)
        if np.linalg.norm(m.y.force) > 0.20:
            raise GuardStop("cannot unload reference tap")
        if available is None or abs(available[0] - self.plane) > 0.21:
            raise GuardStop("no trustworthy touch on reference surface")
        return available

    def _datum(self):
        m = self.m
        base = m.pos.copy()
        start = m.y.stamp
        v, margin = tap_offsets(m.tool, base, m.R, self.placed)
        refs = [self._tap(base + np.r_[sign * v, 0.0]) for sign in [1.0, -1.0]]
        m.phase = "GAUGE_RETURN"
        m.move(base, speed=6.0)
        m.hold(5)
        spread = abs(refs[0][0] - refs[1][0])
        if spread > 0.048:
            raise GuardStop("inconsistent reference heights")
        return dict(
            start_s=start,
            end_s=m.y.stamp,
            offset_mm=v,
            planned_margin_capped_mm=margin,
            tap_height_mm=[r[0] for r in refs],
            tap_mad_mm=[r[1] for r in refs],
            zero_mm=0.5 * (refs[0][0] + refs[1][0]),
            spread_mm=spread,
        )

    def _try(self, trial, base):
        if self.zero is None:
            self.zero = self._datum()
        self.checks = []
        self.seat_bank = []
        trial.start = self.m.y.stamp
        trial.prediction.update(reference=self.zero, stop_checks=self.checks)
        ok = super()._try(trial, base)
        if not ok and self.checks and not self.checks[-1]["pass"]:
            trial.reason = "unsupported_shoulder"
        return ok

    def _observe(self, trial, y):
        if self.m.phase in ("SEAT", "RESEAT"):
            self.seat_bank.append(y)
        return super()._observe(trial, y)

    def close_to_shoulder(self, rows):
        if not super().close_to_shoulder(rows):
            return False
        z = self.m.tool.depth - self.m.tool.h[2]
        est = robust_height(self.seat_bank, z)
        item = {"pass": False, "height_mm": None, "gap_mm": None, "allowance_mm": None}
        if est is not None:
            h, mad = est
            gap = h - self.zero["zero_mm"]
            # An engineering reserve for quantisation, contact spread and
            # short-window noise. Not a confidence bound or printer spec.
            allowance = 0.010 + 0.5 * self.zero["spread_mm"] + 2.5 * max([mad] + self.zero["tap_mad_mm"])
            item.update(height_mm=h, gap_mm=gap, allowance_mm=allowance)
            item["pass"] = bool(abs(gap) + allowance < 0.060)
        self.checks.append(item)
        return item["pass"]
