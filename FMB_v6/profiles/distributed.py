"""Differential seating with bounded, distributed pressure and torsional friction.

The gauge can measure a support *plane* even when the pad sees a free torsional
moment. It never uses this pressure centroid as a point in the opening map.
All geometry is held-piece CAD, all force and pose signals are tactile estimates.
"""

from itertools import combinations

import numpy as np
from scipy.spatial import ConvexHull

from blind.geometry import rz
from blind.motion import GuardStop
from profiles.gauged import GaugedAssembler, envelope, gap, select_taps
from profiles.gentle import GentleAssembler


class PlanarPatch:
    def __init__(self, tool, shoulder=False):
        if shoulder:
            self.z = tool.depth - tool.h[2]
            self.v = np.c_[tool.shoulder, np.full(len(tool.shoulder), self.z)]
        else:
            self.z = -tool.h[2]
            self.v = tool.rim
        self.hull = ConvexHull(self.v[:, :2]).equations
        self.radius_sq = np.max(np.sum(self.v[:, :2] ** 2, axis=1))

    def estimate(self, y):
        if not np.isfinite(np.r_[y.p, y.R.ravel(), y.force, y.moment, y.rms, y.slip, y.squeeze]).all():
            return None
        f, m = y.R.T @ y.force, y.R.T @ y.moment
        if not (
            0.15 < f[2] < 1.90
            and np.linalg.norm(f[:2]) < min(0.39, 0.18 + 0.34 * f[2])
            and y.R[2, 2] > np.cos(np.deg2rad(1.3))
            and y.rms < 0.052
            and y.slip < 0.55
            and min(y.squeeze) > 0.31
        ):
            return None
        # In the material frame M = r x F + (0,0,tau), with r.z fixed.
        x = (self.z * f[0] - m[1]) / f[2]
        v = (m[0] + self.z * f[1]) / f[2]
        r = np.array([x, v, self.z])
        tau = m[2] - x * f[1] + v * f[0]
        # For non-negative normal pressure, its centroid belongs to the convex
        # hull. Allow for lateral channel noise, amplified by the axial lever.
        if np.max(self.hull[:, :2] @ r[:2] + self.hull[:, 2]) > 2.5:
            return None
        # Cauchy-Schwarz on the normal-pressure-weighted lever about the
        # centroid. 0.34 is the assumed friction envelope, 0.45 N mm a noise
        # allowance. Failure is inconclusive, never proof that no part is there.
        lever = np.sqrt(max(0.0, self.radius_sq - x * x - v * v))
        bound = 0.45 + 0.34 * f[2] * lever
        if abs(tau) > bound:
            return None
        h = y.p[2] + y.R[2] @ r
        z = y.p[2] + self.v @ y.R[2]
        return np.array([h, z.min(), z.max(), abs(tau), bound])

    def window(self, samples):
        values = [self.estimate(y) for y in samples[-5:]]
        x = np.array([v for v in values if v is not None])
        if len(x) < 4 or np.ptp(x[:, 0]) > 0.045:
            return None
        h, lo, hi, tau, limit = np.median(x, axis=0)
        return dict(
            height_mm=h,
            low_mm=lo,
            high_mm=hi,
            torsion_Nmm=tau,
            torsion_limit_Nmm=limit,
            mad_mm=1.4826 * np.median(abs(x[:, 0] - h)),
            valid=len(x),
        )


def consensus(taps):
    """Require at least two mutually agreeing sites and a strict majority of all taps."""
    usable = [i for i, x in enumerate(taps) if x is not None]
    for n in range(len(usable), max(1, len(taps) // 2), -1):
        subsets = []
        for ids in combinations(usable, n):
            h = np.array([taps[i]["height_mm"] for i in ids])
            if np.ptp(h) <= 0.019:
                subsets.append((float(np.ptp(h)), ids, float(np.median(h))))
        if subsets:
            # Competing equally supported clusters require another pair of taps.
            if np.ptp([r[2] for r in subsets]) > 0.008:
                return None
            return min(subsets)
    return None


class DistributedAssembler(GaugedAssembler):
    def _tap_patch(self, where, surface):
        m = self.m
        m.phase = "GAUGE_ALIGN"
        m.move(where, speed=6.0)
        m.hold(4)
        m.phase = "GAUGE_TOUCH"
        touched = False
        for _ in range(78):
            y = m.step(m.pos - [0.0, 0.0, 0.9 * m.dt])
            if y.force[2] > 0.245 or np.linalg.norm(y.force) > 0.41:
                touched = True
                break
        ys = m.hold(8)
        value = surface.window(ys) if touched else None
        m.phase = "GAUGE_WITHDRAW"
        m.move(where, speed=3.0)
        m.hold(5)
        if np.linalg.norm(m.y.force) > 0.20:
            raise GuardStop("cannot unload reference tap")
        if value is None or abs(value["height_mm"] - self.plane) > 0.21:
            return None
        return value

    def _datum(self):
        m = self.m
        base = m.pos.copy()
        start = m.y.stamp
        body = envelope(m.tool, base, m.R)
        v, margin = select_taps(body, self.placed)
        surface = PlanarPatch(m.tool)
        self.shoulder = PlanarPatch(m.tool, True)
        taps = []
        vectors = []
        for a in (0.0, np.pi / 2, np.pi / 4, -np.pi / 4):
            w = rz(a)[:2, :2] @ v
            safe = gap(body, self.placed, w)
            if safe < 1.6:
                continue
            margin = min(margin, safe)
            for sign in [1.0, -1.0]:
                vectors.append(sign * w)
                taps.append(self._tap_patch(base + np.r_[sign * w, 0.0], surface))
            m.phase = "GAUGE_RETURN"
            m.move(base, speed=6.0)
            m.hold(5)
            check = consensus(taps)
            if check is not None:
                spread, ids, median = check
                return dict(
                    start_s=start,
                    end_s=m.y.stamp,
                    offset_mm=v,
                    planned_margin_capped_mm=margin,
                    used=ids,
                    attempted=len(taps),
                    directions_mm=vectors,
                    patches=taps,
                    tap_height_mm=[taps[i]["height_mm"] for i in ids],
                    tap_mad_mm=[taps[i]["mad_mm"] for i in ids],
                    zero_mm=median,
                    spread_mm=spread,
                )
        raise GuardStop("no repeatable local support")

    def close_to_shoulder(self, rows):
        if not GentleAssembler.close_to_shoulder(self, rows):
            return False
        value = self.shoulder.window(self.seat_bank)
        item = {"pass": False, "height_mm": None, "gap_mm": None, "allowance_mm": None}
        if value is not None:
            datum = self.zero["zero_mm"]
            max_gap = max(abs(value["low_mm"] - datum), abs(value["high_mm"] - datum))
            allowance = (
                0.010
                + 0.5 * self.zero["spread_mm"]
                + 2.5 * max([value["mad_mm"]] + self.zero["tap_mad_mm"])
            )
            item.update(
                **value, gap_mm=value["height_mm"] - datum, max_abs_gap_mm=max_gap, allowance_mm=allowance
            )
            item["pass"] = bool(max_gap + allowance < 0.060)
        self.checks.append(item)
        return item["pass"]
