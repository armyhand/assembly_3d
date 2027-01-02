"""Passive check of N1 or compliant entry before a fresh N3 segment.

The reader looks at actual motion/markers. A planner's phase announcement
or a transition out of a surface touch is insufficient to provide a wall.
"""

from collections import deque

import numpy as np

from blind.feature import feature
from blind.frontend import Segment
from blind.geometry import rz
from blind.tactile import InvalidTactile, patch_warning


def require(value, reason):
    if not value:
        raise InvalidTactile(reason)


class EntryWatch:
    def __init__(self, tool, plane, direction, stamp):
        d = np.asarray(direction, float)
        require(
            d.shape == (2,) and np.isfinite(d).all() and abs(np.linalg.norm(d) - 1.0) < 1.0e-6,
            "unit_entry_heading_required",
        )
        phi = float(np.arctan2(d[1], d[0]))
        require(abs(phi * 8 / np.pi - round(phi * 8 / np.pi)) < 1.0e-6, "not_v6_heading")
        self.tool, self.plane, self.d = tool, plane, d.copy()
        self.cap = feature(tool.kind)
        self.nominal = rz(phi) @ self.cap.Q
        self.start = self.last = stamp
        self.samples = deque(maxlen=4)
        self.mode = "N1"
        self.frames = 0
        self.confirmed = False
        self.early = False

    def search(self):
        require(self.mode == "N1" and self.frames >= 4, "missing_N1")
        self.mode = "ENTRY_SEARCH"
        self.samples.clear()
        self.confirmed = False
        self.frames = 0

    def sample(self, y):
        require(0.0 < y.stamp - self.last <= 0.055 and y.stamp - self.start < 12.0, "entry_timeout")
        self.last = y.stamp
        self.frames += 1
        force = float(np.linalg.norm(y.force))
        require(
            force <= 1.5
            and np.linalg.norm(y.moment) <= 60.0
            and min(y.squeeze) >= 0.31
            and y.slip <= 0.52
            and not patch_warning(y),
            "unsafe_entry_sample",
        )
        if self.mode == "N1" and (force > 0.205 or np.linalg.norm(y.force[:2]) > 0.15):
            self.early = True
        depth = float(self.plane - y.low(self.tool))
        gap = float(y.p[2] - self.plane + np.min(self.cap.rest @ y.R[2]))
        error = float(
            np.rad2deg(np.arccos(np.clip((np.trace(self.nominal.T @ y.R) - 1.0) / 2.0, -1.0, 1.0)))
        )
        require(gap >= 1.28 and error <= 1.3, "wrong_or_unisolated_feature")
        quiet = bool(
            depth >= 0.48 and force <= 0.075 and np.linalg.norm(y.moment) <= 1.8 and y.slip <= 0.35
        )
        self.samples.append((quiet, depth, gap, error))
        need = 4 if self.mode == "ENTRY_SEARCH" else 3
        ready = self.frames >= 4 and all(s[0] for s in list(self.samples)[-need:])
        if self.mode == "N1" and self.early:
            ready = False
        rising = ready and not self.confirmed
        self.confirmed = ready
        return rising

    def proof(self, direction):
        require(np.allclose(direction, self.d, atol=1e-7, rtol=0), "changed_scan_heading")
        require(self.confirmed, "uncertified_entry")
        return dict(
            phase=self.mode,
            frames=self.frames,
            depth_mm=self.samples[-1][1],
            minimum_gap_mm=min(r[2] for r in self.samples),
            stamp_s=self.last,
            direction_xy=self.d.tolist(),
            feature=self.cap.index,
            inclination_rad=self.cap.tilt,
            deviation_deg=self.samples[-1][3],
        )


class MeasuredSegment(Segment):
    """Passive N3 checks for an entry-certified seek, before accepting a pivot.

    Keep only the sensor-side checks here. The installed ROS package contains
    no motor planner, command trajectory or physics access. N2 and legacy
    non-certified stream imports retain the original Segment semantics.
    """

    def sample(self, y):
        if self.ep is None and getattr(self, "entry_proof", None) and not self.reason:
            # Use the preceding sensor packet at the entry-to-scan transition.
            previous = self.last if self.last is not None else self.entry_proof["stamp_s"]
            if not 0.0 < y.stamp - previous <= 0.055:
                return self.invalidate("stale")
            if y.p[2] - self.plane + np.min(feature(self.tool.kind).rest @ y.R[2]) < 1.28:
                return self.invalidate("outside_cap")
            if patch_warning(y) or not np.isfinite(y.moment).all():
                return self.invalidate("tactile_warning")
            load, moment = np.linalg.norm(y.force), np.linalg.norm(y.moment)
            if load > 0.45 or moment > 21.0 or y.slip > 0.35:
                return self.invalidate("load_ceiling")
            if not -0.18 <= y.force[2] <= 0.225:
                return self.invalidate("axial_contact")
            if y.force[2] > 0.085 and y.force[:2] @ self.d > -0.024:
                return self.invalidate("compressive_contact")
            if self.history:
                old = self.history[-1].force
                old_load = np.linalg.norm(old)
                if load > 0.105 and old @ y.force < -0.0025 and old_load > 0.066:
                    return self.invalidate("load_reversal")
                if load > 0.245 and load - old_load > 0.15:
                    return self.invalidate("rapid_loading")
                if self.bracket and load > 0.27 and load - old_load > 0.084:
                    return self.invalidate("growing_hold")
            if self.rounded and self.bracket is None and len(self.history) >= 3 and load < 0.085:
                prior = [np.linalg.norm(x.moment) for x in list(self.history)[-3:]]
                if min(prior) > 1.8 and moment < 0.50 * max(prior):
                    return self.invalidate("preload_collapse")
        return super().sample(y)

    def pivot(self):
        if getattr(self, "entry_proof", None) and self.bracket:
            if sum(y.stamp > self.bracket[-1] for y in self.history) < 5:
                return self.invalidate("short_wall_hold")
        return super().pivot()
