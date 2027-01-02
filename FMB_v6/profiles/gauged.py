"""Local differential seating, with height-dependent clearances for consecutive parts.

Every object here is reconstructed using commanded placements and held-part CAD.
No object transforms are read from the scene. The earlier, fully projected
version in referenced.py remains available to reproduce its protective stops.
"""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import ConvexHull

from blind.geometry import BOARD, rz
from blind.motion import GuardStop
from profiles.gentle import GentleAssembler
from profiles.referenced import ReferencedAssembler, projection_gap


def hull(points):
    return points[ConvexHull(points).vertices]


def rect(a, b):
    return np.array([[-a, -b], [-a, b], [a, b], [a, -b]])


@dataclass(frozen=True)
class Envelope:
    tip: np.ndarray
    shoulder: np.ndarray
    handle: np.ndarray
    shut: np.ndarray
    open: np.ndarray


def envelope(tool, center, R):
    """H-origin based polygons. Jaw bounds include a small assembly reserve."""
    if np.max(abs(R[:, 2] - [0.0, 0.0, 1.0])) > 1e-5:
        raise GuardStop("vertical alignment required for differential touches")
    if abs(tool.depth - 20.0) > 0.001 or abs(tool.h[2] - 40.0) > 0.001:
        raise GuardStop("unknown tool height")

    def place(pts):
        return center[:2] + pts @ R[:2, :2].T

    return Envelope(
        place(hull(tool.rim[:, :2])),
        place(hull(tool.shoulder)),
        place(rect(15.01, 6.01)),
        place(rect(13.55, 25.90)),
        place(rect(13.55, 30.50)),
    )


def gap(a, placed, sweep=None):
    """Lower bound on separation, capped at 12 mm. sweep is the tap direction.

    At the tap the held tip can descend 0.584 mm below the plane, the shoulder
    remains at +19.4 mm and jaws remain above +25.9 mm. Seated shoulders end at
    +5 mm, handles at +35 mm. During insertion, the bottom of the fingers stays
    above +6 mm. This separating vertical offset follows from the known jaw
    height and is checked independently in the offline replay.
    """
    if not placed:
        return 12.0

    def motion(poly):
        return hull(np.vstack([poly + sweep, poly - sweep])) if sweep is not None else poly

    tip, shoulder, handle, jaws = [motion(p) for p in (a.tip, a.shoulder, a.handle, a.shut)]
    margin = 12.0
    for b in placed:
        pairs = [
            (tip, b.tip),
            (tip, b.shoulder),
            (tip, b.handle),
            (shoulder, b.handle),
            (handle, b.handle),
            (jaws, b.handle),
        ]
        if sweep is None:
            pairs.extend([(shoulder, b.shoulder), (a.open, b.handle)])
        margin = min(margin, min(projection_gap(x, y) for x, y in pairs))
    return float(margin)


def select_taps(body, placed):
    # Prefer the same radius and direction as the old method when there is
    # ample clearance. Score both endpoints and their entire swept hull.
    for radius in (2.20, 1.70, 1.30):
        options = []
        for a in np.arange(12) * np.pi / 12:
            v = radius * np.array([np.cos(a), np.sin(a)])
            d = gap(body, placed, v)
            if d >= 1.60:
                options.append((v, d))
                if d >= 5.0:
                    return v, d
        if options:
            return max(options, key=lambda opt: opt[1])
    raise GuardStop("no clear path for the opposed reference touches")


class GaugedAssembler(ReferencedAssembler):
    def run(self, match, limit=22, design=None):
        tool = self.m.tool
        self.zero = None
        trial = GentleAssembler.run(self, match, limit, design)
        if trial.success:
            R = rz(trial.yaw)
            centre = BOARD[:2] + trial.xy + (R @ tool.h)[:2]
            self.placed.append(envelope(tool, centre, R))
        return trial

    def _plan(self, match):
        yaw, pos, R = super()._plan(match)
        if gap(envelope(self.m.tool, pos, R), self.placed) < 1.60:
            raise GuardStop("insufficient estimated clearance for insertion or release")
        return yaw, pos, R

    def _try(self, trial, base):
        # Re-evaluate the offset and release envelope on every spiral attempt.
        clear = gap(envelope(self.m.tool, base, self.m.R), self.placed)
        if clear < 1.60:
            raise GuardStop("offset would leave insufficient clearance")
        trial.prediction.update(insertion_xy_margin_capped_mm=clear)
        return super()._try(trial, base)

    def _datum(self):
        m = self.m
        base = m.pos.copy()
        start = m.y.stamp
        v, margin = select_taps(envelope(m.tool, base, m.R), self.placed)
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
