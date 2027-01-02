"""N1 guarded first touch, N2 pivot test, N3 directed wall sweep, N4 refinement.
All coordinates returned for mapping are in the nominal fixture frame (mm).
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation

from .contact import Result, section
from .frontend import start_window
from .geometry import BOARD, bounds, ry, rz
from .kin import LIMIT, ik
from .motion import GuardStop, smooth5
from .tactile import InvalidTactile


@dataclass
class Probe:
    cell: int
    start: np.ndarray
    direction: np.ndarray
    tilt: float = 0.47
    depth: float = 1.35
    travel: float = 32.0
    source: str = "coverage"
    score: float = 0.0
    offset: float = 0.0
    second: bool = True
    plan: object = None


@dataclass
class Response:
    action: Probe
    result: Result = field(default_factory=Result)
    free: list = field(default_factory=list)
    top: list = field(default_factory=list)
    sweep: list = field(default_factory=list)
    episode: object = None
    bracket: tuple = ()
    tilt: float = 0.0
    start_stamp: float = 0.0
    end_stamp: float = 0.0
    max_depth: float = 0.0
    kind: str = "none"


def bound_ray(action):
    # Stay in the public fixture envelope, including worst-case placement error.
    lo, hi = bounds(action.cell) if action.cell >= 0 else np.array([[0.0, 0.0], [164.5, 164.5]])
    lo = np.maximum(4.0, lo - 2.8)
    hi = np.minimum(160.5, hi + 2.8)
    reach = action.travel
    for a, d, l, h in zip(action.start, action.direction, lo, hi):
        if a < l or a > h:
            return 0.0
        if abs(d) > 1e-8:
            reach = min(reach, ((h if d > 0 else l) - a) / d)
    return max(0.0, float(reach))


def orientation(tool, action):
    # Symmetric lobes are equivalent for contact; choose a wrist branch near home.
    g = np.arctan2(action.direction[1], action.direction[0]) + action.offset
    g0 = np.round(g / tool.period) * tool.period
    for tilt in (action.tilt, min(action.tilt, 0.42), min(action.tilt, 0.35), 0.29, 0.24, 0.205, 0.168):
        R = rz(g) @ ry(tilt) @ rz(-g0)
        tip = tool.rim[np.argmin(tool.rim @ R[2])]
        at = BOARD + np.r_[action.start, 0.0] - R @ tip
        try:
            qs = [
                ik(at + np.r_[action.direction * s, z], R)
                for s in (0.0, bound_ray(action) + 0.25)
                for z in (-2.5, 10.0)
            ]
        except ValueError:
            continue
        if np.min(LIMIT - np.abs(qs)) > 0.066:
            return R, tip, tilt
    raise GuardStop("no safe tilted wrist configuration")


def pivot(m, episode, axes, angle=1.3, *, rate_deg_s=4.0):
    """Small outbound/return arcs. Every pose check uses the measured object pose."""
    centre = episode.seed["p"]
    if hasattr(m, "active_tip") and m.active_tip is not None:
        if np.linalg.norm(centre - (m.pos + m.R @ m.active_tip)) > 15.0:
            episode.failure = "outside_swept_pivot_bound"
            return episode.solve()
    p, R = m.pos, m.R
    n = max(9, int(np.ceil(1.88 * angle / (rate_deg_s * m.dt))))
    for axis in axes:
        if episode.failure:
            break
        for f in np.r_[np.arange(1, n + 1) / n, np.arange(n - 1, -1, -1) / n]:
            D = Rotation.from_rotvec(axis * np.deg2rad(angle) * smooth5(f)).as_matrix()
            y = m.step(centre + D @ (p - centre), D @ R)
            if not episode.push(y):
                break
        if not episode.failure:
            for _ in range(4):
                if not episode.push(m.step()):
                    break
    return episode.solve()


class Prober:
    def __init__(self, motion, record=None):
        self.m = motion
        self.tool = motion.tool
        self.plane = BOARD[2]
        self.record = record
        self.actions = []
        self.plane_points = []

    def _enter(self, pr, a):
        from .corridor import height, plan_probe

        m = self.m
        if a.plan is None:
            ok, _ = plan_probe(self.tool, a, m.placed, self.plane, 0.5)
            if not ok:
                raise GuardStop("unreachable tactile datum")
        R, tip = a.plan.R, a.plan.tip
        pr.tilt = a.plan.tilt
        p = np.r_[BOARD[:2] + a.start, self.plane] - R @ tip
        m.phase = "CLEARANCE"
        h = self.plane + max(height(self.tool, m.placed), a.plan.height)
        if m.pos[2] < h:
            m.move(np.r_[m.pos[:2], h], speed=88.0)
        # Reach the neutral wrist over the exit before any cross-cell move.
        if np.max(abs(m.R - np.eye(3))) > 1.0e-7:
            m.move(R=np.eye(3), omega=1.35)
        m.move(np.r_[p[:2], h], speed=180.0)
        m.move(R=R, omega=1.35)
        m.active_tip = tip
        m.move(p + [0, 0, 0.84], speed=60.0)
        m.hold(6)
        return p, tip

    def _down(self, pr, base, tip):
        m = self.m
        m.phase = "N1"
        z_end = -pr.action.depth
        previous = m.y
        # Onset is an interval, not the position at the stopping force.
        for z in np.linspace(0.84, z_end, int(np.ceil((0.84 - z_end) / (0.042))) + 1)[1:]:
            y = m.step(base + [0.0, 0.0, z])
            depth = self.plane - y.low(self.tool)
            pr.max_depth = max(pr.max_depth, depth)
            if np.linalg.norm(y.force) > 0.24:
                pr.bracket = (previous.stamp, y.stamp)
                break
            previous = y
        ys = m.hold(4)
        y = ys[-1]
        if np.linalg.norm(y.force) > 0.135:
            if abs(y.low(self.tool) - self.plane) < 0.22 and y.force[2] > 0.14:
                pr.top.append(y.transform(tip)[:2] - BOARD[:2])
                pr.kind = "plane"
            else:
                pr.kind = "obstructed_descent"
            return False, ys
        if self.plane - y.low(self.tool) < 0.48:
            pr.kind = "shallow"
            return False, ys
        return True, ys

    def _leave(self, pr):
        m = self.m
        m.phase = "UNLOAD"
        # Undo the last horizontal loading before rising. Avoid dragging a wedged tool.
        if pr.sweep:
            retreat = min(2.35, len(pr.sweep) * 0.24)
            m.move(m.pos - np.r_[pr.action.direction * retreat, 0.0], speed=13.0)
        z = self.plane + 3.0 - np.min(self.tool.rim @ m.R[2])
        m.move(np.r_[m.pos[:2], z], speed=25.0)
        m.hold(3)
        if np.linalg.norm(m.y.force) > 0.3:
            raise GuardStop("failed to unload")
        pr.end_stamp = m.y.stamp
        self.actions.append(pr)
        if self.record:
            self.record(pr)

    def calibrate(self):
        """Directly feel the support plane in the public perimeter band. No pose readback."""
        m = self.m
        hs = []
        for xy, d in [([7.5, 7.5], [1.0, 0.0]), ([155.0, 7.5], [0.0, 1.0]), ([7.5, 155.0], [1.0, 0.0])]:
            a = Probe(-1, np.array(xy), np.array(d), depth=0.85, travel=1.0, source="datum")
            pr = Response(a, start_stamp=m.y.stamp)
            base, tip = self._enter(pr, a)
            ok, ys = self._down(pr, base, tip)
            if not ok and ys[-1].force[2] > 0.16:
                h = np.median([y.low(self.tool) for y in ys[-3:]])
                if abs(h - BOARD[2]) < 0.63:
                    hs.append(h)
                    pr.kind = "datum"
                    ep = start_window(self.tool, h, ys, onset=pr.bracket)
                    pr.episode = ep
                    m.phase = "N2"
                    pr.result = pivot(m, ep, [np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0])], 1.3)
                    if pr.result.accepted:
                        self.plane_points.append(pr.result.point)
            self._leave(pr)
        if len(hs) < 2 or np.ptp(hs) > 0.18:
            raise GuardStop(f"plane datum inconsistent {hs}")
        self.plane = float(np.median(hs))
        return self.plane

    def run(self, a):
        a.travel = bound_ray(a)
        m = self.m
        pr = Response(a, start_stamp=m.y.stamp)
        base, tip = self._enter(pr, a)
        ok, ys = self._down(pr, base, tip)
        if not ok:
            pr.result.reason = pr.kind
            self._leave(pr)
            return pr
        m.phase = "N3"
        pr.kind = "no_wall"
        unit3 = np.r_[a.direction, 0.0]
        sample = None
        count = 0
        last_stamp = m.y.stamp
        for distance in np.arange(0.0, a.travel + 1.0e-8, 0.235):
            y = m.step(base + distance * unit3 - [0.0, 0.0, a.depth])
            pr.sweep.append(y.transform(tip)[:2] - BOARD[:2])
            # Store only executed, below-plane volumes, not predictions or blocked endpoints.
            fn = np.linalg.norm(y.force)
            lat = np.linalg.norm(y.force[:2])
            if fn < 0.085 and y.low(self.tool) < self.plane - 0.4:
                if count % 4 == 0:
                    pr.free.append(pr.sweep[-1])
                    cuts = section(self.tool, y, self.plane - 0.25)
                    if len(cuts) == 1:
                        pr.free.extend(cuts[0][:: max(1, len(cuts[0]) // 5), :2] - BOARD[:2])
                count += 1
            if lat >= 0.26 or fn >= 0.46:
                sample = y
                pr.bracket = (last_stamp, y.stamp)
                break
            last_stamp = y.stamp
        holds = m.hold(5)
        y = holds[-1]
        f = np.median([h.force for h in holds[-3:]], axis=0)
        if sample is not None and np.linalg.norm(f[:2]) > 0.16 and count >= 2:
            try:
                ep = start_window(self.tool, self.plane, holds, a.direction, pr.bracket)
            except InvalidTactile as exc:
                pr.result.reason = str(exc)
            else:
                pr.episode = ep
                m.phase = "N4"
                axes = [ep.seed["t"]]
                if a.second and ep.model == "point":
                    axes.append(ep.seed["n"])
                pr.result = pivot(m, ep, axes)
                pr.kind = "rim" if ep.model == "point" else "support_line"
                if ep.model == "line" and pr.result.accepted:
                    pr.result.reason = "line_only"
        elif sample is not None:
            pr.result.reason = "no_free_prefix_or_transient"
        else:
            pr.result.reason = pr.kind
        self._leave(pr)
        return pr
