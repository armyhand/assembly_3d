"""Guarded exploration with computations at rest and continuous pad checks.

The servo process owns the only actuator link. One spawned CPU worker uses
copies of completed contact windows, public geometry and the current belief.
During planning, fixed, reproducible dwells are simulated at the measured
clearance. Only the stationary pose is requested and the pads remain live.
Synchronous simulation is not a real-time scheduler. Check compute_time.npz
when determining whether a real robot can meet a given latency budget.
"""

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from dataclasses import replace

import numpy as np

from blind import frontend, mission
from blind.contact import Result
from blind.geometry import BOARD, rz
from blind.motion import GuardStop
from blind.tactile import rotation_delta
from profiles import guarded
from profiles.contact_refit import CorrelatedEpisode
from profiles.distributed import PlanarPatch, consensus
from profiles.gauged import gap, select_taps
from profiles.guarded import BilateralMotion, GuardedProber, quiet
from profiles.support import MeasuredPatch, SupportAssembler, SupportCheck

_base_install = guarded.install
_pool = None


def _warm():
    """Ensure the worker is initialized before commanding any movement."""
    import sys

    return not set(("sim", "pxr", "omni", "isaacsim", "isaaclab", "rclpy", "cv2")) & set(sys.modules)


def worker():
    global _pool
    if _pool is None:
        # Never fork the process which owns the actuator channel.
        _pool = ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn"))
        if not _pool.submit(_warm).result():
            raise RuntimeError("planning worker is not isolated")
    return _pool


def close():
    global _pool
    if _pool is not None:
        _pool.shutdown(wait=True, cancel_futures=True)
        _pool = None


def proceed(y, tool, plane, margin, start):
    """Test actual grip and clearance even if a planning result is ready."""
    return bool(
        quiet(y, 0.21, 5.0)
        and y.low(tool) > plane + margin
        and np.linalg.norm(y.p - start.p) < 0.18
        and np.linalg.norm(rotation_delta(y.R @ start.R.T)) < np.deg2rad(0.40)
    )


class PacedMotion(BilateralMotion):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.pool = worker()
        self.reference = BOARD[2]

    def at_rest(self, phase, ticks, margin, operation, *args):
        """Submit work on closed inputs. Never mix a dwell with a pivot window."""
        if self.phase not in ("UNLOAD", "ALIGN", "GAUGE_RETURN") or ticks < 3:
            raise GuardStop("planning requires a stationary, released support")
        before = self.y
        if not proceed(before, self.tool, self.reference, margin, before):
            raise GuardStop("not clear before planning")
        previous = self.phase
        self.phase = phase
        future = self.pool.submit(operation, *args)
        for _ in range(ticks):
            if not proceed(self.step(), self.tool, self.reference, margin, before):
                future.cancel()
                raise GuardStop("lost grip or clearance during " + phase)
        # The clock never selects an action or the amount of physical dwell.
        # A delayed worker appears in the next timing interval, even if the
        # stepped simulator was running much faster than real time.
        value = future.result()
        self.phase = previous
        return value


class PendingEpisode(CorrelatedEpisode):
    """The last pivot sample closes acquisition. Only unloading permits a solve."""

    def solve(self, **kwargs):
        if kwargs:
            raise ValueError("use the standard graph for the live pivot")
        return Result(reason="await_unload", model=self.model, n=len(self.frames))

    def finish(self):
        return super().solve()


class PacedProber(GuardedProber):
    def _down(self, pr, base, tip):
        # At 50 Hz the original 42 um increments could sustain more than
        # 2 N at an oblique initial strike before the next two packets arrived.
        m = self.m
        m.phase = "N1"
        previous = m.y
        length = 0.84 + pr.action.depth
        seeking = pr.action.cell >= 0
        speed = 0.72 if seeking else 0.95
        for z in np.linspace(0.84, -pr.action.depth, int(np.ceil(length / (speed * m.dt))) + 1)[1:]:
            y = m.step(base + [0.0, 0.0, z])
            pr.max_depth = max(pr.max_depth, self.plane - y.low(self.tool))
            if np.linalg.norm(y.force) > 0.205 or np.linalg.norm(y.force[:2]) > 0.15:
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
        # An early stop cannot be followed by a jump to full scan depth.
        if seeking and (
            pr.bracket
            or any(np.linalg.norm(h.force) > 0.075 or np.linalg.norm(h.moment) > 1.8 for h in ys[-3:])
        ):
            pr.kind = "obstructed_descent"
            return False, ys
        if self.plane - y.low(self.tool) < 0.48:
            pr.kind = "shallow"
            return False, ys
        return True, ys

    def _leave(self, pr):
        # A callback must never observe the provisional Result as a mapped point.
        listener, self.record = self.record, None
        try:
            super()._leave(pr)
        finally:
            self.record = listener
        m = self.m
        m.reference = self.plane
        if pr.episode is not None:
            if not pr.withdrawal.get("clear"):
                raise GuardStop("clearance not confirmed before fitting")
            result = m.at_rest("FIT_WAIT", 10, 1.5, pr.episode.finish)
            if pr.withdrawal["alert"]:
                result = replace(result, accepted=False, reason="withdrawal_alert")
            elif pr.kind == "support_line" and result.accepted:
                result = replace(result, reason="line_only")
            elif pr.kind == "datum" and result.accepted:
                self.plane_points.append(result.point)
            pr.result = result
        if listener:
            listener(pr)

    def calibrate(self):
        h = super().calibrate()
        self.m.reference = h
        return h


def _advance(model, response):
    # Work on a copy in the planner. No handle to a live sensor or robot exists here.
    return model, model.next() if response is None else model.update(response)


class PacedPolicy:
    def __init__(self, model, motion):
        self.model = model
        self.motion = motion

    def __getattr__(self, key):
        return getattr(self.model, key)

    def next(self):
        final = all(t.selected is not None and t.selected.accepted for t in self.model.tracks)
        self.model, action = self.motion.at_rest(
            "DESIGN_WAIT", 180 if final else 50, 1.5, _advance, self.model, None
        )
        return action

    def update(self, r):
        packet = copy(r)
        packet.episode = None
        # Initial JIT compilation is allocated an extra free-space interval.
        startup = not any(t.points for t in self.model.tracks)
        self.model, added = self.motion.at_rest(
            "MAP_WAIT", 200 if startup else 85, 1.5, _advance, self.model, packet
        )
        return added


def gauge_directions(body, placed):
    v, margin = select_taps(body, placed)
    # Inconclusive previous pairs may request new independent directions.
    # Do not count a repeat of an existing site as another supporting vote.
    pairs = []
    for deg in (0, 90, 45, -45, 22.5, -22.5, 67.5, -67.5):
        w = rz(np.deg2rad(deg))[:2, :2] @ v
        safe = gap(body, placed, w)
        if safe >= 1.6:
            pairs.append((w, safe))
    if not pairs:
        raise GuardStop("no safe reference direction")
    return v, margin, pairs


class PacedAssembler(SupportAssembler):
    def _datum(self):
        m = self.m
        m.reference = self.plane
        base = m.pos.copy()
        start = m.y.stamp
        from blind.lookahead import tap_routes

        v, margin, pairs = m.at_rest(
            "GAUGE_WAIT", 25, 0.4, tap_routes, m.tool, base, m.R, m.placed, self.plane
        )
        surface = MeasuredPatch(m.tool, SupportCheck(m.tool, self.fitted, self.ratio))
        self.shoulder = PlanarPatch(m.tool, True)
        taps, checks, vectors = [], [], []
        for w, safe in pairs:
            margin = min(margin, safe)
            for sign in [1.0, -1.0]:
                vectors.append(sign * w)
                surface.last = None
                taps.append(self._tap_patch(base + np.r_[sign * w, 0.0], surface))
                checks.append(surface.last or dict(valid=False, reason="no_touch"))
            m.phase = "GAUGE_RETURN"
            m.move(base, speed=6.0)
            m.hold(5)
            # With up to 16 taps the exact subset test can be expensive.
            check = consensus(taps) if len(taps) <= 8 else m.at_rest("VOTE_WAIT", 15, 0.4, consensus, taps)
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
                    geometry_checks=checks,
                    tap_height_mm=[taps[i]["height_mm"] for i in ids],
                    tap_mad_mm=[taps[i]["mad_mm"] for i in ids],
                    zero_mm=median,
                    spread_mm=spread,
                )
        reasons = ",".join(x["reason"] for x in checks)
        raise GuardStop("no repeatable material-supported datum (" + reasons + ")")


class PacedMission(mission.Mission):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.pol = PacedPolicy(self.pol, self.m)


def install():
    _base_install()
    frontend.Episode = PendingEpisode
    mission.Motion = PacedMotion
    mission.Prober = PacedProber
    mission.Assembler = PacedAssembler
    mission.Mission = PacedMission
