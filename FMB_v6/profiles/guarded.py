"""Contact-aware withdrawal and bilateral release interlocks.

Only decoded marker histories and observed encoder readings are used here.
No external load cell or independent measure of part motion is assumed.
"""

from collections import deque
from dataclasses import replace

import numpy as np

from blind import mission
from blind.motion import GuardStop, Motion
from blind.packet import N
from profiles import integrated
from profiles.support import SupportAssembler


def quiet(y, force=0.16, moment=4.0):
    """Low residual load after relaxing, with a healthy grasp on both sides."""
    return bool(
        y is not None
        and np.linalg.norm(y.force) <= force
        and np.linalg.norm(y.moment) <= moment
        and np.min(y.squeeze) >= 0.31
        and np.min(y.tracked) >= 0.65 * N * N
        and y.rms <= 0.052
        and y.slip <= 0.35
    )


def pad_check(frame, opened=False):
    """Keep the optical test alive while rigid registration no longer applies."""
    a = frame.markers
    good = np.isfinite(a).all(2) & (np.max(abs(a), axis=2) < 3.0)
    if np.min(good.sum(1)) < 0.65 * N * N:
        raise GuardStop("cannot verify both pads")
    if opened:
        if not np.all(abs(frame.aperture - 10.0) < 0.18):
            raise GuardStop("incomplete finger opening")
        for side in range(2):
            u = a[side, good[side]]
            # Monitor both distributed load and a small persistent sticking patch.
            if np.mean(abs(u[:, 1])) > 0.09 or np.mean(np.linalg.norm(u, axis=1) > 0.18) > 0.055:
                raise GuardStop("finger not clear after opening")


class BilateralMotion(Motion):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.relaxed = deque(maxlen=3)

    def step(self, *args, **kwargs):
        y = super().step(*args, **kwargs)
        if self.phase == "RELAX":
            self.relaxed.append(quiet(y, 0.21, 5.0))
        else:
            self.relaxed.clear()
        if self.phase in ("PICK", "RELEASE") and self.decoder is None:
            pad_check(self.frame)
        return y

    def release(self):
        if self.phase != "RELAX" or len(self.relaxed) < 3 or not all(self.relaxed):
            raise GuardStop("release blocked by residual load or missing tactile evidence")
        self.phase = "RELEASE"
        self.decoder = self.y = None
        self.move(a=10.0, minimum=0.46)
        for h in range(6):
            self.step()
            if h >= 3:
                pad_check(self.frame, opened=True)
        self.k = self.tool = None
        self.phase = "RETREAT"
        self.move(self.pos + [0.0, 0.0, 75.0], speed=90.0)


class ReleaseWatch:
    """Stop the return sweep once clear, or at the first indication of a new contact."""

    def __init__(self, direction, initial):
        self.direction = np.asarray(direction, float)
        if self.direction.shape != (2,) or not np.isclose(np.linalg.norm(self.direction), 1.0):
            raise ValueError("unit probe direction required")
        self.peak = 0.0
        self.reverse = 0.0
        self.clear = 0
        self.stop = "travel_limit"
        self.start = initial.stamp
        self.alert = False
        self.observe(initial)

    def observe(self, y):
        load = np.linalg.norm(y.force)
        self.peak = max(self.peak, load)
        self.reverse = max(self.reverse, float(y.force[:2] @ self.direction))
        self.clear = self.clear + 1 if quiet(y, 0.105, 3.6) else 0
        if self.reverse > 0.145 or integrated.unsafe(y):
            self.stop = "reverse_load" if self.reverse > 0.145 else "load_alert"
            self.alert = True
            return True
        if self.clear >= 2:
            self.stop = "clear"
            return True
        return False

    def lift(self, y):
        self.peak = max(self.peak, np.linalg.norm(y.force))
        if integrated.unsafe(y):
            self.alert = True
        # When raising, a negative axial reaction can indicate a hooked or
        # stuck tip. Stop before dragging it further; do not make a new map entry.
        if y.force[2] < -0.75 or y.slip > 0.64 or np.linalg.norm(y.force) > 2.6:
            raise GuardStop("probe binding on vertical withdrawal")
        return False


class GuardedProber(integrated.CautiousProber):
    def _leave(self, pr):
        if pr.sweep or getattr(pr, "entry_trace", None):
            from profiles.compliant import leave

            return leave(self, pr)
        m = self.m
        m.phase = "UNLOAD"
        watch = ReleaseWatch(pr.action.direction, m.y)
        origin = m.pos.copy()
        watch.stop = "vertical"
        offset = np.linalg.norm(m.pos[:2] - origin[:2])
        interrupted = watch.alert
        z = self.plane + 3.0 - np.min(self.tool.rim @ m.R[2])
        m.move(np.r_[m.pos[:2], z], speed=4.0 if interrupted else 14.0, stop=watch.lift)
        seq = m.hold(5)
        for h in seq:
            watch.lift(h)
        if not all(quiet(h) and h.low(self.tool) > self.plane + 1.5 for h in seq[-3:]):
            raise GuardStop("probe failed clearance or tactile unload check")
        pr.withdrawal = dict(
            start_s=watch.start,
            limit_reason=watch.stop,
            peak_N=watch.peak,
            reverse_N=watch.reverse,
            back_mm=offset,
            alert=watch.alert,
            clear=True,
        )
        if watch.alert:
            # A second contact can change the support or produce sliding.
            # Keep raw observations in the journal but do not use the episode.
            pr.result = replace(pr.result, accepted=False, reason="withdrawal_alert")
            pr.free.clear()
            pr.top.clear()
        pr.end_stamp = m.y.stamp
        self.actions.append(pr)
        if self.record:
            self.record(pr)


def install():
    integrated.install()
    mission.Prober = GuardedProber
    mission.Motion = BilateralMotion
    mission.Assembler = SupportAssembler
