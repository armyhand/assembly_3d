"""Limited in-plane unloading after a *new* reaction on the return sweep.

Run only in the isolated policy process. The vertical pull-off limit is unchanged.
This is a simulation experiment. Actual drives need independently tested local
force, stopping and hold limits.
"""

from collections import deque
from dataclasses import replace

import numpy as np

from blind.motion import GuardStop
from blind.packet import N
from profiles import guarded, integrated

MAX_ARC = 0.70
MAX_TICKS = 60


def safe(y):
    """The relief loop is only for light, shallow side contacts."""
    return bool(
        y is not None
        and np.isfinite([y.stamp, y.rms, y.slip, *y.squeeze, *y.tracked]).all()
        and not integrated.unsafe(y)
        and min(y.tracked) >= 0.65 * N * N
        and y.slip <= 0.35
        and np.linalg.norm(y.force) <= 0.70
        and abs(y.force[2]) <= 0.50
        and np.linalg.norm(y.moment) <= 30.0
    )


def relieve(m, watch, plane):
    """Stop the commanded return first. Do not change Z, rotation or grip.

    The measured reaction on the pin points away from the obstruction. Use
    its recent horizontal median for bounded admittance. With no lateral cue
    the only allowable action is a short stationary observation or a stop.
    """
    if not (watch.alert and watch.stop == "reverse_load" and m.phase == "UNLOAD"):
        raise GuardStop("unexpected relief request")
    if not np.isclose(m.dt, 0.020):
        raise GuardStop("unverified relief sample rate")
    start = m.pos.copy()
    t = m.y.stamp
    readings = deque(maxlen=3)
    arc = 0.0
    stable = 0
    peak = 0.0
    for i in range(MAX_TICKS + 1):
        y = m.y
        if not safe(y) or not -1.95 < y.low(m.tool) - plane < 0.25:
            raise GuardStop("relief outside measured light contact envelope")
        peak = max(peak, float(np.linalg.norm(y.force)))
        watch.peak = max(watch.peak, peak)
        watch.reverse = max(watch.reverse, float(y.force[:2] @ watch.direction))
        readings.append(y.force[:2])
        free = guarded.quiet(y, 0.105, 3.6)
        stable = stable + 1 if free else 0
        if stable >= 4:
            return dict(
                start_s=t,
                end_s=y.stamp,
                ticks=i,
                peak_N=peak,
                arc_mm=arc,
                xy_mm=m.pos[:2] - start[:2],
                quiet_frames=stable,
                retained=False,
            )
        if i == MAX_TICKS:
            break
        delta = np.zeros(3)
        if i >= 4 and not free:
            f = np.median(readings, axis=0)
            length = np.linalg.norm(f)
            if length > 0.04:
                # 5 mm/(N s) with a 1.5 mm/s speed cap. Account for total
                # motion even if subsequent reactions reverse sign.
                delta[:2] = m.dt * min(5.0, 1.5 / length) * f
                arc += np.linalg.norm(delta)
                if arc > MAX_ARC:
                    raise GuardStop("relief path limit without release")
        m.step(m.pos + delta)
    raise GuardStop("no bilateral unloading before relief deadline")


def leave(self, pr):
    """Version of GuardedProber._leave with one extra branch before lifting."""
    m = self.m
    m.phase = "UNLOAD"
    watch = guarded.ReleaseWatch(pr.action.direction, m.y)
    origin = m.pos.copy()
    if pr.sweep and not watch.alert:
        stop = watch.observe(m.step())
        back = min(2.35, pr.travelled_mm)
        if not stop and back > 1e-6:
            m.move(origin - np.r_[back * pr.action.direction, 0.0], speed=4.5, stop=watch.observe)
    elif not pr.sweep:
        watch.stop = "vertical"
    offset = np.linalg.norm(m.pos[:2] - origin[:2])
    interrupted = watch.alert or (pr.sweep and watch.stop != "clear")
    if pr.sweep and watch.stop == "reverse_load":
        # An opposite reaction has invalidated this pivot, regardless of
        # eventual clearance. Do not even send the window to the worker.
        pr.episode = None
        pr.free.clear()
        pr.top.clear()
        pr.result = replace(pr.result, accepted=False, reason="withdrawal_alert")
        pr.relief = relieve(m, watch, self.plane)
    z = self.plane + 3.0 - np.min(self.tool.rim @ m.R[2])
    m.move(np.r_[m.pos[:2], z], speed=4.0 if interrupted else 14.0, stop=watch.lift)
    seq = m.hold(5)
    for h in seq:
        watch.lift(h)
    if not all(guarded.quiet(h) and h.low(self.tool) > self.plane + 1.5 for h in seq[-3:]):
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
        pr.result = replace(pr.result, accepted=False, reason="withdrawal_alert")
        pr.free.clear()
        pr.top.clear()
    pr.end_stamp = m.y.stamp
    self.actions.append(pr)
    if self.record:
        self.record(pr)


def install():
    guarded.GuardedProber._leave = leave
