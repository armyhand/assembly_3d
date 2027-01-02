"""A second, development-only withdrawal experiment.

A light horizontal reaction that progressively deviates from the return ray
can mean that the held point is not following the commanded path. Discard the
contact. Require observed tip motion as well as low load before slow lifting.
"""

from collections import deque
from dataclasses import replace

import numpy as np

from blind.motion import GuardStop
from profiles import guarded
from profiles.release_relief import safe


class DirectionWatch(guarded.ReleaseWatch):
    def __init__(self, direction, initial):
        self.forces = deque(maxlen=3)
        self.alignment = self.axis = self.turn = None
        super().__init__(direction, initial)

    def observe(self, y):
        if super().observe(y):
            return True
        self.forces.append(y.force[:2])
        if len(self.forces) < 3:
            return False
        f = np.median(self.forces, axis=0)
        mag = np.linalg.norm(f)
        if mag < 0.18:
            return False
        axis = f / mag
        alignment = float(-axis @ self.direction)
        if self.alignment is None:
            self.alignment = alignment
        if self.alignment >= 0.65 and alignment < 0.55 and self.alignment - alignment > 0.20:
            self.turn = alignment
            self.stop, self.alert, self.axis = "changing_direction", True, axis
            return True
        return False


def separate(m, watch, plane, point):
    # Use a body-fixed support proxy determined at preload. Compare its
    # reconstructed position with its position at intervention.
    if not (
        m.phase == "UNLOAD"
        and np.isclose(m.dt, 0.02)
        and watch.stop == "changing_direction"
        and watch.alert
        and watch.axis is not None
        and np.isclose(np.linalg.norm(watch.axis), 1)
        and np.asarray(point).shape == (3,)
        and np.isfinite(point).all()
    ):
        raise GuardStop("unverified direction correction request")
    t0 = m.y.stamp
    start = m.pos.copy()
    axis = watch.axis
    first = m.y.transform(point)
    peak = 0.0
    quiet_count = 0
    verifying = False
    minimum = 1e9
    for i in range(61):
        y = m.y
        if not safe(y) or not -1.95 < y.low(m.tool) - plane < 0.25:
            raise GuardStop("direction correction outside light envelope")
        watch.reverse = max(watch.reverse, float(y.force[:2] @ watch.direction))
        if watch.reverse > 0.145 or float(y.force[:2] @ axis) < -0.145 or y.force[2] < -0.30:
            raise GuardStop("new reaction during direction correction")
        peak = max(peak, float(np.linalg.norm(y.force)))
        watch.peak = max(watch.peak, peak)
        shift = float((y.transform(point) - first)[:2] @ axis)
        if i >= 4 and shift >= 0.18:
            verifying = True
        if verifying and shift >= 0.14 and guarded.quiet(y, 0.105, 3.6):
            minimum = min(minimum, shift)
            quiet_count += 1
        else:
            quiet_count = 0
            minimum = 1e9
        if quiet_count == 5:
            return dict(
                start_s=t0,
                end_s=y.stamp,
                ticks=i,
                peak_N=peak,
                arc_mm=np.linalg.norm(m.pos - start),
                xy_mm=m.pos[:2] - start[:2],
                axis=axis,
                first_alignment=watch.alignment,
                last_alignment=watch.turn,
                min_material_shift_mm=minimum,
                material=point,
                quiet_frames=quiet_count,
                retained=False,
            )
        if i == 60:
            break
        # 1.3 mm/s, with a short ramp after the return has stopped.
        step = 0.0 if i < 4 or verifying else min(1.0, (i - 3) / 4) * 1.30 * m.dt
        p = m.pos + np.r_[step * axis, 0.0]
        if np.linalg.norm(p - start) > 0.85:
            raise GuardStop("tip did not separate within correction distance")
        m.step(p)
    raise GuardStop("tip separation not verifiable")


def leave(self, pr):
    # Keep the original withdrawal exactly for non-sweep motions. Only a
    # supported pivot supplies a body-fixed material point for this monitor.
    if not pr.sweep or pr.episode is None or not pr.episode.frames or pr.episode.failure:
        return _old(self, pr)
    m = self.m
    m.phase = "UNLOAD"
    watch = DirectionWatch(pr.action.direction, m.y)
    start = m.pos.copy()
    if not watch.alert:
        stop = watch.observe(m.step())
        back = min(2.35, pr.travelled_mm)
        if not stop and back > 1e-6:
            m.move(start - np.r_[back * pr.action.direction, 0.0], speed=4.5, stop=watch.observe)
    offset = np.linalg.norm(m.pos[:2] - start[:2])
    if watch.stop == "changing_direction":
        # Retain only the originally identified material proxy. This episode
        # and its free-space evidence are permanently invalidated before moving.
        pt = pr.episode.origin.copy()
        pr.episode = None
        pr.free.clear()
        pr.top.clear()
        pr.result = replace(pr.result, accepted=False, reason="withdrawal_alert")
        pr.relief = separate(m, watch, self.plane, pt)
    elif watch.stop == "reverse_load":
        raise GuardStop("return reversed before tip separation")
    z = self.plane + 3.0 - np.min(self.tool.rim @ m.R[2])
    m.move(
        np.r_[m.pos[:2], z], speed=4.0 if watch.alert or watch.stop != "clear" else 14.0, stop=watch.lift
    )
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


_old = guarded.GuardedProber._leave


def install():
    guarded.GuardedProber._leave = leave
