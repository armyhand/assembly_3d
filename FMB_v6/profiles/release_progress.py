"""An extra veto when the support stays in place while the hand is backing off.

Use only measured marker kinematics, the planned return target and the load
inferred from the pads. The material proxy belongs to the held part, not to
the fixture. A cue invalidates the entire contact and is never a release.
"""

from dataclasses import replace

import numpy as np

from blind.motion import GuardStop
from profiles import early_unload, guarded
from profiles.release_relief import safe
from profiles.stable_direction import SustainedDirection


class ProgressWatch(SustainedDirection):
    def __init__(self, direction, initial, material):
        self.material = np.asarray(material, float).copy()
        if self.material.shape != (3,) or not np.isfinite(self.material).all():
            raise GuardStop("missing material reference before withdrawal")
        self.origin = initial.transform(self.material)
        self.pending = None
        self.evidence = None
        super().__init__(direction, initial)

    def advance(self, y, distance):
        # The hard protections, the strong turn rule, the low initial alignment
        # rule and the original two-frame check retain priority.
        if self.observe(y):
            return True
        prev, self.pending = self.pending, None
        if len(self.forces) < 3 or self.initial is None or self.initial < 0.65 or distance < 0.25:
            return False
        f = np.median(self.forces, axis=0)
        level = float(np.linalg.norm(f))
        if not 0.105 <= level < 0.18:
            return False
        axis = f / level
        score = float(-axis @ self.direction)
        lag = float(np.linalg.norm((y.transform(self.material) - self.origin)[:2]))
        torque = float(np.linalg.norm(y.moment))
        if not (score < 0.65 and self.initial - score > 0.20 and lag <= 0.05 and torque > 3.6):
            return False
        if not safe(y):
            raise GuardStop("unsafe shallow contact during release check")
        row = dict(
            stamp_s=y.stamp,
            target_mm=distance,
            material_mm=lag,
            median_N=level,
            alignment=score,
            torque_Nmm=torque,
            axis=axis,
        )
        if prev is None or prev["axis"] @ axis < 0.90:
            self.pending = row
            return False
        if not 0.0 < y.stamp - prev["stamp_s"] <= 0.026:
            raise GuardStop("withdrawal clock discontinuity")
        self.axis = axis
        self.turn = score
        self.alignment = self.initial
        self.stop, self.alert = "changing_direction", True
        self.evidence = [prev, row]
        return True


def leave(self, pr):
    if not pr.sweep or pr.episode is None or not pr.episode.frames or pr.episode.failure:
        return early_unload.leave(self, pr)
    m = self.m
    if not np.isclose(m.dt, 0.020):
        raise GuardStop("withdrawal progress check requires 50 Hz")
    m.phase = "UNLOAD"
    watch = ProgressWatch(pr.action.direction, m.y, pr.episode.origin)
    start = m.pos.copy()

    def check(y):
        return watch.advance(y, float(np.linalg.norm((m.pos - start)[:2])))

    if not watch.alert:
        stop = check(m.step())
        back = min(2.35, pr.travelled_mm)
        if not stop and back > 1e-6:
            m.move(start - np.r_[back * pr.action.direction, 0.0], speed=4.5, stop=check)
    offset = float(np.linalg.norm((m.pos - start)[:2]))
    if watch.stop == "changing_direction":
        pt = pr.episode.origin.copy()
        pr.episode = None
        pr.free.clear()
        pr.top.clear()
        pr.result = replace(pr.result, accepted=False, reason="withdrawal_alert")
        pr.relief = early_unload.separate(m, watch, self.plane, pt)
        pr.relief.update(
            initial_alignment=watch.initial,
            sustained_alignment=watch.sustained,
            recovered_alignment=watch.recovered,
            progress_evidence=watch.evidence,
        )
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


def install():
    guarded.GuardedProber._leave = leave
