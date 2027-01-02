"""Optional conservative axial motion for short-clearance, potentially obstructed holes.

Same measured-frame API as the nominal controller. No new sensor or fixture information.
The speed limit accommodates sensor latency; it cannot provide a certified force limit.
"""

import numpy as np

from blind.assembly import Assembler
from blind.mating import TrialDesign


class StopAfterBinding:
    """After a deep stop leave the hole for inspection. Keep v6 search for mouth misses."""

    def __init__(self, base):
        self.base = base
        self.stop = False

    def choose(self):
        return None if self.stop else self.base.choose()

    def reject(self, reason):
        if reason in ("blocked_at_mouth", "partial_or_side_load"):
            self.base.reject(reason)
        else:
            self.stop = True


class GentleAssembler(Assembler):
    """Limit travel per frame and test the absolute height of the stop twice."""

    def run(self, match, limit=22, design=None):
        trial = StopAfterBinding(design or TrialDesign(self.m.tool, match))
        return super().run(match, limit, trial)

    def close_to_shoulder(self, rows):
        z = np.array(rows[-5:])
        return (
            self.check.shoulder(rows)
            and z[:, 0].min() > self.check.depth - 0.18
            and z[:, 1].max() < self.check.depth + 0.16
            and z[:, 4].max() < 0.55
        )

    def _seat(self, trial, base):
        m = self.m
        z = base[2] - self.check.depth - 0.26
        window = []
        # 0.9 mm/s in the last 1.12 mm. Preserve the existing five-sample check.
        for _ in range(90):
            c = self._observe(trial, m.step(np.r_[m.pos[:2], max(z, m.pos[2] - 0.90 * m.dt)]))
            window.append(c)
            if c[2] > 0.31 or c[3] > 0.40 or m.pos[2] <= z + 1.0e-6:
                break
        for y in m.hold(8):
            window.append(self._observe(trial, y))
        return window

    def _try(self, trial, base):
        m = self.m
        window = []
        m.phase = "ENTRY_TEST"
        for _ in range(130):
            y = m.step(m.pos - [0.0, 0.0, 1.60 * m.dt])
            c = self._observe(trial, y)
            window.append(c)
            if c[2] > 0.26 or c[3] > 0.38 or c[4] > 1.1:
                for h in m.hold(3):
                    self._observe(trial, h)
                trial.reason = "blocked_at_mouth" if c[0] < 0.5 else "partial_or_side_load"
                return False
            if self.check.entered(window):
                trial.entry = y.stamp
                break
        if not trial.entry:
            trial.reason = "no_sustained_entry"
            return False
        m.phase = "INSERT"
        near = base[2] - self.check.depth + 1.12
        # 32 um per nominal tick, instead of 145 um. The slope test is scaled
        # with commanded progress over the same five inter-sample intervals.
        for j in range(640):
            goal = max(near, m.pos[2] - 1.60 * m.dt)
            c = self._observe(trial, m.step(np.r_[m.pos[:2], goal]))
            window.append(c)
            if c[2] > 0.34 or c[3] > 0.40 or c[4] > 0.90 or c[5] > 0.48:
                trial.reason = "binding"
                return False
            if j >= 6 and c[0] - window[-6][0] < 0.35 * 5 * 1.60 * m.dt:
                trial.reason = "stalled"
                return False
            if goal <= near + 1.0e-6:
                break
        else:
            trial.reason = "axial_timeout"
            return False
        for y in m.hold(3):
            c = self._observe(trial, y)
            if c[2] > 0.34 or c[3] > 0.40:
                trial.reason = "binding"
                return False
        m.phase = "SEAT"
        first = self._seat(trial, base)
        if not self.close_to_shoulder(first):
            trial.reason = "no_shoulder" if not self.check.shoulder(first) else "premature_stop"
            return False
        trial.contact = m.y.stamp
        m.phase = "VERIFY_UNLOAD"
        m.move(np.r_[m.pos[:2], base[2] - self.check.depth + 0.51], speed=3.0)
        free = [self._observe(trial, y) for y in m.hold(5)]
        m.phase = "RESEAT"
        second = self._seat(trial, base)
        if not (self.close_to_shoulder(second) and self.check.confirmed(first, free, second)):
            trial.reason = "nonrepeatable_stop"
            return False
        trial.repeat = m.y.stamp
        trial.reason = "repeatable_shoulder"
        trial.success = True
        return True
