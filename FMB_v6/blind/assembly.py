"""Finite spiral trial, entry, guarded insertion, axial re-seat and release.
All tests are computed from the same bilateral markers and measured FK used
in exploration. No call to spiral_hit(), fits(), or the hidden scene.
"""

from dataclasses import dataclass, field

import numpy as np

from .geometry import rz, wrap
from .kin import fk, ik
from .mating import TrialDesign
from .motion import GuardStop


@dataclass
class Trial:
    kind: int
    cell: int
    index: int
    xy: np.ndarray
    yaw: float
    start: float
    offset: np.ndarray
    prediction: dict = field(default_factory=dict)
    reason: str = "not_started"
    entry: float = 0.0
    end: float = 0.0
    min_depth: float = 0.0
    max_depth: float = 0.0
    align_deg: float = 0.0
    peak: float = 0.0
    contact: float = 0.0
    repeat: float = 0.0
    success: bool = False
    path: list = field(default_factory=list)


class SeatCheck:
    """Four separate statements. Passing the tip plane never implies assembly."""

    def __init__(self, tool, plane):
        self.plane = plane
        self.depth = tool.depth
        self.rim = tool.rim

    def read(self, y):
        d = (self.plane - y.p[2]) - self.rim @ y.R[2]
        return np.array(
            [
                d.min(),
                d.max(),
                y.force[2],
                np.linalg.norm(y.force[:2]),
                np.degrees(np.arccos(np.clip(y.R[2, 2], -1.0, 1.0))),
                y.slip,
                y.rms,
            ]
        )

    def entered(self, window):
        if len(window) < 4:
            return False
        z = np.array(window[-4:])
        return bool(
            np.all(
                (z[:, 0] > 1.65)
                & (z[:, 1] < self.depth - 2.0)
                & (abs(z[:, 2]) < 0.52)
                & (z[:, 3] < 0.40)
                & (z[:, 4] < 1.0)
                & (z[:, 5] < 0.48)
                & (z[:, 6] < 0.052)
            )
        )

    def shoulder(self, window):
        if len(window) < 5:
            return False
        z = np.array(window[-5:])
        return bool(
            np.all(
                (z[:, 0] > self.depth - 0.43)
                & (z[:, 1] < self.depth + 0.31)
                & (z[:, 2] > 0.23)
                & (z[:, 2] < 2.55)
                & (z[:, 3] < 0.64)
                & (z[:, 4] < 0.70)
                & (z[:, 5] < 0.54)
                & (z[:, 6] < 0.052)
            )
            and np.ptp(z[:, 0]) < 0.085
        )

    def confirmed(self, first, unloaded, second):
        return bool(
            self.shoulder(first)
            and self.shoulder(second)
            and len(unloaded) >= 3
            and max(abs(r[2]) for r in unloaded[-3:]) < 0.18
            and min(r[0] for r in first[-5:]) - max(r[0] for r in unloaded[-3:]) > 0.23
            and abs(np.median(np.array(first[-5:])[:, 0]) - np.median(np.array(second[-5:])[:, 0])) < 0.18
        )


class Assembler:
    def __init__(self, motion, plane, record=None):
        self.m = motion
        self.plane = plane
        self.record = record
        self.trials = []

    def _plan(self, match):
        m = self.m
        t = m.tool
        # All symmetry representatives are planned using only the fitted pose and the wrist limits.
        variants = []
        for j in range(t.order):
            yaw = wrap(match.pose[2] + j * t.period)
            R = rz(yaw)
            pos = t.handle(match.pose[:2], R)
            pos[2] = self.plane + t.h[2]
            try:
                q = ik(pos, R)
                ik(pos - [0, 0, t.depth + 0.75], R)
                ik(pos + [0, 0, 66.0], R)
            except ValueError:
                continue
            variants.append((abs(q[-1]) + 0.15 * abs(yaw), yaw, pos, R))
        if not variants:
            raise GuardStop("no reachable symmetry representative")
        _, yaw, pos, R = min(variants, key=lambda v: v[0])
        return yaw, pos, R

    def _observe(self, trial, y):
        c = self.check.read(y)
        trial.peak = max(trial.peak, float(np.linalg.norm(y.force)))
        trial.min_depth = float(c[0])
        trial.max_depth = float(c[1])
        trial.align_deg = float(c[4])
        trial.path.append(np.r_[y.stamp, c])
        return c

    def _withdraw(self, base):
        m = self.m
        m.phase = "REJECT_RETRACT"
        # Unload along the very same approach; no lateral spiral motion below the surface.
        depth = base[2] - m.pos[2]
        m.move(np.r_[m.pos[:2], base[2] + 0.82], speed=10.0 if depth > 1.5 else 6.0)
        m.hold(4)
        if np.linalg.norm(m.y.force) > 0.25:
            raise GuardStop("remains loaded on retreat")

    def _seat(self, trial, base):
        m = self.m
        z = base[2] - self.check.depth - 0.31
        window = []
        for _ in range(90):
            y = m.step(np.r_[m.pos[:2], max(z, m.pos[2] - 0.033)])
            c = self._observe(trial, y)
            window.append(c)
            if c[2] > 0.33 or c[3] > 0.65 or m.pos[2] <= z + 1.0e-6:
                break
        for y in m.hold(8):
            window.append(self._observe(trial, y))
        return window

    def _try(self, trial, base):
        m = self.m
        m.phase = "ENTRY_TEST"
        window = []
        for _ in range(102):
            y = m.step(m.pos - [0, 0, 0.042])
            c = self._observe(trial, y)
            window.append(c)
            if c[2] > 0.28 or c[3] > 0.38 or c[4] > 1.1:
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
        # Stop on lateral jamming, rising normal resistance or loss of parallelism.
        m.phase = "INSERT"
        for i in range(165):
            target = max(base[2] - self.check.depth + 1.12, m.pos[2] - 0.145)
            y = m.step(np.r_[m.pos[:2], target])
            c = self._observe(trial, y)
            window.append(c)
            if c[2] > 0.62 or c[3] > 0.53 or c[4] > 0.95 or c[5] > 0.52:
                trial.reason = "binding"
                return False
            if i >= 6 and c[0] - window[-6][0] < 0.24:
                trial.reason = "stalled"
                return False
            if target <= base[2] - self.check.depth + 1.13:
                break
        for h in m.hold(3):
            self._observe(trial, h)
        m.phase = "SEAT"
        first = self._seat(trial, base)
        if not self.check.shoulder(first):
            trial.reason = "no_shoulder"
            return False
        trial.contact = m.y.stamp
        # An independent unload and re-seat rules out a transient decrease in force.
        m.phase = "VERIFY_UNLOAD"
        m.move(np.r_[m.pos[:2], base[2] - self.check.depth + 0.51], speed=4.0)
        free = [self._observe(trial, y) for y in m.hold(5)]
        m.phase = "RESEAT"
        second = self._seat(trial, base)
        if not self.check.confirmed(first, free, second):
            trial.reason = "nonrepeatable_stop"
            return False
        trial.repeat = m.y.stamp
        trial.reason = "repeatable_shoulder"
        trial.success = True
        return True

    def run(self, match, limit=22, design=None):
        m = self.m
        t = m.tool
        if t.kind != match.kind:
            raise ValueError("inventory mismatch")
        self.check = SeatCheck(t, self.plane)
        yaw, pos, R = self._plan(match)
        m.phase = "ALIGN"
        from .corridor import height

        clear = self.plane + 105.0
        turn = self.plane + height(t, m.placed)
        if m.pos[2] < turn:
            m.move(np.r_[m.pos[:2], turn], speed=85.0)
        m.move(R=np.eye(3), omega=1.15)
        if m.pos[2] < clear:
            m.move(np.r_[m.pos[:2], clear], speed=98.0)
        m.move(np.r_[pos[:2], clear], np.eye(3), speed=170.0, omega=1.15)
        m.move(R=R, omega=1.25)
        m.hold(6)
        # Estimate grasp deflection at this orientation before entering the uncertain region.
        delta = []
        for _ in range(6):
            u = m.step()
            g, G = fk(m.frame.q)
            delta.append(u.p - g)
        pos = pos - np.median(delta, axis=0)
        m.move(pos + [0.0, 0.0, 5.0], speed=90.0)
        m.move(pos + [0.0, 0.0, 0.82], speed=18.0)
        m.hold(3)
        if design is None:
            design = TrialDesign(t, match)
        for i in range(limit):
            decision = design.choose()
            if decision is None:
                break
            offset, forecast = decision
            base = pos + np.r_[offset, 0.0]
            if i or np.linalg.norm(offset) > 1.0e-9:
                m.phase = "SPIRAL"
                m.move(base + [0.0, 0.0, 0.82], speed=8.0)
                m.hold(3)
            tr = Trial(
                t.kind, match.cell, i, match.pose[:2] + offset, yaw, m.y.stamp, offset, prediction=forecast
            )
            ok = self._try(tr, base)
            tr.end = m.y.stamp
            self.trials.append(tr)
            if self.record:
                self.record(tr)
            if ok:
                # Back off the elastic overshoot before opening, preserve the seated object.
                m.phase = "RELAX"
                m.move(np.r_[m.pos[:2], base[2] - t.depth + 0.045], speed=2.5)
                m.hold(4)
                m.release()
                return tr
            self._withdraw(base)
            design.reject(tr.reason)
        return self.trials[-1]
