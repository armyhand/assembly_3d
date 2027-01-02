"""Paired supplemental controller for gravity and local free-space references.

Both arms of the comparison move and acquire all reference packets. Only the
point used after withdrawal differs. This module is copied into a standalone
policy process. It has no link to the physics or replay modules.
"""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from blind import frontend, mission
from blind.contact import Result
from blind.geometry import BOARD
from blind.motion import GuardStop
from profiles import gravity_fit as gf
from profiles import paced, qualified

GAIN_TICKS = 160
ZERO_TICKS = 64
ORIENTATIONS = ((1, 1), (-1, 1), (-1, -1), (1, -1))


def targets():
    return [Rotation.from_rotvec(np.array([a, b, 0.0]) * 0.33).as_matrix() for a, b in ORIENTATIONS]


@dataclass
class ComparedPoint(Result):
    gravity_comparison: dict | None = None


class ReferencedEpisode(paced.PendingEpisode):
    def finish(self):
        first = super().finish()
        if not first.accepted or self.model != "point" or self.seed.get("poly") is None:
            return first
        second, status = gf.proposal(
            self, first, self.normal, self.gains, self.ref, self.gravity, self.tool.com
        )
        used = second if self.apply_correction else first
        return ComparedPoint(
            **vars(used),
            gravity_comparison=dict(
                enabled=self.apply_correction,
                status=status,
                original=first.point,
                proposed=second.point,
                original_sigma_mm=first.sigma,
                proposed_sigma_mm=second.sigma,
                corrected_rms_Nmm=second.torque_rms if status == "corrected" else None,
                shift_mm=np.linalg.norm(second.point - first.point),
            ),
        )


class ReferencedProber(qualified.QualifiedProber):
    def _enter(self, pr, action):
        start = super()._enter(pr, action)
        if action.cell >= 0:
            self._zero_local(pr)
        return start

    def _zero_local(self, pr):
        m = self.m
        m.normal = {}
        # Already at rest over the intended N1 location. Wait out the last
        # motion and the fixed packet delay, then require measured clearance.
        m.hold(8)
        m.phase = "FREE_HOLD"
        ys = []
        moments = []
        for _ in range(ZERO_TICKS):
            y = m.step()
            if y.low(m.tool) < self.plane + 0.35:
                raise GuardStop("insufficient local reference clearance")
            ys.append(y)
            moments.append(gf.marker_normal(y, m.frame))
        pr.free_reference = gf.baseline(ys, moments, m.gains, m.decoder.gravity, m.tool.com)
        pr.grasp_reference = np.median([y.relative for y in ys], axis=0)

    def _renew(self, pr, base, tip, distance):
        """Stop a long free ray before expiry. Revisit its known quiet part.

        There is no extrapolation of the free baseline. The tip rises on a
        previously traversed, unloaded stretch. A new N1 descent is mandatory
        even though this repeats the same heading inside one v6 action.
        """
        m = self.m
        a = pr.action
        d = np.r_[a.direction, 0.0]
        start = m.y.stamp
        m.phase = "REFRESH"

        def contact(y):
            from blind.unload import settled

            return not settled(y) or np.linalg.norm(y.moment) > 1.55

        if any(contact(m.step()) for _ in range(4)):
            return False, distance, "renew_stop"
        x = distance - 0.34
        p = base + x * d
        if m.move(p - [0.0, 0.0, a.depth], speed=1.45, stop=contact):
            return False, distance, "renew_back"
        if m.move(p + [0.0, 0.0, 0.84], speed=3.2, stop=contact):
            return False, x, "renew_rise"
        if any(contact(m.step()) for _ in range(6)):
            return False, x, "renew_settle"
        old = pr.free_reference.stamp
        self._zero_local(pr)
        ok, _ = self._down(pr, p, tip)
        pr.renewals.append(
            dict(
                start_s=start,
                old_ref_s=old,
                new_ref_s=pr.free_reference.stamp,
                resume_mm=x,
                end_s=m.y.stamp,
                descent_ok=ok,
            )
        )
        if not ok:
            # Retain the raw sweep in its own field. This is an interrupted
            # N1 and needs its vertical return, not a loaded wall retreat.
            pr.earlier_sweep = pr.sweep
            pr.sweep = []
            return False, x, "renew_descent"
        m.phase = "N3"
        return True, x, ""

    def _leave(self, pr):
        ep = pr.episode
        m = self.m
        if ep is not None and pr.action.cell >= 0:
            ep.gravity = m.decoder.gravity.copy()
            ep.gains = m.gains
            ep.ref = pr.free_reference
            ep.normal = [m.normal[y.stamp] for y in ep.frames]
            ep.apply_correction = m.apply_correction
        super()._leave(pr)


class ReferencedMission(qualified.QualifiedMission):
    def info(self):
        info = super().info()
        info["gravity_identification"] = self.m.gains
        info["correction_enabled"] = self.m.apply_correction
        return info


def install(retiming, enabled):
    if type(enabled) is not bool:
        raise ValueError("explicit treatment required")
    retiming.install()

    class ReferenceMotion(retiming.TransferMotion):
        gains = None
        apply_correction = enabled

        def pick(self, tool):
            # Neutral wrist only at the high end of a verified release path.
            if self.phase == "RETREAT":
                self.phase = "CLEARANCE"
                self.move(R=np.eye(3), omega=1.1)
            self.gains = None
            super().pick(tool)
            self.phase = "CLEARANCE"
            self.move(BOARD + [82.0, 24.0, 94.0], np.eye(3), speed=175.0)
            holds = []
            for R in targets():
                self.phase = "CLEARANCE"
                self.move(R=R, omega=0.56)
                self.hold(14)
                self.phase = "GRAVITY_HOLD"
                ys = []
                for _ in range(GAIN_TICKS):
                    y = self.step()
                    if y.low(tool) < BOARD[2] + 18.0:
                        raise GuardStop("insufficient gravity calibration clearance")
                    ys.append(y)
                holds.append(ys)
            self.gains = gf.identify(holds, self.decoder.gravity)
            self.phase = "CLEARANCE"
            self.move(R=np.eye(3), omega=0.56)
            self.hold(6)

        def step(self, *args, **kwargs):
            y = super().step(*args, **kwargs)
            if self.phase in ("N3", "N4"):
                self.normal[y.stamp] = gf.marker_normal(y, self.frame)
            return y

    frontend.Episode = ReferencedEpisode
    mission.Motion = ReferenceMotion
    mission.Prober = ReferencedProber
    mission.Mission = ReferencedMission
