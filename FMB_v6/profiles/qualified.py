"""Off-contact computation, with N2 validity and leveling as preconditions.

No new sensors or truth channels. A rejected plane leaves the tool at the
last unloaded clearance. Loss of a pad or a fault during motion stops issuing
new setpoints. Holding a motor target on hardware requires a separate drive
watchdog and a locally validated recovery sequence.
"""

import numpy as np

from blind import mission
from blind.motion import GuardStop
from blind.tactile import InvalidTactile
from profiles import paced
from profiles.qualification import qualify


def datum_set(actions):
    pts, heights = [], []
    for r in actions:
        if not (
            r.kind == "datum"
            and r.action.source == "datum"
            and r.episode is not None
            and not r.episode.failure
            and r.withdrawal.get("clear")
            and not r.withdrawal.get("alert", True)
            and r.result.accepted
            and r.result.model == "point"
            and r.result.rank == 3
        ):
            return dict(valid=False, reason="datum_not_confirmed", index=len(pts))
        pts.append(r.result.point)
        heights.append(r.episode.plane)
    return qualify(pts, heights)


class QualifiedMotion(paced.PacedMotion):
    """An unexpected missing tick in a periodic stream vetoes the next target."""

    interval = None

    def step(self, *args, **kwargs):
        previous = self.last_stamp
        y = super().step(*args, **kwargs)
        if previous is not None:
            delta = self.last_stamp - previous
            if self.interval is None:
                if not 0.019 <= delta <= 0.0419:
                    raise InvalidTactile("unsupported initial frame spacing")
                self.interval = delta
            if abs(delta - self.interval) > 0.30 * self.interval:
                raise InvalidTactile("missed or irregular tactile packet")
        return y


class QualifiedProber(paced.PacedProber):
    certificate = None

    def calibrate(self):
        # The base routine collects all N1 estimates but does not expose a
        # usable plane to the planner until this function has returned.
        try:
            h = super().calibrate()
        except (GuardStop, InvalidTactile):
            self.certificate = datum_set(self.actions)
            raise
        self.certificate = datum_set(self.actions)
        if not self.certificate["valid"]:
            raise GuardStop("N2 survey: " + self.certificate["reason"])
        if not np.isclose(h, self.certificate["datum_mm"], atol=1e-9, rtol=0):
            raise GuardStop("N2 survey: inconsistent surface reference")
        return h


class QualifiedMission(paced.PacedMission):
    def run(self):
        try:
            super().run()
        except (GuardStop, InvalidTactile):
            # The original motion logger writes these only after calibrate().
            # Preserve completed rejected corner records for post-test analysis.
            if self.phase == "datum" and self.prober is not None:
                for r in self.prober.actions:
                    self.log.probe(r, False, {})
                self.log.event("datum_rejected", dict(certificate=self.prober.certificate))
            raise

    def info(self):
        result = super().info()
        cert = self.prober.certificate if self.prober is not None else None
        result["survey"] = cert
        if not cert or not cert["valid"]:
            result["plane"] = None
        return result


def install():
    paced.install()
    mission.Motion = QualifiedMotion
    mission.Prober = QualifiedProber
    mission.Mission = QualifiedMission
