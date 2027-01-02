"""Optional local-datum corroboration of the original four-frame entry test.

This is a post hoc controller extension. It never accelerates the approach,
changes a depth in the base test, or supplies a shoulder or release decision.
"""

import numpy as np

from blind import mission
from blind.assembly import SeatCheck
from blind.motion import GuardStop
from profiles.paced import PacedAssembler


def lower_datum(plane, reference, start):
    """Use only the accepted, same-grasp material taps completed before the test."""
    z = float(reference["zero_mm"])
    h = np.asarray(reference["tap_height_mm"], dtype=float)
    mad = np.asarray(reference["tap_mad_mm"], dtype=float)
    spread = float(reference["spread_mm"])
    times = [reference["start_s"], reference["end_s"], start]
    if not (
        h.ndim == 1
        and h.size >= 2
        and h.shape == mad.shape
        and np.isfinite(np.r_[plane, z, spread, h, mad, times]).all()
        and times[0] < times[1] <= times[2]
        and np.max(abs(h - plane)) <= 0.21
        and abs(np.median(h) - z) < 1e-8
        and abs(np.ptp(h) - spread) < 1e-8
        and 0.0 <= spread <= 0.019
        and mad.min() >= 0.0
    ):
        raise GuardStop("invalid or stale local support for entry")
    # Same engineering reserve used for the two supporting taps at seating.
    # It is not a probability bound. A positive correction cannot waive the original test.
    reserve = float(0.010 + 0.5 * spread + 2.5 * mad.max())
    return min(plane, z - reserve), reserve


class LocalSeatCheck(SeatCheck):
    """Require both datums. A missing corroboration can never be waived by time."""

    def __init__(self, tool, plane, reference, start):
        super().__init__(tool, plane)
        value, allowance = lower_datum(plane, reference, start)
        self.offset = value - plane
        self.first = None
        self.result = dict(
            global_mm=plane,
            lower_mm=value,
            reserve_mm=allowance,
            first_nominal=None,
            first_confirmed=None,
            nominal_four_low_mm=None,
            confirmed_four_low_mm=None,
        )

    def entered(self, window):
        base = super().entered(window)
        count = len(window)
        if self.first is None:
            if not base:
                return False
            self.first = count
            self.result.update(first_nominal=count, nominal_four_low_mm=min(x[0] for x in window[-4:]))
        elif count > self.first:
            # Preserve the more stringent orientation/slip checks of the original
            # INSERT phase while the mouth test still checks axial and side load.
            last = window[-1]
            if not base or last[4] > 0.90 or last[5] > 0.48:
                raise GuardStop("lost evidence during entry corroboration")
        low = min(x[0] for x in window[-4:]) + self.offset
        if base and low > 1.65:
            self.result.update(first_confirmed=count, confirmed_four_low_mm=low)
            return True
        # Do not proceed indefinitely if a poor datum or a stalled part keeps
        # entry unconfirmed. Four further 50 Hz ticks imply at most 0.128 mm.
        if count - self.first >= 4:
            raise GuardStop("local entry not confirmed within four additional ticks")
        return False


class LocalAssembler(PacedAssembler):
    active_trial = None

    def _observe(self, trial, y):
        if self.m.phase == "ENTRY_TEST" and self.active_trial is not trial:
            if abs(self.m.dt - 0.020) > 1e-10:
                raise GuardStop("local entry variant requires 50 Hz")
            self.check = LocalSeatCheck(self.m.tool, self.plane, self.zero, trial.start)
            trial.prediction["local_entry"] = self.check.result
            self.active_trial = trial
        return super()._observe(trial, y)


def install():
    if mission.Assembler is not PacedAssembler:
        raise ValueError("install after the qualified assembler")
    mission.Assembler = LocalAssembler
