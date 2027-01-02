"""Post-pivot verification using the existing seven instrument channels.

The estimator waits for the planner to unload the tip. It does not prescribe a
motion, derive a hole pose, or turn a planner acknowledgement into evidence.
"""

from collections import deque

import numpy as np

from blind.tactile import InvalidTactile, patch_warning
from blind.unload import Separation

# The tip must actually be clear within 3 s. Only *uninterrupted* clear
# measurements may cover the remaining deceleration and stationary solve.
ACQUIRE_S = 3.0
POST_CLEAR_S = 1.5


class Withdrawal:
    def __init__(self, seg, candidate=None):
        # A detached, not-yet-solved segment has no candidate to write.
        # New samples can enter only this withdrawal buffer, never seg.ep.
        if candidate is None:
            if seg.closed or seg.reason or seg.ep is None or seg.ep.failure or not seg.ep.frames:
                raise InvalidTactile("no valid support window before withdrawal")
        elif not candidate["write_rim_point"] or seg.phase != "N4" or not seg.closed:
            raise InvalidTactile("candidate is not a closed N4 point")
        self.unsolved = seg if candidate is None else None
        self.candidate = candidate
        self.tool = seg.tool
        self.plane = seg.plane
        self.d = seg.d
        self.start = self.last = seg.last
        self.recent = deque(maxlen=3)
        self.observed = 0
        self.peak = self.opposed = 0.0
        self.initial = seg.ep.frames[-1].low(self.tool)
        self.return_guard = ReturnGuard(seg) if seg.phase == "N4" else None
        self.announced = False
        self.first_clear = None

    @property
    def clear(self):
        return len(self.recent) == 3 and all(z[1] for z in self.recent)

    def expired(self, now):
        """Fixed deadlines. Neither new packets nor a duplicate ack renew them."""
        if self.first_clear is None:
            return now - self.start > ACQUIRE_S
        return now - self.first_clear > POST_CLEAR_S

    def update(self, y):
        """Return a failure string on invalid, late or unsafe withdrawal."""
        if not 0 < y.stamp - self.last <= 0.055 or self.expired(y.stamp):
            return "withdrawal_timeout"
        self.observed += 1
        self.last = y.stamp
        fn = np.linalg.norm(y.force)
        mn = np.linalg.norm(y.moment)
        low = y.low(self.tool)
        if not np.isfinite([fn, mn, low, y.rms, y.slip, *y.squeeze]).all():
            return "invalid_withdrawal"
        self.peak = max(self.peak, float(fn))
        if (
            fn > 1.50
            or mn > 60
            or y.slip > 0.52
            or min(y.squeeze) < 0.31
            or y.rms > 0.052
            or y.force[2] < -0.75
        ):
            return "loaded_withdrawal"
        if self.d is not None:
            self.opposed = max(self.opposed, float(y.force[:2] @ self.d))
            if self.opposed > 0.145:
                return "reverse_load"
        if self.return_guard:
            fault = self.return_guard.update(y)
            if fault:
                return fault
        passed = low > self.plane + 1.5 and fn <= 0.16 and mn <= 4.0 and y.slip <= 0.35
        self.recent.append((low - self.plane, bool(passed)))
        if (self.announced or self.first_clear is not None) and not passed:
            return "lost_clearance"
        if self.first_clear is None and self.clear:
            self.first_clear = y.stamp
        return None

    def evidence(self):
        return dict(
            clear=self.clear,
            samples=self.observed,
            from_s=self.start,
            first_clear_s=self.first_clear,
            until_s=self.last,
            last_gaps_mm=[z[0] for z in self.recent],
            peak_N=self.peak,
            reverse_N=self.opposed,
            material_following=self.return_guard.proof if self.return_guard else None,
            max_lag_mm=self.return_guard.monitor.max_lag if self.return_guard else None,
        )


class ReturnGuard:
    """Passive evidence for a closed N4. Never read setpoints or map labels.

    A seven-sample unloaded run must include observable material motion before
    the main lift. If the motion controller cancels a window for a separate
    actuator guard, the client must also send cancel, never commit it.
    """

    def __init__(self, seg):
        y = seg.ep.frames[-1]
        self.monitor = Separation(y, seg.d, seg.ep.origin, seg.tool)
        self.plane = seg.plane
        self.proof = None
        self.reason = self.monitor.first_warning
        if self.monitor.opposing > 0.145:
            self.reason = "reverse_load"

    def update(self, y):
        if self.reason:
            return self.reason
        m = self.monitor
        warning = m.advance(y)
        if warning or patch_warning(y):
            return warning or "marker_distribution"
        if y.force[2] < -0.15:
            return "withdrawal_tension"
        if self.proof is None:
            if m.quiet >= 7 and m.witness >= 0.065:
                self.proof = dict(
                    stamp_s=y.stamp,
                    quiet_frames=m.quiet,
                    material_motion_mm=m.witness,
                    low_mm=m.low - self.plane,
                    exit_mm=m.exit_mm,
                )
            elif m.low > self.plane + 0.45:
                return "lift_without_separation"
        elif m.low <= self.plane + 0.45 and (
            np.linalg.norm(y.force) > 0.135
            or np.linalg.norm(y.moment) > 4.0
            or y.slip > 0.35
            or y.force[2] < -0.095
        ):
            return "recontact"
        return None
