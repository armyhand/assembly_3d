"""Recover a reliable unloading reference after an oblique first reading.

Only motor-axis geometry and tactile observations are used. Do not relax any
existing load or clearance veto. Only an already supported pivot permits the
intervention and all its contact evidence must subsequently be discarded.
"""

from collections import deque

import numpy as np

from profiles import early_unload, guarded


class SustainedDirection(early_unload.DirectionWatch):
    """Add a sustained directional reference only if the original was oblique."""

    include_first = True

    def __init__(self, direction, initial):
        self.recent = deque(maxlen=3)
        self.sustained = None
        self.initial = None
        self.recovered = False
        super().__init__(direction, initial)

    def observe(self, y):
        if self.include_first:
            if super().observe(y):
                return True
        else:
            if guarded.ReleaseWatch.observe(self, y):
                return True
            self.forces.append(y.force[:2])
        if len(self.forces) < 3:
            return False
        force = np.median(self.forces, axis=0)
        mag = float(np.linalg.norm(force))
        if mag < 0.18:
            self.recent.clear()
            return False
        axis = force / mag
        score = float(-axis @ self.direction)
        if self.initial is None:
            self.initial = score
        if self.initial >= 0.65:
            # An informative first direction remains governed by the original rule.
            return False
        self.recent.append(score)
        if len(self.recent) == 3 and min(self.recent) >= 0.65:
            self.sustained = max(self.sustained or 0.0, min(self.recent))
        if self.sustained is None or score >= 0.55 or self.sustained - score <= 0.20:
            return False
        self.alignment = self.sustained
        self.turn = score
        self.stop, self.alert, self.axis = "changing_direction", True, axis
        self.recovered = True
        return True


class AddedBranchOnly(SustainedDirection):
    """Diagnostic arm, to isolate the added branch on the existing trajectory."""

    include_first = False


_original = early_unload.separate


def separate(m, watch, plane, point):
    result = _original(m, watch, plane, point)
    result.update(
        initial_alignment=watch.initial,
        sustained_alignment=watch.sustained,
        recovered_alignment=watch.recovered,
    )
    return result


def install(only_added=False):
    early_unload.DirectionWatch = AddedBranchOnly if only_added else SustainedDirection
    early_unload.separate = separate
    early_unload.install()
