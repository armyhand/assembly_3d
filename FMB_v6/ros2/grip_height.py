"""One independent contact under a new grasp on an unchanged horizontal fixture.

Same measurement test for live ROS and forward-only reading of the saved tape.
No new support point, fitted height, position or actuator target is published.
"""

from collections import deque

import numpy as np

from blind.tactile import InvalidTactile, patch_warning


def height_evidence(down, up, tool, plane):
    if len(down) < 3 or len(up) < 3:
        raise InvalidTactile("missing_height_window")
    samples = list(down)[-3:]
    h = [y.low(tool) for y in samples]
    force = float(np.median([y.force[2] for y in samples]))
    free = np.linalg.norm(samples[-1].force) <= 0.135 and plane - h[-1] >= 0.48
    safe = all(
        np.linalg.norm(y.force) <= 1.50
        and np.linalg.norm(y.moment) <= 60
        and y.slip <= 0.52
        and min(y.squeeze) >= 0.31
        and not patch_warning(y)
        and y.force[2] >= -0.75
        for y in up
    )
    unloaded = all(
        y.low(tool) > plane + 1.5
        and np.linalg.norm(y.force) <= 0.16
        and np.linalg.norm(y.moment) <= 4
        and y.slip <= 0.35
        for y in up[-3:]
    )
    z = float(np.median(h))
    valid = bool(
        not free
        and force > 0.16
        and abs(z - plane) < 0.145
        and np.ptp(h) < 0.08
        and safe
        and unloaded
        and not any(patch_warning(y) for y in samples)
    )
    return dict(
        valid=valid,
        datum_mm=z,
        error_mm=z - plane,
        span_mm=float(np.ptp(h)),
        load_N=force,
        clear=bool(safe and unloaded),
    )


class HeightCheck:
    def __init__(self, tool, plane):
        self.tool = tool
        self.plane = plane
        self.down = deque(maxlen=3)
        self.n = 0
        self.raising = False
        self.up = []

    def retreat(self):
        if self.raising or self.n < 4:
            raise InvalidTactile("missing_height_window")
        self.raising = True

    def sample(self, y):
        self.n += 1
        if (
            self.n > 360
            or patch_warning(y)
            or min(y.squeeze) < 0.31
            or y.slip > 0.52
            or np.linalg.norm(y.force) > 1.5
            or np.linalg.norm(y.moment) > 60.0
        ):
            raise InvalidTactile("unsafe_height_observation")
        if not self.raising:
            self.down.append(y)
            return None
        if y.force[2] < -0.75 or len(self.up) >= 150:
            raise InvalidTactile("unable_to_verify_height_return")
        self.up.append(y)
        if len(self.up) < 3:
            return None
        proof = height_evidence(self.down, self.up, self.tool, self.plane)
        return proof if proof["clear"] else None
