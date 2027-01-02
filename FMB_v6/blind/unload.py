"""Causal unloading evidence, shared by the arm and the passive ROS estimator.

All distances are in mm. Neither desired wrist motion nor an unverified pivot
counts as separation. The sensor fit yields H in base and H in G, so we can
recover G from the same packet even when the wrist is turning slightly.
"""

from collections import deque

import numpy as np
from scipy.spatial.transform import Rotation

from .tactile import patch_warning


def grip(y):
    G = y.R @ Rotation.from_rotvec(y.relative[3:]).as_matrix().T
    return y.p - G @ y.relative[:3], G


def grasp_point(relative, point):
    return relative[:3] + Rotation.from_rotvec(relative[3:]).apply(point)


def settled(y):
    return bool(
        np.linalg.norm(y.force) <= 0.085
        and np.linalg.norm(y.moment) <= 2.8
        and y.slip <= 0.35
        and min(y.squeeze) >= 0.31
        and not patch_warning(y)
    )


class Separation:
    """Latch early danger signals, using a single held-body material identity.

    Stored elastic strain can unwind before a point begins to exit. A mismatch
    alone is therefore not a collision signal. Require rising opposing load or
    stalled upward progress under growing tension. No branch authorizes motion.
    """

    def __init__(self, y, d, point, tool):
        self.d = np.asarray(d, float)
        self.point = np.asarray(point, float)
        if (
            self.point.shape != (3,)
            or self.d.shape != (2,)
            or not np.isfinite(self.point).all()
            or not np.isclose(np.linalg.norm(self.d), 1.0)
        ):
            raise ValueError("bad material or ray")
        self.tool = tool
        g, G = grip(y)
        self.c0 = y.transform(self.point)
        self.ref = G.T @ (self.c0 - g)
        self.before = deque(maxlen=3)
        self.quiet = 0
        self.neutral = None
        self.witness = 0.0
        self.proven = None
        self.first_warning = None
        self.max_lag = 0.0
        self.advance(y)

    def advance(self, y):
        g, G = grip(y)
        self.carriage = g
        self.grip_mm = -float((g + G @ self.ref - self.c0)[:2] @ self.d)
        self.exit_mm = -float((y.transform(self.point) - self.c0)[:2] @ self.d)
        self.lag = self.grip_mm - self.exit_mm
        self.max_lag = max(self.max_lag, self.lag)
        self.opposing = float(y.force[:2] @ self.d)
        self.low = y.low(self.tool)
        self.quiet = self.quiet + 1 if settled(y) else 0
        if self.quiet < 2:
            self.neutral = y.transform(self.point)
        self.witness = float(np.linalg.norm(y.transform(self.point) - self.neutral))
        if self.quiet >= 4 and self.witness >= 0.065 and self.proven is None:
            self.proven = y.stamp
        self.before.append((g[2], self.low, y.force[2], self.opposing, self.lag))
        reason = None
        if patch_warning(y):
            reason = "marker_distribution"
        if len(self.before) == 3:
            a, b, c = self.before
            if (
                self.grip_mm > 0.12
                and self.exit_mm < 0.055
                and self.lag > 0.105
                and c[4] > a[4] + 0.012
                and c[3] > 0.022
                and c[3] > a[3] + 0.025
            ):
                reason = "return_stall"
            if c[0] - a[0] > 0.020 and c[1] - a[1] < 0.012 and c[2] < -0.12 and c[2] < a[2] - 0.045:
                reason = "tip_stall"
        if reason and self.first_warning is None:
            self.first_warning = reason
        return reason
