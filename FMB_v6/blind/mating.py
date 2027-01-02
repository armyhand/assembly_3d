"""Finite spiral design and binary information gain using only the fitted map.
This module never tests the true slot. Probabilities rank physical trials only.
"""

from itertools import product

import numpy as np
from scipy.special import expit, xlogy

from .geometry import rz
from .manifold_v6 import Profile, _project

ASSEMBLY_REWARD = 8.0


def spiral(radius=3.0, pitch=0.6, spacing=0.4):
    """Upstream v6 Archimedean grid in mm."""
    theta = 0.0
    a = pitch / (2.0 * np.pi)
    yield np.zeros(2)
    while theta < radius / a:
        theta = min(radius / a, theta + min(0.4, spacing / np.hypot(a, a * theta)))
        yield a * theta * np.array([np.cos(theta), np.sin(theta)])


def trial_offsets(limit=None):
    kept = []
    for p in spiral():
        if kept and min(np.linalg.norm(p - q) for q in kept) < 0.24:
            continue
        kept.append(p)
        yield p
        if limit is not None and len(kept) >= limit:
            return


def entropy(x):
    return -xlogy(x, x) - xlogy(1.0 - x, 1.0 - x)


class TrialDesign:
    """A 3D sigma grid with a low-weight broad component for setup errors.
    Predicted fit is a preference. Only SeatCheck can accept an insertion.
    """

    def __init__(self, tool, match):
        self.tool = tool
        self.match = match
        self.offsets = np.array(list(trial_offsets()))
        # Quadrature in the joint xy/yaw posterior. Integrate residual
        # rack, grasp and handling uncertainty instead of assuming exact IK.
        z = np.array(list(product([-1.0, 0.0, 1.0], repeat=3)))
        weights = np.prod(np.where(z == 0, 2.0 / 3.0, 1.0 / 6.0), axis=1)
        cov = match.uncertainty + np.diag([0.13**2, 0.13**2, np.deg2rad(0.32) ** 2])
        d = z @ np.linalg.cholesky(3.0 * cov).T
        # Sparse rings ensure a sequence of negative responses can move the posterior.
        a = np.arange(20) * np.pi / 10.0
        xy = np.c_[np.cos(a), np.sin(a), np.zeros(len(a))]
        broad = np.vstack([r * xy for r in (0.6, 1.0, 1.5, 2.0, 2.6, 3.0)])
        self.poses = match.pose + np.vstack([d, broad])
        self.w = np.r_[0.94 * weights, np.full(len(broad), 0.06 / len(broad))]
        self.profile = Profile(tool.profile_dict())
        self.mesh = np.vstack(tool.tips) @ rz(match.pose[2])[:2, :2].T + match.pose[:2]
        self.known = {}
        self.visited = []
        self.excluded = set()
        self.last = 0
        self.tries = 0

    def response(self, j):
        if j not in self.known:
            # Contour sampling is an approximation to the likelihood, not an
            # insertion or feedback test. The less probable wrong class can jam.
            samples = self.mesh + self.offsets[j]
            field = _project(self.poses, samples, self.profile.segments)
            margin = -field[:, :, 0].max(axis=1)
            self.known[j] = 0.003 + 0.994 * expit((margin - 0.06) / 0.065) * self.match.confidence
        return self.known[j]

    def merit(self, j):
        probabilities = self.response(j)
        p = self.w @ probabilities
        mi = max(0.0, float(entropy(p) - self.w @ entropy(probabilities)))
        u = (ASSEMBLY_REWARD * p + mi) / (1.0 + 0.16 * self.tries)
        return dict(probability=float(p), binary_mi=mi, utility=float(u))

    def preview(self):
        # Nominal first. Then test physical points on the same bounded spiral.
        # Re-order nearby samples only. Every lateral move occurs above the rim.
        if not self.visited and not self.excluded:
            j = 0
        else:
            candidates = [
                i for i in range(len(self.offsets)) if i not in self.visited and i not in self.excluded
            ]
            if not candidates:
                return None

            def merit(i):
                delta = np.linalg.norm(self.offsets[i] - self.offsets[self.last])
                return self.merit(i)["utility"] / (1.0 + 0.12 * delta)

            j = max(candidates[:12], key=merit)
        return j

    def choose(self):
        j = self.preview()
        if j is None:
            return None
        self.visited.append(j)
        self.last = j
        return self.offsets[j], dict(index=j, **self.merit(j))

    def reject(self, reason):
        # A non-repeatable shoulder or an ambiguous bind carries less evidence
        # against alignment than a repeatable lip obstruction.
        reliability = 0.975 if reason == "blocked_at_mouth" else 0.58
        likelihood = 1.0 - reliability * self.response(self.last)
        self.w *= likelihood
        self.w /= self.w.sum()
        self.tries += 1
