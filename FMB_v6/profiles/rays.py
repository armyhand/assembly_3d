"""Local-policy ablation. Preserve mapping, global selection and all physical checks.

Only hide the posterior and the current shape from local candidate design.
The original planner then uses its own coverage-ray branch with actual measured
free-space anchors. This removes shape-informed proposals, entropy, pose gain
and predicted feasibility *together*. It is not a one-weight intervention.
"""

from blind.policy import Policy, Track


class RayTrack(Track):
    def local_candidate(self, probe, rng):
        posterior, selected = self.posterior, self.selected
        try:
            self.posterior = self.selected = None
            return super().local_candidate(probe, rng)
        finally:
            self.posterior, self.selected = posterior, selected


class RayPolicy(Policy):
    def __init__(self, cat, seed):
        super().__init__(cat, seed)
        self.tracks = [RayTrack(c, cat, self.profiles) for c in range(9)]
