"""Current measured opening-scale adjustment for one physical trial."""

from blind.mating import TrialDesign
from blind.policy import Policy
from profiles.sizing import resize


class SizedDesign(TrialDesign):
    def __init__(self, tool, match, sizing):
        super().__init__(resize(tool, sizing["used_scale"]), match)
        self.sizing = sizing

    def merit(self, j):
        merits = super().merit(j)
        merits["opening_ratio"] = self.sizing["used_scale"]
        merits["original_pose"] = self.sizing["changes"][self.tool.stem]["original"]
        return merits


# The interleaved policy only needs the measured scale and physical trial design.
SizedPolicy = Policy
