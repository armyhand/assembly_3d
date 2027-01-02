"""Selective axial settling when a differential shoulder check is inconclusive.

The first decision uses exactly the distributed-support rule. A measured,
small residual tilt can authorize one axial settling motion. All absolute and
relative checks must still pass independently on the two final plateaus.
"""

import numpy as np

from profiles.distributed import DistributedAssembler
from profiles.gentle import GentleAssembler
from profiles.preloaded import permit_load


def secure(row):
    """Fast abort on a loss of support, side load or unreliable tactile tracking."""
    return bool(
        np.all(np.isfinite(row))
        and 0.16 <= row[2] <= 1.40
        and row[3] <= 0.30
        and row[4] <= 0.40
        and row[5] <= 0.50
        and row[6] <= 0.052
    )


class AdaptiveAssembler(DistributedAssembler):
    def _seat(self, trial, base):
        rows = super()._seat(trial, base)
        self.invalid_preload = False
        # Do not move further once the shoulder already passes. Evaluate the
        # same rule as the caller, preserving only its final evaluations in
        # stop_checks. The preliminary measurements go under preloads.
        if not GentleAssembler.close_to_shoulder(self, rows):
            return rows
        passed = super().close_to_shoulder(rows)
        before = self.checks.pop()
        if passed:
            return rows
        c = np.median(rows[-5:], axis=0)
        if before["height_mm"] is None or not permit_load(
            c, before, self.zero["zero_mm"], self.check.depth
        ):
            return rows
        m = self.m
        z0 = m.pos[2]
        floor = max(base[2] - self.check.depth - 0.26, z0 - 0.084)
        entry = dict(
            phase=m.phase, start_s=m.y.stamp, before=before, initial_Fz_N=c[2], stop="travel_limit"
        )
        trial.prediction.setdefault("preloads", []).append(entry)
        for _ in range(12):
            z = max(floor, m.pos[2] - 0.35 * m.dt)
            if z >= m.pos[2] - 1e-8:
                break
            row = self._observe(trial, m.step(np.r_[m.pos[:2], z]))
            rows.append(row)
            if not secure(row):
                self.invalid_preload = True
                entry["stop"] = "unstable"
                break
            if row[2] >= 0.86:
                entry["stop"] = "preload"
                break
        if not self.invalid_preload:
            for _ in range(9):
                row = self._observe(trial, m.step())
                rows.append(row)
                if not secure(row):
                    self.invalid_preload = True
                    entry["stop"] = "unstable"
                    break
        entry.update(
            end_s=m.y.stamp,
            travel_mm=z0 - m.pos[2],
            final_Fz_N=float(np.median(rows[-5:], axis=0)[2]),
            after=self.shoulder.window(self.seat_bank),
        )
        return rows

    def close_to_shoulder(self, rows):
        if self.invalid_preload:
            self.checks.append(
                dict(
                    **{"pass": False},
                    height_mm=None,
                    gap_mm=None,
                    allowance_mm=None,
                    reason="unstable_preload",
                )
            )
            return False
        return super().close_to_shoulder(rows)
