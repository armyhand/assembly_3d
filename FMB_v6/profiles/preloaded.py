"""Low-speed axial preload when a tilted, near-seat patch is inconclusive.

This profile keeps the two localized gauge tests and unload between seats.
Only the terminal preload is changed. All distances in mm and loads estimated
from the two gels. The control limits are engineering commissioning values.
"""

import numpy as np

from profiles.distributed import DistributedAssembler


def permit_load(c, patch, datum, depth):
    """Never enlarge a deep obstruction or a clearly high, already stable stop."""
    if patch is None or not np.isfinite(c).all() or not np.isfinite(datum):
        return False
    return bool(
        c[0] > depth - 0.20
        and c[1] < depth + 0.16
        and 0.20 < c[2] < 0.86
        and c[3] < 0.26
        and c[4] < 0.32
        and c[5] < 0.48
        and c[6] < 0.052
        and abs(patch["height_mm"] - datum) < 0.080
        and abs(patch["low_mm"] - datum) < 0.055
        and abs(patch["high_mm"] - datum) < 0.130
    )


class PreloadedAssembler(DistributedAssembler):
    """Settle a near-flat shoulder with a strictly axial, bounded approach."""

    def _seat(self, trial, base):
        m = self.m
        rows = super()._seat(trial, base)
        state = self.shoulder.window(self.seat_bank)
        c = np.median(rows[-5:], axis=0)
        entry = dict(phase=m.phase, start_s=m.y.stamp, before=state, initial_Fz_N=c[2], travel_mm=0.0)
        trial.prediction.setdefault("preloads", []).append(entry)
        if not permit_load(c, state, self.zero["zero_mm"], self.check.depth):
            entry["stop"] = "no_extra_load"
            return rows
        # 7 um per tick at 50 Hz, 84 um maximum. The operating point is
        # below 1 N; latency and calibration preclude a hard force guarantee.
        z0 = m.pos[2]
        floor = max(base[2] - self.check.depth - 0.26, z0 - 0.084)
        entry["stop"] = "travel_limit"
        for _ in range(12):
            z = max(floor, m.pos[2] - 0.35 * m.dt)
            if z >= m.pos[2] - 1e-8:
                break
            row = self._observe(trial, m.step(np.r_[m.pos[:2], z]))
            rows.append(row)
            if row[2] >= 0.86:
                entry["stop"] = "preload"
                break
            if row[2] < 0.16 or row[3] > 0.30 or row[4] > 0.40 or row[5] > 0.50 or row[6] > 0.052:
                entry["stop"] = "unstable"
                break
        for y in m.hold(9):
            rows.append(self._observe(trial, y))
        entry.update(
            end_s=m.y.stamp,
            travel_mm=z0 - m.pos[2],
            final_Fz_N=float(np.median(rows[-5:], axis=0)[2]),
            after=self.shoulder.window(self.seat_bank),
        )
        return rows
