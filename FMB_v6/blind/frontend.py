"""Shared, causal N1–N4 estimator used by ROS 2 and for offline playback.
The planner announces a search direction and the start/end of a pivot.
Announcements do not assert that physical contact occurred. All evidence is tactile.
"""

from collections import deque

import numpy as np

from .contact import Episode, Result, plane_seed, support_seed, unit
from .tactile import InvalidTactile, patch_warning

# Use the existing shallow-search clearance as a *minimum* length of
# engaged sidewall at the proposed pivot of a multi-shaft probe. A remote
# low vertex cannot certify the seat of a different part of a curved lobe.
MIN_FLANK_MM = 0.48


def axial_reserve(tool, history, point):
    """Signed distance of the candidate to the tool's bottom plane, in H.

    The seed is fixed in the robot base during the three preload samples.
    h is the CAD displacement of the handle origin from the shaft end.
    This test uses no target shape, fixture transform or physics contact.
    """
    values = np.asarray([tool.h[2] + (point - y.p) @ y.R[:, 2] for y in history], dtype=float)
    if values.shape != (3,) or not np.isfinite(values).all():
        raise InvalidTactile("invalid_flank_reserve")
    return float(np.min(values))


def round_cluster(tool):
    """Detect a group of round shafts from the known CAD loops alone."""
    if len(tool.tips) < 2:
        return False
    for loop in tool.tips:
        if len(loop) < 12:
            return False
        radius = np.linalg.norm(loop - np.mean(loop, axis=0), axis=1)
        if np.ptp(radius) > 0.02 * np.mean(radius):
            return False
    return True


def rim_trigger(y, rounded=False):
    """First-load bracket for both the physical controller and sensor reader."""
    lateral, total = (0.180, 0.215) if rounded else (0.222, 0.315)
    return np.linalg.norm(y.force[:2]) >= lateral or np.linalg.norm(y.force) >= total


def start_window(tool, plane, history, direction=None, onset=None):
    """Use only preloaded frames at the current support. Direction=None is N2."""
    ys = list(history)
    datum = direction is None
    if len(ys) < (2 if datum else 3):
        raise InvalidTactile("short_preload")
    ys = ys[-(2 if datum else 3) :]
    f = np.median([h.force for h in ys], axis=0)
    last = ys[-1]
    if datum:
        if f[2] <= 0.16:
            raise InvalidTactile("weak_normal")
        seed = plane_seed(tool, last, plane)
    else:
        if any(patch_warning(y) for y in ys):
            raise InvalidTactile("patch_warning")
        if np.linalg.norm(f[:2]) <= 0.16:
            raise InvalidTactile("weak_lateral")
        alignment = -unit(f[:2]) @ unit(np.asarray(direction)[:2])
        if alignment < 0.48 or abs(f[2]) > 0.235 or np.linalg.norm(f) > 0.395:
            raise InvalidTactile("oblique_or_compressed")
        if max(np.linalg.norm(y.force - f) for y in ys) > 0.095:
            raise InvalidTactile("unstable_preload")
        seed = support_seed(tool, last, plane, f, direction)
        if seed is None:
            raise InvalidTactile("ambiguous_support")
    mode = "line" if seed["width"] > 1.8 else "point"
    ep = Episode(tool, plane, seed, model=mode, onset=onset)
    if not datum and mode == "point" and len(tool.tips) > 1:
        seed["axial_reserve_mm"] = axial_reserve(tool, ys, seed["p"])
        if seed["axial_reserve_mm"] < MIN_FLANK_MM:
            ep.failure = "short_flank"
            return ep
    for y in ys:
        if not ep.push(y):
            break
    return ep


class Segment:
    """One action. A rejected window remains rejected until a new explicit seek.
    Returning to free space starts a new support, never a continuation of old keys.
    """

    def __init__(self, tool, phase, plane, direction=None):
        if phase not in ("N2", "N4"):
            raise ValueError("stage must be N2 or N4")
        self.phase = phase
        self.tool = tool
        self.plane = float(plane)
        if not np.isfinite(self.plane):
            raise ValueError("plane_mm must be measured and finite")
        if phase == "N4":
            v = np.asarray(direction, float)
            if v.shape != (2,) or not np.isfinite(v).all() or np.linalg.norm(v) < 1e-6:
                raise ValueError("direction_xy is required")
            self.d = unit(v)
        else:
            self.d = None
        self.history = deque(maxlen=6)
        self.rounded = phase == "N4" and round_cluster(tool)
        self.ep = None
        self.bracket = None
        self.n_free = 0
        self.first_free = None
        self.last = None
        self.reason = ""
        self.closed = False
        self.frames = 0

    def invalidate(self, why):
        if not self.reason:
            self.reason = why
        if self.ep is not None and not self.ep.failure:
            self.ep.failure = self.reason
        return False

    def sample(self, y):
        if self.reason or self.closed:
            return False
        if self.last is not None and not 0.0 < y.stamp - self.last <= 0.055:
            return self.invalidate("stale")
        t0 = self.last
        self.last = y.stamp
        self.frames += 1
        if self.ep is not None:
            if self.frames > 1500:
                return self.invalidate("segment_timeout")
            if not self.ep.push(y):
                return self.invalidate(self.ep.failure)
            return True
        n = np.linalg.norm(y.force)
        if not np.isfinite(n) or n > 2.45 or y.slip > 0.66 or min(y.squeeze) < 0.31 or y.rms > 0.052:
            return self.invalidate("unsafe_preload")
        if (
            self.phase == "N4"
            and self.bracket is None
            and n < 0.085
            and y.low(self.tool) < self.plane - 0.4
        ):
            self.n_free += 1
            if self.first_free is None:
                self.first_free = y.p.copy()
        hit = rim_trigger(y, self.rounded) if self.phase == "N4" else n > 0.24
        if self.bracket is None and hit and t0 is not None:
            self.bracket = (t0, y.stamp)
        self.history.append(y)
        return True

    def pivot(self):
        if self.closed or self.reason or self.ep is not None:
            return self.invalidate("unexpected_pivot")
        if self.bracket is None:
            return self.invalidate("no_onset")
        if self.phase == "N4" and self.n_free < 2:
            return self.invalidate("no_free_prefix")
        try:
            if self.phase == "N2":
                est = np.median([y.low(self.tool) for y in list(self.history)[-3:]])
                if abs(est - self.plane) > 0.65:
                    return self.invalidate("unexpected_plane")
                self.plane = est
            self.ep = start_window(self.tool, self.plane, self.history, self.d, self.bracket)
            if self.ep.failure:
                return self.invalidate(self.ep.failure)
        except InvalidTactile as exc:
            return self.invalidate(str(exc))
        return True

    def output(self, finish=False):
        if self.closed:
            raise InvalidTactile("segment already finalized")
        if finish:
            self.closed = True
        if self.reason or self.ep is None:
            return Result(reason=self.reason or "no_pivot")
        r = self.ep.solve(require_return=True)
        if r.model == "line" and r.accepted:
            r.reason = "line_only"
        return r
