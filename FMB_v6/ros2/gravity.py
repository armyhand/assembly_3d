"""One grasp, four unloaded orientations and at most one pending local tare.

The passive node never asks the arm to move. A planner labels static periods.
Positions, load, timing and excitation are independently checked. An individual
normal force and its measured moment arm are needed for every tactile marker.
"""

from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation

from blind.tactile import InvalidTactile
from profiles import gravity_fit as gf

ORIENTATION_SAMPLES = 160
LOCAL_SAMPLES = 64


def check(ok, message):
    if not ok:
        raise InvalidTactile(message)


def measured(decoder, batch, y):
    """Get actual H in G even if the free handle frame is not aligned with G."""
    _, B, P, _, F, *_ = decoder.transform(batch)
    check(batch.stamp == y.stamp, "gravity_sample_time")
    t = y.relative[:3]
    r = Rotation.from_matrix(B.T @ y.R).as_rotvec()
    sample = replace(y, relative=np.r_[t, r])
    return sample, gf.normal_moment(P, F[..., 1], t)


class Reference:
    """Frame-matched moments and a one-use local reference for a single N4."""

    def __init__(self, gains, ref, gravity, com):
        self.gains = gains
        self.ref = ref
        self.gravity = np.asarray(gravity, float).copy()
        self.com = np.asarray(com, float).copy()
        self.moments = {}
        self.used = False

    def add(self, y, normal):
        check(not self.used and y.stamp not in self.moments, "repeated_reference_sample")
        check(0.0 < y.stamp - self.ref.stamp <= 17.0, "old_local_reference")
        self.moments[y.stamp] = normal

    def propose(self, ep, first):
        check(not self.used, "local_reference_consumed")
        self.used = True
        check(all(y.stamp in self.moments for y in ep.frames), "missing_normal_moment")
        normal = [self.moments[y.stamp] for y in ep.frames]
        candidate, reason = gf.proposal(ep, first, normal, self.gains, self.ref, self.gravity, self.com)
        details = dict(
            status=reason,
            original_mm=first.point,
            proposed_mm=candidate.point,
            shift_mm=np.linalg.norm(candidate.point - first.point),
            original_sigma_mm=first.sigma,
            proposed_sigma_mm=candidate.sigma,
            identification=self.gains,
            local_reference=self.ref,
        )
        return candidate, details


class CalibrationSequence:
    """State specific to the passive ROS node. Reset on tare or any fault."""

    def __init__(self, decoder):
        self.decoder = decoder
        self.holds = []
        self.gains = self.reference = self.session = None
        self.nominal = self.collecting = self.lower_bound = None
        self.points = []
        self.normal = []

    def begin(self, cmd, survey):
        check(not self.collecting, "unfinished_reference")
        op = cmd["op"]
        if op == "gravity_hold":
            k = cmd.get("index")
            check(
                type(k) is int and k == len(self.holds) + 1 and k <= 4 and self.gains is None,
                "gravity_orientation_order",
            )
            plane = float(cmd["plane_mm"])
            check(
                np.isfinite(plane) and (self.nominal is None or abs(self.nominal - plane) < 0.005),
                "gravity_plane_changed",
            )
            self.nominal = plane
            self.lower_bound = plane + 18.0
            self.collecting = op
            return "collect_gravity", dict(index=k, required=ORIENTATION_SAMPLES)
        check(
            op == "free_hold" and self.gains is not None and survey and survey["valid"],
            "unqualified_free_hold",
        )
        session = cmd.get("session")
        check(isinstance(session, str) and session and session != self.session, "new_free_session_required")
        # A search that does not find a wall can be superseded by a new free hold.
        # Its baseline is immediately and irrevocably discarded.
        self.session = session
        self.reference = None
        self.lower_bound = survey["datum_mm"] + 0.35
        self.collecting = op
        return "collect_local", dict(required=LOCAL_SAMPLES)

    def sample(self, y, m):
        check(
            self.collecting and y.low(self.decoder.tool) >= self.lower_bound, "insufficient_free_clearance"
        )
        check(
            min(y.squeeze) >= 0.31
            and y.slip <= 0.35
            and y.rms <= 0.052
            and np.linalg.norm(y.force) <= 0.145
            and np.linalg.norm(y.moment) <= 2.5,
            "loaded_or_unstable_reference",
        )
        self.points.append(y)
        self.normal.append(m)
        global_hold = self.collecting == "gravity_hold"
        if len(self.points) < (ORIENTATION_SAMPLES if global_hold else LOCAL_SAMPLES):
            return None
        self.collecting = None
        rows, normal = self.points, self.normal
        self.points, self.normal = [], []
        if global_hold:
            gf.steady(rows, ORIENTATION_SAMPLES)
            self.holds.append(rows)
            if len(self.holds) == 4:
                self.gains = gf.identify(self.holds, self.decoder.gravity)
                self.holds = []
                return "gravity_ready", dict(identification=self.gains)
            return "orientation_ready", dict(index=len(self.holds))
        ref = gf.baseline(rows, normal, self.gains, self.decoder.gravity, self.decoder.com)
        self.reference = Reference(self.gains, ref, self.decoder.gravity, self.decoder.com)
        return "local_ready", dict(local_reference=ref)

    def attach(self, segment, session, stamp):
        check(not self.collecting and self.gains is not None, "gravity_identification_required")
        if segment.phase == "N2":
            check(
                self.nominal is not None and abs(segment.plane - self.nominal) <= 0.005,
                "gravity_plane_changed",
            )
            return
        check(session == self.session and self.reference is not None, "matching_local_reference_required")
        check(0 <= stamp - self.reference.ref.stamp < 12.0, "old_local_reference")
        segment.gravity_reference = self.reference
        self.reference = self.session = None
