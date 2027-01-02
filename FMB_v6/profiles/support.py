"""Check pressure-centroid gauging against material inferred by the blind survey.

Every coordinate below is either public CAD, a fitted map or reconstructed from
markers and FK. A lower edge projected onto solid material limits how high the
local plane can be. A conflicting centroid is discarded; a new direction must
provide genuine, independently acquired measurements. Never synthesize a tap.
"""

import numpy as np

from blind.geometry import BOARD, bounds, rz
from blind.manifold_v6 import Profile, _project
from blind.motion import GuardStop
from profiles.adaptive import AdaptiveAssembler
from profiles.distributed import PlanarPatch, consensus
from profiles.gauged import envelope, gap, select_taps
from profiles.sizing import resize


def boundary_samples(tool, spacing=0.25):
    """Densify long straight edges, keeping all vertices in the H frame."""
    points = []
    for loop in tool.tips:
        for a, b in zip(loop, np.roll(loop, -1, axis=0)):
            count = max(1, int(np.ceil(np.linalg.norm(b - a) / spacing)))
            points.append(a + np.arange(count)[:, None] * (b - a) / count)
    q = np.vstack(points)
    return np.c_[q, np.zeros(len(q))] - tool.h


class SupportCheck:
    def __init__(self, tool, match, ratio=1.0):
        if not match.accepted or tool.kind != match.kind:
            raise GuardStop("cannot gauge an unconfirmed map")
        self.vertices = boundary_samples(tool)
        self.profile = Profile(resize(tool, ratio).profile_dict())
        self.pose = np.array(match.pose, dtype=float).reshape(1, 3)
        self.limits = bounds(match.cell)
        self.cov = np.array(match.uncertainty, dtype=float)
        if not (
            np.isfinite(self.pose).all()
            and np.isfinite(self.cov).all()
            and np.linalg.eigvalsh(self.cov).min() >= -1e-10
        ):
            raise GuardStop("unreliable local support map")

    def compare(self, samples, patch):
        """Veto implausible pressure centres and geometrically ambiguous taps.

        The fitted height at a point above known solid cannot be *lower* than
        the material plane, up to uncertainty. Test only points sufficiently
        far outside every opening of the station. A one-sided test preserves
        legitimate low points over open space. Never infer that a cap scraping
        the rim has reached an assembly stop.
        """
        if patch is None or len(samples) < 5:
            return dict(reason="unreliable_patch", valid=False)
        raw = np.stack([y.transform(self.vertices) for y in samples[-5:]])
        if not np.isfinite(raw).all():
            return dict(reason="nonfinite_cap", valid=False)
        pts = np.median(raw, axis=0)
        xy = pts[:, :2] - BOARD[:2]
        field = _project(self.pose, np.ascontiguousarray(xy), self.profile.segments)[0]
        # SDF directional uncertainty propagated from the fitted (x,y,yaw).
        n = field[:, 1:3]
        q = xy - self.pose[0, :2]
        jac = np.c_[n, n[:, 1] * q[:, 0] - n[:, 0] * q[:, 1]]
        sigma = np.sqrt(np.maximum(0.0, ((jac @ self.cov) * jac).sum(axis=1)))
        # Fixed floor includes grasp placement error. Restrict the calculation
        # to this station, separated from the neighbouring aperture envelopes.
        margin = np.maximum(0.38, 0.20 + 2.0 * sigma)
        interior = np.all((xy > self.limits[0] + 1.8) & (xy < self.limits[1] - 1.8), axis=1)
        material = (field[:, 0] > margin) & interior
        count = int(material.sum())
        span = float(np.linalg.norm(np.ptp(xy[material], axis=0))) if count else 0.0
        if count < 4 or span < 1.5:
            return dict(valid=False, reason="support_unknown", count=count, span_mm=span)
        # Temporal median of the full synchronized projected lower edges.
        levels = raw[:, material, 2].min(axis=1)
        upper = float(np.median(levels))
        excess = float(patch["height_mm"] - upper)
        scatter = float(1.4826 * np.median(abs(levels - upper)))
        if np.ptp(levels) > 0.045 or scatter > 0.008:
            reason = "unstable_lower_edge"
        elif excess > 0.015 or patch["low_mm"] - patch["height_mm"] > 0.015:
            reason = "centroid_conflict"
        else:
            reason = "consistent"
        return dict(
            valid=reason == "consistent",
            reason=reason,
            count=count,
            span_mm=span,
            centroid_mm=patch["height_mm"],
            edge_limit_mm=upper,
            excess_mm=excess,
            edge_mad_mm=scatter,
            max_margin_mm=float(margin[material].max()),
        )


class MeasuredPatch(PlanarPatch):
    def __init__(self, tool, check):
        super().__init__(tool)
        self.check = check
        self.last = None

    def window(self, samples):
        raw = super().window(samples)
        self.last = self.check.compare(samples, raw)
        return raw if self.last["valid"] else None


class SupportAssembler(AdaptiveAssembler):
    def _plan(self, match):
        result = super()._plan(match)
        self.fitted = match
        return result

    def _try(self, trial, base):
        self.ratio = trial.prediction.get("opening_ratio", 1.0)
        return super()._try(trial, base)

    def _datum(self):
        m = self.m
        base = m.pos.copy()
        start = m.y.stamp
        body = envelope(m.tool, base, m.R)
        v, margin = select_taps(body, self.placed)
        surface = MeasuredPatch(m.tool, SupportCheck(m.tool, self.fitted, self.ratio))
        self.shoulder = PlanarPatch(m.tool, True)
        taps, checks, vectors = [], [], []
        for a in (0.0, np.pi / 2, np.pi / 4, -np.pi / 4):
            w = rz(a)[:2, :2] @ v
            safe = gap(body, self.placed, w)
            if safe < 1.6:
                continue
            margin = min(margin, safe)
            for sign in [1.0, -1.0]:
                vectors.append(sign * w)
                surface.last = None
                taps.append(self._tap_patch(base + np.r_[sign * w, 0.0], surface))
                checks.append(surface.last or dict(valid=False, reason="no_touch"))
            m.phase = "GAUGE_RETURN"
            m.move(base, speed=6.0)
            m.hold(5)
            check = consensus(taps)
            if check is not None:
                spread, ids, median = check
                return dict(
                    start_s=start,
                    end_s=m.y.stamp,
                    offset_mm=v,
                    planned_margin_capped_mm=margin,
                    used=ids,
                    attempted=len(taps),
                    directions_mm=vectors,
                    patches=taps,
                    geometry_checks=checks,
                    tap_height_mm=[taps[i]["height_mm"] for i in ids],
                    tap_mad_mm=[taps[i]["mad_mm"] for i in ids],
                    zero_mm=median,
                    spread_mm=spread,
                )
        reasons = ",".join(c["reason"] for c in checks)
        raise GuardStop(f"no repeatable material-supported datum ({reasons})")
