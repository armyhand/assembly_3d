"""Screen one release for access to unfinished stations, from a partial map."""

from dataclasses import dataclass

import numpy as np

from profiles.gauged import envelope, gap

from .corridor import CAT, block, insertion_clearance, plan_probe, tap_clearance
from .geometry import bounds, rz, wrap
from .kin import LIMIT, ik
from .motion import GuardStop
from .probe import Probe


@dataclass
class Choice:
    yaw: float
    rotation: np.ndarray
    margin: float
    wrist: float
    obstacle: object
    taps: int
    lookahead: dict | None = None


def layers(placed):
    # Release estimates can have small roll/pitch. Exact projections in the
    # 3-D certificate retain them. This is a second, vertical envelope test.
    return [envelope(CAT[o.kind], o.h, rz(np.arctan2(o.R[1, 0], o.R[0, 0]))) for o in placed]


def tap_routes(tool, base, R, placed, plane):
    body = envelope(tool, base, R)
    old = layers(placed)
    for r in (2.20, 1.70, 1.30):
        options = []
        for deg in (0, 90, 45, -45, 22.5, -22.5, 67.5, -67.5):
            v = rz(np.deg2rad(deg))[:2, 0] * r
            available = gap(body, old, v)
            if available >= 1.60 and tap_clearance(tool, base, R, placed, v, plane):
                options.append((v, available))
        if len(options) >= 2:
            return options[0][0], options[0][1], options
    raise GuardStop("no safe opposed material reference path")


def variants(match, placed, plane, offset=None, full=True):
    """Equivalent shaft orientations must also admit gauging, opening and retreat."""
    from profiles.retiming import inverse_batch

    t = CAT[match.kind]
    found = []
    old = layers(placed)
    xy = match.pose[:2] + (0.0 if offset is None else offset)
    for j in range(t.order):
        yaw = wrap(match.pose[2] + j * t.period)
        R = rz(yaw)
        pos = t.handle(match.pose[:2], R)
        pos[2] = plane + t.h[2]
        dest = t.handle(xy, R)
        dest[2] = pos[2]
        try:
            q = ik(dest, R)
            qs = inverse_batch(
                np.array([dest - [0, 0, t.depth + 0.75], pos + [0, 0, 66.0], dest + [0, 0, 55.0]]),
                np.broadcast_to(R, (3, 3, 3)),
            )
            if np.min(LIMIT - np.abs(qs)) < 0.035:
                continue
            turns = np.stack([rz(u) for u in np.linspace(0, yaw, 19)])
            rot = inverse_batch(np.tile(pos + [0, 0, 65.0], (len(turns), 1)), turns)
            if np.abs(np.diff(rot, axis=0)).max() > np.pi:
                continue
            clearance = gap(envelope(t, dest, R), old)
            if clearance < 1.90:
                continue
            swept = insertion_clearance(t, xy, R, placed, lateral=0.26)
            if swept < 0.0:
                continue
            if offset is not None and np.linalg.norm(offset) > 1.0e-8:
                # The actual offset moves from the central position above the
                # plate. This check is stricter: retain the whole insertion tube.
                mid = xy - 0.5 * offset
                if (
                    insertion_clearance(t, mid, R, placed, lateral=0.26 + 0.5 * np.linalg.norm(offset))
                    < 0.0
                ):
                    continue
            taps = len(tap_routes(t, dest + [0.0, 0.0, 0.82], R, placed, plane)[2]) if full else 0
        except (ValueError, GuardStop):
            continue
        obs = block(match, R)
        if offset is not None:
            obs = block(match, R, obs.h + np.r_[offset, 0.0])
        found.append(
            Choice(float(yaw), R, float(clearance), float(abs(q[-1]) + 0.15 * abs(yaw)), obs, taps)
        )
    return sorted(found, key=lambda v: (-min(5.0, v.margin), v.wrist))


def future_insertions(known, placed, plane):
    """Backtrack over symmetry representatives in fixed inventory order.

    This is a sufficient witness on current accepted point estimates. Unknown
    stations are intentionally excluded: their hole centres are not available.
    """
    if not known:
        return []
    m = known[0]
    for v in variants(m, placed, plane, full=False):
        # The future tap needs two usable opposed axes, not a single lucky ray.
        try:
            pos = CAT[m.kind].handle(m.pose[:2], v.rotation)
            pos[2] = plane + 40.82
            tap_routes(CAT[m.kind], pos, v.rotation, placed, plane)
        except GuardStop:
            continue
        rest = future_insertions(known[1:], placed + [v.obstacle], plane)
        if rest is not None:
            return [dict(kind=m.kind, cell=m.cell, yaw=v.yaw, margin=v.margin)] + rest
    return None


def probe_routes(track, next_tool, placed, plane):
    """Test independent azimuths from a measured pocket or the public cell.

    These are accessibility witnesses, not predicted sensor results. They are
    never appended to a map. The actual probe is checked again after pickup.
    """
    lo, hi = bounds(track.cell)
    mid = (lo + hi) / 2
    anchors = [mid]
    if track.pockets:
        anchors.insert(0, np.asarray(track.pockets[-1]))
    elif track.starts:
        anchors.insert(0, np.asarray(track.starts[0]))
    depth = 0.88 if next_tool.kind != 7 else 1.15
    feasible = []
    trials = 0
    for k in (0, 2, 4, 6, 1, 3, 5, 7):
        d = rz(k * np.pi / 4)[:2, 0]
        for anchor in anchors:
            x = np.clip(anchor, lo + 6.0, hi - 6.0)
            ray = Probe(track.cell, x, d, depth=depth, travel=9.0)
            ok, n = plan_probe(next_tool, ray, placed, plane, 4.0, fast=True)
            trials += n
            if ok:
                feasible.append(k)
                break
    return dict(
        cell=track.cell,
        kind=next_tool.kind,
        sectors=feasible,
        axes=len({x % 4 for x in feasible}),
        tested=trials,
    )


def release_plan(policy, match, offset):
    """No completed work can be removed or reordered to rescue a blocked route."""
    plane = policy.plane
    placed = policy.placed
    remaining = [k for k in policy.order if k not in policy.completed and k != match.kind]
    known = {}
    unresolved = []
    for t in policy.tracks:
        if t.cell == match.cell or t.cell in policy.locked:
            continue
        if t.selected is not None and t.selected.accepted:
            known[t.selected.kind] = t.selected
        else:
            unresolved.append(t)
    planned = [known[k] for k in remaining if k in known]
    variants_now = variants(match, placed, plane, offset)
    review = []
    eligible = []
    at_risk = set()
    for v in variants_now:
        after = placed + [v.obstacle]
        routes = future_insertions(planned, after, plane)
        tests = []
        risk = []
        weak = []
        if routes is not None and remaining:
            for t in unresolved:
                # Finite evidence can support a provisional insertion check.
                # A weak fit never provides a fictitious lock or a hole label.
                m = t.selected
                if (
                    m is not None
                    and m.n >= 5
                    and m.confidence >= 0.70
                    and m.q85 < 0.55
                    and min(m.support) >= 1
                ):
                    if not variants(m, after, plane, full=False):
                        weak.append(t.cell)
                proof = probe_routes(t, CAT[remaining[0]], after, plane)
                tests.append(proof)
                if proof["axes"] < 2 or len(proof["sectors"]) < 3:
                    risk.append(t.cell)
        record = dict(
            yaw=v.yaw,
            margin=v.margin,
            remaining_known=routes,
            probe_witness=tests,
            critical_cells=risk,
            uncertain_insertion=weak,
            unresolved=[t.cell for t in unresolved],
        )
        review.append(record)
        if routes is None:
            continue
        if risk or weak:
            at_risk.update(risk + weak)
            continue
        available = [len(a["sectors"]) for a in tests]
        future = [min(6.0, r["margin"]) for r in routes]
        value = (
            min([8] + available),
            sum(available),
            min([v.margin, 6.0] + future),
            sum(future),
            v.taps,
            -v.wrist,
        )
        eligible.append((value, v))
    if not eligible:
        why = "pending_probe_access" if at_risk else "blocked_insertion_or_release"
        return None, dict(reason=why, critical_cells=sorted(at_risk), examined=review)
    v = max(eligible, key=lambda a: a[0])[1]
    v.lookahead = dict(
        reason="clear", selected_yaw=v.yaw, examined=review, feasible=len(eligible), count=len(variants_now)
    )
    return v, v.lookahead
