"""Blind mission with slower contact approach, a covariance-aware pivot and tactile sizing.

Only the measured robot state and pad readings are consumed. This module is
also used in the stand-alone measurement-only test, without a physics engine.
"""

import numpy as np

from blind import frontend, mission
from blind.contact import section
from blind.directed import Directed, certify
from blind.geometry import BOARD
from blind.kin import fk
from blind.motion import GuardStop
from blind.probe import Prober, Response, bound_ray, pivot
from blind.tactile import InvalidTactile, patch_warning
from profiles.adaptive import AdaptiveAssembler
from profiles.contact_refit import CorrelatedEpisode
from profiles.sized import SizedPolicy


def unsafe(y):
    """An early escape from loading. The hard grip stop in Motion is independent."""
    return (
        np.linalg.norm(y.force) > 1.50
        or np.linalg.norm(y.moment) > 60.0
        or y.slip > 0.52
        or y.rms > 0.052
        or min(y.squeeze) < 0.31
    )


def next_increment(m, d, last, previous, braking, bias, rounded=False):
    """Budget the pending command, encoder lag, braking and a fixed reserve.

    A 50 Hz feedback packet reflects the previous target. Most of a blind ray
    is uncertain, including a nominally free pocket after changing tools.
    """
    y = m.y
    f = float(np.linalg.norm(y.force))
    torque = float(np.linalg.norm(y.moment))
    closing = max(0.0, float((m.pos - fk(m.frame.q)[0] - bias) @ d))
    braking = braking or f >= 0.065 or torque >= 1.20
    vmax = 0.82 if braking else 2.35
    if rounded:
        vmax = 0.54 if braking else 1.65
    v = last / m.dt
    # 0.145 mm is the allowed free-motion pipeline, not a known obstacle distance.
    budget = 0.145 - max(closing, last) - v * v / (2 * 170.0) - 0.022
    proposed = min(m.dt * vmax, last + 0.018, max(0.0, budget))
    if braking:
        # Additional limit during the deliberate preload. A sudden stiff
        # response never justifies pushing farther to obtain an onset.
        growth = max(0.0, f - previous)
        proposed = min(proposed, 0.011 if growth > 0.041 or f > 0.17 else 0.0164)
        if rounded and (growth > 0.03 or f > 0.14):
            proposed = min(proposed, 0.008)
    return proposed, braking, closing


def unstable(y, previous, d):
    f = y.force
    mag = np.linalg.norm(f)
    if unsafe(y) or patch_warning(y):
        return "tactile_warning"
    if mag > 0.45 or np.linalg.norm(y.moment) > 21 or y.slip > 0.35:
        return "load_ceiling"
    if f[2] > 0.225 or f[2] < -0.18:
        return "axial_contact"
    if f[2] > 0.085 and f[:2] @ d > -0.024:
        return "compressive_contact"
    if mag > 0.105 and previous @ f < -0.0025 and np.linalg.norm(previous) > 0.066:
        return "load_reversal"
    if mag > 0.245 and mag - np.linalg.norm(previous) > 0.15:
        return "rapid_loading"
    return ""


def falling_preload(history, y):
    """A grazing round shaft can lose bending support before rim onset.

    After sustained light loading, a sudden collapse of the observed
    moment is not a free-space cue. End the search while the load is low.
    This check is independent of the ordinary hard release thresholds.
    """
    torque = float(np.linalg.norm(y.moment))
    lost = (
        len(history) == 3
        and min(history) > 1.8
        and torque < 0.50 * max(history)
        and np.linalg.norm(y.force) < 0.085
    )
    history.append(torque)
    if not lost:
        del history[:-3]
    return lost


class CautiousProber(Prober):
    def _leave(self, pr):
        m = self.m
        m.phase = "UNLOAD"
        if pr.sweep:
            # After an interrupted arc the current commanded tip can differ
            # from the last scan pose. Do not back up past the start of the ray.
            retreat = min(2.35, pr.travelled_mm)
            if retreat > 1.0e-6:
                m.move(m.pos - np.r_[pr.action.direction * retreat, 0.0], speed=9.0)
        z = self.plane + 3.0 - np.min(self.tool.rim @ m.R[2])
        m.move(np.r_[m.pos[:2], z], speed=25.0)
        m.hold(3)
        if np.linalg.norm(m.y.force) > 0.30:
            raise GuardStop("failed to unload")
        pr.end_stamp = m.y.stamp
        self.actions.append(pr)
        if self.record:
            self.record(pr)

    def run(self, a):
        a.travel = bound_ray(a)
        m = self.m
        pr = Response(a, start_stamp=m.y.stamp)
        pr.travelled_mm = 0.0
        pr.brake_s = None
        base, tip = self._enter(pr, a)
        control = Directed(a, self.tool, self.plane, m.dt)
        pr.admittance = control.audit
        ok, _ = self._down(pr, base, tip)
        rounded = frontend.round_cluster(self.tool)
        pr.initial = "free" if ok else pr.kind
        pr.entry = None
        pr.entry_trace = []
        pr.renewals = []
        distance = 0.0
        pr.braking = dict(
            round_cluster=rounded,
            max_step_mm=0.0,
            max_pending_mm=0.0,
            step_count=0,
            first_load_mm=None,
            peak_N=0.0,
            hold_peak_N=0.0,
            min_patch=1.0,
            max_diff_mm=0.0,
            abort="",
        )
        log = pr.braking

        def interrupt(why):
            log["abort"] = why
            pr.result.reason = why
            self._leave(pr)
            return pr

        def note(y):
            log["peak_N"] = max(log["peak_N"], np.linalg.norm(y.force))
            log["min_patch"] = min(log["min_patch"], y.patch_floor)
            log["max_diff_mm"] = max(log["max_diff_mm"], y.differential)

        if not ok:
            ok, distance = certify(self, pr, base, tip, control)
            if not ok:
                reason = pr.entry["reason"]
                if reason != "entry_boundary":
                    return interrupt(reason)
                pr.result.reason = reason
                self._leave(pr)
                return pr
        # N3 never reuses an N1 onset. Only a measured, quiet, below-plane
        # prefix taken inside this phase can qualify a new wall bracket.
        pr.bracket = ()
        m.phase = "N3"
        pr.kind = "no_wall"
        d = control.along
        count = 0
        last_stamp = m.y.stamp
        free_at = 0.0
        braking = False
        last = 0.0
        previous = m.y.force
        bias = m.pos - fk(m.frame.q)[0]
        first_xy = m.y.transform(tip)[:2]
        free_origin = distance
        clean = 0
        bending_history = []
        pauses = 0
        loaded_distance = 0.0
        while True:
            y = m.step(base + distance * d + control.cross * control.offset - [0.0, 0.0, a.depth])
            pr.travelled_mm = distance
            tip_xy = y.transform(tip)[:2]
            pr.sweep.append(tip_xy - BOARD[:2])
            fn = np.linalg.norm(y.force)
            log["step_count"] += 1
            note(y)
            if not control.check(y, self.tool, scan=True):
                return interrupt("outside_cap")
            why = unstable(y, previous, a.direction)
            if why:
                return interrupt(why)
            if rounded and falling_preload(bending_history, y):
                log["bending_Nmm"] = bending_history.copy()
                return interrupt("preload_collapse")
            if fn < 0.085 and y.low(self.tool) < self.plane - 0.4:
                arc = (tip_xy - first_xy) @ a.direction
                if not count or arc >= free_at:
                    pr.free.append(pr.sweep[-1])
                    cuts = section(self.tool, y, self.plane - 0.25)
                    if len(cuts) == 1:
                        pr.free.extend(cuts[0][:: max(1, len(cuts[0]) // 5), :2] - BOARD[:2])
                    free_at = arc + 0.90
                count += 1
            # The first accepted preload must be <12 s old. Do not enter
            # an arc unless even a complete return is inside the 17 s limit.
            age = y.stamp - pr.free_reference.stamp
            if age >= 11.78:
                return interrupt("reference_deadline")
            if frontend.rim_trigger(y, rounded):
                pr.bracket = (last_stamp, y.stamp)
                break
            if distance >= a.travel - 1.0e-8:
                break
            clean = (
                clean + 1
                if (fn < 0.061 and np.linalg.norm(y.moment) < 0.86 and y.low(self.tool) < self.plane - 0.40)
                else 0
            )
            # A single noisy packet should not keep a long empty corridor
            # in the preload regime after an uninterrupted quiet interval.
            if clean >= 10:
                braking = False
            if (
                age >= 10.15
                and clean >= 15
                and distance - free_origin > 0.85
                and a.travel - distance > 1.2
                and len(pr.renewals) < 2
            ):
                ok, distance, why = self._renew(pr, base + control.cross * control.offset, tip, distance)
                pr.travelled_mm = distance
                if not ok:
                    return interrupt(why)
                previous = m.y.force
                bias = m.pos - fk(m.frame.q)[0]
                last_stamp = m.y.stamp
                free_origin = distance
                count = clean = pauses = 0
                bending_history.clear()
                last = loaded_distance = 0.0
                braking = False
                continue
            step, braking, lag = next_increment(
                m, d, last, np.linalg.norm(previous), braking, bias, rounded
            )
            log["max_pending_mm"] = max(log["max_pending_mm"], lag)
            if braking and pr.brake_s is None:
                pr.brake_s = y.stamp
                log["first_load_mm"] = distance
            # Bound stalled queries and prevent indefinite scraping after light touch.
            pauses = pauses + 1 if step < 0.002 else 0
            if pauses >= 3 or log["step_count"] >= 1200:
                return interrupt("scan_budget")
            loaded_distance = loaded_distance + last if fn > 0.085 else 0.0
            if loaded_distance > 1.10:
                return interrupt("preload_travel")
            last = min(control.increment(y, step, scan=True), a.travel - distance)
            distance += last
            log["max_step_mm"] = max(log["max_step_mm"], last)
            last_stamp = y.stamp
            previous = y.force
        previous = y.force
        holds = []
        for _ in range(5):
            h = m.step()
            note(h)
            if not control.check(h, self.tool, scan=True):
                return interrupt("outside_cap")
            log["hold_peak_N"] = max(log["hold_peak_N"], np.linalg.norm(h.force))
            why = unstable(h, previous, a.direction)
            if why:
                return interrupt(why)
            if (
                np.linalg.norm(h.force) > 0.27
                and np.linalg.norm(h.force) - np.linalg.norm(previous) > 0.084
            ):
                return interrupt("growing_hold")
            previous = h.force
            holds.append(h)
        f = np.median([h.force for h in holds[-3:]], axis=0)
        if pr.bracket and np.linalg.norm(f[:2]) > 0.16 and count >= 2:
            try:
                ep = frontend.start_window(self.tool, self.plane, holds, a.direction, pr.bracket)
            except InvalidTactile as exc:
                pr.result.reason = str(exc)
            else:
                # Preserve the pre-motion check even on a veto. The value
                # is a safety margin on the held CAD, never a map observation.
                if "axial_reserve_mm" in ep.seed:
                    log["flank"] = dict(
                        point_mm=ep.seed["p"],
                        stamps_s=[h.stamp for h in holds[-3:]],
                        reserve_mm=ep.seed["axial_reserve_mm"],
                        minimum_mm=frontend.MIN_FLANK_MM,
                    )
                if ep.failure or ep.model != "point":
                    return interrupt(ep.failure or "line_preload")
                pr.episode = ep
                m.phase = "N4"
                axes = [ep.seed["t"]]
                if a.second and ep.model == "point":
                    axes.append(ep.seed["n"])
                pr.result = pivot(m, ep, axes, angle=1.14, rate_deg_s=3.0 if rounded else 4.0)
                pr.kind = "rim" if ep.model == "point" else "support_line"
                if ep.model == "line" and pr.result.accepted:
                    pr.result.reason = "line_only"
        else:
            pr.result.reason = "no_free_prefix_or_transient" if pr.bracket else pr.kind
        self._leave(pr)
        return pr


def install():
    """Select components before constructing a Mission, in a fresh process."""
    frontend.Episode = CorrelatedEpisode
    mission.Prober = CautiousProber
    mission.Policy = SizedPolicy
    mission.Assembler = AdaptiveAssembler
