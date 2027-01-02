"""One stock sequence. No hidden map, camera stream or contact feedback."""

from copy import copy
from dataclasses import replace

import numpy as np

from blind import mission
from blind.corridor import block, insertion_clearance, plan_probe
from blind.geometry import bounds
from blind.heading import DIRECTIONS
from blind.lookahead import layers
from blind.motion import GuardStop
from blind.policy import Policy, nearest
from blind.probe import Probe, Response
from profiles import gravity_controller, local_entry, retiming
from profiles.guarded import quiet

BaseMission = mission.Mission


def height_sites(tool, placed, plane):
    """Nominal corner directions first, then other safe exterior attitudes.

    A perimeter location is only a *proposed* material touch. No path or
    nominal value substitutes for a physical height and release check.
    """
    corners = ((7.5, 7.5), (155.0, 7.5), (7.5, 155.0), (155.0, 155.0))
    issued = set()
    for xy, j in zip(corners, (0, 4, 4, 8)):
        for k in range(4):
            d = DIRECTIONS[(j + 4 * k) % 16].copy()
            d[np.abs(d) < 1.0e-12] = 0.0
            a = Probe(-1, np.array(xy), d, depth=0.68, travel=1.0, source="height_check")
            if plan_probe(tool, a, placed, plane, 0.50, fast=True)[0]:
                issued.add(xy)
                yield a, False
                break
    fallback = []
    for xy in (*corners, (6.0, 6.0), (158.0, 6.0), (6.0, 158.0), (158.0, 158.0)):
        if xy in issued:
            continue
        for d in DIRECTIONS:
            a = Probe(-1, np.array(xy), d, depth=0.68, travel=1.0, source="height_check")
            if plan_probe(tool, a, placed, plane, 0.50, fast=True)[0]:
                fallback.append(a)
    for a in sorted(fallback, key=lambda v: -v.plan.margin):
        xy = tuple(a.start)
        if xy not in issued:
            issued.add(xy)
            yield a, True


class ToolProber(gravity_controller.ReferencedProber):
    def verify_height(self, plane):
        # Repeat a *physical* touch after each new grip. Do not mix the height
        # from a previous held part into the current local seating reference.
        self.plane = plane
        m = self.m
        m.reference = plane
        for a, extended in height_sites(self.tool, m.placed, plane):
            pr = Response(a, start_stamp=m.y.stamp)
            p, tip = self._enter(pr, a)
            free, ys = self._down(pr, p, tip)
            z = np.array([y.low(self.tool) for y in ys[-3:]])
            f = np.median([y.force[2] for y in ys[-3:]])
            h = float(np.median(z))
            valid = bool(not free and f > 0.16 and abs(h - plane) < 0.145 and np.ptp(z) < 0.08)
            pr.kind = "height_check"
            pr.result.reason = "height_consistent" if valid else "height_unconfirmed"
            self._leave(pr)
            if valid and not pr.withdrawal["alert"]:
                self.certificate = dict(
                    valid=True,
                    reason="same_grasp_height",
                    datum_mm=h,
                    global_mm=plane,
                    error_mm=h - plane,
                    site=a.start,
                    extended_sites=extended,
                    direction_xy=a.direction,
                    clearance_mm=a.plan.margin,
                    load_N=f,
                )
                # Horizontal plate. Keep the 3-point estimate as the global
                # frame; local material taps corroborate entry independently.
                return self.certificate
        raise GuardStop("no clear consistent same-grasp height reference")

    def _leave(self, pr):
        super()._leave(pr)
        if pr.kind == "rim" and pr.result.accepted and (pr.result.rank != 3 or pr.result.model != "point"):
            pr.result = replace(pr.result, accepted=False, reason="rank_or_line_veto")
        if pr.withdrawal.get("alert"):
            pr.sweep.clear()


class AccessAssembler(local_entry.LocalAssembler):
    def _plan(self, match):
        v = self.approved
        self.fitted = match
        pos = self.m.tool.handle(match.pose[:2], v.rotation)
        pos[2] = self.plane + self.m.tool.h[2]
        return v.yaw, pos, v.rotation

    def _try(self, trial, base):
        if int(trial.prediction["index"]) != self.expected:
            raise GuardStop("actual spiral is inconsistent with approved motion")
        margin = insertion_clearance(self.m.tool, trial.xy, self.m.R, self.m.placed)
        if margin < 0.0:
            raise GuardStop("unsafe insertion after grasp compensation")
        trial.prediction.update(self.forecast, guarded_margin_mm=margin)
        return super()._try(trial, base)

    def execute(self, action, design):
        self.approved = action.variant
        self.expected = action.forecast["spiral_index"]
        self.forecast = action.forecast
        self.placed = layers(self.m.placed)
        self.m.release_estimate = None
        return self.run(action.match, limit=1, design=design)


NO_CANDIDATE = "no safe informative probe or trial remains"


def subdivisions(model):
    """Split the public lattice twice, only in unresolved, previously visited cells.

    An interrupted descent can suggest where to sample, never that a hole is
    present. Neighbours are offered first. Each site is still subject to v6's
    distance, footprint, clearance and IK checks. No change of search angle,
    no privileged fixture coordinates and no new observation in this function.
    """
    tracks = [
        t
        for t in model.tracks
        if t.cell not in model.locked and (t.selected is None or not t.selected.accepted)
    ]
    if not tracks or any(not t.actions for t in tracks):
        return
    for pitch in (4.0, 2.0):
        axes = np.arange(4.0, 164.5, pitch)
        grid = np.stack(np.meshgrid(axes, axes, indexing="ij"), axis=-1).reshape(-1, 2)
        # The coarser sites were evaluated already. Keep only the new sites.
        grid = grid[np.any((grid - 4.0) % (2 * pitch) != 0, axis=1)]
        owners = np.full(len(grid), -1)
        nearby = np.zeros(len(grid), dtype=bool)
        for t in tracks:
            lo, hi = bounds(t.cell)
            ix = np.all((grid >= lo + 5.0) & (grid <= hi - 5.0), axis=1)
            owners[ix] = t.cell
            hints = getattr(t, "descent_hints", [])
            nearby[ix] = nearest(grid[ix], hints) <= np.sqrt(2.0) * pitch
        for neighbours in (True, False):
            use = (owners >= 0) & (nearby == neighbours)
            if use.any():
                yield grid[use], owners[use], pitch, neighbours


def plan(model):
    try:
        return model, model.next()
    except GuardStop as exc:
        # Only the empty action set is recoverable here. Never catch a
        # failed access certificate, a spent trial design or a motion stop.
        if str(exc) != NO_CANDIDATE or model.design is not None:
            raise
    # A pose estimate can be wrong. If the screened set is empty, offer
    # ordinary coverage on the same grid before finer sites. Only the
    # prediction is removed, never a kinematic or contact safety guard.
    model.unrestricted_forecast = True
    try:
        try:
            action = model.next()
            action.record["global_design"]["forecast_exhausted"] = True
            return model, action
        except GuardStop as exc:
            if str(exc) != NO_CANDIDATE or model.design is not None:
                raise
        return subdivide_plan(model)
    finally:
        model.unrestricted_forecast = False


def subdivide_plan(model):
    initial = model.grid, model.gridcell
    try:
        for grid, owner, pitch, near in subdivisions(model):
            model.grid, model.gridcell = grid, owner
            try:
                action = model.next()
            except GuardStop as exc:
                if str(exc) != NO_CANDIDATE:
                    raise
                continue
            if action.scope != "global":
                raise GuardStop("unexpected action during coverage subdivision")
            t = model.tracks[action.probe.cell]
            action.record["global_design"].update(
                after_exhaustion=True,
                grid_pitch_mm=pitch,
                near_descent=near,
                prior_hints=len(getattr(t, "descent_hints", [])),
                prior_starts=len(t.starts),
                prior_points=len(t.points),
            )
            return model, action
    finally:
        # One physical probe only. Start the next decision on the original grid.
        model.grid, model.gridcell = initial
    raise GuardStop(NO_CANDIDATE)


def update(model, response, scope):
    added = model.update(response, scope)
    if (
        response.kind == "obstructed_descent"
        and response.max_depth > 0.22
        and response.withdrawal.get("clear")
        and not response.withdrawal.get("alert")
    ):
        t = model.tracks[response.action.cell]
        if not hasattr(t, "descent_hints"):
            t.descent_hints = []
        t.descent_hints.append(response.action.start.copy())
    return model, added


class InterleavedMission(BaseMission):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.m.placed = []
        self.m.arm_margin = 1.0e6
        self.probes_by_kind = {}
        self.level = None
        self.free_checks = []
        self.plane = None
        self.trial_counts = {}
        self.first_release = None
        self.last_decision = None

    def acquire(self):
        m, p = self.m, self.pol
        k = p.current_kind
        self.phase = "pick"
        m.active_tip = None
        m.pick(self.cat[k])
        self.log.event(
            "pickup", dict(kind=k, stamp=m.y.stamp, calibration=m.gains, completed=len(p.completed))
        )
        self.phase = "datum" if self.level is None else "height_check"
        self.prober = ToolProber(m)
        try:
            if self.level is None:
                self.plane = self.prober.calibrate()
                p.plane = self.plane
                self.level = self.prober.certificate
                self.log.event(
                    "datum", dict(plane=self.plane, points=self.prober.plane_points, certificate=self.level)
                )
                self.assembler = AccessAssembler(m, self.plane, self.log.trial)
            else:
                check = self.prober.verify_height(self.plane)
                self.free_checks.append(check)
                self.log.event("height_check", dict(kind=k, certificate=check))
        finally:
            for r in self.prober.actions:
                self.log.probe(r, False, dict(held=k))
        self.probes_by_kind[k] = 0
        self.trial_counts[k] = 0

    def run(self):
        m = self.m
        while self.pol.current_kind is not None:
            if self.operations >= self.budget:
                raise GuardStop("action budget exhausted")
            if m.tool is None:
                self.acquire()
            if self.pol.current_kind != m.tool.kind:
                raise GuardStop("wrong held identity")
            self.phase = "design"
            margin = 0.38 if m.phase == "ALIGN" else 1.5
            self.pol, a = m.at_rest("DESIGN_WAIT", 55, margin, plan, self.pol)
            p = self.pol
            k = p.current_kind
            self.last_decision = a.record
            if a.scope != "assembly":
                self.phase = "explore"
                self.operations += 1
                self.probes_by_kind[k] += 1
                r = self.prober.run(a.probe)
                packet = copy(r)
                packet.episode = None
                start = not any(t.points for t in p.tracks)
                self.pol, added = m.at_rest(
                    "MAP_WAIT", 200 if start else 85, 1.5, update, p, packet, a.scope
                )
                self.log.probe(r, added, a.record, self.pol.tracks[a.probe.cell].selected)
                continue
            if self.trial_counts[k] >= 22:
                raise GuardStop("per-piece attempt limit")
            match = a.match
            self.log.event("match", dict(fit=match))
            self.log.event(
                "choice",
                dict(
                    kind=k,
                    cell=match.cell,
                    pose=match.pose,
                    decision=a.record,
                    forecast=a.forecast,
                    access=a.variant.lookahead,
                    sizing=p.sizing,
                ),
            )
            self.phase = "assembly"
            self.operations += 1
            self.trial_counts[k] += 1
            tr = self.assembler.execute(a, p.design)
            if not tr.success:
                # A shallow physical rejection has already been consumed once
                # by TrialDesign.reject. Re-arbitrate before any further trial.
                failed = copy(tr)
                failed.path = []
                p.failures.append(failed)
                p.retries += 1
                if tr.reason not in ("blocked_at_mouth", "partial_or_side_load"):
                    raise GuardStop("deep or ambiguous stop after withdrawal: " + tr.reason)
                m.phase = "ALIGN"
                continue
            if m.tool is not None or m.release_estimate is None:
                raise GuardStop("release not confirmed")
            H, R, stamp = m.release_estimate
            h = H.copy()
            h[2] -= self.plane
            obs = block(match, R, h)
            if np.linalg.norm(h[:2] - a.variant.obstacle.h[:2]) > 0.95 or abs(h[2] - 20.0) > 0.38:
                raise GuardStop("unexpected pre-release pose, inhibit subsequent motion")
            p.release(match, obs)
            m.placed = p.placed
            self.completed.append(k)
            if self.first_release is None:
                self.first_release = dict(
                    step=self.operations,
                    points=[len(t.points) for t in p.tracks],
                    identified=a.record["ready"],
                    stamp=m.frame.stamp,
                )
            self.log.event(
                "released",
                dict(
                    kind=k,
                    cell=match.cell,
                    stamp=m.frame.stamp,
                    tries=self.trial_counts[k],
                    estimate_stamp=stamp,
                    occupancy=obs.record(),
                    observed=[len(t.points) for t in p.tracks],
                    explored_with_held=self.probes_by_kind[k],
                ),
            )
        self.phase = "settle"
        m.phase = "SETTLE"
        m.hold(60)
        self.phase = "done"

    def info(self):
        info = super().info()
        info.update(
            plane=self.plane,
            survey=self.level,
            free_checks=self.free_checks,
            probes_by_kind=self.probes_by_kind,
            trial_counts=self.trial_counts,
            first_release=self.first_release,
            arm_box_margin_mm=self.m.arm_margin,
            attempts_issued=sum(self.trial_counts.values()),
            explorations_issued=sum(self.probes_by_kind.values()),
            inventory=self.pol.order,
            locks=self.pol.locked,
            last_decision=self.last_decision,
        )
        return info


def install():
    gravity_controller.install(retiming, True)
    local_entry.install()

    class AccessMotion(mission.Motion):
        def release(self):
            if not quiet(self.y, 0.21, 5.0):
                raise GuardStop("cannot localize released obstacle under load")
            before = (self.y.p.copy(), self.y.R.copy(), self.y.stamp)
            super().release()
            self.release_estimate = before

    mission.Motion = AccessMotion
    mission.Mission = InterleavedMission
    mission.Prober = ToolProber
    mission.Assembler = AccessAssembler
    mission.Policy = Policy
