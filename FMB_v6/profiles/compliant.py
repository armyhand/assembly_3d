"""Causal end of a wall scan. No command is taken as proof of separation.

A material point on the tilted workpiece moves relative to the fingers
when the elastic pads deflect. Move the gripper *towards* this displacement
within the preflight reserve, so that a constrained workpiece can stay put
as the pads relax. A failed support cannot be a pivot or a map observation.
"""

from dataclasses import replace

import numpy as np

from blind.motion import GuardStop
from blind.tactile import patch_warning
from blind.unload import Separation, grasp_point, grip, settled
from profiles.guarded import ReleaseWatch, quiet
from profiles.integrated import unsafe


def relax_axis(delta, force, direction, opposing):
    """Constrained horizontal compliance, confirmed by a second force cue.

    When the measured reaction opposes backing up, remove the backing
    component. Never advance into the original wall to improve a fit.
    """
    elastic = delta[:2]
    lateral = force[:2]
    e, f = np.linalg.norm(elastic), np.linalg.norm(lateral)
    if f < 0.026 and e < 0.052:
        return np.zeros(2)
    if f > 0.045 and e > 0.052 and elastic @ lateral > 0.32 * e * f:
        v = 0.78 * elastic / e + 0.22 * lateral / f
    elif f > 0.045:
        v = lateral / f
    elif e > 0.052 and elastic @ lateral > 0.0:
        v = elastic / e
    else:
        return np.zeros(2)
    u = float(v @ direction)
    # No forward motion beyond the last sampled sweep. A reversal latches
    # out all further backtracking for this action, even after forces drop.
    if u > 0 or opposing:
        v = v - u * direction
    if np.linalg.norm(v) < 0.18 or lateral @ v < 0.0:
        return np.zeros(2)
    return v / np.linalg.norm(v)


def leave(prober, pr):
    m, plane, tool = prober.m, prober.plane, prober.tool
    if not np.isclose(m.dt, 0.02):
        raise GuardStop("withdrawal requires the 50 Hz measurement stream")
    m.phase = "UNLOAD"
    ep, d = pr.episode, pr.action.direction
    valid = ep is not None and ep.frames and not ep.failure and ep.model == "point"
    material = ep.origin.copy() if valid else pr.action.plan.tip.copy()
    monitor = Separation(m.y, d, material, tool)
    watch = ReleaseWatch(d, m.y)
    start = m.pos.copy()
    baseline = grasp_point(pr.grasp_reference, material)
    axis = -d.copy()
    path = 0.0
    steps = 0
    opposed = False
    alert = ""
    max_step = 0.0
    retries = 0
    proof = None
    contact_seen = bool(pr.bracket) or np.linalg.norm(m.y.force) > 0.075

    def discard(reason):
        nonlocal alert
        if not alert:
            alert = reason
        watch.alert = True

    if ep is not None and ep.failure:
        discard("pivot_" + ep.failure)
    if pr.braking["abort"]:
        discard(pr.braking["abort"])
    if monitor.first_warning:
        discard(monitor.first_warning)
    if watch.alert:
        discard(watch.stop)

    def check(y):
        nonlocal opposed, steps
        steps += 1
        watch.lift(y)
        warning = monitor.advance(y)
        watch.reverse = max(watch.reverse, monitor.opposing)
        if warning:
            discard(warning)
        if unsafe(y):
            discard("load_alert")
        if watch.reverse > 0.145:
            opposed = True
            discard("reverse_load")
        if steps > 145 and proof is None:
            raise GuardStop("no verified separation within guard interval")
        return False

    def shift(v):
        nonlocal path, max_step
        length = np.linalg.norm(v[:2])
        path += length
        max_step = max(max_step, float(length))
        # Within the lateral reserve of the swept-body certificate. Stop
        # rather than extrapolate an elastic recovery past its safe region.
        if path > 0.985 or m.pos[2] + v[2] < start[2] - 0.00001:
            raise GuardStop("exceeded reserve for elastic withdrawal")
        if opposed and v[:2] @ d < -1.0e-8:
            raise GuardStop("backtracking forbidden after a reversed load")
        check(m.step(m.pos + v))

    watch.lift(m.y)
    if watch.reverse > 0.145:
        opposed = True
    # Leave the pivot orientation fixed. Flush the in-flight target before
    # interpreting changes in tangential load or in material position.
    check(m.step())
    while True:
        forcing = 0
        advance = 0.0
        while True:
            y = m.y
            f = y.force
            fl = np.linalg.norm(f[:2])
            if patch_warning(y):
                if forcing >= 4:
                    raise GuardStop("marker distribution not restored at stop")
                check(m.step())
                forcing += 1
                continue
            _, G = grip(y)
            delta = G @ (grasp_point(y.relative, material) - baseline)
            if settled(y):
                if monitor.quiet >= 4 and monitor.witness >= 0.065:
                    for _ in range(3):
                        check(m.step())
                    if monitor.quiet >= 7 and monitor.witness >= 0.065:
                        proof = dict(
                            stamp_s=m.y.stamp,
                            quiet_frames=monitor.quiet,
                            material_motion_mm=monitor.witness,
                            low_mm=monitor.low - plane,
                            exit_mm=monitor.exit_mm,
                        )
                        break
                    advance = 0.0
                    continue
                if monitor.quiet < 3:
                    check(m.step())
                    continue
                # Verify actual following over a short unloaded segment.
                # If no return ray is available, use only a measured,
                # low-load clearance microstep along the vertical approach.
                if (
                    not opposed
                    and path < 0.94
                    and advance < 0.17
                    and pr.travelled_mm > 0.14
                    and f[:2] @ axis > -0.048
                    and monitor.low < plane + 0.12
                ):
                    shift(np.r_[0.019 * axis, 0.0])
                else:
                    shift(np.array([0.0, 0.0, 0.016]))
                advance += 0.019
                continue
            advance = 0.0
            contact_seen = True
            v = relax_axis(delta, f, d, opposed)
            if unsafe(y):
                v[:] = 0.0
            # Positive axial compression permits *relief* opposite the
            # descent. Do not lift through tension or an unverified wedge.
            z = 0.0
            if f[2] > 0.056 and (f[2] > 0.57 * fl or delta[2] > 0.022):
                z = min(0.026, max(0.006, 0.10 * f[2]))
            if f[2] < -0.080:
                z = -min(max(0.0, m.pos[2] - start[2]), 0.018, -0.09 * f[2])
                if f[2] < -0.15:
                    discard("tension")
            mag = min(0.033, max(0.009, 0.17 * np.linalg.norm(delta[:2])), max(0.0, 0.978 - path))
            if fl < 0.095 or monitor.opposing > 0.035:
                mag = min(mag, 0.014)
            if abs(z) > 0.018:
                mag = min(mag, 0.018)
            if np.linalg.norm(v) > 0.5:
                if fl > 0.08 and v @ axis < 0.32 and path > 0.08:
                    discard("changed_axis")
                if fl > 0.065 or path < 0.05:
                    axis = v.copy()
            if np.linalg.norm(v) * mag + abs(z) < 1.0e-5:
                forcing += 1
                if forcing > 8:
                    raise GuardStop("no safe tactile unloading direction")
            else:
                forcing = 0
            shift(np.r_[mag * v, z])
        # Low force and movement of an actual material point are both
        # required. Re-check the first millimetre more slowly at every tick.
        h = plane + 3.0 - np.min(tool.rim @ m.R[2])
        z0 = min(h, plane + 0.45 - np.min(tool.rim @ m.R[2]))
        while m.pos[2] < z0 - 1.0e-7:
            shift(np.array([0.0, 0.0, min(0.05, z0 - m.pos[2])]))
            if not quiet(m.y, 0.135, 4.0) or m.y.force[2] < -0.095 or patch_warning(m.y):
                discard("recontact")
                proof = None
                retries += 1
                if retries > 2:
                    raise GuardStop("repeated load on checked lift")
                check(m.step())
                break
        if proof is not None:
            break

    def raised(y):
        check(y)
        if not quiet(y, 0.21, 5.0) or y.force[2] < -0.17 or patch_warning(y):
            raise GuardStop("recontact beyond low lift")
        return False

    m.move(np.r_[m.pos[:2], h], speed=9.0, stop=raised)
    seq = []
    for _ in range(5):
        seq.append(m.step())
        raised(m.y)
    if not all(quiet(y) and y.low(tool) > plane + 1.5 for y in seq[-3:]):
        raise GuardStop("probe failed clearance or tactile unload check")
    pr.withdrawal = dict(
        start_s=watch.start,
        limit_reason=alert or "clear",
        peak_N=watch.peak,
        reverse_N=watch.reverse,
        back_mm=np.linalg.norm(m.pos[:2] - start[:2]),
        alert=watch.alert,
        clear=True,
        material=material,
        source="support" if valid else "cad_tip",
        path_mm=path,
        max_step_mm=max_step,
        max_lag_mm=monitor.max_lag,
        first_warning=monitor.first_warning,
        proof=proof,
        contact_seen=contact_seen,
        reacquisitions=retries,
        ticks=steps,
    )
    if watch.alert:
        pr.result = replace(pr.result, accepted=False, reason="withdrawal_alert")
        pr.free.clear()
        pr.top.clear()
    pr.end_stamp = m.y.stamp
    prober.actions.append(pr)
    if prober.record:
        prober.record(pr)
