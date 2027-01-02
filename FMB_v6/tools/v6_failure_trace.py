"""Read sealed 10–29 telemetry. No motion, threshold search or new measurements.

For every closed probe, verify the free-space reference, trace low-load motion
at the named material point and reconcile eligibility with map writes. For any
unfinished boards include the last two seconds of measured data separately.
No audit poses or contact lists are inputs to the separation evidence.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from blind.contact import support_seed
from blind.feature import feature
from blind.frontend import MIN_FLANK_MM, round_cluster
from blind.geometry import bounds
from blind.kin import fk
from blind.packet import POINTS, SIGN
from blind.tactile import marker_fit
from tools.directed_audit import Observer
from tools.directed_audit import summary as directed_summary
from tools.journal import save_json
from tools.optical_tape import BLOCK, decode
from tools.v6_evidence import rows
from tools.v6_results import CAT, SEEDS, hashes, load, require, save_csv, stats


def telemetry(directory):
    with np.load(directory / "telemetry.npz") as f:
        data = {
            k: f[k]
            for k in "stamp phase phases kind force moment p R slip rms squeeze patch_floor differential q q_goal aperture".split()
        }
    data["phase"] = data.pop("phases")[data["phase"]]
    return data


def terminal_marker_map(d, seed, data, checks):
    """The penultimate and final residuals, including invalid marker identities."""
    points = []
    if not checks:
        return points
    with np.load(d / "markers_digital.npz") as tape:
        for check in checks[-2:]:
            i = check["frame"]
            start = i // BLOCK * BLOCK
            m = decode(tape[f"b{start}"], float(tape["bias"]))[i - start]
            valid = np.isfinite(m).all(2) & (np.max(np.abs(m), axis=2) < 3.0)
            rest = POINTS.copy()
            rest[:, :, 1] = SIGN[:, None] * data["aperture"][i, :, None]
            current = rest + np.where(valid[:, :, None], m, 0.0)
            _, _, rms, err = marker_fit(POINTS, current, valid)
            require(abs(rms - check["fit_rms_mm"]) < 1e-10, "marker residual mismatch")
            keep = valid & (err < 0.074)
            for k, side in enumerate(("left", "right")):
                require(check[f"inlier_{side}"] == keep[k].sum(), "bad inlier count")
                for j, p in enumerate(POINTS[k]):
                    points.append(
                        dict(
                            seed=seed,
                            frame=i,
                            stamp_s=data["stamp"][i],
                            side=side,
                            marker=j,
                            x_mm=p[0],
                            z_mm=p[2],
                            valid=valid[k, j],
                            residual_mm=err[k, j] if valid[k, j] else None,
                            inlier=keep[k, j],
                        )
                    )
    return points


def quiet_samples(data, sl):
    return (
        (np.linalg.norm(data["force"][sl], axis=1) <= 0.085)
        & (np.linalg.norm(data["moment"][sl], axis=1) <= 2.8)
        & (data["slip"][sl] <= 0.35)
        & (data["squeeze"][sl].min(axis=1) >= 0.31)
        & (data["patch_floor"][sl] >= 0.80)
        & (data["differential"][sl] <= 0.025)
        & (data["rms"][sl] <= 0.034)
    )


def index(t, value):
    i = int(np.searchsorted(t, value))
    require(i < len(t) and t[i] == value, "timestamp off measurement grid")
    return i


class PreloadPose:
    def __init__(self, p, rotation):
        self.p = p
        self.R = rotation

    def transform(self, vertices):
        return self.p + vertices @ self.R.T


def preload_geometry(tool, p, rotation, force, plane, direction):
    """Rebuild the candidate from three measured samples before any pivot."""
    require(p.shape == (3, 3) and rotation.shape == (3, 3, 3), "incomplete preload")
    pose = PreloadPose(p[-1], rotation[-1])
    seed = support_seed(tool, pose, plane, np.median(force, axis=0), direction)
    require(seed and seed["width"] <= 1.8, "preload did not resolve a point")
    # Independent row-vector transform into H. This does not read simulator poses.
    local = np.einsum("ni,nij->nj", seed["p"] - p, rotation)
    reserve = local[:, 2] + tool.h[2]
    return seed["p"], reserve


def height_evidence(seed, events, data, plane):
    """Pair every accepted same-grasp reference with its recorded contact and release."""
    for i, event in enumerate(events):
        if event["event"] != "height_check":
            continue
        k, c = event["kind"], event["certificate"]
        taps = []
        # The controller records the certificate and then flushes all taps of this grasp.
        for tap in events[i + 1 :]:
            if tap["event"] != "probe" or tap["action"]["source"] != "height_check":
                break
            taps.append(tap)
        require(
            taps and events[i - 1]["event"] == "pickup" and events[i - 1]["kind"] == k,
            "missing height check for the new grasp",
        )
        tap = taps[-1]
        a, w = tap["action"], tap["withdrawal"]
        last = index(data["stamp"], w["start_s"])
        sl = slice(last - 2, last + 1)
        z = data["p"][sl, 2] + np.min(data["R"][sl, 2] @ CAT[k].rim.T, axis=1)
        fz = np.median(data["force"][sl, 2])
        require(
            c["valid"]
            and c["reason"] == "same_grasp_height"
            and c["global_mm"] == plane
            and tap["decision"]["held"] == k
            and a["cell"] == -1
            and a["start"] == c["site"]
            and a["direction"] == c["direction_xy"]
            and a["plan"]["margin"] == c["clearance_mm"]
            and tap["result"]["reason"] == "height_consistent"
            and w["clear"]
            and not w["alert"]
            and (data["phase"][sl] == "N1").all()
            and (data["kind"][sl] == k).all()
            and np.ptp(z) < 0.08
            and abs(np.median(z) - plane) < 0.145
            and abs(np.median(z) - c["datum_mm"]) < 1e-8
            and fz > 0.16
            and abs(fz - c["load_N"]) < 1e-8,
            "height reference lacks measured support",
        )
        yield dict(
            seed=seed,
            tool=CAT[k].stem,
            event=event["num"],
            probe=tap["num"],
            taps=len(taps),
            extended=c["extended_sites"],
            site_mm=c["site"],
            direction_xy=c["direction_xy"],
            clearance_mm=c["clearance_mm"],
            measured_mm=c["datum_mm"],
            error_mm=c["error_mm"],
            span_mm=np.ptp(z),
            load_N=fz,
            start_unload_s=w["start_s"],
        )


def action_evidence(seed, e, data, plane):
    a, r, w = e["action"], e["result"], e["withdrawal"]
    tr = e["decision"]
    k, t, ph = tr["held"], data["stamp"], data["phase"]
    i = index(t, e["start_stamp"]) + 1
    j = index(t, e["end_stamp"]) + 1
    u = index(t, w["start_s"])
    # The packet at u is the final sample before the first UNLOAD target.
    require(i <= u < j - 3 and (ph[u + 1 : j] == "UNLOAD").all() and w["clear"], "withdrawal timing")
    require((data["kind"][i:j] == k).all(), "tool identity changed")
    ref = e["free_reference"]
    h = index(t, ref["stamp"])
    require(
        h - 63 >= i and (ph[h - 63 : h + 1] == "FREE_HOLD").all() and ref["frames"] == 64,
        "missing last free plateau",
    )
    previous = None
    for new in e.get("renewals", []):
        old, fresh = index(t, new["old_ref_s"]), index(t, new["new_ref_s"])
        start, stop = index(t, new["start_s"]), index(t, new["end_s"])
        require(previous is None or previous == old, "disconnected free plateau")
        require(
            i <= old < start < fresh <= stop <= u
            and ph[start] == "N3"
            and ph[start + 1] == "REFRESH"
            and (ph[old - 63 : old + 1] == "FREE_HOLD").all()
            and (ph[fresh - 63 : fresh + 1] == "FREE_HOLD").all()
            and (ph[fresh + 1 : stop + 1] == "N1").all(),
            "reference did not follow observed stop and descent",
        )
        previous = fresh
    require(previous is None or previous == h, "stale reference in event")
    br = e.get("braking", {})
    n4 = np.flatnonzero(ph[i:j] == "N4") + i
    rounded = round_cluster(CAT[k])
    require(a["tilt"] == feature(k).tilt, "fixed inclination by tool")
    if br:
        require(br["round_cluster"] == rounded, "wrong velocity mode")
        require(br["max_step_mm"] <= (0.033 if rounded else 0.047) + 1e-8, "scan speed")
    collapse = br.get("abort") == "preload_collapse"
    require(collapse == ("bending_Nmm" in br), "missing bending history")
    if collapse:
        sample = slice(u - 3, u + 1)
        torque = np.linalg.norm(data["moment"][sample], axis=1)
        require(
            rounded
            and (ph[sample] == "N3").all()
            and np.allclose(br["bending_Nmm"], torque, rtol=0, atol=1e-8)
            and np.min(torque[:3]) > 1.8
            and torque[3] < 0.5 * np.max(torque[:3])
            and np.linalg.norm(data["force"][u]) < 0.085
            and w["alert"]
            and not len(n4)
            and not e["support"]
            and not e["added"],
            "invalid preload release evidence",
        )
    if rounded and len(n4):
        ix_hit = index(t, e["bracket"][-1])
        f_hit = data["force"][ix_hit]
        require(
            i <= ix_hit < n4[0]
            and ph[ix_hit] == "N3"
            and (np.linalg.norm(f_hit[:2]) >= 0.180 or np.linalg.norm(f_hit) >= 0.215)
            and len(n4) <= 152,
            "invalid round-shaft onset or pivot duration",
        )
    gate = br.get("flank")
    skip = br.get("abort") == "short_flank"
    multiple = len(CAT[k].tips) > 1
    require(not (skip or (multiple and len(n4))) or gate, "missing multi-shaft check")
    reserve = None
    if gate:
        ix = np.array([index(t, tm) for tm in gate["stamps_s"]])
        require(
            multiple
            and ix[0] >= i
            and ix[-1] == (n4[0] - 1 if len(n4) else u)
            and np.array_equal(ix, ix[0] + np.arange(3))
            and (ph[ix] == "N3").all(),
            "flank check used the wrong preload",
        )
        point, reserve = preload_geometry(
            CAT[k], data["p"][ix], data["R"][ix], data["force"][ix], plane, a["direction"]
        )
        require(
            np.linalg.norm(point - gate["point_mm"]) < 1e-8
            and abs(reserve.min() - gate["reserve_mm"]) < 1e-8
            and gate["minimum_mm"] == MIN_FLANK_MM
            and skip == (reserve.min() < MIN_FLANK_MM),
            "multi-shaft reserve mismatch",
        )
        if skip:
            require(
                len(n4) == 0 and not e.get("support") and w["alert"] and not e["added"],
                "short support entered pivot or map",
            )
    sup = (e.get("support") or {}).get("ts", [])
    first = sup[0] - ref["stamp"] if sup else None
    last = sup[-1] - ref["stamp"] if sup else None
    corrected = r.get("gravity_comparison") or {}
    if corrected:
        require(0 < first < 12 and last <= 17 and corrected["enabled"], "used an expired reference")
    if w["alert"]:
        require(
            not e["added"] and not r["accepted"] and not e["free"] and not e["top"] and not e["sweep"],
            "warning accepted",
        )
    if e["added"]:
        require(
            r["accepted"]
            and r["model"] == "point"
            and r["rank"] == 3
            and not w["alert"]
            and w.get("proof"),
            "invalid map admission",
        )
    proof = w.get("proof", {})
    motion = None
    if proof:
        z = index(t, proof["stamp_s"])
        require(u < z < j and w["ticks"] == j - u - 1, "wrong unload index")
        good = quiet_samples(data, slice(u, z + 1))
        count = int(np.logical_and.accumulate(good[::-1]).sum())
        require(count == proof["quiet_frames"] and count >= 7, "low-load samples did not repeat")
        n = z - count + 1
        p = np.array(w["material"])
        xy = data["p"][[n, z]] + data["R"][[n, z]] @ p
        motion = float(np.linalg.norm(xy[1] - xy[0]))
        require(
            abs(motion - proof["material_motion_mm"]) < 1.0e-8 and motion >= 0.065, "unverified separation"
        )
        require(
            w["path_mm"] <= 0.985 + 1.0e-8 and w["max_step_mm"] <= 0.033 + 1.0e-8,
            "horizontal withdrawal reserve",
        )
    end = slice(j - 3, j)
    gap = data["p"][end, 2] + (data["R"][end, 2] @ CAT[k].rim.T).min(1) - plane
    require(gap.min() > 1.5, "uncleared tip")
    segment = slice(i, j)
    return dict(
        seed=seed,
        step=tr["step"],
        event=e["num"],
        tool=CAT[k].stem,
        station=a["cell"] + 1,
        scope=tr["scope"],
        type=e["kind"],
        reason=r["reason"],
        accepted=r["accepted"],
        added=e["added"],
        scan=bool((ph[segment] == "N3").any()),
        heading_deg=a["heading"]["deg"],
        entry_qualified=bool(e["entry"] and e["entry"]["qualified"]),
        renewals=len(e.get("renewals", [])),
        reference_s=ref["stamp"],
        first_age_s=first,
        last_age_s=last,
        correction=corrected.get("status"),
        n3_frames=int((ph[segment] == "N3").sum()),
        n4_frames=len(n4),
        round_cluster=rounded,
        preload_collapse=collapse,
        bending_Nmm=br.get("bending_Nmm"),
        collapse_load_N=np.linalg.norm(data["force"][u]) if collapse else None,
        tilt_rad=a["tilt"],
        flank_checked=bool(gate),
        flank_veto=skip,
        flank_samples_mm=reserve,
        flank_min_mm=reserve.min() if gate else None,
        brake_s=e.get("brake_s"),
        max_step_mm=br.get("max_step_mm"),
        max_pending_mm=br.get("max_pending_mm"),
        scan_peak_N=br.get("peak_N"),
        abort=br.get("abort") or None,
        min_patch=data["patch_floor"][segment].min(),
        max_diff_mm=data["differential"][segment].max(),
        alert=w["alert"],
        limit_reason=w["limit_reason"],
        first_warning=w.get("first_warning"),
        unload_s=t[u],
        end_s=t[j - 1],
        duration_s=t[j - 1] - t[u],
        peak_N=w["peak_N"],
        reverse_N=w["reverse_N"],
        min_fz_N=data["force"][u:j, 2].min(),
        source=w.get("source"),
        back_mm=w["back_mm"],
        path_mm=w.get("path_mm"),
        return_step_mm=w.get("max_step_mm"),
        lag_mm=w.get("max_lag_mm"),
        reacquisitions=w.get("reacquisitions"),
        proof_s=proof.get("stamp_s"),
        quiet_frames=proof.get("quiet_frames"),
        material_motion_mm=motion,
        min_final_gap_mm=gap.min(),
    )


def trace(data, seed, start, end, plane):
    for i in range(start, end):
        k = int(data["kind"][i])
        h = fk(data["q"][i])[0]
        f = data["force"][i]
        yield dict(
            seed=seed,
            frame=i,
            stamp_s=data["stamp"][i],
            phase=data["phase"][i],
            kind=k,
            norm_N=np.linalg.norm(f),
            fx_N=f[0],
            fy_N=f[1],
            fz_N=f[2],
            moment_Nmm=np.linalg.norm(data["moment"][i]),
            slip=data["slip"][i],
            rms_mm=data["rms"][i],
            min_patch=data["patch_floor"][i],
            differential_mm=data["differential"][i],
            hand_mm=h,
            handle_mm=data["p"][i],
            tip_z_mm=data["p"][i, 2] + np.min(CAT[k].rim @ data["R"][i, 2]) - plane
            if k >= 0 and plane is not None
            else None,
        )


def terminal_trace(directory, data, seed, plane):
    """Compare a stop to the audit at received times only, ignoring its undelivered tail."""
    t = data["stamp"]
    start = max(0, len(t) - 100)
    with np.load(directory / "audit.npz") as au:
        require(np.array_equal(t, au["stamp"][:-1]), "different terminal clocks")
        origin = au["origin"]
        poses = au["poses"][max(0, start - 1) : len(t)].astype(float)
        stream = au["active_manifold"]
        stream = stream[(stream[:, 0] >= t[start] - 1e-6) & (stream[:, 0] <= t[-1] + 1e-6)]
    with np.load(directory / "telemetry.npz") as te:
        goals = te["q_goal"]

    def angle(a, b):
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            return None
        return np.rad2deg(Rotation.from_matrix(a @ b.T).magnitude())

    for row in trace(data, seed, start, len(t), plane):
        i = row["frame"]
        k = row["kind"]
        row["rel_ms"] = (i - len(t) + 1) * 20
        row["source_phase"] = data["phase"][i - 1] if i else None
        if i >= 2:
            # The last command issued is still in flight at observation i.
            p0, g0 = fk(goals[i - 2])
            p1, g1 = fk(goals[i - 1])
            row["source_dz_mm"] = p1[2] - p0[2]
            row["source_angle_step_deg"] = angle(g1, g0)
        if k >= 0:
            n = i - max(0, start - 1)
            current = poses[n, k]
            rotation = Rotation.from_quat(current[3:]).as_matrix()
            row["audit_max_depth_mm"] = origin[2] - 1000 * current[2] - min(CAT[k].rim @ rotation[2])
            hits = stream[(abs(stream[:, 0] - t[i]) <= 1e-6) & (stream[:, 5] == k)]
            near = hits[hits[:, 4] <= 0.003]
            row["audit_near"] = len(near)
            row["audit_min_sep_mm"] = hits[:, 4].min() if len(hits) else None
            row["audit_near_xyz_mm"] = near[:, 1:4].tolist()
            if i and data["kind"][i - 1] == k:
                other = poses[n - 1, k]
                row["est_angle_step_deg"] = angle(data["R"][i], data["R"][i - 1])
                row["audit_angle_step_deg"] = angle(rotation, Rotation.from_quat(other[3:]).as_matrix())
                row["audit_handle_step_mm"] = np.linalg.norm(current[:3] - other[:3]) * 1000
        yield row


def case_trace(data, seed, probe, plane):
    """Trace a single real support into the unloaded plateau for illustration."""
    w = probe["withdrawal"]
    t = data["stamp"]
    u, stop = index(t, w["start_s"]), index(t, probe["end_stamp"]) + 1
    v = np.array(probe["action"]["direction"])
    p = np.array(w["material"])
    c = data["p"][u] + data["R"][u] @ p
    g, G = fk(data["q"][u])
    ref = G.T @ (c - g)
    for row in trace(data, seed, u, stop, plane):
        i = row["frame"]
        g, G = fk(data["q"][i])
        x = data["p"][i] + data["R"][i] @ p
        grip = -float((g + G @ ref - c)[:2] @ v)
        tip = -float((x - c)[:2] @ v)
        yield dict(
            **row,
            event=probe["num"],
            step=probe["decision"]["step"],
            tick=i - u,
            hand_back_mm=grip,
            material_back_mm=tip,
            lag_mm=grip - tip,
            opposing_N=data["force"][i, :2] @ v,
            proof=t[i] == w["proof"]["stamp_s"],
            alert=w["alert"],
            reason=w["limit_reason"],
            added=probe["added"],
        )


def metrics(records):
    scans = [r for r in records if r["scan"]]
    proofs = [r for r in scans if r["proof_s"] is not None]
    alerts = [r for r in records if r["alert"]]
    approved = [r for r in records if r["added"]]
    checked = [r for r in records if r["flank_checked"]]
    vetoed = [r for r in checked if r["flank_veto"]]
    tilted = [r for r in checked if r["n4_frames"]]
    curved = [r for r in records if r["round_cluster"]]
    lost = [r for r in records if r["preload_collapse"]]

    def dist(data, keys):
        return {k: stats(r[k] for r in data) for k in keys.split()}

    return dict(
        probes=len(records),
        scans=len(scans),
        proofs=len(proofs),
        renewed_probes=sum(r["renewals"] > 0 for r in scans),
        renewals=sum(r["renewals"] for r in scans),
        round_cluster=dict(
            probes=len(curved),
            inclinations=dict(Counter(r["tilt_rad"] for r in curved)),
            scans=sum(r["scan"] for r in curved),
            pivots=sum(r["n4_frames"] > 0 for r in curved),
            admitted=sum(r["added"] for r in curved),
            alerts=sum(r["alert"] for r in curved),
            collapse=len(lost),
            collapse_seeds=sorted({r["seed"] for r in lost}),
            collapse_n4_frames=sum(r["n4_frames"] for r in lost),
            collapse_kept=sum(r["added"] for r in lost),
            stats=dist(curved, "max_step_mm scan_peak_N n4_frames"),
        ),
        flank=dict(
            threshold_mm=MIN_FLANK_MM,
            checked=len(checked),
            vetoed=len(vetoed),
            affected_boards=sorted({r["seed"] for r in vetoed}),
            vetoed_pivot_frames=sum(r["n4_frames"] for r in vetoed),
            vetoed_admissions=sum(r["added"] for r in vetoed),
            vetoed_stats=dist(vetoed, "flank_min_mm"),
            pivoted=len(tilted),
            pivoted_stats=dist(tilted, "flank_min_mm"),
            checked_admissions=sum(r["added"] for r in checked),
        ),
        renewed_admissions=sum(r["renewals"] > 0 for r in approved),
        braked=sum(r["brake_s"] is not None for r in scans),
        aborts=dict(Counter(r["abort"] for r in scans if r["abort"])),
        supports=sum(r["first_age_s"] is not None for r in scans),
        referred=sum(bool(r["correction"]) for r in scans),
        alerts=len(alerts),
        alert_reasons=dict(Counter(r["limit_reason"] for r in alerts)),
        warnings=dict(Counter(r["first_warning"] for r in scans if r["first_warning"])),
        reacquisitions=sum(r["reacquisitions"] or 0 for r in scans),
        alerted_admissions=sum(r["added"] for r in alerts),
        admissions=len(approved),
        admitted_with_proof=sum(r["proof_s"] is not None for r in approved),
        scan_stats=dist(scans, "max_step_mm max_pending_mm scan_peak_N n3_frames n4_frames"),
        probe_stats=dist(records, "min_patch max_diff_mm min_final_gap_mm peak_N min_fz_N reverse_N"),
        proof_stats=dist(
            proofs, "quiet_frames material_motion_mm path_mm lag_mm return_step_mm duration_s"
        ),
        corrected_stats=dist([r for r in scans if r["correction"]], "first_age_s last_age_s"),
        admitted_stats=dist(approved, "first_age_s last_age_s min_patch max_diff_mm duration_s"),
    )


def coverage_audit(seed, probes):
    """Reconcile finer sites with prior, closed, measured events in order."""
    history = []
    hints = [[] for _ in CAT]
    starts = np.zeros(9, int)
    points = np.zeros(9, int)
    for e in probes:
        a, d = e["action"], e["decision"]
        site, x = a["cell"], np.asarray(a["start"])
        design = d.get("global_design", {})
        if design.get("after_exhaustion"):
            pitch = design["grid_pitch_mm"]
            lo, hi = bounds(site)
            delta = x - 4.0
            prior = np.linalg.norm(x - np.asarray(history), axis=1).min()
            near = any(np.linalg.norm(x - h) <= np.sqrt(2.0) * pitch for h in hints[site])
            require(
                pitch in (4, 2)
                and np.all(delta % pitch == 0)
                and np.any(delta % (2 * pitch) != 0)
                and np.all((x >= lo + 5.0) & (x <= hi - 5.0))
                and prior >= 1.6
                and near == design["near_descent"]
                and design["prior_hints"] == len(hints[site])
                and design["prior_starts"] == starts[site]
                and design["prior_points"] == points[site]
                and a["source"] == d["scope"] == "global"
                and d["local_score"] is None
                and d["trial_u"] == 0
                and a["plan"]["margin"] >= 0
                and a["travel"] >= 3.0 - 1e-8,
                f"{seed} invalid coverage recovery on step {d['step']}",
            )
            yield dict(
                seed=seed,
                step=d["step"],
                event=e["num"],
                station=site + 1,
                tool=CAT[d["held"]].stem,
                pitch_mm=pitch,
                xy_mm=x,
                separation_mm=prior,
                near_descent=near,
                prior_hints=len(hints[site]),
                prior_starts=starts[site],
                prior_points=points[site],
                reason=e["result"]["reason"],
                depth_mm=e["max_depth"],
                new_start=len(e["free"]) >= 4,
                added=e["added"],
                alert=e["withdrawal"]["alert"],
            )
        elif d["scope"] == "global":
            require(np.all((x - 4) % 8 == 0), "unlabelled sub-grid site")
        history.append(x)
        if len(e["free"]) >= 4:
            starts[site] += 1 + int(len(e["sweep"]) > 14)
        points[site] += int(e["added"])
        if (
            e["kind"] == "obstructed_descent"
            and e["max_depth"] > 0.22
            and e["withdrawal"]["clear"]
            and not e["withdrawal"]["alert"]
        ):
            hints[site].append(x)


def main(root, out):
    require(load(root / "protocol.json")["sha256"] == hashes(), "not the frozen build")
    boards = rows(out / "boards.csv")
    failures = rows(out / "failures.csv")
    markers = rows(out / "inliers.csv")
    require([b["seed"] for b in boards] == list(SEEDS), "unexpected roster")
    require(
        [f["seed"] for f in failures] == [b["seed"] for b in boards if not b["complete"]], "missing stops"
    )
    evidence, summaries, tails, spatial, examples = [], [], [], [], []
    directed = []
    finer = []
    references = []
    interruptions = []
    seen = set()
    for b in boards:
        seed = b["seed"]
        folder = root / f"seed{seed}"
        status = load(folder / "status.json")
        data = telemetry(folder)
        with (folder / "events.jsonl").open(encoding="utf-8") as f:
            events = list(map(json.loads, f))
        probes = [e for e in events if e["event"] == "probe" and e["action"]["cell"] >= 0]
        checks = list(height_evidence(seed, events, data, status["plane"]))
        require(not b["complete"] or len(checks) == 8, "missing change of grasp")
        references.extend(checks)
        batch = [action_evidence(seed, e, data, status["plane"]) for e in probes]
        tail = [] if b["complete"] else list(terminal_trace(folder, data, seed, status["plane"]))
        if probes or tail:
            observer = Observer(folder, data, status["plane"])
            directed.extend(observer.extract(seed, e) for e in probes)
            if tail and status.get("last_decision") and b["explore_issued"] > len(batch):
                interrupted = observer.open_entry(seed, status, tail)
                if interrupted:
                    interruptions.append(interrupted)
            del observer
        finer.extend(coverage_audit(seed, probes))
        require(
            len(batch) == b["probes"]
            and sum(e["added"] for e in batch) == b["retained"]
            and sum(e["alert"] for e in batch) == b["alert_count"],
            "missing probe",
        )
        evidence.extend(batch)
        for probe, row in zip(probes, batch):
            label = row["limit_reason"]
            if row["proof_s"] and label not in seen and (label == "return_stall" or row["added"]):
                examples.extend(case_trace(data, seed, probe, status["plane"]))
                seen.add(label)
        if b["complete"]:
            continue
        k = len(data["stamp"])
        tails.extend(tail)
        summaries.append(
            dict(
                seed=seed,
                phase=b["phase"],
                motion=b["motion"],
                error=b["error"],
                reasons=b["reasons"],
                accepted=b["accepted"],
                released=b["released"],
                located=b["located"],
                step=b["operations"],
                frame=k - 1,
                stamp_s=tail[-1]["stamp_s"],
                last_est_N=tail[-1]["norm_N"],
                last_fz_N=tail[-1]["fz_N"],
                last_feedback_phase=tail[-1]["phase"],
                last_source_phase=tail[-1]["source_phase"],
                last_contacts=[x["event"] for x in batch[-3:]],
                terminal_phases=dict(Counter(x["phase"] for x in tail)),
            )
        )
        spatial.extend(terminal_marker_map(folder, seed, data, [x for x in markers if x["seed"] == seed]))
    for key, collection, header in [
        (
            "coverage",
            finer,
            "seed step event station tool pitch_mm xy_mm separation_mm near_descent prior_hints prior_starts prior_points reason depth_mm new_start added alert",
        ),
        ("probe_guards", evidence, ""),
        ("unload_examples", examples, "seed frame stamp_s event step phase"),
        (
            "failure_paths",
            summaries,
            "seed phase motion error reasons accepted released located step frame stamp_s last_est_N last_fz_N last_feedback_phase last_source_phase last_contacts terminal_phases",
        ),
        (
            "failure_trace",
            tails,
            "seed frame stamp_s phase kind norm_N fx_N fy_N fz_N moment_Nmm slip rms_mm min_patch differential_mm hand_mm handle_mm tip_z_mm rel_ms source_phase source_dz_mm source_angle_step_deg audit_max_depth_mm audit_near audit_min_sep_mm audit_near_xyz_mm est_angle_step_deg audit_angle_step_deg audit_handle_step_mm",
        ),
        ("marker_residuals", spatial, "seed frame stamp_s side marker x_mm z_mm valid residual_mm inlier"),
    ]:
        save_csv(out / f"{key}.csv", collection, empty=header.split())
    save_csv(out / "directed.csv", directed)
    save_csv(out / "height_checks.csv", references)
    save_json(out / "directed.json", directed_summary(directed))
    report = metrics(evidence)
    report["interrupted_entries"] = interruptions
    report["height"] = dict(
        verified=len(references),
        extended=sum(r["extended"] for r in references),
        extended_seeds=sorted({r["seed"] for r in references if r["extended"]}),
        max_abs_error_mm=max((abs(r["error_mm"]) for r in references), default=None),
    )
    report["coverage"] = dict(
        probes=len(finer),
        boards=sorted({r["seed"] for r in finer}),
        four_mm=sum(r["pitch_mm"] == 4 for r in finer),
        two_mm=sum(r["pitch_mm"] == 2 for r in finer),
        near=sum(r["near_descent"] for r in finer),
        with_start=sum(r["new_start"] for r in finer),
        first_starts=sum(r["new_start"] and r["prior_starts"] == 0 for r in finer),
        added=sum(r["added"] for r in finer),
        alerts=sum(r["alert"] for r in finer),
    )
    save_json(out / "guards.json", report)
    print(
        "probes",
        len(evidence),
        "alerts",
        report["alerts"],
        "admissions",
        report["admissions"],
        "unfinished",
        len(summaries),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args()
    main(args.root, args.out)
