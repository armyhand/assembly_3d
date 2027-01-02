"""Summarize only the frozen twenty-board record. No simulation or parameter fitting.

Usage: python -m tools.v6_results ../FMB_v6_记录 --out results
Missing cases and source mismatches stop publication. Keep the denominator
fixed even if there is a safety stop, no trial, or a late audit rejection.
"""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import beta

from blind.corridor import solid
from blind.geometry import catalogue
from blind.policy import ORDER, arbitration
from tools.evaluate import stats
from tools.journal import clean, save_json
from tools.v6_run import LABEL, SEEDS, SETTINGS, hashes

CAT = catalogue()
ORDER_IDS = [next(t.kind for t in CAT if t.stem == name) for name in ORDER]


def require(ok, why):
    if not ok:
        raise ValueError(why)


def load(p):
    return json.loads(p.read_text(encoding="utf-8"))


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def proportion(k, n):
    if not n:
        return dict(n=0)
    return dict(
        n=n,
        k=k,
        rate=k / n,
        ci95=[beta.ppf(0.025, k, n - k + 1) if k else 0, beta.ppf(0.975, k + 1, n - k) if k < n else 1],
    )


def save_csv(file, rows, empty=()):
    fields = list(dict.fromkeys(k for row in rows for k in row)) or list(empty)
    with file.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            item = clean(row)
            w.writerow(
                {
                    k: json.dumps(v, ensure_ascii=False, separators=(",", ":"))
                    if isinstance(v, (dict, list))
                    else v
                    for k, v in item.items()
                }
            )


def magnitude(values):
    return max(map(abs, values)) if values else None


def subset(row, keys):
    return {k: row.get(k) for k in keys.split()}


def finite_margin(m):
    return m if m is not None and m < 99.999 else None


def occupancy(o, plane, times, poses):
    # Compare a fixed pre-release estimate against all later poses. An upper
    # bound on any CAD point's drift includes both translation and rotation.
    a = o["occupancy"]
    k = o["kind"]
    start = np.searchsorted(times, o["stamp"])
    h = np.array(a["H_relative_z"]) + [0, 0, plane]
    R = np.array(a["R"])
    b = poses[start:, k].astype(float)
    p = b[:, :3] * 1000
    delta = Rotation.from_quat(b[:, 3:]) * Rotation.from_matrix(R).inv()
    r = max(np.linalg.norm(x, axis=1).max() for x in solid(k))
    chord = 2 * r * np.sin(delta.magnitude() / 2)
    hbound = np.linalg.norm((p - h)[:, :2], axis=1) + chord
    zbound = np.abs((p - h)[:, 2]) + chord
    return dict(
        estimate_s=o["estimate_stamp"],
        released_s=o["stamp"],
        observed_at_release=o["observed"],
        safety_pad_mm=a["horizontal_guard_mm"],
        occupancy_xy_bound_mm=hbound.max(),
        occupancy_z_bound_mm=zbound.max(),
        max_handle_shift_mm=np.linalg.norm(p - h, axis=1).max(),
        max_orientation_shift_deg=np.degrees(delta.magnitude()).max(),
    )


def decision_record(r, seed, locks):
    """One arbitration, including the last unclosed action when a board stops."""
    k = r["held"]
    cell = r["cell"]
    require(
        r["locked"] == len(locks) and cell not in locks and k == ORDER_IDS[len(locks)],
        f"{seed}: illegal inventory change",
    )
    ug, ul, ua = arbitration(
        r["global_score"],
        r["local_score"],
        r["priority"],
        r["probability"],
        r["binary_mi"],
        r["section_confirmed"],
        r["retries"],
    )
    require(
        np.allclose([ug, ul, ua], [r["global_u"], r["local_u"], r["unmasked_trial_u"]], rtol=0, atol=2e-12),
        f"{seed}: utility mismatch",
    )
    pred = (
        "assembly"
        if r["trial_u"] > max(ug, ul)
        else ("local" if ul > ug or r["global_score"] is None else "global")
    )
    require(pred == r["scope"], f"{seed}: logged action conflicts with utilities")
    return dict(
        seed=seed,
        **subset(
            r,
            "step held cell scope locked ready source global_u local_u trial_u unmasked_trial_u global_score local_score priority probability binary_mi section_confirmed retries",
        ),
        tool=CAT[k].stem,
        before_unknown=9 - r["locked"] - r["ready"],
        preprobe=(r.get("preprobe") or {}).get("reason"),
        trial_masked=abs(r["unmasked_trial_u"] - r["trial_u"]) > 2.0e-12,
        trial_margin=r["trial_u"] - max(ug, ul),
        competing_probes=r["global_score"] is not None and r["local_score"] is not None,
        finer_site=r.get("global_design", {}).get("after_exhaustion", False),
        pitch_mm=r.get("global_design", {}).get("grid_pitch_mm", 8.0) if r["scope"] == "global" else None,
    )


def step_record(e, seed, locks):
    r = e["decision"]
    choice = e["event"] == "choice"
    row = dict(
        **decision_record(r, seed, locks),
        event=e["num"],
        outcome=None,
        start_s=None,
        end_s=None,
        margin_mm=None,
        width_mm=None,
    )
    if choice:
        aa = e["access"]
        selected = next(a for a in aa["examined"] if a["yaw"] == aa["selected_yaw"])
        tests = selected["probe_witness"]
        row.update(
            spiral_index=e["forecast"]["spiral_index"],
            sizing_active=e["forecast"]["sizing_active"],
            feasible_variants=aa["feasible"],
            evaluated_variants=aa["count"],
            known_witnesses=len(selected["remaining_known"]),
            probe_witnesses=len(tests),
            min_sectors=min((len(w["sectors"]) for w in tests), default=None),
            min_axes=min((w["axes"] for w in tests), default=None),
            selected_yaw=aa["selected_yaw"],
            geometric_exclusions=e["forecast"].get("geometric_exclusions"),
            outcome="not_closed",
        )
    else:
        plan = e["action"]["plan"]
        row.update(
            start_s=e["start_stamp"],
            end_s=e["end_stamp"],
            margin_mm=finite_margin(plan["margin"]),
            width_mm=plan["width"],
            height_mm=plan["height"],
            azimuth=plan["azimuth_id"],
            outcome=e["result"]["reason"],
            x_mm=e["action"]["start"][0],
            y_mm=e["action"]["start"][1],
            plan_mm=plan["travel"],
            executed_mm=e.get("travelled_mm", 0),
            tilt_rad=e["tilt"],
            physical_rank=r.get("local_design", {}).get("physical_rank") if r["scope"] == "local" else None,
        )
    return row


def point_record(seed, e, x):
    c = x.get("point", {})
    ref = x.get("ref") or {}
    r = e["result"]
    w = e["withdrawal"]
    m = e.get("match") or {}
    if x["added"]:
        require(
            x["accepted"] and x["rank"] == 3 and x["model"] == "point" and not w["alert"] and w["clear"],
            f"{seed}: invalid point written",
        )
    return dict(
        seed=seed,
        event=e["num"],
        step=e["decision"]["step"],
        cell=e["action"]["cell"],
        **subset(
            x,
            "held kind source type reason model rank added accepted sigma closure drift span smin sweep_deg torque_rms",
        ),
        status=r["quality"],
        estimate_mm=c.get("xyz"),
        axis=c.get("axis"),
        compact=bool(ref.get("compact")),
        available=bool(ref),
        contact_mm=ref.get("xyz"),
        ref_scatter_mm=ref.get("scatter"),
        rim_mm=c.get("error_rim"),
        rim3_mm=c.get("error_rim3"),
        compact_3d_mm=c.get("error_3d") if ref.get("compact") else None,
        alert=w["alert"],
        withdrawal=w["limit_reason"],
        withdraw_peak_N=w["peak_N"],
        free_samples=len(e["free"]),
        top_samples=len(e["top"]),
        gravity=(r.get("gravity_comparison") or {}).get("status"),
        support_samples=len((e.get("support") or {}).get("ts", [])),
        after_kind=m.get("kind"),
        after_accepted=m.get("accepted"),
        after_n=m.get("n"),
        after_support=m.get("support"),
        after_q85=m.get("q85"),
        after_loss=m.get("loss"),
        after_shape_p=m.get("shape_p"),
        after_assignment_p=m.get("assignment_p"),
        after_pose_mm_rad=m.get("pose"),
        after_sigma_mm=np.sqrt(np.linalg.eigvalsh(np.asarray(m["uncertainty"])[:2, :2])[-1]) if m else None,
        after_sigma_deg=np.rad2deg(np.sqrt(m["uncertainty"][2][2])) if m else None,
        max_depth_mm=e["max_depth"],
        direction_xy=e["action"]["direction"],
        direction_deg=np.degrees(np.arctan2(*e["action"]["direction"][::-1])) % 360,
    )


def attempt_record(seed, e, x, idx, a):
    pred = e["prediction"]
    local = pred.get("local_entry") or {}
    ref = pred["reference"]
    z = x["depth_entry"]
    require(
        e["kind"] == x["kind"] == a["held"] and pred["index"] == a["spiral_index"],
        f"{seed}: trial transcript mismatch",
    )
    a.update(
        outcome=e["reason"],
        start_s=e["start"],
        end_s=e["end"],
        margin_mm=finite_margin(pred["guarded_margin_mm"]),
    )
    return dict(
        seed=seed,
        event=e["num"],
        step=a["step"],
        order=idx,
        tool=a["tool"],
        spiral_index=pred["index"],
        **subset(
            x, "kind cell accepted reason entry_detected false_entry false_seat max_full_depth peak_est_N"
        ),
        **subset(e, "start entry contact repeat end offset xy yaw"),
        above_165=x["above_165"] if z else None,
        projected=x["entry_projection"]["pass_all"] if z else None,
        entry_low_mm=z[0] if z else None,
        entry_high_mm=z[1] if z else None,
        entry_edge_mm=min(x["entry_projection"]["edge_clearance_mm"]) if z else None,
        reserve_mm=local.get("reserve_mm"),
        extra_ticks=local["first_confirmed"] - local["first_nominal"] if z else None,
        nominal_tick=local.get("first_nominal"),
        confirmation_tick=local.get("first_confirmed"),
        nominal_4_low_mm=local.get("nominal_four_low_mm"),
        confirmed_4_low_mm=local.get("confirmed_four_low_mm"),
        zero_mm=ref.get("zero_mm"),
        ref_start_s=ref.get("start_s"),
        taps=ref["attempted"],
        used_taps=len(ref["used"]),
        spread_mm=ref["spread_mm"],
        preload_count=len(pred.get("preloads", [])),
        stop_pass=[v["pass"] for v in pred.get("stop_checks", [])],
        stop_max_mm=[v.get("max_abs_gap_mm") for v in pred.get("stop_checks", [])],
        probability=a["probability"],
        binary_mi=a["binary_mi"],
        guarded_margin_mm=a["margin_mm"],
    )


def board(root, seed, protocol, tables, latencies):
    d = root / f"seed{seed}"
    setup, status, sc, r, b, storage = [
        load(d / (s + ".json")) for s in ("setup", "status", "score", "replay", "boundary", "storage")
    ]
    require(
        setup["profile"] == LABEL
        and setup["plant"]["seed"] == sc["plant"]["seed"] == seed
        and setup["sha256"] == protocol["sha256"]
        and all(setup[k] == v for k, v in SETTINGS.items())
        and status["inventory"] == ORDER_IDS,
        f"{seed}: inconsistent build or settings",
    )
    require(
        status == sc["status"]
        and sc["plant"] == setup["plant"]
        and sc["interferences"] == r["pairs"]
        and r["valid"]
        and r["wire"] == b["plant"] == b["controller"]
        and not b["unexpected_modules"]
        and b["settings"] == SETTINGS
        and r["compared_marker_frames"] == r["wire"]["ticks"] == r["frames"] == storage["frames"]
        and not r["mismatched_marker_frames"]
        and r["markers_f64_sha256"] == storage["digest"],
        f"{seed}: inconsistent audit",
    )
    files = storage["tapes"]
    md = files["markers_digital.npz"]
    path = d / "markers_digital.npz"
    require(path.stat().st_size == md["bytes"] and digest(path) == md["sha256"], f"{seed}: corrupt tape")
    events = list(map(json.loads, (d / "events.jsonl").read_text(encoding="utf-8").splitlines()))
    require([e["num"] for e in events] == list(range(1, len(events) + 1)), f"{seed}: event gap")
    with np.load(d / "audit.npz") as au:
        times, poses, origin = au["stamp"], au["poses"], au["origin"]
        require(np.linalg.norm(au["R"][:2, 2]) < 1e-10, f"{seed}: not horizontal")
    with np.load(d / "telemetry.npz") as te, np.load(d / "compute_time.npz") as tim:
        phases = te["phases"][te["phase"]]
        ts = te["stamp"]
        compute = tim["controller_ms"]
        require(
            len(ts) == len(compute) == r["frames"] and np.array_equal(times[:-1], ts),
            f"{seed}: inconsistent frame count",
        )
        require(np.allclose(np.diff(ts), 0.02, atol=1.0e-7, rtol=0), f"{seed}: irregular packet interval")
        # Interval from receipt of measurement i through dispatch of command i+1.
        delay = compute[1:]
        require(np.isfinite(delay).all(), "non-finite interval")
        latencies["all"].append(delay)
        for phase in np.unique(phases[:-1]):
            x = delay[phases[:-1] == phase]
            latencies[str(phase)].append(x)
            tables["timing"].append(
                dict(
                    seed=seed,
                    phase=str(phase),
                    count=len(x),
                    gt20=int((x > 20).sum()),
                    p50_ms=np.median(x),
                    p99_ms=np.quantile(x, 0.99),
                    max_ms=x.max(),
                )
            )
    probes = {v["num"]: v for v in sc["probes"]}
    locks = set()
    actions = []
    decisions = []
    contacts = []
    attempts = []
    releases = {}
    picks = {}
    counters = Counter()
    checks = {}
    for e in events:
        ev = e["event"]
        if ev == "pickup":
            require(e["kind"] == ORDER_IDS[len(picks)], "unexpected pickup")
            picks[e["kind"]] = e
        if ev == "height_check":
            checks[e["kind"]] = e["certificate"]
        if ev == "released":
            require(e["kind"] == ORDER_IDS[len(locks)] and e["cell"] not in locks, "invalid lock")
            locks.add(e["cell"])
            releases[e["kind"]] = e
        if ev == "choice" or (ev == "probe" and e["action"]["cell"] >= 0):
            a = step_record(e, seed, locks)
            decisions.append(
                dict(
                    **decision_record(e["decision"], seed, locks),
                    event=e["num"],
                    source_file="events.jsonl",
                )
            )
            actions.append(a)
            if ev == "probe":
                contacts.append(point_record(seed, e, probes[e["num"]]))
        if ev == "trial":
            counters[e["kind"]] += 1
            attempts.append(
                attempt_record(seed, e, sc["trials"][len(attempts)], counters[e["kind"]], actions[-1])
            )
    require(
        len(probes) == len(contacts)
        and len(attempts) == len(sc["trials"])
        and sum(c["added"] for c in contacts) == sc["retained"]
        and list(releases) == status["released"],
        f"{seed}: record mismatch",
    )
    tables["actions"].extend(actions)
    if len(decisions) < status["operations"]:
        pending = status["last_decision"]
        require(
            status["phase"] == "explore" and not status["complete"] and pending["scope"] != "assembly",
            f"{seed}: only final interrupted exploration is present in status alone",
        )
        decisions.append(
            dict(**decision_record(pending, seed, locks), event=None, source_file="status.json")
        )
    require(
        [r["step"] for r in decisions] == list(range(1, 1 + status["operations"]))
        and sum(r["scope"] == "assembly" for r in decisions) == status["attempts_issued"]
        and sum(r["scope"] != "assembly" for r in decisions) == status["explorations_issued"],
        f"{seed}: incomplete decision record",
    )
    tables["decisions"].extend(decisions)
    tables["contacts"].extend(contacts)
    tables["attempts"].extend(attempts)
    parts = []
    for i, k in enumerate(ORDER_IDS, 1):
        p = sc["parts"][k]
        held = [x for x in contacts if x["held"] == k]
        t = CAT[k]
        rel = releases.get(k)
        pick = picks.get(k)
        submitted = [a for a in actions if a["scope"] == "assembly" and a["held"] == k]
        match_step, from_current, from_previous, sources = None, None, None, None
        if submitted:
            match_step = submitted[-1]["step"]
            require(submitted[-1]["cell"] == p["map_cell"], f"{seed}: last target and match disagree")
            contributors = Counter(
                c["held"]
                for c in contacts
                if c["added"] and c["cell"] == p["map_cell"] and c["step"] < match_step
            )
            require(
                set(contributors).issubset(ORDER_IDS[:i]) and sum(contributors.values()) == p["contacts"],
                f"{seed}: submitted correspondence includes unknown or future points",
            )
            from_current = contributors[k]
            from_previous = sum(contributors.values()) - from_current
            sources = {CAT[j].stem: contributors[j] for j in ORDER_IDS[:i] if contributors[j]}
        row = dict(
            seed=seed,
            order=i,
            tool=t.stem,
            axes=len(t.tips),
            picked=bool(pick),
            picked_s=pick["stamp"] if pick else None,
            **subset(
                p,
                "kind cell located released accepted stable flush_006 map_error_mm map_xy_mm map_angle_deg map_cell contacts support final_error_mm final_angle_deg max_error_mm max_angle_deg max_tilt_deg max_drift_mm settle_s",
            ),
            height_error_mm=checks[k]["error_mm"] if k in checks else None,
            actions_issued=status["probes_by_kind"].get(str(k), 0),
            probes=len(held),
            probed_cells=len({x["cell"] for x in held}),
            added=sum(x["added"] for x in held),
            alerts=sum(x["alert"] for x in held),
            trials_issued=status["trial_counts"].get(str(k), 0),
            trials=counters[k],
            match_step=match_step,
            map_from_current=from_current,
            map_from_previous=from_previous,
            map_sources_by_tool=sources,
            depth_low_mm=p.get("post_depth", [None, None])[0],
            depth_high_mm=p.get("post_depth", [None, None])[1],
            shoulder_abs_mm=magnitude(p.get("shoulder_gap_mm")),
            edge_final_mm=min(p["clearance"]["edge_clearance_mm"]) if rel else None,
            edge_release_mm=min(p["at_release"]["edge_clearance_mm"]) if rel else None,
        )
        if rel:
            row.update(occupancy(rel, status["plane"], times, poses))
        parts.append(row)
    tables["parts"].extend(parts)
    first = status["first_release"] or {}
    issued = status["explorations_issued"]
    ent = [x for x in attempts if x["entry_detected"]]
    strict = bool(
        sc["complete"] and sc["flush_006"] == 9 and all(x["above_165"] and x["projected"] for x in ent)
    )
    msg = status.get("error", "").strip().splitlines()
    error = msg[-1] if msg else ""
    last = status.get("last_decision") or {}
    post = sum(x["locked"] > 0 and x["scope"] != "assembly" for x in actions)
    earlier = [x for x in actions if x["scope"] == "assembly"]
    stats_r = sc["tracking"]
    reason = []
    if not status["complete"]:
        reason.append(error or status["phase"])
    if r["pairs"]:
        reason.append("rigid_contact")
    if any(x["released"] and not x["accepted"] for x in parts):
        reason.append("placement")
    if any(x["map_cell"] is not None and not x["located"] for x in parts):
        reason.append("localization")
    if any(x["false_entry"] or x["false_seat"] for x in attempts):
        reason.append("false_positive")
    if not sc["complete"]:
        tables["failures"].append(
            dict(
                seed=seed,
                phase=status["phase"],
                motion=status["motion"],
                held=ORDER_IDS[len(locks)] if len(locks) < 9 else None,
                released=len(locks),
                last_closed_step=max(
                    (x["step"] for x in actions if x["outcome"] != "not_closed"), default=0
                ),
                last_decision_step=last.get("step"),
                last_decision_cell=last.get("cell"),
                last_decision_kind=last.get("held"),
                last_decision_scope=last.get("scope"),
                last_decision_ready=last.get("ready"),
                last_decision_locked=last.get("locked"),
                last_s=ts[-1],
                error=error,
                reasons=reason,
                last_trial=attempts[-1]["reason"] if attempts else None,
                probes_by_kind=status["probes_by_kind"],
                collected=status["collected"],
            )
        )
    row = dict(
        seed=seed,
        complete=sc["complete"],
        strict=strict,
        controller=status["complete"],
        phase=status["phase"],
        motion=status["motion"],
        error=error,
        reasons=reason,
        picked=len(picks),
        located=sc["located"],
        released=len(locks),
        accepted=sc["assembly"],
        axes=sum(p["axes"] for p in parts if p["accepted"]),
        flush=sc["flush_006"],
        operations=status["operations"],
        explore_issued=issued,
        probes=len(contacts),
        global_probes=sum(x["scope"] == "global" for x in actions),
        local_probes=sum(x["scope"] == "local" for x in actions),
        retained=sc["retained"],
        compact=sc["point"]["n"],
        tools=sum(p["probes"] > 0 for p in parts),
        alert_count=sum(c["alert"] for c in contacts),
        first_choice_step=earlier[0]["step"] if earlier else None,
        first_choice_ready=earlier[0]["ready"] if earlier else None,
        first_release_step=first.get("step"),
        first_release_s=first.get("stamp"),
        first_release_ready=first.get("identified"),
        first_release_unseen=first["points"].count(0) if first else None,
        first_release_visited=len({x["cell"] for x in contacts if x["step"] < first["step"]})
        if first
        else None,
        first_release_points=first.get("points"),
        last_decision_ready=last.get("ready"),
        last_decision_locked=last.get("locked"),
        after_first=post,
        after_added=sum(x["held"] != ORDER_IDS[0] and x["added"] for x in contacts),
        preprobes=sum(a["preprobe"] is not None for a in actions),
        trials_issued=status["attempts_issued"],
        trials=len(attempts),
        entries=len(ent),
        false_entries=sum(x["false_entry"] for x in ent),
        false_seats=sum(x["false_seat"] for x in attempts),
        strict_entries=sum(x["above_165"] and x["projected"] for x in ent),
        seating_passes=sum(x["accepted"] for x in attempts),
        pairs=len(r["pairs"]),
        pair_reports=sum(p["count"] for p in r["pairs"]),
        offset=sc["offset"],
        origin_mm=origin,
        plane_error_mm=sc["plane_error_mm"],
        peak_est_N=status["peak_est_N"],
        cmd_speed_ratio=stats_r.get("peak_cmd_speed_ratio"),
        joint_limit_deg=stats_r.get("closest_limit_deg"),
        arm_guard_mm=status.get("arm_box_margin_mm"),
        elapsed_s=status["seconds"],
        control_s=status["wall_seconds"],
        replay_s=r["wall_seconds"],
        frames=len(ts),
        mismatches=r["mismatched_marker_frames"],
        wire_ok=True,
        replay_valid=r["valid"],
        commands_sha256=r["wire"]["commands_sha256"],
        observations_sha256=r["wire"]["observations_sha256"],
        markers_sha256=storage["digest"],
        digital_sha256=md["sha256"],
        verified_utc=storage["checked_utc"],
        latency_p99_ms=np.quantile(delay, 0.99),
        gt20=int((delay > 20).sum()),
        latency_max_ms=delay.max(),
        original_bytes=files["markers.npz"]["bytes"] + files["markers_f64.npz"]["bytes"],
        digital_bytes=md["bytes"],
    )
    tables["boards"].append(row)


def summarize(tables, latencies, protocol):
    B, P, A, C, T = (tables[k] for k in ["boards", "parts", "actions", "contacts", "attempts"])
    for i, k in enumerate(ORDER_IDS, 1):
        part = [p for p in P if p["kind"] == k]
        cc = [c for c in C if c["held"] == k and c["added"]]
        aa = [a for a in T if a["kind"] == k]
        tables["tools"].append(
            dict(
                order=i,
                kind=k,
                stem=CAT[k].stem,
                label=CAT[k].name,
                axes=len(CAT[k].tips),
                picked=sum(x["picked"] for x in part),
                probed_boards=sum(x["probes"] > 0 for x in part),
                probes=sum(x["probes"] for x in part),
                retained=len(cc),
                alerts=sum(x["alerts"] for x in part),
                compact=sum(x["compact"] for x in cc),
                rim_median_mm=stats(x["rim_mm"] for x in cc).get("median"),
                compact_median_mm=stats(x["compact_3d_mm"] for x in cc).get("median"),
                attempted_boards=sum(x["trials_issued"] > 0 for x in part),
                trials=len(aa),
                entries=sum(x["entry_detected"] for x in aa),
                released=sum(x["released"] for x in part),
                located=sum(x["located"] for x in part),
                accepted=sum(x["accepted"] for x in part),
                first_trial_seats=sum(x["accepted"] and x["order"] == 1 for x in aa),
                map_med_mm=stats(x["map_error_mm"] for x in part).get("median"),
                map_max_deg=stats(x["map_angle_deg"] for x in part).get("maximum"),
            )
        )
    kept = [c for c in C if c["added"]]
    matches = [p for p in P if p["match_step"] is not None]
    first = [b for b in B if b["first_release_ready"] is not None]
    choices = tables["decisions"]
    ready = [q for q in choices if q["scope"] == "assembly"]
    for phase, x in sorted(latencies.items()):
        ms = np.concatenate(x)
        tables["latency"].append(
            dict(
                phase=phase,
                intervals=len(ms),
                gt20=int((ms > 20).sum()),
                p50_ms=np.median(ms),
                p95_ms=np.quantile(ms, 0.95),
                p99_ms=np.quantile(ms, 0.99),
                maximum_ms=ms.max(),
            )
        )

    def dist(rows, keys):
        return {k: stats(e.get(k) for e in rows) for k in keys.split()}

    def counts(rows, keys):
        return {k: dict(Counter(e.get(k) for e in rows)) for k in keys.split()}

    totals = {
        k: sum(b[k] for b in B)
        for k in (
            "picked located released accepted axes flush operations explore_issued probes global_probes local_probes retained compact alert_count after_first after_added preprobes trials_issued trials entries false_entries false_seats strict_entries seating_passes pairs pair_reports frames mismatches original_bytes digital_bytes control_s replay_s elapsed_s"
        ).split()
    }
    return dict(
        profile=LABEL,
        environment_seeds=[b["seed"] for b in B],
        frozen_utc=protocol["frozen_utc"],
        complete=proportion(sum(b["complete"] for b in B), len(B)),
        strict=proportion(sum(b["strict"] for b in B), len(B)),
        finished=sum(b["controller"] for b in B),
        successful_seeds=[b["seed"] for b in B if b["complete"]],
        totals=totals,
        first_releases=len(first),
        visited_all_before_first=sum(b["first_release_visited"] == 9 for b in first),
        partial_map=sum(b["first_release_ready"] < 9 for b in first),
        continued_search=sum(b["after_first"] > 0 for b in B),
        continued_mapping=sum(b["after_added"] > 0 for b in B),
        any_unmapped=sum(b["first_release_unseen"] > 0 for b in first),
        map_sources=dict(
            submitted=len(matches),
            current_only=sum(p["map_from_previous"] == 0 for p in matches),
            previous_only=sum(p["map_from_current"] == 0 for p in matches),
            combined=sum(min(p["map_from_current"], p["map_from_previous"]) > 0 for p in matches),
            current_points=sum(p["map_from_current"] for p in matches),
            previous_points=sum(p["map_from_previous"] for p in matches),
            all_points_other_target=sum(c["held"] != c["kind"] for c in kept),
        ),
        decisions=dict(
            issued=len(choices),
            issued_by_scope=counts(choices, "scope")["scope"],
            issued_after_first=sum(q["locked"] > 0 for q in choices),
            from_status_only=sum(q["event"] is None for q in choices),
            masked=sum(q["trial_masked"] for q in choices),
            competing=sum(q["competing_probes"] for q in choices),
            positive_unmasked=sum(q["unmasked_trial_u"] > 0 for q in choices),
            positive_unselected=sum(q["trial_u"] > 0 and q["scope"] != "assembly" for q in choices),
            trial=dist(ready, "probability binary_mi trial_u trial_margin"),
            assembly_ready_count=counts(ready, "ready")["ready"],
        ),
        boards=dist(
            B,
            "accepted probes tools first_choice_step first_choice_ready first_release_step first_release_ready after_first after_added elapsed_s control_s replay_s plane_error_mm peak_est_N cmd_speed_ratio joint_limit_deg arm_guard_mm",
        ),
        parts=dist(
            P,
            "map_error_mm map_xy_mm map_angle_deg final_error_mm final_angle_deg max_tilt_deg max_drift_mm settle_s shoulder_abs_mm depth_low_mm depth_high_mm edge_final_mm edge_release_mm occupancy_xy_bound_mm occupancy_z_bound_mm safety_pad_mm height_error_mm",
        ),
        measured=dist(kept, "rim_mm rim3_mm compact_3d_mm sigma closure drift torque_rms"),
        admissions=counts(C, "type reason source withdrawal"),
        retained=counts(kept, "status gravity"),
        attempts=dist(
            T,
            "entry_low_mm entry_edge_mm peak_est_N extra_ticks taps used_taps spread_mm reserve_mm preload_count",
        ),
        outcomes=counts(T, "reason"),
        actions=dist(A, "min_axes min_sectors known_witnesses probe_witnesses"),
        probe_margin=stats(a["margin_mm"] for a in A if a["scope"] != "assembly"),
        trial_margin=stats(a["margin_mm"] for a in A if a["scope"] == "assembly"),
    )


def main(root, out):
    protocol = load(root / "protocol.json")
    require(
        protocol["profile"] == LABEL
        and protocol["controller"] == SETTINGS
        and protocol["environment_seeds"] == list(SEEDS)
        and protocol["sha256"] == hashes()
        and protocol["fixed_horizontal"],
        "wrong protocol or build",
    )
    require(
        sorted(d.name for d in root.glob("seed*") if d.is_dir()) == [f"seed{i}" for i in SEEDS],
        "incomplete or unexpected cohort",
    )
    t = defaultdict(list)
    lat = defaultdict(list)
    for i in SEEDS:
        board(root, i, protocol, t, lat)
    summary = summarize(t, lat, protocol)
    out.mkdir(exist_ok=True, parents=True)
    for key in (
        "boards",
        "parts",
        "tools",
        "decisions",
        "actions",
        "contacts",
        "attempts",
        "failures",
        "timing",
        "latency",
    ):
        if key == "failures":
            columns = (
                "seed phase motion held released last_closed_step last_decision_step last_decision_cell "
                "last_decision_kind last_decision_scope last_decision_ready last_decision_locked last_s "
                "error reasons last_trial probes_by_kind collected"
            ).split()
        else:
            columns = ("seed", "phase", "error")
        save_csv(out / f"{key}.csv", t[key], empty=columns)
    save_json(out / "summary.json", summary)
    save_json(out / "protocol.json", protocol)
    print("complete", summary["complete"], "strict", summary["strict"], "totals", summary["totals"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results"))
    a = parser.parse_args()
    main(a.root, a.out)
