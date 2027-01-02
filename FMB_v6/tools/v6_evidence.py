"""Read-only inspection of the original closed-loop measurements and their paired audits.

Inputs are finished runs only. This module has no planner, control, or simulation entry point.
Use with the CSV tables from tools.v6_results. Logs may be .log or losslessly gzipped.
"""

import argparse
import csv
import gzip
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from blind.feature import feature
from blind.geometry import catalogue, rz
from blind.heading import DIRECTIONS, HEADINGS
from blind.kin import fk
from blind.packet import POINTS, SIGN
from blind.tactile import REGIONS, marker_fit, marker_quality
from tools.journal import save_json
from tools.optical_tape import BLOCK, decode
from tools.v6_results import ORDER_IDS, SEEDS, load, require, save_csv, stats

CAT = catalogue()


def parse(x):
    if not x:
        return None
    if x in ("True", "False"):
        return x == "True"
    try:
        return json.loads(x)
    except (ValueError, TypeError):
        return x


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return [{k: parse(v) for k, v in row.items()} for row in csv.DictReader(f)]


def stage_records(root, seed, storage):
    prev = None
    for stage in ("control", "replay", "score", "pack"):
        f = root / f"seed{seed}.{stage}.log"
        if f.is_file():
            lines = f.read_text(encoding="utf-8", errors="replace").splitlines()
        else:
            with gzip.open(str(f) + ".gz", "rt", encoding="utf-8", errors="replace") as g:
                lines = g.read().splitlines()
        start = lines[0].split()[0]
        end, exit_label, code, sec_label, duration = lines[-1].split()
        require(
            exit_label == "exit"
            and sec_label == "seconds"
            and float(duration) > 0
            and int(code) in ((0, 1) if stage == "control" else (0,)),
            f"{seed} {stage} incomplete run log",
        )
        dt = datetime.fromisoformat(start)
        stop = datetime.fromisoformat(end)
        require((prev is None or prev <= dt) and stop >= dt, f"{seed} {stage} out of order")
        require(abs((stop - dt).total_seconds() - float(duration)) < 2.0, f"{seed} {stage} wall clock skew")
        prev = stop
        entries = Counter()
        for l in lines:
            if "[Error]" in l:
                match = re.search(r"\[Error\]\s+\[([^\]]+)\]", l)
                entries[match[1] if match else "unknown"] += 1
        yield dict(
            seed=seed,
            stage=stage,
            start_utc=start,
            end_utc=end,
            seconds=float(duration),
            code=int(code),
            kit_errors=sum(entries.values()),
            error_sources=dict(entries),
            kit_warnings=sum("[Warning]" in l for l in lines),
            checked_utc=storage["checked_utc"] if stage == "pack" else None,
        )


def extrema(values, which=max):
    v = np.asarray(values)
    v = v[np.isfinite(v)]
    return float(which(v)) if len(v) else None


def marker_evidence(d, seed, info):
    """Recalculate the bilateral admission test in the terminal five frames."""
    if not any(
        w in info.get("error", "")
        for w in ("insufficient bilateral inliers", "inconsistent local bilateral", "marker loss")
    ):
        return []
    out = []
    with np.load(d / "telemetry.npz") as te, np.load(d / "markers_digital.npz") as md:
        t, a, load_n = te["stamp"], te["aperture"], te["force"]
        require(int(md["frames"]) == len(t), "count mismatch in marker evidence")
        for i in range(len(t) - 5, len(t)):
            start = i // BLOCK * BLOCK
            m = decode(md[f"b{start}"], float(md["bias"]))[i - start]
            valid = np.isfinite(m).all(2) & (np.max(np.abs(m), axis=2) < 3.0)
            origin = POINTS.copy()
            origin[:, :, 1] = SIGN[:, None] * a[i, :, None]
            cur = origin + np.where(valid[:, :, None], m, 0.0)
            U, shift, rms, residual = marker_fit(POINTS, cur, valid)
            good = valid & (residual < 0.074)
            patch, diff = marker_quality(REGIONS, good, valid, cur - POINTS @ U.T - shift)
            out.append(
                dict(
                    seed=seed,
                    frame=i,
                    stamp_s=t[i],
                    valid_left=valid[0].sum(),
                    valid_right=valid[1].sum(),
                    inlier_left=good[0].sum(),
                    inlier_right=good[1].sum(),
                    fit_rms_mm=rms,
                    emitted_N=np.linalg.norm(load_n[i]),
                    patch_floor=patch,
                    differential_mm=diff,
                    admitted=bool(
                        min(valid.sum(1)) >= 260
                        and min(good.sum(1)) >= 256
                        and patch >= 0.58
                        and diff <= 0.052
                    ),
                )
            )
    require(not out[-1]["admitted"] and np.isnan(out[-1]["emitted_N"]), "unexpected decoded terminal frame")
    return out


def withdrawal_evidence(d, seed, info):
    """Use the last sweep command and the actual one-packet lag to describe a stop.

    A terminal probe has no closed event. Reconstruct the intended ray from
    the fixed wrist target. Lateral compliance changes the XY excursion.
    The final received measurement precedes the last target's physical effect.
    """
    if info["motion"] != "UNLOAD" or info["phase"] != "explore":
        return []
    with np.load(d / "telemetry.npz") as te:
        phase = te["phases"][te["phase"]]
        goal = te["q_goal"]
        stamp = te["stamp"]
        force = te["force"]
    pre = int(np.flatnonzero(phase != "UNLOAD")[-1])
    # Only project onto a ray in the very same action. A vertical touch
    # or an interrupted resurvey must not inherit an older probe heading.
    heading = None
    length = None
    if phase[pre] in ("ENTRY_SEARCH", "N3", "N4"):
        seek = "ENTRY_SEARCH" if phase[pre] == "ENTRY_SEARCH" else "N3"
        ray_end = int(np.flatnonzero(phase[: pre + 1] == seek)[-1])
        start = int(np.flatnonzero(phase[:ray_end] != seek)[-1])
        require(phase[start] in ("N1", "ENTRY_SEARCH"), "missing entry before terminal seek")
        p, rot = fk(goal[ray_end])
        q = feature(info["last_decision"]["held"]).Q
        expected = np.array([rz(np.deg2rad(v)) @ q for v in HEADINGS])
        m = int(np.argmin(np.linalg.norm(expected - rot, axis=(1, 2))))
        require(np.allclose(expected[m], rot, rtol=0, atol=2e-8), "invalid terminal orientation")
        heading = DIRECTIONS[m]
        length = float((p - fk(goal[start])[0])[:2] @ heading)
    # The state can be set to UNLOAD before the existing N4 measurement
    # is checked. A stop on this check has zero issued withdrawal targets.
    ticks = len(goal) - pre - 1
    hand = np.asarray([fk(q)[0] for q in goal[pre:]])
    target_offset = hand[-1] - hand[0] if ticks else None
    visible_offset = hand[-2] - hand[0] if ticks else None
    proj = force[-2:, :2] @ heading if heading is not None else None
    return [
        dict(
            seed=seed,
            step=info["last_decision"]["step"],
            station=info["last_decision"]["cell"] + 1,
            tool=CAT[info["last_decision"]["held"]].stem,
            preceding=phase[pre],
            unload_ticks=ticks,
            checked_before_first_target=ticks == 0,
            last_feedback_phase=phase[-1],
            source_phase=phase[-2],
            stamp_s=stamp[-1],
            last_source_goal_index=len(goal) - 2,
            sweep_xy=heading,
            sweep_mm=length,
            previous_norm_N=np.linalg.norm(force[pre]),
            penultimate_norm_N=np.linalg.norm(force[-2]),
            norm_N=np.linalg.norm(force[-1]),
            fz_N=force[-1, 2],
            prev_projection_N=proj[-2] if proj is not None else None,
            projection_N=proj[-1] if proj is not None else None,
            last_goal_xy_mm=np.linalg.norm(target_offset[:2]) if ticks else None,
            last_goal_z_mm=target_offset[2] if ticks else None,
            prior_goal_xy_mm=np.linalg.norm(visible_offset[:2]) if ticks else None,
            prior_goal_z_mm=visible_offset[2] if ticks else None,
        )
    ]


def endpoint(d, seed, status, score):
    """The last controller tick and the last 0.5 s, aligned to physical observations.

    This is descriptive only. A manifold point is never interpreted as an exact force.
    The extra final audit row was not delivered to the controller.
    """
    with np.load(d / "telemetry.npz") as te, np.load(d / "audit.npz") as au:
        t = te["stamp"]
        tail = slice(max(0, len(t) - 25), len(t))
        q = te["q"][tail]
        p = te["p"][tail]
        R = te["R"][tail]
        f = te["force"][tail]
        s = te["slip"][tail]
        k = int(te["kind"][-1])
        phase = te["phases"][te["phase"][tail]]
        require(np.array_equal(au["stamp"][:-1], t), "different audit and measurement times")
        z = au["origin"][2]
        ac = au["active_manifold"]
        row = dict(
            seed=seed,
            complete=score["complete"],
            phase=status["phase"],
            motion=status["motion"],
            frames=len(t),
            stamp_s=t[-1],
            time_window_s=t[tail][0],
            phase_counts=dict(Counter(phase)),
            last_feedback_phase=phase[-1],
            kind=k,
            tool=CAT[k].stem if k >= 0 else None,
            force_xyz_N=f[-1],
            fz_N=f[-1, 2],
            norm_N=np.linalg.norm(f[-1]),
            slip=s[-1],
            slip_max=extrema(s),
            norm_max_N=extrema(np.linalg.norm(f, axis=1)),
            fz_min_N=extrema(f[:, 2], min),
            fz_max_N=extrema(f[:, 2]),
            q_span_rad=np.ptp(q, axis=0),
            pairs=score["interferences"],
        )
        if k >= 0:
            tt = CAT[k]
            poses = au["poses"][tail, k].astype(float)
            typ = Rotation.from_quat(poses[:, 3:]).as_matrix()
            depth = z - poses[:, 2, None] * 1000 - typ[:, 2] @ tt.rim.T
            lower = p[:, 2] + (R[:, 2] @ tt.rim.T).min(axis=1)
            same = ac[(ac[:, 0] >= t[tail][0] - 1.0e-6) & (ac[:, 0] <= t[-1] + 1.0e-6) & (ac[:, 5] == k)]
            last = same[abs(same[:, 0] - t[-1]) < 1.0e-6]
            near = same[same[:, 4] <= 0.003]
            row.update(
                last_est_tip_z_mm=lower[-1],
                last_phys_low_depth_mm=depth[-1].min(),
                last_phys_high_depth_mm=depth[-1].max(),
                handle_motion_xyz_mm=(poses[-1, :3] - poses[0, :3]) * 1000,
                est_motion_xyz_mm=p[-1] - p[0],
                board_report_frames=len(np.unique(same[:, 0])),
                board_close_frames=len(np.unique(near[:, 0])),
                last_board_points=len(last),
                last_board_close=sum(last[:, 4] <= 0.003),
                last_min_separation_mm=extrema(last[:, 4], min),
                last_board_xyz_mm=last[:, 1:4],
            )
    return row


def station_rows(seed, contacts, parts, first):
    # One row per physical cell, including those never visited. last_obs fields
    # describe the fit just after that cell's own last exploration, not a final
    # global assignment after other stations have changed.
    for p in sorted(parts, key=lambda p: p["cell"]):
        cell = p["cell"]
        visits = [c for c in contacts if c["cell"] == cell]
        pts = [c for c in visits if c["added"]]
        initial = [c for c in pts if first is not None and c["step"] < first]
        last = visits[-1] if visits else {}
        axes = [sum(c["axis"] == i for c in pts) for i in range(p["axes"])]
        require(sum(axes) == len(pts), "wrong number of contact axes")
        yield dict(
            seed=seed,
            cell=cell,
            station=cell + 1,
            part=p["tool"],
            kind=p["kind"],
            order=p["order"],
            axes=p["axes"],
            visits=len(visits),
            first_visit=visits[0]["step"] if visits else None,
            last_visit=last.get("step"),
            probe_tools=sorted({CAT[c["held"]].stem for c in visits}),
            plane=sum(c["type"] == "plane" for c in visits),
            obstructed=sum(c["type"] == "obstructed_descent" for c in visits),
            rim=sum(c["type"] == "rim" for c in visits),
            alerts=sum(c["alert"] for c in visits),
            point_candidates=sum(
                c["accepted"] and c["type"] == "rim" and c["model"] == "point" and c["rank"] == 3
                for c in visits
            ),
            retained=len(pts),
            before_first_release=len(initial) if first is not None else None,
            axes_nearest=axes,
            measured_by={
                CAT[k].stem: sum(c["held"] == k for c in pts)
                for k in ORDER_IDS
                if any(c["held"] == k for c in pts)
            },
            last_observed_kind=last.get("after_kind"),
            last_observed_accepted=last.get("after_accepted"),
            last_observed_support=last.get("after_support"),
            last_observed_n=last.get("after_n"),
            last_observed_q85=last.get("after_q85"),
            last_observed_sigma_mm=last.get("after_sigma_mm"),
            last_observed_sigma_deg=last.get("after_sigma_deg"),
            submitted=p["map_cell"] is not None,
            located=p["located"],
            released=p["released"],
            accepted=p["accepted"],
        )


def endpoint_sequence(seed, board, status, contacts, parts):
    placed = board["released"]
    target = parts[placed] if placed < len(ORDER_IDS) else None
    key = target["kind"] if target else None
    current = [c for c in contacts if c["held"] == key]
    visit = [c for c in current if c["cell"] == target["cell"]]
    points = [c for c in contacts if target and c["cell"] == target["cell"] and c["added"]]
    steps = [c["step"] for c in current if c["added"]]
    tail = current[-50:]
    tail_points = [c for c in tail if c["added"]]
    hot = Counter(int(c["cell"]) + 1 for c in tail)
    last = status["last_decision"] or {}
    return dict(
        seed=seed,
        complete=board["complete"],
        error=board["error"],
        target=target["tool"] if target else None,
        target_cell=target["cell"] if target else None,
        target_visited=len(visit),
        target_retained=len(points),
        target_added_current=sum(c["held"] == key for c in points),
        submitted=bool(target and target["map_cell"] is not None),
        issued_unlogged=board["operations"] - board["probes"] - board["trials"],
        probes_current=len(current),
        retained_current=len(steps),
        first_current_step=current[0]["step"] if current else None,
        last_point_step=steps[-1] if steps else None,
        trailing_probes_without_add=next(
            (i for i, c in enumerate(reversed(current)) if c["added"]), len(current)
        ),
        final_window_n=len(tail),
        final_window_added=len(tail_points),
        final_window_stations=dict(hot),
        final_window_outcomes=dict(Counter(c["reason"] for c in tail)),
        last_decision_step=last.get("step"),
        last_decision_tool=CAT[last["held"]].stem if last else None,
        last_decision_station=last["cell"] + 1 if last else None,
        scope=last.get("scope"),
        ready=last.get("ready"),
        locked=last.get("locked"),
        protected_why=last.get("preprobe"),
    )


def phase_budget(boards, timing):
    """Partition the measured simulated intervals, never the host CPU time."""
    groups = {
        "handling": "PICK LIFT TARE GRAVITY_HOLD",
        "clearance": "CLEARANCE",
        "probe": "N1 N2 ENTRY_SEARCH N3 N4 FREE_HOLD REFRESH UNLOAD",
        "stationary": "DESIGN_WAIT MAP_WAIT FIT_WAIT GAUGE_WAIT VOTE_WAIT",
        "gauging": "ALIGN GAUGE_ALIGN GAUGE_TOUCH GAUGE_WITHDRAW GAUGE_RETURN",
        "mating": "SPIRAL ENTRY_TEST INSERT SEAT VERIFY_UNLOAD RESEAT REJECT_RETRACT RELAX RELEASE RETREAT SETTLE",
    }
    index = {p: name for name, labels in groups.items() for p in labels.split()}
    for b in boards:
        values = {name: 0 for name in groups}
        for line in timing:
            if line["seed"] == b["seed"]:
                values[index[line["phase"]]] += line["count"]
        n = sum(values.values())
        require(n == b["frames"] - 1, "time budget mismatch")
        require(abs(0.02 * n + 0.002 - b["elapsed_s"]) < 1.0e-6, "unexpected clock origin")
        for name, count in values.items():
            yield dict(
                seed=b["seed"],
                complete=b["complete"],
                group=name,
                intervals=count,
                seconds=0.02 * count,
                fraction=count / n,
                included=groups[name].split(),
            )


def main(root, out):
    summary = load(out / "summary.json")
    require(summary["environment_seeds"] == list(SEEDS), "must use all twenty")
    boards = rows(out / "boards.csv")
    pts = rows(out / "contacts.csv")
    parts = rows(out / "parts.csv")
    require([b["seed"] for b in boards] == list(SEEDS) and len(parts) == 180, "cohort")
    stages = []
    ends = []
    stations = []
    progress = []
    inliers = []
    withdrawals = []
    for b in boards:
        seed = b["seed"]
        d = root / f"seed{seed}"
        status = load(d / "status.json")
        score = load(d / "score.json")
        storage = load(d / "storage.json")
        require(b["complete"] == score["complete"] and b["frames"] == storage["frames"], "different result")
        stages.extend(stage_records(root, seed, storage))
        ends.append(endpoint(d, seed, status, score))
        inliers.extend(marker_evidence(d, seed, status))
        withdrawals.extend(withdrawal_evidence(d, seed, status))
        c = [x for x in pts if x["seed"] == seed]
        p = [x for x in parts if x["seed"] == seed]
        require([x["kind"] for x in p] == ORDER_IDS and len(c) == b["probes"], "cohort order")
        by_station = list(station_rows(seed, c, p, b["first_release_step"]))
        require([s["retained"] for s in by_station] == status["collected"], f"{seed} map totals")
        if b["released"]:
            require(
                [s["before_first_release"] for s in by_station] == b["first_release_points"], "first map"
            )
        stations.extend(by_station)
        progress.append(endpoint_sequence(seed, b, status, c, p))
    errors = Counter()
    for s in stages:
        errors.update(s["error_sources"])
    first = min(s["start_utc"] for s in stages)
    last = max(s["checked_utc"] or s["end_utc"] for s in stages)
    elapsed = (datetime.fromisoformat(last) - datetime.fromisoformat(first)).total_seconds()
    run = dict(
        start_utc=first,
        checked_utc=last,
        wall_s=elapsed,
        step_s=sum(s["seconds"] for s in stages),
        total_by_stage={
            name: sum(s["seconds"] for s in stages if s["stage"] == name)
            for name in ("control", "replay", "score", "pack")
        },
        stats_by_stage={
            name: stats(s["seconds"] for s in stages if s["stage"] == name)
            for name in ("control", "replay", "score", "pack")
        },
        kit_error_sources=dict(errors),
        kit_warnings=sum(s["kit_warnings"] for s in stages),
        protected_stops=dict(Counter(b["error"] for b in boards if b["error"])),
        repeated_outcome=sum(r["trailing_probes_without_add"] >= 50 for r in progress),
    )
    durations = list(phase_budget(boards, rows(out / "timing.csv")))
    for key, data in [
        ("stages", stages),
        ("endpoints", ends),
        ("stations", stations),
        ("progress", progress),
        ("inliers", inliers),
        ("withdrawal", withdrawals),
        ("phase_budget", durations),
    ]:
        empty = {
            "inliers": "seed frame stamp_s valid_left valid_right inlier_left inlier_right fit_rms_mm emitted_N patch_floor differential_mm admitted",
            "withdrawal": "seed step station tool preceding unload_ticks checked_before_first_target last_feedback_phase source_phase stamp_s last_source_goal_index sweep_xy sweep_mm previous_norm_N penultimate_norm_N norm_N fz_N prev_projection_N projection_N last_goal_xy_mm last_goal_z_mm prior_goal_xy_mm prior_goal_z_mm",
        }
        save_csv(out / f"{key}.csv", data, empty=empty.get(key, "").split())
    save_json(out / "execution.json", run)
    print(
        first,
        last,
        "steps",
        len(stages),
        "wall",
        elapsed,
        "stations",
        len(stations),
        "errors",
        run["protected_stops"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results"))
    a = parser.parse_args()
    main(a.root, a.out)
