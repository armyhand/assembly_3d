"""Trace the archived fault diagnostics and the reference renewal fix.

Read prior evidence only from the separate lineage archive. Never combine any
old or interrupted event with the twenty boards in the official score table.
"""

import argparse
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from blind.frontend import MIN_FLANK_MM
from blind.kin import fk
from tools.journal import save_json
from tools.v6_evidence import parse
from tools.v6_failure_trace import preload_geometry
from tools.v6_results import CAT, SEEDS, digest, hashes, load, require, save_csv


def changes(old, new):
    x, y = old["sha256"], new["sha256"]
    return sorted(k for k in set(x) | set(y) if x.get(k) != y.get(k))


def stage_stop(z, seed, record, dev):
    folder = f"reference_stop/seed{seed}/"
    setup, status, score, replay, storage, wire = [
        json.loads(z.read(folder + name + ".json"))
        for name in ("setup", "status", "score", "replay", "storage", "boundary")
    ]
    require(
        setup["plant"]["seed"] == int(seed) and setup["sha256"] == dev["sha256"],
        "development source mismatch",
    )
    require(
        score["status"] == status
        and not score["complete"]
        and not status["complete"]
        and "old_local_reference" in status["error"],
        "different stop",
    )
    require(
        replay["valid"]
        and replay["wire"] == wire["controller"] == wire["plant"]
        and replay["frames"]
        == replay["compared_marker_frames"]
        == storage["frames"]
        == record["controller_frames"],
        "development audit mismatch",
    )
    with np.load(io.BytesIO(z.read(folder + "clock.npz"))) as t:
        ph = t["phases"][t["phase"]]
        stamps = t["stamp"]
    require(
        len(ph) == storage["frames"] and np.allclose(np.diff(stamps), 0.020, atol=1e-7, rtol=0),
        "invalid time array",
    )
    ref = np.flatnonzero(ph == "FREE_HOLD")[-1]
    arc = np.flatnonzero(ph == "N4")[-1]
    last = np.flatnonzero(ph[:arc] == "N3")[-1]
    require(
        ref < last < arc
        and (ph[last + 1 : arc + 1] == "N4").all()
        and (ph[last - 2 : last + 1] == "N3").all(),
        "support timing mismatch",
    )
    first_age = stamps[last - 2] - stamps[ref]
    last_age = stamps[arc] - stamps[ref]
    require(first_age >= 12 or last_age > 17, "age guard did not trip")
    return dict(
        seed=int(seed),
        counted=False,
        stage=status["motion"],
        reason=record["error"],
        step=status["operations"],
        complete=score["complete"],
        frames=len(ph),
        released=len(status["released"]),
        reference_s=stamps[ref],
        first_support_s=stamps[last - 2],
        last_support_s=stamps[arc],
        first_age_s=first_age,
        last_age_s=last_age,
        start_expired=first_age >= 12,
        end_expired=last_age > 17,
        replay_valid=replay["valid"],
        source_telemetry_sha256=record["telemetry_sha256"],
    )


def terminal(z, folder, status, record, row):
    """Reconstruct a *development* stop, with audit poses used only for diagnosis."""
    with np.load(io.BytesIO(z.read(folder + "terminal.npz"))) as a:
        phase = a["phases"][a["phase"]]
        t, force, p, R = (a[k] for k in ("stamp", "force", "p", "R"))
        first = record["first_frame"]
        require(first + len(t) == record["frames"] and t[-1] == row["stamp_s"], "development tail")
        n = np.flatnonzero(phase == "N3")[-1]
        end = np.flatnonzero(phase == "N4")[-1]
        start = np.flatnonzero(phase[:n] != "N3")[-1] + 1
        require(
            n - start >= 2
            and n < end
            and (phase[n + 1 : end + 1] == "N4").all()
            and (phase[end + 1 :] == "UNLOAD").all()
            and len(t) - end - 1 == row["unload_ticks"],
            "wrong N4 or unloading window",
        )
        delta = (fk(a["q_goal"][n])[0] - fk(a["q_goal"][start])[0])[:2]
        direction = delta / np.linalg.norm(delta)
        require(np.linalg.norm(direction - row["sweep_xy"]) < 1e-8, "wrong direction")
        k = status["last_decision"]["held"]
        tool = CAT[k]
        ix = slice(n - 2, n + 1)
        point, reserve = preload_geometry(tool, p[ix], R[ix], force[ix], status["plane"], direction)
        depth = status["plane"] - p[n, 2] - min(tool.rim @ R[n, 2])
        audit = a["audit_poses"][:, k]
        A = Rotation.from_quat(audit[:, 3:]).as_matrix()

        def jump(rot):
            return np.rad2deg(Rotation.from_matrix(rot[end] @ rot[end - 1].T).magnitude())

        require(
            force[-1, 2] == row["fz_N"]
            and abs(np.linalg.norm(force[-1]) - row["norm_N"]) < 1e-9
            and (force[-1, 2] < -0.75 or np.linalg.norm(force[-1]) > 2.6 or a["slip"][-1] > 0.64),
            "not a withdrawal hard stop",
        )
        return dict(
            seed=row["seed"],
            counted=False,
            step=row["step"],
            station=row["station"],
            tool=tool.stem,
            released=len(status["released"]),
            last_n3_s=t[n],
            pivot_origin_mm=point,
            preload_reserve_mm=reserve,
            reserve_mm=reserve.min(),
            below_new_minimum=reserve.min() < MIN_FLANK_MM,
            lowest_depth_mm=depth,
            n4_ticks=end - n,
            last_n4_s=t[end],
            last_n4_est_angle_jump_deg=jump(R),
            last_n4_audit_angle_jump_deg=jump(A),
            last_n4_audit_translation_mm=np.linalg.norm(audit[end, :3] - audit[end - 1, :3]) * 1000,
            last_n4_norm_N=np.linalg.norm(force[end]),
            penultimate_n4_norm_N=np.linalg.norm(force[end - 1]),
            last_feedback_phase=phase[-1],
            unload_ticks=row["unload_ticks"],
            observed_xy_mm=row["prior_goal_xy_mm"],
            observed_z_mm=row["prior_goal_z_mm"],
            unload_fz_N=force[end + 1 :, 2],
            terminal_s=t[-1],
            terminal_N=row["norm_N"],
            terminal_fz_N=force[-1, 2],
            terminal_slip=a["slip"][-1],
            source_telemetry_sha256=record["sources"]["telemetry.npz"]["sha256"],
        )


def before_flank(z, pivot):
    root = "pivot_stop/"
    meta = json.loads(z.read(root + "index.json"))
    require(
        not meta["formal_data"]
        and hashlib.sha256(z.read(root + "protocol.json")).hexdigest() == meta["protocol_sha256"]
        and sorted(int(k) for k in meta["records"]) == list(SEEDS),
        "pre-flank archive",
    )
    buf = io.StringIO(z.read(root + "results/withdrawal.csv").decode("utf-8-sig"))
    rows = {int(r["seed"]): {k: parse(v) for k, v in r.items()} for r in csv.DictReader(buf)}
    problems = []
    passed = 0
    for seed in SEEDS:
        record = meta["records"][str(seed)]
        folder = root + f"seed{seed}/"
        objects = []
        for name in ("setup", "status", "score", "replay", "storage", "boundary"):
            key = name + ".json"
            dat = z.read(folder + key)
            require(hashlib.sha256(dat).hexdigest() == record["sources"][key]["sha256"], "stored hash")
            objects.append(json.loads(dat))
        setup, status, score, replay, storage, wire = objects
        require(
            not record["counted"]
            and setup["sha256"] == pivot["sha256"]
            and setup["plant"]["seed"] == seed
            and score["status"] == status
            and score["complete"] == record["complete"]
            and replay["valid"]
            and replay["wire"] == wire["controller"] == wire["plant"]
            and replay["frames"]
            == replay["compared_marker_frames"]
            == record["frames"]
            == storage["frames"]
            and replay["markers_f64_sha256"] == storage["digest"],
            "unverified pre-flank record",
        )
        passed += int(score["complete"])
        if seed in rows:
            require(not score["complete"], "unexpected success")
            problems.append(terminal(z, folder, status, record, rows[seed]))
    require(
        passed == json.loads(z.read(root + "results/summary.json"))["complete"]["k"],
        "pre-flank completion count",
    )
    return problems, passed, meta["protocol_sha256"]


def partial_register(z, version, root):
    """Account for all started boards in the superseded, unfinished revision."""
    meta = json.loads(z.read(root + "index.json"))
    active = sorted(map(int, meta["records"]))
    require(
        not meta["formal_data"]
        and sorted(active + meta["not_started"]) == list(SEEDS)
        and hashlib.sha256(z.read(root + "protocol.json")).hexdigest() == meta["protocol_sha256"],
        "incomplete development register",
    )
    data = io.StringIO(z.read(root + "results/register.csv").decode("utf-8-sig"))
    register = [{k: parse(v) for k, v in row.items()} for row in csv.DictReader(data)]
    require([r["seed"] for r in register] == active, "wrong archived selection")
    for row in register:
        seed = row["seed"]
        rec = meta["records"][str(seed)]
        source = root + f"seed{seed}/"
        obj = {}
        for name in ("setup", "status", "score", "replay", "storage", "boundary"):
            data = z.read(source + name + ".json")
            require(
                hashlib.sha256(data).hexdigest() == rec["sources"][name + ".json"]["sha256"],
                "bad development file",
            )
            obj[name] = json.loads(data)
        setup, status, score, rep, store, boundary = obj.values()
        require(
            not rec["counted"]
            and not row["counted"]
            and setup["plant"]["seed"] == seed
            and setup["sha256"] == version["sha256"]
            and score["status"] == status
            and score["complete"] == rec["complete"] == row["complete"]
            and row["assembly"] == score["assembly"]
            and row["motion"] == status["motion"]
            and row["step"] == status["operations"]
            and rep["valid"]
            and rep["wire"] == boundary["controller"] == boundary["plant"]
            and rep["frames"] == rep["compared_marker_frames"] == store["frames"] == row["measurements"]
            and rep["markers_f64_sha256"] == store["digest"],
            "unverified partial revision",
        )
        if row["complete"]:
            continue
        if root == "coverage_development/":
            raw = z.read(source + "events.jsonl")
            require(
                hashlib.sha256(raw).hexdigest() == rec["sources"]["events.jsonl"]["sha256"],
                "invalid coverage history",
            )
            events = [x for x in map(json.loads, raw.splitlines()) if x["event"] == "probe"]
            empty = [i for i, n in enumerate(status["collected"]) if not n]
            row.update(empty_cells=[i + 1 for i in empty], held=status["last_decision"]["held"])
            if row["phase"] == "design" and len(empty) == 1:
                target = [x for x in events if x["action"]["cell"] == empty[0]]
                row.update(
                    site_probes=len(target),
                    global_count=sum(x["decision"]["scope"] == "global" for x in target),
                    held_probes=sum(x["decision"]["held"] == row["held"] for x in target),
                    solids=sum(x["kind"] == "plane" for x in target),
                    blocked=sum(x["kind"] == "obstructed_descent" for x in target),
                    site_alerts=sum(x["withdrawal"]["alert"] for x in target),
                    site_starts=sum(len(x["free"]) >= 4 for x in target),
                    site_points=sum(x["added"] for x in target),
                )
                require(not row["site_points"], "empty site already mapped")
        with np.load(io.BytesIO(z.read(source + "terminal.npz"))) as t:
            phase = t["phases"][t["phase"]]
            require(
                rec["first_frame"] + len(phase) == row["measurements"]
                and t["stamp"][-1] == row["last_s"]
                and phase[-1] == row["last_phase"]
                and np.isclose(np.linalg.norm(t["force"][-1]), row["last_norm_N"], atol=1e-9, rtol=0),
                "development terminal sample mismatch",
            )
            if row["motion"] == "UNLOAD":
                last = np.flatnonzero(phase != "UNLOAD")[-1]
                row["prior_phase"] = phase[last]
                require(len(phase) - last - 1 == row["unload_ticks"], "development unload count")
                cmd = t["q_goal"][last:]
                row["max_unload_target_step_mm"] = max(
                    [0.0, *(np.linalg.norm(fk(q)[0] - fk(cmd[0])[0]) for q in cmd[1:])]
                )
                if phase[last] == "N4":
                    n = np.flatnonzero(phase == "N3")[-1]
                    a = np.flatnonzero(phase[:n] != "N3")[-1] + 1
                    q = t["q_goal"]
                    d = (fk(q[n])[0] - fk(q[a])[0])[:2]
                    ix = slice(n - 2, n + 1)
                    _, reserve = preload_geometry(
                        CAT[t["kind"][n]], t["p"][ix], t["R"][ix], t["force"][ix], status["plane"], d
                    )
                    row["local_reserve_mm"] = reserve.min()
                    row["n4_ticks"] = last - n
    return register, meta


def coverage_prefix(root, z, rows):
    """Compare closed events only. No policy re-execution or continuation of an old trajectory."""
    for r in rows:
        if not (r.get("site_probes") and r["phase"] == "design"):
            continue
        folder = f"seed{r['seed']}"
        old = z.read(f"coverage_development/{folder}/events.jsonl").splitlines()
        current = (root / folder / "events.jsonl").read_bytes().splitlines()
        prefix = next(
            (i for i, (x, y) in enumerate(zip(old, current)) if x != y), min(len(old), len(current))
        )
        finer = [
            x
            for x in map(json.loads, current)
            if x["event"] == "probe" and x["decision"].get("global_design", {}).get("after_exhaustion")
        ]
        starts = [x for x in finer if len(x["free"]) >= 4]
        r.update(
            old_closed_events=len(old),
            unchanged_prefix=prefix,
            next_fine_step=finer[0]["decision"]["step"] if finer else None,
            first_fine_start=starts[0]["decision"]["step"] if starts else None,
            fine_steps=len(finer),
            fine_admissions=sum(x["added"] for x in finer),
        )


def main(root, out):
    current = load(root / "protocol.json")
    require(
        current["sha256"] == hashes() and current["environment_seeds"] == list(SEEDS), "not current build"
    )
    history = root / "lineage.zip"
    with zipfile.ZipFile(history) as z:
        require(z.testzip() is None, "archive CRC")
        meta = json.loads(z.read("index.json"))
        require(meta["formal_data"] is False, "wrong provenance")
        previous = json.loads(z.read("prior/protocol.json"))
        dev = json.loads(z.read("reference_stop/protocol.json"))
        pivot = json.loads(z.read("pivot_stop/protocol.json"))
        partial = json.loads(z.read("flank_development/protocol.json"))
        rounded = json.loads(z.read("coverage_development/protocol.json"))
        for p in (previous, dev, pivot, partial, rounded):
            require(
                all(p[k] == v for k, v in current.items() if k not in ("sha256", "frozen_utc")),
                "protocol mismatch",
            )
            for k in (
                "blind/policy.py",
                "tools/evaluate.py",
                "tools/replay_physics.py",
                "sim/scene.py",
                "sim/gel.py",
            ):
                require(current["sha256"][k] == p["sha256"][k], f"{k} changed")
        for src, dst, prefix in (
            (dev, pivot, "reference_stop/"),
            (pivot, partial, "pivot_stop/"),
            (partial, rounded, "flank_development/"),
            (rounded, current, "coverage_development/"),
        ):
            for k in changes(src, dst):
                require(
                    hashlib.sha256(z.read(prefix + k)).hexdigest() == src["sha256"][k],
                    "missing prior source",
                )
        flank, passed, protocol = before_flank(z, pivot)
        register, subset = partial_register(z, partial, "flank_development/")
        coverage, blocked = partial_register(z, rounded, "coverage_development/")
        coverage_prefix(root, z, coverage)

        def previous_csv(name):
            buf = io.StringIO(z.read("prior/" + name + ".csv").decode("utf-8-sig"))
            return [{k: parse(v) for k, v in row.items()} for row in csv.DictReader(buf)]

        problems = previous_csv("failure_paths")
        errors = {r["seed"]: r["error"] for r in previous_csv("failures")}
        for x in problems:
            x.update(error=errors[x["seed"]], counted=False)
        readings = previous_csv("inliers")
        evidence = [stage_stop(z, seed, record, dev) for seed, record in meta["development"].items()]
    require(
        [x["seed"] for x in problems] == sorted(errors) == [x["seed"] for x in evidence],
        "prior register inconsistent",
    )
    results = dict(
        previous_frozen_utc=previous["frozen_utc"],
        previous_package_sha256=meta["prior_package"],
        development_frozen_utc=dev["frozen_utc"],
        pre_flank_frozen_utc=pivot["frozen_utc"],
        pre_flank_protocol_sha256=protocol,
        pre_flank_completed=passed,
        pre_flank_n=len(SEEDS),
        pre_flank_withdrawal_stops=[r["seed"] for r in flank],
        partial_frozen_utc=partial["frozen_utc"],
        partial_protocol_sha256=subset["protocol_sha256"],
        partial_started=[r["seed"] for r in register],
        partial_not_started=subset["not_started"],
        partial_stops=[r["seed"] for r in register if not r["complete"]],
        coverage_frozen_utc=rounded["frozen_utc"],
        coverage_protocol_sha256=blocked["protocol_sha256"],
        coverage_started=[r["seed"] for r in coverage],
        coverage_not_started=blocked["not_started"],
        coverage_stops=[r["seed"] for r in coverage if not r["complete"]],
        official_frozen_utc=current["frozen_utc"],
        history_zip_sha256=digest(history),
        official_protocol_sha256=digest(root / "protocol.json"),
        archived_stops=sorted(errors),
        included_development_runs=0,
        development_stops=len(evidence),
        prior_changes=changes(previous, current),
        renewal_changes=changes(dev, pivot),
        flank_changes=changes(pivot, partial),
        round_probe_changes=changes(partial, rounded),
        subdivision_changes=changes(rounded, current),
        high_level_sha256=current["sha256"]["blind/policy.py"],
        scoring_sha256=current["sha256"]["tools/evaluate.py"],
        replay_sha256=current["sha256"]["tools/replay_physics.py"],
    )
    out.mkdir(exist_ok=True, parents=True)
    save_json(out / "recovery.json", results)
    save_csv(out / "recovery.csv", evidence)
    save_csv(out / "pivot_stops.csv", flank)
    save_csv(out / "partial_development.csv", register)
    save_csv(out / "coverage_development.csv", coverage)
    save_csv(out / "historical_stops.csv", problems)
    save_csv(out / "historical_inliers.csv", readings)
    print(
        "archive only",
        results["archived_stops"],
        "excluded development stops",
        len(evidence),
        "changed",
        results["renewal_changes"],
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--out", type=Path, default=Path("results"))
    args = cli.parse_args()
    main(args.root, args.out)
