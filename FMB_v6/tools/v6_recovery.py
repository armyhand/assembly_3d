"""Summarize the existing release on the same roster, without re-running it.

Only aggregate historical evidence is retained. The current score comes
exclusively from v6_results. This code never starts a controller or physics.
"""

import argparse
import ast
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np

from tools.journal import save_json
from tools.v6_evidence import rows
from tools.v6_results import SEEDS, digest, hashes, load, require, save_csv, stats


def indicators(p):
    return dict(
        probes=len(p),
        physical_n1=sum(1 + v["renewals"] for v in p),
        scans=sum(v["scan"] for v in p),
        pivots=sum(v["n4_frames"] > 0 for v in p),
        candidates=sum(v["accepted"] for v in p),
        kept=sum(v["added"] for v in p),
        flank_checks=sum(v["flank_checked"] for v in p),
        flank_vetoes=sum(v["flank_veto"] for v in p),
        alerts=sum(v["alert"] for v in p),
        outcomes=Counter(v["limit_reason"] if v["alert"] else v["reason"] for v in p),
    )


def aggregate(results):
    b = rows(results / "boards.csv")
    p = rows(results / "probe_guards.csv")
    require([v["seed"] for v in b] == list(SEEDS), "wrong roster")
    require(len(p) == len({(v["seed"], v["step"]) for v in p}), "duplicate action")
    by_seed = {}
    for r in b:
        seed = r["seed"]
        g = [x for x in p if x["seed"] == seed]
        tab = indicators(g)
        require(
            (tab["probes"], tab["kept"], tab["alerts"]) == (r["probes"], r["retained"], r["alert_count"]),
            "board mismatch",
        )
        by_seed[str(seed)] = dict(
            complete=r["complete"],
            strict=r["strict"],
            elapsed_s=r["elapsed_s"],
            global_probes=r["global_probes"],
            local_probes=r["local_probes"],
            after_first=r["after_first"],
            after_added=r["after_added"],
            probes_trible=sum(x["tool"] == "trible" for x in g),
            kept_trible=sum(x["tool"] == "trible" and x["added"] for x in g),
            **{k: v for k, v in tab.items() if k != "outcomes"},
        )
    return dict(
        counts=indicators(p),
        by_seed=by_seed,
        by_tool={k: indicators([x for x in p if x["tool"] == k]) for k in sorted({x["tool"] for x in p})},
        elapsed_s=sum(v["elapsed_s"] for v in b),
        elapsed_stats=stats(v["elapsed_s"] for v in b),
        probe_stats=stats(v["probes"] for v in b),
        complete=sum(v["complete"] for v in b),
        strict=sum(v["strict"] for v in b),
    )


def ast_digest(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))

    def fingerprint(node):
        return hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()

    return {
        f"{parent}.{item.name}": fingerprint(item)
        for parent, items in [("module", tree.body)]
        + [(s.name, s.body) for s in tree.body if isinstance(s, ast.ClassDef)]
        for item in items
        if isinstance(item, ast.FunctionDef)
        and (parent, item.name) in [("module", "arbitration"), ("Policy", "next")]
    }


def compress_prior(source, destination):
    """One-time consolidation from previously published tables before disposal."""
    prior = load(source / "protocol.json")
    require(
        digest(source / "protocol.json") == load(source / "environment.json")["protocol_sha256"],
        "prior protocol",
    )
    old = aggregate(source)
    old.update(
        frozen_utc=prior["frozen_utc"],
        counted_in_current_score=False,
        source="previously published summary tables",
        source_sha256={k: digest(source / k) for k in ["protocol.json", "boards.csv", "probe_guards.csv"]},
        physics_and_scoring={
            k: v
            for k, v in prior["sha256"].items()
            if k.startswith(("sim/", "assets/", "configs/", "tools/"))
        },
        arbitration_ast=ast_digest(source.parent / "blind/policy.py"),
        prior_settings={k: v for k, v in prior.items() if k not in ("sha256", "frozen_utc")},
    )
    save_json(destination, old)


def metrics(old, new, key, label):
    def ratio(a, b):
        return a / b if b else None

    result = {key: label}
    for field in old:
        if field == "outcomes":
            continue
        result["old_" + field] = old[field]
        result["current_" + field] = new[field]
    result.update(
        saved=old["probes"] - new["probes"],
        fraction_saved=ratio(old["probes"] - new["probes"], old["probes"]),
        old_per_point=ratio(old["probes"], old["kept"]),
        current_per_point=ratio(new["probes"], new["kept"]),
    )
    return result


def main(root, out, history):
    protocol = load(root / "protocol.json")
    old = load(history)
    now = aggregate(out)
    require(hashes() == protocol["sha256"], "current source mismatch")
    require(all(v == protocol[k] for k, v in old["prior_settings"].items()), "roster/settings differ")
    require(
        all(v == protocol["sha256"][k] for k, v in old["physics_and_scoring"].items()),
        "different plant or scoring",
    )
    arb = ast_digest(Path(__file__).resolve().parents[1] / "blind/policy.py")
    require(len(arb) == 2 and arb == old["arbitration_ast"], "v6 arbitration changed")
    a, b = old["counts"], now["counts"]
    paired = [metrics(old["by_seed"][str(i)], now["by_seed"][str(i)], "seed", i) for i in SEEDS]
    by_tool = [
        metrics(old["by_tool"][i], now["by_tool"].get(i, indicators([])), "tool", i) for i in old["by_tool"]
    ]
    require(
        sum(v["saved"] for v in by_tool) == sum(v["saved"] for v in paired) == a["probes"] - b["probes"],
        "savings mismatch",
    )
    require(b["kept"] > 0 and b["probes"] > 0, "empty experiment")
    closed = [v for v in paired if v["old_complete"] and v["current_complete"]]

    def subset(group):
        counts = {
            f"{period}_{field}": sum(r[f"{period}_{field}"] for r in group)
            for period in ("old", "current")
            for field in ("probes", "kept", "physical_n1")
        }
        return dict(
            n=len(group),
            **counts,
            reduced=sum(r["saved"] > 0 for r in group),
            equal=sum(r["saved"] == 0 for r in group),
            increased=[r["seed"] for r in group if r["saved"] < 0],
            fraction_saved=1 - counts["current_probes"] / counts["old_probes"] if group else None,
            median_fraction_saved=np.median([r["fraction_saved"] for r in group]) if group else None,
            simulated_time_saved=1
            - sum(r["current_elapsed_s"] for r in group) / sum(r["old_elapsed_s"] for r in group)
            if group
            else None,
        )

    summary = dict(
        previous=old["frozen_utc"],
        current=protocol["frozen_utc"],
        prior_aggregate_sha256=digest(history),
        new_protocol_sha256=digest(root / "protocol.json"),
        current_summary=now,
        old_counts=a,
        new_counts=b,
        paired=subset(paired),
        both_complete=subset(closed),
        per_point_before=a["probes"] / a["kept"],
        per_point_after=b["probes"] / b["kept"],
        per_point_saving=1 - b["probes"] * a["kept"] / (a["probes"] * b["kept"]),
        n1_saving=1 - b["physical_n1"] / a["physical_n1"],
        arbitration_ast=arb,
        same_plant_and_scoring=True,
        added_seeds=[],
        previous_runs_included=0,
    )
    save_json(out / "recovery.json", summary)
    save_csv(out / "recovery.csv", paired)
    save_csv(out / "recovery_tools.csv", by_tool)
    print("paired previous publication vs current", summary["paired"], summary["both_complete"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--history", type=Path, default=Path("results/previous_summary.json"))
    args = parser.parse_args()
    main(args.root, args.out, args.history)
