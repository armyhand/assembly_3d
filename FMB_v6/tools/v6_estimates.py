"""Match contact-node output to a completed run using event numbers, after estimation.

This is a measurement reader consistency record, never another policy run.
It does not load a physical audit, estimated forces, or target poses.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from tools.journal import save_json


def compare(run, file):
    result = json.loads(file.read_text(encoding="utf-8"))
    events = list(map(json.loads, (run / "events.jsonl").read_text(encoding="utf-8").splitlines()))
    rows = {e["num"]: e for e in events if e["event"] == "probe"}
    outputs = {int(e["session"]): e for e in result["episodes"]}
    if len(outputs) != len(result["episodes"]) or set(outputs) - set(rows):
        raise ValueError("bad or duplicate segment id")
    delta = []
    activity = []
    for grip in result["grasps"]:
        k = grip["kind"]
        offer = [
            i
            for i, r in rows.items()
            if r["decision"]["held"] == k
            and r["action"]["cell"] >= 0
            and r["result"]["accepted"]
            and r["result"]["model"] == "point"
            and r["result"]["rank"] == 3
        ]
        replay = [i for i, z in outputs.items() if z["kind"] == k and z["write_rim_point"]]
        both = sorted(set(offer) & set(replay))
        errors = [
            np.linalg.norm(np.array(outputs[i]["point_mm"]) - rows[i]["result"]["point"]) for i in both
        ]
        delta.extend(errors)
        activity.append(
            dict(
                kind=k,
                tool=grip["tool"],
                qualified=grip["qualified"],
                n4=sum(x["kind"] == k and x["stage"] == "N4" for x in outputs.values()),
                from_controller=len(offer),
                from_reader=len(replay),
                common=len(both),
                added=sum(r["added"] and r["decision"]["held"] == k for r in rows.values()),
                controller_only=sorted(set(offer) - set(replay)),
                reader_only=sorted(set(replay) - set(offer)),
                maximum_difference_mm=max(errors, default=None),
                height_check=grip["checks"],
            )
        )
    return dict(
        record=run.name,
        method=result["method"],
        precision=result["raw_type"],
        frames=result["frames"],
        n2=result["n2"],
        n4=result["n4"],
        measured_height_mm=result["measured_height_mm"],
        tool_changes=max(0, len(activity) - 1),
        from_controller=sum(z["from_controller"] for z in activity),
        from_reader=result["committed"],
        common=len(delta),
        maximum_difference_mm=max(delta, default=None),
        by_grasp=activity,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("estimates", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    save_json(a.out, compare(a.run, a.estimates))
