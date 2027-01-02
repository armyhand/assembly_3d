"""Read upstream Force_data_stream_*.npz files without a robot or ROS master.

Only tool kinematics, the six Tac3D clouds and time are consumed. N is read for
inspection only. A sidecar explicitly identifies free-space tare and pivot intervals.
No stored resultant, ground truth, old solver point, or board model is loaded.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ros2.pose_planning_node_realtime_contact_line_v2 import METHODS, Estimator
from ros2.tac3d import Calibration, InvalidTactile, TactileClouds, require
from tools.journal import save_json

CLOUDS = ("Position", "Displacement", "Fordis")


def files(path):
    p = Path(path)
    arr = list(p.glob("Force_data_stream_*.npz")) if p.is_dir() else [p]
    if not arr or not all(a.is_file() for a in arr):
        raise FileNotFoundError("No stream chunks")
    if len(arr) > 1:
        arr.sort(key=lambda a: int(a.stem.rsplit("_", 1)[1]))
        idx = [int(a.stem.rsplit("_", 1)[1]) for a in arr]
        require(np.all(np.diff(idx) == 1), "noncontiguous upstream file sequence")
    return arr


def inspect(path):
    rows = []
    stages = []
    times = []
    for p in files(path):
        with np.load(p, allow_pickle=False) as t:
            tt = t["Time"].reshape(-1)
            n = t["N"].reshape(-1) if "N" in t else np.full(len(tt), -1)
            require(len(tt) == len(n), "stage and sample lengths differ")
            rows.append(dict(file=p.name, frames=len(tt)))
            times.extend(tt)
            stages.extend(n)
    require(len(times) > 0, "empty stream")
    dt = np.diff(times)
    cuts = np.r_[0, np.flatnonzero(np.diff(stages) != 0) + 1, len(stages)]
    segments = [
        dict(
            stage=int(stages[i]),
            start=int(i),
            stop=int(j),
            first_s=float(times[i]),
            last_s=float(times[j - 1]),
        )
        for i, j in zip(cuts[:-1], cuts[1:])
    ]
    return dict(
        chunks=rows,
        frames=len(times),
        gaps_over_55ms=int((dt > 0.055).sum()),
        bad_times=int((~np.isfinite(dt) | (dt <= 0.0)).sum()),
        spans=segments,
    )


def frames(path, count):
    last = None
    for p in files(path):
        with np.load(p, allow_pickle=False) as s:
            ts = s["Time"].reshape(-1)
            positions = s["Pose"]
            quats = s["Quat"]
            require(positions.shape == (len(ts), 3) and quats.shape == (len(ts), 4), "stream pose shape")
            pairs = []
            for k in CLOUDS:
                x = np.stack([s[k + suffix] for suffix in ("_left", "_right")], axis=1)
                require(x.shape == (len(ts), 2, count, 3), f"bad {k} cloud array")
                pairs.append(x)
            for j, t in enumerate(ts):
                require(np.isfinite(t) and (last is None or t > last), "non-increasing stream timestamp")
                require(np.isfinite(positions[j]).all(), "invalid tool position")
                require(abs(np.linalg.norm(quats[j]) - 1.0) < 0.003, "invalid xyzw quaternion")
                last = t
                yield TactileClouds(
                    float(t),
                    positions[j] * 1000.0,
                    Rotation.from_quat(quats[j]).as_matrix(),
                    *(x[j] for x in pairs),
                )


def replay(
    path, cal, commands, method="whitened", verify_unload=False, defer_fit=False, require_level=False
):
    """Use global zero-based half-open spans. Commands execute before sample i."""
    require(len(commands) > 0, "empty segment plan")
    banks = {}
    prev = -1
    for cmd in commands:
        pos = cmd["before_frame"]
        require(type(pos) is int and pos >= 0 and pos >= prev, "bad command order")
        banks.setdefault(pos, []).append({k: v for k, v in cmd.items() if k != "before_frame"})
        prev = pos
    if any(cmd.get("op") == "commit" for cmd in commands) and not (
        verify_unload or defer_fit or require_level or method == "gravity"
    ):
        raise ValueError("withdrawal plan requires --verify-unload")
    est = Estimator(cal, method, verify_unload, defer_fit, require_level)
    tape = iter(frames(path, cal.n))
    events = []

    def log(i, msg):
        if msg is not None and msg["status"] != "preview":
            events.append(dict(before_frame=i, **msg))

    index = consumed = 0
    try:
        for index in range(prev + 1):
            invalid = False
            for cmd in banks.get(index, []):
                notice = est.command(cmd)
                log(index, notice)
                if notice["status"] == "invalid" and cmd["op"] != "cancel":
                    invalid = True
                    break
            if invalid or index == prev:
                break
            reading = next(tape, None)
            require(reading is not None, "plan exceeds supplied samples")
            consumed += 1
            m = est.observe(reading)
            log(index, m)
            if m and m["status"] == "invalid":
                break
        if est.pending is not None:
            log(index, est.abort("end_before_commit"))
        if est.seg is not None:
            log(index, est.abort("end_before_finish"))
        if est.calibration_sequence and est.calibration_sequence.collecting:
            log(index, est.abort("unfinished_reference"))
    except (InvalidTactile, ValueError, KeyError, TypeError, np.linalg.LinAlgError) as exc:
        log(index, est.abort(str(exc)))
    finally:
        tape.close()
    return dict(
        offline=True,
        method=method,
        calibration_confirmed=cal.confirmed,
        samples_read=consumed,
        final_count=sum(e["status"] == "final" for e in events),
        accepted_points=sum(bool(e.get("write_rim_point")) for e in events),
        events=events,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--inspect", action="store_true")
    p.add_argument("--calibration", type=Path)
    p.add_argument("--method", choices=METHODS, default="whitened")
    p.add_argument("--plan", type=Path)
    p.add_argument("--verify-unload", action="store_true")
    p.add_argument(
        "--require-level", action="store_true", help="require three qualified N2 supports before N4"
    )
    p.add_argument("--defer-fit", action="store_true", help="solve N2/N4 only after clear and commit")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.inspect:
        r = inspect(a.source)
    else:
        if a.calibration is None or a.plan is None:
            p.error("replay requires --calibration and --plan")
        cal = Calibration.load(a.calibration)
        cmd = json.loads(a.plan.read_text())["commands"]
        r = replay(a.source, cal, cmd, a.method, a.verify_unload, a.defer_fit, a.require_level)
    if a.out:
        save_json(a.out, r)
    else:
        print(json.dumps(r, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
