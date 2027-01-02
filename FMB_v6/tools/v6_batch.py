"""One fixed sequence of twenty closed-loop boards, no alternate experimental arms."""

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from tools.journal import save_json
from tools.v6_run import LABEL, SEEDS, SETTINGS, hashes


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read(file):
    return json.loads(file.read_text())


def freeze(root):
    root.mkdir(exist_ok=True, parents=True)
    f = root / "protocol.json"
    fields = dict(
        profile=LABEL,
        environment_seeds=list(SEEDS),
        controller=SETTINGS,
        hz=1000,
        feedback_hz=50,
        fixed_horizontal=True,
        continuous_retention=True,
        independent_replay=True,
        successful="tools.evaluate.Scoring.score.complete with no rigid housing or pin-pin contact reports",
        strict="complete, all shoulder gaps < 0.06 mm and all declared entries pass full projection and depth > 1.65 mm",
        max_per_tool=22,
        sha256=hashes(),
    )
    if f.exists():
        data = read(f)
        data.pop("frozen_utc")
        if data != fields:
            raise RuntimeError("source, roster or scoring definition changed")
    else:
        save_json(f, dict(frozen_utc=now(), **fields))


def task(root, seed):
    d = root / f"seed{seed:02d}"

    def run(stage, cmd):
        path = root / f"{d.name}.{stage}.log"
        start = time.monotonic()
        print(now(), d.name, stage, "start", flush=True)
        with path.open("x") as out:
            print(now(), cmd, file=out, flush=True)
            result = subprocess.run(
                [sys.executable, "-u", "-m", *map(str, cmd)], stdout=out, stderr=subprocess.STDOUT
            )
            print(now(), "exit", result.returncode, "seconds", time.monotonic() - start, file=out)
        print(now(), d.name, stage, "end", result.returncode, flush=True)
        return result.returncode

    if not d.exists():
        code = run("control", ["tools.v6_run", "--seed", seed, "--out", d])
        if code not in (0, 1) or not (d / "status.json").is_file():
            raise RuntimeError(f"{seed}: unclosed controller, inspect log")
    if not (d / "status.json").is_file():
        raise RuntimeError(f"{seed}: incomplete run. Never overwrite")
    setup = read(d / "setup.json")
    if setup["plant"]["seed"] != seed or setup["sha256"] != read(root / "protocol.json")["sha256"]:
        raise RuntimeError(f"{seed}: unmatched build")
    status = read(d / "status.json")
    if "error" in status:
        print(now(), d.name, "stop", status["error"].strip().splitlines()[-1], flush=True)
    if not (d / "replay.json").is_file():
        if run("replay", ["tools.replay_physics", d, "--save-f64"]):
            raise RuntimeError(f"{seed}: replay interrupted")
    replay = read(d / "replay.json")
    if not (replay["valid"] and replay["frames"] == replay["compared_marker_frames"]):
        raise RuntimeError(f"{seed}: invalid transcript")
    if not (d / "score.json").exists():
        if run("score", ["tools.evaluate", d]):
            raise RuntimeError(f"{seed}: cannot score")
    score = read(d / "score.json")
    print(now(), d.name, "SCORE", score["complete"], score["assembly"], flush=True)
    if not (d / "markers_digital.npz").exists():
        if run("pack", ["tools.digital_archive", "pack", d]):
            raise RuntimeError(f"{seed}: packing failed")
    # pack() compares all original binary64 bytes and all saved float32 samples
    # before its atomic rename. Never discard an unverified acquisition.
    if (d / "markers_digital.npz").is_file() and (d / "markers_digital.npz").stat().st_size > 0:
        certificate = d / "storage.json"
        if not certificate.exists():
            from tools.digital_archive import check
            from tools.guarded_run import digest

            check(d)
            save_json(
                certificate,
                dict(
                    checked_utc=now(),
                    digest=replay["markers_f64_sha256"],
                    frames=replay["frames"],
                    tapes={
                        k: dict(bytes=(d / k).stat().st_size, sha256=digest(d / k))
                        for k in ("markers.npz", "markers_f64.npz", "markers_digital.npz")
                    },
                ),
            )
        if read(certificate)["digest"] == replay["markers_f64_sha256"]:
            for k in ("markers.npz", "markers_f64.npz"):
                (d / k).unlink(missing_ok=True)
    return seed, score["complete"]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path)
    cli.add_argument("--workers", type=int, default=3, choices=range(1, 11))
    cli.add_argument("--select", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    a = cli.parse_args()
    root = a.root.resolve()
    if len(set(a.select)) != len(a.select):
        cli.error("duplicate seed")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    freeze(root)
    errors = []
    with concurrent.futures.ThreadPoolExecutor(a.workers) as pool:
        jobs = {pool.submit(task, root, seed): seed for seed in a.select}
        for f in concurrent.futures.as_completed(jobs):
            try:
                print(now(), f.result(), flush=True)
            except Exception as err:
                print(now(), jobs[f], "ERROR", repr(err), flush=True)
                errors.append(jobs[f])
    if errors:
        raise SystemExit(f"Unresolved records {errors}")


if __name__ == "__main__":
    main()
