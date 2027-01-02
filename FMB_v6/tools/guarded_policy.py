"""Isolated full-board controller. No initial maps or single-part interface."""

import json
import socket
import sys
import time
import traceback
from pathlib import Path

import numpy as np


def main():
    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root))
    import journal
    import wire
    from isolated_policy import install_logger

    from blind import mission
    from profiles import guarded

    settings = json.loads((root / "policy.json").read_text())
    if set(settings) != {"budget", "policy_seed", "raw"}:
        raise ValueError("unexpected setting")
    guarded.install()
    install_logger()
    out = root / "capture"
    out.mkdir()
    log = journal.Journal(out, settings["raw"])
    channel = socket.socket(fileno=int(sys.argv[1]))
    hashes = wire.Digest()
    times = []
    received = None

    def exchange(goal):
        nonlocal received
        cmd = wire.command_bytes(goal)
        now = time.perf_counter_ns()
        times.append((now - received) / 1e6 if received is not None else np.nan)
        channel.sendall(cmd)
        raw = wire.receive(channel, wire.FRAME_BYTES)
        received = time.perf_counter_ns()
        hashes.add(cmd, raw)
        return wire.frame_from(raw)

    status = {}
    work = None
    try:
        work = mission.Mission(exchange, log, settings["policy_seed"], settings["budget"])
        work.run()
    except Exception:
        status["error"] = traceback.format_exc()
        print(status["error"], flush=True)
    finally:
        channel.close()
        if work is not None:
            status.update(work.info())
        if len(times) != len(log.frames):
            raise ValueError("missing frame at controller boundary")
        log.close()
        forbidden = {"omni", "isaacsim", "isaaclab", "pxr", "sim", "rclpy", "tools", "cv2"}
        bad = sorted({m.split(".")[0] for m in sys.modules} & forbidden)
        if bad:
            raise RuntimeError(f"unexpected simulation or camera dependencies {bad}")
        np.savez_compressed(out / "compute_time.npz", controller_ms=np.asarray(times))
        journal.save_json(out / "boundary.json", dict(controller=hashes.values(), unexpected_modules=bad))
        journal.save_json(out / "status.json", status)
    return 0


if __name__ == "__main__":
    sys.exit(main())
