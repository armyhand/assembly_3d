"""Optional one-way observer for a single interactive v6 run on Linux.

The child runs tools.v6_run.main. Only the plant can write to the display
pipe. The isolated policy inherits only the existing wire.py socket.
"""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile

import numpy as np


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent / "FMB_v6"
# t [s], 7 angles [rad] + 2 slides [m], 9 poses [m, xyzw].
COUNT = 1 + 9 + 9 * 7
PACKET = COUNT * 8


class DisplayObserver:
    def __init__(self, fd):
        self.fd = fd
        os.set_blocking(fd, False)
        if PACKET > os.fpathconf(fd, "PC_PIPE_BUF"):
            raise RuntimeError("Display record must fit an atomic pipe write")

    def record(self, env, command, frame):
        packet = np.empty(COUNT, dtype="<f8")
        packet[0] = frame.stamp
        packet[1:10] = env.arm.get_dof_positions()[0]
        packet[10:] = env.pegs.get_transforms().reshape(-1)
        try:
            os.write(self.fd, packet.tobytes())
        except BlockingIOError:
            # A busy viewer must never stall sensor delivery or change dt.
            pass


def physics_child():
    fd = int(sys.argv.pop(1))
    sys.path.insert(0, str(PROJECT))
    from tools import v6_run

    original = v6_run.isolated
    observer = DisplayObserver(fd)

    def observed(exchange, out, settings, sha):
        plant = exchange.__self__
        if plant.observer is not None:
            raise RuntimeError("Another plant observer is already active")
        observer.record(plant, None, plant.pending)
        plant.observer = observer
        try:
            return original(exchange, out, settings, sha)
        finally:
            plant.observer = None

    # Only this child interpreter sees this hook. The files on disk and the
    # guarded controller subprocess are unchanged.
    v6_run.isolated = observed
    return v6_run.main()


class Live:
    def __init__(self, seed, clean_env):
        self.seed = seed
        self.env = clean_env
        self.proc = None
        self.data = bytearray()
        self.message = "Starting the v6 physics process ..."
        self.done = False

    def __enter__(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="fmb-view-")
        self.folder = Path(self.tmp.name) / f"seed{self.seed}"
        self.reader, writer = os.pipe2(os.O_NONBLOCK | os.O_CLOEXEC)
        try:
            env = dict(self.env, TMPDIR=self.tmp.name, CUDA_VISIBLE_DEVICES="")
            self.proc = subprocess.Popen(
                [sys.executable, "-B", "-u", str(Path(__file__).resolve()), str(writer),
                 "--seed", str(self.seed), "--out", str(self.folder)],
                env=env, cwd=PROJECT, pass_fds=(writer,), start_new_session=True,
            )
        except BaseException:
            os.close(self.reader)
            self.tmp.cleanup()
            raise
        finally:
            os.close(writer)
        return self

    def latest(self):
        if self.done:
            return None
        eof = False
        while True:
            try:
                data = os.read(self.reader, 65536)
            except BlockingIOError:
                break
            if not data:
                eof = True
                break
            self.data.extend(data)
        packet = None
        n = len(self.data) // PACKET
        if n:
            buf = self.data[(n - 1) * PACKET : n * PACKET]
            del self.data[: n * PACKET]
            frame = np.frombuffer(buf, dtype="<f8")
            packet = frame[0], frame[1:10], frame[10:].reshape(9, 7)
            self.message = "Live  |  One-way display"
        if eof and self.proc.poll() is not None:
            status = self.folder / "status.json"
            self.done = True
            if status.exists():
                result = json.loads(status.read_text(encoding="utf-8"))
                ok = result.get("complete") and not result.get("error")
                self.message = "Controller finished  |  No scoring" if ok else "Controller stopped  |  See terminal"
            else:
                self.message = f"Worker exited ({self.proc.returncode})  |  See terminal"
            print("[FMB]", self.message, flush=True)
        return packet

    def __exit__(self, *exc):
        try:
            if self.proc.poll() is None:
                # The guarded controller is a member of this dedicated group.
                try:
                    os.killpg(self.proc.pid, signal.SIGTERM)
                    self.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                    self.proc.wait()
                except ProcessLookupError:
                    self.proc.wait()
        finally:
            os.close(self.reader)
            self.tmp.cleanup()


if __name__ == "__main__":
    raise SystemExit(physics_child())
