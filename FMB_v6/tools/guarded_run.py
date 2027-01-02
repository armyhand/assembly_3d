"""Socket transport and source whitelist for the sole v6 controller."""

import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]


def files():
    names = {}
    for pat in (
        "blind/*.py",
        "profiles/*.py",
        "assets/iiwa14/collision/link_*.stl",
        "assets/catalogue.npz",
        "assets/iiwa14/model.json",
    ):
        for path in BASE.glob(pat):
            key = str(path.relative_to(BASE))
            names[key] = key
    names.update(
        {
            "tools/guarded_policy.py": "guarded_core.py",
            "tools/v6_policy.py": "guarded_policy.py",
            "tools/preflight_policy.py": "prepare.py",
            "tools/isolated_policy.py": "isolated_policy.py",
            "tools/journal.py": "journal.py",
            "tools/wire.py": "wire.py",
        }
    )
    return dict(sorted(names.items()))


def digest(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def isolated(exchange, out, settings, sha):
    from tools.journal import save_json
    from tools.wire import serve

    with tempfile.TemporaryDirectory(prefix="fmb-guarded-") as name:
        p = Path(name)
        for original, relative in files().items():
            dst = p / relative
            dst.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(BASE / original, dst)
            if digest(dst) != sha[original]:
                raise RuntimeError(f"changed controller source {original}")
        save_json(p / "policy.json", settings)
        env = dict(
            PATH=os.defpath,
            LANG="C.UTF-8",
            HOME=name,
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            NUMEXPR_NUM_THREADS="1",
        )
        a, b = socket.socketpair()
        with a, b:
            fd = b.fileno()
            with subprocess.Popen(
                [sys.executable, "-I", "-B", "-u", "guarded_policy.py", str(fd)],
                pass_fds=(fd,),
                env=env,
                cwd=p,
            ) as client:
                b.close()
                try:
                    transport = serve(a, exchange)
                finally:
                    a.close()
                result = client.wait()
        if result:
            raise RuntimeError(f"controller process exited unexpectedly ({result})")
        capture = p / "capture"
        info = json.loads((capture / "boundary.json").read_text())
        if not transport["ticks"] or info["controller"] != transport or info["unexpected_modules"]:
            raise RuntimeError("wire transcript or import mismatch")
        for j in ["telemetry.npz", "events.jsonl", "markers.npz", "compute_time.npz"]:
            if j != "markers.npz" or (capture / j).is_file():
                shutil.move(str(capture / j), out / j)
        info.update(
            plant=transport,
            controller_files=files(),
            settings=settings,
            measurements=["stamp_s", "q_rad[7]", "aperture_mm[2]", "markers_mm[2,400,3]"],
            outputs=["q_target_rad[7]", "half_opening_mm"],
        )
        save_json(out / "boundary.json", info)
        return json.loads((capture / "status.json").read_text())
