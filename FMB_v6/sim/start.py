"""Launch Kit before importing any Omniverse/PhysX modules."""

import os
from pathlib import Path


def start():
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"
    # Locate the installed, version-matched Isaac Lab headless experience. No renderer in control.
    import importlib.util

    from isaacsim import SimulationApp

    loc = importlib.util.find_spec("isaaclab")
    candidates = [Path(os.environ.get("ISAACLAB_PATH", "/nonexistent"))]
    if loc and loc.origin:
        candidates.extend(Path(loc.origin).resolve().parents)
    exp = next(
        (
            str(p / "apps/isaaclab.python.headless.kit")
            for p in candidates
            if (p / "apps/isaaclab.python.headless.kit").is_file()
        ),
        "",
    )
    args = [
        "--/app/settings/persistent=false",
        "--/persistent/physics/numThreads=0",
        "--/physics/updateToUsd=false",
        "--/app/file/ignoreUnsavedOnExit=true",
        "--/app/runLoops/main/rateLimitEnabled=false",
    ]
    return SimulationApp(
        dict(
            headless=True,
            hide_ui=True,
            disable_viewport_updates=True,
            multi_gpu=False,
            limit_cpu_threads=4,
            extra_args=args,
        ),
        experience=exp,
    )
