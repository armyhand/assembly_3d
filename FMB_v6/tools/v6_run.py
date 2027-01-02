"""One v6-interleaved task, one process, nominal horizontal FMB_small."""

import argparse
import sys
import time
from pathlib import Path

from tools.guarded_run import BASE, digest, files, isolated

SEEDS = tuple(range(10, 30))
LABEL = "interleaved_v6_horizontal"
SETTINGS = dict(policy_seed=271828, budget=800, raw=True)


def hashes():
    from run import hashes as physical

    sources = set(files()) | {
        "tools/" + s + ".py"
        for s in (
            "guarded_run",
            "v6_run",
            "shoulder_mesh",
            "precision_caps",
            "single_caps",
            "resolution",
            "star_mesh",
            "probe_layers",
            "panel_mesh",
            "geometry_fixture",
            "bearing_layers",
            "replay_physics",
            "evaluate",
            "marker_tape",
        )
    }
    return dict(sorted({**physical(), **{s: digest(BASE / s) for s in sources}}.items()))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed", type=int, required=True, choices=SEEDS)
    cli.add_argument("--out", type=Path, required=True)
    a = cli.parse_args()
    sys.argv = sys.argv[:1]
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    from sim.start import start

    t0 = time.perf_counter()
    app = start()
    env = None
    try:
        import numba
        import numpy
        import scipy

        from sim.plant import Plant
        from sim.scene import PlantParams
        from tools import (
            bearing_layers,
            panel_mesh,
            precision_caps,
            probe_layers,
            resolution,
            shoulder_mesh,
            single_caps,
        )
        from tools.journal import save_json

        param = PlantParams(seed=a.seed)
        setup = dict(
            profile=LABEL,
            process_boundary="wire_v1",
            plant=param,
            **SETTINGS,
            versions=dict(
                python=sys.version.split()[0],
                numpy=numpy.__version__,
                scipy=scipy.__version__,
                numba=numba.__version__,
            ),
            shaft_model=precision_caps.MODEL,
            shoulder_model=shoulder_mesh.MODEL,
            gauge_model=single_caps.MODEL,
            contact_offset_mm=resolution.GAP_MM,
            probe_model=probe_layers.MODEL,
            panel_model=panel_mesh.MODEL,
            bearing_model=bearing_layers.MODEL,
            sha256=hashes(),
        )
        shoulder_mesh.configure(setup["shoulder_model"])
        precision_caps.configure(setup["shaft_model"])
        single_caps.configure(setup["gauge_model"])
        resolution.configure(setup["contact_offset_mm"])
        probe_layers.configure(setup["probe_model"])
        panel_mesh.configure(None, setup["panel_model"])
        bearing_layers.configure(setup["bearing_model"])
        save_json(out / "setup.json", setup)
        env = Plant(param, first=7)
        status = isolated(env.exchange, out, SETTINGS, setup["sha256"])
        status["wall_seconds"] = time.perf_counter() - t0
        save_json(out / "status.json", status)
        print("STATUS", status, flush=True)
        return 0 if status["complete"] and "error" not in status else 1
    finally:
        if env:
            env.close()
        app.close()


if __name__ == "__main__":
    raise SystemExit(main())
