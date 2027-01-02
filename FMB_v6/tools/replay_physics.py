"""Re-run only logged commands on a new stage after the blind process exits.
The paired closing signal must match exactly. A mismatch invalidates the audit.
No code in this module is used by run.py or by the estimation process.
"""

import argparse
import hashlib
import json
import sys
import time
import traceback
from contextlib import ExitStack
from pathlib import Path


def configure_baseline(setup):
    """Restore the collision models recorded when collecting the inputs."""
    from run import hashes

    diffs = [
        n
        for n, h in hashes().items()
        if n.startswith(("assets/", "sim/", "blind/packet", "blind/geometry", "blind/kin"))
        and setup["sha256"].get(n) != h
    ]
    if diffs:
        raise ValueError(f"Physics-side changes since run: {diffs}")
    if "shoulder_model" in setup:
        from tools import shoulder_mesh

        fp = Path(shoulder_mesh.__file__)
        if hashlib.sha256(fp.read_bytes()).hexdigest() != setup["sha256"]["tools/shoulder_mesh.py"]:
            raise ValueError("bearing mesh partition differs from setup")
        shoulder_mesh.configure(setup["shoulder_model"])
    if "shaft_model" in setup:
        if "tools/precision_caps.py" in setup["sha256"]:
            from tools import precision_caps as shaft_mesh
        else:
            from tools import shaft_mesh

        fp = Path(shaft_mesh.__file__)
        if hashlib.sha256(fp.read_bytes()).hexdigest() != setup["sha256"]["tools/" + fp.name]:
            raise ValueError("shaft mesh partition differs from setup")
        shaft_mesh.configure(setup["shaft_model"])
    if "gauge_model" in setup:
        from tools import single_caps

        fp = Path(single_caps.__file__)
        if hashlib.sha256(fp.read_bytes()).hexdigest() != setup["sha256"]["tools/single_caps.py"]:
            raise ValueError("end face partition differs from setup")
        single_caps.configure(setup["gauge_model"])
        from tools import resolution

        fp = Path(resolution.__file__)
        if hashlib.sha256(fp.read_bytes()).hexdigest() != setup["sha256"]["tools/resolution.py"]:
            raise ValueError("contact offset setting differs from setup")
        resolution.configure(setup["contact_offset_mm"])
    if "probe_model" in setup or "panel_model" in setup:
        from tools import panel_mesh, probe_layers, star_mesh

        for m in (panel_mesh, probe_layers, star_mesh):
            fp = Path(m.__file__)
            if hashlib.sha256(fp.read_bytes()).hexdigest() != setup["sha256"]["tools/" + fp.name]:
                raise ValueError(f"different contact discretization {fp.name}")
        if "probe_model" in setup:
            models = {star_mesh.MODEL: star_mesh, probe_layers.MODEL: probe_layers}
            models[setup["probe_model"]].configure(setup["probe_model"])
        if "panel_model" in setup:
            panel_mesh.configure(setup.get("physical_geometry"), setup["panel_model"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)

    p.add_argument("--out", type=Path)
    p.add_argument("--prefix", type=int)
    p.add_argument(
        "--save-f64",
        action="store_true",
        help="Save full precision observed marker vectors for policy-only replay",
    )
    a = p.parse_args()
    d = a.run.resolve()
    out = (a.out or d).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if not (d / "status.json").is_file():
        p.error("An ended run is required")
    if (out / "audit.npz").exists():
        p.error("Choose an unused --out for an additional audit")
    setup = json.loads((d / "setup.json").read_text())
    if setup.get("profile") != "interleaved_v6_horizontal" or setup.get("plant", {}).get(
        "seed"
    ) not in range(10, 30):
        p.error("requires a logged interleaved v6 board in the specified cohort")
    sys.argv = sys.argv[:1]
    from sim.start import start

    t0 = time.perf_counter()
    app = start()
    env = None
    stack = ExitStack()
    try:
        import numpy as np

        from blind.packet import Target
        from sim.plant import Plant
        from sim.recorder import Audit
        from sim.scene import PlantParams
        from tools.journal import save_json

        configure_baseline(setup)
        if "bearing_model" in setup:
            from tools import bearing_layers

            fp = Path(bearing_layers.__file__)
            if hashlib.sha256(fp.read_bytes()).hexdigest() != setup["sha256"]["tools/bearing_layers.py"]:
                raise ValueError("different pressure face geometry")
            bearing_layers.configure(setup["bearing_model"])
        rec = Audit(out, contacts=True)
        with np.load(d / "telemetry.npz") as data:
            rec.active = data["kind"]
            q_goal, ap_goal, ts, q, ap = (data[k] for k in ("q_goal", "a_goal", "stamp", "q", "aperture"))
        from tools.marker_tape import Tape, recorder

        if (d / "markers.npz").is_file():
            ms = stack.enter_context(Tape(d / "markers.npz"))
            mi = ms.index
        else:
            mi = []
        env = Plant(
            PlantParams(**setup["plant"]),
            observer=rec,
            first=setup.get("first", 7),
            tactile_hz=setup.get("readout_hz", 50),
        )
        exchange = env.exchange
        transcript = None
        if setup.get("process_boundary") == "wire_v1":
            from tools import wire

            source = Path(wire.__file__)
            if hashlib.sha256(source.read_bytes()).hexdigest() != setup["sha256"]["tools/wire.py"]:
                raise ValueError("different packet format")
            transcript = wire.Digest()
        n_bad = 0
        n_markers = 0
        worst = np.zeros(3)
        end = min(len(ts), a.prefix or len(ts))
        captured = None
        if a.save_f64:
            if end != len(ts) or not np.array_equal(mi, np.arange(end)):
                raise ValueError("--save-f64 requires the full --raw recording")
            captured, raw_digest = stack.enter_context(recorder(out / "markers_f64.npz", end, mi))
        for i in range(end):
            cmd = Target(q_goal[i], ap_goal[i])
            obs = exchange(cmd)
            if transcript is not None:
                transcript.add(wire.command_bytes(cmd), wire.frame_bytes(obs))
            if captured is not None:
                captured(obs.markers)
            err = [abs(obs.stamp - ts[i]), np.max(abs(obs.q - q[i])), np.max(abs(obs.aperture - ap[i]))]
            worst = np.maximum(worst, err)
            if n_markers < len(mi) and i == mi[n_markers]:
                if not np.array_equal(obs.markers.astype("f4"), ms.read()[0], equal_nan=True):
                    n_bad += 1
                n_markers += 1
            if i % 5000 == 0:
                print("REPLAY", i, end, worst, "mismatches", n_bad, "samples", len(rec.points), flush=True)
        env.close()
        env = None
        report = dict(
            valid=bool((worst == 0.0).all() and n_bad == 0 and end == len(ts) and n_markers == len(mi)),
            frames=end,
            command_frames=len(ts),
            compared_marker_frames=n_markers,
            mismatched_marker_frames=n_bad,
            max_errors=dict(stamp_s=worst[0], q_rad=worst[1], jaw_mm=worst[2]),
            pairs=[dict(pair=k, count=v, span_s=rec.ranges[k]) for k, v in rec.pairs.items()],
            held_part_points=len(rec.points),
            wall_seconds=time.perf_counter() - t0,
        )
        if transcript is not None:
            report["wire"] = transcript.values()
            boundary = json.loads((d / "boundary.json").read_text())
            if report["wire"] != boundary["plant"] or report["wire"] != boundary["controller"]:
                report["valid"] = False
        if captured is not None:
            if not report["valid"]:
                raise RuntimeError("The regenerated observations did not match the stored packets")
            report["markers_f64_sha256"] = raw_digest.hexdigest()
        stack.close()
        save_json(out / "replay.json", report)
        print("REPLAY RESULT", report, flush=True)
    except BaseException:
        stack.__exit__(*sys.exc_info())
        traceback.print_exc()
        raise
    finally:
        if env:
            env.close()
        app.close()


if __name__ == "__main__":
    main()
