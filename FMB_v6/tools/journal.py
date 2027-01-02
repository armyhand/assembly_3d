"""Files at the measurement boundary, with stable schemas and strict JSON."""

import json
import math
import time
from dataclasses import fields, is_dataclass

import numpy as np


def clean(x):
    if is_dataclass(x):
        return {f.name: clean(getattr(x, f.name)) for f in fields(x)}
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, np.generic):
        return clean(x.item())
    if isinstance(x, (tuple, list)):
        return [clean(a) for a in x]
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def encode(x, indent=None):
    return json.dumps(clean(x), allow_nan=False, ensure_ascii=False, indent=indent)


def save_json(path, x):
    path.write_text(encode(x, 2) + "\n", encoding="utf-8")


class Journal:
    """The observation log does not import the plant. Markers in mm retained
    at 50 Hz in raw mode, or for the first two pivot windows and tare only.
    """

    def __init__(self, directory, raw=False):
        self.root = directory
        self.raw = raw
        self.out = (directory / "events.jsonl").open("x", encoding="utf-8")
        self.t0 = time.perf_counter()
        self.seq = 0
        self.phases = []
        self.frames = []
        self.readings = []
        self.markers = []
        self.marker_index = []
        self.saved_pivots = 0
        self.saved_tare = False

    def event(self, key, info):
        self.seq += 1
        self.out.write(encode(dict(event=key, num=self.seq, **info)) + "\n")
        self.out.flush()
        if key != "probe":
            print("EVENT", key, encode(info), flush=True)

    def probe(self, r, added, decision, match=None):
        ep = r.episode
        support = (
            None
            if ep is None
            else dict(
                seed=ep.seed,
                plane=ep.plane,
                model=ep.model,
                failure=ep.failure,
                ts=[y.stamp for y in ep.frames],
            )
        )
        values = {k: v for k, v in vars(r).items() if k != "episode"}
        self.event("probe", dict(**values, added=added, support=support, decision=decision, match=match))
        if r.kind == "rim":
            self.saved_pivots += 1
        print(
            "PROBE %3d @ %7.1fs t=%7.2f cell=%d %s %s %s %2d ready=%d"
            % (
                decision.get("step", 0),
                time.perf_counter() - self.t0,
                r.end_stamp,
                r.action.cell + 1,
                r.action.source,
                r.kind,
                r.result.reason,
                match.n if match else -1,
                decision.get("ready", 0),
            ),
            flush=True,
        )

    def trial(self, a):
        self.event("trial", {k: v for k, v in vars(a).items() if k != "path"})

    def observation(self, m, target):
        f = m.frame
        y = m.y
        if m.phase not in self.phases:
            self.phases.append(m.phase)
        self.frames.append(
            (
                f.stamp,
                m.k if m.k is not None else -1,
                self.phases.index(m.phase),
                f.q,
                f.aperture,
                target.q,
                target.open_mm,
            )
        )
        self.readings.append(
            None
            if y is None
            else (
                y.p,
                y.R,
                y.force,
                y.moment,
                y.rms,
                y.squeeze,
                y.slip,
                y.tracked,
                y.relative,
                y.patch_floor,
                y.differential,
            )
        )
        save = (
            self.raw
            or (m.phase == "TARE" and m.k == 7)
            or (self.saved_pivots < 2 and m.phase in ("N3", "N4"))
        )
        if save:
            self.marker_index.append(len(self.frames) - 1)
            self.markers.append(f.markers.astype(np.float32))

    def close(self):
        self.out.close()
        if not self.frames:
            return
        keys = ["stamp", "kind", "phase", "q", "aperture", "q_goal", "a_goal"]
        a = {key: np.asarray(u) for key, u in zip(keys, zip(*self.frames))}
        a["phases"] = np.asarray(self.phases)
        keys = [
            "p",
            "R",
            "force",
            "moment",
            "rms",
            "squeeze",
            "slip",
            "tracked",
            "relative",
            "patch_floor",
            "differential",
        ]
        indices = np.array([i for i, y in enumerate(self.readings) if y is not None], int)
        for key, u in zip(keys, zip(*(y for y in self.readings if y is not None))):
            values = np.asarray(u)
            v = np.full((len(self.frames),) + values.shape[1:], np.nan)
            v[indices] = values
            a[key] = v
        np.savez_compressed(self.root / "telemetry.npz", **a)
        if self.markers:
            np.savez_compressed(self.root / "markers.npz", index=self.marker_index, markers=self.markers)
