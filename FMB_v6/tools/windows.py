"""Rehydrate recorded estimates. Independent of Isaac Sim, hidden geometry and scores."""

import json
from pathlib import Path

import numpy as np

from blind.contact import Episode
from blind.geometry import catalogue
from blind.packet import Frame
from blind.tactile import Reading


class Recorded:
    def __init__(self, path):
        self.path = Path(path)
        self.events = list(
            map(json.loads, (self.path / "events.jsonl").read_text(encoding="utf-8").splitlines())
        )
        self.cat = catalogue()
        with np.load(self.path / "telemetry.npz", allow_pickle=False) as t:
            self.t = dict(t)
        self.stamps = self.t["stamp"]
        self.index = {round(s, 6): i for i, s in enumerate(self.stamps)}
        self.phase = self.t["phases"][self.t["phase"]]

    def read(self, i):
        return Reading(
            *(
                self.t[n][i]
                for n in (
                    "stamp",
                    "p",
                    "R",
                    "force",
                    "moment",
                    "rms",
                    "squeeze",
                    "slip",
                    "tracked",
                    "relative",
                )
            )
        )

    def window(self, e):
        return [self.index[round(ts, 6)] for ts in e["support"]["ts"]]

    def episode(self, e):
        g = e["support"]
        z = {k: np.asarray(v) if isinstance(v, list) else v for k, v in g["seed"].items()}
        ep = Episode(self.cat[7], g["plane"], z, model=g["model"], onset=e["bracket"])
        for i in self.window(e):
            if not ep.push(self.read(i)):
                break
        if g["failure"]:
            ep.failure = g["failure"]
        return ep

    def raw(self):
        with np.load(self.path / "markers.npz", allow_pickle=False) as m:
            index = m["index"]
            self.markers = m["markers"]
            self.which = {int(j): i for i, j in enumerate(index)}
        return self

    def frame(self, i):
        return Frame(
            self.stamps[i], self.t["q"][i], self.t["aperture"][i], self.markers[self.which[i]].astype(float)
        )

    def probes(self):
        return [e for e in self.events if e["event"] == "probe" and e["action"]["cell"] >= 0]

    def windows(self):
        return [e for e in self.probes() if e["support"] and e["support"]["ts"]]
