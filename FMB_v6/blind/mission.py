"""One continuous run. The controller receives one callable and geometry.
All logging is write-only. Session and environment random generators are independent.
"""

from .geometry import catalogue
from .motion import Motion
from .policy import Policy


class Mission:
    def __init__(self, exchange, log, seed, budget=800):
        self.log = log
        self.cat = catalogue()
        self.pol = Policy(self.cat, seed)
        self.m = Motion(exchange, self.pol.order[0], callback=log.observation)
        self.budget = budget
        self.prober = None
        self.assembler = None
        self.completed = []
        self.phase = "initial"
        self.operations = 0

    def run(self):
        raise NotImplementedError("use profiles.interleaved.InterleavedMission via tools.v6_run")

    def info(self):
        return dict(
            phase=self.phase,
            motion=self.m.phase,
            complete=self.phase == "done",
            seconds=self.m.last_stamp,
            peak_est_N=self.m.peak,
            operations=self.operations,
            plane=self.prober.plane if self.prober else None,
            collected=[len(t.points) for t in self.pol.tracks],
            probes=len(self.pol.decisions),
            released=self.completed,
            trials=len(self.assembler.trials) if self.assembler else 0,
        )
