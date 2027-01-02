"""Offline-only: keep all pin-pin / housing contact reports at every solver step.
For contact-point accuracy, retain only the currently carried body's plate
manifold on sensing ticks. Do not mix in simultaneous seated-body contacts.
"""

from collections import Counter

import numpy as np

from .scene import ARM, NAMES, PINS


class Audit:
    def __init__(self, root, contacts=True):
        self.root = root
        self.contacts = contacts
        self.handle = None
        self.rows = []
        self.points = []
        self.pairs = Counter()
        self.active = None
        self.ranges = {}

    def prepare(self, stage, info):
        self.info = info
        if not self.contacts:
            return
        from pxr import PhysicsSchemaTools, PhysxSchema, Sdf

        names = (
            [f"{PINS}/{stem}" for stem in NAMES]
            + [f"{ARM}/link_{i}" for i in range(8)]
            + [f"{ARM}/finger_{i}" for i in range(2)]
        )

        def key(path):
            return PhysicsSchemaTools.sdfPathToInt(Sdf.Path(path))

        self.actors = {key(n): n for n in names}
        self.pins = {key(n): i for i, n in enumerate(names[:9])}
        self.board = key("/World/FMB_small/resinBoard")
        self.lookup = PhysicsSchemaTools.intToSdfPath
        for path in names:
            schema = PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(path))
            schema.CreateThresholdAttr().Set(0.0)

    def open(self, env):
        self.env = env
        if self.contacts:
            self.handle = env.si.subscribe_contact_report_events(self.observe)
        self.record(env, None, env.pending)

    def observe(self, headers, data):
        step = self.env.i
        tick = step % self.env.steps == 2
        ts = step * self.env.dt
        for h in headers:
            if not h.num_contact_data:
                continue
            pair = (h.actor0, h.actor1)
            ia = self.pins.get(pair[0])
            ib = self.pins.get(pair[1])
            if (ia is not None) != (ib is not None):
                other = pair[1] if ia is not None else pair[0]
                if other not in self.actors:
                    if not tick or self.board not in (h.collider0, h.collider1):
                        continue
                    k = ia if ia is not None else ib
                    i = step // self.env.steps
                    if self.active is None or i >= len(self.active) or self.active[i] != k:
                        continue
                    start = h.contact_data_offset
                    for j in range(start, start + h.num_contact_data):
                        d = data[j]
                        p = d.position
                        self.points.append(
                            [ts, p.x * 1000.0, p.y * 1000.0, p.z * 1000.0, d.separation * 1000.0, k]
                        )
                    continue
            # All robot-vs-environment and robot-vs-part reports. Pin-pin
            # contact is an independent failure, including post-release shifts.
            names = tuple(sorted(self.actors[x] if x in self.actors else str(self.lookup(x)) for x in pair))
            self.pairs[names] += 1
            self.ranges.setdefault(names, [ts, ts])[1] = ts

    def record(self, env, command, frame):
        self.rows.append(
            (frame.stamp, env.arm.get_dof_positions()[0].copy(), env.pegs.get_transforms().copy())
        )

    def close(self, env):
        self.handle = None
        self.env = None
        ts, q, poses = zip(*self.rows)
        np.savez_compressed(
            self.root / "audit.npz",
            stamp=ts,
            joints=q,
            poses=poses,
            gel_stats=env.gel.stats,
            active_manifold=np.array(self.points).reshape(-1, 6),
            **self.info,
        )
