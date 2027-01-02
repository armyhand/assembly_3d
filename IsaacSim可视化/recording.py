"""Random access to existing, time-aligned audit and control logs. No solver."""

import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1] / "FMB_v6_记录"


class Recording:
    def __init__(self, seed):
        folder = ROOT / f"seed{seed}"
        if not (folder / "audit.npz").is_file():
            raise FileNotFoundError(f"缺少 {folder}/audit.npz。回看需要原始记录目录。")

        def read(name):
            return json.loads((folder / name).read_text(encoding="utf-8"))

        if read("setup.json")["plant"]["seed"] != seed or not read("replay.json")["valid"]:
            raise ValueError(f"{folder} 与指定种子或审计记录不符。")
        self.complete = read("score.json")["complete"]
        with np.load(folder / "audit.npz", allow_pickle=False) as archive:
            self.stamp = archive["stamp"]
            self.joints = archive["joints"]
            self.poses = archive["poses"]
            self.origin = archive["origin"]
            self.R = archive["R"]
        n = len(self.stamp)
        if self.joints.shape != (n, 9) or self.poses.shape != (n, 9, 7):
            raise ValueError("归档中的关节或插销位姿维度不一致。")
        with np.load(folder / "telemetry.npz", allow_pickle=False) as log:
            if not np.array_equal(self.stamp[:-1], log["stamp"]):
                raise ValueError("审计帧和控制时标不一致。")
            phase = log["phases"][log["phase"]]
            kind = log["kind"]
        # The last audit sample is one plant step after the last observation.
        self.phase = np.append(phase, "END" if self.complete else "STOP")
        self.kind = np.append(kind, -1)
        self.changes = np.r_[0, np.flatnonzero(self.phase[1:] != self.phase[:-1]) + 1]
        self.last = n - 1
        self.end = float(self.stamp[-1])

    def index(self, second):
        # Keep the latest actual measurement at or before the requested time.
        return max(0, int(np.searchsorted(self.stamp, second + 1e-9, side="right")) - 1)

    def jump(self, current, phase=None, reverse=False):
        indices = self.changes
        if phase is not None:
            indices = indices[self.phase[indices] == phase]
        if not len(indices):
            return None
        if reverse:
            i = np.searchsorted(indices, current, side="left") - 1
            return int(indices[max(0, i)])
        i = np.searchsorted(indices, current, side="right")
        return int(indices[i % len(indices)])

    def initial(self, args):
        if args.phase:
            i = self.jump(-1, args.phase.upper())
            if i is None:
                raise ValueError(f"这份记录没有 {args.phase}。可选阶段包括 {', '.join(np.unique(self.phase))}")
            return i
        if not 0 <= args.start <= self.end:
            raise ValueError(f"--start 应在 0 到 {self.end:.3f} 秒内。")
        return self.index(args.start)
