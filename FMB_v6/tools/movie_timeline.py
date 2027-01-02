"""Continuous, speed-adjusted time base for post-run video only.

Each displayed sample owns a nonempty interval of source measurements. Intervals
partition the entire recording. No clip list or success-only montage is accepted.
A retained first/last frame and all state boundaries are hard constraints.
"""

import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from blind.frontend import round_cluster
from blind.geometry import BOARD, catalogue

FPS = 30
SEQUENCE = (7, 0, 5, 8, 1, 3, 2, 6, 4)
CAT = catalogue()
# Soft speed caps. Brief states have minimum visibility, and fast hand sweeps
# get additional samples. Insertion, verification and opening play more slowly.
PHASES = {
    "PICK": ("取件并闭合双指", 3.0),
    "LIFT": ("夹持上提", 3.0),
    "TARE": ("空中去皮", 2.0),
    "GRAVITY_HOLD": ("多姿态重力标定", 12.0),
    "CLEARANCE": ("净空转移", 10.0),
    "FREE_HOLD": ("采集局部空载参考", 12.0),
    "REFRESH": ("退回空行程并抬升重采", 6.0),
    "N1": ("垂直试探", 7.0),
    "N2": ("偏转定高", 7.0),
    "N3": ("沿射线寻找孔缘", 13.0),
    "N4": ("绕支点偏转并回程", 6.0),
    "UNLOAD": ("触觉卸载与净空确认", 7.0),
    "FIT_WAIT": ("静止求解接触点", 3.0),
    # The previous observation is reported here. Keep the result on screen
    # for about 0.8 s so the viewer can distinguish a rejection from a commit.
    "DESIGN_WAIT": ("比较探索与装配收益", 1.45),
    "MAP_WAIT": ("更新触觉地图", 10.0),
    "ALIGN": ("对准候选孔", 4.0),
    "GAUGE_WAIT": ("选择局部复核方向", 5.0),
    "GAUGE_ALIGN": ("移动至复核点", 4.0),
    "GAUGE_TOUCH": ("轻触板面复核高度", 4.0),
    "GAUGE_WITHDRAW": ("离开复核点", 4.0),
    "GAUGE_RETURN": ("返回入孔位置", 4.0),
    "VOTE_WAIT": ("核对多次板面接触", 3.0),
    "SPIRAL": ("调整试装位置", 2.5),
    "ENTRY_TEST": ("核验各轴是否入孔", 1.6),
    "INSERT": ("低速插入", 3.0),
    "SEAT": ("确认肩部支撑", 1.8),
    "VERIFY_UNLOAD": ("卸载复核", 1.6),
    "RESEAT": ("复触确认到位", 1.5),
    "REJECT_RETRACT": ("受阻回撤", 2.0),
    "RELAX": ("消除残余夹持载荷", 1.25),
    "RELEASE": ("张开双指", 1.0),
    "RETREAT": ("夹爪退出", 1.6),
    "SETTLE": ("九件装配后静置", 0.6),
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def split_runs(phase, kind):
    edges = np.flatnonzero((phase[1:] != phase[:-1]) | (kind[1:] != kind[:-1])) + 1
    return np.r_[0, edges, len(phase)]


def sampling(stamp, phase, kind, joints, hand, anchor):
    """Variable-rate quadrature retaining both extremes of every state."""
    edges = split_runs(phase, kind)
    dt = np.diff(stamp)
    check(np.allclose(dt, 0.020, rtol=0, atol=1.0e-7), "unexpected feedback frequency")
    spacing = np.maximum(
        np.linalg.norm(np.diff(hand, axis=0), axis=1) / 19.0,
        np.max(np.abs(np.diff(joints[:, :7], axis=0)), axis=1) / np.deg2rad(4.5),
    )
    mandatory = np.zeros(len(stamp), bool)
    mandatory[anchor] = True
    order = []
    segments = []
    cursor = 0
    for a, b in zip(edges[:-1], edges[1:]):
        stage = str(phase[a])
        label, ratio = PHASES[stage]
        inc = np.maximum(dt[a : b - 1] * FPS / ratio, spacing[a : b - 1])
        w = np.r_[0.0, np.cumsum(inc)]
        n = max(4, int(np.ceil(w[-1])) + 1)
        # Include both 1.14 degree turnarounds, or the actual last sample
        # of any interrupted deflection. Also keep live decision timestamps.
        if stage in ("N4", "N2"):
            turn = half_arc(stage, kind[a])
            indices = [turn - 1, 2 * turn - 1, 2 * turn + 3, 3 * turn + 3, 4 * turn + 3, 4 * turn + 7]
            mandatory[a + np.array([x for x in indices if a + x < b], int)] = True
        series = np.searchsorted(w, np.linspace(0.0, w[-1], min(b - a, n)))
        ids = np.unique(np.r_[a, a + series, np.flatnonzero(mandatory[a:b]) + a, b - 1])
        # Preserve every measured frame of entry/release confirmation.
        if stage in ("ENTRY_TEST", "SEAT", "VERIFY_UNLOAD", "RESEAT", "RELAX", "RELEASE"):
            ids = np.arange(a, b, dtype=np.int64)
        check(ids[0] == a and ids[-1] == b - 1 and np.all(np.diff(ids) > 0), "noncausal segment")
        order.append(ids)
        segments.append(
            dict(
                stage=stage,
                label=label,
                body=int(kind[a]),
                a=int(a),
                b=int(b),
                t=float(stamp[a]),
                last=float(stamp[b - 1]),
                first_frame=cursor,
                after_frame=cursor + len(ids),
            )
        )
        cursor += len(ids)
    ids = np.concatenate(order)
    end = np.r_[ids[1:], len(stamp)]
    check(
        int(ids[0]) == 0 and int(ids[-1]) == len(stamp) - 1 and np.all(end > ids), "incomplete video extent"
    )
    check(
        int((end - ids).sum()) == len(stamp) and np.all(phase[ids] == phase[end - 1]),
        "skipped recording interval",
    )
    check(np.all(np.isin(np.flatnonzero(mandatory), ids)), "missing anchor")
    return ids, end, segments


def half_arc(stage, kind):
    angle = 1.30 if stage == "N2" else 1.14
    speed = 3.0 if stage == "N4" and round_cluster(CAT[kind]) else 4.0
    return int(np.ceil(1.88 * angle / (speed * 0.020)))


def camera(hand, phase, kind, stamp, placed):
    # Smooth only the observer. Never smooth, interpolate, or correct part poses.
    p = hand.copy()
    z = hand[:, 2]
    pos = hand[:, :2]
    tray = pos[:, 1] < -120
    p[:, 2] -= 6.0 + np.clip((z - 335.0) * 0.19, 0.0, 15.0)
    p[tray, 2] -= np.clip((z[tray] - 302.0) * 0.48, 0.0, 32.0)
    ref = np.where(tray[:, None], np.array([467.0, -246.0]), np.array([505.0, 0.0]))
    p[:, :2] += (ref - pos) * 0.065
    width = 210.0 + np.clip((z - 322.0) * 1.6, 0.0, 150.0) + np.where(tray, 38.0, 0.0)
    # Pull out during the last retreat so the final board stays visible.
    u = np.clip((stamp - (placed[-1] - 0.92)) / 1.14, 0.0, 1.0)
    u = u * u * (3 - 2 * u)
    p = p * (1.0 - u[:, None]) + u[:, None] * [505.0, 0.0, 305.0]
    width = width * (1.0 - u) + u * 309.0
    focus = gaussian_filter1d(np.column_stack((p, width)), sigma=10.0, axis=0, mode="nearest")
    return focus


def hand_tracks(joints):
    """Vectorized version of blind.kin.fk, checked against single poses."""
    from blind.geometry import EE_H
    from blind.kin import fk

    q = joints[:, :7]

    def two(i, sign=1):
        return Rotation.from_euler("ZY", np.column_stack((q[:, i], sign * q[:, i + 1]))).as_matrix()

    A = two(0)
    B = A @ two(2, -1)
    C = B @ two(4)
    x = np.array([0.0, 0.0, 360.0]) + 420.0 * A[:, :, 2] + 400.0 * B[:, :, 2] + (91.0 + EE_H) * C[:, :, 2]
    for i in np.linspace(0, len(q) - 1, 13, dtype=int):
        np.testing.assert_allclose(x[i], fk(q[i])[0], rtol=0, atol=1.0e-4)
    return x


class Record:
    def __init__(self, d):
        self.root = d = Path(d)
        self.seed = int(d.name[4:])
        check(10 <= self.seed <= 29, "outside roster")

        def read(name):
            return json.loads((d / name).read_text(encoding="utf-8"))

        score = read("score.json")
        status = read("status.json")
        rep = read("replay.json")
        check(score["complete"] and status["complete"] and rep["valid"], "requires scored complete record")
        self.plane = status["plane"]
        self.events = list(map(json.loads, (d / "events.jsonl").read_text(encoding="utf-8").splitlines()))
        with np.load(d / "audit.npz") as a:
            self.stamp = a["stamp"]
            self.joints = a["joints"].astype(float)
            self.objects = a["poses"]
            self.origin = a["origin"]
            self.R = a["R"]
        with np.load(d / "telemetry.npz") as a:
            check(
                np.array_equal(self.stamp[:-1], a["stamp"]) and len(self.stamp) == rep["frames"] + 1,
                "time alignment",
            )
            phases = a["phases"][a["phase"]]
            kinds = a["kind"]
            self.phase = np.append(phases, phases[-1])
            self.kind = np.append(kinds, kinds[-1])
            self.force = a["force"]
            self.measured = a["p"]
        self.n = len(self.stamp)
        check(self.objects.shape == (self.n, 9, 7) and self.joints.shape == (self.n, 9), "audit dimensions")
        check(set(self.phase) <= set(PHASES), "unknown phase")
        self.cell = np.full(self.n, -1, int)
        self.direction = np.zeros((self.n, 2))
        self.role = np.full(self.n, "", dtype="U10")
        self.decision = np.zeros(self.n, int)
        self.finer_pitch = np.zeros(self.n, "i1")
        self.entry = np.zeros(self.n, bool)
        # This is the recorded four-observation lower depth at the admission
        # instant. It is not the current, globally referenced tip depth.
        self.entry_low = np.full(self.n, np.nan)
        self.flank = np.full(self.n, np.nan)
        self.flank_veto = np.zeros(self.n, bool)
        self.flank_checks = self.flank_refusals = 0
        self.starts = []
        self.endtimes = []
        self.added = []
        self.seats = []
        self.acts = []
        self.notes = []
        anchor = [0, self.n - 1]
        self.n_refresh = 0

        def idx(tm):
            return int(np.searchsorted(self.stamp, tm, side="left"))

        release = [e for e in self.events if e["event"] == "released"]
        check(tuple(e["kind"] for e in release) == SEQUENCE, "sequence mismatch")
        for e in release:
            j = idx(e["stamp"])
            self.endtimes.append(e["stamp"])
            self.seats.append((j, e["cell"], e["kind"]))
            anchor.append(j)
        self.completed = np.searchsorted(np.asarray(self.endtimes), self.stamp, side="right")
        # At the release timestamp the arm is still completing its last
        # RETREAT. Name the next piece only on its own pickup frames.
        self.held = np.asarray(SEQUENCE)[
            np.minimum(8, np.searchsorted(self.endtimes, self.stamp, side="left"))
        ]
        for k in SEQUENCE:
            ids = np.flatnonzero((self.phase == "PICK") & (self.kind == k))
            check(len(ids) > 0, "missing pick")
            self.starts.append(int(ids[0]))
        wait = np.flatnonzero(self.phase == "DESIGN_WAIT")
        updated = np.flatnonzero((self.phase == "MAP_WAIT") & (np.roll(self.phase, -1) != "MAP_WAIT"))
        choices = []
        for e in self.events:
            if e["event"] == "choice":
                choices.append(e)
                continue
            if e["event"] == "trial":
                choice = choices.pop(0)
                j = idx(e["start"])
                a = wait[np.searchsorted(wait, j) - 1] + 1
                b = idx(e["end"]) + 1
                anchor.extend([a, j, b - 1])
                self.cell[a:b] = e["cell"]
                self.role[a:b] = "assembly"
                self.decision[a:b] = choice["decision"]["step"]
                self.acts.append(a)
                for key in ("entry", "contact"):
                    if e.get(key) is not None and float(e[key]) > 0:
                        hit = idx(e[key])
                        anchor.append(hit)
                        if key == "entry":
                            self.entry[hit:b] = True
                            low = float(e["prediction"]["local_entry"]["confirmed_four_low_mm"])
                            check(np.isfinite(low) and low > 1.65, "inconsistent entry evidence")
                            self.entry_low[hit:b] = low
            if e["event"] != "probe":
                continue
            a = idx(e["start_stamp"]) + 1
            b = idx(e["end_stamp"])
            anchor.extend([a, b])
            cell = e["action"]["cell"]
            for r in e.get("renewals", []):
                anchor.extend([idx(r["start_s"]), idx(r["new_ref_s"]), idx(r["end_s"])])
                self.n_refresh += 1
            for t in e.get("bracket", []):
                anchor.append(idx(t))
            w = e.get("withdrawal") or {}
            for t in (e.get("brake_s"), w.get("start_s"), (w.get("proof") or {}).get("stamp_s")):
                if t is not None:
                    anchor.append(idx(t))
            if cell < 0:
                continue
            br = e.get("braking") or {}
            veto = br.get("abort") == "short_flank"
            if br.get("flank"):
                gate = br["flank"]
                frames = [idx(tm) for tm in gate["stamps_s"]]
                check(len(frames) == 3 and np.all(self.phase[frames] == "N3"), "flank timing")
                check(veto == (gate["reserve_mm"] < gate["minimum_mm"]), "flank verdict")
                anchor.extend(frames)
                self.flank_checks += 1
                self.flank_refusals += int(veto)
                # Show the value only after it becomes available, never before.
                self.flank[frames[-1] : b + 1] = gate["reserve_mm"]
                if veto:
                    check(not e["added"] and not np.any(self.phase[a:b] == "N4"), "vetoed pivot")
                    self.flank_veto[frames[-1] : b + 1] = True
            self.acts.append(a)
            j = updated[np.searchsorted(updated, b)]
            self.cell[a : j + 1] = cell
            self.direction[a : j + 1] = e["action"]["direction"]
            self.role[a : j + 1] = e["decision"]["scope"]
            self.decision[a : j + 1] = e["decision"]["step"]
            detail = e["decision"].get("global_design", {})
            if detail.get("after_exhaustion"):
                check(detail["grid_pitch_mm"] in (2, 4), "unexpected subdivision")
                self.finer_pitch[a : j + 1] = detail["grid_pitch_mm"]
            if e["added"]:
                pt = np.asarray(e["result"]["point"][:2]) - BOARD[:2]
                self.added.append((int(j), pt, cell))
                check(
                    e["result"]["accepted"] and e["withdrawal"]["clear"] and not e["withdrawal"]["alert"],
                    "map gate violated",
                )
            reason = "short_flank" if veto else e["result"]["reason"]
            self.notes.append((int(j), cell, bool(e["added"]), reason, e["kind"]))
            anchor.append(int(j))
        check(not choices and np.all(np.diff(self.acts) > 0), "incomplete or out-of-order actions")
        check(
            len(self.acts) == status["operations"] and len(self.added) == sum(status["collected"]),
            "event count",
        )
        check(len(self.notes) == sum(status["probes_by_kind"].values()), "probe count")
        self.totals = dict(
            actions=len(self.acts),
            probes=len(self.notes),
            releases=len(self.seats),
            retained=len(self.added),
            renewals=self.n_refresh,
            multi_shaft_checks=self.flank_checks,
            short_flank_vetoes=self.flank_refusals,
            trials=sum(e["event"] == "trial" for e in self.events),
        )
        self.commits = np.searchsorted([q[0] for q in self.added], np.arange(self.n), side="right")
        self.closed_probes = np.searchsorted([q[0] for q in self.notes], np.arange(self.n), side="right")
        self.action_index = np.searchsorted(self.acts, np.arange(self.n), side="right")
        hand = hand_tracks(self.joints)
        self.focus = camera(hand, self.phase, self.kind, self.stamp, self.endtimes)
        self.display, self.exclusive, self.segments = sampling(
            self.stamp, self.phase, self.kind, self.joints, hand, anchor
        )
        self.anchors = np.unique(np.asarray(anchor, dtype=np.int64))
        self.by_stage = dict(Counter(r["stage"] for r in self.segments))
        check(
            len(self.notes) == self.by_stage.get("MAP_WAIT", 0) and self.by_stage["RELEASE"] == 9,
            "coverage",
        )
        self.duration = len(self.display) / FPS
        self.chapters = [int(np.searchsorted(self.display, a)) for a in self.starts]
