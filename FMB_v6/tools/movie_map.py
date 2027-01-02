"""Causal, metric tactile-map panels reconstructed from the observation journal.

This module receives no object transforms, camera, replay labels or physical
contact points. Replaying Track.add / Policy.condition restores *all* rows
when a new observation or stock lock changes another row. The pose, score,
assignment and acceptance logged for the updated row are checked at each step.
No action selection, controller motion, physics or new observation is run here.
"""

from bisect import bisect_right
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from blind.geometry import BOARD, rz
from blind.policy import Match, Policy
from profiles.sizing import resize
from tools.journal import clean
from tools.v6_run import SETTINGS

# Identical orientation, origin and isotropic scale for traces and samples.
# The viewport is in pixels in the 1920 x 1080 frame.
LEFT, TOP, WIDTH = 1327, 572, 338
SIZE_MM = 164.5
SCORE_DELAY_S = 0.30


def check(ok, message):
    if not ok:
        raise ValueError(message)


def mapxy(xy):
    return np.asarray(xy) * [WIDTH / SIZE_MM, -WIDTH / SIZE_MM] + [LEFT, TOP + WIDTH]


def section(tool, pose, ratio):
    """Transform all openings and peg sections together, with no per-axis recentering."""
    template = tool if ratio == 1.0 else resize(tool, ratio)
    R = rz(pose[2])[:2, :2]
    holes = tuple(h @ R.T + pose[:2] for h in template.holes)
    pins = tuple(p @ R.T + pose[:2] for p in tool.tips)
    return holes, pins


def edge_distances(points, loops):
    """Independent distance check on the *drawn* polylines, not the controller SDF."""
    a = np.concatenate(loops)
    d = np.concatenate([np.roll(h, -1, axis=0) - h for h in loops])
    v = np.asarray(points)[:, None] - a
    w = np.clip(np.sum(v * d, axis=2) / np.sum(d * d, axis=1), 0.0, 1.0)
    residual = np.linalg.norm(v - w[..., None] * d, axis=2)
    return np.min(residual, axis=1)


def packet(e):
    a, r = SimpleNamespace(**e["action"]), SimpleNamespace(**e["result"])
    a.start = np.asarray(a.start)
    a.direction = np.asarray(a.direction)
    r.point = np.asarray(r.point)
    return SimpleNamespace(**{**e, "action": a, "result": r})


def reason(m):
    """First unmet evidence requirement, for display only. Preserve the journal verdict."""
    if m.accepted:
        return "匹配通过"
    if min(m.support) < 2:
        return "单轴支持不足"
    if m.n < 8:
        return "少于 8 点"
    if m.q85 >= 0.34:
        return "孔缘残差偏大"
    if m.pose_sigma >= 0.23 or m.yaw_sigma >= np.deg2rad(1.35):
        return "位姿仍不确定"
    if m.confidence <= 0.88:
        return "匹配分不足"
    if m.loss >= 2.2 * m.n:
        return "总损失偏大"
    raise ValueError("unexplained match veto")


def trial_fit(fit, track, choice, tool):
    """A trial may use an explicitly logged common opening-size correction."""
    item = choice["sizing"]
    change = item["changes"][tool.stem]
    ratio = float(item["used_scale"]) if change["applied"] else 1.0
    z = clean(track.selected)
    check(z and z["accepted"] and fit["cell"] == track.cell, "trial needs an accepted match")
    check(z["pose"] == change["original"] and fit["pose"] == choice["pose"] == change["new"], "trial pose")
    check(
        all(
            z[k] == fit[k]
            for k in ("cell", "kind", "n", "prob", "assignment_p", "loss", "shape_p", "accepted")
        ),
        "trial identity or score changed",
    )
    if not change["applied"]:
        check(z == fit, "nominal fit changed")
    arrays = ("pose", "uncertainty", "support")
    return Match(**{k: np.asarray(v) if k in arrays else v for k, v in fit.items()}), ratio


@dataclass(frozen=True)
class Region:
    points: np.ndarray
    locked: bool = False
    kind: int | None = None
    holes: tuple = ()
    pins: tuple = ()
    scores: tuple = ()  # 100 * (local softmax, assignment strength, policy confidence)
    ready: bool = False
    score_frame: int | None = None
    q85: float | None = None
    signature: tuple = ()
    support: tuple = ()
    status: str = ""


@dataclass(frozen=True)
class Snapshot:
    src: int
    frame: int
    step: int
    focus: int
    cause: str
    cells: tuple

    def pending(self, frame):
        return tuple(r.score_frame is not None and frame < r.score_frame for r in self.cells)


class MapHistory:
    """Journal-only map chronology with output times for animation and CSV export."""

    def __init__(self, events, cat, acts, notes, seats, added, display, stamps, fps):
        self.snapshots = [Snapshot(0, 0, 0, -1, "empty", tuple(Region(np.empty((0, 2))) for _ in range(9)))]
        self.rows = []
        self.delay = int(round(fps * SCORE_DELAY_S))
        self.display = display
        p = Policy(cat, SETTINGS["policy_seed"])
        release_ratio = {}
        difference, pixel_errors = [], []
        nnotes = nseats = nadded = step = 0
        current = None
        choice = None
        for e in events:
            cause = e["event"]
            if cause == "match":
                check(current is None, "overlapping matches")
                current = e["fit"]
                continue
            if cause not in ("probe", "choice", "released") or (
                cause == "probe" and e["action"]["cell"] < 0
            ):
                continue
            trial = None
            ratio = 1.0
            if cause != "released":
                step += 1
                d = e["decision"]
                cell = d["cell"]
                track = p.tracks[cell]
                check(step == d["step"] and d["locked"] == len(p.locked), "lost a map decision")
                ready = sum(
                    bool(t.selected and t.selected.accepted) for t in p.tracks if t.cell not in p.locked
                )
                check(d["ready"] == ready and d["held"] == p.current_kind, "pre-action map differs")
            if cause == "probe":
                source, c, committed, _, _ = notes[nnotes]
                nnotes += 1
                check(c == cell == e["action"]["cell"] and source >= acts[step - 1], "probe station")
                check(p.update(packet(e), d["scope"]) == committed == e["added"], "changed point admission")
                if committed:
                    j, xy, owner = added[nadded]
                    check(
                        j == source and owner == cell and np.array_equal(xy, track.points[-1]),
                        "unregistered contact",
                    )
                    check(
                        np.array_equal(xy, np.asarray(e["result"]["point"][:2]) - BOARD[:2]), "map origin"
                    )
                    nadded += 1
                check(clean(track.selected) == e["match"], f"journal fit differs at event {e['num']}")
            elif cause == "choice":
                source = acts[step - 1]
                check(e["kind"] == p.current_kind and e["cell"] == cell, "attempt station")
                trial, ratio = trial_fit(current, track, e, cat[e["kind"]])
                choice = trial, ratio
                current = None
            else:
                source, cell, kind = seats[nseats]
                nseats += 1
                fit, fit_ratio = choice
                check(cell == e["cell"] == fit.cell and kind == e["kind"] == fit.kind, "release identity")
                check([len(t.points) for t in p.tracks] == e["observed"], "release counts")
                p.release(fit, None)
                release_ratio[cell] = fit_ratio
                choice = None
            source = int(source)
            frame = int(np.searchsorted(display, source))
            previous = self.snapshots[-1]
            check(
                display[frame] == source and previous.src < source, "unrepresented or noncausal map update"
            )
            cells = []
            for c, t in enumerate(p.tracks):
                old = previous.cells[c]
                m = trial if c == cell and trial is not None else t.selected
                scale = ratio if c == cell and trial is not None else release_ratio.get(c, 1.0)
                locked = c in p.locked
                pts = np.asarray(t.points).reshape(-1, 2)
                sig = (
                    ()
                    if m is None
                    else (m.kind, m.n, *m.pose, scale, m.q85, m.prob, m.assignment_p, m.accepted)
                )
                changed = old.signature != sig or len(pts) != len(old.points)
                if not changed and locked == old.locked and c != cell:
                    cells.append(old)
                    continue
                check(not old.locked, "changed locked station")
                region = Region(pts)
                if m is not None:
                    check(m.n == len(pts) >= 3 and m.cell == c, "contour without supporting data")
                    holes, pins = section(cat[m.kind], m.pose, scale)
                    dist = edge_distances(pts, holes)
                    err = abs(float(np.quantile(dist, 0.85)) - m.q85)
                    check(err < 1.0e-7, f"contour and contacts disagree at step {step}, station {c + 1}")
                    difference.append(err)
                    # Both calls use the same 1/16-pixel raster coordinates used by OpenCV.
                    dots = np.rint(mapxy(pts) * 16) / 16
                    paths = tuple(np.rint(mapxy(h) * 16) / 16 for h in holes)
                    drift = float(np.max(abs(edge_distances(dots, paths) - dist * WIDTH / SIZE_MM)))
                    check(drift < 0.09, "subpixel registration drift")
                    pixel_errors.append(drift)
                    scores = (m.prob * 100, m.assignment_p * 100, m.confidence * 100)
                    check(all(0 <= v <= 100 for v in scores), "invalid score")
                    when = frame + self.delay if changed else old.score_frame
                    region = Region(
                        pts,
                        locked,
                        m.kind,
                        holes,
                        pins,
                        scores,
                        m.accepted,
                        when,
                        m.q85,
                        sig,
                        tuple(map(int, m.support)),
                        reason(m),
                    )
                cells.append(region)
                self.rows.append(
                    dict(
                        step=step,
                        event=e["num"],
                        update=cause,
                        station=c + 1,
                        target=c == cell,
                        source_frame=source,
                        sim_s=float(stamps[source]),
                        display_frame=frame,
                        points=len(pts),
                        xy_mm=pts.tolist(),
                        locked=locked,
                        kind=region.kind,
                        shape=cat[m.kind].stem if m else None,
                        center_mm=m.pose[:2] if m else None,
                        yaw_rad=m.pose[2] if m else None,
                        opening_scale=scale if m else None,
                        support=m.support if m else None,
                        q85_mm=region.q85,
                        fit_100=region.scores[0] if m else None,
                        assignment_100=region.scores[1] if m else None,
                        match_100=region.scores[2] if m else None,
                        gate_pass=region.ready if m else None,
                        evidence=region.status if m else None,
                        new_fit=changed and m is not None,
                        score_frame=max(frame, region.score_frame) if m else None,
                    )
                )
            kinds = [r.kind for r in cells if r.kind is not None]
            check(len(kinds) == len(set(kinds)), "duplicate part in current assignment")
            check(sum(len(r.points) for r in cells) == nadded, "contact count changed")
            self.snapshots.append(Snapshot(source, frame, step, cell, cause, tuple(cells)))
        check((step, nnotes, nseats, nadded) == (len(acts), len(notes), 9, len(added)), "map coverage")
        check(current is None and choice is None and all(r.locked for r in cells), "incomplete map")
        ends = [s.frame for s in self.snapshots[1:]] + [len(display)]
        for snap, end in zip(self.snapshots, ends, strict=True):
            check(not any(snap.pending(end - 1)), "replacement before score was displayed")
        self.edges = [s.src for s in self.snapshots]
        self.summary = dict(
            point_commits=nadded,
            checked_probe_rows=nnotes,
            checked_trial_rows=step - nnotes,
            updates=len(self.snapshots) - 1,
            scored_updates=sum(r["new_fit"] for r in self.rows),
            other_station_updates=sum(not r["target"] for r in self.rows),
            scored_rows=len(difference),
            delay_frames=self.delay,
            locked_stations=nseats,
            max_q85_discrepancy_mm=max(difference),
            max_subpixel_distance_change_px=max(pixel_errors),
            final_q85_mm=[r.q85 for r in cells],
            final_match_100=[r.scores[2] for r in cells],
        )

    def at(self, source):
        snap = self.snapshots[bisect_right(self.edges, source) - 1]
        frame = int(self.display.searchsorted(source, side="right")) - 1
        return snap, snap.pending(frame)
