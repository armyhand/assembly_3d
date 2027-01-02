"""Independent, post-experiment scoring. The blind process never imports this module.
The active contact manifold comes from post hoc replay of the exact motor commands.
All geometry is mm. Only educational examples may be partial, never included as runs.
"""

import argparse
import collections
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from blind.geometry import ASSETS, BOARD, catalogue, rz
from blind.kin import LIMIT, SPEED
from blind.manifold_v6 import Profile, _project
from tools.journal import save_json


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def stats(x):
    a = np.asarray([np.nan if v is None else float(v) for v in x])
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return dict(n=0)
    q = np.quantile(a, [0.5, 0.9, 0.95, 0.99])
    return dict(
        n=len(a), mean=a.mean(), median=q[0], p90=q[1], p95=q[2], p99=q[3], maximum=a.max(), minimum=a.min()
    )


def angle(R, U, order):
    options = U @ np.stack([rz(2 * np.pi * i / order) for i in range(order)])
    r = np.einsum("...ij,kij->...k", R, options)
    return np.rad2deg(np.arccos(np.clip((r.max(-1) - 1.0) * 0.5, -1.0, 1.0)))


def sample_loop(loop, spacing=0.090):
    out = []
    for a, b in zip(loop, np.roll(loop, -1, axis=0)):
        m = max(1, int(np.ceil(np.linalg.norm(b - a) / spacing)))
        out.append(a + (b - a) * np.arange(m)[:, None] / m)
    return np.vstack(out)


def distance_to_segments(q, a, b):
    edges = b - a
    dif = q[:, None, :] - a
    sq = np.maximum((edges * edges).sum(1), 1.0e-24)
    t = np.clip((dif * edges).sum(2) / sq, 0.0, 1.0)
    return np.sqrt(np.min(np.sum((dif - t[:, :, None] * edges) ** 2, axis=2)))


def edge_distance(a, b, c, d):
    """Two sets of finite line segments in the plane. For non-intersecting
    segments, the nearest pair always contains at least one endpoint.
    Collinear or degenerate pairs are covered by the endpoint tests.
    """

    def cross(u, v):
        return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]

    u = (b - a)[:, None, :]
    v = d - c
    ac = c - a[:, None, :]
    ad = d - a[:, None, :]
    bc = c - b[:, None, :]
    proper = (cross(u, ac) * cross(u, ad) < 0.0) & (cross(v, ac) * cross(v, bc) < 0.0)
    if np.any(proper):
        return 0.0
    return min(distance_to_segments(np.vstack([a, b]), c, d), distance_to_segments(np.vstack([c, d]), a, b))


def containment(tool, target, H, R, spacing=0.09):
    # Check every projected polygon edge of both caps and all vertical edges.
    # Each opening is a simple polygon. If all vertices are in the same
    # opening and no projected edge intersects its boundary, the filled caps
    # and quadrilateral sides stay inside it. Also retain a conservative
    # 1-Lipschitz lower bound from uniform sampling for comparison.
    pose = target["pose"]
    seg = target["segments"]
    owners = []
    lower = []
    clear = []
    for loop in tool.tips:
        xy = sample_loop(loop, spacing)
        p = np.c_[xy, np.zeros(len(xy))] - tool.h
        pts = H + (p @ R.T)
        axis = R[:, 2] * tool.depth
        cloud = np.vstack([pts, pts + axis])
        proj = _project(pose[None, :], cloud[:, :2].copy(), seg)[0]
        lower.append(-proj[:, 0].max() - 0.5 * (spacing + np.linalg.norm(axis[:2])))
        ids = np.unique(proj[:, 3]).astype(int)
        owners.append(int(ids[0]) if len(ids) == 1 else -1)
        v0 = H[:2] + (np.c_[loop, np.zeros(len(loop))] - tool.h) @ R[:2].T
        v1 = v0 + axis[:2]
        a = np.vstack([v0, v1, v0])
        b = np.vstack([np.roll(v0, -1, 0), np.roll(v1, -1, 0), v1])
        Q = rz(pose[2])[:2, :2].T
        c = pose[:2] + seg[:, :2] @ Q
        d = c + seg[:, 2:4] @ Q
        minimum = edge_distance(a, b, c, d)
        clear.append(minimum if proj[:, 0].max() < 0 else -max(minimum, proj[:, 0].max()))
    return dict(
        bound_mm=lower,
        axes=owners,
        edge_clearance_mm=clear,
        pass_all=bool(min(clear) > 1.0e-5 and sorted(owners) == list(range(len(tool.tips)))),
    )


class Scoring:
    def __init__(self, directory, audit=None, allow_partial=False):
        self.d = d = Path(directory)
        a = Path(audit or d)
        self.setup = load_json(d / "setup.json")
        self.status = load_json(d / "status.json")
        self.events = list(map(json.loads, (d / "events.jsonl").read_text(encoding="utf8").splitlines()))
        self.replay = load_json(a / "replay.json")
        if not self.replay["valid"] and not allow_partial:
            raise ValueError("replay did not reproduce observations exactly")
        with np.load(a / "audit.npz") as data:
            self.audit = dict(data)
        with np.load(d / "telemetry.npz") as data:
            self.telemetry = dict(data)
        self.cat = catalogue()
        self.H = self.audit["poses"][:, :, :3].astype(float) * 1000.0
        self.R = (
            Rotation.from_quat(self.audit["poses"][:, :, 3:].reshape(-1, 4))
            .as_matrix()
            .reshape(-1, 9, 3, 3)
        )
        self.ts = self.audit["stamp"]
        self.origin = self.audit["origin"]
        self.U = self.audit["R"]
        # Score against the mounted plane normal. Keep world coordinates for
        # optical pose errors and the three-dimensional replay contact proxy.
        self.tilted = np.linalg.norm(self.U[:2, 2]) > 1e-10
        self.targets = {}
        self.cells = {}
        if not np.array_equal(self.ts[:-1], self.telemetry["stamp"]):
            raise ValueError("Mismatched timestamps or partial replay")
        with np.load(ASSETS / "plant.npz") as cad:
            for t in self.cat:
                k = t.kind
                cell = int(cad[f"{k}_cell"])
                R = self.U @ cad[f"{k}_rotation"]
                C = self.origin + self.U @ np.r_[cad[f"{k}_centre"], 0.0]
                profile = t.profile_dict()
                if "physical_geometry" in self.setup:
                    from blind.geometry import station
                    from tools.geometry_fixture import transformed_holes

                    profile["holes"] = transformed_holes(t, self.setup["physical_geometry"])
                    cell = station(C[:2] - BOARD[:2])
                self.targets[k] = dict(
                    C=C,
                    R=R,
                    cell=cell,
                    pose=np.r_[C[:2], np.arctan2(R[1, 0], R[0, 0])],
                    segments=Profile(profile).segments,
                    board_pose=np.r_[
                        cad[f"{k}_centre"],
                        np.arctan2(cad[f"{k}_rotation"][1, 0], cad[f"{k}_rotation"][0, 0]),
                    ],
                )
                self.cells[cell] = k
        if set(self.cells) != set(range(9)):
            raise ValueError("ambiguous physical station assignment")
        self.manifold = {}
        for ts, x, y, z, sep, tool in self.audit["active_manifold"]:
            self.manifold.setdefault((round(ts, 6), int(tool)), []).append((x, y, z, sep))
        self.fits = {e["fit"]["kind"]: e["fit"] for e in self.get("match") if e["fit"]}
        self.released = {e["kind"]: e["stamp"] for e in self.get("released")}

    def get(self, label):
        return [e for e in self.events if e["event"] == label]

    def aperture_test(self, k, H, R):
        target = self.targets[k]
        if self.tilted:
            target = dict(target, pose=target["board_pose"])
            H = self.U.T @ (H - self.origin)
            R = self.U.T @ R
        return containment(self.cat[k], target, H, R)

    def series_depth(self, k, H, R):
        if self.tilted:
            H = (H - self.origin) @ self.U
            R = self.U.T @ R
            return -H[:, 2, None] - R[:, 2] @ self.cat[k].rim.T
        return self.origin[2] - H[:, 2, None] - R[:, 2] @ self.cat[k].rim.T

    def depth(self, k, i):
        t = self.cat[k]
        H = self.H[i, k]
        R = self.R[i, k]
        if self.tilted:
            d = self.series_depth(k, H[None, :], R[None, :, :])[0]
        else:
            d = self.origin[2] - H[2] - t.rim @ R[2]
        return [float(d.min()), float(d.max())]

    def placement(self, k):
        tr = self.targets[k]
        t = self.cat[k]
        C, U = tr["C"], tr["R"]
        m = self.fits.get(k)
        out = dict(
            kind=k,
            stem=t.stem,
            cell=tr["cell"],
            located=False,
            released=k in self.released,
            accepted=False,
            stable=False,
        )
        if m is not None:
            orig = np.array(m["pose"])
            centre = np.r_[BOARD[:2] + orig[:2], self.status["plane"]]
            err = np.linalg.norm(centre - C)
            deg = angle(rz(orig[2]), U, t.order)
            out.update(
                map_error_mm=err,
                map_xy_mm=np.linalg.norm(centre[:2] - C[:2]),
                map_angle_deg=deg,
                map_cell=m["cell"],
                located=bool(m["cell"] == tr["cell"] and err < 1.0 and deg < 5.0),
                support=m["support"],
                fit_pose=orig,
                contacts=m["n"],
            )
        if k not in self.released:
            return out
        # All post-withdrawal samples, including later visits to adjacent stations.
        i = np.searchsorted(self.ts, self.released[k])
        H = self.H[i:, k]
        R = self.R[i:, k]
        O = H - R @ t.h
        delta = O - (C - self.U[:, 2] * t.depth)
        mm = np.linalg.norm(delta, axis=1)
        deg = angle(R, U, t.order)
        depth = self.series_depth(k, H, R)
        tilt_r = self.U.T @ R if self.tilted else R
        tilt = np.rad2deg(np.arccos(np.clip(tilt_r[:, 2, 2], -1.0, 1.0)))
        settled = np.linalg.norm(O - O[-1], axis=1)
        end = self.aperture_test(k, H[-1], R[-1])
        at_release = self.aperture_test(k, H[0], R[0])
        # Additional, tighter diagnostic. Evaluate the entire lower shoulder
        # perimeter rather than inferring seating just from shaft-tip progress.
        shoulder = np.c_[t.shoulder, np.full(len(t.shoulder), t.depth - t.h[2])]
        relative_z = ((H - self.origin) @ self.U[:, 2]) if self.tilted else H[:, 2] - self.origin[2]
        gaps = relative_z[:, None] + tilt_r[:, 2] @ shoulder.T
        flush = bool(np.max(np.abs(gaps)) < 0.06)
        stable = bool(
            np.all(abs(depth - t.depth) < 0.30)
            and tilt.max() < 0.85
            and settled.max() < 0.30
            and self.ts[-1] - self.ts[i] >= 1.0
        )
        out.update(
            final_error_mm=mm[-1],
            final_angle_deg=deg[-1],
            max_error_mm=mm.max(),
            max_angle_deg=deg.max(),
            max_tilt_deg=tilt.max(),
            final_depth=[depth[-1].min(), depth[-1].max()],
            post_depth=[depth.min(), depth.max()],
            max_drift_mm=settled.max(),
            settle_s=self.ts[-1] - self.ts[i],
            clearance=end,
            at_release=at_release,
            shoulder_gap_mm=[gaps.min(), gaps.max()],
            flush_006=flush,
            stable=stable,
            accepted=bool(
                stable and mm.max() < 1.0 and deg.max() < 5.0 and end["pass_all"] and at_release["pass_all"]
            ),
        )
        return out

    def contact_reference(self, ep, held):
        # Align the first three stationary preload samples. Only touching
        # members of the manifold count. No weighting by (unknown) forces.
        # Report ambiguity if simultaneous support locations are far apart.
        if ep is None:
            return None
        fixes = []
        spans = []
        earliest = None
        for ts in ep["ts"][:3]:
            q = np.array(self.manifold.get((round(ts, 6), held), [])).reshape(-1, 4)
            if not len(q):
                continue
            v = q[q[:, 3] <= 0.003, :3]
            if not len(v):
                continue
            fixes.append(np.median(v, axis=0))
            spans.append(np.linalg.norm(np.ptp(v, axis=0)))
            if earliest is None:
                earliest = v.copy()
        if not fixes:
            return None
        return dict(
            xyz=np.median(fixes, axis=0),
            n=len(fixes),
            extent=max(spans),
            scatter=np.linalg.norm(np.ptp(fixes, axis=0)),
            first=earliest,
            compact=bool(
                len(fixes) >= 2 and max(spans) <= 0.30 and np.linalg.norm(np.ptp(fixes, axis=0)) < 0.20
            ),
        )

    def contacts(self):
        rows = []
        for e in self.get("probe"):
            if e["action"]["cell"] < 0:
                continue
            k = self.cells[e["action"]["cell"]]
            r = e["result"]
            target = self.targets[k]
            held = e["decision"]["held"]
            ref = self.contact_reference(e["support"], held)
            row = dict(
                num=e["num"],
                held=held,
                kind=k,
                added=e["added"],
                accepted=r["accepted"],
                model=r["model"],
                source=e["action"]["source"],
                type=e["kind"],
                reason=r["reason"],
                ref=ref,
                rank=r["rank"],
                sigma=r["sigma"],
                closure=r["closure"],
                drift=r["drift"],
                span=r["span"],
                smin=r["smin"],
                sweep_deg=r["sweep_deg"],
                torque_rms=r["torque_rms"],
            )
            for key in ("point", "geometry_only", "motion_only", "unconstrained"):
                pt = np.array(r[key], float)
                if not np.isfinite(pt).all():
                    continue
                pose = target["board_pose"] if self.tilted else target["pose"]
                coord = self.U.T @ (pt - self.origin) if self.tilted else pt
                f = _project(pose[None, :], coord[None, :2].copy(), target["segments"])[0, 0]
                row[key] = dict(
                    xyz=pt,
                    error_rim=abs(f[0]),
                    error_rim3=np.hypot(f[0], coord[2] if self.tilted else pt[2] - self.origin[2]),
                    axis=int(f[3]),
                    error_3d=np.linalg.norm(pt - ref["xyz"]) if ref else None,
                    nearest_3d=np.linalg.norm(pt - ref["first"], axis=1).min() if ref else None,
                )
            rows.append(row)
        return rows

    def attempts(self):
        out = []
        for e in self.get("trial"):
            k = e["kind"]
            ix = np.searchsorted(self.ts, [e["start"], e["end"]])
            timing = []
            mouth = None
            if e["entry"]:
                i = np.searchsorted(self.ts, e["entry"])
                timing = self.depth(k, i)
                mouth = self.aperture_test(k, self.H[i, k], self.R[i, k])
            d = self.depth(k, ix[1])
            depth = self.series_depth(k, self.H[ix[0] : ix[1] + 1, k], self.R[ix[0] : ix[1] + 1, k])
            peak = np.linalg.norm(self.telemetry["force"][ix[0] : ix[1] + 1], axis=1).max()
            out.append(
                dict(
                    kind=k,
                    index=e["index"],
                    cell=e["cell"],
                    accepted=e["success"],
                    reason=e["reason"],
                    depth_entry=timing,
                    entry_projection=mouth,
                    above_165=bool(timing and timing[0] > 1.65),
                    depth_minmax=d,
                    max_full_depth=depth.min(1).max(),
                    peak_est_N=peak,
                    false_entry=bool(timing and (timing[0] <= 1.0 or e["cell"] != self.targets[k]["cell"])),
                    entry_detected=bool(timing),
                    false_seat=bool(
                        e["success"]
                        and (
                            e["cell"] != self.targets[k]["cell"]
                            or max(abs(np.asarray(d) - self.cat[k].depth)) >= 0.43
                        )
                    ),
                )
            )
        return out

    def tracking(self):
        t = self.telemetry
        phase = t["phases"][t["phase"]]
        # A failed grasp with complete marker loss may never produce a pose.
        if "p" not in t:
            return dict(
                grasp_mm=stats([]),
                grasp_deg=stats([]),
                phase_s={
                    str(p): (phase == p).sum() * (1.0 / self.setup.get("readout_hz", 50))
                    for p in t["phases"]
                },
                arm_contacts=[c for c in self.replay["pairs"] if any("Kuka" in n for n in c["pair"])],
            )
        idx = np.flatnonzero(np.isfinite(t["p"][:, 0]))
        k = t["kind"][idx]
        H = self.H[idx, k]
        R = self.R[idx, k]
        error = np.linalg.norm(H - t["p"][idx], axis=1)
        angular = np.rad2deg(
            np.arccos(np.clip((np.einsum("nij,nij->n", R, t["R"][idx]) - 1.0) * 0.5, -1.0, 1.0))
        )
        delta = np.diff(t["q_goal"], axis=0) / np.diff(t["stamp"])[:, None]
        q = self.audit["joints"][:, :7]
        return dict(
            grasp_mm=stats(error),
            grasp_deg=stats(angular),
            grip_ratio=stats(t["slip"][idx]),
            fit_resid=stats(t["rms"][idx]),
            max_force_estimated_N=stats(np.linalg.norm(t["force"][idx], axis=1)),
            peak_cmd_speed_ratio=np.max(abs(delta) / SPEED),
            closest_limit_deg=np.rad2deg(np.min(LIMIT - abs(q))),
            phase_s={
                str(p): (phase == p).sum() * (1.0 / self.setup.get("readout_hz", 50)) for p in t["phases"]
            },
            arm_contacts=[c for c in self.replay["pairs"] if any("Kuka" in n for n in c["pair"])],
            slip_taxel_fraction=self.audit["gel_stats"][0] / max(1, self.audit["gel_stats"][1]),
        )

    def score(self):
        contacts = self.contacts()
        trials = self.attempts()
        parts = [self.placement(k) for k in range(9)]
        tracking = self.tracking()
        included = [e for e in contacts if e["added"]]
        n = sum(e["accepted"] for e in parts)
        located = sum(e["located"] for e in parts)
        return dict(
            plant=self.setup["plant"],
            elapsed=self.status["seconds"],
            status=self.status,
            replay_valid=self.replay["valid"],
            located=located,
            assembly=n,
            flush_006=sum(bool(e.get("flush_006")) and e["accepted"] for e in parts),
            interferences=self.replay["pairs"],
            complete=bool(
                self.status["complete"]
                and n == 9
                and located == 9
                and not tracking["arm_contacts"]
                and not self.replay["pairs"]
                and not any(e["false_entry"] or e["false_seat"] for e in trials)
                and self.replay["valid"]
            ),
            plane_error_mm=self.status["plane"] - self.origin[2]
            if self.status.get("plane") is not None
            else None,
            offset=self.audit["offset"],
            retained=len(included),
            rim=stats(c["point"]["error_rim"] for c in included),
            point=stats(c["point"]["error_3d"] for c in included if c["ref"] and c["ref"]["compact"]),
            reasons=dict(collections.Counter(e["reason"] for e in contacts)),
            sources=dict(collections.Counter(e["source"] for e in contacts)),
            parts=parts,
            trials=trials,
            tracking=tracking,
            probes=contacts,
        )


def evaluate(path, audit=None, out=None):
    run = Scoring(path, audit)
    s = run.score()
    save_json(Path(out or path) / "score.json", s)
    print(
        path,
        "complete",
        s["complete"],
        "map",
        s["located"],
        "retained",
        s["assembly"],
        "rim",
        s["rim"],
        "point",
        s["point"],
    )
    return s


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--audit", type=Path)
    a = p.parse_args()
    if a.audit and len(a.paths) > 1:
        p.error("one run per custom audit location")
    for path in a.paths:
        evaluate(path, a.audit)
