"""Post-run only. Audit N1/entry/N3 geometry, commands and physical contact.

No collector or map access. The only truth inputs are saved by the separate
replay process. Manifold points are sampled witnesses, not a pressure centre.
"""

from collections import Counter

import numpy as np
from scipy.spatial.transform import Rotation

from blind.corridor import jaws, solid
from blind.feature import CAP_BACK, CAP_UP, DEPTH, SIDE_LIMIT, feature
from blind.geometry import BOARD, FLIP, rz
from blind.heading import BUDGET, DIRECTIONS, HEADINGS
from tools.movie_timeline import hand_tracks
from tools.v6_results import CAT, require, stats


def changes(phase):
    return np.flatnonzero(phase & ~np.r_[False, phase[:-1]])


def divergence(x):
    return float(np.max(np.abs(x), initial=0.0))


def grasp_rotations(joints):
    def rot(a, b, sgn=1):
        return Rotation.from_euler("ZY", np.c_[a, b * sgn]).as_matrix()

    return (
        rot(joints[:, 0], joints[:, 1])
        @ rot(joints[:, 2], joints[:, 3], -1)
        @ rot(joints[:, 4], joints[:, 5])
        @ Rotation.from_euler("z", joints[:, 6]).as_matrix()
        @ FLIP
    )


def forecast_evidence(e, tool):
    """Keep predictive path tests separate from measured entry and wall tests."""
    a = e["action"]
    fields = a["heading"].get("footprint") or {}
    design = e["decision"]["global_design"]
    fallback = bool(design.get("forecast_exhausted"))
    finer = bool(design.get("after_exhaustion"))
    spare = None
    if fields:
        clear, cross = fields["clear_at_mm"], fields["first_exit_mm"]
        spare = a["travel"] - cross
        require(
            not fallback
            and not finer
            and 0 <= clear <= BUDGET - 1.50
            and cross - clear >= (1.50 if clear else 0.75) - 1e-8
            and fields["prior_count"] >= 4
            and fields["forecast_kind"] in range(len(CAT))
            and fields["incidence"] >= (0.90 if len(tool.tips) > 1 else 0.48)
            and spare >= 0.45 - 1e-8,
            "inconsistent opening forecast or shortened corridor",
        )
    return dict(
        forecast=bool(fields),
        forecast_kind=fields.get("forecast_kind"),
        clear_at_mm=fields.get("clear_at_mm"),
        first_exit_mm=fields.get("first_exit_mm"),
        incidence=fields.get("incidence"),
        prior_count=fields.get("prior_count"),
        forecast_spare_mm=spare,
        forecast_exhausted=fallback,
        finer_grid=finer,
        available_mm=a["travel"],
    )


class Observer:
    def __init__(self, path, telemetry, plane):
        self.data = telemetry
        self.plane = plane
        self.target = hand_tracks(telemetry["q_goal"])
        self.target_rot = grasp_rotations(telemetry["q_goal"])
        with np.load(path / "audit.npz") as data:
            require(np.array_equal(telemetry["stamp"], data["stamp"][:-1]), "unpaired audit")
            self.heights = data["origin"][2]
            self.rigid = data["poses"]
            self.hands = hand_tracks(data["joints"].astype(float))
            joints = data["joints"][:, :7].astype(float)
            self.rot = grasp_rotations(joints)
            contact = data["active_manifold"]
            self.contact = contact[contact[:, 4] <= 0.003]
        self.points = np.rint((self.contact[:, 0] - telemetry["stamp"][0]) / 0.020).astype(int)
        require(np.all(np.diff(self.points) >= 0), "unordered physical contact archive")

    def open_entry(self, seed, status, trace):
        """Account for an aborted entry that cannot produce a closed probe event.

        Reconstruct the intent from the fixed orientation of the joint target.
        The independent audit below only checks the physical outcome. Its last
        undelivered pose is excluded, as in the closed-probe analysis.
        """
        d, dec = self.data, status["last_decision"]
        ph = d["phase"]
        if not (
            status["phase"] == "explore"
            and not status["complete"]
            and list(ph[-2:]) == ["ENTRY_SEARCH", "UNLOAD"]
        ):
            return None
        k = int(dec["held"])
        part, f = CAT[k], feature(k)
        first = int(changes(ph == "ENTRY_SEARCH")[-1])
        start = int(changes(ph[:first] == "N1")[-1])
        require((ph[start:first] == "N1").all() and first - start >= 4, "missing lead-in to entry")
        at = np.arange(start, len(ph))
        require(
            (ph[first:-1] == "ENTRY_SEARCH").all() and (d["kind"][at] == k).all(),
            "interruption outside a single continuous entry",
        )
        orientations = np.array([rz(np.deg2rad(v)) @ f.Q for v in HEADINGS])
        m = int(np.argmin(np.linalg.norm(orientations - self.target_rot[first], axis=(1, 2))))
        require(divergence(self.target_rot[at] - orientations[m]) < 2e-8, "unfixed direction")
        axis = DIRECTIONS[m]
        path = (self.target[at, :2] - self.target[first - 1, :2]) @ np.c_[axis, [-axis[1], axis[0]]]
        require(
            divergence(np.minimum(0, np.diff(path[:, 0]))) < 1e-6
            and divergence(path[:, 1]) <= SIDE_LIMIT + 1e-6
            and path[:, 0].max() <= BUDGET + 1e-6,
            "command outside entry range",
        )
        body = self.rigid[at, k].astype(float)
        h = body[:, :3] * 1000.0
        mat = Rotation.from_quat(body[:, 3:]).as_matrix()
        gap = h[:, 2] - self.heights + (mat[:, 2] @ f.rest.T).min(axis=1)
        shoulder = np.vstack(solid(k)[len(part.tips) :])
        shoulder_gap = h[:, 2] - self.heights + (mat[:, 2] @ shoulder.T).min(axis=1)
        jaw_gap = self.hands[at, 2] - self.heights + (self.rot[at, 2] @ np.vstack(jaws(False)).T).min(1)
        selected = (self.points >= start) & (self.points < len(ph)) & (self.contact[:, 5] == k)
        ix = self.points[selected] - start
        local = np.einsum("ni,nij->nj", self.contact[selected, 1:4] - h[ix], mat[ix])
        back = (f.tip - local) @ rz(-np.deg2rad(f.angle))[0]
        up = local[:, 2] - f.tip[2]
        outside = np.count_nonzero((back > CAP_BACK + 0.05) | (up > CAP_UP + 0.05))
        z = self.plane - d["p"][at, 2] - (d["R"][at, 2] @ part.rim.T).min(1)
        force = d["force"][at]
        moment = np.linalg.norm(d["moment"][at], axis=1)
        opposing = -force[:, :2] @ axis
        # This description of the measured history is not an active guard.
        # All values come from existing load, depth and persistence settings.
        side_loaded = (
            (ph[at] == "ENTRY_SEARCH")
            & (z >= 0.48)
            & (opposing > 0.080)
            & (np.abs(force[:, 2]) < 0.085)
            & (moment > 1.8)
        )
        triple = np.flatnonzero(np.convolve(side_loaded.astype(int), np.ones(3), mode="valid") == 3) + 2
        for row in trace:
            frame = row["frame"]
            if frame < start:
                continue
            j = frame - start
            row.update(
                heading_deg=HEADINGS[m],
                along_mm=path[j, 0],
                lateral_mm=path[j, 1],
                goal_dz_mm=self.target[frame, 2] - self.target[frame - 1, 2],
                opposing_N=opposing[j],
                side_loaded=side_loaded[j],
                audit_outside_gap_mm=gap[j],
            )
        return dict(
            seed=seed,
            step=dec["step"],
            station=dec["cell"] + 1,
            tool=part.stem,
            heading_deg=HEADINGS[m],
            entry_ticks=len(ph) - first - 1,
            n1_last_s=d["stamp"][first - 1],
            n1_depth_mm=z[first - start - 1],
            n1_three_loads_N=np.linalg.norm(d["force"][first - 3 : first], axis=1),
            n1_three_moments_Nmm=moment[first - start - 3 : first - start],
            last_goal_change_rad=divergence(d["q_goal"][-1] - d["q_goal"][-2]),
            entry_along_mm=path[-2, 0],
            entry_lateral_mm=path[-2, 1],
            first_three_loaded_ms=int((triple[0] - len(at) + 1) * 20) if len(triple) else None,
            min_physical_gap_mm=gap.min(),
            min_shoulder_mm=shoulder_gap.min(),
            min_gripper_mm=jaw_gap.min(),
            sampled_contacts=len(ix),
            outside_contacts=outside,
        )

    def extract(self, seed, e):
        data = self.data
        ph, stamp = data["phase"], data["stamp"]
        a, heading, rec = e["action"], e["action"]["heading"], e["entry"]
        k, d = e["decision"]["held"], np.asarray(a["direction"])
        f, t, plan = feature(k), CAT[k], a["plan"]
        r = np.c_[d, [-d[1], d[0]]]
        m = int(np.argmax(DIRECTIONS @ d))
        require(
            np.allclose(d, DIRECTIONS[m], rtol=0, atol=1.0e-10) and heading["deg"] == HEADINGS[m],
            "not a v6 direction",
        )
        Q = rz(np.deg2rad(heading["deg"])) @ f.Q
        require(
            plan["vertex"] == f.index
            and plan["shaft"] == f.shaft
            and np.allclose(f.tip, plan["tip"])
            and a["tilt"] == f.tilt
            and abs(a["depth"] - DEPTH) < 1.0e-8
            and a["offset"] == 0.0
            and np.allclose(Q, plan["R"], rtol=0, atol=1e-10)
            and plan["certified_clearance_mm"] >= 2 * DEPTH,
            "support or orientation changed",
        )
        i, j = np.searchsorted(stamp, [e["start_stamp"], e["withdrawal"]["start_s"]], side="right")
        phases = ph[i:j]
        at = np.flatnonzero(np.isin(phases, ["N1", "ENTRY_SEARCH", "N3", "N4"])) + i
        at3 = np.flatnonzero(phases == "N3") + i
        at1 = changes(phases == "N1") + i
        ent = np.flatnonzero(phases == "ENTRY_SEARCH") + i
        require(len(at1) and len(at1) == len(e["renewals"]) + 1, "unlogged descent")
        require((e["initial"] != "free") == bool(rec), "skipped entry check")
        require(len(ent) == (rec["ticks"] if rec else 0), "missing entry packets")
        decision = np.searchsorted(stamp, rec["start_s"]) if rec else None
        if rec and not len(ent):
            # An immediate safety veto has a decision but no command. Do
            # not invent an ENTRY_SEARCH packet in the event stream.
            require(
                rec["reason"] in {"entry_grip_or_clearance", "entry_overload", "entry_guard"}
                and not rec["qualified"]
                and not rec["travel_mm"]
                and not e["added"]
                and e["withdrawal"]["alert"]
                and rec["start_s"] == rec["end_s"]
                and stamp[decision] == rec["start_s"]
                and ph[decision] == "N1"
                and decision == at[-1]
                and ph[decision + 1] == "UNLOAD",
                "empty certification did not lead to an immediate safety stop",
            )
        require(bool(len(at3)) == (not rec or rec["qualified"]), "scan without entry")
        require(not e["added"] or len(at3), "admission without scan")
        # Joint targets reconstruct the requested tool pose. Compliance of
        # the grasp then produces a separate measured and simulated motion.
        pos = self.target
        base = np.r_[BOARD[:2] + a["start"], self.plane] - Q @ f.tip
        scan = (pos[at3, :2] - base[:2]) @ r
        pre4 = at[ph[at] != "N4"]
        side = divergence((pos[pre4, :2] - base[:2]) @ r[:, 1])
        require(side <= SIDE_LIMIT + 1e-6, "outside lateral tube")
        require(divergence(self.target_rot[pre4] - Q) < 2.0e-8, "rotated the selected cap before pivot")
        require(
            not len(scan) or (np.min(scan[:, 0]) >= -1e-6 and np.max(scan[:, 0]) <= a["travel"] + 1e-6),
            "outside longitudinal tube",
        )
        dz = divergence(pos[at3, 2] - base[2] + DEPTH)
        require(dz < 1.0e-6, "vertical command moved in N3")
        tail = None
        if rec and len(ent):
            require(
                (np.diff(ent) == 1).all()
                and len(ent) == rec["ticks"]
                and ph[ent[0] - 1] == "N1"
                and stamp[ent[0] - 1] == rec["start_s"]
                and stamp[ent[-1]] == rec["end_s"]
                and rec["travel_mm"] <= min(a["travel"], BUDGET) + 1e-7,
                "invalid compliant segment",
            )
            path = (pos[ent, :2] - base[:2]) @ r
            require(
                abs(path[-1, 0] - rec["travel_mm"]) < 1.0e-6
                and np.min(np.diff(np.r_[0.0, path[:, 0]])) >= -1.0e-6,
                "incorrect surface progression",
            )
            if rec["qualified"]:
                tail = ent[-4:]
                depths = self.plane - data["p"][tail, 2] - (data["R"][tail, 2] @ t.rim.T).min(1)
                require(
                    len(tail) == 4
                    and rec["proof_ticks"] == 4
                    and (depths >= 0.48).all()
                    and (np.linalg.norm(data["force"][tail], axis=1) <= 0.075).all()
                    and (np.linalg.norm(data["moment"][tail], axis=1) <= 1.8).all()
                    and np.min(data["squeeze"][tail]) >= 0.31
                    and np.max(data["slip"][tail]) <= 0.35
                    and np.min(data["patch_floor"][tail]) >= 0.80
                    and np.max(data["differential"][tail]) <= 0.025
                    and np.max(data["rms"][tail]) <= 0.034
                    and np.max(abs(pos[tail, 2] - base[2] + DEPTH)) < 1e-6
                    and divergence(np.diff(path[-5:, 0])) < 1e-6
                    and at3[0] == ent[-1] + 1
                    and np.linalg.norm(pos[ent[-1]] - pos[at3[0]]) < 1.0e-6,
                    "invalid drop or discontinuous scan",
                )
            elif rec["reason"] == "entry_boundary":
                require(abs(path[-1, 0] - rec["limit_mm"]) < 1e-6, "early boundary")
        # Minimum over all boundary vertices AND the intersections imposed
        # by the cap definition. Flange and gripper follow their own pose.
        body = self.rigid[at, k].astype(float)
        H = body[:, :3] * 1e3
        M = Rotation.from_quat(body[:, 3:]).as_matrix()
        min_gap = H[:, 2] - self.heights + (M[:, 2] @ f.rest.T).min(1)
        shoulder = np.vstack(solid(k)[len(t.tips) :])
        gap_shoulder = H[:, 2] - self.heights + (M[:, 2] @ shoulder.T).min(1)
        gap_grip = self.hands[at, 2] - self.heights + (self.rot[at, 2] @ np.vstack(jaws(False)).T).min(1)
        depth = self.heights - H[:, 2] - (M[:, 2] @ t.rim.T).min(1)
        max_ang = np.rad2deg(Rotation.from_matrix(M[ph[at] != "N4"] @ Q.T).magnitude()).max()
        tail_depth = depth[np.searchsorted(at, tail)] if tail is not None else None
        mask = ph[at] == "N3"
        d3 = depth[mask]
        enc = self.plane - data["p"][at3, 2] - (data["R"][at3, 2] @ t.rim.T).min(1)
        # A blocked re-descent can also leave a bracket. Only count a
        # bracket whose second sample belongs to the horizontal N3 search.
        onset = np.searchsorted(stamp, e["bracket"][-1]) if e["bracket"] else None
        wall = bool(onset is not None and onset in at3)
        if wall:
            require(stamp[onset] == e["bracket"][-1], "unpaired N3 onset")
        require(not e["added"] or wall, "no lateral bracket for a retained point")
        # Check each reported witness on the held part. 0.05 mm allows for
        # reporting precision at surfaces, not a change to the design margin.
        p, q = np.searchsorted(self.points, [at[0], at[-1] + 1])
        action_indices = self.points[p:q]
        use = (self.contact[p:q, 5] == k) & np.isin(action_indices, at)
        samples = self.contact[p:q][use]
        frames = action_indices[use]
        count = outside = 0
        far_back = far_up = None
        if len(samples):
            ids = np.searchsorted(at, frames)
            local = np.einsum("ni,nij->nj", samples[:, 1:4] - H[ids], M[ids])
            back = (f.tip - local) @ rz(-np.deg2rad(f.angle))[0]
            up = local[:, 2] - f.tip[2]
            outside = int(((back > CAP_BACK + 0.05) | (up > CAP_UP + 0.05)).sum())
            count = len(samples)
            far_back = float(max(back))
            far_up = float(max(up))
        # Check whether a multi-shaft feature stayed isolated in the sampled poses.
        also = None
        if len(t.tips) > 1:
            other = np.vstack(
                [np.c_[q - t.h[:2], np.full(len(q), -t.h[2])] for i, q in enumerate(t.tips) if i != f.shaft]
            )
            also = np.min(H[:, 2] - self.heights + (M[:, 2] @ other.T).min(1))
        preload = lateral = fluctuation = alignment = None
        if e["support"] and len(e["support"]["ts"]) >= 3:
            pre = np.searchsorted(stamp, e["support"]["ts"][:3])
            require(np.all(ph[pre] == "N3"), "non-scan preload")
            force = data["force"][pre]
            med = np.median(force, axis=0)
            lateral = float(np.linalg.norm(med[:2]))
            fluctuation = float(np.max(np.linalg.norm(force - med, axis=1)))
            alignment = float(-med[:2] @ d / lateral)
            preload = int(len(np.intersect1d(frames, pre)))
        return dict(
            seed=seed,
            step=e["decision"]["step"],
            event=e["num"],
            station=a["cell"] + 1,
            tool=t.stem,
            scope=e["decision"]["scope"],
            source=a["source"],
            **forecast_evidence(e, t),
            heading_deg=heading["deg"],
            direction_mode=heading["mode"],
            slide_rank=heading["rank"],
            entry_gain_mm=heading["metrics"][2],
            locked=heading["proposal_axis"],
            on_best_gain=abs(heading["metrics"][2] - heading["best_gain_mm"]) < 1.0e-8,
            fixed_vertex=f.index,
            feature_shaft=f.shaft,
            tilt_deg=np.rad2deg(f.tilt),
            nominal_gap_mm=plan["outside_clearance_mm"],
            certified_mm=plan["certified_clearance_mm"],
            initial=e["initial"],
            n1_descents=len(at1),
            entry_search=bool(rec),
            entry_qualified=bool(rec and rec["qualified"]),
            entry_reason=rec["reason"] if rec else None,
            entry_frames=len(ent),
            entry_start_s=stamp[ent[0]] if len(ent) else None,
            entry_decision_s=rec["start_s"] if rec else None,
            entry_end_s=stamp[ent[-1]] if len(ent) else None,
            entry_mm=rec["travel_mm"] if rec else 0.0,
            entry_limit_mm=rec["limit_mm"] if rec else None,
            initial_depth_mm=rec["initial_depth_mm"] if rec else None,
            final_depth_mm=rec["final_depth_mm"] if rec else None,
            peak_entry_N=rec["peak_N"] if rec else None,
            entry_samples=rec["supports"] if rec else 0,
            physical_depth_entry_mm=depth[at == ent[-1]][0] if len(ent) else None,
            min_four_physical_depth_mm=tail_depth.min() if tail_depth is not None else None,
            pre_pivot_rotation_error_deg=max_ang,
            other_shaft_mm=also,
            scan=bool(len(at3)),
            scan_frames=len(at3),
            scan_range_mm=float(np.ptp(scan[:, 0])) if len(scan) else None,
            final_along_mm=scan[-1, 0] if len(scan) else None,
            wall_onset=wall,
            wall_along_mm=(float((pos[onset, :2] - base[:2]) @ d) if wall else None),
            z_command_error_mm=dz if len(scan) else None,
            side_command_mm=side,
            min_scan_depth_mm=enc.min() if len(enc) else None,
            max_scan_depth_mm=enc.max() if len(enc) else None,
            min_physical_depth_mm=d3.min() if len(d3) else None,
            max_physical_depth_mm=d3.max() if len(d3) else None,
            physical_span_mm=np.ptp(d3) if len(d3) else None,
            physical_gap_mm=min_gap.min(),
            min_shoulder_mm=gap_shoulder.min(),
            min_gripper_mm=gap_grip.min(),
            sampled_contacts=count,
            outside_contacts=outside,
            max_back_mm=far_back,
            max_up_mm=far_up,
            preload_contacts=preload,
            preload_lateral_N=lateral,
            preload_variation_N=fluctuation,
            alignment=alignment,
            pivot=bool(e["support"]),
            accepted=e["result"]["accepted"],
            added=e["added"],
            alert=e["withdrawal"]["alert"],
            outcome=e["withdrawal"]["limit_reason"] if e["withdrawal"]["alert"] else e["result"]["reason"],
        )


def summary(a):
    def counts(group):
        return dict(
            probes=len(group),
            n1=sum(v["n1_descents"] for v in group),
            entry=sum(v["entry_search"] for v in group),
            qualified=sum(v["entry_qualified"] for v in group),
            scanned=sum(v["scan"] for v in group),
            pivots=sum(v["pivot"] for v in group),
            accepted=sum(v["accepted"] for v in group),
            kept=sum(v["added"] for v in group),
            recovered=sum(v["added"] and v["entry_qualified"] for v in group),
            alerts=sum(v["alert"] for v in group),
            entry_mm=sum(v["entry_mm"] for v in group),
            entry_s=sum(v["entry_frames"] for v in group) * 0.02,
        )

    def distribution(group, names):
        return {k: stats(v[k] for v in group if v[k] is not None) for k in names.split()}

    def grouped(k):
        return {str(i): counts([r for r in a if r[k] == i]) for i in sorted({r[k] for r in a})}

    certified = [v for v in a if v["entry_qualified"]]
    forecast = [v for v in a if v["forecast"]]
    return dict(
        total=counts(a),
        by_tool=grouped("tool"),
        by_initial=grouped("initial"),
        by_seed=grouped("seed"),
        by_scope=grouped("scope"),
        by_direction=grouped("direction_mode"),
        forecast=dict(
            screened=counts(forecast),
            multi=counts([v for v in forecast if v["other_shaft_mm"] is not None]),
            unscreened_regular=counts(
                [v for v in a if not (v["forecast"] or v["forecast_exhausted"] or v["finer_grid"])]
            ),
            retry=counts([v for v in a if v["forecast_exhausted"]]),
            finer=counts([v for v in a if v["finer_grid"]]),
            distances=distribution(
                forecast, "clear_at_mm first_exit_mm incidence prior_count forecast_spare_mm"
            ),
        ),
        entry_results=Counter(v["entry_reason"] for v in a if v["entry_search"]),
        outcomes=Counter(v["outcome"] for v in a),
        on_recovery=Counter(v["outcome"] for v in certified),
        boundary_hits=sum(r["entry_reason"] == "entry_boundary" for r in a),
        drops=distribution(
            certified,
            "entry_mm final_depth_mm physical_depth_entry_mm min_four_physical_depth_mm peak_entry_N",
        ),
        scans=distribution(
            [v for v in a if v["scan"]],
            "z_command_error_mm side_command_mm physical_span_mm min_scan_depth_mm max_scan_depth_mm min_physical_depth_mm max_physical_depth_mm",
        ),
        physical=distribution(
            a,
            "certified_mm physical_gap_mm other_shaft_mm pre_pivot_rotation_error_deg min_shoulder_mm min_gripper_mm max_back_mm max_up_mm",
        ),
        preload=distribution(
            [v for v in a if v["added"]], "preload_contacts preload_lateral_N preload_variation_N alignment"
        ),
        reported_points=sum(r["sampled_contacts"] for r in a),
        outside=sum(v["outside_contacts"] for v in a),
        below_clearance=sum(
            min(v["physical_gap_mm"], v["min_shoulder_mm"], v["min_gripper_mm"]) < 1.28 for v in a
        ),
        direction_checks=dict(
            count=len(a),
            locked=sum(r["locked"] for r in a),
            first_rank=sum(r["slide_rank"] == 1 for r in a),
            best_effective=sum(r["on_best_gain"] for r in a),
        ),
        preload_ticks=Counter(v["preload_contacts"] for v in a if v["added"]),
    )
