"""Physically executable adaptation of information_gain_assembly_sweep (v6).

The latent variable per public cell is (tool, tx, ty, yaw). Unknown bijection.
Reuses v6 manifold inference, direction cones, multi-mode proposals, swept-free
space, posterior response prediction, axis support, symmetry and trial utility.
Each successful physical release locks exactly one station and adds an obstacle.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares, linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.special import softmax, xlogy

from . import manifold_v6 as mf
from . import stl_registration_v5 as registration
from .contact import unit
from .corridor import plan_probe
from .feature import DEPTH, feature
from .geometry import BOARD, bounds, rz, wrap
from .heading import DIRECTIONS, snap, supported, wall_window
from .heading import directions as heading_options
from .lookahead import release_plan
from .motion import GuardStop
from .probe import Probe

# Geometry ranking from the upstream FMB_small inventory, expressed by name.
# Neither file order in the mesh reader nor this order identifies a cell.
ORDER = ("star", "ao", "pentagon", "trible", "double", "L_shaped", "hexagonal", "rectangular", "oval")
SWEEP_INFO_WEIGHT = 0.35
SWEEP_NOVELTY_WEIGHT = 0.75


def voxel(points, spacing=0.65):
    p = np.asarray(points, float).reshape(-1, 2)
    if len(p) == 0:
        return p
    return p[np.sort(np.unique(np.floor(p / spacing).astype(int), axis=0, return_index=True)[1])]


def nearest(a, b, default=20.0):
    return cKDTree(np.asarray(b)).query(a)[0] if len(b) else np.full(np.shape(a)[:-1], default)


def direction(a):
    return np.array([np.cos(a), np.sin(a)])


@dataclass
class Match:
    cell: int
    kind: int
    pose: np.ndarray  # planar xy (mm), yaw (rad) in nominal fixture
    prob: float
    loss: float
    uncertainty: np.ndarray
    support: np.ndarray
    n: int
    q85: float
    shape_p: float
    assignment_p: float = 0.0
    accepted: bool = False
    trials: int = 0

    @property
    def pose_sigma(self):
        return float(np.sqrt(np.linalg.eigvalsh(self.uncertainty[:2, :2]).max()))

    @property
    def yaw_sigma(self):
        return float(np.sqrt(self.uncertainty[2, 2]))

    @property
    def confidence(self):
        return min(1.0, max(self.prob, self.assignment_p * 0.98))

    def print_short(self, t):
        return (
            f"{self.cell + 1} {t.stem:11s} {self.n:2d} [{self.pose[0]:6.2f},{self.pose[1]:6.2f},"
            f"{np.rad2deg(self.pose[2]):6.2f}] p={self.prob:.3f}/{self.assignment_p:.3f} "
            f"err85={self.q85:.3f} axes={self.support.tolist()} sd={self.pose_sigma:.2f}mm,"
            f"{np.rad2deg(self.yaw_sigma):.2f}deg {'READY' if self.accepted else ''}"
        )


def refine_fit(tool, profile, cell, poses, points, forces, free, top, widths, sigmas):
    # The v6 SDF Jacobian gives rigid 2-D updates shared by every component.
    segments = profile.segments[:, [0, 1, 2, 3, 4, 7]].copy()
    n = len(points)
    scales = np.clip(0.55 * sigmas, 0.095, 0.21)
    sample = free[np.linspace(0, len(free) - 1, min(len(free), 60), dtype=int)] if len(free) else free
    cloud = np.ascontiguousarray(np.vstack([points, sample]))
    ones = np.ones(len(cloud))
    ones[:n] = scales
    ones[n:] = 0.25

    def fun(z):
        return registration._residual(z, cloud, n, segments)[0] / ones

    def jac(z):
        return registration._residual(z, cloud, n, segments)[1] / ones[:, None]

    best = None
    for p0 in poses[:5]:
        sol = least_squares(
            fun, p0, jac=jac, x_scale=[5.0, 5.0, 0.30], max_nfev=28, loss="soft_l1", f_scale=1.5
        )
        pose = sol.x
        pose[2] = wrap(pose[2], tool.period)
        field = mf._project(pose[None, :], points, profile.segments)[0]
        e = field[:, 0]
        angles = np.arccos(np.clip(np.sum(field[:, 1:3] * forces, axis=1), -1, 1))
        direction_error = np.maximum(0.0, angles - widths)
        ef = mf._project(pose[None, :], sample, profile.segments)[0, :, 0] if len(sample) else np.zeros(1)
        et = mf._project(pose[None, :], top, profile.segments)[0, :, 0] if len(top) else np.zeros(0)
        # Insist on measured negative space and downweight occasional outliers.
        loss = (
            np.sum(np.log1p((e / 0.21) ** 2))
            + 0.5 * np.sum(np.log1p((direction_error / 0.19) ** 2))
            + 6.0 * np.mean(np.log1p((np.maximum(0.0, ef - 0.08) / 0.32) ** 2))
            + np.sum(np.minimum(5.0, np.log1p((np.maximum(0.0, -0.25 - et) / 0.55) ** 2)))
        )
        if best is not None and best.loss <= loss:
            continue
        ids = field[:, 3].astype(int)
        support = np.bincount(ids[abs(e) < 0.46], minlength=len(tool.tips))
        J = jac(pose)[:n]
        weight = 1.0 / (1.0 + (e / 0.27) ** 2)
        H = J.T @ (J * weight[:, None])
        C = np.linalg.inv(H + np.diag([0.01, 0.01, 0.5]))
        C = C * max(1.0, np.median(abs(e)) ** 2 / 0.09**2) + np.diag(
            [0.048**2, 0.048**2, np.deg2rad(0.10) ** 2]
        )
        best = Match(
            cell, tool.kind, pose, 0.0, float(loss), C, support, n, float(np.quantile(abs(e), 0.85)), 0.0
        )
    return best


class Track:
    def __init__(self, cell, cat, profiles):
        self.cell = cell
        self.cat = cat
        self.profiles = profiles
        self.points = []
        self.forces = []
        self.sigmas = []
        self.free = []
        self.top = []
        self.actions = []
        self.starts = []
        self.posterior = None
        self.matches = {}
        self.selected = None
        self.last_count = 0
        self.stale = 0
        self.grid = None
        self.blocked = []
        self.pockets = []
        self.traversed = []
        self.partial = []

    def add(self, r):
        self.actions.append(r.action)
        if not r.withdrawal.get("alert"):
            self.traversed.extend(getattr(r, "entry_trace", [])[::10])
        self.top.extend(r.top)
        self.free.extend(r.free)
        if len(r.free) >= 4:
            self.starts.append(np.asarray(r.free[0]))
            if len(r.sweep) > 14:
                self.starts.append(np.asarray(r.sweep[len(r.sweep) // 3]))
            # The centre of the below-plane cross sections is more likely
            # to admit a different tilt azimuth than the last extremal point.
            samples = np.asarray(r.free)
            ctr = np.mean(samples, axis=0)
            self.pockets.append(ctr)
            if len(samples) > 24:
                self.pockets.append(np.mean(samples[: len(samples) // 2], axis=0))
        elif r.kind == "obstructed_descent":
            self.blocked.append(r.action.start)
            if r.max_depth > 0.58:
                self.partial.append((r.action.start, r.action.direction, r.max_depth))
        new = False
        if (
            r.result.accepted
            and r.kind == "rim"
            and r.result.rank == 3
            and r.result.model == "point"
            and r.withdrawal.get("clear")
            and not r.withdrawal.get("alert")
        ):
            q = r.result.point[:2] - BOARD[:2]
            # Keep raw recontacts in the log, not as independent information.
            if (
                nearest(q, self.points) > 0.85
                and np.all(q >= bounds(self.cell)[0] - 3.5)
                and np.all(q <= bounds(self.cell)[1] + 3.5)
            ):
                self.points.append(q)
                self.sigmas.append(r.result.sigma)
                self.forces.append(r.result.force)
                new = True
        if new or (len(self.points) > 0 and (len(self.actions) % 3 == 0 or len(r.top) > 0)):
            self.fit()
        self.stale = 0 if new else self.stale + 1
        return new

    def fit(self):
        points = np.asarray(self.points)
        force = np.asarray(self.forces)
        free = voxel(self.free, 0.8)
        top = voxel(self.top, 0.85)
        planar = mf.unit_forces(force[:, :2], len(points))
        widths = mf.cone_widths(planar, force, friction=0.34)
        widths = np.minimum(np.pi / 2, widths + 0.065)
        planar[widths >= np.pi / 2] = 0.0
        warm = {}
        if self.posterior is not None:
            for k, p in zip(self.posterior.kinds, self.posterior.poses):
                warm.setdefault(k, []).append(p)
        for k, r in self.matches.items():
            warm.setdefault(k, []).append(r.pose)
        # Fixture tolerance is common to all candidates. Do not query a nominal hole pose.
        allowed = bounds(self.cell) + [[-3.9, -3.9], [3.9, 3.9]]
        posterior = mf.infer(self.profiles, points, planar, allowed, free, warm, widths=widths)
        if posterior is None or (len(points) >= 6 and len(np.unique(posterior.kinds)) < 2):
            # Many skew contacts or a corner can defeat the hard half-plane test.
            fallback = mf.infer(
                self.profiles, points, None, allowed, free, warm, widths=np.full(len(points), np.pi / 2)
            )
            if posterior is None:
                posterior = fallback
        else:
            fallback = None
        self.posterior = posterior
        self.matches = {}
        if posterior is None or len(points) < 3:
            return
        for k, tool in enumerate(self.cat):
            picks = posterior.poses[posterior.kinds == k]
            if fallback is not None and fallback is not posterior:
                picks = np.vstack([picks[:3], fallback.poses[fallback.kinds == k][:3]])
            if len(picks) == 0:
                continue
            self.matches[k] = refine_fit(
                tool,
                self.profiles[k],
                self.cell,
                picks,
                points,
                planar,
                free,
                top,
                widths,
                np.asarray(self.sigmas),
            )
        if not self.matches:
            return
        logits = np.full(9, -np.inf)
        for k, v in self.matches.items():
            logits[k] = -v.loss / max(1.6, len(points) / 6.0)
        probs = softmax(logits)
        for k, v in self.matches.items():
            v.prob = float(probs[k])
            v.shape_p = float(posterior.masses[k])
        # Preserve the multiple pose modes used in v6's active design, adjusting
        # shape mass only after the fit was checked against both free and blocked points.
        if len(points) >= 4:
            w = posterior.weights * (
                0.1 + 0.9 * probs[posterior.kinds] / np.maximum(posterior.masses[posterior.kinds], 1e-12)
            )
            posterior.weights = w / w.sum()
            posterior.masses = np.bincount(posterior.kinds, weights=posterior.weights, minlength=9)

    def choose(self, k, p):
        m = self.matches.get(k)
        self.selected = m
        if m is None:
            return
        m.assignment_p = p
        # All axes need evidence. The target must be tight enough to warrant a physical trial.
        m.accepted = bool(
            m.n >= 8
            and min(m.support) >= 2
            and m.q85 < 0.34
            and m.pose_sigma < 0.23
            and m.yaw_sigma < np.deg2rad(1.35)
            and m.confidence > 0.88
            and m.loss < 2.2 * m.n
        )

    def local_candidate(self, probe, placed, plane):
        if not self.starts:
            return None, {}
        n = len(self.points)
        lo, hi = bounds(self.cell)
        p = self.posterior
        best = self.selected
        history = self.actions
        starts = voxel(self.starts, 3.0)
        # The first verified descent and later successful starts are reusable pockets.
        # Generate spread rays and the 18 high-entropy v6 modes, including missing axes.
        candidates = []
        anchors = voxel(
            np.vstack([starts[:1], starts[-2:], np.asarray(self.pockets[-5:]).reshape(-1, 2)]), 1.8
        )
        inside = np.all((anchors >= lo + 0.4) & (anchors <= hi - 0.4), axis=1)
        if inside.any():
            anchors = anchors[inside]
        if n < 6 or self.stale > 1 or p is None:
            for centre in anchors:
                for d in DIRECTIONS:
                    ray = centre + np.arange(2.0, 28.0, 1.5)[:, None] * d
                    stay = np.all((ray >= lo - 1.0) & (ray <= hi + 1.0), axis=1)
                    ray = ray[stay]
                    if len(ray) < 2:
                        continue
                    gain = 0.0
                    unvisited = 0.0
                    if p is not None:
                        pred = p.predict(ray)
                        j = int(np.argmax(pred["hit"]))
                        location = ray[j]
                        gain = pred["information"][j] + 0.4 * pred["hit"][j]
                        unvisited = pred["unvisited"][j]
                    else:
                        location = ray[min(len(ray) - 1, 7)]
                    candidates.append((centre, d, location, gain, unvisited, "ray"))
        if p is not None and n >= 3:
            for prop in p.candidates(18, True):
                r = prop["rim"]
                d = unit(-prop["normal"])
                if np.linalg.norm(d) < 0.99:
                    continue
                # Starting inside the inferred cavity makes a lateral first-contact test possible.
                d = snap(d)
                a = r - d * 5.4
                if not (np.all(a > lo + 1.0) and np.all(a < hi - 1.0)):
                    continue
                candidates.append((a, d, r, prop["gain"], prop["unvisited"], "local"))
        if best is not None and n >= 4:
            # Ensure competing shapes and axes that the current best fit still lacks
            # receive actual tests. Points sampled from a template are never recorded.
            u = best.pose
            prof = self.profiles[best.kind]
            R = rz(u[2])[:2, :2]
            for idx, loop in enumerate(prof.loops):
                if best.support[idx] >= 2 and n < 7:
                    continue
                missing = int(best.support[idx] < 2)
                sites = prof.sites[prof.indices == idx] @ R.T + u[:2]
                normals = prof.normals[prof.indices == idx] @ R.T
                # A narrow passage can cut off a long approach after a release.
                # Offer a second origin on the SAME inward normal, and spread
                # the sites over the corresponding loop if a first attempt failed.
                ids = np.argsort(-nearest(sites, self.points))[:6]
                if self.stale:
                    extra = np.arange(0, len(sites), max(1, len(sites) // 20))
                    ids = np.unique(np.r_[ids, extra])
                for j in ids:
                    heading = snap(-normals[j])
                    for back in (5.4, 3.3) if self.stale else (5.4,):
                        a = sites[j] - back * heading
                        if np.all(a > lo + 0.75) and np.all(a < hi - 0.75):
                            candidates.append(
                                (
                                    a,
                                    heading,
                                    sites[j],
                                    0.64 + missing * 0.8,
                                    missing,
                                    "axis" if missing else "refine",
                                )
                            )
        if not candidates:
            return None, {}
        loc = np.stack([v[2] for v in candidates])
        d = np.stack([v[1] for v in candidates])
        x = np.stack([v[0] for v in candidates])
        gain = np.array([v[3] for v in candidates])
        unseen = np.array([v[4] for v in candidates])
        nov = 1.0 - np.exp(-nearest(loc, self.points) / 5.0)
        # Novel measured/swept volume, not the commanded paths of blocked probes.
        along = x[:, None, :] + (loc - x)[:, None, :] * np.linspace(0.0, 1.0, 9)[None, :, None]
        sw = np.mean(1.0 - np.exp(-nearest(along, voxel(self.free, 2.0)) / 2.2), axis=1)
        sep = np.stack(
            [
                np.linalg.norm(d - a.direction, axis=1) + 0.09 * np.linalg.norm(x - a.start, axis=1)
                for a in history
            ]
        ).min(0)
        overlap = 1.0 - np.exp(-(sep**2) / 0.29)
        permit = np.minimum(1.0, nearest(x, self.top) / 3.2)
        # Pose gain from the directional Fisher information increase.
        posegain = np.zeros(len(d))
        if best is not None:
            off = loc - best.pose[:2]
            J = np.c_[d, off[:, 0] * d[:, 1] - off[:, 1] * d[:, 0]]
            posegain = np.log1p(np.sum((J @ best.uncertainty) * J, axis=1) / 0.13**2)
        raw = gain + 0.1 * np.minimum(4.0, posegain) + SWEEP_INFO_WEIGHT * sw + 0.55 * unseen + 0.8 * nov
        score = raw * (0.12 + 0.88 * overlap) * (0.1 + 0.90 * permit) * (0.16 + 0.84 * nov)
        if n < 4:
            # A single point on a long edge cannot distinguish rotations.
            score += 0.55 * np.minimum(2.0, sep)
        if self.blocked:
            previous = np.asarray(self.blocked)
            near = np.linalg.norm(x[:, None] - previous[None], axis=2)
            score /= 1.0 + 0.42 * np.sum(np.exp(-0.5 * (near / 1.65) ** 2), axis=1)
        # Assess where the actual tilted solid can descend. A ray that would
        # begin on the opposite wall is poor even when the predicted rim is novel.
        feasible = np.ones(len(x))
        sweep_gain = np.zeros(len(x))
        if p is not None:
            side = np.stack([-d[:, 1], d[:, 0]], axis=1)
            # The same fixed physical section is used in the feasibility
            # estimate and the actual reach test. Include both clipped ends.
            cap = feature(probe.kind)
            tail = DEPTH / np.tan(cap.tilt)
            half = cap.width * 0.93
            stencil = np.stack(
                [x, x - tail * d, x + 0.55 * d, x - tail * d + side * half, x - tail * d - side * half],
                axis=1,
            )
            routes = x[:, None, :] + (loc - x)[:, None, :] * np.linspace(0.0, 1.15, 10)[None, :, None]
            measurements = np.concatenate((stencil, routes), axis=1)
            feasible[:] = 0.0
            mix = np.zeros((len(x), 11))
            for k, prof in enumerate(self.profiles):
                active = (p.kinds == k) & (p.weights > 1.0e-5)
                if not np.any(active):
                    continue
                fields = mf._project(p.poses[active], measurements.reshape(-1, 2), prof.segments)
                dist = fields[:, :, 0].reshape(-1, len(x), 15)
                feasible += p.weights[active] @ np.clip(
                    (0.2 - np.max(dist[:, :, :5], axis=2)) / 0.85, 0.0, 1.0
                )
                blocked = dist[:, :, 5:] >= -0.60
                first = np.where(blocked.any(2), np.argmax(blocked, axis=2), 10)
                for row, w in zip(first, p.weights[active]):
                    mix[np.arange(len(x)), row] += w
            sweep_gain = -np.sum(xlogy(mix, mix), axis=1)
            score = (score + 0.35 * sweep_gain) * (0.24 + 0.76 * feasible)
        # Do not let an uncertain map veto a previously free pocket forever.
        if self.stale >= 2:
            for j, v in enumerate(candidates):
                if v[-1] == "ray":
                    score[j] += 0.45 * nov[j] * overlap[j]
        score[np.any((x < 4.0) | (x > 160.5), axis=1)] = -1.0
        # The scores above shortlist executable *rays*. For v6 arbitration
        # distinguish a posterior proposal from its swept first-hit likelihood.
        # No unexecuted ray changes the map or any rejection likelihood.
        legal = np.flatnonzero((score > 0.0) & (sep > 0.045) & (nearest(x, self.top) > 0.42))
        if not len(legal):
            return None, {}
        ranked = legal[np.argsort(-score[legal], kind="stable")]
        # Re-evaluate the v6 information on the reachable local shortlist.
        # Recontacts and clear/blocked data are physical proposal filters.
        fields = p.predict(loc[ranked]) if p is not None else None
        attempts = 0
        for base in range(0, len(ranked), 18):
            batch = ranked[base : base + 18]
            proposals = []
            for k, index in enumerate(batch):
                j = base + k
                a, vec, rim, _, _, source = candidates[index]
                if fields is not None:
                    mi = fields["information"][j]
                    hit = fields["hit"][j]
                    proposal = mi + 0.65 * hit + 0.25 * fields["same"][j] + 0.55 * fields["unvisited"][j]
                    proposal *= (
                        (1.0 - np.exp(-nearest(rim, self.points) / 6.0))
                        * np.sqrt(hit)
                        * (0.5 + 0.5 * fields["coherence"][j])
                    )
                else:
                    mi = 0.0
                    proposal = 0.65 * nov[index]
                # Where the sweep begins on known material, do not plan an
                # idealized rim contact. For an empty posterior use spread rays.
                ij = mi + 0.10 * posegain[index] + SWEEP_INFO_WEIGHT * sweep_gain[index]
                value = float(proposal + 0.35 * (-np.expm1(-ij)))
                proposals.append((index, value, mi, float(proposal)))
            # Score ties and probability of reaching the wall are resolved at
            # proposal generation. The arbitration below uses the v6 scale.
            top = max(score[batch])
            proposals.sort(key=lambda t: -t[1] * (score[t[0]] / top) ** 1.25)
            for index, value, mi, proposal in proposals:
                j = base + int(np.flatnonzero(batch == index)[0])
                a, vec, rim, _, _, source = candidates[index]
                travel = min(32.0, np.linalg.norm(rim - a) + 12.0) if source != "ray" else 30.0
                accepted, forecast = wall_window(self, probe, a, vec, travel)
                if not accepted:
                    continue
                # v6's directed proposal is evaluated at the actual heading.
                # A proposed first hit may be wrong: retain room for recovery.
                choice = next(heading_options(self, a, vec, locked=True), None)
                if choice is None:
                    continue
                vec, heading = choice
                heading["footprint"] = forecast
                depth = probe_depth(probe, self.stale)
                cmd = Probe(self.cell, a, vec, 0.47, depth, float(travel), source, value)
                cmd.heading = heading
                needed = 2.2 if source == "ray" else max(2.0, float(np.linalg.norm(rim - a)) - 0.95)
                if forecast:
                    needed = max(2.0, forecast["first_exit_mm"] + 0.45)
                elif source == "ray" and fields is not None and fields["hit"][j] >= 0.40:
                    needed = max(needed, np.linalg.norm(rim - a) - 0.95)
                ok, count = plan_probe(probe, cmd, placed, plane, needed)
                attempts += count
                if not ok:
                    continue
                return cmd, dict(
                    mi=float(mi),
                    proposal_gain=proposal,
                    sweep_novelty=float(sw[index]),
                    pose_gain=float(posegain[index]),
                    sweep_ig=float(sweep_gain[index]),
                    feasibility=float(feasible[index]),
                    novelty=float(nov[index]),
                    unvisited=float(unseen[index]),
                    predicted=rim.tolist(),
                    count=len(candidates),
                    pose_tests=attempts,
                    physical_rank=base + 1,
                )
        return None, {}


def probe_depth(tool, stale):
    return DEPTH


def arbitration(global_score, local_score, priority, probability, information, confirmed, retries):
    """Upstream current_IG_assembly_sweep_v6.Policy.next, scalar arbitration."""
    ug = 0.0 if global_score is None else float(-np.expm1(-global_score))
    ctx = min(1.0, 2.0 * priority)
    ul = 0.0 if local_score is None else float(-np.expm1(-local_score) * (0.30 + 0.70 * ctx) + 0.60 * ctx)
    ua = (8.0 * probability + information) * (1.0 if confirmed else 0.80) / (1.0 + 0.16 * retries)
    return ug, ul, ua


@dataclass
class Decision:
    scope: str
    probe: Probe | None = None
    match: Match | None = None
    variant: object = None
    forecast: dict | None = None
    record: dict | None = None


class Policy:
    """One stock order, one continuing map, and a new decision on every trial."""

    def __init__(self, cat, seed):
        self.cat = cat
        self.profiles = tuple(mf.Profile(t.profile_dict()) for t in cat)
        self.order = [next(t.kind for t in cat if t.stem == stem) for stem in ORDER]
        self.tracks = [Track(c, cat, self.profiles) for c in range(9)]
        self.rng = np.random.RandomState(seed + 1907)
        self.visit = self.rng.permutation(9).tolist()
        for t in self.tracks:
            t.phase = float(self.rng.uniform(-np.pi, np.pi))
            t.visits = 0
        self.completed = set()
        self.locked = {}
        self.placed = []
        self.decisions = []
        self.plane = BOARD[2]
        self.retries = 0
        self.failures = []
        self.design = None
        self.sizing = None
        self.signature = None
        self.all_steps = 0
        # Public 8 mm v6 coverage grid. Project to public station cells only.
        gx, gy = np.meshgrid(np.arange(4.0, 164.5, 8.0), np.arange(4.0, 164.5, 8.0), indexing="ij")
        pool = np.c_[gx.ravel(), gy.ravel()]
        self.grid = pool[self.rng.permutation(len(pool))]
        self.gridcell = np.full(len(pool), -1)
        for c in range(9):
            lo, hi = bounds(c)
            self.gridcell[np.all((self.grid >= lo) & (self.grid < hi), axis=1)] = c

    @property
    def current_kind(self):
        return next((k for k in self.order if k not in self.completed), None)

    def condition(self):
        # Completed assignments are hard one-to-one locks. Do not query their
        # true pose after release or re-fit a locked station using later data.
        available = [k for k in range(9) if k not in self.completed]
        rows = []
        for t in self.tracks:
            if t.cell in self.locked:
                continue
            t.selected = None
            if t.posterior is not None and self.completed:
                p = t.posterior
                weight = p.weights * np.isin(p.kinds, available)
                if weight.sum() > 1.0e-14:
                    p.weights = weight / weight.sum()
                    p.masses = np.bincount(p.kinds, weights=p.weights, minlength=9)
                else:
                    t.posterior = None
            if any(k in t.matches for k in available):
                rows.append(t)
        if not rows:
            return
        cost = np.full((len(rows), len(available)), 48.0)
        for r, t in enumerate(rows):
            for j, k in enumerate(available):
                if k in t.matches:
                    cost[r, j] = min(46.0, -np.log(max(t.matches[k].prob, 1.0e-20)))
        idx, cols = linear_sum_assignment(cost)
        optimum = cost[idx, cols].sum()
        for i, j in zip(idx, cols):
            alt = cost.copy()
            alt[i, j] = 1.0e3
            a, b = linear_sum_assignment(alt)
            delta = alt[a, b].sum() - optimum
            rows[i].choose(available[j], float(1.0 / (1.0 + np.exp(-np.clip(delta, -40.0, 40.0)))))

    def update(self, response, scope):
        t = self.tracks[response.action.cell]
        if t.cell in self.locked:
            raise GuardStop("cannot alter a released station")
        t.visits += int(scope == "local")
        added = t.add(response)
        self.condition()
        self.retries = 0
        return added

    def priority(self, t):
        n = len(t.points)
        p = t.posterior
        m = t.selected
        held = (
            float(p.masses[self.current_kind]) if p is not None else 1.0 / max(1, 9 - len(self.completed))
        )
        entropy = min(1.0, p.entropy / np.log(12.0)) if p is not None else 1.0
        missing = m is not None and min(m.support) < 1
        need = max(entropy, 0.6 if n < 8 or missing else 0.4)
        if m is not None and m.accepted and m.kind != self.current_kind:
            need *= 0.12
        return float(need * (1.0 + 0.4 * held) * 24.0 / (24.0 + n) / np.sqrt(1.0 + 0.5 * t.visits))

    def coverage(self, tracks, tool):
        """Independent position/sweep novelty, using executed near-plane samples."""
        if not tracks:
            return None, {}
        byid = {t.cell: t for t in tracks}
        eligible = np.flatnonzero(np.isin(self.gridcell, list(byid)))
        grid = self.grid[eligible]
        owners = self.gridcell[eligible]
        history = [a.start for t in self.tracks for a in t.actions] + [
            x for t in self.tracks for x in t.traversed
        ]
        swept = [p for t in self.tracks for p in (t.free + t.top + t.points + t.blocked + t.traversed)]
        distance = nearest(grid, history, 12.0)
        position = distance / (distance + 4.0)
        # Evaluate a near-plane strip, including its sides, in the intended
        # sweep direction. Empty cells share a central, reachable first probe.
        angles = np.array([byid[c].phase + len(byid[c].actions) * 2.39996323 for c in owners])
        directions = np.c_[np.cos(angles), np.sin(angles)]
        strip = (
            grid[:, None, :]
            + directions[:, None, :] * np.array([-2.0, 0.0, 2.0, 4.0, 6.0, 8.0])[None, :, None]
        )
        dist = nearest(strip, voxel(swept, 1.3), 16.0)
        novel = (1.0 - np.exp(-dist / 5.0)).mean(1)
        scores = 0.50 * position + SWEEP_NOVELTY_WEIGHT * novel
        # A first probe in each new cell is restricted to that cell's central
        # grid site (clearance in a blind initial descent). After a first touch
        # the whole grid becomes available, except for perimeter datum strips.
        for t in tracks:
            lo, hi = bounds(t.cell)
            ix = np.flatnonzero(owners == t.cell)
            r = np.linalg.norm(grid[ix] - (lo + hi) * 0.5, axis=1)
            if not t.actions:
                scores[ix[r > r.min() + 1.0e-7]] = -1.0
            else:
                scores[ix[np.any((grid[ix] < lo + 5.0) | (grid[ix] > hi - 5.0), axis=1)]] = -1.0
            # An opening more than the whole entry budget away cannot
            # receive this cap. This cheap bound avoids forecasting 16
            # expensive sweeps at a site on a well-supported solid region.
            m = supported(t)
            if m is not None and not getattr(self, "unrestricted_forecast", False):
                profile = t.profiles[m.kind]
                sdf = mf._project(m.pose[None, :], grid[ix], profile.segments)[0, :, 0]
                scores[ix[sdf > 9.0]] = -1.0
        scores[distance < 1.6] = -1.0
        ranked = np.argsort(-scores, kind="stable")
        trials = 0
        for index in ranked:
            if scores[index] <= 0.0:
                break
            t = byid[owners[index]]
            for vec, heading in heading_options(t, grid[index], directions[index]):
                forecast = None
                if not getattr(self, "unrestricted_forecast", False):
                    valid, forecast = wall_window(t, tool, grid[index], vec, 29.0)
                    if not valid:
                        continue
                heading["footprint"] = forecast
                a = Probe(
                    t.cell,
                    grid[index],
                    vec,
                    0.47,
                    probe_depth(tool, t.stale),
                    29.0,
                    "global",
                    float(scores[index]),
                )
                a.heading = heading
                needed = max(3.0, forecast["first_exit_mm"] + 0.45) if forecast else 3.0
                ok, num = plan_probe(tool, a, self.placed, self.plane, needed)
                trials += num
                if ok:
                    return a, dict(
                        grid_count=len(grid),
                        global_poses=trials,
                        position_novelty=float(position[index]),
                        sweep_novelty=float(novel[index]),
                    )
        return None, dict(grid_count=len(grid), global_poses=trials)

    def trial_candidate(self):
        from profiles.sized import SizedDesign
        from profiles.sizing import estimate

        k = self.current_kind
        ready = [t for t in self.tracks if t.selected is not None and t.selected.accepted]
        active = next((t for t in ready if t.selected.kind == k and t.cell not in self.locked), None)
        if active is None:
            return None
        sig = tuple((t.cell, t.selected.kind, t.selected.n, *t.selected.pose) for t in ready)
        if self.signature != sig or self.design is None:
            # No partial assembly can consume information from a future probe.
            stations = [(self.cat[t.selected.kind], t.selected, t.points) for t in ready]
            self.sizing, updates = estimate(stations)
            fit = updates[k]
            self.design = SizedDesign(self.cat[k], fit, self.sizing)
            self.signature = sig
            # Carry over binary evidence to new pose estimates at physically
            # attempted world positions only. Unreachable sites are not misses.
            d = self.design
            for failed in self.failures:
                if failed.kind != k or failed.cell != fit.cell:
                    continue
                distances = np.linalg.norm(d.offsets + fit.pose[:2] - failed.xy, axis=1)
                j = int(np.argmin(distances))
                if distances[j] < 0.18 and abs(wrap(failed.yaw - fit.pose[2], self.cat[k].period)) < 0.035:
                    d.visited.append(j)
                    d.last = j
                    d.reject(failed.reason)
        return self.design

    def next(self):
        tool = self.cat[self.current_kind]
        open_tracks = [t for t in self.tracks if t.cell not in self.locked]
        design = self.trial_candidate()
        forecast = None
        choice = None
        look = None
        prob = info = 0.0
        confirmed = False
        match = None
        if design is not None:
            match = design.match
            design.excluded.clear()
            for _ in range(12):
                index = design.preview()
                if index is None:
                    raise GuardStop("no untried physical spiral point")
                forecast = design.merit(index)
                prob = forecast["probability"]
                info = forecast["binary_mi"]
                confirmed = bool(match.prob > 0.90 or match.shape_p > 0.90 or match.n >= 12)
                choice, look = release_plan(self, match, design.offsets[index])
                if choice is not None or look.get("critical_cells"):
                    break
                # Kinematically infeasible points are not physical failures.
                design.excluded.add(index)
            else:
                raise GuardStop("fixed-order access blocked for insertion or withdrawal")
            forecast["geometric_exclusions"] = sorted(design.excluded)
        unresolved = [t for t in open_tracks if t.selected is None or not t.selected.accepted]
        if match is not None:
            unresolved.append(self.tracks[match.cell])
        if look is not None and look.get("critical_cells"):
            unresolved = [t for t in unresolved if t.cell in look["critical_cells"]]
        glob, globnote = self.coverage(unresolved, tool)
        local = None
        localnote = {}
        priority = 0.0
        for tr in sorted((t for t in unresolved if t.starts), key=self.priority, reverse=True):
            local, localnote = tr.local_candidate(tool, self.placed, self.plane)
            if local is not None:
                priority = self.priority(tr)
                break
        ug, ul, raw = arbitration(
            glob.score if glob else None,
            local.score if local else None,
            priority,
            prob,
            info,
            confirmed,
            self.retries,
        )
        ua = raw if choice is not None else 0.0
        if choice and ua > max(ug, ul):
            scope = "assembly"
            cmd = None
            cell = match.cell
            forecast.update(
                spiral_index=index,
                section_confirmed=confirmed,
                retries=self.retries,
                utility=ua,
                sizing_support=len(self.sizing["changes"]),
                sizing_active=self.sizing["activated"],
            )
        else:
            if local and ul > ug:
                scope = "local"
                cmd = local
            elif glob:
                scope = "global"
                cmd = glob
            elif local:
                scope = "local"
                cmd = local
            else:
                raise GuardStop("no safe informative probe or trial remains")
            cell = cmd.cell
        self.all_steps += 1
        record = dict(
            step=self.all_steps,
            held=tool.kind,
            cell=cell,
            scope=scope,
            global_u=ug,
            local_u=ul,
            trial_u=ua,
            unmasked_trial_u=raw,
            global_score=glob.score if glob else None,
            local_score=local.score if local else None,
            priority=priority,
            probability=prob,
            binary_mi=info,
            section_confirmed=confirmed,
            retries=self.retries,
            ready=sum(bool(t.selected and t.selected.accepted) for t in open_tracks),
            locked=len(self.locked),
            source=cmd.source if cmd else "assembly",
            global_design=globnote,
            local_design=localnote,
            global_cell=glob.cell if glob else None,
            local_cell=local.cell if local else None,
            preprobe=look if choice is None else None,
        )
        if cmd is not None:
            self.decisions.append(record)
        return Decision(scope, cmd, match, choice, forecast, record)

    def release(self, match, obs):
        if match.kind != self.current_kind or match.cell in self.locked:
            raise GuardStop("inventory inconsistency")
        self.tracks[match.cell].selected = match
        self.completed.add(match.kind)
        self.locked[match.cell] = match.kind
        self.placed.append(obs)
        self.retries = 0
        self.design = None
        self.signature = None
        self.condition()
