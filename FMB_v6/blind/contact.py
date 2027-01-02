"""Contact episodes, no-slip pivot and CAD-conditioned square-root factor graph.

Shared by Isaac Sim and the ROS 2 node. Geometric prior = held solid and a
calibrated supporting plane only. Coordinates in the robot base and pin H frame.
There is no board mesh, hole pose or PhysX access in this module.
"""

from dataclasses import dataclass, field

import numpy as np

from .tactile import patch_warning, rotation_delta


def skew(v):
    x, y, z = v
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def unit(v):
    return v / max(1e-12, float(np.linalg.norm(v)))


def section(tool, y, plane):
    """Intersect the extruded known pin with the *measured* entrance plane.
    Valid for shallow single-lobe contact only. Each tip is clipped to the
    half-space below the plane, then projected along the shaft direction.
    Returns closed sections implicitly, and the length of the lowest feature.
    """
    axis = y.R[:, 2]
    out = []
    if axis[2] < 0.65:
        return out
    for loop in tool.tips:
        v = np.c_[loop, np.zeros(len(loop))] - tool.h
        dist = y.p[2] - plane + v @ y.R[2]
        inside = dist <= 0.0
        if not inside.any() or -dist.min() > tool.depth * axis[2] - 0.5:
            continue
        # More than one disconnected section could arise on a non-convex pin.
        # Never connect those with an artificial segment.
        crosses = inside != np.roll(inside, -1)
        if crosses.sum() > 2:
            return []
        if inside.all():
            u = v
        else:
            a = np.flatnonzero(crosses & ~inside)[0]
            b = np.flatnonzero(crosses & inside)[0]

            def hit(i):
                j = (i + 1) % len(v)
                return v[i] + (v[j] - v[i]) * dist[i] / (dist[i] - dist[j])

            u = np.vstack((hit(a), v[np.arange(a + 1, a + 1 + (b - a) % len(v)) % len(v)], hit(b)))
        w = y.transform(u)
        out.append(w + ((plane - w[:, 2]) / axis[2])[:, None] * axis)
    return out


def support_seed(tool, y, plane, force, travel):
    """A starting feature, not a confirmed contact. Broad supports remain lines."""
    cuts = section(tool, y, plane)
    if len(cuts) != 1:
        return None
    poly = cuts[0]
    d = unit(np.asarray(travel, float)[:2])
    f = unit(np.asarray(force, float)[:2])
    if -f @ d < 0.22:
        return None
    out = unit(-f + 0.08 * d)
    proj = poly[:, :2] @ out
    arc = poly[proj >= proj.max() - 0.055]
    width = float(np.linalg.norm(np.ptp(arc[:, :2], axis=0)))
    # Use a broad support band to avoid pulling the graph towards one mesh vertex.
    normal = np.r_[out, 0.0]
    tangent = np.r_[-out[1], out[0], 0.0]
    return dict(p=arc.mean(0), n=normal, t=tangent, width=width, poly=poly)


@dataclass
class Result:
    accepted: bool = False
    reason: str = "unavailable"
    model: str = "unknown"
    point: np.ndarray = field(default_factory=lambda: np.full(3, np.nan))
    local: np.ndarray = field(default_factory=lambda: np.full(3, np.nan))
    direction: np.ndarray = field(default_factory=lambda: np.zeros(3))
    force: np.ndarray = field(default_factory=lambda: np.zeros(3))
    sigma: float = np.inf
    sweep_deg: float = 0.0
    smin: float = 0.0
    rank: int = 0
    drift: float = np.inf
    torque_rms: float = np.inf
    closure: float = np.inf
    span: float = 0.0
    n: int = 0
    motion_only: np.ndarray = field(default_factory=lambda: np.full(3, np.nan))
    geometry_only: np.ndarray = field(default_factory=lambda: np.full(3, np.nan))
    off_cad: float = 0.0
    unconstrained: np.ndarray = field(default_factory=lambda: np.full(3, np.nan))
    covariance: np.ndarray = field(default_factory=lambda: np.full((3, 3), np.nan))
    quality: str = "unobservable"
    tangent_offset: float = 0.0
    tangent_mad: float = 0.0
    tangent_weight: float = 0.0
    return_deg: float = 0.0
    relative_rank: float = 0.0
    graph_surface: np.ndarray = field(default_factory=lambda: np.full(3, np.nan))


def rotation_observability(ys):
    # Centre to eliminate the shared world point without giving the first frame extra weight.
    R = np.stack([y.R for y in ys])
    p = np.stack([y.p for y in ys])
    A = (R - R.mean(0)).reshape(-1, 3)
    b = (p.mean(0) - p).ravel()
    q, _, _, s = np.linalg.lstsq(A, b, rcond=1e-7)
    sweep = max(np.linalg.norm(rotation_delta(a @ R[0].T)) for a in R)
    return s, float(np.rad2deg(sweep)), p.mean(0) + R.mean(0) @ q


def _factors(ys, seed, plane, model="point", stick=True, moment=True):
    """Reduced graph x=(object point q, base point p, constant torque bias b).

    Marker pose nuisance variables are eliminated at their fit. Foc and Fcc
    share a 3-vector through R_i q + t_i - p. Lines constrain only their normal
    plane and axial torque. Planar geometry and tactile calibration are soft.
    """
    rows = []
    rhs = []
    ref = seed["p"]
    t = seed["t"]
    n = seed["n"]

    def add(Q, P, B, r, sigma):
        r = np.atleast_1d(r)
        Z = np.zeros((len(r), 3))
        L = np.hstack([Z if a is None else np.atleast_2d(a) for a in (Q, P, B)])
        sig = np.broadcast_to(sigma, (len(r),))
        rows.append(L / sig[:, None])
        rhs.append(r / sig)

    eye = np.eye(3)
    z = eye[2]
    line = model == "line"
    basis = np.stack([n, z]) if line else eye
    # Tilt support, vertical calibration, line gauge. Gauge never counted as point information.
    add(None, [n, t, z], None, [n @ ref, t @ ref, plane], [0.115, 8.0 if line else 0.64, 0.055])
    add(None, None, eye, np.zeros(3), [0.28, 0.28, 0.085])
    ob = ys[0].R.T @ (ref - ys[0].p)
    add(eye, None, None, ob, 4.0 if not line else 10.0)
    for i, y in enumerate(ys):
        if stick or i == 0:
            sig = np.hypot(0.038, 1.3 * y.rms)
            add(basis @ y.R, -basis, None, -basis @ y.p, sig)
        if moment:
            # M_i = (R_i q) × F_i + b. Project for a line. Axial height
            # error is small here, lateral-force noise is magnified by the lever.
            A = -skew(y.force) @ y.R
            if line:
                add(t @ A, None, t, t @ y.moment, 0.85)
            else:
                add(A, None, eye, y.moment, [0.93, 0.55, 0.18])
    A = np.vstack(rows)
    b = np.concatenate(rhs)
    x = np.r_[ob, ref, np.zeros(3)]
    for _ in range(6):
        e = A @ x - b
        w = np.sqrt(np.minimum(1.0, 1.5 / np.maximum(np.abs(e), 1.0e-10)))
        L = w[:, None] * A
        x = np.linalg.lstsq(L, w * b, rcond=1.0e-10)[0]
    cov = np.linalg.pinv(L.T @ L, rcond=1e-10)[3:6, 3:6]
    return x, cov


def surface_projection(points, query):
    edges = np.roll(points, -1, axis=0) - points
    vv = np.maximum(1e-14, (edges * edges).sum(1))
    h = points + edges * np.clip(((query - points) * edges).sum(1) / vv, 0.0, 1.0)[:, None]
    return h[np.argmin(np.sum((h - query) ** 2, axis=1))]


def spatial_torque(ys, seed):
    """Robust tangent offset from a wrench at the measured H of each frame.

    M_H - (p_seed - H) × F = alpha (t × F). For a horizontal contact the
    z equation has a short lever on force noise. Use a weighted median-like
    robust location only if the projection is observable. A wide spread or
    an inconsistency between axes turns correction off. No extra information
    is credited in the covariance for this use of correlated tactile data.
    """
    f = np.stack([y.force for y in ys])
    p = np.stack([y.p for y in ys])
    m = np.stack([y.moment for y in ys])
    residual = m - np.cross(seed["p"] - p, f)
    d = np.cross(seed["t"], f)
    W = np.array([0.15, 0.15, 1.0])
    info = (W * d * d).sum(axis=1)
    valid = (info > 0.18**2) & (np.linalg.norm(f[:, :2], axis=1) > 0.2)
    if np.sum(valid) < 12:
        return 0.0, 0.0, 0.0
    delta = (W * residual * d).sum(axis=1)[valid] / info[valid]
    alpha = float(np.median(delta))
    mad = 1.4826 * float(np.median(np.abs(delta - alpha)))
    a, b = np.array_split(delta, 2)
    jump = abs(np.median(a) - np.median(b))
    reliability = float(0.82 / (1.0 + (mad / 0.5) ** 2 + (jump / 0.28) ** 2))
    if abs(alpha) > 2.0 or mad > 0.65 or jump > 0.42:
        reliability = 0.0
    return alpha, mad, reliability


class Episode:
    """One fixed support. Never reuse an N1 centroid as an N3/N4 rim point."""

    def __init__(self, tool, plane, seed, *, model="point", onset=None):
        self.tool = tool
        self.plane = plane
        self.seed = seed
        self.model = model
        self.onset = onset
        self.frames = []
        self.failure = ""
        self.origin = None
        self.checkpoint = 0

    def evaluate(self, y):
        if not np.isfinite(
            np.r_[y.stamp, y.p, y.R.ravel(), y.force, y.moment, y.rms, y.slip, y.squeeze]
        ).all():
            return "invalid"
        if y.rms > 0.052 or min(y.squeeze) < 0.31 or y.slip > 0.66:
            return "grip_slip"
        rim = self.seed.get("poly") is not None
        if rim and patch_warning(y):
            return "patch_warning"
        if np.linalg.norm(y.force) < 0.13:
            return "unload"
        if np.linalg.norm(y.force) > 2.45:
            return "overload"
        if rim and (np.linalg.norm(y.force) > 0.58 or y.slip > 0.35 or np.linalg.norm(y.moment) > 24):
            return "pivot_load"
        if not self.frames:
            return ""
        if not 0.0 < y.stamp - self.frames[-1].stamp <= 0.055:
            return "stale"
        # Test against the PREVIOUS support before a frame can enter the graph.
        residual = y.transform(self.origin) - self.seed["p"]
        if self.model == "line":
            residual -= self.seed["t"] * (self.seed["t"] @ residual)
        if np.linalg.norm(residual) > 0.39:
            return "moving_support"
        if rim:
            # An abrupt change may precede the large-drift rejection. Test
            # the old material identity, never re-seed it at the new pose.
            jump = y.transform(self.origin) - self.frames[-1].transform(self.origin)
            if np.linalg.norm(jump) > 0.095 or np.linalg.norm(residual) > 0.210:
                return "support_innovation"
            if np.linalg.norm(y.force - self.frames[-1].force) > 0.25:
                return "abrupt_reaction"
        if unit(y.force) @ unit(self.frames[0].force) < 0.56:
            return "direction_jump"
        torque = y.moment - np.cross(y.R @ self.origin, y.force)
        if self.model == "line":
            torque = self.seed["t"] @ torque
        if np.linalg.norm(torque) > 5.0:
            return "moment_jump"
        return ""

    def push(self, y):
        if self.failure:
            return False
        self.failure = self.evaluate(y)
        if self.failure:
            # Quarantine this frame and two preceding samples including filter latency.
            self.checkpoint = max(0, len(self.frames) - 2)
            self.frames = self.frames[: self.checkpoint]
            return False
        if not self.frames:
            self.origin = y.R.T @ (self.seed["p"] - y.p)
        self.frames.append(y)
        return True

    def solve(self, *, stick=True, moment=True, require_return=True, spatial=True):
        ys = self.frames
        seed = self.seed
        o = Result(
            reason=self.failure or "too_short",
            model=self.model,
            n=len(ys),
            span=seed["width"],
            geometry_only=seed["p"].copy(),
            direction=seed["t"].copy() if self.model == "line" else np.zeros(3),
        )
        if len(ys) < 5 or self.failure:
            return o
        f = np.stack([y.force for y in ys])
        o.force = np.median(f, axis=0)
        s, o.sweep_deg, o.motion_only = rotation_observability(ys)
        o.smin = float(s[-1])
        o.relative_rank = float(s[-1] / max(s[0], 1.0e-10))
        o.rank = int((s > max(0.012, 0.065 * s[0])).sum())
        # Adjacent 50 Hz readings are correlated. Keep at most 36 factors;
        # every raw frame still passes through the pre-insertion gate.
        keys = [ys[i] for i in np.linspace(0, len(ys) - 1, min(36, len(ys)), dtype=int)]
        x, C = _factors(keys, seed, self.plane, self.model, stick, moment)
        o.local, o.point = x[:3], x[3:6]
        bias = x[6:]
        o.unconstrained = o.point.copy()
        poly = seed.get("poly")
        if poly is not None and self.model == "point":
            # Discrete surface association after the first IRLS pass. Project
            # onto an actual segment, including the cut across the tilted tip.
            o.graph_surface = surface_projection(poly, o.point)
            o.off_cad = float(np.linalg.norm(o.point - o.graph_surface))
            adjusted = o.point.copy()
            if spatial and moment:
                alpha, mad, w = spatial_torque(ys, seed)
                t = seed["t"]
                diff = alpha - (t @ (o.point - seed["p"]))
                adjusted += w * np.clip(diff, -0.65, 0.65) * t
                o.tangent_offset = alpha
                o.tangent_mad = mad
                o.tangent_weight = w
            matched = surface_projection(poly, adjusted)
            o.local = o.local + ys[0].R.T @ (matched - o.point)
            o.point = matched
        P = np.stack([y.transform(o.local) for y in ys])
        delta = P - P[0]
        terr = np.stack([y.moment - np.cross(y.R @ o.local, y.force) - bias for y in ys])
        t = seed["t"]
        if self.model == "line":
            delta -= (delta @ t)[:, None] * t
            terr = terr @ t
            proj = np.eye(3) - np.outer(t, t)
            C = proj @ C @ proj
        o.drift = float(np.linalg.norm(delta, axis=1).max())
        o.torque_rms = float(np.sqrt(np.sum(terr * terr) / len(ys)))
        o.closure = float(np.linalg.norm(delta[-1]))
        o.covariance = C + np.eye(3) * 0.10**2
        o.sigma = float(np.sqrt(np.linalg.eigvalsh(o.covariance).max()))
        rotback = np.rad2deg(np.linalg.norm(rotation_delta(ys[-1].R @ ys[0].R.T)))
        o.return_deg = float(rotback)
        o.quality = "two_axis" if o.rank == 3 else "cad_constrained"
        # Do not call a CAD-conditioned one-axis pivot a triangulated 3-D point.
        checks = [
            (o.sweep_deg >= 0.85 and o.rank >= 2, "insufficient_rotation"),
            (not require_return or (o.closure <= 0.16 and rotback < 0.50), "failed_return"),
            (o.drift < 0.255, "sliding"),
            (o.torque_rms < 1.65, "wrench_inconsistent"),
            (abs(o.point[2] - self.plane) < 0.16, "wrong_plane"),
            (o.sigma < 0.68, "uncertain"),
        ]
        checks.append((o.off_cad < 0.28, "not_on_held_cad"))
        if poly is not None and self.model == "point":
            checks.append((o.rank == 3 and o.relative_rank > 0.18, "one_axis_only"))
        o.reason = next((msg for ok, msg in checks if not ok), "accepted")
        o.accepted = o.reason == "accepted"
        return o


def plane_seed(tool, y, plane):
    rim = y.transform(tool.rim)
    active = rim[rim[:, 2] <= rim[:, 2].min() + 0.055]
    p = active.mean(0)
    p[2] = plane
    _, _, V = np.linalg.svd(active[:, :2] - p[:2], full_matrices=True)
    t = np.r_[V[0], 0.0]
    n = np.r_[-t[1], t[0], 0.0]
    return dict(p=p, t=t, n=n, width=float(np.linalg.norm(np.ptp(active, axis=0))))
