"""Tac3D six-cloud adapter for the Humble node. No ROS imports needed for tests.

Transforms are parent_R_child. Position and displacement arrays are mm, individual
forces N on the gel. E is the measured robot tool frame. G is the tactile frame,
H the handle. F and M are always produced by tactile measurements. No F/T topic.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from blind.tactile import InvalidTactile, Reading, marker_fit, marker_quality, marker_regions, patch_warning

CHANNELS = (
    "pose",
    "positions_l",
    "positions_r",
    "displacements_l",
    "displacements_r",
    "forces_l",
    "forces_r",
)


def require(ok, reason):
    if not ok:
        raise InvalidTactile(reason)


def matrix(value, shape, rotation=False):
    v = np.asarray(value, dtype=float)
    require(v.shape == shape and np.isfinite(v).all(), "invalid calibration shape or NaN")
    if rotation:
        require(
            np.allclose(np.swapaxes(v, -1, -2) @ v, np.eye(3), atol=2.0e-6)
            and np.allclose(np.linalg.det(v), 1.0),
            "calibration rotation not in SO(3)",
        )
    return v


class Calibration:
    def __init__(self, d):
        self.confirmed = d.get("confirmed_by_experimenter") is True
        self.EG = matrix(d["tool_R_gripper"], (3, 3), True)
        self.eg = matrix(d["tool_p_gripper_mm"], (3,))
        self.GS = matrix(d["gripper_R_sensor"], (2, 3, 3), True)
        self.gs = matrix(d["gripper_p_sensor_mm"], (2, 3))
        self.GH = matrix(d["gripper_R_handle_free"], (3, 3), True)
        self.gh = matrix(d["gripper_p_handle_free_mm"], (3,))
        require(
            all(type(d[k]) is int for k in ("marker_count", "selected_per_side", "tare_frames")),
            "integer sensor and tare counts required",
        )
        self.n = int(d["marker_count"])
        self.pick = int(d["selected_per_side"])
        self.tare = int(d["tare_frames"])
        require(8 <= self.pick <= self.n and 5 <= self.tare <= 500, "check sensor or tare counts")
        self.skew = float(d["max_skew_ms"]) * 0.001
        self.age = float(d["max_age_ms"]) * 0.001
        self.stale = float(d["stale_s"])
        require(0 < self.skew <= self.age <= self.stale <= 0.055, "inconsistent synchronization limits")
        self.p = float(d["mm_per_position_unit"])
        self.d = float(d["mm_per_displacement_unit"])
        self.f = float(d["newtons_per_taxel_unit"])
        require(
            np.isfinite([self.p, self.d, self.f]).all()
            and min(self.p, self.d, self.f) > 0
            and type(d["taxel_load_sign"]) in (int, float)
            and d["taxel_load_sign"] in (-1, 1),
            "check units or sign",
        )
        self.f *= d["taxel_load_sign"]
        self.mass = d.get("mass_kg_override")
        self.com = d.get("com_in_handle_mm_override")
        if self.mass is not None:
            require(
                type(self.mass) in (int, float) and np.isfinite(self.mass) and self.mass > 0,
                "mass must be positive, kg",
            )
        if self.com is not None:
            self.com = matrix(self.com, (3,))

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass(frozen=True)
class TactileClouds:
    stamp: float
    tool_mm: np.ndarray
    tool_R: np.ndarray
    positions: np.ndarray
    displacement: np.ndarray
    forces: np.ndarray


def cloud_xyz(msg, n):
    a = np.asarray([msg.row1, msg.row2, msg.row3], float).T
    require(a.shape == (n, 3), "cloud row count")
    return a


def pose_array(msg):
    p = msg.position
    q = msg.orientation
    quat = np.array([q.x, q.y, q.z, q.w], float)
    x = np.array([p.x, p.y, p.z], float) * 1000.0
    require(np.isfinite(x).all() and abs(np.linalg.norm(quat) - 1.0) < 0.003, "invalid robot pose")
    return x, Rotation.from_quat(quat).as_matrix()


class Synchronizer:
    """The upstream Cloud and Pose have no mandatory stamp. Pair recent
    arrivals exactly once, reject delayed bundles. Does not correct link delay.
    For instrumented tests supply source timestamps on a common time base.
    """

    def __init__(self, c):
        self.c = c
        self.latest = {}
        self.last = {}
        self.dropped = 0

    def add(self, name, value, stamp, now=None):
        now = stamp if now is None else now
        require(name in CHANNELS and np.isfinite(stamp) and np.isfinite(now), "bad timestamp or channel")
        require(
            stamp > self.last.get(name, -np.inf) and -1e-6 <= now - stamp <= self.c.age,
            "old or out of order input",
        )
        self.last[name] = stamp
        self.latest[name] = (float(stamp), value)
        if len(self.latest) != len(CHANNELS):
            return None
        t = max(e[0] for e in self.latest.values())
        lo = max(t - self.c.skew, now - self.c.age)
        bad = [n for n, (s, _) in self.latest.items() if s < lo]
        if bad:
            self.dropped += 1
            for n in bad:
                self.latest.pop(n)
            return None

        def pair(n):
            return np.stack([self.latest[n + s][1] for s in ("_l", "_r")])

        x, R = self.latest["pose"][1]
        batch = TactileClouds(t, x, R, pair("positions"), pair("displacements"), pair("forces"))
        self.latest.clear()
        return batch


class Tac3DDecoder:
    """Bilateral correspondences, tactile-only wrenches and free-space tare.
    The rigid marker reference is a stable suspended grasp. It must not be a
    loaded pose. Pose of H in G at this reference is an independent calibration.
    """

    def __init__(self, tool, c):
        self.c = c
        self.tool = tool
        self.ready = False
        self.previous = None
        self.gravity = np.array([0.0, 0.0, -9.81 * (tool.mass if c.mass is None else c.mass)])
        self.com = tool.com if c.com is None else c.com

    def transform(self, z):
        c = self.c
        require(np.isfinite(z.stamp), "missing tactile time")
        for x in (z.positions, z.displacement, z.forces):
            require(x.shape == (2, c.n, 3) and np.isfinite(x).all(), "incomplete real tactile distribution")
        E = matrix(z.tool_R, (3, 3), True)
        g = matrix(z.tool_mm, (3,)) + E @ c.eg
        B = E @ c.EG

        def rot(v):
            return np.einsum("sij,snj->sni", c.GS, v)

        P = rot(z.positions * c.p) + c.gs[:, None, :]
        D = rot(z.displacement * c.d)
        F = rot(z.forces * c.f)
        require(
            abs(P).max() < 200 and abs(D).max() < 6.0 and abs(F).max() < 5.0, "implausible tactile units"
        )
        return g, B, P, D, F, F.sum((0, 1)), np.cross(P, F).sum((0, 1))

    def zero(self, free):
        self.ready = False
        c = self.c
        require(len(free) >= c.tare, "too few free-space frames")
        dts = np.diff([z.stamp for z in free])
        require(np.all((dts > 0) & (dts < c.stale)), "tare times")
        rows = [self.transform(z) for z in free]
        require(np.linalg.norm(np.ptp([r[0] for r in rows], axis=0)) < 0.35, "moving base during tare")
        require(
            max(Rotation.from_matrix(r[1] @ rows[0][1].T).magnitude() for r in rows) < 0.006,
            "rotating during tare",
        )
        # Top-k on historical displacements alone. IDs stay fixed until a regrasp.
        self.selection = np.argsort(
            np.median(np.linalg.norm([r[3] for r in rows], axis=-1), axis=0), axis=1
        )[:, -c.pick :]
        self.sides = np.arange(2)[:, None]
        self.ref = np.median([r[2][self.sides, self.selection] for r in rows], axis=0)
        self.regions = marker_regions(self.ref)
        # A single dense cluster cannot stand in for a whole fingertip. Check
        # the fixed contact identities in G before accepting the free tare.
        require(
            self.regions.sum(2).min() >= max(2, int(np.ceil(0.075 * c.pick))),
            "inadequate material coverage for four-region tracking",
        )
        forces = []
        for _, B, P, D, F, total, moment in rows:
            G = B.T @ self.gravity
            forces.append(np.r_[total - G, moment - np.cross(c.gh + c.GH @ self.com, G)])
        self.bias = np.median(forces, axis=0)
        require(np.max(np.std(np.asarray(forces)[:, :3], axis=0)) < 0.12, "tare load fluctuates")
        require(np.linalg.norm(self.bias[:3]) < 0.35, "tare is loaded or force sign/scale is wrong")
        self.previous = None
        self.ready = True
        try:
            y = self.read(free[-1])
            require(not patch_warning(y) and min(y.squeeze) > 0.31 and y.slip < 0.66, "weak tare contact")
        except Exception:
            self.ready = False
            raise

    def read(self, z):
        require(self.ready, "tare required")
        c = self.c
        require(self.previous is None or z.stamp > self.previous, "non-increasing tactile time")
        g, B, P, D, F, total, moment = self.transform(z)
        self.previous = z.stamp
        obs = P[self.sides, self.selection]
        U, t, rms, resid = marker_fit(self.ref, obs, np.ones(obs.shape[:2], bool))
        require(np.all(np.mean(resid < 0.10, axis=1) > 0.75), "marker non-rigid or partial loss")
        floor, diff = marker_quality(
            self.regions, resid < 0.074, np.ones(obs.shape[:2], dtype=bool), obs - (self.ref @ U.T + t)
        )
        require(floor >= 0.58 and diff <= 0.052, "inconsistent local bilateral marker distribution")
        H = U @ c.GH
        shift = t + U @ c.gh
        Fo = total - self.bias[:3]
        # Torque is translated before removing gravity about the measured H frame.
        Fw = B @ Fo - self.gravity
        Mw = B @ (moment - self.bias[3:] - np.cross(shift, Fo)) - np.cross(B @ H @ self.com, self.gravity)
        squash = np.median(D[self.sides, self.selection][:, :, 1], axis=1) * np.array([1.0, -1.0])
        sf = F[self.sides, self.selection]
        loads = np.abs(sf[:, :, 1])
        ratio = np.hypot(sf[:, :, 0], sf[:, :, 2]) / np.maximum(loads, 0.0015)
        return Reading(
            z.stamp,
            g + B @ shift,
            B @ H,
            Fw,
            Mw,
            rms,
            squash,
            float(np.quantile(ratio, 0.95)),
            np.sum(resid < 0.10, axis=1),
            np.r_[shift, Rotation.from_matrix(H).as_rotvec()],
            floor,
            diff,
        )
