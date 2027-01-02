"""Supplementary free-space time scaling for the unchanged qualified policy.

Only CLEARANCE and ALIGN transfers use this code. Inspect the entire sampled
IK trajectory before starting. Increase the duration uniformly instead of
inserting individual half-speed ticks. All tactile vetoes and contact speeds
are inherited. The finite-difference caps are engineering design settings,
not certified limits on the drive's sub-cycle acceleration or jerk.
"""

import numpy as np
from scipy.spatial.transform import Rotation

from blind import mission
from blind.geometry import EE_H, FLIP
from blind.kin import LIMIT, SPEED, ik
from blind.motion import GuardStop, smooth5
from profiles import qualified

VELOCITY_FRACTION = 0.65
ACCELERATION = np.deg2rad(180.0)
TRANSFER = ("CLEARANCE", "ALIGN")


def inverse_batch(p, R):
    """Same A3-zero branch as blind.kin.ik, vectorized for trajectory preview."""
    wrist = p + (91.0 + EE_H) * R[:, :, 2] - np.array([0.0, 0.0, 360.0])
    r = np.hypot(wrist[:, 0], wrist[:, 1])
    z = wrist[:, 2]
    cb = (r * r + z * z - 420.0**2 - 400.0**2) / (2.0 * 420.0 * 400.0)
    if np.any((np.abs(cb) >= 0.99999) | (r < 1.0)):
        raise GuardStop("unreachable transfer")
    b = np.arccos(cb)
    a = np.arctan2(wrist[:, 1], wrist[:, 0])
    t = np.arctan2(r, z) - np.arctan2(400.0 * np.sin(b), 420.0 + 400.0 * cb)
    C = Rotation.from_euler("ZY", np.column_stack((a, t + b))).as_matrix()
    W = C.transpose(0, 2, 1) @ R @ FLIP
    q = np.column_stack(
        (
            a,
            t,
            np.zeros_like(a),
            -b,
            np.arctan2(W[:, 1, 2], W[:, 0, 2]),
            np.arccos(np.clip(W[:, 2, 2], -1.0, 1.0)),
            np.arctan2(W[:, 2, 1], -W[:, 2, 0]),
        )
    )
    if not np.all(np.isfinite(q)) or np.any(abs(q) > LIMIT - 0.002) or np.any(q[:, 5] < 0.04):
        raise GuardStop("transfer crosses a joint limit or a wrist singularity")
    return q


def duration_scale(start, q, dt):
    # Extend with zero velocity. Each end uses at most half the acceleration
    # budget so two consecutive transfers may be concatenated without dwell.
    v = np.diff(q, axis=0, prepend=start[None, :]) / dt
    a = np.diff(v, axis=0, prepend=np.zeros((1, 7)), append=np.zeros((1, 7))) / dt
    a[[0, -1]] *= 2
    return max(
        float(np.max(abs(v) / (VELOCITY_FRACTION * SPEED))), float(np.sqrt(np.max(abs(a)) / ACCELERATION))
    )


def transfer_path(p0, S, op, q0, p, R, a, speed, omega, minimum, dt):
    dr = Rotation.from_matrix(R @ S.T).as_rotvec()
    dist = np.linalg.norm(p - p0)
    duration = max(
        minimum,
        1.88 * dist / speed,
        1.88 * np.linalg.norm(dr) / omega,
        1.88 * abs(a - op) / 24.0,
        np.sqrt(5.78 * dist / 900.0),
        2.2 * np.max(abs(ik(p, R) - q0) / SPEED),
    )
    steps = max(1, int(np.ceil(duration / dt)))
    for _ in range(6):
        w = smooth5(np.arange(1, steps + 1) / steps)
        positions = p0 + w[:, None] * (p - p0)
        rotations = Rotation.from_rotvec(w[:, None] * dr).as_matrix() @ S
        goals = inverse_batch(positions, rotations)
        if np.any(abs(np.diff(goals, axis=0, prepend=q0[None, :])) > np.pi):
            raise GuardStop("disconnected wrist branch in transfer")
        factor = duration_scale(q0, goals, dt)
        if factor <= 1.0:
            return positions, rotations, op + w * (a - op)
        steps = int(np.ceil(1.035 * factor * steps))
    raise GuardStop("unable to bound transfer motion")


class TransferMotion(qualified.QualifiedMotion):
    def move(self, p=None, R=None, a=None, speed=110.0, omega=0.85, minimum=0.095, stop=None):
        if self.phase not in TRANSFER or stop is not None:
            return super().move(p, R, a, speed, omega, minimum, stop)
        path = transfer_path(
            self.pos,
            self.R,
            self.a,
            self.command,
            self.pos if p is None else np.asarray(p, float),
            self.R if R is None else R,
            self.a if a is None else a,
            speed,
            omega,
            minimum,
            self.dt,
        )
        from blind.arm_guard import preview

        qs = inverse_batch(path[0], path[1])
        if preview(np.vstack([self.command, qs])) <= 0.0:
            raise GuardStop("invalid iiwa transfer corridor")
        for dest, rot, opening in zip(*path):
            # Still solve the original IK and check every sensor packet.
            self.step(dest, rot, opening)
        return False


def install():
    qualified.install()
    mission.Motion = TransferMotion
