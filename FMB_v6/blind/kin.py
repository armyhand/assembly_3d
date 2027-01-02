"""KUKA LBR iiwa 14 R820. Geometry follows lbr_description/urdf/iiwa14.
All exported translations are mm. q is radians, fingers are mm. +Y/-Y jaws.
"""

import json

import numpy as np

from .geometry import ASSETS, EE_H, FLIP, ry, rz

MODEL = json.loads((ASSETS / "iiwa14/model.json").read_text())
OFFSETS = np.array([j["offset"] for j in MODEL["joints"]]) * 1000.0
LIMIT = np.deg2rad([170, 120, 170, 120, 170, 120, 175])
SPEED = np.deg2rad([85, 85, 100, 75, 130, 135, 135])


def links(q):
    p, R = np.zeros(3), np.eye(3)
    yield p, R
    for i, offset in enumerate(OFFSETS):
        p = p + R @ offset
        R = R @ (rz(q[i]) if i % 2 == 0 else ry(-q[i] if i == 3 else q[i]))
        yield p, R


def fk(q):
    # Full 7-axis solution even though commanded IK uses the q3=0 branch.
    a = rz(q[0]) @ ry(q[1])
    b = a @ rz(q[2]) @ ry(-q[3])
    c = b @ rz(q[4]) @ ry(q[5]) @ rz(q[6])
    p = np.array([0.0, 0.0, 360.0]) + 420.0 * a[:, 2] + 400.0 * b[:, 2] + (91.0 + EE_H) * c[:, 2]
    return p, c @ FLIP


def ik(p, R, margin=0.002):
    """Elbow-up, wrist-positive analytic branch. Reject limit and singular cases."""
    wrist = p + (91.0 + EE_H) * R[:, 2] - np.array([0.0, 0.0, 360.0])
    r = np.hypot(*wrist[:2])
    z = wrist[2]
    cosb = (r * r + z * z - 420.0**2 - 400.0**2) / (2 * 420.0 * 400.0)
    if not -0.99999 < cosb < 0.99999 or r < 1.0:
        raise ValueError(f"no reach to H={p.round(2)}")
    b = np.arccos(cosb)
    a = np.arctan2(wrist[1], wrist[0])
    t = np.arctan2(r, z) - np.arctan2(400.0 * np.sin(b), 420.0 + 400.0 * cosb)
    W = ry(-t - b) @ rz(-a) @ R @ FLIP
    q = np.array(
        [
            a,
            t,
            0.0,
            -b,
            np.arctan2(W[1, 2], W[0, 2]),
            np.arccos(np.clip(W[2, 2], -1, 1)),
            np.arctan2(W[2, 1], -W[2, 0]),
        ]
    )
    if np.any(abs(q) > LIMIT - margin) or q[5] < 0.04:
        raise ValueError(f"joint limit or wrist singularity at {p.round(2)}, q={np.rad2deg(q).round(2)}")
    return q
