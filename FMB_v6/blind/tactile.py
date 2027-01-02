"""Marker-only reconstruction for a parallel-jaw, bilateral visuotactile grasp.
Geometry is in mm, N and N·mm. All wrench-like quantities are estimates from
markers, never joint torques or PhysX contact streams.
"""

from dataclasses import dataclass

import numpy as np

from .kin import fk
from .packet import K_N, K_T, POINTS, SIGN, Frame, N


class InvalidTactile(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class Reading:
    stamp: float
    p: np.ndarray  # reconstructed H origin in robot base, mm
    R: np.ndarray  # H → robot base
    force: np.ndarray  # environment on pin, in base, N (quasi-static estimate)
    moment: np.ndarray  # about measured H, base, N mm
    rms: float  # robust bilateral registration residual, mm
    squeeze: np.ndarray  # normal indentation each finger, mm
    slip: float  # high quantile shear/normal load ratio
    tracked: np.ndarray  # number from each side
    relative: np.ndarray  # reconstructed motion w.r.t. gripper, mm and rad
    patch_floor: float = 1.0  # smallest spatial inlier fraction on either pad
    differential: float = 0.0  # unmatched motion of the two pads, mm

    def transform(self, v):
        return self.p + np.asarray(v) @ self.R.T

    def low(self, tool):
        return self.p[2] + float(np.min(tool.rim @ self.R[2]))


def marker_fit(ref, current, mask, iters=3):
    """Two equal-weight sides and Huber IRLS, as in horizontal v2. Retain marker IDs."""
    w = mask.astype(float)
    for _ in range(iters):
        w = (w / np.maximum(w.sum(1, keepdims=True), 1.0e-14)) * 0.5
        wt = w.reshape(-1)
        a = ref.reshape(-1, 3)
        b = current.reshape(-1, 3)
        am = wt @ a
        bm = wt @ b
        C = (a - am).T @ (wt[:, None] * (b - bm))
        u, s, vt = np.linalg.svd(C)
        if s[1] < 0.5:
            raise InvalidTactile("rank deficient marker pattern")
        if np.linalg.det(vt.T @ u.T) < 0.0:
            vt[-1] *= -1.0
        R = vt.T @ u.T
        t = bm - R @ am
        residual = np.linalg.norm(current - (ref @ R.T + t), axis=2)
        w = mask * np.minimum(1.0, 0.026 / np.maximum(residual, 1.0e-7))
    return R, t, float(np.sqrt((residual**2 * w).sum() / w.sum())), residual


def rotation_delta(R):
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) * 0.5
    sn = np.linalg.norm(v)
    return v if sn < 1e-8 else v * (np.arctan2(sn, np.trace(R) * 0.5 - 0.5) / sn)


def marker_regions(reference):
    """Four material regions on each gripping surface, fixed throughout a grasp."""
    x, z = reference[:, :, 0], reference[:, :, 2]
    sector = (x > np.median(x, 1, keepdims=True)).astype(int)
    sector += 2 * (z > np.median(z, 1, keepdims=True))
    return np.arange(4)[:, None, None] == sector[None, :, :]


REGIONS = marker_regions(POINTS)


def marker_quality(regions, good, valid, residual_xyz):
    """Detect a locally lost patch even when the aggregate fit still passes.

    Use material identities rather than the ordering of a ROS cloud. Include
    valid outliers in the signed differential, but never replace missing data
    with the rigid fit in either of these two quality measures.
    """
    size = regions.sum(2)
    share = (regions & good).sum(2) / np.maximum(size, 1)
    floor = float(share.min())
    side = np.einsum("sij,si->sj", residual_xyz, valid) / np.maximum(valid.sum(1)[:, None], 1)
    return floor, float(np.linalg.norm(side[0] - side[1]))


def patch_warning(y):
    return y.patch_floor < 0.80 or y.differential > 0.025 or y.rms > 0.034


def check_frame(frame):
    if (
        frame.markers.shape != (2, N * N, 3)
        or frame.q.shape != (7,)
        or frame.aperture.shape != (2,)
        or not np.isfinite(frame.stamp)
        or not np.isfinite(frame.q).all()
        or not np.isfinite(frame.aperture).all()
    ):
        raise InvalidTactile("bad frame dimensions, time or encoder data")


class Decoder:
    """Tare estimates residual calibration bias in G in a confirmed free hold.
    Static weight uses the weighed/CAD mass and the measured orientation.
    """

    def __init__(self, tool, kt=K_T, kn=K_N):
        self.tool = tool
        self.K = np.array([kt, kn, kt])
        self.bias = np.zeros(6)
        self.gravity = np.array([0.0, 0.0, -9.81 * tool.mass])
        self.tare_samples = []

    def zero(self, free_frames):
        if len(free_frames) < 5:
            raise InvalidTactile("insufficient unloaded samples")
        self.bias[:] = 0.0
        samples = []
        for f in free_frames:
            y = self.read(f)
            if np.min(y.squeeze) < 0.32 or y.rms > 0.06:
                raise InvalidTactile("cannot tare a weak or changing grasp")
            _, G = fk(f.q)
            samples.append(np.r_[G.T @ y.force, G.T @ y.moment])
        med = np.median(samples, axis=0)
        if np.max(np.std(np.asarray(samples)[:, :3], axis=0)) > 0.12 or np.linalg.norm(med[:3]) > 0.35:
            raise InvalidTactile("unstable or loaded tare")
        self.bias = med
        self.tare_samples = list(free_frames)

    def read(self, f: Frame):
        check_frame(f)
        g, G = fk(f.q)
        valid = np.isfinite(f.markers).all(2) & (np.max(np.abs(f.markers), axis=2) < 3.0)
        counts = valid.sum(1)
        if min(counts) < 0.65 * N * N:
            raise InvalidTactile("marker loss")
        d = np.where(valid[:, :, None], f.markers, 0.0)
        origin = POINTS.copy()
        origin[:, :, 1] = SIGN[:, None] * f.aperture[:, None]
        cur = origin + d
        U, shift, rms, residual = marker_fit(POINTS, cur, valid)
        # Only small gaps are filled. Missing markers are not counted as new observations.
        good = valid & (residual < 0.074)
        if np.any(good.sum(1) < 0.64 * N * N):
            raise InvalidTactile("insufficient bilateral inliers")
        estimate = POINTS @ U.T + shift
        floor, mismatch = marker_quality(REGIONS, good, valid, cur - estimate)
        if floor < 0.58 or mismatch > 0.052:
            raise InvalidTactile("inconsistent local bilateral marker distribution")
        p = np.where(good[:, :, None], cur, estimate)
        disp = p - origin
        force_field = disp * self.K / (N * N)
        F = force_field.sum(axis=(0, 1))
        M = np.cross(p - shift, force_field).sum(axis=(0, 1))
        Fw = G @ (F - self.bias[:3]) - self.gravity
        Mw = G @ (M - self.bias[3:]) - np.cross(G @ U @ self.tool.com, self.gravity)
        squeeze = SIGN * disp[:, :, 1].mean(1)
        ratio = np.hypot(force_field[:, :, 0], force_field[:, :, 2]) / np.maximum(
            abs(force_field[:, :, 1]), 0.0015
        )
        slip = float(np.partition(ratio.ravel(), int(0.95 * ratio.size))[int(0.95 * ratio.size)])
        return Reading(
            f.stamp,
            g + G @ shift,
            G @ U,
            Fw,
            Mw,
            rms,
            squeeze,
            slip,
            counts,
            np.concatenate((shift, rotation_delta(U))),
            floor,
            mismatch,
        )
