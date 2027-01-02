"""Optional tactile correction for a free, suspended pinch grasp.

The new inputs are *measured* unloaded samples in four orientations and a
local unloaded plateau. F and M always originate in the two tactile skins.
There is no access to an external wrench, object pose, material coefficients
on the physical side, board mesh or contact labels. Units are mm, N and s.

A single shared scale for shear (Gx and Gz), a second scale for the closing
axis Gy, and nearly constant offsets for each local contact are assumed. No
information from this recalculation is counted as independent of the first
pass. A rejected motion window can never be reinstated by this module.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy.spatial.transform import Rotation

from blind.contact import Episode
from blind.packet import K_N, POINTS, SIGN, N
from blind.tactile import InvalidTactile
from profiles.contact_refit import refit


@dataclass(frozen=True)
class Gains:
    shear: float
    normal: float
    measured: tuple
    scatter: tuple
    excitation_N: tuple
    samples: int
    pooled: bool


@dataclass(frozen=True)
class Baseline:
    stamp: float
    G: np.ndarray
    force: np.ndarray
    moment: np.ndarray
    frames: int
    scatter: np.ndarray


def orientation(y):
    """Measured rotation G -> base, from the same rigid registration used for H."""
    return y.R @ Rotation.from_rotvec(y.relative[3:]).as_matrix().T


def normal_moment(points, normal_force, origin):
    """Moment of only the Gy pad load at the measured handle centre in G."""
    v = points - origin
    return np.array([-np.sum(v[..., 2] * normal_force), 0.0, np.sum(v[..., 0] * normal_force)])


def marker_normal(y, frame):
    """Split the very same load distribution decoded in blind.tactile.Decoder.

    Use one normal force per material point. Applying a diagonal gain to a
    torque vector would be wrong. Each contribution has to be split first.
    """
    if y.stamp != frame.stamp:
        raise InvalidTactile("marker_time_disagrees")
    a = frame.markers
    shift = y.relative[:3]
    U = Rotation.from_rotvec(y.relative[3:]).as_matrix()
    est = POINTS @ U.T + shift
    rest = POINTS.copy()
    rest[:, :, 1] = SIGN[:, None] * frame.aperture[:, None]
    ok = np.isfinite(a).all(2) & (np.max(np.abs(a), 2) < 3.0)
    pos = rest + np.where(ok[:, :, None], a, 0.0)
    good = ok & (np.linalg.norm(pos - est, axis=2) < 0.074)
    if np.min(good.sum(1)) < 0.64 * N * N:
        raise InvalidTactile("insufficient_markers_for_normal_moment")
    pos = np.where(good[:, :, None], pos, est)
    return normal_moment(pos, (pos[:, :, 1] - rest[:, :, 1]) * (K_N / (N * N)), shift)


def robust_mean(rows):
    """Component-wise winsorization within one stationary plateau."""
    a = np.asarray(rows, dtype=float)
    if not np.isfinite(a).all():
        raise InvalidTactile("nonfinite_reference")
    mu = np.median(a, axis=0)
    lim = np.maximum(3.5 * 1.4826 * np.median(abs(a - mu), axis=0), 1.0e-6)
    return np.clip(a, mu - lim, mu + lim).mean(0)


def steady(ys, minimum):
    if len(ys) < minimum:
        raise InvalidTactile("short_free_plateau")
    dt = np.diff([y.stamp for y in ys])
    if (
        not np.isfinite(dt).all()
        or np.any((dt <= 0.0) | (dt > 0.055))
        or np.max(abs(dt - np.median(dt))) > 0.30 * np.median(dt)
    ):
        raise InvalidTactile("irregular_free_plateau")
    G = np.stack([orientation(y) for y in ys])
    pos = np.stack([y.p for y in ys])
    forces = np.stack([y.force for y in ys])
    moments = np.stack([y.moment for y in ys])
    state = np.array([[min(y.squeeze), y.slip, y.rms] for y in ys])
    if not all(np.isfinite(x).all() for x in (G, pos, forces, moments, state)) or (
        np.linalg.norm(np.ptp(pos, axis=0)) > 0.15
        or np.max(np.linalg.norm(G - G[0], axis=(1, 2))) > 0.003
        or np.linalg.norm(forces, axis=1).max() > 0.145
        or np.linalg.norm(moments, axis=1).max() > 2.5
        or np.max(forces.std(0)) > 0.05
        or state[:, 0].min() < 0.31
        or state[:, 1].max() > 0.35
        or state[:, 2].max() > 0.052
    ):
        raise InvalidTactile("not_a_stationary_free_grasp")
    return G


def identify(holds, gravity):
    """Fit slopes of measured pad force versus projected weight, with intercepts.

    Four opposing orientations excite both load directions. Sample order and
    half-plateau and leave-one-orientation slopes guard the identification.
    Scatter is only a consistency diagnostic. No claim of calibrated variance.
    """
    if len(holds) != 4:
        raise InvalidTactile("need_four_free_orientations")
    gravity = np.asarray(gravity, dtype=float)
    if gravity.shape != (3,) or not np.isfinite(gravity).all() or not 0.1 < np.linalg.norm(gravity) < 2.0:
        raise InvalidTactile("check_held_mass")
    gx = []
    observed = []
    previous = -np.inf
    for ys in holds:
        G = steady(ys, 80).transpose(0, 2, 1)
        if ys[0].stamp <= previous:
            raise InvalidTactile("repeated_free_plateau")
        previous = ys[-1].stamp
        weight = G @ gravity
        force = (G @ np.stack([y.force for y in ys])[:, :, None])[:, :, 0] + weight
        gx.append(weight.mean(0)[:2])
        observed.append([robust_mean(x)[:2] for x in np.array_split(force, 2)])
    x = np.array(gx)
    v = np.array(observed)
    span = np.ptp(x, axis=0)
    if span.min() < 0.16 or np.linalg.svd(x - x.mean(0), compute_uv=False)[-1] < 0.11:
        raise InvalidTactile("insufficient_weight_excitation")

    def slopes(x, y):
        z = x - x.mean(0)
        info = (z * z).sum(0)
        if np.min(info) < 0.012:
            raise InvalidTactile("weak_redundant_excitation")
        return (z * (y - y.mean(0))).sum(0) / info

    u = v.mean(1)
    fit = slopes(x, u)
    checks = [slopes(x, v[:, i]) for i in range(2)]
    for j in range(4):
        take = np.arange(4) != j
        checks.append(slopes(x[take], u[take]))
    spread = np.abs(np.array(checks) - fit).max(0)
    if np.any(abs(fit - 1.0) > 0.15) or np.any(spread > 0.038):
        raise InvalidTactile("inconsistent_tactile_gain")
    # Do not generate a differential stiffness error from weak evidence.
    pooled = bool(abs(fit[0] - fit[1]) < max(0.020, 2.0 * np.linalg.norm(spread)))
    gains = np.full(2, 1.0 / fit.mean()) if pooled else 1.0 / fit
    return Gains(
        float(gains[0]),
        float(gains[1]),
        tuple(fit),
        tuple(spread),
        tuple(span),
        sum(map(len, holds)),
        pooled,
    )


def components(ys, normal, gains, gravity, com):
    """Correct in G, before translating back to the base. The local reference
    later removes residual constant offsets, including pre-existing tare terms.
    """
    U = Rotation.from_rotvec(np.stack([y.relative[3:] for y in ys])).as_matrix()
    G = np.stack([y.R for y in ys]) @ U.transpose(0, 2, 1)
    GT = G.transpose(0, 2, 1)
    g = GT @ gravity
    Mg = np.cross(U @ com, g)
    F = (GT @ np.stack([y.force for y in ys])[:, :, None])[:, :, 0] + g
    M = (GT @ np.stack([y.moment for y in ys])[:, :, None])[:, :, 0] + Mg
    m = np.asarray(normal, dtype=float)
    if m.shape != M.shape or not np.isfinite(m).all() or np.max(abs(m[:, 1])) > 1e-8:
        raise InvalidTactile("incomplete_normal_load_moment")
    a, b = gains.shear, gains.normal
    if not (0.85 <= a <= 1.18 and 0.85 <= b <= 1.18):
        raise InvalidTactile("invalid_gain")
    F = F * np.array([a, b, a]) - g
    M = a * M + (b - a) * m - Mg
    return G, F, M


def baseline(ys, normal, gains, gravity, com):
    steady(ys, 40)
    G, F, M = components(ys, normal, gains, gravity, com)
    x = np.column_stack([F, M])
    bias = robust_mean(x)
    a, b = np.array_split(x, 2)
    change = abs(robust_mean(b) - robust_mean(a))
    if np.linalg.norm(change[:3]) > 0.025 or np.linalg.norm(change[3:]) > 0.21:
        raise InvalidTactile("drifting_local_free_plateau")
    if np.linalg.norm(bias[:3]) > 0.14 or np.linalg.norm(bias[3:]) > 2.0:
        raise InvalidTactile("loaded_local_reference")
    return Baseline(ys[-1].stamp, G[-1], bias[:3], bias[3:], len(ys), change)


def recenter(ys, normal, gains, ref, gravity, com):
    if not ys or not 0.0 < ys[0].stamp - ref.stamp < 12.0 or ys[-1].stamp - ref.stamp > 17.0:
        raise InvalidTactile("old_local_reference")
    G, F, M = components(ys, normal, gains, gravity, com)
    if np.max(np.linalg.norm(G - ref.G, axis=(1, 2))) > 0.085:
        raise InvalidTactile("different_reference_orientation")
    f = (G @ (F - ref.force)[:, :, None])[:, :, 0]
    m = (G @ (M - ref.moment)[:, :, None])[:, :, 0]
    if not np.isfinite(f).all() or not np.isfinite(m).all():
        raise InvalidTactile("invalid_recentering")
    return [replace(y, force=a, moment=b) for y, a, b in zip(ys, f, m)]


def proposal(ep, first, normal, gains, ref, gravity, com):
    """Propose a new point after both original and corrected supports pass.

    The caller must also enforce the unloading and map-admission checks. If
    the corrected window is indecisive, return the first-pass result intact.
    Only the point and its graph diagnostics change. Keep the original force
    used by the search-direction cone and all low-level protection thresholds.
    """
    if not (
        first.accepted
        and first.rank == 3
        and first.model == "point"
        and ep.seed.get("poly") is not None
        and not ep.failure
    ):
        return first, "not_an_admitted_rim"
    ys = recenter(ep.frames, normal, gains, ref, gravity, com)
    trial = Episode(ep.tool, ep.plane, ep.seed, model=ep.model, onset=ep.onset)
    for y in ys:
        if not trial.push(y):
            return first, "corrected_" + trial.failure
    b = trial.solve()
    if not b.accepted:
        return first, "corrected_" + b.reason
    r = refit(trial, b)
    if r.quality != "two_axis_whitened":
        return first, "corrected_unstable_tangent"
    delta = r.point - first.point
    d = np.linalg.norm(delta)
    if d > 1.10:
        return first, "discrepant_point"
    # Preserve uncertainty of the old graph in every direction, and also
    # reserve the positive part of the model change and half the point shift.
    a, U = np.linalg.eigh(r.covariance - first.covariance)
    cov = first.covariance + (U * np.maximum(a, 0.0)) @ U.T + 0.25 * np.outer(delta, delta)
    sigma = float(np.sqrt(np.linalg.eigvalsh(cov)[-1]))
    if sigma >= 0.68:
        return first, "discrepant_covariance"
    return replace(
        r, force=first.force, covariance=cov, sigma=sigma, quality="two_axis_gravity"
    ), "corrected"
