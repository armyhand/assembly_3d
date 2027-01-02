"""Fit a common opening-size error using only the accepted tactile rim map.

The centre and angle of every station remain independent nuisance variables.
The one extra degree of freedom is the in-plane scale of each *individual*
opening about its own CAD bounding-box centre. Neither station spacing nor
inter-axis spacing is learned from a hidden workpiece. This is a narrow model
of a machining error, not a law for SLA shrinkage.
"""

from dataclasses import replace

import numpy as np
from scipy.optimize import least_squares
from scipy.special import softmax

from blind.geometry import wrap
from blind.manifold_v6 import Profile
from blind.stl_registration_v5 import _residual

GRID = 1.0 + np.arange(-10, 11) * 0.002
RIM_NOISE = 0.085  # mm, robust fitting scale, not a measured printer tolerance


def resize(tool, ratio):
    if not 0.98 - 1e-10 <= ratio <= 1.02 + 1e-10:
        raise ValueError("outside the allowed machining model")
    holes = []
    for h in tool.holes:
        center = 0.5 * (h.min(0) + h.max(0))
        holes.append(center + ratio * (h - center))
    return replace(tool, holes=tuple(holes))


def template(tool):
    return Profile(tool.profile_dict()).segments[:, [0, 1, 2, 3, 4, 7]].copy()


def fit(tool, points, pose, ratio):
    segments = template(resize(tool, ratio))
    points = np.ascontiguousarray(points, dtype=float)
    if len(points) < 6 or not np.isfinite(points).all():
        raise ValueError("incomplete tactile map")
    # Keep the original symmetry representative and avoid a spurious distant
    # solution when all contacts at this station lie on nearly parallel edges.
    limits = np.array([0.60, 0.60, np.deg2rad(3.0)])

    def fun(z):
        x = _residual(z, points, len(points), segments)[0]
        return np.r_[x / RIM_NOISE, (z - pose) / limits]

    def jac(z):
        J = _residual(z, points, len(points), segments)[1]
        return np.vstack([J / RIM_NOISE, np.diag(1.0 / limits)])

    result = least_squares(
        fun,
        pose,
        jac=jac,
        x_scale=limits,
        loss="soft_l1",
        f_scale=1.5,
        bounds=(pose - limits, pose + limits),
        max_nfev=25,
    )
    e, _, owners = _residual(result.x, points, len(points), segments)
    support = np.bincount(owners[abs(e) < 0.46], minlength=len(tool.tips))
    return result.x.copy(), result.cost, np.quantile(abs(e), 0.85), support


def estimate(stations):
    """Return one decision and separate poses. The input is (tool, match, xy) for the currently identified stations."""
    stations = list(stations)
    if (
        not 1 <= len(stations) <= 9
        or len({t.kind for t, m, p in stations}) != len(stations)
        or len({m.cell for t, m, p in stations}) != len(stations)
        or any(t.kind != m.kind or not m.accepted for t, m, p in stations)
    ):
        raise ValueError("distinct one-to-one measured matches required")
    paths = [[fit(t, p, m.pose, ratio) for ratio in GRID] for t, m, p in stations]
    loss = np.array([[entry[1] for entry in path] for path in paths])
    # Bound one station's influence on the batch decision. Outliers, tilted
    # features and one weak registration cannot dictate all nine targets.
    cost = np.minimum(loss - loss.min(1, keepdims=True), 8.0)
    prior = 0.5 * ((GRID - 1.0) / 0.010) ** 2
    weights = softmax(-cost.sum(0) - prior)
    avg = weights @ GRID
    sd = np.sqrt(weights @ (GRID - avg) ** 2 + 0.002**2 / 12.0)
    local = GRID[np.argmin(loss, axis=1)]
    sign_agreement = int(np.sum((local - 1.0) * (avg - 1.0) > 0.0))
    loo = np.array([softmax(-cost.sum(0) + row - prior) @ GRID for row in cost])
    active = bool(
        abs(avg - 1.0) > max(0.003, 2.5 * sd)
        and sign_agreement >= 6
        and np.ptp(loo) < 0.004
        and max(weights[0], weights[-1]) < 0.15
    )
    ratio = float(avg if active else 1.0)
    changes = {}
    updates = {}
    for (t, m, xy), path in zip(stations, paths):
        z, loss_i, q85, support = fit(t, xy, m.pose, ratio)
        shift = z - m.pose
        boundary = bool(np.any(abs(shift) > [0.59, 0.59, np.deg2rad(2.95)]))
        refresh = bool(
            active
            and not boundary
            and q85 < 0.32
            and np.all(support >= 2)
            and loss_i < path[len(GRID) // 2][1] + 1.0
        )
        if refresh:
            z[2] = wrap(z[2], t.period)
            # Do not let one extra model assumption improve confidence on its own.
            C = m.uncertainty + np.diag([0.025**2, 0.025**2, np.deg2rad(0.10) ** 2])
            updates[t.kind] = replace(m, pose=z, support=support, uncertainty=C, q85=float(q85))
        else:
            updates[t.kind] = m
        changes[t.stem] = dict(
            original=m.pose, new=updates[t.kind].pose, applied=refresh, local_scale=local[len(changes)]
        )
    info = dict(
        activated=active,
        mean_scale=avg,
        fitted_sd=sd,
        used_scale=ratio,
        same_sign=sign_agreement,
        leave_one_out=loo,
        grid=GRID,
        weights=weights,
        changes=changes,
    )
    return info, updates
