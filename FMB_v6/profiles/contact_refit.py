"""Optional second pass for the initial rim contact, using full moment covariance.

The original nine-variable graph must accept the window first. This estimator
cannot rescue a rejected episode, unobserved direction or multi-support case.
Whiten an additional scalar tangent solve by the first differences of tactile
moment residuals. Both estimates use the same markers. They are correlated,
so uncertainty cannot be reduced as if there were an extra sensor.
"""

from dataclasses import replace

import numpy as np

from blind.contact import Episode, surface_projection


def offset(frames, seed):
    """Fit p_seed + delta*t in the common base frame, in mm and N·mm."""
    if len(frames) < 24:
        return None
    stamps = np.array([y.stamp for y in frames])
    if not np.isfinite(stamps).all() or np.any(np.diff(stamps) <= 0):
        return None
    elapsed = stamps - stamps[0]
    f = np.stack([y.force for y in frames])
    p = np.stack([y.p for y in frames])
    m = np.stack([y.moment for y in frames])
    e = m - np.cross(seed["p"] - p, f)
    d = np.cross(seed["t"], f)
    if not np.isfinite(e).all() or not np.isfinite(d).all():
        return None
    # The differencing step suppresses a slowly varying offset. Clipping limits
    # the influence of an abrupt slip on the local noise model, not the slip gate.
    diff = np.diff(e, axis=0)
    size = np.linalg.norm(diff, axis=1)
    diff *= np.minimum(1.0, 0.80 / np.maximum(size, 1e-9))[:, None]
    noise = (diff.T @ diff) / (2.0 * len(diff)) + 0.03**2 * np.eye(3)
    W = np.linalg.inv(np.linalg.cholesky(noise))
    r = e @ W.T
    b = d @ W.T
    k = np.sum(b * b, axis=1)
    good = (k > 1.0) & (np.linalg.norm(f[:, :2], axis=1) > 0.18)
    if good.sum() < 24 or np.sum(good & (elapsed < 0.30)) < 5:
        return None
    info = k[good]
    estimate = (b[good] * r[good]).sum(1) / info
    # Estimate the support at the start of preload. Later observations still
    # constrain rank/closure and can veto slip. They have less leverage here.
    weight = 1.0 / (1.0 + (elapsed[good] / 0.30) ** 2)
    delta = np.median(estimate)
    for _ in range(5):
        residual = np.abs(estimate - delta) * np.sqrt(info)
        wt = weight * info * np.minimum(1.0, 3.0 / np.maximum(residual, 1e-9))
        delta = float(wt @ estimate / wt.sum())
    a, b = np.array_split(estimate, 2)
    jump = abs(float(np.median(a) - np.median(b)))
    mad = 1.4826 * np.median(abs(estimate - np.median(estimate)))
    if abs(delta) > 2.0 or mad > 0.65 or jump > 0.42:
        return None
    return delta, float(mad), jump


def refit(ep, result):
    """Condition the tangent update on the original pass and repeat the gates."""
    seed, ys = ep.seed, ep.frames
    if not (
        result.accepted and result.rank == 3 and result.model == "point" and seed.get("poly") is not None
    ):
        return result
    extra = offset(ys, seed)
    if extra is None:
        return result
    delta, mad, jump = extra
    t = seed["t"]
    old = result.unconstrained
    dx = delta - t @ (old - seed["p"])
    if abs(dx) > 0.85:
        return result
    weight = 0.95 / (1.0 + (jump / 0.65) ** 2 + (mad / 1.20) ** 2)
    corrected = old + t * weight * np.clip(dx, -0.65, 0.65)
    point = surface_projection(seed["poly"], corrected)
    change = point - result.point
    if np.linalg.norm(change) > 0.55 or abs(point[2] - ep.plane) >= 0.16:
        return result
    # Preserve the original material-frame interpretation and bias estimate.
    local = result.local + ys[0].R.T @ change
    R = np.stack([y.R for y in ys])
    p = np.stack([y.p for y in ys])
    f = np.stack([y.force for y in ys])
    world = p + R @ local
    dist = np.linalg.norm(world - world[0], axis=1)
    # A triangle inequality bounds the corrected moment RMS without fitting a
    # second bias to the same samples. Keep the 'torque_rms' field a true RMS
    # by recomputing the first-pass bias when the correction is accepted.
    shift = np.cross(R @ (local - result.local), f)
    mm = float(np.sqrt((shift**2).sum() / len(ys)))
    if dist.max() >= 0.255 or dist[-1] > 0.16 or result.torque_rms + mm >= 1.65:
        return result
    from blind.contact import _factors

    ids = np.linspace(0, len(ys) - 1, min(36, len(ys)), dtype=int)
    x, _ = _factors([ys[i] for i in ids], seed, ep.plane)
    terr = np.stack([y.moment for y in ys]) - np.cross(R @ local, f) - x[6:]
    torque_rms = float(np.sqrt(np.sum(terr**2) / len(ys)))
    if torque_rms >= 1.65:
        return result
    # Conservative discrepancy reserve, with no extra information credit.
    cov = result.covariance + 0.25 * np.outer(change, change)
    sigma = float(np.sqrt(np.linalg.eigvalsh(cov).max()))
    if sigma >= 0.68:
        return result
    return replace(
        result,
        point=point,
        local=local,
        drift=float(dist.max()),
        closure=float(dist[-1]),
        torque_rms=torque_rms,
        tangent_offset=delta,
        tangent_mad=mad,
        tangent_weight=weight,
        sigma=sigma,
        covariance=cov,
        quality="two_axis_whitened",
    )


class CorrelatedEpisode(Episode):
    def solve(self, *, stick=True, moment=True, require_return=True, spatial=True):
        r = super().solve(stick=stick, moment=moment, require_return=require_return, spatial=spatial)
        if stick and moment and spatial and require_return:
            return refit(self, r)
        return r
