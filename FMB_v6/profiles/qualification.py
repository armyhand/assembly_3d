"""Validate the three independent, unloaded N2 corner readings before probing.

The subsequent search assumes an approximately level fixture. A three-point
fit is a level check, not a measurement of panel flatness. Do not extrapolate
from collinear observations or use the result to compensate an unlevel board.
"""

import numpy as np


def qualify(points, heights):
    """Return a JSON-ready certificate. All inputs are in the measured base frame."""
    p = np.asarray(points, float)
    h = np.asarray(heights, float)
    if p.shape != (3, 3) or h.shape != (3,) or not np.isfinite(np.r_[p.ravel(), h]).all():
        return dict(valid=False, reason="three_confirmed_datums_required")
    if np.max(np.abs(p[:, 2] - h)) >= 0.16:
        return dict(valid=False, reason="inconsistent_pivot_height")
    A = p[1:, :2] - p[0, :2]
    s = np.linalg.svd(A, compute_uv=False)
    if s[-1] < 90.0:
        return dict(valid=False, reason="insufficient_datum_baseline", min_baseline_mm=float(s[-1]))
    g = np.linalg.solve(A, h[1:] - h[0])
    # Conservative bound across any orientation of a 164.5 mm square. This
    # avoids assuming the fixture yaw. No hole assignment or board pose needed.
    span = np.sqrt(2.0) * 164.5 * np.linalg.norm(g)
    accepted = span <= 0.18 and np.ptp(h) <= 0.18
    return dict(
        valid=bool(accepted),
        reason="qualified" if accepted else "level_tolerance_exceeded",
        min_baseline_mm=float(s[-1]),
        heights_mm=h.tolist(),
        points_mm=p.tolist(),
        slope_xy=g.tolist(),
        slope_deg=float(np.rad2deg(np.arctan(np.linalg.norm(g)))),
        worst_span_mm=float(span),
        span_limit_mm=0.18,
        datum_mm=float(np.median(h)) if accepted else None,
    )
