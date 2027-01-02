"""Prepare geometry kernels before connecting the servo to a measurement playback.

The only preparation is a synthetic query against public CAD. Its output is
checked for finiteness and discarded. Nothing is learned about the experiment.
"""

import numpy as np


def prepare_projection():
    """Compile/load _project for the float64 C-contiguous support path."""
    from blind.geometry import catalogue
    from blind.manifold_v6 import Profile, _project

    contour = Profile(catalogue()[0].profile_dict())
    sample = np.arange(6, dtype=float).reshape(3, 2)
    result = _project(np.zeros((1, 3)), sample, contour.segments)
    if result.shape != (1, 3, 4) or not np.all(np.isfinite(result)):
        raise RuntimeError("preflight projection failed")
