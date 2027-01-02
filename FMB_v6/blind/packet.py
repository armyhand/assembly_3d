"""The complete feedback interface. No object pose, contacts, camera or wrench."""

from dataclasses import dataclass

import numpy as np

N = 20
PITCH = 1.2
_GRID = (np.arange(N) - (N - 1) / 2) * PITCH
X, Z = np.meshgrid(_GRID, _GRID, indexing="xy")
SIGN = np.array([1.0, -1.0])
POINTS = np.stack([np.column_stack([X.ravel(), np.full(N * N, 6.0 * s), Z.ravel()]) for s in SIGN])
K_T = 5.0  # N/mm per entire pad at full contact (nominal calibration)
K_N = 12.0


@dataclass(frozen=True, slots=True)
class Frame:
    stamp: float
    q: np.ndarray  # 7 measured joint angles, rad
    aperture: np.ndarray  # 2 measured half-openings, mm
    markers: np.ndarray  # (2,400,3), displacement in H, mm. NaNs = untracked


@dataclass(frozen=True, slots=True)
class Target:
    q: np.ndarray  # 7 position targets, rad
    open_mm: float  # symmetric half-opening request
