"""Public data only. Coordinates in mm, rotations local→parent, radians.

H has x along the 30 mm handle, y along the closing direction, z upwards.
O is the v6 pin reference on the tip plane. Axes of O are parallel to H.
The catalogue is sorted by file stem, independently of board cell number.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
X_CUTS = (0.0, 57.0, 106.0, 164.5)
Y_CUTS = (0.0, 56.0, 111.0, 164.5)
BOARD = np.array([422.75, -82.25, 288.0])  # fixture nominal min-x, min-y, top
FLANGE_H = 160.0  # tool mounting plate to finger centre
EE_H = 35.0 + FLANGE_H  # link_7 to H
FLIP = np.diag([-1.0, 1.0, -1.0])  # H rotation in link_7
RACK_Z = 258.0


def rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def wrap(a, period=2 * np.pi):
    return (a + period / 2) % period - period / 2


def bounds(cell):
    col, row = int(cell) % 3, 2 - int(cell) // 3
    return np.array([[X_CUTS[col], Y_CUTS[row]], [X_CUTS[col + 1], Y_CUTS[row + 1]]])


def station(xy):
    return int(np.searchsorted(X_CUTS[1:3], xy[0]) + 3 * (2 - np.searchsorted(Y_CUTS[1:3], xy[1])))


def rack(slot):
    return np.array([397.0 + 70.0 * (slot % 3), -176.0 - 70.0 * (slot // 3), RACK_Z + 40.0])


@dataclass(frozen=True)
class Tool:
    kind: int
    stem: str
    name: str
    order: int
    depth: float
    h: np.ndarray  # position of handle centre relative to O
    com: np.ndarray  # centre of mass relative to H
    mass: float  # kg
    holes: tuple
    tips: tuple
    shoulder: np.ndarray
    vertices: np.ndarray  # H frame
    min_gap: float

    @property
    def period(self):
        return 2 * np.pi / self.order

    @property
    def rim(self):
        p = np.vstack(self.tips)
        return np.column_stack((p, np.zeros(len(p)))) - self.h

    def handle(self, xy, rotation, depth=0.0):
        return BOARD + np.array([xy[0], xy[1], -depth]) + rotation @ self.h

    def profile_dict(self):
        return dict(kind=self.kind, holes=self.holes, order=self.order, tips=self.tips)


def catalogue(path=ASSETS / "catalogue.npz"):
    with np.load(path, allow_pickle=False) as data:
        result = []
        for k in range(9):

            def get(name):
                return data[f"{k}_{name}"]

            def loops(key):
                return tuple(get(f"{key}_{i}") for i in range(int(get("n"))))

            result.append(
                Tool(
                    k,
                    str(get("stem")),
                    str(get("name")),
                    int(get("order")),
                    float(get("depth")),
                    get("h"),
                    get("com"),
                    float(get("mass")),
                    loops("hole"),
                    loops("tip"),
                    get("shoulder"),
                    get("vertices"),
                    float(get("gap")),
                )
            )
    return tuple(result)
