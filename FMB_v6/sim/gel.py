"""Bilateral compliant contact and a local stereo-marker readout.

The simulator is allowed to integrate the motion of the *inside* faces of
opposing tactile pads against the held handle. No peg/board query or end-effector
wrench is used here. Every spring has material coordinates on the handle while
sticking. Coulomb return changes the anchor, hence marker motion and object
motion differ after slip. Equal and opposite spring loads enter PhysX.
"""

import numpy as np
from numba import njit

from blind.packet import K_N, K_T, POINTS, N


@njit(cache=True)
def _rot(p):
    x, y, z, w = float(p[3]), float(p[4]), float(p[5]), float(p[6])
    s = 2.0 / (x * x + y * y + z * z + w * w)
    return np.array(
        [
            [1.0 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
            [s * (x * y + z * w), 1.0 - s * (x * x + z * z), s * (y * z - x * w)],
            [s * (x * z - y * w), s * (y * z + x * w), 1.0 - s * (x * x + y * y)],
        ]
    )


@njit(cache=True)
def _integrate(arms, pins, anchors, field, contact, af, am, ap, pf, pm, pp, dt, kn, kt, mu, stats):
    # Broad phase for the two skins. At most one handle fits into the opening.
    cg = (arms[8, :3].astype(np.float64) + arms[9, :3].astype(np.float64)) * 0.5
    idx = -1
    dist = 0.031**2
    for k in range(len(pins)):
        d = 0.0
        for j in range(3):
            d += (pins[k, j] - cg[j]) ** 2
        if d < dist:
            idx = k
            dist = d
    if idx < 0:
        field.fill(0.0)
        contact.fill(False)
        return -1
    p = pins[idx]
    U = _rot(p)
    af.fill(0.0)
    am.fill(0.0)
    pf.fill(0.0)
    pm.fill(0.0)
    count = 0
    slips = 0
    for side in range(2):
        n = 8 + side
        a = arms[n]
        R = _rot(a)
        R[:, 0] *= -1.0
        R[:, 2] *= -1.0
        r = R.T @ U
        if r[1, 1] < 0.84:
            contact[side].fill(False)
            field[side].fill(0.0)
            continue
        delta = R.T @ ((p[:3] - a[:3]).astype(np.float64) * 1000.0)
        if abs(delta[1]) > 9.0 or abs(delta[0]) > 26.0 or abs(delta[2]) > 26.0:
            contact[side].fill(False)
            field[side].fill(0.0)
            continue
        s = 1.0 - 2.0 * side
        b = s * 6.0
        # Rest surface plane of the pad is its finger body origin. Solve
        # projected material coordinates at initial contact, in handle frame.
        det = r[0, 0] * r[2, 2] - r[0, 2] * r[2, 0]
        Fx = Fy = Fz = Mx = My = Mz = 0.0
        for i in range(POINTS.shape[1]):
            x = POINTS[side, i, 0]
            z = POINTS[side, i, 2]
            was = contact[side, i]
            if not was:
                x0 = x - delta[0] - b * r[0, 1]
                z0 = z - delta[2] - b * r[2, 1]
                anchors[side, i, 0] = (r[2, 2] * x0 - r[0, 2] * z0) / det
                anchors[side, i, 1] = (r[0, 0] * z0 - r[2, 0] * x0) / det
            u = anchors[side, i, 0]
            v = anchors[side, i, 1]
            dy = delta[1] + r[1, 0] * u + r[1, 1] * b + r[1, 2] * v
            if s * dy <= 0.0 or abs(u) > 15.0 or abs(v) > 15.0:
                contact[side, i] = False
                for l in range(3):
                    field[side, i, l] = 0.0
                continue
            dx = delta[0] + r[0, 0] * u + r[0, 1] * b + r[0, 2] * v - x
            dz = delta[2] + r[2, 0] * u + r[2, 1] * b + r[2, 2] * v - z
            # Kelvin-Voigt branches. Stiffness is normalized by area below.
            cn = (0.005 / dt) if was else 0.0
            ct = (0.003 / dt) if was else 0.0
            fy = s * max(0.0, s * (kn * dy + cn * (dy - field[side, i, 1])))
            fx = kt * dx + ct * (dx - field[side, i, 0])
            fz = kt * dz + ct * (dz - field[side, i, 2])
            f = (fx * fx + fz * fz) ** 0.5
            if f > mu * abs(fy) and f > 1.0e-10:
                scale = mu * abs(fy) / f
                fx *= scale
                fz *= scale
                new_x = (fx + ct * field[side, i, 0]) / (kt + ct)
                new_z = (fz + ct * field[side, i, 2]) / (kt + ct)
                ex = new_x - dx
                ez = new_z - dz
                anchors[side, i, 0] += (r[2, 2] * ex - r[0, 2] * ez) / det
                anchors[side, i, 1] += (r[0, 0] * ez - r[2, 0] * ex) / det
                dx = new_x
                dz = new_z
                slips += 1
            field[side, i, 0] = dx
            field[side, i, 1] = dy
            field[side, i, 2] = dz
            contact[side, i] = True
            count += 1
            Fx += fx
            Fy += fy
            Fz += fz
            # Moment around the actual handle centre, expressed in the pad frame.
            lx = x + dx - delta[0]
            ly = dy - delta[1]
            lz = z + dz - delta[2]
            Mx += ly * fz - lz * fy
            My += lz * fx - lx * fz
            Mz += lx * fy - ly * fx
        for l in range(3):
            af[0, n, l] = (R[l, 0] * Fx + R[l, 1] * Fy + R[l, 2] * Fz) / (N * N)
            am[0, n, l] = (R[l, 0] * Mx + R[l, 1] * My + R[l, 2] * Mz) / (1000.0 * N * N)
            ap[0, n, l] = p[l]
            pp[idx, l] = p[l]
            pf[idx, l] -= af[0, n, l]
            pm[idx, l] -= am[0, n, l]
    stats[0] += slips
    stats[1] += count
    return idx if count else -1


class Gel:
    def __init__(self, dt, scale=1.0, mu=0.90):
        self.dt = dt
        self.scale = scale
        self.mu = mu
        self.anchors = np.zeros((2, N * N, 2))
        self.field = np.zeros_like(POINTS)
        self.contact = np.zeros((2, N * N), bool)
        self.af, self.am, self.ap = [np.zeros((1, 10, 3), np.float32) for _ in range(3)]
        self.pf, self.pm, self.pp = [np.zeros((9, 3), np.float32) for _ in range(3)]
        self.stats = np.zeros(2, dtype=np.int64)
        self.one = np.array([0], np.uint32)
        self.index = np.array([0], np.uint32)

    def integrate(self, arm, pegs):
        A = arm.get_link_transforms()[0]
        P = pegs.get_transforms()
        index = _integrate(
            A,
            P,
            self.anchors,
            self.field,
            self.contact,
            self.af,
            self.am,
            self.ap,
            self.pf,
            self.pm,
            self.pp,
            self.dt,
            K_N * self.scale,
            K_T * self.scale,
            self.mu,
            self.stats,
        )
        if index >= 0:
            self.index[0] = index
            pegs.apply_forces_and_torques_at_position(self.pf, self.pm, self.pp, self.index, True)
            arm.apply_forces_and_torques_at_position(self.af, self.am, self.ap, self.one, True)


class StereoMarkers:
    """Reduced optical transducer. Rectified internal cameras look only at the gel.

    Analytic projection + finite precision centroid tracking + triangulation.
    No output of physical spring forces. Occluded points are NaNs. Focal length,
    separation and noise are instrument-model assumptions, not a Tac3D data sheet.
    """

    def __init__(self, seed, noise=1.0, drop_rate=0.008):
        self.drop_rate = drop_rate
        self.rng = np.random.default_rng(seed + 300801)
        self.noise = noise
        self.gain = 1.0 + self.rng.normal(0, 0.006 * noise, POINTS.shape)
        self.bias = self.rng.normal(0, 0.002 * noise, POINTS.shape)
        self.sign = np.array([[1.0], [-1.0]])

    def sample(self, u):
        # Short-range elastic spatial mixing (four nearest neighbours).
        a = u.reshape(2, N, N, 3)
        b = np.pad(a, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="edge")
        d = (
            0.80 * a + 0.05 * (b[:, 2:, 1:-1] + b[:, :-2, 1:-1] + b[:, 1:-1, 2:] + b[:, 1:-1, :-2])
        ).reshape(u.shape)
        d = d * self.gain + self.bias
        x = POINTS[:, :, 0] + d[:, :, 0]
        z = POINTS[:, :, 2] + d[:, :, 2]
        depth = 32.0 - d[:, :, 1] * self.sign
        f, B = 720.0, 14.0
        image = np.stack(((x + B * 0.5) * f / depth, (x - B * 0.5) * f / depth, z * f / depth), axis=-1)
        image += self.rng.normal(0.0, 0.115 * self.noise, image.shape)
        if self.noise > 0:
            image = np.round(image * 16.0) / 16.0
        dep = f * B / (image[:, :, 0] - image[:, :, 1])
        ans = np.empty_like(u)
        ans[:, :, 0] = image[:, :, :2].mean(2) * dep / f - POINTS[:, :, 0]
        ans[:, :, 1] = (32.0 - dep) * self.sign
        ans[:, :, 2] = image[:, :, 2] * dep / f - POINTS[:, :, 2]
        mask = self.rng.random(u.shape[:2])
        ans[mask < self.drop_rate] = np.nan
        ans[mask > 1.0 - 0.002 * self.noise] += 0.08 * self.noise
        return ans
