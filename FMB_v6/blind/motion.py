"""Joint-target generator. Only feedback is a timestamped blind.packet.Frame."""

import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import rack
from .kin import SPEED, ik
from .packet import Target
from .tactile import Decoder, InvalidTactile, check_frame


class GuardStop(RuntimeError):
    pass


def smooth5(t):
    return (t * t * t) * (10.0 + t * (-15.0 + 6.0 * t))


class Motion:
    def __init__(self, exchange, first, rate=50, callback=None):
        self.exchange = exchange
        self.dt = 1.0 / rate
        self.callback = callback
        self.pos = rack(first) + [0.0, 0.0, 50.0]
        self.R = np.eye(3)
        self.a = 10.0
        self.command = ik(self.pos, self.R)
        self.frame = None
        self.y = None
        self.last_stamp = None
        self.phase = "INIT"
        self.k = None
        self.tool = None
        self.decoder = None
        self.count = 0
        self.peak = 0.0

    def step(self, p=None, R=None, a=None):
        if p is None:
            p = self.pos
        if R is None:
            R = self.R
        if a is None:
            a = self.a
        q = ik(p, R)
        if np.any(abs(q - self.command) > SPEED * self.dt * 0.95):
            raise GuardStop(f"IK discontinuity {np.rad2deg(q - self.command)}")
        if hasattr(self, "arm_margin"):
            from .arm_guard import segment

            self.arm_margin = min(self.arm_margin, segment(self.command, q))
        target = Target(q, float(a))
        self.pos, self.R, self.a, self.command = p, R, a, q
        frame = self.exchange(target)
        self.count += 1
        check_frame(frame)
        if self.last_stamp is not None and not 0.0 < frame.stamp - self.last_stamp < 2.1 * self.dt:
            raise InvalidTactile("duplicate, stale or non-monotone frame")
        self.last_stamp = frame.stamp
        self.frame = frame
        self.y = self.decoder.read(frame) if self.decoder is not None else None
        if self.callback:
            self.callback(self, target)
        if self.y is not None:
            y = self.y
            f = np.linalg.norm(y.force)
            self.peak = max(self.peak, f)
            if (
                f > 4.5
                or np.linalg.norm(y.moment) > 146.0
                or min(y.squeeze) < 0.22
                or y.rms > 0.095
                or y.slip > 0.82
            ):
                raise GuardStop(
                    f"protect {self.phase} at {y.stamp:.3f}: estimated F={y.force.round(3)} M={y.moment.round(2)} indent={y.squeeze.round(3)} rms={y.rms:.3f} slip={y.slip:.3f}"
                )
        return self.y

    def hold(self, n=5):
        return [self.step() for _ in range(n)]

    def move(self, p=None, R=None, a=None, speed=110.0, omega=0.85, minimum=0.095, stop=None):
        """Quintic Cartesian interpolation with joint velocity checks. Stops early on feedback."""
        start, S, op = self.pos, self.R, self.a
        p = np.asarray(p, float) if p is not None else start
        R = R if R is not None else S
        a = self.a if a is None else a
        dr = Rotation.from_matrix(R @ S.T).as_rotvec()
        dist = np.linalg.norm(p - start)
        duration = max(
            minimum,
            1.88 * dist / speed,
            1.88 * np.linalg.norm(dr) / omega,
            1.88 * abs(a - op) / 24.0,
            np.sqrt(5.78 * dist / 900.0),
        )
        end = ik(p, R)
        duration = max(duration, 2.2 * np.max(abs(end - self.command) / SPEED))
        steps = max(1, int(np.ceil(duration / self.dt)))
        w = smooth5(np.arange(1, steps + 1) / steps)
        rotations = Rotation.from_rotvec(w[:, None] * dr).as_matrix() @ S
        for f, u in zip(w, rotations):
            dest = start + f * (p - start)
            # Subdivide along the curve near wrist limits, never snap to a new branch.
            q = ik(dest, u)
            scale = np.max(abs(q - self.command) / (SPEED * self.dt * 0.80))
            if scale > 1.0:
                if scale > 8.0:
                    raise GuardStop("disconnected wrist branch")
                sp, sR = self.pos, self.R
                rot = Rotation.from_matrix(u @ sR.T).as_rotvec()
                for g in np.linspace(0, 1, int(np.ceil(scale)) + 1)[1:-1]:
                    y = self.step(sp + g * (dest - sp), Rotation.from_rotvec(g * rot).as_matrix() @ sR)
                    if stop is not None and stop(y):
                        return True
            y = self.step(dest, u, op + f * (a - op))
            if stop is not None and stop(y):
                return True
        return False

    def pick(self, tool):
        self.phase = "PICK"
        self.k = tool.kind
        self.tool = tool
        at = rack(self.k)
        self.move(at + [0, 0, 72.0], np.eye(3), 10.0, speed=150.0)
        self.move(at + [0, 0, 6.0], speed=100.0)
        self.move(at, speed=25.0)
        self.hold(4)
        self.move(a=5.20)
        self.hold(6)
        self.decoder = Decoder(tool)
        self.hold(2)
        self.phase = "LIFT"
        self.move(at + [0, 0, 72.0], speed=115.0)
        self.hold(6)
        self.phase = "TARE"
        frames = []
        for _ in range(10):
            self.step()
            frames.append(self.frame)
        self.decoder.zero(frames)
        self.hold(2)

    def release(self):
        self.phase = "RELEASE"
        self.decoder = None
        self.y = None
        self.move(a=10.0, minimum=0.46)
        self.hold(6)
        if np.nanmean(abs(self.frame.markers[:, :, 1])) > 0.09:
            raise GuardStop("finger not free after release")
        self.k = None
        self.tool = None
        self.phase = "RETREAT"
        self.move(self.pos + [0, 0, 75.0], speed=90.0)
