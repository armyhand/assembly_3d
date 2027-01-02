"""Plant endpoint. Owns the stage, full dynamics, logger and noisy sensor model.
The callable exchange returns only blind.packet.Frame. It never uses a contact API.
"""

import numpy as np
import omni.physics.tensors as tensors
import omni.physx
from pxr import UsdUtils

from blind.kin import LIMIT, SPEED
from blind.packet import Frame, Target

from .gel import Gel, StereoMarkers
from .scene import ARM, NAMES, PINS, build


class Plant:
    def __init__(self, params, observer=None, first=7, tactile_hz=50):
        self.params = params
        self.observer = observer
        self.stage, q, scene_info = build(params, first)
        if observer:
            observer.prepare(self.stage, scene_info)
        self.dt = 1.0 / params.hz
        self.period = 1.0 / tactile_hz
        self.steps = params.hz // tactile_hz
        if self.steps * tactile_hz != params.hz:
            raise ValueError("physics rate must divide evenly by sample rate")
        self.cache = UsdUtils.StageCache.Get()
        self.token = self.cache.Insert(self.stage)
        self.si = omni.physx.get_physx_simulation_interface()
        self.si.attach_stage(self.token.ToLongInt())
        self.i = 0
        for _ in range(3):
            self.advance()
        self.sim = tensors.create_simulation_view("numpy", stage_id=self.token.ToLongInt())
        self.sim.set_subspace_roots("/")
        self.arm = self.sim.create_articulation_view(ARM)
        self.pegs = self.sim.create_rigid_body_view(PINS + "/*")
        assert self.arm.shared_metatype.dof_names == ["A" + str(j + 1) for j in range(7)] + [
            "slide_0",
            "slide_1",
        ]
        assert self.pegs.prim_paths == [f"{PINS}/{n}" for n in NAMES]
        self.gel = Gel(self.dt, params.amplitude, params.skin_mu)
        self.cam = StereoMarkers(params.seed, params.sensor_noise, params.drop_rate)
        self.rng = np.random.default_rng(params.seed + 44001)
        self.last = np.r_[q, 0.010, 0.010]
        self.enc_bias = self.rng.normal(0.0, params.encoder_bias, 7)
        self.pending = Frame(
            (self.i - 1) * self.dt,
            q.copy() + self.enc_bias,
            np.array([10.0, 10.0]),
            self.cam.sample(self.gel.field),
        )
        if observer:
            observer.open(self)

    def advance(self):
        self.si.simulate(self.dt, self.i * self.dt)
        self.si.fetch_results()
        self.i += 1

    def exchange(self, command: Target) -> Frame:
        target = np.concatenate((command.q, [command.open_mm * 0.001] * 2))
        if not (
            np.isfinite(target).all() and (abs(target[:7]) <= LIMIT).all() and 0.003 <= target[7] <= 0.015
        ):
            raise ValueError(f"joint target out of bounds {target}")
        delta = target - self.last
        if np.any(abs(delta[:7]) > SPEED * self.period * 1.001) or abs(delta[-1]) > 0.05 * self.period:
            raise ValueError(f"joint target slew exceeded {delta / self.period}")
        sequence = (
            self.last[None, :] + np.linspace(1 / self.steps, 1, self.steps)[:, None] * delta
        ).astype(np.float32)
        arm = self.arm
        gel = self.gel
        for j in range(self.steps):
            arm.set_dof_position_targets(sequence[j : j + 1], gel.one)
            gel.integrate(arm, self.pegs)
            self.advance()
        self.last = target
        q = arm.get_dof_positions()[0].astype(float)
        observed = q[:7] + self.enc_bias + self.rng.normal(0.0, 0.000003, 7) * self.params.sensor_noise
        frame = Frame(
            (self.i - 1) * self.dt,
            observed,
            q[7:] * 1000 + self.rng.normal(0.0, 0.0018, 2) * self.params.sensor_noise,
            self.cam.sample(gel.field),
        )
        if self.observer:
            self.observer.record(self, command, frame)
        delivered = self.pending
        self.pending = frame
        return delivered

    def close(self):
        if self.observer:
            self.observer.close(self)
        self.si.detach_stage()
        self.cache.Erase(self.token)
