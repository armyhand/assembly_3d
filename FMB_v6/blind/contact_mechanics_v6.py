"""位移控制的准静态接触。位移 mm，刚度 N/m，时间 s，力 N。"""

from dataclasses import dataclass

import numpy as np
from numba import njit


@dataclass(frozen=True)
class ContactParameters:
    tool_stiffness: float = 6000.
    scene_stiffness: float = 6000.
    friction: float = .18
    threshold: float = 2.
    sample_mm: float = .01
    speed_mm_s: float = 10.
    preload_mm: float = .20

    def __post_init__(self):
        positive = (self.tool_stiffness, self.scene_stiffness, self.threshold, self.sample_mm, self.speed_mm_s)
        if (not all(np.isfinite(value) and value > 0. for value in positive)
                or not np.isfinite(self.friction) or self.friction < 0.
                or not np.isfinite(self.preload_mm) or self.preload_mm < 0.
                or self.preload_mm * self.stiffness_mm * np.hypot(1., self.friction) >= self.threshold):
            raise ValueError('刚度、采样间隔、速度和阈值须为正，预载及其极限摩擦合力须低于停机阈值')

    @property
    def stiffness_mm(self):
        return .001 / (1. / self.tool_stiffness + 1. / self.scene_stiffness)

    @property
    def half_angle(self):
        return np.arctan(self.friction)


DEFAULT = ContactParameters()


@njit
def _advance(normals, stiffness, friction, threshold, displacement, steps, seconds,
             compression, shear, force, integral, slip, sliding):
    """法向单边弹簧，切向弹簧超出静摩擦盘后投影，按第一帧三维合力越限截停。"""
    slipped = 0
    restarts = 0
    peak_before = 0.
    for sample in range(steps):
        total_x, total_y, total_z = 0., 0., 0.
        any_sliding = False
        for site in range(len(normals)):
            closure = compression[site]
            for axis in range(3):
                closure -= normals[site, axis] * displacement[site, axis]
            normal_step = closure - compression[site]
            compression[site] = max(0., closure)
            trial_length = 0.
            for axis in range(3):
                shear[site, axis] += displacement[site, axis] + normal_step * normals[site, axis]
                trial_length += shear[site, axis]**2
            trial_length = np.sqrt(trial_length)
            limit = friction * compression[site]
            moving = closure > 0. and trial_length > limit + 1.e-13
            if sliding[site] and not moving and closure > 0.:
                restarts += 1
            sliding[site] = moving
            any_sliding |= moving
            for axis in range(3):
                if closure <= 0.:
                    shear[site, axis] = 0.
                elif moving:
                    retained = shear[site, axis] * limit / trial_length
                    slip[site, axis] += shear[site, axis] - retained
                    shear[site, axis] = retained
                reaction = stiffness[site] * (compression[site] * normals[site, axis] - shear[site, axis])
                integral[site, axis] += .5 * seconds * (reaction + force[site, axis])
                force[site, axis] = reaction
            total_x += force[site, 0]
            total_y += force[site, 1]
            total_z += force[site, 2]
        slipped += int(any_sliding)
        magnitude = np.sqrt(total_x**2 + total_y**2 + total_z**2)
        if magnitude > threshold:
            return sample + 1, slipped, restarts, peak_before, True
        peak_before = max(peak_before, magnitude)
    return steps, slipped, restarts, peak_before, False


class ContactEpisode:
    """同一次加载中的多接触状态。各点力先相加再比较阈值，停机后必须卸载重启。"""

    def __init__(self, normals, params=DEFAULT, shares=None):
        normals = np.asarray(normals, float).reshape(-1, 3)
        lengths = np.linalg.norm(normals, axis=1)
        if not len(lengths) or not np.all(np.isfinite(lengths) & (lengths > 1.e-10)):
            raise ValueError('需要有限、非零的接触法向')
        self.normals = normals / lengths[:, None]
        self.params = params
        self.shares = np.ones(len(lengths)) if shares is None else np.asarray(shares, float)
        if self.shares.shape != lengths.shape or not np.all(np.isfinite(self.shares) & (self.shares > 0.)):
            raise ValueError('每个接触斑需指定一个正刚度份额')
        self.stiffness = params.stiffness_mm * (self.shares / self.shares.sum())
        self.compression = np.zeros(len(lengths))
        self.sliding = np.zeros(len(lengths), dtype=np.bool_)
        self.shear = np.zeros_like(self.normals)
        self.force = np.zeros_like(self.normals)
        self.integral = np.zeros_like(self.normals)
        self.elapsed = 0.
        self.samples = self.sliding_samples = self.resticks = 0
        self.peak_before = self.slip_mm = 0.
        self.stopped = False

    @property
    def average(self):
        return self.integral / self.elapsed if self.elapsed > 0. else np.zeros_like(self.force)

    @property
    def resultant(self):
        return self.force.sum(axis=0)

    @property
    def mean_resultant(self):
        return self.average.sum(axis=0)

    def advance(self, displacement_mm, duration=None):
        """接受同一个三维增量或各接触点独立增量，返回越限前实际执行的滑移增量。"""
        if self.stopped:
            raise RuntimeError('已超过力阈值，请先卸载并开始新的接触')
        displacement = np.asarray(displacement_mm, float)
        if displacement.shape not in ((3,), self.normals.shape):
            raise ValueError('位移必须为三维向量或逐点的三维向量组')
        delta = np.broadcast_to(displacement, self.normals.shape)
        length = np.linalg.norm(delta, axis=1).max()
        if not np.isfinite(length) or (duration is not None and (not np.isfinite(duration) or duration <= 0.)):
            raise ValueError('位移须有限，持续时间须为正')
        slip = np.zeros_like(self.normals)
        if length == 0. and duration is None:
            return slip
        if self.samples and not np.any(self.compression):
            self.integral.fill(0.)
            self.elapsed = self.peak_before = self.slip_mm = 0.
            self.samples = self.sliding_samples = self.resticks = 0
        steps = max(1, int(np.ceil(length / self.params.sample_mm - 1.e-10)))
        seconds = (length / self.params.speed_mm_s if duration is None else duration) / steps
        count, moving, resticks, peak, self.stopped = _advance(
            self.normals, self.stiffness, self.params.friction, self.params.threshold,
            delta / steps, steps, seconds, self.compression, self.shear, self.force,
            self.integral, slip, self.sliding)
        self.samples += count
        self.sliding_samples += moving
        self.resticks += resticks
        self.elapsed += count * seconds
        self.peak_before = max(self.peak_before, peak)
        self.slip_mm += float(np.linalg.norm(slip, axis=1).max())
        return slip

    def reading(self, points, pose, phase):
        """返回加载开始至首个越限时刻的记录。未触发时不发布几何读数。"""
        if not self.stopped:
            return None
        locations = np.asarray(points, float).reshape(-1, 3)
        if locations.shape != self.normals.shape or not np.isfinite(locations).all():
            raise ValueError('力与触点坐标必须逐行对应')
        return dict(phase=phase, pose=np.asarray(pose, float).copy(), positions=locations.copy(),
                    instantaneous_N=self.resultant, average_N=self.mean_resultant,
                    point_average_N=self.average, point_instantaneous_N=self.force.copy(),
                    peak_before_N=self.peak_before, duration_s=self.elapsed, samples=self.samples,
                    slip_mm=self.slip_mm, sliding_samples=self.sliding_samples,
                    resticks=self.resticks, compression_mm=self.compression.copy(),
                    normal_N=self.stiffness * self.compression,
                    friction_N=np.linalg.norm(self.shear, axis=1) * self.stiffness)


def validate_event(event, params=DEFAULT):
    """验证触发时刻、局部静动摩擦边界、分量求和与平均力的一致性。"""
    point_force = event['point_instantaneous_N']
    normal, friction = event['normal_N'], event['friction_N']
    if (event['samples'] < 1 or event['duration_s'] <= 0. or event['peak_before_N'] > params.threshold
            or np.linalg.norm(event['instantaneous_N']) <= params.threshold
            or np.any(normal < 0.) or np.any(friction > params.friction * normal + 1.e-9)
            or np.any(event['wall'] & ~event['features'])
            or np.any(event['measured_xy_N'][~event['wall']])
            or np.any(event['features'] & (normal <= 0.))
            or np.linalg.norm(event['average_N']) > params.threshold + (np.linalg.norm(event['instantaneous_N'])
                                                                        - params.threshold) * .5 + 1.e-9
            or not np.allclose(np.linalg.norm(point_force, axis=1), np.hypot(normal, friction))
            or not np.allclose(point_force.sum(axis=0), event['instantaneous_N'])
            or not np.allclose(event['point_average_N'].sum(axis=0), event['average_N'])):
        raise ValueError('接触停机时刻、摩擦界限或矢量求和不一致')
    return True
