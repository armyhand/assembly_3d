"""孔缘接触流形与主动探索。仅依赖公开分区、局部轮廓和实际观测。"""

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.spatial import cKDTree
from scipy.special import softmax, xlogy

if __package__:
    from .contact_mechanics_v6 import DEFAULT
else:
    from contact_mechanics_v6 import DEFAULT


DISTANCE_SIGMA = .45
DIRECTION_SIGMA = np.deg2rad(5.)
RIM_BAND = 1.5
MAX_MODES = 12
MAX_CONTACTS = 32


def cone_widths(force_xy, force_xyz=None, friction=DEFAULT.friction):
    """三维摩擦锥投影到板面。横向分量过弱时，方位不具可观测性。"""
    planar = np.asarray(force_xy, float).reshape(-1, 2)
    if not np.isfinite(friction) or friction < 0.:
        raise ValueError('摩擦系数须为非负有限数')
    width = np.full(len(planar), np.arctan(friction))
    if force_xyz is not None:
        forces = np.asarray(force_xyz, float)
        if forces.shape != (len(planar), 3):
            raise ValueError('force_xyz 必须是与触点一一对应的 (N, 3) 平均力')
        length = np.linalg.norm(forces, axis=1)
        projection = np.linalg.norm(forces[:, :2], axis=1)
        ratio = np.divide(projection, length, out=np.zeros_like(length), where=np.isfinite(length) & (length > 1.e-9))
        valid = ratio > np.sin(width) + 1.e-9
        width[~valid] = .5 * np.pi
        width[valid] = np.arcsin(np.sin(width[valid]) / ratio[valid])
    return width


def normal_distribution(force, count=41, friction=DEFAULT.friction):
    """给定二维或三维力，返回板面内等角离散法向与归一质量。无方向信息时覆盖整圆。"""
    force = np.asarray(force, float)
    if force.shape not in ((2,), (3,)) or count < 2:
        raise ValueError('输入一个二维或三维力以及至少两个采样点')
    width = cone_widths(force[:2], force[None] if len(force) == 3 else None, friction)[0]
    if not np.all(np.isfinite(force)) or np.linalg.norm(force[:2]) <= 1.e-9 or width >= .5 * np.pi:
        angles = np.arange(count) * (2. * np.pi / count)
    else:
        angles = np.arctan2(force[1], force[0]) + np.linspace(-width, width, count)
    return np.c_[np.cos(angles), np.sin(angles)], np.full(count, 1. / count)


def unit_forces(values, count):
    """读入板坐标系的工具所受力。零、非有限、缺测的侧向力不参与方向项。"""
    if values is None:
        return np.zeros((count, 2))
    forces = np.asarray(values, float)
    if forces.shape != (count, 2):
        raise ValueError('force_xy 必须逐行对应特征触点，形状为 (N, 2)')
    norm = np.linalg.norm(forces, axis=1)
    valid = np.isfinite(norm) & (norm > 1.e-9)
    result = np.zeros_like(forces)
    result[valid] = forces[valid] / norm[valid, None]
    return result


def rotate(points, yaw):
    cosine, sine = np.cos(yaw), np.sin(yaw)
    return np.stack((cosine * points[..., 0] - sine * points[..., 1],
                     sine * points[..., 0] + cosine * points[..., 1]), axis=-1)


def principal(angle, period=2. * np.pi):
    return (angle + .5 * period) % period - .5 * period


class Profile:
    """多孔共享一个局部坐标系。按弧长而非 STL 三角面数采样。"""

    def __init__(self, template):
        self.kind = template['kind']
        self.order = template['order']
        self.period = 2. * np.pi / max(1, self.order)
        self.loops = template['holes']
        segments, sites, normals, indices = [], [], [], []
        for index, loop in enumerate(self.loops):
            edges = np.roll(loop, -1, axis=0) - loop
            lengths = np.linalg.norm(edges, axis=1)
            signed_area = np.sum(loop[:, 0] * edges[:, 1] - loop[:, 1] * edges[:, 0])
            inward = np.sign(signed_area) * np.c_[-edges[:, 1], edges[:, 0]] / lengths[:, None]
            segments.append(np.c_[loop, edges, 1. / lengths**2, inward, np.full(len(loop), index)])
            arc = np.r_[0., np.cumsum(lengths)]
            count = max(16, int(np.ceil(arc[-1] / 1.8)))
            position = (np.arange(count) + .5) * arc[-1] / count
            edge = np.searchsorted(arc, position, side='right') - 1
            sites.append(loop[edge] + edges[edge] * ((position - arc[edge]) / lengths[edge])[:, None])
            normals.append(inward[edge])
            indices.extend([index] * count)
        self.segments = np.ascontiguousarray(np.vstack(segments))
        self.sites = np.vstack(sites)
        self.normals = np.vstack(normals)
        self.indices = np.asarray(indices)
        self.angles = np.arctan2(self.normals[:, 1], self.normals[:, 0])


@njit(cache=True)
def _nearest(local_x, local_y, segments):
    best = 1.e30
    selected = 0
    inside = False
    for row in range(len(segments)):
        left, top = local_x - segments[row, 0], local_y - segments[row, 1]
        width, height = segments[row, 2], segments[row, 3]
        if (top < 0.) != (top < height) and (left * height < top * width) == (height > 0.):
            inside = not inside
        fraction = min(1., max(0., (left * width + top * height) * segments[row, 4]))
        distance = (left - fraction * width)**2 + (top - fraction * height)**2
        if distance < best:
            best = distance
            selected = row
    return np.sqrt(best) * (-1. if inside else 1.), selected


@njit(cache=True)
def _project(poses, points, segments):
    """有符号距离、对工具的反力方向和最近的局部轮廓号。"""
    output = np.empty((len(poses), len(points), 4))
    for number, pose in enumerate(poses):
        cosine, sine = np.cos(pose[2]), np.sin(pose[2])
        for index, point in enumerate(points):
            delta_x, delta_y = point[0] - pose[0], point[1] - pose[1]
            distance, edge = _nearest(cosine * delta_x + sine * delta_y,
                                      -sine * delta_x + cosine * delta_y, segments)
            normal_x, normal_y = segments[edge, 5], segments[edge, 6]
            output[number, index, 0] = distance
            output[number, index, 1] = cosine * normal_x - sine * normal_y
            output[number, index, 2] = sine * normal_x + cosine * normal_y
            output[number, index, 3] = segments[edge, 7]
    return output


def _proposals(profile, points, forces, warm, widths):
    """在接触约束上求平移，力向决定法向配对。无力向、异常方向保留弦长与偏航搜索。"""
    known = np.flatnonzero(np.linalg.norm(forces, axis=1) > .5)
    first = known[0] if len(known) else 0
    anchor = points[first]
    samples = profile.sites
    batches = []

    def place(positions, angles, point):
        if not profile.order:
            angles = np.zeros(len(positions))
        batches.append(np.column_stack((point - rotate(positions, angles), angles)))

    if profile.order and len(known):
        direction = np.arctan2(*forces[first, ::-1])
        for offset in np.linspace(-widths[first], widths[first], 5):
            place(samples, direction - profile.angles + offset, anchor)
    angles = np.arange(12) * profile.period / 12. if profile.order else [0.]
    for angle in angles:
        place(samples, np.full(len(samples), angle), anchor)
    if len(points) > 1 and profile.order:
        chord = points[np.argmax(np.linalg.norm(points - anchor, axis=1))] - anchor
        if np.linalg.norm(chord) > 1.:
            vectors = samples[None] - samples[:, None]
            error = abs(np.linalg.norm(vectors, axis=2) - np.linalg.norm(chord))
            np.fill_diagonal(error, np.inf)
            best = np.argsort(error.ravel(), kind='stable')[:192]
            rows, cols = np.unravel_index(best, error.shape)
            match = vectors[rows, cols]
            yaw = np.arctan2(chord[1], chord[0]) - np.arctan2(match[:, 1], match[:, 0])
            place(.5 * (samples[rows] + samples[cols]), yaw, anchor + .5 * chord)
    if len(warm):
        batches.append(np.asarray(warm).reshape(-1, 3))
    poses = np.vstack(batches)
    poses[:, 2] = principal(poses[:, 2], profile.period) if profile.order else 0.
    return poses


def _inside_cell(poses, profile, bounds, margin):
    vertices = profile.segments[:, :2]
    placed = rotate(vertices[None], poses[:, 2, None]) + poses[:, None, :2]
    return np.all((placed >= bounds[0] - margin) & (placed <= bounds[1] + margin), axis=(1, 2))


def _residuals(poses, profile, points, forces, free, widths):
    projected = _project(poses, points, profile.segments)
    normals = projected[:, :, 1:3]
    angle = np.arctan2(normals[:, :, 1] * forces[:, 0] - normals[:, :, 0] * forces[:, 1],
                       np.sum(normals * forces, axis=2))
    observed = np.linalg.norm(forces, axis=1) > .5
    angle[:, ~observed] = 0.
    surface = projected[:, :, 0] / DISTANCE_SIGMA
    direction = (angle - np.clip(angle, -widths, widths)) / DIRECTION_SIGMA
    cost = np.sum(np.log1p(.5 * surface**2) + np.log1p(.5 * direction**2), axis=1)
    cost[np.any(np.abs(angle) >= .5 * np.pi, axis=1)] = np.inf
    if len(free):
        outside = np.maximum(0., _project(poses, free, profile.segments)[:, :, 0])
        cost += min(len(points), 6) * np.mean(np.log1p((outside / .8)**2), axis=1)
    return cost, surface, direction, normals


def _refine(poses, profile, points, forces, free, widths):
    """固定最近边做阻尼高斯牛顿迭代，每轮重新关联并仅接受联合损失降低的更新。"""
    poses = poses.copy()
    known = np.linalg.norm(forces, axis=1) > .5
    for _ in range(5):
        cost, surface, direction, normals = _residuals(poses, profile, points, forces, free, widths)
        jacobian = np.zeros((len(poses), len(points), 3))
        jacobian[:, :, :2] = normals / DISTANCE_SIGMA
        if profile.order:
            relative = points[None] - poses[:, None, :2]
            jacobian[:, :, 2] = (relative[:, :, 0] * normals[:, :, 1] -
                                 relative[:, :, 1] * normals[:, :, 0]) / DISTANCE_SIGMA
        weighted = jacobian / (1. + .5 * surface[:, :, None]**2)
        hessian = weighted.transpose(0, 2, 1) @ jacobian + np.diag([.04, .04, 4.])
        gradient = np.sum(weighted * surface[:, :, None], axis=1)
        if profile.order and np.any(known):
            weight = (known[None] & (direction != 0.)) / (1. + .5 * direction**2)
            hessian[:, 2, 2] += weight.sum(axis=1) / DIRECTION_SIGMA**2
            gradient[:, 2] += np.sum(weight * direction, axis=1) / DIRECTION_SIGMA
        delta = np.linalg.solve(hessian, gradient[:, :, None])[:, :, 0]
        candidate = poses - np.clip(delta, [-3., -3., -.15], [3., 3., .15])
        candidate[:, 2] = principal(candidate[:, 2], profile.period)
        updated = _residuals(candidate, profile, points, forces, free, widths)[0] < cost - 1.e-9
        if not np.any(updated):
            break
        poses[updated] = candidate[updated]
    return poses


@njit(cache=True)
def _distinct(poses, ranking, period, limit):
    selected = np.empty(limit, np.int64)
    count = 0
    for index in ranking:
        same = False
        for previous in selected[:count]:
            difference = abs(poses[index, 2] - poses[previous, 2])
            spatial = (poses[index, 0] - poses[previous, 0])**2 + (poses[index, 1] - poses[previous, 1])**2
            if spatial < 1.5**2 and min(difference, period - difference) < .12:
                same = True
                break
        if not same:
            selected[count] = index
            count += 1
            if count == limit:
                break
    return selected[:count]


def fit_modes(profile, points, forces, free, bounds, warm=(), widths=None):
    widths = cone_widths(forces) if widths is None else widths
    starts = _proposals(profile, points, forces, warm, widths)
    starts = starts[_inside_cell(starts, profile, bounds, 3.)]
    if not len(starts):
        return None
    sparse = np.linspace(0, len(points) - 1, min(len(points), 7), dtype=int)
    coarse = _residuals(starts, profile, points[sparse], forces[sparse], free[:6], widths[sparse])[0]
    order = np.argsort(coarse, kind='stable')
    initial = starts[_distinct(starts, order, profile.period, 24)]
    poses = np.vstack([initial, _refine(initial, profile, points, forces, free, widths)])
    poses = poses[_inside_cell(poses, profile, bounds, .01)]
    if not len(poses):
        return None
    cost = _residuals(poses, profile, points, forces, free, widths)[0]
    valid = np.isfinite(cost)
    if not valid.any():
        return None
    poses, cost = poses[valid], cost[valid]
    ranking = np.argsort(cost, kind='stable')
    selected = _distinct(poses, ranking, profile.period, MAX_MODES)
    return poses[selected], cost[selected]


@njit(cache=True)
def _orientation_bins(field, likelihood, weights, totals, entropy, half_angle):
    """先对锥内等角样本求混合，再算条件熵。避免把摩擦不确定度算作可获取信息。"""
    bins = np.empty(8)
    for mode in range(len(weights)):
        for index in range(field.shape[1]):
            bins[:] = 0.
            center = np.arctan2(field[mode, index, 2], field[mode, index, 1])
            for offset in range(-2, 3):
                position = (center + offset * .5 * half_angle) * (4. / np.pi)
                lower = int(np.floor(position))
                fraction = position - lower
                bins[lower % 8] += .2 * (1. - fraction)
                bins[(lower + 1) % 8] += .2 * fraction
            for slot in range(8):
                if bins[slot] > 0.:
                    probability = likelihood[mode, index] * bins[slot]
                    totals[index, slot + 1] += weights[mode] * probability
                    entropy[mode, index] -= probability * np.log(bins[slot])


@dataclass
class Posterior:
    """每行是 (模板, 平移, 偏航) 的一个模式，weights 为联合权重。"""

    profiles: tuple
    points: np.ndarray
    forces: np.ndarray
    bounds: np.ndarray
    kinds: np.ndarray
    poses: np.ndarray
    weights: np.ndarray
    masses: np.ndarray
    widths: np.ndarray = None

    @property
    def map_kind(self):
        return int(np.argmax(self.masses))

    @property
    def map_pose(self):
        return self.poses[np.argmax(np.where(self.kinds == self.map_kind, self.weights, -1.))]

    @property
    def entropy(self):
        return float(-np.sum(xlogy(self.weights, self.weights)))

    def as_record(self):
        return dict(map_kind=self.map_kind, map_pose=self.map_pose.copy(),
                    masses=self.masses.copy(), entropy=self.entropy,
                    modes=np.column_stack((self.kinds, self.poses, self.weights)),
                    points=self.points.copy(), forces=self.forces.copy(), bounds=self.bounds.copy(),
                    widths=cone_widths(self.forces) if self.widths is None else self.widths.copy())

    def predict(self, locations, directions=True):
        """给出测试位置的孔缘响应、同轮廓质量和离散触觉结果的互信息，均作规划代理。"""
        locations = np.ascontiguousarray(locations, dtype=float).reshape(-1, 2)
        totals = np.zeros((len(locations), 9 if directions else 2))
        conditional = np.zeros(len(locations))
        average_normal = np.zeros_like(locations)
        same = np.zeros(len(locations))
        unvisited = np.zeros(len(locations))
        for profile in self.profiles:
            active = (self.kinds == profile.kind) & (self.weights > 0.)
            if not np.any(active):
                continue
            weights = self.weights[active]
            poses = self.poses[active]
            field = _project(poses, locations, profile.segments)
            contacts = _project(poses, self.points, profile.segments)
            likelihood = np.exp(-.5 * (field[:, :, 0] / RIM_BAND)**2)
            mass = weights[:, None] * likelihood
            same += np.sum(mass * (field[:, :, 3] == contacts[:, -1:, 3]), axis=0)
            seen = np.zeros_like(mass, bool)
            for loop_index in range(len(profile.loops)):
                seen |= ((field[:, :, 3] == loop_index) &
                         np.any(contacts[:, :, 3] == loop_index, axis=1)[:, None])
            unvisited += np.sum(mass * ~seen, axis=0)
            average_normal += np.sum(mass[:, :, None] * field[:, :, 1:3], axis=0)
            totals[:, 0] += weights @ (1. - likelihood)
            entropy = -(xlogy(likelihood, likelihood) + xlogy(1. - likelihood, 1. - likelihood))
            if directions:
                _orientation_bins(field, likelihood, weights, totals, entropy, DEFAULT.half_angle)
            else:
                totals[:, 1] += mass.sum(axis=0)
            conditional += weights @ entropy
        information = -np.sum(xlogy(totals, totals), axis=1) - conditional
        normal = average_normal / np.maximum(1.e-12, np.linalg.norm(average_normal, axis=1)[:, None])
        hit = np.clip(1. - totals[:, 0], 0., 1.)
        coherence = np.linalg.norm(average_normal, axis=1) / np.maximum(1.e-12, hit)
        return dict(hit=hit, same=same, unvisited=unvisited, coherence=np.minimum(1., coherence),
                    information=np.maximum(information, 0.), normal=normal)

    def slide_metrics(self, paths, distances, novel, budget):
        """预测最低支点沿各条射线首次进入孔口的距离，只使用后验轮廓。"""
        positions = np.ascontiguousarray(paths.reshape(-1, 2))
        metrics = np.zeros((len(paths), 4))
        for profile in self.profiles:
            active = (self.kinds == profile.kind) & (self.weights > 1.e-7)
            if not np.any(active):
                continue
            field = _project(self.poses[active], positions, profile.segments)
            inside = field[:, :, 0].reshape(-1, *paths.shape[:2]) < 0.
            first = np.min(np.where(inside & novel, distances, budget), axis=2)
            weights = self.weights[active]
            metrics[:, 0] += weights @ (first <= .75 + 1.e-8)
            metrics[:, 1] += weights @ (first < budget)
            metrics[:, 2] += weights @ (budget - first)
            metrics[:, 3] += weights.sum()
        return metrics

    def candidates(self, count=18, directions=True):
        """分层抽取后验高权重轮廓，抑制已知触点和相邻重复目标。"""
        top = np.argsort(-self.weights, kind='stable')[:24]
        pool = []
        for index in top:
            if self.weights[index] < 1.e-6:
                continue
            sites = self.profiles[self.kinds[index]].sites
            pose = self.poses[index]
            pool.append(rotate(sites, pose[2]) + pose[:2])
        pool = np.vstack(pool)
        _, keep = np.unique(np.round(pool / 1.5), axis=0, return_index=True)
        pool = pool[np.sort(keep)]
        distance = cKDTree(self.points).query(pool)[0]
        pool = pool[distance > 1.5]
        if not len(pool):
            return []
        novelty = 1. - np.exp(-cKDTree(self.points).query(pool)[0] / 6.)
        predictions = self.predict(pool, directions)
        gain = (predictions['information'] + .65 * predictions['hit'] +
                .25 * predictions['same'] + .55 * predictions['unvisited']) * novelty
        gain *= np.sqrt(predictions['hit']) * (.5 + .5 * predictions['coherence'])
        remaining = gain.copy()
        proposals = []
        for _ in range(count):
            selected = int(np.argmax(remaining))
            if remaining[selected] <= 1.e-8:
                break
            location = pool[selected]
            properties = {key: values[selected] for key, values in predictions.items()}
            proposals.append(dict(rim=location, gain=float(gain[selected]),
                                  novelty=float(novelty[selected]), **properties))
            distance = np.linalg.norm(pool - location, axis=1)
            remaining *= 1. - np.exp(-.5 * (distance / 6.)**2)
        return proposals


def infer(profiles, points, forces, bounds, free=None, warm=None, excluded=(), widths=None):
    """从累计观测重新计算近似后验。热启动只增添位姿提议，不重复乘入旧观测。"""
    if not len(points):
        return None
    points = np.ascontiguousarray(points[:, :2], dtype=float)
    forces = unit_forces(forces, len(points))
    widths = cone_widths(forces) if widths is None else np.asarray(widths, float)
    if widths.shape != (len(points),) or np.any(~np.isfinite(widths) | (widths < 0.) | (widths > .5 * np.pi)):
        raise ValueError('每个触点需一个 [0, π/2] 内的摩擦锥投影半角')
    forces[widths >= .5 * np.pi] = 0.
    if len(points) > MAX_CONTACTS:
        keep = np.linspace(0, len(points) - 1, MAX_CONTACTS, dtype=int)
        points, forces, widths = points[keep], forces[keep], widths[keep]
    if free is None or not len(free):
        free = np.empty((0, 2))
    else:
        free = np.unique(free[:, :2], axis=0)
        free = free[np.linspace(0, len(free) - 1, min(24, len(free)), dtype=int)]
    warm = {} if warm is None else warm
    bounds = np.asarray(bounds, float)
    modes, kinds, conditional = [], [], []
    shape_logits = np.full(len(profiles), -np.inf)
    temperature = max(1., len(points) / 8.)
    for profile in profiles:
        kind = profile.kind
        if kind in excluded:
            continue
        result = fit_modes(profile, points, forces, free, bounds, warm.get(kind, ()), widths)
        if result is None:
            continue
        proposals, cost = result
        shape_logits[kind] = -cost[0] / temperature
        kinds.extend([kind] * len(proposals))
        modes.extend(proposals)
        conditional.extend(softmax(-cost / temperature))
    if not modes:
        return None
    masses = softmax(shape_logits)
    kinds = np.array(kinds, int)
    weights = np.array(conditional) * masses[kinds]
    return Posterior(profiles, points, forces, bounds, kinds, np.asarray(modes), weights, masses, widths)
