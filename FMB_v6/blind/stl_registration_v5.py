"""在公开板面法向约束下，利用实测接触和自由空间联合配准全部 STL 轮廓。"""

import numpy as np
from numba import njit
from scipy.optimize import least_squares


def profile_data(loops):
    segments, samples = [], []
    for index, loop in enumerate(loops):
        edges = np.roll(loop, -1, axis=0) - loop
        lengths = np.linalg.norm(edges, axis=1)
        if np.any(lengths <= 1.e-12):
            raise ValueError('STL 轮廓存在零长边')
        segments.append(np.c_[loop, edges, 1. / lengths**2, np.full(len(loop), index)])
        along = np.r_[0., np.cumsum(lengths)]
        positions = np.linspace(0., along[-1], max(12, int(np.ceil(along[-1] / 2.))), endpoint=False)
        indices = np.searchsorted(along, positions, side='right') - 1
        samples.append(loop[indices] + edges[indices] * ((positions - along[indices]) / lengths[indices])[:, None])
    return np.vstack(segments), np.vstack(samples)


@njit(cache=True)
def _nearest(horizontal, vertical, segments):
    best = 1.e30
    owner = -1
    inside = False
    normal_x, normal_y = 0., 0.
    for index in range(len(segments)):
        relative_x = horizontal - segments[index, 0]
        relative_y = vertical - segments[index, 1]
        delta_x, delta_y = segments[index, 2], segments[index, 3]
        if (relative_y < 0.) != (relative_y < delta_y):
            if (relative_x * delta_y < relative_y * delta_x) == (delta_y > 0.):
                inside = not inside
        projection = (relative_x * delta_x + relative_y * delta_y) * segments[index, 4]
        fraction = min(1., max(0., projection))
        residual_x = relative_x - fraction * delta_x
        residual_y = relative_y - fraction * delta_y
        distance = residual_x**2 + residual_y**2
        if distance < best:
            best = distance
            owner = index
            normal_x, normal_y = residual_x, residual_y
    signed = np.sqrt(best) * (-1. if inside else 1.)
    if best > 1.e-20:
        normal_x /= signed
        normal_y /= signed
    else:
        normal_x = -segments[owner, 3] * np.sqrt(segments[owner, 4])
        normal_y = segments[owner, 2] * np.sqrt(segments[owner, 4])
    return signed, normal_x, normal_y, int(segments[owner, 5])


@njit(cache=True)
def distances(points, segments):
    values = np.empty(len(points))
    for index in range(len(points)):
        values[index] = _nearest(points[index, 0], points[index, 1], segments)[0]
    return values


def field(points, template, pose=None):
    points = np.asarray(points, float)
    if pose is None:
        return distances(points, template['profile'][0])
    cosine, sine = np.cos(pose[5]), np.sin(pose[5])
    local = (points[:, :2] - pose[:2]) @ np.array([[cosine, -sine], [sine, cosine]])
    return distances(local, template['profile'][0])


@njit(cache=True)
def _residual(parameters, points, observed, segments):
    count = len(points)
    values = np.empty(count)
    derivatives = np.empty((count, len(parameters)))
    owners = np.empty(count, np.int64)
    yaw = parameters[2] if len(parameters) == 3 else 0.
    cosine, sine = np.cos(yaw), np.sin(yaw)
    for index in range(count):
        delta_x = points[index, 0] - parameters[0]
        delta_y = points[index, 1] - parameters[1]
        local_x = cosine * delta_x + sine * delta_y
        local_y = -sine * delta_x + cosine * delta_y
        distance, normal_x, normal_y, owner = _nearest(local_x, local_y, segments)
        weight = 1. if index < observed else (.4 if distance > 0. else 0.)
        values[index] = weight * distance
        derivatives[index, 0] = weight * (-cosine * normal_x + sine * normal_y)
        derivatives[index, 1] = weight * (-sine * normal_x - cosine * normal_y)
        if len(parameters) == 3:
            derivatives[index, 2] = weight * (normal_x * local_y - normal_y * local_x)
        owners[index] = owner
    return values, derivatives, owners


@njit(cache=True)
def _rank_starts(starts, points, observed, segments):
    score = np.empty(len(starts))
    for number in range(len(starts)):
        parameters = starts[number]
        yaw = parameters[2] if len(parameters) == 3 else 0.
        cosine, sine = np.cos(yaw), np.sin(yaw)
        total = 0.
        for index in range(len(points)):
            delta_x = points[index, 0] - parameters[0]
            delta_y = points[index, 1] - parameters[1]
            horizontal = cosine * delta_x + sine * delta_y
            vertical = -sine * delta_x + cosine * delta_y
            value = _nearest(horizontal, vertical, segments)[0]
            total += value**2 if index < observed else .16 * max(0., value)**2
        score[number] = total
    return score


def _initializations(points, observed, template, reference):
    segments, samples = template['profile']
    cloud = points[:observed]
    center = cloud.mean(axis=0)
    first = cloud[np.argmax(np.linalg.norm(cloud - center, axis=1))]
    last = cloud[np.argmax(np.linalg.norm(cloud - first, axis=1))]
    starts = [np.r_[center, 0.], np.r_[reference, 0.]]
    starts.extend(np.column_stack((first - samples, np.zeros(len(samples)))))
    if not template['order']:
        centered = cloud - center
        coefficients = np.linalg.lstsq(np.c_[2. * centered, np.ones(len(cloud))],
                                       np.sum(centered**2, axis=1), rcond=None)[0]
        starts.append(np.r_[center + coefficients[:2], 0.])
        starts = np.array(starts)[:, :2].copy()
    else:
        chord = last - first
        pairs = samples[None] - samples[:, None]
        differences = np.abs(np.linalg.norm(pairs, axis=2) - np.linalg.norm(chord))
        np.fill_diagonal(differences, np.inf)
        rows, columns = np.unravel_index(np.argsort(differences.ravel())[:240], differences.shape)
        vectors = pairs[rows, columns]
        angles = np.arctan2(chord[1], chord[0]) - np.arctan2(vectors[:, 1], vectors[:, 0])
        period = 2. * np.pi / template['order']
        middle = .5 * (samples[rows] + samples[columns])
        rotated = np.c_[np.cos(angles) * middle[:, 0] - np.sin(angles) * middle[:, 1],
                        np.sin(angles) * middle[:, 0] + np.cos(angles) * middle[:, 1]]
        starts.extend(np.c_[.5 * (first + last) - rotated, (angles + period / 2.) % period - period / 2.])
        starts = np.array(starts)
    kept = np.linspace(0, observed - 1, min(observed, 16)).astype(int)
    optional = np.arange(observed, len(points))
    subset = np.r_[kept, optional[::max(1, len(optional) // 12)]]
    score = _rank_starts(starts, points[subset], len(kept), segments)
    order = np.argsort(score + 1.e-7 * np.linalg.norm(starts[:, :2] - reference, axis=1))
    selected = []
    for index in order:
        candidate = starts[index]
        if any(np.linalg.norm(candidate[:2] - old[:2]) < 1.5 and
               np.linalg.norm(candidate[2:] - old[2:]) < .18 for old in selected):
            continue
        selected.append(candidate)
        if len(selected) == 4:
            break
    return selected


def fit(points, template, initial, nfev, empty, reference):
    """所有轴共用一组平移和偏航参数，圆轴只估计平移。"""
    contacts = np.asarray(points)[:, :2]
    if len(contacts) > 120:
        contacts = contacts[np.linspace(0, len(contacts) - 1, 120).astype(int)]
    count = len(contacts)
    cloud = np.ascontiguousarray(contacts) if empty is None else np.vstack([contacts, empty[:, :2]])
    segments = template['profile'][0]
    active = [0, 1, 5] if template['order'] else [0, 1]
    starts = (_initializations(cloud, count, template, reference) if initial is None
              else [initial[active]])
    previous = [None, None]

    def values(parameters):
        if previous[0] is None or not np.array_equal(parameters, previous[0]):
            previous[:] = parameters.copy(), _residual(parameters, cloud, count, segments)
        return previous[1]

    best = None
    for start in starts:
        result = least_squares(lambda parameters: values(parameters)[0], start,
                               jac=lambda parameters: values(parameters)[1],
                               x_scale=[4., 4., .2][:len(active)], max_nfev=min(nfev, 36))
        if best is None or result.cost < best.cost:
            best = result
        if best.cost < 1.e-12:
            break
    parameters = best.x
    pose = np.r_[parameters[:2], -template['depth'], 0., 0., parameters[2] if len(active) == 3 else 0.]
    residuals, jacobian, owners = values(parameters)
    wall_error = residuals[:count]
    cost = float(np.mean(wall_error**2))
    rank = int(np.linalg.matrix_rank(jacobian[:count], tol=.04))
    covariance = np.zeros((6, 6))
    covariance[np.ix_(active, active)] = np.linalg.inv(
        jacobian.T.dot(jacobian) / .08**2 + np.eye(len(active)) * .008)
    support = len(np.unique(owners[:count][abs(wall_error) < .65]))
    return dict(kind=template['kind'], pose=pose, covariance=covariance, surface_cost=cost,
                cost=cost, score=cost / .01, rank=rank + 6 - len(active), section_rank=rank + 1,
                depth_unresolved=False, pose_modes=[pose.copy()], axis_support=support)


@njit(cache=True)
def _inside(tip, segments):
    for index in range(len(tip)):
        start, finish = tip[index], tip[(index + 1) % len(tip)]
        if _nearest(start[0], start[1], segments)[0] > 1.e-8:
            return False
        horizontal, vertical = finish[0] - start[0], finish[1] - start[1]
        for edge in segments:
            relative_x, relative_y = edge[0] - start[0], edge[1] - start[1]
            determinant = horizontal * edge[3] - vertical * edge[2]
            if abs(determinant) <= 1.e-12:
                continue
            along = (relative_x * edge[3] - relative_y * edge[2]) / determinant
            across = (relative_x * vertical - relative_y * horizontal) / determinant
            if 1.e-10 < along < 1. - 1.e-10 and 1.e-10 < across < 1. - 1.e-10:
                return False
    return True


def compatible(template, pose, estimated):
    """在候选地图中预估是否可插入。真实试装另做三维全深度检测。"""
    yaw = pose[5] - estimated[5]
    cosine, sine = np.cos(yaw), np.sin(yaw)
    matrix = np.array([[cosine, sine], [-sine, cosine]])
    cosine, sine = np.cos(estimated[5]), np.sin(estimated[5])
    offset = (pose[:2] - estimated[:2]) @ np.array([[cosine, -sine], [sine, cosine]])
    return all(_inside(tip @ matrix + offset, template['profile'][0]) for tip in template['tips'])
