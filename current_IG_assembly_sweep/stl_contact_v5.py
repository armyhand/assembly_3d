"""完整三角网格的碰撞、接触点、平移扫掠体与装配深度检查。"""

import numpy as np
from numba import njit
from scipy.spatial.transform import Rotation

if __package__:
    from .stl_registration_v5 import distances, profile_data
else:
    from stl_registration_v5 import distances, profile_data


EPS = 2.e-7


def index_mesh(triangles):
    vertices, indices = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
    faces = indices.reshape(-1, 3)
    edges = np.vstack((faces[:, :2], faces[:, 1:], faces[:, [2, 0]]))
    return dict(vertices=vertices, faces=faces, edges=np.unique(np.sort(edges, axis=1), axis=0))


def moved(triangles, pose):
    return triangles @ Rotation.from_rotvec(pose[3:]).as_matrix().T + pose[:3]


def _tree(triangles, owners):
    """按三角形包围盒分组，展平树节点以便连续查询。"""
    lower = triangles.min(axis=1)
    upper = triangles.max(axis=1)
    centers = .5 * (lower + upper)
    boxes, links, order = [], [], []

    def add(indices):
        index = len(boxes)
        boxes.append(np.r_[lower[indices].min(0), upper[indices].max(0)])
        links.append(None)
        start = len(order)
        if len(indices) <= 10:
            order.extend(indices)
            links[index] = (start, len(order), index + 1)
        else:
            axis = np.argmax(np.ptp(centers[indices], axis=0))
            mid = len(indices) // 2
            split = indices[np.argpartition(centers[indices, axis], mid)]
            add(split[:mid])
            add(split[mid:])
            links[index] = (0, 0, len(boxes))

    add(np.arange(len(triangles)))
    return (np.ascontiguousarray(triangles[order]), np.asarray(owners, np.int64)[order],
            np.array(boxes), np.array(links, np.int64), np.c_[lower[order], upper[order]])


def environment(board, templates, scene, forecast=False):
    """真实场景直接使用整块板，预测只放入候选位姿下的局部模板孔壁。"""
    if not forecast:
        triangles = board['triangles']
        owners = np.full(len(triangles), -1, int)
        lookup = {tuple(surface.ravel()): number for number, surface in enumerate(triangles)}
        rounded = {tuple(surface.ravel()): number for number, surface in enumerate(triangles.round(7))}
        for site in scene:
            template = templates[site['kind']]
            for wall in template['walls']:
                for surface in wall + np.r_[site['pose'][:2], 0.]:
                    index = lookup.get(tuple(surface.ravel()))
                    if index is None:
                        index = rounded[tuple(surface.round(7).ravel())]
                    owners[index] = site['slot']
        return dict(tree=_tree(triangles, owners), forecast=False, thickness=board['thickness'])
    meshes, owners, loops = [], [], []
    for index, item in enumerate(scene):
        pose = item['pose'].copy()
        pose[2] = 0.
        for wall in templates[item['kind']]['walls']:
            meshes.append(moved(wall, pose))
            owners.extend([index] * len(wall))
        for loop in templates[item['kind']]['holes']:
            loops.append(moved(np.c_[loop, np.zeros(len(loop))], pose)[:, :2])
    return dict(tree=_tree(np.vstack(meshes), owners), forecast=True,
                outer=profile_data([board['outline']])[0], openings=profile_data(loops)[0])


def check_geometry(env, templates, scene):
    triangles, owners = env['tree'][:2]
    for site in scene:
        model = templates[site['kind']]
        actual = triangles[owners == site['slot']]
        if len(actual) != sum(map(len, model['walls'])):
            raise ValueError('孔壁网格数量不一致')
        indexed = model['mesh']
        if not np.array_equal(indexed['vertices'][indexed['faces']], model['tool']):
            raise ValueError('工具网格索引与原 STL 不一致')
        if np.min(actual[:, :, 2]) != -env['thickness'] or np.max(actual[:, :, 2]) != 0.:
            raise ValueError('孔壁没有贯通面板')
    return len(triangles)


@njit(inline='always')
def _overlaps(lower, upper, box):
    return not (lower[0] > box[3] + EPS or upper[0] < box[0] - EPS or
                lower[1] > box[4] + EPS or upper[1] < box[1] - EPS or
                lower[2] > box[5] + EPS or upper[2] < box[2] - EPS)


@njit
def _pairs(moving, tree, displacement, terminal, margin):
    """运动三角面对应的潜在相交面，包含两端包围盒及旋转弓高。"""
    triangles, owners, boxes, links, bounds = tree
    pairs = np.empty((512, 2), np.int64)
    count = 0
    lower, upper = np.empty(3), np.empty(3)
    for face in range(len(moving)):
        for axis in range(3):
            least = min(moving[face, 0, axis], moving[face, 1, axis], moving[face, 2, axis])
            most = max(moving[face, 0, axis], moving[face, 1, axis], moving[face, 2, axis])
            if len(terminal):
                lower[axis] = min(least, terminal[face, 0, axis], terminal[face, 1, axis],
                                  terminal[face, 2, axis]) - margin
                upper[axis] = max(most, terminal[face, 0, axis], terminal[face, 1, axis],
                                  terminal[face, 2, axis]) + margin
            else:
                lower[axis] = least + min(0., displacement[axis])
                upper[axis] = most + max(0., displacement[axis])
        node = 0
        while node < len(links):
            if not _overlaps(lower, upper, boxes[node]):
                node = links[node, 2]
                continue
            for fixed in range(links[node, 0], links[node, 1]):
                if _overlaps(lower, upper, bounds[fixed]):
                    if count == len(pairs):
                        more = np.empty((count * 2, 2), np.int64)
                        more[:count] = pairs
                        pairs = more
                    pairs[count, 0], pairs[count, 1] = face, fixed
                    count += 1
            node += 1
    return pairs[:count]


@njit(inline='always')
def _cross(first, last):
    return (first[1] * last[2] - first[2] * last[1],
            first[2] * last[0] - first[0] * last[2],
            first[0] * last[1] - first[1] * last[0])


@njit(inline='always')
def _dot(first, last):
    return first[0] * last[0] + first[1] * last[1] + first[2] * last[2]


@njit(inline='always')
def _edge(triangle, index):
    following = (index + 1) % 3
    return (triangle[following, 0] - triangle[index, 0],
            triangle[following, 1] - triangle[index, 1],
            triangle[following, 2] - triangle[index, 2])


@njit(inline='always')
def _direction(first, last, index):
    if index == 0:
        return _cross(_edge(last, 0), _edge(last, 1))
    if index == 1:
        return _cross(_edge(first, 0), _edge(first, 1))
    return _cross(_edge(first, (index - 2) // 3), _edge(last, (index - 2) % 3))


@njit(inline='always')
def _span(face, axis):
    first, middle, last = _dot(face[0], axis), _dot(face[1], axis), _dot(face[2], axis)
    return min(first, middle, last), max(first, middle, last)


@njit
def _times(first, last, velocity, limit):
    """连续 SAT。零宽接触区间允许相切滑动，阻挡发生于两表面将穿越时。"""
    enter, leave, overlap = -1.e30, 1.e30, 1.e30
    for index in range(11):
        axis = _direction(first, last, index)
        length = np.sqrt(_dot(axis, axis))
        if length < 1.e-12:
            continue
        low, high = _span(first, axis)
        begin, end = _span(last, axis)
        separation = max(begin - high, low - end)
        overlap = min(overlap, -separation / length)
        speed = _dot(velocity, axis)
        if abs(speed) <= 1.e-11 * length:
            if separation >= -1.e-9 * length:
                return 2., 0.
        else:
            start_time, end_time = (begin - high) / speed, (end - low) / speed
            enter = max(enter, min(start_time, end_time))
            leave = min(leave, max(start_time, end_time))
            if leave <= max(enter, 0.) + 1.e-10 or enter >= limit:
                return 2., 0.
    return enter, max(0., overlap)


@njit
def _translation(moving, tree, velocity):
    pairs = _pairs(moving, tree, velocity, moving[:0], 0.)
    fraction, depth = 1., 0.
    for pair in pairs:
        entered, crossing = _times(moving[pair[0]], tree[0][pair[1]], velocity, fraction)
        if entered <= fraction:
            depth = max(depth, crossing)
            fraction = max(0., entered)
    return fraction, depth


def translation(template, start, target, env):
    if np.max(np.abs(start[3:] - target[3:])) > 1.e-10:
        raise ValueError('平移时不能改变姿态')
    velocity = target[:3] - start[:3]
    moving = moved(template['tool'], start)
    bottom = moving[:, :, 2].min()
    if bottom + min(0., velocity[2]) >= -1.e-10:
        return target.copy(), 1.
    fraction, depth = _translation(moving, env['tree'], velocity)
    if depth > EPS:
        raise AssertionError(('平移起点已穿入材料', depth))
    if env['forecast'] and velocity[2] < 0. and bottom >= -EPS:
        if len(_top_support(moving, env)):
            fraction = min(fraction, max(0., -bottom / velocity[2]))
    result = start.copy()
    result[:3] += fraction * velocity
    return result, fraction


def _top_support(moving, env):
    vertices = moving.reshape(-1, 3)
    lowest = vertices[vertices[:, 2] < vertices[:, 2].min() + EPS]
    supported = ((distances(lowest, env['outer']) < EPS) &
                 (distances(lowest, env['openings']) > -EPS))
    return lowest[supported]


@njit
def _crossings(first, last, buffer, count):
    """求第一三角形的三条边与第二三角面的真实公共点。"""
    normal = _cross(_edge(last, 0), _edge(last, 1))
    norm = np.sqrt(_dot(normal, normal))
    if norm <= 1.e-15:
        return count
    plane = _dot(last[0], normal)
    for index in range(3):
        start = first[index]
        finish = first[(index + 1) % 3]
        initial = _dot(start, normal) - plane
        final = _dot(finish, normal) - plane
        if abs(initial) <= EPS * norm:
            factor = 0.
        elif initial * final < 0.:
            factor = initial / (initial - final)
        else:
            continue
        point = (start[0] + factor * (finish[0] - start[0]),
                 start[1] + factor * (finish[1] - start[1]),
                 start[2] + factor * (finish[2] - start[2]))
        valid = True
        for side in range(3):
            edge = _edge(last, side)
            delta = (point[0] - last[side, 0], point[1] - last[side, 1], point[2] - last[side, 2])
            if _dot(_cross(edge, delta), normal) < -EPS * norm * np.sqrt(_dot(edge, edge)):
                valid = False
                break
        if valid:
            buffer[count, 0], buffer[count, 1], buffer[count, 2] = point
            count += 1
    return count


@njit
def _contacts(moving, tree):
    stationary = np.zeros(3)
    pairs = _pairs(moving, tree, stationary, moving[:0], 0.)
    points = np.empty((6 * len(pairs), 3))
    owners = np.empty(6 * len(pairs), np.int64)
    count, penetration = 0, 0.
    for pair in pairs:
        first, last = moving[pair[0]], tree[0][pair[1]]
        previous = count
        count = _crossings(first, last, points, count)
        count = _crossings(last, first, points, count)
        if count > previous:
            owners[previous:count] = tree[1][pair[1]]
            unused, depth = _times(first, last, stationary, 1.)
            penetration = max(penetration, depth)
    return points[:count], owners[:count], penetration


def contacts(template, pose, env, surface_slide):
    moving = moved(template['tool'], pose)
    physical, owners, penetration = _contacts(moving, env['tree'])
    if penetration > EPS:
        raise AssertionError(('STL 表面相交', penetration))
    selected = (owners >= 0) & ((physical[:, 2] < -EPS) | surface_slide | (moving[:, :, 2].min() < -EPS))
    features = physical[selected].copy()
    if len(features):
        features[abs(features[:, 2]) <= EPS * 4., 2] = 0.
    if env['forecast'] and abs(moving[:, :, 2].min()) <= EPS:
        physical = np.vstack([physical, _top_support(moving, env)])
    return physical, features, owners[selected], penetration


@njit
def _arc_separated(moving, terminal, fixed, pivot, axis, angle, margin):
    for index in range(11):
        direction = _direction(moving, fixed, index)
        length = np.sqrt(_dot(direction, direction))
        if length < 1.e-12:
            continue
        lower, upper = _span(fixed, direction)
        first, last = _span(moving, direction)
        end_low, end_high = _span(terminal, direction)
        low, high = min(first, end_low), max(last, end_high)
        if max(lower - high, low - upper) > margin * length:
            return True
        if max(lower - high, low - upper) < -1.e-10 * length:
            continue
        for vertex in moving:
            relative = (vertex[0] - pivot[0], vertex[1] - pivot[1], vertex[2] - pivot[2])
            parallel = _dot(relative, axis)
            constant = _dot(direction, pivot) + parallel * _dot(direction, axis)
            cosine = _dot(relative, direction) - parallel * _dot(direction, axis)
            sine = _dot(_cross(axis, relative), direction)
            phase = np.arctan2(sine, cosine)
            for turn in range(-1, 2):
                position = phase + turn * np.pi
                if min(0., angle) < position < max(0., angle):
                    value = constant + cosine * np.cos(position) + sine * np.sin(position)
                    low, high = min(low, value), max(high, value)
        if max(lower - high, low - upper) >= -1.e-10 * length:
            return True
    return False


@njit
def _certify_arc(moving, terminal, tree, pivot, axis, angle, margin):
    pairs = _pairs(moving, tree, np.zeros(3), terminal, margin)
    for pair in pairs:
        if not _arc_separated(moving[pair[0]], terminal[pair[0]], tree[0][pair[1]],
                              pivot, axis, angle, margin):
            return False
    return True


def rotation_prefix(template, pose, pivot, axis, angle, env, pivot_pose):
    axis = axis / np.linalg.norm(axis)
    first = moved(template['tool'], pose)
    radius = np.linalg.norm(first - pivot, axis=2).max()
    checks = 0

    def advance(start, end, initial, terminal, depth):
        nonlocal checks
        if checks >= 128:
            return start
        checks += 1
        arc = (end - start) * angle
        sagitta = radius * (1. - np.cos(.5 * arc))
        if _certify_arc(initial, terminal, env['tree'], pivot, axis, arc, sagitta):
            return end
        if depth >= 32 or radius * abs(arc) <= 1.e-8:
            return start
        middle = .5 * (start + end)
        halfway = moved(template['tool'], pivot_pose(pose, pivot, axis, angle * middle))
        permitted = advance(start, middle, initial, halfway, depth + 1)
        if permitted < middle:
            return permitted
        return advance(middle, end, halfway, terminal, depth + 1)

    final = moved(template['tool'], pivot_pose(pose, pivot, axis, angle))
    fraction = advance(0., 1., first, final, 0)
    return pivot_pose(pose, pivot, axis, angle * fraction), fraction, checks


@njit
def _columns(triangles, velocity, shape):
    """逐列计算与闭合网格的交点，保留多轴间的空隙和凹形边界。"""
    spans = np.zeros((shape[0], shape[1], shape[2] + 1), np.int16)
    for face in triangles:
        first, second, third = face
        horizontal = second[0] - first[0]
        vertical = second[1] - first[1]
        across = third[0] - first[0]
        along = third[1] - first[1]
        area = horizontal * along - vertical * across
        if abs(area) < 1.e-13:
            continue
        lower_x = max(0, int(np.ceil(min(first[0], second[0], third[0]) - 1.e-8)))
        upper_x = min(shape[0] - 1, int(np.floor(max(first[0], second[0], third[0]) + 1.e-8)))
        lower_y = max(0, int(np.ceil(min(first[1], second[1], third[1]) - 1.e-8)))
        upper_y = min(shape[1] - 1, int(np.floor(max(first[1], second[1], third[1]) + 1.e-8)))
        for column in range(lower_x, upper_x + 1):
            delta_x = column + 2.71828e-9 - first[0]
            for row in range(lower_y, upper_y + 1):
                delta_y = row + 3.14159e-9 - first[1]
                alpha = (delta_x * along - delta_y * across) / area
                beta = (horizontal * delta_y - vertical * delta_x) / area
                if alpha < 0. or beta < 0. or alpha + beta > 1.:
                    continue
                level = first[2] + alpha * (second[2] - first[2]) + beta * (third[2] - first[2])
                if area > 0.:
                    end = int(np.floor(level + max(0., velocity) + 1.e-9)) + 1
                    spans[column, row, min(shape[2], max(0, end))] -= 1
                else:
                    start = int(np.ceil(level + min(0., velocity) - 1.e-9))
                    spans[column, row, min(shape[2], max(0, start))] += 1
    mask = np.zeros(shape, np.bool_)
    for column in range(shape[0]):
        for row in range(shape[1]):
            count = 0
            for layer in range(shape[2]):
                count += spans[column, row, layer]
                mask[column, row, layer] = count > 0
    return mask


@njit
def _lateral(mask, triangles, velocity):
    """斜向平移额外标记在运动中穿过工具表面的体素中心。"""
    for face in triangles:
        first, second = _edge(face, 0), _edge(face, 1)
        normal = _cross(first, second)
        rate = _dot(normal, velocity)
        if abs(rate) < 1.e-12:
            continue
        lower, upper = np.empty(3, np.int64), np.empty(3, np.int64)
        for axis in range(3):
            least = min(face[0, axis], face[1, axis], face[2, axis])
            most = max(face[0, axis], face[1, axis], face[2, axis])
            lower[axis] = max(0, int(np.ceil(least + min(0., velocity[axis]))))
            upper[axis] = min(mask.shape[axis], int(np.floor(most + max(0., velocity[axis]))) + 1)
        for column in range(lower[0], upper[0]):
            for row in range(lower[1], upper[1]):
                for layer in range(lower[2], upper[2]):
                    if mask[column, row, layer]:
                        continue
                    relative = (column - face[0, 0], row - face[0, 1], layer - face[0, 2])
                    fraction = _dot(normal, relative) / rate
                    if not 0. <= fraction <= 1.:
                        continue
                    alpha = _dot(_cross(relative, second), velocity) / rate
                    beta = _dot(_cross(first, relative), velocity) / rate
                    if 0. <= beta <= alpha <= 1.:
                        mask[column, row, layer] = True


def swept_voxels(template, start, end, origin, size, shape):
    triangles = (moved(template['tool'], start) - origin) / size - .5
    velocity = (end[:3] - start[:3]) / size
    lower = np.maximum(0, np.ceil(triangles.min(axis=(0, 1)) + np.minimum(0., velocity) - 1.e-8).astype(int))
    upper = np.minimum(shape, np.floor(triangles.max(axis=(0, 1)) + np.maximum(0., velocity) + 1.e-8).astype(int) + 1)
    if np.any(upper <= lower):
        return np.empty(0, int)
    triangles -= lower
    lateral = np.any(abs(velocity[:2]) > 1.e-12)
    mask = _columns(triangles, 0. if lateral else velocity[2], tuple(upper - lower))
    if lateral:
        _lateral(mask, triangles, velocity)
    indices = np.nonzero(mask)
    return np.ravel_multi_index(tuple(values + offset for values, offset in zip(indices, lower)), shape)


def fits(template, pose, env):
    """从完全离板的状态沿法向连续查询到目标深度。肩部可与板面相切。"""
    start = pose.copy()
    start[2] = 1.
    final, fraction = translation(template, start, pose, env)
    return fraction >= 1. - EPS / max(1., abs(pose[2]) + 1.)
