"""直接读取 FMB 的两个 STL。长度单位为 mm，板面为 z=0，局部轴尖为 z=0。"""

from hashlib import sha256
from pathlib import Path
import struct

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


CAD_DIR = Path(r'D:\撰写与发表的学术论文\第二篇论文\三维零件\FMB bench')
DEFAULT_PEG = CAD_DIR / 'peg.stl'
DEFAULT_BOARD = CAD_DIR / 'peg_board.stl'
END_TOL = 1.e-7
STATIONS = (
    ('方圆双轴', 'Square + round', 2, 1),
    ('椭圆轴', 'Ellipse', 1, 2),
    ('圆角矩形轴', 'Rounded rectangle', 1, 2),
    ('五角星轴', 'Star', 1, 5),
    ('圆轴', 'Circle', 1, 0),
    ('双方轴', 'Twin squares', 2, 2),
    ('圆角六边形轴', 'Hexagon', 1, 6),
    ('三圆轴', 'Triple round', 3, 3),
    ('拱形轴', 'Arch', 1, 1),
)


def mesh_components(triangles, check_closed=False):
    vertices, indices = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
    faces = indices.reshape(-1, 3)
    edges = np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    if check_closed:
        unique, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
        if np.any(counts != 2) or len(np.unique(edges, axis=0)) != 2 * len(unique):
            raise ValueError('STL 网格存在开口、重复面或朝向不一致的三角面')
    connectivity = coo_matrix((np.ones(len(edges)), edges.T), shape=(len(vertices),) * 2)
    count, labels = connected_components(connectivity, directed=False)
    return [triangles[labels[faces[:, 0]] == number] for number in range(count)]


def read_mesh(path):
    path = Path(path).resolve()
    data = path.read_bytes()
    if len(data) < 84:
        raise ValueError('STL 文件不完整 {}'.format(path))
    count = struct.unpack_from('<I', data, 80)[0]
    if len(data) == 84 + count * 50:
        record = np.dtype([('normal', '<3f4'), ('vertices', '<f4', (3, 3)), ('flags', '<u2')])
        triangles = np.frombuffer(data, record, count=count, offset=84)['vertices'].astype(float)
    else:
        coords = [line.split()[1:] for line in data.splitlines() if line.lstrip().startswith(b'vertex ')]
        triangles = np.asarray(coords, float).reshape(-1, 3, 3)
    if not len(triangles) or not np.isfinite(triangles).all():
        raise ValueError('STL 顶点无效 {}'.format(path))
    bodies = mesh_components(triangles, check_closed=True)
    bounds = np.array([triangles.min(axis=(0, 1)), triangles.max(axis=(0, 1))])
    info = dict(path=str(path), sha256=sha256(data).hexdigest(), bounds=bounds,
                body_count=len(bodies), triangle_count=len(triangles))
    return bodies, info


def face_contours(triangles, height):
    """沿水平面的边界行走，剔除共面三角形之间的内部棱。"""
    planar = triangles[np.all(abs(triangles[:, :, 2] - height) <= END_TOL, axis=1)]
    points, indices = np.unique(planar[:, :, :2].reshape(-1, 2), axis=0, return_inverse=True)
    edges = set()
    for first, second, third in indices.reshape(-1, 3):
        for start, end in ((first, second), (second, third), (third, first)):
            if (end, start) in edges:
                edges.remove((end, start))
            else:
                edges.add((start, end))
    following = dict(sorted(edges))
    if len(following) != len(edges) or set(following) != set(following.values()):
        raise ValueError('STL 端面轮廓未闭合')
    contours = []
    while following:
        start = next(iter(following))
        loop = [start]
        adjacent = following.pop(start)
        while adjacent != start:
            loop.append(adjacent)
            adjacent = following.pop(adjacent)
        contours.append(points[loop])
    return contours


def contour_center(contour):
    following = np.roll(contour, -1, axis=0)
    cross = np.cross(contour, following)
    return np.sum((contour + following) * cross[:, None], axis=0) / (3. * cross.sum())


def mouth_clearance(hole, peg):
    """检查整个端面轮廓的顶点、线段与孔缘位置关系。"""
    starts = hole[:, None]
    edges = np.roll(starts, -1, axis=0) - starts
    relative = peg[None] - starts
    horizontal = edges[:, :, 0]
    vertical = edges[:, :, 1]
    intersections = (starts[:, :, 1] > peg[:, 1]) != (starts[:, :, 1] + vertical > peg[:, 1])
    crossings = (relative[:, :, 0] * vertical < relative[:, :, 1] * horizontal) == (vertical > 0.)
    if not np.all((intersections & crossings).sum(axis=0) % 2):
        return -np.inf
    peg_edges = (np.roll(peg, -1, axis=0) - peg)[None]
    left = np.cross(edges, relative)
    right = np.cross(edges, relative + peg_edges)
    up = np.cross(peg_edges, -relative)
    down = np.cross(peg_edges, edges - relative)
    if np.any((left * right <= 0.) & (up * down <= 0.) & (abs(np.cross(edges, peg_edges)) > 1.e-12)):
        return -np.inf

    def nearest(delta, directions):
        fraction = (delta * directions).sum(axis=-1) / (directions ** 2).sum(axis=-1)
        return np.linalg.norm(delta - directions * np.clip(fraction, 0., 1.)[:, :, None], axis=2).min()

    return float(min(nearest(relative, edges), nearest(-relative, peg_edges)))


def match_footprints(holes, profiles):
    if len(profiles) != len(holes):
        return None
    best = None
    for flip in (np.array([1., -1., -1.]), np.array([-1., 1., -1.])):
        transformed = [profile * flip[:2] for profile in profiles]
        costs = np.array([[np.linalg.norm(contour_center(peg) - contour_center(hole))
                           for peg in transformed] for hole in holes])
        _, order = linear_sum_assignment(costs)
        pin_edges = np.vstack(transformed)
        hole_edges = np.vstack(holes)
        alignment = .5 * (hole_edges.min(0) + hole_edges.max(0) - pin_edges.min(0) - pin_edges.max(0))
        for shift in (np.zeros(2), alignment):
            tips = [transformed[number] + shift for number in order]
            clearances = [mouth_clearance(hole, tip) for hole, tip in zip(holes, tips)]
            if min(clearances) <= 0.:
                continue
            if best is None or min(clearances) > min(best['gaps']):
                best = dict(flip=flip, offset=shift, tips=tips, gaps=clearances)
    return best


def _board_geometry(board):
    origin = np.r_[board[:, :, :2].min(axis=(0, 1)), board[:, :, 2].max()]
    board = board - origin
    thickness = -board[:, :, 2].min()
    width, height = board[:, :, :2].max(axis=(0, 1))
    faces = board[np.ptp(board[:, :, 2], axis=1) > END_TOL]
    walls = mesh_components(faces)
    outer = max(walls, key=lambda patch: np.ptp(patch[:, :, 0]))
    groups = [[] for _ in STATIONS]
    for wall in walls:
        if wall is outer:
            continue
        rim = wall[abs(wall[:, :, 2]) < END_TOL, :2]
        center = (rim.min(axis=0) + rim.max(axis=0)) * .5
        column = int(3 * center[0] / width)
        row = 2 - int(3 * center[1] / height)
        groups[row * 3 + column].append(wall)
    top = face_contours(board, 0.)
    perimeter = max(top, key=lambda loop: np.ptp(loop[:, 0]))
    openings = [loop for loop in top if loop is not perimeter]
    stations = []
    for group, (name, english, count, order) in zip(groups, STATIONS):
        if len(group) != count:
            raise ValueError('{} 的孔壁连通分量数量与面板不一致'.format(name))
        loops = []
        for wall in group:
            rim = wall[abs(wall[:, :, 2]) < END_TOL, :2]
            location = np.unique(rim, axis=0).mean(axis=0)
            index = np.argmin([np.linalg.norm(loop.mean(axis=0) - location) for loop in openings])
            loop = openings.pop(index)
            if not np.array_equal(np.unique(loop, axis=0), np.unique(rim, axis=0)):
                raise ValueError('孔口与孔壁网格不匹配')
            loops.append(loop)
        center = np.mean([contour_center(loop) for loop in loops], axis=0)
        stations.append(dict(name=name, english=english, order=order, board_center=center,
                             holes=[loop - center for loop in loops],
                             walls=[wall - np.r_[center, 0.] for wall in group]))
    if openings:
        raise ValueError('面板仍有未配对孔口')
    return stations, dict(triangles=board, origin=origin, thickness=thickness, width=width,
                          height=height, outline=perimeter, outside=outer)


def load_geometry(peg_path=DEFAULT_PEG, board_path=DEFAULT_BOARD):
    """按网格连通性拆分夹持件，整件翻转并按完整轮廓与九个工位一一匹配。"""
    pegs, peg_info = read_mesh(peg_path)
    boards, board_info = read_mesh(board_path)
    if len(pegs) != len(STATIONS) or len(boards) != 1:
        raise ValueError('需要 peg.stl 中的九个闭合实体和 peg_board.stl 中的一整块面板')
    targets, layout = _board_geometry(boards[0])
    board_info.update(layout)
    profiles = []
    for body in pegs:
        tip_height = body[:, :, 2].max()
        loops = face_contours(body, tip_height)
        origin = np.r_[np.mean([contour_center(loop) for loop in loops], axis=0), tip_height]
        profiles.append((origin, [loop - origin[:2] for loop in loops]))
    costs = np.full((len(targets), len(pegs)), np.inf)
    compatible = {}
    for kind, target in enumerate(targets):
        for index, (_, loops) in enumerate(profiles):
            match = match_footprints(target['holes'], loops)
            if match is not None:
                compatible[kind, index] = match
                spans = np.ptp(np.vstack(target['holes']), axis=0) - np.ptp(np.vstack(match['tips']), axis=0)
                costs[kind, index] = np.linalg.norm(spans)
    for kind, index in zip(*linear_sum_assignment(costs)):
        target = targets[kind]
        orientation = compatible[kind, index]
        origin = profiles[index][0]
        tool = (pegs[index] - origin) * orientation['flip']
        tool[:, :, :2] += orientation['offset']
        top = tool[:, :, 2].max()
        levels = np.unique(tool[:, :, 2])
        shoulders = levels[(levels > END_TOL) & (levels < top - END_TOL)]
        depth = float(shoulders[0]) if len(shoulders) else board_info['thickness']
        target.update(orientation, tool=tool, kind=int(kind), source_index=int(index),
                      source_origin=origin, depth=depth, length=top)
    return targets, peg_info, board_info
