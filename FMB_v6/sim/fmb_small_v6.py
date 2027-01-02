"""Assembly geometry for the supplied FMB small board and nine independent tools."""

from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

if __package__:
    from .cad_axes_v5 import END_TOL, contour_center, face_contours, mesh_components, mouth_clearance, read_mesh
else:
    from cad_axes_v5 import END_TOL, contour_center, face_contours, mesh_components, mouth_clearance, read_mesh


PARTITIONS = np.array([[57., 106.], [56., 111.]])
AUXILIARY_CENTERS = np.array([[7.25, 7.25], [7.25, 157.25], [157.25, 7.25], [157.25, 157.25]])

# File stem, label, pin count, nominal symmetry order, and rigid alignment in board coordinates.
STATIONS = (
    ('double', '方圆双轴', 'Square + round', 2, 1, 18.999912968, (32.035225677, 136.583017246)),
    ('oval', '椭圆轴', 'Oval', 1, 2, 18.000215087, (83.428513230, 133.766086935)),
    ('rectangular', '圆角矩形轴', 'Rectangle', 1, 2, -168.999911882, (133.939152181, 134.998948409)),
    ('star', '五角星轴', 'Star', 1, 5, -129.002685964, (30.275176098, 85.190993721)),
    ('pentagon', '五边形轴', 'Pentagon', 1, 5, 55.986865236, (81.315151104, 83.078910469)),
    ('L_shaped', 'L 形轴', 'L-shaped', 1, 1, -12.000118151, (127.560057164, 80.571079317)),
    ('hexagonal', '六边形轴', 'Hexagon', 1, 6, 166.999969054, (28.867144096, 32.390942637)),
    ('trible', '三圆轴', 'Triple round', 3, 3, 163.000228461, (79.555172819, 30.278997228)),
    ('ao', 'AO 异形轴', 'AO', 1, 1, 14.000103815, (129.476300487, 31.944757866)),
)


def _cap(loop, height):
    vertices = np.c_[loop[::-1], np.full(len(loop), height)]
    return vertices[np.column_stack((np.zeros(len(loop) - 2, dtype=int),
                                     np.arange(1, len(loop) - 1), np.arange(2, len(loop))))]


def _seal_auxiliary_holes(board, top, thickness):
    auxiliary = [loop for loop in top
                 if np.any(np.linalg.norm(AUXILIARY_CENTERS - contour_center(loop), axis=1) < .01)]
    bottom = face_contours(board, -thickness)
    if len(auxiliary) != len(AUXILIARY_CENTERS):
        raise ValueError('小孔板的四个角部辅助孔与场景定义不一致')
    keep = np.ones(len(board), dtype=bool)
    caps = []
    for loop in auxiliary:
        lower, upper = loop.min(axis=0), loop.max(axis=0)
        interior = (board[:, :, :2] >= lower - END_TOL) & (board[:, :, :2] <= upper + END_TOL)
        keep &= ~interior.all(axis=(1, 2))
        matching = [other for other in bottom
                    if np.array_equal(np.unique(other, axis=0), np.unique(loop, axis=0))]
        if len(matching) != 1:
            raise ValueError('辅助孔上下口轮廓不一致')
        caps.extend((_cap(loop, 0.), _cap(matching[0], -thickness)))
    sealed = np.concatenate([board[keep], *caps])
    if len(mesh_components(sealed, check_closed=True)) != 1:
        raise ValueError('封平辅助孔后的面板必须为一个闭合网格')
    return sealed, auxiliary


def _wall_key(vertices):
    return frozenset(map(tuple, vertices))


def _load_board(board_path):
    bodies, info = read_mesh(board_path)
    if len(bodies) != 1:
        raise ValueError('FMB 小孔板必须为一个闭合实体')
    board = bodies[0][:, :, [1, 2, 0]]
    origin = np.r_[board[:, :, :2].min(axis=(0, 1)), board[:, :, 2].max()]
    board -= origin
    thickness = float(-board[:, :, 2].min())
    width, height = board[:, :, :2].max(axis=(0, 1))
    raw_top = face_contours(board, 0.)
    board, auxiliary = _seal_auxiliary_holes(board, raw_top, thickness)
    top = face_contours(board, 0.)
    outline = max(top, key=lambda loop: np.ptp(loop[:, 0]))
    walls = mesh_components(board[np.ptp(board[:, :, 2], axis=1) > END_TOL])
    wall_by_mouth = {_wall_key(wall[abs(wall[:, :, 2]) <= END_TOL, :2]): wall for wall in walls}
    groups = [[] for _ in STATIONS]
    for loop in top:
        if loop is outline:
            continue
        center = contour_center(loop)
        column = np.searchsorted(PARTITIONS[0], center[0])
        row = 2 - np.searchsorted(PARTITIONS[1], center[1])
        wall = wall_by_mouth.pop(_wall_key(loop), None)
        if wall is None or wall[:, :, 2].min() != -thickness:
            raise ValueError('装配孔口没有贯通的匹配孔壁')
        groups[row * 3 + column].append((loop, wall))
    if set(wall_by_mouth) != {_wall_key(outline)}:
        raise ValueError('小孔板仍有未配对孔壁')
    info.update(triangles=board, origin=origin, thickness=thickness, width=width, height=height,
                outline=outline, auxiliary_holes=auxiliary, partitions=PARTITIONS.copy(),
                collision_triangle_count=len(board))
    return groups, info


def load_fmb_small(peg_directory, board_path):
    """Convert the supplied STL coordinates to the existing v6 scene representation."""
    peg_directory = Path(peg_directory)
    groups, board = _load_board(board_path)
    targets, source_hashes = [], {}
    for kind, (group, station) in enumerate(zip(groups, STATIONS)):
        stem, name, english, axis_count, order, yaw_deg, center = station
        center = np.asarray(center)
        filename = 'peg_{}-pin.stl'.format(stem)
        bodies, source = read_mesh(peg_directory / filename)
        if len(bodies) != 1 or len(group) != axis_count:
            raise ValueError('{} 的工具实体或装配孔数量有误'.format(filename))
        raw_tool = bodies[0]
        tip_height = raw_tool[:, :, 2].min()
        loops = face_contours(raw_tool, tip_height)
        if len(loops) != axis_count:
            raise ValueError('{} 的轴尖轮廓数量有误'.format(filename))
        origin = np.r_[np.mean([contour_center(loop) for loop in loops], axis=0), tip_height]
        angle = np.deg2rad(yaw_deg)
        cosine, sine = np.cos(angle), np.sin(angle)
        matrix = np.array([[cosine, sine, 0.], [-sine, cosine, 0.], [0., 0., 1.]])
        tool = (raw_tool - origin) @ matrix
        tips = [(loop - origin[:2]) @ matrix[:2, :2] for loop in loops]
        holes = [loop - center for loop, _ in group]
        walls = [wall - np.r_[center, 0.] for _, wall in group]
        distances = np.linalg.norm(
            np.asarray([contour_center(loop) for loop in holes])[:, None] -
            np.asarray([contour_center(loop) for loop in tips])[None], axis=2)
        _, order_of_tips = linear_sum_assignment(distances)
        tips = [tips[index] for index in order_of_tips]
        gaps = [mouth_clearance(hole, tip) for hole, tip in zip(holes, tips)]
        if min(gaps) <= 0.:
            raise ValueError('{} 在名义姿态不能通过孔口'.format(filename))
        levels = np.unique(tool[:, :, 2])
        if len(levels) < 3:
            raise ValueError('{} 缺少轴肩高度'.format(filename))
        targets.append(dict(kind=kind, name=name, english=english, order=order, board_center=center,
                            holes=holes, walls=walls, tips=tips, gaps=gaps, tool=tool,
                            depth=float(levels[1]), length=float(levels[-1]), source_tool=raw_tool,
                            source_name=filename, source_yaw_deg=yaw_deg, source_origin=origin))
        source_hashes[filename] = source['sha256']
    aggregate = sha256(''.join(source_hashes.values()).encode('ascii')).hexdigest()
    peg = dict(path=str(peg_directory.resolve()), sha256=aggregate, hashes=source_hashes,
               body_count=len(targets), triangle_count=sum(len(target['tool']) for target in targets))
    return targets, peg, board
