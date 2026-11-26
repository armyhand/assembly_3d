# -*- coding: utf-8 -*-
"""current_IG_assembly_sweep.py

自包含重实现 v5 版本 `information_gain_assembly_sweep` 方法（三维无分组接触探索 + 扫掠
自由空间 + 装配反馈 + 重拟合 + 接触旋转微动作），不引用 simulate_assembly_3d_v1~v5 中的
任何函数。

结构：
    Scene_observation —— 场景生成、接触查询、自由空间占据、接触旋转微动作、螺旋装配执行。
    Belief           —— 接收观测（接触点 / 自由空间占据 / 装配反馈），更新聚类、位姿估计与候选地图。
    Policy           —— 探索信息增益评估、装配信息增益评估、探索/装配动作仲裁。
    run_one / main   —— 单条件运行与批量主程序。
"""

import os

# 在导入数值库前把底层线程数限制为 1，避免多进程实验时线程过度竞争。
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_key] = '1'

import argparse
import math
import time
from pathlib import Path

import numpy as np
from numba import njit  # 数值循环即时编译，加速 SAT 碰撞与体素扫掠判定
from scipy.optimize import least_squares, linear_sum_assignment  # 位姿非线性拟合、库存一对一匹配
from scipy.ndimage import label as component_labels  # 连通域标记，用于板下自由空间编号
from scipy.spatial import cKDTree, ConvexHull  # 近邻查询、凸包
from scipy.spatial.qhull import QhullError  # 凸包数值退化异常
from scipy.spatial.transform import Rotation  # scipy 旋转接口

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------
WIDTH, HEIGHT = 120.0, 80.0      # 公开探索区域 120×80 mm
CONTACT_EPS = 2e-07              # 连续接触的浮点容差，不放宽装配定位标准

# 八类已知库存模板的编号顺序（几何、拟合、工具切换共用）。
NAMES = [
    'cylinder', 'cone', 'sphere', 'cylinder_sphere', 'cylinder_cone',
    'sphere_cone', 'two_cylinders', 'triple_union',
]

CENTER_TOL = 1.0          # 三维中心容差 mm
ANGLE_TOL = 5.0           # 对称等价姿态容差 度
SPIRAL_RADIUS = 3.0       # 平面螺旋最大半径 mm
SPIRAL_PITCH = 0.6        # 螺旋圈距 mm
SPIRAL_SPACING = 0.4      # 螺旋弧长采样间距 mm
ASSEMBLY_REWARD = 8.0     # 一件成功装配的任务效用权重
SWEEP_INFO_WEIGHT = 0.35  # 扫掠信息量在探索评分中的权重
SWEEP_NOVELTY_WEIGHT = 0.75  # 扫掠新颖度在探索评分中的权重
VOXEL_SIZE = 2.0          # 自由空间体素边长 mm
VOXEL_SHAPE = (60, 40, 24)  # 体素网格形状（x, y, z）
VOXEL_ORIGIN = np.array([0.0, 0.0, -18.0])  # 体素网格原点
VOXEL_CENTERS = (np.indices(VOXEL_SHAPE).reshape(3, -1).T + 0.5) * VOXEL_SIZE + VOXEL_ORIGIN  # 全部体素中心坐标
SWEEP_MARGIN = 0.03       # 体素扫掠判定时对凸片半空间的膨胀余量

ASSEMBLY_METHODS = {'information_gain_assembly', 'information_gain_assembly_sweep'}  # 两种装配 IG
SWEEP_METHODS = {'frontier_sweep', 'information_gain_sweep', 'information_gain_assembly_sweep'}  # 三种扫掠变体

# 冻结的 v5 配置：information_gain_assembly_sweep 使用 tool_independent_depth。
GEOMETRY_CONFIG = dict(
    sensors=1,             # 每次装配后沿螺旋做 1 次安全接近观测
    focus=False,           # 关闭“聚焦当前工具”调度
    assembly_gain=0.0,     # 不附加装配接近几何收益
    discovery='recovery',  # 覆盖发现采用恢复姿态变体
    tool_order=True,       # 用工具几何覆盖评分确定整轮换件顺序
    coverage_grid=2.0,     # 独立覆盖栅格间距 2mm
    independent_coverage=True,  # 每 3 个总动作做一次独立全域覆盖
    cylinder_depth=True,   # 允许圆柱轴向深度候选
)

# refit 层配置（v5 中装配 IG 固定使用 'refit'）。
REFIT_DEFAULTS = dict(
    radius=7.0, radial_scale=1.25, candidates=18, grid=4.0, novelty=0.5,
    adaptive=False, refit=False, predictor=False, orientations=False,
    stall=48, memory=120, revisit=0.04,
)
REFIT_CONFIG = dict(REFIT_DEFAULTS, refit=True)

# 接触旋转微动作的三档参数配置（角度、分支数、释放距离）。
SWEEP_PROFILES = {
    'light': dict(angle_degrees=8.0, branches=2, release=0.2),
    'balanced': dict(angle_degrees=16.0, branches=4, release=0.35),
    'wide': dict(angle_degrees=28.0, branches=6, release=0.6),
}

# ---------------------------------------------------------------------------
# 几何与碰撞后端
# ---------------------------------------------------------------------------
def rotation(vector):
    """Rodrigues 公式：把三维旋转向量转换成旋转矩阵。"""
    vector = np.asarray(vector, float)
    angle = np.linalg.norm(vector)  # 向量模长即旋转角（弧度）
    (x, y, z) = vector / max(angle, 1e-15)  # 归一化得到旋转轴，防止零角度除零
    skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])  # 轴叉积的反对称矩阵
    return np.eye(3) + np.sin(angle) * skew + (1.0 - np.cos(angle)) * skew.dot(skew)


def transform(points, pose):
    """把局部点集按六维位姿（[xyz, rotvec]）刚性变换到世界坐标系。"""
    # 点采用行向量：先右乘旋转矩阵转置，再加平移。
    return np.asarray(points).dot(rotation(pose[3:]).T) + pose[:3]


def primitive(kind, radius, halfheight=0.0, center=(0.0, 0.0, 0.0), rv=(0.0, 0.0, 0.0)):
    """封装单个解析几何基元（球/圆柱/圆锥）的参数：类型、尺寸、中心、朝向矩阵。"""
    return dict(
        kind=kind, radius=float(radius), halfheight=float(halfheight),
        center=np.asarray(center, float), matrix=rotation(rv),
    )


def templates():
    """返回八类已知库存形状；组合体是实体并集，内部相交面不算接触面。"""
    return [
        [primitive('cylinder', 6.0, 7.5)],
        [primitive('cone', 8.0, 8.5)],
        [primitive('sphere', 7.0)],
        [primitive('cylinder', 4.8, 7.0), primitive('sphere', 4.0, center=(5.0, 0.0, 3.0))],
        [primitive('cylinder', 4.7, 7.0), primitive('cone', 4.5, 6.0, (0.0, 4.0, 3.0))],
        [primitive('sphere', 5.3), primitive('cone', 4.8, 7.0, (4.0, 0.0, 2.0))],
        [
            primitive('cylinder', 4.0, 7.0, (-3.0, 0.0, 0.0)),
            primitive('cylinder', 3.0, 5.0, (3.0, 3.0, 3.0), (0.6, 0.0, 0.0)),
        ],
        [
            primitive('cylinder', 4.2, 7.0),
            primitive('cone', 4.8, 5.0, (4.0, 0.0, 3.0)),
            primitive('sphere', 3.6, center=(-2.0, 4.0, 4.0)),
        ],
    ]


TEMPLATES = templates()  # 八类模板的解析参数（模块级缓存）


def primitive_field(points, part):
    """计算点集到单个基元（球/封闭圆柱/封闭圆锥）的有符号距离，负值为实体内部，单位 mm。"""
    # 把查询点逆变换到基元局部坐标系。
    points = (np.asarray(points) - part['center']).dot(part['matrix'])
    (radius, halfheight) = (part['radius'], part['halfheight'])
    if part['kind'] == 'sphere':
        return np.linalg.norm(points, axis=-1) - radius  # 球：到球心距离减半径
    q = np.stack([np.linalg.norm(points[..., :2], axis=-1), points[..., 2]], axis=-1)  # (径向距离, 高度)
    if part['kind'] == 'cylinder':
        # 封闭圆柱：侧面 + 上下端盖的有符号距离。
        d = np.stack([q[..., 0] - radius, np.abs(q[..., 1]) - halfheight], axis=-1)
        return np.linalg.norm(np.maximum(d, 0.0), axis=-1) + np.minimum(np.max(d, axis=-1), 0.0)
    # 圆锥：先投影到有限侧线段，再按端盖/侧边取距离并赋内外符号。
    (k1, k2) = (np.array([0.0, halfheight]), np.array([-radius, 2.0 * halfheight]))
    ca = np.stack(
        [q[..., 0] - np.minimum(q[..., 0], np.where(q[..., 1] < 0.0, radius, 0.0)),
         np.abs(q[..., 1]) - halfheight], axis=-1,
    )
    fraction = np.clip(np.sum((k1 - q) * k2, axis=-1) / np.dot(k2, k2), 0.0, 1.0)
    cb = q - k1 + fraction[..., None] * k2
    sign = np.where((cb[..., 0] < 0.0) & (ca[..., 1] < 0.0), -1.0, 1.0)
    return sign * np.sqrt(np.minimum(np.sum(ca * ca, axis=-1), np.sum(cb * cb, axis=-1)))


def analytic_field(points, kind, pose=None):
    """解析（平滑）CSG 并集场，用于优化初始盆地搜索；零集精确。"""
    points = np.asarray(points, float)
    if pose is not None:
        points = (points - pose[:3]).dot(rotation(pose[3:]))  # 世界点逆变换到模板坐标
    # 各基元场取最小值实现实体并集。
    return np.minimum.reduce([primitive_field(points, part) for part in TEMPLATES[kind]])


def sphere_vertices():
    """生成一次细分正二十面体的球面顶点（42 顶点 80 面），作为球体的有限碰撞模型。"""
    golden = (1.0 + np.sqrt(5.0)) * 0.5
    points = []
    for a in [-1.0, 1.0]:
        for b in [-golden, golden]:
            points.extend([[0.0, a, b], [a, b, 0.0], [b, 0.0, a]])
    points = np.array(points)
    points /= np.linalg.norm(points, axis=1, keepdims=True)  # 归一化到单位球面
    hull = ConvexHull(points)
    mids = [  # 取每条凸包棱的中点，再做一次细分
        (points[a] + points[b]) * 0.5
        for f in hull.simplices
        for (a, b) in [(f[0], f[1]), (f[1], f[2]), (f[2], f[0])]
    ]
    points = np.unique(np.round(np.vstack([points, mids]), 12), axis=0)
    return points / np.linalg.norm(points, axis=1, keepdims=True)


def convex(vertices):
    """由顶点构造闭合凸多面体；合并共面法向、剔除三角剖分中的共面假边。"""
    vertices = np.asarray(vertices, dtype=float)
    # 按小数点后 7 位去重近重复顶点（仅用键判重，不改真实坐标）。
    (_, unique) = np.unique(np.round(vertices, 7), axis=0, return_index=True)
    vertices = vertices[np.sort(unique)]
    if len(vertices) < 4:
        return None  # 少于 4 个不同顶点不构成有体积凸片
    try:
        hull = ConvexHull(vertices, qhull_options='Qx')
    except QhullError:
        # 数值退化：用 SVD 判断是否确实接近平面，是则舍弃，否则报错。
        singular = np.linalg.svd(vertices - vertices.mean(axis=0), compute_uv=False)
        if singular[-1] < 1e-08:
            return None
        raise RuntimeError('Full-dimensional convex geometry failed')
    if hull.volume < 1e-09:
        return None  # 忽略体积过小的退化残片
    vertices = vertices[hull.vertices]
    hull = ConvexHull(vertices, qhull_options='Qx')
    equations = np.unique(np.round(hull.equations, 10), axis=0)  # 合并共面半空间
    edge_set = set()
    for triangle in hull.simplices:  # 枚举三角面边，剔除共面剖分假边
        for a, b in [(triangle[0], triangle[1]), (triangle[1], triangle[2]), (triangle[2], triangle[0])]:
            edge_set.add(tuple(sorted((int(a), int(b)))))
    edges = []
    distances = abs(vertices.dot(equations[:, :3].T) + equations[:, 3])
    for a, b in sorted(edge_set):
        # 只有同时贴着至少两个不同平面的边才是真实棱边。
        active = (distances[a] < 1e-06) & (distances[b] < 1e-06)
        if np.sum(active) >= 2:
            edges.append([a, b])
    edges = np.array(edges, int).reshape(-1, 2)
    directions = vertices[edges[:, 1]] - vertices[edges[:, 0]]  # 真实棱边方向
    directions /= np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1e-15)
    for j in range(len(directions)):  # 统一棱边方向符号，便于平行边去重
        axis = int(np.argmax(abs(directions[j])))
        if directions[j, axis] < 0.0:
            directions[j] *= -1.0
    directions = np.unique(np.round(directions, 8), axis=0)
    return dict(
        vertices=vertices, normals=equations[:, :3], offsets=-equations[:, 3],
        edges=edges, directions=directions, faces=hull.simplices,
        lower=vertices.min(axis=0), upper=vertices.max(axis=0),
    )


def primitive_poly(part):
    """把单个几何基元转为实际碰撞使用的有限凸多面体（球用多面体、圆柱/圆锥用 16 边形）。"""
    (radius, halfheight) = (part['radius'], part['halfheight'])
    if part['kind'] == 'sphere':
        points = sphere_vertices() * radius  # 球体用 42 顶点有限多面体
    else:
        angles = np.arange(16) * 2.0 * np.pi / 16.0  # 周向离散为 16 边形
        base = np.c_[radius * np.cos(angles), radius * np.sin(angles), np.full(16, -halfheight)]
        top = np.c_[radius * np.cos(angles), radius * np.sin(angles), np.full(16, halfheight)]
        # 圆柱连接两个端面；圆锥连接底面和单个顶点。
        points = np.vstack([base, top if part['kind'] == 'cylinder' else [[0.0, 0.0, halfheight]]])
    return convex(points.dot(part['matrix'].T) + part['center'])


POLY_TEMPLATES = [[primitive_poly(p) for p in parts] for parts in TEMPLATES]  # 八类模板的凸片分解


def poly_field(points, kind, pose=None):
    """与碰撞模型一致的凸半空间 CSG 场；零集正确，外部不是精确欧氏距离。"""
    points = np.asarray(points)
    if pose is not None:
        points = (points - pose[:3]).dot(rotation(pose[3:]))  # 世界点逆变换到模板坐标
    # 每个凸基元取最大半空间违约，再跨基元取最小值形成并集场。
    return np.minimum.reduce(
        [np.max(points.dot(p['normals'].T) - p['offsets'], axis=-1) for p in POLY_TEMPLATES[kind]]
    )


field = poly_field  # 后续拟合、预测与真值评价统一使用多面体场。


def clip_convex(poly, normal, offset):
    """用单个半空间裁剪一个凸多面体，返回保留侧的凸片（可能为 None）。"""
    values = poly['vertices'].dot(normal) - offset
    if np.max(values) <= 1e-08:
        return poly  # 全部顶点已在保留侧
    if np.min(values) >= -1e-08:
        return None  # 全部顶点在被删一侧，无体积片段
    edges = poly['edges']
    active = values[edges[:, 0]] * values[edges[:, 1]] < 0.0  # 只有两端异号的棱边穿过裁剪面
    (a, b) = (edges[active, 0], edges[active, 1])
    fractions = values[a] / (values[a] - values[b])  # 棱边与裁剪面的交点参数
    crossed = poly['vertices'][a] + fractions[:, None] * (poly['vertices'][b] - poly['vertices'][a])
    return convex(np.vstack([poly['vertices'][values <= 1e-09], crossed]))


def subtract_convex(poly, cutter):
    """求凸体 P 减凸体 Q 的无体积重叠凸分解，返回若干外侧凸片。"""
    remaining = poly
    outside = []
    # 包围盒不相交时差集无需裁剪。
    if np.any(poly['upper'] < cutter['lower'] - 1e-08) or np.any(cutter['upper'] < poly['lower'] - 1e-08):
        return [poly]
    # 按切割体半空间到中心距离排序，逐个切出外侧材料。
    order = np.argsort(cutter['offsets'] - cutter['normals'].dot((poly['lower'] + poly['upper']) * 0.5))
    for plane in order:
        (normal, offset) = (cutter['normals'][plane], cutter['offsets'][plane])
        if remaining is None:
            break
        piece = clip_convex(remaining, -normal, -offset)  # 外侧半空间属于差集材料
        if piece is not None:
            outside.append(piece)
        remaining = clip_convex(remaining, normal, offset)  # 内侧剩余块继续裁剪
    return outside


def subtract_shape(polys, cutters):
    """从凸片集合中逐一减去全部切割基元。"""
    for cutter in cutters:
        polys = [piece for poly in polys for piece in subtract_convex(poly, cutter)]
    return polys


def move_poly(poly, pose):
    """把凸片按六维位姿做刚性变换，更新顶点、半空间、边方向与包围盒。"""
    matrix = rotation(pose[3:])
    vertices = poly['vertices'].dot(matrix.T) + pose[:3]
    normals_ = poly['normals'].dot(matrix.T)
    return dict(
        poly, vertices=vertices, normals=normals_,
        offsets=poly['offsets'] + normals_.dot(pose[:3]),
        directions=poly['directions'].dot(matrix.T),
        lower=vertices.min(axis=0), upper=vertices.max(axis=0),
    )


def box_poly(lower, upper):
    """根据长方体上下界构造闭合凸片（8 个顶点）。"""
    import itertools
    return convex(np.array(list(itertools.product(*zip(lower, upper)))))


PROBE_CELLS = {}   # 探针凸分解缓存
PROBE_SAMPLES = {}  # 探针表面预测样本缓存


def probe_cells(kind, female):
    """按探针类型缓存公头实体或母头差集凸片（母头=外圆柱减配合体）。"""
    key = (kind, female)
    if key not in PROBE_CELLS:
        if female:
            # 母头实际材料是半径 14mm 外圆柱减去全部配合几何。
            outer = primitive_poly(primitive('cylinder', 14.0, 7.0, (0.0, 0.0, 7.0)))
            PROBE_CELLS[key] = subtract_shape([outer], POLY_TEMPLATES[kind])
        else:
            PROBE_CELLS[key] = POLY_TEMPLATES[kind]  # 公头即模板实体
    return PROBE_CELLS[key]


def voxel_unique(points, spacing=0.65, limit=1800):
    """每个占据体素只保留一个点，并限制点集规模，避免采样密度支配拟合与存储。"""
    points = np.asarray(points, float).reshape(-1, 3)
    if not len(points):
        return points
    (_, indices) = np.unique(np.floor(points / spacing).astype(int), axis=0, return_index=True)
    selected = points[np.sort(indices)]
    if len(selected) > limit:
        selected = selected[np.linspace(0, len(selected) - 1, limit).astype(int)]
    return selected


def probe_samples(kind, female):
    """仅来自实际探针 CSG 外边界的预测样本（最多 80 点），不把内部面当作观测表面。"""
    key = (kind, female)
    if key not in PROBE_SAMPLES:
        dense = []
        for p in probe_cells(kind, female):  # 从每个凸片收集表面候选点
            vertices = p['vertices']
            dense.extend(vertices)
            for fraction in [0.25, 0.5, 0.75]:  # 棱边四分位点
                dense.extend((1.0 - fraction) * vertices[p['edges'][:, 0]] + fraction * vertices[p['edges'][:, 1]])
            dense.extend(vertices[p['faces']].mean(axis=1))  # 面片重心
        points = np.asarray(dense)
        values = poly_field(points, kind)
        if female:
            # 母头取外圆柱半空间与内腔负场之间的壳体材料。
            outer = primitive_poly(primitive('cylinder', 14.0, 7.0, (0.0, 0.0, 7.0)))
            outer_values = np.max(points.dot(outer['normals'].T) - outer['offsets'], axis=1)
            values = np.maximum(outer_values, -values)
        points = voxel_unique(points[abs(values) < 1e-06], 0.3, 2000)  # 只保留零集附近点
        PROBE_SAMPLES[key] = points[np.linspace(0, len(points) - 1, min(len(points), 80)).astype(int)]
    return PROBE_SAMPLES[key]


def collision_environment(scene):
    """创建真实碰撞环境：连续平板减孔并加板上突起。平板阻挡运动但不作为算法输入。"""
    cells = []
    for site in scene:
        slot = site['slot']
        # 每块背景板分区（2×4 网格，上下两排）。
        lower = np.array([[0.0, 32.0, 60.0, 88.0][slot % 4], 0.0 if slot < 4 else 40.0, -20.0])
        upper = np.array([[32.0, 60.0, 88.0, 120.0][slot % 4], 40.0 if slot < 4 else 80.0, 0.0])
        box = box_poly(lower, upper)
        shape = [move_poly(p, site['pose']) for p in POLY_TEMPLATES[site['kind']]]
        if site['male']:
            pieces = [box]  # 凸体：保留完整板体，再加裁至板面上方的模板实体
            for p in shape:
                clipped = clip_convex(p, np.array([0.0, 0.0, -1.0]), 0.0)
                if clipped is not None:
                    pieces.append(clipped)
        else:
            pieces = subtract_shape([box], shape)  # 凹孔：从板体扣除整个模板并集
        cells.extend((dict(p, owner=site['slot']) for p in pieces))
    return cells


def audit_material(scene, cells, seed):
    """独立按 CSG 逻辑验证凸分解实体与原始 CSG 材料归属一致，防止数值退化丢材料。"""
    rng = np.random.RandomState(seed + 6321)
    points = rng.uniform([0.0, 0.0, -19.0], [120.0, 80.0, 19.0], (500, 3))
    points = np.vstack([  # 附加几个已知临界采样点
        points,
        [
            [87.41429475, 60.5336102, -9.00294481],
            [83.88547686, 60.37129645, -3.94083819],
            [87.81653025, 57.80923956, -4.18669422],
        ],
    ])
    expected = points[:, 2] < 0.0  # 板下为背景材料
    for site in scene:
        inside = poly_field(points, site['kind'], site['pose']) < 0.0
        if site['male']:
            expected = expected | (points[:, 2] > 0.0) & inside  # 凸体：板上并集
        else:
            expected = expected & ~inside  # 凹孔：挖去空腔
    measured = np.any(
        [np.max(points.dot(p['normals'].T) - p['offsets'], axis=1) < -1e-08 for p in cells], axis=0
    )
    assert np.array_equal(expected, measured), ('CSG material mismatch', seed)
    return len(points)


@njit(cache=False)
def sat_axis(a, b, axis, velocity, enter, leave):
    """计算一条分离轴上的连续重叠时间区间，返回交叠 enter/leave、是否分离、投影深度。"""
    norm = np.sqrt(np.dot(axis, axis))
    if norm < 1e-10:
        return (enter, leave, False, 1e20)  # 无效零轴
    (lowa, higha) = (1e30, -1e30)
    (lowb, highb) = (1e30, -1e30)
    for i in range(len(a)):  # 投影第一凸片所有顶点
        value = np.dot(a[i], axis)
        (lowa, higha) = (min(lowa, value), max(higha, value))
    for i in range(len(b)):  # 投影第二凸片所有顶点
        value = np.dot(b[i], axis)
        (lowb, highb) = (min(lowb, value), max(highb, value))
    speed = np.dot(velocity, axis)  # 沿该轴的相对速度
    depth = min(higha - lowb, highb - lowa) / norm
    if abs(speed) < 1e-12:
        # 无相对运动：只检查静态区间是否分离。
        if higha < lowb - 1e-09 or highb < lowa - 1e-09:
            return (enter, leave, True, depth)
        return (enter, leave, False, depth)
    (first, last) = ((lowb - higha) / speed, (highb - lowa) / speed)  # 相遇与离开时刻
    enter = max(enter, min(first, last))
    leave = min(leave, max(first, last))
    return (enter, leave, enter > leave + 1e-12, depth)


@njit(cache=False)
def sat_sweep(a, an, ae, b, bn, be, velocity):
    """用完整凸多面体分离轴（双方面法向 + 所有边叉积）求两个凸片的连续首次碰撞时间。"""
    (enter, leave) = (-1e20, 1e20)
    best_axis = np.zeros(3)
    minimum_depth = 1e20
    for group in range(3):
        size = len(an) if group == 0 else len(bn) if group == 1 else len(ae) * len(be)
        for index in range(size):
            if group == 0:
                axis = an[index]  # 第一组：运动凸片面法向
            elif group == 1:
                axis = bn[index]  # 第二组：另一凸片面法向
            else:
                (x, y) = (ae[index // len(be)], be[index % len(be)])
                axis = np.array([x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2],
                                 x[0] * y[1] - x[1] * y[0]])  # 边方向叉积
            old = enter
            (enter, leave, separated, depth) = sat_axis(a, b, axis, velocity, enter, leave)
            minimum_depth = min(minimum_depth, depth)
            if enter > old:
                best_axis = axis.copy()
            if separated:
                return (2.0, -1.0, best_axis, minimum_depth)  # 哨兵值表示无连续碰撞
    return (enter, leave, best_axis, minimum_depth)


def pair_sweep(a, b, velocity):
    """把两个凸片的几何数组交给连续 SAT 内核。"""
    return sat_sweep(
        a['vertices'], a['normals'], a['directions'],
        b['vertices'], b['normals'], b['directions'], np.asarray(velocity, float),
    )


def clip_segment(a, b, poly, tolerance=CONTACT_EPS):
    """把线段裁剪到凸片全部半空间的交集，返回有效线段端点（可能为空）。"""
    direction = b - a
    numerator = poly['offsets'] - poly['normals'].dot(a)
    denominator = poly['normals'].dot(direction)
    (low, high) = (0.0, 1.0)
    for value, speed in zip(numerator, denominator):
        if abs(speed) < 1e-12:
            if value < -tolerance:  # 与面平行且在凸片外
                return []
        elif speed > 0.0:
            high = min(high, value / speed)
        else:
            low = max(low, value / speed)
    if low > high + tolerance:
        return []
    return [
        a + np.clip(low, 0.0, 1.0) * direction,
        a + np.clip(high, 0.0, 1.0) * direction,
    ]


def common_boundary(a, b):
    """在停止位姿提取两个闭凸体的真实共同边界点（内部顶点 + 棱边与对方面的交点）。"""
    points = []
    for x, y in [(a, b), (b, a)]:  # 交换双方各处理一次
        residual = x['vertices'].dot(y['normals'].T) - y['offsets']
        points.extend(x['vertices'][np.max(residual, axis=1) <= CONTACT_EPS])
        for i, j in x['edges']:
            points.extend(clip_segment(x['vertices'][i], x['vertices'][j], y))
    return voxel_unique(points, 1e-05, 100) if points else np.empty((0, 3))


def make_scene(seed, solid_count):
    """按共享种子生成八对象布局及凹凸角色；布局种子与角色在 8 种子块内平衡。"""
    rng = np.random.RandomState(seed + 301)
    kinds = rng.permutation(8)  # 八类模板随机排列到 8 个槽位
    roles = set((np.arange(solid_count) + seed) % 8)  # 前 solid_count 个编号为凸体角色
    scene = []
    for slot, kind in enumerate(kinds):
        # 每个槽位位于预设分区内，加小幅随机抖动；策略不知道该分区布局。
        xy = np.array([18.0 + 28.0 * (slot % 4), 23.0 + 34.0 * (slot // 4)]) + rng.uniform(-1.6, 1.6, 2)
        male = int(kind) in roles
        pose = np.r_[
            xy, (2.0 if male else -2.0) + rng.uniform(-0.7, 0.7),
            rng.uniform(-0.25, 0.25, 2), rng.uniform(-np.pi, np.pi),
        ]
        # 校验对象完整落入探索域。
        for p in POLY_TEMPLATES[kind]:
            cloud = transform(p['vertices'], pose)
            assert np.all(cloud[:, 0] > 0.0) and np.all(cloud[:, 0] < WIDTH)
            assert np.all(cloud[:, 1] > 0.0) and np.all(cloud[:, 1] < HEIGHT)
        scene.append(dict(kind=int(kind), male=male, pose=pose, slot=slot))
    import itertools
    # 离线核对每对场景对象的平面中心间隔，避免重叠。
    for a, b in itertools.combinations(scene, 2):
        assert np.linalg.norm(a['pose'][:2] - b['pose'][:2]) > 23.0
    return scene


def components(points, radius=3.2):
    """用并查集对点云做半径邻接连通分量标记（两个点平面距离不超过 radius 就合并）。"""
    if not len(points):
        return []
    parent = np.arange(len(points))

    def root(i):
        while parent[i] != i:  # 路径压缩
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in cKDTree(points).query_pairs(radius):  # 枚举近邻点对并合并
        (x, y) = (root(a), root(b))
        if x != y:
            parent[x] = y
    labels = np.array([root(i) for i in range(len(points))])
    return [np.where(labels == value)[0] for value in np.unique(labels)]


def contact_groups(points):
    """按平面位置分簇并合并接触点：先按高度分凸/凹，再做尺度合并与双中心拆分。"""
    groups = []
    # 先按板面以上 / 非正高度分开，防止凹孔与凸体点混合。
    for positive in [False, True]:
        selected = np.where((points[:, 2] > 1e-05) == positive)[0]
        for subset in components(points[selected, :2], 4.0):  # 平面 4mm 近邻连通
            groups.append(selected[subset])
    changed = True
    while changed:  # 合并中心近、合并后投影跨度小的簇
        changed = False
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                (a, b) = (points[groups[i]], points[groups[j]])
                if bool(np.max(a[:, 2]) > 1e-05) != bool(np.max(b[:, 2]) > 1e-05):
                    continue  # 两簇必须属于同一高度分组
                combined = np.r_[groups[i], groups[j]]
                if (
                    np.linalg.norm(a[:, :2].mean(axis=0) - b[:, :2].mean(axis=0)) < 11.0
                    and np.max(np.ptp(points[combined, :2], axis=0)) < 21.0
                ):
                    groups[i] = combined
                    del groups[j]
                    changed = True
                    break
            if changed:
                break
    result = []
    for group in groups:  # 把疑似串联多个对象的大簇拆开
        cloud = points[group, :2]
        if len(group) > 10 and np.max(np.ptp(cloud, axis=0)) > 22.0:
            axis = int(np.argmax(np.ptp(cloud, axis=0)))
            centers = cloud[[np.argmin(cloud[:, axis]), np.argmax(cloud[:, axis])]].copy()
            for unused in range(12):  # 12 次双中心 kmeans 划分
                labels = np.argmin(np.linalg.norm(cloud[:, None] - centers[None], axis=2), axis=1)
                for j in range(2):
                    if np.any(labels == j):
                        centers[j] = cloud[labels == j].mean(axis=0)
            result.extend((group[labels == j] for j in range(2) if np.any(labels == j)))
        else:
            result.append(group)
    return sorted(result, key=len, reverse=True)


def free_samples(command, pose):
    """由已知探针在停止位姿生成自由空间占据样本（无对象标签、无真值法向）。"""
    cloud = []
    for part in probe_cells(command['kind'], command['female']):
        vertices = part['vertices']
        cloud.extend(vertices)
        cloud.extend(vertices[part['faces']].mean(axis=1))  # 面片重心
        cloud.append(vertices.mean(axis=0))  # 凸片内部平均点
    return voxel_unique(transform(cloud, pose), 0.6, 240)


def fit_candidate(points, kind, initial=None, nfev=60, empty=None, male=None):
    """结合表面等式与探针无穿透不等式，拟合一个模板的六维位姿。"""
    points = np.asarray(points)
    if len(points) > 120:  # 最多用 120 个接触点控制计算量
        points = points[np.linspace(0, len(points) - 1, 120).astype(int)]
    center = np.mean(points, axis=0)
    if male is None:
        male = bool(np.max(points[:, 2]) > 1e-05)  # 从接触高度推断凸/凹
    empty = np.empty((0, 3)) if empty is None else np.asarray(empty)
    if len(empty) > 120:  # 空闲证据同样最多抽 120 点
        empty = empty[np.linspace(0, len(empty) - 1, 120).astype(int)]
    lower = np.array([0.0, 0.0, -18.0, -6.3, -6.3, -6.3])  # 位姿下界
    upper = np.array([120.0, 80.0, 18.0, 6.3, 6.3, 6.3])  # 位姿上界

    def residual(pose, smooth=False):
        """构造表面残差和按点数归一化的材料违约残差。"""
        evaluate_field = analytic_field if smooth else field  # 初始盆地用平滑场，精化用多面体场
        contact = evaluate_field(points, kind, pose)
        if len(empty):
            signed = evaluate_field(empty, kind, pose)
            # 凸体要求探针材料在模板外，凹孔要求板下材料在空腔内。
            violation = np.minimum(signed, 0.0) if male else np.maximum(signed, 0.0)
            return np.r_[contact, violation * np.sqrt(len(points) / float(len(empty))) * 2.0]
        return contact

    if initial is not None:
        starts = [np.asarray(initial)]  # 有历史候选时热启动
    else:
        vertices = np.vstack([p['vertices'] for p in POLY_TEMPLATES[kind]])
        zlevels = [  # 由观测极值构造中心高度初值
            float(np.max(points[:, 2]) - np.max(vertices[:, 2])),
            float(np.min(points[:, 2]) - np.min(vertices[:, 2])),
            float(center[2]),
        ]
        if len(points) < 8:
            zlevels = zlevels[:2]  # 点很少时只保留两个高度初值
        yaws = np.linspace(-np.pi, np.pi, 12 if kind >= 3 else 4, endpoint=False)  # 组合体 12 档、简单体 4 档偏航
        starts = []
        for yaw in yaws:
            for z in zlevels:
                visible = vertices[vertices[:, 2] >= -z] if male else vertices[vertices[:, 2] <= -z]
                shift = visible.mean(axis=0)[:2] if len(visible) else vertices.mean(axis=0)[:2]
                shift = rotation([0.0, 0.0, yaw])[:2, :2].dot(shift)
                starts.append(np.r_[center[:2] - shift, z, 0.0, 0.0, yaw])
        if kind == 1:  # 圆锥补充正负倾斜初值
            for tilt in [[0.25, 0.0], [-0.25, 0.0], [0.0, 0.25], [0.0, -0.25]]:
                starts.append(np.r_[center[:2], center[2] - 2.0, tilt, 0.0])
        ranked = []
        for start in starts:  # 先粗糙优化，按残差排序并剔除近似重合初值
            start = np.clip(start, lower + 1e-05, upper - 1e-05)
            fit = least_squares(
                lambda p: residual(p, True), start, max_nfev=24, bounds=(lower, upper),
                x_scale=[6.0, 6.0, 6.0, 1.0, 1.0, 1.0], loss='linear',
            )
            ranked.append((float(np.mean(residual(fit.x) ** 2)), fit.x))
        starts = []
        for cost, pose in sorted(ranked, key=lambda item: item[0]):
            if (
                not starts
                or min((np.linalg.norm((pose - other) / [6.0, 6.0, 6.0, 1.0, 1.0, 1.0]) for other in starts)) > 0.1
            ):
                starts.append(pose)
            if len(starts) >= 6:  # 最多保留 6 个不同初始盆地
                break
    best = None
    for start in starts:  # 精化优化并保留联合残差最低者
        result = least_squares(
            residual, np.clip(start, lower + 1e-05, upper - 1e-05), max_nfev=nfev,
            bounds=(lower, upper), x_scale=[6.0, 6.0, 6.0, 1.0, 1.0, 1.0], diff_step=1e-05,
        )
        cost = float(np.mean(residual(result.x) ** 2))
        if best is None or cost < best['cost']:
            jacobian = result.jac
            # 用工程残差尺度加正则先验构造局部信息矩阵，再求协方差。
            precision = jacobian.T.dot(jacobian) / 0.08**2 + np.diag([0.002] * 3 + [0.008] * 3)
            best = dict(
                kind=kind, pose=result.x, cost=cost, covariance=np.linalg.inv(precision),
                score=cost / 0.01, rank=int(np.sum(np.linalg.eigvalsh(jacobian.T.dot(jacobian)) > 0.03)),
                surface_cost=float(np.mean(field(points, kind, result.x) ** 2)),
            )
    return best


def softmax(values):
    """稳定归一化对数分数得到离散权重。"""
    values = np.asarray(values, float)
    values = np.exp(values - np.max(values))  # 减去最大值防溢出
    return values / values.sum()


def entropy(probability):
    """用自然对数计算离散分布的熵（单位 nat）。"""
    probability = np.asarray(probability)
    return float(-np.sum(probability * np.log(np.maximum(probability, 1e-15))))


def orientation_variance(estimate):
    """只在可观测旋转方向汇总姿态风险（球体旋转、回转体绕轴转动不制造虚假风险）。"""
    if estimate['kind'] == 2:
        return 0.0  # 球体全部旋转不可观测
    cov = estimate['covariance'][3:, 3:]
    if estimate['kind'] >= 3:
        return float(np.trace(cov))  # 非对称组合体用完整旋转协方差迹
    rv = estimate['pose'][3:]
    # 圆柱/圆锥把旋转向量协方差投影到轴方向变化，只评价可观测轴倾斜。
    jacobian = np.stack(
        [
            (rotation(rv + np.eye(3)[j] * 0.0001)[:, 2] - rotation(rv - np.eye(3)[j] * 0.0001)[:, 2]) / 0.0002
            for j in range(3)
        ],
        axis=1,
    )
    return float(np.trace(jacobian.dot(cov).dot(jacobian.T)))


def public_grid():
    """创建不依赖隐藏布局的四毫米公开覆盖栅格。"""
    return np.array(
        [[x, y, -12.0] for y in np.arange(2.0, HEIGHT, 4.0) for x in np.arange(2.0, WIDTH, 4.0)]
    )


def pose_error(estimated, true, kind):
    """评价中心误差和考虑形状对称性的角度误差（度）。"""
    center = float(np.linalg.norm(estimated[:3] - true[:3]))
    if kind == 2:
        return (center, 0.0)  # 球体旋转全部等价
    (a, b) = (rotation(estimated[3:]), rotation(true[3:]))
    if kind in [0, 1]:
        dot = np.dot(a[:, 2], b[:, 2])  # 圆柱/圆锥只比较轴方向
        if kind == 0:
            dot = abs(dot)  # 等端圆柱轴向正负也等价
        angle = np.arccos(np.clip(dot, -1.0, 1.0))
    else:
        angle = np.arccos(np.clip((np.trace(a.T.dot(b)) - 1.0) * 0.5, -1.0, 1.0))
    return (center, float(np.rad2deg(angle)))


def evaluate(belief, scene):
    """离线使用真值评价 MAP 定位与接受判据，不回传策略。"""
    true = {site['kind']: site for site in scene}
    (correct, confirmed_correct, accepted, centers, angles) = (0, 0, 0, [], [])
    for estimate in belief.estimates:
        (error, angle) = pose_error(estimate['pose'], true[estimate['kind']]['pose'], estimate['kind'])
        centers.append(error)
        angles.append(angle)
        passed = bool(error < 1.0 and angle < 5.0 and (estimate['male'] == true[estimate['kind']]['male']))
        correct += int(passed)
        accepted += int(estimate.get('confirmed', False))
        confirmed_correct += int(passed and estimate.get('confirmed', False))
    return dict(
        located=correct, complete=correct == 8, confirmed_located=confirmed_correct,
        accepted=accepted, seen_estimates=len(belief.estimates),
        center_error=float(np.mean(centers)) if centers else float('nan'),
        angle_error=float(np.mean(angles)) if angles else float('nan'),
    )


# ---------------------------------------------------------------------------
# 扫掠 / 接触旋转 / 装配螺旋
# ---------------------------------------------------------------------------
@njit(cache=False)
def arc_projection(vertices, pivot, rotation_axis, angle, direction):
    """求旋转圆弧在指定分离轴上的解析投影范围 [low, high]。"""
    (low, high) = (1e30, -1e30)
    (lower_angle, upper_angle) = (min(0.0, angle), max(0.0, angle))
    for vertex in vertices:
        relative = vertex - pivot
        parallel = rotation_axis * np.dot(relative, rotation_axis)  # 沿轴分量（旋转不变）
        radial = relative - parallel  # 垂直分量（在旋转平面内转）
        tangent = np.cross(rotation_axis, radial)  # 切向（radial 旋转方向）
        constant = np.dot(pivot + parallel, direction)
        cosine = np.dot(radial, direction)
        sine = np.dot(tangent, direction)
        first = constant + cosine  # θ=0 端点
        last = constant + cosine * np.cos(angle) + sine * np.sin(angle)  # θ=angle 端点
        low = min(low, first, last)
        high = max(high, first, last)
        phase = np.arctan2(sine, cosine)  # 投影的极值相位
        for turn in range(-2, 3):  # 找出落在 [0, angle] 内的极值点
            extremum = phase + turn * np.pi
            if lower_angle <= extremum <= upper_angle:
                value = constant + cosine * np.cos(extremum) + sine * np.sin(extremum)
                (low, high) = (min(low, value), max(high, value))
    return (low, high)


@njit(cache=False)
def separated_arc(vertices, normals, edges, fixed_vertices, fixed_normals, fixed_edges,
                  pivot, rotation_axis, angle, tolerance):
    """用投影界认证整段旋转圆弧与固定物体分离（SAT，返回 True 表示安全分离）。"""
    for group in range(2):
        count = len(fixed_normals) if group == 0 else len(normals)
        for index in range(count):
            if group == 0:
                direction = fixed_normals[index]  # 固定物体面法向
            else:
                direction = normals[index]  # 移动物体面法向（起始朝向）
            norm = np.sqrt(np.dot(direction, direction))
            if norm < 1e-10:
                continue
            (moving_low, moving_high) = arc_projection(vertices, pivot, rotation_axis, angle, direction)
            (fixed_low, fixed_high) = (1e30, -1e30)
            for vertex in fixed_vertices:  # 固定侧直接点乘投影
                value = np.dot(vertex, direction)
                (fixed_low, fixed_high) = (min(fixed_low, value), max(fixed_high, value))
            # 任一轴分离则整段弧分离。
            if max(fixed_low - moving_high, moving_low - fixed_high) >= -tolerance * norm:
                return True
    return False


def pivot_pose(pose, pivot, axis, angle):
    """计算绕接触支点旋转 angle 后的工具位姿（[xyz, rotvec]）。"""
    matrix = rotation(np.asarray(axis) * angle)
    translation = pivot + matrix.dot(pose[:3] - pivot)  # 位置绕支点旋转
    orientation = Rotation.from_matrix(matrix.dot(rotation(pose[3:]))).as_rotvec()  # 姿态左乘 R
    return np.r_[translation, orientation]


def rotation_prefix(command, pose, pivot, axis, angle, environment):
    """通过区间细分认证安全旋转前缀，返回安全终点位姿、安全比例与检查次数。"""
    axis = np.asarray(axis, float)
    axis /= np.linalg.norm(axis)
    pieces = probe_cells(command['kind'], command['female'])
    vertices = np.vstack([transform(part['vertices'], pose) for part in pieces])
    radius = float(np.linalg.norm(vertices - pivot, axis=1).max())  # 顶点到支点最大距离
    endpoint = pivot_pose(pose, pivot, axis, angle)
    terminal = np.vstack([transform(part['vertices'], endpoint) for part in pieces])
    sagitta = radius * (1.0 - np.cos(abs(angle) / 2.0))  # 弓形高：弧相对弦的最大偏离
    # 起点/终点 AABB 并集向外膨胀 sagitta，得到覆盖整段扫掠体的保守包围盒。
    lower = np.minimum(vertices.min(axis=0), terminal.min(axis=0)) - sagitta
    upper = np.maximum(vertices.max(axis=0), terminal.max(axis=0)) + sagitta
    nearby = [  # 只保留与包围盒相交的环境部件
        part for part in environment
        if np.all(part['upper'] >= lower) and np.all(part['lower'] <= upper)
    ]
    checks = 0

    def certified(first, last):
        """判断 [first, last] 比例角是否全程安全分离。"""
        nonlocal checks
        checks += 1
        start = pivot_pose(pose, pivot, axis, angle * first)
        for piece in pieces:
            moving = move_poly(piece, start)
            for fixed in nearby:
                if not separated_arc(
                    moving['vertices'], moving['normals'], moving['directions'],
                    fixed['vertices'], fixed['normals'], fixed['directions'],
                    pivot, axis, angle * (last - first), 1e-10,
                ):
                    return False
        return True

    def advance(first, last, depth):
        """递归二分并推进可认证的安全旋转区间。"""
        if checks >= 128:
            return first
        if certified(first, last):
            return last
        if depth >= 32 or radius * abs(angle) * (last - first) <= 1e-08:
            return first
        middle = (first + last) / 2.0
        accepted = advance(first, middle, depth + 1)
        if accepted < middle:
            return accepted
        return advance(middle, last, depth + 1)

    fraction = advance(0.0, 1.0, 0)
    return (pivot_pose(pose, pivot, axis, angle * fraction), fraction, checks)


def translation_prefix(command, start, target, environment):
    """计算连续平移的无穿透执行前缀，返回安全终点与安全比例。"""
    if not np.allclose(start[3:], target[3:], atol=1e-10):
        raise ValueError('Translation must preserve orientation')
    velocity = target[:3] - start[:3]
    fraction = 1.0
    for piece in probe_cells(command['kind'], command['female']):
        moving = move_poly(piece, start)
        lower = np.minimum(moving['lower'], moving['lower'] + velocity)  # 扫掠包围盒
        upper = np.maximum(moving['upper'], moving['upper'] + velocity)
        for fixed in environment:
            if np.any(fixed['upper'] < lower - CONTACT_EPS) or np.any(fixed['lower'] > upper + CONTACT_EPS):
                continue  # AABB 快速剔除
            (enter, leave, unused_axis, depth) = pair_sweep(moving, fixed, velocity)
            if enter <= leave and leave > 1e-10 and (enter <= 1.0):
                if enter < -1e-08:  # 起始已陷入材料
                    if depth > CONTACT_EPS:
                        raise AssertionError(('Motion starts inside material', depth))
                    continue
                fraction = min(fraction, max(0.0, enter))  # 截到最早进入时刻
    end = start.copy()
    end[:3] += fraction * velocity
    return (end, fraction)


def certified_translation_prefix(command, start, target, environment, diagnostics=None):
    """保留连续碰撞停止规则并认证初始接触后的平移（对有初始接触的情形做额外 SAT 校验）。"""
    if not np.allclose(start[3:], target[3:], atol=1e-10):
        raise ValueError('Translation must preserve orientation')
    velocity = target[:3] - start[:3]
    (fraction, touching) = (1.0, [])
    for piece in probe_cells(command['kind'], command['female']):
        moving = move_poly(piece, start)
        lower = np.minimum(moving['lower'], moving['lower'] + velocity)
        upper = np.maximum(moving['upper'], moving['upper'] + velocity)
        for fixed in environment:
            if np.any(fixed['upper'] < lower - CONTACT_EPS) or np.any(fixed['lower'] > upper + CONTACT_EPS):
                continue
            (enter, leave, unused_axis, depth) = pair_sweep(moving, fixed, velocity)
            if enter <= leave and leave > 1e-10 and (enter <= 1.0):
                if enter < -1e-08:
                    if depth > CONTACT_EPS:
                        raise AssertionError(('Motion starts inside material', depth))
                    touching.append((moving, fixed))  # 记录初始接触对，待额外认证
                    continue
                fraction = min(fraction, max(0.0, enter))
    # 对初始接触对，检查整个前缀是否在所有 SAT 轴上持续重叠，仅在真正无认证分离时停止。
    for moving, fixed in touching:
        axes = np.vstack([
            moving['normals'], fixed['normals'],
            np.cross(moving['directions'][:, None, :], fixed['directions'][None, :, :]).reshape(-1, 3),
        ])
        lengths = np.linalg.norm(axes, axis=1)
        valid = lengths >= 1e-10
        axes = axes[valid] / lengths[valid, None]
        first_projection = moving['vertices'].dot(axes.T)
        second_projection = fixed['vertices'].dot(axes.T)
        speed = axes.dot(velocity)
        gaps = np.r_[
            first_projection.max(axis=0) - second_projection.min(axis=0),
            second_projection.max(axis=0) - first_projection.min(axis=0),
        ]
        slopes = np.r_[speed, -speed]
        if np.any((gaps <= CONTACT_EPS) & (slopes <= 0.0)):
            continue
        (positive, negative) = (slopes > 0.0, slopes < 0.0)
        first = max(
            0.0,
            np.max((CONTACT_EPS - gaps[positive]) / slopes[positive]) if np.any(positive) else -np.inf,
        )
        last = min(
            fraction,
            np.min((CONTACT_EPS - gaps[negative]) / slopes[negative]) if np.any(negative) else np.inf,
        )
        if first < last:
            fraction = 0.0
            if diagnostics is not None:
                diagnostics['translation_guard_blocks'] += 1
            break
    end = start.copy()
    end[:3] += fraction * velocity
    return (end, fraction)


def spread_points(points, limit=3):
    """从接触集合中选取分散的代表点（最远点采样）。"""
    points = voxel_unique(points, 1e-05, 200) if len(points) else np.empty((0, 3))
    if len(points) <= limit:
        return points
    selected = [0]
    while len(selected) < limit:
        distance = np.min(np.linalg.norm(points[:, None] - points[selected][None], axis=2), axis=1)
        selected.append(int(np.argmax(distance)))  # 每次选离已选点最远的点
    return points[selected]


def contacts_at_pose(scene, environment, command, pose):
    """提取执行位姿的真实接触点：物理接触与特征接触，以及穿透深度与边界残差。"""
    pieces = [move_poly(part, pose) for part in probe_cells(command['kind'], command['female'])]
    entered = min((part['vertices'][:, 2].min() for part in pieces)) < -CONTACT_EPS  # 是否进入板下
    (physical, features) = ([], [])
    penetration = residual = 0.0
    for moving in pieces:
        for fixed in environment:
            if np.any(moving['lower'] > fixed['upper'] + CONTACT_EPS) or np.any(
                moving['upper'] < fixed['lower'] - CONTACT_EPS
            ):
                continue
            (enter, leave, unused_axis, depth) = pair_sweep(moving, fixed, np.zeros(3))  # 零速度静态检查
            penetration = max(penetration, depth if enter <= leave else 0.0)
            if enter <= leave and depth > CONTACT_EPS:
                raise AssertionError(('Rotational exploration penetrates material', depth))
            points = common_boundary(moving, fixed)
            if not len(points):
                continue
            physical.extend(points)
            site = scene[fixed['owner']]
            signed = np.abs(field(points, site['kind'], site['pose']))
            # 特征接触需满足真实模板边界和有效高度半空间。
            halfspace = (
                points[:, 2] > CONTACT_EPS
                if site['male']
                else (points[:, 2] < -CONTACT_EPS)
                | entered & (np.abs(points[:, 2]) <= 4.0 * CONTACT_EPS)
            )
            selected = (signed <= 4.0 * CONTACT_EPS) & halfspace
            if np.any(selected):
                features.extend(points[selected])
                residual = max(residual, float(signed[selected].max()))
    return (spread_points(physical), spread_points(features), penetration, residual)


def contact_axes(points, pose):
    """从接触点分布构造旋转支点与轴（用 SVD 判断点云维度）。"""
    if not len(points):
        return (pose[:3].copy(), np.eye(3)[:2], 'none')
    pivot = points.mean(axis=0)  # 支点取接触点质心
    centered = points - pivot
    (unused_left, singular, directions) = np.linalg.svd(centered, full_matrices=True)
    rank = int(np.sum(singular > 0.03))
    if rank == 1:
        return (pivot, directions[:1], 'line')  # 点构成线，绕一条轴
    if rank >= 2:
        return (pivot, directions[:2], 'noncoplanar' if rank == 3 else 'plane')  # 两条主轴
    radial = pose[:3] - pivot  # 单点：用径向与 z 轴叉积构造轴
    axis = np.cross(radial, [0.0, 0.0, 1.0])
    if np.linalg.norm(axis) < 1e-08:
        axis = np.array([1.0, 0.0, 0.0])
    axis /= np.linalg.norm(axis)
    other = np.cross([0.0, 0.0, 1.0], axis)
    return (pivot, np.array([axis, other]), 'point')


def robust_convex_hull(points, qhull_options='Qx'):
    """对退化输入做确定性凸包稳健处理：数值失败时平移缩放重建再恢复半空间。"""
    try:
        return ConvexHull(points, qhull_options=qhull_options)
    except QhullError:
        center = np.mean(points, axis=0)
        scale = max(float(np.ptp(points, axis=0).max()), 1e-12)
        hull = ConvexHull((points - center) / scale, qhull_options=qhull_options)
        equations = hull.equations.copy()
        equations[:, 3] = equations[:, 3] * scale - equations[:, :3].dot(center)
        if np.max(np.asarray(points).dot(equations[:, :3].T) + equations[:, 3]) > 1e-06:
            raise RuntimeError('Normalized hull excludes input geometry')
        hull.equations = equations
        hull.volume *= scale**3
        hull.area *= scale**2
        return hull


@njit(cache=False)
def swept_membership(points, normals, offsets, velocity, margin):
    """判定采样点是否落在平移扫掠凸体内（解析求进入时间区间，不按时间离散）。"""
    inside = np.zeros(len(points), np.bool_)
    for point_index in range(len(points)):
        (enter, leave) = (0.0, 1.0)
        possible = True
        for plane_index in range(len(normals)):
            residual = np.dot(points[point_index], normals[plane_index]) - offsets[plane_index] + margin
            speed = np.dot(velocity, normals[plane_index])
            if abs(speed) < 1e-12:
                if residual > 0.0:  # 与面平行且在扫掠凸体外
                    possible = False
                    break
            elif speed > 0.0:
                enter = max(enter, residual / speed)
            else:
                leave = min(leave, residual / speed)
            if enter > leave:
                possible = False
                break
        inside[point_index] = possible and enter <= leave
    return inside


def swept_voxels(command, start_pose, end_pose):
    """把实际执行工具扫掠体编码为自由空间体素（母头空腔保持为空）。"""
    if not np.allclose(start_pose[3:], end_pose[3:], atol=1e-12):
        raise ValueError('Swept evidence requires fixed orientation')
    velocity = np.asarray(end_pose[:3]) - start_pose[:3]
    mask = np.zeros(len(VOXEL_CENTERS), bool)
    for part in probe_cells(command['kind'], command['female']):
        moving = move_poly(part, start_pose)
        lower = np.minimum(moving['lower'], moving['lower'] + velocity)  # 扫掠包围盒
        upper = np.maximum(moving['upper'], moving['upper'] + velocity)
        first = np.maximum(0, np.ceil((lower - VOXEL_ORIGIN) / VOXEL_SIZE - 0.5).astype(int))
        last = np.minimum(
            VOXEL_SHAPE,
            np.floor((upper - VOXEL_ORIGIN) / VOXEL_SIZE - 0.5).astype(int) + 1,
        )
        if np.any(first >= last):
            continue
        indices = np.indices(tuple(last - first)).reshape(3, -1) + first[:, None]  # 包围盒内体素索引
        selected = np.ravel_multi_index(indices, VOXEL_SHAPE)
        selected = selected[~mask[selected]]
        if len(selected):
            mask[selected] = swept_membership(  # 精确判定体素中心是否在扫掠凸体内
                VOXEL_CENTERS[selected], moving['normals'], moving['offsets'], velocity, SWEEP_MARGIN
            )
    return np.flatnonzero(mask)


def spiral_poses(command):
    """生成半径受限的平面装配螺旋（阿基米德螺旋，路径不读取真实目标）。"""
    origin = np.asarray(command['pose'], float)
    poses = [origin.copy()]  # 首先检查名义位姿
    theta = 0.0
    slope = SPIRAL_PITCH / (2.0 * np.pi)  # 半径 = 斜率 × 展开角
    maximum = SPIRAL_RADIUS / slope  # 达到最大半径时结束
    while theta < maximum:
        theta = min(maximum, theta + min(0.4, SPIRAL_SPACING / np.sqrt(slope**2 + (slope * theta) ** 2)))
        pose = origin.copy()
        pose[:2] += slope * theta * np.array([np.cos(theta), np.sin(theta)])  # 只在参考平面内搜索
        if np.all(pose[:2] >= [1.0, 1.0]) and np.all(pose[:2] <= [119.0, 79.0]):
            poses.append(pose)
    return np.asarray(poses)


def spiral_hit(command, item, poses=None):
    """判断给定目标假设是否被有限螺旋命中，返回路径上最早可配合样本索引。"""
    if command['kind'] != item['kind'] or command['female'] != bool(item['male']):
        return None  # 类型或公母不匹配
    poses = spiral_poses(command) if poses is None else poses
    (unused_center, angle) = pose_error(poses[0], item['pose'], item['kind'])
    if angle >= ANGLE_TOL:
        return None  # 平面搜索不能修复方向误差
    indices = np.flatnonzero(np.linalg.norm(poses[:, :3] - item['pose'][:3], axis=1) < CENTER_TOL)
    return int(indices[0]) if len(indices) else None


def execute_assembly(scene, command):
    """执行名义位姿及有限螺旋的二值装配确认，外部反馈只有成功/失败。"""
    if command.get('mode') != 'assembly':
        raise ValueError('Only assembly commands enter the mating-confirmation interface')
    poses = spiral_poses(command)
    hits = [spiral_hit(command, site, poses) for site in scene]  # 真值仅在模拟器内部检验
    hits = [index for index in hits if index is not None]
    stop = min(hits) if hits else len(poses) - 1  # 成功立即停止，否则执行到终点
    command['spiral_path'] = poses[: stop + 1].copy()  # 记录自身执行轨迹
    command['executed_pose'] = poses[stop].copy()
    command['spiral_queries'] = stop + 1
    command['spiral_distance'] = float(np.linalg.norm(np.diff(poses[: stop + 1, :3], axis=0), axis=1).sum())
    return bool(hits)


# ---------------------------------------------------------------------------
# 观测获取类：场景接触点评估、自由空间占据评估、接触旋转微动作、装配执行。
# ---------------------------------------------------------------------------
class Scene_observation:
    """场景与观测获取：生成场景、碰撞环境，执行接触查询、自由空间占据、接触旋转、装配。"""

    def __init__(self, seed, solid_count):
        """按种子生成场景、碰撞环境，并做一次 CSG 材料一致性审计。"""
        self.seed = seed
        self.solid_count = solid_count
        self.scene = make_scene(seed, solid_count)
        self.environment = collision_environment(self.scene)
        self.material_checks = audit_material(self.scene, self.environment, seed)

    def query(self, command):
        """接触查询 + 扫掠自由空间 + 接触旋转微动作（等价 v5 _sweep_query_scene_v3）。"""
        (observation, audit) = self._query_scene(command)
        if command.get('collect_sweep'):
            # 从安全起点到停止位姿的扫掠体编码为自由空间体素。 
            approach = np.asarray(command.get('approach', [0.0, 0.0, 1.0]), float)
            start = command['pose'].copy()
            start[:3] += approach / np.linalg.norm(approach) * 70.0
            observation['sweep_ids'] = swept_voxels(command, start, observation['executed_pose'])
            if command.get('rotate_contact', True) and observation['blocked']:
                # 发生接触且允许旋转时，执行接触旋转微动作。
                profile = SWEEP_PROFILES[command.get('sweep_profile', 'balanced')]
                (observation, audit) = self._explore_contact(command, observation, audit, **profile)
        return (observation, audit)

    def _query_scene(self, command):
        """首次接触查询（等价 v5 _geometry_query_scene）。"""
        environment = self.environment
        if not environment:
            return (
                dict(points=np.empty((0, 3)), executed_pose=command['pose'].copy(), blocked=False),
                dict(owners=np.empty(0, int), first_fraction=1.0, start_pose=command['pose'].copy(),
                     raw_vertices=0, max_penetration=0.0, max_boundary_residual=0.0, background_blocked=False),
            )
        endpoint = command['pose'].copy()
        approach = np.asarray(command.get('approach', [0.0, 0.0, 1.0]), float)
        approach /= np.linalg.norm(approach)
        start = endpoint.copy()
        start[:3] += approach * 70.0  # 从终目标点上方 70mm 的安全位姿开始下降
        velocity = endpoint[:3] - start[:3]
        moving = [move_poly(p, start) for p in probe_cells(command['kind'], command['female'])] ##将夹持物体移动到start
        candidates = []
        first = 1.0
        lowers = np.array([p['lower'] for p in environment]) ##计算环境的包围盒
        uppers = np.array([p['upper'] for p in environment])
        for i, a in enumerate(moving):
            lower = np.minimum(a['lower'], a['lower'] + velocity)  # 夹持物体下降扫掠过程产生的包围盒
            upper = np.maximum(a['upper'], a['upper'] + velocity)
            relevant = np.where(  # AABB 快速剔除不符合环境包围盒的扫掠空间
                np.all(lower <= uppers + CONTACT_EPS, axis=1)
                & np.all(upper >= lowers - CONTACT_EPS, axis=1)
            )[0]
            for j in relevant:
                b = environment[j]
                if first < 1.0:  # 已有较早碰撞，进一步收缩包围盒
                    envelope_lower = np.minimum(a['lower'], a['lower'] + first * velocity)
                    envelope_upper = np.maximum(a['upper'], a['upper'] + first * velocity)
                    if np.any(envelope_lower > b['upper'] + CONTACT_EPS) or np.any(
                        envelope_upper < b['lower'] - CONTACT_EPS
                    ):
                        continue
                (enter, leave, axis, depth) = pair_sweep(a, b, velocity)  # 精确连续检测
                if enter <= leave and leave >= 0.0 and (enter <= 1.0 + 1e-12):
                    assert enter >= -1e-08, 'probe initial state penetrates material'
                    t = max(enter, 0.0)
                    first = min(first, t)
                    candidates.append((i, j, t))
        executed = start.copy()
        executed[:3] += first * velocity  # 按最早首次碰撞时间计算停止平移
        entered_board = min((np.min(p['vertices'][:, 2] + first * velocity[2]) for p in moving)) < -CONTACT_EPS
        (contacts, owners) = ([], [])
        (max_penetration, max_residual) = (0.0, 0.0)
        for i, j, t in candidates:  # 只处理与全局首次接触一致的凸片对
            if abs(t - first) > 1e-08:
                continue
            stopped = dict(
                moving[i], vertices=moving[i]['vertices'] + first * velocity,
                offsets=moving[i]['offsets'] + moving[i]['normals'].dot(first * velocity),
            )
            b = environment[j]
            (_, _, _, depth) = pair_sweep(stopped, b, np.zeros(3))  # 停止位姿零速度检查
            max_penetration = max(max_penetration, depth)
            assert depth < CONTACT_EPS, ('stopped pose penetrates material', depth)
            points = common_boundary(stopped, b)
            for point in points:  # 核对共同边界点是否属于真实对象特征表面
                site = self.scene[b['owner']]
                value = abs(poly_field(point[None], site['kind'], site['pose'])[0])
                halfspace = (
                    point[2] > CONTACT_EPS
                    if site['male']
                    else point[2] < -CONTACT_EPS or (entered_board and abs(point[2]) <= CONTACT_EPS * 4.0)
                )
                if value <= CONTACT_EPS * 4.0 and halfspace: ##足够接近场景几何并符合凹凸特征
                    contacts.append(point)
                    owners.append(b['owner'])
                    max_residual = max(max_residual, value)
        points = np.asarray(contacts).reshape(-1, 3)
        raw_count = len(points)
        if len(points):  # 去重并抽取最多三个分散代表点
            rounded = np.round(points, 6)
            (_, indices) = np.unique(rounded, axis=0, return_index=True)
            (points, owners) = (points[indices], np.asarray(owners, int)[indices])
            if len(points) > 3:
                selected = [0]
                for _ in range(2):
                    distance = np.min(
                        np.linalg.norm(points[:, None] - points[np.array(selected)][None], axis=2), axis=1
                    )
                    selected.append(int(np.argmax(distance)))
                (points, owners) = (points[selected], owners[selected])
            order = np.lexsort((points[:, 2], points[:, 1], points[:, 0]))  # 字典序排序，不泄露分组
            (points, owners) = (points[order], owners[order])
        else:
            owners = np.empty(0, int)
        observation = dict(points=points, executed_pose=executed, blocked=bool(first < 1.0 - 1e-10))
        audit = dict(
            owners=owners, first_fraction=first, start_pose=start, raw_vertices=raw_count,
            max_penetration=max_penetration, max_boundary_residual=max_residual,
            background_blocked=bool(first < 1.0 - 1e-10 and (not len(points))),
        )
        return (observation, audit)

    def _explore_contact(self, command, observation, audit, angle_degrees=16.0, branches=4, release=0.35):
        """接触后绕支点做有界旋转 + 再接触 + 安全返回（接触）。"""
        anchor = observation['executed_pose'].copy()
        (physical, initial_points, penetration, residual) = contacts_at_pose(
            self.scene, self.environment, command, anchor
        )
        if not len(physical):  # 没有物理接触则不做旋转
            observation['micro_observations'] = []
            return (observation, audit)
        (pivot, axes, mode) = contact_axes(physical, anchor)
        direction = np.asarray(command.get('approach', [0.0, 0.0, 1.0]), float)
        direction /= np.linalg.norm(direction)
        features = [observation['points']]
        identifiers = [observation['sweep_ids']]
        (samples, path) = ([], [anchor.copy()])
        checks = queries = 0
        angular_distance = linear_distance = 0.0
        for branch in range(branches):
            axis = axes[branch // 2 % len(axes)]  # 前两分支用轴 0，后两分支用轴 1
            angle = np.deg2rad(angle_degrees) * (1.0 if branch % 2 == 0 else -1.0)  # 正反两个方向
            origin = anchor.copy()
            (end, fraction, tested) = rotation_prefix(command, origin, pivot, axis, angle, self.environment)
            checks += tested
            if fraction < 0.08:
                # 原地几乎转不动：先微转小角度，再释放（抬离）后重试旋转。
                partial_angle = angle * fraction
                partial_count = max(1, int(np.ceil(abs(np.rad2deg(partial_angle)))))
                partial = [
                    pivot_pose(anchor, pivot, axis, partial_angle * sample / partial_count)
                    for sample in range(partial_count + 1)
                ]
                path.extend(partial + list(reversed(partial)))
                angular_distance += 2.0 * abs(partial_angle)
                release_pose = anchor.copy()
                release_pose[:3] += release * direction
                (origin, unused_fraction) = certified_translation_prefix(
                    command, anchor, release_pose, self.environment
                )
                identifiers.append(swept_voxels(command, anchor, origin))
                linear_distance += 2.0 * np.linalg.norm(origin[:3] - anchor[:3])
                (end, fraction, tested) = rotation_prefix(command, origin, pivot, axis, angle, self.environment)
                checks += tested
            actual_angle = angle * fraction
            sample_count = max(1, int(np.ceil(abs(np.rad2deg(actual_angle)))))
            arc = [  # 逐度采样安全旋转弧
                pivot_pose(origin, pivot, axis, actual_angle * sample / sample_count)
                for sample in range(sample_count + 1)
            ]
            for pose in arc:
                identifiers.append(swept_voxels(command, pose, pose))
            angular_distance += 2.0 * abs(actual_angle)
            path.extend(arc)
            (unused_physical, points, depth, boundary) = contacts_at_pose(  # 终点再接触
                self.scene, self.environment, command, end
            )
            (penetration, residual) = (max(penetration, depth), max(residual, boundary))
            samples.append(dict(points=points, executed_pose=end.copy()))
            features.append(points)
            queries += 1
            target = end.copy()
            target[:3] -= max(0.6, release * 3.0) * direction  # 安全返回：抬离后原路退回
            (stopped, unused_fraction) = certified_translation_prefix(command, end, target, self.environment)
            identifiers.append(swept_voxels(command, end, stopped))
            (unused_physical, points, depth, boundary) = contacts_at_pose(
                self.scene, self.environment, command, stopped
            )
            (penetration, residual) = (max(penetration, depth), max(residual, boundary))
            samples.append(dict(points=points, executed_pose=stopped.copy()))
            features.append(points)
            queries += 1
            linear_distance += 2.0 * np.linalg.norm(stopped[:3] - end[:3])
            path.extend([stopped.copy(), end.copy()] + list(reversed(arc)) + [anchor.copy()])
        observation['points'] = voxel_unique(np.vstack(features), 0.03, 3 + 6 * branches)
        observation['sweep_ids'] = np.unique(np.concatenate(identifiers))
        observation['micro_observations'] = samples
        observation['rotation_mode'] = mode
        observation['rotation_path'] = np.asarray(path)
        observation['rotation_queries'] = queries
        observation['rotation_checks'] = checks
        observation['rotation_radians'] = angular_distance
        observation['rotation_translation'] = linear_distance
        audit['max_penetration'] = max(audit['max_penetration'], penetration)
        audit['max_boundary_residual'] = max(audit['max_boundary_residual'], residual)
        return (observation, audit)

    def assembly_observations(self, command, count, rotate=False):
        """沿装配螺旋执行安全接近/撤回，采集实测几何（等价 v5 assembly_observations）。"""
        path = command['spiral_path']
        indices = np.unique(np.linspace(0, len(path) - 1, min(count, len(path))).astype(int))  # 沿已执行前缀均匀取观测点
        (observations, audits) = ([], [])
        travel = 0.0
        previous_start = None
        for index in indices:
            pose = path[index].copy()
            pose[2] = -12.0
            sensor = dict(
                kind=command['kind'], female=command['female'], pose=pose,
                approach=np.array([0.0, 0.0, 1.0]), collect_sweep=True,
                rotate_contact=rotate, sweep_profile='balanced', target_xy=pose[:2].copy(),
            )
            (observation, audit) = self.query(sensor)
            sensor['executed_pose'] = observation['executed_pose'].copy()
            observation['command'] = sensor
            start = pose.copy()
            start[2] += 70.0
            travel += 2.0 * np.linalg.norm(start[:3] - observation['executed_pose'][:3])  # 下降+撤回往返
            if previous_start is not None:
                travel += np.linalg.norm(start[:3] - previous_start[:3])  # 观测点间平移
            previous_start = start
            observations.append(observation)
            audits.append(audit)
        return (observations, audits, float(travel))


# ---------------------------------------------------------------------------
# 信念类
# ---------------------------------------------------------------------------
class Belief:
    """合并：基础几何信念 + 装配反馈 + 扫掠自由空间 + 重拟合 + 装配接近合并。"""

    def __init__(self):
        """初始化空观测、轨迹、候选地图、反馈与自由空间状态。"""
        self.points = np.empty((0, 3))   # 累计无标签接触点
        self.tracks = []                  # 拟合轨迹（每个空间簇 × 8 类模板候选）
        self.estimates = []               # 当前 MAP 估计
        self.labels = np.empty(0, int)    # 接触点的模板标签
        self.steps = 0                    # 更新步数
        self.maps = []                    # 有限候选地图
        self.previous = []                # 上一轮轨迹（用于热启动与重拟合）
        self.last_uncertainty = None
        self.empty = np.empty((0, 3))     # 累计自由空间占据证据
        # 装配反馈
        self.completed = {}               # 已成功装配对象的模板编号 -> 记录
        self.feedback = []                # 二值装配历史
        # 扫掠自由空间
        self.free_mask = np.zeros(len(VOXEL_CENTERS), bool)  # 永久自由体素掩码
        self.sweep_enabled = False
        self.cavity_labels = np.zeros(VOXEL_SHAPE, int)      # 板下自由连通域编号
        # 重拟合
        self.config = dict(REFIT_CONFIG)
        self.current_kind = 1             # 当前阶段工具类型（由策略每步写入）
        self.restart_steps = {}           # 各簇上次重拟合步数
        self.refit_count = 0
        self.refit_changes = 0
        # 装配接近合并
        self.pending_assembly = []        # 暂存的装配接近观测
        self.assembly_new_contacts = 0
        self.assembly_new_free = 0
        self.task_config = {}
        self.known_inventory = None       # 已知互补公母库存

    # ---- 扫掠自由空间 ---- #
    @property
    def swept(self):
        """按需取得累计扫掠体素的中心点。"""
        return VOXEL_CENTERS[self.free_mask]

    def groups(self, points):
        """结合已装配位置处理接触点聚类（扫掠模式下用自由连通域合并同孔簇）。"""
        groups = contact_groups(points)
        if not self.sweep_enabled or not len(points):
            return groups
        support = []
        for group in groups:
            cloud = points[group]
            if np.max(cloud[:, 2]) > 1e-05:  # 凸半空间簇不考虑自由体素支撑
                support.append(set())
                continue
            nearby = self.swept
            nearby = nearby[
                (nearby[:, 2] < 0.0)
                & (np.linalg.norm(nearby[:, :2] - cloud[:, :2].mean(axis=0), axis=1) < 13.0)
            ]
            if len(nearby):
                distance = cKDTree(cloud).query(nearby)[0]
                indices = np.floor((nearby[distance < 3.5] - VOXEL_ORIGIN) / VOXEL_SIZE).astype(int)
                support.append(set(self.cavity_labels[tuple(indices.T)]) - {0})  # 该簇附近的自由连通域编号
            else:
                support.append(set())
        for first in range(len(groups)):
            for second in range(first + 1, len(groups)):
                if not support[first].intersection(support[second]):
                    continue  # 两个簇的连通自由空间无交集则不能合并
                combined = np.r_[groups[first], groups[second]]
                if len(combined) and np.ptp(points[combined, :2], axis=0).max() < 21.0:
                    (groups[first], groups[second]) = (combined, np.empty(0, int))
                    support[first] |= support[second]
                    support[second] = set()
        return sorted([group for group in groups if len(group)], key=len, reverse=True)

    def local_free(self, points, male, empty=None):
        """选择拟合邻域及对应半空间内的自由证据。"""
        center = np.mean(points, axis=0)
        cloud = self.swept
        selected = np.linalg.norm(cloud[:, :2] - center[:2], axis=1) < 13.0
        selected &= cloud[:, 2] > 0.0 if male else cloud[:, 2] < 0.0  # 只取对应凹凸半空间
        cloud = cloud[selected & (np.abs(cloud[:, 2]) <= 15.0)]
        if empty is not None and len(empty):
            cloud = np.vstack([cloud, empty[np.abs(empty[:, 2]) <= 15.0]])
        return voxel_unique(cloud, 0.6, 2400)

    def fit_free(self, points, kind, initial=None, nfev=60, empty=None, male=None):
        """将局部自由空间约束接入模板拟合，并用已知库存角色排除矛盾模板。"""
        measured_male = bool(np.max(points[:, 2]) > 1e-05) if male is None else bool(male)
        # 工具排序配置下，拒绝与实测点簇角色冲突的模板解释。
        if (
            self.task_config.get('tool_order')
            and self.known_inventory is not None
            and (measured_male != self.known_inventory[kind])
        ):
            pose = np.r_[np.mean(points, axis=0), np.zeros(3)] if initial is None else initial.copy()
            return dict(
                kind=kind, pose=pose, covariance=np.eye(6) * 100.0, cost=100.0,
                surface_cost=100.0, score=1000000.0, rank=0,
            )
        cloud = self.local_free(points, measured_male, empty)

        def select(pose):
            """从自由点集中选取均匀与活跃样本（最多 120 点）进入拟合。"""
            if len(cloud) <= 120:
                return cloud
            spread = np.linspace(0, len(cloud) - 1, 80).astype(int)  # 均匀保留 80 点
            if pose is None:
                importance = -np.abs(cloud[:, 2])  # 无位姿时偏重板面邻域
            else:
                signed = field(cloud, kind, pose)
                importance = -signed if measured_male else signed  # 有位姿时选模型预测占据的实测自由位置
            active = np.argsort(importance, kind='stable')[-40:]  # 再加 40 个最可能违约的样本
            return cloud[np.unique(np.r_[spread, active])]

        candidate = fit_candidate(points, kind, initial, nfev, select(initial), measured_male)
        if len(cloud):
            signed = field(cloud, kind, candidate['pose'])
            violation = np.maximum(-signed if measured_male else signed, 0.0)  # 凸体不能占据已测自由点；孔必须包含已测自由点
            if violation.max() > 0.08 and len(cloud) > 120:
                candidate = fit_candidate(points, kind, candidate['pose'], nfev, select(candidate['pose']), measured_male)
                signed = field(cloud, kind, candidate['pose'])
                violation = np.maximum(-signed if measured_male else signed, 0.0)
            penalty = float(np.mean(violation**2))
            candidate['free_cost'] = penalty  # 自由空间违约代价
            candidate['score'] += penalty / 0.01  # 加入模板匹配代价
        return candidate

    # ---- 装配反馈 ---- #
    def accept_feedback(self, command, success):
        """保存装配反馈并更新已完成库存；成功后把执行位姿记为已装配对象。"""
        self.feedback.append((dict(command, pose=command['pose'].copy()), bool(success)))
        if success:
            estimate = next((e for e in self.estimates if e['kind'] == command['kind']), None)
            covariance = np.diag(  # 用装配容差构造确定性协方差
                [CENTER_TOL**2 / 3.0] * 3 + [np.deg2rad(ANGLE_TOL) ** 2 / 3.0] * 3
            )
            item = dict(
                estimate or {}, kind=command['kind'], male=command['female'],
                pose=command.get('executed_pose', command['pose']).copy(), covariance=covariance,
                cost=0.0, score=0.0, surface_cost=0.0, rank=6, confirmed=True,
                assembled=True, points=(estimate or {}).get('points', 0),
                track=(estimate or {}).get('track', -1),
            )
            self.completed[command['kind']] = item
        self.condition()  # 立即利用新二值反馈约束地图
        self.last_uncertainty = self.uncertainty()

    def condition(self):
        """根据装配反馈约束候选地图：固定已完成对象、失败路径降权、重算权重与确认。"""
        if not self.feedback:
            return
        if not self.maps and (not self.completed):
            return
        if self.tracks:
            scores = np.array([[c['score'] for c in t['candidates']] for t in self.tracks])
            scores = np.c_[scores, np.full((len(self.tracks), len(self.tracks)), 5.0)]  # 拒绝列
            used_tracks = set()
            for kind, known in self.completed.items():  # 已确认对象关联到最近轨迹并锁定
                distances = [np.mean(abs(field(self.points[t['indices']], kind, known['pose']))) for t in self.tracks]
                index = int(np.argmin(distances))
                if distances[index] < 0.3:
                    used_tracks.add(index)
                    known['track'] = index
                scores[:, kind] = 1000000.0  # 已完成模板不再抢占未完成对象
            for index in used_tracks:
                scores[index, :8] = 1000000.0
            rng = np.random.RandomState(870 + self.steps)
            maps = []
            for sample in range(6):
                perturb = np.zeros_like(scores) if sample == 0 else rng.gumbel(size=scores.shape) * 0.6
                (rr, cc) = linear_sum_assignment(scores + perturb)  # 对剩余库存重新一对一匹配
                items = []
                for i, j in zip(rr, cc):
                    if j < 8:
                        items.append(dict(
                            self.tracks[i]['candidates'][j], track=i,
                            male=bool(np.max(self.points[self.tracks[i]['indices'], 2]) > 1e-05),
                        ))
                cost = float(scores[rr, cc].sum())
                for command, success in self.feedback[-32:]:  # 失败约束整条已执行搜索路径
                    if command['kind'] in self.completed:
                        continue
                    prediction = any(
                        (spiral_hit(command, e, command.get('spiral_path')) is not None for e in items)
                    )
                    if prediction != success:
                        cost += 4.0
                items.extend((dict(e) for e in self.completed.values()))  # 合并已完成对象
                maps.append(dict(items=items, score=cost))
            weights = softmax(-np.array([m['score'] for m in maps]))
            for item, weight in zip(maps, weights):
                item['weight'] = float(weight)
            self.maps = maps
            self.estimates = maps[int(np.argmax(weights))]['items']  # 反馈后最大权重地图
            for estimate in self.estimates:  # 重新评估确认判据
                if estimate.get('assembled'):
                    continue
                alternative = scores.copy()
                alternative[estimate['track'], estimate['kind']] = 1000000.0
                (ar, ac) = linear_sum_assignment(alternative)
                (primary_rows, primary_cols) = linear_sum_assignment(scores)
                gap = float(alternative[ar, ac].sum() - scores[primary_rows, primary_cols].sum())
                needed = 3 if estimate['kind'] == 2 else 5 if estimate['kind'] in [0, 1] else 6
                translation = 3.0 * np.sqrt(max(0.0, np.linalg.eigvalsh(estimate['covariance'][:3, :3])[-1]))
                angular = 3.0 * np.sqrt(max(0.0, orientation_variance(estimate)))
                estimate['confirmed'] = bool(
                    estimate['points'] >= 12 and estimate['rank'] >= needed and (gap > 1.0)
                    and (estimate['surface_cost'] < 0.015) and (translation < 1.0)
                    and (angular < np.deg2rad(5.0))
                )
            self.labels = np.full(len(self.points), -1, int)
            for estimate in self.estimates:
                index = estimate.get('track', -1)
                if 0 <= index < len(self.tracks):
                    self.labels[self.tracks[index]['indices']] = estimate['kind']

    # ---- 重拟合 ---- #
    def candidate_merit(self, candidate, male):
        """用拟合代价及失败反馈违约评价候选。"""
        hypothesis = dict(candidate, male=male)
        contradictions = sum(
            (
                not success and command['kind'] == candidate['kind']
                and (spiral_hit(command, hypothesis, command.get('spiral_path')) is not None)
                for (command, success) in self.feedback[-32:]
            )
        )
        return candidate['score'] + 4.0 * contradictions

    def recover_candidates(self):
        """在证据积累和停滞时重新启动模板拟合（refit 过程）。"""
        if not self.config['refit'] or self.current_kind is None:
            return
        kind = self.current_kind
        if kind in self.completed:
            return
        for track in self.previous:
            points = self.points[track['indices']]
            male = bool(np.max(points[:, 2]) > 1e-05)
            old = track['candidates'][kind]
            key = (kind, tuple(np.round(track['center'][:2] / 6.0).astype(int)))
            last = self.restart_steps.get(key, 0)
            if len(points) < 8 or self.steps - last < 48:
                continue  # 点不足或距上次重启太近
            self.restart_steps[key] = self.steps
            self.refit_count += 1
            nearby = np.linalg.norm(self.empty[:, :2] - track['center'][:2], axis=1) < 13.0
            halfspace = self.empty[:, 2] > 0.0001 if male else self.empty[:, 2] < -0.0001
            empty = self.empty[nearby & halfspace]
            fitter = self.fit_free if self.sweep_enabled else fit_candidate
            fresh = fitter(points, kind, nfev=100, empty=empty, male=male)  # 无热启动的新拟合
            candidates = [old, fresh]
            phase = (self.refit_count - 1) % 4
            for offset in range(4):  # 在旧位姿附近生成 4 个扰动启动点
                start = old['pose'].copy()
                angle = (phase * 4 + offset) * 2.399963
                start[:2] += 2.0 * np.array([np.cos(angle), np.sin(angle)])
                start[2] += [-2.0, 2.0, -1.0, 1.0][offset]
                perturb = Rotation.from_rotvec(
                    [0.45 * np.cos(angle), 0.45 * np.sin(angle), (offset - 1.5) * 0.4]
                )
                start[3:] = (perturb * Rotation.from_rotvec(start[3:])).as_rotvec()
                candidates.append(fitter(points, kind, start, 100, empty, male))
            best = min(candidates, key=lambda item: self.candidate_merit(item, male))
            if best is not old:  # 新解更好则替换并失效缓存
                best.update(points=len(points), restart_count=len(points))
                track['candidates'][kind] = best
                track['empty_count'] = -1
                self.refit_changes += 1

    # ---- 更新 ---- #
    def update(self, observation):
        """吸收本次观测并更新接触、自由空间与候选地图（含装配接近合并）。"""
        if self.pending_assembly:
            (pending, self.pending_assembly) = (self.pending_assembly, [])
            (before_points, before_free) = (len(self.points), int(self.free_mask.sum()))
            # 把装配接近的接触点、扫掠体素、自由样本并入本次观测。
            observation['points'] = voxel_unique(
                np.vstack([observation['points']] + [entry['points'] for entry in pending]), 0.25, 2000
            )
            observation['sweep_ids'] = np.unique(
                np.concatenate([entry.get('sweep_ids', np.empty(0, int)) for entry in pending])
            )
            endpoint_samples = []
            for entry in pending:
                endpoint_samples.append(free_samples(entry['command'], entry['executed_pose']))
                endpoint_samples.extend(
                    (free_samples(entry['command'], micro['executed_pose'])
                     for micro in entry.get('micro_observations', []))
                )
            self.empty = voxel_unique(np.vstack([self.empty] + endpoint_samples), 0.6, 18000)
            self.sweep_enabled = True
            self.recover_candidates()
            result = self._update_core(observation)
            self.assembly_new_contacts += max(0, len(self.points) - before_points)
            self.assembly_new_free += int(self.free_mask.sum()) - before_free
            return result
        self.recover_candidates()
        return self._update_core(observation)

    def _update_core(self, observation):
        """扫掠自由空间接入：更新永久自由掩码、连通域与微动作自由样本。"""
        if self.sweep_enabled:
            sweep_ids = observation.get('sweep_ids', np.empty(0, int))
            new_ids = sweep_ids[~self.free_mask[sweep_ids]]  # 只取新增自由体素
            if len(new_ids):
                self.free_mask[new_ids] = True
                sweep = VOXEL_CENTERS[new_ids]
                self.empty = voxel_unique(np.vstack([self.empty, sweep]), 0.6, 18000)
                below = self.free_mask.reshape(VOXEL_SHAPE).copy()
                below[:, :, 9:] = False  # 只用板下自由区域
                self.cavity_labels = component_labels(below)[0]  # 板下自由连通域编号
                for track in self.previous:
                    if np.any(np.linalg.norm(sweep[:, :2] - track['center'][:2], axis=1) < 13.0):
                        track['empty_count'] = -1  # 附近出现新自由证据时使缓存失效
            if 'command' in observation:
                samples = [
                    free_samples(observation['command'], micro['executed_pose'])
                    for micro in observation.get('micro_observations', [])
                ]
                if samples:
                    self.empty = voxel_unique(np.vstack([self.empty] + samples), 0.6, 18000)
        return self._base_update(observation)

    def _base_update(self, observation):
        """基础更新：累积接触/自由空间，重新聚类、拟合模板、生成候选地图与确认。"""
        self.steps += 1
        new = observation['points']
        if 'command' in observation:  # 由已知工具推导环境空闲空间
            samples = free_samples(observation['command'], observation['executed_pose'])
            self.empty = voxel_unique(np.vstack([self.empty, samples]), 0.6, 18000)
        if len(new):
            self.points = voxel_unique(np.vstack([self.points, new]), 0.25, 2000)
        if not len(self.points):
            self.last_uncertainty = self.uncertainty()
            return self.last_uncertainty
        groups = self.groups(self.points)  # 聚类
        groups = [group for group in groups if len(group) >= 5]  # 只拟合点数≥5 的簇
        groups = sorted(groups, key=len, reverse=True)[:12]  # 最多 12 簇
        tracks = []
        for group in groups:
            points = self.points[group]
            center = points.mean(axis=0)
            male = bool(np.max(points[:, 2]) > 1e-05)  # 由高度推断凸/凹
            nearby = np.linalg.norm(self.empty[:, :2] - center[:2], axis=1) < 13.0
            halfspace = self.empty[:, 2] > 0.0001 if male else self.empty[:, 2] < -0.0001
            empty = self.empty[nearby & halfspace]  # 邻近且同半空间的自由证据
            old = (
                min(self.previous, key=lambda item: np.linalg.norm(item['center'] - center))
                if self.previous
                else None
            )
            warm = old is not None and np.linalg.norm(old['center'] - center) < 8.0  # 是否可热启动
            candidates = []
            for kind in range(8):  # 每个簇尝试全部八类模板
                previous = next((c for c in old['candidates'] if c['kind'] == kind), None) if warm else None
                if (
                    previous is not None
                    and len(points) == old.get('count')
                    and (len(empty) == old.get('empty_count'))
                    and np.allclose(center, old['center'], atol=1e-08)
                ):
                    candidate = dict(previous)  # 观测未变则复用旧候选
                elif previous is not None:
                    candidate = self.fit_free(points, kind, previous['pose'], 85, empty, male)
                    last_restart = previous.get('restart_count', 5)
                    if len(points) >= last_restart + 8 and candidate['cost'] > 1e-10:
                        fresh = self.fit_free(points, kind, empty=empty, male=male)  # 新增点后重新多起点搜索
                        if fresh['cost'] < candidate['cost']:
                            candidate = fresh
                        last_restart = len(points)
                    candidate['restart_count'] = last_restart
                else:
                    candidate = self.fit_free(points, kind, nfev=70, empty=empty, male=male)
                    candidate['restart_count'] = len(points)
                candidate['points'] = len(points)
                candidates.append(candidate)
            tracks.append(dict(
                center=center, count=len(points), empty_count=len(empty),
                indices=group, candidates=candidates,
            ))
        self.tracks = tracks
        self.previous = tracks
        self.maps = []
        self.estimates = []
        self.labels = np.full(len(self.points), -1, int)
        if tracks:
            scores = np.array([[c['score'] for c in track['candidates']] for track in tracks])
            scores = np.hstack([scores, np.full((len(tracks), len(tracks)), 5.0)])  # 拒绝列
            map_rng = np.random.RandomState(870 + self.steps)
            for sample in range(6):  # 1 张原始 + 5 张扰动指派地图
                perturb = np.zeros_like(scores) if sample == 0 else map_rng.gumbel(size=scores.shape) * 0.6
                (row, col) = linear_sum_assignment(scores + perturb)
                (items, cost) = ([], 0.0)
                for i, j in zip(row, col):
                    cost += scores[i, j]
                    if j < 8:
                        items.append(dict(
                            tracks[i]['candidates'][j], track=i,
                            male=bool(np.max(self.points[tracks[i]['indices'], 2]) > 1e-05),
                        ))
                self.maps.append(dict(items=items, score=float(cost)))
            weights = softmax(-np.array([m['score'] for m in self.maps]))
            for m, weight in zip(self.maps, weights):
                m['weight'] = float(weight)
            self.estimates = self.maps[0]['items']  # 首张无扰动最优指派作为 MAP
            for estimate in self.estimates:  # 评价指派间隙与确认判据
                self.labels[tracks[estimate['track']]['indices']] = estimate['kind']
                alternative = scores.copy()
                alternative[estimate['track'], estimate['kind']] = 1000000.0
                (altrow, altcol) = linear_sum_assignment(alternative)
                gap = float(alternative[altrow, altcol].sum() - self.maps[0]['score'])
                needed = 3 if estimate['kind'] == 2 else 5 if estimate['kind'] in [0, 1] else 6
                translation = 3.0 * np.sqrt(max(0.0, np.linalg.eigvalsh(estimate['covariance'][:3, :3])[-1]))
                angular = 3.0 * np.sqrt(max(0.0, orientation_variance(estimate)))
                estimate['assignment_gap'] = gap
                estimate['confirmed'] = bool(
                    estimate['points'] >= 12 and estimate['rank'] >= needed and (gap > 1.0)
                    and (estimate['surface_cost'] < 0.015) and (translation < 1.0)
                    and (angular < np.deg2rad(5.0))
                )
        self.condition()  # 用装配反馈约束候选地图
        self.last_uncertainty = self.uncertainty()
        return self.last_uncertainty

    def uncertainty(self):
        """场景不确定度：点轮廓关联、位姿、缺失、未解释与指派分歧合成风险。"""
        if not len(self.points) or not self.estimates:
            return dict(overall=1.0, association=1.0, pose=1.0, missing=1.0, partition=1.0, unexplained=1.0)
        # 点到各估计轮廓的匹配概率。
        distances = np.array([np.abs(field(self.points, e['kind'], e['pose'])) for e in self.estimates]).T
        likelihood = np.exp(-0.5 * (distances / 0.4) ** 2)
        likelihood = np.hstack([likelihood, np.full((len(self.points), 1), 0.025)])  # 附加未解释分量
        probabilities = likelihood / likelihood.sum(axis=1, keepdims=True)
        association = float(np.mean(-np.sum(probabilities * np.log(np.maximum(probabilities, 1e-15)), axis=1)) / np.log(9.0))
        unexplained = float(np.mean(probabilities[:, -1]))
        pose = float(np.mean([  # 平移方差迹 + 可观测旋转方差
            min(np.trace(e['covariance'][:3, :3]) / 12.0 + orientation_variance(e) / 0.06, 1.0)
            for e in self.estimates
        ]))
        missing = 1.0 - len(self.estimates) / 8.0
        partitions = []
        for m in self.maps:  # 逐地图构造模板标签，比较指派分歧
            labels = np.full(len(self.points), -1)
            for e in m['items']:
                labels[self.tracks[e['track']]['indices']] = e['kind']
            partitions.append(labels)
        partition = float(np.mean([np.mean(labels != partitions[0]) for labels in partitions]))
        overall = 0.2 * association + 0.2 * pose + 0.25 * missing + 0.2 * unexplained + 0.15 * partition
        return dict(
            overall=overall, association=association, pose=pose,
            missing=missing, partition=partition, unexplained=unexplained,
        )


# ---------------------------------------------------------------------------
# 策略类
# ---------------------------------------------------------------------------
class Policy:
    """合并：基础探索策略 + 装配动作仲裁 + 扫掠评分 + 重拟合配置 + 工具排序/深度候选。"""

    def __init__(self, method, seed, belief, start_kind=1, inventory=None):
        """初始化策略随机源、历史动作、公开栅格、工具排序与配置。"""
        self.method = method
        self.name = method
        self.external_name = method
        self.belief = belief
        self.rng = np.random.RandomState(seed + 1907)
        self.start_kind = start_kind
        self.actions = []                 # 已执行动作历史
        self.grid = public_grid()         # 基础公开栅格（4mm）
        self.decisions = []               # 探索评分诊断
        self.target_visits = {}
        # 装配层
        self.order = list(range(start_kind, 8)) + list(range(start_kind))  # 成功后固定顺序切换
        self.exploration_steps = 0
        self.action_steps = 0             # 探索和装配共享的高层动作时钟
        self.last_attempt = -100
        self.failed = []                  # 保存失败位姿和证据量
        self.assembly_decisions = []
        self.last_decision = None
        self.inventory = dict(inventory or {k: False for k in range(8)})  # 已知互补库存公母属性
        # 扫掠层
        self.use_sweep = method in SWEEP_METHODS
        self.belief.sweep_enabled = self.use_sweep
        self.sweep_cache = {}             # 同一轮候选评分缓存
        # 重拟合层
        self.profile = 'refit'
        self.config = dict(REFIT_CONFIG)
        belief.config = self.config
        self.signature = None
        self.last_progress = 0
        self.stage_start = 0
        self.stage_kind = self.current_kind
        self.local_counts = {}
        self.global_actions = 0
        self.recovery_actions = 0
        spacing = self.config['grid']
        (grid_x, grid_y) = np.meshgrid(np.arange(2.0, 120.0, spacing), np.arange(2.0, 80.0, spacing), indexing='ij')
        self.search_grid = np.c_[grid_x.ravel(), grid_y.ravel()]  # 4mm 搜索栅格
        # 几何层
        self.geometry_config = dict(GEOMETRY_CONFIG)
        self.assembly_geometry_enabled = method in ASSEMBLY_METHODS and self.geometry_config['sensors'] > 0
        self.geometry_rewards = {}
        self.mode_cache = {}
        self.mode_evaluations = 0
        self.belief.task_config = self.geometry_config
        self.belief.known_inventory = dict(self.inventory)
        self.tool_scores = tool_exploration_scores(self.inventory)
        if self.geometry_config.get('tool_order') and method in ASSEMBLY_METHODS:
            self.order = [entry['kind'] for entry in self.tool_scores]  # 用几何覆盖评分确定换件顺序
        if self.geometry_config.get('coverage_grid') and method in ASSEMBLY_METHODS:
            spacing = self.geometry_config['coverage_grid']
            (grid_x, grid_y) = np.meshgrid(np.arange(2.0, 120.0, spacing), np.arange(2.0, 80.0, spacing), indexing='ij')
            self.search_grid = np.c_[grid_x.ravel(), grid_y.ravel()]  # 2mm 独立覆盖栅格
            self.grid = np.c_[self.search_grid, np.zeros(len(self.search_grid))]

    @property
    def current_kind(self):
        """返回当前尚未完成、且按工具覆盖排序的阶段工具类型。"""
        return next((k for k in self.order if k not in self.belief.completed), None)

    # ---- 工具命令 ---- #
    def held_command(self, xyz, step, start_kind=1, direction=0):
        """用当前固定公母工具构造探索指令；目标按工具支撑点定位。"""
        kind = self.current_kind
        female = self.inventory[kind]
        direction = int(direction) % 5
        tilt = [0.0, 0.18, -0.18, 0.32, -0.32][direction]  # 有限倾角族
        rv = np.array([tilt, 0.12 * np.sin(direction * 2.399963), 0.0])
        if kind == 1 and (not female):
            rv[0] += np.pi  # 公头圆锥尖端向下
        vertices = np.vstack([p['vertices'] for p in probe_cells(kind, female)])
        rotated = vertices.dot(rotation(rv).T)
        low = rotated[:, 2].min()
        support = rotated[rotated[:, 2] <= low + 1e-06].mean(axis=0)  # 最低支撑点
        xyz = np.asarray(xyz, float).copy()
        target_xy = xyz[:2].copy()
        xyz[:2] -= support[:2]  # 补偿支撑点偏移
        xyz[2] = -12.0
        return dict(
            kind=kind, female=female, pose=np.r_[xyz, rv], approach=np.array([0.0, 0.0, 1.0]),
            target_xy=target_xy, held_kind=kind,
        )

    def oriented_command(self, point, orientation):
        """按实际夹持工具和目标朝向构造指令（9 档倾角 × 4 档偏航）。"""
        command = self.held_command(
            np.r_[np.asarray(point)[:2], -12.0], self.action_steps, self.start_kind, 0
        )
        direction = orientation % 9
        tilt = [0.0, 0.3, -0.3, 0.6, -0.6, 0.9, -0.9, 1.2, -1.2][direction]
        yaw = orientation // 9 * np.pi / 2.0
        matrix = rotation([0.0, 0.0, yaw]).dot(rotation([tilt, 0.0, 0.0]))
        matrix = matrix.dot(rotation(command['pose'][3:]))
        command['pose'][3:] = Rotation.from_matrix(matrix).as_rotvec()
        vertices = np.vstack([part['vertices'] for part in probe_cells(command['kind'], command['female'])])
        rotated = vertices.dot(matrix.T)
        support = rotated[rotated[:, 2] <= rotated[:, 2].min() + 1e-06].mean(axis=0)
        command['pose'][:2] = np.asarray(point)[:2] - support[:2]  # 补偿旋转后支撑点偏移
        return command

    def command_choices(self, point, serial):
        """构造同一位置的可选工具朝向（扫掠方法给 3 个朝向候选）。"""
        if not self.config['orientations']:
            if self.use_sweep:
                return [
                    self.held_command(np.r_[point[:2], 0.0], self.action_steps, self.start_kind, serial % 5),
                    self.oriented_command(point, 1 + serial % 8),
                    self.oriented_command(point, 10 + serial % 8),
                ]
            return [self.held_command(np.r_[point[:2], 0.0], self.action_steps, self.start_kind, serial % 5)]
        result = []
        for direction in [0, 1 + serial % 8, 10 + serial % 8]:
            command = self.oriented_command(point, direction)
            if direction:
                yaw = serial // 8 % 4 * np.pi / 4.0
                matrix = rotation([0.0, 0.0, yaw]).dot(rotation(command['pose'][3:]))
                command['pose'][3:] = Rotation.from_matrix(matrix).as_rotvec()
                vertices = np.vstack([part['vertices'] for part in probe_cells(command['kind'], command['female'])])
                rotated = vertices.dot(matrix.T)
                support = rotated[rotated[:, 2] <= rotated[:, 2].min() + 1e-06].mean(axis=0)
                command['pose'][:2] = np.asarray(point)[:2] - support[:2]
            result.append(command)
        return result

    # ---- 探索信息增益 ---- #
    def information(self, command):
        """信息增益入口：扫掠方法用扫掠指标，其余方法用基础接触互信息。"""
        if not self.use_sweep:
            return self._base_information(command)
        metrics = self.sweep_metrics(command)
        return (metrics['contact_mi'], metrics['pose_gain'], metrics['predicted_distinct'])

    def _base_information(self, command):
        """预测候选动作的有限观测互信息与局部位姿奖励（等价 v5 _geometry_Policy.information）。"""
        belief = self.belief
        if not belief.maps:
            return (0.0, 0.0, 0.0)  # 没有候选地图时无法预测
        tool = transform(probe_samples(command['kind'], command['female']), command['pose'])
        heights = np.linspace(42.0, 0.0, 29)  # 29 档预测高度
        samples = (tool[None, :, :] + heights[:, None, None] * np.array([0.0, 0.0, 1.0])).reshape(-1, 3)
        codes, weights, pose_gain = [], [], []
        rng = np.random.RandomState(117)  # 各候选重置同一预测随机源
        for m in belief.maps[:3]:  # 只用生成顺序前 3 张地图
            nearby = [e for e in m['items'] if np.linalg.norm(e['pose'][:2] - command['pose'][:2]) < 23.0]
            for draw in range(2):  # 每张地图原估计 + 一次对角协方差扰动
                items = []
                for e in nearby:
                    pose = e['pose'].copy()
                    if draw:
                        deviation = np.minimum(
                            np.sqrt(np.maximum(np.diag(e['covariance']), 0.0)),
                            [1.5, 1.5, 1.5, 0.2, 0.2, 0.2],
                        )
                        pose += rng.normal(size=6) * deviation  # 独立扰动六维位姿
                    items.append((e, pose))

                def material_at(cloud):
                    """依据局部候选对象组合平板、突起和孔的材料场。"""
                    material = -cloud[:, 2]
                    for e, pose in items:
                        signed = field(cloud, e['kind'], pose)
                        material = (
                            np.minimum(material, np.maximum(signed, -cloud[:, 2]))
                            if e['male'] else np.maximum(material, -signed)
                        )
                    return material

                occupied = (material_at(samples).reshape(len(heights), len(tool)) <= 0.0).any(axis=1)
                stages = np.where(occupied)[0]
                if not len(stages):  # 无预测阻挡时写哨兵编码
                    codes.append((-999, 0))
                    weights.append(m['weight'] * 0.5)
                    continue
                stage = int(stages[0])  # 第一档被占据高度
                low = heights[stage]
                high = heights[max(stage - 1, 0)]
                for unused in range(7):  # 7 次二分求首次阻挡高度
                    mid = (low + high) * 0.5
                    if np.min(material_at(tool + [0.0, 0.0, mid])) <= 0.0:
                        low = mid
                    else:
                        high = mid
                stopped = tool + [0.0, 0.0, high]
                residual = material_at(stopped)
                hit = stopped[np.argsort(abs(residual))[:3]]  # 取最多 3 个近接触样本
                feature = False
                for e, pose in items:
                    distance = abs(field(hit, e['kind'], pose))
                    reachable = hit[distance < 0.25]  # 距模板零集 < 0.25mm 的可达特征点
                    if len(reachable):
                        feature = True
                        if draw == 0:  # 位姿奖励只在原估计计算一次
                            jacobian = []
                            for j in range(6):  # 中心差分求残差对六维位姿的雅可比
                                delta = np.eye(6)[j] * (0.005 if j < 3 else 0.001)
                                jacobian.append(
                                    (field(reachable, e['kind'], pose + delta)
                                     - field(reachable, e['kind'], pose - delta)) / (2.0 * delta[j])
                                )
                            jacobian = np.asarray(jacobian).T
                            matrix = np.eye(len(reachable)) + jacobian.dot(e['covariance']).dot(jacobian.T) / 0.15**2
                            pose_gain.append(m['weight'] * 0.5 * np.linalg.slogdet(matrix)[1])  # D 最优准则
                codes.append((int(round(high / 0.25)), int(feature)))  # 停止高度量化 + 是否特征接触
                weights.append(m['weight'] * 0.5)
        weights = np.asarray(weights)
        weights /= weights.sum()  # 在选中的联合假设内重新归一化
        unique = sorted(set(codes))
        channel = np.full((len(codes), len(unique)), 0.08 / max(1, len(unique)))  # 0.08 均匀混淆
        for i, code in enumerate(codes):
            channel[i, unique.index(code)] += 0.92  # 0.92 自转移
        outcome = weights.dot(channel)  # 边缘观测分布
        mutual = entropy(outcome) - sum((w * entropy(row) for (w, row) in zip(weights, channel)))  # 互信息
        return (max(0.0, mutual), float(sum(pose_gain)), float(len(unique)))

    def sweep_metrics(self, command):
        """预测扫掠自由空间的信息增益与新颖度（等价 v5 _sweep_SweptAssemblyPolicy.sweep_metrics）。"""
        key = command['pose'].tobytes()
        if key in self.sweep_cache:
            return self.sweep_cache[key]  # 同一轮同一位姿只预测一次
        tool = transform(probe_samples(command['kind'], command['female']), command['pose'])
        heights = np.linspace(70.0, 0.0, 36)  # 从上方 70mm 向下建立扫掠预测高度层
        cloud = (tool[None, :, :] + heights[:, None, None] * np.array([0.0, 0.0, 1.0])).reshape(-1, 3)
        maps = self.belief.maps[:3] or [dict(items=[], weight=1.0)]
        weights = np.array([entry['weight'] for entry in maps], float)
        weights /= weights.sum()  # 只在所选前三张地图内归一化
        information = novelty = volume = pose_gain = 0.0
        codes = []
        for candidate_map, weight in zip(maps, weights):
            material = cloud[:, 2].copy()  # 公开平板初始化材料场
            for item in candidate_map['items']:
                if np.linalg.norm(item['pose'][:2] - command['pose'][:2]) >= 23.0:
                    continue
                signed = field(cloud, item['kind'], item['pose'])
                material = (
                    np.minimum(material, np.maximum(signed, -cloud[:, 2]))
                    if item['male'] else np.maximum(material, -signed)
                )
            stages = np.flatnonzero((material.reshape(len(heights), len(tool)) <= 0.0).any(axis=1))
            height = heights[max(0, int(stages[0]) - 1)] if len(stages) else 0.0  # 首次阻挡前安全高度
            (start, end) = (command['pose'].copy(), command['pose'].copy())
            start[2] += 70.0
            end[2] += height
            identifiers = swept_voxels(command, start, end)  # 预测扫掠体素
            points = VOXEL_CENTERS[identifiers]
            relevance = np.exp(-np.abs(points[:, 2]) / 5.0)  # 按距平板高度指数衰减
            unseen = ~self.belief.free_mask[identifiers]  # 尚未实测为空的体素
            information += weight * float(relevance[unseen].sum()) * np.log(2.0) / 100.0  # 扫掠熵代理
            novelty += weight * float(relevance[unseen].sum()) / max(1.0, float(relevance.sum()))  # 新空间比例
            volume += weight * float(relevance.sum()) * VOXEL_SIZE**3  # 加权体积
            codes.append(int(round(height / 2.0)))  # 停止高度编码
            for item in candidate_map['items']:
                if item.get('assembled') or not len(points):
                    continue
                if np.linalg.norm(item['pose'][:2] - command['target_xy']) > 18.0:
                    continue
                signed = field(points, item['kind'], item['pose'])
                near = unseen & (np.abs(signed) < 3.0)  # 未观测且距预测表面 <3mm 的体素
                uncertainty = min(3.0, np.trace(item['covariance'][:3, :3]) + 20.0 * orientation_variance(item))
                pose_gain += weight * uncertainty * float(relevance[near].sum()) / 10.0
        probability = [  # 停止高度按 2mm 编码后合并地图权重
            sum((weight for (code, weight) in zip(codes, weights) if code == unique))
            for unique in sorted(set(codes))
        ]
        result = dict(
            sweep_ig=float(information), sweep_novelty=float(novelty),
            predicted_sweep_volume=float(volume), contact_mi=entropy(probability),
            pose_gain=float(pose_gain), predicted_distinct=float(len(probability)),
        )
        self.sweep_cache[key] = result
        return result

    def explore_information(self, command):
        """评估给定候选命令的探索信息增益（接触互信息 + 位姿 + 扫掠信息/新颖度）。"""
        metrics = self.sweep_metrics(command) if self.use_sweep else {}
        if self.use_sweep:
            (mi, pose, distinct) = (metrics['contact_mi'], metrics['pose_gain'], metrics['predicted_distinct'])
        else:
            (mi, pose, distinct) = self.information(command)
        return dict(
            mi=mi, pose=pose, distinct=distinct,
            sweep_ig=metrics.get('sweep_ig', 0.0),
            sweep_novelty=metrics.get('sweep_novelty', 0.0),
        )

    # 兼容原始拼写别名
    explore_informantion = explore_information

    # ---- 探索候选 ---- #
    def _base_next(self, step):
        """等价 v5 _geometry_Policy.next（method='information_gain'，command_at 替换为 held_command）。"""
        belief = self.belief
        groups = contact_groups(belief.points)  # 基础接触聚类
        groups = [g for g in groups if len(g)]
        history = np.array([c.get('target_xy', c['pose'][:2]) for c in self.actions]).reshape(-1, 2)
        distance = (np.full(len(self.grid), 50.0) if not len(history)
                    else cKDTree(history).query(self.grid[:, :2])[0])
        uncovered = distance.copy()  # 以距历史位置距离作为未覆盖分数
        for group in groups:
            center = belief.points[group].mean(axis=0)
            uncovered[np.linalg.norm(self.grid[:, :2] - center[:2], axis=1) < 11.0] *= 0.05  # 已有簇邻域降权
        global_point = self.grid[int(np.argmax(uncovered))]  # 覆盖分数最高位置
        coverage = not groups or (len(groups) < 8 and step % 3 == 0)
        if groups and len(groups) < 8:  # 尚缺对象时检查局部访问配额
            local_visits = [
                sum((np.linalg.norm(c.get('target_xy', c['pose'][:2]) - belief.points[g, :2].mean(axis=0)) < 11.0 for c in self.actions))
                for g in groups
            ]
            if all((v >= 40 for v in local_visits)):
                coverage = True
        if coverage:
            command = self.held_command(global_point, step, self.start_kind, 0)
            record = dict(mi=0.0, pose=0.0, novelty=float(np.max(uncovered) / 12.0),
                          score=float(np.max(uncovered)), distinct=0.0, coverage=True)
        else:
            priorities = []  # 局部阶段：比较簇优先级，只为所选簇生成候选
            for group in groups:
                center = belief.points[group].mean(axis=0)
                track_index = (int(np.argmin([np.linalg.norm(t['center'] - center) for t in belief.tracks]))
                               if belief.tracks else -1)
                track = belief.tracks[track_index] if track_index >= 0 else None
                visit = sum((np.linalg.norm(c.get('target_xy', c['pose'][:2]) - center[:2]) < 11.0 for c in self.actions))
                priority = 40.0 / (len(group) + 2.0) + 2.0 / np.sqrt(visit + 1.0) + 2.0
                if track is not None and np.linalg.norm(track['center'] - center) < 8.0:
                    estimate = next((e for e in belief.estimates if e['track'] == track_index), None)
                    if estimate is not None:  # 用位姿方差和拟合残差修正优先级
                        pv = np.trace(estimate['covariance'][:3, :3]) + 20.0 * orientation_variance(estimate)
                        priority += min(2.0, pv) - 2.0 + min(2.0, estimate['cost'] * 20.0)
                        if estimate.get('confirmed', False) and len(group) >= 18:
                            priority *= 0.04
                priorities.append(priority)
            group = groups[int(np.argmax(priorities))]
            cloud = belief.points[group]
            center = cloud.mean(axis=0)
            center[:2] = (np.max(cloud[:, :2], axis=0) + np.min(cloud[:, :2], axis=0)) * 0.5  # 投影包围盒中点
            visit = sum((np.linalg.norm(c.get('target_xy', c['pose'][:2]) - center[:2]) < 11.0 for c in self.actions))
            points = []
            extent = float(np.clip(np.max(np.ptp(cloud[:, :2], axis=0)) * 0.5 + 1.0, 2.5, 7.0))
            for j in range(18):  # 生成 18 个局部候选位置
                angle = (visit + j) * 2.399963
                radius = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25][(visit + j) % 6] * extent
                points.append(center + np.array([radius * np.cos(angle), radius * np.sin(angle), 0.0]))
            points = np.asarray(points)
            points[:, :2] = np.clip(points[:, :2], [1.0, 1.0], [119.0, 79.0])
            novelty = (np.ones(len(points)) if not len(history)
                       else np.clip(cKDTree(history).query(points[:, :2])[0] / 2.0, 0.0, 1.0))
            records, commands = [], []
            for j, point in enumerate(points):
                trial = self.held_command(point, step, self.start_kind, (visit + j) % 5)
                (mi, pose, distinct) = self.information(trial)  # 扫掠信息
                score = mi + 0.1 * pose + 0.5 * novelty[j]
                records.append(dict(mi=mi, pose=pose, novelty=float(novelty[j]), score=float(score), distinct=distinct, coverage=False))
                commands.append(trial)
            index = int(np.argmax([r['score'] for r in records]))
            command = commands[index]
            record = records[index]
        self.decisions.append(record)
        self.actions.append(command)
        return command

    def _swept_exploration_candidate(self):
        """等价 v5 _sweep_SweptAssemblyPolicy.exploration_candidate。"""
        self.sweep_cache = {}
        groups = self.belief.groups(self.belief.points)
        history = np.array([entry.get('target_xy', entry['pose'][:2]) for entry in self.actions]).reshape(-1, 2)
        coverage = not groups or (len(groups) < 8 and self.action_steps % 3 == 0)
        if groups and len(groups) < 8:
            visits = [
                sum((np.linalg.norm(entry.get('target_xy', entry['pose'][:2]) - self.belief.points[group, :2].mean(axis=0)) < 11.0 for entry in self.actions))
                for group in groups
            ]
            coverage = coverage or all((value >= 40 for value in visits))
        if coverage:
            command = self._base_next(self.action_steps)  # 基础覆盖选点
            choices = [  # 再按扫掠信息从 3 个朝向里选最优
                self.oriented_command(command['target_xy'], index)
                for index in [0, 1 + self.action_steps % 8, 9 + 1 + self.action_steps % 8]
            ]
            command = max(choices, key=lambda candidate: self.sweep_metrics(candidate)['sweep_ig'])
            self.actions[-1] = command
            metrics = self.sweep_metrics(command)
            self.decisions[-1].update(metrics)
            return command
        priorities = []
        for group in groups:
            center = self.belief.points[group].mean(axis=0)
            visit = sum((np.linalg.norm(entry.get('target_xy', entry['pose'][:2]) - center[:2]) < 11.0 for entry in self.actions))
            priority = 40.0 / (len(group) + 2.0) + 2.0 / np.sqrt(visit + 1.0) + 2.0
            if self.belief.tracks:
                track_index = int(np.argmin([np.linalg.norm(track['center'] - center) for track in self.belief.tracks]))
                track = self.belief.tracks[track_index]
                estimate = next((entry for entry in self.belief.estimates if entry['track'] == track_index), None)
                if np.linalg.norm(track['center'] - center) < 8.0 and estimate is not None:
                    variance = np.trace(estimate['covariance'][:3, :3]) + 20.0 * orientation_variance(estimate)
                    priority += min(2.0, variance) - 2.0 + min(2.0, estimate['cost'] * 20.0)
                    if estimate.get('confirmed', False) and len(group) >= 18:
                        priority *= 0.04
            priorities.append(priority)
        cloud = self.belief.points[groups[int(np.argmax(priorities))]]
        center = cloud.mean(axis=0)
        center[:2] = (cloud[:, :2].max(axis=0) + cloud[:, :2].min(axis=0)) * 0.5
        visit = sum((np.linalg.norm(entry.get('target_xy', entry['pose'][:2]) - center[:2]) < 11.0 for entry in self.actions))
        extent = float(np.clip(np.ptp(cloud[:, :2], axis=0).max() * 0.5 + 1.0, 2.5, 7.0))
        (commands, records) = ([], [])
        for index in range(18):  # 18 个位置 × 3 个朝向
            angle = (visit + index) * 2.399963
            radius = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25][(visit + index) % 6] * extent
            point = center + np.array([radius * np.cos(angle), radius * np.sin(angle), 0.0])
            point[:2] = np.clip(point[:2], [1.0, 1.0], [119.0, 79.0])
            command = self.held_command(point, self.action_steps, self.start_kind, (visit + index) % 5)
            choices = [
                command,
                self.oriented_command(point, 1 + (visit + index) % 8),
                self.oriented_command(point, 10 + (visit + index) % 8),
            ]
            command = max(  # 按扫掠信息 + 位姿收益选朝向
                choices,
                key=lambda candidate: self.sweep_metrics(candidate)['sweep_ig'] + 0.1 * self.sweep_metrics(candidate)['pose_gain'],
            )
            spatial_novelty = float(np.clip(cKDTree(history).query(point[:2])[0] / 2.0, 0.0, 1.0)) if len(history) else 1.0
            (mi, pose, distinct) = self.information(command)
            metrics = self.sweep_metrics(command)
            score = (
                mi + 0.1 * pose + 0.5 * spatial_novelty
                + SWEEP_INFO_WEIGHT * metrics['sweep_ig'] + SWEEP_NOVELTY_WEIGHT * metrics['sweep_novelty']
            )
            commands.append(command)
            records.append(dict(
                mi=mi, pose=pose, distinct=distinct, novelty=spatial_novelty,
                score=float(score), coverage=False, **metrics,
            ))
        selected = int(np.argmax([record['score'] for record in records]))
        self.actions.append(commands[selected])
        self.decisions.append(records[selected])
        return commands[selected]

    def exploration_candidate(self):
        """等价 v5 GeometryPolicy.exploration_candidate（tool_independent_depth 配置）。"""
        # 独立覆盖配置：每 3 个总动作做一次独立全域覆盖。
        if (self.geometry_config.get('independent_coverage') and self.name in ASSEMBLY_METHODS
                and (self.action_steps % 3 == 0)):
            return self.independent_coverage_candidate()
        if not self.assembly_geometry_enabled or not self.geometry_config['focus']:
            command = self._swept_exploration_candidate()
            discovery = self.geometry_config.get('discovery')
            if discovery == 'recovery':  # 恢复配置：同工具阶段 ≥96 步后每 9 个动作允许覆盖姿态变化
                stage_age = 0
                for action in reversed(self.actions[:-1]):
                    if action['kind'] != self.current_kind:
                        break
                    stage_age += 1
                discovery = stage_age >= 96 and self.action_steps % 9 == 0
            if (self.assembly_geometry_enabled and discovery and self.decisions
                    and self.decisions[-1].get('coverage')):
                serial = self.action_steps
                command = self.oriented_command(command['target_xy'], 1 + serial % 8)
                matrix = rotation([0.0, 0.0, serial * 2.399963 % (2.0 * np.pi)]).dot(rotation(command['pose'][3:]))
                command['pose'][3:] = Rotation.from_matrix(matrix).as_rotvec()
                vertices = np.vstack([piece['vertices'] for piece in probe_cells(command['kind'], command['female'])])
                rotated = vertices.dot(matrix.T)
                support = rotated[rotated[:, 2] <= rotated[:, 2].min() + 1e-06].mean(axis=0)
                command['pose'][:2] = command['target_xy'] - support[:2]  # 补偿旋转后支撑点偏移
                command['global_pose_variant'] = True
                self.actions[-1] = command
                if self.use_sweep:
                    self.decisions[-1].update(self.sweep_metrics(command))
            if (self.geometry_config.get('neutral_coverage') and self.decisions
                    and self.decisions[-1].get('coverage') and (self.action_steps % 6 == 0)):
                command = self.oriented_command(command['target_xy'], 0)  # 中性姿态覆盖
                self.actions[-1] = command
                if self.use_sweep:
                    self.decisions[-1].update(self.sweep_metrics(command))
            return command
        return self._swept_exploration_candidate()

    def independent_coverage_candidate(self):
        """按与工具无关的目标访问记录选择全域覆盖位置。"""
        history = np.asarray([action['target_xy'] for action in self.actions if action.get('independent_coverage')]).reshape(-1, 2)
        distance = cKDTree(history).query(self.search_grid)[0] if len(history) else np.full(len(self.search_grid), 50.0)
        for group in self.belief.groups(self.belief.points):
            center = self.belief.points[group, :2].mean(axis=0)
            distance[np.linalg.norm(self.search_grid - center, axis=1) < 11.0] *= 0.05  # 已有接触邻域降权
        point = self.search_grid[int(np.argmax(distance))]
        command = self.oriented_command(point, 0)  # 当前固定工具、中性姿态
        command['independent_coverage'] = True
        self.sweep_cache = {}
        record = dict(
            mi=0.0, pose=0.0, novelty=float(distance.max() / 12.0), score=0.7,
            distinct=0.0, coverage=True, independent_coverage=True,
        )
        if self.use_sweep:
            record.update(self.sweep_metrics(command))
        self.actions.append(command)
        self.decisions.append(record)
        return command

    # ---- 装配候选与信息 ---- #
    def local_evidence_count(self, pose):
        """统计目标邻域的已测接触证据数量。"""
        return int(np.sum(np.linalg.norm(self.belief.points[:, :2] - pose[:2], axis=1) < 13.0))

    def attempts(self):
        """生成当前工具的可尝试装配候选（地图位姿 + 圆柱轴向深度候选）。"""
        kind = self.current_kind
        if kind is None:
            return []
        result = []
        for m in self.belief.maps:
            for item in m['items']:
                if item['kind'] != kind or item.get('assembled') or item['points'] < 5:
                    continue
                if bool(item['male']) != self.inventory[kind]:
                    continue  # 不允许临时把公头变成母头
                command = dict(
                    mode='assembly', kind=kind, female=self.inventory[kind],
                    pose=item['pose'].copy(), target_xy=item['pose'][:2].copy(),
                )
                local_count = self.local_evidence_count(command['pose'])
                repeated = any(  # 抑制没有新证据的重复失败
                    (
                        c['kind'] == kind and c['female'] == command['female']
                        and (pose_error(command['pose'], c['pose'], kind)[0] < 0.15)
                        and (pose_error(command['pose'], c['pose'], kind)[1] < 0.5)
                        and (local_count < count + 3)
                        for (c, count) in self.failed[-64:]
                    )
                )
                duplicate = any(  # 相同位姿只保留一次
                    (pose_error(command['pose'], c['pose'], kind)[0] < 0.05 and pose_error(command['pose'], c['pose'], kind)[1] < 0.2)
                    for c in result
                )
                if not repeated and (not duplicate):
                    result.append(command)
        # 圆柱轴向深度候选（tool_independent_depth 的 cylinder_depth）。
        if (self.geometry_config.get('terminal_depth') or self.geometry_config.get('cylinder_depth')) and self.current_kind == 0:
            for candidate_map in self.belief.maps:
                for item in candidate_map['items']:
                    if item['kind'] != 0 or item.get('assembled') or item['male'] != self.inventory[0]:
                        continue
                    alternatives = self.terminal_hypotheses(item)
                    if alternatives is None:
                        continue
                    (hypotheses, masses) = alternatives
                    for hypothesis in hypotheses:
                        pose = hypothesis['pose']
                        if any((pose_error(pose, command['pose'], 0)[0] < 0.2 and pose_error(pose, command['pose'], 0)[1] < 0.5) for command in result):
                            continue
                        if any((command['kind'] == 0 and pose_error(pose, command['pose'], 0)[0] < 0.2 and pose_error(pose, command['pose'], 0)[1] < 0.5) for (command, count) in self.failed):
                            continue
                        result.append(dict(mode='assembly', kind=0, female=self.inventory[0], pose=pose.copy(), target_xy=pose[:2].copy()))
        return result

    def terminal_hypotheses(self, item):
        """构造圆柱轴向深度候选及失败反馈权重。"""
        anytime = self.geometry_config.get('cylinder_depth')
        if (
            not (self.geometry_config.get('terminal_depth') or anytime)
            or self.current_kind != 0 or item['kind'] != 0
            or (not anytime and len(self.belief.completed) != 7)
        ):
            return None
        track = item.get('track', -1)
        if not 0 <= track < len(self.belief.tracks):
            return None
        points = self.belief.points[self.belief.tracks[track]['indices']]
        if len(points) < 12:
            return None
        free = self.belief.local_free(points, item['male'])
        (hypotheses, costs) = ([], [])
        for depth in [0.0, -1.5, 1.5, -3.0, 3.0, -4.5, 4.5, -6.0, 6.0, -7.5, 7.5]:  # 沿局部轴平移测试深度
            pose = item['pose'].copy()
            pose[:3] += depth * rotation(pose[3:])[:, 2]
            if np.any(pose[:3] < [0.0, 0.0, -18.0]) or np.any(pose[:3] > [120.0, 80.0, 18.0]):
                continue
            residual = float(np.mean(field(points, 0, pose) ** 2))
            if len(free):
                signed = field(free, 0, pose)
                residual += 4.0 * float(np.mean(np.maximum(-signed if item['male'] else signed, 0.0) ** 2))
            hypotheses.append(dict(item, pose=pose))
            costs.append(residual)
        costs = np.asarray(costs)
        keep = costs <= costs.min() + 0.025  # 只保留与接触和自由证据近似同样吻合的深度
        hypotheses = [entry for (entry, valid) in zip(hypotheses, keep) if valid]
        log_mass = -costs[keep] / 0.01
        for i, hypothesis in enumerate(hypotheses):
            for command, success in self.belief.feedback:
                if (not success and command['kind'] == 0
                        and (spiral_hit(command, hypothesis, command.get('spiral_path')) is not None)):
                    log_mass[i] -= 6.0  # 被已失败螺旋命中的深度假设降权
        return (hypotheses, softmax(log_mass))

    def assembly_information(self, command):
        """估计装配二值反馈的信息增益与收益（等价 v5 _sweep_AssemblyPolicy.assembly_information + 深度候选）。"""
        (probabilities, weights) = ([], [])
        poses = spiral_poses(command)
        for candidate_map in self.belief.maps:
            item = next((entry for entry in candidate_map['items'] if entry['kind'] == command['kind']), None)
            probability = 0.0
            if item is not None and command['female'] == bool(item['male']):
                covariance = 0.5 * (item['covariance'] + item['covariance'].T)
                (values, vectors) = np.linalg.eigh(covariance)
                offsets = vectors * np.sqrt(np.maximum(values, 0.0) * 8.0)  # 确定性协方差采样
                hypotheses = [item['pose']] + [item['pose'] + sign * offsets[:, axis] for axis in range(6) for sign in [-1.0, 1.0]]
                masses = np.array([0.25] + [0.0625] * 12)  # 中心权重 1/4，侧点各 1/16
                outcomes = []
                for sample_index, pose in enumerate(hypotheses):
                    hypothesis = dict(item, pose=pose)
                    if self.use_sweep:  # 用自由空间违约对样本降权
                        free = self.belief.local_free(item['pose'][None, :3], item['male'])
                        if len(free):
                            signed = field(free, item['kind'], pose)
                            violation = np.maximum(-signed if item['male'] else signed, 0.0)
                            masses[sample_index] *= np.exp(-min(40.0, float(np.mean(violation**2)) / 0.01))
                    for failed, observed_count in self.failed[-32:]:  # 与失败矛盾则降权
                        if (failed['kind'] == command['kind']
                                and spiral_hit(failed, hypothesis, failed.get('spiral_path')) is not None):
                            masses[sample_index] *= np.exp(-4.0)
                    outcomes.append(spiral_hit(command, hypothesis, poses) is not None)  # 预测整条螺旋是否命中
                masses /= masses.sum()
                probability = float(masses.dot(outcomes))  # 对局部位姿不确定性边缘化
                probability *= min(1.0, item['points'] / 12.0) * np.exp(-min(10.0, item['cost'] / 0.1))
            probabilities.append(float(np.clip(probability, 0.0, 1.0)))
            weights.append(candidate_map['weight'])
        weights = np.asarray(weights, float)
        if not len(weights):
            return (0.0, 0.0)
        weights /= weights.sum()
        probability = float(weights.dot(probabilities))

        def binary_entropy(value):
            return entropy([value, 1.0 - value])  # Bernoulli 熵（nat）

        information = max(
            0.0,
            binary_entropy(probability)
            - sum((weight * binary_entropy(value) for (weight, value) in zip(weights, probabilities))),
        )
        # 圆柱深度候选信息（cylinder_depth）。
        if (self.geometry_config.get('terminal_depth') or self.geometry_config.get('cylinder_depth')) and command['kind'] == 0:
            (probabilities, weights) = ([], [])
            for candidate_map in self.belief.maps:
                item = next((entry for entry in candidate_map['items'] if entry['kind'] == 0), None)
                alternatives = self.terminal_hypotheses(item) if item is not None else None
                if alternatives is None:
                    continue
                (hypotheses, masses) = alternatives
                path = spiral_poses(command)
                probabilities.append(sum((mass for (hypothesis, mass) in zip(hypotheses, masses) if spiral_hit(command, hypothesis, path) is not None)))
                weights.append(candidate_map['weight'])
            if weights:
                weights = np.asarray(weights) / np.sum(weights)
                probability = float(weights.dot(probabilities))
                information = max(
                    0.0,
                    binary_entropy(probability)
                    - sum((weight * binary_entropy(value) for (weight, value) in zip(weights, probabilities))),
                )
        return (probability, information)

    # ---- 主仲裁 ---- #
    def next(self, step):
        """选择下一次探索或装配动作：比较探索效用与装配效用，取更大者。"""
        if self.current_kind is None:
            raise RuntimeError('All objects already assembled')
        self.belief.current_kind = self.current_kind  # 供重拟合层读取当前工具
        assert step == self.action_steps
        attempts = self.attempts()
        record = None
        old_count = len(self.actions)
        old_decisions = len(self.decisions)
        exploration = self.exploration_candidate()  # 先产生探索候选
        self.actions.pop()  # 撤销未执行候选，防止装配替代探索后留下虚假访问
        if len(self.decisions) > old_decisions:
            record = self.decisions.pop()  # 暂存探索评分
        assert len(self.actions) == old_count
        command = dict(exploration, mode='explore', held_kind=self.current_kind)
        raw_score = float(record['score']) if record and (not record.get('coverage')) else 0.7  # 覆盖分支用固定调度效用
        best = 1.0 - np.exp(-max(0.0, raw_score))  # 把探索评分压缩到零到一效用尺度
        self.last_decision = dict(
            mode='explore', probability=0.0, binary_mi=0.0, utility=best,
            source='exploration', exploration_utility=best,
        )
        best_assembly = 0.0
        for trial in attempts:  # 比较每个装配候选的效用
            (probability, information) = self.assembly_information(trial)
            utility = ASSEMBLY_REWARD * probability + information  # 装配效用 = 期望成功奖励 + 二值信息
            best_assembly = max(best_assembly, utility)
            if utility > best:
                (command, best) = (trial, utility)
                self.last_decision = dict(
                    mode='assembly', probability=probability, binary_mi=information,
                    utility=utility, source='task_information_gain',
                    exploration_utility=1.0 - np.exp(-max(0.0, raw_score)),
                )
        self.last_decision.update(assembly_utility=best_assembly, assembly_candidates=len(attempts))
        if command['mode'] == 'assembly':
            self.last_attempt = step
        else:
            self.exploration_steps += 1
            if record is not None:
                self.decisions.append(record)  # 只保留最终执行的探索评分
        self.actions.append(command)
        self.action_steps += 1  # 探索和装配共用同一预算时钟
        self.assembly_decisions.append(dict(self.last_decision, step=step + 1, held=self.current_kind))
        return command

    def feedback_result(self, command, success):
        """在装配反馈后更新策略时钟与尝试记录。"""
        if not success:
            self.failed.append((dict(command, pose=command['pose'].copy()), self.local_evidence_count(command['pose'])))
        self.belief.accept_feedback(command, success)


def tool_exploration_scores(inventory):
    """用已知工具几何的前端截面与轴向跨度计算探索排序。"""
    records = []
    for kind in range(8):
        female = bool(inventory[kind])
        parts = probe_cells(kind, female)
        vertices = np.vstack([part['vertices'] for part in parts])
        leading = []
        for tilt in [0.0, 0.3, -0.3, 0.6, -0.6]:  # 五个公开腕部倾角
            matrix = rotation([tilt, 0.0, 0.0])
            if kind == 1 and (not female):
                matrix = matrix.dot(rotation([np.pi, 0.0, 0.0]))  # 圆锥公头翻转后尖端先接近
            transformed = vertices.dot(matrix.T)
            plane = transformed[:, 2].min() + 2.0  # 最低点上方 2mm 的前端截面
            section = [transformed[transformed[:, 2] <= plane]]
            for part in parts:  # 逐凸片求棱边与截面交点，避免低估前端宽度
                transformed_part = part['vertices'].dot(matrix.T)
                for edge in part['edges']:
                    (first, last) = transformed_part[edge]
                    if (first[2] - plane) * (last[2] - plane) < 0.0:
                        section.append((first + (last - first) * (plane - first[2]) / (last[2] - first[2]))[None])
            near = np.vstack(section)
            leading.append(float(np.linalg.norm(np.ptp(near[:, :2], axis=0))))  # 前端平面对角线长度
        reach = float(np.ptp(vertices[:, 2]))  # 轴向跨度
        width = float(np.linalg.norm(np.ptp(vertices[:, :2], axis=0)))  # 平面包络宽度
        clearance = min(leading)  # 最小前端宽度
        score = reach / (1.0 + clearance**2)  # 覆盖优先级
        records.append(dict(kind=kind, name=NAMES[kind], female=female, leading_width=clearance,
                            reach=reach, envelope_width=width, exploration_score=float(score)))
    return sorted(records, key=lambda record: (-record['exploration_score'], record['kind']))


# ---------------------------------------------------------------------------
# 单条件运行
# ---------------------------------------------------------------------------
def _live_axes(axis, center=None):
    """统一回放视角；center 非空时显示工具局部。"""
    lower, upper = (np.array([0., 0., -18.]), np.array([WIDTH, HEIGHT, 30.]))
    if center is not None:
        lower, upper = center - [18., 18., 14.], center + [18., 18., 20.]
    axis.set(xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]),
             zlim=(lower[2], upper[2]), xlabel='x (mm)', ylabel='y (mm)', zlabel='z (mm)')
    axis.set_box_aspect(upper - lower)
    axis.view_init(elev=28, azim=-62)
    axis.tick_params(labelsize=6)
    x, y = np.meshgrid([lower[0], upper[0]], [lower[1], upper[1]])
    axis.plot_surface(x, y, np.zeros_like(x), color='#99b0b5', alpha=0.08)


def _live_shape(axis, item, color=None, clip=True):
    """按 z=0 裁剪展示表面，不给孔口增加端盖，也不修改碰撞模型。"""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    color = color or ('#247ca8' if item['male'] else '#dc8634')
    faces = []
    for part in POLY_TEMPLATES[item['kind']]:
        poly = move_poly(part, item['pose'])
        for indices in poly['faces']:
            face = poly['vertices'][indices]
            if field(face.mean(axis=0)[None], item['kind'], item['pose'])[0] < -0.015:
                continue
            if clip:
                vertices = []
                sign = 1.0 if item['male'] else -1.0
                for a, b in zip(face, np.roll(face, -1, axis=0)):
                    inside_a, inside_b = sign * a[2] >= 0., sign * b[2] >= 0.
                    if inside_a:
                        vertices.append(a)
                    if inside_a != inside_b:
                        vertices.append(a + a[2] / (a[2] - b[2]) * (b - a))
                face = np.asarray(vertices)
            if len(face) >= 3:
                faces.append(face)
    axis.add_collection3d(Poly3DCollection(
        faces, facecolors=color, edgecolors=color, linewidths=0.35, alpha=0.23))


def _live_frame(scene, belief, command, seed, step, risk, located, fig=None):
    """在同一交互窗口实时更新四视窗；关闭窗口后继续计算。"""
    os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parent / '.matplotlib'))
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Line3DCollection
    if fig is None:
        fig = plt.figure(figsize=(15, 11), dpi=75)
        fig.canvas.manager.set_window_title('Assembly exploration | seed {}'.format(seed))
        plt.show(block=False)
    elif not plt.fignum_exists(fig.number):
        return fig
    fig.clear()
    axes = [fig.add_subplot(2, 2, i, projection='3d') for i in range(1, 5)]
    for axis in axes:
        _live_axes(axis)
    for site in scene:
        _live_shape(axes[0], site)
        axes[0].text(*site['pose'][:3], str(site['kind']), fontsize=7)
    axes[0].set_title('A | Environment: blue solids +z / orange cavities -z', fontsize=10)
    axes[1].set_title('B | Executed held tool (initial state)', fontsize=10)
    if command is not None:
        pose = command['executed_pose']
        _live_axes(axes[1], pose[:3])
        for part in probe_cells(command['kind'], command['female']):
            poly = move_poly(part, pose)
            axes[1].add_collection3d(Line3DCollection(
                poly['vertices'][poly['edges']], colors='#ab831d', linewidths=0.55))
        axes[0].scatter(*pose[:3], color='#d5ad22', edgecolors='k', s=45)
        for key, color in [('spiral_path', '#a221c6'), ('rotation_path', '#008c95')]:
            path = command.get(key)
            if path is not None and len(path):
                for axis in axes[:2]:
                    axis.plot(path[:, 0], path[:, 1], path[:, 2], color=color, lw=1.5)
        axes[1].set_title('B | {} {} | {}'.format(
            NAMES[command['kind']], 'female' if command['female'] else 'male', command['mode']), fontsize=10)
    cloud = belief.points
    if len(cloud):
        axes[2].scatter(cloud[:, 0], cloud[:, 1], cloud[:, 2],
                        c=np.where(cloud[:, 2] > 0., '#247ca8', '#dc8634'), s=10, depthshade=False)
        axes[3].scatter(cloud[:, 0], cloud[:, 1], cloud[:, 2], color='#343648', s=5, depthshade=False)
    for estimate in belief.estimates:
        _live_shape(axes[3], estimate, '#229452' if estimate.get('assembled') else None)
    axes[2].set_title('C | Accumulated measured contacts (no truth shapes)', fontsize=10)
    axes[3].set_title('D | Estimated geometry (green = assembled; no truth)', fontsize=10)
    fig.suptitle('information_gain_assembly_sweep | seed {} | action {} | holes:solids = {}:{}\n'
                 'assembled {}/8 | located {}/8 | risk {:.3f} | contacts {}'.format(
                     seed, step, 8 - sum(s['male'] for s in scene), sum(s['male'] for s in scene),
                     len(belief.completed), located, risk, len(cloud)), fontsize=12)
    fig.tight_layout(rect=[0., 0.015, 1., 0.93])
    fig.canvas.draw()
    fig.canvas.flush_events()
    return fig


def run_one(seed, solid_count=8, method='information_gain_assembly_sweep', budget=800,
            progress=False, progress_every=10, visualize=True):
    """运行一个固定种子、对象个数和方法的完整实验条件，返回逐步曲线与关键指标。"""
    scene_obs = Scene_observation(seed, solid_count) ##solid_count作为凸几何个数
    scene = scene_obs.scene ##设置环境，包含几何凹凸、分布
    belief = Belief()
    inventory = {site['kind']: bool(site['male']) for site in scene}  # 公开互补库存公母属性
    policy = Policy(method, seed, belief, start_kind=1, inventory=inventory)

    (risk, located, assembled) = ([1.0], [0], [0])  # 逐步曲线（含初始步）
    uncertainty = [belief.uncertainty()]
    first = completion = None  # 首次全定位步、全部装配完成步
    attempts = failures = 0
    rotation_queries = rotation_checks = 0
    rotation_radians = rotation_translation = 0.0
    penetration = residual = 0.0
    figure = (_live_frame(scene, belief, None, seed, 0, risk[-1], located[-1])
              if visualize else None)

    for step in range(budget):
        if completion is not None:  # 全部完成后保持终态曲线，不执行额外动作
            risk.append(risk[-1])
            located.append(located[-1])
            assembled.append(assembled[-1])
            uncertainty.append(dict(uncertainty[-1]))
            continue
        command = policy.next(step)
        if command['mode'] == 'assembly':
            success = execute_assembly(scene, command)  # 执行装配宏（理想化容差确认）
            attempts += 1
            failures += int(not success)
            # 装配接近几何观测（sensors>0 且装配 IG）。
            if policy.assembly_geometry_enabled:
                (observations, audits, travel) = scene_obs.assembly_observations(
                    command, policy.geometry_config['sensors'], rotate=policy.use_sweep
                )
                belief.pending_assembly = observations
                for obs, audit in zip(observations, audits):
                    rotation_queries += obs.get('rotation_queries', 0)
                    rotation_checks += obs.get('rotation_checks', 0)
                    rotation_radians += obs.get('rotation_radians', 0.0)
                    rotation_translation += obs.get('rotation_translation', 0.0)
                    penetration = max(penetration, audit['max_penetration'])
                    residual = max(residual, audit['max_boundary_residual'])
            policy.feedback_result(command, success)
            observation = dict(points=np.empty((0, 3)), executed_pose=command['executed_pose'].copy(), blocked=False)
            u = belief.update(observation)  # 合并装配接近几何后更新
        else:
            command['collect_sweep'] = policy.use_sweep
            if policy.use_sweep:
                command['sweep_profile'] = 'balanced'
            (observation, audit) = scene_obs.query(command)  # 探索接触查询 + 扫掠 + 接触旋转
            rotation_queries += observation.get('rotation_queries', 0)
            rotation_checks += observation.get('rotation_checks', 0)
            rotation_radians += observation.get('rotation_radians', 0.0)
            rotation_translation += observation.get('rotation_translation', 0.0)
            penetration = max(penetration, audit['max_penetration'])
            residual = max(residual, audit['max_boundary_residual'])
            command['executed_pose'] = observation['executed_pose'].copy()
            for key in ['rotation_path', 'rotation_queries', 'rotation_checks',
                        'rotation_radians', 'rotation_translation', 'rotation_mode']:
                if key in observation:
                    command[key] = observation[key]
            observation['command'] = command
            u = belief.update(observation)
        evaluation = evaluate(belief, scene)  # 离线真值评价
        risk.append(u['overall'])
        uncertainty.append(u)
        located.append(evaluation['located'])
        assembled.append(len(belief.completed))
        if first is None and evaluation['complete']:  # 首次全部定位
            first = step + 1
        if len(belief.completed) == 8:  # 全部装配完成
            completion = step + 1
        if figure is not None:
            import matplotlib.pyplot as plt
            if not plt.fignum_exists(figure.number):
                figure = None
            elif (step + 1) % 5 == 0 or step + 1 == budget or completion == step + 1:
                _live_frame(scene, belief, command, seed, step + 1, risk[-1], located[-1], figure)
            else:
                figure.canvas.flush_events()
        if progress and (step + 1) % progress_every == 0:
            print(
                '  [seed={}] step={:4d}  assembled={}/8  located={}/8  attempts={}  points={}  risk={:.3f}'.format(
                    seed, step + 1, assembled[-1], located[-1], attempts, len(belief.points), u['overall']
                ),
                flush=True,
            )
    return dict(
        seed=seed, solid_count=solid_count, method=method, budget=budget,
        risk=np.array(risk), located=np.array(located), assembled=np.array(assembled),
        uncertainty=uncertainty, first=first, completion=completion,
        final_located=located[-1], assembled_count=assembled[-1],
        assembly_complete=completion is not None,
        exploration_steps=policy.exploration_steps, attempts=attempts, failures=failures,
        retained_points=len(belief.points), max_penetration=penetration,
        max_boundary_residual=residual, material_checks=scene_obs.material_checks,
        rotation_queries=rotation_queries, rotation_checks=rotation_checks,
        rotation_radians=rotation_radians, rotation_translation=rotation_translation,
        policy=policy, belief=belief,
    )


# ---------------------------------------------------------------------------
# 主程序
# ---------------------------------------------------------------------------
def main():
    """解析命令行参数，运行多个种子并打印探索过程与汇总指标。"""
    parser = argparse.ArgumentParser(description='current_IG_assembly_sweep')
    parser.add_argument('--seeds', type=int, default=10, help='场景种子个数（默认 10）')
    parser.add_argument('--solid-count', type=int, default=0, help='场景几何个体个数（默认 8）')
    parser.add_argument('--budget', type=int, default=800, help='每步动作预算（默认 800）')
    parser.add_argument('--seed-start', type=int, default=0, help='种子起始编号')
    parser.add_argument('--no-display', action='store_true', help='关闭实时窗口，仅运行计算')
    args = parser.parse_args()

    seeds = list(range(args.seed_start, args.seed_start + args.seeds))
    print('=== current_IG_assembly_sweep ===')
    print('seeds={} solid_count={} budget={}'.format(seeds, args.solid_count, args.budget))
    rows = []
    for seed in seeds:
        print('\n--- seed {} ---'.format(seed))
        row = run_one(seed, solid_count=args.solid_count, budget=args.budget,
                      progress=True, progress_every=10, visualize=not args.no_display)
        rows.append(row)
        # 单个种子结束：打印装配成功、末步全定位数、首次截断步数、完成步数。
        print(
            'seed={}: 装配成功={}  末步MAP全定位数={}/8  首次MAP截断步数={}  完成MAP阶段步数={}'.format(
                seed,
                '是' if row['assembly_complete'] else '否',
                row['final_located'],
                row['first'] if row['first'] is not None else args.budget,
                row['completion'] if row['completion'] is not None else args.budget,
            )
        )
    # 汇总统计。
    successes = sum((1 for r in rows if r['assembly_complete']))
    mean_located = float(np.mean([r['final_located'] for r in rows]))
    firsts = [r['first'] if r['first'] is not None else args.budget for r in rows]
    completions = [r['completion'] if r['completion'] is not None else args.budget for r in rows]
    print('\n=== 汇总 ===')
    print('装配成功率: {}/{} = {:.1f}%'.format(successes, len(rows), 100.0 * successes / len(rows)))
    print('平均末步MAP全定位数: {:.2f}/8'.format(mean_located))
    print('平均首次MAP截断步数: {:.1f}'.format(float(np.mean(firsts))))
    print('平均完成MAP阶段步数: {:.1f}'.format(float(np.mean(completions))))
    if not args.no_display:
        import matplotlib.pyplot as plt
        plt.show(block=True)


if __name__ == '__main__':
    main()
