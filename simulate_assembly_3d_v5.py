# -*- coding: utf-8 -*-  # 中文注释使用 UTF-8 编码。
# v5 独立实现：几何、扫掠、重拟合与当前策略均直接定义在本文件中。
# _geometry_、_sweep_、_refit_ 是内部名称前缀，用于保持原先各模块的全局名称隔离。
# 前缀不改变算法；同名类的继承顺序、导入时初始化以及运行时替换和恢复顺序保持一致。
# 几何尺寸、工具公母、探索参数、装配容差、种子规则和动作预算沿用原配置。
# 阶段内固定工具的几何形状和公母属性，只在装配成功后切换下一件。
# 注释说明证据来源、决策依据和状态约束；报告正文与语法结构不再逐行复述。
# 单文件源码指纹按数值区语法树计算；纯注释和排版变动不改变续跑指纹。
# 参考检查点迁移使用独立源码证书；临时检查点仍保留原有条件和结果核验。
(
    'V5: measured geometry during assembly; frozen v4 remains the paired reference.\n'
    '\n'
    'Assembly tolerance confirmation is still the original idealized macro. Additional\n'
    'geometry comes ONLY from collision-limited approach/retract motions, never from\n'
    'the tolerance oracle or by sampling a potentially penetrating mating pose.\n'
)
_geometry_MODULE_DOC = (  # 保存本层说明文本，供命令行或报告读取。
    '三维无分组接触探索：单文件几何、接触、动态匹配、四策略、实验和报告。\n'
    '\n'
    '只将图表写入results目录；全部逐步记录在内存中使用并随进程释放。\n'
    '依赖numpy、scipy、matplotlib和Pillow，兼容本项目Python 3.7环境。\n'
)
import os as _geometry_os  # 导入操作系统环境接口。

for _geometry__variable in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:  # 在导入数值库前依次设置三个常见并行线程环境变量。
    _geometry_os.environ[_geometry__variable] = '1'  # 把底层数学库线程数限制为1，避免多进程实验时线程过度竞争。
import argparse as _geometry_argparse  # 导入命令行参数解析工具。
import hashlib as _geometry_hashlib  # 导入源码哈希核对工具。
import itertools as _geometry_itertools  # 导入组合、笛卡尔积与枚举工具。
import math as _geometry_math  # 导入标准数学工具。
import time as _geometry_time  # 导入高精度计时工具。
from pathlib import Path as _geometry_Path  # 导入跨平台路径操作类型。
from concurrent.futures import (  # 导入进程池并行执行器、按完成顺序收集任务的接口。
    ProcessPoolExecutor as _geometry_ProcessPoolExecutor,
    as_completed as _geometry_as_completed,
)
import numpy as _geometry_np  # 导入数组和线性代数工具。
from scipy.optimize import (  # 导入带边界的非线性最小二乘求解器、库存一对一匹配的匈牙利求解器。
    least_squares as _geometry_least_squares,
    linear_sum_assignment as _geometry_linear_sum_assignment,
)
from scipy.spatial import cKDTree as _geometry_cKDTree, ConvexHull as _geometry_ConvexHull  # 导入点云近邻查询结构、凸包构建工具。
from scipy.spatial.qhull import QhullError as _geometry_QhullError  # 导入凸包数值异常类型。
from scipy.ndimage import map_coordinates as _geometry_map_coordinates  # 导入体素场插值接口。
import matplotlib as _geometry_matplotlib  # 导入离线绘图后端。

_geometry_matplotlib.use('Agg')  # 使用无需显示窗口的离线绘图后端。
import matplotlib.pyplot as _geometry_plt  # 导入图形与坐标轴操作接口。
from mpl_toolkits.mplot3d import Axes3D as _geometry_Axes3D  # 注册旧版matplotlib的三维坐标系。
from PIL import Image as _geometry_Image  # 导入GIF编码与图像校验接口。
from numba import njit as _geometry_njit  # 导入数值循环即时编译装饰器。
from mpl_toolkits.mplot3d.art3d import (  # 导入三维面片集合类型、三维棱线集合类型。
    Poly3DCollection as _geometry_Poly3DCollection,
    Line3DCollection as _geometry_Line3DCollection,
)

_geometry_METHODS = ['random', 'raster', 'frontier', 'information_gain']  # 四种基础探索策略的执行与绘图顺序；扩展方法在扫掠层接入。
_geometry_COLORS = dict(zip(_geometry_METHODS, ['#8b93a2', '#d49a35', '#4480bd', '#b33d57']))  # 为基础策略分配固定图色，使各比例结果可对照。
_geometry_NAMES = [  # 八类已知库存模板的编号顺序，几何、拟合和工具切换共用该编号。
    'cylinder',
    'cone',
    'sphere',
    'cylinder_sphere',
    'cylinder_cone',
    'sphere_cone',
    'two_cylinders',
    'triple_union',
]
(_geometry_WIDTH, _geometry_HEIGHT) = (120.0, 80.0)  # 公开探索区域为120×80毫米；策略不获知区域内的真实物体位置。
_geometry_NOISE = 0.0  # 接触坐标保持无噪声实验前提。
_geometry_CONTACT_EPS = 2e-07  # 2e-7毫米仅作连续接触的浮点容差，不放宽装配定位标准。
_geometry_GEOMETRY_VERSION = 'convex-csg-ccd-v3-rim-free-space'

# 几何与碰撞后端：已知模板、实体材料、连续首次接触及真实边界观测。
def _geometry_rotation(vector):  # 用Rodrigues公式把三维旋转向量转换成旋转矩阵。
    """Rodrigues公式；三维旋转向量不依赖新版scipy Rotation接口。"""
    vector = _geometry_np.asarray(vector, float)  # 将输入转为浮点旋转向量，保证后续线性代数类型一致。
    angle = _geometry_np.linalg.norm(vector)  # 向量模长即旋转角，单位弧度。
    (x, y, z) = vector / max(angle, 1e-15)  # 归一化得到旋转轴三个分量，并防止零角度时除零。
    skew = _geometry_np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])  # 构造旋转轴对应的叉积反对称矩阵。
    return (  # 按单位阵加正弦项和余弦项组合Rodrigues旋转矩阵。
        _geometry_np.eye(3)
        + _geometry_np.sin(angle) * skew
        + (1.0 - _geometry_np.cos(angle)) * skew.dot(skew)
    )


def _geometry_transform(points, pose):  # 把局部点集按六维位姿变换到世界坐标系。
    return _geometry_np.asarray(points).dot(_geometry_rotation(pose[3:]).T) + pose[:3]  # 点采用行向量：先右乘旋转矩阵转置，再加平移。


def _geometry_primitive(kind, radius, halfheight=0.0, center=(0.0, 0.0, 0.0), rv=(0.0, 0.0, 0.0)):  # 单个解析几何基元的封装，包含种类、尺寸、中心和朝向。
    return dict(
        kind=kind,
        radius=float(radius),
        halfheight=float(halfheight),
        center=_geometry_np.asarray(center, float),
        matrix=_geometry_rotation(rv),
    )


def _geometry_templates():  # 定义原有八类库存形状及组合关系。
    """八个已知库存模板；组合体是实体并集，不能把内部相交面当作接触面。"""
    return [
        [_geometry_primitive('cylinder', 6.0, 7.5)],
        [_geometry_primitive('cone', 8.0, 8.5)],
        [_geometry_primitive('sphere', 7.0)],
        [
            _geometry_primitive('cylinder', 4.8, 7.0),
            _geometry_primitive('sphere', 4.0, center=(5.0, 0.0, 3.0)),
        ],
        [
            _geometry_primitive('cylinder', 4.7, 7.0),
            _geometry_primitive('cone', 4.5, 6.0, (0.0, 4.0, 3.0)),
        ],
        [_geometry_primitive('sphere', 5.3), _geometry_primitive('cone', 4.8, 7.0, (4.0, 0.0, 2.0))],
        [
            _geometry_primitive('cylinder', 4.0, 7.0, (-3.0, 0.0, 0.0)),
            _geometry_primitive('cylinder', 3.0, 5.0, (3.0, 3.0, 3.0), (0.6, 0.0, 0.0)),
        ],
        [
            _geometry_primitive('cylinder', 4.2, 7.0),
            _geometry_primitive('cone', 4.8, 5.0, (4.0, 0.0, 3.0)),
            _geometry_primitive('sphere', 3.6, center=(-2.0, 4.0, 4.0)),
        ],
    ]


_geometry_TEMPLATES = _geometry_templates() ##当前吧8种场景几何定义


def _geometry_primitive_field(points, part):  # 计算空间点相对于球、封闭圆柱或封闭圆锥的有符号距离。
    """球、封闭圆柱、封闭圆锥的有符号距离，负值表示实体内部，单位mm。"""
    points = (_geometry_np.asarray(points) - part['center']).dot(part['matrix'])  # 把查询点逆变换到当前基元的局部坐标系。
    (radius, halfheight) = (part['radius'], part['halfheight'])
    if part['kind'] == 'sphere':  # 球体使用中心径向距离计算隐式场。
        return _geometry_np.linalg.norm(points, axis=-1) - radius  # 球面距离等于到球心距离减半径，内部为负。
    q = _geometry_np.stack([_geometry_np.linalg.norm(points[..., :2], axis=-1), points[..., 2]], axis=-1)
    if part['kind'] == 'cylinder':  # 封闭圆柱同时考虑侧壁和上下端盖。
        d = _geometry_np.stack([q[..., 0] - radius, _geometry_np.abs(q[..., 1]) - halfheight], axis=-1)
        return _geometry_np.linalg.norm(_geometry_np.maximum(d, 0.0), axis=-1) + _geometry_np.minimum(  # 外部用截面正残差的欧氏模，内部用最大负残差，得到封闭柱体有符号距离。
            _geometry_np.max(d, axis=-1), 0.0
        )
    (k1, k2) = (_geometry_np.array([0.0, halfheight]), _geometry_np.array([-radius, 2.0 * halfheight]))
    ca = _geometry_np.stack(
        [
            q[..., 0]
            - _geometry_np.minimum(q[..., 0], _geometry_np.where(q[..., 1] < 0.0, radius, 0.0)),
            _geometry_np.abs(q[..., 1]) - halfheight,
        ],
        axis=-1,
    )
    fraction = _geometry_np.clip(  # 把截面查询点投影到有限圆锥侧线，截断到侧边端点范围。
        _geometry_np.sum((k1 - q) * k2, axis=-1) / _geometry_np.dot(k2, k2), 0.0, 1.0
    )
    cb = q - k1 + fraction[..., None] * k2
    sign = _geometry_np.where((cb[..., 0] < 0.0) & (ca[..., 1] < 0.0), -1.0, 1.0)
    return sign * _geometry_np.sqrt(  # 取端盖与侧边的较近距离，再按圆锥内外赋予符号。
        _geometry_np.minimum(_geometry_np.sum(ca * ca, axis=-1), _geometry_np.sum(cb * cb, axis=-1))
    )


def _geometry_field(points, kind, pose=None):  # 以最小值组合空间点到空间形状的最小距离。
    """CSG并集的符号/零集精确；并集内部的幅值不总是精确欧氏距离。"""
    points = _geometry_np.asarray(points, float)
    if pose is not None:  # 存在夹持物体位姿时，先把世界查询点转回模板坐标。
        points = (points - pose[:3]).dot(_geometry_rotation(pose[3:]))  # 逆平移后乘旋转矩阵，得到模板局部查询坐标。
    return _geometry_np.minimum.reduce(  # 各基元场取最小值实现实体并集；内部幅值不保证为精确欧氏距离。
        [_geometry_primitive_field(points, part) for part in _geometry_TEMPLATES[kind]]
    )


def _geometry_primitive_mesh(part, resolution=24):  # 将几何基元采样成三角网格以便展示。
    """解析参数曲面采样成小三角面，保留面片邻接以提取交线。"""
    n = resolution
    angles = _geometry_np.linspace(0.0, 2.0 * _geometry_np.pi, n, endpoint=False)
    if part['kind'] == 'sphere':  # 球体用经纬角采样三维表面。
        levels = _geometry_np.linspace(0.0, _geometry_np.pi, n // 2 + 1)
        vertices = _geometry_np.array(
            [
                [
                    part['radius'] * _geometry_np.sin(a) * _geometry_np.cos(b),
                    part['radius'] * _geometry_np.sin(a) * _geometry_np.sin(b),
                    part['radius'] * _geometry_np.cos(a),
                ]
                for a in levels
                for b in angles
            ]
        )
    else:
        levels = _geometry_np.linspace(-part['halfheight'], part['halfheight'], 9)
        vertices = _geometry_np.array(
            [
                [
                    part['radius']
                    * (
                        1.0
                        if part['kind'] == 'cylinder'
                        else (part['halfheight'] - z) / (2.0 * part['halfheight'])
                    )
                    * _geometry_np.cos(a),
                    part['radius']
                    * (
                        1.0
                        if part['kind'] == 'cylinder'
                        else (part['halfheight'] - z) / (2.0 * part['halfheight'])
                    )
                    * _geometry_np.sin(a),
                    z,
                ]
                for z in levels
                for a in angles
            ]
        )
    faces = []
    for i in range(len(levels) - 1):  # 遍历相邻两层采样环，为侧面建立三角形。
        for j in range(n):  # 遍历环上的相邻角度，首尾按模运算闭合。
            (a, b, c, d) = (i * n + j, i * n + (j + 1) % n, (i + 1) * n + j, (i + 1) * n + (j + 1) % n)  # 取一个网格四边形的四个顶点索引。
            faces.extend([[a, b, c], [b, d, c]])  # 把每个四边形拆成两个三角面。
    if part['kind'] != 'sphere':  # 圆柱和圆锥额外封闭上下端盖，球面由极点闭合。
        for level in [0, len(levels) - 1]:  # 分别处理底层与顶层端面。
            index = len(vertices)
            vertices = _geometry_np.vstack([vertices, [0.0, 0.0, levels[level]]])
            faces.extend([[index, level * n + j, level * n + (j + 1) % n] for j in range(n)])  # 把本轮生成的各项补入三角面片顶点索引。
    return (vertices.dot(part['matrix'].T) + part['center'], _geometry_np.asarray(faces, int))  # 把采样顶点按基元局部朝向和中心变换，返回顶点与三角面索引。


def _geometry_shape_mesh(kind, resolution=24):  # 组合几何基元网格并剔除位于实体内部的面片。
    (vertices, faces) = ([], [])
    for part in _geometry_TEMPLATES[kind]: ##八种场景几何形状分别计算其网格
        (points, triangles) = _geometry_primitive_mesh(part, resolution)
        centers = points[triangles].mean(axis=1)
        keep = _geometry_field(centers, kind) > -0.22  # 按面片中心排除明显埋在并集内部的三角形；该展示筛选使用0.22毫米宽限。
        faces.extend((triangles[keep] + len(vertices)).tolist())  # 合并保留面片，并把其局部索引平移到总顶点数组。
        vertices.extend(points.tolist())  # 把本轮生成的各项补入凸片或网格顶点坐标。
    return _geometry_compact_mesh(_geometry_np.asarray(vertices), _geometry_np.asarray(faces, int))


def _geometry_compact_mesh(vertices, faces):  # 清除未被面片引用的顶点并重排面片索引。
    """移除被布尔裁剪废弃的顶点，避免IG把实体内部点当成工具表面。"""
    (used, inverse) = _geometry_np.unique(faces.ravel(), return_inverse=True)
    return (vertices[used], inverse.reshape(-1, 3))


_geometry_MESHES = [_geometry_shape_mesh(kind) for kind in range(8)] ##分别构建8种几何形状的网格三角形和索引


def _geometry_tool_mesh(kind, female, resolution=24):  # 构造夹持物体公头表面或外圆柱减配合体的母头网格及索引。
    """母头严格由外圆柱减去已知配合体构成；外圆柱z=0处为开口。"""
    if not female:
        return _geometry_shape_mesh(kind, resolution)
    (inner, inner_faces) = _geometry_shape_mesh(kind, resolution)
    inner_faces = inner_faces[_geometry_np.all(inner[inner_faces, 2] >= -1e-08, axis=1)]
    (outer, outer_faces) = _geometry_primitive_mesh(
        _geometry_primitive('cylinder', 14.0, 7.0, (0.0, 0.0, 7.0)), resolution
    )
    side_count = 8 * resolution * 2
    outer_faces = outer_faces[:side_count]
    (cap_vertices, cap_faces) = ([], [])
    angles = _geometry_np.linspace(0.0, 2.0 * _geometry_np.pi, resolution, endpoint=False)
    for z in [0.0, 14.0]:
        offset = len(cap_vertices)
        for radius in _geometry_np.linspace(0.0, 14.0, 15):
            cap_vertices.extend(  # 把本轮生成的各项补入母头端面环带顶点。
                [[radius * _geometry_np.cos(a), radius * _geometry_np.sin(a), z] for a in angles]
            )
        for level in range(14):  # 为端面构造14层径向环带，避免粗扇形跨越内腔。
            for j in range(resolution):
                (a, b) = (
                    offset + level * resolution + j,
                    offset + level * resolution + (j + 1) % resolution,
                )
                (c, d) = (a + resolution, b + resolution)  # 取相邻外圈的两个顶点，与内圈端点构成一个环带四边形。
                cap_faces.extend([[a, b, c], [b, d, c]])  # 把本轮生成的各项补入母头端面环带三角形。
    (cap_vertices, cap_faces) = (_geometry_np.asarray(cap_vertices), _geometry_np.asarray(cap_faces))
    cap_faces = cap_faces[
        _geometry_np.all(_geometry_field(cap_vertices[cap_faces], kind) >= -0.02, axis=1)
    ]
    return _geometry_compact_mesh(
        _geometry_np.vstack([inner, outer, cap_vertices]),
        _geometry_np.vstack(
            [inner_faces, outer_faces + len(inner), cap_faces + len(inner) + len(outer)]
        ),
    )


_geometry_TOOLS = {
    (kind, female): _geometry_tool_mesh(kind, female) for kind in range(8) for female in [False, True]
} ##分别构建8种几何形状的公母头网格三角形和索引


def _geometry_convex(vertices):  # 建立凸多面体半空间、真实棱边和包围盒（画图）。
    """闭合凸多面体；合并共面法向，剔除三角剖分中的共面假边。"""
    vertices = _geometry_np.asarray(vertices, dtype=float)
    (_, unique) = _geometry_np.unique(_geometry_np.round(vertices, 7), axis=0, return_index=True)  # 用小数点后7位的键找近重复顶点，仅使用键判重而不修改真实坐标。
    vertices = vertices[_geometry_np.sort(unique)]  # 按原顺序保留各键的首个真实顶点，避免坐标舍入改变几何。
    if len(vertices) < 4:  # 少于4个不同顶点不可能构成有体积的三维凸片。
        return None
    try:  # 尝试构造凸包，显式处理数值退化而不静默丢失材料。
        hull = _geometry_ConvexHull(vertices, qhull_options='Qx')  # 用Qhull构建闭合凸包，并启用精确合并预处理。
    except _geometry_QhullError:
        singular = _geometry_np.linalg.svd(vertices - vertices.mean(axis=0), compute_uv=False)
        if singular[-1] < 1e-08:  # 最小奇异值过小表示本片确实接近平面退化，可以舍弃。
            return None
        raise RuntimeError('Full-dimensional convex geometry failed; refusing to silently drop material')  # 显式报告非退化凸体构建失败，禁止静默丢弃真实材料。
    if hull.volume < 1e-09:  # 忽略体积小于数值阈值的退化残片。
        return None
    vertices = vertices[hull.vertices]
    hull = _geometry_ConvexHull(vertices, qhull_options='Qx')  # 用Qhull构建闭合凸包，并启用精确合并预处理。
    equations = _geometry_np.unique(_geometry_np.round(hull.equations, 10), axis=0)  # 合并同一平面的三角面法向和偏置，减少冗余半空间。
    edge_set = set()
    triangles = hull.simplices
    for triangle in triangles:  # 从凸包三角面枚举候选边，随后剔除共面剖分假边。
        for a, b in [(triangle[0], triangle[1]), (triangle[1], triangle[2]), (triangle[2], triangle[0])]:  # 遍历一个三角面的三条边，端点顺序不代表几何方向。
            edge_set.add(tuple(sorted((int(a), int(b)))))  # 按排序后的端点编号收集无向边，避免重复计数。
    edges = []
    distances = abs(vertices.dot(equations[:, :3].T) + equations[:, 3])
    for a, b in sorted(edge_set):  # 逐个候选边检查是否位于两个不同凸包平面的交线上。
        active = (distances[a] < 1e-06) & (distances[b] < 1e-06)
        if _geometry_np.sum(active) >= 2:  # 只有同时贴着至少两个不同平面的边才是真实棱边。
            edges.append([a, b])
    edges = _geometry_np.array(edges, int).reshape(-1, 2)
    directions = vertices[edges[:, 1]] - vertices[edges[:, 0]]
    directions /= _geometry_np.maximum(  # 累计或修正去重后的真实棱边单位方向。
        _geometry_np.linalg.norm(directions, axis=1, keepdims=True), 1e-15
    )
    for j in range(len(directions)):  # 逐条统一棱边方向的符号，便于平行边去重。
        axis = int(_geometry_np.argmax(abs(directions[j])))  # 用绝对值最大的方向分量确定规范符号，减少近零抖动。
        if directions[j, axis] < 0.0:  # 最大分量为负时翻转方向，正负相反的轴视为同一轴。
            directions[j] *= -1.0  # 累计或修正去重后的真实棱边单位方向的相应位置。
    directions = _geometry_np.unique(_geometry_np.round(directions, 8), axis=0)
    return dict(
        vertices=vertices,
        normals=equations[:, :3],
        offsets=-equations[:, 3],
        edges=edges,
        directions=directions,
        faces=hull.simplices,
        lower=vertices.min(axis=0),
        upper=vertices.max(axis=0),
    )


def _geometry_sphere_vertices():  # 生成一次细分二十面体的球面顶点。（针对球型）
    """一次细分的正二十面体：42顶点80面；球面弦差明确计入模型误差。"""
    golden = (1.0 + _geometry_np.sqrt(5.0)) * 0.5
    points = []
    for a in [-1.0, 1.0]:
        for b in [-golden, golden]:
            points.extend([[0.0, a, b], [a, b, 0.0], [b, 0.0, a]])  # 把本轮生成的各项补入当前处理的三维点集。
    points = _geometry_np.array(points)
    points /= _geometry_np.linalg.norm(points, axis=1, keepdims=True)  # 累计或修正当前处理的三维点集。
    hull = _geometry_ConvexHull(points)
    mids = [
        (points[a] + points[b]) * 0.5
        for f in hull.simplices
        for (a, b) in [(f[0], f[1]), (f[1], f[2]), (f[2], f[0])]
    ]
    points = _geometry_np.unique(_geometry_np.round(_geometry_np.vstack([points, mids]), 12), axis=0)
    return points / _geometry_np.linalg.norm(points, axis=1, keepdims=True)


def _geometry_primitive_poly(part):  # 把8种场景几何基元转为实际碰撞使用的有限凸多面体。
    (radius, halfheight) = (part['radius'], part['halfheight'])
    if part['kind'] == 'sphere':  # 球体使用42顶点的有限多面体，而不是解析球面碰撞。
        points = _geometry_sphere_vertices() * radius
    else:
        angles = _geometry_np.arange(16) * 2.0 * _geometry_np.pi / 16.0  # 圆柱和圆锥周向离散为16边形。
        base = _geometry_np.c_[
            radius * _geometry_np.cos(angles),
            radius * _geometry_np.sin(angles),
            _geometry_np.full(16, -halfheight),
        ]
        top = _geometry_np.c_[
            radius * _geometry_np.cos(angles),
            radius * _geometry_np.sin(angles),
            _geometry_np.full(16, halfheight),
        ]
        points = _geometry_np.vstack(  # 圆柱连接两个16边形端面；圆锥连接底面和单个顶点。
            [base, top if part['kind'] == 'cylinder' else [[0.0, 0.0, halfheight]]]
        )
    return _geometry_convex(points.dot(part['matrix'].T) + part['center'])


_geometry_POLY_TEMPLATES = [
    [_geometry_primitive_poly(p) for p in parts] for parts in _geometry_TEMPLATES
]


def _geometry_poly_field(points, kind, pose=None):  # 计算与碰撞模型一致的多面体并集场。
    """与碰撞模型一致的凸半空间CSG隐式场；零集正确，外部不是精确欧氏距离。"""
    points = _geometry_np.asarray(points)
    if pose is not None:
        points = (points - pose[:3]).dot(_geometry_rotation(pose[3:]))  # 把世界查询点逆变换到对象模板坐标，保持和碰撞相同的姿态定义。
    return _geometry_np.minimum.reduce(  # 每凸基元先取最大半空间违约，再跨基元取最小值形成并集场。
        [
            _geometry_np.max(points.dot(p['normals'].T) - p['offsets'], axis=-1)
            for p in _geometry_POLY_TEMPLATES[kind]
        ]
    )


def _geometry_clip_convex(poly, normal, offset):  # 用单个半空间裁剪一个凸多面体。
    values = poly['vertices'].dot(normal) - offset
    if _geometry_np.max(values) <= 1e-08:  # 全部顶点已经处于保留半空间内，直接复用当前凸片。
        return poly
    if _geometry_np.min(values) >= -1e-08:  # 全部顶点在被删一侧或仅数值相切，不保留有体积片段。
        return None
    edges = poly['edges']
    active = values[edges[:, 0]] * values[edges[:, 1]] < 0.0  # 只有两端异号的棱边才穿过当前裁剪平面。
    (a, b) = (edges[active, 0], edges[active, 1])
    fractions = values[a] / (values[a] - values[b])
    crossed = poly['vertices'][a] + fractions[:, None] * (poly['vertices'][b] - poly['vertices'][a])
    return _geometry_convex(_geometry_np.vstack([poly['vertices'][values <= 1e-09], crossed]))  # 用保留顶点加新交点重建闭合凸片，避免开放面片。


def _geometry_subtract_convex(poly, cutter):  # 对凸体差集进行无体积重叠的凸分解。
    """P减凸体Q的无体积重叠凸分解；依次输出每个半空间外侧。"""
    remaining = poly
    outside = []
    if _geometry_np.any(poly['upper'] < cutter['lower'] - 1e-08) or _geometry_np.any(  # 轴对齐包围盒已不相交时，差集无需裁剪。
        cutter['upper'] < poly['lower'] - 1e-08
    ):
        return [poly]
    order = _geometry_np.argsort(
        cutter['offsets'] - cutter['normals'].dot((poly['lower'] + poly['upper']) * 0.5)
    )
    for plane in order:  # 逐个切割面分离其外侧材料，并把内侧继续交给后续面处理。
        (normal, offset) = (cutter['normals'][plane], cutter['offsets'][plane])
        if remaining is None:
            break  # 已满足停止条件，结束当前最内层循环。
        piece = _geometry_clip_convex(remaining, -normal, -offset)  # 取切割体当前半空间外侧，这一块属于差集材料。
        if piece is not None:
            outside.append(piece)
        remaining = _geometry_clip_convex(remaining, normal, offset)  # 仅把仍处于切割体该半空间内部的剩余块继续裁剪。
    return outside


def _geometry_subtract_shape(polys, cutters):  # 逐一从凸片集合中减去全部切割基元。
    for cutter in cutters:
        polys = [piece for poly in polys for piece in _geometry_subtract_convex(poly, cutter)]
    return polys


def _geometry_move_poly(poly, pose):  # 刚性变换凸片顶点、半空间与边方向。
    matrix = _geometry_rotation(pose[3:])
    vertices = poly['vertices'].dot(matrix.T) + pose[:3]
    normals_ = poly['normals'].dot(matrix.T)
    return dict(
        poly,
        vertices=vertices,
        normals=normals_,
        offsets=poly['offsets'] + normals_.dot(pose[:3]),
        directions=poly['directions'].dot(matrix.T),
        lower=vertices.min(axis=0),
        upper=vertices.max(axis=0),
    )


def _geometry_box_poly(lower, upper):  # 根据长方体上下界创建闭合凸片。
    return _geometry_convex(_geometry_np.array(list(_geometry_itertools.product(*zip(lower, upper)))))


_geometry_PROBE_CELLS = {}
_geometry_PROBE_SAMPLES = {}


def _geometry_probe_cells(kind, female):  # 按探针类型缓存公头实体或母头差集凸片。
    key = (kind, female)
    if key not in _geometry_PROBE_CELLS:  # 首次使用该工具角色时计算凸分解，随后在进程内复用。
        if female:  # 母头实际材料是半径14毫米外圆柱减去全部配合几何。
            outer = _geometry_primitive_poly(_geometry_primitive('cylinder', 14.0, 7.0, (0.0, 0.0, 7.0)))
            _geometry_PROBE_CELLS[key] = _geometry_subtract_shape(  # 从外圆柱实体逐一扣去模板凸基元，得到真实母头壳体材料。
                [outer], _geometry_POLY_TEMPLATES[kind]
            )
        else:
            _geometry_PROBE_CELLS[key] = _geometry_POLY_TEMPLATES[kind]
    return _geometry_PROBE_CELLS[key]


def _geometry_probe_samples(kind, female):  # 缓存仅来自实际探针CSG外边界的预测样本。
    """预测也只采实际探针CSG的外边界，不把凸分解内部面当作观测表面。"""
    key = (kind, female)
    if key not in _geometry_PROBE_SAMPLES:
        dense = []
        for p in _geometry_probe_cells(kind, female):  # 从工具实际材料的每个凸片收集表面候选样本。
            vertices = p['vertices']  # 把本轮生成的各项补入工具表面的稠密候选点。
            dense.extend(vertices)  # 把本轮生成的各项补入工具表面的稠密候选点。
            for fraction in [0.25, 0.5, 0.75]:  # 每条棱边额外取四分之一、中点和四分之三位置。
                dense.extend(  # 把本轮生成的各项补入工具表面的稠密候选点。
                    (1.0 - fraction) * vertices[p['edges'][:, 0]] + fraction * vertices[p['edges'][:, 1]]
                )
            dense.extend(vertices[p['faces']].mean(axis=1))  # 把本轮生成的各项补入工具表面的稠密候选点。
        points = _geometry_np.asarray(dense)
        values = _geometry_poly_field(points, kind)
        if female:
            outer = _geometry_primitive_poly(_geometry_primitive('cylinder', 14.0, 7.0, (0.0, 0.0, 7.0)))
            outer_values = _geometry_np.max(points.dot(outer['normals'].T) - outer['offsets'], axis=1)
            values = _geometry_np.maximum(outer_values, -values)
        points = _geometry_voxel_unique(points[abs(values) < 1e-06], 0.3, 2000)  # 只保留工具CSG零集附近的点，以0.3毫米体素去重并限制2000点。
        _geometry_PROBE_SAMPLES[key] = points[  # 沿保留数组均匀取最多80点作快速预测，不用于实际连续碰撞。
            _geometry_np.linspace(0, len(points) - 1, min(len(points), 80)).astype(int)
        ]
    return _geometry_PROBE_SAMPLES[key]


def _geometry_collision_environment(scene):  # 创建平板减孔并加板上突起的实际碰撞实体。
    """连续平板减孔＋板上突起；平板接触阻挡运动，但不作为算法输入。"""
    cells = []
    for site in scene:  # 遍历真实对象的背景板分区，仅在执行模拟器内使用隐藏布局。
        slot = site['slot']
        lower = _geometry_np.array([[0.0, 32.0, 60.0, 88.0][slot % 4], 0.0 if slot < 4 else 40.0, -20.0])
        upper = _geometry_np.array(
            [[32.0, 60.0, 88.0, 120.0][slot % 4], 40.0 if slot < 4 else 80.0, 0.0]
        )
        box = _geometry_box_poly(lower, upper)
        shape = [_geometry_move_poly(p, site['pose']) for p in _geometry_POLY_TEMPLATES[site['kind']]]
        if site['male']:  # 凸体保留完整板体，再添加裁至板面上方的模板实体。
            pieces = [box]
            for p in shape:  # 对组合体每个凸基元分别截取板上部分。
                clipped = _geometry_clip_convex(p, _geometry_np.array([0.0, 0.0, -1.0]), 0.0)
                if clipped is not None:
                    pieces.append(clipped)
        else:
            pieces = _geometry_subtract_shape([box], shape)  # 凹孔从连续背景板块中扣除整个模板并集，孔口必须从上方进入。
        cells.extend((dict(p, owner=site['slot']) for p in pieces))  # 把本轮生成的各项补入环境实际材料的凸片集合。
    return cells


def _geometry_audit_material(scene, cells, seed):  # 独立核对凸分解实体与原始CSG材料归属。
    """独立按CSG逻辑验证分解实体，防止数值退化时静默丢失板体材料。"""
    rng = _geometry_np.random.RandomState(seed + 6321)
    points = rng.uniform([0.0, 0.0, -19.0], [120.0, 80.0, 19.0], (500, 3))
    points = _geometry_np.vstack(
        [
            points,
            [
                [87.41429475, 60.5336102, -9.00294481],
                [83.88547686, 60.37129645, -3.94083819],
                [87.81653025, 57.80923956, -4.18669422],
            ],
        ]
    )
    expected = points[:, 2] < 0.0
    for site in scene:
        inside = _geometry_poly_field(points, site['kind'], site['pose']) < 0.0
        if site['male']:
            expected = expected | (points[:, 2] > 0.0) & inside
        else:
            expected = expected & ~inside
    measured = _geometry_np.any(
        [_geometry_np.max(points.dot(p['normals'].T) - p['offsets'], axis=1) < -1e-08 for p in cells],
        axis=0,
    )
    assert _geometry_np.array_equal(expected, measured), (  # 核对当前物理、数值或实验约束；失败时明确停止。
        'CSG material mismatch',
        seed,
        _geometry_np.where(expected != measured)[0],
    )
    return len(points)


@_geometry_njit(cache=False)  # 保持本层结构与缩进。
def _geometry_sat_axis(a, b, axis, velocity, enter, leave):  # 计算一条分离轴上的连续重叠时间区间。
    norm = _geometry_np.sqrt(_geometry_np.dot(axis, axis))
    if norm < 1e-10:  # 平行棱边叉积可能接近零轴，不把无效方向当作分离证据。
        return (enter, leave, False, 1e20)
    (lowa, higha) = (1e30, -1e30)
    (lowb, highb) = (1e30, -1e30)
    for i in range(len(a)):  # 投影第一凸片所有顶点，求其一维最小和最大坐标。
        value = _geometry_np.dot(a[i], axis)
        (lowa, higha) = (min(lowa, value), max(higha, value))
    for i in range(len(b)):  # 投影第二凸片所有顶点，求对应一维区间。
        value = _geometry_np.dot(b[i], axis)
        (lowb, highb) = (min(lowb, value), max(highb, value))
    speed = _geometry_np.dot(velocity, axis)
    depth = min(higha - lowb, highb - lowa) / norm
    if abs(speed) < 1e-12:  # 沿该轴几乎没有相对运动，只检查静态区间是否分离。
        if higha < lowb - 1e-09 or highb < lowa - 1e-09:  # 投影区间不相交且不会靠近，判定整条运动无碰撞。
            return (enter, leave, True, depth)
        return (enter, leave, False, depth)
    (first, last) = ((lowb - higha) / speed, (highb - lowa) / speed)  # 由两区间的端点求相遇和离开的两个候选时刻。
    enter = max(enter, min(first, last))  # 交叠时间必须不早于所有轴的进入下界。
    leave = min(leave, max(first, last))  # 交叠时间必须不晚于所有轴的离开上界。
    return (enter, leave, enter > leave + 1e-12, depth)


@_geometry_njit(cache=False)  # 保持本层结构与缩进。
def _geometry_sat_sweep(a, an, ae, b, bn, be, velocity):  # 用完整凸多面体分离轴求首次碰撞时间。
    """完整凸多面体分离轴：双方所有面法向＋所有边方向叉积。"""
    (enter, leave) = (-1e20, 1e20)
    best_axis = _geometry_np.zeros(3)
    minimum_depth = 1e20
    for group in range(3):
        size = len(an) if group == 0 else len(bn) if group == 1 else len(ae) * len(be)
        for index in range(size):  # 遍历当前分离轴组，任一轴分离即可提前退出。
            if group == 0:  # 第一组直接使用运动凸片的面法向。
                axis = an[index]
            elif group == 1:
                axis = bn[index]
            else:
                (x, y) = (ae[index // len(be)], be[index % len(be)])
                axis = _geometry_np.array(
                    [x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]]
                )
            old = enter
            (enter, leave, separated, depth) = _geometry_sat_axis(a, b, axis, velocity, enter, leave)  # 将当前轴投影重叠区间与之前所有轴的时间区间取交集。
            minimum_depth = min(minimum_depth, depth)
            if enter > old:
                best_axis = axis.copy()
            if separated:  # 某轴排除共同交叠时间，两个凸片在该直线段上不会碰撞。
                return (2.0, -1.0, best_axis, minimum_depth)  # 用进入时刻大于结束时刻的哨兵值表示无连续碰撞。
    return (enter, leave, best_axis, minimum_depth)


def _geometry_pair_sweep(a, b, velocity):  # 将两个凸片的几何数组交给连续SAT内核。
    return _geometry_sat_sweep(
        a['vertices'],
        a['normals'],
        a['directions'],
        b['vertices'],
        b['normals'],
        b['directions'],
        _geometry_np.asarray(velocity, float),
    )


def _geometry_clip_segment(a, b, poly, tolerance=_geometry_CONTACT_EPS):  # 把线段裁剪到凸片全部半空间的交集。
    direction = b - a
    numerator = poly['offsets'] - poly['normals'].dot(a)
    denominator = poly['normals'].dot(direction)
    (low, high) = (0.0, 1.0)
    for value, speed in zip(numerator, denominator):  # 依次用每个半空间收紧线段有效参数区间。
        if abs(speed) < 1e-12:  # 线段与当前裁剪面平行时，只判断是否完全处于外侧。
            if value < -tolerance:  # 平行且在凸体外侧，整条线段没有共同部分。
                return []
        elif speed > 0.0:
            high = min(high, value / speed)
        else:
            low = max(low, value / speed)
    if low > high + tolerance:  # 所有半空间的有效线段参数区间已无交集。
        return []
    return [
        a + _geometry_np.clip(low, 0.0, 1.0) * direction,
        a + _geometry_np.clip(high, 0.0, 1.0) * direction,
    ]


def _geometry_common_boundary(a, b):  # 在停止位姿提取两个凸片的真实共同边界点。
    """仅在停止位姿求两个闭凸体的交集顶点，不在穿透位姿采样交线。"""
    points = []
    for x, y in [(a, b), (b, a)]:  # 交换双方各处理一次，既收集内部顶点也收集棱边与对方面的交点。
        residual = x['vertices'].dot(y['normals'].T) - y['offsets']
        points.extend(x['vertices'][_geometry_np.max(residual, axis=1) <= _geometry_CONTACT_EPS])  # 把本轮生成的各项补入当前处理的三维点集。
        for i, j in x['edges']:  # 遍历当前凸片真实棱边，避免三角剖分内部假边影响边界采样。
            points.extend(_geometry_clip_segment(x['vertices'][i], x['vertices'][j], y))  # 把本轮生成的各项补入当前处理的三维点集。
    return _geometry_voxel_unique(points, 1e-05, 100) if points else _geometry_np.empty((0, 3))


def _geometry_query_scene(scene, command, rng=None, environment=None): ##查询两几何体的交点
    (
        '从无碰撞起点沿固定朝向直线运动，完整CSG凸分解上的首次接触即停止。\n'
        '\n'
        '    返回的交点同时属于两实体边界，无噪声坐标保证几何一致；实际停止姿态和\n'
        '    blocked是机器人可测信息。背景接触同样停止，但只把特征边界点交给算法。\n'
        '    '
    )
    if environment is None:
        environment = _geometry_collision_environment(scene)
    if not environment:  # 空环境直接返回命令终点和空接触，便于接口与无真值输入自检。
        return (
            dict(points=_geometry_np.empty((0, 3)), executed_pose=command['pose'].copy(), blocked=False),
            dict(
                owners=_geometry_np.empty(0, int),
                first_fraction=1.0,
                start_pose=command['pose'].copy(),
                raw_vertices=0,
                max_penetration=0.0,
                max_boundary_residual=0.0,
                background_blocked=False,
            ),
        )
    endpoint = command['pose'].copy()
    approach = _geometry_np.asarray(command.get('approach', [0.0, 0.0, 1.0]), float)
    approach /= _geometry_np.linalg.norm(approach)  # 累计或修正归一化接近方向，当前默认从上向下。
    start = endpoint.copy()
    start[:3] += approach * 70.0  # 从中心终点上方70毫米的安全位姿开始，禁止瞬移到孔内。
    velocity = endpoint[:3] - start[:3]
    moving = [
        _geometry_move_poly(p, start) for p in _geometry_probe_cells(command['kind'], command['female'])
    ]
    candidates = []
    first = 1.0
    lowers = _geometry_np.array([p['lower'] for p in environment])
    uppers = _geometry_np.array([p['upper'] for p in environment])
    for i, a in enumerate(moving):  # 逐个处理安全起点处的探针材料凸片，连续扫描整个下降路径。
        lower = _geometry_np.minimum(a['lower'], a['lower'] + velocity)  # 取起点与终点包围盒的逐轴较小值，形成运动扫掠包围盒下界。
        upper = _geometry_np.maximum(a['upper'], a['upper'] + velocity)  # 取起点与终点包围盒的逐轴较大值，形成运动扫掠包围盒上界。
        relevant = _geometry_np.where(
            _geometry_np.all(lower <= uppers + _geometry_CONTACT_EPS, axis=1)
            & _geometry_np.all(upper >= lowers - _geometry_CONTACT_EPS, axis=1)
        )[0]
        for j in relevant:  # 只对与工具扫掠包围盒可能相交的环境凸片执行精确连续检测。
            b = environment[j]
            if first < 1.0:  # 已有较早碰撞时，进一步缩短包围盒检测到该时刻以减少计算。
                envelope_lower = _geometry_np.minimum(a['lower'], a['lower'] + first * velocity)
                envelope_upper = _geometry_np.maximum(a['upper'], a['upper'] + first * velocity)
                if _geometry_np.any(
                    envelope_lower > b['upper'] + _geometry_CONTACT_EPS
                ) or _geometry_np.any(envelope_upper < b['lower'] - _geometry_CONTACT_EPS):
                    continue  # 跳过无效或无需进一步处理的当前项。
            (enter, leave, axis, depth) = _geometry_pair_sweep(a, b, velocity)
            if enter <= leave and leave >= 0.0 and (enter <= 1.0 + 1e-12):  # 凸片对在实际运动时间区间内存在共同交叠起点时，登记候选碰撞。
                assert enter >= -1e-08, '探针初态已穿透，禁止将内部位姿当作有效动作'  # 确认安全起始位姿没有穿透材料，禁止把内部状态作为有效探索起点。
                t = max(enter, 0.0)
                first = min(first, t)
                candidates.append((i, j, t))
    executed = start.copy()
    executed[:3] += first * velocity  # 按全环境最早首次碰撞时间计算实际停止平移。
    entered_board = (
        min((_geometry_np.min(p['vertices'][:, 2] + first * velocity[2]) for p in moving))
        < -_geometry_CONTACT_EPS
    )
    (contacts, owners) = ([], [])
    (max_penetration, max_residual) = (0.0, 0.0)
    for i, j, t in candidates:  # 重新检查与全局最早接触时刻一致的工具与环境凸片对。
        if abs(t - first) > 1e-08:  # 后于全局首次接触的凸片对未被实际到达，不产生观测。
            continue  # 跳过无效或无需进一步处理的当前项。
        stopped = dict(
            moving[i],
            vertices=moving[i]['vertices'] + first * velocity,
            offsets=moving[i]['offsets'] + moving[i]['normals'].dot(first * velocity),
        )
        b = environment[j]
        (_, _, _, depth) = _geometry_pair_sweep(stopped, b, _geometry_np.zeros(3))  # 在停止位姿做零速度分离轴检查，只读取数值交叠深度。
        max_penetration = max(max_penetration, depth)
        assert depth < _geometry_CONTACT_EPS, ('停止位姿发生实体穿透', depth)  # 检查实际停止位姿没有超过容差的实体穿透。
        points = _geometry_common_boundary(stopped, b)
        for point in points:  # 逐个核对共同边界交点是否属于真正的对象特征表面。
            site = scene[b['owner']]
            value = abs(_geometry_poly_field(point[None], site['kind'], site['pose'])[0])
            halfspace = (
                point[2] > _geometry_CONTACT_EPS
                if site['male']
                else point[2] < -_geometry_CONTACT_EPS
                or (entered_board and abs(point[2]) <= _geometry_CONTACT_EPS * 4.0)
            )
            if value <= _geometry_CONTACT_EPS * 4.0 and halfspace:  # 同时满足真实模板边界和有效高度半空间才输出对象特征点。
                contacts.append(point)
                owners.append(b['owner'])
                max_residual = max(max_residual, value)
    points = _geometry_np.asarray(contacts).reshape(-1, 3)
    raw_count = len(points)
    if len(points):  # 存在特征接触时进行确定性去重及最多三点的分散抽取。
        rounded = _geometry_np.round(points, 6)
        (_, indices) = _geometry_np.unique(rounded, axis=0, return_index=True)
        (points, owners) = (points[indices], _geometry_np.asarray(owners, int)[indices])
        if len(points) > 3:  # 严格共同边界多于3点时，只保留三个分散的代表点。
            selected = [0]
            for _ in range(2):  # 首点固定后再执行两次最远点选择，最多保留三个代表交点。
                distance = _geometry_np.min(
                    _geometry_np.linalg.norm(
                        points[:, None] - points[_geometry_np.array(selected)][None], axis=2
                    ),
                    axis=1,
                )
                selected.append(int(_geometry_np.argmax(distance)))
            (points, owners) = (points[selected], owners[selected])
        order = _geometry_np.lexsort((points[:, 2], points[:, 1], points[:, 0]))  # 按横、纵、高度的字典序排序，不通过输出次序泄露真实对象分组。
        (points, owners) = (points[order], owners[order])
    else:
        owners = _geometry_np.empty(0, int)
    observation = dict(points=points, executed_pose=executed, blocked=bool(first < 1.0 - 1e-10))
    audit = dict(
        owners=owners,
        first_fraction=first,
        start_pose=start,
        raw_vertices=raw_count,
        max_penetration=max_penetration,
        max_boundary_residual=max_residual,
        background_blocked=bool(first < 1.0 - 1e-10 and (not len(points))),
    )
    return (observation, audit)  # 将无标签公开观测与含真值归属的独立审计分开返回。


_geometry_analytic_field = _geometry_field  # 先保留解析平滑场，后续只用它搜索优化初始盆地。
_geometry_field = _geometry_poly_field  # 将后续拟合、预测和真值评价统一切换到实际碰撞所用的多面体场。


def _geometry_voxel_unique(points, spacing=0.65, limit=1800):  # 每个体素保留一个点并限制点集规模。
    """每个占据体素只留一个实测点，避免曲面采样密度支配拟合与存储。"""
    points = _geometry_np.asarray(points, float).reshape(-1, 3)
    if not len(points):
        return points
    (_, indices) = _geometry_np.unique(
        _geometry_np.floor(points / spacing).astype(int), axis=0, return_index=True
    )
    selected = points[_geometry_np.sort(indices)]
    if len(selected) > limit:
        selected = selected[_geometry_np.linspace(0, len(selected) - 1, limit).astype(int)]
    return selected


def _geometry_make_scene(seed, solid_count):  # 按共享种子生成八对象布局及凹凸角色。
    """共享布局种子；角色在8种子块内平衡，且几何完整落入探索域。"""
    rng = _geometry_np.random.RandomState(seed + 301)
    kinds = rng.permutation(8)
    roles = set((_geometry_np.arange(solid_count) + seed) % 8)
    scene = []
    for slot, kind in enumerate(kinds):  # 把八个不同模板依次放入预设分区，策略并不知道该分区布局。
        xy = _geometry_np.array([18.0 + 28.0 * (slot % 4), 23.0 + 34.0 * (slot // 4)]) + rng.uniform(
            -1.6, 1.6, 2
        )
        male = int(kind) in roles
        pose = _geometry_np.r_[
            xy,
            (2.0 if male else -2.0) + rng.uniform(-0.7, 0.7),
            rng.uniform(-0.25, 0.25, 2),
            rng.uniform(-_geometry_np.pi, _geometry_np.pi),
        ]
        cloud = _geometry_transform(_geometry_MESHES[kind][0], pose)
        assert _geometry_np.all(cloud[:, 0] > 0.0) and _geometry_np.all(cloud[:, 0] < _geometry_WIDTH)  # 核对当前物理、数值或实验约束；失败时明确停止。
        assert _geometry_np.all(cloud[:, 1] > 0.0) and _geometry_np.all(cloud[:, 1] < _geometry_HEIGHT)  # 核对当前物理、数值或实验约束；失败时明确停止。
        scene.append(dict(kind=int(kind), male=male, pose=pose, slot=slot))
    for a, b in _geometry_itertools.combinations(scene, 2):  # 离线核对每一对场景对象的平面中心间隔。
        assert _geometry_np.linalg.norm(a['pose'][:2] - b['pose'][:2]) > 23.0  # 核对当前物理、数值或实验约束；失败时明确停止。
    return scene


def _geometry_components(points, radius=3.2):  # 两个点的平面距离不超过radius就建立连接，然后合并。
    """每次对当前稀疏点云重新构建邻接，可随新接触合并之前断开的簇。"""
    if not len(points):
        return []
    parent = _geometry_np.arange(len(points))

    def root(i):  # 通过路径压缩查询并查集根节点。
        while parent[i] != i:  # 沿父节点向上查找，直到找到连通分量根节点。
            parent[i] = parent[parent[i]]
            i = parent[i]  # 继续向已压缩后的父节点移动。
        return i

    for a, b in _geometry_cKDTree(points).query_pairs(radius):  # 用近邻索引枚举距离不超过阈值的点对，并进行连通合并。
        (x, y) = (root(a), root(b))
        if x != y:  # 只有根节点不同才合并两个连通分量。
            parent[x] = y
    labels = _geometry_np.array([root(i) for i in range(len(points))])
    return [_geometry_np.where(labels == value)[0] for value in _geometry_np.unique(labels)]


def _geometry_contact_groups(points):  # 按投影连通、尺度合并和双中心拆分接触簇。（聚类过程）
    """按平面位置分簇并合并接触点，避免同一孔的孔口和孔底因高度差被分开。"""
    groups = []
    for positive in [False, True]:  # 先按板面以上和非正高度分开处理，防止凹孔与凸体点混合。
        selected = _geometry_np.where((points[:, 2] > 1e-05) == positive)[0]  # 仅凭实测接触高度推断角色分组，不读取真实对象标签。
        for subset in _geometry_components(points[selected, :2], 4.0):  # 两个点的平面距离不超过4 mm就建立连接，然后合并，孔口与孔底不因高度差而分开(只考虑x和y)。
            groups.append(selected[subset])  # 按平面4毫米近邻连通，孔口与孔底不因高度差而分开。
    changed = True  # 合并两簇并删除旧索引，标记重扫以允许后续链式合并。
    while changed:  # 合并可能属于同一对象的簇。
        changed = False
        for i in range(len(groups)):  # 遍历第一个待合并的平面接触簇。
            for j in range(i + 1, len(groups)):  # 与后续每个簇检查中心距离及合并后投影尺度。
                (a, b) = (points[groups[i]], points[groups[j]]) ##选定需要检查是否能合并的两簇点
                if bool(_geometry_np.max(a[:, 2]) > 1e-05) != bool(_geometry_np.max(b[:, 2]) > 1e-05):  # 两簇需要属于同一高度分组。
                    continue  # 跳过无效或无需进一步处理的当前项。
                combined = _geometry_np.r_[groups[i], groups[j]]
                if (
                    _geometry_np.linalg.norm(a[:, :2].mean(axis=0) - b[:, :2].mean(axis=0)) < 11.0 ##两簇的 XY 均值中心距离小于 11 mm
                    and _geometry_np.max(_geometry_np.ptp(points[combined, :2], axis=0)) < 21.0 ##合并后的 X、Y 跨度最大值小于 21 mm
                ):
                    groups[i] = combined  # 合并两簇并删除旧索引，标记重扫以允许后续链式合并。
                    del groups[j]  # 合并两簇并删除旧索引，标记重扫以允许后续链式合并。
                    changed = True  # 合并两簇并删除旧索引，标记重扫以允许后续链式合并。
                    break  # 已满足停止条件，结束当前最内层循环。
            if changed:  # 已满足停止条件，结束当前最内层循环。
                break  # 已满足停止条件，结束当前最内层循环。
    result = []
    for group in groups: ##将疑似串联多个对象的大簇拆开
        cloud = points[group, :2]
        if len(group) > 10 and _geometry_np.max(_geometry_np.ptp(cloud, axis=0)) > 22.0:  # 点数超过10且投影跨度大于22毫米时，怀疑连通链串联了多个对象。进行拆分。
            axis = int(_geometry_np.argmax(_geometry_np.ptp(cloud, axis=0)))
            centers = cloud[
                [_geometry_np.argmin(cloud[:, axis]), _geometry_np.argmax(cloud[:, axis])]
            ].copy()
            for unused in range(12):  # 固定迭代12次双中心划分，把过大平面簇拆成两部分。
                labels = _geometry_np.argmin(
                    _geometry_np.linalg.norm(cloud[:, None] - centers[None], axis=2), axis=1
                )
                for j in range(2):  # 更新两个非空子簇各自的均值中心。
                    if _geometry_np.any(labels == j):
                        centers[j] = cloud[labels == j].mean(axis=0)
            result.extend((group[labels == j] for j in range(2) if _geometry_np.any(labels == j)))  # 把本轮生成的各项补入求解器结果或批量查询结果数组。
        else:
            result.append(group)
    return sorted(result, key=len, reverse=True)


def _geometry_free_samples(command, pose):  # 由已知探针在实测停止位姿生成自由空间占据。
    """已知探针在实测停止位姿占据的空间；无对象标签，无真值法向。"""
    cloud = []
    for part in _geometry_probe_cells(command['kind'], command['female']):  # 从实际工具材料凸片取样；工具在停止位姿占据之处不得是环境材料。
        vertices = part['vertices']
        cloud.extend(vertices)  # 把本轮生成的各项补入当前接触簇或待展示点云。
        cloud.extend(vertices[part['faces']].mean(axis=1))  # 加入凸片三角面重心，为工具边界附近提供空闲约束。
        cloud.append(vertices.mean(axis=0))  # 加入凸片内部平均点，提供材料内部同样不可穿透的空闲证据。
    return _geometry_voxel_unique(_geometry_transform(cloud, pose), 0.6, 240)


def _geometry_fit_candidate(points, kind, initial=None, nfev=60, empty=None, male=None):  # 结合接触等式与空闲不等式拟合一个模板的六维位姿。
    """表面等式＋探针无穿透不等式；多深度/多朝向启动后精确多面体优化。"""
    points = _geometry_np.asarray(points)
    if len(points) > 120:  # 每个模板优化最多用120个接触点控制计算量。
        points = points[_geometry_np.linspace(0, len(points) - 1, 120).astype(int)]
    center = _geometry_np.mean(points, axis=0)
    if male is None:
        male = bool(_geometry_np.max(points[:, 2]) > 1e-05)
    empty = _geometry_np.empty((0, 3)) if empty is None else _geometry_np.asarray(empty)
    if len(empty) > 120:  # 局部空闲证据同样最多抽取120点，避免数量压过接触等式。
        empty = empty[_geometry_np.linspace(0, len(empty) - 1, 120).astype(int)]
    lower = _geometry_np.array([0.0, 0.0, -18.0, -6.3, -6.3, -6.3])  # 限定估计的位姿下限；前三项为位置、后三项为旋转分量
    upper = _geometry_np.array([120.0, 80.0, 18.0, 6.3, 6.3, 6.3])  # 限定估计的位姿上限；前三项为位置、后三项为旋转分量。

    def residual(pose, smooth=False):  # 构造表面残差和按点数归一化的材料违约残差。
        evaluate_field = _geometry_analytic_field if smooth else _geometry_field
        contact = evaluate_field(points, kind, pose) ##points点拟合当前几何模板的距离场
        if len(empty):  # 存在实测工具材料空闲证据时加入材料不重叠不等式。
            signed = evaluate_field(empty, kind, pose) ##自由点拟合当前几何模板的距离场
            violation = _geometry_np.minimum(signed, 0.0) if male else _geometry_np.maximum(signed, 0.0)  # 凸体要求探针材料在模板外，凹孔要求板下探针材料在空腔内。
            return _geometry_np.r_[  # 按样本数量归一化空闲违约并乘2，与接触等式拼接成联合残差。返回优化的最小目标
                contact, violation * _geometry_np.sqrt(len(points) / float(len(empty))) * 2.0
            ]
        return contact  # 没有可用空闲证据时，仅用接触点的模板表面等式残差。

    if initial is not None:  # 有可靠历史候选时热启动，否则执行多盆地初始化。
        starts = [_geometry_np.asarray(initial)]
    else:
        vertices = _geometry_np.vstack([p['vertices'] for p in _geometry_POLY_TEMPLATES[kind]])
        zlevels = [
            float(_geometry_np.max(points[:, 2]) - _geometry_np.max(vertices[:, 2])),
            float(_geometry_np.min(points[:, 2]) - _geometry_np.min(vertices[:, 2])),
            float(center[2]),
        ]
        if len(points) < 8:  # 点很少时只保留由最高和最低接触构造的两个高度初值。
            zlevels = zlevels[:2]  # 点很少时只保留由最高和最低接触构造的两个高度初值。
        yaws = _geometry_np.linspace(
            -_geometry_np.pi, _geometry_np.pi, 12 if kind >= 3 else 4, endpoint=False
        )
        starts = []
        for yaw in yaws:  # 遍历偏航初值，组合体用12档、简单体用4档。
            for z in zlevels:  # 对每个偏航再遍历由观测极值构造的中心高度初值。
                visible = vertices[vertices[:, 2] >= -z] if male else vertices[vertices[:, 2] <= -z]
                shift = visible.mean(axis=0)[:2] if len(visible) else vertices.mean(axis=0)[:2]
                shift = _geometry_rotation([0.0, 0.0, yaw])[:2, :2].dot(shift)
                starts.append(_geometry_np.r_[center[:2] - shift, z, 0.0, 0.0, yaw])
        if kind == 1:  # 圆锥补充四个正负倾斜初值，覆盖孔口近椭圆时的相似盆地。
            for tilt in [[0.25, 0.0], [-0.25, 0.0], [0.0, 0.25], [0.0, -0.25]]:
                starts.append(_geometry_np.r_[center[:2], center[2] - 2.0, tilt, 0.0])
        ranked = []
        for start in starts:  # 逐个优化保留初值，最终保留联合残差最低者。
            start = _geometry_np.clip(start, lower + 1e-05, upper - 1e-05)
            fit = _geometry_least_squares(
                lambda p: residual(p, True),
                start,
                max_nfev=24,
                bounds=(lower, upper),
                x_scale=[6.0, 6.0, 6.0, 1.0, 1.0, 1.0],
                loss='linear',
            )
            ranked.append((float(_geometry_np.mean(residual(fit.x) ** 2)), fit.x))
        starts = []
        for cost, pose in sorted(ranked, key=lambda item: item[0]):  # 按精确多面体残差排序初始化结果，并剔除几乎重合的启动点。
            if (
                not starts
                or min(
                    (
                        _geometry_np.linalg.norm((pose - other) / [6.0, 6.0, 6.0, 1.0, 1.0, 1.0])
                        for other in starts
                    )
                )
                > 0.1
            ):
                starts.append(pose)
            if len(starts) >= 6:  # 最多保留6个不同初始盆地交给精确场优化。
                break  # 最多保留6个不同初始盆地交给精确场优化。
    best = None
    for start in starts:  # 逐个优化保留初值，最终保留联合残差最低者。
        result = _geometry_least_squares(
            residual,
            _geometry_np.clip(start, lower + 1e-05, upper - 1e-05),
            max_nfev=nfev,
            bounds=(lower, upper),
            x_scale=[6.0, 6.0, 6.0, 1.0, 1.0, 1.0],
            diff_step=1e-05,
        )
        cost = float(_geometry_np.mean(residual(result.x) ** 2))
        if best is None or cost < best['cost']:  # 当前精确多面体优化结果更好时替换最佳候选并计算局部不确定性。
            jacobian = result.jac ##残差雅可比矩阵
            precision = jacobian.T.dot(jacobian) / 0.08**2 + _geometry_np.diag([0.002] * 3 + [0.008] * 3)  # 用0.08毫米工程残差尺度加平移旋转正则先验构造局部信息矩阵。
            best = dict(
                kind=kind,
                pose=result.x,
                cost=cost,
                covariance=_geometry_np.linalg.inv(precision),
                score=cost / 0.01,##供后续模板指派和地图评分使用
                rank=int(
                    _geometry_np.sum(_geometry_np.linalg.eigvalsh(jacobian.T.dot(jacobian)) > 0.03)
                ), ##超过阈值的局部约束方向数
                surface_cost=float(_geometry_np.mean(_geometry_field(points, kind, result.x) ** 2)),
            )
    return best


def _geometry_softmax(values):  # 稳定归一化对数分数得到离散权重。
    values = _geometry_np.asarray(values, float)
    values = _geometry_np.exp(values - _geometry_np.max(values))
    return values / values.sum()


def _geometry_entropy(probability):  # 用自然对数计算离散分布的熵。
    probability = _geometry_np.asarray(probability)
    return float(
        -_geometry_np.sum(probability * _geometry_np.log(_geometry_np.maximum(probability, 1e-15)))
    )

# 基本场景信念：更新接触点的聚类、模板位姿拟合、候选地图（所有点可能形成的几何场景集合）。离线计算场景不确定度
class _geometry_Belief:  # 保存无真值输入的接触点、候选模板和有限地图。更新接触点的聚类、模板位姿拟合、候选地图
    """紧凑隐式模板＋稀疏观测点云＋有限多假设地图，在线不持有真实scene。"""

    def __init__(self):  # 初始化空观测、轨迹、地图和风险状态。
        self.points = _geometry_np.empty((0, 3))
        self.tracks = []
        self.estimates = []
        self.labels = _geometry_np.empty(0, int)
        self.steps = 0
        self.maps = []
        self.previous = []
        self.last_uncertainty = None
        self.empty = _geometry_np.empty((0, 3))

    def update(self, observation):  # 每步收集自由空间占据、实际接触点（如果有的话）、更新聚类、模板拟合和库存指派（matching）。（观测包括啥？接触点云、动作命令）
        self.steps += 1  # 累计或修正累计更新步数。
        new = observation['points']
        if 'command' in observation:  # 观测带已知执行命令时，能根据工具材料推导环境空闲空间。
            samples = _geometry_free_samples(observation['command'], observation['executed_pose'])
            self.empty = _geometry_voxel_unique(_geometry_np.vstack([self.empty, samples]), 0.6, 18000)  # 每步以0.6毫米体素累积探针材料已占据的环境空闲证据，最多18000点。
        if len(new):  # 只有真实新增特征点才加入累计接触点云。
            self.points = _geometry_voxel_unique(_geometry_np.vstack([self.points, new]), 0.25, 2000)  # 以0.25毫米体素累积无标签真实接触，最多保留2000个点。
        if not len(self.points):  # 还没有对象接触点时保持高风险，空闲证据仍已被保存。
            self.last_uncertainty = self.uncertainty()
            return self.last_uncertainty
        groups = _geometry_contact_groups(self.points) ##聚类，分成若干簇
        groups = [group for group in groups if len(group) >= 5]  # 筛选簇中点数≥5的簇；少点簇仍由策略独立保留用于补采样。
        groups = sorted(groups, key=len, reverse=True)[:12]  # 优先拟合点数较多的最多12簇，簇的数量允许≥8。
        tracks = []
        for group in groups:  # 逐个空间簇拟合模板，不使用真实对象分组。
            points = self.points[group]
            center = points.mean(axis=0)
            male = bool(_geometry_np.max(points[:, 2]) > 1e-05)
            nearby = _geometry_np.linalg.norm(self.empty[:, :2] - center[:2], axis=1) < 13.0
            halfspace = self.empty[:, 2] > 0.0001 if male else self.empty[:, 2] < -0.0001
            empty = self.empty[nearby & halfspace] ##选择符合接触点凹凸特性且距离近的自由空间占据
            old = (
                min(self.previous, key=lambda item: _geometry_np.linalg.norm(item['center'] - center))
                if self.previous
                else None
            )
            warm = old is not None and _geometry_np.linalg.norm(old['center'] - center) < 8.0
            candidates = []
            for kind in range(8):  # 对当前簇尝试全部八种库存模板，后续用全局一对一指派消除冲突。
                previous = (
                    next((c for c in old['candidates'] if c['kind'] == kind), None) if warm else None
                )
                if (  # 点数、空闲证据数和中心未变化时复用旧候选，减少重复拟合。
                    previous is not None
                    and len(points) == old.get('count')
                    and (len(empty) == old.get('empty_count'))
                    and _geometry_np.allclose(center, old['center'], atol=1e-08)
                ):
                    candidate = dict(previous)
                elif previous is not None:
                    candidate = _geometry_fit_candidate(points, kind, previous['pose'], 85, empty, male)
                    last_restart = previous.get('restart_count', 5)
                    if len(points) >= last_restart + 8 and candidate['cost'] > 1e-10:  # 本簇新增至少8点且残差仍非零时重新多起点搜索，而不是按全局步数触发。
                        fresh = _geometry_fit_candidate(points, kind, empty=empty, male=male)  # 重新执行该簇该模板的多起点拟合，以脱离旧局部极小值。
                        if fresh['cost'] < candidate['cost']:
                            candidate = fresh
                        last_restart = len(points)
                    candidate['restart_count'] = last_restart
                else:
                    candidate = _geometry_fit_candidate(points, kind, nfev=70, empty=empty, male=male)
                    candidate['restart_count'] = len(points)
                candidate['points'] = len(points)
                candidates.append(candidate)
            tracks.append(
                dict(
                    center=center,
                    count=len(points),
                    empty_count=len(empty),
                    indices=group,
                    candidates=candidates,
                )
            )
        self.tracks = tracks ##每个簇都拟合8类模板
        self.previous = tracks
        self.maps = []
        self.estimates = []
        self.labels = _geometry_np.full(len(self.points), -1, int)
        if tracks:  # 存在足够点的拟合轨迹时，才建立库存全局指派和有限候选地图。
            scores = _geometry_np.array([[c['score'] for c in track['candidates']] for track in tracks])
            scores = _geometry_np.hstack([scores, _geometry_np.full((len(tracks), len(tracks)), 5.0)])  # 为每条轨迹增加拒绝列，代价为5，避免高残差碎片被强制塞入八个模板。
            map_rng = _geometry_np.random.RandomState(870 + self.steps)
            for sample in range(6):  # 生成1张原始最优指派地图和5张扰动指派地图，可能含重复项。
                perturb = (  # 首图使用原代价，后5图加入0.6尺度Gumbel扰动以表示有限指派歧义。
                    _geometry_np.zeros_like(scores)
                    if sample == 0
                    else map_rng.gumbel(size=scores.shape) * 0.6
                )
                (row, col) = _geometry_linear_sum_assignment(scores + perturb) ##求解最优指派
                (items, cost) = ([], 0.0)
                for i, j in zip(row, col):  # 遍历该地图的簇到模板或拒绝列的一对一指派。
                    cost += scores[i, j]  # 累计或修正接触与空闲残差的均方代价或地图未扰动总成本。
                    if j < 8:  # 真实库存列才生成对象估计，拒绝列只计代价而不产生模板。
                        items.append(
                            dict(
                                tracks[i]['candidates'][j],
                                track=i,
                                male=bool(
                                    _geometry_np.max(self.points[tracks[i]['indices'], 2]) > 1e-05
                                ),
                            )
                        )
                self.maps.append(dict(items=items, score=float(cost)))
            weights = _geometry_softmax(-_geometry_np.array([m['score'] for m in self.maps]))
            for m, weight in zip(self.maps, weights):  # 把依据未扰动总代价计算的归一化权重写入各候选地图。
                m['weight'] = float(weight)  # 保存各地图的归一化权重，供联合假设信息预测使用。
            self.estimates = self.maps[0]['items']  # 首张未扰动最优指派作为当前MAP估计，不按扰动后的代价重排。
            for estimate in self.estimates:
                self.labels[tracks[estimate['track']]['indices']] = estimate['kind']
                alternative = scores.copy()
                alternative[estimate['track'], estimate['kind']] = 1000000.0  # 禁止当前簇模板组合，再求竞争指派以评价分配间隙。
                (altrow, altcol) = _geometry_linear_sum_assignment(alternative)
                gap = float(alternative[altrow, altcol].sum() - self.maps[0]['score'])
                needed = 3 if estimate['kind'] == 2 else 5 if estimate['kind'] in [0, 1] else 6  # 球体要求平移3维秩；圆柱圆锥要求5维；非对称组合体要求6维。
                translation = 3.0 * _geometry_np.sqrt(
                    max(0.0, _geometry_np.linalg.eigvalsh(estimate['covariance'][:3, :3])[-1])
                )
                angular = 3.0 * _geometry_np.sqrt(max(0.0, _geometry_orientation_variance(estimate)))
                estimate['assignment_gap'] = gap
                estimate['confirmed'] = bool(  # 在线接受（几何位姿确定）首先要求至少12点且满足模板可观测秩。
                    estimate['points'] >= 12
                    and estimate['rank'] >= needed
                    and (gap > 1.0)
                    and (estimate['surface_cost'] < 0.015)
                    and (translation < 1.0)
                    and (angular < _geometry_np.deg2rad(5.0))
                )
        self.last_uncertainty = self.uncertainty()
        return self.last_uncertainty

    def uncertainty(self):  # 场景不确定度的评估：评估点轮廓关联、位姿、缺失、未解释与指派分歧。（用当前最优匹配进行离线评估）
        """每步评价点到全部现有轮廓的匹配，另报缺失、姿态及分簇分歧。"""
        if not len(self.points) or not self.estimates:  # 缺少接触点或任何模板估计时，五项风险及综合风险均记1。
            return dict(
                overall=1.0, association=1.0, pose=1.0, missing=1.0, partition=1.0, unexplained=1.0
            )
        distances = _geometry_np.array(
            [
                _geometry_np.abs(_geometry_field(self.points, e['kind'], e['pose']))
                for e in self.estimates
            ]
        ).T
        likelihood = _geometry_np.exp(-0.5 * (distances / 0.4) ** 2)
        likelihood = _geometry_np.hstack([likelihood, _geometry_np.full((len(self.points), 1), 0.025)])
        probabilities = likelihood / likelihood.sum(axis=1, keepdims=True)
        association = float(
            _geometry_np.mean(
                -_geometry_np.sum(
                    probabilities * _geometry_np.log(_geometry_np.maximum(probabilities, 1e-15)), axis=1
                )
            )
            / _geometry_np.log(9.0)
        )
        unexplained = float(_geometry_np.mean(probabilities[:, -1]))
        pose = float(  # 位姿风险汇总平移方差迹和可观测旋转方差，注意此处pose是风险标量。
            _geometry_np.mean(
                [
                    min(
                        _geometry_np.trace(e['covariance'][:3, :3]) / 12.0
                        + _geometry_orientation_variance(e) / 0.06,
                        1.0,
                    )
                    for e in self.estimates
                ]
            )
        )
        missing = 1.0 - len(self.estimates) / 8.0
        partitions = []
        for m in self.maps:  # 逐地图构造当前同一批接触点的模板指派标签。
            labels = _geometry_np.full(len(self.points), -1)
            for e in m['items']:  # 把该地图中对象的模板编号分配给所属空间簇的点。
                labels[self.tracks[e['track']]['indices']] = e['kind']
            partitions.append(labels)
        partition = float(  # 在共享分簇上比较地图模板标签分歧；这不是不同聚类划分的完整后验熵。
            _geometry_np.mean([_geometry_np.mean(labels != partitions[0]) for labels in partitions])
        )
        overall = 0.2 * association + 0.2 * pose + 0.25 * missing + 0.2 * unexplained + 0.15 * partition  # 按关联0.20、位姿0.20、缺失0.25、未解释0.20和指派分歧0.15合成工程风险。
        return dict(
            overall=overall,
            association=association,
            pose=pose,
            missing=missing,
            partition=partition,
            unexplained=unexplained,
        )


def _geometry_orientation_variance(estimate):  # 只在可观测旋转方向汇总姿态风险。
    """只计可观测旋转方向；球体旋转和回转体绕自身轴转动不制造虚假风险。"""
    if estimate['kind'] == 2:  # 球体的全部旋转都不可观测，旋转风险直接记零。
        return 0.0
    cov = estimate['covariance'][3:, 3:]
    if estimate['kind'] >= 3:  # 非对称组合体保留完整三维旋转向量协方差迹。
        return float(_geometry_np.trace(cov))
    rv = estimate['pose'][3:]
    jacobian = _geometry_np.stack(
        [
            (
                _geometry_rotation(rv + _geometry_np.eye(3)[j] * 0.0001)[:, 2]
                - _geometry_rotation(rv - _geometry_np.eye(3)[j] * 0.0001)[:, 2]
            )
            / 0.0002
            for j in range(3)
        ],
        axis=1,
    )
    return float(_geometry_np.trace(jacobian.dot(cov).dot(jacobian.T)))  # 把旋转向量协方差投影到轴方向变化，只评价圆柱圆锥的可观测轴倾斜。


def _geometry_command_at(xyz, step, start_kind=0, direction=0):  # 把候选锥尖位置和倾角转换为下降命令。
    """首先执行指定初始工具；随后使用库存中已有的锥尖进行可达性更好的探索。"""
    kind = start_kind if step == 0 else 1  # 第0步用指定原有工具，以后均使用库存1号圆锥，不增加细探针。
    female = False  # 当前探索动作均使用公头；母头几何仍保留用于模型与展示。
    rv = [_geometry_np.pi, 0.0, 0.0] if kind == 1 else [0.0, 0.0, 0.0]
    if kind == 1:
        tilt = [0.0, 0.18, -0.18, 0.32, -0.32][int(direction) % 5]
        rv = [_geometry_np.pi + tilt, 0.12 * _geometry_np.sin(direction * 2.399963), 0.0]
    xyz = _geometry_np.asarray(xyz, float).copy()
    target_xy = xyz[:2].copy()
    if kind == 1:
        xyz[:2] -= _geometry_rotation(rv).dot(_geometry_np.array([0.0, 0.0, 8.5]))[:2]  # 补偿倾斜后锥尖相对中心的平面位移，使候选坐标对应锥尖目标。
    xyz[2] = -12.0  # 统一设置期望中心终点高度；真实执行会在此前首次接触时停止。
    return dict(
        kind=kind,
        female=female,
        pose=_geometry_np.r_[xyz, rv],
        approach=_geometry_np.array([0.0, 0.0, 1.0]),
        target_xy=target_xy,
    )


def _geometry_public_grid():  # 创建不依赖隐藏布局的四毫米公开覆盖栅格。
    return _geometry_np.array(
        [
            [x, y, -12.0]
            for y in _geometry_np.arange(2.0, _geometry_HEIGHT, 4.0)
            for x in _geometry_np.arange(2.0, _geometry_WIDTH, 4.0)
        ]
    )

# 基础探索：在公开区域发现目标，并按接触信息、位姿收益和位置新颖度选点。
class _geometry_Policy:  # 封装四策略及有限假设信息预测。

    def __init__(self, method, seed, belief, start_kind=0):  # 初始化策略随机源、历史动作与公开栅格。
        (self.method, self.belief) = (method, belief)
        self.rng = _geometry_np.random.RandomState(seed + 1907)
        self.start_kind = start_kind
        self.actions = []
        self.grid = _geometry_public_grid()
        self.decisions = []
        self.target_visits = {}

    def information(self, command):  # 预测候选动作的有限观测互信息和局部位姿奖励。（关键在预测）
        """预测实际可达的停止高度与接触，再计算有限观测通道的互信息。"""
        belief = self.belief
        if not belief.maps:  # 没有候选地图时无法预测信息，返回零互信息、零位姿奖励和零编码数。
            return (0.0, 0.0, 0.0)  # 没有候选地图时无法预测信息，返回零互信息、零位姿奖励和零编码数。
        tool = _geometry_transform(  # 将最多80个当前采用的工具外边界样本放到候选终点位姿，作为工具的当前位姿，后续求接触。
            _geometry_probe_samples(command['kind'], command['female']), command['pose']
        )
        heights = _geometry_np.linspace(42.0, 0.0, 29)  # 在终点上方42至0毫米生成29档预测高度，区别于实际70毫米接近路径。
        samples = (  # 一次展开所有高度下的工具表面点，供材料场批量查询。
            tool[None, :, :] + heights[:, None, None] * _geometry_np.array([0.0, 0.0, 1.0])
        ).reshape(-1, 3)
        codes = []  # 分别收集有限观测编码、联合假设权重及可达位姿奖励。
        weights = []  # 分别收集有限观测编码、联合假设权重及可达位姿奖励。
        pose_gain = []  # 分别收集有限观测编码、联合假设权重及可达位姿奖励。
        rng = _geometry_np.random.RandomState(117)  # 各候选重置同一预测随机源，减少动作评分间的抽样波动。
        for m in belief.maps[:3]:  # 仅取生成列表前3张地图；不是按权重排序后的前三名。
            nearby = [  # 仅预测距探针中心终点平面距离23毫米内的已估计对象。
                e
                for e in m['items']
                if _geometry_np.linalg.norm(e['pose'][:2] - command['pose'][:2]) < 23.0
            ]
            for draw in range(2):  # 每张地图产生原估计及一次对角协方差扰动，共最多6份联合假设。
                items = []  # 准备这份联合假设的局部对象和采样位姿。
                for e in nearby:  # 逐个复制邻近对象，避免改动在线候选地图。
                    pose = e['pose'].copy()  # 复制六维位姿；第一份假设直接使用当前估计。
                    if draw:  # 仅第二份假设加入有限位姿扰动。
                        deviation = _geometry_np.minimum(  # 仅用协方差对角，平移标准差封顶1.5毫米、旋转向量标准差封顶0.2弧度。
                            _geometry_np.sqrt(
                                _geometry_np.maximum(_geometry_np.diag(e['covariance']), 0.0)
                            ),
                            [1.5, 1.5, 1.5, 0.2, 0.2, 0.2],
                        )
                        pose += rng.normal(size=6) * deviation  # 独立扰动六个位姿分量，未采样协方差相关性。
                    items.append((e, pose))  # 保存原估计与本次位姿样本的对应关系。

                def material_at(cloud):  # 依据局部候选对象组合平板、突起和孔的材料场。
                    material = -cloud[:, 2]  # 以板面零高度为边界，板下负场表示背景平板材料。
                    for e, pose in items:  # 根据这份联合假设的邻近对象逐一组合材料。
                        signed = _geometry_field(cloud, e['kind'], pose)  # 求当前对象的多面体模板场，零为表面、负为形状内部。
                        material = (  # 凸体取板上形状与平板并集，凹孔则从背景材料中减去模板空腔。
                            _geometry_np.minimum(material, _geometry_np.maximum(signed, -cloud[:, 2]))
                            if e['male']
                            else _geometry_np.maximum(material, -signed)
                        )
                    return material

                occupied = (material_at(samples).reshape(len(heights), len(tool)) <= 0.0).any(axis=1)  # 若任一工具表面样本进入材料，就标记该预测高度被占据。
                stages = _geometry_np.where(occupied)[0]  # 从高到低收集发生预测材料阻挡的高度档位。
                if not len(stages):  # 处理全部预测高度均未发现阻挡的情况。
                    codes.append((-999, 0))  # 无预测阻挡时写哨兵编码，仍保留该地图二分之一权重并继续下一假设。
                    weights.append(m['weight'] * 0.5)  # 每份联合假设先分得所属地图的一半权重。
                    continue  # 无预测阻挡时写哨兵编码，仍保留该地图二分之一权重并继续下一假设。
                stage = int(stages[0])  # 选择沿下降路径的第一档预测占据位置。
                low = heights[stage]  # 用占据层和其上一层夹住首次阻挡；最高层已占据时区间退化。
                high = heights[max(stage - 1, 0)]  # 用占据层和其上一层夹住首次阻挡；最高层已占据时区间退化。
                for unused in range(7):  # 在采样得到的高度区间内再进行7次二分。
                    mid = (low + high) * 0.5  # 取当前占据界和无占据界的中间高度。
                    if _geometry_np.min(material_at(tool + [0.0, 0.0, mid])) <= 0.0:  # 中间高度有工具样本进入材料，抬高占据侧边界。
                        low = mid  # 中间高度有工具样本进入材料，抬高占据侧边界。
                    else:
                        high = mid  # 中间高度没有占据，降低无占据侧边界。
                stopped = tool + [0.0, 0.0, high]  # 在无占据一侧构造预测停止表面；不作为真实观测输出。
                residual = material_at(stopped)  # 计算预测停止表面各点的材料场残差。
                hit = stopped[_geometry_np.argsort(abs(residual))[:3]]  # 取最多3个残差最小的近接触样本，不保证它们是真实共同边界点。
                feature = False  # 先假定该联合假设只能产生背景停止反馈。
                for e, pose in items:  # 检查预测近接触点是否接近某个局部候选模板。
                    distance = abs(_geometry_field(hit, e['kind'], pose))  # 计算近接触样本到当前候选模板零集的场残差。
                    reachable = hit[distance < 0.25]  # 只保留场绝对值小于0.25毫米的预测可达特征样本。
                    if len(reachable):  # 存在候选特征样本时才计算该对象的位姿奖励。
                        feature = True  # 有限观测编码包含特征接触有无，不包含对象身份或完整坐标。
                        if draw == 0:  # 位姿奖励只在原估计计算一次，扰动位姿不再累加。
                            jacobian = []  # 逐列构造预测接触场对六维位姿的导数。
                            for j in range(6):  # 依次扰动3个平移和3个旋转向量分量。
                                delta = _geometry_np.eye(6)[j] * (0.005 if j < 3 else 0.001)  # 平移采用0.005毫米、旋转向量采用0.001弧度中心差分步长。
                                jacobian.append(  # 用中心差分估计当前位姿分量对可达接触残差的影响。
                                    (
                                        _geometry_field(reachable, e['kind'], pose + delta)
                                        - _geometry_field(reachable, e['kind'], pose - delta)
                                    )
                                    / (2.0 * delta[j])
                                )
                            jacobian = _geometry_np.asarray(jacobian).T  # 组织为可达点数乘6的残差雅可比矩阵。
                            matrix = (  # 构造局部高斯信息矩阵；0.15毫米是设计尺度而非真实接触噪声。
                                _geometry_np.eye(len(reachable))
                                + jacobian.dot(e['covariance']).dot(jacobian.T) / 0.15**2
                            )
                            pose_gain.append(m['weight'] * 0.5 * _geometry_np.linalg.slogdet(matrix)[1])  # 累加原地图权重乘二分之一的对数行列式，未对前3张地图重新归一化。
                codes.append((int(round(high / 0.25)), int(feature)))  # 把停止高度偏移按0.25毫米量化，并附加是否预测到特征接触。
                weights.append(m['weight'] * 0.5)  # 每份联合假设先分得所属地图的一半权重。
        weights = _geometry_np.asarray(weights)  # 离散互信息单独在选中的联合假设内重新归一化权重。
        weights /= weights.sum()  # 离散互信息单独在选中的联合假设内重新归一化权重。
        unique = sorted(set(codes))  # 去重预测观测编码，编码种数用于诊断。
        channel = _geometry_np.full((len(codes), len(unique)), 0.08 / max(1, len(unique)))  # 为每个观测类别加入总计0.08的均匀混淆概率。
        for i, code in enumerate(codes):  # 在当前假设预测的编码上加0.92，得到每行和为1的有限观测通道。
            channel[i, unique.index(code)] += 0.92  # 在当前假设预测的编码上加0.92，得到每行和为1的有限观测通道。
        outcome = weights.dot(channel)  # 对联合假设边缘化，得到动作之后的预测观测分布。
        mutual = _geometry_entropy(outcome) - sum(  # 计算边缘熵减逐联合假设条件熵；并未先合并同一地图的两次位姿预测。
            (w * _geometry_entropy(row) for (w, row) in zip(weights, channel))
        )
        return (max(0.0, mutual), float(sum(pose_gain)), float(len(unique)))

    def next(self, step):  # 在全域发现与局部补采样之间调度并选择下一动作。
        """先发现，再围绕观测簇补采样；IG同时选择接触位置和探针倾角。"""
        if self.method == 'random':  # 随机基线在公开范围均匀选位置，最终终点高度仍由命令生成器固定。
            xyz = self.rng.uniform([5.0, 5.0, -9.0], [115.0, 75.0, 10.0])
            command = _geometry_command_at(xyz, step, self.start_kind, self.rng.randint(4))
        elif self.method == 'raster':
            index = step * 137 % len(self.grid)  # 137与600互素；前600步覆盖整个公开栅格且不重复索引。
            command = _geometry_command_at(
                self.grid[index], step, self.start_kind, step // len(self.grid)
            )
        else:
            belief = self.belief
            groups = _geometry_contact_groups(belief.points)  # 根据全部无分组接触点重新生成空间簇，包括不足5点的簇。
            groups = [g for g in groups if len(g)]  # 局部调度保留所有非空簇，不要求已能拟合模板。
            history = _geometry_np.array(  # 历史按目标尖端平面坐标记账，不把实际停止深度当作覆盖坐标。
                [c.get('target_xy', c['pose'][:2]) for c in self.actions]
            ).reshape(-1, 2)
            distance = (  # 求每个公开栅格点到历史目标的最近平面距离；初始统一取50毫米。
                _geometry_np.full(len(self.grid), 50.0)
                if not len(history)
                else _geometry_cKDTree(history).query(self.grid[:, :2])[0]
            )
            uncovered = distance.copy()  # 以距历史位置的距离作为未覆盖分数。
            for group in groups:
                center = belief.points[group].mean(axis=0)
                uncovered[_geometry_np.linalg.norm(self.grid[:, :2] - center[:2], axis=1) < 11.0] *= 0.05  # 已有簇11毫米范围内的覆盖分数乘0.05，以加强未知区域发现。
            global_point = self.grid[int(_geometry_np.argmax(uncovered))]  # 选择当前覆盖分数最高的公开位置，平分时取第一个。
            coverage = not groups or (len(groups) < 8 and step % 3 == 0)  # 没有簇时始终发现；不足8簇时每三步至少安排一次全域覆盖。
            if groups and len(groups) < 8:  # 尚缺对象时进一步检查已知区域是否达到局部访问配额。
                local_visits = [  # 统计每簇均值周围11毫米内的历史目标数量，不使用真实对象中心。
                    sum(
                        (
                            _geometry_np.linalg.norm(
                                c.get('target_xy', c['pose'][:2]) - belief.points[g, :2].mean(axis=0)
                            )
                            < 11.0
                            for c in self.actions
                        )
                    )
                    for g in groups
                ]
                if all((v >= 40 for v in local_visits)):  # 全部已知簇附近均访问40次以上时优先继续发现未知区域。
                    coverage = True  # 全部已知簇附近均访问40次以上时优先继续发现未知区域。
            if coverage:  # 全域发现分支跳过信息增益候选评分。
                command = _geometry_command_at(global_point, step, self.start_kind, 0)  # 全域覆盖使用竖直圆锥尖端，方向编号固定为0。
                record = dict(  # 将覆盖动作单独标记；这里的信息项为占位零，未做实际IG预测。
                    mi=0.0,
                    pose=0.0,
                    novelty=float(_geometry_np.max(uncovered) / 12.0),
                    score=float(_geometry_np.max(uncovered)),
                    distinct=0.0,
                    coverage=True,
                )
            else: ##局部探索阶段
                priorities = []  # 局部阶段先比较簇优先级，再只为所选一个簇生成候选。
                for group in groups:
                    center = belief.points[group].mean(axis=0)
                    track_index = (  # 找与当前空间簇均值最近的拟合轨迹；无轨迹时用-1。
                        int(
                            _geometry_np.argmin(
                                [_geometry_np.linalg.norm(t['center'] - center) for t in belief.tracks]
                            )
                        )
                        if belief.tracks
                        else -1
                    )
                    track = belief.tracks[track_index] if track_index >= 0 else None  # 保留最近拟合轨迹供后续协方差、残差和确认状态检查。
                    visit = sum(  # 统计当前调度中心十一毫米邻域的历史目标次数。
                        (
                            _geometry_np.linalg.norm(c.get('target_xy', c['pose'][:2]) - center[:2])
                            < 11.0
                            for c in self.actions
                        )
                    )
                    priority = 40.0 / (len(group) + 2.0) + 2.0 / _geometry_np.sqrt(visit + 1.0) + 2.0  # 少点簇、少访问簇具有更高基础优先级。
                    if track is not None and _geometry_np.linalg.norm(track['center'] - center) < 8.0:  # 仅在拟合轨迹中心距当前簇均值8毫米内时使用其定位质量。
                        estimate = next((e for e in belief.estimates if e['track'] == track_index), None)  # 从当前候选地图中查找对应模板；不存在时使用缺省值。
                        if estimate is not None:  # 该轨迹未被库存指派拒绝时才使用位姿不确定性。
                            pv = _geometry_np.trace(  # 汇总平移方差及已剔除对称旋转的可观测方向方差。
                                estimate['covariance'][:3, :3]
                            ) + 20.0 * _geometry_orientation_variance(estimate)
                            priority += min(2.0, pv) - 2.0 + min(2.0, estimate['cost'] * 20.0)  # 按位姿方差和拟合残差修正优先级，各修正均限制幅度。
                            if estimate.get('confirmed', False) and len(group) >= 18:  # 接受且已有18个点的簇保留少量复查机会，将其优先级降至4%。
                                priority *= 0.04  # 接受且已有18个点的簇保留少量复查机会，将其优先级降至4%。
                    priorities.append(priority)  # 记录该空间簇的局部补采样优先级。
                group = groups[int(_geometry_np.argmax(priorities))]  # 本步只围绕优先级最高的一个簇搜索局部动作。
                cloud = belief.points[group]  # 取所选簇点云并准备候选中心；高度随后会被固定终点覆盖。
                center = cloud.mean(axis=0)  # 取所选簇点云并准备候选中心；高度随后会被固定终点覆盖。
                center[:2] = (  # 平面中心改用接触投影包围盒中点，减小单侧观测均值偏移。
                    _geometry_np.max(cloud[:, :2], axis=0) + _geometry_np.min(cloud[:, :2], axis=0)
                ) * 0.5
                visit = sum(  # 统计当前调度中心十一毫米邻域的历史目标次数。
                    (
                        _geometry_np.linalg.norm(c.get('target_xy', c['pose'][:2]) - center[:2]) < 11.0
                        for c in self.actions
                    )
                )
                points = []  # 准备十八个局部候选锥尖目标位置。
                extent = float(  # 半个最大投影跨度加1毫米，并截断到2.5至7毫米。
                    _geometry_np.clip(
                        _geometry_np.max(_geometry_np.ptp(cloud[:, :2], axis=0)) * 0.5 + 1.0, 2.5, 7.0
                    )
                )
                for j in range(18):  # 生成18个位置候选，并非18乘5个位置朝向组合。
                    angle = (visit + j) * 2.399963  # 以黄金角和访问次数推进局部采样方位。
                    radius = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25][(visit + j) % 6] * extent  # 轮换中心至1.25倍尺度的六档半径，兼顾孔心和周边。
                    points.append(  # 在当前簇平面包围盒中心附近生成一个候选尖端目标。
                        center
                        + _geometry_np.array(
                            [radius * _geometry_np.cos(angle), radius * _geometry_np.sin(angle), 0.0]
                        )
                    )
                points = _geometry_np.asarray(points)  # 限制尖端目标在探索范围内；不等于保证整个倾斜工具包围盒在域内。
                points[:, :2] = _geometry_np.clip(points[:, :2], [1.0, 1.0], [119.0, 79.0])  # 限制尖端目标在探索范围内；不等于保证整个倾斜工具包围盒在域内。
                novelty = (  # 距历史目标达到2毫米的新位置获得满额位置新颖性1。
                    _geometry_np.ones(len(points))
                    if not len(history)
                    else _geometry_np.clip(
                        _geometry_cKDTree(history).query(points[:, :2])[0] / 2.0, 0.0, 1.0
                    )
                )
                if self.method == 'frontier':  # 局部前沿基线直接选择位置新颖性最高的候选。
                    index = int(_geometry_np.argmax(novelty))  # 前沿基线不调用互信息预测器。
                    command = _geometry_command_at(points[index], step, self.start_kind, visit % 5)  # 前沿基线所选位置的倾角按访问次数轮换。
                    record = None  # 前沿基线不写入IG专用诊断。
                else: ##基础的IG策略
                    records = []  # IG分支缓存十八个候选的完整命令及效用分量。
                    commands = []  # IG分支缓存十八个候选的完整命令及效用分量。
                    for j, point in enumerate(points):  # 逐一评价当前簇的18个位置。
                        trial = _geometry_command_at(point, step, self.start_kind, (visit + j) % 5)  # 每位置绑定一个轮换倾角；没有对该位置穷举全部倾角。
                        (mi, pose, distinct) = self.information(trial)  # 预测联合假设互信息、局部位姿奖励与不同观测编码数。
                        score = mi + 0.1 * pose + 0.5 * novelty[j]  # 按互信息加0.10倍位姿项加0.5倍位置新颖性合成局部效用。
                        records.append(  # 保留当前候选的评分分量；这是局部预测而非全风险的实际下降量。
                            dict(
                                mi=mi,
                                pose=pose,
                                novelty=float(novelty[j]),
                                score=float(score),
                                distinct=distinct,
                                coverage=False,
                            )
                        )
                        commands.append(trial)  # 保存与这份评分严格对应的候选动作。
                    index = int(_geometry_np.argmax([r['score'] for r in records]))
                    command = commands[index]
                    record = records[index]
            if self.method == 'information_gain':  # 只有IG记录覆盖或局部动作的信息预测，用于后续诊断图。
                self.decisions.append(record)  # 只有IG记录覆盖或局部动作的信息预测，用于后续诊断图。
        self.actions.append(command)  # 将最终命令加入历史，下一步覆盖与局部新颖性据此计算。
        return command


def _geometry_pose_error(estimated, true, kind):  # 评价中心误差和考虑形状对称性的角度误差。
    center = float(_geometry_np.linalg.norm(estimated[:3] - true[:3]))
    if kind == 2:  # 球体全部旋转等价，只评价球心误差。
        return (center, 0.0)  # 球体SO(3)旋转不可观测，整个旋转群视为等价。
    (a, b) = (_geometry_rotation(estimated[3:]), _geometry_rotation(true[3:]))
    if kind in [0, 1]:  # 圆柱和圆锥忽略绕自身对称轴的旋转，仅比较轴方向。
        dot = _geometry_np.dot(a[:, 2], b[:, 2])
        if kind == 0:  # 等端圆柱还允许轴方向正负互换，圆锥则不能翻转。
            dot = abs(dot)  # 封闭等端圆柱的轴向正负也等价。
        angle = _geometry_np.arccos(_geometry_np.clip(dot, -1.0, 1.0))
    else:
        angle = _geometry_np.arccos(
            _geometry_np.clip((_geometry_np.trace(a.T.dot(b)) - 1.0) * 0.5, -1.0, 1.0)
        )
    return (center, float(_geometry_np.rad2deg(angle)))


def _geometry_evaluate(belief, scene):  # 离线使用真值评价MAP定位与接受判据。
    true = {site['kind']: site for site in scene}
    (correct, confirmed_correct, accepted, centers, angles) = (0, 0, 0, [], [])
    for estimate in belief.estimates:
        (error, angle) = _geometry_pose_error(
            estimate['pose'], true[estimate['kind']]['pose'], estimate['kind']
        )
        centers.append(error)
        angles.append(angle)
        passed = bool(
            error < 1.0 and angle < 5.0 and (estimate['male'] == true[estimate['kind']]['male'])
        )
        correct += int(passed)  # 累计或修正同时满足类型、凹凸角色、中心和角度容差的对象数量或标记。
        accepted += int(estimate.get('confirmed', False))  # 累计或修正在线接受判据通过的对象数。
        confirmed_correct += int(passed and estimate.get('confirmed', False))  # 累计或修正被接受且经离线真值确认正确的对象数。
    return dict(
        located=correct,
        complete=correct == 8,
        confirmed_located=confirmed_correct,
        accepted=accepted,
        seen_estimates=len(belief.estimates),
        center_error=float(_geometry_np.mean(centers)) if centers else float('nan'),
        angle_error=float(_geometry_np.mean(angles)) if angles else float('nan'),
    )


def _geometry_finish(fig, output, name):  # 统一排版并保存PNG后关闭图形。
    fig.tight_layout()  # 自动调整图面留白和子图间距。
    fig.savefig(str(output / name), dpi=150)  # 将当前图保存为结果目录中的PNG。
    _geometry_plt.close(fig)  # 释放当前图形或图像对象，避免批量绘图累积内存。


def _geometry_representation_benchmark(output):  # 对同一多面体比较隐式场、点云和体素查询。
    """同时比较查询时间、构建时间、距离误差和载荷；不只比较理论复杂度。"""
    rng = _geometry_np.random.RandomState(621)
    queries = rng.uniform(-11.0, 11.0, (3500, 3))
    kind = 7
    surface = []
    for part in _geometry_POLY_TEMPLATES[kind]:
        triangles = part['vertices'][part['faces']]
        for u in _geometry_np.linspace(0.0, 1.0, 9):  # 遍历三角形第一个重心插值系数，构建统一多面体表面点云。
            for v in _geometry_np.linspace(0.0, 1.0 - u, 9):  # 遍历第二个重心插值系数，剩余系数为1减前两项。
                surface.extend(  # 把本轮生成的各项补入来自同一有限多面体边界的基准表面点。
                    (
                        u * triangles[:, 0] + v * triangles[:, 1] + (1.0 - u - v) * triangles[:, 2]
                    ).tolist()
                )
    surface = _geometry_np.asarray(surface)
    surface = surface[abs(_geometry_poly_field(surface, kind)) < 1e-07]
    samples = _geometry_voxel_unique(surface, 0.25, 12000)
    tick = _geometry_time.perf_counter()
    tree = _geometry_cKDTree(samples)
    tree_build = _geometry_time.perf_counter() - tick
    tick = _geometry_time.perf_counter()
    exact = _geometry_np.abs(_geometry_field(queries, kind))
    analytic_time = _geometry_time.perf_counter() - tick
    tick = _geometry_time.perf_counter()
    cloud_distance = tree.query(queries)[0]
    cloud_time = _geometry_time.perf_counter() - tick
    side = 64
    axis = _geometry_np.linspace(-12.0, 12.0, side)
    tick = _geometry_time.perf_counter()
    grid_points = _geometry_np.stack(_geometry_np.meshgrid(axis, axis, axis, indexing='ij'), axis=-1)
    grid = _geometry_field(grid_points, kind).astype(_geometry_np.float32)
    voxel_build = _geometry_time.perf_counter() - tick
    tick = _geometry_time.perf_counter()
    voxel_distance = _geometry_np.abs(
        _geometry_map_coordinates(
            grid, ((queries + 12.0) * (side - 1) / 24.0).T, order=1, mode='nearest'
        )
    )
    voxel_time = _geometry_time.perf_counter() - tick
    rows = [
        dict(
            name='Halfspace CSG',
            milliseconds=analytic_time * 1000.0,
            build_ms=0.0,
            kib=sum(
                (
                    value.nbytes
                    for part in _geometry_POLY_TEMPLATES[kind]
                    for value in part.values()
                    if isinstance(value, _geometry_np.ndarray)
                )
            )
            / 1024.0,
            error=0.0,
        ),
        dict(
            name='Surface cloud + KD',
            milliseconds=cloud_time * 1000.0,
            build_ms=tree_build * 1000.0,
            kib=samples.nbytes / 1024.0,
            error=float(_geometry_np.mean(abs(cloud_distance - exact))),
        ),
        dict(
            name='64 cubed SDF',
            milliseconds=voxel_time * 1000.0,
            build_ms=voxel_build * 1000.0,
            kib=grid.nbytes / 1024.0,
            error=float(_geometry_np.mean(abs(voxel_distance - exact))),
        ),
    ]
    (fig, axes) = _geometry_plt.subplots(1, 3, figsize=(12, 4))
    for ax, key, label in zip(
        axes,
        ['milliseconds', 'kib', 'error'],
        [
            '3500 distance queries [ms]',
            'Data payload [KiB, excludes index]',
            'MAE versus analytic field [mm]',
        ],
    ):
        ax.bar(range(3), [row[key] for row in rows], color=['#438a68', '#6388ad', '#d49a35'])  # 绘制分组或方法对照柱状图。
        ax.set_xticks(range(3))
        ax.set_xticklabels([row['name'] for row in rows], rotation=20, ha='right', fontsize=8)
        ax.set_ylabel(label)
    _geometry_finish(fig, output, 'representation_benchmark.png')  # 统一排版并保存PNG后关闭图形。
    return rows


def _geometry_poly_wire(axis, polygons, color, alpha=1.0, linewidth=0.65, zfilter=None):  # 绘制经高度半空间裁剪的实体棱线。
    """独立、连续的实体棱线；不再用稀疏散点伪装几何轮廓。"""
    segments = []
    for poly in polygons:  # 遍历待展示的每一个凸多面体。
        for a, b in poly['edges']:
            segment = poly['vertices'][[a, b]]
            if zfilter is not None:
                keep = segment[:, 2] * zfilter >= 0.0
                if not _geometry_np.any(keep):
                    continue  # 跳过无效或无需进一步处理的当前项。
                if not _geometry_np.all(keep):
                    i = int(_geometry_np.where(~keep)[0][0])
                    t = segment[0, 2] / (segment[0, 2] - segment[1, 2])
                    segment[i] = segment[0] + t * (segment[1] - segment[0])
            segments.append(segment)
    axis.add_collection3d(  # 把真实实体棱线段集合加入三维坐标系。
        _geometry_Line3DCollection(segments, colors=color, linewidths=linewidth, alpha=alpha)
    )


def _geometry_axes_3d(axis, local=None):  # 设置全局或局部三维坐标范围与视角。
    if local is None:
        axis.set(xlim=(0, 120), ylim=(0, 80), zlim=(-20, 30))
    else:
        (lo, hi) = local
        center = (lo + hi) * 0.5
        radius = max(_geometry_np.max(hi - lo) * 0.6, 5.0)
        axis.set(
            xlim=(center[0] - radius, center[0] + radius),
            ylim=(center[1] - radius, center[1] + radius),
            zlim=(center[2] - radius, center[2] + radius),
        )
    axis.set(xlabel='x [mm]', ylabel='y [mm]', zlabel='z [mm]')
    axis.view_init(32, -58)  # 统一三维图的观察仰角和方位角。
    axis.tick_params(labelsize=7)  # 设置三维图刻度字号以减少遮挡。


def _geometry_draw_scene(axis, scene, estimates=None, points=None, labels=None, command=None):  # 组合绘制真实场景、估计轮廓、点云与探针中心。
    for site in scene:
        polygons = [_geometry_move_poly(p, site['pose']) for p in _geometry_POLY_TEMPLATES[site['kind']]]
        _geometry_poly_wire(  # 绘制经高度半空间裁剪的实体棱线。
            axis,
            polygons,
            '#31556c' if site['male'] else '#ae6d30',
            0.7,
            0.6,
            1.0 if site['male'] else -1.0,
        )
        axis.text(site['pose'][0], site['pose'][1], 19.0, str(site['kind']), fontsize=8)  # 给环境对象标出模板编号，标签仅用于离线展示。
    if points is not None and len(points):
        axis.scatter(  # 绘制接触点或指标关系散点。
            points[:, 0],
            points[:, 1],
            points[:, 2],
            c=labels,
            cmap='tab10',
            vmin=-1,
            vmax=8,
            s=14,
            edgecolors='k',
            linewidths=0.15,
            depthshade=False,
        )
    if estimates:
        for estimate in estimates:
            polygons = [
                _geometry_move_poly(p, estimate['pose'])
                for p in _geometry_POLY_TEMPLATES[estimate['kind']]
            ]
            _geometry_poly_wire(axis, polygons, '#c23149', 0.9, 0.9)  # 绘制经高度半空间裁剪的实体棱线。
    if command is not None:
        pose = command.get('executed_pose', command['pose'])
        axis.scatter(  # 绘制接触点或指标关系散点。
            [pose[0]], [pose[1]], [pose[2]], c='#e5a629', s=65, edgecolors='k', depthshade=False
        )
    _geometry_axes_3d(axis)  # 设置全局或局部三维坐标范围与视角。


def _geometry_geometry_gallery(output, scene):  # 逐类展示当前凹凸配置的环境几何。
    fig = _geometry_plt.figure(figsize=(13, 9))
    for i, site in enumerate(sorted(scene, key=lambda x: x['kind'])):
        axis = fig.add_subplot(2, 4, i + 1, projection='3d')
        pose = site['pose'].copy()
        pose[:3] = [0.0, 0.0, 2.0 if site['male'] else -2.0]
        polygons = [_geometry_move_poly(p, pose) for p in _geometry_POLY_TEMPLATES[site['kind']]]
        _geometry_poly_wire(  # 绘制经高度半空间裁剪的实体棱线。
            axis,
            polygons,
            '#31556c' if site['male'] else '#ae6d30',
            1.0,
            0.85,
            1.0 if site['male'] else -1.0,
        )
        _geometry_axes_3d(  # 设置全局或局部三维坐标范围与视角。
            axis, (_geometry_np.array([-12.0, -12.0, -15.0]), _geometry_np.array([12.0, 12.0, 15.0]))
        )
        axis.set_title(  # 标注当前图的实验条件、几何角色或评价指标。
            ('{}: {}\n' '{}').format(
                site['kind'],
                _geometry_NAMES[site['kind']],
                'solid above plate' if site['male'] else 'cavity below plate',
            ),
            fontsize=9,
        )
    _geometry_finish(fig, output, 'environment_geometry.png')  # 统一排版并保存PNG后关闭图形。


def _geometry_tool_gallery(output):  # 展示八类探针的公头与母头外壳内腔。
    fig = _geometry_plt.figure(figsize=(18, 8))
    for kind in range(8):
        for row, female in enumerate([False, True]):  # 每个模板分别画公头和母头；这里只是几何展示，不表示运行中切换工具。
            axis = fig.add_subplot(2, 8, row * 8 + kind + 1, projection='3d')
            if not female:
                _geometry_poly_wire(axis, _geometry_POLY_TEMPLATES[kind], '#337b9a', 1.0, 0.7)  # 绘制经高度半空间裁剪的实体棱线。
            else:
                outer = _geometry_primitive_poly(
                    _geometry_primitive('cylinder', 14.0, 7.0, (0.0, 0.0, 7.0))
                )
                _geometry_poly_wire(axis, [outer], '#b48225', 0.6, 0.6)  # 绘制经高度半空间裁剪的实体棱线。
                _geometry_poly_wire(  # 绘制经高度半空间裁剪的实体棱线。
                    axis, _geometry_POLY_TEMPLATES[kind], '#b43b57', 1.0, 0.65, zfilter=1.0
                )
            _geometry_axes_3d(  # 设置全局或局部三维坐标范围与视角。
                axis, (_geometry_np.array([-15.0, -15.0, -8.0]), _geometry_np.array([15.0, 15.0, 16.0]))
            )
            axis.set_title(  # 标注当前图的实验条件、几何角色或评价指标。
                ('{}\n' '{}').format(
                    _geometry_NAMES[kind], 'female shell + cavity' if female else 'male tool'
                ),
                fontsize=8,
            )
            axis.set_xticklabels([])
            axis.set_yticklabels([])
            axis.set_zticklabels([])
    _geometry_finish(fig, output, 'probe_geometry.png')  # 统一排版并保存PNG后关闭图形。


def _geometry_replay_frame(row, index):  # 绘制环境、实际探针、新增接触和估计的四窗回放帧。
    frame = row['example']['frames'][index]
    scene = row['example']['scene']
    fig = _geometry_plt.figure(figsize=(12, 9), dpi=75)
    axis = fig.add_subplot(2, 2, 1, projection='3d')
    _geometry_draw_scene(axis, scene, command=frame['command'])  # 组合绘制真实场景、估计轮廓、点云与探针中心。
    axis.set_title('A | Environment only + actual tool center', fontsize=10)  # 标注当前图的实验条件、几何角色或评价指标。
    axis = fig.add_subplot(2, 2, 2, projection='3d')
    pose = frame['command']['executed_pose']
    (kind, female) = (frame['command']['kind'], frame['command']['female'])
    if female:
        outer = _geometry_primitive_poly(_geometry_primitive('cylinder', 14.0, 7.0, (0.0, 0.0, 7.0)))
        _geometry_poly_wire(axis, [_geometry_move_poly(outer, pose)], '#a87722', 0.85, 1.0)  # 绘制经高度半空间裁剪的实体棱线。
        _geometry_poly_wire(  # 绘制经高度半空间裁剪的实体棱线。
            axis,
            [_geometry_move_poly(p, pose) for p in _geometry_POLY_TEMPLATES[kind]],
            '#b83b56',
            0.9,
            0.65,
        )
    else:
        _geometry_poly_wire(  # 绘制经高度半空间裁剪的实体棱线。
            axis,
            [_geometry_move_poly(p, pose) for p in _geometry_POLY_TEMPLATES[kind]],
            '#bd8c20',
            1.0,
            1.1,
        )
    if len(frame['latest']):
        cloud = frame['latest']  # 绘制接触点或指标关系散点。
        axis.scatter(cloud[:, 0], cloud[:, 1], cloud[:, 2], c='red', s=90, marker='*', depthshade=False)  # 绘制接触点或指标关系散点。
    _geometry_axes_3d(axis, (pose[:3] - [16.0, 16.0, 10.0], pose[:3] + [16.0, 16.0, 17.0]))  # 设置全局或局部三维坐标范围与视角。
    axis.set_title(  # 标注当前图的实验条件、几何角色或评价指标。
        'B | Executed tool + exact new contacts ({})'.format(len(frame['latest'])), fontsize=10
    )
    axis = fig.add_subplot(2, 2, 3, projection='3d')
    cloud = frame['points']
    if len(cloud):
        axis.scatter(  # 绘制接触点或指标关系散点。
            cloud[:, 0],
            cloud[:, 1],
            cloud[:, 2],
            c=frame['labels'],
            cmap='tab10',
            vmin=-1,
            vmax=8,
            s=25,
            edgecolors='k',
            linewidths=0.2,
            depthshade=False,
        )
    _geometry_axes_3d(axis)  # 设置全局或局部三维坐标范围与视角。
    axis.set_title('C | Accumulated contact cloud (no true contours)', fontsize=10)  # 标注当前图的实验条件、几何角色或评价指标。
    axis = fig.add_subplot(2, 2, 4, projection='3d')
    for estimate in frame['estimates']:
        color = _geometry_plt.cm.tab10(estimate['kind'] / 9.0)
        _geometry_poly_wire(  # 绘制经高度半空间裁剪的实体棱线。
            axis,
            [
                _geometry_move_poly(p, estimate['pose'])
                for p in _geometry_POLY_TEMPLATES[estimate['kind']]
            ],
            color,
            0.9,
            0.8,
        )
        selected = cloud[frame['labels'] == estimate['kind']]
        if len(selected):
            axis.scatter(  # 绘制接触点或指标关系散点。
                selected[:, 0],
                selected[:, 1],
                selected[:, 2],
                c=[color],
                s=30,
                edgecolors='k',
                linewidths=0.25,
                depthshade=False,
            )
    _geometry_axes_3d(axis)  # 设置全局或局部三维坐标范围与视角。
    axis.set_title('D | Estimated shapes + assigned cloud (no truth)', fontsize=10)  # 标注当前图的实验条件、几何角色或评价指标。
    fig.suptitle(  # 为整张回放图标明策略、步数、凹凸比例与工具。
        '{} | step {} | holes:solids = {}:{} | tool {}'.format(
            row['method'],
            frame['step'],
            8 - row['solid_count'],
            row['solid_count'],
            _geometry_NAMES[kind],
        ),
        fontsize=12,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])  # 自动调整图面留白和子图间距。
    return fig


def _geometry_plot_examples(output, rows):  # 为代表运行保存末态对照、回放GIF及细节图。
    examples = [row for row in rows if row['example'] is not None]
    if not examples:
        return
    anchor = examples[0]['solid_count']
    examples = [row for row in examples if row['solid_count'] == anchor]
    _geometry_geometry_gallery(output, examples[0]['example']['scene'])  # 逐类展示当前凹凸配置的环境几何。
    count = min(4, len(examples))
    columns = min(2, count)
    panels = (count + columns - 1) // columns
    fig = _geometry_plt.figure(figsize=(7 * columns, 5 * panels))
    for i, row in enumerate(examples[:4]):
        axis = fig.add_subplot(panels, columns, i + 1, projection='3d')
        frame = row['example']['frames'][-1]
        _geometry_draw_scene(  # 组合绘制真实场景、估计轮廓、点云与探针中心。
            axis,
            row['example']['scene'],
            frame['estimates'],
            frame['points'],
            frame['labels'],
            frame['command'],
        )
        axis.set_title('{} | located {}/8'.format(row['method'], row['final_located']))  # 标注当前图的实验条件、几何角色或评价指标。
    _geometry_finish(fig, output, 'scene_comparison.png')  # 统一排版并保存PNG后关闭图形。
    for row in examples[:4]:
        frames = []
        try:  # 尝试构造凸包，显式处理数值退化而不静默丢失材料。
            for index in range(len(row['example']['frames'])):
                fig = _geometry_replay_frame(row, index)
                fig.canvas.draw()  # 渲染回放画布，准备提取RGB帧。
                bitmap = _geometry_Image.frombytes(
                    'RGB', fig.canvas.get_width_height(), fig.canvas.tostring_rgb()
                )
                frames.append(bitmap.convert('P', palette=_geometry_Image.ADAPTIVE, colors=128))
                bitmap.close()  # 释放当前图形或图像对象，避免批量绘图累积内存。
                _geometry_plt.close(fig)  # 释放当前图形或图像对象，避免批量绘图累积内存。
            frames[0].save(  # 把内存抽帧编码为可循环播放的GIF。
                str(output / ('exploration_' + row['method'] + '.gif')),
                save_all=True,
                append_images=frames[1:],
                duration=240,
                loop=0,
                optimize=True,
            )
            fig = _geometry_replay_frame(row, len(row['example']['frames']) - 1)
            fig.savefig(str(output / ('detail_' + row['method'] + '.png')), dpi=115)  # 将当前图保存为结果目录中的PNG。
            _geometry_plt.close(fig)  # 释放当前图形或图像对象，避免批量绘图累积内存。
        finally:  # 无论成功或异常都执行清理并恢复共享绑定。
            for frame in frames:  # 释放当前图形或图像对象，避免批量绘图累积内存。
                frame.close()  # 释放当前图形或图像对象，避免批量绘图累积内存。


def _geometry_summary_plots(output, rows, budget, ratios):  # 按真实运行数据绘制定位、风险和代价统计图。
    (fig, axes) = _geometry_plt.subplots(1, 3, figsize=(14, 4))
    for method in _geometry_METHODS:
        selected = [row for row in rows if row['method'] == method]
        for ax, key in zip(axes[:2], ['risk', 'located']):
            values = _geometry_np.array([row[key] for row in selected])
            mean = values.mean(axis=0)
            error = values.std(axis=0)
            ax.plot(range(budget + 1), mean, color=_geometry_COLORS[method], label=method)  # 绘制当前指标的曲线。
            ax.fill_between(  # 以阴影展示运行标准差，不当作独立布局置信区间。
                range(budget + 1), mean - error, mean + error, color=_geometry_COLORS[method], alpha=0.1
            )
        first = [row['first'] if row['first'] is not None else budget + 1 for row in selected]
        axes[2].bar(  # 绘制分组或方法对照柱状图。
            _geometry_METHODS.index(method), _geometry_np.mean(first), color=_geometry_COLORS[method]
        )
    axes[0].set(xlabel='Actions', ylabel='Internal composite uncertainty')
    axes[1].set(xlabel='Actions', ylabel='Correct shape and symmetry-aware pose / 8')
    axes[2].set(
        xticks=range(len(_geometry_METHODS)), ylabel='First all-object localization, failures = B+1'
    )
    axes[2].set_xticklabels(_geometry_METHODS, rotation=25, ha='right')
    axes[0].legend(fontsize=8)  # 显示当前方法或MAP与接受结果的图例。
    _geometry_finish(fig, output, 'overall_comparison.png')  # 统一排版并保存PNG后关闭图形。
    (fig, axes) = _geometry_plt.subplots(1, 3, figsize=(14, 4))
    for method in _geometry_METHODS:
        group = [r for r in rows if r['method'] == method]  # 取当前方法的全部运行记录，这里的group不是接触点簇。
        correct = _geometry_np.array([r['located'] for r in group])
        confirmed = _geometry_np.array([r['confirmed_located'] for r in group])
        accepted = _geometry_np.array([r['accepted'] for r in group])
        axes[0].plot(  # 绘制当前指标的曲线。
            range(budget + 1), correct.mean(axis=0), c=_geometry_COLORS[method], label=method + ' MAP'
        )
        axes[0].plot(  # 绘制当前指标的曲线。
            range(budget + 1),
            confirmed.mean(axis=0),
            '--',
            c=_geometry_COLORS[method],
            label=method + ' accepted',
        )
        axes[1].plot(  # 绘制当前指标的曲线。
            range(budget + 1),
            (accepted - confirmed).mean(axis=0),
            c=_geometry_COLORS[method],
            label=method,
        )
        x = _geometry_METHODS.index(method)
        axes[2].bar(x - 0.15, float(correct[:, -1].mean()), width=0.3, color=_geometry_COLORS[method])  # 绘制分组或方法对照柱状图。
        axes[2].bar(  # 绘制分组或方法对照柱状图。
            x + 0.15,
            float(confirmed[:, -1].mean()),
            width=0.3,
            color=_geometry_COLORS[method],
            alpha=0.45,
        )
    axes[0].set(xlabel='Actions', ylabel='Correct objects / 8')
    axes[0].legend(fontsize=6)  # 显示当前方法或MAP与接受结果的图例。
    axes[1].set(xlabel='Actions', ylabel='Accepted but incorrect objects / 8')
    axes[2].set(ylabel='Final correct MAP / accepted', xticks=range(len(_geometry_METHODS)))
    axes[2].set_xticklabels(_geometry_METHODS, rotation=20, ha='right', fontsize=8)
    _geometry_finish(fig, output, 'localization_reliability.png')  # 统一排版并保存PNG后关闭图形。
    (fig, axes) = _geometry_plt.subplots(2, 3, figsize=(13, 7))
    for axis, key in zip(
        axes.ravel(), ['overall', 'association', 'pose', 'missing', 'partition', 'unexplained']
    ):
        for method in _geometry_METHODS:
            data = _geometry_np.array(
                [[u[key] for u in row['uncertainty']] for row in rows if row['method'] == method]
            )
            axis.plot(range(budget + 1), data.mean(axis=0), c=_geometry_COLORS[method], label=method)  # 绘制当前指标的曲线。
        axis.set(title=key, xlabel='Actions')
    axes[0, 0].legend(fontsize=7)  # 显示当前方法或MAP与接受结果的图例。
    _geometry_finish(fig, output, 'uncertainty_components.png')  # 统一排版并保存PNG后关闭图形。
    (fig, axes) = _geometry_plt.subplots(1, 3, figsize=(14, 4))
    for method in _geometry_METHODS:
        groups = [
            [row for row in rows if row['method'] == method and row['solid_count'] == ratio]
            for ratio in ratios
        ]
        ys = [
            [_geometry_np.mean([row['final_complete'] for row in group]) for group in groups],
            [_geometry_np.mean([row['final_located'] for row in group]) for group in groups],
            [_geometry_np.mean([row['risk_auc'] for row in group]) for group in groups],
        ]
        for axis, y in zip(axes, ys):
            axis.plot(ratios, y, 'o-', c=_geometry_COLORS[method], label=method)  # 绘制当前指标的曲线。
    for axis, label in zip(
        axes, ['All-eight localization fraction', 'Correctly localized objects / 8', 'Internal risk AUC']
    ):
        axis.set(xlabel='Solids (holes = 8 - solids)', ylabel=label, xticks=ratios)
    axes[0].legend(fontsize=7)  # 显示当前方法或MAP与接受结果的图例。
    _geometry_finish(fig, output, 'ratio_comparison.png')  # 统一排版并保存PNG后关闭图形。
    (fig, axes) = _geometry_plt.subplots(1, 2, figsize=(11, 4))
    for axis, key, label in zip(
        axes,
        ['mean_step_seconds', 'retained_points'],
        ['Mean seconds / action', 'Retained voxel points'],
    ):
        axis.bar(  # 绘制分组或方法对照柱状图。
            range(len(_geometry_METHODS)),
            [
                _geometry_np.mean([row[key] for row in rows if row['method'] == method])
                for method in _geometry_METHODS
            ],
            color=[_geometry_COLORS[m] for m in _geometry_METHODS],
        )
        axis.set_xticks(range(len(_geometry_METHODS)))
        axis.set_xticklabels(_geometry_METHODS, rotation=20, ha='right')
        axis.set_ylabel(label)
    _geometry_finish(fig, output, 'runtime_and_memory.png')  # 统一排版并保存PNG后关闭图形。
    ig = [
        decision for row in rows if row['method'] == 'information_gain' for decision in row['decisions']
    ]
    (fig, axes) = _geometry_plt.subplots(1, 2, figsize=(11, 4))
    if ig:
        axes[0].hist([d['mi'] for d in ig], bins=20, color=_geometry_COLORS['information_gain'])  # 统计所选动作预测信息的分布。
        axes[0].set(xlabel='Predicted discrete map MI [nats]', ylabel='Executed actions')
        axes[1].scatter([d['pose'] for d in ig], [d['mi'] for d in ig], s=8, alpha=0.3)  # 绘制接触点或指标关系散点。
        axes[1].set(xlabel='Local Gaussian pose information [nats]', ylabel='Discrete map MI [nats]')
    _geometry_finish(fig, output, 'information_gain_diagnostics.png')  # 统一排版并保存PNG后关闭图形。
    (fig, axes) = _geometry_plt.subplots(1, 2, figsize=(13, 4))
    for method in _geometry_METHODS:
        error_rows = [e for row in rows if row['method'] == method for e in row['errors']]
        rates = [
            _geometry_np.mean([e['correct'] for e in error_rows if e['kind'] == kind])
            for kind in range(8)
        ]
        axes[0].plot(range(8), rates, 'o-', color=_geometry_COLORS[method], label=method)  # 绘制当前指标的曲线。
        mode = [
            sum((row['contact_counts'].count(count) for row in rows if row['method'] == method))
            for count in range(4)
        ]
        axes[1].bar(  # 绘制分组或方法对照柱状图。
            _geometry_np.arange(4) + (_geometry_METHODS.index(method) - 1.5) * 0.19,
            mode,
            width=0.18,
            color=_geometry_COLORS[method],
            label=method,
        )
    axes[0].set_xticks(range(8))
    axes[0].set_xticklabels(_geometry_NAMES, rotation=35, ha='right', fontsize=8)
    axes[0].set_ylabel('Correctly localized fraction per template')
    axes[0].legend(fontsize=7)  # 显示当前方法或MAP与接受结果的图例。
    axes[1].set_xticks(range(4))
    axes[1].set_xticklabels(['0', '1', '2', '3'])
    axes[1].set_ylabel('Actions by number of exact contacts')
    _geometry_finish(fig, output, 'shape_and_contact_diagnostics.png')  # 统一排版并保存PNG后关闭图形。
    (fig, axes) = _geometry_plt.subplots(
        1, len(sorted({r['start_kind'] for r in rows})), figsize=(11, 4), squeeze=False
    )
    for axis, kind in zip(axes.ravel(), sorted({r['start_kind'] for r in rows})):
        values = [
            _geometry_np.mean(
                [r['final_located'] for r in rows if r['start_kind'] == kind and r['method'] == method]
            )
            for method in _geometry_METHODS
        ]
        axis.bar(  # 绘制分组或方法对照柱状图。
            range(len(_geometry_METHODS)), values, color=[_geometry_COLORS[m] for m in _geometry_METHODS]
        )
        axis.set_xticks(range(len(_geometry_METHODS)))
        axis.set_xticklabels(_geometry_METHODS, rotation=20, ha='right', fontsize=8)
        axis.set(
            title='Initial tool: ' + _geometry_NAMES[kind],
            ylabel='Correctly localized objects / 8',
            ylim=(0, 8),
        )
    _geometry_finish(fig, output, 'initial_tool_comparison.png')  # 统一排版并保存PNG后关闭图形。
    _geometry_plot_examples(output, rows)  # 为代表运行保存末态对照、回放GIF及细节图。


def _geometry_signflip_probability(deltas):  # 以独立布局种子为单位做双侧符号翻转检验。
    """共享布局种子作为独立单位；条件重复不能虚增独立样本数。"""
    deltas = _geometry_np.asarray(deltas, float)
    if not len(deltas):
        return float('nan')
    if len(deltas) > 16:
        rng = _geometry_np.random.RandomState(901)
        signs = rng.choice([-1.0, 1.0], (20000, len(deltas)))
    else:
        signs = _geometry_np.asarray(list(_geometry_itertools.product([-1.0, 1.0], repeat=len(deltas))))
    observed = abs(_geometry_np.mean(deltas))
    return float(_geometry_np.mean(abs(signs.dot(deltas) / len(deltas)) >= observed - 1e-12))


def _geometry_markdown_table(headers, rows):  # 把表头和记录编码为Markdown表格。
    return ('\n').join(
        ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |']
        + ['| ' + ' | '.join((str(cell) for cell in row)) + ' |' for row in rows]
    )


def _geometry_ig_method_steps():  # 保存IG实现解读正文，供说明文档与自动报告使用。
    """返回与当前策略实现同步的IG步骤，供说明文档生成器复用。"""
    return [
        '## 5. 四策略与IG动作生成',
        '',
        '### 5.1. 策略入口、状态和一次动作的含义',
        '',
        (
            '当前IG对应`Policy.next()`的信息增益分支，单个候选动作由`command_at()`生成，并由`Policy.information()`评分。一次动作是：选定探针、目标平面位置和固定朝向，从板上安全位置'
            '竖直下降，首次接触环境材料后停止。一次动作不包含接触后的横向滑动、绕障或插入装配。下面按当前实现逐步说明，不把文献中的理想IG直接当成本程序的实现。'
        ),
        '',
        '策略只读取`Belief`保存的接触点、动态空间簇、模板拟合结果、局部位姿协方差和候选地图，以及公开探索范围与历史动作；不读取真实对象ID、真实中心或场景生成时的分区。`run_one()`中的真值评价和几何审计在策略外执行。',
        '',
        (
            '四种方法共享碰撞后端、几何和预算。`random`均匀产生候选平面位置；`raster`按`(step*137)%len(grid)`遍历公开栅格。其输入中的z最终都被`command_at()`改成-12 '
            'mm，因此随机z不构成高度搜索，raster也没有独立扫描不同终点高度。`frontier`与IG共享发现调度、局部选簇和候选位置，主要区别在局部候选的评分及倾角分配。'
        ),
        '',
        '### 5.2. 第一步：建立当前有限候选地图',
        '',
        '每次实际执行后，`Belief.update()`重新聚类；对至少5点的簇逐一拟合8个库存模板。每个候选记录模板编号、六维位姿、拟合代价和协方差。候选代价`score=cost/0.01`，其中`cost`来自接触表面残差与空闲空间违约残差。',
        '',
        (
            '把“空间簇—模板”代价组成矩阵，每个真实模板最多指派一次，并给每簇增加代价为5的拒绝列。第一张地图是未加扰动代价的Hungarian最优指派；另外5张来自幅度0.6的Gumbel扰动指派。地图记录其对象估计列表以及未加扰'
            '动的总成本$C_m$，并用$w_m=\\exp(-C_m)/\\sum_j\\exp(-C_j)$归一化。'
        ),
        '',
        '这里的“候选地图”是一种对当前已观测簇的模板指派及位姿解释，不是环境真值地图，也不是栅格占据图。各地图共享当前的分簇结果；它们没有独立采样不同的聚类划分，也没有给尚未发现的对象生成完整位姿假设。扰动可能产生重复地图，代码没有去重，重复项仍占据权重。',
        '',
        '### 5.3. 第二步：决定全域发现还是局部补采样',
        '',
        (
            '`public_grid()`在120×80 mm范围内生成间距4 mm的600个公开位置。记栅格点到历史目标平面位置的最近距离为$d(x)$；没有历史时统一取50。若栅格点距某个已有接触簇的均值小于11 '
            'mm，就把该处覆盖分数乘0.05；多个簇影响可以叠乘。选覆盖分数最大的栅格点作为全域动作位置。'
        ),
        '',
        '以下情况直接执行全域覆盖：尚无空间簇；已有簇不足8个且`step%3==0`；或者簇不足8个且每个簇11 mm邻域内的历史动作均不少于40次。后一个条件用于避免只在已知对象附近重复采样而遗漏小孔。“8个簇”不保证“8个真实对象”，因为这里仍使用在线聚类结果。',
        '',
        '全域分支不调用信息增益预测，直接使用`direction=0`的竖直锥尖，并把本步诊断的`mi`、`pose`和`distinct`记为0，`coverage=True`。因此IG图中的零信息分数可能来自主动覆盖动作，不必然表示预测器认为该位置没有信息。',
        '',
        '### 5.4. 第三步：按证据不足程度选择一个局部簇',
        '',
        '若进入局部分支，先对每个簇计算启发式优先级。设簇内点数为$n_g$、11 mm邻域历史访问次数为$v_g$，基础优先级为：',
        '',
        '$$',
        'P_g=\\frac{40}{n_g+2}+\\frac{2}{\\sqrt{v_g+1}}+2.',
        '$$',
        '',
        (
            '若找到中心距离小于8 mm的拟合轨迹，且该轨迹有当前MAP估计，则令$V_g=\\operatorname{tr}(\\Sigma_{tt})+20\\,\\operatorname{orientation\\_variance}'
            '(e)$，并补充$\\min(2,V_g)-2+\\min(2,20\\,\\mathrm{cost})$。平移协方差、可观测角度方差和拟合残差较大时，会提高继续采样的优先级；若估计已`confirmed`且簇内至少18点，最后'
            '将优先级乘0.04。'
        ),
        '',
        '选择优先级最高的一个簇；并未对所有对象的所有候选动作共同最大化全地图IG。少于5点、尚不能拟合的簇仍能凭点数与访问次数获得补采样机会。',
        '',
        '### 5.5. 第四步：围绕所选簇生成18个位置',
        '',
        (
            '平面采样中心$c_{xy}$采用接触点投影包围盒的中点，避免把偏在一侧的点云均值直接当成几何中心。令最大投影跨度为$L_g$，尺度为$e_g=\\operatorname{clip}(L_g/2+1,2.5,7)$ '
            'mm；再以这个中心重新统计11 mm邻域访问次数$v$。'
        ),
        '',
        (
            '对$j=0,\\ldots,17$，令$\\theta_j=(v+j)\\times2.399963$，$r_j=e_g\\,[0,0.25,0.5,0.75,1,1.25]_{(v+j)\\bmod6}$，生成$c_{xy}+r'
            '_j(\\cos\\theta_j,\\sin\\theta_j)$。位置限制在$x\\in[1,119]$、$y\\in[1,79]$ mm。黄金角与6档半径使候选包含中心、小半径和外围位置；最大采样半径为8.75 mm。'
        ),
        '',
        '位置新颖性为$N_j=\\operatorname{clip}(d_j/2,0,1)$，$d_j$是候选尖端目标到任一历史目标的最近平面距离；没有历史时取1。它鼓励换位置，不直接计算接触点新颖性，也不意味着新位置一定能产生新接触。',
        '',
        '### 5.6. 第五步：将位置和倾角转换为完整动作',
        '',
        '第0步使用命令行指定的`start_kind`，以后固定使用已有的1号圆锥公头；`female=False`。最近280次实验的初始工具本身也是1号圆锥。因此当前IG并未在线选择8种模板中的最佳探针，也未探索公母头切换。',
        '',
        (
            'IG第$j$个位置只绑定一个`direction=(v+j)%5`，不是对18个位置各穷举5种朝向。取$\\tau=[0,0.18,-0.18,0.32,-0.32]_{\\mathrm{direction}\\bmod5}$'
            '，旋转向量为$(\\pi+\\tau,\\ 0.12\\sin(2.399963\\,\\mathrm{direction}),\\ '
            '0)$，单位rad；这是Rodrigues旋转向量，不是直接的欧拉角。`frontier`则先选位置新颖性最大者，再用`v%5`分配倾角。'
        ),
        '',
        (
            '候选平面坐标表示希望锥尖经过的位置。`command_at()`减去旋转后局部锥尖$(0,0,8.5)$ mm相对探针中心的平面偏移，得到探针中心终点；终点中心z固定为-12 mm。真实执行从该终点上方70 '
            'mm开始，即中心z=58 mm，保持朝向不变向下运动。最终停止高度由碰撞决定，不能把-12 mm误认为每次都实际达到的深度。'
        ),
        '',
        '### 5.7. 第六步：准备探针表面与有限位姿假设',
        '',
        (
            '`probe_samples()`从实际凸分解收集顶点、每条边的1/4、1/2、3/4插值点以及三角面重心；用探针CSG边界筛掉内部分片面，以0.3 '
            'mm体素去重后最多保留2000点，再均匀按索引取最多80点。缓存按`(kind,female)`复用，随后变换到候选终点位姿。'
        ),
        '',
        (
            '`Policy.information()`只用`belief.maps[:3]`，这是生成列表的前3张，并未按权重重新排序。每张地图仅保留中心平面距离探针中心终点小于23 '
            'mm的对象。每张地图产生两份预测：第一份使用原估计位姿；第二份按六维协方差的对角标准差独立加入正态扰动，平移标准差每轴上限1.5 mm、旋转向量每轴上限0.2 '
            'rad。这里没有使用协方差的相关项，也没有把球体的对称旋转专门从采样中消去。'
        ),
        '',
        '每次候选评分使用固定`RandomState(117)`，减小候选间随机抽样波动；它并不替代实验布局种子，也不是真实物理噪声。最多得到6份“地图指派＋位姿样本”联合假设，每份初始权重为对应地图权重的1/2。没有地图时预测函数直接返回三个0。',
        '',
        '### 5.8. 第七步：预测首次阻挡和有限观测',
        '',
        (
            '对每份联合假设，`material_at()`用隐式CSG场表示材料。初始$F(q)=-q_z$，板下为材料；对凸体更新$F\\leftarrow\\min(F,\\max(f_e(q),-q_z))$，加入板上的突起；对凹孔'
            '更新$F\\leftarrow\\max(F,-f_e(q))$，挖去空腔。$F\\le0$视为材料或边界。这里只使用当前候选地图中的局部对象，未知对象和被截去的远处对象不参与预测。'
        ),
        '',
        (
            '把探针表面样本从终点向上平移$h\\in\\operatorname{linspace}(42,0,29)$ '
            'mm，按从高到低寻找第一次有表面样本进入材料的高度区间，再二分7次，采用尚未占据一侧的`high`作为停止偏移。其区间内细化分辨率约为$1.5/128=0.0117$ '
            'mm，但80点表面采样和粗高度搜索仍可能漏掉局部材料，不能据此宣称预测碰撞精度为0.0117 mm。'
        ),
        '',
        '预测从中心z=30 mm开始，真实执行从z=58 mm开始；预测区间更短。如果预测最高处已占据，代码会停留在首个高度而不向上扩展。该近似与真实连续SAT碰撞要分开理解。',
        '',
        (
            '在预测停止位置，取绝对材料场残差最小的最多3个探针样本；它们是预测近接触点，不是实际执行返回的严格共同边界点。若它们与某个候选模板表面的场绝对值小于0.25 '
            'mm，就将`feature=True`。这里没有完全复用`query_scene()`对孔口、板面和凹凸半空间的过滤，因此可能把纯板面附近的预测判成特征接触。'
        ),
        '',
        (
            '有限观测编码为$Y=(\\operatorname{round}(h/0.25),\\,\\mathbf{1}_{\\mathrm{feature}})$。其中$h$是相对终点的停止偏移；终点中心z固定为-12 '
            'mm，所以它与停止中心高度只差常量。编码不包含完整接触坐标或对象身份。若所有29档都没有预测阻挡，编码取`(-999,0)`。即使实际只碰到板面，停止位姿本身仍是可测执行反馈。'
        ),
        '',
        '### 5.9. 第八步：计算离散观测互信息',
        '',
        '将最多6份联合假设的权重在所选子集中重新归一化，记为$\\widetilde w_i$。设不同观测编码共有$K$种；第$i$个假设预测编码为$y_i$，通道按下式平滑：',
        '',
        '$$',
        'P(Y=k\\mid H=i)=0.92\\,\\mathbf{1}_{k=y_i}+\\frac{0.08}{K}.',
        '$$',
        '',
        '先计算$P(Y)=\\sum_i\\widetilde w_iP(Y\\mid H=i)$，然后计算：',
        '',
        '$$',
        'I_{\\mathrm{discrete}}=\\max\\left(0,\\ H(Y)-\\sum_i\\widetilde w_i H(Y\\mid H=i)\\right).',
        '$$',
        '',
        (
            '`entropy()`使用自然对数，信息单位为nat；代码中的`distinct`就是$K$。当所有假设预测相同编码时，离散互信息为0；不同假设预测不同停止高度或特征接触有无时，通常能得到正值。0.08是防止有限通道过于'
            '确定的工程平滑量，不表示真实接触坐标加入了噪声。'
        ),
        '',
        (
            '严格说，这里随机变量$H$包含“地图编号＋两次位姿取样编号”。程序没有先把同一地图的两次预测合并成$P(Y\\mid M=m)$再计算纯地图$I(M;Y)$，因此此项也会奖励同一地图内部的位姿差异。图中沿用的“map '
            'MI”标签应按这个联合假设含义解读，不能视为严格的纯模板身份互信息。'
        ),
        '',
        '### 5.10. 第九步：计算局部位姿的log-det信息项',
        '',
        (
            '仅对每张地图的原估计位姿，即`draw==0`，使用上述0.25 mm范围内的预测可达点。对模板场关于六维位姿做中心差分，平移扰动0.005 mm、旋转向量扰动0.001 '
            'rad，得到$J\\in\\mathbb{R}^{r\\times6}$，其中$r\\le3$。利用当前拟合协方差$\\Sigma_e$构造：'
        ),
        '',
        '$$',
        'A_e=I_r+\\frac{J\\Sigma_eJ^\\mathsf{T}}{0.15^2},\\qquad',
        'G_{\\mathrm{pose}}=\\sum_{m,e\\;\\mathrm{reachable}}\\frac{w_m}{2}\\log\\det A_e.',
        '$$',
        '',
        (
            "这正对应代码的`pose_gain.append(m['weight']*.5*slogdet(matrix)[1])`；可把它理解为局部高斯线性化下的位姿信息奖励。权重使用原来6张地图归一化后的$w_m$，没有再除以被"
            '选前3张地图的权重和；第二份扰动位姿也不累计此项。因此不能把它写成与离散项相同权重体系下的完整期望信息增益。'
        ),
        '',
        (
            '0.15 mm是设计位姿信息尺度，不是实际观测噪声。拟合协方差还来自0.08 '
            'mm的残差尺度和正则先验；它是局部近似，可能受局部极小值与可观测性影响。实现对完整六维协方差计算此奖励，没有像风险函数那样显式剔除所有对称方向。离散项已包含部分位姿采样影响，再加log-det可能重复奖励位姿差异，当前权'
            '重属于经验设置。'
        ),
        '',
        '### 5.11. 第十步：合成效用并选择局部动作',
        '',
        '对18个“位置＋指定倾角”候选分别计算：',
        '',
        '$$',
        'U(a_j)=I_{\\mathrm{discrete}}(a_j)+0.10\\,G_{\\mathrm{pose}}(a_j)+0.5\\,N_j.',
        '$$',
        '',
        '`np.argmax()`选得分最大的动作，平分时取候选列表中的首项。离散项倾向于区分当前有限假设；位姿项倾向于约束协方差较大的方向；新颖性项抑制位置重复。没有模板地图时，两个信息项为0，局部选择退化为位置新颖性选择。',
        '',
        (
            '代码只优化已经选中簇的这18个候选，不是全动作空间优化。它也没有对每个候选真正调用一次`Belief.update()`后再评价整体风险下降；全域发现与局部簇优先级是评分外的调度规则。`decisions`记录执行动作的'
            '`mi`、`pose`、`novelty`、`score`、`distinct`和`coverage`，用于IG诊断图。'
        ),
        '',
        '### 5.12. 第十一步：真实执行、更新与下一步闭环',
        '',
        '`run_one()`将选中动作交给`query_scene()`，用完整凸分解和连续SAT求真实首次接触。每动作最多返回3个无对象标签的共同边界点，并返回实测停止位姿。预测近接触点不会被直接加入真实接触点云；真实隐藏几何只在执行模拟器与离线审计中使用。',
        '',
        (
            '随后`Belief.update()`加入接触点和已知探针材料占据的空闲证据，重新聚类、拟合、库存指派并评估每个点对所有现有轮廓及未解释类的匹配。即使本步没有特征接触，也更新空闲证据并重新评估不确定性。空闲证据通过拟合与'
            '地图间接影响之后的IG；当前观测编码没有单独表示完整负观测点集。'
        ),
        '',
        (
            '每步综合风险为$R=0.20A+0.20P+0.25M+0.20E+0.15D$，分别为点轮廓关联熵、可观测位姿风险、缺失模板比例、未解释比例以及候选地图标签分歧。这里$D$是在同一组空间簇上比较不同模板指派，不是独立聚'
            '类后验。IG的$U$与这个$R$不是同一个目标函数，因此预测信息较高不保证本步$R$下降，也不保证真实定位更准确。'
        ),
        '',
        '完整循环可按以下伪代码对应源程序：',
        '',
        '```text',
        '读取当前接触点、历史动作和Belief候选地图',
        '若达到全域覆盖条件：选公开栅格覆盖分数最大点，生成竖直动作',
        '否则：按点数、访问、协方差和残差选择一个簇',
        '      在簇附近生成18个黄金角位置，每位置绑定一个倾角',
        '      对每个动作：取前3张地图×2份位姿，预测停止偏移与特征接触',
        '                  计算联合假设互信息、局部位姿log-det和位置新颖性',
        '      执行综合效用最大的候选',
        '用连续碰撞模拟实际停止，只采集真实共同边界点',
        '更新空闲证据、动态聚类、模板匹配、候选地图及逐步风险',
        '记录离线定位结果，进入下一步',
        '```',
        '',
        '### 5.13. 当前方法的适用边界与本批实验的对应关系',
        '',
        (
            '当前方法是带有限假设信息预测的分层主动探索；信息增益真实参与局部动作排序，但并非对完整场景后验、动态聚类和所有未知对象求精确期望熵下降。主要近似包括共享单一聚类、只取前3张地图、每地图两份位姿、最多80个工具表面样本、有'
            '限停止观测编码、预测与真实碰撞过滤差异，以及经验位姿权重和覆盖调度。'
        ),
        '',
        (
            '这些限制与最近280次实验的结果一致：IG末步完整定位60/70，frontier为57/70；IG首次完整定位截断均值527.243步，frontier为552.614步。但风险AUC分别为0.1342与0.1286，'
            '第160步正确对象数为2.957与3.543。当前IG具有小幅最终定位优势，却没有使综合不确定性比frontier下降更快；仅能依据第6—8节的最新实验如实评价，不能因采用IG公式而宣称全面更优。仅使用现有8种探针时，部'
            '分孔内表面仍可能无法通过这些直线动作观测。'
        ),
        '',
    ]


_sweep_MODULE_DOC = (  # 保存本层说明文本，供命令行或报告读取。(v3版本策略，把自由移动扫掠空间纳入信息增益与新颖度)
    '八策略三维探索与装配：把自由移动扫掠空间纳入信息增益与新颖度。\n'
    '\n'
    '原simulate_assembly_3d.py只读导入；旋转与批次恢复逻辑已整合，所有新图表写入results_v3。\n'
    '装配先确认名义位姿，失败后在3毫米半径内螺旋搜索；仍为二值容差宏动作，不模拟插入力和摩擦。\n'
)
import os as _sweep_os  # 在数值库加载前限制底层线程，避免进程并发时过度竞争。

for _sweep__key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    _sweep_os.environ[_sweep__key] = '1'  # 每工作进程的数值计算只使用一个底层线程。
import argparse as _sweep_argparse  # 提供实验与自检命令行入口。
import hashlib as _sweep_hashlib  # 核对原代码、原说明及运行期间的新源码未变化。
import math as _sweep_math  # 计算局部高斯成功概率的误差函数。
import time as _sweep_time  # 统计动作和实验的真实耗时。
from pathlib import Path as _sweep_Path  # 用绝对路径隔离新旧输出。
from concurrent.futures import (  # 并行运行独立条件。
    ProcessPoolExecutor as _sweep_ProcessPoolExecutor,
    as_completed as _sweep_as_completed,
)
import numpy as _sweep_np  # 处理点云、协方差与曲线。
from scipy.optimize import linear_sum_assignment as _sweep_linear_sum_assignment  # 对成功反馈约束后的库存重新指派。
from scipy.spatial import cKDTree as _sweep_cKDTree  # 查询历史位置和点云的新颖性。
from scipy.spatial import ConvexHull as _sweep__ScipyConvexHull  # 导入ConvexHull，供本文件直接使用。
from scipy.ndimage import label as _sweep_component_labels  # 导入label，供本文件直接使用。
from PIL import Image as _sweep_Image  # 保存抽帧GIF并核验输出。
import sys as _sweep_sys  # 导入sys，供本文件直接使用。
import gzip as _sweep_gzip  # 导入gzip，供本文件直接使用。
import pickle as _sweep_pickle  # 导入pickle，供本文件直接使用。
import tempfile as _sweep_tempfile  # 导入tempfile，供本文件直接使用。
from types import SimpleNamespace as _sweep_SimpleNamespace  # 导入SimpleNamespace，供本文件直接使用。
from scipy.spatial.transform import Rotation as _sweep_Rotation  # 导入Rotation，供本文件直接使用。


@_geometry_njit(cache=False)  # 保持本层结构与缩进。
def _sweep_arc_projection(vertices, pivot, rotation_axis, angle, direction):  # 定义函数：求旋转圆弧在指定分离轴上的解析投影范围。
    (low, high) = (1e30, -1e30)
    (lower_angle, upper_angle) = (min(0.0, angle), max(0.0, angle))
    for vertex in vertices:
        relative = vertex - pivot
        parallel = rotation_axis * _sweep_np.dot(relative, rotation_axis)
        radial = relative - parallel
        tangent = _sweep_np.cross(rotation_axis, radial)
        constant = _sweep_np.dot(pivot + parallel, direction)
        cosine = _sweep_np.dot(radial, direction)
        sine = _sweep_np.dot(tangent, direction)
        first = constant + cosine
        last = constant + cosine * _sweep_np.cos(angle) + sine * _sweep_np.sin(angle)
        low = min(low, first, last)
        high = max(high, first, last)
        phase = _sweep_np.arctan2(sine, cosine)
        for turn in range(-2, 3):
            extremum = phase + turn * _sweep_np.pi
            if lower_angle <= extremum <= upper_angle:
                value = constant + cosine * _sweep_np.cos(extremum) + sine * _sweep_np.sin(extremum)
                (low, high) = (min(low, value), max(high, value))
    return (low, high)


@_geometry_njit(cache=False)  # 保持本层结构与缩进。
def _sweep_separated_arc(  # 定义函数：用投影界认证整段旋转圆弧分离。
    vertices,
    normals,
    edges,
    fixed_vertices,
    fixed_normals,
    fixed_edges,
    pivot,
    rotation_axis,
    angle,
    tolerance,
):
    for group in range(2):
        count = len(fixed_normals) if group == 0 else len(normals)
        for index in range(count):
            if group == 0:
                direction = fixed_normals[index]
            else:
                direction = normals[index]
            norm = _sweep_np.sqrt(_sweep_np.dot(direction, direction))
            if norm < 1e-10:
                continue
            (moving_low, moving_high) = _sweep_arc_projection(
                vertices, pivot, rotation_axis, angle, direction
            )
            (fixed_low, fixed_high) = (1e30, -1e30)
            for vertex in fixed_vertices:
                value = _sweep_np.dot(vertex, direction)
                (fixed_low, fixed_high) = (min(fixed_low, value), max(fixed_high, value))
            if max(fixed_low - moving_high, moving_low - fixed_high) >= -tolerance * norm:
                return True
    return False


def _sweep_pivot_pose(pose, pivot, axis, angle):  # 定义函数：计算绕接触支点旋转后的工具位姿。
    matrix = _geometry_rotation(_sweep_np.asarray(axis) * angle)
    translation = pivot + matrix.dot(pose[:3] - pivot)
    orientation = _sweep_Rotation.from_matrix(matrix.dot(_geometry_rotation(pose[3:]))).as_rotvec()
    return _sweep_np.r_[translation, orientation]


def _sweep_rotation_prefix(command, pose, pivot, axis, angle, environment):  # 定义函数：通过区间细分认证安全旋转前缀。
    """Certify the whole accepted arc by analytic support bounds and subdivision."""
    axis = _sweep_np.asarray(axis, float)
    axis /= _sweep_np.linalg.norm(axis)
    pieces = _geometry_probe_cells(command['kind'], command['female'])
    vertices = _sweep_np.vstack([_geometry_transform(part['vertices'], pose) for part in pieces])
    radius = float(_sweep_np.linalg.norm(vertices - pivot, axis=1).max())
    endpoint = _sweep_pivot_pose(pose, pivot, axis, angle)
    terminal = _sweep_np.vstack([_geometry_transform(part['vertices'], endpoint) for part in pieces])
    sagitta = radius * (1.0 - _sweep_np.cos(abs(angle) / 2.0))
    lower = _sweep_np.minimum(vertices.min(axis=0), terminal.min(axis=0)) - sagitta
    upper = _sweep_np.maximum(vertices.max(axis=0), terminal.max(axis=0)) + sagitta
    nearby = [
        part
        for part in environment
        if _sweep_np.all(part['upper'] >= lower) and _sweep_np.all(part['lower'] <= upper)
    ]
    checks = 0

    def certified(first, last):  # 定义函数：判断指定角度区间是否保持安全分离。
        nonlocal checks  # 保留该语句的原有执行顺序与含义。
        checks += 1
        start = _sweep_pivot_pose(pose, pivot, axis, angle * first)
        for piece in pieces:
            moving = _geometry_move_poly(piece, start)
            for fixed in nearby:
                if not _sweep_separated_arc(
                    moving['vertices'],
                    moving['normals'],
                    moving['directions'],
                    fixed['vertices'],
                    fixed['normals'],
                    fixed['directions'],
                    pivot,
                    axis,
                    angle * (last - first),
                    1e-10,
                ):
                    return False
        return True

    def advance(first, last, depth):  # 定义函数：递归细分并推进可认证的安全旋转区间。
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
    return (_sweep_pivot_pose(pose, pivot, axis, angle * fraction), fraction, checks)


def _sweep_translation_prefix(command, start, target, environment):  # 定义函数：计算连续平移的无穿透执行前缀。
    if not _sweep_np.allclose(start[3:], target[3:], atol=1e-10):
        raise ValueError('Translation must preserve orientation')
    velocity = target[:3] - start[:3]
    fraction = 1.0
    for piece in _geometry_probe_cells(command['kind'], command['female']):
        moving = _geometry_move_poly(piece, start)
        lower = _sweep_np.minimum(moving['lower'], moving['lower'] + velocity)
        upper = _sweep_np.maximum(moving['upper'], moving['upper'] + velocity)
        for fixed in environment:
            if _sweep_np.any(fixed['upper'] < lower - _geometry_CONTACT_EPS) or _sweep_np.any(
                fixed['lower'] > upper + _geometry_CONTACT_EPS
            ):
                continue
            (enter, leave, unused_axis, depth) = _geometry_pair_sweep(moving, fixed, velocity)
            if enter <= leave and leave > 1e-10 and (enter <= 1.0):
                if enter < -1e-08:
                    if depth > _geometry_CONTACT_EPS:
                        raise AssertionError(('Motion starts inside material', depth))
                    continue
                fraction = min(fraction, max(0.0, enter))
    end = start.copy()
    end[:3] += fraction * velocity
    return (end, fraction)


def _sweep_spread_points(points, limit=3):  # 定义函数：从接触集合中选取分散的代表点。
    points = _geometry_voxel_unique(points, 1e-05, 200) if len(points) else _sweep_np.empty((0, 3))
    if len(points) <= limit:
        return points
    selected = [0]
    while len(selected) < limit:  # 在本行条件持续满足时继续迭代。
        distance = _sweep_np.min(
            _sweep_np.linalg.norm(points[:, None] - points[selected][None], axis=2), axis=1
        )
        selected.append(int(_sweep_np.argmax(distance)))
    return points[selected]


def _sweep_contacts_at_pose(scene, environment, command, pose):  # 定义函数：提取执行位姿的真实接触点。
    """The simulator returns unlabeled physical/feature points, with separate audit."""
    pieces = [
        _geometry_move_poly(part, pose)
        for part in _geometry_probe_cells(command['kind'], command['female'])
    ]
    entered = min((part['vertices'][:, 2].min() for part in pieces)) < -_geometry_CONTACT_EPS
    (physical, features) = ([], [])
    penetration = residual = 0.0
    for moving in pieces:
        for fixed in environment:
            if _sweep_np.any(moving['lower'] > fixed['upper'] + _geometry_CONTACT_EPS) or _sweep_np.any(
                moving['upper'] < fixed['lower'] - _geometry_CONTACT_EPS
            ):
                continue
            (enter, leave, unused_axis, depth) = _geometry_pair_sweep(moving, fixed, _sweep_np.zeros(3))
            penetration = max(penetration, depth if enter <= leave else 0.0)
            if enter <= leave and depth > _geometry_CONTACT_EPS:
                raise AssertionError(('Rotational exploration penetrates material', depth))
            points = _geometry_common_boundary(moving, fixed)
            if not len(points):
                continue
            physical.extend(points)  # 合并新增记录。
            site = scene[fixed['owner']]
            signed = _sweep_np.abs(_geometry_field(points, site['kind'], site['pose']))
            halfspace = (
                points[:, 2] > _geometry_CONTACT_EPS
                if site['male']
                else (points[:, 2] < -_geometry_CONTACT_EPS)
                | entered & (_sweep_np.abs(points[:, 2]) <= 4.0 * _geometry_CONTACT_EPS)
            )
            selected = (signed <= 4.0 * _geometry_CONTACT_EPS) & halfspace
            if _sweep_np.any(selected):
                features.extend(points[selected])  # 合并新增记录。
                residual = max(residual, float(signed[selected].max()))
    return (_sweep_spread_points(physical), _sweep_spread_points(features), penetration, residual)


def _sweep_contact_axes(points, pose):  # 定义函数：从接触点分布构造旋转支点与轴。
    if not len(points):
        return (pose[:3].copy(), _sweep_np.eye(3)[:2], 'none')
    pivot = points.mean(axis=0)
    centered = points - pivot
    (unused_left, singular, directions) = _sweep_np.linalg.svd(centered, full_matrices=True)
    rank = int(_sweep_np.sum(singular > 0.03))
    if rank == 1:
        return (pivot, directions[:1], 'line')
    if rank >= 2:
        return (pivot, directions[:2], 'noncoplanar' if rank == 3 else 'plane')
    radial = pose[:3] - pivot
    axis = _sweep_np.cross(radial, [0.0, 0.0, 1.0])
    if _sweep_np.linalg.norm(axis) < 1e-08:
        axis = _sweep_np.array([1.0, 0.0, 0.0])
    axis /= _sweep_np.linalg.norm(axis)
    other = _sweep_np.cross([0.0, 0.0, 1.0], axis)
    return (pivot, _sweep_np.array([axis, other]), 'point')


def _sweep_explore_contact(  # 定义函数：在夹持物体到达执行位置并发生接触后，围绕接触点做有界旋转 + 再接触 + 安全返回的微动作，收集更多接触证据点，全程保证不穿透材料。
    scene,
    environment,
    command,
    observation,
    audit,
    voxelize,
    angle_degrees=16.0,
    branches=4,
    release=0.35,
):
    """Bounded rotation/recontact branches, each followed by its certified reverse path."""
    anchor = observation['executed_pose'].copy() ##夹持物体执行应到位姿
    (physical, initial_points, penetration, residual) = _sweep_contacts_at_pose(
        scene, environment, command, anchor
    )
    if not len(physical):
        observation['micro_observations'] = []
        return (observation, audit)
    (pivot, axes, mode) = _sweep_contact_axes(physical, anchor) ##确定接触后的微偏转的旋转轴
    direction = _sweep_np.asarray(command.get('approach', [0.0, 0.0, 1.0]), float)
    direction /= _sweep_np.linalg.norm(direction)
    features = [observation['points']]
    identifiers = [observation['sweep_ids']]
    (samples, path) = ([], [anchor.copy()])
    checks = queries = 0
    angular_distance = linear_distance = 0.0
    for branch in range(branches):
        axis = axes[branch // 2 % len(axes)]
        angle = _sweep_np.deg2rad(angle_degrees) * (1.0 if branch % 2 == 0 else -1.0)
        origin = anchor.copy()
        (end, fraction, tested) = _sweep_rotation_prefix(
            command, origin, pivot, axis, angle, environment
        )
        checks += tested
        if fraction < 0.08:
            partial_angle = angle * fraction
            partial_count = max(1, int(_sweep_np.ceil(abs(_sweep_np.rad2deg(partial_angle)))))
            partial = [
                _sweep_pivot_pose(anchor, pivot, axis, partial_angle * sample / partial_count)
                for sample in range(partial_count + 1)
            ]
            path.extend(partial + list(reversed(partial)))  # 合并新增记录。
            angular_distance += 2.0 * abs(partial_angle)
            release_pose = anchor.copy()
            release_pose[:3] += release * direction
            (origin, unused_fraction) = _sweep_translation_prefix(
                command, anchor, release_pose, environment
            )
            identifiers.append(voxelize(command, anchor, origin))
            linear_distance += 2.0 * _sweep_np.linalg.norm(origin[:3] - anchor[:3])
            (end, fraction, tested) = _sweep_rotation_prefix(
                command, origin, pivot, axis, angle, environment
            )
            checks += tested
        actual_angle = angle * fraction
        sample_count = max(1, int(_sweep_np.ceil(abs(_sweep_np.rad2deg(actual_angle)))))
        arc = [
            _sweep_pivot_pose(origin, pivot, axis, actual_angle * sample / sample_count)
            for sample in range(sample_count + 1)
        ]
        for pose in arc:
            identifiers.append(voxelize(command, pose, pose))
        angular_distance += 2.0 * abs(actual_angle)
        path.extend(arc)  # 合并新增记录。
        (unused_physical, points, depth, boundary) = _sweep_contacts_at_pose(
            scene, environment, command, end
        )
        (penetration, residual) = (max(penetration, depth), max(residual, boundary))
        samples.append(dict(points=points, executed_pose=end.copy()))
        features.append(points)
        queries += 1
        target = end.copy()
        target[:3] -= max(0.6, release * 3.0) * direction
        (stopped, unused_fraction) = _sweep_translation_prefix(command, end, target, environment)
        identifiers.append(voxelize(command, end, stopped))
        (unused_physical, points, depth, boundary) = _sweep_contacts_at_pose(
            scene, environment, command, stopped
        )
        (penetration, residual) = (max(penetration, depth), max(residual, boundary))
        samples.append(dict(points=points, executed_pose=stopped.copy()))
        features.append(points)
        queries += 1
        linear_distance += 2.0 * _sweep_np.linalg.norm(stopped[:3] - end[:3])
        path.extend([stopped.copy(), end.copy()] + list(reversed(arc)) + [anchor.copy()])  # 合并新增记录。
    observation['points'] = _geometry_voxel_unique(_sweep_np.vstack(features), 0.03, 3 + 6 * branches)
    observation['sweep_ids'] = _sweep_np.unique(_sweep_np.concatenate(identifiers))
    observation['micro_observations'] = samples
    observation['rotation_mode'] = mode
    observation['rotation_path'] = _sweep_np.asarray(path)
    observation['rotation_queries'] = queries
    observation['rotation_checks'] = checks
    observation['rotation_radians'] = angular_distance
    observation['rotation_translation'] = linear_distance
    audit['max_penetration'] = max(audit['max_penetration'], penetration)
    audit['max_boundary_residual'] = max(audit['max_boundary_residual'], residual)
    return (observation, audit)


_sweep_METHODS = [
    'random',
    'raster',
    'frontier',
    'frontier_sweep',
    'information_gain',
    'information_gain_sweep',
    'information_gain_assembly',
    'information_gain_assembly_sweep',
]
_sweep_SWEEP_METHODS = {'frontier_sweep', 'information_gain_sweep', 'information_gain_assembly_sweep'}
_sweep_BASE_METHOD = {
    'frontier_sweep': 'frontier',
    'information_gain_sweep': 'information_gain',
    'information_gain_assembly_sweep': 'information_gain_assembly',
}
_sweep_COLORS = dict(
    _geometry_COLORS,
    information_gain_assembly='#27865e',
    frontier_sweep='#b05a2b',
    information_gain_sweep='#7a4fa3',
    information_gain_assembly_sweep='#008c95',
)
_sweep_ROOT = _sweep_Path(__file__).resolve().parent  # 以源程序位置确定默认输出根目录。
_sweep_CENTER_TOL = 1.0  # 三维中心容差，单位毫米，沿用原定位标准。
_sweep_ANGLE_TOL = 5.0  # 对称等价姿态容差，单位度，沿用原定位标准。
_sweep_VERSION = 'assembly-task-ig-v3-contact-rotation'
_sweep_SPIRAL_RADIUS = 3.0  # 平面螺旋最大半径为3毫米，不调整高度和姿态。
_sweep_SPIRAL_PITCH = 0.6  # 相邻螺旋圈的径向间距为0.6毫米。
_sweep_SPIRAL_SPACING = 0.4  # 螺旋弧长采样间距约为0.4毫米。
_sweep_ASSEMBLY_REWARD = 8.0  # 一件成功的任务效用权重，与互信息明确区分；不修改探索候选与评分。
_sweep_ASSEMBLY_METHODS = {'information_gain_assembly', 'information_gain_assembly_sweep'}
_sweep_SWEEP_INFO_WEIGHT = 0.35
_sweep_SWEEP_NOVELTY_WEIGHT = 0.75
_sweep_VOXEL_SIZE = 2.0
_sweep_VOXEL_SHAPE = (60, 40, 24)
_sweep_VOXEL_ORIGIN = _sweep_np.array([0.0, 0.0, -18.0])
_sweep_VOXEL_CENTERS = (
    _sweep_np.indices(_sweep_VOXEL_SHAPE).reshape(3, -1).T + 0.5
) * _sweep_VOXEL_SIZE + _sweep_VOXEL_ORIGIN
_sweep_SWEEP_MARGIN = 0.03
_sweep_PAIRS = [
    ('frontier', 'frontier_sweep'),
    ('information_gain', 'information_gain_sweep'),
    ('information_gain_assembly', 'information_gain_assembly_sweep'),
]
_sweep_INTEGRATE = getattr(_sweep_np, 'trapezoid', _sweep_np.trapz)
_sweep_SWEEP_PROFILES = {
    'light': dict(angle_degrees=8.0, branches=2, release=0.2),
    'balanced': dict(angle_degrees=16.0, branches=4, release=0.35),
    'wide': dict(angle_degrees=28.0, branches=6, release=0.6),
}


def _sweep__robust_convex_hull(points, qhull_options='Qx'):  # 定义函数：对退化输入进行确定性凸包稳健处理。
    """数值失败时平移并等比缩放后重建，再将半空间恢复到原坐标。"""
    try:
        return _sweep__ScipyConvexHull(points, qhull_options=qhull_options)
    except _geometry_QhullError:
        center = _sweep_np.mean(points, axis=0)
        scale = max(float(_sweep_np.ptp(points, axis=0).max()), 1e-12)
        hull = _sweep__ScipyConvexHull((points - center) / scale, qhull_options=qhull_options)
        equations = hull.equations.copy()
        equations[:, 3] = equations[:, 3] * scale - equations[:, :3].dot(center)
        if _sweep_np.max(_sweep_np.asarray(points).dot(equations[:, :3].T) + equations[:, 3]) > 1e-06:
            raise RuntimeError('Normalized hull excludes input geometry')
        hull.equations = equations
        hull.volume *= scale**3
        hull.area *= scale**2
        return hull


_geometry_ConvexHull = _sweep__robust_convex_hull


@_geometry_njit(cache=False)  # 保持本层结构与缩进。
def _sweep_swept_membership(points, normals, offsets, velocity, margin):  # 定义函数：判定采样点是否落在平移扫掠凸体内。
    """解析求每个中心点进入平移凸片内部的时间区间，不按时间离散。"""
    inside = _sweep_np.zeros(len(points), _sweep_np.bool_)
    for point_index in range(len(points)):
        (enter, leave) = (0.0, 1.0)
        possible = True
        for plane_index in range(len(normals)):
            residual = (
                _sweep_np.dot(points[point_index], normals[plane_index]) - offsets[plane_index] + margin
            )
            speed = _sweep_np.dot(velocity, normals[plane_index])
            if abs(speed) < 1e-12:
                if residual > 0.0:
                    possible = False
                    break  # 满足停止条件后退出当前循环。
            elif speed > 0.0:
                enter = max(enter, residual / speed)
            else:
                leave = min(leave, residual / speed)
            if enter > leave:
                possible = False
                break  # 满足停止条件后退出当前循环。
        inside[point_index] = possible and enter <= leave
    return inside


def _sweep_swept_voxels(command, start_pose, end_pose):  # 定义函数：把实际执行工具扫掠体编码为自由空间体素。
    """实际材料凸片连续扫掠的内部网格中心；母头空腔保持为空。"""
    if not _sweep_np.allclose(start_pose[3:], end_pose[3:], atol=1e-12):
        raise ValueError('Swept evidence requires fixed orientation')
    velocity = _sweep_np.asarray(end_pose[:3]) - start_pose[:3]
    mask = _sweep_np.zeros(len(_sweep_VOXEL_CENTERS), bool)
    for part in _geometry_probe_cells(command['kind'], command['female']):
        moving = _geometry_move_poly(part, start_pose)
        lower = _sweep_np.minimum(moving['lower'], moving['lower'] + velocity)
        upper = _sweep_np.maximum(moving['upper'], moving['upper'] + velocity)
        first = _sweep_np.maximum(
            0, _sweep_np.ceil((lower - _sweep_VOXEL_ORIGIN) / _sweep_VOXEL_SIZE - 0.5).astype(int)
        )
        last = _sweep_np.minimum(
            _sweep_VOXEL_SHAPE,
            _sweep_np.floor((upper - _sweep_VOXEL_ORIGIN) / _sweep_VOXEL_SIZE - 0.5).astype(int) + 1,
        )
        if _sweep_np.any(first >= last):
            continue
        indices = _sweep_np.indices(tuple(last - first)).reshape(3, -1) + first[:, None]
        selected = _sweep_np.ravel_multi_index(indices, _sweep_VOXEL_SHAPE)
        selected = selected[~mask[selected]]
        if len(selected):
            mask[selected] = _sweep_swept_membership(
                _sweep_VOXEL_CENTERS[selected],
                moving['normals'],
                moving['offsets'],
                velocity,
                _sweep_SWEEP_MARGIN,
            )
    return _sweep_np.flatnonzero(mask)


def _sweep_query_scene_v3(scene, command, rng=None, environment=None):  # 定义函数：执行接触查询并累计扫掠空间与微动作反馈。
    """复用v2连续碰撞，并在公开观测中增加接触前扫掠自由空间。"""
    (observation, audit) = _sweep__ORIGINAL_QUERY_SCENE(scene, command, rng=rng, environment=environment)
    if command.get('collect_sweep'):
        approach = _sweep_np.asarray(command.get('approach', [0.0, 0.0, 1.0]), float)
        start = command['pose'].copy()
        start[:3] += approach / _sweep_np.linalg.norm(approach) * 70.0
        observation['sweep_ids'] = _sweep_swept_voxels(command, start, observation['executed_pose'])
        if command.get('rotate_contact', True) and observation['blocked']:
            if environment is None:
                environment = _geometry_collision_environment(scene)
            profile = _sweep_SWEEP_PROFILES[command.get('sweep_profile', 'balanced')]
            (observation, audit) = _sweep_explore_contact(
                scene, environment, command, observation, audit, _sweep_swept_voxels, **profile
            )
    return (observation, audit)


_sweep__ORIGINAL_QUERY_SCENE = _geometry_query_scene


def _sweep_spiral_poses(command):  # 定义函数：生成半径受限的平面装配螺旋。
    """由公开指令生成固定有界阿基米德螺旋，路径不读取真实目标。"""
    origin = _sweep_np.asarray(command['pose'], float)  # 名义六维位姿由当前地图提供。
    poses = [origin.copy()]  # 首先检查名义位姿，成功则不移动。
    theta = 0.0  # 螺旋从名义中心开始。
    slope = _sweep_SPIRAL_PITCH / (2.0 * _sweep_np.pi)  # 半径等于此斜率乘展开角度。
    maximum = _sweep_SPIRAL_RADIUS / slope  # 达到最大半径时结束。
    while theta < maximum:  # 在本行条件持续满足时继续迭代。
        theta = min(  # 限制角度增量，避免中心第一步跳过内圈。
            maximum,
            theta + min(0.4, _sweep_SPIRAL_SPACING / _sweep_np.sqrt(slope**2 + (slope * theta) ** 2)),
        )
        pose = origin.copy()  # 高度与旋转保持名义值。
        pose[:2] += slope * theta * _sweep_np.array([_sweep_np.cos(theta), _sweep_np.sin(theta)])  # 只在参考平面内搜索。
        if _sweep_np.all(pose[:2] >= [1.0, 1.0]) and _sweep_np.all(pose[:2] <= [119.0, 79.0]):
            poses.append(pose)  # 不查询探索平面边界以外的搜索中心。
    return _sweep_np.asarray(poses)  # 首点与后续搜索样本按实际执行顺序排列。


def _sweep_spiral_hit(command, item, poses=None):  # 定义函数：判断给定目标假设是否被有限螺旋命中。
    """在指定螺旋样本中找首次满足容差的索引，不返回目标位姿。"""
    if command['kind'] != item['kind'] or command['female'] != bool(item['male']):
        return None  # 平面搜索不能修复超出容差的方向误差。
    poses = _sweep_spiral_poses(command) if poses is None else poses  # 预测和执行共用完全相同的路径。
    (unused_center, angle) = _geometry_pose_error(poses[0], item['pose'], item['kind'])  # 螺旋不改变方向。
    if angle >= _sweep_ANGLE_TOL:
        return None  # 平面搜索不能修复超出容差的方向误差。
    indices = _sweep_np.flatnonzero(  # 三维球形中心容差。
        _sweep_np.linalg.norm(poses[:, :3] - item['pose'][:3], axis=1) < _sweep_CENTER_TOL
    )
    return int(indices[0]) if len(indices) else None  # 选择沿路径最早的可配合样本。


def _sweep_execute_assembly(scene, command):  # 定义函数：执行名义位姿及有限螺旋的二值装配确认。
    """先确认名义位姿，再执行有限螺旋；外部反馈仍只有成功/失败。"""
    if command.get('mode') != 'assembly':
        raise ValueError('Only assembly commands enter the mating-confirmation interface')
    poses = _sweep_spiral_poses(command)  # 在读取场景之前固定整条动作路径。
    hits = [_sweep_spiral_hit(command, site, poses) for site in scene]  # 真值仅在模拟器内部检验容差。
    hits = [index for index in hits if index is not None]  # 空集合表示完整螺旋均失败。
    stop = min(hits) if hits else len(poses) - 1  # 成功立即停止，否则执行至搜索终点。
    command['spiral_path'] = poses[: stop + 1].copy()  # 记录自身执行轨迹，不是目标真实轨迹。
    command['executed_pose'] = poses[stop].copy()  # 控制器已知的实际终止指令位姿。
    command['spiral_queries'] = stop + 1  # 内部容差检查次数与高层动作计步分开报告。
    command['spiral_distance'] = float(  # 螺旋平移长度。
        _sweep_np.linalg.norm(_sweep_np.diff(poses[: stop + 1, :3], axis=0), axis=1).sum()
    )
    return bool(hits)  # 不返回真实中心、方向、对象身份或伪接触点。

# 在原场景更新的基础上，增加装配反馈：成功记录执行位姿，失败约束地图；阶段内固定工具，成功后才换件。
class _sweep_AssemblyBelief(_geometry_Belief):  # 在几何信念上加入装配反馈约束。
    """保留原拟合器；成功只固定命令位姿，失败只约束实际尝试的候选解释。"""

    def __init__(self):  # 定义函数：初始化对象状态并保留继承层的既有配置。
        super().__init__()  # 初始化与原程序完全相同的接触和空闲空间表示。
        self.completed = {}  # 以模板编号保存通过二值确认的命令位姿，绝不保存真值。
        self.feedback = []  # 二值装配历史仅在内存中用于条件化地图。

    def update(self, observation):  # 定义函数：吸收本次观测并更新、自由空间与候选地图。
        super().update(observation)  # 原更新聚类、候选地图以及位姿。
        self.condition()  # 用得到的装配反馈约束候选地图。
        self.last_uncertainty = self.uncertainty()  # 保存反馈条件化后的逐步风险。
        return self.last_uncertainty  # 统一探索动作与装配动作的更新接口。

    def accept_feedback(self, command, success):  # 定义函数：保存装配反馈并更新已完成库存。
        self.feedback.append((dict(command, pose=command['pose'].copy()), bool(success)))
        if success:
            estimate = next((e for e in self.estimates if e['kind'] == command['kind']), None)  # 从当前候选地图中查找对应模板；不存在时使用缺省值。
            covariance = _sweep_np.diag(
                [_sweep_CENTER_TOL**2 / 3.0] * 3 + [_sweep_np.deg2rad(_sweep_ANGLE_TOL) ** 2 / 3.0] * 3
            )
            item = dict(
                estimate or {},
                kind=command['kind'],
                male=command['female'],
                pose=command.get('executed_pose', command['pose']).copy(),
                covariance=covariance,
                cost=0.0,
                score=0.0,
                surface_cost=0.0,
                rank=6,
                confirmed=True,
                assembled=True,
                points=(estimate or {}).get('points', 0),
                track=(estimate or {}).get('track', -1),
            )
            self.completed[command['kind']] = item  # 把成功执行的指令记为已完成配合，下一阶段工具由该完成集合决定。
        self.condition()  # 立即利用新二值反馈，不等待下一次表面接触。
        self.last_uncertainty = self.uncertainty()  # 当前动作的风险包含本次装配反馈。

    def condition(self):  # 定义函数：根据装配反馈约束候选地图，即重新生菜约束后的最优候选地图。
        if not self.feedback:
            return  # 尚无对象解释时保留原来的高不确定性。
        if not self.maps and (not self.completed):
            return  # 尚无对象解释时保留原来的高不确定性。
        if self.tracks:
            scores = _sweep_np.array([[c['score'] for c in t['candidates']] for t in self.tracks])
            scores = _sweep_np.c_[scores, _sweep_np.full((len(self.tracks), len(self.tracks)), 5.0)]
            used_tracks = set()  # 已确认空间对象不能被重新分配到别的库存类别。
            for kind, known in self.completed.items(): ##成功装配
                distances = [
                    _sweep_np.mean(abs(_geometry_field(self.points[t['indices']], kind, known['pose'])))
                    for t in self.tracks
                ]
                index = int(_sweep_np.argmin(distances))
                if distances[index] < 0.3:
                    used_tracks.add(index)  # 关联确认对象的轨迹，仍不依赖审计归属。
                    known['track'] = index
                scores[:, kind] = 1000000.0  # 已完成模板不再抢占未完成对象的指派。
            for index in used_tracks:
                scores[index, :8] = 1000000.0  # 该空间簇留作已装配对象，不重复计数。
            rng = _sweep_np.random.RandomState(870 + self.steps)  # 与原地图扰动协议保持一致。
            maps = []
            for sample in range(6):
                perturb = (
                    _sweep_np.zeros_like(scores) if sample == 0 else rng.gumbel(size=scores.shape) * 0.6
                )
                (rr, cc) = _sweep_linear_sum_assignment(scores + perturb)  # 对剩余库存重新做一对一匹配。
                items = []
                for i, j in zip(rr, cc):
                    if j < 8:
                        items.append(
                            dict(
                                self.tracks[i]['candidates'][j],
                                track=i,
                                male=bool(
                                    _sweep_np.max(self.points[self.tracks[i]['indices'], 2]) > 1e-05
                                ),
                            )
                        )
                cost = float(scores[rr, cc].sum())
                for command, success in self.feedback[-32:]:
                    if command['kind'] in self.completed:
                        continue  # 后续已成功的对象无需再用此前失败抑制。
                    prediction = any(  # 失败约束整条已执行搜索路径。
                        (
                            _sweep_spiral_hit(command, e, command.get('spiral_path')) is not None
                            for e in items
                        )
                    ) ##预测当前模板下螺旋搜孔能否成功
                    if prediction != success:
                        cost += 4.0  # 降低与真实装配反馈冲突的候选地图权重，而不从反馈读取目标真实位姿。
                items.extend((dict(e) for e in self.completed.values()))  # 合并新增记录。
                maps.append(dict(items=items, score=cost))  # 保存一张由反馈约束后的候选地图。
            weights = _geometry_softmax(-_sweep_np.array([m['score'] for m in maps]))
            for item, weight in zip(maps, weights):
                item['weight'] = float(weight)  # 所有在线地图使用归一化反馈权重。
            self.maps = maps
            self.estimates = maps[int(_sweep_np.argmax(weights))]['items']  # 反馈后的最大权重地图。
            for estimate in self.estimates:
                if estimate.get('assembled'):
                    continue  # 后续已成功的对象无需再用此前失败抑制。
                alternative = scores.copy()
                alternative[estimate['track'], estimate['kind']] = 1000000.0
                (ar, ac) = _sweep_linear_sum_assignment(alternative)
                (primary_rows, primary_cols) = _sweep_linear_sum_assignment(scores)
                gap = float(alternative[ar, ac].sum() - scores[primary_rows, primary_cols].sum())
                needed = 3 if estimate['kind'] == 2 else 5 if estimate['kind'] in [0, 1] else 6
                translation = 3.0 * _sweep_np.sqrt(
                    max(0.0, _sweep_np.linalg.eigvalsh(estimate['covariance'][:3, :3])[-1])
                )
                angular = 3.0 * _sweep_np.sqrt(max(0.0, _geometry_orientation_variance(estimate)))
                estimate['confirmed'] = bool(
                    estimate['points'] >= 12
                    and estimate['rank'] >= needed
                    and (gap > 1.0)
                    and (estimate['surface_cost'] < 0.015)
                    and (translation < 1.0)
                    and (angular < _sweep_np.deg2rad(5.0))
                )
            self.labels = _sweep_np.full(len(self.points), -1, int)
            for estimate in self.estimates:
                index = estimate.get('track', -1)
                if 0 <= index < len(self.tracks):
                    self.labels[self.tracks[index]['indices']] = estimate['kind']


class _sweep_AssemblyPolicy(_geometry_Policy):  # 定义类：固定当前工具并联合选择探索和装配动作。
    """五方法共用同一装配接口；只有新IG把装配动作作为信息与任务收益候选。"""

    def __init__(self, method, seed, belief, start_kind=1, inventory=None):  # 定义函数：初始化对象状态并保留继承层的既有配置。
        super().__init__(  # 初始化对象状态并保留继承层的既有配置。
            'information_gain' if method in _sweep_ASSEMBLY_METHODS else method, seed, belief, start_kind
        )
        self.name = method  # 保留新IG的独立方法名称。
        self.order = list(range(start_kind, 8)) + list(range(start_kind))  # 成功后固定顺序切换。
        self.exploration_steps = 0  # 独立统计实际表面探索动作数。
        self.action_steps = 0  # 探索和装配共享的高层动作时钟，每个动作只推进一次。
        self.last_attempt = -100  # 仅供原四方法的公共周期装配协议计时。
        self.failed = []  # 保存尝试位姿和证据量，抑制没有新证据的重复失败。
        self.assembly_decisions = []  # 与原IG诊断分开记录任务成功概率和二值信息。
        self.last_decision = None  # 当前步最终被执行动作的完整效用分解。
        self.inventory = dict(inventory or {k: False for k in range(8)})  # 已知夹持库存的公母属性，不含环境位姿。

    @property  # 计算当前尚未完成、且按工具覆盖排序的阶段工具。
    def current_kind(self):  # 定义函数：返回当前固定夹持的工具类型。
        return next((k for k in self.order if k not in self.belief.completed), None)

    def held_command(self, xyz, step, start_kind=1, direction=0):  # 定义函数：用当前固定公母工具构造探索指令。
        """同一个夹持零件用于本阶段所有探索；目标按工具支撑点定位。"""
        kind = self.current_kind  # 无论探索器内部步数如何，都禁止退回固定圆锥。
        female = self.inventory[kind]  # 公母角色来自已知库存，不随地图候选任意切换。
        direction = int(direction) % 5  # 各方法共享相同的有限工具姿态族。
        tilt = [0.0, 0.18, -0.18, 0.32, -0.32][direction]
        rv = _sweep_np.array([tilt, 0.12 * _sweep_np.sin(direction * 2.399963), 0.0])
        if kind == 1 and (not female):
            rv[0] += _sweep_np.pi  # 公头圆锥保持尖端向下，尺寸及几何完全不变。
        vertices = _sweep_np.vstack([p['vertices'] for p in _geometry_probe_cells(kind, female)])
        rotated = vertices.dot(_geometry_rotation(rv).T)
        low = rotated[:, 2].min()
        support = rotated[rotated[:, 2] <= low + 1e-06].mean(axis=0)
        xyz = _sweep_np.asarray(xyz, float).copy()
        target_xy = xyz[:2].copy()  # 对圆锥为尖端；对平端和母头为最低支撑集合的平均点。
        xyz[:2] -= support[:2]  # 倾斜时补偿当前实际工具的支撑点偏移。
        xyz[2] = -12.0  # 仅为期望终点；实际仍由连续碰撞在首次接触时停止。
        return dict(
            kind=kind,
            female=female,
            pose=_sweep_np.r_[xyz, rv],
            approach=_sweep_np.array([0.0, 0.0, 1.0]),
            target_xy=target_xy,
            held_kind=kind,
        )

    def exploration_candidate(self):  # 定义函数：生成探索候选并按当前策略选优。
        """临时注入当前工具命令工厂，仅影响本工作进程内本次候选生成。"""
        global _geometry_command_at  # 声明需临时替换并恢复的共享函数或类绑定，保持整合前的作用域效果。
        previous = _geometry_command_at  # 只替换内存函数引用，不改动原源文件。
        _geometry_command_at = self.held_command  # 原四策略的全部候选与IG预测接收实际夹持几何。
        try:
            return super().next(self.action_steps)  # 两种IG都按全部实际动作推进候选索引。
        finally:  # 无论成功或异常都执行清理并恢复共享绑定。
            _geometry_command_at = previous  # 即使候选生成失败也恢复导入模块，防止跨任务污染。

    def attempts(self):  # 定义函数：生成当前工具的可尝试装配候选。
        kind = self.current_kind  # 只允许尝试当前夹持物体，成功才切换下一件。
        if kind is None:
            return []
        result = []
        for m in self.belief.maps:
            for item in m['items']:
                if item['kind'] != kind or item.get('assembled') or item['points'] < 5:
                    continue  # 不允许为了某个估计临时把当前公头变成母头，反之亦然。
                if bool(item['male']) != self.inventory[kind]:
                    continue  # 不允许为了某个估计临时把当前公头变成母头，反之亦然。
                command = dict(
                    mode='assembly',
                    kind=kind,
                    female=self.inventory[kind],
                    pose=item['pose'].copy(),
                    target_xy=item['pose'][:2].copy(),
                )
                local_count = self.local_evidence_count(command['pose'])
                repeated = any(
                    (
                        c['kind'] == kind
                        and c['female'] == command['female']
                        and (_geometry_pose_error(command['pose'], c['pose'], kind)[0] < 0.15)
                        and (_geometry_pose_error(command['pose'], c['pose'], kind)[1] < 0.5)
                        and (local_count < count + 3)
                        for (c, count) in self.failed[-64:]
                    )
                )
                duplicate = any(
                    (
                        _geometry_pose_error(command['pose'], c['pose'], kind)[0] < 0.05
                        and _geometry_pose_error(command['pose'], c['pose'], kind)[1] < 0.2
                        for c in result
                    )
                )
                if not repeated and (not duplicate):
                    result.append(command)  # 相同位姿只保留一次，不按坐标排序打乱MAP顺序。
        return result

    def assembly_information(self, command):  # 定义函数：估计装配二值反馈的信息增益与收益。
        """用确定性协方差样本预测整条螺旋的成功概率及二值反馈互信息。"""
        (probabilities, weights) = ([], [])  # 逐地图的预测成功率及地图权重。
        poses = _sweep_spiral_poses(command)  # 与执行器共享有限搜索范围和离散采样。
        for candidate_map in self.belief.maps:
            item = next(  # 从当前候选地图中查找对应模板；不存在时使用缺省值。
                (entry for entry in candidate_map['items'] if entry['kind'] == command['kind']), None
            )
            probability = 0.0  # 缺失或公母不匹配的地图不能预测成功。
            if item is not None and command['female'] == bool(item['male']):
                covariance = 0.5 * (item['covariance'] + item['covariance'].T)  # 消除浮点非对称。
                (values, vectors) = _sweep_np.linalg.eigh(covariance)  # 六维局部协方差的确定性采样。
                offsets = vectors * _sweep_np.sqrt(_sweep_np.maximum(values, 0.0) * 8.0)  # 中心权重1/4，十二个侧点各1/16，保持二阶矩。
                hypotheses = [item['pose']] + [  # 同时传播位置与角度不确定性。
                    item['pose'] + sign * offsets[:, axis] for axis in range(6) for sign in [-1.0, 1.0]
                ]
                masses = _sweep_np.array([0.25] + [0.0625] * 12)  # 非负归一化积分权重。
                outcomes = []  # 样本是否能在有限螺旋中配合。
                for sample_index, pose in enumerate(hypotheses):
                    hypothesis = dict(item, pose=pose)  # 只替换在线假设，禁止读取真实场景。
                    if getattr(self, 'use_sweep', False):
                        free = self.belief.local_free(item['pose'][None, :3], item['male'])
                        if len(free):
                            signed = _geometry_field(free, item['kind'], pose)
                            violation = _sweep_np.maximum(-signed if item['male'] else signed, 0.0)
                            masses[sample_index] *= _sweep_np.exp(
                                -min(40.0, float(_sweep_np.mean(violation**2)) / 0.01)
                            )
                    for failed, observed_count in self.failed[-32:]:
                        if (
                            failed['kind'] == command['kind']
                            and _sweep_spiral_hit(failed, hypothesis, failed.get('spiral_path'))
                            is not None
                        ):
                            masses[sample_index] *= _sweep_np.exp(-4.0)  # 与实际失败矛盾的局部样本降权。
                    outcomes.append(_sweep_spiral_hit(command, hypothesis, poses) is not None)  # 预测整条路径而非仅名义点。
                masses /= masses.sum()  # 在已知失败反馈下重新归一化。
                probability = float(masses.dot(outcomes))  # 对局部位姿不确定性边缘化。
                probability *= min(1.0, item['points'] / 12.0) * _sweep_np.exp(  # 稀疏点和残差抑制不可靠拟合。
                    -min(10.0, item['cost'] / 0.1)
                )
            probabilities.append(float(_sweep_np.clip(probability, 0.0, 1.0)))  # 保留确定失败和确定成功的端点。
            weights.append(candidate_map['weight'])  # 地图权重已包含接触和装配反馈。
        weights = _sweep_np.asarray(weights, float)  # 可归一化浮点向量。
        if not len(weights):
            return (0.0, 0.0)  # 无地图时不声称存在装配成功收益。
        weights /= weights.sum()  # 使用全部有限地图的归一化权重。
        probability = float(weights.dot(probabilities))  # 边缘成功概率。

        def binary_entropy(value):  # 定义函数：处理binary_entropy对应的运行步骤。
            return _geometry_entropy([value, 1.0 - value])  # Bernoulli熵，单位为nat。

        information = max(  # 地图与二值反馈的互信息。
            0.0,
            binary_entropy(probability)
            - sum((weight * binary_entropy(value) for (weight, value) in zip(weights, probabilities))),
        )
        return (probability, information)  # 成功收益与信息收益分别返回。

    def next(self, step):  # 定义函数：选择下一次探索或装配动作。
        """两种IG共享探索候选，新IG每步仅比较探索效用与装配效用。"""
        if self.current_kind is None:
            raise RuntimeError('All objects already assembled')  # 全部完成后不再产生动作。
        assert step == self.action_steps  # 不允许装配后沿用旧探索索引。
        attempts = self.attempts()  # 五种方法共用地图位姿与失败重复抑制规则。
        due = step - self.last_attempt >= 5  # 原四方法保留公共周期确认。
        record = None  # 只有最终执行探索时才记录探索评分。
        if self.name not in _sweep_ASSEMBLY_METHODS and due and attempts:
            command = attempts[0]  # 周期基线尝试首个地图候选。
            self.last_decision = dict(  # 区分周期触发与效用选择。
                mode='assembly', probability=None, binary_mi=0.0, utility=0.0, source='common_periodic'
            )
        else:
            old_count = len(self.actions)  # 候选生成前的已执行动作数。
            old_decisions = len(self.decisions)  # 候选落选时需撤销临时诊断。
            exploration = self.exploration_candidate()  # 完全调用继承的原IG或对应基线。
            self.actions.pop()  # 撤销尚未执行的探索候选记录，防止装配替代探索后留下虚假访问。
            if len(self.decisions) > old_decisions:
                record = self.decisions.pop()  # 暂存探索评分；只有最终选择探索时才把它计入执行历史。
            assert len(self.actions) == old_count  # 候选生成不改变最终动作计数。
            command = dict(exploration, mode='explore', held_kind=self.current_kind)  # 当前工具贯穿探索与装配。
            raw_score = float(record['score']) if record and (not record.get('coverage')) else 0.7  # 覆盖分支无互信息，用固定调度效用。
            best = 1.0 - _sweep_np.exp(-max(0.0, raw_score))  # 把探索评分压缩到零至一的效用尺度，供装配候选直接比较。
            self.last_decision = dict(  # 保存探索比较基准。
                mode='explore',
                probability=0.0,
                binary_mi=0.0,
                utility=best,
                source='exploration',
                exploration_utility=best,
            )
            best_assembly = 0.0  # 保存全部装配候选的最大效用。
            if self.name in _sweep_ASSEMBLY_METHODS:
                for trial in attempts:
                    (probability, information) = self.assembly_information(trial)  # 螺旋成功概率与二值信息。
                    utility = _sweep_ASSEMBLY_REWARD * probability + information  # 装配效用由预期成功奖励与二值反馈信息量组成。
                    best_assembly = max(best_assembly, utility)  # 包含最终落选的装配候选。
                    if utility > best:  # 只有装配效用超过当前最优探索效用时，才将本步改为装配。
                        (command, best) = (trial, utility)  # 与同一步探索收益直接比较。
                        self.last_decision = dict(  # 保留完整决策证据。
                            mode='assembly',
                            probability=probability,
                            binary_mi=information,
                            utility=utility,
                            source='task_information_gain',
                            exploration_utility=1.0 - _sweep_np.exp(-max(0.0, raw_score)),
                        )
            self.last_decision.update(assembly_utility=best_assembly, assembly_candidates=len(attempts))  # 离线诊断不改变决策。
        if command['mode'] == 'assembly':
            self.last_attempt = step  # 仅更新公共周期协议的上次尝试时刻。
        else:
            self.exploration_steps += 1  # 真实表面接触探索单独计数。
            if record is not None:
                self.decisions.append(record)  # 只保留最终执行的探索评分。
        self.actions.append(command)  # 只记录最终执行的动作，使覆盖历史与真实执行保持一致。
        self.action_steps += 1  # 探索和装配宏动作共用同一个预算时钟，每次均消耗一步。
        self.assembly_decisions.append(dict(self.last_decision, step=step + 1, held=self.current_kind))  # 一步一个最终动作记录。
        return command  # 下一步仍进入同一个选择函数。

    def feedback_result(self, command, success):  # 定义函数：在装配反馈后更新策略时钟与尝试记录。
        if not success:  # 失败时保存尝试位姿和当时局部点数；证据未增长前抑制同一位置反复装配。
            self.failed.append(  # 保存完整失败路径和当时局部证据量。
                (dict(command, pose=command['pose'].copy()), self.local_evidence_count(command['pose']))
            )
        self.belief.accept_feedback(command, success)  # 将二值反馈交给地图重加权；只有成功才将工具对应对象记为已完成。

    def local_evidence_count(self, pose):  # 定义函数：统计目标邻域的已测接触证据。
        return int(
            _sweep_np.sum(_sweep_np.linalg.norm(self.belief.points[:, :2] - pose[:2], axis=1) < 13.0)
        )


_sweep__CONTACT_GROUPS = _geometry_contact_groups
_sweep__FIT_CANDIDATE = _geometry_fit_candidate

# 扫掠证据融合：永久体素去重、有界自由点集、孔连通域及自由空间拟合约束。
class _sweep_SweptAssemblyBelief(_sweep_AssemblyBelief):  # 定义类：把实测扫掠自由空间接入聚类与模板拟合。
    """接触信念增加永久、去重、有界的自由空间中心点网格。"""

    def __init__(self):  # 定义函数：初始化对象状态并保留继承层的既有配置。
        super().__init__()  # 初始化对象状态并保留继承层的既有配置。
        self.free_mask = _sweep_np.zeros(len(_sweep_VOXEL_CENTERS), bool)
        self.sweep_enabled = False
        self.cavity_labels = _sweep_np.zeros(_sweep_VOXEL_SHAPE, int)

    @property  # 读取永久自由掩码对应的扫掠体素中心。
    def swept(self):  # 定义函数：按需取得累计扫掠体素的中心点。
        return _sweep_VOXEL_CENTERS[self.free_mask]

    def groups(self, points):  # 定义函数：结合已装配位置处理接触点聚类。
        groups = _sweep__CONTACT_GROUPS(points) ##获取当前的基础聚类结果索引
        if not self.sweep_enabled or not len(points):
            return groups
        support = []
        for group in groups:
            cloud = points[group]
            if _sweep_np.max(cloud[:, 2]) > 1e-05: ##只为位于凹半空间的接触簇寻找自由体素支撑，凸半空间的接触簇不考虑自由体素支撑。
                support.append(set())
                continue
            nearby = self.swept ##累计确认过的自由体素中心坐标
            nearby = nearby[
                (nearby[:, 2] < 0.0)
                & (_sweep_np.linalg.norm(nearby[:, :2] - cloud[:, :2].mean(axis=0), axis=1) < 13.0)
            ] ##自由体素只保留凹部且与当前簇中心距离小于13mm的
            if len(nearby):
                distance = _sweep_cKDTree(cloud).query(nearby)[0] ##计算当前簇中每个点到自由体素的最近距离
                indices = _sweep_np.floor(
                    (nearby[distance < 3.5] - _sweep_VOXEL_ORIGIN) / _sweep_VOXEL_SIZE
                ).astype(int) ##记录当前簇中存在至少一个点到自由体素的最近距离小于3.5mm的自由体素索引
                support.append(set(self.cavity_labels[tuple(indices.T)]) - {0}) ##读取板下自由连通区域编号，表示当前簇附近可能存在的联通的自由空间编号
            else:
                support.append(set())
        for first in range(len(groups)):
            for second in range(first + 1, len(groups)):
                if not support[first].intersection(support[second]): ##检查两簇对应的联通自由空间是否有交集
                    continue
                combined = _sweep_np.r_[groups[first], groups[second]]
                if len(combined) and _sweep_np.ptp(points[combined, :2], axis=0).max() < 21.0: ##检查合并后的簇平面尺寸是否小于21mm
                    (groups[first], groups[second]) = (combined, _sweep_np.empty(0, int))
                    support[first] |= support[second]
                    support[second] = set()
        return sorted([group for group in groups if len(group)], key=len, reverse=True)

    def local_free(self, points, male, empty=None):  # 定义函数：选择拟合邻域及对应半空间的自由证据。
        center = _sweep_np.mean(points, axis=0)
        cloud = self.swept  # 选取对象附近、对应凹凸半空间内的扫掠自由证据。
        selected = _sweep_np.linalg.norm(cloud[:, :2] - center[:2], axis=1) < 13.0  # 只取接触簇平面中心13毫米内的自由体素，控制拟合证据范围。
        selected &= cloud[:, 2] > 0.0 if male else cloud[:, 2] < 0.0  # 只取接触簇平面中心13毫米内的自由体素，控制拟合证据范围。
        cloud = cloud[selected & (_sweep_np.abs(cloud[:, 2]) <= 15.0)]  # 选取对象附近、对应凹凸半空间内的扫掠自由证据。
        if empty is not None and len(empty):
            cloud = _sweep_np.vstack([cloud, empty[_sweep_np.abs(empty[:, 2]) <= 15.0]])  # 选取对象附近、对应凹凸半空间内的扫掠自由证据。
        return _geometry_voxel_unique(cloud, 0.6, 2400)

    def fit_free(self, points, kind, initial=None, nfev=60, empty=None, male=None):  # 定义函数：将局部自由空间约束接入模板拟合。
        male = bool(_sweep_np.max(points[:, 2]) > 1e-05) if male is None else male
        cloud = self.local_free(points, male, empty)

        def select(pose):  # 定义函数：处理select对应的运行步骤。
            if len(cloud) <= 120:
                return cloud
            spread = _sweep_np.linspace(0, len(cloud) - 1, 80).astype(int)  # 均匀保留80个自由样本，防止只检查当前模型最违约的一小片区域。
            if pose is None:
                importance = -_sweep_np.abs(cloud[:, 2])  # 无初始位姿时偏重板面邻域；有位姿时优先选模型预测占据的实测自由位置。
            else:
                signed = _geometry_field(cloud, kind, pose)
                importance = -signed if male else signed  # 无初始位姿时偏重板面邻域；有位姿时优先选模型预测占据的实测自由位置。
            active = _sweep_np.argsort(importance, kind='stable')[-40:]  # 再加入40个最可能违反材料不等式的自由样本。
            return cloud[_sweep_np.unique(_sweep_np.r_[spread, active])]  # 合并均匀与活跃样本后去重，最多以120个自由点进入一次局部优化。

        candidate = _sweep__FIT_CANDIDATE(points, kind, initial, nfev, select(initial), male)
        if len(cloud):
            signed = _geometry_field(cloud, kind, candidate['pose'])
            violation = _sweep_np.maximum(-signed if male else signed, 0.0)  # 凸体不能占据已测自由点；孔模型必须包含板下已测自由点。
            if violation.max() > 0.08 and len(cloud) > 120:  # 首次拟合仍有明显自由违约时，围绕当前解重选活跃样本再拟合。
                candidate = _sweep__FIT_CANDIDATE(
                    points, kind, candidate['pose'], nfev, select(candidate['pose']), male
                )
                signed = _geometry_field(cloud, kind, candidate['pose'])
                violation = _sweep_np.maximum(-signed if male else signed, 0.0)  # 凸体不能占据已测自由点；孔模型必须包含板下已测自由点。
            penalty = float(_sweep_np.mean(violation**2))  # 用全部局部自由证据检查候选，防止抽样优化遗漏明显材料冲突。
            candidate['free_cost'] = penalty  # 保存自由空间违约代价，供诊断和候选地图匹配使用。
            candidate['score'] += penalty / 0.01  # 把自由空间违约加入模板匹配代价，惩罚预测材料占据实测空区域的解释。
        return candidate

    def update(self, observation):  # 定义函数：吸收本次观测并更新接触、自由空间与候选地图。
        global _geometry_contact_groups, _geometry_fit_candidate  # 声明需临时替换并恢复的共享函数或类绑定，保持整合前的作用域效果。
        if not self.sweep_enabled:
            return super().update(observation)
        sweep_ids = observation.get('sweep_ids', _sweep_np.empty(0, int))  # 只接收实际执行前缀生成的体素；候选动作的预测体素不进入信念。
        new_ids = sweep_ids[~self.free_mask[sweep_ids]]  # 用永久自由掩码去重，重复扫过的区域不会再次算作新证据。
        if len(new_ids):
            self.free_mask[new_ids] = True  # 永久标记本步实际经过的自由体素，供后续新颖度与信息量去重。
            sweep = _sweep_VOXEL_CENTERS[new_ids]  # 把本步新增自由体素转换为空间点，用于有界拟合样本集。
            self.empty = _geometry_voxel_unique(_sweep_np.vstack([self.empty, sweep]), 0.6, 18000)  # 在永久体素去重之外保留有界自由点集，控制后续拟合内存和计算量。
            below = self.free_mask.reshape(_sweep_VOXEL_SHAPE).copy()  # 对板下已测自由区域建立连通标签，辅助避免把同一孔错误拆簇。
            below[:, :, 9:] = False
            self.cavity_labels = _sweep_component_labels(below)[0]  # 只用板下自由连通域辅助聚类，不读取场景的真实孔编号。
            for track in self.previous:
                if _sweep_np.any(
                    _sweep_np.linalg.norm(sweep[:, :2] - track['center'][:2], axis=1) < 13.0
                ):
                    track['empty_count'] = -1  # 附近出现新自由证据时使缓存失效，即使没有新增接触也重新检验拟合。
        if 'command' in observation:
            samples = [
                _geometry_free_samples(observation['command'], micro['executed_pose'])
                for micro in observation.get('micro_observations', [])
            ]
            if samples:
                self.empty = _geometry_voxel_unique(_sweep_np.vstack([self.empty] + samples), 0.6, 18000)  # 在永久体素去重之外保留有界自由点集，控制后续拟合内存和计算量。
        (previous_groups, previous_fit) = (_geometry_contact_groups, _geometry_fit_candidate)
        (_geometry_contact_groups, _geometry_fit_candidate) = (self.groups, self.fit_free)  # 让基础地图更新临时使用扫掠辅助聚类与自由约束拟合，退出后恢复。
        try:
            return super().update(observation)
        finally:  # 无论成功或异常都执行清理并恢复共享绑定。
            (_geometry_contact_groups, _geometry_fit_candidate) = (previous_groups, previous_fit)  # 让基础地图更新临时使用扫掠辅助聚类与自由约束拟合，退出后恢复。

# 扫掠动作评分：在有限地图上预测可达路径，将新增自由空间纳入信息量与新颖度。
class _sweep_SweptAssemblyPolicy(_sweep_AssemblyPolicy):  # 定义类：将扫掠信息增益和新颖度加入动作评分。
    """八方法策略；三个_sweep变体把扫掠信息接入IG与新颖度。"""

    def __init__(self, method, seed, belief, start_kind=1, inventory=None):  # 定义函数：初始化对象状态并保留继承层的既有配置。
        base_method = _sweep_BASE_METHOD.get(method, method)
        super().__init__(base_method, seed, belief, start_kind, inventory)  # 初始化对象状态并保留继承层的既有配置。
        self.name = method
        self.external_name = method
        self.use_sweep = method in _sweep_SWEEP_METHODS
        self.belief.sweep_enabled = self.use_sweep
        self.sweep_cache = {}

    def oriented_command(self, point, orientation):  # 定义函数：按实际夹持工具和目标朝向构造指令。
        command = self.held_command(
            _sweep_np.r_[_sweep_np.asarray(point)[:2], -12.0], self.action_steps, self.start_kind, 0
        )
        direction = orientation % 9
        tilt = [0.0, 0.3, -0.3, 0.6, -0.6, 0.9, -0.9, 1.2, -1.2][direction]
        yaw = orientation // 9 * _sweep_np.pi / 2.0
        matrix = _geometry_rotation([0.0, 0.0, yaw]).dot(_geometry_rotation([tilt, 0.0, 0.0]))
        matrix = matrix.dot(_geometry_rotation(command['pose'][3:]))
        command['pose'][3:] = _sweep_Rotation.from_matrix(matrix).as_rotvec()
        vertices = _sweep_np.vstack(
            [part['vertices'] for part in _geometry_probe_cells(command['kind'], command['female'])]
        )
        rotated = vertices.dot(matrix.T)
        support = rotated[rotated[:, 2] <= rotated[:, 2].min() + 1e-06].mean(axis=0)
        command['pose'][:2] = _sweep_np.asarray(point)[:2] - support[:2]
        return command

    def information(self, command):  # 定义函数：计算候选动作的信息增益与位姿评分。
        if not self.use_sweep:
            return super().information(command)
        metrics = self.sweep_metrics(command)
        return (metrics['contact_mi'], metrics['pose_gain'], metrics['predicted_distinct'])

    def sweep_metrics(self, command):  # 定义函数：预测扫掠自由空间的信息增益和新颖度。
        """有限地图预测可达扫掠前缀，估计新体素的占据熵下降与空间新颖度。"""
        key = command['pose'].tobytes()  # 同一轮对同一工具位姿只预测一次；候选切换后缓存由动作生成层清空。
        if key in self.sweep_cache:
            return self.sweep_cache[key]
        tool = _geometry_transform(  # 将当前公母工具的表面采样点变换到候选位姿。
            _geometry_probe_samples(command['kind'], command['female']), command['pose']
        )
        heights = _sweep_np.linspace(70.0, 0.0, 36)  # 从目标上方70毫米向下建立扫掠预测高度层。
        cloud = (tool[None, :, :] + heights[:, None, None] * _sweep_np.array([0.0, 0.0, 1.0])).reshape(  # 展开各高度层的工具表面样本，用于预测首次阻挡。
            -1, 3
        )
        maps = self.belief.maps[:3] or [dict(items=[], weight=1.0)]  # 使用前三张候选地图预测局部环境对该路径的影响。
        weights = _sweep_np.array([entry['weight'] for entry in maps], float)  # 读取前三张地图的概率权重。
        weights /= weights.sum()  # 只在所选前三张地图内归一化，避免遗漏地图权重影响尺度。
        information = novelty = volume = pose_gain = 0.0  # 分别累计扫掠熵代理、新空间比例、加权体积和对象位姿收益。
        codes = []
        for candidate_map, weight in zip(maps, weights):
            material = cloud[:, 2].copy()  # 先用公开平板初始化材料场，再叠加候选地图中的凸起或凹孔。
            for item in candidate_map['items']:
                if _sweep_np.linalg.norm(item['pose'][:2] - command['pose'][:2]) >= 23.0:  # 预测仅考虑工具中心23毫米内的候选物体，控制每次评分的查询量。
                    continue
                signed = _geometry_field(cloud, item['kind'], item['pose'])  # 在预测路径样本处查询当前假设物体的表面场。
                material = (  # 先用公开平板初始化材料场，再叠加候选地图中的凸起或凹孔。
                    _sweep_np.minimum(material, _sweep_np.maximum(signed, -cloud[:, 2]))
                    if item['male']
                    else _sweep_np.maximum(material, -signed)
                )
            stages = _sweep_np.flatnonzero(  # 找出任一工具表面样本进入预测材料的高度层。
                (material.reshape(len(heights), len(tool)) <= 0.0).any(axis=1)
            )
            height = heights[max(0, int(stages[0]) - 1)] if len(stages) else 0.0  # 取首次预测阻挡前的安全高度，形成可达扫掠前缀。
            (start, end) = (command['pose'].copy(), command['pose'].copy())  # 以安全起点到预测停止点的平移构造扫掠体，不把被阻挡后的路径计入。
            start[2] += 70.0
            end[2] += height
            identifiers = _sweep_swept_voxels(command, start, end)  # 把预测经过的工具材料转换为累计扫掠体素索引。
            points = _sweep_VOXEL_CENTERS[identifiers]  # 这里的 points 是预测扫掠体素中心，属于自由空间候选，非接触点。
            relevance = _sweep_np.exp(-_sweep_np.abs(points[:, 2]) / 5.0)  # 按距平板的高度指数衰减体素权重，衰减尺度仍为5毫米。
            unseen = ~self.belief.free_mask[identifiers]  # 标记本次路径中尚未被实测为空的体素。
            information += weight * float(relevance[unseen].sum()) * _sweep_np.log(2.0) / 100.0  # 分别累计扫掠熵代理、新空间比例、加权体积和对象位姿收益。
            novelty += weight * float(relevance[unseen].sum()) / max(1.0, float(relevance.sum()))  # 累计新增体素占本次预测扫掠体素的比例。
            volume += weight * float(relevance.sum()) * _sweep_VOXEL_SIZE**3  # 累积高度加权后的预测扫掠体积，使用原体素边长的三次方。
            codes.append(int(round(height / 2.0)))  # 用停止高度编码区分地图预测；不向策略提供真实对象身份。
            for item in candidate_map['items']:
                if item.get('assembled') or not len(points):
                    continue
                if _sweep_np.linalg.norm(item['pose'][:2] - command['target_xy']) > 18.0:  # 位姿收益只累计目标18毫米邻域内的未完成对象。
                    continue
                signed = _geometry_field(points, item['kind'], item['pose'])  # 在预测路径样本处查询当前假设物体的表面场。
                near = unseen & (_sweep_np.abs(signed) < 3.0)  # 只选尚未观测为空且距当前对象预测表面不足3毫米的体素。
                uncertainty = min(  # 将平移协方差与可观测角度方差组合，并按原规则截断到3。
                    3.0,
                    _sweep_np.trace(item['covariance'][:3, :3])
                    + 20.0 * _geometry_orientation_variance(item),
                )
                pose_gain += weight * uncertainty * float(relevance[near].sum()) / 10.0  # 用新增路径证据衡量附近对象位姿不确定度的预期下降。
        probability = [  # 将停止高度按2毫米编码后合并地图权重，得到有限接触结果的概率分布。
            sum((weight for (code, weight) in zip(codes, weights) if code == unique))
            for unique in sorted(set(codes))
        ]
        result = dict(  # 返回扫掠信息量、新颖度、体积和接触预测指标。
            sweep_ig=float(information),
            sweep_novelty=float(novelty),
            predicted_sweep_volume=float(volume),
            contact_mi=_geometry_entropy(probability),
            pose_gain=float(pose_gain),
            predicted_distinct=float(len(probability)),
        )
        self.sweep_cache[key] = result  # 本轮朝向选择和候选评分复用同一预测结果。
        return result

    def exploration_candidate(self):  # 定义函数：生成探索候选并按当前策略选优。
        if not self.use_sweep:
            return super().exploration_candidate()
        self.sweep_cache = {}
        groups = self.belief.groups(self.belief.points)
        history = _sweep_np.array(
            [entry.get('target_xy', entry['pose'][:2]) for entry in self.actions]
        ).reshape(-1, 2)
        coverage = not groups or (len(groups) < 8 and self.action_steps % 3 == 0)
        if groups and len(groups) < 8:
            visits = [
                sum(
                    (
                        _sweep_np.linalg.norm(
                            entry.get('target_xy', entry['pose'][:2])
                            - self.belief.points[group, :2].mean(axis=0)
                        )
                        < 11.0
                        for entry in self.actions
                    )
                )
                for group in groups
            ]
            coverage = coverage or all((value >= 40 for value in visits))
        if coverage:
            command = super().exploration_candidate()
            choices = [
                self.oriented_command(command['target_xy'], index)
                for index in [0, 1 + self.action_steps % 8, 9 + 1 + self.action_steps % 8]
            ]
            command = max(choices, key=lambda candidate: self.sweep_metrics(candidate)['sweep_ig'])
            self.actions[-1] = command
            metrics = self.sweep_metrics(command)
            if self.method != 'frontier':
                self.decisions[-1].update(metrics)  # 吸收本次观测并更新接触、自由空间与候选地图。
            else:
                self.decisions.append(  # 保存最终执行动作的评分分解。
                    dict(
                        mi=0.0, pose=0.0, novelty=0.0, score=0.7, distinct=0.0, coverage=True, **metrics
                    )
                )
            return command
        priorities = []
        for group in groups:
            center = self.belief.points[group].mean(axis=0)
            visit = sum(
                (
                    _sweep_np.linalg.norm(entry.get('target_xy', entry['pose'][:2]) - center[:2]) < 11.0
                    for entry in self.actions
                )
            )
            priority = 40.0 / (len(group) + 2.0) + 2.0 / _sweep_np.sqrt(visit + 1.0) + 2.0
            if self.belief.tracks:
                track_index = int(
                    _sweep_np.argmin(
                        [_sweep_np.linalg.norm(track['center'] - center) for track in self.belief.tracks]
                    )
                )
                track = self.belief.tracks[track_index]
                estimate = next(  # 从当前候选地图中查找对应模板；不存在时使用缺省值。
                    (entry for entry in self.belief.estimates if entry['track'] == track_index), None
                )
                if _sweep_np.linalg.norm(track['center'] - center) < 8.0 and estimate is not None:
                    variance = _sweep_np.trace(
                        estimate['covariance'][:3, :3]
                    ) + 20.0 * _geometry_orientation_variance(estimate)
                    priority += min(2.0, variance) - 2.0 + min(2.0, estimate['cost'] * 20.0)
                    if estimate.get('confirmed', False) and len(group) >= 18:
                        priority *= 0.04
            priorities.append(priority)
        cloud = self.belief.points[groups[int(_sweep_np.argmax(priorities))]]
        center = cloud.mean(axis=0)
        center[:2] = (cloud[:, :2].max(axis=0) + cloud[:, :2].min(axis=0)) * 0.5
        visit = sum(
            (
                _sweep_np.linalg.norm(entry.get('target_xy', entry['pose'][:2]) - center[:2]) < 11.0
                for entry in self.actions
            )
        )
        extent = float(_sweep_np.clip(_sweep_np.ptp(cloud[:, :2], axis=0).max() * 0.5 + 1.0, 2.5, 7.0))
        (commands, records) = ([], [])
        for index in range(18):
            angle = (visit + index) * 2.399963
            radius = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25][(visit + index) % 6] * extent
            point = center + _sweep_np.array(
                [radius * _sweep_np.cos(angle), radius * _sweep_np.sin(angle), 0.0]
            )
            point[:2] = _sweep_np.clip(point[:2], [1.0, 1.0], [119.0, 79.0])
            direction = visit % 5 if self.method == 'frontier' else (visit + index) % 5
            command = self.held_command(point, self.action_steps, self.start_kind, direction)
            choices = [
                command,
                self.oriented_command(point, 1 + (visit + index) % 8),
                self.oriented_command(point, 10 + (visit + index) % 8),
            ]
            command = max(
                choices,
                key=lambda candidate: self.sweep_metrics(candidate)['sweep_ig']
                + 0.1 * self.sweep_metrics(candidate)['pose_gain'],
            )
            spatial_novelty = (
                float(_sweep_np.clip(_sweep_cKDTree(history).query(point[:2])[0] / 2.0, 0.0, 1.0))
                if len(history)
                else 1.0
            )
            (mi, pose, distinct) = (
                self.information(command) if self.method != 'frontier' else (0.0, 0.0, 0.0)
            )
            metrics = self.sweep_metrics(command)
            score = (
                mi
                + 0.1 * pose
                + 0.5 * spatial_novelty
                + _sweep_SWEEP_INFO_WEIGHT * metrics['sweep_ig']
                + _sweep_SWEEP_NOVELTY_WEIGHT * metrics['sweep_novelty']
                if self.method != 'frontier'
                else spatial_novelty + _sweep_SWEEP_NOVELTY_WEIGHT * metrics['sweep_novelty']
            )
            commands.append(command)  # 保存一个待比较的探索或装配动作。
            records.append(
                dict(
                    mi=mi,
                    pose=pose,
                    distinct=distinct,
                    novelty=spatial_novelty,
                    score=float(score),
                    coverage=False,
                    **metrics,
                )
            )
        selected = int(_sweep_np.argmax([record['score'] for record in records]))
        self.actions.append(commands[selected])  # 保存一个待比较的探索或装配动作。
        self.decisions.append(records[selected])  # 保存最终执行动作的评分分解。
        return commands[selected]


_sweep_AssemblyBelief = _sweep_SweptAssemblyBelief
_sweep_AssemblyPolicy = _sweep_SweptAssemblyPolicy


def _sweep_run_one(task):  # 定义函数：运行一个固定种子、凹凸比例和方法的实验条件。
    """固定动作总预算；每一步都评估不确定性，完成后仅把曲线保持至预算末端。"""
    (seed, solids, method, budget, start_kind, example, progress) = task
    scene = _geometry_make_scene(seed, solids)
    environment = _geometry_collision_environment(scene)  # 与原程序相同的真实场景及几何精度。
    checks = _geometry_audit_material(scene, environment, seed)
    belief = _sweep_AssemblyBelief()
    inventory = {site['kind']: bool(site['male']) for site in scene}  # 仅公开已知互补库存的公母属性，不公开位姿。
    policy = _sweep_AssemblyPolicy(method, seed, belief, start_kind, inventory)
    (risk, located, accepted, confirmed) = ([1.0], [0], [0], [0])
    uncertainty = [belief.uncertainty()]
    (assembled, attempts_curve, failed_curve) = ([0], [0], [0])
    (contact_counts, frames, events, timings) = ([], [], [], [])
    first = completion = None
    raw_points = background = blocked = attempts = failures = 0
    rotation_queries = rotation_checks = 0
    rotation_radians = rotation_translation = 0.0
    penetration = residual = 0.0
    started = _sweep_time.perf_counter()
    frame_steps = set(_sweep_np.linspace(0, budget - 1, 26).astype(int))
    switches = []
    held_history = []
    for step in range(budget):
        tick = _sweep_time.perf_counter()
        if completion is not None:
            risk.append(risk[-1])
            located.append(located[-1])
            accepted.append(accepted[-1])
            confirmed.append(confirmed[-1])
            uncertainty.append(dict(uncertainty[-1]))
            assembled.append(assembled[-1])
            attempts_curve.append(attempts)
            failed_curve.append(failures)  # 保存失败装配的位置和局部证据数量。
            contact_counts.append(0)
            continue  # 全部完成后不执行额外动作，统计曲线显式保持。
        expected_kind = policy.current_kind
        command = policy.next(step)
        held_history.append(
            dict(step=step + 1, kind=command['kind'], female=command['female'], mode=command['mode'])
        )
        assert command['kind'] == expected_kind  # 核对几何模板编号字段等于expected_kind，失败时保留原有断言行为。
        assert command['kind'] == policy.current_kind  # 装配和探索都必须使用同一当前夹持件。
        assert command['female'] == policy.inventory[policy.current_kind]  # 工具角色在阶段内固定。
        if command['mode'] == 'assembly':
            success = _sweep_execute_assembly(scene, command)
            attempts += 1
            failures += int(not success)
            policy.feedback_result(command, success)  # 在装配反馈后更新策略时钟与尝试记录。
            if success:
                assert policy.current_kind != command['kind']  # 核对policy.current_kind不等于几何模板编号字段，失败时保留原有断言行为。
                switches.append(dict(step=step + 1, previous=command['kind'], next=policy.current_kind))
            else:
                assert policy.current_kind == expected_kind  # 核对policy.current_kind等于expected_kind，失败时保留原有断言行为。
            observation = dict(  # 装配不生成几何接触点。
                points=_sweep_np.empty((0, 3)),
                executed_pose=command['executed_pose'].copy(),
                blocked=False,
            )
            events.append(
                dict(
                    step=step + 1,
                    kind=command['kind'],
                    female=command['female'],
                    pose=command['executed_pose'].copy(),
                    success=success,
                    nominal_pose=command['pose'].copy(),
                    spiral_queries=command['spiral_queries'],
                    spiral_distance=command['spiral_distance'],
                    probability=policy.last_decision['probability'],
                )
            )
            if progress and success:
                print(
                    'SWITCH seed={} solids={} {} step={} success_kind={} next_kind={}'.format(
                        seed, solids, method, step + 1, command['kind'], policy.current_kind
                    ),
                    flush=True,
                )
            u = belief.update(observation)  # 装配确认不生成几何相交点或伪空闲样本。
        else:
            command['collect_sweep'] = policy.use_sweep
            if policy.use_sweep:
                command['sweep_profile'] = _sweep_os.environ.get('ASSEMBLY_SWEEP_PROFILE', 'balanced')
            (observation, audit) = _sweep_query_scene_v3(scene, command, environment=environment)
            rotation_queries += observation.get('rotation_queries', 0)
            rotation_checks += observation.get('rotation_checks', 0)
            rotation_radians += observation.get('rotation_radians', 0.0)
            rotation_translation += observation.get('rotation_translation', 0.0)
            penetration = max(penetration, audit['max_penetration'])
            residual = max(residual, audit['max_boundary_residual'])
            background += int(audit['background_blocked'])
            blocked += int(observation['blocked'])
            command['executed_pose'] = observation['executed_pose'].copy()
            if policy.use_sweep:
                for key in [
                    'rotation_path',
                    'rotation_queries',
                    'rotation_checks',
                    'rotation_radians',
                    'rotation_translation',
                    'rotation_mode',
                ]:
                    if key in observation:
                        command[key] = observation[key]
            observation['command'] = command
            u = belief.update(observation)  # 装配确认不生成几何相交点或伪空闲样本。
        raw_points += len(observation['points'])
        contact_counts.append(len(observation['points']))
        evaluation = _geometry_evaluate(belief, scene)  # 真值仅用于离线评价，不回传策略。
        risk.append(u['overall'])
        uncertainty.append(u)
        located.append(evaluation['located'])
        accepted.append(evaluation['accepted'])
        confirmed.append(evaluation['confirmed_located'])
        assembled.append(len(belief.completed))
        attempts_curve.append(attempts)
        failed_curve.append(failures)  # 保存失败装配的位置和局部证据数量。
        if first is None and evaluation['complete']:
            first = step + 1
        if len(belief.completed) == 8:
            completion = step + 1
        if example and (
            step in frame_steps
            or completion is not None
            or (switches and step + 1 in [switches[-1]['step'], switches[-1]['step'] + 1])
        ):
            command['executed_pose'] = observation['executed_pose'].copy()
            frames.append(
                dict(
                    step=step + 1,
                    command=command,
                    points=belief.points.copy(),
                    latest=observation['points'].copy(),
                    start=command['pose'].copy(),
                    estimates=[dict(e, pose=e['pose'].copy()) for e in belief.estimates],
                    labels=belief.labels.copy(),
                    completed=sorted(belief.completed),
                    held=policy.current_kind,
                )
            )
        timings.append(_sweep_time.perf_counter() - tick)
        if progress and (step + 1) % progress == 0:
            print(
                'PROGRESS seed={} solids={} {} step={} located={}/8 assembled={}/8 attempts={} points={} seconds={:.1f}'.format(
                    seed,
                    solids,
                    method,
                    step + 1,
                    located[-1],
                    assembled[-1],
                    attempts,
                    len(belief.points),
                    _sweep_time.perf_counter() - started,
                ),
                flush=True,
            )
    errors = []
    for site in scene:
        estimate = next((e for e in belief.estimates if e['kind'] == site['kind']), None)  # 从当前候选地图中查找对应模板；不存在时使用缺省值。
        (center, angle) = (
            _geometry_pose_error(estimate['pose'], site['pose'], site['kind'])
            if estimate
            else (float('nan'), float('nan'))
        )
        correct = bool(
            estimate is not None
            and center < _sweep_CENTER_TOL
            and (angle < _sweep_ANGLE_TOL)
            and (estimate['male'] == site['male'])
        )
        observed = (
            int(_sweep_np.sum(abs(_geometry_field(belief.points, site['kind'], site['pose'])) < 1e-05))
            if len(belief.points)
            else 0
        )
        errors.append(
            dict(
                kind=site['kind'],
                male=site['male'],
                center=center,
                angle=angle,
                correct=correct,
                observed=observed,
                confirmed=bool(estimate and estimate.get('confirmed')),
                assembled=site['kind'] in belief.completed,
            )
        )
    return dict(
        seed=seed,
        solid_count=solids,
        method=method,
        start_kind=start_kind,
        budget=budget,
        risk=_sweep_np.array(risk),
        located=_sweep_np.array(located),
        accepted=_sweep_np.array(accepted),
        confirmed_located=_sweep_np.array(confirmed),
        uncertainty=uncertainty,
        assembled=_sweep_np.array(assembled),
        attempts_curve=_sweep_np.array(attempts_curve),
        failed_curve=_sweep_np.array(failed_curve),
        first=first,
        completion=completion,
        first_assembly=events[0]['step'] if events else None,
        final_complete=located[-1] == 8,
        final_located=located[-1],
        assembly_complete=completion is not None,
        assembled_count=assembled[-1],
        attempts=attempts,
        failures=failures,
        actions_taken=completion or budget,
        exploration_steps=policy.exploration_steps,
        risk_auc=float(_sweep_INTEGRATE(risk) / budget),
        located_auc=float(_sweep_INTEGRATE(_sweep_np.asarray(located) / 8.0) / budget),
        elapsed=_sweep_time.perf_counter() - started,
        mean_step_seconds=float(_sweep_np.mean(timings)),
        retained_points=len(belief.points),
        raw_points=raw_points,
        contact_counts=contact_counts,
        max_penetration=penetration,
        max_boundary_residual=residual,
        material_checks=checks,
        background_blocked=background,
        blocked=blocked,
        decisions=policy.decisions,
        assembly_decisions=policy.assembly_decisions,
        errors=errors,
        events=events,
        switches=switches,
        held_history=held_history,
        swept_points=len(getattr(belief, 'swept', [])),
        rotation_queries=rotation_queries,
        rotation_checks=rotation_checks,
        rotation_radians=rotation_radians,
        rotation_translation=rotation_translation,
        sweep_profile=_sweep_os.environ.get('ASSEMBLY_SWEEP_PROFILE', 'balanced'),
        sweep_novelty_mean=(
            float(_sweep_np.mean([d.get('sweep_novelty', 0.0) for d in policy.decisions]))
            if policy.decisions
            else 0.0
        ),
        example=dict(scene=scene, frames=frames) if example else None,
    )


def _sweep_audit_switches(row):  # 定义函数：核对固定工具顺序与仅成功后换件约束。
    """逐动作核对成功才切换，以及下一动作确实拿新零件探索或装配。"""
    expected = row['start_kind']
    order = list(range(expected, 8)) + list(range(expected))
    done = set()
    events = {event['step']: event for event in row['events']}
    for record in row['held_history']:
        assert record['kind'] == expected  # 核对几何模板编号字段等于expected，失败时保留原有断言行为。
        event = events.get(record['step'])
        if event and event['success']:
            assert event['kind'] == expected  # 核对几何模板编号字段等于expected，失败时保留原有断言行为。
            done.add(expected)  # 将元素加入去重集合。
            expected = next((kind for kind in order if kind not in done), None)  # 从当前候选地图中查找对应模板；不存在时使用缺省值。
    assert len(done) == row['assembled_count']  # 核对len(done)等于assembled_count字段，失败时保留原有断言行为。
    assert len(row['held_history']) == row['actions_taken']  # 核对len(row['held_history'])等于actions_taken字段，失败时保留原有断言行为。
    assert row['attempts'] + row['exploration_steps'] == row['actions_taken']  # 核对row['attempts'] + row['exploration_steps']等于actions_taken字段，失败时保留原有断言行为。
    assert len(row['assembly_decisions']) == row['actions_taken']  # 每个实际动作仅一次仲裁和一次计步。
    if row['method'] in _sweep_ASSEMBLY_METHODS:
        for decision in row['assembly_decisions']:
            chosen_assembly = decision['assembly_utility'] > decision['exploration_utility']  # 与执行代码相同的严格比较。
            assert chosen_assembly == (decision['mode'] == 'assembly')  # 全部步数禁止隐式周期或失败后专用触发。
    for event in row['events']:
        assert event['spiral_queries'] >= 1 and event['spiral_distance'] >= 0.0  # 内部成本与高层步数分别记录。


def _sweep_audit_batch(rows, args):  # 定义函数：核对预算、条件唯一性与实验完整性。
    """禁止漏跑、重复跑以及把一个种子的结果复制成多次实验。"""
    expected = {
        (seed, count, method, args.start_tool)
        for seed in range(args.seed_start, args.seed_start + args.seeds)
        for count in args.solid_counts
        for method in args.methods
    }
    observed = [(row['seed'], row['solid_count'], row['method'], row['start_kind']) for row in rows]
    assert len(rows) == len(expected) and set(observed) == expected
    for row in rows:
        _sweep_audit_switches(row)  # 核对固定工具顺序与仅成功后换件约束。
    for count in args.solid_counts:
        for method in args.methods:
            assert sum((r['solid_count'] == count and r['method'] == method for r in rows)) == args.seeds  # 核对sum((r['solid_count'] == count and r['method'] == metho等于args.seeds，失败时保留原有断言行为。


_sweep_SOLID_COLOR = '#2379b3'
_sweep_CAVITY_COLOR = '#d07821'
_sweep_PLANE_COLOR = '#92a6ac'


def _sweep_reference_plane(axis, bounds=(0.0, 120.0, 0.0, 80.0)):  # 定义函数：绘制公开平板参考面。
    """半透明零高度参照，不把该绘图网格解释为真实碰撞材料。"""
    (xmin, xmax, ymin, ymax) = bounds
    corners = _sweep_np.array(
        [[xmin, ymin, 0.0], [xmax, ymin, 0.0], [xmax, ymax, 0.0], [xmin, ymax, 0.0]]
    )
    axis.add_collection3d(
        _geometry_Poly3DCollection(
            [corners],
            facecolors=[(0.57, 0.65, 0.67, 0.07)],
            edgecolors=[(0.39, 0.49, 0.52, 0.65)],
            linewidths=0.7,
        )
    )
    segments = []
    for x in _sweep_np.arange(_sweep_np.ceil(xmin / 10.0) * 10.0, xmax + 0.1, 10.0):
        segments.append([[x, ymin, 0.0], [x, ymax, 0.0]])
    for y in _sweep_np.arange(_sweep_np.ceil(ymin / 10.0) * 10.0, ymax + 0.1, 10.0):
        segments.append([[xmin, y, 0.0], [xmax, y, 0.0]])
    axis.add_collection3d(
        _geometry_Line3DCollection(segments, colors='#667d84', linewidths=0.4, alpha=0.38)
    )
    axis.text(xmin, ymax, 0.4, 'z = 0 reference', fontsize=7, color='#405c65')  # 添加图中文字。


def _sweep_clip_display_face(face, male):  # 定义函数：按凹凸角色裁剪显示面片。
    """只裁展示面到板上/板下，不产生把孔口封死的新端盖。"""
    output = []
    sign = 1.0 if male else -1.0
    for a, b in zip(face, _sweep_np.roll(face, -1, axis=0)):
        (ia, ib) = (sign * a[2] >= -1e-08, sign * b[2] >= -1e-08)
        if ia:
            output.append(a)
        if ia != ib:
            output.append(a + a[2] / (a[2] - b[2]) * (b - a))
    return _sweep_np.asarray(output)


def _sweep_draw_object_v2(axis, item, annotated=False):  # 定义函数：绘制凸起实体或孔内壁。
    """蓝色为零平面上方突起，橙色为零平面下方空腔；加粗真实截口。"""
    (kind, pose, male) = (item['kind'], item['pose'], item['male'])
    polygons = [_geometry_move_poly(p, pose) for p in _geometry_POLY_TEMPLATES[kind]]
    color = _sweep_SOLID_COLOR if male else _sweep_CAVITY_COLOR
    (faces, rims) = ([], [])
    for poly in polygons:
        for indices in poly['faces']:
            face = poly['vertices'][indices]
            center = face.mean(axis=0)
            if _geometry_field(center[None], kind, pose)[0] < -0.015:
                continue
            clipped = _sweep_clip_display_face(face, male)
            if len(clipped) >= 3:
                faces.append(clipped)
            crossings = []
            for a, b in zip(face, _sweep_np.roll(face, -1, axis=0)):
                if a[2] * b[2] < 0.0:
                    crossings.append(a + a[2] / (a[2] - b[2]) * (b - a))
            if len(crossings) == 2:
                midpoint = _sweep_np.mean(crossings, axis=0)
                if abs(_geometry_field(midpoint[None], kind, pose)[0]) < 0.02:
                    rims.append(crossings)
    rgb = _geometry_matplotlib.colors.to_rgb(color)
    axis.add_collection3d(
        _geometry_Poly3DCollection(faces, facecolors=[rgb + (0.2 if male else 0.25,)], edgecolors='none')
    )
    _geometry_poly_wire(axis, polygons, color, 0.85, 0.55, 1.0 if male else -1.0)  # 绘制凸片棱线。
    if rims:
        axis.add_collection3d(_geometry_Line3DCollection(rims, colors=color, linewidths=1.7, alpha=1.0))
    if annotated:
        vertices = _sweep_np.vstack([p['vertices'] for p in polygons])
        z = float(vertices[:, 2].max() if male else vertices[:, 2].min())
        axis.plot([pose[0], pose[0]], [pose[1], pose[1]], [0.0, z], '--', c=color, lw=1.0)  # 绘制曲线。
        axis.text(  # 添加图中文字。
            pose[0],
            pose[1],
            z + (1.5 if male else -2.5),
            '{} {} {:+.1f}'.format(kind, 'solid' if male else 'cavity', z),
            color=color,
            fontsize=7,
        )


def _sweep_scene_legend(axis):  # 定义函数：建立场景图例。
    from matplotlib.lines import Line2D  # 导入Line2D，供本文件直接使用。

    handles = [
        Line2D([0], [0], color=_sweep_SOLID_COLOR, lw=2, label='Solid: above z=0'),
        Line2D([0], [0], color=_sweep_CAVITY_COLOR, lw=2, label='Cavity: below z=0'),
        Line2D([0], [0], color='#647d85', lw=1, label='Reference plane: z=0'),
    ]
    axis.legend(handles=handles, loc='upper left', fontsize=6, framealpha=0.8)  # 绘制图例。


def _sweep_draw_scene_v2(axis, scene, estimates=None, points=None, labels=None, command=None):  # 定义函数：绘制含凹孔内壁的场景视图。
    _sweep_reference_plane(axis)  # 绘制公开平板参考面。
    for site in scene:
        _sweep_draw_object_v2(axis, site, annotated=True)  # 绘制凸起实体或孔内壁。
    if points is not None and len(points):
        axis.scatter(points[:, 0], points[:, 1], points[:, 2], c='#343648', s=9, depthshade=False)  # 绘制散点。
    if estimates:
        for estimate in estimates:
            polys = [
                _geometry_move_poly(p, estimate['pose'])
                for p in _geometry_POLY_TEMPLATES[estimate['kind']]
            ]
            _geometry_poly_wire(  # 绘制凸片棱线。
                axis,
                polys,
                '#229452' if estimate.get('assembled') else '#a53462',
                0.75,
                0.7,
                1.0 if estimate['male'] else -1.0,
            )
    if command is not None:
        pose = command.get('executed_pose', command['pose'])
        axis.scatter(  # 绘制散点。
            [pose[0]],
            [pose[1]],
            [pose[2]],
            c='#e2b629',
            marker='o',
            s=55,
            edgecolors='k',
            depthshade=False,
        )
        if command.get('spiral_path') is not None:
            path = command['spiral_path']  # 本次实际执行的螺旋前缀。
            axis.plot(path[:, 0], path[:, 1], path[:, 2], color='#a221c6', lw=1.8)  # 紫色区分探索接触点。
        if command.get('rotation_path') is not None:
            path = command['rotation_path']
            axis.plot(path[:, 0], path[:, 1], path[:, 2], color='#008c95', lw=1.5)  # 绘制曲线。
    _geometry_axes_3d(axis)  # 设置三维坐标范围与视角。
    _sweep_scene_legend(axis)  # 建立场景图例。


def _sweep_geometry_gallery_v2(output, scene):  # 定义函数：导出各比例环境几何图。
    fig = _geometry_plt.figure(figsize=(16, 9))
    for index, site in enumerate(sorted(scene, key=lambda e: e['kind'])):
        axis = fig.add_subplot(2, 4, index + 1, projection='3d')
        item = dict(site, pose=site['pose'].copy())
        item['pose'][:2] = 0.0
        _sweep_reference_plane(axis, (-13.0, 13.0, -13.0, 13.0))  # 绘制公开平板参考面。
        _sweep_draw_object_v2(axis, item)  # 绘制凸起实体或孔内壁。
        _geometry_axes_3d(  # 设置三维坐标范围与视角。
            axis, (_sweep_np.array([-12.0, -12.0, -15.0]), _sweep_np.array([12.0, 12.0, 15.0]))
        )
        axis.set_title(  # 设置图表标题。
            ('{}: {}\n' '{} | z=0 reference plane').format(
                site['kind'],
                _geometry_NAMES[site['kind']],
                'SOLID / above plane' if site['male'] else 'CAVITY / below plane',
            ),
            fontsize=9,
        )
    _geometry_finish(fig, output, 'environment_geometry.png')  # 保存图表并关闭画布。


def _sweep_replay_frame_v2(row, index):  # 定义函数：绘制探索、工具、点云与估计四视窗回放。
    frame = row['example']['frames'][index]
    scene = row['example']['scene']
    command = frame['command']
    pose = command['executed_pose']
    fig = _geometry_plt.figure(figsize=(15, 11), dpi=75)
    axis = fig.add_subplot(2, 2, 1, projection='3d')
    _sweep_draw_scene_v2(axis, scene, command=command)  # 绘制含凹孔内壁的场景视图。
    axis.set_title('A | Environment: blue solids +z / orange cavities -z', fontsize=10)  # 设置图表标题。
    axis = fig.add_subplot(2, 2, 2, projection='3d')
    _sweep_reference_plane(  # 绘制公开平板参考面。
        axis,
        (
            max(0.0, pose[0] - 18.0),
            min(120.0, pose[0] + 18.0),
            max(0.0, pose[1] - 18.0),
            min(80.0, pose[1] + 18.0),
        ),
    )
    (kind, female) = (command['kind'], command['female'])
    if female:
        outer = _geometry_primitive_poly(_geometry_primitive('cylinder', 14.0, 7.0, (0.0, 0.0, 7.0)))
        _geometry_poly_wire(axis, [_geometry_move_poly(outer, pose)], '#947423', 0.9, 1.0)  # 绘制凸片棱线。
        _geometry_poly_wire(  # 绘制凸片棱线。
            axis,
            [_geometry_move_poly(p, pose) for p in _geometry_POLY_TEMPLATES[kind]],
            '#ba405f',
            0.9,
            0.7,
        )
    else:
        _geometry_poly_wire(  # 绘制凸片棱线。
            axis,
            [_geometry_move_poly(p, pose) for p in _geometry_POLY_TEMPLATES[kind]],
            '#ab831d',
            1.0,
            1.0,
        )
    if command.get('spiral_path') is not None:
        path = command['spiral_path']  # 工具窗口详细展示实际搜索前缀。
        axis.plot(path[:, 0], path[:, 1], path[:, 2], color='#a221c6', lw=2.0)  # 绘制曲线。
        axis.scatter([path[0, 0]], [path[0, 1]], [path[0, 2]], marker='x', color='#a221c6', s=55)  # 叉号表示名义位姿。
    latest = frame['latest']
    if command.get('rotation_path') is not None:
        path = command['rotation_path']
        axis.plot(path[:, 0], path[:, 1], path[:, 2], color='#008c95', lw=2.0)  # 绘制曲线。
        differences = [
            _sweep_np.linalg.norm(_geometry_rotation(current[3:]) - _geometry_rotation(pose[3:]))
            for current in path
        ]
        intermediate = path[int(_sweep_np.argmax(differences))]
        if max(differences) > 1e-08:
            parts = [_geometry_move_poly(part, intermediate) for part in _geometry_POLY_TEMPLATES[kind]]
            if female:
                parts.append(_geometry_move_poly(outer, intermediate))
            _geometry_poly_wire(axis, parts, '#008c95', 0.65, 0.45)  # 绘制凸片棱线。
        axis.text2D(
            0.02,
            0.95,
            'Teal: contact rotation path / extreme pose',
            transform=axis.transAxes,
            fontsize=6,
        )
    if len(latest):
        axis.scatter(  # 绘制散点。
            latest[:, 0], latest[:, 1], latest[:, 2], color='#ec2828', marker='*', s=90, depthshade=False
        )
    _geometry_axes_3d(axis, (pose[:3] - [17.0, 17.0, 11.0], pose[:3] + [17.0, 17.0, 17.0]))  # 设置三维坐标范围与视角。
    axis.set_title(  # 设置图表标题。
        'B | Executed held tool: {} {} | {} new contacts'.format(
            _geometry_NAMES[kind], 'female' if female else 'male', len(latest)
        ),
        fontsize=10,
    )
    axis = fig.add_subplot(2, 2, 3, projection='3d')
    _sweep_reference_plane(axis)  # 绘制公开平板参考面。
    cloud = frame['points']
    if len(cloud):
        colors = [_sweep_SOLID_COLOR if z > 1e-05 else _sweep_CAVITY_COLOR for z in cloud[:, 2]]
        axis.scatter(cloud[:, 0], cloud[:, 1], cloud[:, 2], c=colors, s=16, depthshade=False)  # 绘制散点。
    _geometry_axes_3d(axis)  # 设置三维坐标范围与视角。
    axis.set_title('C | Accumulated measured points + reference (no truth shapes)', fontsize=10)  # 设置图表标题。
    axis = fig.add_subplot(2, 2, 4, projection='3d')
    _sweep_reference_plane(axis)  # 绘制公开平板参考面。
    for estimate in frame['estimates']:
        _sweep_draw_object_v2(axis, estimate)  # 绘制凸起实体或孔内壁。
        if estimate.get('assembled'):
            axis.text(  # 添加图中文字。
                estimate['pose'][0],
                estimate['pose'][1],
                18.0,
                '{} OK'.format(estimate['kind']),
                color='#157942',
                fontsize=8,
            )
    if len(cloud):
        axis.scatter(  # 绘制散点。
            cloud[:, 0], cloud[:, 1], cloud[:, 2], color='#333342', s=6, alpha=0.65, depthshade=False
        )
    _geometry_axes_3d(axis)  # 设置三维坐标范围与视角。
    _sweep_scene_legend(axis)  # 建立场景图例。
    axis.set_title('D | Estimated geometry: +z solids / -z cavities (no truth)', fontsize=10)  # 设置图表标题。
    next_kind = frame['held']
    next_name = 'complete' if next_kind is None else _geometry_NAMES[next_kind]
    fig.suptitle(
        (
            '{} | seed {} | action {} | holes:solids = {}:{} | mode: {}\n'
            'assembled {}/8 | next held: {}'
        ).format(
            row['method'],
            row['seed'],
            frame['step'],
            8 - row['solid_count'],
            row['solid_count'],
            command['mode'],
            len(frame['completed']),
            next_name,
        ),
        fontsize=12,
    )
    fig.tight_layout(rect=[0.0, 0.015, 1.0, 0.93])  # 自动整理图形布局。
    return fig


def _sweep_plot_examples_v2(output, rows):  # 定义函数：导出四视窗代表回放。
    """替代旧四面板导出：八种方法全部展示，并加装配阶段说明。"""
    examples = [r for r in rows if r['example']]
    if not examples:
        return
    anchor = examples[0]['solid_count']
    examples = [r for r in examples if r['solid_count'] == anchor]
    _sweep_geometry_gallery_v2(output, examples[0]['example']['scene'])  # 导出各比例环境几何图。
    fig = _geometry_plt.figure(figsize=(22, 10))
    for index, row in enumerate(examples):
        axis = fig.add_subplot(2, 4, index + 1, projection='3d')
        frame = row['example']['frames'][-1]
        _sweep_draw_scene_v2(  # 绘制含凹孔内壁的场景视图。
            axis,
            row['example']['scene'],
            frame['estimates'],
            frame['points'],
            frame['labels'],
            frame['command'],
        )
        axis.set_title(  # 设置图表标题。
            ('{} | representative seed {}\n' 'localized {}/8 | assembled {}/8 | end {}').format(
                row['method'],
                row['seed'],
                row['final_located'],
                row['assembled_count'],
                row['actions_taken'],
            ),
            fontsize=9,
        )
    _geometry_finish(fig, output, 'scene_comparison.png')  # 保存图表并关闭画布。
    for row in examples:
        images = []
        try:
            for index, frame in enumerate(row['example']['frames']):
                fig = _sweep_replay_frame_v2(row, index)
                held = 'complete' if frame['held'] is None else _geometry_NAMES[frame['held']]
                fig.text(  # 添加图中文字。
                    0.5,
                    0.005,
                    'mode: {} | assembled {}/8 | next held: {} | assembly is binary confirmation, no insertion trajectory'.format(
                        frame['command']['mode'], len(frame['completed']), held
                    ),
                    ha='center',
                    fontsize=8,
                )
                fig.canvas.draw()
                bitmap = _sweep_Image.fromarray(
                    _sweep_np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
                )
                images.append(bitmap.convert('P', palette=_sweep_Image.ADAPTIVE, colors=128))
                bitmap.close()  # 关闭已完成的图形或文件。
                if index == len(row['example']['frames']) - 1:
                    fig.savefig(str(output / ('detail_' + row['method'] + '.png')), dpi=115)  # 保存当前图表。
                _geometry_plt.close(fig)  # 关闭已完成的图形或文件。
            images[0].save(
                str(output / ('exploration_' + row['method'] + '.gif')),
                save_all=True,
                append_images=images[1:],
                duration=240,
                loop=0,
                optimize=True,
            )
        finally:  # 无论成功或异常都执行清理并恢复共享绑定。
            for image in images:
                image.close()  # 关闭已完成的图形或文件。


def _sweep_assembly_plots(output, rows, budget):  # 定义函数：绘制装配成功率、完成时间及阶段指标。
    """把定位成功与实际配合成功分开画，失败计预算加一。"""
    (fig, axes) = _geometry_plt.subplots(1, 3, figsize=(15, 4))
    for method in _sweep_METHODS:
        group = [r for r in rows if r['method'] == method]
        if not group:
            continue
        seeds = sorted({r['seed'] for r in group})
        counts = _sweep_np.array(
            [
                _sweep_np.mean([r['assembled'] for r in group if r['seed'] == seed], axis=0)
                for seed in seeds
            ]
        )
        success = _sweep_np.array(
            [
                _sweep_np.mean([r['assembled'] == 8 for r in group if r['seed'] == seed], axis=0)
                for seed in seeds
            ]
        )
        for axis, values in zip(axes[:2], [counts, success]):
            (mean, deviation) = (values.mean(axis=0), values.std(axis=0))
            axis.plot(range(budget + 1), mean, c=_sweep_COLORS[method], label=method)  # 绘制曲线。
            axis.fill_between(  # 绘制区间或误差带。
                range(budget + 1),
                _sweep_np.maximum(0.0, mean - deviation),
                _sweep_np.minimum(8.0 if axis is axes[0] else 1.0, mean + deviation),
                color=_sweep_COLORS[method],
                alpha=0.08,
            )
        completion = [
            _sweep_np.mean([r['completion'] or budget + 1 for r in group if r['seed'] == seed])
            for seed in seeds
        ]
        axes[2].bar(  # 绘制柱状图。
            _sweep_METHODS.index(method),
            _sweep_np.mean(completion),
            color=_sweep_COLORS[method],
            yerr=_sweep_np.std(completion),
            capsize=3,
        )
    axes[0].set(
        xlabel='Total actions, including assembly attempts', ylabel='Successfully mated objects / 8'
    )
    axes[1].set(xlabel='Total actions', ylabel='All-eight assembly fraction')
    axes[2].set(ylabel='Completion actions, failures = B+1', xticks=range(len(_sweep_METHODS)))
    axes[2].set_xticklabels(_sweep_METHODS, rotation=25, ha='right', fontsize=7)  # 设置横轴刻度文字。
    axes[0].legend(fontsize=6)  # 绘制图例。
    _geometry_finish(fig, output, 'assembly_progress.png')  # 保存图表并关闭画布。
    (fig, axes) = _geometry_plt.subplots(1, 3, figsize=(15, 4))
    for method in _sweep_METHODS:
        group = [r for r in rows if r['method'] == method]
        if not group:
            continue
        x = _sweep_METHODS.index(method)
        axes[0].bar(x, _sweep_np.mean([r['attempts'] for r in group]), color=_sweep_COLORS[method])  # 绘制柱状图。
        axes[1].bar(x, _sweep_np.mean([r['failures'] for r in group]), color=_sweep_COLORS[method])  # 绘制柱状图。
        axes[2].bar(x, _sweep_np.mean([r['elapsed'] for r in group]), color=_sweep_COLORS[method])  # 绘制柱状图。
    for axis, label in zip(
        axes, ['Assembly attempts', 'Failed assembly attempts', 'Measured run wall seconds']
    ):
        axis.set(ylabel=label, xticks=range(len(_sweep_METHODS)))
        axis.set_xticklabels(_sweep_METHODS, rotation=25, ha='right', fontsize=7)  # 设置横轴刻度文字。
    _geometry_finish(fig, output, 'assembly_cost.png')  # 保存图表并关闭画布。
    (fig, axes) = _geometry_plt.subplots(1, 2, figsize=(12, 4))
    for method in [
        'information_gain',
        'information_gain_sweep',
        'information_gain_assembly',
        'information_gain_assembly_sweep',
    ]:
        decisions = [d for r in rows if r['method'] == method for d in r['decisions']]
        if decisions:
            axes[0].hist(
                [d['mi'] for d in decisions],
                bins=20,
                alpha=0.5,
                color=_sweep_COLORS[method],
                label=method,
            )
        events = [
            e for r in rows if r['method'] == method for e in r['events'] if e['probability'] is not None
        ]
        if events:
            axes[1].scatter(  # 绘制散点。
                [e['probability'] for e in events],
                [int(e['success']) for e in events],
                s=15,
                alpha=0.4,
                color=_sweep_COLORS[method],
                label=method,
            )
    axes[0].set(xlabel='Predicted exploration MI [nats]', ylabel='Executed exploration actions')
    axes[1].set(
        xlabel='Predicted assembly success probability (heuristic)', ylabel='Observed binary result'
    )
    axes[0].legend(fontsize=7)  # 绘制图例。
    _geometry_finish(fig, output, 'assembly_ig_diagnostics.png')  # 保存图表并关闭画布。


def _sweep_spiral_plots(output, rows, budget):  # 定义函数：绘制螺旋恢复结果与内部搜索代价。
    """区分高层动作效率、螺旋内部查询成本以及同一步效用比较。"""
    (fig, axes) = _geometry_plt.subplots(1, 3, figsize=(16, 4))  # 三个成本视角使用相同方法顺序。
    for method in _sweep_METHODS:
        group = [row for row in rows if row['method'] == method]  # 当前方法全部运行。
        if not group:
            continue  # 小规模验证允许部分方法。
        events = [event for row in group for event in row['events']]  # 装配事件仅用于离线图表。
        index = _sweep_METHODS.index(method)  # 固定横轴位置。
        nominal = sum((event['success'] and event['spiral_queries'] == 1 for event in events))  # 名义点即成功。
        recovered = sum((event['success'] and event['spiral_queries'] > 1 for event in events))  # 螺旋恢复成功。
        axes[0].bar(index, nominal, color=_sweep_COLORS[method])  # 实色为名义成功。
        axes[0].bar(  # 斜纹为恢复成功。
            index, recovered, bottom=nominal, color=_sweep_COLORS[method], hatch='///', alpha=0.6
        )
        axes[1].bar(  # 平均内部查询。
            index,
            _sweep_np.mean([sum((event['spiral_queries'] for event in row['events'])) for row in group]),
            color=_sweep_COLORS[method],
        )
        axes[2].bar(  # 平均搜索长度。
            index,
            _sweep_np.mean(
                [sum((event['spiral_distance'] for event in row['events'])) for row in group]
            ),
            color=_sweep_COLORS[method],
        )
    for axis, title in zip(
        axes,
        [
            'Successes: nominal + hatched spiral recovery',
            'Internal mating checks per run',
            'Spiral translation per run [mm]',
        ],
    ):
        axis.set(ylabel=title, xticks=range(len(_sweep_METHODS)))  # 不将内部查询误作高层步数。
        axis.set_xticklabels(_sweep_METHODS, rotation=25, ha='right', fontsize=7)  # 方法标签。
    _geometry_finish(fig, output, 'spiral_search_diagnostics.png')  # 静态成本图。
    (fig, axes) = _geometry_plt.subplots(1, 2, figsize=(13, 4))  # 动作仲裁及概率诊断。
    selected = [row for row in rows if row['method'] in _sweep_ASSEMBLY_METHODS]  # 两个装配IG变体有逐步效用比较。
    records = [  # 筛选完整诊断。
        record
        for row in selected
        for record in row['assembly_decisions']
        if 'assembly_utility' in record
    ]
    for mode, color in [('explore', '#2264a4'), ('assembly', '#27865e')]:
        subset = [record for record in records if record['mode'] == mode]  # 按最后选择分类。
        axes[0].scatter(  # 同一步双方效用。
            [record['exploration_utility'] for record in subset],
            [record['assembly_utility'] for record in subset],
            s=6,
            alpha=0.2,
            color=color,
            label=mode,
        )
    axes[0].plot([0.0, 1.0], [0.0, 1.0], '--', color='black', lw=1.0)  # 决策边界。
    axes[0].set(xlabel='Best exploration utility', ylabel='Best assembly utility')  # 工程效用并非物理量。
    axes[0].legend(fontsize=8)  # 最终动作类别。
    for index in range(10):
        (lower, upper) = (index / 10.0, (index + 1) / 10.0)  # 固定十档概率。
        events = [  # 边界不重复。
            event
            for row in selected
            for event in row['events']
            if event['probability'] is not None
            and lower <= event['probability'] <= upper
            and (index == 0 or event['probability'] > lower)
        ]
        if events:
            axes[1].scatter(  # 仅统计实际尝试。
                _sweep_np.mean([event['probability'] for event in events]),
                _sweep_np.mean([event['success'] for event in events]),
                s=20.0 + 4.0 * _sweep_np.sqrt(len(events)),
                color=_sweep_COLORS['information_gain_assembly'],
            )
    axes[1].plot([0.0, 1.0], [0.0, 1.0], '--', color='black', lw=1.0)  # 理想校准参照。
    axes[1].set(  # 启发式概率诊断。
        xlabel='Mean predicted success probability',
        ylabel='Observed success fraction',
        xlim=(0.0, 1.0),
        ylim=(0.0, 1.0),
    )
    _geometry_finish(fig, output, 'assembly_utility_comparison.png')  # 保存决策诊断图。


def _sweep_table(headers, rows):  # 定义函数：格式化Markdown表格。
    return _geometry_markdown_table(headers, rows)


def _sweep_mean_deviation(values, digits=3):  # 定义函数：格式化均值和标准差。
    """逐运行均值与样本标准差；不会把标准差标成均值置信区间。"""
    values = _sweep_np.asarray(values, float)
    deviation = float(_sweep_np.std(values, ddof=1)) if len(values) > 1 else 0.0
    return ('{0:.' + str(digits) + 'f} ± {1:.' + str(digits) + 'f}').format(
        float(_sweep_np.mean(values)), deviation
    )


def _sweep_swept_pair_statistics(rows, budget):  # 定义函数：计算添加扫掠信息前后的种子配对统计。
    """三组主比较按布局聚类，首次全定位为主终点，Holm校正三次检验。"""
    by_key = {(row['method'], row['seed'], row['solid_count'], row['start_kind']): row for row in rows}
    results = []
    for original, swept in _sweep_PAIRS:
        records = []
        for row in rows:
            if row['method'] != swept:
                continue
            other = by_key.get((original, row['seed'], row['solid_count'], row['start_kind']))
            if other is None:
                continue
            records.append(
                dict(
                    seed=row['seed'],
                    first=(row['first'] or budget + 1) - (other['first'] or budget + 1),
                    completion=(row['completion'] or budget + 1) - (other['completion'] or budget + 1),
                    localized=row['final_located'] - other['final_located'],
                    located_auc=row['located_auc'] - other['located_auc'],
                    risk=row['risk_auc'] - other['risk_auc'],
                    success=int(row['assembly_complete']) - int(other['assembly_complete']),
                )
            )
        if not records:
            continue
        seeds = sorted({record['seed'] for record in records})
        deltas = _sweep_np.array(
            [
                _sweep_np.mean([record['first'] for record in records if record['seed'] == seed])
                for seed in seeds
            ]
        )
        generator = _sweep_np.random.RandomState(901)
        interval = _sweep_np.percentile(
            deltas[generator.randint(len(seeds), size=(10000, len(seeds)))].mean(axis=1), [2.5, 97.5]
        )
        results.append(
            dict(
                original=original,
                swept=swept,
                records=records,
                seed_deltas=deltas,
                mean=float(deltas.mean()),
                interval=interval,
                p=_geometry_signflip_probability(deltas),
            )
        )
    maximum = 0.0
    for rank, result in enumerate(sorted(results, key=lambda entry: entry['p'])):
        maximum = max(maximum, min(1.0, (len(results) - rank) * result['p']))
        result['p_holm'] = maximum
    return results


def _sweep_swept_analysis(rows, budget):  # 定义函数：生成扫掠信息对探索效率的结果说明。
    parts = []
    for result in _sweep_swept_pair_statistics(rows, budget):
        records = result['records']
        interval = result['interval']
        evidence = (
            '本批支持扫掠信息加快全场景定位'
            if result['mean'] < 0.0 and interval[1] < 0.0 and (result['p_holm'] < 0.05)
            else '本批尚不足以证明扫掠信息加快全场景定位'
        )
        parts.append(
            (
                '{} → {}：首次全定位截断步数差{:+.2f}，布局bootstrap 95%区间[{:+.2f}, '
                '{:+.2f}]，符号翻转p={:.4f}、三比较Holm校正p={:.4f}；更快/相同惩罚/更慢={}/{}/{}。定位数量差{:+.3f}/8，定位进度AUC差{:+.4f}，风险AUC差{:+.4f}，装配截断步'
                '数差{:+.2f}，全装配成功次数差{:+d}。{}。'
            ).format(
                result['original'],
                result['swept'],
                result['mean'],
                interval[0],
                interval[1],
                result['p'],
                result['p_holm'],
                sum((record['first'] < 0 for record in records)),
                sum((record['first'] == 0 for record in records)),
                sum((record['first'] > 0 for record in records)),
                _sweep_np.mean([record['localized'] for record in records]),
                _sweep_np.mean([record['located_auc'] for record in records]),
                _sweep_np.mean([record['risk'] for record in records]),
                _sweep_np.mean([record['completion'] for record in records]),
                sum((record['success'] for record in records)),
                evidence,
            )
        )
    parts.append(
        (
            '差值均为加扫掠减去不加扫掠；步数和风险越低越好，定位进度AUC越高越好。先在种子内跨七比例平均，再对10个独立布局重采样10000次；70个条件不作为70个独立布局。共同失败均计801，只表示相同惩罚。未校正的boots'
            'trap区间与Holm校正检验需同时阅读。'
        )
    )
    return ('\n' '\n').join(parts)


def _sweep_swept_plots(output, rows, budget):  # 定义函数：绘制扫掠方法的配对结果。
    pairs = _sweep_swept_pair_statistics(rows, budget)
    (fig, axes) = _geometry_plt.subplots(1, 3, figsize=(17, 5))
    for index, result in enumerate(pairs):
        color = _sweep_COLORS[result['swept']]
        axes[0].scatter(  # 绘制散点。
            _sweep_np.full(len(result['seed_deltas']), index),
            result['seed_deltas'],
            color=color,
            alpha=0.5,
        )
        axes[0].plot([index - 0.15, index + 0.15], [result['mean']] * 2, color='black', lw=2.0)  # 绘制曲线。
        axes[0].plot([index, index], result['interval'], color='black')  # 绘制曲线。
        for method, style in [(result['original'], '--'), (result['swept'], '-')]:
            group = [row for row in rows if row['method'] == method]
            axes[1].plot(  # 绘制曲线。
                _sweep_np.mean([row['located'] for row in group], axis=0),
                style,
                color=_sweep_COLORS[method],
                label=method,
            )
            axes[2].bar(  # 绘制柱状图。
                _sweep_METHODS.index(method),
                _sweep_np.mean([row['swept_points'] * _sweep_VOXEL_SIZE**3 for row in group]),
                color=_sweep_COLORS[method],
            )
    axes[0].axhline(0.0, color='grey', ls='--')
    axes[0].set(xticks=range(len(pairs)), ylabel='Paired first-localization actions: sweep - original')
    axes[0].set_xticklabels(  # 设置横轴刻度文字。
        [result['original'] for result in pairs], rotation=25, ha='right', fontsize=8
    )
    axes[1].set(xlabel='Total actions', ylabel='Correctly localized objects / 8')
    axes[1].legend(fontsize=6)  # 绘制图例。
    axes[2].set(ylabel='Retained free center volume proxy [mm cubed]', xticks=range(len(_sweep_METHODS)))
    axes[2].set_xticklabels(_sweep_METHODS, rotation=30, ha='right', fontsize=6)  # 设置横轴刻度文字。
    _geometry_finish(fig, output, 'swept_space_comparison.png')  # 保存图表并关闭画布。


def _sweep_contact_diagnostics_v3(output, rows):  # 定义函数：绘制接触证据和自由空间诊断。
    """八方法使用自适应柱宽，避免沿用四方法布局造成接触计数重叠。"""
    (fig, axes) = _geometry_plt.subplots(1, 2, figsize=(16, 5))
    methods = [method for method in _sweep_METHODS if any((row['method'] == method for row in rows))]
    width = 0.8 / len(methods)
    for index, method in enumerate(methods):
        group = [row for row in rows if row['method'] == method]
        errors = [error for row in group for error in row['errors']]
        rates = [
            _sweep_np.mean([error['correct'] for error in errors if error['kind'] == kind])
            for kind in range(8)
        ]
        axes[0].plot(range(8), rates, 'o-', color=_sweep_COLORS[method], label=method)  # 绘制曲线。
        counts = [
            sum((row['contact_counts'][: row['actions_taken']].count(count) for row in group))
            for count in range(4)
        ]
        counts.append(
            sum(
                (
                    sum((count > 3 for count in row['contact_counts'][: row['actions_taken']]))
                    for row in group
                )
            )
        )
        positions = _sweep_np.arange(5) + (index - (len(methods) - 1) / 2.0) * width
        axes[1].bar(positions, counts, width=width * 0.92, color=_sweep_COLORS[method], label=method)  # 绘制柱状图。
    axes[0].set(xticks=range(8), ylabel='Correctly localized fraction per template', ylim=(0.0, 1.05))
    axes[0].set_xticklabels(_geometry_NAMES, rotation=30, ha='right', fontsize=8)  # 设置横轴刻度文字。
    axes[0].legend(fontsize=7)  # 绘制图例。
    axes[1].set(
        xticks=range(5),
        xticklabels=['0', '1', '2', '3', '4+'],
        xlabel='Contacts per action (micro readings pooled)',
        ylabel='Executed actions',
    )
    _geometry_finish(fig, output, 'shape_and_contact_diagnostics.png')  # 保存图表并关闭画布。


def _sweep_sweep_geometry_plot(output):  # 定义函数：绘制工具扫掠空间表示示意。
    """以同一公开动作展示路径新增中心与停止位置中心，不读取场景真值。"""
    fig = _geometry_plt.figure(figsize=(13, 6))
    for index, female in enumerate([False, True]):
        belief = _sweep_AssemblyBelief()
        policy = _sweep_AssemblyPolicy(
            'information_gain_sweep', 10, belief, 0, {kind: female for kind in range(8)}
        )
        command = policy.held_command([60.0, 40.0, -12.0], 0)
        end = command['pose'].copy()
        end[2] = 3.0
        start = end.copy()
        start[2] = 25.0
        all_ids = _sweep_swept_voxels(command, start, end)
        fixed_ids = _sweep_swept_voxels(command, end, end)
        path_ids = _sweep_np.setdiff1d(all_ids, fixed_ids)
        axis = fig.add_subplot(1, 2, index + 1, projection='3d')
        for identifiers, color, label in [
            (path_ids, '#008c95', 'Path-added free centers'),
            (fixed_ids, '#d07821', 'Stop-pose material centers'),
        ]:
            points = _sweep_VOXEL_CENTERS[identifiers]
            axis.scatter(  # 绘制散点。
                points[:, 0],
                points[:, 1],
                points[:, 2],
                s=6,
                alpha=0.35,
                color=color,
                label=label,
                depthshade=False,
            )
        parts = [_geometry_move_poly(part, end) for part in _geometry_probe_cells(0, female)]
        _geometry_poly_wire(axis, parts, '#333342', 0.65, 0.5)  # 绘制凸片棱线。
        axis.plot([60.0, 60.0], [40.0, 40.0], [start[2], end[2]], color='#9b2c83', lw=2.0)  # 绘制曲线。
        _geometry_axes_3d(  # 设置三维坐标范围与视角。
            axis, (_sweep_np.array([43.0, 23.0, 0.0]), _sweep_np.array([77.0, 57.0, 43.0]))
        )
        axis.set_title(  # 设置图表标题。
            '{} cylinder: {} path-added / {} stop centers'.format(
                'Female' if female else 'Male', len(path_ids), len(fixed_ids)
            ),
            fontsize=10,
        )
        axis.legend(fontsize=7, loc='upper left')  # 绘制图例。
    _geometry_finish(fig, output, 'swept_geometry.png')  # 保存图表并关闭画布。


def _sweep_seed_variability_plots(output, rows, budget):  # 定义函数：绘制种子和凹凸比例的表现分布。
    """逐种子展示成功率及失败惩罚步数，区分均值优势与布局离散性。"""
    seeds = sorted({r['seed'] for r in rows})
    methods = [m for m in _sweep_METHODS if any((r['method'] == m for r in rows))]
    (success, completion) = ([], [])
    for seed in seeds:
        success.append(
            [
                _sweep_np.mean(
                    [r['assembly_complete'] for r in rows if r['seed'] == seed and r['method'] == m]
                )
                for m in methods
            ]
        )
        completion.append(
            [
                _sweep_np.mean(
                    [
                        r['completion'] or budget + 1
                        for r in rows
                        if r['seed'] == seed and r['method'] == m
                    ]
                )
                for m in methods
            ]
        )
    (fig, axes) = _geometry_plt.subplots(1, 2, figsize=(14, max(4.0, len(seeds) * 0.43 + 1.5)))
    for axis, matrix, maximum, caption in zip(
        axes,
        [success, completion],
        [1.0, budget + 1],
        ['All-eight assembly fraction within seed', 'Mean capped completion actions within seed'],
    ):
        image = axis.imshow(matrix, aspect='auto', vmin=0.0, vmax=maximum, cmap='viridis')
        axis.set(
            xticks=range(len(methods)),
            yticks=range(len(seeds)),
            ylabel='Independent layout seed',
            title=caption,
        )
        axis.set_xticklabels(methods, rotation=25, ha='right', fontsize=7)  # 设置横轴刻度文字。
        axis.set_yticklabels(seeds)
        for row_index, values in enumerate(matrix):
            for column_index, value in enumerate(values):
                axis.text(  # 添加图中文字。
                    column_index,
                    row_index,
                    '{:.2f}'.format(value) if maximum == 1.0 else '{:.1f}'.format(value),
                    ha='center',
                    va='center',
                    color='white' if value < 0.55 * maximum else '#202020',
                    fontsize=8,
                )
        fig.colorbar(image, ax=axis)  # 添加数值颜色标尺。
    _geometry_finish(fig, output, 'seed_variability.png')  # 保存图表并关闭画布。


def _sweep_analysis_text(rows, args):  # 定义函数：生成各方法实验结果说明。
    lines = []
    for method in args.methods:
        group = [row for row in rows if row['method'] == method]
        localized = sum((row['final_complete'] for row in group))
        assembled = sum((row['assembly_complete'] for row in group))
        first = _sweep_np.mean([row['first'] or args.budget + 1 for row in group])
        completion = _sweep_np.mean([row['completion'] or args.budget + 1 for row in group])
        progress = _sweep_np.mean([row['located_auc'] for row in group])
        lines.append(
            '{}：末步八件定位{}/{}，首次全定位截断均值{:.2f}步，定位进度AUC {:.4f}；八件装配{}/{}，装配截断均值{:.2f}步。'.format(
                method, localized, len(group), first, progress, assembled, len(group), completion
            )
        )
    lines.append(
        '本版主要检验三个同名方法加入扫掠信息后的配对变化，详见下文。随机与栅格方法仅提供背景参考。探索加速以首次全定位动作数为主终点；定位进度AUC、末步定位数与装配效率为辅助指标。少用动作不等于策略计算更快，也不等于机械运动时间更短。'
    )
    return ('\n' '\n').join(lines)


def _sweep_ratio_analysis(rows, budget):  # 定义函数：按凹凸比例汇总定位与装配结果。
    lines = []
    for result in _sweep_swept_pair_statistics(rows, budget):
        records = result['records']
        lines.append(
            '{} → {}：首次全定位截断均值差{:+.2f}步，更快/相同惩罚/更慢={}/{}/{}，末步定位数差{:+.2f}/8，定位进度AUC差{:+.4f}，八件装配成功次数差{:+d}。'.format(
                result['original'],
                result['swept'],
                result['mean'],
                sum((record['first'] < 0 for record in records)),
                sum((record['first'] == 0 for record in records)),
                sum((record['first'] > 0 for record in records)),
                _sweep_np.mean([record['localized'] for record in records]),
                _sweep_np.mean([record['located_auc'] for record in records]),
                sum((record['success'] for record in records)),
            )
        )
    lines.append(
        '差值为扫掠版减去对应基线；共同未完成记同样的预算加1惩罚，不表示实际完成时间相同。各比例只作描述性分解，总体推断以第6节按布局聚类的三组主比较为准。'
    )
    return ('\n' '\n').join(lines)


def _sweep_switching_plots(output, rows, budget):  # 定义函数：绘制工具阶段与换件统计。
    """展示逐件完成时刻与成功后使用新工具的完整核查结果。"""
    (fig, axes) = _geometry_plt.subplots(1, 2, figsize=(16, min(30.0, max(6.0, len(rows) * 0.13))))
    matrix = _sweep_np.full((len(rows), 8), _sweep_np.nan)
    ordered = sorted(
        rows, key=lambda r: (r['seed'], r['solid_count'], _sweep_METHODS.index(r['method']))
    )
    for index, row in enumerate(ordered):
        for event in row['events']:
            if event['success']:
                matrix[index, event['kind']] = event['step']
    cmap = (
        _geometry_plt.cm.viridis.copy()
        if hasattr(_geometry_plt.cm.viridis, 'copy')
        else _geometry_plt.cm.viridis
    )
    cmap.set_bad('#eeeeee')
    image = axes[0].imshow(
        _sweep_np.ma.masked_invalid(matrix), aspect='auto', cmap=cmap, vmin=1, vmax=budget
    )
    axes[0].set(
        xticks=range(8),
        xlabel='Template kind (grey = not assembled)',
        ylabel='Seed x ratio x method condition',
    )
    stride = max(1, int(_sweep_np.ceil(len(ordered) / 70.0)))
    indices = list(range(0, len(ordered), stride))
    axes[0].set_yticks(indices)
    axes[0].set_yticklabels(
        [
            's{} {}:{} {}'.format(
                ordered[i]['seed'],
                8 - ordered[i]['solid_count'],
                ordered[i]['solid_count'],
                ordered[i]['method'],
            )
            for i in indices
        ],
        fontsize=5,
    )
    fig.colorbar(image, ax=axes[0], label='Actual successful assembly action')  # 添加数值颜色标尺。
    for method in _sweep_METHODS:
        group = [r for r in rows if r['method'] == method]
        if not group:
            continue
        counts = [sum((len(r['switches']) for r in group)), sum((len(r['held_history']) for r in group))]
        x = _sweep_METHODS.index(method)
        axes[1].bar(x - 0.18, counts[0], width=0.35, color=_sweep_COLORS[method])  # 绘制柱状图。
        axes[1].bar(x + 0.18, counts[1], width=0.35, color=_sweep_COLORS[method], alpha=0.35)  # 绘制柱状图。
    axes[1].set(
        xticks=range(len(_sweep_METHODS)),
        ylabel='Successful switches / checked actual commands',
        yscale='symlog',
    )
    axes[1].set_xticklabels(_sweep_METHODS, rotation=25, ha='right', fontsize=7)  # 设置横轴刻度文字。
    _geometry_finish(fig, output, 'tool_switching_audit.png')  # 保存图表并关闭画布。


_GEOMETRY_REPORT_TEMPLATE = (  # 内嵌基础报告模板，生成报告时无需读取旧版文档。
    '# 三维装配触觉探索：无穿透首次接触、代码解读与实验分析\n'
    '\n'
    '## 1. 任务和本次版本\n'
    '\n'
    '唯一运行入口为`simulate_assembly_3d.py`。已知8类互补模板，凹凸对象位姿固定且未知；获得接触点时没有对象身份或同对象分组。环境为连续平板上的突起或挖出的孔。球、圆柱、圆锥及组合体以封闭凸多面体CS'
    'G表示，探针母头是外圆柱减去配合几何形成的真实壳体。\n'
    '\n'
    '本版使用无穿透首次接触，不对点/线/面分类。每次从板上安全起点沿固定姿态直线下降，首次碰到任意环境实体即停止，返回双方真实共同边界点。仅使用现有8种探针，不增加细触针，也不改变环境几何或定位容差。纯板面接触不进入对象匹配'
    '；探针已经进入板下后的真实孔口接触予以保留。\n'
    '\n'
    '## 2. 几何离散、连续碰撞和接触点\n'
    '\n'
    '`primitive_poly()`将圆柱/圆锥离散为16边棱柱/棱锥，球体为42顶点80面的二十面体细分。组合体使用凸基元并集；孔和平板用逐半空间裁剪做凸分解，母头也采用真实外壳减去全部配合基元。分解的内部面不作为额外'
    '观测边界。碰撞和拟合使用同一多面体模型；对理想连续曲面的逼近误差仍存在，不能把多面体精度宣称为精确CAD球面。\n'
    '\n'
    '`sat_sweep()`使用双方全部面法向以及全部边方向叉积构成完整分离轴集合。对每个凸体对，沿固定朝向平移的投影区间求出重叠时间区间；全环境最早进入时间决定停止位姿。这是连续检测，不会因终点穿过细小障碍或步长过大而漏'
    '检。路径中不改变姿态，接触前没有物理穿透。\n'
    '\n'
    '停止后`common_boundary()`将双方顶点与边按对方全部半空间裁剪，求共同边界。只在几何共边/共面时才可能出现多个交集点，不利用宽距离门限把邻近或穿越曲面判作重合。接触容差2e-7 '
    'mm用于浮点运算；点再经工具与环境的CSG特征边界核对。普通首次接触通常一个点；严格重合时最多返回3个分散的真实交集代表点。此采样上限不等于声称重合接触集合只含3个数学点。\n'
    '\n'
    '本版接触坐标不加噪声。机器人实际停止位姿和blocked状态属于公开执行反馈。query_scene不返回真实对象ID或同对象分组；owners只留在独立审计通道，用于离线评价。工具是否已进入板下由实测停止位姿与已知工具'
    '顶点计算，不能把所有z=0点删除：孔口边缘也是几何真实边界。纯板面阻挡仍停止运动，工具不会被瞬移到板下。\n'
    '\n'
    '## 3. 形状、探针和动图表现\n'
    '\n'
    '![独立探针形状与母头壳体/内腔](results/probe_geometry.png)\n'
    '\n'
    '各比例子目录分别保存环境几何图。实际运行的每种策略各有一个四视窗动图：A为环境真实轮廓及实际探针中心；B为实际夹持物体与本步新增精确接触点；C为累计接触点云；D为估计形状与匹配点云。C/D不画真实几何背景，B单独放大工具'
    '，新增点用红色星标。只为实际运行的方法生成回放和结果分析。\n'
    '\n'
    '## 4. 动态聚类与位姿匹配\n'
    '\n'
    'Belief.update先以0.25 mm体素去重接触点，最多2000点。contact_groups按板面投影连接邻近点，并用模板投影尺度约束合并/拆分。正高度突起接触和非正高度孔接触分别处理；同一孔的z=0孔口与深'
    '处孔底不因高度差而被拆成两个对象。此过程每步重新执行，不读取真实标签。至少5点开始拟合，少点簇继续参与动作选择，不被丢弃。\n'
    '\n'
    'free_samples用已知工具的真实凸片顶点、面重心和片内部点，在实测停止位姿构建空闲空间证据。探针材料不可能与环境材料重叠：对凸体，板上探针样本必须位于模板外；对凹孔，板下探针样本必须位于孔模板内。每步将这些样本以'
    '0.6 mm体素加入内存，最多18000点；每簇只取其附近对应半空间的最多120个样本参与拟合。纯板面动作虽然没有对象接触点，也可能通过空闲空间约束排除错误候选。\n'
    '\n'
    'fit_candidate对每簇和每个模板最小化表面零集残差与空闲空间不等式违约。设接触为p，工具空闲样本为q，模板隐式场为f：凸体违约为min(f(q),0)，凹孔违约为max(f(q),0)。空闲残差按样本数归一化后'
    '乘2，与接触等式一起优化六维位姿。先用平滑基元场、多深度和多偏航初始值搜索盆地，保留不同姿态的较优启动，再用与碰撞相同的多面体场优化；圆锥额外覆盖不同倾斜符号。平滑场只用于初始化。\n'
    '\n'
    '热启动最多85次函数评估；候选残差未收敛且本簇新增至少8点时，重新进行多起点搜索。按簇新增点触发重启，避免全局步数与局部更新错位导致永不重启。Hungarian一对一库存指派及拒绝列生成候选地图，六个扰动指派表示有限模板'
    '歧义；高残差簇允许拒绝。此实现仍是有限多假设局部优化，不保证全局最优。\n'
    '\n'
    '每个MAP估计额外报告confirmed：至少12点、满足模板的可观测秩、禁止当前指派后的替代代价间隙>1、表面均方残差<0.015、局部协方差给出的3倍最大平移标准差<1 '
    'mm且3倍可观测角度标准差<5度。球体忽略旋转，圆柱和圆锥只计可观测轴方向。confirmed是基于局部线性化及工程尺度的接受判据，不是经过统计校准的概率保证。MAP正确、被接受且正确、被接受但错误分别评价，证据不足时保'
    '留未确认状态。\n'
    '\n'
    '成功要求所有8类及凹凸角色正确，中心误差<1 mm，对称等价姿态误差<5°。球体旋转不可观测而视为等价，圆柱绕轴旋转和轴向正负等价，圆锥绕轴旋转等价；组合体按完整三维旋转评价。\n'
    '\n'
    '## 5. 四策略与IG动作生成\n'
    '\n'
    '### 5.1. 策略入口、状态和一次动作的含义\n'
    '\n'
    '当前IG对应`Policy.next()`的信息增益分支，单个候选动作由`command_at()`生成，并由`Policy.information()`评分。一次动作是：选定探针、目标平面位置和固定朝向，从板上安全位置'
    '竖直下降，首次接触环境材料后停止。一次动作不包含接触后的横向滑动、绕障或插入装配。下面按当前实现逐步说明，不把文献中的理想IG直接当成本程序的实现。\n'
    '\n'
    '策略只读取`Belief`保存的接触点、动态空间簇、模板拟合结果、局部位姿协方差和候选地图，以及公开探索范围与历史动作；不读取真实对象ID、真实中心或场景生成时的分区。`run_one()`中的真值评价和几何审计在策略外'
    '执行。\n'
    '\n'
    '四种方法共享碰撞后端、几何和预算。`random`均匀产生候选平面位置；`raster`按`(step*137)%len(grid)`遍历公开栅格。其输入中的z最终都被`command_at()`改成-12 '
    'mm，因此随机z不构成高度搜索，raster也没有独立扫描不同终点高度。`frontier`与IG共享发现调度、局部选簇和候选位置，主要区别在局部候选的评分及倾角分配。\n'
    '\n'
    '### 5.2. 第一步：建立当前有限候选地图\n'
    '\n'
    '每次实际执行后，`Belief.update()`重新聚类；对至少5点的簇逐一拟合8个库存模板。每个候选记录模板编号、六维位姿、拟合代价和协方差。候选代价`score=cost/0.01`，其中`cost`来自接触表面残'
    '差与空闲空间违约残差。\n'
    '\n'
    '把“空间簇—模板”代价组成矩阵，每个真实模板最多指派一次，并给每簇增加代价为5的拒绝列。第一张地图是未加扰动代价的Hungarian最优指派；另外5张来自幅度0.6的Gumbel扰动指派。地图记录其对象估计列表以及未加扰'
    '动的总成本$C_m$，并用$w_m=\\exp(-C_m)/\\sum_j\\exp(-C_j)$归一化。\n'
    '\n'
    '这里的“候选地图”是一种对当前已观测簇的模板指派及位姿解释，不是环境真值地图，也不是栅格占据图。各地图共享当前的分簇结果；它们没有独立采样不同的聚类划分，也没有给尚未发现的对象生成完整位姿假设。扰动可能产生重复地图，代码'
    '没有去重，重复项仍占据权重。\n'
    '\n'
    '### 5.3. 第二步：决定全域发现还是局部补采样\n'
    '\n'
    '`public_grid()`在120×80 mm范围内生成间距4 mm的600个公开位置。记栅格点到历史目标平面位置的最近距离为$d(x)$；没有历史时统一取50。若栅格点距某个已有接触簇的均值小于11 '
    'mm，就把该处覆盖分数乘0.05；多个簇影响可以叠乘。选覆盖分数最大的栅格点作为全域动作位置。\n'
    '\n'
    '以下情况直接执行全域覆盖：尚无空间簇；已有簇不足8个且`step%3==0`；或者簇不足8个且每个簇11 '
    'mm邻域内的历史动作均不少于40次。后一个条件用于避免只在已知对象附近重复采样而遗漏小孔。“8个簇”不保证“8个真实对象”，因为这里仍使用在线聚类结果。\n'
    '\n'
    '全域分支不调用信息增益预测，直接使用`direction=0`的竖直锥尖，并把本步诊断的`mi`、`pose`和`distinct`记为0，`coverage=True`。因此IG图中的零信息分数可能来自主动覆盖动作，不'
    '必然表示预测器认为该位置没有信息。\n'
    '\n'
    '### 5.4. 第三步：按证据不足程度选择一个局部簇\n'
    '\n'
    '若进入局部分支，先对每个簇计算启发式优先级。设簇内点数为$n_g$、11 mm邻域历史访问次数为$v_g$，基础优先级为：\n'
    '\n'
    '$$\n'
    'P_g=\\frac{40}{n_g+2}+\\frac{2}{\\sqrt{v_g+1}}+2.\n'
    '$$\n'
    '\n'
    '若找到中心距离小于8 mm的拟合轨迹，且该轨迹有当前MAP估计，则令$V_g=\\operatorname{tr}(\\Sigma_{tt})+20\\,\\operatorname{orientation\\_variance}'
    '(e)$，并补充$\\min(2,V_g)-2+\\min(2,20\\,\\mathrm{cost})$。平移协方差、可观测角度方差和拟合残差较大时，会提高继续采样的优先级；若估计已`confirmed`且簇内至少18点，最后'
    '将优先级乘0.04。\n'
    '\n'
    '选择优先级最高的一个簇；并未对所有对象的所有候选动作共同最大化全地图IG。少于5点、尚不能拟合的簇仍能凭点数与访问次数获得补采样机会。\n'
    '\n'
    '### 5.5. 第四步：围绕所选簇生成18个位置\n'
    '\n'
    '平面采样中心$c_{xy}$采用接触点投影包围盒的中点，避免把偏在一侧的点云均值直接当成几何中心。令最大投影跨度为$L_g$，尺度为$e_g=\\operatorname{clip}(L_g/2+1,2.5,7)$ '
    'mm；再以这个中心重新统计11 mm邻域访问次数$v$。\n'
    '\n'
    '对$j=0,\\ldots,17$，令$\\theta_j=(v+j)\\times2.399963$，$r_j=e_g\\,[0,0.25,0.5,0.75,1,1.25]_{(v+j)\\bmod6}$，生成$c_{xy}+r'
    '_j(\\cos\\theta_j,\\sin\\theta_j)$。位置限制在$x\\in[1,119]$、$y\\in[1,79]$ mm。黄金角与6档半径使候选包含中心、小半径和外围位置；最大采样半径为8.75 mm。\n'
    '\n'
    '位置新颖性为$N_j=\\operatorname{clip}(d_j/2,0,1)$，$d_j$是候选尖端目标到任一历史目标的最近平面距离；没有历史时取1。它鼓励换位置，不直接计算接触点新颖性，也不意味着新位置一定能产生'
    '新接触。\n'
    '\n'
    '### 5.6. 第五步：将位置和倾角转换为完整动作\n'
    '\n'
    '第0步使用命令行指定的`start_kind`，以后固定使用已有的1号圆锥公头；`female=False`。最近280次实验的初始工具本身也是1号圆锥。因此当前IG并未在线选择8种模板中的最佳探针，也未探索公母头切换。'
    '\n'
    '\n'
    'IG第$j$个位置只绑定一个`direction=(v+j)%5`，不是对18个位置各穷举5种朝向。取$\\tau=[0,0.18,-0.18,0.32,-0.32]_{\\mathrm{direction}\\bmod5}$'
    '，旋转向量为$(\\pi+\\tau,\\ 0.12\\sin(2.399963\\,\\mathrm{direction}),\\ '
    '0)$，单位rad；这是Rodrigues旋转向量，不是直接的欧拉角。`frontier`则先选位置新颖性最大者，再用`v%5`分配倾角。\n'
    '\n'
    '候选平面坐标表示希望锥尖经过的位置。`command_at()`减去旋转后局部锥尖$(0,0,8.5)$ mm相对探针中心的平面偏移，得到探针中心终点；终点中心z固定为-12 mm。真实执行从该终点上方70 '
    'mm开始，即中心z=58 mm，保持朝向不变向下运动。最终停止高度由碰撞决定，不能把-12 mm误认为每次都实际达到的深度。\n'
    '\n'
    '### 5.7. 第六步：准备探针表面与有限位姿假设\n'
    '\n'
    '`probe_samples()`从实际凸分解收集顶点、每条边的1/4、1/2、3/4插值点以及三角面重心；用探针CSG边界筛掉内部分片面，以0.3 '
    'mm体素去重后最多保留2000点，再均匀按索引取最多80点。缓存按`(kind,female)`复用，随后变换到候选终点位姿。\n'
    '\n'
    '`Policy.information()`只用`belief.maps[:3]`，这是生成列表的前3张，并未按权重重新排序。每张地图仅保留中心平面距离探针中心终点小于23 '
    'mm的对象。每张地图产生两份预测：第一份使用原估计位姿；第二份按六维协方差的对角标准差独立加入正态扰动，平移标准差每轴上限1.5 mm、旋转向量每轴上限0.2 '
    'rad。这里没有使用协方差的相关项，也没有把球体的对称旋转专门从采样中消去。\n'
    '\n'
    '每次候选评分使用固定`RandomState(117)`，减小候选间随机抽样波动；它并不替代实验布局种子，也不是真实物理噪声。最多得到6份“地图指派＋位姿样本”联合假设，每份初始权重为对应地图权重的1/2。没有地图时预测'
    '函数直接返回三个0。\n'
    '\n'
    '### 5.8. 第七步：预测首次阻挡和有限观测\n'
    '\n'
    '对每份联合假设，`material_at()`用隐式CSG场表示材料。初始$F(q)=-q_z$，板下为材料；对凸体更新$F\\leftarrow\\min(F,\\max(f_e(q),-q_z))$，加入板上的突起；对凹孔'
    '更新$F\\leftarrow\\max(F,-f_e(q))$，挖去空腔。$F\\le0$视为材料或边界。这里只使用当前候选地图中的局部对象，未知对象和被截去的远处对象不参与预测。\n'
    '\n'
    '把探针表面样本从终点向上平移$h\\in\\operatorname{linspace}(42,0,29)$ '
    'mm，按从高到低寻找第一次有表面样本进入材料的高度区间，再二分7次，采用尚未占据一侧的`high`作为停止偏移。其区间内细化分辨率约为$1.5/128=0.0117$ '
    'mm，但80点表面采样和粗高度搜索仍可能漏掉局部材料，不能据此宣称预测碰撞精度为0.0117 mm。\n'
    '\n'
    '预测从中心z=30 mm开始，真实执行从z=58 mm开始；预测区间更短。如果预测最高处已占据，代码会停留在首个高度而不向上扩展。该近似与真实连续SAT碰撞要分开理解。\n'
    '\n'
    '在预测停止位置，取绝对材料场残差最小的最多3个探针样本；它们是预测近接触点，不是实际执行返回的严格共同边界点。若它们与某个候选模板表面的场绝对值小于0.25 '
    'mm，就将`feature=True`。这里没有完全复用`query_scene()`对孔口、板面和凹凸半空间的过滤，因此可能把纯板面附近的预测判成特征接触。\n'
    '\n'
    '有限观测编码为$Y=(\\operatorname{round}(h/0.25),\\,\\mathbf{1}_{\\mathrm{feature}})$。其中$h$是相对终点的停止偏移；终点中心z固定为-12 '
    'mm，所以它与停止中心高度只差常量。编码不包含完整接触坐标或对象身份。若所有29档都没有预测阻挡，编码取`(-999,0)`。即使实际只碰到板面，停止位姿本身仍是可测执行反馈。\n'
    '\n'
    '### 5.9. 第八步：计算离散观测互信息\n'
    '\n'
    '将最多6份联合假设的权重在所选子集中重新归一化，记为$\\widetilde w_i$。设不同观测编码共有$K$种；第$i$个假设预测编码为$y_i$，通道按下式平滑：\n'
    '\n'
    '$$\n'
    'P(Y=k\\mid H=i)=0.92\\,\\mathbf{1}_{k=y_i}+\\frac{0.08}{K}.\n'
    '$$\n'
    '\n'
    '先计算$P(Y)=\\sum_i\\widetilde w_iP(Y\\mid H=i)$，然后计算：\n'
    '\n'
    '$$\n'
    'I_{\\mathrm{discrete}}=\\max\\left(0,\\ H(Y)-\\sum_i\\widetilde w_i H(Y\\mid H=i)\\right).\n'
    '$$\n'
    '\n'
    '`entropy()`使用自然对数，信息单位为nat；代码中的`distinct`就是$K$。当所有假设预测相同编码时，离散互信息为0；不同假设预测不同停止高度或特征接触有无时，通常能得到正值。0.08是防止有限通道过于'
    '确定的工程平滑量，不表示真实接触坐标加入了噪声。\n'
    '\n'
    '严格说，这里随机变量$H$包含“地图编号＋两次位姿取样编号”。程序没有先把同一地图的两次预测合并成$P(Y\\mid M=m)$再计算纯地图$I(M;Y)$，因此此项也会奖励同一地图内部的位姿差异。图中沿用的“map '
    'MI”标签应按这个联合假设含义解读，不能视为严格的纯模板身份互信息。\n'
    '\n'
    '### 5.10. 第九步：计算局部位姿的log-det信息项\n'
    '\n'
    '仅对每张地图的原估计位姿，即`draw==0`，使用上述0.25 mm范围内的预测可达点。对模板场关于六维位姿做中心差分，平移扰动0.005 mm、旋转向量扰动0.001 '
    'rad，得到$J\\in\\mathbb{R}^{r\\times6}$，其中$r\\le3$。利用当前拟合协方差$\\Sigma_e$构造：\n'
    '\n'
    '$$\n'
    'A_e=I_r+\\frac{J\\Sigma_eJ^\\mathsf{T}}{0.15^2},\\qquad\n'
    'G_{\\mathrm{pose}}=\\sum_{m,e\\;\\mathrm{reachable}}\\frac{w_m}{2}\\log\\det A_e.\n'
    '$$\n'
    '\n'
    "这正对应代码的`pose_gain.append(m['weight']*.5*slogdet(matrix)[1])`；可把它理解为局部高斯线性化下的位姿信息奖励。权重使用原来6张地图归一化后的$w_m$，没有再除以被"
    '选前3张地图的权重和；第二份扰动位姿也不累计此项。因此不能把它写成与离散项相同权重体系下的完整期望信息增益。\n'
    '\n'
    '0.15 mm是设计位姿信息尺度，不是实际观测噪声。拟合协方差还来自0.08 '
    'mm的残差尺度和正则先验；它是局部近似，可能受局部极小值与可观测性影响。实现对完整六维协方差计算此奖励，没有像风险函数那样显式剔除所有对称方向。离散项已包含部分位姿采样影响，再加log-det可能重复奖励位姿差异，当前权'
    '重属于经验设置。\n'
    '\n'
    '### 5.11. 第十步：合成效用并选择局部动作\n'
    '\n'
    '对18个“位置＋指定倾角”候选分别计算：\n'
    '\n'
    '$$\n'
    'U(a_j)=I_{\\mathrm{discrete}}(a_j)+0.10\\,G_{\\mathrm{pose}}(a_j)+0.5\\,N_j.\n'
    '$$\n'
    '\n'
    '`np.argmax()`选得分最大的动作，平分时取候选列表中的首项。离散项倾向于区分当前有限假设；位姿项倾向于约束协方差较大的方向；新颖性项抑制位置重复。没有模板地图时，两个信息项为0，局部选择退化为位置新颖性选择。\n'
    '\n'
    '代码只优化已经选中簇的这18个候选，不是全动作空间优化。它也没有对每个候选真正调用一次`Belief.update()`后再评价整体风险下降；全域发现与局部簇优先级是评分外的调度规则。`decisions`记录执行动作的'
    '`mi`、`pose`、`novelty`、`score`、`distinct`和`coverage`，用于IG诊断图。\n'
    '\n'
    '### 5.12. 第十一步：真实执行、更新与下一步闭环\n'
    '\n'
    '`run_one()`将选中动作交给`query_scene()`，用完整凸分解和连续SAT求真实首次接触。每动作最多返回3个无对象标签的共同边界点，并返回实测停止位姿。预测近接触点不会被直接加入真实接触点云；真实隐藏几'
    '何只在执行模拟器与离线审计中使用。\n'
    '\n'
    '随后`Belief.update()`加入接触点和已知探针材料占据的空闲证据，重新聚类、拟合、库存指派并评估每个点对所有现有轮廓及未解释类的匹配。即使本步没有特征接触，也更新空闲证据并重新评估不确定性。空闲证据通过拟合与'
    '地图间接影响之后的IG；当前观测编码没有单独表示完整负观测点集。\n'
    '\n'
    '每步综合风险为$R=0.20A+0.20P+0.25M+0.20E+0.15D$，分别为点轮廓关联熵、可观测位姿风险、缺失模板比例、未解释比例以及候选地图标签分歧。这里$D$是在同一组空间簇上比较不同模板指派，不是独立聚'
    '类后验。IG的$U$与这个$R$不是同一个目标函数，因此预测信息较高不保证本步$R$下降，也不保证真实定位更准确。\n'
    '\n'
    '完整循环可按以下伪代码对应源程序：\n'
    '\n'
    '```text\n'
    '读取当前接触点、历史动作和Belief候选地图\n'
    '若达到全域覆盖条件：选公开栅格覆盖分数最大点，生成竖直动作\n'
    '否则：按点数、访问、协方差和残差选择一个簇\n'
    '      在簇附近生成18个黄金角位置，每位置绑定一个倾角\n'
    '      对每个动作：取前3张地图×2份位姿，预测停止偏移与特征接触\n'
    '                  计算联合假设互信息、局部位姿log-det和位置新颖性\n'
    '      执行综合效用最大的候选\n'
    '用连续碰撞模拟实际停止，只采集真实共同边界点\n'
    '更新空闲证据、动态聚类、模板匹配、候选地图及逐步风险\n'
    '记录离线定位结果，进入下一步\n'
    '```\n'
    '\n'
    '### 5.13. 当前方法的适用边界与本批实验的对应关系\n'
    '\n'
    '当前方法是带有限假设信息预测的分层主动探索；信息增益真实参与局部动作排序，但并非对完整场景后验、动态聚类和所有未知对象求精确期望熵下降。主要近似包括共享单一聚类、只取前3张地图、每地图两份位姿、最多80个工具表面样本、有'
    '限停止观测编码、预测与真实碰撞过滤差异，以及经验位姿权重和覆盖调度。\n'
    '\n'
    '这些限制与最近280次实验的结果一致：IG末步完整定位60/70，frontier为57/70；IG首次完整定位截断均值527.243步，frontier为552.614步。但风险AUC分别为0.1342与0.1286，'
    '第160步正确对象数为2.957与3.543。当前IG具有小幅最终定位优势，却没有使综合不确定性比frontier下降更快；仅能依据第6—8节的最新实验如实评价，不能因采用IG公式而宣称全面更优。仅使用现有8种探针时，部'
    '分孔内表面仍可能无法通过这些直线动作观测。\n'
    '\n'
    '## 6. 实验配置与总体结果\n'
    '\n'
    "种子[10, 11, 12, 13, 14, 15, 16, 17, 18, 19]；凸体数[1, 2, 3, 4, 5, 6, 7]；初始工具[1]；方法['random', 'raster', "
    "'frontier', 'information_gain']；每次800步；共280次、224000次动作。墙钟时间10339.2s。源码SHA256=d9acaae8cc528b276b3f39b1bd558f3f6"
    '88c2e82d448329c52c3e270a13cad37。正式实验满足至少10种子、至少160步。\n'
    '\n'
    '本节SHA256记录实际完成280次实验时的源码。此后仅补充逐行中文注释、IG实现解读及报告文本生成，不修改几何、策略数值计算或实验配置；保留图表和数值仍来自上述批次。\n'
    '\n'
    '本文结果与分析仅来自上述最新批次，不混入任何历史版本或早期验证数据。同一种子在四方法间共享几何布局、角色配置与初始工具，七种凹凸比例也共享该布局；独立布局数量是种子数，各比例不能额外充当独立布局。所有方法使用相同800步'
    '默认预算、后端与几何精度，本批实际步数以上述配置为准。\n'
    '\n'
    '| 策略 | 运行数 | 末步八对象成功 | 平均正确对象/8 | 首次完整定位截断步数 | 风险AUC | 平均秒/步 |\n'
    '| --- | --- | --- | --- | --- | --- | --- |\n'
    '| random | 70 | 1 | 4.214 | 800.900 | 0.3413 | 0.355 |\n'
    '| raster | 70 | 0 | 3.529 | 801.000 | 0.3872 | 0.264 |\n'
    '| frontier | 70 | 57 | 7.757 | 552.614 | 0.1286 | 0.681 |\n'
    '| information_gain | 70 | 60 | 7.800 | 527.243 | 0.1342 | 0.783 |\n'
    '\n'
    '本批末步完整定位118次；预算内曾达到完整定位118次。首次完整定位只对成功运行存在；汇总表将未达标运行按预算加1计入，不表示预算外成功。第160步平均正确对象数为1.832，末步平均为5.825；扩大预算带来的收益不能'
    '全部归因于算法修改。\n'
    '\n'
    '| 策略 | 平均被接受数量 | 被接受且正确 | 被接受但错误 |\n'
    '| --- | --- | --- | --- |\n'
    '| random | 2.543 | 2.457 | 0.086 |\n'
    '| raster | 1.743 | 1.743 | 0.000 |\n'
    '| frontier | 5.700 | 5.700 | 0.000 |\n'
    '| information_gain | 5.571 | 5.571 | 0.000 |\n'
    '\n'
    '| 策略 | 第160步正确/8 | 预算内曾完整定位 | 成功运行首次达标均值 | 全过程最大误确认数 |\n'
    '| --- | --- | --- | --- | --- |\n'
    '| random | 0.600 | 1 | 794.000 | 1 |\n'
    '| raster | 0.229 | 0 | 未达标 | 1 |\n'
    '| frontier | 3.543 | 57 | 495.965 | 2 |\n'
    '| information_gain | 2.957 | 60 | 481.617 | 3 |\n'
    '\n'
    '成功运行首次达标均值只统计预算内实际达标的运行，需与成功数量一起阅读。误确认数以离线真值评价；末步误确认数为0不代表探索全过程均无误确认。\n'
    '\n'
    '| 策略 | 末步成功率 | 正确对象均值±运行标准差 | 成功运行首次定位中位数 | 末步全定位连续保持步数均值 |\n'
    '| --- | --- | --- | --- | --- |\n'
    '| random | 1.4% | 4.214 ± 1.851 | 794.0 | 0.1 |\n'
    '| raster | 0.0% | 3.529 ± 1.528 | 未达标 | 0.0 |\n'
    '| frontier | 81.4% | 7.757 ± 0.572 | 442.0 | 228.6 |\n'
    '| information_gain | 85.7% | 7.800 ± 0.576 | 438.0 | 242.4 |\n'
    '\n'
    '本批四种方法均在7种比例下各运行10次，每种方法合计70次。IG末步完整定位60次，成功率85.7%，frontier为57次、81.4%；random仅1次、1.4%，raster没有完整定位成功。IG和frontie'
    'r平均正确定位7.800和7.757个对象，均明显高于random的4.214和raster的3.529，但两种主动策略之间仅相差0.043个对象。不能把这项小幅描述性差异解读为IG在所有场景均更可靠。\n'
    '\n'
    '包含失败惩罚的首次完整定位均值，IG为527.243步、frontier为552.614步，IG低25.371步，约4.6%；只对实际成功运行计算时，均值分别为481.617和495.965步，中位数分别为438和442'
    '步。两者成功样本集合不同，因此成功样本均值不能代替所有配对条件下的比较。random唯一完整定位在第794步；raster的801仅为800步预算加1的失败标记，绝不是在第801步成功。\n'
    '\n'
    '早期效率与最终完整定位需要分开判断：第160步frontier平均正确3.543个对象，高于IG的2.957个；风险AUC也是frontier的0.1286低于IG的0.1342。IG在本批中略有较好的最终成功率与截断定'
    '位步数，却没有实现比frontier更快的整体内部风险下降。IG约0.783秒/步，比frontier的0.681秒/步高约15.0%；这是12进程并发条件下的实测时间，不能直接等同于单进程实时控制延迟。当前信息预测与局'
    '部目标调度仍有近似误差和额外计算代价。\n'
    '\n'
    '末步接受判据同样需要独立解读。frontier有399/560个对象实例被接受且实际正确，IG为390/560，尽管IG的MAP正确对象总数更高，其通过保守接受判据的数量反而略少。random末步有6个对象实例被错误接受'
    '；其他三种方法末步未见误接受，但探索过程中四种方法均出现过短暂误确认，单次运行最大误确认数量分别为1、1、2、3。接受标志不构成正确性的保证，特别是在局部形状相似、观测方向单一时，应继续获得新的接触证据。\n'
    '\n'
    '运行标准差描述条件间波动，不是独立布局置信区间；最终连续保持步数统计末步之前连续满足八对象条件的动作数，末步失败计0。首次达标、末步达标和稳定保持反映不同方面，不能互相替代。\n'
    '\n'
    '![总体对照](results/overall_comparison.png)\n'
    '\n'
    '![逐步不确定性](results/uncertainty_components.png)\n'
    '\n'
    '![MAP正确定位与接受判据对照](results/localization_reliability.png)\n'
    '\n'
    '![七档凹凸数量对照](results/ratio_comparison.png)\n'
    '\n'
    '![IG实际预测信息](results/information_gain_diagnostics.png)\n'
    '\n'
    '![各形状定位与每步交点数](results/shape_and_contact_diagnostics.png)\n'
    '\n'
    '## 7. 逐比例结果与回放入口\n'
    '\n'
    '### 孔:凸 = 7:1\n'
    '\n'
    '![环境独立形状](results/holes_7_solids_1/environment_geometry.png)\n'
    '\n'
    '![最终点云与估计对照](results/holes_7_solids_1/scene_comparison.png)\n'
    '\n'
    '[random动图](results/holes_7_solids_1/exploration_random.gif) · '
    '[raster动图](results/holes_7_solids_1/exploration_raster.gif) · '
    '[frontier动图](results/holes_7_solids_1/exploration_frontier.gif) · '
    '[information_gain动图](results/holes_7_solids_1/exploration_information_gain.gif)\n'
    '\n'
    '### 孔:凸 = 6:2\n'
    '\n'
    '![环境独立形状](results/holes_6_solids_2/environment_geometry.png)\n'
    '\n'
    '![最终点云与估计对照](results/holes_6_solids_2/scene_comparison.png)\n'
    '\n'
    '[random动图](results/holes_6_solids_2/exploration_random.gif) · '
    '[raster动图](results/holes_6_solids_2/exploration_raster.gif) · '
    '[frontier动图](results/holes_6_solids_2/exploration_frontier.gif) · '
    '[information_gain动图](results/holes_6_solids_2/exploration_information_gain.gif)\n'
    '\n'
    '### 孔:凸 = 5:3\n'
    '\n'
    '![环境独立形状](results/holes_5_solids_3/environment_geometry.png)\n'
    '\n'
    '![最终点云与估计对照](results/holes_5_solids_3/scene_comparison.png)\n'
    '\n'
    '[random动图](results/holes_5_solids_3/exploration_random.gif) · '
    '[raster动图](results/holes_5_solids_3/exploration_raster.gif) · '
    '[frontier动图](results/holes_5_solids_3/exploration_frontier.gif) · '
    '[information_gain动图](results/holes_5_solids_3/exploration_information_gain.gif)\n'
    '\n'
    '### 孔:凸 = 4:4\n'
    '\n'
    '![环境独立形状](results/holes_4_solids_4/environment_geometry.png)\n'
    '\n'
    '![最终点云与估计对照](results/holes_4_solids_4/scene_comparison.png)\n'
    '\n'
    '[random动图](results/holes_4_solids_4/exploration_random.gif) · '
    '[raster动图](results/holes_4_solids_4/exploration_raster.gif) · '
    '[frontier动图](results/holes_4_solids_4/exploration_frontier.gif) · '
    '[information_gain动图](results/holes_4_solids_4/exploration_information_gain.gif)\n'
    '\n'
    '### 孔:凸 = 3:5\n'
    '\n'
    '![环境独立形状](results/holes_3_solids_5/environment_geometry.png)\n'
    '\n'
    '![最终点云与估计对照](results/holes_3_solids_5/scene_comparison.png)\n'
    '\n'
    '[random动图](results/holes_3_solids_5/exploration_random.gif) · '
    '[raster动图](results/holes_3_solids_5/exploration_raster.gif) · '
    '[frontier动图](results/holes_3_solids_5/exploration_frontier.gif) · '
    '[information_gain动图](results/holes_3_solids_5/exploration_information_gain.gif)\n'
    '\n'
    '### 孔:凸 = 2:6\n'
    '\n'
    '![环境独立形状](results/holes_2_solids_6/environment_geometry.png)\n'
    '\n'
    '![最终点云与估计对照](results/holes_2_solids_6/scene_comparison.png)\n'
    '\n'
    '[random动图](results/holes_2_solids_6/exploration_random.gif) · '
    '[raster动图](results/holes_2_solids_6/exploration_raster.gif) · '
    '[frontier动图](results/holes_2_solids_6/exploration_frontier.gif) · '
    '[information_gain动图](results/holes_2_solids_6/exploration_information_gain.gif)\n'
    '\n'
    '### 孔:凸 = 1:7\n'
    '\n'
    '![环境独立形状](results/holes_1_solids_7/environment_geometry.png)\n'
    '\n'
    '![最终点云与估计对照](results/holes_1_solids_7/scene_comparison.png)\n'
    '\n'
    '[random动图](results/holes_1_solids_7/exploration_random.gif) · '
    '[raster动图](results/holes_1_solids_7/exploration_raster.gif) · '
    '[frontier动图](results/holes_1_solids_7/exploration_frontier.gif) · '
    '[information_gain动图](results/holes_1_solids_7/exploration_information_gain.gif)\n'
    '\n'
    '| 孔:凸 | 方法 | 运行数 | 全定位成功 | 正确对象均值 | 首次完整定位截断均值 | 风险AUC |\n'
    '| --- | --- | --- | --- | --- | --- | --- |\n'
    '| 7:1 | random | 10 | 0 | 1.600 | 801.0 | 0.4637 |\n'
    '| 7:1 | raster | 10 | 0 | 1.900 | 801.0 | 0.4973 |\n'
    '| 7:1 | frontier | 10 | 6 | 7.300 | 703.4 | 0.1689 |\n'
    '| 7:1 | information_gain | 10 | 6 | 7.200 | 684.7 | 0.1715 |\n'
    '| 6:2 | random | 10 | 0 | 2.800 | 801.0 | 0.3939 |\n'
    '| 6:2 | raster | 10 | 0 | 2.100 | 801.0 | 0.4412 |\n'
    '| 6:2 | frontier | 10 | 7 | 7.600 | 580.0 | 0.1566 |\n'
    '| 6:2 | information_gain | 10 | 9 | 7.900 | 586.1 | 0.1588 |\n'
    '| 5:3 | random | 10 | 0 | 3.500 | 801.0 | 0.3654 |\n'
    '| 5:3 | raster | 10 | 0 | 2.900 | 801.0 | 0.4023 |\n'
    '| 5:3 | frontier | 10 | 7 | 7.700 | 625.0 | 0.1373 |\n'
    '| 5:3 | information_gain | 10 | 8 | 7.800 | 618.5 | 0.1394 |\n'
    '| 4:4 | random | 10 | 0 | 4.200 | 801.0 | 0.3341 |\n'
    '| 4:4 | raster | 10 | 0 | 3.600 | 801.0 | 0.3776 |\n'
    '| 4:4 | frontier | 10 | 8 | 7.800 | 619.7 | 0.1247 |\n'
    '| 4:4 | information_gain | 10 | 9 | 7.900 | 512.7 | 0.1261 |\n'
    '| 3:5 | random | 10 | 0 | 5.000 | 801.0 | 0.2991 |\n'
    '| 3:5 | raster | 10 | 0 | 3.900 | 801.0 | 0.3533 |\n'
    '| 3:5 | frontier | 10 | 9 | 7.900 | 571.8 | 0.1162 |\n'
    '| 3:5 | information_gain | 10 | 9 | 7.900 | 484.7 | 0.1217 |\n'
    '| 2:6 | random | 10 | 0 | 5.800 | 801.0 | 0.2742 |\n'
    '| 2:6 | raster | 10 | 0 | 4.800 | 801.0 | 0.3317 |\n'
    '| 2:6 | frontier | 10 | 10 | 8.000 | 473.7 | 0.1049 |\n'
    '| 2:6 | information_gain | 10 | 10 | 8.000 | 442.7 | 0.1164 |\n'
    '| 1:7 | random | 10 | 1 | 6.600 | 800.3 | 0.2588 |\n'
    '| 1:7 | raster | 10 | 0 | 5.500 | 801.0 | 0.3071 |\n'
    '| 1:7 | frontier | 10 | 10 | 8.000 | 294.7 | 0.0917 |\n'
    '| 1:7 | information_gain | 10 | 9 | 7.900 | 361.3 | 0.1054 |\n'
    '\n'
    '逐比例看，孔最多的7:1场景中，IG和frontier均为6/10完整定位，平均正确对象数分别为7.2和7.3；这是主动策略共同较难的条件。6:2场景IG为9/10、frontier为7/10，但IG截断定位均值586.'
    '1步略高于frontier的580.0步，说明成功率与速度并不总是同步改善。4:4和3:5场景，IG截断定位均值分别比frontier低107.0和87.1步。2:6两者均10/10成功；到1:7时，frontier为1'
    '0/10、294.7步，IG为9/10、361.3步，frontier反而更好。凹凸比例的影响还与被分配为孔的模板类型、布局姿态及可达表面相关，不能只用孔数量解释全部差异。\n'
    '\n'
    '逐次配对末步正确对象数，IG相对frontier在6个条件较高、61个相同、3个较低。具体反例包括seed=12的7:1和1:7，以及seed=16的7:1；其中后者IG仅5/8，而frontier为8/8。此表和逐次记'
    '录保留全部成功与失败，不用seed=10的动图替代总体统计。各动图只是本批seed=10的代表回放，曲线和汇总表使用全部10个种子。\n'
    '\n'
    '| 种子 | 孔:凸 | 方法 | 初始工具 | 首次八对象达标步数 | 末步正确/8 | 末步接受且正确/8 |\n'
    '| --- | --- | --- | --- | --- | --- | --- |\n'
    '| 10 | 7:1 | random | cone | 未达标 | 0 | 0 |\n'
    '| 10 | 7:1 | raster | cone | 未达标 | 1 | 0 |\n'
    '| 10 | 7:1 | frontier | cone | 760 | 8 | 2 |\n'
    '| 10 | 7:1 | information_gain | cone | 742 | 8 | 2 |\n'
    '| 10 | 6:2 | random | cone | 未达标 | 1 | 1 |\n'
    '| 10 | 6:2 | raster | cone | 未达标 | 1 | 0 |\n'
    '| 10 | 6:2 | frontier | cone | 未达标 | 6 | 4 |\n'
    '| 10 | 6:2 | information_gain | cone | 787 | 8 | 3 |\n'
    '| 10 | 5:3 | random | cone | 未达标 | 2 | 0 |\n'
    '| 10 | 5:3 | raster | cone | 未达标 | 2 | 0 |\n'
    '| 10 | 5:3 | frontier | cone | 672 | 8 | 4 |\n'
    '| 10 | 5:3 | information_gain | cone | 798 | 8 | 6 |\n'
    '| 10 | 4:4 | random | cone | 未达标 | 3 | 1 |\n'
    '| 10 | 4:4 | raster | cone | 未达标 | 2 | 0 |\n'
    '| 10 | 4:4 | frontier | cone | 453 | 8 | 5 |\n'
    '| 10 | 4:4 | information_gain | cone | 459 | 8 | 6 |\n'
    '| 10 | 3:5 | random | cone | 未达标 | 4 | 1 |\n'
    '| 10 | 3:5 | raster | cone | 未达标 | 3 | 1 |\n'
    '| 10 | 3:5 | frontier | cone | 447 | 8 | 7 |\n'
    '| 10 | 3:5 | information_gain | cone | 453 | 8 | 6 |\n'
    '| 10 | 2:6 | random | cone | 未达标 | 5 | 1 |\n'
    '| 10 | 2:6 | raster | cone | 未达标 | 4 | 2 |\n'
    '| 10 | 2:6 | frontier | cone | 632 | 8 | 7 |\n'
    '| 10 | 2:6 | information_gain | cone | 544 | 8 | 7 |\n'
    '| 10 | 1:7 | random | cone | 未达标 | 7 | 5 |\n'
    '| 10 | 1:7 | raster | cone | 未达标 | 5 | 3 |\n'
    '| 10 | 1:7 | frontier | cone | 358 | 8 | 7 |\n'
    '| 10 | 1:7 | information_gain | cone | 343 | 8 | 7 |\n'
    '| 11 | 7:1 | random | cone | 未达标 | 2 | 2 |\n'
    '| 11 | 7:1 | raster | cone | 未达标 | 2 | 0 |\n'
    '| 11 | 7:1 | frontier | cone | 未达标 | 6 | 4 |\n'
    '| 11 | 7:1 | information_gain | cone | 796 | 8 | 5 |\n'
    '| 11 | 6:2 | random | cone | 未达标 | 3 | 2 |\n'
    '| 11 | 6:2 | raster | cone | 未达标 | 2 | 1 |\n'
    '| 11 | 6:2 | frontier | cone | 358 | 8 | 5 |\n'
    '| 11 | 6:2 | information_gain | cone | 422 | 8 | 6 |\n'
    '| 11 | 5:3 | random | cone | 未达标 | 3 | 2 |\n'
    '| 11 | 5:3 | raster | cone | 未达标 | 2 | 1 |\n'
    '| 11 | 5:3 | frontier | cone | 370 | 8 | 7 |\n'
    '| 11 | 5:3 | information_gain | cone | 409 | 8 | 6 |\n'
    '| 11 | 4:4 | random | cone | 未达标 | 5 | 3 |\n'
    '| 11 | 4:4 | raster | cone | 未达标 | 3 | 2 |\n'
    '| 11 | 4:4 | frontier | cone | 360 | 8 | 7 |\n'
    '| 11 | 4:4 | information_gain | cone | 372 | 8 | 7 |\n'
    '| 11 | 3:5 | random | cone | 未达标 | 6 | 4 |\n'
    '| 11 | 3:5 | raster | cone | 未达标 | 4 | 3 |\n'
    '| 11 | 3:5 | frontier | cone | 360 | 8 | 7 |\n'
    '| 11 | 3:5 | information_gain | cone | 366 | 8 | 7 |\n'
    '| 11 | 2:6 | random | cone | 未达标 | 7 | 4 |\n'
    '| 11 | 2:6 | raster | cone | 未达标 | 6 | 4 |\n'
    '| 11 | 2:6 | frontier | cone | 342 | 8 | 7 |\n'
    '| 11 | 2:6 | information_gain | cone | 366 | 8 | 4 |\n'
    '| 11 | 1:7 | random | cone | 794 | 8 | 5 |\n'
    '| 11 | 1:7 | raster | cone | 未达标 | 7 | 4 |\n'
    '| 11 | 1:7 | frontier | cone | 334 | 8 | 8 |\n'
    '| 11 | 1:7 | information_gain | cone | 334 | 8 | 8 |\n'
    '| 12 | 7:1 | random | cone | 未达标 | 2 | 1 |\n'
    '| 12 | 7:1 | raster | cone | 未达标 | 3 | 0 |\n'
    '| 12 | 7:1 | frontier | cone | 689 | 8 | 5 |\n'
    '| 12 | 7:1 | information_gain | cone | 未达标 | 5 | 2 |\n'
    '| 12 | 6:2 | random | cone | 未达标 | 5 | 1 |\n'
    '| 12 | 6:2 | raster | cone | 未达标 | 3 | 0 |\n'
    '| 12 | 6:2 | frontier | cone | 455 | 8 | 5 |\n'
    '| 12 | 6:2 | information_gain | cone | 362 | 8 | 4 |\n'
    '| 12 | 5:3 | random | cone | 未达标 | 5 | 2 |\n'
    '| 12 | 5:3 | raster | cone | 未达标 | 4 | 1 |\n'
    '| 12 | 5:3 | frontier | cone | 未达标 | 7 | 4 |\n'
    '| 12 | 5:3 | information_gain | cone | 未达标 | 7 | 4 |\n'
    '| 12 | 4:4 | random | cone | 未达标 | 6 | 2 |\n'
    '| 12 | 4:4 | raster | cone | 未达标 | 5 | 2 |\n'
    '| 12 | 4:4 | frontier | cone | 未达标 | 7 | 6 |\n'
    '| 12 | 4:4 | information_gain | cone | 未达标 | 7 | 6 |\n'
    '| 12 | 3:5 | random | cone | 未达标 | 6 | 3 |\n'
    '| 12 | 3:5 | raster | cone | 未达标 | 5 | 3 |\n'
    '| 12 | 3:5 | frontier | cone | 739 | 8 | 5 |\n'
    '| 12 | 3:5 | information_gain | cone | 746 | 8 | 6 |\n'
    '| 12 | 2:6 | random | cone | 未达标 | 7 | 3 |\n'
    '| 12 | 2:6 | raster | cone | 未达标 | 5 | 3 |\n'
    '| 12 | 2:6 | frontier | cone | 720 | 8 | 8 |\n'
    '| 12 | 2:6 | information_gain | cone | 738 | 8 | 8 |\n'
    '| 12 | 1:7 | random | cone | 未达标 | 7 | 4 |\n'
    '| 12 | 1:7 | raster | cone | 未达标 | 5 | 2 |\n'
    '| 12 | 1:7 | frontier | cone | 289 | 8 | 8 |\n'
    '| 12 | 1:7 | information_gain | cone | 未达标 | 7 | 7 |\n'
    '| 13 | 7:1 | random | cone | 未达标 | 3 | 0 |\n'
    '| 13 | 7:1 | raster | cone | 未达标 | 1 | 0 |\n'
    '| 13 | 7:1 | frontier | cone | 442 | 8 | 1 |\n'
    '| 13 | 7:1 | information_gain | cone | 545 | 8 | 2 |\n'
    '| 13 | 6:2 | random | cone | 未达标 | 4 | 1 |\n'
    '| 13 | 6:2 | raster | cone | 未达标 | 3 | 1 |\n'
    '| 13 | 6:2 | frontier | cone | 609 | 8 | 3 |\n'
    '| 13 | 6:2 | information_gain | cone | 532 | 8 | 3 |\n'
    '| 13 | 5:3 | random | cone | 未达标 | 5 | 2 |\n'
    '| 13 | 5:3 | raster | cone | 未达标 | 4 | 2 |\n'
    '| 13 | 5:3 | frontier | cone | 670 | 8 | 3 |\n'
    '| 13 | 5:3 | information_gain | cone | 547 | 8 | 4 |\n'
    '| 13 | 4:4 | random | cone | 未达标 | 5 | 4 |\n'
    '| 13 | 4:4 | raster | cone | 未达标 | 4 | 3 |\n'
    '| 13 | 4:4 | frontier | cone | 501 | 8 | 3 |\n'
    '| 13 | 4:4 | information_gain | cone | 448 | 8 | 3 |\n'
    '| 13 | 3:5 | random | cone | 未达标 | 6 | 4 |\n'
    '| 13 | 3:5 | raster | cone | 未达标 | 4 | 3 |\n'
    '| 13 | 3:5 | frontier | cone | 430 | 8 | 6 |\n'
    '| 13 | 3:5 | information_gain | cone | 291 | 8 | 7 |\n'
    '| 13 | 2:6 | random | cone | 未达标 | 6 | 4 |\n'
    '| 13 | 2:6 | raster | cone | 未达标 | 5 | 4 |\n'
    '| 13 | 2:6 | frontier | cone | 389 | 8 | 6 |\n'
    '| 13 | 2:6 | information_gain | cone | 299 | 8 | 7 |\n'
    '| 13 | 1:7 | random | cone | 未达标 | 7 | 5 |\n'
    '| 13 | 1:7 | raster | cone | 未达标 | 5 | 5 |\n'
    '| 13 | 1:7 | frontier | cone | 265 | 8 | 8 |\n'
    '| 13 | 1:7 | information_gain | cone | 280 | 8 | 8 |\n'
    '| 14 | 7:1 | random | cone | 未达标 | 2 | 1 |\n'
    '| 14 | 7:1 | raster | cone | 未达标 | 2 | 1 |\n'
    '| 14 | 7:1 | frontier | cone | 未达标 | 7 | 5 |\n'
    '| 14 | 7:1 | information_gain | cone | 未达标 | 7 | 3 |\n'
    '| 14 | 6:2 | random | cone | 未达标 | 3 | 2 |\n'
    '| 14 | 6:2 | raster | cone | 未达标 | 3 | 1 |\n'
    '| 14 | 6:2 | frontier | cone | 未达标 | 7 | 5 |\n'
    '| 14 | 6:2 | information_gain | cone | 未达标 | 7 | 5 |\n'
    '| 14 | 5:3 | random | cone | 未达标 | 4 | 3 |\n'
    '| 14 | 5:3 | raster | cone | 未达标 | 4 | 2 |\n'
    '| 14 | 5:3 | frontier | cone | 未达标 | 7 | 5 |\n'
    '| 14 | 5:3 | information_gain | cone | 未达标 | 7 | 2 |\n'
    '| 14 | 4:4 | random | cone | 未达标 | 5 | 3 |\n'
    '| 14 | 4:4 | raster | cone | 未达标 | 5 | 3 |\n'
    '| 14 | 4:4 | frontier | cone | 441 | 8 | 6 |\n'
    '| 14 | 4:4 | information_gain | cone | 429 | 8 | 5 |\n'
    '| 14 | 3:5 | random | cone | 未达标 | 5 | 3 |\n'
    '| 14 | 3:5 | raster | cone | 未达标 | 4 | 2 |\n'
    '| 14 | 3:5 | frontier | cone | 424 | 8 | 6 |\n'
    '| 14 | 3:5 | information_gain | cone | 429 | 8 | 4 |\n'
    '| 14 | 2:6 | random | cone | 未达标 | 6 | 5 |\n'
    '| 14 | 2:6 | raster | cone | 未达标 | 5 | 3 |\n'
    '| 14 | 2:6 | frontier | cone | 264 | 8 | 7 |\n'
    '| 14 | 2:6 | information_gain | cone | 291 | 8 | 6 |\n'
    '| 14 | 1:7 | random | cone | 未达标 | 6 | 5 |\n'
    '| 14 | 1:7 | raster | cone | 未达标 | 7 | 4 |\n'
    '| 14 | 1:7 | frontier | cone | 247 | 8 | 8 |\n'
    '| 14 | 1:7 | information_gain | cone | 269 | 8 | 5 |\n'
    '| 15 | 7:1 | random | cone | 未达标 | 2 | 0 |\n'
    '| 15 | 7:1 | raster | cone | 未达标 | 3 | 1 |\n'
    '| 15 | 7:1 | frontier | cone | 未达标 | 5 | 0 |\n'
    '| 15 | 7:1 | information_gain | cone | 503 | 8 | 2 |\n'
    '| 15 | 6:2 | random | cone | 未达标 | 3 | 0 |\n'
    '| 15 | 6:2 | raster | cone | 未达标 | 3 | 0 |\n'
    '| 15 | 6:2 | frontier | cone | 386 | 8 | 5 |\n'
    '| 15 | 6:2 | information_gain | cone | 416 | 8 | 4 |\n'
    '| 15 | 5:3 | random | cone | 未达标 | 4 | 3 |\n'
    '| 15 | 5:3 | raster | cone | 未达标 | 4 | 1 |\n'
    '| 15 | 5:3 | frontier | cone | 362 | 8 | 6 |\n'
    '| 15 | 5:3 | information_gain | cone | 402 | 8 | 7 |\n'
    '| 15 | 4:4 | random | cone | 未达标 | 4 | 3 |\n'
    '| 15 | 4:4 | raster | cone | 未达标 | 4 | 2 |\n'
    '| 15 | 4:4 | frontier | cone | 未达标 | 7 | 5 |\n'
    '| 15 | 4:4 | information_gain | cone | 433 | 8 | 6 |\n'
    '| 15 | 3:5 | random | cone | 未达标 | 5 | 4 |\n'
    '| 15 | 3:5 | raster | cone | 未达标 | 5 | 2 |\n'
    '| 15 | 3:5 | frontier | cone | 未达标 | 7 | 5 |\n'
    '| 15 | 3:5 | information_gain | cone | 未达标 | 7 | 6 |\n'
    '| 15 | 2:6 | random | cone | 未达标 | 5 | 4 |\n'
    '| 15 | 2:6 | raster | cone | 未达标 | 6 | 3 |\n'
    '| 15 | 2:6 | frontier | cone | 262 | 8 | 8 |\n'
    '| 15 | 2:6 | information_gain | cone | 334 | 8 | 8 |\n'
    '| 15 | 1:7 | random | cone | 未达标 | 5 | 4 |\n'
    '| 15 | 1:7 | raster | cone | 未达标 | 6 | 3 |\n'
    '| 15 | 1:7 | frontier | cone | 198 | 8 | 8 |\n'
    '| 15 | 1:7 | information_gain | cone | 210 | 8 | 8 |\n'
    '| 16 | 7:1 | random | cone | 未达标 | 1 | 1 |\n'
    '| 16 | 7:1 | raster | cone | 未达标 | 3 | 1 |\n'
    '| 16 | 7:1 | frontier | cone | 772 | 8 | 5 |\n'
    '| 16 | 7:1 | information_gain | cone | 未达标 | 5 | 1 |\n'
    '| 16 | 6:2 | random | cone | 未达标 | 3 | 3 |\n'
    '| 16 | 6:2 | raster | cone | 未达标 | 2 | 1 |\n'
    '| 16 | 6:2 | frontier | cone | 438 | 8 | 8 |\n'
    '| 16 | 6:2 | information_gain | cone | 629 | 8 | 6 |\n'
    '| 16 | 5:3 | random | cone | 未达标 | 3 | 2 |\n'
    '| 16 | 5:3 | raster | cone | 未达标 | 2 | 2 |\n'
    '| 16 | 5:3 | frontier | cone | 734 | 8 | 7 |\n'
    '| 16 | 5:3 | information_gain | cone | 739 | 8 | 5 |\n'
    '| 16 | 4:4 | random | cone | 未达标 | 4 | 3 |\n'
    '| 16 | 4:4 | raster | cone | 未达标 | 4 | 3 |\n'
    '| 16 | 4:4 | frontier | cone | 737 | 8 | 8 |\n'
    '| 16 | 4:4 | information_gain | cone | 773 | 8 | 7 |\n'
    '| 16 | 3:5 | random | cone | 未达标 | 5 | 5 |\n'
    '| 16 | 3:5 | raster | cone | 未达标 | 4 | 2 |\n'
    '| 16 | 3:5 | frontier | cone | 688 | 8 | 8 |\n'
    '| 16 | 3:5 | information_gain | cone | 380 | 8 | 8 |\n'
    '| 16 | 2:6 | random | cone | 未达标 | 6 | 5 |\n'
    '| 16 | 2:6 | raster | cone | 未达标 | 4 | 2 |\n'
    '| 16 | 2:6 | frontier | cone | 611 | 8 | 8 |\n'
    '| 16 | 2:6 | information_gain | cone | 383 | 8 | 8 |\n'
    '| 16 | 1:7 | random | cone | 未达标 | 7 | 6 |\n'
    '| 16 | 1:7 | raster | cone | 未达标 | 5 | 3 |\n'
    '| 16 | 1:7 | frontier | cone | 348 | 8 | 8 |\n'
    '| 16 | 1:7 | information_gain | cone | 448 | 8 | 8 |\n'
    '| 17 | 7:1 | random | cone | 未达标 | 1 | 0 |\n'
    '| 17 | 7:1 | raster | cone | 未达标 | 1 | 0 |\n'
    '| 17 | 7:1 | frontier | cone | 422 | 8 | 2 |\n'
    '| 17 | 7:1 | information_gain | cone | 556 | 8 | 4 |\n'
    '| 17 | 6:2 | random | cone | 未达标 | 1 | 0 |\n'
    '| 17 | 6:2 | raster | cone | 未达标 | 0 | 0 |\n'
    '| 17 | 6:2 | frontier | cone | 406 | 8 | 3 |\n'
    '| 17 | 6:2 | information_gain | cone | 647 | 8 | 4 |\n'
    '| 17 | 5:3 | random | cone | 未达标 | 2 | 0 |\n'
    '| 17 | 5:3 | raster | cone | 未达标 | 2 | 0 |\n'
    '| 17 | 5:3 | frontier | cone | 366 | 8 | 4 |\n'
    '| 17 | 5:3 | information_gain | cone | 552 | 8 | 6 |\n'
    '| 17 | 4:4 | random | cone | 未达标 | 3 | 2 |\n'
    '| 17 | 4:4 | raster | cone | 未达标 | 3 | 0 |\n'
    '| 17 | 4:4 | frontier | cone | 763 | 8 | 8 |\n'
    '| 17 | 4:4 | information_gain | cone | 429 | 8 | 8 |\n'
    '| 17 | 3:5 | random | cone | 未达标 | 4 | 1 |\n'
    '| 17 | 3:5 | raster | cone | 未达标 | 2 | 0 |\n'
    '| 17 | 3:5 | frontier | cone | 696 | 8 | 8 |\n'
    '| 17 | 3:5 | information_gain | cone | 443 | 8 | 8 |\n'
    '| 17 | 2:6 | random | cone | 未达标 | 5 | 2 |\n'
    '| 17 | 2:6 | raster | cone | 未达标 | 3 | 1 |\n'
    '| 17 | 2:6 | frontier | cone | 278 | 8 | 8 |\n'
    '| 17 | 2:6 | information_gain | cone | 369 | 8 | 8 |\n'
    '| 17 | 1:7 | random | cone | 未达标 | 6 | 4 |\n'
    '| 17 | 1:7 | raster | cone | 未达标 | 4 | 2 |\n'
    '| 17 | 1:7 | frontier | cone | 340 | 8 | 8 |\n'
    '| 17 | 1:7 | information_gain | cone | 374 | 8 | 8 |\n'
    '| 18 | 7:1 | random | cone | 未达标 | 1 | 1 |\n'
    '| 18 | 7:1 | raster | cone | 未达标 | 1 | 1 |\n'
    '| 18 | 7:1 | frontier | cone | 未达标 | 7 | 2 |\n'
    '| 18 | 7:1 | information_gain | cone | 未达标 | 7 | 2 |\n'
    '| 18 | 6:2 | random | cone | 未达标 | 3 | 1 |\n'
    '| 18 | 6:2 | raster | cone | 未达标 | 2 | 0 |\n'
    '| 18 | 6:2 | frontier | cone | 未达标 | 7 | 2 |\n'
    '| 18 | 6:2 | information_gain | cone | 775 | 8 | 3 |\n'
    '| 18 | 5:3 | random | cone | 未达标 | 3 | 2 |\n'
    '| 18 | 5:3 | raster | cone | 未达标 | 3 | 1 |\n'
    '| 18 | 5:3 | frontier | cone | 未达标 | 7 | 4 |\n'
    '| 18 | 5:3 | information_gain | cone | 785 | 8 | 3 |\n'
    '| 18 | 4:4 | random | cone | 未达标 | 3 | 2 |\n'
    '| 18 | 4:4 | raster | cone | 未达标 | 3 | 1 |\n'
    '| 18 | 4:4 | frontier | cone | 702 | 8 | 5 |\n'
    '| 18 | 4:4 | information_gain | cone | 632 | 8 | 5 |\n'
    '| 18 | 3:5 | random | cone | 未达标 | 4 | 3 |\n'
    '| 18 | 3:5 | raster | cone | 未达标 | 4 | 2 |\n'
    '| 18 | 3:5 | frontier | cone | 522 | 8 | 6 |\n'
    '| 18 | 3:5 | information_gain | cone | 584 | 8 | 6 |\n'
    '| 18 | 2:6 | random | cone | 未达标 | 5 | 4 |\n'
    '| 18 | 2:6 | raster | cone | 未达标 | 5 | 2 |\n'
    '| 18 | 2:6 | frontier | cone | 650 | 8 | 5 |\n'
    '| 18 | 2:6 | information_gain | cone | 536 | 8 | 6 |\n'
    '| 18 | 1:7 | random | cone | 未达标 | 6 | 4 |\n'
    '| 18 | 1:7 | raster | cone | 未达标 | 6 | 4 |\n'
    '| 18 | 1:7 | frontier | cone | 413 | 8 | 6 |\n'
    '| 18 | 1:7 | information_gain | cone | 391 | 8 | 7 |\n'
    '| 19 | 7:1 | random | cone | 未达标 | 2 | 0 |\n'
    '| 19 | 7:1 | raster | cone | 未达标 | 2 | 1 |\n'
    '| 19 | 7:1 | frontier | cone | 745 | 8 | 3 |\n'
    '| 19 | 7:1 | information_gain | cone | 501 | 8 | 5 |\n'
    '| 19 | 6:2 | random | cone | 未达标 | 2 | 1 |\n'
    '| 19 | 6:2 | raster | cone | 未达标 | 2 | 1 |\n'
    '| 19 | 6:2 | frontier | cone | 745 | 8 | 6 |\n'
    '| 19 | 6:2 | information_gain | cone | 490 | 8 | 6 |\n'
    '| 19 | 5:3 | random | cone | 未达标 | 4 | 1 |\n'
    '| 19 | 5:3 | raster | cone | 未达标 | 2 | 1 |\n'
    '| 19 | 5:3 | frontier | cone | 673 | 8 | 7 |\n'
    '| 19 | 5:3 | information_gain | cone | 351 | 8 | 7 |\n'
    '| 19 | 4:4 | random | cone | 未达标 | 4 | 2 |\n'
    '| 19 | 4:4 | raster | cone | 未达标 | 3 | 2 |\n'
    '| 19 | 4:4 | frontier | cone | 638 | 8 | 7 |\n'
    '| 19 | 4:4 | information_gain | cone | 351 | 8 | 7 |\n'
    '| 19 | 3:5 | random | cone | 未达标 | 5 | 3 |\n'
    '| 19 | 3:5 | raster | cone | 未达标 | 4 | 3 |\n'
    '| 19 | 3:5 | frontier | cone | 611 | 8 | 7 |\n'
    '| 19 | 3:5 | information_gain | cone | 354 | 8 | 7 |\n'
    '| 19 | 2:6 | random | cone | 未达标 | 6 | 4 |\n'
    '| 19 | 2:6 | raster | cone | 未达标 | 5 | 4 |\n'
    '| 19 | 2:6 | frontier | cone | 589 | 8 | 7 |\n'
    '| 19 | 2:6 | information_gain | cone | 567 | 8 | 7 |\n'
    '| 19 | 1:7 | random | cone | 未达标 | 7 | 3 |\n'
    '| 19 | 1:7 | raster | cone | 未达标 | 5 | 4 |\n'
    '| 19 | 1:7 | frontier | cone | 155 | 8 | 8 |\n'
    '| 19 | 1:7 | information_gain | cone | 163 | 8 | 8 |\n'
    '\n'
    '## 8. 无穿透核对、失败与计算代价\n'
    '\n'
    '全批最大浮点穿透深度3.093e-14 mm，最大全特征共同边界残差7.775e-07 mm；每步点数最大3，总特征点77575；背景阻挡而无特征点的动作数147578。\n'
    '\n'
    '每次运行还独立比较凸分解实体与原CSG逻辑的503个空间归属点，全批共140840次材料归属核对；重复角色配置不当作独立随机布局。裁剪产生的近重复顶点按1e-7 '
    'mm键去重但保留原坐标；非退化几何的Qhull失败会明确报错，不再静默丢弃有体积的凸片。\n'
    '\n'
    '| 方法 | 失败对象实例 | 不足5接触点 | 有接触但中心/模板失败 | 中心达标但姿态失败 |\n'
    '| --- | --- | --- | --- | --- |\n'
    '| random | 265 | 43 | 204 | 18 |\n'
    '| raster | 313 | 69 | 221 | 23 |\n'
    '| frontier | 17 | 10 | 3 | 4 |\n'
    '| information_gain | 14 | 7 | 5 | 2 |\n'
    '\n'
    '本批每种方法共评价560个对象实例。random和raster分别有265、313个末步失败，其中虽有至少5个接触、仍在中心或模板匹配上失败的实例分别为204、221个；这说明单纯全域采样即使得到若干接触，也常缺少同一对'
    '象的多方向约束。frontier和IG分别剩17、14个失败实例，其中不足5点的有10、7个，仍需改善未发现对象的覆盖和已知局部的补采样。其余失败包括中心/模板与姿态问题，不能以低内部风险替代真值定位判定。\n'
    '\n'
    '本批失败诊断以末步未达标对象为单位：不足5个去重接触点通常意味着覆盖或采样不足；接触较多但中心/模板错误还可能涉及形状相似、局部优化、错误关联与不充分的观测方向；中心达标但姿态失败则需检查方向可观测性和拟合精度。该划分描'
    '述现象，不单凭接触数量断言唯一原因。有限点数不保证约束独立，孔口近椭圆、单个顶盖和仅一个组合基元上的接触都可能留下歧义。\n'
    '\n'
    '仅使用现有8种探针时，部分孔底或隐藏侧壁可能不可达；对证据不足的估计继续保留未确认状态，不能因低表面残差直接宣布定位成功。MAP正确率、接受判据、内部风险与空闲空间一致性需要结合阅读。真实对象标签只用于上述离线诊断，不参'
    '与聚类、动作或匹配。\n'
    '\n'
    '| 策略 | 特征点/动作 | 零特征接触动作比例 | 板面阻挡且无特征点比例 | 末步平均保留点数 |\n'
    '| --- | --- | --- | --- | --- |\n'
    '| random | 0.177 | 82.5% | 82.5% | 126.3 |\n'
    '| raster | 0.133 | 87.0% | 87.0% | 90.7 |\n'
    '| frontier | 0.538 | 47.1% | 47.1% | 327.9 |\n'
    '| information_gain | 0.538 | 46.9% | 46.9% | 311.5 |\n'
    '\n'
    '两种主动策略的平均特征点产出均约0.538点/动作，明显高于随机的0.177和栅格的0.133；板面阻挡而无对象特征的动作比例也从82.5%/87.0%降至约47%。因此本批主动策略优势首先体现在更集中地获得有效对象接触'
    '。IG与frontier的接触产出接近，剩余性能差异更可能与接触位置、姿态方向和目标调度有关；当前统计没有单独进行消融，不能将差异唯一归因于互信息项。\n'
    '\n'
    '| IG对照 | 配对条件 | 独立种子 | 正确对象数差 | 截断步数差 | 风险AUC差 | 成功数差 | 种子符号翻转p |\n'
    '| --- | --- | --- | --- | --- | --- | --- | --- |\n'
    '| random | 70 | 10 | +3.586 | -273.657 | -0.2071 | 59 | 0.0020 |\n'
    '| raster | 70 | 10 | +4.271 | -273.757 | -0.2530 | 60 | 0.0020 |\n'
    '| frontier | 70 | 10 | +0.043 | -25.371 | +0.0056 | 3 | 0.7812 |\n'
    '\n'
    '配对检验以布局种子均值为单位；预算内失败按B+1计入截断均值。\n'
    '\n'
    '表中差值为IG减对照，符号翻转检验只针对末步正确对象数的种子均值差：相对random和raster均p=0.0020，相对frontier为p=0.7812。后者没有提供IG末步正确对象数稳定领先的证据；该p值不能移用于'
    '首次定位步数、成功率或风险AUC，也没有进行多指标、多重比较校正。本批支持两种主动方法优于均匀或栅格探索的定位表现，但IG相对frontier的优势有限且依赖条件。后续改进应重点检查候选地图遗漏、预计接触与实际碰撞的偏差'
    '、以及孔多时的补采样分配，不能以单一风险曲线或少数成功回放宣称问题已全部解决。\n'
    '\n'
    '![实测计算代价](results/runtime_and_memory.png)\n'
    '\n'
    '![表示查询基准](results/representation_benchmark.png)\n'
    '\n'
    '| 表示 | 查询ms | 构建ms | 载荷KiB | 相对隐式场MAE |\n'
    '| --- | --- | --- | --- | --- |\n'
    '| Halfspace CSG | 1.688 | 0.000 | 11.25 | 0.00000 |\n'
    '| Surface cloud + KD | 6.028 | 0.691 | 100.36 | 0.29886 |\n'
    '| 64 cubed SDF | 0.251 | 495.571 | 1024.00 | 0.00490 |\n'
    '\n'
    '表示基准对同一多面体组合模板执行3500次查询。CSG载荷包括保存的全部模板数组，点云不含KD索引，体素只计64³个float32值；CSG构建0表示复用已有模板。MAE以半空间隐式场绝对值为参照，该场不是处处精确欧氏距'
    '离。时间是本机基准，不能视为跨机器结论。\n'
    '\n'
    '当前场景和动作空间仍有明确限制：仅模拟固定姿态直线接近和接触停止，没有摩擦、变形或动力学控制；背景平板阻挡被保留。探索策略没有完整路径规划，也未保证每种孔形均能用当前工具和直线动作获取足够信息。多面体接触是离散实体上的严'
    '格几何接触，不等于对理想曲面无限精度运算。\n'
    '\n'
    '## 9. 运行、存储与复核\n'
    '\n'
    '```powershell\n'
    'python simulate_assembly_3d.py --self-test\n'
    'python -B simulate_assembly_3d.py --seeds 10 --seed-start 10 --budget 800 --workers 12 --solid-counts 1 2 3 4 '
    '5 6 7 --start-tools 1 --methods random raster frontier information_gain\n'
    '```\n'
    '\n'
    '默认10种子、800步、7档比例、2种初始工具和四策略，共560次运行；可用--methods仅选所需方法。--single-seed要求--seeds '
    '1且预算不少于160步，用于用户指定布局的完整实验；多种子正式模式要求至少10种子和160步，--smoke-test仅供流程检查。当前文档只代表第6节实际批次；单种子不冒充多种子统计，图表不与旧版本混合。\n'
    '\n'
    'results只保存PNG/GIF，Markdown位于结果目录外；完整逐步点云、候选地图、CSV/JSON、检查点和详细过程文件不落盘。所有过程记录在内存使用并随进程释放；python '
    '-B可避免生成Python字节码缓存。保留的GIF为抽帧展示，全部动作仍参加指标统计。\n'
    '\n'
    '本批保存图表146个（PNG 114张、GIF 32个），合计约116.51 MiB。\n'
    '\n'
    '自检覆盖连续碰撞时间、终点越过障碍仍不能穿透、严格共面边界、错开障碍的无接触情况、母头内腔为空而环形实体存在、背景过滤、对称姿态评价和最大3点限制。运行中每次接触均检查首次碰撞时间、停止后实体重叠量以及特征边界残差。报告'
    '不承诺所有场景均能达到完整定位，须依据表格如实判断。\n'
)
_REFIT_REPORT_TEMPLATE = (  # 内嵌既有章节模板，保持报告生成行为且消除旧版文档依赖。
    '# 三维装配触觉探索v4：扫掠自由空间、装配动作信息增益与八方法实验分析\n'
    '\n'
    '## 1. 任务和本次版本\n'
    '\n'
    'v4对两种装配IG比较多种探索与拟合改进，正式冻结配置为refit：在继承后端上增加当前未完成模板的周期多起点重拟合。其余六种策略、工具几何、接触通道、装配螺旋、固定夹持顺序、1 '
    'mm/5°标准及800高层动作预算沿用v3。第4节按统一IG_assembly '
    'pipeline详解实测扫掠、聚类、拟合、候选地图、探索信息、装配概率与逐步仲裁，并在对应步骤区分正式refit与其他开发配置。第5—7节保留本批正式实验数据及分析。v4入口只读复用既有实现，不增加独立运行辅助脚本。\n'
    '\n'
    '\n'
    '\n'
    '新运行入口为`simulate_assembly_3d_v4.py`，只读复用`simulate_assembly_3d_v3.py`与原几何模块。接触旋转、连续安全认证、自检和可恢复正式批次均已整合到此文件，两个辅助脚'
    '本已删除。原代码、原说明和原results均不改动。已知8类互补模板，凹凸对象位姿固定且未知；获得接触点时没有对象身份或同对象分组。环境为连续平板上的突起或挖出的孔。球、圆柱、圆锥及组合体以封闭凸多面体CSG表示，探针母'
    '头是外圆柱减去配合几何形成的真实壳体。\n'
    '\n'
    '非扫掠策略保持原来的无穿透首次接触；三种扫掠策略追加按接触布局选择的附近旋转。每次从板上安全起点沿固定姿态直线下降，首次碰到任意环境实体即停止，返回双方真实共同边界点。仅使用现有8种探针，不增加细触针，也不改变环境几何或'
    '定位容差。纯板面接触不进入对象匹配；探针已经进入板下后的真实孔口接触予以保留。\n'
    '\n'
    '## 2. 几何离散、连续碰撞和接触点\n'
    '\n'
    '`primitive_poly()`将圆柱/圆锥离散为16边棱柱/棱锥，球体为42顶点80面的二十面体细分。组合体使用凸基元并集；孔和平板用逐半空间裁剪做凸分解，母头也采用真实外壳减去全部配合基元。分解的内部面不作为额外'
    '观测边界。碰撞和拟合使用同一多面体模型；对理想连续曲面的逼近误差仍存在，不能把多面体精度宣称为精确CAD球面。\n'
    '\n'
    '`sat_sweep()`使用双方全部面法向以及全部边方向叉积构成完整分离轴集合。对每个凸体对，沿固定朝向平移的投影区间求出重叠时间区间；全环境最早进入时间决定停止位姿。这是连续检测，不会因终点穿过细小障碍或步长过大而漏'
    '检。这描述固定姿态直线接近；扫掠变体的接触后旋转另见第4.14节。\n'
    '\n'
    '停止后`common_boundary()`将双方顶点与边按对方全部半空间裁剪，求共同边界。只在几何共边/共面时才可能出现多个交集点，不利用宽距离门限把邻近或穿越曲面判作重合。接触容差2e-7 '
    'mm用于浮点运算；点再经工具与环境的CSG特征边界核对。普通首次接触通常一个点；严格重合时最多返回3个分散的真实交集代表点。此采样上限不等于声称重合接触集合只含3个数学点。\n'
    '\n'
    '本版接触坐标不加噪声。机器人实际停止位姿和blocked状态属于公开执行反馈。query_scene不返回真实对象ID或同对象分组；owners只留在独立审计通道，用于离线评价。工具是否已进入板下由实测停止位姿与已知工具'
    '顶点计算，不能把所有z=0点删除：孔口边缘也是几何真实边界。纯板面阻挡仍停止运动，工具不会被瞬移到板下。\n'
    '\n'
    '## 3. 形状、探针和动图表现\n'
    '\n'
    '![独立探针形状与母头壳体/内腔](results_v4/probe_geometry.png)\n'
    '\n'
    '各比例子目录分别保存环境几何图。实际运行的每种策略各有一个四视窗动图：A为环境真实轮廓及实际探针中心；B为实际夹持物体与本步新增精确接触点；C为累计接触点云；D为估计形状与匹配点云。C/D不画真实几何背景，B单独放大工具'
    '，新增点用红色星标。只为实际运行的方法生成回放和结果分析。\n'
    '\n'
    '## 4. `IG_assembly` 的统一 pipeline：从实测扫掠证据到探索／装配决策\n'
    '\n'
    '本节以一次高层动作的闭环为主线，完整说明 `information_gain_assembly` 与 `information_gain_assembly_sweep`。下文简称为 **IG-A** 和 '
    '**IG-A-S**。两者都在每一步比较继续 exploration 与立即 assembly；IG-A-S '
    '进一步让实际工具经过的自由空间参与簇关联、模板拟合、地图生成、探索评分和装配概率计算。旋转、退让、参考平面、夹持件切换和螺旋确认都在它们实际发生的步骤中说明。\n'
    '\n'
    '需要先分清两个版本层次：扫掠及接触附近旋转由 v3 后端继承；**v4 正式冻结配置 `refit` 的新增机制，是针对当前未完成模板的周期多起点重拟合**。v4 '
    '还实现了扩大范围、加密候选、自适应调度、方位扩展和接触预测修正，但这些属于其他开发配置，不能写成正式 `refit` 实验已经启用的机制。\n'
    '\n'
    '代码中的类名有运行时重绑定：v3 文件末端将 `AssemblyBelief`、`AssemblyPolicy` 分别指向 `SweptAssemblyBelief`、`SweptAssemblyPolicy`；v4 '
    '的 `ImprovedBelief`、`ImprovedPolicy` 继承的是这些最终绑定。`use_sweep` 决定是否实际启用扫掠分支，因此两种方法虽然继承同一套类，仍有不同的信息预测与证据处理路径。\n'
    '\n'
    '| pipeline 环节 | v4 入口与实际执行函数 |\n'
    '| --- | --- |\n'
    '| 初始化、配置、周期恢复 | `simulate_assembly_3d_v4.py`：`run_one()`、`ImprovedPolicy.__init__()`、`ImprovedBelief.recover_c'
    'andidates()` |\n'
    '| 实测自由证据、簇关联、自由约束拟合 | `simulate_assembly_3d_v3.py`：`query_scene_v3()`、`SweptAssemblyBelief.update()/groups()/f'
    'it_free()` |\n'
    '| 接触聚类、模板拟合、库存指派 | `simulate_assembly_3d.py`：`contact_groups()`、`fit_candidate()`、`Belief.update()` |\n'
    '| 探索位置、姿态、信息预测 | 原版 `Policy.next()/information()`；v3 '
    '`SweptAssemblyPolicy.exploration_candidate()/sweep_metrics()`；v4 配置分支 |\n'
    '| 装配候选、概率、动作仲裁 | v3 `AssemblyPolicy.attempts()/assembly_information()/next()` |\n'
    '| 实际执行、反馈、下一步 | v3 `explore_contact()`、`execute_assembly()`、`AssemblyBelief.accept_feedback()/condition()`、`ru'
    'n_one()` |\n'
    '\n'
    '```mermaid\n'
    'flowchart TD\n'
    '    A[初始化公开模板、库存角色和空信念] --> B[读取上一步实测观测与二值反馈]\n'
    '    B --> C[v4周期恢复旧候选；加入真实接触与自由证据]\n'
    '    C --> D[动态分簇；扫掠自由连通支持凹部碎片关联]\n'
    '    D --> E[接触等式与自由不等式拟合八模板]\n'
    '    E --> F[库存一对一指派；生成有限地图并按反馈赋权]\n'
    '    F --> G[全域覆盖或局部选簇；生成当前夹持件探索候选]\n'
    '    G --> H[预测可达停止与扫掠；计算探索效用 UE]\n'
    '    F --> I[提取当前件装配候选；生成有限螺旋]\n'
    '    I --> J[协方差积分与自由证据重加权；计算 p 与 IA]\n'
    '    J --> K[取最大 UA 并与 UE 比较]\n'
    '    H --> K\n'
    '    K --> L{UA 严格大于 UE}\n'
    '    L -->|是| M[执行螺旋；获取成功或失败]\n'
    '    L -->|否| N[连续下降；扫掠版执行安全旋转与重接触]\n'
    '    M --> O[成功固定执行位姿并换件；失败保存路径]\n'
    '    N --> B\n'
    '    O --> B\n'
    '```\n'
    '\n'
    '图从“已有观测怎样产生动作前信念”开始展开；实际 `run_one()` 的代码时序是先 `policy.next()`、再执行、最后 '
    '`belief.update()`。首次没有观测，直接以空地图生成覆盖动作；以后图中的证据吸收、分簇、拟合和建图发生在上一动作执行之后，供下一次决策使用。预测候选不会写入实测证据。\n'
    '\n'
    '### 4.1. 步骤1：固定已知条件、当前夹持件和信念变量\n'
    '\n'
    '参考平面为 $z=0$，公开工作范围为 $x\\in[0,120]$、$y\\in[0,80]$ mm。已知八个模板每类各一件及夹持库存的公母角色，目标位姿、对象身份和接触分组未知。模板编号为：0 圆柱、1 圆锥、2 '
    '球、3—7 为代码中的组合体；具体几何由 `TEMPLATES` 与 `POLY_TEMPLATES` 定义。\n'
    '\n'
    '以六维向量表示位姿：\n'
    '\n'
    '$$\n'
    '\\xi=(t_x,t_y,t_z,\\omega_x,\\omega_y,\\omega_z)^\\mathsf T,\n'
    '\\qquad T_\\xi(q)=R(\\omega)q+t.\n'
    '$$\n'
    '\n'
    '$\\omega$ 是 Rodrigues 旋转向量，单位 rad，不是三个独立欧拉角。记模板 $k$ 的多面体并集隐式场为 $f_k(q;\\xi)$，约定形状内部为负、表面为零、外部为正。对凹孔，$f_k\\le0$ '
    '表示空腔几何内部，而不是环境材料内部；这一点决定后续自由空间约束的符号。\n'
    '\n'
    '可把动作前的在线状态概括为\n'
    '\n'
    '$$\n'
    '\\mathcal B_t=\n'
    '\\left(P_t,Q_t,F_t,\\mathcal G_t,\\{e_{gk}\\},\n'
    '\\{(M_m,w_m)\\},\\mathcal D_t,\\mathcal H_t\\right),\n'
    '$$\n'
    '\n'
    '其中 $P_t$ 为实测无标签特征接触点，$Q_t$ 为有限空闲样本，$F_t$ 为永久扫掠自由中心集合，$\\mathcal G_t$ 为动态空间簇，$e_{gk}$ 为簇 $g$ 的模板 $k$ 拟合，$M_m$ '
    '为候选对象地图，$\\mathcal D_t$ 为已成功装配集合，$\\mathcal H_t$ 为动作与二值反馈历史。IG-A 不启用永久 $F_t$，但仍有 $Q_t$，因此它同样使用停止位姿的工具材料空闲约束。\n'
    '\n'
    '固定库存顺序为\n'
    '\n'
    '$$\n'
    '\\mathcal O=(s,s+1,\\ldots,7,0,\\ldots,s-1),\\qquad s=1,\n'
    '\\qquad k_t=\\operatorname{first}\\{k\\in\\mathcal O:k\\notin\\mathcal D_t\\}.\n'
    '$$\n'
    '\n'
    '默认从圆锥开始。`inventory[k]` 给出夹持件是否为母头；目标凸体 `male=True` 必须用母头，目标凹孔必须用公头，即 `female == '
    'male`。一次阶段内的探索、表面采样、信息预测、真实碰撞和装配均使用当前实际夹持件 $k_t$，只有成功反馈才换下一件。\n'
    '\n'
    'v4 的六组配置在不同步骤改变不同参数：\n'
    '\n'
    '| 配置 | 局部尺度上限 $e_{\\max}$/mm | 最大半径倍率 | 位置数 | 全域栅格/mm | 二维新颖度系数 | 附加开关 |\n'
    '| --- | --- | --- | --- | --- | --- | --- |\n'
    '| `baseline` | 7 | 1.25 | 18 | 4 | 0.5 | 沿用 v3 |\n'
    '| `range` | 10 | 1.6 | 24 | 3 | 0.5 | `orientations` |\n'
    '| `dense` | 6 | 1.25 | 24 | 2 | 0.9 | `orientations` |\n'
    '| `adaptive` | 9 | 1.5 | 18 | 3 | 0.5 | `orientations, adaptive` |\n'
    '| **`refit`，正式采用** | **7** | **1.25** | **18** | **4** | **0.5** | **`refit`** |\n'
    '| `combined` | 9 | 1.5 | 18 | 3 | 0.5 | `orientations, adaptive, refit, predictor` |\n'
    '\n'
    '`orientations=False` 不表示扫掠版没有大倾角姿态；它只表示没有启用 v4 的额外方位扩展。IG-A-S 仍保留继承自 v3 的三姿态比较。旋转执行配置另固定为 '
    '`balanced`：目标角16°、4分支、退让0.35 mm。\n'
    '\n'
    '### 4.2. 步骤2：在吸收本次新观测之前，按 v4 条件恢复旧拟合候选\n'
    '\n'
    '对应 `ImprovedBelief.update()` 的第一行 `recover_candidates()`。这是 v4 正式 `refit` '
    '最关键的改进。原后端主要在簇新增至少8点时重新尝试多盆地初始化；如果接触长期重复，旧候选可能一直停留在错误的高度或倾斜盆地。v4 允许在没有新接触点时按时间重新启动。\n'
    '\n'
    '该调用发生在父类加入本次观测、更新 `free_mask`、重新分簇和递增 `steps` **之前**，因此使用上一轮已有点、旧轨迹、旧自由证据和截至此时已收到的装配反馈。装配反馈在 '
    '`belief.update()` 前已写入，故可能已经可见；本次探索新增扫掠点尚不可见。\n'
    '\n'
    '只对策略上次设置的当前模板 $k$ 恢复；若 $k=\\mathrm{None}$、已经完成或没有启用 `refit`，立即返回。成功装配后旧 $k$ 已在 `completed`，这一轮恢复会跳过它；下一次 '
    '`policy.next()` 再把新夹持件写到 `belief.current_kind`。\n'
    '\n'
    '对每条旧轨迹 $g$，触发条件为\n'
    '\n'
    '$$\n'
    'n_g\\ge8,\\qquad\n'
    '\\mathrm{steps}-\\mathrm{restart\\_steps}[\\kappa(g,k)]\\ge48,\n'
    '\\qquad\n'
    '\\kappa(g,k)=\\left(k,\\operatorname{round}(c_{g,xy}/6)\\right).\n'
    '$$\n'
    '\n'
    '键使用6 mm量化中心及模板编号，并非永久对象ID；未记录的上次步数默认为0。`steps` '
    '随每次高层更新增加，探索和装配都推进，因此“48步”不是“48次新增接触”或“48次探索”。恢复发生在步数递增前，所以从零开始计数且条件一直满足时，首次恢复出现在第49次 `update()` '
    '开头。条件通过后，记录重启时刻并增加 `refit_count`。\n'
    '\n'
    '每次保留旧候选，调用一次无初值拟合，再调用四次扰动初值拟合。无初值调用内部仍执行原拟合器的多深度、多偏航初始化，因此“五次调用”不等于“五次最小二乘迭代”。四个扰动以旧位姿 $\\xi^{old}$ 为中心：\n'
    '\n'
    '$$\n'
    '\\begin{aligned}\n'
    '\\phi_i&=(4p+i)\\,2.399963,\\qquad\n'
    'p=(\\mathrm{refit\\_count}-1)\\bmod4,\\quad i=0,1,2,3,\\\\\n'
    "t'_{xy}&=t^{old}_{xy}+2(\\cos\\phi_i,\\sin\\phi_i),\\\\\n"
    "t'_z&=t^{old}_z+[-2,2,-1,1]_i,\\\\\n"
    "R'&=\\operatorname{Exp}\\!\\left([0.45\\cos\\phi_i,\\,0.45\\sin\\phi_i,\\,(i-1.5)0.4]\\right)R^{old}.\n"
    '\\end{aligned}\n'
    '$$\n'
    '\n'
    '平面扰动半径为2 mm，高度扰动单位 mm；旋转通过矩阵／旋转复合后转回旋转向量，不是直接把角度加到旧向量。每个精确优化的 `nfev=100`；无初值调用的平滑初始化另有自己的评估预算。\n'
    '\n'
    '非扫掠版使用原 `_FIT_CANDIDATE`；扫掠版使用 `fit_free`，将旧实测自由中心纳入约束。候选选择还考虑最近32条失败反馈：\n'
    '\n'
    '$$\n'
    '\\mathcal J_{restart}(e)=\\mathrm{score}(e)+4\n'
    '\\sum_{(a,b)\\in\\mathcal H^{32}}\n'
    '\\mathbf1\\{b=0,\\ k_a=k_e,\\ \\mathrm{spiral\\_hit}(a,e)\\ne\\varnothing\\}.\n'
    '$$\n'
    '\n'
    '如果某个拟合声称先前已经完整失败的螺旋本应成功，就增加4的矛盾代价。代码将旧候选也放入同一次比较，选择最小值；平分时列表先出现的旧候选保留。替换后设置 `points`、`restart_count`，并把旧轨迹 '
    '`empty_count=-1`，使普通更新不能仅凭样本计数相同而跳过后续拟合。\n'
    '\n'
    '这个机制提供的是“在现有实测证据下重新寻找更好的局部解”，随后经普通拟合和全局指派影响地图与动作。每个簇、模板最终仍只保留一个拟合位姿，并未保存全部重启盆地作为多模态位姿后验。普通更新也可能继续热启动或重新选择，所以重启'
    '后的较小分数并不保证最后输出的真实位姿误差更小。\n'
    '\n'
    '### 4.3. 步骤3：将已执行路径变成接触证据与自由证据\n'
    '\n'
    '本步骤处理真实执行产生的 `observation`。探索和装配的观测内容不同：探索提供严格共同边界上的无标签特征点、`executed_pose` 和 '
    '`blocked`；装配只提供成功／失败及机器人自己执行过的指令路径，随后传给 `Belief.update()` 的点集为空，也不附探索 `command`，因此不会凭装配路径生成接触点或空闲样本。\n'
    '\n'
    '对探索，先区分三个集合，避免把“没有碰到”混写成一种地图：\n'
    '\n'
    '$$\n'
    '\\begin{aligned}\n'
    'P_{t+1}&=\\operatorname{VoxelUnique}_{0.25,\\,2000}\n'
    '\\big(P_t\\cup P^{meas}\\big),\\\\\n'
    'Q_{t+1}&=\\operatorname{VoxelUnique}_{0.6,\\,18000}\n'
    '\\big(Q_t\\cup Q^{endpoint}\\cup Q^{micro}\\cup Q^{sweep,new}\\big),\\\\\n'
    'F_{t+1}&=F_t\\cup S^{executed} \\quad\\text{（仅启用扫掠时）}.\n'
    '\\end{aligned}\n'
    '$$\n'
    '\n'
    '$P$ 的单位为真实接触坐标；$Q$ 是受总量上限约束的实测工具材料样本；$F$ 是固定网格上永久保留的自由中心，不受 $Q$ 的18000点上限影响。`VoxelUnique` '
    '在每个指定尺寸格中保留一个输入点，超限后按索引均匀裁减。\n'
    '\n'
    '`free_samples()` 对已知工具每个真实材料凸片采集顶点、三角面重心和内部平均点，变换到实际停止位姿，以0.6 '
    'mm去重，单次最多240点。因为工具材料在无穿透执行中实际占据过这些位置，这些位置不能处于环境材料内部。IG-A 也使用这类证据；IG-A-S '
    '额外累积各微动作终点的同类样本及路径扫掠中心。母头只取真实壳体，不能把壳体内腔当成实体材料填入证据。\n'
    '\n'
    'IG-A-S 的永久网格由以下中心构成：\n'
    '\n'
    '$$\n'
    'q_{ijk}=o+2(i+\\tfrac12,j+\\tfrac12,k+\\tfrac12),\\qquad\n'
    'o=(0,0,-18),\\quad\n'
    '(i,j,k)\\in[0,59]\\times[0,39]\\times[0,23].\n'
    '$$\n'
    '\n'
    '共 $60\\times40\\times24=57600$ 个中心，覆盖 $z\\in[-18,30]$ mm。布尔载荷约56.25 KiB；中心坐标以三列 float64 存储约1350 '
    'KiB。一个中心自由只说明这个点被工具材料内侧扫过，不能推出边长2 mm的整个立方体自由。中心数乘 $2^3=8$ mm³只是体积代理。\n'
    '\n'
    '对一个已变换到起点的材料凸片\n'
    '\n'
    '$$\n'
    'K=\\{x:n_j^\\mathsf T x\\le b_j,\\ \\forall j\\},\n'
    '$$\n'
    '\n'
    '固定姿态平移 $v=t_{end}-t_{start}$ 时，中心 $q$ 被内缩后的材料连续扫过，当且仅当\n'
    '\n'
    '$$\n'
    '\\exists\\tau\\in[0,1],\\quad\n'
    'n_j^\\mathsf T(q-\\tau v)\\le b_j-\\epsilon,\\ \\forall j,\n'
    '\\qquad \\epsilon=0.03\\ \\mathrm{mm}.\n'
    '$$\n'
    '\n'
    '令 $r_j=n_j^\\mathsf Tq-b_j+\\epsilon$、$s_j=n_j^\\mathsf Tv$，每个面给出时间限制：\n'
    '\n'
    '$$\n'
    '\\begin{cases}\n'
    '\\tau\\ge r_j/s_j,&s_j>0,\\\\\n'
    '\\tau\\le r_j/s_j,&s_j<0,\\\\\n'
    'r_j\\le0,&s_j=0.\n'
    '\\end{cases}\n'
    '\\qquad\n'
    '\\tau_{enter}=\\max\\!\\left(0,\\max_{s_j>0}r_j/s_j\\right),\\quad\n'
    '\\tau_{leave}=\\min\\!\\left(1,\\min_{s_j<0}r_j/s_j\\right).\n'
    '$$\n'
    '\n'
    '所有静止方向限制成立且 $\\tau_{enter}\\le\\tau_{leave}$ 即保留中心，再对工具各真实材料凸片取并集。代码把 $|s_j|<10^{-12}$ '
    '当作静止方向。包围盒只缩小待查中心范围；平移扫掠本身按上述时间区间解析计算，没有按时间间隔采样。\n'
    '\n'
    '真正写入 $F$ 的路径包括安全起点到实测首次停止的下降、实际退让、旋转后短程下降，以及已认证旋转弧上的姿态材料内部中心。旋转弧采用不超过1°的姿态间隔，对每个姿态调用零平移 '
    '`swept_voxels(pose,pose)`，因此是连续旋转扫掠的子集；不会把两姿态中心连线当作材料轨迹。旋转路径如何保证安全，在执行步骤4.14说明。\n'
    '\n'
    '![实测平移路径与停止材料区域的自由中心示意](results_v4/swept_geometry.png)\n'
    '\n'
    '图中路径新增中心与停止位姿材料内部中心来自公开工具几何示意；它用于解释证据来源，不是额外实验结果。预测地图生成的中心集合只用于候选评分，绝不会提前加入 $F$。\n'
    '\n'
    '在 `SweptAssemblyBelief.update()` 内，新扫掠中心先写入永久布尔网格和有限 $Q$；只要新中心落到某条旧轨迹13 mm平面邻域，就将该轨迹 '
    '`empty_count=-1`。即使裁减后自由样本数量恰好不变，新增证据也能使拟合缓存失效。然后才调用父类更新接触点、重新分簇并拟合。\n'
    '\n'
    '### 4.4. 步骤4：用实测接触建立空间簇，再以自由连通支持凹部碎片关联\n'
    '\n'
    '聚类输入只有 $P_t$ 与实测 $F_t$，没有真实对象ID。首先执行原 `contact_groups()`：按 $z>10^{-5}$ 与其余点分两组，分别建立 **XY投影距离不超过4 mm** '
    '的近邻图并求连通分量。孔口 $z=0$ 与孔内深处点按平面位置关联，不会仅因高度差被拆开。\n'
    '\n'
    '对同一凹凸角色的两个分量，若\n'
    '\n'
    '$$\n'
    '\\|\\bar p_{g,xy}-\\bar p_{h,xy}\\|<11\\ \\mathrm{mm},\\qquad\n'
    '\\max\\!\\left(\\operatorname{ptp}_{x,y}(P_g\\cup P_h)\\right)<21\\ \\mathrm{mm},\n'
    '$$\n'
    '\n'
    '则合并并重新检查，直到不能继续合并。对点数超过10且最大平面跨度大于22 '
    'mm的簇，再沿最大跨度方向取两个极端点初始化，迭代12次双中心划分，拆成两个非空子簇。这是受模板尺度约束的动态几何聚类，不是给每个真实对象预先分好组。\n'
    '\n'
    'IG-A-S 在此基础上增加一层由自由证据支持的关联。把永久 `free_mask` 重塑成 $60\\times40\\times24$ 的布尔数组，只保留 $z<0$ 的前9层，使用 '
    '`scipy.ndimage.label()` 默认三维六邻接结构，得到自由中心连通标签 $L(q)$。板上高空自由中心不参与这一步，避免把所有孔通过板上自由空间连成一个支持集合。\n'
    '\n'
    '对凹部簇 $g$，定义其支持标签：\n'
    '\n'
    '$$\n'
    '\\mathcal C_g=\n'
    '\\left\\{L(q)\\ne0:\n'
    'q\\in F_t,\\ q_z<0,\\\n'
    '\\|q_{xy}-\\bar p_{g,xy}\\|<13,\\\n'
    '\\min_{p\\in P_g}\\|q-p\\|<3.5\\right\\}.\n'
    '$$\n'
    '\n'
    '最后一项为三维最近距离，13 mm邻域则是二维平面距离。对凸部簇令 $\\mathcal C_g=\\varnothing$。若\n'
    '\n'
    '$$\n'
    '\\mathcal C_g\\cap\\mathcal C_h\\ne\\varnothing,\n'
    '\\qquad\n'
    '\\max\\!\\left(\\operatorname{ptp}_{x,y}(P_g\\cup P_h)\\right)<21,\n'
    '$$\n'
    '\n'
    '就允许合并两个凹部碎片，并合并它们的支持集合。\n'
    '\n'
    '例如，同一孔的两侧孔口和底部接触在初始点云中相距较远，普通点邻接可能无法连接；工具先后进入这些位置后，板下实测自由中心可能形成同一离散连通分量，给碎片属于同一空腔提供支持。合并之后接触点联合约束同一个模板，通常更有利于估'
    '计孔的中心、深度和倾斜，并减少多个碎片争抢库存模板的情况。\n'
    '\n'
    '这就是扫掠促进聚类的直接机制。其余作用来自旋转重接触增加真实点，再经拟合和全局指派改善模板解释。自由点本身不伪装成表面接触点。六邻接中心连通也不严格证明中心之间整个连续空间自由；没有连通支持不能反证两个碎片属于不同对象。'
    '\n'
    '\n'
    '所有非空簇继续参与动作调度；只有至少5点的簇进入模板拟合，最多选点数较多的12簇。簇数可能少于或多于8，不能把“已有8簇”理解为“真实8对象均已发现且定位”。\n'
    '\n'
    '### 4.5. 步骤5：联合接触等式与自由不等式，拟合每簇的八个模板\n'
    '\n'
    '对簇 $g$ 和每个模板 $k$，首先取簇中心13 mm平面邻域的空闲证据。凸体只用 $q_z>10^{-4}$，凹孔只用 $q_z<-10^{-4}$，避免把不同材料语义混在一起。设拟合实际使用的接触点数为 '
    '$n$、自由点数为 $r$，各不超过120；自由不等式为\n'
    '\n'
    '$$\n'
    '\\begin{array}{lll}\n'
    '\\text{凸体：}&f_k(q;\\xi)\\ge0,&\\text{环境凸体不得占用已实测自由点},\\\\\n'
    '\\text{凹孔：}&f_k(q;\\xi)\\le0,&\\text{对应板下工具材料应位于空腔内}.\n'
    '\\end{array}\n'
    '$$\n'
    '\n'
    '原拟合器实际残差写成\n'
    '\n'
    '$$\n'
    'v(q;\\xi)=\n'
    '\\begin{cases}\n'
    '\\min(f_k(q;\\xi),0),&\\mathrm{male}=1,\\\\\n'
    '\\max(f_k(q;\\xi),0),&\\mathrm{male}=0,\n'
    '\\end{cases}\n'
    '\\qquad\n'
    '\\mathbf r(\\xi)=\n'
    '\\begin{bmatrix}\n'
    '\\{f_k(p_i;\\xi)\\}_{i=1}^n\\\\\n'
    '2\\sqrt{n/r}\\,\\{v(q_j;\\xi)\\}_{j=1}^r\n'
    '\\end{bmatrix}.\n'
    '$$\n'
    '\n'
    '无自由点时省略第二块。`least_squares` 最小化 $\\tfrac12\\|\\mathbf r\\|^2$，其候选报告值为\n'
    '\n'
    '$$\n'
    '\\mathrm{cost}_{gk}=\\frac{\\|\\mathbf r(\\hat\\xi_{gk})\\|^2}{n+r},\n'
    '\\qquad\n'
    '\\mathrm{surface\\_cost}_{gk}=\\frac1n\\sum_i f_k(p_i;\\hat\\xi_{gk})^2,\n'
    '\\qquad\n'
    '\\mathrm{score}_{gk}=\\mathrm{cost}_{gk}/0.01.\n'
    '$$\n'
    '\n'
    '自由残差的 $2\\sqrt{n/r}$ 系数防止单纯因为自由点很多而压倒接触等式；但代码报告的 `cost` 分母确实是拼接残差长度，不能把它直接写成“接触均方误差加4倍自由均方误差”。\n'
    '\n'
    '首次无初值拟合先用平滑解析场寻找盆地：从接触最高点减模板最高点、接触最低点减模板最低点、接触均值高度构造深度初值；少于8点时只取前两种。简单体用4个偏航初值，组合体用12个；圆锥额外加入四种正负倾斜。每个平滑启动最多24'
    '次函数评估，以精确多面体残差排序并保留最多6个相互分离的启动，再用与碰撞一致的 `poly_field` 优化。平移约束在 $[0,120]\\times[0,80]\\times[-18,18]$，旋转向量每分量在 '
    '$[-6.3,6.3]$。\n'
    '\n'
    '新簇常规精确拟合预算为70次；与旧中心距离小于8 mm的轨迹可热启动，预算85次。若该簇自上次重启新增至少8点且热启动 `cost>10^{-10}`，再尝试一次无初值重启，按 `cost` '
    '留优。点数、自由样本数和中心都未变化时可复用旧候选；步骤4.2及4.3中的缓存失效设置就是为了让 v4 重启和新扫掠证据不会被这一捷径忽略。\n'
    '\n'
    'IG-A-S 的 `fit_free()` 在原优化外再处理更充分的自由证据。`local_free()` 汇集对应角色半空间、中心13 mm内、$|z|\\le15$ mm的永久中心，与传入的同类空闲样本合并，以0.6 '
    'mm去重后最多2400点。传入空闲样本已由调用者作局部筛选；这里不是额外构造未知区域的自由标签。\n'
    '\n'
    '若局部自由样本超过120点，优化时选择80个均匀索引样本与40个高优先级样本的并集。无初值时按 $-|z|$ 优先靠近参考平面；有初值时按凸体的 $-f_k$ 或凹孔的 $f_k$ '
    '选最可能违约的点。两组索引可能重合，故实际数量可以少于120。\n'
    '\n'
    '拟合后在全部局部池 $Q_g^{local}$ 上计算非负违约\n'
    '\n'
    '$$\n'
    '\\delta(q;\\xi)=\n'
    '\\begin{cases}\n'
    '\\max(-f_k(q;\\xi),0),&\\mathrm{male}=1,\\\\\n'
    '\\max(f_k(q;\\xi),0),&\\mathrm{male}=0.\n'
    '\\end{cases}\n'
    '$$\n'
    '\n'
    '若样本数超过120且最大违约大于0.08 mm，按当前位姿重新选活跃违约点，再优化一次。然后计算\n'
    '\n'
    '$$\n'
    '\\mathrm{free\\_cost}_{gk}=\\frac1{|Q_g^{local}|}\n'
    '\\sum_{q\\in Q_g^{local}}\\delta(q;\\hat\\xi_{gk})^2,\n'
    '\\qquad\n'
    '\\mathrm{score}_{gk}\\leftarrow\n'
    '\\frac{\\mathrm{cost}_{gk}}{0.01}+\\frac{\\mathrm{free\\_cost}_{gk}}{0.01}.\n'
    '$$\n'
    '\n'
    '**附加自由惩罚写入 `score`，没有直接加到 `cost`。** 因而它直接改变后续库存指派、地图权重和 v4 重启选优；装配可靠性折减中的 `cost` 仍是原残差定义，另有步骤4.12的自由证据重加权。\n'
    '\n'
    '局部协方差来自最终优化残差雅可比 $J_r$：\n'
    '\n'
    '$$\n'
    '\\Lambda_{gk}=\\frac{J_r^\\mathsf TJ_r}{0.08^2}\n'
    '+\\operatorname{diag}(0.002,0.002,0.002,0.008,0.008,0.008),\n'
    '\\qquad\n'
    '\\Sigma_{gk}=\\Lambda_{gk}^{-1},\n'
    '\\qquad\n'
    '\\mathrm{rank}_{gk}=\\#\\{\\lambda(J_r^\\mathsf TJ_r)>0.03\\}.\n'
    '$$\n'
    '\n'
    '0.08 mm是工程残差尺度，本批真实接触坐标未加噪声。协方差只近似当前局部盆地的曲率，不能代表错误模板或多个相似盆地的完整不确定性。\n'
    '\n'
    '### 4.6. 步骤6：以库存一对一指派构造候选 map，并利用已获反馈条件化\n'
    '\n'
    '这里有两种含义不同的“map”：永久 `free_mask` 是实测自由中心记忆；`belief.maps` 则是 **当前已观测对象簇的模板指派与位姿解释集合**。IG 中的地图权重和 assembly '
    '成功概率使用后者。后者通过步骤4.4—4.5吸收前者的约束。\n'
    '\n'
    '设可拟合轨迹数为 $G\\le12$。建立 $G\\times(8+G)$ 指派矩阵：\n'
    '\n'
    '$$\n'
    'A_{gk}=\\mathrm{score}_{gk},\\quad k=0,\\ldots,7,\n'
    '\\qquad\n'
    'A_{g,8+j}=5,\\quad j=0,\\ldots,G-1.\n'
    '$$\n'
    '\n'
    '前8列为真实模板，每类最多分配一次；后 $G$ 列为拒绝列，允许碎片或高残差簇暂时不解释。求解\n'
    '\n'
    '$$\n'
    '\\pi_m=\\arg\\min_{\\pi\\ \\mathrm{injective}}\n'
    '\\sum_g\\big(A_{g,\\pi(g)}+\\eta^{(m)}_{g,\\pi(g)}\\big),\n'
    '\\quad\n'
    '\\eta^{(0)}=0,\\quad\n'
    '\\eta^{(m)}=0.6\\,\\mathrm{Gumbel},\\ m=1,\\ldots,5.\n'
    '$$\n'
    '\n'
    '`linear_sum_assignment()` 生成一张未扰动最优地图加五张扰动地图，随机源为 `RandomState(870+steps)`。对分配到真实模板列的轨迹，地图项包括 `kind, male, '
    'pose, covariance, cost, score, points, track`；拒绝列只贡献分数，不产生对象项。\n'
    '\n'
    '地图评价使用 **未加随机扰动的** 原始代价：\n'
    '\n'
    '$$\n'
    'C_m=\\sum_g A_{g,\\pi_m(g)},\\qquad\n'
    'w_m=\\frac{e^{-C_m}}{\\sum_{j=0}^{5}e^{-C_j}}.\n'
    '$$\n'
    '\n'
    'Gumbel仅用于生成替代指派，不能把被扰动的数值当作观测负对数似然。地图可能重复，代码没有去重，重复地图仍占一份权重。各地图共享当前同一组空间簇，且每个簇模板只有一个局部拟合；它们没有各自独立重采样聚类，也没有给尚未发'
    '现对象生成完整位姿。因此这是一组有限工程假设，不是全场景的严格贝叶斯后验。\n'
    '\n'
    '有装配反馈后，`AssemblyBelief.condition()` 在相同框架下重新指派。对于已完成模板 $k$，其列设为 $10^6$，防止它抢占剩余簇。将已成功执行位姿对应模板与每簇真实点比较，若最小平均 '
    '$|f_k|<0.3$ mm，就把该簇关联为已完成对象，并把该行全部真实模板列设为 $10^6$。最后把 `completed` 中对象追加到每张地图；已成功对象仍在环境内。\n'
    '\n'
    '对最近32条、其模板尚未完成的二值反馈 $(a_\\ell,b_\\ell)$，令\n'
    '\n'
    '$$\n'
    '\\hat b_\\ell(M_m)=\\mathbf1\\left\\{\n'
    '\\exists e\\in M_m:\\mathrm{spiral\\_hit}\n'
    '(a_\\ell,e,\\mathrm{executed\\_path}_\\ell)\\ne\\varnothing\\right\\},\n'
    '$$\n'
    '\n'
    '则反馈条件化分数为\n'
    '\n'
    '$$\n'
    "C'_m=\\sum_g A_{g,\\pi_m(g)}+\n"
    '4\\sum_{\\ell\\in\\mathcal H^{32},\\ k_\\ell\\notin\\mathcal D_t}\n'
    '\\mathbf1\\{\\hat b_\\ell(M_m)\\ne b_\\ell\\},\n'
    '\\qquad\n'
    "w'_m=\\frac{e^{-C'_m}}{\\sum_j e^{-C'_j}}.\n"
    '$$\n'
    '\n'
    '一次不一致使相对权重乘 $e^{-4}$，属于软惩罚。对失败记录，实际执行路径为完整有限螺旋，所以约束的是整条搜索都未成功；不是只排除名义中心。成功对象改以已执行成功位姿固定，历史失败不再持续惩罚已完成模板。\n'
    '\n'
    '尚无装配反馈时 `estimates` 使用首张未扰动最优图；有反馈后使用权重最大图的 `items`。**此选择不把 `maps` 列表按权重重排**，后续探索中的 `maps[:3]` '
    '仍指生成顺序前三张。`labels` 将MAP中模板编号写回所属接触点，未解释点保持−1。\n'
    '\n'
    '由此可以逐项追踪扫掠到地图的路径：\n'
    '\n'
    '$$\n'
    'S^{executed}\\rightarrow F_t\n'
    '\\rightarrow\\begin{cases}\n'
    '\\text{凹部碎片合并}\\rightarrow\\mathcal G_t,\\\\\n'
    '\\text{自由约束及活跃点选择}\\rightarrow\\hat\\xi_{gk},\\Sigma_{gk},\\mathrm{score}_{gk}\n'
    '\\end{cases}\n'
    '\\rightarrow A\\rightarrow\\pi_m\\rightarrow(M_m,w_m).\n'
    '$$\n'
    '\n'
    '所以即使一个动作的最终评分没有额外显式“聚类奖励”，扫掠仍可通过更连贯的簇和更受约束的候选，改变地图歧义及后续信息预测。\n'
    '\n'
    '### 4.7. 步骤7：用当前信念调度全域发现或局部补采样\n'
    '\n'
    '此时进入下一次 `policy.next(step)`。`step == action_steps`，探索和装配都共享该高层动作时钟。代码先调用 `attempts()` '
    '提取装配候选，再生成探索候选，最后进行同一步仲裁；本节先展开探索分支，候选提取的具体规则见步骤4.11。\n'
    '\n'
    '默认公开覆盖栅格为\n'
    '\n'
    '$$\n'
    '\\mathcal X=\\{2,6,\\ldots,118\\}\\times\\{2,6,\\ldots,78\\},\\quad |\\mathcal X|=600.\n'
    '$$\n'
    '\n'
    '对历史宏动作名义平面目标 $h_i$，定义\n'
    '\n'
    '$$\n'
    'd(x)=\\min_i\\|x-h_i\\|,\\qquad\n'
    'u(x)=d(x)\\prod_{g:\\|x-\\bar p_{g,xy}\\|<11}0.05.\n'
    '$$\n'
    '\n'
    '没有历史时 $d(x)=50$。每个已知簇邻域都乘0.05，所以多簇邻域重叠可叠乘。覆盖点取 $\\arg\\max_xu(x)$，平分时选栅格顺序第一项。历史包含已执行探索和装配，装配用名义 `target_xy` '
    '计一个访问，不把螺旋内部样本当成新增覆盖位置。\n'
    '\n'
    '以下任一条件触发全域覆盖：没有簇；簇数不足8且 `action_steps % 3 == 0`；簇数不足8且所有簇11 mm邻域历史访问数均不少于40。全域不是先计算所有栅格IG再取最优，而是覆盖调度。IG-A-S '
    '在选定覆盖位置后仍会比较三个工具姿态的预计新自由收益。\n'
    '\n'
    '否则给每个簇计算局部优先级。令 $n_g$ 为去重点数，$v_g$ 为其均值11 mm邻域的历史访问数：\n'
    '\n'
    '$$\n'
    'P_g^0=\\frac{40}{n_g+2}+\\frac2{\\sqrt{v_g+1}}+2.\n'
    '$$\n'
    '\n'
    '若最近拟合轨迹与簇中心距离小于8 mm，且该轨迹存在MAP估计 $e$，计算\n'
    '\n'
    '$$\n'
    'V_e=\\operatorname{tr}(\\Sigma_{tt,e})+20\\Omega_e,\n'
    '\\qquad\n'
    'P_g=P_g^0+\\min(2,V_e)-2+\\min(2,20\\,\\mathrm{cost}_e).\n'
    '$$\n'
    '\n'
    '其中 $\\Omega_e=\\mathrm{orientation\\_variance}(e)$ 只计可观测方向：球为0；组合体为旋转向量协方差迹；圆柱／圆锥将旋转协方差通过轴方向 $R(\\omega)e_z$ '
    '的数值雅可比投影后取迹。已 `confirmed` 且至少18点的簇再乘0.04，保留少量复查机会。\n'
    '\n'
    '选 $g^*=\\arg\\max_gP_g$ 后，仅围绕这一簇生成局部候选。因而少点簇有优先补采样机会，但策略不是在所有对象和完整连续动作空间共同优化IG。\n'
    '\n'
    'v4 的 `adaptive`／`combined` 在本步骤作以下修改，正式 `refit` 不启用：换件后重置阶段，历史只看本阶段最近120个动作；基础优先级先除以 $\\sqrt{1+l_g/8}$，其中 '
    '$l_g$ 为阶段局部调度次数；已装配对象乘0.005，已确认且至少18点的未装配对象乘0.3，再给当前夹持模板加1的优先级。\n'
    '\n'
    '若连续48个高层动作没有使去重接触总数或已完成件数增加，判为停滞；每两个动作加强一次覆盖，并把覆盖中的已知邻域抑制从0.05放宽为0.25。若装配仲裁最终否决探索，v4 恢复候选生成期间临时增加的 '
    '`local_counts/global_actions/recovery_actions`，不把未执行探索当成实际访问。这个停滞定义只检查计数变化，不证明接触的几何信息是否增加。\n'
    '\n'
    '### 4.8. 步骤8：生成位置、当前工具姿态与支撑点补偿后的探索命令\n'
    '\n'
    '对所选簇，平面中心不是偏在某侧的接触均值，而是点云XY包围盒中点：\n'
    '\n'
    '$$\n'
    'c_{xy}=\\tfrac12(\\min P_{g,xy}+\\max P_{g,xy}),\\qquad\n'
    'e_g=\\operatorname{clip}\\!\\left(\\tfrac12\\max\\operatorname{ptp}_{x,y}(P_g)+1,\\,2.5,\\,7\\right).\n'
    '$$\n'
    '\n'
    '以这个中心重新统计11 mm邻域访问数 $v$，正式配置生成18个位置：\n'
    '\n'
    '$$\n'
    '\\theta_j=(v+j)\\,2.399963,\\quad\n'
    '\\rho_j=e_g[0,0.25,0.5,0.75,1,1.25]_{(v+j)\\bmod6},\n'
    '\\quad\n'
    'x_j=\\operatorname{clip}\\big(c_{xy}+\\rho_j(\\cos\\theta_j,\\sin\\theta_j),\\,[1,1],[119,79]\\big).\n'
    '$$\n'
    '\n'
    '黄金角轮换包含中心、小半径和外围位置，最大半径为 $1.25\\times7=8.75$ mm。位置新颖度为\n'
    '\n'
    '$$\n'
    'N_{xy}(x_j)=\\operatorname{clip}\\left(\\frac{\\min_i\\|x_j-h_i\\|}{2},0,1\\right),\n'
    '$$\n'
    '\n'
    '没有历史时取1。它衡量的是名义目标位置是否重复，不等于预期新增接触点数。\n'
    '\n'
    'IG-A 为第 $j$ 个位置绑定一个 `direction=(v+j)%5`，取\n'
    '\n'
    '$$\n'
    '\\tau=[0,0.18,-0.18,0.32,-0.32]_{direction},\\qquad\n'
    '\\omega=(\\tau,0.12\\sin(2.399963\\,direction),0).\n'
    '$$\n'
    '\n'
    '圆锥公头再给 $\\omega_x$ 加 $\\pi$，保持尖端向下。并不是对18个位置各自穷举5种倾角。\n'
    '\n'
    'IG-A-S 对每个位置比较：上述原姿态、`oriented_command(point,1+(v+j)%8)`、`oriented_command(point,10+(v+j)%8)`。后两种使用倾角族\n'
    '\n'
    '$$\n'
    '\\beta=[0,0.3,-0.3,0.6,-0.6,0.9,-0.9,1.2,-1.2]_{o\\bmod9},\n'
    '\\qquad\n'
    'R_o=R_z(\\lfloor o/9\\rfloor\\pi/2)R_x(\\beta)R_{held,0}.\n'
    '$$\n'
    '\n'
    '其中 $R_{held,0}$ 为当前工具中性姿态，含圆锥公头朝下变换。后两种姿态分别处于0和90°方位。每个位置先按步骤4.10的 $\\widetilde I_{sweep}+0.1G^{S}_{pose}$ '
    '选出一种姿态，再进入18个位置的完整评分；覆盖分支三个姿态则只比较 $\\widetilde I_{sweep}$。这是一层分阶段筛选，不能写成对所有54个姿态位置组合统一按完整分数取最优。\n'
    '\n'
    '为保证 $x_j$ 始终表示实际工具最低支撑集合的平面目标，取真实材料凸片全部顶点，经姿态旋转后找最低高度及其 $10^{-6}$ mm范围内顶点均值 $s(R)$：\n'
    '\n'
    '$$\n'
    't_{xy}=x_j-s_{xy}(R),\\qquad t_z=-12\\ \\mathrm{mm}.\n'
    '$$\n'
    '\n'
    '圆锥对应尖端；平端和母头对应最低支撑集合均值。中心终点−12 mm只是期望终点，真正执行从其上方70 mm，即中心 $z=58$ '
    'mm开始下降，首次碰撞就停，不保证达到终点。目标XY裁剪也不保证整个倾斜工具包围盒位于公开平面范围内。\n'
    '\n'
    'v4 的 `range/dense/adaptive/combined` 将 $e_{\\max}$、位置数、栅格、新颖度系数替换为步骤4.1表中配置，半径六档一般式为\n'
    '\n'
    '$$\n'
    '\\rho_j=e_g\\frac{(s+j)\\bmod6}{5}\\,\\alpha,\n'
    '$$\n'
    '\n'
    '$\\alpha$ 为最大半径倍率，非自适应 $s=v$，自适应分支用阶段局部计数。`orientations=True` 时再以 $(serial//8\\bmod4)\\pi/4$ '
    '轮换附加方位，并重新补偿支撑点。非扫掠开发分支按序号轮换姿态，扫掠开发分支仍按预测扫掠收益筛选。扩大半径只改变候选搜索范围，没有改变真实场景或装配容差。\n'
    '\n'
    '### 4.9. 步骤9：在有限地图上预测探索的可达停止与预计扫掠前缀\n'
    '\n'
    '预测首先使用 `probe_samples()`，从真实工具CSG外边界构造样本：材料凸片顶点、边的1/4、1/2、3/4位置、三角面重心，剔除内部分片边界，以0.3 mm去重后最多2000点，再按索引取最多80点，按 '
    '`(kind,female)` 缓存。它是预测用表面采样，真实碰撞使用完整凸几何。\n'
    '\n'
    '在正确的负值代表材料的约定下，背景板应取\n'
    '\n'
    '$$\n'
    'F_0(q)=q_z,\\qquad\n'
    'F(q)\\leftarrow\n'
    '\\begin{cases}\n'
    '\\min\\big(F(q),\\max(f_k(q;\\xi),-q_z)\\big),&\\text{加入板上凸体},\\\\\n'
    '\\max\\big(F(q),-f_k(q;\\xi)\\big),&\\text{从板中减去空腔}.\n'
    '\\end{cases}\n'
    '$$\n'
    '\n'
    'IG-A-S 的 `sweep_metrics()` 使用这一正确符号。**正式 `refit` 的 IG-A 仍继承原 `Policy.information()` 中 `material=-cloud[:,2]` '
    '的旧符号**；在同样以 $F\\le0$ 判占据的代码里，它会将板上背景误判为材料。这是预测器的已知实现限制，真实连续碰撞执行端没有这一符号错误。本说明按代码分别解释，不能用理想正确公式掩盖正式非扫掠预测行为。\n'
    '\n'
    'IG-A 的局部预测使用生成顺序前3张地图，每张只保留中心距命令中心XY小于23 mm的对象。每图产生两份位姿解释：`draw=0` 使用原位姿，`draw=1` 按协方差对角独立扰动：\n'
    '\n'
    '$$\n'
    "\\xi'_{e,d=1}=\\hat\\xi_e+\\operatorname{diag}(\\sigma_e)z,\n"
    '\\qquad z\\sim\\mathcal N(0,I_6),\\qquad\n'
    '\\sigma_e=\\min\\left(\\sqrt{\\max(\\operatorname{diag}\\Sigma_e,0)},\n'
    '[1.5,1.5,1.5,0.2,0.2,0.2]\\right).\n'
    '$$\n'
    '\n'
    '每次候选评分重置 `RandomState(117)`，减少候选间采样波动；不是向真实接触加入噪声。忽略相关项，且对称旋转未专门从扰动中移除。最多得到6份“地图＋局部位姿样本”假设。\n'
    '\n'
    '原非扫掠预测从命令终点上方42到0 mm取29档高度，检查是否有工具表面样本满足 $F\\le0$，再在首个占据层与上一层间二分7次，取无占据侧 `high` 为停止偏移 $h$。预测起点中心 $z=30$ '
    'mm，与真实起点58 mm不同。最高层已占据时区间退化，不会自动往上扩展；80点表面采样与粗层搜索也可能漏掉局部阻挡。\n'
    '\n'
    '在预测停止表面中取绝对材料场残差最小的最多3点；若其中有点满足某局部模板 $|f_k|<0.25$ mm，置 `feature=1`。编码为\n'
    '\n'
    '$$\n'
    'Y_i=\\left(\\operatorname{round}(h_i/0.25),\\mathbf1_{feature}\\right),\n'
    '$$\n'
    '\n'
    '全程未预测占据则取 $(-999,0)$。它不包含完整接触坐标和对象ID，也没有完全复用真实执行中对纯板面与孔口的特征过滤。\n'
    '\n'
    'IG-A-S 走另一套预测：只用前3张地图的原估计位姿，不取每图两份扰动；若无地图，使用一张仅含背景板、权重1的空对象地图。先对子集权重归一化\n'
    '\n'
    '$$\n'
    '\\bar w_m=\\frac{w_m}{\\sum_{j\\in\\mathcal M_3}w_j}.\n'
    '$$\n'
    '\n'
    '沿70到0 mm取36档高度，间隔2 mm；找第一层预测占据后，选择它的上一层高度作为预计安全停止偏移 $h_m$，没有占据时取0。此处**没有7次二分**；最高层已占据时只能沿用该层，预测仍可能失真。\n'
    '\n'
    '对每张地图，从真实命令安全起点到该预计停止位姿，用步骤4.3的材料半空间算法生成预计平移扫掠中心 $S_m(a)$。它只预测下降前缀，不预测之后旋转、退让和重接触能获得多少新增点；后者在执行后才加入实测证据。\n'
    '\n'
    'v4 的 `predictor=True` 只在 `combined` 开启，调用 `ImprovedPolicy.contact_information()`：采用正确的 $F_0=z$、70 '
    'mm/36层预测，同时保留每图两份位姿、7次二分、0.25 mm编码及0.08通道混淆；跳过已装配对象的位姿收益，并按所选地图权重总和归一化该收益。对扫掠 '
    '`combined`，它替换接触信息及局部log-det部分，但 `sweep_metrics()` 仍用于扫掠奖励和姿态筛选。正式 `refit` 没有启用此修正。\n'
    '\n'
    '### 4.10. 步骤10：将有限停止观测、位姿约束和新增自由空间合成探索效用\n'
    '\n'
    '本步骤中，IG-A 与 IG-A-S 的信息定义不同，必须分别写出。\n'
    '\n'
    '**IG-A：有限联合假设的离散观测互信息。** 令 $i=(m,d)$ 表示前三张地图与两份位姿的联合假设，原权重为 $w_m/2$，在所选联合集合内归一化为 $\\widetilde w_i$。设不同编码共有 $K$ '
    '种，预测码为 $y_i$，平滑通道为\n'
    '\n'
    '$$\n'
    'P(Y=y\\mid H=i,a)=0.92\\mathbf1_{y=y_i}+\\frac{0.08}{K},\n'
    '\\qquad\n'
    'P(Y=y\\mid a)=\\sum_i\\widetilde w_i P(Y=y\\mid H=i,a),\n'
    '$$\n'
    '\n'
    '$$\n'
    'I^E_{disc}(a)=\\max\\left(0,H(Y\\mid a)-\\sum_i\\widetilde w_iH(Y\\mid H=i,a)\\right),\n'
    '\\qquad H(p)=-\\sum_y p_y\\ln p_y.\n'
    '$$\n'
    '\n'
    '单位为nat。0.08是有限通道混淆设计，不是本次真实传感噪声。所有假设编码一致时该项为0。随机变量 $H$ 同时含地图与位姿样本编号，所以这不是先合并每图两份预测后得到的纯 $I(M;Y)$；图中 `map MI` '
    '标签应按联合假设信息理解。\n'
    '\n'
    'IG-A 的位姿奖励只用 `draw=0` 的预测可达点。对每个可达对象，求模板场关于六维位姿的中心差分雅可比，平移步长0.005 mm、旋转步长0.001 rad：\n'
    '\n'
    '$$\n'
    'J_e=\\frac{\\partial\\{f_{k_e}(q;\\xi_e)\\}_{q\\in\\widehat P_e}}{\\partial\\xi_e},\n'
    '\\qquad\n'
    'G^E_{pose}(a)=\\sum_{m\\in\\mathcal M_3,e}\\frac{w_m}{2}\n'
    '\\ln\\det\\left(I+\\frac{J_e\\Sigma_eJ_e^\\mathsf T}{0.15^2}\\right).\n'
    '$$\n'
    '\n'
    '这里使用原全部地图归一化后的 $w_m/2$，没有再除以前3张权重和。也没有乘常见线性高斯熵下降公式中的1/2，因此应称代码中的log-det奖励，不能直接写成严格期望高斯互信息。0.15 '
    'mm是设计尺度；此项与前面的位姿扰动信息可能相关。\n'
    '\n'
    '正式 IG-A 的局部原始分数为\n'
    '\n'
    '$$\n'
    'r_E^{A}(a)=I^E_{disc}(a)+0.10G^E_{pose}(a)+0.5N_{xy}(a).\n'
    '$$\n'
    '\n'
    '**IG-A-S：预计停止高度的地图分歧与新增自由中心收益。** 对步骤4.9的每张预测地图，将停止高度按2 mm量化：\n'
    '\n'
    '$$\n'
    'c_m(a)=\\operatorname{round}(h_m/2),\\qquad\n'
    'p_c(a)=\\sum_m\\bar w_m\\mathbf1_{c_m=c},\\qquad\n'
    'I^S_{stop}(a)=-\\sum_c p_c(a)\\ln p_c(a).\n'
    '$$\n'
    '\n'
    '这是确定性“地图→高度码”模型下的输出熵；该模型下条件熵为0，可解释为有限地图与高度码的互信息。它没有非扫掠通道的0.08混淆、`feature` 位和每图两份位姿样本。代码把它存入 `contact_mi`，再经 '
    '`information()` 作为 `mi` 返回；`predicted_distinct` 为高度码种数。\n'
    '\n'
    '对预计扫掠中心采用靠近参考平面的相关性权重：\n'
    '\n'
    '$$\n'
    '\\rho(q)=\\exp\\left(-\\frac{|q_z|}{5\\ \\mathrm{mm}}\\right),\\qquad\n'
    'U_m(a)=\\sum_{q\\in S_m(a)\\setminus F_t}\\rho(q),\\qquad\n'
    'V_m(a)=\\sum_{q\\in S_m(a)}\\rho(q).\n'
    '$$\n'
    '\n'
    '$U_m$ 为尚未确认自由的中心质量，$V_m$ 为预计全部中心质量。新增扫掠信息代理、扫掠新颖度和加权体积代理分别为\n'
    '\n'
    '$$\n'
    '\\boxed{\\widetilde I_{sweep}(a)=\\frac{\\ln2}{100}\\sum_m\\bar w_mU_m(a)},\n'
    '\\qquad\n'
    '\\boxed{N_{sweep}(a)=\\sum_m\\bar w_m\\frac{U_m(a)}{\\max(1,V_m(a))}},\n'
    '$$\n'
    '\n'
    '$$\n'
    '\\widehat V_{sweep}(a)=8\\sum_m\\bar w_mV_m(a)\\ \\mathrm{mm}^3.\n'
    '$$\n'
    '\n'
    '$\\ln2$ 可理解为未知二元占据变量从最大熵变为已知时的上限信息，除100用于控制分数量级。**代码没有给每个中心维护占据概率并计算实际后验熵，因此 $\\widetilde I_{sweep}$ '
    '是按新增覆盖量构造的占据信息代理。** 它不是精确 $I(M;F_{new})$，也不能与接触熵相加后声称严格联合互信息。\n'
    '\n'
    '这三项各有不同含义：$\\widetilde I_{sweep}$ 奖励新增自由证据的绝对量；$N_{sweep}$ 奖励该次扫掠中未知部分的比例；$\\widehat V_{sweep}$ '
    '为诊断量，没有独立再加进最终分数。若预计中心全部已在 $F_t$ 中，前两项为0；即使工具换了姿态，只要经过同一已知中心也不会重复得到新增奖励。靠近 $z=0$ '
    '的中心权重大，高空自由体积被指数衰减，避免高空材料扫过量主导决策。\n'
    '\n'
    '因此，即使所有有限地图预测同一停止高度、使 $I^S_{stop}=0$，只要预计经过尚未确认自由的中心，$\\widetilde I_{sweep}$ '
    '仍可为正。若同一位置的两种姿态预测停止高度一样，但其中一种能让更多真实工具材料进入近参考平面的未知空间，它就可能获得更高扫掠收益；这些空间只有在真实执行后被验证，才会进一步用于聚类与拟合。这正是单看停止高度互信息会遗漏、'
    '而扫掠项补充表达的收益。\n'
    '\n'
    'IG-A-S 的位姿项也由log-det换成新自由证据的表面相关代理：\n'
    '\n'
    '$$\n'
    '\\nu_e=\\min\\left(3,\\operatorname{tr}(\\Sigma_{tt,e})+20\\Omega_e\\right),\n'
    '$$\n'
    '\n'
    '$$\n'
    'G^S_{pose}(a)=\\sum_m\\bar w_m\n'
    '\\sum_{\\substack{e\\in M_m:\\neg assembled_e,\\\\\n'
    '\\|t_{e,xy}-target_{xy}(a)\\|\\le18}}\n'
    '\\frac{\\nu_e}{10}\n'
    '\\sum_{\\substack{q\\in S_m(a)\\setminus F_t:\\\n'
    '|f_{k_e}(q;\\xi_e)|<3}}\\rho(q).\n'
    '$$\n'
    '\n'
    '它偏好扫过仍不确定位姿附近、距预测表面3 mm以内的新自由区域；靠近模板表面但已经实测自由的中心不再贡献此项。此式没有显式雅可比，也不能写成高斯log-det。\n'
    '\n'
    '因此正式 IG-A-S 的完整局部原始分数为\n'
    '\n'
    '$$\n'
    '\\boxed{r_E^{S}(a)=I^S_{stop}(a)+0.10G^S_{pose}(a)\n'
    '+0.5N_{xy}(a)+0.35\\widetilde I_{sweep}(a)+0.75N_{sweep}(a)}.\n'
    '$$\n'
    '\n'
    '例如一个候选的 $I^S_{stop}=0.2$、$G^S_{pose}=0.4$、$N_{xy}=0.6$、$\\sum_m\\bar w_mU_m=50$、$N_{sweep}=0.5$，则\n'
    '\n'
    '$$\n'
    'r_E^S=0.2+0.04+0.30+0.35(50\\ln2/100)+0.75(0.5)\n'
    '\\approx1.0363.\n'
    '$$\n'
    '\n'
    '这个数值仅为代入公式的说明，不是新增实验。它展示即使高度码熵较小，预计能得到较多近板面新自由中心的动作仍可能胜出。\n'
    '\n'
    '在已筛定姿态的18个位置间，取原始分数最大候选 $a_E^*$。跨动作类别仲裁时再压缩为\n'
    '\n'
    '$$\n'
    '\\boxed{U_E=1-\\exp\\big[-\\max(0,r_E(a_E^*))\\big]}.\n'
    '$$\n'
    '\n'
    '这是单调变换，不改变当前候选内部排序，并将探索效用放在 $[0,1)$。全域覆盖分支即使记录了扫掠指标，跨类别仲裁仍直接采用 $r_E=0.7$，故 '
    '$U_E=1-e^{-0.7}\\approx0.5034$；不能把覆盖记录的原始距离分数或预测扫掠体积代入装配比较。\n'
    '\n'
    '对于其他对照方法，`frontier_sweep` 的局部位置分数为 '
    '$N_{xy}+0.75N_{sweep}$，不使用接触IG；普通IG与非扫掠IG-A在相同信念、历史、工具下共用原探索器，扫掠IG与IG-A-S共用继承的扫掠探索器。v4 `refit` '
    '会改变装配IG的信念，因此不同运行之间不能保证实际候选、评分和轨迹始终相同。\n'
    '\n'
    '### 4.11. 步骤11：从全部候选地图提取当前件的 assembly 候选，并固定有限螺旋\n'
    '\n'
    '`attempts()` 使用全部候选地图中的对象项，不只当前MAP。保留条件为：模板等于当前夹持件、尚未 `assembled`、至少5个去重接触点、目标 `male` 与库存 `female` 匹配。它不要求 '
    '`confirmed=True`，所以可以在尚未满足严格定位接受门限时尝试装配。\n'
    '\n'
    '候选名义位姿直接取地图中的 $\\hat\\xi_e$。不同地图若中心差小于0.05 mm且对称等价角差小于0.2°，只保留先出现的一个；没有为装配额外生成任意位置抖动，也不读取隐藏目标中心。\n'
    '\n'
    '对最近64次失败，若同模板、同公母角色的候选相对失败名义位姿中心变化小于0.15 mm、角度变化小于0.5°，且候选中心13 '
    'mm平面邻域接触总数尚未比失败时增加至少3点，则暂时不重试。这里依据的是**局部接触计数**，不是新的自由中心数；即使新增自由证据改变了概率，几乎相同且未新增足够接触点的候选仍可能被该过滤挡住。候选明显移动／转向，或局部'
    '新增足够接触后，可以再次进入集合。\n'
    '\n'
    '每个候选 $a$ 的名义位姿为 $\\xi_0$，`spiral_poses()` 在参考平面XY方向生成阿基米德螺旋：\n'
    '\n'
    '$$\n'
    'r(\\theta)=b\\theta,\\qquad b=\\frac{0.6}{2\\pi}\\ \\mathrm{mm/rad},\n'
    '\\qquad 0\\le\\theta\\le\\frac3b,\n'
    '$$\n'
    '\n'
    '$$\n'
    't_{xy}(\\theta)=t_{0,xy}+b\\theta(\\cos\\theta,\\sin\\theta),\n'
    '\\qquad t_z(\\theta)=t_{0,z},\\qquad R(\\theta)=R_0.\n'
    '$$\n'
    '\n'
    '先把名义位姿作为第0个样本，后续角增量为\n'
    '\n'
    '$$\n'
    '\\Delta\\theta=\\min\\left(0.4,\\frac{0.4}{\\sqrt{b^2+(b\\theta)^2}}\\right),\n'
    '$$\n'
    '\n'
    '并截断到最大展开角。径向圈距0.6 mm，最大半径3 mm，外圈弧长采样约0.4 mm，中心由0.4 rad角上限防止跳过内圈。只保留后续中心XY落在 $[1,119]\\times[1,79]$ '
    'mm的样本；名义首点先行保留。整条有限路径 $\\Pi(a)=\\{\\xi_\\ell(a)\\}$ 在预测和执行中共用，仅由命令和公开范围生成。\n'
    '\n'
    '定义单个位姿假设 $e=(k,male,\\xi)$ 在路径上的成功指示量：\n'
    '\n'
    '$$\n'
    '\\chi(a,e)=\\mathbf1\\left\\{\n'
    'k_a=k_e,\\ female_a=male_e,\\\n'
    'd_R(R_a,R_e;k_e)<5^\\circ,\\\n'
    '\\min_{\\ell}\\|t_\\ell(a)-t_e\\|<1\\ \\mathrm{mm}\n'
    '\\right\\}.\n'
    '$$\n'
    '\n'
    '中心条件是三维欧氏距离严格小于1 mm，不是XY距离。螺旋只改变平面位置，不能修复高度、姿态、模板或公母错误。方向距离与 `pose_error()` 一致：球为0；圆柱为 $\\arccos|u_a^\\mathsf '
    'Tu_e|$，圆锥为 $\\arccos(u_a^\\mathsf Tu_e)$；组合体使用 $\\arccos[(\\operatorname{tr}(R_a^\\mathsf '
    'TR_e)-1)/2]$。计算时做区间裁剪，弧度再转角度。圆柱轴正负等价，圆锥不等价。\n'
    '\n'
    '### 4.12. 步骤12：对位姿不确定性积分，并将自由证据与失败反馈写入装配概率\n'
    '\n'
    '对每个候选 $a$，`assembly_information()` 遍历全部地图，找到该图当前模板的对象项 $e_m$。缺失对象项或公母不匹配时置 $p_m(a)=0$；其余情形先对称化局部协方差并特征分解：\n'
    '\n'
    '$$\n'
    '\\Sigma_m^s=\\tfrac12(\\Sigma_m+\\Sigma_m^\\mathsf T)\n'
    '=V\\operatorname{diag}(\\lambda_1,\\ldots,\\lambda_6)V^\\mathsf T.\n'
    '$$\n'
    '\n'
    '构造13个确定性积分假设：\n'
    '\n'
    '$$\n'
    '\\xi^{(0)}=\\hat\\xi_m,\\quad \\alpha_0=\\tfrac14;\n'
    '\\qquad\n'
    '\\xi^{(j,\\pm)}=\\hat\\xi_m\\pm\\sqrt{8\\max(\\lambda_j,0)}\\,v_j,\n'
    '\\quad\\alpha_{j,\\pm}=\\tfrac1{16}.\n'
    '$$\n'
    '\n'
    '权重和为1，正负样本保持局部均值，且在非负协方差条件下\n'
    '\n'
    '$$\n'
    '\\sum_s\\alpha_s(\\xi^{(s)}-\\hat\\xi_m)(\\xi^{(s)}-\\hat\\xi_m)^\\mathsf T\n'
    '=\\sum_j\\tfrac2{16}(8\\lambda_j)v_jv_j^\\mathsf T=\\Sigma_m^s.\n'
    '$$\n'
    '\n'
    '它包含六维相关方向，比探索原预测只使用对角方差更充分；旋转仍采用旋转向量坐标局部加法，未对姿态流形做全局积分。13点不是13次真实装配查询，只在在线假设上计算。\n'
    '\n'
    'IG-A-S 对每个积分假设，取围绕地图对象名义中心的 `local_free()` 实测自由池 $Q_m^F$，计算\n'
    '\n'
    '$$\n'
    'D_F(\\xi^{(s)})=\\frac1{|Q_m^F|}\\sum_{q\\in Q_m^F}\n'
    '\\begin{cases}\n'
    '\\max(-f_k(q;\\xi^{(s)}),0)^2,&male=1,\\\\\n'
    '\\max(f_k(q;\\xi^{(s)}),0)^2,&male=0,\n'
    '\\end{cases}\n'
    '$$\n'
    '\n'
    '$$\n'
    'L_F^{(s)}=\\exp\\left[-\\min\\left(40,\\frac{D_F(\\xi^{(s)})}{0.01}\\right)\\right].\n'
    '$$\n'
    '\n'
    '无局部自由样本或未启用扫掠时令 $L_F^{(s)}=1$。这里默认 `local_free()` '
    '直接从永久扫掠中心取局部池，不再显式传入端点样本；端点证据已在拟合中影响位姿和协方差。一个积分位姿若把实测自由点解释成凸体材料，或把已进入的板下位置排除在空腔外，就被降权。\n'
    '\n'
    '对策略保存的最近32次失败路径，令\n'
    '\n'
    '$$\n'
    'n_{fail}^{(s)}=\\sum_{a_f\\in\\mathcal H_{fail}^{32}}\n'
    '\\mathbf1\\{k_{a_f}=k_a,\\ \\chi(a_f,e_m^{(s)})=1\\},\n'
    '\\qquad\n'
    'L_{fail}^{(s)}=\\exp(-4n_{fail}^{(s)}).\n'
    '$$\n'
    '\n'
    '将基础积分权重变为\n'
    '\n'
    '$$\n'
    '\\beta_s=\\alpha_s L_F^{(s)}L_{fail}^{(s)},\\qquad\n'
    '\\bar\\beta_s=\\frac{\\beta_s}{\\sum_r\\beta_r},\\qquad\n'
    '\\widetilde p_m(a)=\\sum_s\\bar\\beta_s\\chi(a,e_m^{(s)}).\n'
    '$$\n'
    '\n'
    '最后按接触数量与拟合代价折减：\n'
    '\n'
    '$$\n'
    '\\gamma_m=\\min\\left(1,\\frac{n_m}{12}\\right)\n'
    '\\exp\\left[-\\min\\left(10,\\frac{\\mathrm{cost}_m}{0.1}\\right)\\right],\n'
    '\\qquad\n'
    '\\boxed{p_m(a)=\\operatorname{clip}\\big(\\gamma_m\\widetilde p_m(a),0,1\\big)}.\n'
    '$$\n'
    '\n'
    '例如仅5点时，即使全部积分假设在螺旋内可配合，点数因子最多也为5/12；残差高还会进一步折减。此项抑制稀疏接触拟合导致的过早确定。\n'
    '\n'
    '综合全部地图权重，得到\n'
    '\n'
    '$$\n'
    '\\boxed{p(a)=\\sum_m\\hat w_m p_m(a)},\\qquad\n'
    '\\hat w_m=\\frac{w_m}{\\sum_jw_j}.\n'
    '$$\n'
    '\n'
    '此处用全部地图；探索预测通常只用前三张，不能混写采样规模。自由证据在这里不是加一次奖励分，而是改变积分位姿的相对质量。配合步骤4.5—4.6，可以看到它同时作用于拟合位姿、局部协方差、指派地图、地图权重及同图内部装配假设'
    '权重。\n'
    '\n'
    '这些工程概率没有通过完整观测似然推导：失败既用于地图罚分，也用于积分点降权；自由证据也多处复用。若所有积分点都违背某证据，归一化还可能削弱共同惩罚。因此 $p$ '
    '应称近似预测成功概率，不能视为已校准的严格后验；校准好坏须以实际装配成功率对照。\n'
    '\n'
    '### 4.13. 步骤13：计算 assembly 的二值反馈信息，与 exploration 在同一步仲裁\n'
    '\n'
    '装配环境只反馈 $B\\in\\{0,1\\}$。以每图条件成功率 $p_m$ 为Bernoulli参数，定义二元熵\n'
    '\n'
    '$$\n'
    'h(p)=-p\\ln p-(1-p)\\ln(1-p),\\qquad h(0)=h(1)=0.\n'
    '$$\n'
    '\n'
    '二值反馈关于地图的互信息为\n'
    '\n'
    '$$\n'
    '\\boxed{I_A(a)=\\max\\left(0,h(p(a))-\\sum_m\\hat w_mh(p_m(a))\\right)}.\n'
    '$$\n'
    '\n'
    '它只度量“成功／失败能多大程度区分地图”，没有把螺旋停止索引、执行路径、真实中心等作为额外环境观测。由于每图内部位姿不确定性已先积分，只有一张地图时即使该图内位姿很不确定，仍有 '
    '$I_A=0$。两张等权地图若分别预测必成功和必失败，则 $p=0.5$、$I_A=\\ln2$；若两张都预测 $p_m=0.5$，则 $I_A=0$。这区分了地图歧义和地图内部不确定性。\n'
    '\n'
    '装配效用为\n'
    '\n'
    '$$\n'
    '\\boxed{U_A(a)=8p(a)+I_A(a)}.\n'
    '$$\n'
    '\n'
    '其中8是 `ASSEMBLY_REWARD`，是一件完成的任务收益权重，不是信息熵。取装配集合 $\\mathcal A_t$ 的最大值，并与步骤4.10已选探索候选比较：\n'
    '\n'
    '$$\n'
    'a_t=\n'
    '\\begin{cases}\n'
    '\\arg\\max_{a\\in\\mathcal A_t}U_A(a),&\\max_{a\\in\\mathcal A_t}U_A(a)>U_E,\\\\\n'
    'a_E^*,&\\text{否则}.\n'
    '\\end{cases}\n'
    '$$\n'
    '\n'
    '严格大于才选择装配；相等时保留探索。多个装配候选同分时保留先出现者。无装配候选则执行探索。IG-A／IG-A-S '
    '每一步都做这一比较，不使用对照方法“距上次尝试至少5个总动作”的周期触发；也没有成功后等待、长期未尝试奖励或失败后专用定向探索。\n'
    '\n'
    '由于 $0\\le U_E<1$、$0\\le I_A\\le\\ln2$，这个规则偏向一旦出现一定成功可能性就尝试完成任务。对固定 $I_A$，判别可写为\n'
    '\n'
    '$$\n'
    'p(a)>\\frac{U_E-I_A(a)}8.\n'
    '$$\n'
    '\n'
    '例如覆盖动作 $U_E\\approx0.5034$，若 $I_A=0$，成功概率超过约0.0629即可赢过它；局部探索分数较高时阈值也会提高，但当 $p>0.125$ 时仅任务项 $8p>1$ '
    '已超过任何有限探索效用。若二值信息本身大于 $U_E$，低成功率的装配也可能因区分地图而入选。这个阈值分析只解释现有权重；概率近似、候选过滤与重复失败抑制仍可能限制实际尝试。\n'
    '\n'
    '所以“衡量 assembly 和 exploration”在实现上分两层：探索内部按信息、位姿和新颖度选最好动作；跨类别用压缩后的探索分数与“成功任务收益＋二值信息”比较。双方量纲经过经验系数组合，没有统一成同一严格期望'
    '熵下降，更没有从剩余800步的完整最优控制问题求解。\n'
    '\n'
    '`AssemblyPolicy.next()` 会撤销父探索器生成候选时临时追加的 `actions/decisions`，直到胜出动作确定后才记录一次。装配与探索均使 `action_steps += '
    '1`，仅真实探索使 `exploration_steps += 1`。`assembly_decisions` 每步保存 `mode, probability, binary_mi, utility, '
    'exploration_utility, assembly_utility, assembly_candidates, held`，可以直接核对决策边界。\n'
    '\n'
    '### 4.14. 步骤14：执行胜出的 exploration，采集真实停止、旋转重接触与路径证据\n'
    '\n'
    '若探索胜出，从步骤4.8确定的安全起点沿固定姿态下降。真实执行使用完整材料凸分解与连续SAT：双方所有面法向、双方棱边方向叉积作为分离轴，解每个凸片对的重叠时间区间，取全环境最早进入时刻停止。预测器的80表面点、2 '
    'mm高度层和隐式场近似不决定真实碰撞结果。\n'
    '\n'
    '停止后 `common_boundary()` 对双方顶点和棱边做严格半空间裁剪，提取真实共同边界；每次传感读数最多返回3个分散代表点。纯板面物理接触会停止运动，但不进入对象特征点云；工具已进入板下时的真实孔口点会保留。'
    '模拟器内部可用几何归属作观测合法性过滤，返回给策略的点集没有 `owner` 或对象分组，审计真值也不会回传决策器。\n'
    '\n'
    '非扫掠探索到此结束，以真实停止位姿采集端点材料样本。IG-A-S 先将安全起点至首次停止的连续平移中心加入本次 `sweep_ids`，若 `blocked=True`，再由 `explore_contact()` '
    '执行有限旋转分支。\n'
    '\n'
    '支点为当前物理接触点均值 $p$，轴只由实测点坐标与已知工具位姿构造，不读取真实法向。对中心化接触坐标做SVD，以奇异值0.03 '
    'mm为秩阈值：单点／重合点采用由径向向量构造的两个水平切向轴；共线点绕其主直线；非共线点使用前两个主方向。当前每次最多3点，通常只有点、线、平面模式；3点不会形成非共面秩3接触集合。\n'
    '\n'
    '4个分支依序绕这些轴的正负方向尝试16°。若初次认证安全角不足目标角的8%，先把小段沿已认证路径原路返回，再沿接近方向反向退让0.35 '
    'mm，并围绕原支点重试旋转。退让用连续平移SAT，仅执行可行前缀。退让不是把工具越过板面送入孔内。\n'
    '\n'
    '固定支点、单位轴 $u$ 下，任一顶点轨迹为\n'
    '\n'
    '$$\n'
    'x(\\theta)=p+x_\\parallel+x_\\perp\\cos\\theta+(u\\times x_\\perp)\\sin\\theta,\n'
    '$$\n'
    '\n'
    '其中 $x_\\parallel=uu^\\mathsf T(x_0-p)$、$x_\\perp=(I-uu^\\mathsf T)(x_0-p)$。沿固定方向 $n$ 的投影是\n'
    '\n'
    '$$\n'
    'n^\\mathsf Tx(\\theta)=C+A\\cos\\theta+B\\sin\\theta.\n'
    '$$\n'
    '\n'
    '检查角区间端点及 $\\theta=\\operatorname{atan2}(B,A)+k\\pi$ '
    '的极值，求整段投影上下界。若某个工具起始面法向或环境面法向在整个区间分离凸片，就认证整段安全；否则递归二分，仅推进已经认证的前缀。该旋转认证未穷举棱边叉积轴，因此可能保守拒绝实际可行路径，但不会因为仅查端点就放过中途穿透'
    '。\n'
    '\n'
    '每段认证最多128次区间检查；最大递归深度32，或剩余弧长尺度不超过 $10^{-8}$ mm时停止。分离判据数值容差为 $10^{-10}$ '
    'mm。端点包围盒加最大旋转半径弓高只作环境候选预筛选。旋转证据以不超过1°采样，但**安全认证针对完整弧段，独立于这1°间隔**。\n'
    '\n'
    '每个旋转终点采一次接触，再沿下降方向尝试短程重接触，长度为 $\\max(0.6,3\\times0.35)=1.05$ '
    'mm，仍由连续SAT截断，再采一次接触。然后沿刚执行的平移、旋转和退让路径反向返回最初锚点。最初受阻的不足8%试转小段往返计入运动成本，但不另采一份完整XYZ读数，也不单独增加该小段的自由中心。\n'
    '\n'
    '因此 `balanced` 最多产生4×2次附加接触读数；各次最多3点，加首次3点，合并上限为 $3+6\\times4=27$ 点，再以0.03 '
    'mm去重。一个高层扫掠动作可返回超过3个点，原因是多次真实读数合并，并非一次传感器凭空返回更多对象标签。\n'
    '\n'
    '所有分支返回后，高层 `executed_pose` 仍为最初接触锚点；另外记录 '
    '`micro_observations`、`rotation_path`、`rotation_queries`、`rotation_checks`、`rotation_radians`、`rotation_transla'
    'tion`。各实际平移段按连续半空间算法体素化，旋转按已认证姿态的材料内部中心采样。路径反向返回不改变集合并集，但其角度和长度仍计入运动代价。\n'
    '\n'
    '执行完成后才将这些真实接触和自由证据送入步骤4.2—4.6，重新建立供下一步使用的信念。旋转可能提供新点及新自由中心、改善凹部关联和可观测性；当前评分没有显式预测整个旋转分支的期望信息收益。\n'
    '\n'
    '### 4.15. 步骤15：执行胜出的 assembly，将二值反馈返回同一地图后端\n'
    '\n'
    '若装配胜出，`execute_assembly()` 先固定完整有限螺旋，再由模拟器检查场景是否存在与某个样本满足步骤4.11容差的对象。先测名义样本，成功立即停止；否则依路径顺序到第一个成功样本，整条失败则执行到末点。'
    '环境只向策略返回成功／失败。\n'
    '\n'
    '机器人同时保存自身执行的前缀 `spiral_path`、终止指令 `executed_pose`、样本数 `spiral_queries` 和相邻样本平移距离和 '
    '`spiral_distance`。它们来自控制器已发出的动作，不是传感器揭示目标真值。预测成功用完整计划路径，失败反馈约束实际完整失败路径，成功记录则保存实际终止前缀。\n'
    '\n'
    '这是一种容差确认宏动作：没有模拟摩擦、力控、连续插入、螺旋侧向碰撞或接近路径。公头对孔与母头对凸体共享相同二维相对对齐模型。离散螺旋命中不能推出圆盘内所有位置都已确认，也不能证明紫色折线是一条无碰撞连续插入轨迹。\n'
    '\n'
    '失败时，`feedback_result()` 将名义位姿、完整执行路径及当时13 mm邻域接触点数存入策略 `failed`，供重复候选抑制和积分点降权；`accept_feedback()` 同时写入信念 '
    '`feedback`，供地图条件化和 v4 重启选优。夹持件保持不变，下一步仍进入同一个探索／装配仲裁入口。\n'
    '\n'
    '成功时，用真实成功样本的**执行指令位姿** $\\xi_{exec}$ 写入 `completed[k]`，不是名义位姿，也不是隐藏目标位姿。容差尺度协方差取\n'
    '\n'
    '$$\n'
    '\\Sigma_{success}=\\operatorname{diag}\\left(\n'
    '\\tfrac{1^2}{3},\\tfrac{1^2}{3},\\tfrac{1^2}{3},\n'
    '\\tfrac{(5\\pi/180)^2}{3},\\tfrac{(5\\pi/180)^2}{3},\\tfrac{(5\\pi/180)^2}{3}\\right).\n'
    '$$\n'
    '\n'
    '并置 `confirmed=True, assembled=True, cost=0, '
    'score=0`。这是一种容差尺度近似，不是精确球形截断后验，也不等于知道真实中心。成功样本前的若干失败前缀没有再单独作精细贝叶斯条件化。已成功对象继续留在碰撞环境中，并由步骤4.6避免重复占用库存指派。\n'
    '\n'
    '`current_kind` 随 `completed` 立即变化，下一次探索和装配都必须使用下一库存件。`run_one()` '
    '每步断言工具模板和公母角色等于当前库存；成功后断言换件、失败后断言不换。`audit_switches()` 再按完整历史复核固定顺序、成功数、总动作和决策效用边界。\n'
    '\n'
    '装配后的 `belief.update()` 输入空接触、无探索命令，所以不把螺旋检查当作表面采样或自由扫掠。它仍执行相应的周期恢复、普通更新、反馈地图条件化和风险计算。即使连续数步都在装配，也会推进高层时钟并更新信念。'
    '\n'
    '\n'
    '### 4.16. 步骤16：计算在线接受与风险，区分“拟合可用”“定位正确”和“装配完成”\n'
    '\n'
    'MAP估计中的 `confirmed` 是在线接受标志，普通未完成对象要求：至少12点；残差雅可比可观测秩足够；禁止当前簇模板指派后，全局最优指派代价间隙大于1；表面均方残差小于0.015；三倍最大平移标准差小于1 '
    'mm；三倍可观测角度标准差小于5°。\n'
    '\n'
    '写为\n'
    '\n'
    '$$\n'
    '\\begin{aligned}\n'
    'confirmed_e=\\mathbf1\\{&n_e\\ge12,\\ rank_e\\ge r_k,\\ gap_e>1,\n'
    '\\ surface\\_cost_e<0.015,\\\\\n'
    '&3\\sqrt{\\lambda_{\\max}(\\Sigma_{tt,e})}<1,\n'
    '\\quad3\\sqrt{\\Omega_e}<5\\pi/180\\},\n'
    '\\end{aligned}\n'
    '$$\n'
    '\n'
    '其中球 $r_k=3$，圆柱／圆锥为5，组合体为6。球旋转全部不可观测；轴对称体绕轴旋转不制造额外风险。`confirmed` 是局部曲率与指派间隙构成的工程接受准则，不是实际定位正确的保证；assembly '
    '候选只需5点等规则，并不等待该标志通过。\n'
    '\n'
    '风险另由 `Belief.uncertainty()` 计算。令当前MAP对象数为 $E$，点到轮廓残差为 $d_{ie}=|f_{k_e}(p_i;\\xi_e)|$，加一个未解释类：\n'
    '\n'
    '$$\n'
    '\\ell_{ie}=\\exp\\left[-\\tfrac12(d_{ie}/0.4)^2\\right],\\qquad\n'
    '\\ell_{i,\\varnothing}=0.025,\\qquad\n'
    'q_{ic}=\\ell_{ic}/\\sum_j\\ell_{ij}.\n'
    '$$\n'
    '\n'
    '五项风险分别为\n'
    '\n'
    '$$\n'
    '\\begin{aligned}\n'
    'A&=\\frac1{|P|\\ln9}\\sum_i\\left[-\\sum_cq_{ic}\\ln q_{ic}\\right],\\\\\n'
    'P_{risk}&=\\frac1E\\sum_e\\min\\left(\\frac{\\operatorname{tr}\\Sigma_{tt,e}}{12}\n'
    '+\\frac{\\Omega_e}{0.06},1\\right),\\\\\n'
    'M&=1-E/8,\\qquad\n'
    'E_{unexplained}=\\frac1{|P|}\\sum_iq_{i,\\varnothing},\\\\\n'
    'D&=\\frac1{N_{map}}\\sum_m\\frac1{|P|}\\sum_i\n'
    '\\mathbf1\\{label_m(p_i)\\ne label_0(p_i)\\}.\n'
    '\\end{aligned}\n'
    '$$\n'
    '\n'
    '地图标签分歧 $D$ 按地图简单平均，没有再按 $w_m$ 加权，且比较基准是列表首图，不是独立聚类后验。综合风险为\n'
    '\n'
    '$$\n'
    '\\boxed{R=0.20A+0.20P_{risk}+0.25M+0.20E_{unexplained}+0.15D}.\n'
    '$$\n'
    '\n'
    '没有接触点或没有对象估计时各项及综合风险记1。此风险只用于在线诊断及结果评价，并不是步骤4.10或4.13直接最大化的目标。代码没有为每个候选模拟一次完整 `Belief.update()` 再比较 $\\mathbb '
    'E[R_t-R_{t+1}]$，所以较高预测IG不保证实际风险单步下降，也不保证真实中心或方向误差下降。\n'
    '\n'
    '真实定位正确由策略外的 `evaluate(belief,scene)` 使用隐藏真值检查：模板及角色正确、中心误差严格小于1 mm、对称姿态误差严格小于5°。据此分别记录 `located`、`accepted` 和 '
    '`confirmed_located`；`assembled_count` 则来自真实二值装配成功反馈。它们衡量不同事实，不能相互替代。\n'
    '\n'
    '回放也按同样信息边界展示本轮状态：`reference_plane()` 绘制半透明 $z=0$ '
    '网格；凸体蓝色、孔橙色；A窗是真实场景的离线展示，B窗为实际工具及本次真实接触，C/D窗仅用实测点和估计轮廓。紫色螺旋是实际执行前缀，叉号是名义点，终点是已知执行位姿，绿色OK是配合已确认。成功步和下一步额外保留回放帧，'
    '使换件在结果中可核验。\n'
    '\n'
    '### 4.17. 步骤17：按统一预算进入下一步，并从任务结果与观测成本衡量两类动作\n'
    '\n'
    '任一实际探索或装配恰好消耗一个高层动作，满足\n'
    '\n'
    '$$\n'
    'N_{action}=N_{exploration}+N_{assembly}\\le800.\n'
    '$$\n'
    '\n'
    '螺旋内部样本、旋转重接触读数和安全认证检查不分别增加这个800步计数。八件全部装配成功即停止执行，统计曲线仅把最终值保持到预算末端；这些补齐值不算额外动作或零接触探索。\n'
    '\n'
    '对“是否值得 assembly”可以直接检查每步 $p,I_A,U_A,U_E$ 与实际成败；对最终“assembly 与 exploration 的效率”，还要同时比较以下量：\n'
    '\n'
    '| 要回答的问题 | 对应记录与计算 |\n'
    '| --- | --- |\n'
    '| 是否最终完成任务 | `assembly_complete`、`assembled_count`，由二值配合成功决定 |\n'
    '| 多快完成八件装配 | `completion`，未完成按预算加1，即801步惩罚后比较均值；成功数同时报告 |\n'
    '| 多快完成八件定位 | `first`，为离线真值首次全定位步数；未完成同样截断惩罚 |\n'
    '| 定位过程中是否持续改善 | `located_auc`，对 `located/8` 曲线作梯形积分再除预算 |\n'
    '| 是否频繁浪费装配尝试 | `attempts`、`failures`、逐步 `probability` 与实际结果 |\n'
    '| 表面探索获得多少真实接触 | `raw_points`、`retained_points`、`contact_counts`，以实际探索数为分母统计 |\n'
    '| 得到多少新自由证据 | `swept_points`（永久自由中心数量）、`sweep_novelty_mean`，并注明中心覆盖的含义 |\n'
    '| 一个宏动作隐藏了多少内部工作 | `spiral_queries/distance`、`rotation_queries/radians/translation/checks` |\n'
    '| 计算时间是否增加 | `elapsed`、`mean_step_seconds`、`refit_count/refit_changes` |\n'
    '\n'
    '令截断完成步数在成功时取实际首次完成时刻，未完成时取 $B+1=801$；共同失败的同值只表示相同惩罚，不代表真实完成时间相等。定位进度与风险面积分别为\n'
    '\n'
    '$$\n'
    '\\mathrm{AUC}_{loc}=\\frac1B\\sum_{t=0}^{B-1}\n'
    '\\frac{L_t/8+L_{t+1}/8}{2},\\qquad\n'
    '\\mathrm{AUC}_{risk}=\\frac1B\\sum_{t=0}^{B-1}\\frac{R_t+R_{t+1}}2,\n'
    '\\qquad B=800.\n'
    '$$\n'
    '\n'
    '高层动作数更少不自动意味着触觉查询更少、机械运动更短或计算更快。特别是扫掠版把多次旋转重接触放在一个动作中，螺旋装配也在一步内检查多个样本，因此必须结合内部成本解释步数优势。v4 `refit` '
    '增加的多起点优化同样需要计入时间。\n'
    '\n'
    '最终，扫掠对本 pipeline 的影响贯穿以下因果链，而非只在末端加一个奖励：\n'
    '\n'
    '$$\n'
    '\\begin{aligned}\n'
    '\\text{实际下降／旋转／重接触}\n'
    '&\\rightarrow(P_{new},F_{new})\\\\\n'
    '&\\rightarrow\\text{凹部关联与自由约束模板拟合}\\\\\n'
    '&\\rightarrow\\text{有限地图的位姿、协方差、指派及权重}\\\\\n'
    '&\\rightarrow\\begin{cases}\n'
    '\\text{预计新增扫掠／停止分歧／位姿代理}\\rightarrow U_E,\\\\\n'
    '\\text{自由一致性与失败反馈的13点积分}\\rightarrow p,I_A\\rightarrow U_A\n'
    '\\end{cases}\\\\\n'
    '&\\rightarrow\\text{探索或装配}\\rightarrow\\text{新实测证据与反馈}.\n'
    '\\end{aligned}\n'
    '$$\n'
    '\n'
    'v4 正式改进插在这条链的拟合环节：即使点云不再增加，也按48步条件为当前未完成模板重找盆地，尝试打破“错误拟合→错误地图→低装配概率或失败→重复探索”的循环。它没有扩大正式配置的探索半径，也没有改变真实目标或螺旋容差。'
    '开发配置的范围、密度、调度和预测器修改已在其对应步骤说明，后面的实验表应据实际配置解释。\n'
    '\n'
    '### 4.18. 步骤18：按真实调用顺序核对整个闭环\n'
    '\n'
    '下列伪代码对应 `v4.run_one()` 复用 v3执行器、注入 v4信念与策略后的实际顺序；其中 `吸收观测并建图` 展开的是步骤4.2—4.6。\n'
    '\n'
    '```text\n'
    '初始化公开八模板、固定库存顺序、库存公母角色\n'
    '初始化 P、Q、F、轨迹、maps、feedback、completed 和总动作时钟\n'
    '配置 profile=refit；扫掠执行配置 balanced\n'
    '\n'
    'for step in 0..799:\n'
    '    若八件已成功：停止实际执行，只保持统计曲线\n'
    '\n'
    '    belief.current_kind = 当前第一个未完成库存件\n'
    '    attempts = 从当前全部 maps 提取装配候选，按重复与失败规则过滤\n'
    '\n'
    '    暂存实际动作历史长度\n'
    '    若触发覆盖：选公开栅格覆盖点\n'
    '        扫掠版比较三个姿态的预计新增自由收益\n'
    '        exploration_raw = 0.7（跨类别仲裁基准）\n'
    '    否则：按少点、访问、协方差、残差选择一个簇\n'
    '        生成18个黄金角位置并补偿实际工具支撑点\n'
    '        非扫掠：预测最多3图×2位姿，计算离散MI与log-det\n'
    '        扫掠：先筛每位置的三姿态；预测下降扫掠并计算新中心收益\n'
    '        按各自完整原始分数选一个探索动作\n'
    '    撤销候选生成时临时追加的历史与诊断\n'
    '    UE = 1-exp(-max(0, exploration_raw))\n'
    '\n'
    '    对每个装配候选：\n'
    '        生成公开有界螺旋\n'
    '        对全部地图生成13个局部协方差积分假设\n'
    '        扫掠版按实测自由违约重加权；两版均按历史失败重加权\n'
    '        检查整条螺旋命中并乘点数／残差可靠性，得到各图 pm\n'
    '        边缘化得到 p，计算二值地图信息 IA\n'
    '        UA = 8*p + IA\n'
    '    仅当最大 UA > UE 时选装配，否则选探索\n'
    '    只记录最终动作一次；总动作时钟加1\n'
    '\n'
    '    若探索：\n'
    '        真实连续碰撞下降，采无标签共同边界点与停止反馈\n'
    '        扫掠版执行已认证旋转、退让与重接触，再返回锚点\n'
    '        只记录实际路径自由中心；准备带 command 的探索观测\n'
    '    若装配：\n'
    '        执行有限螺旋，返回二值成败并记录自身已执行前缀\n'
    '        立即接受反馈：失败存路径，成功存执行位姿并换下一件\n'
    '        准备空点、无探索 command 的装配观测\n'
    '\n'
    '    belief.update(observation):\n'
    '        v4 先以旧点／旧自由证据按48步条件恢复当前模板候选\n'
    '        扫掠版写入本次实测中心、更新板下连通标签、使局部缓存失效\n'
    '        加入真实接触与端点／微动作材料样本\n'
    '        动态分簇；扫掠版以板下自由连通支持碎片关联\n'
    '        各簇拟合八模板，构造6张库存指派地图\n'
    '        按已获装配反馈条件化地图，计算接受标志与风险\n'
    '\n'
    '    策略外使用真值记录定位结果；记录动作和内部成本\n'
    '    若 completed 数为8：记录完成时刻\n'
    '```\n'
    '\n'
    '这一实现把“继续减少几何不确定性”和“利用现有不确定几何尝试完成配合”放到每一步共同评价。它的具体选择取决于有限候选、地图质量、自由证据、失败路径及显式任务权重；没有全局最优保证。后续结果分析须将描述性性能、配对统计、概'
    '率校准和内部成本分别作为这一闭环的证据。\n'
    '\n'
    '## 5. 实验配置与总体结果\n'
    '\n'
    '本报告主表只包含v4冻结配置的本次正式实验：10个种子[10, 11, 12, 13, 14, 15, 16, 17, 18, 19]；孔:凸比例7:1至1:7中的[1, 2, 3, 4, 5, 6, '
    "7]；方法['random', 'raster', 'frontier', 'frontier_sweep', 'information_gain', 'information_gain_sweep', "
    "'information_gain_assembly', 'information_gain_assembly_sweep']；每次最多800个总动作；初始库存件cone；共560次。每种方法、每种比例各运行10次，每种"
    '方法总计70次。各条件记录运行耗时之和607438.5 s（含并发资源竞争，不等于并行总墙钟；不含随后导图）。版本assembly-task-ig-v4。\n'
    '\n'
    '同一seed的七种角色配置共享一个布局，八种方法在相同seed和比例下共享场景。独立布局数为种子数，不把70个条件当作70个独立布局。正式结果先核对完整的种子×比例×方法笛卡尔积，禁止缺项或重复项。第5—7节仅来自本批多'
    '种子实验，已替换旧单种子结果和分析。\n'
    '\n'
    '最终交付v4源码SHA256：`b7c35c7876e1dbbd43814b24d16a4d35ba4c6923f837d606b62114d699826461`。只读依赖SHA256：`e4f620365201939a'
    'f3dd025fa4722aac3c47e92358830159af6317b79dbb5234`。\n'
    '\n'
    '| 方法 | 条件数 | 八件装配成功 | 末步完成件数 | 完成截断步数 | 末步MAP全定位 | 首次MAP截断步数 | 风险AUC | 秒/实际动作 |\n'
    '| --- | --- | --- | --- | --- | --- | --- | --- | --- |\n'
    '| random | 70 | 2 | 1.286 ± 1.957 | 794.757 ± 39.971 | 2 | 794.014 | 0.3064 | 0.6878 |\n'
    '| raster | 70 | 1 | 1.286 ± 1.912 | 797.757 ± 27.132 | 1 | 797.314 | 0.3245 | 0.6043 |\n'
    '| frontier | 70 | 23 | 4.343 ± 3.153 | 720.157 ± 141.582 | 26 | 710.214 | 0.1696 | 0.9167 |\n'
    '| frontier_sweep | 70 | 42 | 6.214 ± 2.978 | 583.429 ± 240.862 | 43 | 568.843 | 0.1030 | 3.0458 |\n'
    '| information_gain | 70 | 26 | 4.957 ± 3.048 | 695.700 ± 157.897 | 28 | 684.043 | 0.1623 | 0.9965 |\n'
    '| information_gain_sweep | 70 | 39 | 5.886 ± 3.024 | 626.986 ± 212.427 | 43 | 612.314 | 0.1036 | 2.9976 |\n'
    '| information_gain_assembly | 70 | 36 | 5.300 ± 3.141 | 636.029 ± 183.194 | 37 | 633.300 | 0.1629 | 1.4586 |\n'
    '| information_gain_assembly_sweep | 70 | 62 | 7.214 ± 2.340 | 510.457 ± 234.774 | 62 | 506.543 | 0.1018 | '
    '4.0837 |\n'
    '\n'
    '扫掠空间审计：扫掠变体仅将已执行下降、旋转及退让/重新接触路径内的材料中心作为自由空间证据；基线的扫掠点数为0。\n'
    '\n'
    '| 方法 | 平均扫掠体素数 | 平均扫掠新颖度 |\n'
    '| --- | --- | --- |\n'
    '| random | 0.0 | 0.0000 |\n'
    '| raster | 0.0 | 0.0000 |\n'
    '| frontier | 0.0 | 0.0000 |\n'
    '| frontier_sweep | 34468.3 | 0.1439 |\n'
    '| information_gain | 0.0 | 0.0000 |\n'
    '| information_gain_sweep | 34285.0 | 0.1331 |\n'
    '| information_gain_assembly | 0.0 | 0.0000 |\n'
    '| information_gain_assembly_sweep | 33932.9 | 0.1727 |\n'
    '\n'
    '未完成的截断步数为预算加1（本批为801），这是失败惩罚，不表示该步真实完成。表格中的±为逐运行样本标准差，不是置信区间；总体跨比例标准差同时包含角色配置与布局差异。完成效率以所有条件的截断均值比较，不用成功子集的均值代'
    '替总体效率。装配进度图阴影及柱图误差线来自先在每个种子内跨比例平均后的种子间标准差；原探索汇总图阴影仍为逐运行总体标准差。\n'
    '\n'
    '![八方法装配进度与完成效率](results_v4/assembly_progress.png)\n'
    '\n'
    '![八方法定位与逐步风险](results_v4/overall_comparison.png)\n'
    '\n'
    '![MAP与在线接受判据](results_v4/localization_reliability.png)\n'
    '\n'
    '![环境不确定性分项](results_v4/uncertainty_components.png)\n'
    '\n'
    '![逐凹凸比例定位对照](results_v4/ratio_comparison.png)\n'
    '\n'
    '![装配尝试失败与计算代价](results_v4/assembly_cost.png)\n'
    '\n'
    '![两种IG预测与装配二值反馈](results_v4/assembly_ig_diagnostics.png)\n'
    '\n'
    '![名义成功、螺旋恢复与内部成本](results_v4/spiral_search_diagnostics.png)\n'
    '\n'
    '![新IG逐步效用与概率校准](results_v4/assembly_utility_comparison.png)\n'
    '\n'
    '![各模板匹配与实际接触点数](results_v4/shape_and_contact_diagnostics.png)\n'
    '\n'
    'random：末步八件定位2/70，首次全定位截断均值794.01步，定位进度AUC 0.3379；八件装配2/70，装配截断均值794.76步。\n'
    '\n'
    'raster：末步八件定位1/70，首次全定位截断均值797.31步，定位进度AUC 0.3383；八件装配1/70，装配截断均值797.76步。\n'
    '\n'
    'frontier：末步八件定位26/70，首次全定位截断均值710.21步，定位进度AUC 0.5807；八件装配23/70，装配截断均值720.16步。\n'
    '\n'
    'frontier_sweep：末步八件定位43/70，首次全定位截断均值568.84步，定位进度AUC 0.7651；八件装配42/70，装配截断均值583.43步。\n'
    '\n'
    'information_gain：末步八件定位28/70，首次全定位截断均值684.04步，定位进度AUC 0.5931；八件装配26/70，装配截断均值695.70步。\n'
    '\n'
    'information_gain_sweep：末步八件定位43/70，首次全定位截断均值612.31步，定位进度AUC 0.7387；八件装配39/70，装配截断均值626.99步。\n'
    '\n'
    'information_gain_assembly：末步八件定位37/70，首次全定位截断均值633.30步，定位进度AUC 0.6144；八件装配36/70，装配截断均值636.03步。\n'
    '\n'
    'information_gain_assembly_sweep：末步八件定位62/70，首次全定位截断均值506.54步，定位进度AUC 0.7788；八件装配62/70，装配截断均值510.46步。\n'
    '\n'
    '本版主要检验三个同名方法加入扫掠信息后的配对变化，详见下文。随机与栅格方法仅提供背景参考。探索加速以首次全定位动作数为主终点；定位进度AUC、末步定位数与装配效率为辅助指标。少用动作不等于策略计算更快，也不等于机械运动时'
    '间更短。\n'
    '\n'
    '![独立种子间的成功率与截断完成步数](results_v4/seed_variability.png)\n'
    '\n'
    'frontier → frontier_sweep：首次全定位截断步数差-141.37，布局bootstrap 95%区间[-264.29, '
    '-27.37]，符号翻转p=0.0547、三比较Holm校正p=0.1641；更快/相同惩罚/更慢=37/22/11。定位数量差+1.043/8，定位进度AUC差+0.1844，风险AUC差-0.0665，装配截断步数差'
    '-136.73，全装配成功次数差+19。本批尚不足以证明扫掠信息加快全场景定位。\n'
    '\n'
    'information_gain → information_gain_sweep：首次全定位截断步数差-71.73，布局bootstrap 95%区间[-193.44, '
    '+47.93]，符号翻转p=0.2891、三比较Holm校正p=0.2891；更快/相同惩罚/更慢=33/20/17。定位数量差+0.700/8，定位进度AUC差+0.1456，风险AUC差-0.0587，装配截断步数差'
    '-68.71，全装配成功次数差+13。本批尚不足以证明扫掠信息加快全场景定位。\n'
    '\n'
    'information_gain_assembly → information_gain_assembly_sweep：首次全定位截断步数差-126.76，布局bootstrap 95%区间[-250.76, '
    '-2.77]，符号翻转p=0.0898、三比较Holm校正p=0.1797；更快/相同惩罚/更慢=45/6/19。定位数量差+1.000/8，定位进度AUC差+0.1644，风险AUC差-0.0612，装配截断步数差-1'
    '25.57，全装配成功次数差+26。本批尚不足以证明扫掠信息加快全场景定位。\n'
    '\n'
    '差值均为加扫掠减去不加扫掠；步数和风险越低越好，定位进度AUC越高越好。先在种子内跨七比例平均，再对10个独立布局重采样10000次；70个条件不作为70个独立布局。共同失败均计801，只表示相同惩罚。未校正的boots'
    'trap区间与Holm校正检验需同时阅读。\n'
    '\n'
    '![扫掠空间三组配对比较](results_v4/swept_space_comparison.png)\n'
    '\n'
    '| 种子 | 方法 | 条件数 | 八件完成次数 | 平均完成件数 | 平均截断完成步数 | 风险AUC |\n'
    '| --- | --- | --- | --- | --- | --- | --- |\n'
    '| 10 | random | 7 | 0 | 0.000 | 801.000 | 0.3575 |\n'
    '| 10 | raster | 7 | 0 | 0.000 | 801.000 | 0.3902 |\n'
    '| 10 | frontier | 7 | 2 | 5.857 | 738.286 | 0.1391 |\n'
    '| 10 | frontier_sweep | 7 | 3 | 7.143 | 629.143 | 0.1077 |\n'
    '| 10 | information_gain | 7 | 3 | 5.143 | 672.143 | 0.1382 |\n'
    '| 10 | information_gain_sweep | 7 | 4 | 7.143 | 662.000 | 0.1084 |\n'
    '| 10 | information_gain_assembly | 7 | 5 | 6.714 | 613.143 | 0.1395 |\n'
    '| 10 | information_gain_assembly_sweep | 7 | 6 | 7.857 | 546.286 | 0.1073 |\n'
    '| 11 | random | 7 | 1 | 1.143 | 756.429 | 0.2924 |\n'
    '| 11 | raster | 7 | 1 | 1.143 | 768.571 | 0.3290 |\n'
    '| 11 | frontier | 7 | 6 | 6.857 | 540.143 | 0.1469 |\n'
    '| 11 | frontier_sweep | 7 | 4 | 5.714 | 703.000 | 0.0874 |\n'
    '| 11 | information_gain | 7 | 6 | 6.857 | 482.143 | 0.1346 |\n'
    '| 11 | information_gain_sweep | 7 | 3 | 3.857 | 715.000 | 0.1017 |\n'
    '| 11 | information_gain_assembly | 7 | 6 | 6.857 | 445.571 | 0.1343 |\n'
    '| 11 | information_gain_assembly_sweep | 7 | 7 | 8.000 | 668.000 | 0.1010 |\n'
    '| 12 | random | 7 | 0 | 0.571 | 801.000 | 0.3468 |\n'
    '| 12 | raster | 7 | 0 | 0.571 | 801.000 | 0.3678 |\n'
    '| 12 | frontier | 7 | 1 | 2.286 | 789.429 | 0.1485 |\n'
    '| 12 | frontier_sweep | 7 | 4 | 4.571 | 476.857 | 0.0982 |\n'
    '| 12 | information_gain | 7 | 2 | 3.000 | 755.714 | 0.1630 |\n'
    '| 12 | information_gain_sweep | 7 | 1 | 3.714 | 726.429 | 0.1028 |\n'
    '| 12 | information_gain_assembly | 7 | 2 | 3.571 | 735.714 | 0.1571 |\n'
    '| 12 | information_gain_assembly_sweep | 7 | 5 | 5.714 | 540.571 | 0.0969 |\n'
    '| 13 | random | 7 | 0 | 1.000 | 801.000 | 0.3121 |\n'
    '| 13 | raster | 7 | 0 | 0.857 | 801.000 | 0.3476 |\n'
    '| 13 | frontier | 7 | 3 | 5.143 | 684.714 | 0.1739 |\n'
    '| 13 | frontier_sweep | 7 | 4 | 5.000 | 467.000 | 0.1056 |\n'
    '| 13 | information_gain | 7 | 1 | 5.286 | 755.571 | 0.1533 |\n'
    '| 13 | information_gain_sweep | 7 | 6 | 7.000 | 387.286 | 0.0908 |\n'
    '| 13 | information_gain_assembly | 7 | 4 | 5.714 | 598.286 | 0.1579 |\n'
    '| 13 | information_gain_assembly_sweep | 7 | 6 | 6.857 | 355.143 | 0.0951 |\n'
    '| 14 | random | 7 | 0 | 1.571 | 801.000 | 0.2608 |\n'
    '| 14 | raster | 7 | 0 | 1.429 | 801.000 | 0.2883 |\n'
    '| 14 | frontier | 7 | 0 | 1.714 | 801.000 | 0.1703 |\n'
    '| 14 | frontier_sweep | 7 | 3 | 3.571 | 700.571 | 0.1293 |\n'
    '| 14 | information_gain | 7 | 1 | 2.714 | 800.143 | 0.1728 |\n'
    '| 14 | information_gain_sweep | 7 | 3 | 3.714 | 776.286 | 0.1193 |\n'
    '| 14 | information_gain_assembly | 7 | 1 | 2.286 | 799.000 | 0.1667 |\n'
    '| 14 | information_gain_assembly_sweep | 7 | 4 | 4.571 | 684.143 | 0.1092 |\n'
    '| 15 | random | 7 | 0 | 2.143 | 801.000 | 0.2938 |\n'
    '| 15 | raster | 7 | 0 | 2.286 | 801.000 | 0.2991 |\n'
    '| 15 | frontier | 7 | 1 | 3.286 | 765.857 | 0.1879 |\n'
    '| 15 | frontier_sweep | 7 | 6 | 7.857 | 473.429 | 0.0970 |\n'
    '| 15 | information_gain | 7 | 2 | 4.857 | 725.571 | 0.1752 |\n'
    '| 15 | information_gain_sweep | 7 | 6 | 7.857 | 434.714 | 0.0984 |\n'
    '| 15 | information_gain_assembly | 7 | 3 | 5.286 | 678.143 | 0.1750 |\n'
    '| 15 | information_gain_assembly_sweep | 7 | 7 | 8.000 | 305.714 | 0.0956 |\n'
    '| 16 | random | 7 | 0 | 3.143 | 801.000 | 0.2534 |\n'
    '| 16 | raster | 7 | 0 | 3.143 | 801.000 | 0.2550 |\n'
    '| 16 | frontier | 7 | 0 | 3.143 | 801.000 | 0.1902 |\n'
    '| 16 | frontier_sweep | 7 | 7 | 8.000 | 301.286 | 0.0860 |\n'
    '| 16 | information_gain | 7 | 2 | 4.857 | 770.429 | 0.1767 |\n'
    '| 16 | information_gain_sweep | 7 | 6 | 7.429 | 511.286 | 0.0862 |\n'
    '| 16 | information_gain_assembly | 7 | 2 | 4.571 | 735.143 | 0.1808 |\n'
    '| 16 | information_gain_assembly_sweep | 7 | 7 | 8.000 | 313.429 | 0.0860 |\n'
    '| 17 | random | 7 | 0 | 2.143 | 801.000 | 0.2694 |\n'
    '| 17 | raster | 7 | 0 | 3.286 | 801.000 | 0.2394 |\n'
    '| 17 | frontier | 7 | 0 | 1.857 | 801.000 | 0.2432 |\n'
    '| 17 | frontier_sweep | 7 | 0 | 5.571 | 801.000 | 0.1122 |\n'
    '| 17 | information_gain | 7 | 0 | 1.857 | 801.000 | 0.2413 |\n'
    '| 17 | information_gain_sweep | 7 | 0 | 3.857 | 801.000 | 0.1106 |\n'
    '| 17 | information_gain_assembly | 7 | 0 | 2.429 | 801.000 | 0.2399 |\n'
    '| 17 | information_gain_assembly_sweep | 7 | 6 | 7.143 | 567.286 | 0.1051 |\n'
    '| 18 | random | 7 | 0 | 0.000 | 801.000 | 0.3295 |\n'
    '| 18 | raster | 7 | 0 | 0.000 | 801.000 | 0.3988 |\n'
    '| 18 | frontier | 7 | 6 | 7.857 | 523.714 | 0.1483 |\n'
    '| 18 | frontier_sweep | 7 | 5 | 7.714 | 561.857 | 0.1100 |\n'
    '| 18 | information_gain | 7 | 3 | 7.429 | 653.286 | 0.1344 |\n'
    '| 18 | information_gain_sweep | 7 | 6 | 7.857 | 513.714 | 0.1157 |\n'
    '| 18 | information_gain_assembly | 7 | 7 | 8.000 | 426.714 | 0.1415 |\n'
    '| 18 | information_gain_assembly_sweep | 7 | 7 | 8.000 | 480.857 | 0.1205 |\n'
    '| 19 | random | 7 | 1 | 1.143 | 783.143 | 0.3480 |\n'
    '| 19 | raster | 7 | 0 | 0.143 | 801.000 | 0.3300 |\n'
    '| 19 | frontier | 7 | 4 | 5.429 | 756.429 | 0.1475 |\n'
    '| 19 | frontier_sweep | 7 | 6 | 7.000 | 720.143 | 0.0969 |\n'
    '| 19 | information_gain | 7 | 6 | 7.571 | 541.000 | 0.1335 |\n'
    '| 19 | information_gain_sweep | 7 | 4 | 6.429 | 742.143 | 0.1017 |\n'
    '| 19 | information_gain_assembly | 7 | 6 | 7.571 | 527.571 | 0.1365 |\n'
    '| 19 | information_gain_assembly_sweep | 7 | 7 | 8.000 | 643.143 | 0.1006 |\n'
    '\n'
    '![全部种子逐件成功时刻与实际夹持零件审计](results_v4/tool_switching_audit.png)\n'
    '\n'
    '\n'
    '\n'
    '### 5.1. 扫掠信息是否加快探索\n'
    '\n'
    '| 基线方法 | 首次全定位截断均值差/步 | 相对基线变化 | Holm校正p |\n'
    '| --- | --- | --- | --- |\n'
    '| frontier | -141.37 | -19.91% | 0.1641 |\n'
    '| information_gain | -71.73 | -10.49% | 0.2891 |\n'
    '| information_gain_assembly | -126.76 | -20.02% | 0.1797 |\n'
    '\n'
    '总体推断以三组配对检验为准。占据熵代理优先探索未扫过的体积，这些体积未必能减少模板或位姿歧义；额外空闲样本也会改变有界拟合样本的组成。两种变化在本实验中同时启用，因此不能单独归因于评分或拟合。全域发现和选簇总体调度保留，'
    '姿态选择、局部评分及后端自由空间约束已更新；有限地图、36层表面预测和2 mm网格仍存在近似。这些机制可以解释为何增加可验证证据不保证减少动作，开发集另做范围、密度、调度和重新拟合配置比较；它不隔离扫掠的每个内部机制。\n'
    '\n'
    '独立布局只有10个；bootstrap区间未作同时区间校正，精确符号翻转检验具有不同有限样本性质。若二者判断不一致，不能只选择有利结果。首次全定位是首次经过阈值，末步全定位衡量最终状态，早期定位可能回退；801是失败惩罚'
    '而非真实完成时刻。固定初始工具、固定权重及当前八种工具的结论不能推广为任意机器人场景。\n'
    '\n'
    '按预定主终点与Holm校正，本批没有足够证据证明三种扫掠变体中的任何一种显著加快首次全定位。 '
    '首次全定位截断均值最低的方法为`information_gain_assembly_sweep`；这是描述性排序，不是对八方法全部两两比较的显著性结论。\n'
    '\n'
    '\n'
    '\n'
    '### 5.2. 独立开发种子的多方案比较\n'
    '\n'
    '开发使用种子30、31，凸体数1、4、7，两种装配IG，每次完整800步上限；六配置共72次，与正式种子10—19分离。选择规则预先固定为两方法12条件的末步全定位总次数最大，并列时首次全定位截断均值最小，再并列时总装配'
    '件数最大；不按正式种子表现挑选。每个配置每方法只有6条件、2个独立布局，不能作为显著性证据。\n'
    '\n'
    '| 配置 | 方法 | 次数 | 末步全定位 | 全装配 | 首次定位截断步 | 平均装配件数 |\n'
    '| --- | --- | --- | --- | --- | --- | --- |\n'
    '| adaptive | information_gain_assembly | 6 | 1 | 1 | 752.167 | 3.000 |\n'
    '| adaptive | information_gain_assembly_sweep | 6 | 4 | 4 | 391.000 | 5.500 |\n'
    '| baseline | information_gain_assembly | 6 | 1 | 1 | 749.500 | 4.667 |\n'
    '| baseline | information_gain_assembly_sweep | 6 | 5 | 5 | 404.167 | 6.833 |\n'
    '| combined | information_gain_assembly | 6 | 2 | 2 | 724.000 | 5.333 |\n'
    '| combined | information_gain_assembly_sweep | 6 | 4 | 4 | 433.000 | 6.000 |\n'
    '| dense | information_gain_assembly | 6 | 2 | 2 | 659.667 | 4.333 |\n'
    '| dense | information_gain_assembly_sweep | 6 | 5 | 5 | 371.667 | 7.833 |\n'
    '| range | information_gain_assembly | 6 | 1 | 1 | 743.500 | 4.167 |\n'
    '| range | information_gain_assembly_sweep | 6 | 4 | 4 | 473.000 | 6.667 |\n'
    '| refit | information_gain_assembly | 6 | 4 | 4 | 694.500 | 6.500 |\n'
    '| refit | information_gain_assembly_sweep | 6 | 5 | 5 | 367.333 | 6.667 |\n'
    '\n'
    '![独立开发集配置比较](results_v4/v4_development_profiles.png)\n'
    '\n'
    '### 5.3. 与v3装配IG的配对正式复验\n'
    '\n'
    '额外重跑v3两种装配IG各70次，共140次，只用于相同条件对照，不混入主表560次。以布局种子为独立单位，先平均七种比例，再做1024种精确符号翻转。两方法×末步全定位率/首次全定位截断步数共四个主要检验做Holm校正'
    '；其他指标为探索性。95%区间为10个种子均值的bootstrap，未作同时区间校正。\n'
    '\n'
    '| 方法 | 指标 | v4−v3 | 95%区间 | 精确p | 主要检验Holm p |\n'
    '| --- | --- | --- | --- | --- | --- |\n'
    '| information_gain_assembly | final_complete | +0.1000 | [+0.0000, +0.2143] | 0.2500 | 0.2500 |\n'
    '| information_gain_assembly | assembly_complete | +0.1000 | [+0.0000, +0.2143] | 0.2500 | 探索性 |\n'
    '| information_gain_assembly | first | -48.2000 | [-92.9146, -12.3425] | 0.0312 | 0.0938 |\n'
    '| information_gain_assembly | completion | -48.2571 | [-92.6571, -12.5854] | 0.0312 | 探索性 |\n'
    '| information_gain_assembly | final_located | +0.2429 | [+0.0429, +0.4571] | 0.0781 | 探索性 |\n'
    '| information_gain_assembly | assembled_count | +0.1143 | [-0.1714, +0.3714] | 0.5391 | 探索性 |\n'
    '| information_gain_assembly_sweep | final_complete | +0.2714 | [+0.1000, +0.4571] | 0.0234 | 0.0938 |\n'
    '| information_gain_assembly_sweep | assembly_complete | +0.2714 | [+0.1000, +0.4571] | 0.0234 | 探索性 |\n'
    '| information_gain_assembly_sweep | first | -79.9429 | [-137.7750, -18.6264] | 0.0469 | 0.0938 |\n'
    '| information_gain_assembly_sweep | completion | -79.7000 | [-137.1589, -18.8264] | 0.0469 | 探索性 |\n'
    '| information_gain_assembly_sweep | final_located | +0.5000 | [+0.1571, +0.9143] | 0.0312 | 探索性 |\n'
    '| information_gain_assembly_sweep | assembled_count | +1.0000 | [+0.2857, +1.7000] | 0.0391 | 探索性 |\n'
    '\n'
    '`information_gain_assembly`：成功率描述性提高，但没有校正后显著证据；截断步数描述性下降，但没有校正后显著证据。\n'
    '\n'
    '`information_gain_assembly_sweep`：成功率描述性提高，但没有校正后显著证据；截断步数描述性下降，但没有校正后显著证据。\n'
    '\n'
    '\n'
    '\n'
    '![v4与v3配对复验](results_v4/v4_against_v3.png)\n'
    '\n'
    '![低成功率种子对照](results_v4/v4_low_seed_comparison.png)\n'
    '\n'
    '| 种子 | 方法 | v3全定位/7 | v4全定位/7 | v3全装配/7 | v4全装配/7 | v3平均装配件数 | v4平均装配件数 |\n'
    '| --- | --- | --- | --- | --- | --- | --- | --- |\n'
    '| 10 | information_gain_assembly | 5 | 5 | 4 | 5 | 6.143 | 6.714 |\n'
    '| 10 | information_gain_assembly_sweep | 6 | 6 | 6 | 6 | 7.857 | 7.857 |\n'
    '| 11 | information_gain_assembly | 6 | 6 | 6 | 6 | 6.857 | 6.857 |\n'
    '| 11 | information_gain_assembly_sweep | 5 | 7 | 5 | 7 | 5.857 | 8.000 |\n'
    '| 12 | information_gain_assembly | 2 | 3 | 2 | 2 | 3.429 | 3.571 |\n'
    '| 12 | information_gain_assembly_sweep | 3 | 5 | 3 | 5 | 5.286 | 5.714 |\n'
    '| 13 | information_gain_assembly | 1 | 4 | 1 | 4 | 5.143 | 5.714 |\n'
    '| 13 | information_gain_assembly_sweep | 7 | 6 | 7 | 6 | 8.000 | 6.857 |\n'
    '| 14 | information_gain_assembly | 2 | 1 | 2 | 1 | 3.000 | 2.286 |\n'
    '| 14 | information_gain_assembly_sweep | 2 | 4 | 2 | 4 | 3.143 | 4.571 |\n'
    '| 15 | information_gain_assembly | 2 | 3 | 2 | 3 | 5.143 | 5.286 |\n'
    '| 15 | information_gain_assembly_sweep | 4 | 7 | 4 | 7 | 5.857 | 8.000 |\n'
    '| 16 | information_gain_assembly | 2 | 2 | 2 | 2 | 5.143 | 4.571 |\n'
    '| 16 | information_gain_assembly_sweep | 7 | 7 | 7 | 7 | 8.000 | 8.000 |\n'
    '| 17 | information_gain_assembly | 0 | 0 | 0 | 0 | 1.857 | 2.429 |\n'
    '| 17 | information_gain_assembly_sweep | 0 | 6 | 0 | 6 | 4.286 | 7.143 |\n'
    '| 18 | information_gain_assembly | 4 | 7 | 4 | 7 | 7.571 | 8.000 |\n'
    '| 18 | information_gain_assembly_sweep | 3 | 7 | 3 | 7 | 6.857 | 8.000 |\n'
    '| 19 | information_gain_assembly | 6 | 6 | 6 | 6 | 7.571 | 7.571 |\n'
    '| 19 | information_gain_assembly_sweep | 6 | 7 | 6 | 7 | 7.000 | 8.000 |\n'
    '\n'
    '`information_gain_assembly`：末步全定位30/70→37/70；全装配29/70→36/70；首次定位截断均值681.500→633.300。\n'
    '\n'
    '`information_gain_assembly_sweep`：末步全定位43/70→62/70；全装配43/70→62/70；首次定位截断均值586.486→506.543。\n'
    '\n'
    '\n'
    '\n'
    '## 6. 逐比例结果与回放入口\n'
    '\n'
    '### 孔:凸 = 7:1\n'
    '\n'
    '| 方法 | 运行数 | 八件完成次数 | 首次MAP截断步数 | 装配截断步数 | 末步MAP正确/8 | 完成/8 | 平均尝试 | 平均失败 | 风险AUC |\n'
    '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n'
    '| random | 10 | 0 | 801.000 ± 0.000 | 801.000 ± 0.000 | 1.600 ± 0.843 | 0.100 ± 0.316 | 15.00 | 14.90 | '
    '0.4477 |\n'
    '| raster | 10 | 0 | 801.000 ± 0.000 | 801.000 ± 0.000 | 1.700 ± 0.675 | 0.200 ± 0.632 | 9.20 | 9.00 | 0.4768 '
    '|\n'
    '| frontier | 10 | 3 | 754.300 ± 98.885 | 761.300 ± 92.928 | 6.600 ± 2.119 | 3.300 ± 3.683 | 27.20 | 23.90 | '
    '0.1910 |\n'
    '| frontier_sweep | 10 | 4 | 670.300 ± 199.472 | 682.800 ± 194.419 | 7.300 ± 0.823 | 5.200 ± 3.490 | 44.90 | '
    '39.70 | 0.1410 |\n'
    '| information_gain | 10 | 3 | 735.500 ± 121.619 | 746.100 ± 114.573 | 6.600 ± 2.119 | 4.900 ± 3.348 | 34.80 | '
    '29.90 | 0.1854 |\n'
    '| information_gain_sweep | 10 | 4 | 707.200 ± 163.316 | 722.900 ± 154.241 | 6.900 ± 1.595 | 5.300 ± 3.368 | '
    '40.80 | 35.50 | 0.1418 |\n'
    '| information_gain_assembly | 10 | 5 | 671.600 ± 162.447 | 673.100 ± 162.168 | 6.600 ± 2.221 | 4.100 ± 4.122 '
    '| 32.20 | 28.10 | 0.1822 |\n'
    '| information_gain_assembly_sweep | 10 | 8 | 664.600 ± 161.949 | 668.500 ± 162.436 | 7.700 ± 0.675 | 6.400 ± '
    '3.373 | 42.30 | 35.90 | 0.1387 |\n'
    '\n'
    'frontier → frontier_sweep：首次全定位截断均值差-84.00步，更快/相同惩罚/更慢=4/5/1，末步定位数差+0.70/8，定位进度AUC差+0.1577，八件装配成功次数差+1。\n'
    '\n'
    'information_gain → information_gain_sweep：首次全定位截断均值差-28.30步，更快/相同惩罚/更慢=4/4/2，末步定位数差+0.30/8，定位进度AUC差+0.1031，八件装'
    '配成功次数差+1。\n'
    '\n'
    'information_gain_assembly → information_gain_assembly_sweep：首次全定位截断均值差-7.00步，更快/相同惩罚/更慢=6/1/3，末步定位数差+1.10/8，定位'
    '进度AUC差+0.1053，八件装配成功次数差+3。\n'
    '\n'
    '差值为扫掠版减去对应基线；共同未完成记同样的预算加1惩罚，不表示实际完成时间相同。各比例只作描述性分解，总体推断以第5节按布局聚类的三组主比较为准。\n'
    '\n'
    '逐种子完成步数（未完成按801记入截断均值）：\n'
    '\n'
    '| 种子 | random | raster | frontier | frontier_sweep | information_gain | information_gain_sweep | '
    'information_gain_assembly | information_gain_assembly_sweep |\n'
    '| --- | --- | --- | --- | --- | --- | --- | --- | --- |\n'
    '| 10 | 未完成 | 未完成 | 779 | 未完成 | 未完成 | 773 | 768 | 752 |\n'
    '| 11 | 未完成 | 未完成 | 未完成 | 未完成 | 未完成 | 未完成 | 未完成 | 796 |\n'
    '| 12 | 未完成 | 未完成 | 720 | 286 | 504 | 未完成 | 未完成 | 517 |\n'
    '| 13 | 未完成 | 未完成 | 未完成 | 未完成 | 未完成 | 369 | 435 | 未完成 |\n'
    '| 14 | 未完成 | 未完成 | 未完成 | 未完成 | 未完成 | 未完成 | 未完成 | 未完成 |\n'
    '| 15 | 未完成 | 未完成 | 未完成 | 未完成 | 未完成 | 未完成 | 545 | 282 |\n'
    '| 16 | 未完成 | 未完成 | 未完成 | 456 | 794 | 775 | 未完成 | 710 |\n'
    '| 17 | 未完成 | 未完成 | 未完成 | 未完成 | 未完成 | 未完成 | 未完成 | 663 |\n'
    '| 18 | 未完成 | 未完成 | 507 | 492 | 未完成 | 506 | 439 | 633 |\n'
    '| 19 | 未完成 | 未完成 | 未完成 | 788 | 556 | 未完成 | 539 | 730 |\n'
    '\n'
    '以下环境图、末态对照和动图固定为首个种子10的代表回放；上面的统计及进度图包含全部10次/方法实验，代表回放不能代替总体统计。\n'
    '\n'
    '![当前比例的八类环境几何](results_v4/holes_7_solids_1/environment_geometry.png)\n'
    '\n'
    '![八方法最终探索与装配状态](results_v4/holes_7_solids_1/scene_comparison.png)\n'
    '\n'
    '![该比例逐步装配确认](results_v4/holes_7_solids_1/assembly_progress.png)\n'
    '\n'
    '![该比例螺旋内部成本](results_v4/holes_7_solids_1/spiral_search_diagnostics.png)\n'
    '\n'
    '![该比例新IG效用比较](results_v4/holes_7_solids_1/assembly_utility_comparison.png)\n'
    '\n'
    '[random动图](results_v4/holes_7_solids_1/exploration_random.gif) · '
    '[raster动图](results_v4/holes_7_solids_1/exploration_raster.gif) · '
    '[frontier动图](results_v4/holes_7_solids_1/exploration_frontier.gif) · '
    '[frontier_sweep动图](results_v4/holes_7_solids_1/exploration_frontier_sweep.gif) · '
    '[information_gain动图](results_v4/holes_7_solids_1/exploration_information_gain.gif) · '
    '[information_gain_sweep动图](results_v4/holes_7_solids_1/exploration_information_gain_sweep.gif) · '
    '[information_gain_assembly动图](results_v4/holes_7_solids_1/exploration_information_gain_assembly.gif) · '
    '[information_gain_assembly_sweep动图](results_v4/holes_7_solids_1/exploration_information_gain_assembly_sweep.gi'
    'f)\n'
    '\n'
    '### 孔:凸 = 6:2\n'
    '\n'
    '| 方法 | 运行数 | 八件完成次数 | 首次MAP截断步数 | 装配截断步数 | 末步MAP正确/8 | 完成/8 | 平均尝试 | 平均失败 | 风险AUC |\n'
    '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n'
    '| random | 10 | 0 | 801.000 ± 0.000 | 801.000 ± 0.000 | 2.300 ± 0.949 | 0.300 ± 0.675 | 13.10 | 12.80 | '
    '0.3866 |\n'
    '| raster | 10 | 0 | 801.000 ± 0.000 | 801.000 ± 0.000 | 2.400 ± 1.075 | 0.400 ± 0.843 | 7.50 | 7.10 | 0.4119 '
    '|\n'
    '| frontier | 10 | 3 | 729.200 ± 141.573 | 739.400 ± 129.627 | 6.300 ± 2.359 | 3.700 ± 3.368 | 25.40 | 21.70 | '
    '0.1765 |\n'
    '| frontier_sweep | 10 | 6 | 611.700 ± 236.039 | 626.000 ± 231.301 | 7.200 ± 1.317 | 5.800 ± 3.360 | 42.80 | '
    '37.00 | 0.1192 |\n'
    '| information_gain | 10 | 3 | 696.500 ± 170.246 | 704.100 ± 157.408 | 6.200 ± 2.150 | 4.400 ± 3.471 | 33.80 | '
    '29.40 | 0.1736 |\n'
    '| information_gain_sweep | 10 | 5 | 620.000 ± 225.412 | 636.300 ± 214.099 | 7.600 ± 0.516 | 6.800 ± 2.440 | '
    '46.60 | 39.80 | 0.1191 |\n'
    '| information_gain_assembly | 10 | 7 | 572.700 ± 161.334 | 574.700 ± 160.144 | 7.200 ± 1.874 | 5.800 ± 3.584 '
    '| 33.70 | 27.90 | 0.1715 |\n'
    '| information_gain_assembly_sweep | 10 | 9 | 511.800 ± 235.054 | 515.200 ± 235.555 | 7.900 ± 0.316 | 7.200 ± '
    '2.530 | 35.80 | 28.60 | 0.1200 |\n'
    '\n'
    'frontier → frontier_sweep：首次全定位截断均值差-117.50步，更快/相同惩罚/更慢=6/2/2，末步定位数差+0.90/8，定位进度AUC差+0.1830，八件装配成功次数差+3。\n'
    '\n'
    'information_gain → information_gain_sweep：首次全定位截断均值差-76.50步，更快/相同惩罚/更慢=5/4/1，末步定位数差+1.40/8，定位进度AUC差+0.1737，八件装'
    '配成功次数差+2。\n'
    '\n'
    'information_gain_assembly → information_gain_assembly_sweep：首次全定位截断均值差-60.90步，更快/相同惩罚/更慢=6/1/3，末步定位数差+0.70/8，定'
    '位进度AUC差+0.1529，八件装配成功次数差+2。\n'
    '\n'
    '差值为扫掠版减去对应基线；共同未完成记同样的预算加1惩罚，不表示实际完成时间相同。各比例只作描述性分解，总体推断以第5节按布局聚类的三组主比较为准。\n'
    '\n'
    '逐种子完成步数（未完成按801记入截断均值）：\n'
    '\n'
    '| 种子 | random | raster | frontier | frontier_sweep | information_gain | information_gain_sweep | '
    'information_gain_assembly | information_gain_assembly_sweep |\n'
    '| --- | --- | --- | --- | --- | --- | --- | --- | --- |\n'
    '| 10 | 未完成 | 未完成 | 未完成 | 540 | 未完成 | 795 | 未完成 | 767 |\n'
    '| 11 | 未完成 | 未完成 | 800 | 未完成 | 454 | 381 | 467 | 789 |\n'
    '| 12 | 未完成 | 未完成 | 未完成 | 282 | 未完成 | 未完成 | 442 | 293 |\n'
    '| 13 | 未完成 | 未完成 | 499 | 未完成 | 未完成 | 388 | 447 | 364 |\n'
    '| 14 | 未完成 | 未完成 | 未完成 | 未完成 | 未完成 | 未完成 | 未完成 | 未完成 |\n'
    '| 15 | 未完成 | 未完成 | 未完成 | 752 | 451 | 325 | 470 | 259 |\n'
    '| 16 | 未完成 | 未完成 | 未完成 | 215 | 未完成 | 469 | 537 | 242 |\n'
    '| 17 | 未完成 | 未完成 | 未完成 | 未完成 | 未完成 | 未完成 | 未完成 | 394 |\n'
    '| 18 | 未完成 | 未完成 | 488 | 478 | 未完成 | 未完成 | 440 | 500 |\n'
    '| 19 | 未完成 | 未完成 | 未完成 | 789 | 529 | 未完成 | 541 | 743 |\n'
    '\n'
    '以下环境图、末态对照和动图固定为首个种子10的代表回放；上面的统计及进度图包含全部10次/方法实验，代表回放不能代替总体统计。\n'
    '\n'
    '![当前比例的八类环境几何](results_v4/holes_6_solids_2/environment_geometry.png)\n'
    '\n'
    '![八方法最终探索与装配状态](results_v4/holes_6_solids_2/scene_comparison.png)\n'
    '\n'
    '![该比例逐步装配确认](results_v4/holes_6_solids_2/assembly_progress.png)\n'
    '\n'
    '![该比例螺旋内部成本](results_v4/holes_6_solids_2/spiral_search_diagnostics.png)\n'
    '\n'
    '![该比例新IG效用比较](results_v4/holes_6_solids_2/assembly_utility_comparison.png)\n'
    '\n'
    '[random动图](results_v4/holes_6_solids_2/exploration_random.gif) · '
    '[raster动图](results_v4/holes_6_solids_2/exploration_raster.gif) · '
    '[frontier动图](results_v4/holes_6_solids_2/exploration_frontier.gif) · '
    '[frontier_sweep动图](results_v4/holes_6_solids_2/exploration_frontier_sweep.gif) · '
    '[information_gain动图](results_v4/holes_6_solids_2/exploration_information_gain.gif) · '
    '[information_gain_sweep动图](results_v4/holes_6_solids_2/exploration_information_gain_sweep.gif) · '
    '[information_gain_assembly动图](results_v4/holes_6_solids_2/exploration_information_gain_assembly.gif) · '
    '[information_gain_assembly_sweep动图](results_v4/holes_6_solids_2/exploration_information_gain_assembly_sweep.gi'
    'f)\n'
    '\n'
    '### 孔:凸 = 5:3\n'
    '\n'
    '| 方法 | 运行数 | 八件完成次数 | 首次MAP截断步数 | 装配截断步数 | 末步MAP正确/8 | 完成/8 | 平均尝试 | 平均失败 | 风险AUC |\n'
    '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n'
    '| random | 10 | 0 | 801.000 ± 0.000 | 801.000 ± 0.000 | 3.300 ± 1.160 | 0.500 ± 0.850 | 18.70 | 18.20 | '
    '0.3423 |\n'
    '| raster | 10 | 0 | 801.000 ± 0.000 | 801.000 ± 0.000 | 3.100 ± 0.738 | 0.700 ± 1.160 | 7.00 | 6.30 | 0.3508 '
    '|\n'
    '| frontier | 10 | 4 | 687.800 ± 176.746 | 700.700 ± 163.980 | 6.400 ± 2.171 | 4.300 ± 3.401 | 23.40 | 19.10 | '
    '0.1811 |\n'
    '| frontier_sweep | 10 | 4 | 654.100 ± 214.677 | 664.700 ± 204.800 | 7.300 ± 0.675 | 5.400 ± 3.534 | 38.00 | '
    '32.60 | 0.1157 |\n'
    '| information_gain | 10 | 1 | 760.800 ± 127.124 | 764.500 ± 115.423 | 6.000 ± 1.944 | 3.400 ± 3.134 | 27.10 | '
    '23.70 | 0.1655 |\n'
    '| information_gain_sweep | 10 | 5 | 662.700 ± 226.177 | 670.700 ± 222.499 | 6.700 ± 1.567 | 4.700 ± 3.653 | '
    '24.10 | 19.40 | 0.1064 |\n'
    '| information_gain_assembly | 10 | 4 | 687.600 ± 180.749 | 689.400 ± 179.520 | 6.400 ± 2.011 | 4.500 ± 3.342 '
    '| 22.00 | 17.50 | 0.1678 |\n'
    '| information_gain_assembly_sweep | 10 | 8 | 577.300 ± 193.678 | 580.300 ± 193.529 | 7.800 ± 0.422 | 6.400 ± '
    '3.373 | 31.90 | 25.50 | 0.1058 |\n'
    '\n'
    'frontier → frontier_sweep：首次全定位截断均值差-33.70步，更快/相同惩罚/更慢=3/4/3，末步定位数差+0.90/8，定位进度AUC差+0.1612，八件装配成功次数差+0。\n'
    '\n'
    'information_gain → information_gain_sweep：首次全定位截断均值差-98.10步，更快/相同惩罚/更慢=4/5/1，末步定位数差+0.70/8，定位进度AUC差+0.1218，八件装'
    '配成功次数差+4。\n'
    '\n'
    'information_gain_assembly → information_gain_assembly_sweep：首次全定位截断均值差-110.30步，更快/相同惩罚/更慢=5/2/3，末步定位数差+1.40/8，'
    '定位进度AUC差+0.1716，八件装配成功次数差+4。\n'
    '\n'
    '差值为扫掠版减去对应基线；共同未完成记同样的预算加1惩罚，不表示实际完成时间相同。各比例只作描述性分解，总体推断以第5节按布局聚类的三组主比较为准。\n'
    '\n'
    '逐种子完成步数（未完成按801记入截断均值）：\n'
    '\n'
    '| 种子 | random | raster | frontier | frontier_sweep | information_gain | information_gain_sweep | '
    'information_gain_assembly | information_gain_assembly_sweep |\n'
    '| --- | --- | --- | --- | --- | --- | --- | --- | --- |\n'
    '| 10 | 未完成 | 未完成 | 未完成 | 未完成 | 未完成 | 未完成 | 798 | 488 |\n'
    '| 11 | 未完成 | 未完成 | 398 | 411 | 436 | 768 | 399 | 769 |\n'
    '| 12 | 未完成 | 未完成 | 未完成 | 未完成 | 未完成 | 未完成 | 未完成 | 未完成 |\n'
    '| 13 | 未完成 | 未完成 | 534 | 未完成 | 未完成 | 未完成 | 456 | 486 |\n'
    '| 14 | 未完成 | 未完成 | 未完成 | 未完成 | 未完成 | 未完成 | 未完成 | 未完成 |\n'
    '| 15 | 未完成 | 未完成 | 未完成 | 485 | 未完成 | 266 | 未完成 | 412 |\n'
    '| 16 | 未完成 | 未完成 | 未完成 | 254 | 未完成 | 242 | 未完成 | 221 |\n'
    '| 17 | 未完成 | 未完成 | 未完成 | 未完成 | 未完成 | 未完成 | 未完成 | 685 |\n'
    '| 18 | 未完成 | 未完成 | 471 | 未完成 | 未完成 | 718 | 435 | 475 |\n'
    '| 19 | 未完成 | 未完成 | 798 | 691 | 未完成 | 708 | 未完成 | 665 |\n'
    '\n'
    '以下环境图、末态对照和动图固定为首个种子10的代表回放；上面的统计及进度图包含全部10次/方法实验，代表回放不能代替总体统计。\n'
    '\n'
    '![当前比例的八类环境几何](results_v4/holes_5_solids_3/environment_geometry.png)\n'
    '\n'
    '![八方法最终探索与装配状态](results_v4/holes_5_solids_3/scene_comparison.png)\n'
    '\n'
    '![该比例逐步装配确认](results_v4/holes_5_solids_3/assembly_progress.png)\n'
    '\n'
    '![该比例螺旋内部成本](results_v4/holes_5_solids_3/spiral_search_diagnostics.png)\n'
    '\n'
    '![该比例新IG效用比较](results_v4/holes_5_solids_3/assembly_utility_comparison.png)\n'
    '\n'
    '[random动图](results_v4/holes_5_solids_3/exploration_random.gif) · '
    '[raster动图](results_v4/holes_5_solids_3/exploration_raster.gif) · '
    '[frontier动图](results_v4/holes_5_solids_3/exploration_frontier.gif) · '
    '[frontier_sweep动图](results_v4/holes_5_solids_3/exploration_frontier_sweep.gif) · '
    '[information_gain动图](results_v4/holes_5_solids_3/exploration_information_gain.gif) · '
    '[information_gain_sweep动图](results_v4/holes_5_solids_3/exploration_information_gain_sweep.gif) · '
    '[information_gain_assembly动图](results_v4/holes_5_solids_3/exploration_information_gain_assembly.gif) · '
    '[information_gain_assembly_sweep动图](results_v4/holes_5_solids_3/exploration_information_gain_assembly_sweep.gi'
    'f)\n'
    '\n'
    '### 孔:凸 = 4:4\n'
    '\n'
    '| 方法 | 运行数 | 八件完成次数 | 首次MAP截断步数 | 装配截断步数 | 末步MAP正确/8 | 完成/8 | 平均尝试 | 平均失败 | 风险AUC |\n'
    '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n'
    '| random | 10 | 0 | 801.000 ± 0.000 | 801.000 ± 0.000 | 4.000 ± 0.943 | 1.100 ± 1.524 | 15.50 | 14.40 | '
    '0.3005 |\n'
    '| raster | 10 | 0 | 801.000 ± 0.000 | 801.000 ± 0.000 | 3.300 ± 0.949 | 0.800 ± 1.135 | 13.40 | 12.60 | '
    '0.3188 |\n'
    '| frontier | 10 | 4 | 686.900 ± 174.816 | 698.900 ± 162.717 | 6.100 ± 2.079 | 4.700 ± 3.368 | 23.20 | 18.50 | '
    '0.1657 |\n'
    '| frontier_sweep | 10 | 6 | 588.000 ± 234.558 | 604.400 ± 227.588 | 7.400 ± 0.966 | 6.300 ± 3.093 | 31.00 | '
    '24.70 | 0.1023 |\n'
    '| information_gain | 10 | 5 | 637.400 ± 207.133 | 653.600 ± 190.058 | 6.500 ± 2.014 | 5.400 ± 3.239 | 24.30 | '
    '18.90 | 0.1592 |\n'
    '| information_gain_sweep | 10 | 5 | 642.000 ± 188.851 | 655.000 ± 180.904 | 7.200 ± 1.229 | 5.100 ± 3.604 | '
    '28.40 | 23.30 | 0.0983 |\n'
    '| information_gain_assembly | 10 | 5 | 601.100 ± 211.483 | 605.100 ± 207.282 | 6.400 ± 2.011 | 5.000 ± 3.266 '
    '| 22.20 | 17.20 | 0.1630 |\n'
    '| information_gain_assembly_sweep | 10 | 8 | 567.200 ± 259.470 | 570.900 ± 258.336 | 7.800 ± 0.422 | 7.100 ± '
    '2.514 | 37.80 | 30.70 | 0.0951 |\n'
    '\n'
    'frontier → frontier_sweep：首次全定位截断均值差-98.90步，更快/相同惩罚/更慢=4/4/2，末步定位数差+1.30/8，定位进度AUC差+0.1719，八件装配成功次数差+2。\n'
    '\n'
    'information_gain → information_gain_sweep：首次全定位截断均值差+4.60步，更快/相同惩罚/更慢=4/2/4，末步定位数差+0.70/8，定位进度AUC差+0.1571，八件装配'
    '成功次数差+0。\n'
    '\n'
    'information_gain_assembly → information_gain_assembly_sweep：首次全定位截断均值差-33.90步，更快/相同惩罚/更慢=5/1/4，末步定位数差+1.40/8，定'
    '位进度AUC差+0.1688，八件装配成功次数差+3。\n'
    '\n'
    '差值为扫掠版减去对应基线；共同未完成记同样的预算加1惩罚，不表示实际完成时间相同。各比例只作描述性分解，总体推断以第5节按布局聚类的三组主比较为准。\n'
    '\n'
    '逐种子完成步数（未完成按801记入截断均值）：\n'
    '\n'
    '| 种子 | random | raster | frontier | frontier_sweep | information_gain | information_gain_sweep | '
    'information_gain_assembly | information_gain_assembly_sweep |\n'
    '| --- | --- | --- | --- | --- | --- | --- | --- | --- |\n'
    '| 10 | 未完成 | 未完成 | 未完成 | 未完成 | 427 | 未完成 | 397 | 未完成 |\n'
    '| 11 | 未完成 | 未完成 | 391 | 735 | 424 | 未完成 | 385 | 788 |\n'
    '| 12 | 未完成 | 未完成 | 未完成 | 未完成 | 未完成 | 未完成 | 未完成 | 未完成 |\n'
    '| 13 | 未完成 | 未完成 | 556 | 249 | 483 | 366 | 447 | 352 |\n'
    '| 14 | 未完成 | 未完成 | 未完成 | 未完成 | 795 | 未完成 | 未完成 | 193 |\n'
    '| 15 | 未完成 | 未完成 | 未完成 | 429 | 未完成 | 502 | 未完成 | 338 |\n'
    '| 16 | 未完成 | 未完成 | 未完成 | 259 | 未完成 | 444 | 未完成 | 231 |\n'
    '| 17 | 未完成 | 未完成 | 未完成 | 未完成 | 未完成 | 未完成 | 未完成 | 788 |\n'
    '| 18 | 未完成 | 未完成 | 464 | 491 | 未完成 | 487 | 428 | 741 |\n'
    '| 19 | 未完成 | 未完成 | 772 | 677 | 402 | 746 | 389 | 676 |\n'
    '\n'
    '以下环境图、末态对照和动图固定为首个种子10的代表回放；上面的统计及进度图包含全部10次/方法实验，代表回放不能代替总体统计。\n'
    '\n'
    '![当前比例的八类环境几何](results_v4/holes_4_solids_4/environment_geometry.png)\n'
    '\n'
    '![八方法最终探索与装配状态](results_v4/holes_4_solids_4/scene_comparison.png)\n'
    '\n'
    '![该比例逐步装配确认](results_v4/holes_4_solids_4/assembly_progress.png)\n'
    '\n'
    '![该比例螺旋内部成本](results_v4/holes_4_solids_4/spiral_search_diagnostics.png)\n'
    '\n'
    '![该比例新IG效用比较](results_v4/holes_4_solids_4/assembly_utility_comparison.png)\n'
    '\n'
    '[random动图](results_v4/holes_4_solids_4/exploration_random.gif) · '
    '[raster动图](results_v4/holes_4_solids_4/exploration_raster.gif) · '
    '[frontier动图](results_v4/holes_4_solids_4/exploration_frontier.gif) · '
    '[frontier_sweep动图](results_v4/holes_4_solids_4/exploration_frontier_sweep.gif) · '
    '[information_gain动图](results_v4/holes_4_solids_4/exploration_information_gain.gif) · '
    '[information_gain_sweep动图](results_v4/holes_4_solids_4/exploration_information_gain_sweep.gif) · '
    '[information_gain_assembly动图](results_v4/holes_4_solids_4/exploration_information_gain_assembly.gif) · '
    '[information_gain_assembly_sweep动图](results_v4/holes_4_solids_4/exploration_information_gain_assembly_sweep.gi'
    'f)\n'
    '\n'
    '### 孔:凸 = 3:5\n'
    '\n'
    '| 方法 | 运行数 | 八件完成次数 | 首次MAP截断步数 | 装配截断步数 | 末步MAP正确/8 | 完成/8 | 平均尝试 | 平均失败 | 风险AUC |\n'
    '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n'
    '| random | 10 | 0 | 801.000 ± 0.000 | 801.000 ± 0.000 | 5.000 ± 0.816 | 1.300 ± 1.494 | 24.70 | 23.40 | '
    '0.2606 |\n'
    '| raster | 10 | 0 | 801.000 ± 0.000 | 801.000 ± 0.000 | 4.500 ± 0.707 | 1.500 ± 1.900 | 18.80 | 17.30 | '
    '0.2754 |\n'
    '| frontier | 10 | 3 | 706.000 ± 165.538 | 714.400 ± 153.614 | 6.100 ± 1.792 | 4.400 ± 3.169 | 22.10 | 17.70 | '
    '0.1591 |\n'
    '| frontier_sweep | 10 | 7 | 565.400 ± 241.368 | 583.900 ± 234.658 | 7.600 ± 0.699 | 6.500 ± 2.953 | 29.00 | '
    '22.50 | 0.0869 |\n'
    '| information_gain | 10 | 5 | 651.600 ± 190.797 | 666.100 ± 177.977 | 6.800 ± 1.549 | 5.700 ± 2.791 | 28.20 | '
    '22.50 | 0.1538 |\n'
    '| information_gain_sweep | 10 | 5 | 632.400 ± 231.127 | 645.000 ± 226.683 | 7.600 ± 0.699 | 6.100 ± 2.378 | '
    '26.70 | 20.60 | 0.0872 |\n'
    '| information_gain_assembly | 10 | 4 | 654.100 ± 198.660 | 657.700 ± 195.509 | 6.900 ± 1.370 | 5.900 ± 2.424 '
    '| 27.30 | 21.40 | 0.1579 |\n'
    '| information_gain_assembly_sweep | 10 | 10 | 473.300 ± 238.247 | 477.600 ± 239.877 | 8.000 ± 0.000 | 8.000 ± '
    '0.000 | 25.40 | 17.40 | 0.0891 |\n'
    '\n'
    'frontier → frontier_sweep：首次全定位截断均值差-140.60步，更快/相同惩罚/更慢=6/3/1，末步定位数差+1.50/8，定位进度AUC差+0.1937，八件装配成功次数差+4。\n'
    '\n'
    'information_gain → information_gain_sweep：首次全定位截断均值差-19.20步，更快/相同惩罚/更慢=3/2/5，末步定位数差+0.80/8，定位进度AUC差+0.1494，八件装'
    '配成功次数差+0。\n'
    '\n'
    'information_gain_assembly → information_gain_assembly_sweep：首次全定位截断均值差-180.80步，更快/相同惩罚/更慢=7/0/3，末步定位数差+1.10/8，'
    '定位进度AUC差+0.1906，八件装配成功次数差+6。\n'
    '\n'
    '差值为扫掠版减去对应基线；共同未完成记同样的预算加1惩罚，不表示实际完成时间相同。各比例只作描述性分解，总体推断以第5节按布局聚类的三组主比较为准。\n'
    '\n'
    '逐种子完成步数（未完成按801记入截断均值）：\n'
    '\n'
    '| 种子 | random | raster | frontier | frontier_sweep | information_gain | information_gain_sweep | '
    'information_gain_assembly | information_gain_assembly_sweep |\n'
    '| --- | --- | --- | --- | --- | --- | --- | --- | --- |\n'
    '| 10 | 未完成 | 未完成 | 未完成 | 未完成 | 未完成 | 未完成 | 未完成 | 439 |\n'
    '| 11 | 未完成 | 未完成 | 392 | 686 | 409 | 未完成 | 369 | 758 |\n'
    '| 12 | 未完成 | 未完成 | 未完成 | 未完成 | 781 | 未完成 | 未完成 | 773 |\n'
    '| 13 | 未完成 | 未完成 | 未完成 | 176 | 未完成 | 217 | 未完成 | 113 |\n'
    '| 14 | 未完成 | 未完成 | 未完成 | 763 | 未完成 | 741 | 未完成 | 751 |\n'
    '| 15 | 未完成 | 未完成 | 未完成 | 448 | 未完成 | 301 | 未完成 | 301 |\n'
    '| 16 | 未完成 | 未完成 | 未完成 | 261 | 594 | 未完成 | 604 | 210 |\n'
    '| 17 | 未完成 | 未完成 | 未完成 | 未完成 | 未完成 | 未完成 | 未完成 | 351 |\n'
    '| 18 | 未完成 | 未完成 | 484 | 450 | 479 | 482 | 418 | 450 |\n'
    '| 19 | 未完成 | 未完成 | 661 | 652 | 393 | 704 | 380 | 630 |\n'
    '\n'
    '以下环境图、末态对照和动图固定为首个种子10的代表回放；上面的统计及进度图包含全部10次/方法实验，代表回放不能代替总体统计。\n'
    '\n'
    '![当前比例的八类环境几何](results_v4/holes_3_solids_5/environment_geometry.png)\n'
    '\n'
    '![八方法最终探索与装配状态](results_v4/holes_3_solids_5/scene_comparison.png)\n'
    '\n'
    '![该比例逐步装配确认](results_v4/holes_3_solids_5/assembly_progress.png)\n'
    '\n'
    '![该比例螺旋内部成本](results_v4/holes_3_solids_5/spiral_search_diagnostics.png)\n'
    '\n'
    '![该比例新IG效用比较](results_v4/holes_3_solids_5/assembly_utility_comparison.png)\n'
    '\n'
    '[random动图](results_v4/holes_3_solids_5/exploration_random.gif) · '
    '[raster动图](results_v4/holes_3_solids_5/exploration_raster.gif) · '
    '[frontier动图](results_v4/holes_3_solids_5/exploration_frontier.gif) · '
    '[frontier_sweep动图](results_v4/holes_3_solids_5/exploration_frontier_sweep.gif) · '
    '[information_gain动图](results_v4/holes_3_solids_5/exploration_information_gain.gif) · '
    '[information_gain_sweep动图](results_v4/holes_3_solids_5/exploration_information_gain_sweep.gif) · '
    '[information_gain_assembly动图](results_v4/holes_3_solids_5/exploration_information_gain_assembly.gif) · '
    '[information_gain_assembly_sweep动图](results_v4/holes_3_solids_5/exploration_information_gain_assembly_sweep.gi'
    'f)\n'
    '\n'
    '### 孔:凸 = 2:6\n'
    '\n'
    '| 方法 | 运行数 | 八件完成次数 | 首次MAP截断步数 | 装配截断步数 | 末步MAP正确/8 | 完成/8 | 平均尝试 | 平均失败 | 风险AUC |\n'
    '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n'
    '| random | 10 | 0 | 801.000 ± 0.000 | 801.000 ± 0.000 | 6.000 ± 0.816 | 1.900 ± 2.025 | 27.40 | 25.50 | '
    '0.2238 |\n'
    '| raster | 10 | 0 | 801.000 ± 0.000 | 801.000 ± 0.000 | 5.500 ± 0.707 | 1.800 ± 1.814 | 24.60 | 22.80 | '
    '0.2410 |\n'
    '| frontier | 10 | 3 | 711.500 ± 158.903 | 720.600 ± 145.372 | 6.800 ± 1.033 | 5.100 ± 2.846 | 33.20 | 28.10 | '
    '0.1483 |\n'
    '| frontier_sweep | 10 | 8 | 487.900 ± 256.376 | 503.400 ± 256.500 | 7.800 ± 0.422 | 7.800 ± 0.422 | 29.60 | '
    '21.80 | 0.0838 |\n'
    '| information_gain | 10 | 5 | 664.000 ± 168.003 | 680.200 ± 152.474 | 6.700 ± 1.494 | 5.300 ± 3.020 | 31.40 | '
    '26.10 | 0.1555 |\n'
    '| information_gain_sweep | 10 | 8 | 513.800 ± 228.319 | 535.400 ± 221.062 | 7.700 ± 0.675 | 7.200 ± 2.201 | '
    '23.90 | 16.70 | 0.0908 |\n'
    '| information_gain_assembly | 10 | 6 | 614.300 ± 190.143 | 618.000 ± 187.516 | 7.100 ± 1.197 | 6.000 ± 2.708 '
    '| 37.80 | 31.80 | 0.1515 |\n'
    '| information_gain_assembly_sweep | 10 | 9 | 439.100 ± 259.969 | 444.000 ± 260.177 | 7.800 ± 0.632 | 7.400 ± '
    '1.897 | 25.10 | 17.70 | 0.0839 |\n'
    '\n'
    'frontier → frontier_sweep：首次全定位截断均值差-223.60步，更快/相同惩罚/更慢=7/2/1，末步定位数差+1.00/8，定位进度AUC差+0.1891，八件装配成功次数差+5。\n'
    '\n'
    'information_gain → information_gain_sweep：首次全定位截断均值差-150.20步，更快/相同惩罚/更慢=6/2/2，末步定位数差+1.00/8，定位进度AUC差+0.1905，八件'
    '装配成功次数差+3。\n'
    '\n'
    'information_gain_assembly → information_gain_assembly_sweep：首次全定位截断均值差-175.20步，更快/相同惩罚/更慢=6/1/3，末步定位数差+0.70/8，'
    '定位进度AUC差+0.1816，八件装配成功次数差+3。\n'
    '\n'
    '差值为扫掠版减去对应基线；共同未完成记同样的预算加1惩罚，不表示实际完成时间相同。各比例只作描述性分解，总体推断以第5节按布局聚类的三组主比较为准。\n'
    '\n'
    '逐种子完成步数（未完成按801记入截断均值）：\n'
    '\n'
    '| 种子 | random | raster | frontier | frontier_sweep | information_gain | information_gain_sweep | '
    'information_gain_assembly | information_gain_assembly_sweep |\n'
    '| --- | --- | --- | --- | --- | --- | --- | --- | --- |\n'
    '| 10 | 未完成 | 未完成 | 未完成 | 411 | 681 | 278 | 366 | 239 |\n'
    '| 11 | 未完成 | 未完成 | 383 | 686 | 403 | 652 | 363 | 609 |\n'
    '| 12 | 未完成 | 未完成 | 未完成 | 208 | 未完成 | 未完成 | 703 | 248 |\n'
    '| 13 | 未完成 | 未完成 | 未完成 | 233 | 未完成 | 178 | 未完成 | 135 |\n'
    '| 14 | 未完成 | 未完成 | 未完成 | 752 | 未完成 | 741 | 未完成 | 735 |\n'
    '| 15 | 未完成 | 未完成 | 555 | 285 | 623 | 403 | 528 | 137 |\n'
    '| 16 | 未完成 | 未完成 | 未完成 | 214 | 未完成 | 415 | 未完成 | 352 |\n'
    '| 17 | 未完成 | 未完成 | 未完成 | 未完成 | 未完成 | 未完成 | 未完成 | 未完成 |\n'
    '| 18 | 未完成 | 未完成 | 未完成 | 未完成 | 446 | 451 | 423 | 438 |\n'
    '| 19 | 未完成 | 未完成 | 661 | 643 | 644 | 634 | 593 | 746 |\n'
    '\n'
    '以下环境图、末态对照和动图固定为首个种子10的代表回放；上面的统计及进度图包含全部10次/方法实验，代表回放不能代替总体统计。\n'
    '\n'
    '![当前比例的八类环境几何](results_v4/holes_2_solids_6/environment_geometry.png)\n'
    '\n'
    '![八方法最终探索与装配状态](results_v4/holes_2_solids_6/scene_comparison.png)\n'
    '\n'
    '![该比例逐步装配确认](results_v4/holes_2_solids_6/assembly_progress.png)\n'
    '\n'
    '![该比例螺旋内部成本](results_v4/holes_2_solids_6/spiral_search_diagnostics.png)\n'
    '\n'
    '![该比例新IG效用比较](results_v4/holes_2_solids_6/assembly_utility_comparison.png)\n'
    '\n'
    '[random动图](results_v4/holes_2_solids_6/exploration_random.gif) · '
    '[raster动图](results_v4/holes_2_solids_6/exploration_raster.gif) · '
    '[frontier动图](results_v4/holes_2_solids_6/exploration_frontier.gif) · '
    '[frontier_sweep动图](results_v4/holes_2_solids_6/exploration_frontier_sweep.gif) · '
    '[information_gain动图](results_v4/holes_2_solids_6/exploration_information_gain.gif) · '
    '[information_gain_sweep动图](results_v4/holes_2_solids_6/exploration_information_gain_sweep.gif) · '
    '[information_gain_assembly动图](results_v4/holes_2_solids_6/exploration_information_gain_assembly.gif) · '
    '[information_gain_assembly_sweep动图](results_v4/holes_2_solids_6/exploration_information_gain_assembly_sweep.gi'
    'f)\n'
    '\n'
    '### 孔:凸 = 1:7\n'
    '\n'
    '| 方法 | 运行数 | 八件完成次数 | 首次MAP截断步数 | 装配截断步数 | 末步MAP正确/8 | 完成/8 | 平均尝试 | 平均失败 | 风险AUC |\n'
    '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n'
    '| random | 10 | 2 | 752.100 ± 113.065 | 757.300 ± 102.129 | 7.000 ± 0.667 | 3.800 ± 2.936 | 40.90 | 37.10 | '
    '0.1831 |\n'
    '| raster | 10 | 1 | 775.200 ± 81.587 | 778.300 ± 71.784 | 6.800 ± 0.632 | 3.600 ± 2.875 | 34.10 | 30.50 | '
    '0.1970 |\n'
    '| frontier | 10 | 3 | 695.800 ± 178.024 | 705.800 ± 163.294 | 6.700 ± 2.111 | 4.900 ± 2.726 | 33.90 | 29.00 | '
    '0.1655 |\n'
    '| frontier_sweep | 10 | 7 | 404.500 ± 292.560 | 418.800 ± 284.319 | 7.700 ± 0.483 | 6.500 ± 2.915 | 23.60 | '
    '17.10 | 0.0724 |\n'
    '| information_gain | 10 | 4 | 642.500 ± 203.328 | 655.300 ± 188.903 | 7.400 ± 0.699 | 5.600 ± 2.503 | 40.40 | '
    '34.80 | 0.1433 |\n'
    '| information_gain_sweep | 10 | 7 | 508.100 ± 253.332 | 523.600 ± 242.849 | 7.400 ± 1.075 | 6.000 ± 3.232 | '
    '19.50 | 13.50 | 0.0814 |\n'
    '| information_gain_assembly | 10 | 5 | 631.700 ± 216.735 | 634.200 ± 214.357 | 7.400 ± 0.699 | 5.800 ± 2.616 '
    '| 64.70 | 58.90 | 0.1467 |\n'
    '| information_gain_assembly_sweep | 10 | 10 | 312.500 ± 161.677 | 316.700 ± 161.874 | 8.000 ± 0.000 | 8.000 ± '
    '0.000 | 29.40 | 21.40 | 0.0798 |\n'
    '\n'
    'frontier → frontier_sweep：首次全定位截断均值差-291.30步，更快/相同惩罚/更慢=7/2/1，末步定位数差+1.00/8，定位进度AUC差+0.2344，八件装配成功次数差+4。\n'
    '\n'
    'information_gain → information_gain_sweep：首次全定位截断均值差-134.40步，更快/相同惩罚/更慢=7/1/2，末步定位数差+0.00/8，定位进度AUC差+0.1240，八件'
    '装配成功次数差+3。\n'
    '\n'
    'information_gain_assembly → information_gain_assembly_sweep：首次全定位截断均值差-319.20步，更快/相同惩罚/更慢=10/0/0，末步定位数差+0.60/8'
    '，定位进度AUC差+0.1802，八件装配成功次数差+5。\n'
    '\n'
    '差值为扫掠版减去对应基线；共同未完成记同样的预算加1惩罚，不表示实际完成时间相同。各比例只作描述性分解，总体推断以第5节按布局聚类的三组主比较为准。\n'
    '\n'
    '逐种子完成步数（未完成按801记入截断均值）：\n'
    '\n'
    '| 种子 | random | raster | frontier | frontier_sweep | information_gain | information_gain_sweep | '
    'information_gain_assembly | information_gain_assembly_sweep |\n'
    '| --- | --- | --- | --- | --- | --- | --- | --- | --- |\n'
    '| 10 | 未完成 | 未完成 | 384 | 249 | 393 | 385 | 361 | 338 |\n'
    '| 11 | 489 | 574 | 616 | 未完成 | 448 | 未完成 | 335 | 167 |\n'
    '| 12 | 未完成 | 未完成 | 未完成 | 159 | 未完成 | 279 | 未完成 | 351 |\n'
    '| 13 | 未完成 | 未完成 | 未完成 | 208 | 未完成 | 392 | 未完成 | 235 |\n'
    '| 14 | 未完成 | 未完成 | 未完成 | 185 | 未完成 | 748 | 787 | 707 |\n'
    '| 15 | 未完成 | 未完成 | 未完成 | 114 | 未完成 | 445 | 未完成 | 411 |\n'
    '| 16 | 未完成 | 未完成 | 未完成 | 450 | 未完成 | 433 | 未完成 | 228 |\n'
    '| 17 | 未完成 | 未完成 | 未完成 | 未完成 | 未完成 | 未完成 | 未完成 | 289 |\n'
    '| 18 | 未完成 | 未完成 | 451 | 420 | 444 | 151 | 404 | 129 |\n'
    '| 19 | 676 | 未完成 | 未完成 | 未完成 | 462 | 未完成 | 450 | 312 |\n'
    '\n'
    '以下环境图、末态对照和动图固定为首个种子10的代表回放；上面的统计及进度图包含全部10次/方法实验，代表回放不能代替总体统计。\n'
    '\n'
    '![当前比例的八类环境几何](results_v4/holes_1_solids_7/environment_geometry.png)\n'
    '\n'
    '![八方法最终探索与装配状态](results_v4/holes_1_solids_7/scene_comparison.png)\n'
    '\n'
    '![该比例逐步装配确认](results_v4/holes_1_solids_7/assembly_progress.png)\n'
    '\n'
    '![该比例螺旋内部成本](results_v4/holes_1_solids_7/spiral_search_diagnostics.png)\n'
    '\n'
    '![该比例新IG效用比较](results_v4/holes_1_solids_7/assembly_utility_comparison.png)\n'
    '\n'
    '[random动图](results_v4/holes_1_solids_7/exploration_random.gif) · '
    '[raster动图](results_v4/holes_1_solids_7/exploration_raster.gif) · '
    '[frontier动图](results_v4/holes_1_solids_7/exploration_frontier.gif) · '
    '[frontier_sweep动图](results_v4/holes_1_solids_7/exploration_frontier_sweep.gif) · '
    '[information_gain动图](results_v4/holes_1_solids_7/exploration_information_gain.gif) · '
    '[information_gain_sweep动图](results_v4/holes_1_solids_7/exploration_information_gain_sweep.gif) · '
    '[information_gain_assembly动图](results_v4/holes_1_solids_7/exploration_information_gain_assembly.gif) · '
    '[information_gain_assembly_sweep动图](results_v4/holes_1_solids_7/exploration_information_gain_assembly_sweep.gi'
    'f)\n'
    '\n'
    '## 7. 无穿透核对、失败与计算代价\n'
    '\n'
    '全部实际表面探索的最大浮点交叠为2.584e-10 mm，最大特征边界残差7.999e-07 '
    'mm，每探索动作特征点最多9，材料归属核对281680点。装配宏动作是单独的二值容差查询，不把它纳入连续插入物理正确性的宣称。\n'
    '\n'
    '| 方法 | 未正确定位对象 | 接触不足5点 | 有点但中心不达标 | 中心达标但方向失败 | 未装配对象 |\n'
    '| --- | --- | --- | --- | --- | --- |\n'
    '| random | 268 | 59 | 198 | 11 | 470 |\n'
    '| raster | 287 | 108 | 165 | 14 | 470 |\n'
    '| frontier | 110 | 69 | 39 | 2 | 256 |\n'
    '| frontier_sweep | 37 | 5 | 26 | 6 | 125 |\n'
    '| information_gain | 98 | 67 | 21 | 10 | 213 |\n'
    '| information_gain_sweep | 49 | 7 | 30 | 12 | 148 |\n'
    '| information_gain_assembly | 80 | 65 | 15 | 0 | 189 |\n'
    '| information_gain_assembly_sweep | 10 | 6 | 2 | 2 | 55 |\n'
    '\n'
    '失败分析须同时检查：当前夹持件是否缺少可达观测；库存模板是否混淆；局部位姿优化是否收敛到相似表面；失败反馈是否只降低地图权重而未产生新的高度和方向假设；固定顺序是否让其后已能定位的零件等待。接触数不足与不可观测不等价，点'
    '数很多也可能只约束同一顶盖或孔口。\n'
    '\n'
    '末步MAP全定位是离线用真值检查八类几何、凹凸角色与1 mm/5°容差；八件装配成功则要求固定顺序下逐件实际执行配合确认。定位结果刚在末步达标时可能没有剩余预算确认，当前夹持件未完成也会阻塞后续库存。因此不能用末步定位数'
    '量替代装配成功率；一次装配成功后只保留满足容差的执行指令，并没有获取精确目标真值。\n'
    '\n'
    '平面螺旋固定高度与朝向，不能消除孔口/顶盖单侧观测导致的高度、轴倾斜或模板歧义；半径3 '
    'mm也不能覆盖任意中心偏差。失败虽约束整条实际搜索路径，后端仍是有限地图软降权与局部协方差采样，不会凭空补出缺失的目标模式。成功率预测图若系统性位于对角线下方，说明局部模型过于乐观，不能把数值概率解释为保证成功。当前仅使'
    '用既有八种工具，已接受部分几何可能缺少可达观测。\n'
    '\n'
    '![实测动作耗时与保留点云](results_v4/runtime_and_memory.png)\n'
    '\n'
    '![同一几何上的表示查询基准](results_v4/representation_benchmark.png)\n'
    '\n'
    '| 表示 | 查询ms | 构建ms | 载荷KiB | 相对隐式场MAE |\n'
    '| --- | --- | --- | --- | --- |\n'
    '| Halfspace CSG | 1.774 | 0.000 | 12.81 | 0.00000 |\n'
    '| Surface cloud + KD | 6.792 | 0.999 | 100.03 | 0.29854 |\n'
    '| 64 cubed SDF | 0.798 | 485.834 | 1024.00 | 0.00490 |\n'
    '\n'
    '| 方法 | 名义点成功 | 螺旋恢复成功 | 失败宏动作 | 每运行内部查询 | 每运行搜索长度/mm |\n'
    '| --- | --- | --- | --- | --- | --- |\n'
    '| random | 89 | 1 | 1463 | 2760.429 ± 3110.786 | 987.106 ± 1112.582 |\n'
    '| raster | 90 | 0 | 1056 | 1992.600 ± 2824.473 | 712.451 ± 1010.115 |\n'
    '| frontier | 304 | 0 | 1580 | 2983.771 ± 2789.284 | 1065.978 ± 998.199 |\n'
    '| frontier_sweep | 433 | 2 | 1954 | 3691.214 ± 2613.207 | 1318.334 ± 935.189 |\n'
    '| information_gain | 345 | 2 | 1853 | 3500.029 ± 3142.145 | 1250.357 ± 1124.392 |\n'
    '| information_gain_sweep | 411 | 1 | 1688 | 3189.086 ± 2325.729 | 1138.851 ± 832.026 |\n'
    '| information_gain_assembly | 370 | 1 | 2028 | 3829.829 ± 4907.430 | 1368.280 ± 1755.941 |\n'
    '| information_gain_assembly_sweep | 503 | 2 | 1772 | 3349.014 ± 1987.480 | 1195.546 ± 711.113 |\n'
    '\n'
    '名义成功与螺旋恢复之和等于累计成功件数。查询次数包含名义点，失败会耗尽有限路径；搜索长度不含移动至名义点、换件或插入。一次宏动作仍计一步，内部开销不能据此忽略。\n'
    '\n'
    '半空间场的MAE参照并非处处精确的欧氏距离；并发计时不能直接解释为单机器人实时延迟。装配次数节省与策略计算时间节省分别评价。\n'
    '\n'
    '### 7.1. 附加物理成本与比较边界\n'
    '\n'
    '接触附近多次偏转不额外计高层步数是本次实验的明确设定。公平解释需要同时报告每运行旋转触觉读数、累计旋转角、附加往返平移长度及每动作计算时间。旋转策略获得更多传感器读数，故即使800步内更快完成，也不能单独证明“仅靠自由空'
    '间表示、在相同传感器预算下”的因果优势。本批是整套扫掠策略与原策略的比较；旋转读数、聚类、拟合约束和姿态评分的独立贡献需要额外消融，不能由主比较拆解。\n'
    '\n'
    'v4固定继承v3的balanced旋转参数：16°、4分支、退让0.35 mm；本次没有重新选择旋转配置。旧v3的18次旋转开发结果不计入本版72次开发比较。本批实际旋转成本如下。\n'
    '\n'
    '| 方法 | 旋转XYZ读数/运行 | 累计旋转/度 | 附加平移/mm | 秒/高层动作 |\n'
    '| --- | --- | --- | --- | --- |\n'
    '| random | 0.0 | 0.0 | 0.0 | 0.688 |\n'
    '| raster | 0.0 | 0.0 | 0.0 | 0.604 |\n'
    '| frontier | 0.0 | 0.0 | 0.0 | 0.917 |\n'
    '| frontier_sweep | 4389.5 | 47754.0 | 1405.2 | 3.046 |\n'
    '| information_gain | 0.0 | 0.0 | 0.0 | 0.996 |\n'
    '| information_gain_sweep | 4770.7 | 50834.8 | 1627.1 | 2.998 |\n'
    '| information_gain_assembly | 0.0 | 0.0 | 0.0 | 1.459 |\n'
    '| information_gain_assembly_sweep | 3820.7 | 42022.3 | 1175.7 | 4.084 |\n'
    '\n'
    '![接触附近旋转成本](results_v4/rotation_costs.png)\n'
    '\n'
    '\n'
    '\n'
    '### 7.2. v4恢复与拟合代价\n'
    '\n'
    '| 方法 | 实际全域动作总数 | 实际停滞恢复动作 | 重新拟合簇/模板次数 | 替换候选次数 |\n'
    '| --- | --- | --- | --- | --- |\n'
    '| information_gain_assembly | 0 | 0 | 5274 | 4093 |\n'
    '| information_gain_assembly_sweep | 0 | 0 | 5341 | 3920 |\n'
    '\n'
    '![接触充分程度与覆盖动作](results_v4/v4_observation_diagnostics.png)\n'
    '\n'
    '接触获得率以实际探索动作数为分母；装配和提前完成后补齐的零值不计入分母。不足5点对象数用真值表面在离线审计中计算，不提供给在线策略。全域动作数从实际执行的coverage记录统计；这是覆盖投入而不是自由空间几何覆盖率。末'
    '步错误中接触不足仍多，支持继续检查可达观测；已有充分点但中心或角度不达标，则扩大范围并不能单独解决拟合问题。六配置并非完整因素实验，不能把最终成功率变化严格归因于探索半径。\n'
    '\n'
    '\n'
    '\n'
    '## 8. 运行、存储与复核\n'
    '\n'
    '唯一新入口为`simulate_assembly_3d_v4.py`。只读依赖原版和v3，不需要两个独立辅助脚本。\n'
    '\n'
    '```powershell\n'
    'python -B simulate_assembly_3d_v4.py --self-test\n'
    'python -B simulate_assembly_3d_v4.py --mode development --workers 32\n'
    'python -B simulate_assembly_3d_v4.py --mode formal --profile refit --workers 32\n'
    '```\n'
    '\n'
    '将PROFILE替换为上文冻结配置。formal固定种子10—19、七种比例、八方法、800步；同时复验两种v3装配IG。development默认种子30、31和比例1、4、7，不能使用正式种子。diagnostic支'
    '持单种子、单配置调试，不能替代正式实验。`--seeds`直接给种子列表，`--profiles`给候选配置列表，`--profile`指定正式配置；不要与v3的种子数量参数混淆。\n'
    '\n'
    '所有新图表位于results_v4，仅PNG/GIF；说明Markdown位于同目录外。单条件压缩恢复状态仅存操作系统临时目录，源指纹、配置、预算、种子、方法、工具和代表帧设置全部隔离；所有正式与对照条件完成、图片验证通'
    '过后删除。源码数值部分发生变化时禁止复用旧状态。开发汇总嵌入源码和本文，不保留大体量点云或详细逐步日志。\n'
    '\n'
    '运行前后核验原版、v2、v3源码与说明SHA256；旧results目录不写入。自检包括继承碰撞与扫掠测试、v3基线等价、工具支撑点补偿、停滞触发、无新增接触时重启、预算及动作时钟。正式结果逐条件验证560项唯一性、每方'
    '法70次，另核验140项配对对照。仅成功后换工具；最终定位真值仅用于离线评价。\n'
    '\n'
    '批次运行期间只更改默认配置名combined→refit及缓存代表帧的检查，所有任务都显式传入配置；通过重构两个历史源码前缀，逐一匹配开发、参考、正式和代表回放四类检查点的SHA256。该两处更改没有改变显式配置的仿真行'
    '为。14项seed10代表回放单独重跑，风险、定位、装配及接触曲线与对应正式条件逐项核对，统计仍仅使用原140项，不重复计为新样本。\n'
)


def _sweep_report_v3(document, output, rows, args, elapsed, hashes, benchmark):  # 定义函数：按内嵌模板组织基础报告内容。
    """严格保持旧报告九节结构，并补充扫掠自由空间的表征与配对结果。"""
    prefix = _sweep_os.path.relpath(str(output), str(document.parent)).replace('\\', '/') + '/'
    image = lambda name, caption: '![{}]({}{})'.format(caption, prefix, name)
    original = _GEOMETRY_REPORT_TEMPLATE
    beginning = original[: original.index('## 5.')]
    beginning = beginning.replace(
        '# 三维装配触觉探索：无穿透首次接触、代码解读与实验分析',
        '# 三维装配触觉探索v3：扫掠自由空间、装配动作信息增益与八方法实验分析',
    )
    beginning = beginning.replace(
        '唯一运行入口为`simulate_assembly_3d.py`。',
        '新运行入口为`simulate_assembly_3d_v3.py`，只读导入原`simulate_assembly_3d.py`。原代码、原说明和原results均不改动。',
    )
    beginning = beginning.replace('(results/', '(' + prefix)
    beginning = beginning.replace(
        '六个扰动指派表示有限模板歧义', '一张未扰动加五张扰动指派表示有限模板歧义'
    )
    beginning += (
        'v3新增`SweptAssemblyBelief`对接触前扫掠自由空间进行有界体素化，并保留`AssemblyBelief`的二值配合反馈条件化。成功后保存命令位姿及容差尺度协方差，禁止把该空间簇和库存类别再次分配给别的'
        '对象；失败只按实际二值反馈抑制不一致地图。并未从模拟器提取真值位姿。已成功对象仍保留为环境实体，不从碰撞世界消失。\n'
        '\n'
    )
    section = ('\n').join(_geometry_ig_method_steps()).strip()
    section = section[: section.index('### 5.13.')]
    section = section.replace('## 5. 四策略与IG动作生成', '## 5. 五策略与IG及assembly动作生成')
    section = section.replace(
        '当前IG对应`Policy.next()`的信息增益分支，单个候选动作由`command_at()`生成，',
        '第5.1—5.12节解读复用的探索器，v3总入口为`SweptAssemblyPolicy.next()`，详见第5.13—5.17节。探索候选通过`held_command()`生成，',
    )
    section = section.replace(
        '一次动作不包含接触后的横向滑动、绕障或插入装配。',
        '一次表面探索不包含接触后的横向滑动、绕障或插入装配；装配确认是另外一种占一步预算的宏动作。',
    )
    section = section.replace(
        '旋转向量为$(\\pi+\\tau,\\ 0.12\\sin(2.399963\\,\\mathrm{direction}),\\ 0)$',
        (
            'v2中圆锥公头的旋转向量为$(\\pi+\\tau,\\ 0.12\\sin(2.399963\\,\\mathrm{direction}),\\ 0)$，其他当前工具为$(\\tau,\\ '
            '0.12\\sin(2.399963\\,\\mathrm{direction}),\\ 0)$'
        ),
    )
    section = section.replace(
        '第0步使用命令行指定的`start_kind`，以后固定使用已有的1号圆锥公头；`female=False`。最近280次实验的初始工具本身也是1号圆锥。因此当前IG并未在线选择8种模板中的最佳探针，也未探索公母头切换。',
        (
            'v3把原探索器的命令生成器统一替换为`held_command()`，由当前夹持库存件生成全部候选；扫掠变体还调用`SweptAssemblyPolicy.sweep_metrics()`。初始默认为圆锥；每次成功后切换'
            '下一库存件，之后的探索、探针表面采样、信息预测和真实碰撞都使用该件的实际几何及固定公母角色。'
        ),
    )
    section = section.replace(
        '候选平面坐标表示希望锥尖经过的位置。`command_at()`减去旋转后局部锥尖$(0,0,8.5)$ mm相对探针中心的平面偏移，得到探针中心终点；终点中心z固定为-12 mm。',
        '候选平面坐标表示当前工具最低支撑点集均值的目标。`held_command()`对实际公头或母头凸片旋转后求最低点，减去其平面偏移得到中心终点；圆锥对应尖端，平端工具对应最低端面中心。终点中心z固定为-12 mm。',
    )
    section = section.replace(
        '全域分支不调用信息增益预测，直接使用`direction=0`的竖直锥尖',
        '全域分支不调用信息增益预测，直接使用`direction=0`的当前夹持件中性姿态',
    )
    section = section.replace(
        '因此IG的$U$与这个$R$不是同一个目标函数', '因此IG的$U$与这个$R$不是同一个目标函数'
    )
    section += (
        '### 5.13. 扫掠自由空间的新增表征\n'
        '\n'
        'v3把接触前的直线运动表示为固定2 mm体素网格上的自由空间占据证据。`swept_voxels()`对已知工具的每个凸分解片使用连续半空间时间区间求解，保留从安全起点到实际停止位姿之间被工具扫掠的网格中心；不使用场景标'
        '签，也不把停止端点的接触面写成自由空间。扫掠体素只保存在内存，最多由固定网格有界表示，避免保存大体量逐步运行文件。\n'
        '\n'
        '`sweep_metrics()`先在前三张有限地图上用36层工具表面样本预测停止高度，取首次占据之前的安全层，再连续求该前缀的扫掠中心集合。预测可能因未知对象或稀疏表面样本而错误；这些预测中心绝不写入实测地图。设候选地'
        '图权重为w、其预测可达体素数为n、其中尚未实测为空的中心数为u，扫掠新颖度为加权平均u/n。它直接计算三维空间重叠，不只计算二维目标距离。\n'
        '\n'
        '扫掠信息项为加权平均u·ln(2)/100。其假设是未观测体素占据先验为Bernoulli(0.5)，一次无碰撞经过把占据熵降为0；100用于数值尺度归一化。这是独立体素占据熵的工程近似，与原接触通道互信息相关，不能声称'
        '两项相加就是严格联合互信息或校准的全场景后验熵。已知为空体素的再次经过增益严格为0。仅实测停止位姿生成的扫掠中心才将`free_mask`置真，布尔网格不因存储上限遗忘历史。\n'
        '\n'
        '局部IG评分为原接触MI+0.10位姿信息+0.5二维位置新颖度+0.35扫掠信息+0.75扫掠新颖度；前沿变体保持不使用接触IG，评分为二维位置新颖度+0.75扫掠新颖度。原始全域覆盖与选簇调度、18个位置及朝向均保留'
        '。全域覆盖虽记录扫掠诊断，仲裁效用仍沿用0.7；装配宏动作不提供无碰撞证据。权重在最终实验前固定，不根据成功结果调参。\n'
        '\n'
        '`frontier_sweep`在与前沿相同的局部18候选中增加扫掠新颖度；`information_gain_sweep`对应原IG；`information_gain_assembly_sweep`对应装配IG，并在'
        '局部探索与任务仲裁中使用新增评分。未加扫掠的三方法作为成对对照，random、raster为额外参考，共8方法。新增中心也进入原有有界空闲点集以约束模板拟合；完整永久自由网格用于新颖度，拟合仍最多保留18000空闲点、每'
        '簇最多取120点，因此拟合近似与网格记忆应区分。\n'
        '\n'
        '网格覆盖x∈[0,120]、y∈[0,80]、z∈[-18,30] mm，共57600个中心；排除高处无目标的空气层，避免其主导效用。布尔载荷56.25 KiB，中心坐标公共只读载荷1350 '
        'KiB。记录一个中心为空不代表整个2 mm立方体均已验证为空，体素数乘8 mm³仅是覆盖体积代理。每个凸片内缩0.03 '
        'mm后求连续扫掠，接触边界不被当作空闲；薄于网格尺度的细节可能未被记录，母头空腔不被实心包围盒填充。当前仿真不执行横向转场或旋转自由运动，因而不凭空增加这些路径的证据。\n'
        '\n'
        '数值兼容：种子11的部分凹孔CSG裁剪在当前Qhull版本出现宽合并失败。v3仅在原Qx失败时将顶点平移到均值并等比缩放后重建，恢复原坐标半空间、面积与体积，并验证原顶点均包含在凸包中；不随机抖动、不跳过失败条件、不修改'
        '原文件。所有8方法采用同一处理。\n'
        '\n'
        '### 5.14. 有界螺旋装配、反馈与当前夹持件\n'
        '\n'
        '`AssemblyPolicy.order`从初始模板开始循环库存。当前夹持件是第一个未装配成功的模板，初始默认圆锥。只要配合成功，立即切换下一库存件；此后所有探索、预测和装配都使用新件，不能退回圆锥。库存已知模板和公母'
        '角色，但不包含目标位姿。五方法共享八种现有工具、同一场景、固定顺序和同一装配接口。\n'
        '\n'
        '`spiral_poses(command)`先保留名义位姿，再生成参考平面XY方向的阿基米德螺旋：$r=b\\theta$，$b=0.6/(2\\pi)$ mm/rad，最大半径3 mm，相邻圈径向间距0.6 '
        'mm。每次角度增加$\\min(0.4,0.4/\\sqrt{b^2+(b\\theta)^2})$，外圈弧长间隔约0.4 mm；内圈另以0.4 '
        'rad限制角度，避免首次采样跨过小半径区域。只保留XY中心落在$[1,119]\\times[1,79]$ mm的后续样本。所有样本的z和旋转向量保持名义值。路径仅由指令和公开边界决定，不能向真实孔心偏移。\n'
        '\n'
        '`execute_assembly()`先检查名义点，若失败则按这条有限路径顺序确认，找到首个满足配合容差的样本立即停止，否则搜索到末点。`spiral_hit()`要求模板一致、公母互补、三维中心误差严格小于1 '
        'mm、对称等价方向误差严格小于5°。球体不评价方向，等端圆柱轴向正负等价，圆锥轴向正负不同。螺旋可修正有限平面偏差，不能修复高度偏差、姿态偏差、错误类型或错误公母。离散采样不等于连续范围内每一点都被确认。\n'
        '\n'
        '这仍是简化的装配宏动作：每个样本执行容差确认，没有模拟摩擦、力控、连续插入、搜索时侧向碰撞或到达路径。公头搜凹孔与母头搜凸体采用同一二维相对对齐模型。一次宏动作无论内部检查多少样本、最终成功或失败，都只消耗一个高层步数；'
        '内部查询次数和螺旋路径长度单独统计。因此高层步数更少不自动意味着机械运动时间更短。\n'
        '\n'
        '环境反馈只有成功/失败。`executed_pose`、`spiral_path`、`spiral_queries`和`spiral_distance`是机器人自身已执行指令的记录，不是环境提供的真实目标信息。成功后，`'
        'accept_feedback()`保存实际成功样本的指令位姿，而不是名义位姿或目标真值；平移各轴方差为$1^2/3$，旋转各轴方差为$(5\\pi/180)^2/3$。这是容差尺度的近似协方差，不是严格截断后验。已完成对'
        '象仍保留在碰撞环境中，不会从世界消失。\n'
        '\n'
        '失败表示整条实际执行螺旋没有满足容差。`condition()`在最近32条记录上检查每张地图的路径预测，一条不一致反馈增加4的代价，再归一化地图权重；这是软惩罚。成功模板与已关联空间簇从未完成指派中移出，避免重复匹配。'
        '装配没有生成额外接触点和空闲空间样本。成功路径之前的样本虽然实际失败，当前地图后端并未对这些前缀失败作精细贝叶斯更新；成功以终止指令和容差近似固定对象。\n'
        '\n'
        '### 5.15. 两种IG的共同探索标准与统一计步\n'
        '\n'
        '`AssemblyPolicy.__init__()`将`information_gain_assembly`的继承探索方法设置为`information_gain`。两种IG调用同一个`base.Policy.next'
        '()`：相同的全域覆盖、少点簇调度、18个黄金角局部位置、每位置绑定的倾角、当前工具支撑点补偿、接触预测、互信息、位姿项及新颖性评分。局部探索评分仍为$r=I+0.10P+0.5N$。全域分支仍是原IG自身的覆盖调度，并'
        '不是切换到frontier。当前代码没有失败后另设的定向探索入口，也没有仅供新IG的位姿抖动装配候选。\n'
        '\n'
        '“完全一致”指相同信念、相同夹持件、相同总动作索引和相同访问历史下，探索候选和评分逐项一致。两种方法一旦选择不同动作，后续接触、反馈、夹持件与历史会不同，因此实际运行轨迹可以分化。自检对八类工具的公头和母头逐一记录18个'
        '候选，调用真实IG预测器，比对候选位姿、评分、最终选择及工具角色；另验证成功和失败之后都返回同一动作入口。\n'
        '\n'
        '`action_steps`每个实际动作加1，装配与探索共同推进覆盖/栅格索引。`actions`每次只增加一个宏动作；螺旋内部样本不分别当作探索。覆盖历史使用宏动作的名义`target_xy`，不把没有几何接触的螺旋路'
        '径当作一批额外已探索点。`exploration_steps`仅统计真正执行的表面探索数，满足“表面探索次数 + 装配次数 = 实际总动作数”。失败后不会暂停或重置这个时钟。\n'
        '\n'
        '五方法共用`attempts()`：从全部候选地图抽取当前件的位姿，至少5个接触点且公母角色匹配；中心差小于0.05 mm、对称角差小于0.2°的候选去重。最近64个失败中，名义中心变化不足0.15 '
        'mm、方向变化不足0.5°且13 mm邻域未增加至少3个点的重复候选暂不重试。该过滤只约束装配候选，对探索没有定向覆盖或额外规则。\n'
        '\n'
        '随机、栅格、前沿和原IG继续采用公共周期协议：有候选且距上次尝试至少5个总动作时执行螺旋装配。新IG每步比较两个动作类别的收益，不使用周期触发、成功后等待、失败冷却或附加定向探索。全部完成后停止实际执行，统计曲线保持到8'
        '00步。\n'
        '\n'
        '### 5.16. 新IG每一步的完整实现\n'
        '\n'
        '1. **确定当前件和信念。** 读取已完成集合，确定当前夹持模板与公母属性；读取接触点、簇、候选地图和反馈权重。不读取真实环境。\n'
        '2. **产生普通探索候选。** 调用共同的`exploration_candidate()`，内部临时把工具工厂注入为`held_command()`，并在`finally`中恢复。获得原IG选出的最佳探索动作及其评分'
        '，然后撤回父类临时添加的历史，直到实际执行动作确定。\n'
        '3. **确定探索效用。** 对局部原始评分使用$U_E=1-\\exp[-\\max(0,r)]$；单调变换不改变原IG内部候选顺序。全域覆盖分支不计算接触信息，用于跨动作仲裁的原始效用固定为0.7，对应$U_E\\appr'
        'ox0.5034$。该调度常数不是实测信息增益。\n'
        '4. **生成公共装配候选集。** 每个候选附带确定的有限螺旋路径。新IG不能为装配失败另起一套探索策略，也不能读取真值选择螺旋中心。\n'
        '5. **估计逐地图成功概率。** 对当前件的六维局部协方差作特征分解，生成中心和沿六个特征方向正负偏移的13个积分点。中心权重1/4，其余每点1/16，偏移为$\\pm\\sqrt{8\\lambda_j}v_j$，保持局部'
        '均值和协方差。旋转使用现有旋转向量坐标中的局部加法，是工程近似。每点预测整条螺旋是否至少一次成功。与最近32次同模板失败路径矛盾的积分点乘$\\exp(-4)$，重新归一化后累加成功质量。再乘$\\min(1,n/12)\\e'
        'xp[-\\min(10,c/0.1)]$，以点数$n$和拟合代价$c$抑制过早确定。\n'
        '6. **合成任务与信息收益。** 设地图权重$w_m$、条件成功概率$p_m$，$p=\\sum_mw_mp_m$，二值互信息$I_A=h(p)-\\sum_mw_mh(p_m)$，其中$h$用自然对数。装配效用$U_A='
        '8p+I_A$，权重8是显式任务偏好，不是装配互信息。13点积分与可靠性折减不是校准概率，报告另画实际成功率对照。互信息只针对地图和二值反馈，不包含成功停止索引的额外信息。\n'
        '7. **在同一步直接仲裁。** 将最大$U_A$与$U_E$比较，严格更大则装配，否则探索。没有失败后定向探索或长期未尝试奖励。`assembly_decisions`保存双方效用、候选数和最后选择，图中可核验决策边界'
        '。没有装配候选时直接执行原IG普通探索。\n'
        '8. **执行、更新、继续。** 探索返回最多3个真实共同边界点和停止信息；装配返回二值结果，并记录自身已执行螺旋。两者都只占一个高层步数，之后更新信念并评估不确定性。成功立即换件，失败保持当前件；下一步仍从步骤1开始。'
        '离线真值只用于定位评价。\n'
        '\n'
        '该方法在共同候选标准下比较继续观测与直接尝试配合，没有全局最优保证。局部地图错误、候选缺失、孔内不可观测或概率过于保守仍会阻止成功。效率应按含失败惩罚的配对完成步数、成功次数、内部搜索成本与计算耗时一起判断。\n'
        '\n'
        '### 5.17. 夹持件审计、参考平面与螺旋可视化\n'
        '\n'
        '`run_one()`逐动作断言命令模板和公母角色等于当前库存件。成功后断言立即换件，失败则不变；`audit_switches()`重新遍历历史，核对固定顺序、成功数、总动作及预算。代表回放额外保留成功步及下一步，避免'
        '均匀抽帧漏掉换件。\n'
        '\n'
        '`reference_plane()`绘制半透明z=0网格。突起蓝色、位于板上；空腔橙色、位于板下，零高度截线加粗。A窗为离线真实环境，B窗为实际工具和当前接触；C/D只显示实测点、估计形状和参考平面，不注入真值轮廓。紫'
        '色折线为实际执行的螺旋前缀，叉号为名义点，终点为已知执行位姿。绿色OK表示已通过配合确认。螺旋曲线不是已经验证的无碰撞连续插入轨迹。\n'
        '\n'
    )
    lines = [
        beginning.rstrip(),
        '',
        section.rstrip(),
        '',
        '## 6. 实验配置与总体结果',
        '',
        (
            '本报告只包含v3本次实际实验：{}个种子{}；孔:凸比例7:1至1:7中的{}；方法{}；每次最多{}个总动作；初始库存件{}；共{}次。每种方法、每种比例各运行{}次，每种方法总计{}次。各条件记录运行耗时之和{:.1'
            'f} s（含并发资源竞争，不等于并行总墙钟；不含随后导图）。版本{}。'
        ).format(
            args.seeds,
            list(range(args.seed_start, args.seed_start + args.seeds)),
            args.solid_counts,
            args.methods,
            args.budget,
            _geometry_NAMES[args.start_tool],
            len(rows),
            args.seeds,
            args.seeds * len(args.solid_counts),
            sum((row['elapsed'] for row in rows)),
            _sweep_VERSION,
        ),
        '',
        '同一seed的七种角色配置共享一个布局，五种方法在相同seed和比例下共享场景。独立布局数为种子数，不把70个条件当作70个独立布局。正式结果先核对完整的种子×比例×方法笛卡尔积，禁止缺项或重复项。第6—8节仅来自本批多种子实验，已替换旧单种子结果和分析。',
        '',
        '源码SHA256：`{}`。只读依赖SHA256：`{}`。'.format(
            hashes[_sweep_Path(__file__)], hashes[_sweep_ROOT / 'simulate_assembly_3d.py']
        ),
        '',
    ]
    summaries = []
    for method in args.methods:
        group = [r for r in rows if r['method'] == method]
        summaries.append(
            (
                method,
                len(group),
                sum((r['assembly_complete'] for r in group)),
                _sweep_mean_deviation([r['assembled_count'] for r in group]),
                _sweep_mean_deviation([r['completion'] or args.budget + 1 for r in group]),
                sum((r['final_complete'] for r in group)),
                '%.3f' % _sweep_np.mean([r['first'] or args.budget + 1 for r in group]),
                '%.4f' % _sweep_np.mean([r['risk_auc'] for r in group]),
                '%.4f' % _sweep_np.mean([r['mean_step_seconds'] for r in group]),
            )
        )
    lines += [
        _sweep_table(
            [
                '方法',
                '条件数',
                '八件装配成功',
                '末步完成件数',
                '完成截断步数',
                '末步MAP全定位',
                '首次MAP截断步数',
                '风险AUC',
                '秒/实际动作',
            ],
            summaries,
        ),
        '',
        '扫掠空间审计：扫掠变体只将接触前路径体素作为自由空间证据；基线的扫掠点数为0。',
        '',
        _sweep_table(
            ['方法', '平均扫掠体素数', '平均扫掠新颖度'],
            [
                (
                    method,
                    '%.1f' % _sweep_np.mean([r['swept_points'] for r in rows if r['method'] == method]),
                    '%.4f'
                    % _sweep_np.mean([r['sweep_novelty_mean'] for r in rows if r['method'] == method]),
                )
                for method in args.methods
            ],
        ),
        '',
        (
            '未完成的截断步数为预算加1（本批为{}），这是失败惩罚，不表示该步真实完成。表格中的±为逐运行样本标准差，不是置信区间；总体跨比例标准差同时包含角色配置与布局差异。完成效率以所有条件的截断均值比较，另报成功子集步数。装配'
            '进度图阴影及柱图误差线来自先在每个种子内跨比例平均后的种子间标准差；原探索汇总图阴影仍为逐运行总体标准差。'
        ).format(args.budget + 1),
        '',
        image('assembly_progress.png', '八方法装配进度与完成效率'),
        '',
        image('overall_comparison.png', '八方法定位与逐步风险'),
        '',
        image('localization_reliability.png', 'MAP与在线接受判据'),
        '',
        image('uncertainty_components.png', '环境不确定性分项'),
        '',
        image('ratio_comparison.png', '逐凹凸比例定位对照'),
        '',
        image('assembly_cost.png', '装配尝试失败与计算代价'),
        '',
        image('assembly_ig_diagnostics.png', '两种IG预测与装配二值反馈'),
        '',
        image('spiral_search_diagnostics.png', '名义成功、螺旋恢复与内部成本'),
        '',
        image('assembly_utility_comparison.png', '新IG逐步效用与概率校准'),
        '',
        image('shape_and_contact_diagnostics.png', '各模板匹配与实际接触点数'),
        '',
        _sweep_analysis_text(rows, args),
        '',
        image('seed_variability.png', '独立种子间的成功率与截断完成步数'),
        '',
        _sweep_swept_analysis(rows, args.budget),
        '',
        image('swept_space_comparison.png', '扫掠空间三组配对比较'),
        '',
        _sweep_table(
            ['种子', '方法', '条件数', '八件完成次数', '平均完成件数', '平均截断完成步数', '风险AUC'],
            [
                (
                    seed,
                    method,
                    len([r for r in rows if r['seed'] == seed and r['method'] == method]),
                    sum(
                        (
                            r['assembly_complete']
                            for r in rows
                            if r['seed'] == seed and r['method'] == method
                        )
                    ),
                    '%.3f'
                    % _sweep_np.mean(
                        [
                            r['assembled_count']
                            for r in rows
                            if r['seed'] == seed and r['method'] == method
                        ]
                    ),
                    '%.3f'
                    % _sweep_np.mean(
                        [
                            r['completion'] or args.budget + 1
                            for r in rows
                            if r['seed'] == seed and r['method'] == method
                        ]
                    ),
                    '%.4f'
                    % _sweep_np.mean(
                        [r['risk_auc'] for r in rows if r['seed'] == seed and r['method'] == method]
                    ),
                )
                for seed in range(args.seed_start, args.seed_start + args.seeds)
                for method in args.methods
            ],
        ),
        '',
        image('tool_switching_audit.png', '全部种子逐件成功时刻与实际夹持零件审计'),
        '',
        '## 7. 逐比例结果与回放入口',
        '',
    ]
    for solids in args.solid_counts:
        folder = 'holes_{}_solids_{}'.format(8 - solids, solids)
        group = [r for r in rows if r['solid_count'] == solids]
        lines += [
            '### 孔:凸 = {}:{}'.format(8 - solids, solids),
            '',
            _sweep_table(
                [
                    '方法',
                    '运行数',
                    '八件完成次数',
                    '首次MAP截断步数',
                    '装配截断步数',
                    '末步MAP正确/8',
                    '完成/8',
                    '平均尝试',
                    '平均失败',
                    '风险AUC',
                ],
                [
                    (
                        method,
                        len([r for r in group if r['method'] == method]),
                        sum((r['assembly_complete'] for r in group if r['method'] == method)),
                        _sweep_mean_deviation(
                            [r['first'] or args.budget + 1 for r in group if r['method'] == method]
                        ),
                        _sweep_mean_deviation(
                            [r['completion'] or args.budget + 1 for r in group if r['method'] == method]
                        ),
                        _sweep_mean_deviation(
                            [r['final_located'] for r in group if r['method'] == method]
                        ),
                        _sweep_mean_deviation(
                            [r['assembled_count'] for r in group if r['method'] == method]
                        ),
                        '%.2f' % _sweep_np.mean([r['attempts'] for r in group if r['method'] == method]),
                        '%.2f' % _sweep_np.mean([r['failures'] for r in group if r['method'] == method]),
                        '%.4f' % _sweep_np.mean([r['risk_auc'] for r in group if r['method'] == method]),
                    )
                    for method in args.methods
                ],
            ),
            '',
            _sweep_ratio_analysis(group, args.budget),
            '',
            '逐种子完成步数（未完成按{}记入截断均值）：'.format(args.budget + 1),
            '',
            _sweep_table(
                ['种子'] + args.methods,
                [
                    (seed,)
                    + tuple(
                        (
                            next(
                                (
                                    r['completion'] or '未完成'
                                    for r in group
                                    if r['seed'] == seed and r['method'] == method
                                )
                            )
                            for method in args.methods
                        )
                    )
                    for seed in range(args.seed_start, args.seed_start + args.seeds)
                ],
            ),
            '',
            '以下环境图、末态对照和动图固定为首个种子{}的代表回放；上面的统计及进度图包含全部{}次/方法实验，代表回放不能代替总体统计。'.format(
                args.seed_start, args.seeds
            ),
            '',
            image(folder + '/environment_geometry.png', '当前比例的八类环境几何'),
            '',
            image(folder + '/scene_comparison.png', '八方法最终探索与装配状态'),
            '',
            image(folder + '/assembly_progress.png', '该比例逐步装配确认'),
            '',
            image(folder + '/spiral_search_diagnostics.png', '该比例螺旋内部成本'),
            '',
            image(folder + '/assembly_utility_comparison.png', '该比例新IG效用比较'),
            '',
            ' · '.join(
                ('[{}动图]({}{}/exploration_{}.gif)'.format(m, prefix, folder, m) for m in args.methods)
            ),
            '',
        ]
    lines += [
        '## 8. 无穿透核对、失败与计算代价',
        '',
        '全部实际表面探索的最大浮点交叠为{:.3e} mm，最大特征边界残差{:.3e} mm，每探索动作特征点最多{}，材料归属核对{}点。装配宏动作是单独的二值容差查询，不把它纳入连续插入物理正确性的宣称。'.format(
            max((r['max_penetration'] for r in rows)),
            max((r['max_boundary_residual'] for r in rows)),
            max((max(r['contact_counts']) for r in rows)),
            sum((r['material_checks'] for r in rows)),
        ),
        '',
        _sweep_table(
            [
                '方法',
                '未正确定位对象',
                '接触不足5点',
                '有点但中心不达标',
                '中心达标但方向失败',
                '未装配对象',
            ],
            [
                (
                    m,
                    sum((not e['correct'] for r in rows if r['method'] == m for e in r['errors'])),
                    sum(
                        (
                            not e['correct'] and e['observed'] < 5
                            for r in rows
                            if r['method'] == m
                            for e in r['errors']
                        )
                    ),
                    sum(
                        (
                            not e['correct']
                            and e['observed'] >= 5
                            and (not _sweep_np.isfinite(e['center']) or e['center'] >= 1.0)
                            for r in rows
                            if r['method'] == m
                            for e in r['errors']
                        )
                    ),
                    sum(
                        (
                            not e['correct']
                            and e['observed'] >= 5
                            and (e['center'] < 1.0)
                            and (e['angle'] >= 5.0)
                            for r in rows
                            if r['method'] == m
                            for e in r['errors']
                        )
                    ),
                    sum((8 - r['assembled_count'] for r in rows if r['method'] == m)),
                )
                for m in args.methods
            ],
        ),
        '',
        '失败分析须同时检查：当前夹持件是否缺少可达观测；库存模板是否混淆；局部位姿优化是否收敛到相似表面；失败反馈是否只降低地图权重而未产生新的高度和方向假设；固定顺序是否让其后已能定位的零件等待。接触数不足与不可观测不等价，点数很多也可能只约束同一顶盖或孔口。',
        '',
        (
            '末步MAP全定位是离线用真值检查八类几何、凹凸角色与1 mm/5°容差；八件装配成功则要求固定顺序下逐件实际执行配合确认。定位结果刚在末步达标时可能没有剩余预算确认，当前夹持件未完成也会阻塞后续库存。因此不能用末步定位数'
            '量替代装配成功率；一次装配成功后只保留满足容差的执行指令，并没有获取精确目标真值。'
        ),
        '',
        (
            '平面螺旋固定高度与朝向，不能消除孔口/顶盖单侧观测导致的高度、轴倾斜或模板歧义；半径3 '
            'mm也不能覆盖任意中心偏差。失败虽约束整条实际搜索路径，后端仍是有限地图软降权与局部协方差采样，不会凭空补出缺失的目标模式。成功率预测图若系统性位于对角线下方，说明局部模型过于乐观，不能把数值概率解释为保证成功。当前仅使'
            '用既有八种工具，已接受部分几何可能缺少可达观测。'
        ),
        '',
        image('runtime_and_memory.png', '实测动作耗时与保留点云'),
        '',
        image('representation_benchmark.png', '同一几何上的表示查询基准'),
        '',
        _sweep_table(
            ['表示', '查询ms', '构建ms', '载荷KiB', '相对隐式场MAE'],
            [
                (
                    r['name'],
                    '%.3f' % r['milliseconds'],
                    '%.3f' % r['build_ms'],
                    '%.2f' % r['kib'],
                    '%.5f' % r['error'],
                )
                for r in benchmark
            ],
        ),
        '',
        _sweep_table(
            ['方法', '名义点成功', '螺旋恢复成功', '失败宏动作', '每运行内部查询', '每运行搜索长度/mm'],
            [
                (
                    method,
                    sum(
                        (
                            event['success'] and event['spiral_queries'] == 1
                            for row in rows
                            if row['method'] == method
                            for event in row['events']
                        )
                    ),
                    sum(
                        (
                            event['success'] and event['spiral_queries'] > 1
                            for row in rows
                            if row['method'] == method
                            for event in row['events']
                        )
                    ),
                    sum((row['failures'] for row in rows if row['method'] == method)),
                    _sweep_mean_deviation(
                        [
                            sum((event['spiral_queries'] for event in row['events']))
                            for row in rows
                            if row['method'] == method
                        ]
                    ),
                    _sweep_mean_deviation(
                        [
                            sum((event['spiral_distance'] for event in row['events']))
                            for row in rows
                            if row['method'] == method
                        ]
                    ),
                )
                for method in args.methods
            ],
        ),
        '',
        '名义成功与螺旋恢复之和等于累计成功件数。查询次数包含名义点，失败会耗尽有限路径；搜索长度不含移动至名义点、换件或插入。一次宏动作仍计一步，内部开销不能据此忽略。',
        '',
        '半空间场的MAE参照并非处处精确的欧氏距离；并发计时不能直接解释为单机器人实时延迟。装配次数节省与策略计算时间节省分别评价。',
        '',
        '## 9. 运行、存储与复核',
        '',
        '```powershell',
        'python -B simulate_assembly_3d_v3.py --self-test',
        (
            'python -B simulate_assembly_3d_v3.py --seeds {} --seed-start {} --budget {} --workers {} --solid-counts {} '
            '--start-tool {} --methods {}'
        ).format(
            args.seeds,
            args.seed_start,
            args.budget,
            args.workers,
            ' '.join(map(str, args.solid_counts)),
            args.start_tool,
            ' '.join(args.methods),
        ),
        '```',
        '',
        (
            '`--seeds`表示种子数量，`--seed-start`表示首个种子。默认10个种子10—19、七档比例、八种方法，共560次。正式模式至少10个种子；小规模流程核对必须显式使用`--smoke-test`，不作为正'
            '式实验。`experiment_tasks()`逐项生成任务，`audit_batch()`检查唯一条件集合及每个方法×比例的运行数。'
        ),
        '',
        '新结果目录为`{}`，只保存PNG/GIF；本说明位于该目录外。逐步点云、候选地图、二值事件和运行曲线只在内存中用于统计与绘图，不保存CSV/JSON、检查点或详细轨迹。'.format(
            output.name
        ),
        '',
        (
            '原代码、原说明与原results未改动；新程序运行前后校验原代码和原说明SHA256。自检覆盖原连续碰撞、真实共同边界、母头差集、最大3点约束，以及装配角色、严格容差、有限螺旋恢复、边界与半径、高度及方向不能修复、成功终'
            '止指令保留、八类公母工具下两种IG的18个候选及真实评分一致性、反馈后的统一时钟和五方法计步。'
        ),
        '',
        '本批图表{}个，合计{:.2f} MiB。GIF以26个均匀计划步数为基础，额外保留每次成功及其下一步、提前完成帧；实际帧数可超过26，回放不是全部详细轨迹。'.format(
            len([p for p in output.rglob('*') if p.is_file()]),
            sum((p.stat().st_size for p in output.rglob('*') if p.is_file())) / 1024.0**2,
        ),
        '',
    ]
    text = ('\n').join(lines).replace('五方法', '八方法').replace('五种方法', '八种方法')
    text = text.replace('四种方法共享碰撞后端、几何和预算。', '八种方法共享碰撞后端、几何和预算。')
    text = text.replace('正式模式至少10个种子', '正式模式要求恰好10个种子')
    text = text.replace(
        '完成效率以所有条件的截断均值比较，另报成功子集步数。',
        '完成效率以所有条件的截断均值比较，不用成功子集的均值代替总体效率。',
    )
    text = text.replace('源码SHA256：', '最终交付源码SHA256：')
    sweep_derivation = (
        '\n'
        '\n'
        '#### 5.13.1. 连续扫掠的半空间推导\n'
        '\n'
        '设已变换至运动起点的工具凸片为$P=\\{x:n_j^Tx\\le b_j\\}$，平移向量为$v$。网格中心$q$被内缩后的材料扫过，当且仅当存在$t\\in[0,1]$使所有平面满足\n'
        '\n'
        '$$n_j^T(q-tv)\\le b_j-\\varepsilon,\\qquad \\varepsilon=0.03\\ {\\rm mm}.$$\n'
        '\n'
        '令$r_j=n_j^Tq-b_j+\\varepsilon$、$s_j=n_j^Tv$。若$s_j>0$，要求$t\\ge r_j/s_j$；若$s_j<0$，要求$t\\le '
        'r_j/s_j$；若$s_j=0$，要求$r_j\\le0$。将这些区间与$[0,1]$求交，非空即保留中心；再对所有真实材料凸片取并集。这里不按时间离散，包围盒只负责预筛选。安全起点到首次接触的材料内部不与场景相交，所以'
        '这些中心为空；预测扫掠只用于评分，实际证据必须来自执行后的停止位姿。母头采用壳体凸分解，其空腔不会被错误填充。\n'
        '\n'
        '![连续路径新增中心与停止位置材料中心](results_v3/swept_geometry.png)\n'
        '\n'
        '该图是公开指令的几何示意，不是额外实验。青色为路径新增中心，橙色为停止位姿工具材料内部中心，黑线为停止位置工具。母头在停止截面保留真实空腔；扫掠过程中由壳体实际经过的区域才被记录。\n'
        '\n'
        '#### 5.13.2. 信息量、新颖度与证据作用\n'
        '\n'
        '令$F_t$为此前实测为空的中心集合，$S_m(a)$为地图$m$预测动作$a$可到达的扫掠前缀，$u_m=|S_m(a)\\setminus F_t|$、$n_m=|S_m(a)|$。使用\n'
        '\n'
        '$$\\widetilde I_{\\rm sweep}(a)=\\frac{\\ln2}{100}\\sum_m w_m u_m,\\qquad N_{\\rm sweep}(a)=\\sum_m '
        'w_m\\frac{u_m}{\\max(1,n_m)}.$$\n'
        '\n'
        '执行后更新$F_{t+1}=F_t\\cup S_{\\rm executed}(a)$。同一区域重复扫过时新增量严格为零。永久网格用于去重和新颖度，有界空闲点集用于拟合约束，两者并非同一种保留策略。原v2已经使用停止位姿材'
        '料采样构建空闲约束；本实验新增的是连续路径上的证据，不能称为“从完全没有自由空间信息到有自由空间信息”的比较。接触互信息与占据熵代理可能相关，当前加权和不是严格联合互信息。\n'
        '\n'
    )
    text = text.replace('### 5.14.', sweep_derivation + '### 5.14.', 1)
    text = text.replace('(results_v3/swept_geometry.png)', '(' + prefix + 'swept_geometry.png)')
    conclusions = []
    for result in _sweep_swept_pair_statistics(rows, args.budget):
        original_rows = [row for row in rows if row['method'] == result['original']]
        reference_mean = _sweep_np.mean([row['first'] or args.budget + 1 for row in original_rows])
        conclusions.append(
            (
                result['original'],
                '{:+.2f}'.format(result['mean']),
                '{:+.2f}%'.format(100.0 * result['mean'] / reference_mean),
                '{:.4f}'.format(result['p_holm']),
            )
        )
    interpretation = ('\n' '\n' '### 6.1. 扫掠信息是否加快探索\n' '\n') + _sweep_table(
        ['基线方法', '首次全定位截断均值差/步', '相对基线变化', 'Holm校正p'], conclusions
    )
    interpretation += (
        '\n'
        '\n'
        '总体推断以三组配对检验为准。占据熵代理优先探索未扫过的体积，这些体积未必能减少模板或位姿歧义；额外空闲样本也会改变有界拟合样本的组成。两种变化在本实验中同时启用，因此不能单独归因于评分或拟合。全域发现和选簇调度保持原规则'
        '，新增评分只作用于局部候选；有限地图、36层表面预测和2 mm网格仍存在近似。这些机制可以解释为何增加可验证证据不保证减少动作，但本批没有额外消融实验来区分各机制。\n'
        '\n'
        '独立布局只有10个；bootstrap区间未作同时区间校正，精确符号翻转检验具有不同有限样本性质。若二者判断不一致，不能只选择有利结果。首次全定位是首次经过阈值，末步全定位衡量最终状态，早期定位可能回退；801是失败惩罚'
        '而非真实完成时刻。固定初始工具、固定权重及当前八种工具的结论不能推广为任意机器人场景。\n'
        '\n'
    )
    text = text.replace('## 7. 逐比例结果与回放入口', interpretation + '## 7. 逐比例结果与回放入口')
    text = text.replace(
        '不保存CSV/JSON、检查点或详细轨迹。',
        (
            '交付目录不保存CSV/JSON、检查点或详细轨迹。实际长批次使用`simulate_assembly_3d_v3.py '
            '--resume-formal`在临时目录压缩保存单条件恢复状态；导出成功后自动删除。仿真核心及方法参数冻结，随后只修订绘图与说明。各条件自身运行计时保留在统计内；其和不等于并行总墙钟，恢复和导图耗时不作为算法计算速度。'
        ),
    )
    text = text.replace(
        '## 5. 五策略与IG及assembly动作生成', '## 5. 八策略与IG、扫掠空间及assembly动作生成'
    )
    text = text.replace('完整350次重跑', '完整560次重跑')
    text = text.replace(
        '当前第6—8节所有数字和图表都来自最终权重8的完整560次重跑，未混入开发试验的结果。',
        'v3沿用此任务权重；第6—8节只使用本次完整配置运行，开发和中断批次不纳入统计。',
    )
    if args.smoke_test:
        text = text.replace(
            '## 1. 任务和本次版本',
            (
                '## 1. 任务和本次版本\n'
                '\n'
                '**流程验证：本报告不是正式800步实验，不能用来证明探索加速。**'
            ),
            1,
        )
    document.write_text(_sweep_rotation_report(text, rows, args, prefix), encoding='utf-8')  # 写入文本结果。


_sweep_ROTATION_REPORT_NOTES = (
    '#### 5.13.3. 接触附近的旋转探索与连续安全性\n'
    '\n'
    '本次仅改动三种 `_sweep` 策略。一个高层探索动作包括原来的下降、在首次接触附近执行的有限分支、各分支的反向返回。微动作不增加800步预算，但必须计入触觉查询次数、累计旋转角和附加平移长度。由此得到的动作数优势不能'
    '直接解释为相同触觉预算、相同机械时间或相同计算时间下的优势。\n'
    '\n'
    '模拟传感器一次读数最多返回3个分散接触点。一个高层动作可以包含多个读数，因此合并后可能超过3点。旋转轴只使用物理接触坐标，不使用真值对象编号或法向。背景平面的物理接触也可以作为旋转支点，但不作为对象特征点送入模板拟合。使'
    '用接触点均值作为支点，对中心化坐标做SVD，以0.03 mm阈值区分重合、共线、非共线布局。一个点使用两个水平切向轴；两个点或共线点绕拟合接触直线；非共线点使用两个主方向。三个点总是共面的，“三个以上明显不共面”应区分三'
    '个非共线点和至少四个非共面点。当前单次读数上限为3，因此真实执行通常只出现点、线和平面模式；秩3分支保留为多触点扩展接口。\n'
    '\n'
    '每个分支先绕支点尝试正向或负向旋转。若安全前缀不足目标角度的8%，则沿该小段原路返回，再沿原接近方向反向退让，围绕原接触附近旋转，随后短程下降重新接触。最初受阻小段的往返角度和路径也计入实际运动成本；它只用于碰撞停止反馈'
    '，不再采集一份完整XYZ接触读数。退让及重新接触都使用连续平移SAT，不能穿过背景板进入孔内。所有分支最终沿已证明安全的路径反向返回，最终高层停止位姿仍是最初接触位姿。\n'
    '\n'
    '对于世界坐标支点p、单位旋转轴u，顶点轨迹为q(θ)=p+q∥+q⊥cosθ+(u×q⊥)sinθ。沿任意固定分离方向n的投影可以写成C+Acosθ+Bsinθ。在整个角度区间内检查端点以及atan2(B,A)+kπ处的'
    '极值，可得精确投影上下界。若某个工具起始面法向或环境面法向能在整个区间分离两凸片，则整个区间安全；否则递归二分。保守认证只使用面法向，不需要穷举棱边叉积轴才能保证安全，但可能拒绝实际可行运动。每段最多128次区间检查，达'
    '到上限时停止在已经认证的前缀。AABB采用端点包围盒加最大旋转半径对应弓高，仅用于保守筛选。微小数值容差为1e-10 mm，终止空间尺度1e-8 mm，实际穿透与共同边界残差另行审计。\n'
    '\n'
    '平移部分仍用凸半空间时间区间解析求扫掠中心。旋转主体以不超过1°角间隔采样已认证弧线，在每个姿态只记录工具真实材料内部中心，因此得到连续旋转扫掠集合的保守子集；受阻后立即返回的不足8%试转小段不额外加入自由点。不把两姿态'
    '之间的中心连线当作真实材料轨迹，也不声称完整解析了旋转扫掠体积。0.03 mm内缩继续保留。路径安全认证与自由证据采样是不同步骤，碰撞安全不依赖这1°的采样间隔。\n'
    '\n'
    '#### 5.13.4. 自由空间如何进入聚类、模板匹配与装配概率\n'
    '\n'
    '永久布尔网格保留全部曾确认自由的中心。参考平面下的中心在2 mm格点上形成六邻接连通分量。若两个凹部接触簇均在3.5 mm范围内接近同一自由分量，且合并后XY跨度小于21 '
    'mm，则允许合并碎片。板上与板下接触继续分开。该连通关系是离散关联启发式：确认中心为空不意味着整个体素或相邻中心之间全部为空，因此它不是连续空腔连通性的严格证明；缺少自由连通证据也不能证明两个簇属于不同对象。\n'
    '\n'
    '模板匹配从永久自由中心和原有端点材料采样联合选择约束，限制在簇中心13 mm邻域、对应凹凸半空间、|z|≤15 '
    'mm。每模板优化保留最多120个空闲样本：80个均匀分布样本和40个高违约样本；无初值时优先参考平面附近。拟合后在最多2400个局部样本上复核，若最大材料违约超过0.08 '
    'mm且样本多于120，则用当前最严重违约点再优化一次。全量局部均方违约进入候选代价，随后参与库存指派与地图权重。凸体不得占用已测自由点；凹孔应包含对应板下自由点。新扫掠中心进入局部邻域后强制使旧的“样本数量相同即可复用”'
    '缓存失效。微动作停止姿态也提供原版同类的工具材料端点采样。\n'
    '\n'
    '装配候选继续使用原有13个协方差积分样本和原有失败反馈。在扫掠策略中，每个样本还按实测局部自由点的材料违约降权，然后重新归一化。因此自由空间会同时影响模板参数、地图概率和装配成功概率，而不是仅作为独立奖励加在最终分数上。'
    '降权采用有限残差尺度，是工程近似后验；不宣称精确贝叶斯推断，也不利用目标真值来提高成功率。\n'
    '\n'
    '#### 5.13.5. 近参考平面的收益与工具姿态\n'
    '\n'
    '扫掠评分使用r(q)=exp(-|z(q)|/5 mm)弱化高空自由体积。对每张预测地图，先以36个下降高度和实际工具表面样本近似预测首次阻挡，取其之前的无碰撞层，再计算该前缀的真实工具材料扫掠中心。地图中背景板材料场应'
    '为z，负值表示板下材料；扫掠预测使用该符号，未扫掠的旧方法保持其原实现。几何预测只访问在线地图，真实场景只用于执行与离线评价。\n'
    '\n'
    '新的自由信息代理为ln(2)/100乘各地图加权的未见中心相关性之和，新颖度为未见中心相关性占本候选全部相关性之比；全部中心已经访问过时二者严格为零。停止高度的地图分歧提供有限观测熵；靠近预测模板表面3 '
    'mm以内的新自由中心按平移及可观测角度协方差加权，形成位姿收益代理。上述加权和不是严格联合互信息，可能存在相关信息重复计数；地图不足、模板错误或2 mm网格漏掉薄特征时，预测也会失效。\n'
    '\n'
    '候选姿态在原支撑点补偿基础上增加0、±0.3、±0.6、±0.9、±1.2 '
    'rad倾斜和两个偏航方向，每个局部位置只比较原姿态和两种轮换姿态，再选一个进入位置评分。全域覆盖也比较三个姿态。姿态目标是可达且接近参考平面的未知材料扫掠体积，不是工具包围盒体积；预测空腔是否允许某个倾斜工具进入会改变该'
    '值。局部仍为18个位置，覆盖与选簇总体调度保留。两种扫掠IG在相同信念和历史下共享探索候选，IG_assembly的区别仍是装配候选和逐步任务收益仲裁。\n'
    '\n'
    '### 8.1. 附加物理成本与比较边界\n'
    '\n'
    '接触附近多次偏转不额外计高层步数是本次实验的明确设定。公平解释需要同时报告每运行旋转触觉读数、累计旋转角、附加往返平移长度及每动作计算时间。旋转策略获得更多传感器读数，故即使800步内更快完成，也不能单独证明“仅靠自由空'
    '间表示、在相同传感器预算下”的因果优势。本批是整套扫掠策略与原策略的比较；旋转读数、聚类、拟合约束和姿态评分的独立贡献需要额外消融，不能由主比较拆解。\n'
    '\n'
    '开发试验使用正式种子以外的30、31及凸体数1、4、7，只对information_gain_assembly_sweep比较8°/2分支/0.2 mm、16°/4分支/0.35 mm、28°/6分支/0.6 '
    'mm，共18次完整800步上限运行。三档同时改变角度、分支数及退让距离，属于运动配置比较，不能拆解为单个角度参数的因果效应。选择依据以开发集首次全定位截断步数为主，装配完成与实际成本为辅助；选定配置随后统一用于三个扫掠方'
    '法。正式种子10—19的70条件/方法完整保留，不从开发试验补齐或复制结果。开发样本较少，且调参围绕装配IG，所选方案只是在本次候选集合中的经验选择，不能证明全局最优角度或其他方法的最优参数。'
)
_sweep_DEVELOPMENT_RESULTS = [
    ('light: 8° / 2 / 0.2 mm', 6, '541.17', '543.50', '6.667', '5.000'),
    ('balanced: 16° / 4 / 0.35 mm', 6, '404.17', '408.50', '7.833', '6.833'),
    ('wide: 28° / 6 / 0.6 mm', 6, '604.50', '606.67', '7.167', '5.000'),
]


def _sweep_rotation_report(text, rows, args, prefix):  # 定义函数：补充接触旋转的表示和运行说明。
    (motion, costs) = _sweep_ROTATION_REPORT_NOTES.split('### 8.1.', 1)
    text = text.replace(
        '本版使用无穿透首次接触，不对点/线/面分类。',
        '非扫掠策略保持原来的无穿透首次接触；三种扫掠策略追加按接触布局选择的附近旋转。',
    )
    text = text.replace(
        '路径中不改变姿态，接触前没有物理穿透。',
        '这描述固定姿态直线接近；扫掠变体的接触后旋转另见第5.13.3节。',
    )
    text = text.replace(
        '第5.1—5.12节解读复用的探索器', '第5.1—5.12节解读保持不变的非扫掠探索器；扫掠变体以第5.13节为准'
    )
    text = text.replace(
        '新运行入口为`simulate_assembly_3d_v3.py`，只读导入原`simulate_assembly_3d.py`。',
        '新运行入口为`simulate_assembly_3d_v3.py`，只读导入原`simulate_assembly_3d.py`。接触旋转、连续安全认证、自检和可恢复正式批次均已整合到此文件，两个辅助脚本已删除。',
    )
    text = text.replace(
        '每动作最多返回3个无对象标签的共同边界点',
        '每次传感器读数最多返回3个无对象标签的共同边界点，扫掠高层动作合并多次读数',
    )
    text = text.replace(
        '探索返回最多3个真实共同边界点和停止信息',
        '每次触觉读数返回最多3个真实共同边界点和停止信息；扫掠探索合并多个微动作的读数',
    )
    text = text.replace(
        '扫掠变体只将接触前路径体素作为自由空间证据',
        '扫掠变体仅将已执行下降、旋转及退让/重新接触路径内的材料中心作为自由空间证据',
    )
    start = text.index('### 5.13. 扫掠自由空间的新增表征')
    end = text.index('#### 5.13.1.', start)
    introduction = (
        '### 5.13. 扫掠自由空间的新增表征\n'
        '\n'
        '仅三个 `_sweep` 方法增加连续下降与接触附近旋转的自由空间证据，非扫掠方法保持行为。永久2 mm网格覆盖x∈[0,120]、y∈[0,80]、z∈[-18,30] mm，共57600个中心。布尔载荷56.25 '
        'KiB，公共中心坐标1350 KiB。网格中心确认自由不代表整个立方体自由；中心数乘8 mm³只是体积代理。仅执行后实测路径贡献证据，预测地图生成的中心不写入自由记忆，母头空腔不被填成实体。\n'
        '\n'
        '局部IG分数为停止观测熵+0.10位姿收益代理+0.5二维位置新颖度+0.35扫掠信息代理+0.75扫掠新颖度。前沿变体仍不使用接触IG，其局部分数为位置新颖度+0.75扫掠新颖度。18个局部位置保留，但每个位置先比较三'
        '种姿态；全域覆盖也根据可达扫掠选择姿态。全域动作的探索/装配仲裁效用仍沿用原0.7基准，装配宏动作不生成无碰撞证据。装配任务权重仍为8。\n'
        '\n'
        '数值兼容处理保持上版：Qx凸包失败时平移并等比缩放输入，重建后恢复半空间、面积和体积并核查顶点包含；不随机抖动，不跳过种子，8方法共享同一几何后端。\n'
        '\n'
    )
    text = text[:start] + introduction + text[end:]
    start = text.index('#### 5.13.2.')
    end = text.index('### 5.14.', start)
    formula = (
        '#### 5.13.2. 信息量、新颖度与证据作用\n'
        '\n'
        '令F为已实测自由中心集合、S_m为地图m预测可达的扫掠中心，r(q)=exp(-|z(q)|/5)。定义U_m=Σ(q∈S_m\\F)r(q)，V_m=Σ(q∈S_m)r(q)，则\n'
        '\n'
        '$$\\widetilde I_{sweep}=\\frac{\\ln2}{100}\\sum_mw_mU_m,\\qquad N_{sweep}=\\sum_mw_m\\frac{U_m}{\\max(1,V_m)}.$$\n'
        '\n'
        '执行后F取并集，不因拟合采样上限遗忘。重复区域新增收益为零。原v2已使用停止姿态材料采样；本次新增连续路径、旋转和相关推断，不应把对照描述为完全没有自由空间约束。占据熵代理和观测熵可能相关，二者加权和不等于严格联合互信息'
        '。\n'
        '\n'
    )
    text = text[:start] + formula + motion + ('\n') + text[end:]
    text = text.replace(
        '全域发现和选簇调度保持原规则，新增评分只作用于局部候选；',
        '全域发现和选簇总体调度保留，姿态选择、局部评分及后端自由空间约束已更新；',
    )
    profile = getattr(args, 'sweep_profile', rows[0].get('sweep_profile', 'balanced'))
    costs = (
        '### 8.1.'
        + costs
        + ('\n' '\n' '正式配置：`')
        + profile
        + '`，参数为`'
        + str(_sweep_SWEEP_PROFILES[profile])
        + ('`。\n' '\n')
    )
    if _sweep_DEVELOPMENT_RESULTS:
        costs += _sweep_table(
            ['开发配置', '运行数', '首次全定位截断均值', '装配截断均值', '末步定位/8', '装配/8'],
            _sweep_DEVELOPMENT_RESULTS,
        ) + ('\n' '\n')
    costs += (
        _sweep_table(
            ['方法', '旋转XYZ读数/运行', '累计旋转/度', '附加平移/mm', '秒/高层动作'],
            [
                (
                    method,
                    '{:.1f}'.format(
                        _sweep_np.mean(
                            [row.get('rotation_queries', 0) for row in rows if row['method'] == method]
                        )
                    ),
                    '{:.1f}'.format(
                        _sweep_np.rad2deg(
                            _sweep_np.mean(
                                [
                                    row.get('rotation_radians', 0.0)
                                    for row in rows
                                    if row['method'] == method
                                ]
                            )
                        )
                    ),
                    '{:.1f}'.format(
                        _sweep_np.mean(
                            [
                                row.get('rotation_translation', 0.0)
                                for row in rows
                                if row['method'] == method
                            ]
                        )
                    ),
                    '{:.3f}'.format(
                        _sweep_np.mean(
                            [row['mean_step_seconds'] for row in rows if row['method'] == method]
                        )
                    ),
                )
                for method in args.methods
            ],
        )
        + ('\n' '\n' '![接触附近旋转成本](')
        + prefix
        + ('rotation_costs.png)\n' '\n')
    )
    text = text.replace('## 9. 运行、存储与复核', costs + '## 9. 运行、存储与复核')
    text = text.replace(
        '--start-tool {} --methods'.format(args.start_tool),
        '--start-tool {} --sweep-profile {} --methods'.format(args.start_tool, profile),
    )
    reproduction = (
        '\n'
        '\n'
        '参数开发试验可分别以`light`、`balanced`、`wide`替换以下配置运行，三次各6条件，均为800步上限；`--smoke-test`只解除正式560条件限制，并不缩短这里的800步预算，`--no-plo'
        'ts`避免开发结果覆盖正式报告。\n'
        '\n'
        '```powershell\n'
        'python -B simulate_assembly_3d_v3.py --smoke-test --seed-start 30 --seeds 2 --solid-counts 1 4 7 --budget 800 '
        '--methods information_gain_assembly_sweep --sweep-profile balanced --no-plots\n'
        '```\n'
        '\n'
    )
    text = text.replace('## 9. 运行、存储与复核', '## 9. 运行、存储与复核' + reproduction)
    resume = (
        '\n'
        '\n'
        '完整正式批次也可用同一入口执行断点恢复：\n'
        '\n'
        '```powershell\n'
        'python -B simulate_assembly_3d_v3.py --resume-formal --sweep-profile balanced --workers 64\n'
        '```\n'
        '\n'
        '默认临时目录来自系统临时路径，可用`--checkpoint`指定；恢复前核验数值源码指纹、种子、比例、方法、预算、初始工具与旋转配置。完整导出成功后自动删除临时压缩状态。`--baselines-only`和`--sw'
        'eeps-only`只用于分批计算，不能当作完整正式结果。\n'
        '\n'
        '本批先完成独立计算，再将旋转和批次逻辑搬入主文件；整合前后对57个函数和类做语法树等价核对，并对20步前沿扫掠与装配IG扫掠逐项比较风险、定位、装配、接触、自由中心和运动成本，结果完全一致。单文件完整自检及压缩检查点保存'
        '/恢复测试通过；正式560条件未因纯代码搬移重复计算。交付源码哈希对应最终整合文件。\n'
        '\n'
    )
    text = text.replace('## 9. 运行、存储与复核', '## 9. 运行、存储与复核' + resume)
    significant = [
        result['swept']
        for result in _sweep_swept_pair_statistics(rows, args.budget)
        if result['mean'] < 0.0 and result['p_holm'] < 0.05
    ]
    conclusion = (
        '按预定主终点与Holm校正，得到显著加速的配对为：' + ', '.join(significant) + '。'
        if significant
        else '按预定主终点与Holm校正，本批没有足够证据证明三种扫掠变体中的任何一种显著加快首次全定位。'
    )
    best = min(
        args.methods,
        key=lambda method: _sweep_np.mean(
            [row['first'] or args.budget + 1 for row in rows if row['method'] == method]
        ),
    )
    conclusion += (
        ' 首次全定位截断均值最低的方法为`'
        + best
        + ('`；这是描述性排序，不是对八方法全部两两比较的显著性结论。\n' '\n')
    )
    text = text.replace('## 7. 逐比例结果与回放入口', conclusion + '## 7. 逐比例结果与回放入口')
    text = text.replace('最大3点约束', '每次读数最大3点约束、微动作合并点数与旋转安全认证')
    return text


def _sweep_rotation_cost_plot(output, rows):  # 定义函数：绘制额外旋转和平移开销。
    (fig, axes) = _geometry_plt.subplots(1, 3, figsize=(16, 5))
    for axis, key, scale, label in zip(
        axes,
        ['rotation_queries', 'rotation_radians', 'rotation_translation'],
        [1.0, 180.0 / _sweep_np.pi, 1.0],
        [
            'Additional XYZ readings / run',
            'Accumulated rotation [degrees]',
            'Additional translation [mm]',
        ],
    ):
        for index, method in enumerate(_sweep_METHODS):
            values = [row.get(key, 0.0) * scale for row in rows if row['method'] == method]
            if values:
                axis.bar(index, _sweep_np.mean(values), color=_sweep_COLORS[method])  # 绘制柱状图。
        axis.set(xticks=range(len(_sweep_METHODS)), ylabel=label)
        axis.set_xticklabels(_sweep_METHODS, rotation=35, ha='right', fontsize=6)  # 设置横轴刻度文字。
    _geometry_finish(fig, output, 'rotation_costs.png')  # 保存图表并关闭画布。


def _sweep_finish_v3(fig, output, name):  # 定义函数：统一导出图表布局与清晰度。
    if name == 'overall_comparison.png':
        fig.axes[1].set_ylabel(('Correct shape and pose\n' '(objects / 8)'))  # 设置纵轴名称。
        fig.axes[2].set_ylabel(('First complete localization\n' '(failure = budget + 1)'))  # 设置纵轴名称。
    fig.tight_layout()  # 自动整理图形布局。
    fig.savefig(str(output / name), dpi=150, bbox_inches='tight')  # 保存当前图表。
    _geometry_plt.close(fig)  # 关闭已完成的图形或文件。


def _sweep_export_ratio_v3(task):  # 定义函数：导出单个凹凸比例的图表。
    global _geometry_METHODS, _geometry_finish, _geometry_plot_examples  # 声明需临时替换并恢复的共享函数或类绑定，保持整合前的作用域效果。
    (folder, selected, budget, count, methods) = task
    _geometry_METHODS = methods  # 四种基础探索策略的执行与绘图顺序；扩展方法在扫掠层接入。
    _geometry_COLORS.update(_sweep_COLORS)  # 吸收本次观测并更新接触、自由空间与候选地图。
    _geometry_plot_examples = _sweep_plot_examples_v2
    _geometry_finish = _sweep_finish_v3
    folder.mkdir(exist_ok=True)  # 创建输出或检查点目录。
    _geometry_summary_plots(folder, selected, budget, [count])  # 绘制方法、比例和探索曲线汇总。
    _sweep_contact_diagnostics_v3(folder, selected)  # 绘制接触证据和自由空间诊断。
    _sweep_assembly_plots(folder, selected, budget)  # 绘制装配成功率、完成时间及阶段指标。
    _sweep_spiral_plots(folder, selected, budget)  # 绘制螺旋恢复结果与内部搜索代价。
    _sweep_switching_plots(folder, selected, budget)  # 绘制工具阶段与换件统计。
    _sweep_seed_variability_plots(folder, selected, budget)  # 绘制种子和凹凸比例的表现分布。
    return count


def _sweep_export_results(output, rows, args, elapsed, hashes):  # 定义函数：导出已完成实验的图表与报告。
    """全部计算完成后导出本批图表，不覆盖旧程序的结果目录。"""
    global _geometry_METHODS, _geometry_finish, _geometry_plot_examples  # 声明需临时替换并恢复的共享函数或类绑定，保持整合前的作用域效果。
    output.mkdir(parents=True, exist_ok=True)  # 创建输出或检查点目录。
    if any((p.is_file() and p.suffix.lower() not in ['.png', '.gif'] for p in output.rglob('*'))):
        raise ValueError('V2 output must contain charts only')
    for path in output.rglob('*'):
        if path.is_file():
            path.unlink()  # 仅清理显式指定的新图表目录中的旧图。
    _geometry_METHODS = args.methods  # 四种基础探索策略的执行与绘图顺序；扩展方法在扫掠层接入。
    _geometry_COLORS.update(_sweep_COLORS)  # 只修改当前导入进程的绘图配置，不写原源文件。
    _geometry_plot_examples = _sweep_plot_examples_v2  # 避免旧导出器截断到四种方法。
    _geometry_finish = _sweep_finish_v3
    _geometry_tool_gallery(output)  # 绘制八类公母工具。
    _geometry_summary_plots(output, rows, args.budget, args.solid_counts)  # 绘制方法、比例和探索曲线汇总。
    _sweep_contact_diagnostics_v3(output, rows)  # 绘制接触证据和自由空间诊断。
    _sweep_assembly_plots(output, rows, args.budget)  # 绘制装配成功率、完成时间及阶段指标。
    _sweep_spiral_plots(output, rows, args.budget)  # 螺旋成本和逐步效用诊断。
    _sweep_switching_plots(output, rows, args.budget)  # 绘制工具阶段与换件统计。
    _sweep_seed_variability_plots(output, rows, args.budget)  # 绘制种子和凹凸比例的表现分布。
    _sweep_swept_plots(output, rows, args.budget)  # 绘制扫掠方法的配对结果。
    _sweep_rotation_cost_plot(output, rows)  # 绘制额外旋转和平移开销。
    _sweep_sweep_geometry_plot(output)  # 绘制工具扫掠空间表示示意。
    benchmark = _geometry_representation_benchmark(output)
    ratio_tasks = [
        (
            output / 'holes_{}_solids_{}'.format(8 - count, count),
            [row for row in rows if row['solid_count'] == count],
            args.budget,
            count,
            args.methods,
        )
        for count in args.solid_counts
    ]
    with _sweep_ProcessPoolExecutor(max_workers=min(args.workers, len(ratio_tasks))) as executor:  # 在受控上下文中管理文件或执行器的生命周期。
        for count in executor.map(_sweep_export_ratio_v3, ratio_tasks):
            print('EXPORTED ratio holes={} solids={}'.format(8 - count, count), flush=True)
    _sweep_report_v3(  # 按内嵌模板组织基础报告内容。
        output.parent / 'simulate_assembly_3d_v3代码详细解读与结果分析.md',
        output,
        rows,
        args,
        elapsed,
        hashes,
        benchmark,
    )
    for path in output.rglob('*'):
        if path.is_file():
            assert path.suffix.lower() in ['.png', '.gif']  # 核对path.suffix.lower()属于'.png'、'.gif'，失败时保留原有断言行为。
            with _sweep_Image.open(str(path)) as image:  # 在受控上下文中管理文件或执行器的生命周期。
                image.verify()  # 核验导出的图像文件。
    print(
        'EXPORT verified charts={} output={}'.format(
            len([p for p in output.rglob('*') if p.is_file()]), output
        ),
        flush=True,
    )


_refit_MODULE_DOC = 'V4: controlled IG_assembly exploration and fitting experiments; v3 stays read-only.'  # 保存本层说明文本，供命令行或报告读取。
import os as _refit_os  # 导入os，供本文件直接使用。

for _refit_thread_key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    _refit_os.environ[_refit_thread_key] = '1'
import argparse as _refit_argparse  # 导入argparse，供本文件直接使用。
import gzip as _refit_gzip  # 导入gzip，供本文件直接使用。
import hashlib as _refit_hashlib  # 导入hashlib，供本文件直接使用。
import json as _refit_json  # 导入json，供本文件直接使用。
import pickle as _refit_pickle  # 导入pickle，供本文件直接使用。
import sys as _refit_sys  # 导入sys，供本文件直接使用。
import tempfile as _refit_tempfile  # 导入tempfile，供本文件直接使用。
import time as _refit_time  # 导入time，供本文件直接使用。
from concurrent.futures import (  # 导入ProcessPoolExecutor、as_completed，供本文件直接使用。
    ProcessPoolExecutor as _refit_ProcessPoolExecutor,
    as_completed as _refit_as_completed,
)
from pathlib import Path as _refit_Path  # 导入Path，供本文件直接使用。
from types import SimpleNamespace as _refit_SimpleNamespace  # 导入SimpleNamespace，供本文件直接使用。
import numpy as _refit_np  # 导入numpy，供本文件直接使用。
from scipy.spatial import cKDTree as _refit_cKDTree  # 导入cKDTree，供本文件直接使用。
from scipy.spatial.transform import Rotation as _refit_Rotation  # 导入Rotation，供本文件直接使用。

_refit_ROOT = _refit_Path(__file__).resolve().parent
_refit_TASK_METHODS = ('information_gain_assembly', 'information_gain_assembly_sweep')
_refit_DEFAULTS = dict(  # 完整保留局部探索与重拟合的默认参数。
    radius=7.0,
    radial_scale=1.25,
    candidates=18,
    grid=4.0,
    novelty=0.5,
    adaptive=False,
    refit=False,
    predictor=False,
    orientations=False,
    stall=48,
    memory=120,
    revisit=0.04,
)
_refit_PROFILES = {  # 完整保留既有配置及数值，整合时不筛选或调整配置。
    'baseline': dict(_refit_DEFAULTS),
    'range': dict(
        _refit_DEFAULTS, radius=10.0, radial_scale=1.6, candidates=24, grid=3.0, orientations=True
    ),
    'dense': dict(
        _refit_DEFAULTS,
        radius=6.0,
        radial_scale=1.25,
        candidates=24,
        grid=2.0,
        novelty=0.9,
        orientations=True,
    ),
    'adaptive': dict(
        _refit_DEFAULTS,
        radius=9.0,
        radial_scale=1.5,
        grid=3.0,
        orientations=True,
        adaptive=True,
        revisit=0.3,
    ),
    'refit': dict(_refit_DEFAULTS, refit=True),
    'combined': dict(
        _refit_DEFAULTS,
        radius=9.0,
        radial_scale=1.5,
        grid=3.0,
        orientations=True,
        adaptive=True,
        revisit=0.3,
        refit=True,
        predictor=True,
    ),
}
_refit_SELECTED_PROFILE = 'refit'
_refit_ORIGINAL_BELIEF = _sweep_AssemblyBelief  # 保留继承前的信念类引用，保证初始化和临时替换的语义。
_refit_ORIGINAL_POLICY = _sweep_AssemblyPolicy  # 保留继承前的策略类引用，保证初始化和临时替换的语义。

# 重拟合恢复：在新增证据或停滞时重新搜索局部位姿，利用失败反馈评估替代解。
class _refit_ImprovedBelief(_refit_ORIGINAL_BELIEF):  # 定义类：按停滞与新增证据触发局部重拟合。

    def __init__(self):  # 定义函数：初始化对象状态并保留继承层的既有配置。
        super().__init__()  # 初始化对象状态并保留继承层的既有配置。
        self.config = dict(_refit_DEFAULTS)
        self.current_kind = 1
        self.restart_steps = {}
        self.refit_count = 0
        self.refit_changes = 0

    def candidate_merit(self, candidate, male):  # 定义函数：用拟合代价及失败反馈违约评价候选。
        hypothesis = dict(candidate, male=male)
        contradictions = sum(
            (
                not success
                and command['kind'] == candidate['kind']
                and (_sweep_spiral_hit(command, hypothesis, command.get('spiral_path')) is not None)
                for (command, success) in self.feedback[-32:]
            )
        )
        return candidate['score'] + 4.0 * contradictions

    def recover_candidates(self):  # 定义函数：在证据积累和停滞时重新启动模板拟合。
        if not self.config['refit'] or self.current_kind is None:
            return
        kind = self.current_kind
        if kind in self.completed:
            return
        for track in self.previous:
            points = self.points[track['indices']]
            male = bool(_refit_np.max(points[:, 2]) > 1e-05)
            old = track['candidates'][kind]
            key = (kind, tuple(_refit_np.round(track['center'][:2] / 6.0).astype(int)))
            last = self.restart_steps.get(key, 0)
            if len(points) < 8 or self.steps - last < 48:
                continue
            self.restart_steps[key] = self.steps
            self.refit_count += 1
            nearby = _refit_np.linalg.norm(self.empty[:, :2] - track['center'][:2], axis=1) < 13.0
            halfspace = self.empty[:, 2] > 0.0001 if male else self.empty[:, 2] < -0.0001
            empty = self.empty[nearby & halfspace]
            fitter = self.fit_free if self.sweep_enabled else _sweep__FIT_CANDIDATE
            fresh = fitter(points, kind, nfev=100, empty=empty, male=male)
            candidates = [old, fresh]
            phase = (self.refit_count - 1) % 4
            for offset in range(4):
                start = old['pose'].copy()
                angle = (phase * 4 + offset) * 2.399963
                start[:2] += 2.0 * _refit_np.array([_refit_np.cos(angle), _refit_np.sin(angle)])
                start[2] += [-2.0, 2.0, -1.0, 1.0][offset]
                perturb = _refit_Rotation.from_rotvec(
                    [0.45 * _refit_np.cos(angle), 0.45 * _refit_np.sin(angle), (offset - 1.5) * 0.4]
                )
                start[3:] = (perturb * _refit_Rotation.from_rotvec(start[3:])).as_rotvec()
                candidates.append(fitter(points, kind, start, 100, empty, male))
            best = min(candidates, key=lambda item: self.candidate_merit(item, male))
            if best is not old:
                best.update(points=len(points), restart_count=len(points))  # 吸收本次观测并更新接触、自由空间与候选地图。
                track['candidates'][kind] = best
                track['empty_count'] = -1
                self.refit_changes += 1

    def update(self, observation):  # 定义函数：吸收本次观测并更新接触、自由空间与候选地图。
        self.recover_candidates()  # 在证据积累和停滞时重新启动模板拟合。
        return super().update(observation)


class _refit_ImprovedPolicy(_refit_ORIGINAL_POLICY):  # 定义类：保留既有候选范围、预测与恢复配置。

    def __init__(self, method, seed, belief, start_kind=1, inventory=None):  # 定义函数：初始化对象状态并保留继承层的既有配置。
        super().__init__(method, seed, belief, start_kind, inventory)  # 初始化对象状态并保留继承层的既有配置。
        self.profile = _refit_os.environ.get('ASSEMBLY_V4_PROFILE', _refit_SELECTED_PROFILE)
        self.config = (
            dict(_refit_PROFILES[self.profile])
            if method in _refit_TASK_METHODS
            else dict(_refit_DEFAULTS)
        )
        belief.config = self.config
        self.signature = None
        self.last_progress = 0
        self.stage_start = 0
        self.stage_kind = self.current_kind
        self.local_counts = {}
        self.global_actions = 0
        self.recovery_actions = 0
        spacing = self.config['grid']
        (grid_x, grid_y) = _refit_np.meshgrid(
            _refit_np.arange(2.0, 120.0, spacing), _refit_np.arange(2.0, 80.0, spacing), indexing='ij'
        )
        self.search_grid = _refit_np.c_[grid_x.ravel(), grid_y.ravel()]

    def next(self, step):  # 定义函数：选择下一次探索或装配动作。
        self.belief.current_kind = self.current_kind
        counts = dict(self.local_counts)
        (global_actions, recovery_actions) = (self.global_actions, self.recovery_actions)
        command = super().next(step)
        if command['mode'] == 'assembly':
            self.local_counts = counts
            (self.global_actions, self.recovery_actions) = (global_actions, recovery_actions)
        return command

    def contact_information(self, command):  # 定义函数：用当前局部几何预测接触观测的信息增益。
        if not self.belief.maps:
            return (0.0, 0.0, 0.0)
        tool = _geometry_transform(
            _geometry_probe_samples(command['kind'], command['female']), command['pose']
        )
        heights = _refit_np.linspace(70.0, 0.0, 36)
        cloud = (tool[None, :, :] + heights[:, None, None] * [0.0, 0.0, 1.0]).reshape(-1, 3)
        (weights, codes, gains) = ([], [], [])
        rng = _refit_np.random.RandomState(117)
        for candidate_map in self.belief.maps[:3]:
            nearby = [
                entry
                for entry in candidate_map['items']
                if _refit_np.linalg.norm(entry['pose'][:2] - command['pose'][:2]) < 23.0
            ]
            for draw in range(2):
                items = []
                for entry in nearby:
                    pose = entry['pose'].copy()
                    if draw:
                        deviation = _refit_np.minimum(
                            _refit_np.sqrt(_refit_np.maximum(_refit_np.diag(entry['covariance']), 0.0)),
                            [1.5, 1.5, 1.5, 0.2, 0.2, 0.2],
                        )
                        pose += rng.normal(size=6) * deviation
                    items.append((entry, pose))

                def material(samples):  # 定义函数：处理material对应的运行步骤。
                    values = samples[:, 2].copy()
                    for entry, pose in items:
                        signed = _geometry_field(samples, entry['kind'], pose)
                        values = (
                            _refit_np.minimum(values, _refit_np.maximum(signed, -samples[:, 2]))
                            if entry['male']
                            else _refit_np.maximum(values, -signed)
                        )
                    return values

                occupied = (material(cloud).reshape(len(heights), len(tool)) <= 0.0).any(axis=1)
                stages = _refit_np.flatnonzero(occupied)
                weight = candidate_map['weight'] * 0.5
                weights.append(weight)
                if not len(stages):
                    codes.append((-999, 0))
                    continue
                stage = int(stages[0])
                (low, high) = (heights[stage], heights[max(stage - 1, 0)])
                for unused in range(7):
                    middle = (low + high) * 0.5
                    if material(tool + [0.0, 0.0, middle]).min() <= 0.0:
                        low = middle
                    else:
                        high = middle
                stopped = tool + [0.0, 0.0, high]
                hit = stopped[_refit_np.argsort(_refit_np.abs(material(stopped)))[:3]]
                feature = False
                for entry, pose in items:
                    reachable = hit[_refit_np.abs(_geometry_field(hit, entry['kind'], pose)) < 0.25]
                    if not len(reachable):
                        continue
                    feature = True
                    if draw or entry.get('assembled'):
                        continue
                    jacobian = []
                    for axis in range(6):
                        delta = _refit_np.eye(6)[axis] * (0.005 if axis < 3 else 0.001)
                        jacobian.append(
                            (
                                _geometry_field(reachable, entry['kind'], pose + delta)
                                - _geometry_field(reachable, entry['kind'], pose - delta)
                            )
                            / (2.0 * delta[axis])
                        )
                    jacobian = _refit_np.asarray(jacobian).T
                    matrix = (
                        _refit_np.eye(len(reachable))
                        + jacobian.dot(entry['covariance']).dot(jacobian.T) / 0.15**2
                    )
                    gains.append(weight * _refit_np.linalg.slogdet(matrix)[1])
                codes.append((int(round(high / 0.25)), int(feature)))
        weights = _refit_np.asarray(weights)
        weight_sum = weights.sum()
        weights /= weight_sum
        unique = sorted(set(codes))
        channel = _refit_np.full((len(codes), len(unique)), 0.08 / len(unique))
        for index, code in enumerate(codes):
            channel[index, unique.index(code)] += 0.92
        mutual = _geometry_entropy(weights.dot(channel)) - sum(
            (weight * _geometry_entropy(row) for (weight, row) in zip(weights, channel))
        )
        return (max(0.0, mutual), float(sum(gains) / weight_sum), float(len(unique)))

    def information(self, command):  # 定义函数：计算候选动作的信息增益与位姿评分。
        if self.config['predictor']:
            return self.contact_information(command)
        return super().information(command)

    def command_choices(self, point, serial):  # 定义函数：构造同一位置的可选工具朝向。
        if not self.config['orientations']:
            if self.use_sweep:
                return [
                    self.held_command(
                        _refit_np.r_[point[:2], 0.0], self.action_steps, self.start_kind, serial % 5
                    ),
                    self.oriented_command(point, 1 + serial % 8),
                    self.oriented_command(point, 10 + serial % 8),
                ]
            return [
                self.held_command(
                    _refit_np.r_[point[:2], 0.0], self.action_steps, self.start_kind, serial % 5
                )
            ]
        result = []
        for direction in [0, 1 + serial % 8, 10 + serial % 8]:
            command = self.oriented_command(point, direction)
            if direction:
                yaw = serial // 8 % 4 * _refit_np.pi / 4.0
                matrix = _geometry_rotation([0.0, 0.0, yaw]).dot(_geometry_rotation(command['pose'][3:]))
                command['pose'][3:] = _refit_Rotation.from_matrix(matrix).as_rotvec()
                vertices = _refit_np.vstack(
                    [
                        part['vertices']
                        for part in _geometry_probe_cells(command['kind'], command['female'])
                    ]
                )
                rotated = vertices.dot(matrix.T)
                support = rotated[rotated[:, 2] <= rotated[:, 2].min() + 1e-06].mean(axis=0)
                command['pose'][:2] = _refit_np.asarray(point)[:2] - support[:2]
            result.append(command)
        return result

    def exploration_candidate(self):  # 定义函数：生成探索候选并按当前策略选优。
        if self.external_name not in _refit_TASK_METHODS or self.profile in ['baseline', 'refit']:
            return super().exploration_candidate()
        self.sweep_cache = {}
        groups = self.belief.groups(self.belief.points)
        adaptive = self.config['adaptive']
        if self.stage_kind != self.current_kind:
            self.stage_start = len(self.actions)
            self.stage_kind = self.current_kind
            self.local_counts = {}
            self.last_progress = self.action_steps
        signature = (len(self.belief.points), len(self.belief.completed))
        if signature != self.signature:
            self.signature = signature
            self.last_progress = self.action_steps
        stalled = adaptive and self.action_steps - self.last_progress >= self.config['stall']
        recent = (
            self.actions[max(self.stage_start, len(self.actions) - self.config['memory']) :]
            if adaptive
            else self.actions
        )
        history = _refit_np.array(
            [entry.get('target_xy', entry['pose'][:2]) for entry in recent]
        ).reshape(-1, 2)
        coverage = not groups or (len(groups) < 8 and self.action_steps % 3 == 0)
        coverage = coverage or (stalled and self.action_steps % 2 == 0)
        centers = [self.belief.points[group].mean(axis=0) for group in groups]
        if groups and len(groups) < 8:
            visits = [
                sum((_refit_np.linalg.norm(point - center[:2]) < 11.0 for point in history))
                for center in centers
            ]
            coverage = coverage or all((value >= 40 for value in visits))
        if coverage:
            distance = (
                _refit_cKDTree(history).query(self.search_grid)[0]
                if len(history)
                else _refit_np.full(len(self.search_grid), 50.0)
            )
            for center in centers:
                distance[_refit_np.linalg.norm(self.search_grid - center[:2], axis=1) < 11.0] *= (
                    0.25 if stalled else 0.05
                )
            point = self.search_grid[int(_refit_np.argmax(distance))]
            self.global_actions += 1
            serial = self.action_steps
        else:
            priorities = []
            for group, center in zip(groups, centers):
                visit = sum((_refit_np.linalg.norm(point - center[:2]) < 11.0 for point in history))
                key = tuple(_refit_np.round(center[:2] / 6.0).astype(int))
                local = self.local_counts.get(key, 0)
                priority = 40.0 / (len(group) + 2.0) + 2.0 / _refit_np.sqrt(visit + 1.0) + 2.0
                if adaptive:
                    priority /= _refit_np.sqrt(1.0 + local / 8.0)
                if self.belief.tracks:
                    track_index = int(
                        _refit_np.argmin(
                            [
                                _refit_np.linalg.norm(track['center'] - center)
                                for track in self.belief.tracks
                            ]
                        )
                    )
                    estimate = next(  # 从当前候选地图中查找对应模板；不存在时使用缺省值。
                        (entry for entry in self.belief.estimates if entry['track'] == track_index), None
                    )
                    if (
                        estimate is not None
                        and _refit_np.linalg.norm(self.belief.tracks[track_index]['center'] - center)
                        < 8.0
                    ):
                        variance = _refit_np.trace(
                            estimate['covariance'][:3, :3]
                        ) + 20.0 * _geometry_orientation_variance(estimate)
                        priority += min(2.0, variance) - 2.0 + min(2.0, estimate['cost'] * 20.0)
                        if estimate.get('assembled') and adaptive:
                            priority *= 0.005
                        elif estimate.get('confirmed') and len(group) >= 18:
                            priority *= self.config['revisit']
                        if adaptive and estimate['kind'] == self.current_kind:
                            priority += 1.0
                priorities.append(priority)
            selected = int(_refit_np.argmax(priorities))
            cloud = self.belief.points[groups[selected]]
            center = cloud.mean(axis=0)
            center[:2] = (cloud[:, :2].max(axis=0) + cloud[:, :2].min(axis=0)) * 0.5
            key = tuple(_refit_np.round(centers[selected][:2] / 6.0).astype(int))
            self.local_counts[key] = self.local_counts.get(key, 0) + 1
            visit = sum((_refit_np.linalg.norm(point - center[:2]) < 11.0 for point in history))
            serial = self.local_counts[key] if adaptive else visit
            extent = float(
                _refit_np.clip(
                    _refit_np.ptp(cloud[:, :2], axis=0).max() * 0.5 + 1.0, 2.5, self.config['radius']
                )
            )
        if stalled:
            self.recovery_actions += 1
        (commands, records) = ([], [])
        count = 1 if coverage else self.config['candidates']
        for index in range(count):
            if not coverage:
                angle = (serial + index) * 2.399963
                radius = (serial + index) % 6 / 5.0 * self.config['radial_scale'] * extent
                point = center[:2] + radius * _refit_np.array(
                    [_refit_np.cos(angle), _refit_np.sin(angle)]
                )
                point = _refit_np.clip(point, [1.0, 1.0], [119.0, 79.0])
            choices = self.command_choices(point, serial + index)
            if self.use_sweep:
                command = max(
                    choices,
                    key=lambda trial: self.sweep_metrics(trial)['sweep_ig']
                    + 0.1 * self.sweep_metrics(trial)['pose_gain'],
                )
            else:
                command = choices[(serial + index) % len(choices)]
            novelty = (
                float(_refit_np.clip(_refit_cKDTree(history).query(point[:2])[0] / 2.0, 0.0, 1.0))
                if len(history)
                else 1.0
            )
            metrics = self.sweep_metrics(command) if self.use_sweep else {}
            (mi, pose, distinct) = self.information(command) if not coverage else (0.0, 0.0, 0.0)
            score = (
                mi
                + 0.1 * pose
                + self.config['novelty'] * novelty
                + _sweep_SWEEP_INFO_WEIGHT * metrics.get('sweep_ig', 0.0)
                + _sweep_SWEEP_NOVELTY_WEIGHT * metrics.get('sweep_novelty', 0.0)
            )
            records.append(
                dict(
                    mi=mi,
                    pose=pose,
                    distinct=distinct,
                    novelty=novelty,
                    score=score,
                    coverage=coverage,
                    stalled=stalled,
                    **metrics,
                )
            )
            commands.append(command)  # 保存一个待比较的探索或装配动作。
        selected = int(_refit_np.argmax([record['score'] for record in records]))
        self.actions.append(commands[selected])  # 保存一个待比较的探索或装配动作。
        self.decisions.append(records[selected])  # 保存最终执行动作的评分分解。
        return commands[selected]


def _refit_run_one(task):  # 定义函数：运行一个固定种子、凹凸比例和方法的实验条件。
    global _sweep_AssemblyBelief, _sweep_AssemblyPolicy  # 声明需临时替换并恢复的共享函数或类绑定，保持整合前的作用域效果。
    (profile, condition) = task
    _refit_os.environ['ASSEMBLY_V4_PROFILE'] = profile
    _refit_os.environ['ASSEMBLY_SWEEP_PROFILE'] = 'balanced'
    captured = {}  # 保存本条件创建的信念和策略对象，便于汇总审计字段。

    class CapturedBelief(_refit_ImprovedBelief):  # 定义类：记录本条件的信念对象供结束后统计。

        def __init__(self):  # 定义函数：初始化对象状态并保留继承层的既有配置。
            super().__init__()  # 初始化对象状态并保留继承层的既有配置。
            captured['belief'] = self

    class CapturedPolicy(_refit_ImprovedPolicy):  # 定义类：记录本条件的策略对象供结束后统计。

        def __init__(self, *args, **kwargs):  # 定义函数：初始化对象状态并保留继承层的既有配置。
            super().__init__(*args, **kwargs)  # 初始化对象状态并保留继承层的既有配置。
            captured['policy'] = self

    (_sweep_AssemblyBelief, _sweep_AssemblyPolicy) = (CapturedBelief, CapturedPolicy)
    try:
        row = _sweep_run_one(condition)
        (belief, policy) = (captured['belief'], captured['policy'])
        row.update(  # 吸收本次观测并更新接触、自由空间与候选地图。
            v4_profile=profile,
            v4_config=dict(policy.config),
            refit_count=belief.refit_count,
            refit_changes=belief.refit_changes,
            global_actions=policy.global_actions,
            recovery_actions=policy.recovery_actions,
            cluster_points=[len(group) for group in belief.groups(belief.points)],
        )
        _sweep_audit_switches(row)  # 核对固定工具顺序与仅成功后换件约束。
        return row
    finally:  # 无论成功或异常都执行清理并恢复共享绑定。
        (_sweep_AssemblyBelief, _sweep_AssemblyPolicy) = (_refit_ORIGINAL_BELIEF, _refit_ORIGINAL_POLICY)


_refit_REPORT_SECTION = 'V4 reporting follows; numerical fingerprint excludes this section.'
_refit_DEVELOPMENT_SUMMARY = [
    {
        'profile': 'adaptive',
        'method': 'information_gain_assembly',
        'runs': 6,
        'localized': 1,
        'assembled': 1,
        'mean_located': 5.833333333333333,
        'mean_assembled': 3,
        'first_capped': 752.1666666666666,
        'completion_capped': 752.8333333333334,
    },
    {
        'profile': 'adaptive',
        'method': 'information_gain_assembly_sweep',
        'runs': 6,
        'localized': 4,
        'assembled': 4,
        'mean_located': 7,
        'mean_assembled': 5.5,
        'first_capped': 391,
        'completion_capped': 394,
    },
    {
        'profile': 'baseline',
        'method': 'information_gain_assembly',
        'runs': 6,
        'localized': 1,
        'assembled': 1,
        'mean_located': 6.333333333333333,
        'mean_assembled': 4.666666666666667,
        'first_capped': 749.5,
        'completion_capped': 749.8333333333334,
    },
    {
        'profile': 'baseline',
        'method': 'information_gain_assembly_sweep',
        'runs': 6,
        'localized': 5,
        'assembled': 5,
        'mean_located': 7.833333333333333,
        'mean_assembled': 6.833333333333333,
        'first_capped': 404.1666666666667,
        'completion_capped': 408.5,
    },
    {
        'profile': 'combined',
        'method': 'information_gain_assembly',
        'runs': 6,
        'localized': 2,
        'assembled': 2,
        'mean_located': 6.5,
        'mean_assembled': 5.333333333333333,
        'first_capped': 724,
        'completion_capped': 725.3333333333334,
    },
    {
        'profile': 'combined',
        'method': 'information_gain_assembly_sweep',
        'runs': 6,
        'localized': 4,
        'assembled': 4,
        'mean_located': 7.166666666666667,
        'mean_assembled': 6,
        'first_capped': 433,
        'completion_capped': 436.1666666666667,
    },
    {
        'profile': 'dense',
        'method': 'information_gain_assembly',
        'runs': 6,
        'localized': 2,
        'assembled': 2,
        'mean_located': 6,
        'mean_assembled': 4.333333333333333,
        'first_capped': 659.6666666666666,
        'completion_capped': 661,
    },
    {
        'profile': 'dense',
        'method': 'information_gain_assembly_sweep',
        'runs': 6,
        'localized': 5,
        'assembled': 5,
        'mean_located': 7.833333333333333,
        'mean_assembled': 7.833333333333333,
        'first_capped': 371.6666666666667,
        'completion_capped': 375.5,
    },
    {
        'profile': 'range',
        'method': 'information_gain_assembly',
        'runs': 6,
        'localized': 1,
        'assembled': 1,
        'mean_located': 6.333333333333333,
        'mean_assembled': 4.166666666666667,
        'first_capped': 743.5,
        'completion_capped': 744.1666666666666,
    },
    {
        'profile': 'range',
        'method': 'information_gain_assembly_sweep',
        'runs': 6,
        'localized': 4,
        'assembled': 4,
        'mean_located': 7.666666666666667,
        'mean_assembled': 6.666666666666667,
        'first_capped': 473,
        'completion_capped': 476.1666666666667,
    },
    {
        'profile': 'refit',
        'method': 'information_gain_assembly',
        'runs': 6,
        'localized': 4,
        'assembled': 4,
        'mean_located': 7.166666666666667,
        'mean_assembled': 6.5,
        'first_capped': 694.5,
        'completion_capped': 696.6666666666666,
    },
    {
        'profile': 'refit',
        'method': 'information_gain_assembly_sweep',
        'runs': 6,
        'localized': 5,
        'assembled': 5,
        'mean_located': 7.833333333333333,
        'mean_assembled': 6.666666666666667,
        'first_capped': 367.3333333333333,
        'completion_capped': 371.3333333333333,
    },
]


def _refit_paired_statistics(rows, reference, method):  # 定义函数：以种子为单位比较当前与参考结果。
    current = {(row['seed'], row['solid_count']): row for row in rows if row['method'] == method}
    old = {(row['seed'], row['solid_count']): row for row in reference if row['method'] == method}
    if set(current) != set(old):
        raise ValueError('Paired v3 comparison requires identical conditions')
    results = []
    for metric in [
        'final_complete',
        'assembly_complete',
        'first',
        'completion',
        'final_located',
        'assembled_count',
    ]:
        differences = []
        for seed in sorted({key[0] for key in current}):
            values = []
            for key in current:
                if key[0] != seed:
                    continue
                (new_value, old_value) = (current[key][metric], old[key][metric])
                if metric in ['first', 'completion']:
                    new_value = new_value or current[key]['budget'] + 1
                    old_value = old_value or old[key]['budget'] + 1
                values.append(float(new_value) - float(old_value))
            differences.append(_refit_np.mean(values))
        differences = _refit_np.asarray(differences)
        signs = 1.0 - 2.0 * (
            _refit_np.arange(2 ** len(differences))[:, None] >> _refit_np.arange(len(differences)) & 1
        )
        null = _refit_np.abs(signs.dot(differences) / len(differences))
        observed = abs(float(differences.mean()))
        probability = float(_refit_np.mean(null >= observed - 1e-12))
        rng = _refit_np.random.RandomState(419)
        bootstrap = rng.choice(differences, (10000, len(differences)), replace=True).mean(axis=1)
        results.append(
            dict(
                method=method,
                metric=metric,
                difference=float(differences.mean()),
                low=float(_refit_np.percentile(bootstrap, 2.5)),
                high=float(_refit_np.percentile(bootstrap, 97.5)),
                p=probability,
            )
        )
    return results


_refit_SAVED_REPORT = _sweep_report_v3  # 保存原始报告函数绑定，供回调替换后恢复。
MODULE_DOC = (  # 保存本层说明文本，供命令行或报告读取。
    'V5: measured geometry during assembly; frozen v4 remains the paired reference.\n'
    '\n'
    'Assembly tolerance confirmation is still the original idealized macro. Additional\n'
    'geometry comes ONLY from collision-limited approach/retract motions, never from\n'
    'the tolerance oracle or by sampling a potentially penetrating mating pose.\n'
)
import os  # 导入os，供本文件直接使用。

for _thread_key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_thread_key] = '1'
import argparse  # 导入argparse，供本文件直接使用。
import gzip  # 导入gzip，供本文件直接使用。
import hashlib  # 导入hashlib，供本文件直接使用。
import json  # 导入json，供本文件直接使用。
import pickle  # 导入pickle，供本文件直接使用。
import tempfile  # 导入tempfile，供本文件直接使用。
import time  # 导入time，供本文件直接使用。
from concurrent.futures import ProcessPoolExecutor, as_completed  # 导入ProcessPoolExecutor、as_completed，供本文件直接使用。
from pathlib import Path  # 导入Path，供本文件直接使用。
import numpy as np  # 导入numpy，供本文件直接使用。
from scipy.spatial import cKDTree  # 导入cKDTree，供本文件直接使用。

ROOT = Path(__file__).resolve().parent
TASK_METHODS = _refit_TASK_METHODS  # 两种装配IG共用任务后端，扫掠变体额外使用路径自由空间。
PROFILES = {  # 保留所有可选配置；正式实验由入口锁定指定配置，不在运行中自动调参。
    'v4_reference': dict(sensors=0, focus=False, assembly_gain=0.0),
    'sense1': dict(sensors=1, focus=False, assembly_gain=0.0),
    'sense4': dict(sensors=4, focus=False, assembly_gain=0.0),
    'sense4_focus': dict(sensors=4, focus=True, assembly_gain=0.0),
    'sense4_gain': dict(sensors=4, focus=True, assembly_gain=0.5),
    'sense1_discovery': dict(sensors=1, focus=False, assembly_gain=0.0, discovery=True),
    'sense1_recovery': dict(sensors=1, focus=False, assembly_gain=0.0, discovery='recovery'),
    'sense1_depth': dict(sensors=1, focus=False, assembly_gain=0.0, modes='depth'),
    'sense1_pose': dict(sensors=1, focus=False, assembly_gain=0.0, modes='pose'),
    'sense1_pose_recovery': dict(
        sensors=1, focus=False, assembly_gain=0.0, discovery='recovery', modes='pose'
    ),
    'sense1_depth_discovery': dict(
        sensors=1, focus=False, assembly_gain=0.0, discovery=True, modes='depth'
    ),
    'sense1_pose_discovery': dict(
        sensors=1, focus=False, assembly_gain=0.0, discovery=True, modes='pose'
    ),
    'sense1_pose_stalled': dict(
        sensors=1, focus=False, assembly_gain=0.0, discovery='recovery', modes='pose', mode_after=48
    ),
    'active_surface': dict(
        sensors=1, focus=False, assembly_gain=0.0, discovery='recovery', active_surface=True
    ),
    'active_depth': dict(
        sensors=1,
        focus=False,
        assembly_gain=0.0,
        discovery='recovery',
        active_surface=True,
        terminal_depth=True,
    ),
    'active_aligned': dict(
        sensors=1,
        focus=False,
        assembly_gain=0.0,
        discovery='recovery',
        active_surface=True,
        aligned=True,
        terminal_depth=True,
    ),
    'tool_first': dict(sensors=1, focus=False, assembly_gain=0.0, discovery='recovery', tool_order=True),
    'tool_surface': dict(
        sensors=1,
        focus=False,
        assembly_gain=0.0,
        discovery='recovery',
        tool_order=True,
        active_surface=True,
    ),
    'tool_depth': dict(
        sensors=1,
        focus=False,
        assembly_gain=0.0,
        discovery='recovery',
        tool_order=True,
        active_surface=True,
        terminal_depth=True,
    ),
    'tool_aligned': dict(
        sensors=1,
        focus=False,
        assembly_gain=0.0,
        discovery='recovery',
        tool_order=True,
        active_surface=True,
        aligned=True,
        terminal_depth=True,
    ),
    'tool_grid2': dict(
        sensors=1,
        focus=False,
        assembly_gain=0.0,
        discovery='recovery',
        tool_order=True,
        coverage_grid=2.0,
    ),
    'tool_neutral': dict(
        sensors=1,
        focus=False,
        assembly_gain=0.0,
        discovery='recovery',
        tool_order=True,
        neutral_coverage=True,
    ),
    'tool_grid2_neutral': dict(
        sensors=1,
        focus=False,
        assembly_gain=0.0,
        discovery='recovery',
        tool_order=True,
        coverage_grid=2.0,
        neutral_coverage=True,
    ),
    'tool_independent': dict(
        sensors=1,
        focus=False,
        assembly_gain=0.0,
        discovery='recovery',
        tool_order=True,
        coverage_grid=2.0,
        independent_coverage=True,
    ),
    'tool_independent_depth': dict(
        sensors=1,
        focus=False,
        assembly_gain=0.0,
        discovery='recovery',
        tool_order=True,
        coverage_grid=2.0,
        independent_coverage=True,
        cylinder_depth=True,
    ),
    'tool_neutral_depth': dict(
        sensors=1,
        focus=False,
        assembly_gain=0.0,
        discovery='recovery',
        tool_order=True,
        coverage_grid=2.0,
        neutral_coverage=True,
        cylinder_depth=True,
    ),
}
SELECTED_PROFILE = 'sense4'
(ORIGINAL_BELIEF, ORIGINAL_POLICY) = (_refit_ImprovedBelief, _refit_ImprovedPolicy)
ORIGINAL_ASSEMBLY = _sweep_execute_assembly  # 保留装配执行函数，供单条件结束后恢复。


def certified_translation_prefix(command, start, target, environment, diagnostics=None):  # 定义函数：保留连续碰撞停止规则并认证初始接触后的平移。
    (
        'Retain v3 SAT stops, but certify tolerated initial-contact translations.\n'
        '\n'
        'A small negative entry time can describe contact followed by inward motion;\n'
        'it does not certify separation. Check the entire accepted prefix for a common\n'
        'interval where every normalized SAT overlap exceeds the unchanged tolerance.\n'
        'Only such an invalid recontact is stopped at its original pose.\n'
    )
    if not np.allclose(start[3:], target[3:], atol=1e-10):
        raise ValueError('Translation must preserve orientation')
    velocity = target[:3] - start[:3]
    (fraction, touching) = (1.0, [])
    for piece in _geometry_probe_cells(command['kind'], command['female']):
        moving = _geometry_move_poly(piece, start)
        lower = np.minimum(moving['lower'], moving['lower'] + velocity)
        upper = np.maximum(moving['upper'], moving['upper'] + velocity)
        for fixed in environment:
            if np.any(fixed['upper'] < lower - _geometry_CONTACT_EPS) or np.any(
                fixed['lower'] > upper + _geometry_CONTACT_EPS
            ):
                continue
            (enter, leave, unused_axis, depth) = _geometry_pair_sweep(moving, fixed, velocity)
            if enter <= leave and leave > 1e-10 and (enter <= 1.0):
                if enter < -1e-08:
                    if depth > _geometry_CONTACT_EPS:
                        raise AssertionError(('Motion starts inside material', depth))
                    touching.append((moving, fixed))
                    continue
                fraction = min(fraction, max(0.0, enter))
    for moving, fixed in touching:
        axes = np.vstack(
            [
                moving['normals'],
                fixed['normals'],
                np.cross(moving['directions'][:, None, :], fixed['directions'][None, :, :]).reshape(
                    -1, 3
                ),
            ]
        )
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
        if np.any((gaps <= _geometry_CONTACT_EPS) & (slopes <= 0.0)):
            continue
        (positive, negative) = (slopes > 0.0, slopes < 0.0)
        first = max(
            0.0,
            (
                np.max((_geometry_CONTACT_EPS - gaps[positive]) / slopes[positive])
                if np.any(positive)
                else -np.inf
            ),
        )
        last = min(
            fraction,
            (
                np.min((_geometry_CONTACT_EPS - gaps[negative]) / slopes[negative])
                if np.any(negative)
                else np.inf
            ),
        )
        if first < last:
            fraction = 0.0
            if diagnostics is not None:
                diagnostics['translation_guard_blocks'] += 1
            break  # 满足停止条件后退出当前循环。
    end = start.copy()
    end[:3] += fraction * velocity
    return (end, fraction)


def assembly_observations(scene, command, environment, count, rotate=False):  # 定义函数：沿预先固定的装配螺旋执行安全接近和撤回观测。
    (
        'Sample commanded spiral XY locations via safe down/up motions.\n'
        '\n'
        'The finite spiral is fixed before feedback. Sensor locations are picked on the\n'
        'executed prefix; no scene object/pose is supplied to a policy. Each descent starts\n'
        '70 mm above z=-12; its reverse is a certified return along the same safe prefix.\n'
        "Moves between these starts are above the board. Rotation uses v3's safe branches.\n"
    )
    path = command['spiral_path']
    indices = np.unique(np.linspace(0, len(path) - 1, min(count, len(path))).astype(int))
    (observations, audits) = ([], [])
    travel = 0.0
    previous_start = None
    for index in indices:
        pose = path[index].copy()
        pose[2] = -12.0
        sensor = dict(
            kind=command['kind'],
            female=command['female'],
            pose=pose,
            approach=np.array([0.0, 0.0, 1.0]),
            collect_sweep=True,
            rotate_contact=rotate,
            sweep_profile='balanced',
            target_xy=pose[:2].copy(),
        )
        (observation, audit) = _sweep_query_scene_v3(scene, sensor, environment=environment)
        sensor['executed_pose'] = observation['executed_pose'].copy()
        observation['command'] = sensor
        start = pose.copy()
        start[2] += 70.0
        travel += 2.0 * np.linalg.norm(start[:3] - observation['executed_pose'][:3])
        if previous_start is not None:
            travel += np.linalg.norm(start[:3] - previous_start[:3])
        previous_start = start
        observations.append(observation)  # 保存一次安全接近的实测观测。
        audits.append(audit)  # 保存本次安全运动的无穿透审计结果。
    return (observations, audits, float(travel))

# 当前信念层：合并装配接近观测，并用已知互补公母库存约束模板角色。
class GeometryBelief(ORIGINAL_BELIEF):  # 定义类：合并探索及装配安全接近产生的实测几何。

    def __init__(self):  # 定义函数：初始化对象状态并保留继承层的既有配置。
        super().__init__()  # 初始化对象状态并保留继承层的既有配置。
        self.pending_assembly = []  # 暂存装配接近取得的实测几何，等待二值反馈后统一更新地图。
        self.assembly_new_contacts = 0  # 统计装配接近新增的去重接触点，区别于原始返回点数。
        self.assembly_new_free = 0  # 统计装配接近新增的自由体素，区别于探索动作的覆盖量。
        self.task_config = {}
        self.known_inventory = None

    def fit_free(self, points, kind, initial=None, nfev=60, empty=None, male=None):  # 定义函数：将局部自由空间约束接入模板拟合。
        measured_male = bool(np.max(points[:, 2]) > 1e-05) if male is None else bool(male)  # 从实测接触高度判定点簇位于板上凸体还是板下孔口，不使用生成器标签。
        if (  # 工具排序配置已知各模板互补公母，拒绝与实测点簇角色冲突的模板解释。
            self.task_config.get('tool_order')
            and self.known_inventory is not None
            and (measured_male != self.known_inventory[kind])
        ):
            pose = np.r_[np.mean(points, axis=0), np.zeros(3)] if initial is None else initial.copy()
            return dict(
                kind=kind,
                pose=pose,
                covariance=np.eye(6) * 100.0,
                cost=100.0,
                surface_cost=100.0,
                score=1000000.0,
                rank=0,
            )
        return super().fit_free(points, kind, initial, nfev, empty, measured_male)

    def update(self, observation):  # 定义函数：吸收本次观测并更新接触、自由空间与候选地图。
        if self.pending_assembly:
            (pending, self.pending_assembly) = (self.pending_assembly, [])
            (before_points, before_free) = (len(self.points), int(self.free_mask.sum()))
            observation['points'] = _geometry_voxel_unique(  # 将装配接近点与本次观测合并后去重，使用同一聚类和位姿拟合后端。
                np.vstack([observation['points']] + [entry['points'] for entry in pending]), 0.25, 2000
            )
            observation['sweep_ids'] = np.unique(  # 合并各次装配接近的实际扫掠体素，交给永久自由掩码去重。
                np.concatenate([entry.get('sweep_ids', np.empty(0, int)) for entry in pending])
            )
            endpoint_samples = []  # 收集停止位姿和微动作返回位姿的工具自由样本。
            for entry in pending:
                endpoint_samples.append(_geometry_free_samples(entry['command'], entry['executed_pose']))
                endpoint_samples.extend(  # 合并新增记录。
                    (
                        _geometry_free_samples(entry['command'], micro['executed_pose'])
                        for micro in entry.get('micro_observations', [])
                    )
                )
            self.empty = _geometry_voxel_unique(np.vstack([self.empty] + endpoint_samples), 0.6, 18000)  # 把安全停止和微动作位姿的工具材料样本纳入自由空间不等式。
            self.sweep_enabled = True  # 装配接近产生了实测自由空间，后续拟合启用相同的扫掠证据约束。
            result = super().update(observation)
            self.assembly_new_contacts += max(0, len(self.points) - before_points)  # 记录地图更新前后接触保留点数的非负增长。
            self.assembly_new_free += int(self.free_mask.sum()) - before_free  # 记录实测自由掩码新增的体素数量，不重复计入旧区域。
            return result
        return super().update(observation)

# 工具选择：使用已知材料的前端截面与轴向跨度排序，首选可进入更多区域的工具。
def tool_exploration_scores(inventory):  # 定义函数：用已知工具几何的投影覆盖能力计算探索排序。
    (
        'Compare leading sections of actual known tool material, without poses.\n'
        '\n'
        'Penetration uses the smallest leading section over public wrist orientations.\n'
        'Broad material sweeps are reported separately from the penetration score.\n'
        'The score is a prior geometric proxy, not measured exploration performance.\n'
    )
    records = []  # 建立八类工具的几何探索评分记录，不读取场景真实位姿。
    for kind in range(8):
        female = bool(inventory[kind])
        parts = _geometry_probe_cells(kind, female)  # 按实际公母角色取得工具材料；母头按壳体计算，空腔不算材料。
        vertices = np.vstack([part['vertices'] for part in parts])  # 合并工具材料凸片的顶点，计算截面与轴向跨度。
        leading = []  # 记录五个公开腕部倾角下的前端截面宽度。
        for tilt in [0.0, 0.3, -0.3, 0.6, -0.6]:
            matrix = _geometry_rotation([tilt, 0.0, 0.0])  # 按当前公开腕部倾角变换工具材料，评估前端可达性。
            if kind == 1 and (not female):  # 圆锥公头需翻转后由尖端先接近；其他公母工具沿原姿态评估。
                matrix = matrix.dot(_geometry_rotation([np.pi, 0.0, 0.0]))  # 按当前公开腕部倾角变换工具材料，评估前端可达性。
            transformed = vertices.dot(matrix.T)  # 把工具材料顶点变换到本次候选腕部朝向。
            plane = transformed[:, 2].min() + 2.0  # 把工具最低点上方2毫米作为前端截面。
            section = [transformed[transformed[:, 2] <= plane]]  # 收集截面以下的工具材料及棱边交点。
            for part in parts:
                transformed_part = part['vertices'].dot(matrix.T)  # 逐凸片求棱边与截面的交点，避免仅用离散顶点低估前端宽度。
                for edge in part['edges']:
                    (first, last) = transformed_part[edge]  # 取得当前棱边的两个端点，用于求与前端截面的交点。
                    if (first[2] - plane) * (last[2] - plane) < 0.0:  # 棱边跨过前端截面时插值求交，把真实截面边界计入宽度。
                        section.append(
                            (first + (last - first) * (plane - first[2]) / (last[2] - first[2]))[None]
                        )
            near = np.vstack(section)  # 合并当前工具前端的实体截面采样点。
            leading.append(float(np.linalg.norm(np.ptp(near[:, :2], axis=0))))  # 保存当前朝向下前端包围盒的平面对角线长度。
        reach = float(np.ptp(vertices[:, 2]))  # 计算工具沿自身轴向的材料跨度。
        width = float(np.linalg.norm(np.ptp(vertices[:, :2], axis=0)))  # 计算工具平面包络的对角线宽度。
        clearance = min(leading)  # 取最小前端宽度，表示工具进入狭窄区域的能力。
        score = reach / (1.0 + clearance**2)  # 用轴向跨度除以一加最小宽度平方得到覆盖优先级。
        records.append(
            dict(
                kind=kind,
                name=_geometry_NAMES[kind],
                female=female,
                leading_width=clearance,
                reach=reach,
                envelope_width=width,
                exploration_score=float(score),
            )
        )
    return sorted(records, key=lambda record: (-record['exploration_score'], record['kind']))  # 按探索评分从高到低排列八类工具，同分时按模板编号排序。


def audit_tool_order(row):  # 定义函数：核对几何排序、固定公母和成功后换件。
    order = row.get('tool_order', list(range(row['start_kind'], 8)) + list(range(row['start_kind'])))
    assert sorted(order) == list(range(8))  # 核对sorted(order)等于list(range(8))，失败时保留原有断言行为。
    completed = set()
    expected = order[0]
    events = {entry['step']: entry for entry in row['events']}
    roles = {}
    for command in row['held_history']:
        assert command['kind'] == expected  # 核对几何模板编号字段等于expected，失败时保留原有断言行为。
        roles.setdefault(expected, command['female'])  # 在缺省时初始化该记录。
        assert command['female'] == roles[expected]  # 核对母头标记字段等于roles的所选项，失败时保留原有断言行为。
        event = events.get(command['step'])
        if event and event['success']:
            assert event['kind'] == expected  # 核对几何模板编号字段等于expected，失败时保留原有断言行为。
            completed.add(expected)  # 将元素加入去重集合。
            expected = next((kind for kind in order if kind not in completed), None)  # 从当前候选地图中查找对应模板；不存在时使用缺省值。
    assert len(completed) == row['assembled_count']  # 核对len(completed)等于assembled_count字段，失败时保留原有断言行为。
    assert len(row['held_history']) == row['actions_taken']  # 核对len(row['held_history'])等于actions_taken字段，失败时保留原有断言行为。
    assert row['attempts'] + row['exploration_steps'] == row['actions_taken']  # 核对row['attempts'] + row['exploration_steps']等于actions_taken字段，失败时保留原有断言行为。
    assert len(row['assembly_decisions']) == row['actions_taken']  # 核对len(row['assembly_decisions'])等于actions_taken字段，失败时保留原有断言行为。
    if row['method'] in _sweep_ASSEMBLY_METHODS:
        for decision in row['assembly_decisions']:
            assert (decision['assembly_utility'] > decision['exploration_utility']) == (  # 核对decision['assembly_utility'] > decision['exploration_ut等于decision['mode'] == 'assembly'，失败时保留原有断言行为。
                decision['mode'] == 'assembly'
            )
    for event in row['events']:
        assert event['spiral_queries'] >= 1 and event['spiral_distance'] >= 0.0

# 当前策略层：工具排序、独立全域覆盖、深度候选与探索/装配效用共用一套执行时钟。
class GeometryPolicy(ORIGINAL_POLICY):  # 定义类：实现当前工具排序、覆盖恢复及装配决策。

    def __init__(self, method, seed, belief, start_kind=1, inventory=None):  # 定义函数：初始化对象状态并保留继承层的既有配置。
        super().__init__(method, seed, belief, start_kind, inventory)  # 初始化对象状态并保留继承层的既有配置。
        self.geometry_config = dict(PROFILES[os.environ.get('ASSEMBLY_V5_PROFILE', SELECTED_PROFILE)])  # 读取本条件显式选定的配置，保留各方法既有参数。
        self.assembly_geometry_enabled = method in TASK_METHODS and self.geometry_config['sensors'] > 0  # 只有装配IG且 sensors>0 时才在装配后采集安全接近几何。
        self.geometry_rewards = {}  # 缓存可选装配几何奖励，供最终决策诊断区分二值信息与几何收益。
        self.mode_cache = {}  # 缓存接触和自由证据未变时的位姿模式，避免候选间重复计算。
        self.mode_evaluations = 0  # 单独计数多模式预测的计算量，避免把它误作执行动作数。
        self.belief.task_config = self.geometry_config  # 让拟合层使用与策略相同的公母筛选和深度配置。
        self.belief.known_inventory = dict(self.inventory)  # 把已知公母库存交给拟合层，用互补关系排除角色不符的模板。
        self.tool_scores = tool_exploration_scores(self.inventory)  # 只用已知工具几何计算探索排序，不使用目标对象的位置。
        if self.geometry_config.get('tool_order') and method in TASK_METHODS:  # 仅在启用工具排序的装配IG配置中，用几何覆盖评分确定整轮换件顺序。
            self.order = [entry['kind'] for entry in self.tool_scores]  # 按评分排列工具；当前工具装配成功后才进入下一件。
        if self.geometry_config.get('coverage_grid') and method in TASK_METHODS:
            spacing = self.geometry_config['coverage_grid']  # 独立覆盖配置采用指定网格间距；网格不依据场景真值调整。
            (grid_x, grid_y) = np.meshgrid(
                np.arange(2.0, 120.0, spacing), np.arange(2.0, 80.0, spacing), indexing='ij'
            )
            self.search_grid = np.c_[grid_x.ravel(), grid_y.ravel()]  # 建立公开的平面覆盖目标，不按真实物体位置布点。
            self.grid = np.c_[self.search_grid, np.zeros(len(self.search_grid))]  # 为兼容基础策略补齐目标网格的高度列，实际停止高度仍由连续碰撞决定。

    def terminal_hypotheses(self, item):  # 定义函数：构造圆柱轴向深度候选及失败反馈权重。
        (
            'Retain observation-compatible axial depths for the held cylinder.\n'
            '\n'
            "Offsets are relative to a measured fit, never to the scene generator's depth.\n"
            'Each selected depth consumes a separate ordinary bounded-spiral action.\n'
            'The older terminal_depth profiles still require seven completed objects;\n'
            'cylinder_depth also permits this ambiguity before the last inventory stage.\n'
        )
        anytime = self.geometry_config.get('cylinder_depth')  # cylinder_depth 允许在任意圆柱阶段处理轴向歧义；旧 terminal_depth 限末件。
        if (
            not (self.geometry_config.get('terminal_depth') or anytime)
            or self.current_kind != 0
            or item['kind'] != 0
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
        for depth in [0.0, -1.5, 1.5, -3.0, 3.0, -4.5, 4.5, -6.0, 6.0, -7.5, 7.5]:  # 围绕当前拟合轴向搜索有限偏移；每个候选要独立消耗一次原有装配动作。
            pose = item['pose'].copy()  # 从实测拟合位姿复制圆柱候选，再沿其局部轴平移测试深度。
            pose[:3] += depth * _geometry_rotation(pose[3:])[:, 2]
            if np.any(pose[:3] < [0.0, 0.0, -18.0]) or np.any(pose[:3] > [120.0, 80.0, 18.0]):
                continue
            residual = float(np.mean(_geometry_field(points, 0, pose) ** 2))  # 用接触表面残差与自由材料违约共同评价每个轴向深度。
            if len(free):
                signed = _geometry_field(free, 0, pose)
                residual += 4.0 * float(  # 用接触表面残差与自由材料违约共同评价每个轴向深度。
                    np.mean(np.maximum(-signed if item['male'] else signed, 0.0) ** 2)
                )
            hypotheses.append(dict(item, pose=pose))
            costs.append(residual)
        costs = np.asarray(costs)
        keep = costs <= costs.min() + 0.025  # 只保留与接触和自由证据近似同样吻合的轴向深度，避免把深度猜测当作已知真值。
        hypotheses = [entry for (entry, valid) in zip(hypotheses, keep) if valid]
        log_mass = -costs[keep] / 0.01  # 按几何残差形成深度权重，再用实际失败螺旋路径降权。
        for i, hypothesis in enumerate(hypotheses):
            for command, success in self.belief.feedback:
                if (
                    not success
                    and command['kind'] == 0
                    and (_sweep_spiral_hit(command, hypothesis, command.get('spiral_path')) is not None)
                ):
                    log_mass[i] -= 6.0  # 对会被已失败螺旋命中的深度假设降权，把失败反馈用于消除轴向歧义。
        return (hypotheses, _geometry_softmax(log_mass))

    def use_pose_modes(self):  # 定义函数：判断当前配置及停滞程度是否启用位姿多模式。
        if not self.assembly_geometry_enabled or not self.geometry_config.get('modes'):
            return False
        minimum = self.geometry_config.get('mode_after', 0)
        if minimum == 0:
            return True
        age = 0
        for command in reversed(self.actions):
            if command['kind'] != self.current_kind:
                break  # 满足停止条件后退出当前循环。
            age += 1
        return age >= minimum

    def pose_modes(self, item):  # 定义函数：构造有限位姿扰动并融合接触与自由空间证据。
        (
            'Finite, observation-compatible assembly hypotheses; no scene access.\n'
            '\n'
            'The single fitted pose need not identify depth or the sign of a small tilt.\n'
            'Retain alternatives only when measured contact and free-space residuals allow\n'
            'them, and condition their weights on the actual bounded failed paths. This is\n'
            'a discrete engineering approximation, not a calibrated global posterior.\n'
        )
        track = item.get('track', -1)
        if not 0 <= track < len(self.belief.tracks):
            return ([item], np.ones(1))
        points = self.belief.points[self.belief.tracks[track]['indices']]
        free = self.belief.local_free(
            points,
            item['male'],
            self.belief.empty[
                (np.linalg.norm(self.belief.empty[:, :2] - points[:, :2].mean(axis=0), axis=1) < 13.0)
                & (
                    self.belief.empty[:, 2] > 0.0001
                    if item['male']
                    else self.belief.empty[:, 2] < -0.0001
                )
            ],
        )
        key = (  # 缓存键包含模板、位姿、接触及自由证据，观测变化后重新生成模式。
            item['kind'],
            item['pose'].tobytes(),
            points.tobytes(),
            free.tobytes(),
            self.geometry_config['modes'],
        )
        if key not in self.mode_cache:
            poses = [item['pose'].copy()]
            for depth in [-4.0, -2.0, -1.0, 1.0, 2.0, 4.0]:
                pose = item['pose'].copy()
                pose[2] += depth
                if -18.0 <= pose[2] <= 18.0:
                    poses.append(pose)
            if self.geometry_config['modes'] == 'pose':
                for delta in [[0.16, 0.0, 0.0], [-0.16, 0.0, 0.0], [0.0, 0.16, 0.0], [0.0, -0.16, 0.0]]:
                    pose = item['pose'].copy()
                    pose[3:] = (
                        _refit_Rotation.from_rotvec(delta) * _refit_Rotation.from_rotvec(pose[3:])
                    ).as_rotvec()
                    poses.append(pose)
            costs = []
            for pose in poses:
                cost = float(np.mean(_geometry_field(points, item['kind'], pose) ** 2))  # 只按当前实测接触与自由证据评估模式，不查询真实位姿。
                if len(free):
                    signed = _geometry_field(free, item['kind'], pose)
                    cost += 4.0 * float(  # 只按当前实测接触与自由证据评估模式，不查询真实位姿。
                        np.mean(np.maximum(-signed if item['male'] else signed, 0.0) ** 2)
                    )
                costs.append(cost)
            costs = np.asarray(costs)
            keep = costs <= min(costs) + 0.04  # 保留与最佳模式残差相差不超过0.04的有限替代位姿。
            modes = [dict(item, pose=pose) for (pose, valid) in zip(poses, keep) if valid]
            self.mode_cache[key] = (modes, -costs[keep] / 0.01)
            self.mode_evaluations += len(poses)
            if len(self.mode_cache) > 24:
                self.mode_cache.pop(next(iter(self.mode_cache)))  # 取出并删除对应记录。
        (modes, log_weights) = self.mode_cache[key]
        log_weights = log_weights.copy()
        for index, mode in enumerate(modes):
            for command, success in self.belief.feedback[-32:]:
                if (
                    not success
                    and command['kind'] == item['kind']
                    and (_sweep_spiral_hit(command, mode, command.get('spiral_path')) is not None)
                ):
                    log_weights[index] -= 4.0  # 若该模式预测已失败路径应成功，则降权；失败不直接给出正确位姿。
        return (modes, _geometry_softmax(log_weights))

    def attempts(self):  # 定义函数：生成当前工具的可尝试装配候选。
        result = super().attempts()
        if (
            self.geometry_config.get('terminal_depth') or self.geometry_config.get('cylinder_depth')
        ) and self.current_kind == 0:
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
                        if any(
                            (
                                _geometry_pose_error(pose, command['pose'], 0)[0] < 0.2
                                and _geometry_pose_error(pose, command['pose'], 0)[1] < 0.5
                                for command in result
                            )
                        ):
                            continue
                        if any(
                            (
                                command['kind'] == 0
                                and _geometry_pose_error(pose, command['pose'], 0)[0] < 0.2
                                and (_geometry_pose_error(pose, command['pose'], 0)[1] < 0.5)
                                for (command, count) in self.failed
                            )
                        ):
                            continue
                        result.append(
                            dict(
                                mode='assembly',
                                kind=0,
                                female=self.inventory[0],
                                pose=pose.copy(),
                                target_xy=pose[:2].copy(),
                            )
                        )
        if not self.use_pose_modes():
            return result
        for candidate_map in self.belief.maps:
            for item in candidate_map['items']:
                if (
                    item['kind'] != self.current_kind
                    or item.get('assembled')
                    or item['points'] < 5
                    or (bool(item['male']) != self.inventory[self.current_kind])
                ):
                    continue
                (modes, weights) = self.pose_modes(item)
                for mode in modes:
                    pose = mode['pose']
                    count = self.local_evidence_count(pose)
                    if any(
                        (
                            c['kind'] == item['kind']
                            and _geometry_pose_error(pose, c['pose'], item['kind'])[0] < 0.15
                            and (_geometry_pose_error(pose, c['pose'], item['kind'])[1] < 0.5)
                            and (count < old_count + 3)
                            for (c, old_count) in self.failed[-64:]
                        )
                    ):
                        continue
                    if any(
                        (
                            _geometry_pose_error(pose, command['pose'], item['kind'])[0] < 0.05
                            and _geometry_pose_error(pose, command['pose'], item['kind'])[1] < 0.2
                            for command in result
                        )
                    ):
                        continue
                    result.append(
                        dict(
                            mode='assembly',
                            kind=item['kind'],
                            female=self.inventory[item['kind']],
                            pose=pose.copy(),
                            target_xy=pose[:2].copy(),
                        )
                    )
        return result

    def mode_information(self, command):  # 定义函数：评价位姿多模式下的二值装配信息。
        (probabilities, weights) = ([], [])
        path = _sweep_spiral_poses(command)
        for candidate_map in self.belief.maps:
            item = next(  # 从当前候选地图中查找对应模板；不存在时使用缺省值。
                (entry for entry in candidate_map['items'] if entry['kind'] == command['kind']), None
            )
            probability = 0.0
            if item is not None and command['female'] == bool(item['male']):
                (modes, masses) = self.pose_modes(item)
                probability = sum(
                    (
                        mass
                        for (mode, mass) in zip(modes, masses)
                        if _sweep_spiral_hit(command, mode, path) is not None
                    )
                )
                probability *= min(1.0, item['points'] / 12.0) * np.exp(-min(10.0, item['cost'] / 0.1))
            probabilities.append(float(probability))
            weights.append(candidate_map['weight'])
        if not weights:
            return (0.0, 0.0)
        weights = np.asarray(weights) / np.sum(weights)
        probability = float(weights.dot(probabilities))
        entropy = lambda value: _geometry_entropy([value, 1.0 - value])
        information = max(
            0.0,
            entropy(probability)
            - sum((weight * entropy(value) for (weight, value) in zip(weights, probabilities))),
        )
        return (probability, information)

    def next(self, step):  # 定义函数：选择下一次探索或装配动作。
        self.geometry_rewards = {}
        command = super().next(step)
        if command['mode'] == 'assembly':
            gain = self.geometry_rewards.get(command['pose'].tobytes(), 0.0)
            self.last_decision['geometry_information'] = gain
            if self.last_decision.get('binary_mi') is not None:
                self.last_decision['binary_mi'] -= gain
            self.assembly_decisions[-1].update(self.last_decision)  # 同步最终决策的诊断字段；这是字典更新，不触发信念拟合。
        return command

    def exploration_candidate(self):  # 定义函数：生成探索候选并按当前策略选优。
        if (  # 独立覆盖配置每三个总动作优先生成一次全域候选，不以原始簇数达到8为停止发现条件。
            self.geometry_config.get('independent_coverage')
            and self.name in TASK_METHODS
            and (self.action_steps % 3 == 0)
        ):
            return self.independent_coverage_candidate()
        if self.geometry_config.get('active_surface') and self.name in TASK_METHODS:  # 可选 active_surface 配置才改用未完成对象表面调度，其余配置沿继承链生成候选。
            return self.surface_candidate()
        if not self.assembly_geometry_enabled or not self.geometry_config['focus']:  # focus 关闭时沿用既有探索评分，只按配置添加发现姿态变化。
            command = super().exploration_candidate()
            discovery = self.geometry_config.get('discovery')  # 恢复配置在同工具阶段至少96次探索后，每九个总动作允许覆盖姿态变化。
            if discovery == 'recovery':
                stage_age = 0  # 统计本工具阶段此前实际探索动作数，供96步停滞发现规则使用。
                for action in reversed(self.actions[:-1]):
                    if action['kind'] != self.current_kind:
                        break  # 满足停止条件后退出当前循环。
                    stage_age += 1  # 统计本工具阶段此前实际探索动作数，供96步停滞发现规则使用。
                discovery = stage_age >= 96 and self.action_steps % 9 == 0  # 恢复配置在同工具阶段至少96次探索后，每九个总动作允许覆盖姿态变化。
            if (
                self.assembly_geometry_enabled
                and discovery
                and self.decisions
                and self.decisions[-1].get('coverage')
            ):
                serial = self.action_steps
                command = self.oriented_command(command['target_xy'], 1 + serial % 8)
                matrix = _geometry_rotation([0.0, 0.0, serial * 2.399963 % (2.0 * np.pi)]).dot(
                    _geometry_rotation(command['pose'][3:])
                )
                command['pose'][3:] = _refit_Rotation.from_matrix(matrix).as_rotvec()
                vertices = np.vstack(
                    [
                        piece['vertices']
                        for piece in _geometry_probe_cells(command['kind'], command['female'])
                    ]
                )
                rotated = vertices.dot(matrix.T)
                support = rotated[rotated[:, 2] <= rotated[:, 2].min() + 1e-06].mean(axis=0)  # 取变换后工具材料的最低支撑点，保证改变腕部朝向后仍对准公开目标。
                command['pose'][:2] = command['target_xy'] - support[:2]  # 补偿旋转后工具最低支撑点的平面偏移，使实际前端对准目标位置。
                command['global_pose_variant'] = True
                self.actions[-1] = command  # 替换刚生成的探索候选，后续由父层仲裁是否实际执行。
                if self.use_sweep:
                    self.decisions[-1].update(self.sweep_metrics(command))  # 朝向变化后重新记录该候选的扫掠评分，避免诊断与指令不一致。
            if (
                self.geometry_config.get('neutral_coverage')
                and self.decisions
                and self.decisions[-1].get('coverage')
                and (self.action_steps % 6 == 0)
            ):
                command = self.oriented_command(command['target_xy'], 0)
                self.actions[-1] = command  # 替换刚生成的探索候选，后续由父层仲裁是否实际执行。
                if self.use_sweep:
                    self.decisions[-1].update(self.sweep_metrics(command))  # 朝向变化后重新记录该候选的扫掠评分，避免诊断与指令不一致。
            return command
        groups = self.belief.groups(self.belief.points)
        if not groups or (len(groups) < 8 and self.action_steps % 3 == 0):
            return super().exploration_candidate()
        items = [
            item
            for candidate_map in self.belief.maps
            for item in candidate_map['items']
            if item['kind'] == self.current_kind
            and item['male'] == self.inventory[self.current_kind]
            and (not item.get('assembled'))
            and (item.get('points', 0) >= 5)
        ]
        if not items:
            return super().exploration_candidate()
        item = min(items, key=lambda entry: entry['score'])
        track = self.belief.tracks[item['track']]
        cloud = self.belief.points[track['indices']]
        center = 0.5 * (cloud[:, :2].max(axis=0) + cloud[:, :2].min(axis=0))
        extent = float(np.clip(np.ptp(cloud[:, :2], axis=0).max() * 0.5 + 1.0, 2.5, 7.0))
        history = np.array(
            [entry.get('target_xy', entry['pose'][:2]) for entry in self.actions]
        ).reshape(-1, 2)
        visit = sum(np.linalg.norm(history - center, axis=1) < 11.0)
        self.sweep_cache = {}
        (commands, records) = ([], [])
        for index in range(18):
            angle = (visit + index) * 2.399963
            radius = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25][(visit + index) % 6] * extent
            point = np.clip(
                center + radius * np.array([np.cos(angle), np.sin(angle)]), [1.0, 1.0], [119.0, 79.0]
            )
            choices = self.command_choices(point, visit + index)
            command = (
                max(
                    choices,
                    key=lambda trial: self.sweep_metrics(trial)['sweep_ig']
                    + 0.1 * self.sweep_metrics(trial)['pose_gain'],
                )
                if self.use_sweep
                else choices[0]
            )
            (mi, pose, distinct) = self.information(command)
            novelty = (
                float(np.clip(cKDTree(history).query(point)[0] / 2.0, 0.0, 1.0)) if len(history) else 1.0
            )
            metrics = self.sweep_metrics(command) if self.use_sweep else {}
            score = (  # 联合接触信息、位姿收益、目标位置新颖度，以及扫掠信息和扫掠新颖度。
                mi
                + 0.1 * pose
                + 0.5 * novelty
                + 0.35 * metrics.get('sweep_ig', 0.0)
                + 0.75 * metrics.get('sweep_novelty', 0.0)
            )
            commands.append(command)  # 保存一个待比较的探索或装配动作。
            records.append(
                dict(
                    mi=mi,
                    pose=pose,
                    distinct=distinct,
                    novelty=novelty,
                    score=float(score),
                    coverage=False,
                    task_focus=True,
                    **metrics,
                )
            )
        selected = int(np.argmax([entry['score'] for entry in records]))
        self.actions.append(commands[selected])  # 保存一个待比较的探索或装配动作。
        self.decisions.append(records[selected])  # 保存最终执行动作的评分分解。
        return commands[selected]

    def independent_coverage_candidate(self):  # 定义函数：按与工具无关的目标访问记录选择全域覆盖位置。
        (
            'Keep neutral-entry visits distinct from tilted or assembly visits.\n'
            '\n'
            "Only executed commands survive the parent's exploration/assembly arbitration.\n"
            'No cluster-count gate: eight raw fragments need not be eight observed objects.\n'
        )
        history = np.asarray(  # 只保留实际执行且标记为独立覆盖的目标，避免装配访问污染全域历史。
            [action['target_xy'] for action in self.actions if action.get('independent_coverage')]
        ).reshape(-1, 2)
        distance = (  # 计算公开栅格到覆盖历史的最近距离。
            cKDTree(history).query(self.search_grid)[0]
            if len(history)
            else np.full(len(self.search_grid), 50.0)
        )
        for group in self.belief.groups(self.belief.points):
            center = self.belief.points[group, :2].mean(axis=0)  # 取得当前接触簇的平面均值，用于降低已有接触邻域的覆盖优先级。
            distance[np.linalg.norm(self.search_grid - center, axis=1) < 11.0] *= 0.05  # 对已有接触簇11毫米邻域内的覆盖距离乘0.05，降低反复覆盖该邻域的优先级。
        point = self.search_grid[int(np.argmax(distance))]  # 选择距离分数最大的全域目标。
        command = self.oriented_command(point, 0)  # 使用当前固定工具和中性姿态构造覆盖动作。
        command['independent_coverage'] = True  # 标记独立覆盖动作；若探索被装配决策替代，父层会回滚对应动作记录。
        self.sweep_cache = {}
        record = dict(  # 记录全域覆盖动作，不调用局部接触互信息。
            mi=0.0,
            pose=0.0,
            novelty=float(distance.max() / 12.0),
            score=0.7,
            distinct=0.0,
            coverage=True,
            independent_coverage=True,
        )
        if self.use_sweep:
            record.update(self.sweep_metrics(command))  # 补充覆盖指令的扫掠诊断；全域选点仍由独立覆盖历史决定。
        self.actions.append(command)  # 先登记独立覆盖候选；若装配胜出，父层会撤销这条未执行记录。
        self.decisions.append(record)  # 保存最终执行动作的评分分解。
        return command

    def surface_candidate(self):  # 定义函数：在当前物体已测表面附近生成补充探索动作。
        (
            'Allocate observations to unfinished geometry, with occasional discovery.\n'
            '\n'
            'The old scheduler continued to reward small/poorly-conditioned completed\n'
            'clusters and used world-fixed tool attitudes even at a fitted cavity.\n'
        )
        groups = self.belief.groups(self.belief.points)
        unresolved = []
        for group in groups:
            cloud = self.belief.points[group]
            if any(
                (
                    np.mean(np.abs(_geometry_field(cloud, kind, known['pose']))) < 0.3
                    for (kind, known) in self.belief.completed.items()
                )
            ):
                continue
            center = (cloud[:, :2].max(axis=0) + cloud[:, :2].min(axis=0)) * 0.5
            matches = [
                entry
                for entry in self.belief.estimates
                if not entry.get('assembled')
                and 0 <= entry.get('track', -1) < len(self.belief.tracks)
                and (np.linalg.norm(self.belief.tracks[entry['track']]['center'][:2] - center) < 9.0)
            ]
            estimate = min(matches, key=lambda entry: entry['score']) if matches else None
            visits = sum(
                (
                    np.linalg.norm(action.get('target_xy', action['pose'][:2]) - center) < 11.0
                    for action in self.actions
                )
            )
            priority = 40.0 / (len(cloud) + 2.0) + 2.0 / np.sqrt(visits + 1.0)
            if estimate is not None:
                priority += min(
                    2.0,
                    np.trace(estimate['covariance'][:3, :3])
                    + 20.0 * _geometry_orientation_variance(estimate),
                )
                if estimate['kind'] == self.current_kind:
                    priority += 3.0
            unresolved.append((priority, cloud, center, visits, estimate))
        current_seen = any(
            (record[4] is not None and record[4]['kind'] == self.current_kind for record in unresolved)
        )
        coverage = not unresolved or (not current_seen and self.action_steps % 3 == 0)
        self.sweep_cache = {}
        history = np.array(
            [entry.get('target_xy', entry['pose'][:2]) for entry in self.actions]
        ).reshape(-1, 2)
        if coverage:
            distances = (
                cKDTree(history).query(self.search_grid)[0]
                if len(history)
                else np.full(len(self.search_grid), 50.0)
            )
            for group in groups:
                center = self.belief.points[group, :2].mean(axis=0)
                distances[np.linalg.norm(self.search_grid - center, axis=1) < 11.0] *= 0.05
            point = self.search_grid[int(np.argmax(distances))]
            choices = self.command_choices(point, self.action_steps)
            command = (
                max(choices, key=lambda trial: self.sweep_metrics(trial)['sweep_ig'])
                if self.use_sweep
                else choices[0]
            )
            record = dict(
                mi=0.0,
                pose=0.0,
                novelty=float(distances.max() / 12.0),
                score=0.7,
                distinct=0.0,
                coverage=True,
                active_surface=True,
            )
            if self.use_sweep:
                record.update(self.sweep_metrics(command))  # 吸收本次观测并更新接触、自由空间与候选地图。
        else:
            (unused, cloud, center, visits, estimate) = max(unresolved, key=lambda entry: entry[0])
            extent = float(np.clip(np.ptp(cloud[:, :2], axis=0).max() * 0.5 + 1.0, 2.5, 7.0))
            (commands, records) = ([], [])
            for index in range(18):
                angle = (visits + index) * 2.399963
                radius = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25][(visits + index) % 6] * extent
                point = np.clip(
                    center + radius * np.array([np.cos(angle), np.sin(angle)]), [1.0, 1.0], [119.0, 79.0]
                )
                choices = self.command_choices(point, visits + index)
                if self.geometry_config.get('aligned') and estimate is not None and (index % 3 == 0):
                    aligned = self.held_command(
                        np.r_[point, -12.0], self.action_steps, self.start_kind, 0
                    )
                    aligned['pose'][3:] = estimate['pose'][3:].copy()
                    vertices = np.vstack(
                        [
                            part['vertices']
                            for part in _geometry_probe_cells(aligned['kind'], aligned['female'])
                        ]
                    )
                    rotated = vertices.dot(_geometry_rotation(aligned['pose'][3:]).T)
                    support = rotated[rotated[:, 2] <= rotated[:, 2].min() + 1e-06].mean(axis=0)
                    aligned['pose'][:2] = point - support[:2]
                    choices.append(aligned)
                trial = (
                    max(
                        choices,
                        key=lambda action: self.sweep_metrics(action)['sweep_ig']
                        + 0.1 * self.sweep_metrics(action)['pose_gain'],
                    )
                    if self.use_sweep
                    else choices[0]
                )
                (mi, pose, distinct) = self.information(trial)
                novelty = (
                    float(np.clip(cKDTree(history).query(point)[0] / 2.0, 0.0, 1.0))
                    if len(history)
                    else 1.0
                )
                metrics = self.sweep_metrics(trial) if self.use_sweep else {}
                score = (
                    mi
                    + 0.1 * pose
                    + 0.5 * novelty
                    + 0.35 * metrics.get('sweep_ig', 0.0)
                    + 0.75 * metrics.get('sweep_novelty', 0.0)
                )
                commands.append(trial)  # 保存一个待比较的探索或装配动作。
                records.append(
                    dict(
                        mi=mi,
                        pose=pose,
                        distinct=distinct,
                        novelty=novelty,
                        score=float(score),
                        coverage=False,
                        active_surface=True,
                        **metrics,
                    )
                )
            chosen = int(np.argmax([entry['score'] for entry in records]))
            (command, record) = (commands[chosen], records[chosen])
        self.actions.append(command)
        self.decisions.append(record)  # 保存最终执行动作的评分分解。
        return command

    def assembly_information(self, command):  # 定义函数：估计装配二值反馈的信息增益与收益。
        (probability, information) = (
            self.mode_information(command)
            if self.use_pose_modes()
            else super().assembly_information(command)
        )
        if (
            self.geometry_config.get('terminal_depth') or self.geometry_config.get('cylinder_depth')
        ) and command['kind'] == 0:
            (probabilities, weights) = ([], [])
            for candidate_map in self.belief.maps:
                item = next((entry for entry in candidate_map['items'] if entry['kind'] == 0), None)  # 从当前候选地图中查找对应模板；不存在时使用缺省值。
                alternatives = self.terminal_hypotheses(item) if item is not None else None
                if alternatives is None:
                    continue
                (hypotheses, masses) = alternatives
                path = _sweep_spiral_poses(command)
                probabilities.append(
                    sum(
                        (
                            mass
                            for (hypothesis, mass) in zip(hypotheses, masses)
                            if _sweep_spiral_hit(command, hypothesis, path) is not None
                        )
                    )
                )
                weights.append(candidate_map['weight'])
            if weights:
                weights = np.asarray(weights) / np.sum(weights)
                probability = float(weights.dot(probabilities))  # 按地图概率平均各深度模式被本次有限螺旋命中的质量。
                entropy = lambda value: _geometry_entropy([value, 1.0 - value])
                information = max(  # 由反馈边缘熵减各地图条件熵，得到二值装配反馈关于地图的信息量。
                    0.0,
                    entropy(probability)
                    - sum((weight * entropy(value) for (weight, value) in zip(weights, probabilities))),
                )
        if self.assembly_geometry_enabled and self.geometry_config['assembly_gain']:
            trial = dict(command, pose=command['pose'].copy(), target_xy=command['pose'][:2].copy())
            trial['pose'][2] = -12.0
            (mi, pose, unused) = self.information(trial)
            gain = self.geometry_config['assembly_gain'] * (1.0 - np.exp(-max(0.0, mi + 0.1 * pose)))  # 仅非零 assembly_gain 配置附加接近几何收益，默认关闭时不改变装配效用。
            self.geometry_rewards[command['pose'].tobytes()] = gain
            information += gain  # 由反馈边缘熵减各地图条件熵，得到二值装配反馈关于地图的信息量。
        return (probability, information)

# 单条件执行：接入当前信念与策略，采集装配安全接近证据，完成审计后恢复临时函数绑定。
def run_one(task):  # 定义函数：运行一个固定种子、凹凸比例和方法的实验条件。
    global _refit_ImprovedBelief, _refit_ImprovedPolicy, _sweep_audit_switches, _sweep_execute_assembly, _sweep_translation_prefix  # 声明需临时替换并恢复的共享函数或类绑定，保持整合前的作用域效果。
    (profile, condition) = task
    os.environ['ASSEMBLY_V5_PROFILE'] = profile
    method = condition[2]
    (captured, environment_cache) = ({}, {})
    stats = dict(  # 累计装配安全接近的接触查询、移动距离、旋转开销和最大浮点交叠。
        assembly_sensor_queries=0,
        assembly_raw_contacts=0,
        assembly_sensing_distance=0.0,
        assembly_rotation_queries=0,
        assembly_rotation_checks=0,
        assembly_rotation_radians=0.0,
        assembly_rotation_translation=0.0,
        assembly_max_penetration=0.0,
        assembly_max_boundary_residual=0.0,
        translation_guard_blocks=0,
    )

    class CapturedBelief(GeometryBelief):  # 定义类：记录本条件的信念对象供结束后统计。

        def __init__(self):  # 定义函数：初始化对象状态并保留继承层的既有配置。
            super().__init__()  # 初始化对象状态并保留继承层的既有配置。
            captured['belief'] = self

    class CapturedPolicy(GeometryPolicy):  # 定义类：记录本条件的策略对象供结束后统计。

        def __init__(self, method, seed, belief, start_kind=1, inventory=None):  # 定义函数：初始化对象状态并保留继承层的既有配置。
            super().__init__(method, seed, belief, start_kind, inventory)  # 初始化对象状态并保留继承层的既有配置。
            captured['policy'] = self

    def audit_executed(row):  # 定义函数：补充原始库存与工具顺序后核对执行记录。
        row['tool_order'] = list(captured['policy'].order)
        return audit_tool_order(row)

    def execute_observed(scene, command):  # 定义函数：执行装配宏动作并附加安全几何观测。
        success = ORIGINAL_ASSEMBLY(scene, command)  # 保留原装配宏的二值结果；几何观测只来自安全执行路径。
        policy = captured['policy']
        if policy.assembly_geometry_enabled:
            if 'environment' not in environment_cache:
                environment_cache['environment'] = _geometry_collision_environment(scene)
            (observations, audits, travel) = assembly_observations(
                scene,
                command,
                environment_cache['environment'],
                policy.geometry_config['sensors'],
                rotate=policy.use_sweep,
            )
            captured['belief'].pending_assembly = observations  # 先暂存新增实测几何，主循环接收二值反馈后再与地图统一更新。
            stats['assembly_sensor_queries'] += len(observations)
            stats['assembly_raw_contacts'] += sum((len(entry['points']) for entry in observations))
            stats['assembly_sensing_distance'] += travel
            stats['assembly_rotation_queries'] += sum(
                (entry.get('rotation_queries', 0) for entry in observations)
            )
            for field in ['rotation_checks', 'rotation_radians', 'rotation_translation']:
                stats['assembly_' + field] += sum((entry.get(field, 0) for entry in observations))
            stats['assembly_max_penetration'] = max(  # 装配宏确认与几何接近分别审计；此处只统计实际接近运动交叠。
                stats['assembly_max_penetration'], max((audit['max_penetration'] for audit in audits))
            )
            stats['assembly_max_boundary_residual'] = max(
                stats['assembly_max_boundary_residual'],
                max((audit['max_boundary_residual'] for audit in audits)),
            )
        return success

    (_refit_ImprovedBelief, _refit_ImprovedPolicy) = (CapturedBelief, CapturedPolicy)  # 在本实验条件内临时使用捕获类；结束时恢复保存的信念和策略类。
    _sweep_execute_assembly = execute_observed  # 临时接入当前装配接近观测函数；退出条件运行时恢复原装配函数。
    previous_translation = _sweep_translation_prefix
    if profile != 'v4_reference':
        _sweep_translation_prefix = (  # 非参考配置沿用当前初始接触平移保护；条件结束后恢复原平移函数。
            lambda command, start, target, environment: certified_translation_prefix(
                command, start, target, environment, stats
            )
        )
    (previous_audit, _sweep_audit_switches) = (_sweep_audit_switches, audit_executed)
    try:
        row = _refit_run_one(('refit' if method in TASK_METHODS else 'baseline', condition))
        belief = captured['belief']
        row.update(  # 把当前配置与新增装配几何观测统计写入单条件结果。
            v5_profile=profile,
            v5_config=PROFILES[profile],
            assembly_new_contacts=belief.assembly_new_contacts,
            assembly_new_free=belief.assembly_new_free,
            discovery_actions=sum(
                (
                    action.get('mode') == 'explore' and action.get('global_pose_variant', False)
                    for action in captured['policy'].actions
                )
            ),
            **stats,
        )
        row['pose_mode_evaluations'] = captured['policy'].mode_evaluations
        row['information_boundary'] = 'known_templates_and_complementary_tool_inventory_unknown_poses'  # 明确策略输入边界：模板和互补工具公母已知，场景位姿与观测归属未知。
        row['translation_guard_enabled'] = profile != 'v4_reference'
        row['tool_order'] = list(captured['policy'].order)  # 保存实际工具顺序；旧 start_kind 元数据不能替代本轮首件。
        row['tool_scores'] = captured['policy'].tool_scores
        row['final_estimates'] = [dict(entry) for entry in belief.estimates]
        row['max_penetration'] = max(row['max_penetration'], stats['assembly_max_penetration'])  # 联合探索与装配接近的审计最大值，检查全部几何观测运动。
        row['max_boundary_residual'] = max(
            row['max_boundary_residual'], stats['assembly_max_boundary_residual']
        )
        row['total_touch_queries'] = (  # 把探索、接触旋转和装配接近的实测查询合计，区别于总宏动作步数。
            row['exploration_steps']
            + row['rotation_queries']
            + stats['assembly_sensor_queries']
            + stats['assembly_rotation_queries']
        )
        row['total_rotation_checks'] = row['rotation_checks'] + stats['assembly_rotation_checks']
        row['total_rotation_radians'] = row['rotation_radians'] + stats['assembly_rotation_radians']
        audit_tool_order(row)  # 核对几何排序、固定公母和成功后换件。
        return row
    finally:  # 无论成功或异常都执行清理并恢复共享绑定。
        (_refit_ImprovedBelief, _refit_ImprovedPolicy) = (ORIGINAL_BELIEF, ORIGINAL_POLICY)  # 恢复本条件开始前的信念与策略实现，避免影响同一进程的后续条件。
        _sweep_execute_assembly = ORIGINAL_ASSEMBLY  # 恢复原装配执行函数，结束本条件的接近观测包装。
        _sweep_translation_prefix = previous_translation  # 恢复原平移函数，使安全保护的临时绑定不泄漏到其他配置。
        _sweep_audit_switches = previous_audit  # 恢复原工具切换审计函数。


RUNNER_SECTION = 'The numerical fingerprint above is frozen independently of reporting.'  # 标记数值实现区与运行报告区的边界，供续跑指纹核验。
import re  # 导入re，供本文件直接使用。


def tool_selection_description():  # 定义函数：返回工具几何覆盖评分与排序说明。
    rows = []
    for female in [False, True]:
        for record in sorted(
            tool_exploration_scores({kind: female for kind in range(8)}), key=lambda entry: entry['kind']
        ):
            rows.append(
                [
                    record['kind'],
                    record['name'],
                    '母' if female else '公',
                    f"{record['leading_width']:.3f}",
                    f"{record['reach']:.3f}",
                    f"{record['envelope_width']:.3f}",
                    f"{record['exploration_score']:.4f}",
                ]
            )
    return (
        (
            '**工具选择的已知条件与信息边界。** 八种工具的真实CAD几何及各自公母属性属于公开库存。\n'
            '同类工具与场景物体互补，因此可以推理该模板对应凸体还是凹孔；不再把这部分可推理信息称作未知。\n'
            '未知的是对象空间位置、姿态、接触点归属以及当前观测簇的模板身份。策略不能读取布局种子到位姿的\n'
            '映射、真实中心、真值接触标签或离线定位误差。库存公母属性不是每次接触的对象标签。\n'
            '\n'
            '**为什么优先考虑尖端进入能力。** 向下运动时首先接触的是工具最低支撑集合。宽平端或宽母头壳体\n'
            '容易在孔口/板面停止，扫掠体积虽然很大，却可能只重复认证板上已经知道的自由空间。\n'
            '圆锥公头尖端向下时，进入狭窄孔口的前导截面较小，可取得孔内侧壁、高度及倾斜有关的接触与自由证据。\n'
            '球头容易形成点接触、方向变化平滑，但半径7 mm的球在进入2 mm后截面已明显扩大；\n'
            '圆柱平端最初就有较大的圆盘支撑；组合体可能以某个凸片先接触，也可能被侧向分支遮挡。\n'
            '母头的空腔不属于材料，其壳体材料能够包围凸体取得接触，但外壳通常不利于进入别的凹孔。\n'
            '因此母头不是不能探索，公头也不总能进入所有孔，选择必须使用本次实际可用的公母几何。\n'
            '\n'
            '**代码采用的可复核几何代理。** `tool_exploration_scores(inventory)`不读取场景位姿，对每种实际工具\n'
            '考察公开的五个倾角$0,\\pm0.3,\\pm0.6$ rad；圆锥公头同时保留原尖端向下安装变换。\n'
            '将各真实材料凸片裁到最低点上方2 mm的水平面，保留平面以下的顶点和全部穿越平面的棱边交点，\n'
            '求这些材料点XY包围盒对角长度，取五个姿态中的最小值$d_k$。这是前导材料包围宽度，\n'
            '不是精确孔通过直径，不把仅有一个尖端网格顶点的圆锥误当作零直径工具。\n'
            '设原局部几何Z跨度为$h_k$，定义无量纲优先分数\n'
            '\n'
            '$$S_k=\\frac{h_k/(1\\ \\mathrm{mm})}{1+[d_k/(1\\ \\mathrm{mm})]^2}.$$\n'
            '\n'
            '按$S_k$从大到小预先排序，分数相同按模板编号稳定排序；不使用场景分区、真实位置、比例计数或评价结果。\n'
            '表中的完整材料包围宽度另列，便于看出“宽范围扫掠”和“孔口进入”之间的区别，它不直接当成信息增益。\n'
            '2 mm前导层与分数形式是工程代理参数，不是数学最优性证明；完整场景探索能力必须由相同70条件实验核验。\n'
            '特别地，姿态相关的进入能力不能由一个二维宽度完全描述，所有实际动作仍经过原连续碰撞后端。\n'
            '\n'
        )
        + markdown_table(
            ['模板', '几何', '工具角色', '最小前导宽/mm', '轴向跨度/mm', '完整包围宽/mm', '几何优先分'],
            rows,
        )
        + (
            '\n'
            '\n'
            '**选择结论的适用范围。** 当圆锥公头可用时，它的尖端进入代理分数最高，优先从圆锥公头开始；\n'
            '当圆锥是母头时，不能为了探索将它改成公头，而应在该库存中按相同规则选择可用工具。\n'
            '例如双圆柱、三基元并集的实际先接触分支可能使它们排在圆柱或球体公头之前，这需要通过实验检验，\n'
            '不能把“复合几何一律不适合探索”当作结论。没有一种工具在所有凹凸库存、目标类型与未知姿态下均有\n'
            '已证明的最大探索能力；这里的“优先”是基于公开几何的候选排序，最终推荐同时报告成功率和动作数。\n'
            '\n'
            '**如何读这张表并实际选件。** 在本代码的几何尺寸下，八类公头的代理顺序为\n'
            '`1→6→7→4→3→5→0→2`，即圆锥、双圆柱、三基元并集、圆柱圆锥、圆柱球、球圆锥、圆柱、球。\n'
            '实际库存每类只有一个固定角色，因此应保留其中实际为公头的条目，再按其真实母头分数插入其余件，\n'
            '不能把这条全公头示例顺序直接套到混合库存。当前16项表中公头分数均高于母头分数，\n'
            '所以该代理恰好先安排实际公头；各母头的前导壳体尺寸相同、分数相同，按编号打破平局。\n'
            '这一平局只说明代理无法区分母头，不能推断它们对凸体侧壁的辨识能力相同。\n'
            '若只有一个公头，第一件就是该公头；若圆锥为公头，第一件为圆锥；若圆锥为母头，\n'
            '则在其余实际公头中选表中分数最高者。评分只在初始化时由库存计算，不随接触结果偷换当前件。\n'
            '\n'
            '圆锥公头$d=2.662$ mm、$h=17$ mm、$S=2.1023$；圆柱公头分别为11.687 mm、15 mm、0.1090，\n'
            '球公头分别为12.407 mm、14 mm、0.0904。圆锥的优势来自较细的实际前导材料和较长轴向跨度，\n'
            '不能把分数约19倍于圆柱解释为信息增益或探索速度也提高19倍。宽母头外壳的整体扫掠包围宽约39.598 mm，\n'
            '但前导宽仍约18.629 mm；它扫得宽，却可能在未知孔上方提前停止。\n'
            '\n'
            '**工具几何、在线IG与阶段成本的关系。** 库存排序只提供无位姿条件下的先验。\n'
            '一旦固定当前件，仍由已有有限地图预测真实材料能够到达的路径前缀，再计算新增自由中心、\n'
            '接触观测差异、位姿收益和新颖度；候选预测不会把尚未执行的空间写入地图。\n'
            '真正有价值的是扫到尚未知且能约束对象的空间，以及增加独立曲面方向的接触，\n'
            '单纯最大化工具包围盒或高空扫掠量不能保证更快定位。圆锥也可能较难完成自己的配合，\n'
            '从而长期占据夹持阶段；所以最终评价必须同时看全场景MAP成功、探索动作、首次MAP和八件装配时钟。\n'
            '当前比较同时改变工具顺序和可用库存角色先验，不能将综合效果单独归因于圆锥、公母先验或扫掠信息。\n'
            '还要区分“排序时可达到的最小前导宽”和“本动作实际采用的前导宽”：排序不强制后续每次动作都取最细姿态，\n'
            '原扫掠候选评分可能选择较大倾角，令本来细的工具提前停在孔口。因此另行比较覆盖时中性姿态的方案，\n'
            '检验实际执行是否兑现了几何排序所依据的进入能力，而不只比较模板名称。\n'
            '\n'
            '**保持夹持与装配约束。** 一个库存阶段中的所有探索、旋转、扫掠、候选预测和装配都使用同一几何及\n'
            '同一公母角色；失败不能跳过难件或切到另一工具。只有真实装配成功才切换排序中的下一件。\n'
            '`tool_order`保存实际顺序，逐动作审计同时核对工具编号、公母一致性和成功后换件。\n'
            '改变顺序是本轮用户明确提出的策略改进，场景、七种比例、十个种子、工具实体、1 mm/5°容差、\n'
            '3 mm螺旋和每次800步预算不变。与旧固定圆锥起步对照时，差异包括工具顺序，不能全部归因于扫掠表示。\n'
            '\n'
            '**库存先验怎样进入模板匹配。** 对观测簇仍按实测接触相对参考平面的位置判断凹凸。\n'
            '在`tool_*`配置中，若该观测角色与某模板的已知互补库存角色矛盾，给这项模板指派不可行代价，\n'
            '而不把簇强行改成已知模板。其余匹配仍由接触等式、自由不等式、六维拟合及一对一指派决定。\n'
            '这可以减少不同角色之间的错误模板竞争，但既不提供空间位置，也不能消除同角色内的模板或深度歧义。\n'
            '\n'
            '![按真实材料几何计算的工具优先分；公母两图横轴尺度不同](results_v5/v5_tool_selection_scores.png)\n'
        )
    )


def export_efficiency_results(  # 定义函数：导出当前扫掠装配IG的效率图与指定报告小节。
    rows,
    output,
    development=None,
    provenance=None,
    prior_rows=None,
    comparison_description=None,
    executed_source=None,
):
    (
        'Add the complete 70-case revision to existing v5 figures and sections.\n'
        '\n'
        'Historical eight-method charts remain labelled as the earlier fixed-order\n'
        "comparison. This revision's results are never substituted into those charts.\n"
    )
    if output.resolve() != (ROOT / 'results_v5').resolve():
        raise ValueError('Export is restricted to results_v5')
    expected = {(seed, solid) for seed in range(10, 20) for solid in range(1, 8)}
    assert len(rows) == 70 and {(r['seed'], r['solid_count']) for r in rows} == expected
    assert len({r['v5_profile'] for r in rows}) == 1  # 核对len({r['v5_profile'] for r in rows})等于1，失败时保留原有断言行为。
    assert all((r['method'] == TASK_METHODS[1] and r['budget'] == 800 for r in rows))
    for row in rows:
        audit_geometry_row(row)  # 核对单次实验的几何安全和观测来源。
    output.mkdir(exist_ok=True)  # 创建输出或检查点目录。
    (fig, axes) = _geometry_plt.subplots(1, 3, figsize=(15, 4.8))
    axes[0].bar([0], [sum((r['final_complete'] for r in rows))], color='#008c95')  # 绘制柱状图。
    axes[0].axhline(62, color='#c44136', ls='--', label='Must exceed 62 / 70')
    axes[0].set(
        xticks=[0], xticklabels=['Full final MAP'], ylim=(0, 72), ylabel='Successful conditions / 70'
    )
    axes[0].legend(fontsize=8)  # 绘制图例。
    for index, (key, label) in enumerate(
        [('exploration_steps', 'Exploration actions'), ('completion', 'Completion (failure=801)')]
    ):
        values = [r[key] or 801 if key == 'completion' else r[key] for r in rows]
        axes[1].bar(index, np.mean(values), color=['#008c95', '#df9b42'][index])  # 绘制柱状图。
    axes[1].set(xticks=[0, 1], xticklabels=['Explore', 'Completion'], ylabel='Mean actions')
    axes[1].axhline(500, color='#c44136', ls='--')
    axes[2].plot(  # 绘制曲线。
        np.mean([r['located'] for r in rows], axis=0), label='Correctly matched', color='#008c95'
    )
    axes[2].plot(np.mean([r['assembled'] for r in rows], axis=0), label='Assembled', color='#df9b42')  # 绘制曲线。
    axes[2].set(xlabel='Total executed action budget', ylabel='Objects / 8', ylim=(0, 8.2))
    axes[2].legend()  # 绘制图例。
    _sweep_finish_v3(fig, output, 'v5_efficiency_summary.png')  # 统一导出图表布局与清晰度。
    (fig, axes) = _geometry_plt.subplots(1, 2, figsize=(13, 6))
    for axis, key, title in zip(
        axes,
        ['final_located', 'exploration_steps'],
        ['Final MAP correct objects', 'Executed exploration actions'],
    ):
        matrix = np.array(
            [
                [
                    next((r[key] for r in rows if r['seed'] == seed and r['solid_count'] == solid))
                    for solid in range(1, 8)
                ]
                for seed in range(10, 20)
            ]
        )
        plot = axis.imshow(
            matrix, aspect='auto', cmap='viridis', vmin=0, vmax=8 if key == 'final_located' else 800
        )
        for (i, j), value in np.ndenumerate(matrix):
            axis.text(  # 添加图中文字。
                j,
                i,
                str(int(value)),
                color='white' if value < (4 if key == 'final_located' else 400) else 'black',
                ha='center',
                va='center',
                fontsize=8,
            )
        axis.set(
            xticks=range(7),
            xticklabels=[f'{8 - solid}:{solid}' for solid in range(1, 8)],
            yticks=range(10),
            yticklabels=range(10, 20),
            xlabel='Holes : solids',
            ylabel='Seed',
            title=title,
        )
        fig.colorbar(plot, ax=axis)  # 添加数值颜色标尺。
    _sweep_finish_v3(fig, output, 'v5_efficiency_seed_ratio.png')  # 统一导出图表布局与清晰度。
    (fig, axes) = _geometry_plt.subplots(1, 2, figsize=(12, 5))
    for axis, female in zip(axes, [False, True]):
        records = tool_exploration_scores({kind: female for kind in range(8)})
        axis.barh(
            range(8),
            [entry['exploration_score'] for entry in records],
            color='#008c95' if not female else '#df9b42',
        )
        axis.set(
            yticks=range(8),
            yticklabels=[entry['name'] for entry in records],
            xlabel='Geometric priority score',
            title='Male tools' if not female else 'Female tools',
        )
        axis.invert_yaxis()
    _sweep_finish_v3(fig, output, 'v5_tool_selection_scores.png')  # 统一导出图表布局与清晰度。
    records = []
    for solid in [None] + list(range(1, 8)):
        group = [r for r in rows if solid is None or r['solid_count'] == solid]
        records.append(
            [
                '总体' if solid is None else f'{8 - solid}:{solid}',
                len(group),
                sum((r['final_complete'] for r in group)),
                sum((r['assembly_complete'] for r in group)),
                f"{np.mean([r['exploration_steps'] for r in group]):.3f}",
                f"{np.mean([r['first'] or 801 for r in group]):.3f}",
                f"{np.mean([r['completion'] or 801 for r in group]):.3f}",
                f"{np.mean([r['total_touch_queries'] for r in group]):.1f}",
            ]
        )
    success = sum((r['final_complete'] for r in rows))
    explore = float(np.mean([r['exploration_steps'] for r in rows]))
    profile = provenance['integrated_profile'] if provenance else rows[0]['v5_profile']
    text = (
        '<!-- efficiency-revision-start -->\n'
        '\n'
        '**本轮v5直接修改：工具选择与探索瓶颈复验。** 以下为独立列出的完整70条件，不与上方上一轮固定顺序的八方法主表混用，也不将多轮重复计入成功分母。种子10—19、七比例和800动作上限不变。库存几何和公母已知、场景位'
        '姿未知；按实际库存几何排序，阶段内不换工具，成功后才换件。工具排序依据详见第4.1节。\n'
        '\n'
    )
    text += f'本轮冻结配置为`{profile}`，当前整合代码数值指纹为`{fingerprint()}`。\n\n'
    if executed_source is not None:
        text += f'本批次实际执行数值指纹为`{executed_source}`；按该冻结实现解释成绩，不将其改标为后续实现的结果。\n\n'
    if provenance:
        text += f"本轮实际批次以冻结v5前缀加临时策略补丁执行，未修改旧版依赖，未以其他配置的运行充当本配置结果。批次数值前缀及依赖指纹为`{provenance['numerical_source']}`，补丁SHA-256为`{provenance['runtime_patch']}`。"
        text += provenance.get(
            'integration_note',
            (
                '随后将完全相同的初始化和候选分支整合回同一v5文件；已逐项比较公母库存、完整候选栅格和多时钟的命令位姿，并以完整开发条件比较逐步曲线和物理读数。此处保留真实执行来源，当前命令可直接从整合入口重新运行。\n'
                '\n'
            ),
        )
    text += markdown_table(
        [
            '孔:凸',
            '次数',
            '末步MAP全匹配',
            '八件装配',
            '探索动作均值',
            '首次MAP截断步数',
            '完成截断步数',
            '全部触觉读数',
        ],
        records,
    )
    text += (
        f'\n\n当前验收：末步MAP全匹配{success}/70（要求至少63/70），探索动作均值{explore:.3f}（要求严格小于500），两项同时'
        + ('达到' if success > 62 and explore < 500.0 else '尚未达到')
        + (
            '。探索动作数不含装配尝试；首次MAP及全装配按全部高层动作计时，未完成统一罚801，失败条件不删除。另列这两项截断时钟，避免把大量装配查询折算为少量探索动作后误称整体任务更快。本轮是在先前正式失败分析后开发，属于探索性重'
            '复验证，不能宣称这些布局从未被检查。\n'
            '\n'
        )
    )
    guarded = sum((bool(row.get('translation_guard_enabled')) for row in rows))
    text += (
        '**实际物理执行审计。** '
        + str(guarded)
        + f"/70条件启用本轮近接触平移认证，累计拦截{sum((row.get('translation_guard_blocks', 0) for row in rows))}次原前缀中会超过接触容差的平移。最大实体交叠{max((row['max_penetration'] for row in rows)):.3g} mm，最大特征边界残差{max((row['max_boundary_residual'] for row in rows)):.3g} mm。容差与观测上限不变；历史未启用批次的0只表示未使用本认证，不能解释为已由它验证。\n\n"
    )
    text += (
        '![本轮验收](results_v5/v5_efficiency_summary.png)\n'
        '\n'
        '![逐种子与比例](results_v5/v5_efficiency_seed_ratio.png)\n'
        '\n'
    )
    text += '![工具几何优先分](results_v5/v5_tool_selection_scores.png)\n' '\n'
    if prior_rows is not None:
        assert len(prior_rows) == 70 and {(r['seed'], r['solid_count']) for r in prior_rows} == expected
        assert all(
            (
                r['tool_order']
                == next(
                    (
                        old['tool_order']
                        for old in prior_rows
                        if old['seed'] == r['seed'] and old['solid_count'] == r['solid_count']
                    )
                )
                for r in rows
            )
        )
        paired = _refit_paired_statistics(rows, prior_rows, TASK_METHODS[1])
        primary = [
            entry for entry in paired if entry['metric'] in ['final_complete', 'first', 'completion']
        ]
        maximum = 0.0
        for index, entry in enumerate(sorted(primary, key=lambda entry: entry['p'])):
            maximum = min(1.0, max(maximum, (len(primary) - index) * entry['p']))
            entry['holm'] = maximum
        text += (
            comparison_description
            or '**2 mm与4 mm覆盖的同条件配对。** 两组工具排序、库存角色先验、扫掠表示、物理动作和恢复规则相同，只改公开覆盖候选间距；以下差值为2 mm减4 mm。'
        )
        text += (
            '先在每种子内平均七比例，再以十个布局做bootstrap和1024种精确符号翻转；三个主要指标作Holm校正，其余指标为探索性描述。整个研发过程仍有自适应选择，本检验不能视为从未查看布局的独立确认性结论。\n'
            '\n'
        )
        text += markdown_table(
            ['指标', '配对均值差', '95%布局bootstrap区间', '精确p', 'Holm p'],
            [
                [
                    entry['metric'],
                    f"{entry['difference']:+.4f}",
                    f"[{entry['low']:+.4f}, {entry['high']:+.4f}]",
                    f"{entry['p']:.4f}",
                    f"{entry['holm']:.4f}" if 'holm' in entry else '探索性',
                ]
                for entry in paired
            ],
        ) + ('\n' '\n')
    order_groups = {}
    for row in rows:
        order_groups.setdefault(tuple(row['tool_order']), []).append(row)
    text += '**实际库存产生的工具顺序。** 编号含义和几何评分见第4.1节；第一项就是实际初始夹持件，'
    text += (
        '不按传统`start_kind=1`元数据误读。后者仅为兼容历史条件键，不能代替本轮`tool_order[0]`。\n' '\n'
    )
    text += markdown_table(
        ['实际顺序', '条件数', '第一件角色', '末步MAP全匹配', '探索动作均值', '完成截断步数'],
        [
            [
                ', '.join(map(str, order)),
                len(group),
                '母' if group[0]['held_history'][0]['female'] else '公',
                sum((r['final_complete'] for r in group)),
                f"{np.mean([r['exploration_steps'] for r in group]):.3f}",
                f"{np.mean([r['completion'] or 801 for r in group]):.3f}",
            ]
            for (order, group) in sorted(order_groups.items())
        ],
    ) + ('\n' '\n')
    text += (
        '库存顺序分组对应不同场景库存，不能将组间速度差解释为同场景下某种工具优于另一种工具。现有70条件验证整个排序策略；要证明某一工具全局最优，还需在相同场景上逐一比较全部可行起始件，当前结果不作这一最优性声明。\n'
        '\n'
    )
    if development:
        assert all((entry['runs'] == 6 for entry in development))
        text += '**本轮独立开发条件的完整方案比较。** 种子30、31，凸体数1、4、7，'
        text += '各配置6次、每次800动作；与正式70条件分开，不增加正式分母。\n' '\n'
        text += markdown_table(
            [
                '配置',
                '次数',
                '末步MAP全匹配',
                '八件装配',
                '探索动作均值',
                '首次MAP截断步数',
                '完成截断步数',
            ],
            [
                [
                    entry['profile'],
                    entry['runs'],
                    entry['localized'],
                    entry['assembled'],
                    f"{entry['exploration_actions']:.3f}",
                    f"{entry['first_capped']:.3f}",
                    f"{entry['completion_capped']:.3f}",
                ]
                for entry in development
            ],
        ) + ('\n' '\n')
        text += (
            '`tool_first`只启用库存排序、角色相容先验和既有间歇发现恢复；`tool_surface`另抑制已装配曲面的重复补采样，优先未完成几何；`tool_depth`再加入末件圆柱轴向假设；`tool_aligned'
            '`再增加由在线拟合姿态生成的探索候选。轴向假设只在圆柱当前且已完成七件时触发；排序后圆柱未必最后，未触发时不能把相同结果解释成轴向改进有效。开发表中的较快条件不代表正式成功率。\n'
            '\n'
        )
        text += (
            '开发集种子30、凸体数1是工具排序各分支共同保留的反例：末步七类正确、当前圆锥未定位，第一阶段未完成，故800步后仍不能换件。该结果说明几何进入代理与完整探索能力不同，不能仅据尖端较细就宣称排序策略更好。开发比较与本轮预'
            '先指定`tool_first`的正式核验分开报告。\n'
            '\n'
        )
    text += '**完整70条件逐项结果。** 失败的首次MAP或装配完成均计801；探索动作采用实际执行值。\n' '\n'
    text += markdown_table(
        [
            '种子',
            '孔:凸',
            '末步正确件数',
            '装配件数',
            '探索动作',
            '装配动作',
            '首次MAP截断',
            '装配完成截断',
        ],
        [
            [
                r['seed'],
                f"{8 - r['solid_count']}:{r['solid_count']}",
                r['final_located'],
                r['assembled_count'],
                r['exploration_steps'],
                r['attempts'],
                r['first'] or 801,
                r['completion'] or 801,
            ]
            for r in sorted(rows, key=lambda entry: (entry['seed'], entry['solid_count']))
        ],
    ) + ('\n' '\n')
    failures = [
        [
            r['seed'],
            f"{8 - r['solid_count']}:{r['solid_count']}",
            r['final_located'],
            r['assembled_count'],
            ','.join((str(e['kind']) for e in r['errors'] if not e['correct'])),
            ','.join((str(k) for k in r['tool_order'])),
        ]
        for r in sorted(rows, key=lambda row: (row['seed'], row['solid_count']))
        if not r['final_complete']
    ]
    if failures:
        text += (
            ('**保留的失败条件与实际工具顺序：**\n' '\n')
            + markdown_table(
                ['种子', '孔:凸', 'MAP匹配件数', '装配件数', '未正确匹配模板', '工具顺序'], failures
            )
            + ('\n' '\n')
        )
        stalled = [r for r in rows if not r['final_complete'] and r['assembled_count'] == 0]
        if stalled:
            names = sorted({_geometry_NAMES[r['tool_order'][0]] for r in stalled})
            text += f"**工具几何优先分的实际限制。** 有{len(stalled)}项未全匹配条件在首件阶段尚未装配成功，初始工具几何为`{'、'.join(names)}`；阶段内始终遵守成功前不换件。较细前端和较高几何分数没有保证自身配合可被及时发现与辨识，也不能保证阶段能够结束。此处验证整套策略的成功率与动作成本，不能据排序分数或不同库存间的结果宣称某种几何具有经实验证明的全局最大探索能力。\n\n"
        text += (
            '**离线失败定位。** `observed=0`表示评价器未给该真值模板找到对应观测解释，不等价于已证明从未触碰它；该列只用于运行后分析，不传回策略。\n'
            '\n'
        )
        text += markdown_table(
            ['种子', '孔:凸', '当前夹持件', '错误模板及关联点数', '已执行覆盖动作', '装配尝试'],
            [
                [
                    r['seed'],
                    f"{8 - r['solid_count']}:{r['solid_count']}",
                    r['held_history'][-1]['kind'],
                    ', '.join(
                        (f"{e['kind']}({e['observed']})" for e in r['errors'] if not e['correct'])
                    ),
                    sum((d.get('coverage', False) for d in r['decisions'])),
                    r['attempts'],
                ]
                for r in sorted(rows, key=lambda entry: (entry['seed'], entry['solid_count']))
                if not r['final_complete']
            ],
        ) + ('\n' '\n')
    text += '<!-- efficiency-revision-end -->\n' '\n'
    document = ROOT / 'simulate_assembly_3d_v5代码详细解读与结果分析.md'
    contents = document.read_text(encoding='utf-8')
    contents = re.sub(
        '<!-- efficiency-revision-start -->.*?<!-- efficiency-revision-end -->\\s*',
        '',
        contents,
        flags=re.S,
    )
    position = contents.index('## 6.')
    contents = contents[:position] + text + contents[position:]
    first = contents.index('### 4.1.')
    last = contents.index('### 4.2.')
    section = contents[first:last]
    if '**工具选择的已知条件与信息边界。**' not in section:
        contents = contents[:last] + tool_selection_description() + ('\n' '\n') + contents[last:]
    run_note = (
        (
            '<!-- efficiency-command-start -->\n'
            '\n'
            '本轮工具选择复验命令（从本文件所在目录运行）：\n'
            '\n'
            '```bash\n'
            'python -B simulate_assembly_3d_v5.py --mode efficiency --profile '
        )
        + profile
        + ' --workers 32 --checkpoint /tmp/v5_efficiency_formal_'
        + profile
        + (
            '\n'
            '```\n'
            '\n'
            '`efficiency`固定十种子×七比例、扫掠装配IG单方法和800总动作预算，必须显式指定配置，续跑核对数值源码指纹。该入口只追加本轮图表和第5.3节内容，不把历史八方法表改成混合版本。临时详细检查点不放入resul'
            'ts_v5。\n'
            '\n'
            '<!-- efficiency-command-end -->\n'
        )
    )
    contents = re.sub(
        '<!-- efficiency-command-start -->.*?<!-- efficiency-command-end -->\\s*',
        '',
        contents,
        flags=re.S,
    )
    contents = contents.rstrip() + ('\n' '\n') + run_note
    before = re.findall('^#{2,4} .+$', document.read_text(), re.M)
    after = re.findall('^#{2,4} .+$', contents, re.M)
    assert before == after  # 核对before等于after，失败时保留原有断言行为。
    document.write_text(contents, encoding='utf-8')  # 写入文本结果。
    for filename in [
        'v5_efficiency_summary.png',
        'v5_efficiency_seed_ratio.png',
        'v5_tool_selection_scores.png',
    ]:
        with _sweep_Image.open(output / filename) as bitmap:  # 在受控上下文中管理文件或执行器的生命周期。
            bitmap.verify()  # 核验导出的图像文件。
    print(
        f'EFFICIENCY_EXPORT profile={profile} MAP={success}/70 explore={explore:.3f} verified',
        flush=True,
    )

# 批次一致性：用数值区语法树指纹核验续跑来源，排版与注释不影响检查点身份。
def fingerprint():  # 定义函数：计算单文件数值区语法树指纹供批次续跑核验。
    import ast  # 导入ast，供本文件直接使用。

    tree = ast.parse(Path(__file__).read_text(encoding='utf-8'))
    prefix = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            (isinstance(target, ast.Name) and target.id == 'RUNNER_SECTION' for target in node.targets)
        ):
            break  # 满足停止条件后退出当前循环。
        prefix.append(node)
    numerical = ast.dump(ast.Module(body=prefix, type_ignores=[]), include_attributes=False)
    return hashlib.sha256(numerical.encode('utf-8')).hexdigest()


def import_reference_checkpoint(source, target, certificate_path, allow_incomplete=False):  # 定义函数：核验来源证书并迁移禁用改进项的参考检查点。
    (
        'Reuse only the disabled v4 reference across development-code revisions.\n'
        '\n'
        'Improved-method results are never migrated. The immutable round-one numerical\n'
        'source and its unchanged v4/v3/base dependencies must reproduce the old hash.\n'
    )
    (source, target) = (source.resolve(), target.resolve())
    if source == target:
        raise ValueError('A historical reference checkpoint must remain read-only')
    certificate = json.loads(certificate_path.read_text(encoding='utf-8'))
    snapshot = certificate_path.parent / certificate.get('snapshot', 'v5_r1_numerical_source.txt')
    prefix = snapshot.read_bytes()
    if hashlib.sha256(prefix).hexdigest() != certificate['prefix_sha256']:
        raise RuntimeError('Historical numerical source certificate mismatch')
    if certificate.get('standalone') is not True:
        raise RuntimeError(
            'A standalone source certificate is required; legacy module checkpoints remain read-only'
        )
    if certificate.get('dependencies'):
        raise RuntimeError('A standalone certificate cannot require historical source files')
    identity = json.loads((source / 'manifest.json').read_text())
    expected = hashlib.sha256(
        __import__('ast')
        .dump(__import__('ast').parse(prefix.decode('utf-8')), include_attributes=False)
        .encode('utf-8')
    ).hexdigest()
    if identity != certificate['r1_manifest'] or identity['source'] != expected:
        raise RuntimeError('Historical checkpoint manifest is not certified')
    if identity['profiles']['v4_reference'] != PROFILES['v4_reference']:
        raise RuntimeError('Disabled reference configuration changed')
    records = []
    for seed in range(10, 20):
        for solid in range(1, 8):
            for method in _sweep_METHODS:
                name = f'v4_reference_{seed}_{solid}_{method}_800_1_{int(seed == 10)}.pkl.gz'
                path = source / name
                if not path.exists():
                    if allow_incomplete:
                        continue
                    raise RuntimeError('Reference batch is still incomplete: ' + name)
                with gzip.open(path, 'rb') as stream:  # 在受控上下文中管理文件或执行器的生命周期。
                    row = pickle.load(stream)
                if (
                    row['v5_profile'],
                    row['seed'],
                    row['solid_count'],
                    row['method'],
                    row['budget'],
                    row['start_kind'],
                ) != ('v4_reference', seed, solid, method, 800, 1):
                    raise RuntimeError('Historical reference condition mismatch')
                audit_geometry_row(row)  # 核对单次实验的几何安全和观测来源。
                records.append((name, path.read_bytes()))
    target.mkdir(parents=True, exist_ok=True)  # 创建输出或检查点目录。
    manifest = target / 'manifest.json'
    new_identity = dict(source=fingerprint(), profiles=PROFILES)
    if manifest.exists() and json.loads(manifest.read_text()) != new_identity:
        raise RuntimeError('Destination checkpoint contains a different experiment version')
    manifest.write_text(json.dumps(new_identity, sort_keys=True), encoding='utf-8')  # 写入文本结果。
    for name, payload in records:
        destination = target / name
        if destination.exists() and destination.read_bytes() != payload:
            raise RuntimeError('Existing reference differs from the certified condition: ' + name)
        destination.write_bytes(payload)  # 写入压缩记录。
    (target / 'reference_provenance.json').write_text(  # 写入文本结果。
        json.dumps(
            dict(
                old_source=identity['source'],
                unchanged_dependencies=certificate['dependencies'],
                new_source=fingerprint(),
                reference_only=True,
                conditions=len(records),
            ),
            indent=2,
        ),
        encoding='utf-8',
    )
    print(
        f'CERTIFIED_REFERENCE_IMPORTED {len(records)} unchanged v4 conditions; no improved results migrated',
        flush=True,
    )

# 条件并行与恢复：逐条件核验、压缩保存，失败条件单独记录并阻止不完整结果导出。
def run_batch(tasks, checkpoint, workers):  # 定义函数：并行执行条件并原子保存临时压缩检查点。
    if len(tasks) != len(set(tasks)):
        raise ValueError('Duplicate experiment conditions')
    checkpoint.mkdir(parents=True, exist_ok=True)  # 创建输出或检查点目录。
    manifest = checkpoint / 'manifest.json'
    identity = dict(source=fingerprint(), profiles=PROFILES)  # 检查点身份由单文件数值指纹和全部配置组成，避免混用不同实现的结果。
    if manifest.exists() and json.loads(manifest.read_text()) != identity:  # 续跑前核对数值指纹及配置，防止把不同实现的结果混在同一批次。
        raise RuntimeError('Source/config changed; use a fresh checkpoint directory')
    manifest.write_text(json.dumps(identity, sort_keys=True), encoding='utf-8')  # 写入文本结果。
    (rows, pending) = ([], [])
    for profile, condition in tasks:
        (seed, solid, method, budget, start, example, progress) = condition
        target = checkpoint / f'{profile}_{seed}_{solid}_{method}_{budget}_{start}_{int(example)}.pkl.gz'
        if target.exists():
            with gzip.open(target, 'rb') as stream:  # 在受控上下文中管理文件或执行器的生命周期。
                row = pickle.load(stream)
            if (
                row['v5_profile'],
                row['seed'],
                row['solid_count'],
                row['method'],
                row['budget'],
                row['start_kind'],
            ) != (profile, seed, solid, method, budget, start):
                raise RuntimeError('Checkpoint condition mismatch')
            if example and row.get('example') is None:
                pending.append(((profile, condition), target))
            else:
                audit_tool_order(row)  # 核对几何排序、固定公母和成功后换件。
                rows.append(row)
        else:
            pending.append(((profile, condition), target))
    print(f'RESUME complete={len(rows)} pending={len(pending)}', flush=True)
    errors = []
    with ProcessPoolExecutor(max_workers=workers) as executor:  # 在受控上下文中管理文件或执行器的生命周期。
        futures = {executor.submit(run_one, task): target for (task, target) in pending}  # 每个进程独立运行一个条件，条件内保持工具和场景状态隔离。
        for future in as_completed(futures):
            target = futures[future]
            try:
                row = future.result()
            except Exception as error:
                errors.append(
                    dict(condition=target.name, error_type=type(error).__name__, message=str(error))
                )
                (checkpoint / 'condition_errors.json').write_text(  # 写入文本结果。
                    json.dumps(errors, ensure_ascii=False, indent=2), encoding='utf-8'
                )
                print('CONDITION_ERROR ' + json.dumps(errors[-1], ensure_ascii=False), flush=True)
                continue
            audit_geometry_row(row)  # 核对单次实验的几何安全和观测来源。
            temporary = target.with_suffix('.tmp')
            with gzip.open(temporary, 'wb', compresslevel=2) as stream:  # 在受控上下文中管理文件或执行器的生命周期。
                pickle.dump(row, stream, protocol=pickle.HIGHEST_PROTOCOL)  # 序列化记录或语法树。
            temporary.replace(target)  # 压缩记录写完后原子替换检查点，避免中断留下半个结果文件。
            rows.append(row)
            print('DONE ' + json.dumps(compact(row), ensure_ascii=False), flush=True)
    if errors:
        raise RuntimeError(f'{len(errors)} conditions failed; completed rows retained in {checkpoint}')
    assert len(rows) == len(tasks)  # 核对len(rows)等于len(tasks)，失败时保留原有断言行为。
    for row in rows:
        audit_geometry_row(row)  # 核对单次实验的几何安全和观测来源。
    return rows


def audit_geometry_row(row):  # 定义函数：核对单次实验的几何安全和观测来源。
    audit_tool_order(row)  # 核对几何排序、固定公母和成功后换件。
    assert row['raw_points'] == sum(row['contact_counts'])  # 核对raw_points字段等于sum(row['contact_counts'])，失败时保留原有断言行为。
    assert len(row['contact_counts']) == row['budget']  # 核对len(row['contact_counts'])等于总动作预算字段，失败时保留原有断言行为。
    assert row['max_penetration'] <= _geometry_CONTACT_EPS  # 核对max_penetration字段不大于_geometry_CONTACT_EPS，失败时保留原有断言行为。
    config = PROFILES[row['v5_profile']]
    if row['method'] in TASK_METHODS and config['sensors']:
        assert row['attempts'] <= row['assembly_sensor_queries'] <= config['sensors'] * row['attempts']  # 核对row['attempts'] <= row['assembly_sensor_queries'] <= config['sensors']成立，失败时保留原有断言行为。
    else:
        assert (  # 核对row['assembly_sensor_queries'] == row['assembly_raw_contacts'] == row[成立，失败时保留原有断言行为。
            row['assembly_sensor_queries']
            == row['assembly_raw_contacts']
            == row['assembly_new_free']
            == 0
        )
    assert (  # 核对total_touch_queries字段等于row['exploration_steps'] + row['rotation_queries'] + ro，失败时保留原有断言行为。
        row['total_touch_queries']
        == row['exploration_steps']
        + row['rotation_queries']
        + row['assembly_sensor_queries']
        + row['assembly_rotation_queries']
    )


def compact(row):  # 定义函数：保留单次实验的紧凑汇总字段。
    return {
        key: row[key]
        for key in [
            'v5_profile',
            'seed',
            'solid_count',
            'method',
            'final_located',
            'assembled_count',
            'completion',
            'first',
            'elapsed',
            'assembly_sensor_queries',
            'assembly_new_contacts',
            'assembly_new_free',
        ]
    }


def summarize(rows):  # 定义函数：按方法和配置汇总成功率及截断步数。
    result = []
    for profile, method in sorted({(row['v5_profile'], row['method']) for row in rows}):
        selected = [row for row in rows if row['v5_profile'] == profile and row['method'] == method]
        record = dict(
            profile=profile,
            method=method,
            runs=len(selected),
            assembled=sum((row['assembly_complete'] for row in selected)),
            localized=sum((row['final_complete'] for row in selected)),
            completion_capped=float(
                np.mean([row['completion'] or row['budget'] + 1 for row in selected])
            ),
            first_capped=float(np.mean([row['first'] or row['budget'] + 1 for row in selected])),
            mean_assembled=float(np.mean([row['assembled_count'] for row in selected])),
            exploration_actions=float(np.mean([row['exploration_steps'] for row in selected])),
            actions_taken=float(np.mean([row['actions_taken'] for row in selected])),
            sensor_queries=float(np.mean([row['assembly_sensor_queries'] for row in selected])),
        )
        record['uncertainty_thresholds'] = uncertainty_threshold_summary(selected)
        result.append(record)
        print('SUMMARY ' + json.dumps(record, ensure_ascii=False), flush=True)
    return result


# 主评价阈值采用风险严格低于0.10，较低阈值仅用于敏感性比较。
UNCERTAINTY_THRESHOLDS = (0.10, 0.05, 0.02)
DOCUMENTED_PROFILES = {
    method: ('sense1_discovery' if method == TASK_METHODS[0] else
             'tool_independent_depth' if method == TASK_METHODS[1] else 'v4_reference')
    for method in _sweep_METHODS
}


def uncertainty_first_step(row, threshold):  # 返回实际执行期间首次严格低于风险阈值的总动作序号。
    measured = np.asarray(row['risk'][:row['actions_taken'] + 1], dtype=float)
    if len(measured) != row['actions_taken'] + 1 or not np.all(np.isfinite(measured)):
        raise ValueError('Missing or nonfinite executed uncertainty samples')
    reached = np.flatnonzero(measured < threshold)
    return int(reached[0]) if len(reached) else None


def uncertainty_threshold_summary(rows):  # 同时报告达标数、含失败惩罚的均值及仅达标条件的均值。
    records = {}
    for threshold in UNCERTAINTY_THRESHOLDS:
        first = [uncertainty_first_step(row, threshold) for row in rows]
        records[f'{threshold:.2f}'] = dict(
            reached=sum(step is not None for step in first),
            first_capped=float(np.mean([
                row['budget'] + 1 if step is None else step
                for row, step in zip(rows, first)
            ])),
            successful_mean=float(np.mean([step for step in first if step is not None]))
            if any(step is not None for step in first) else None,
        )
    return records


def uncertainty_threshold_plots(output, rows):  # 从同一批风险曲线绘制主阈值与严格阈值的评价图。
    output.mkdir(parents=True, exist_ok=True)
    methods = list(_sweep_METHODS)
    labels = ['Random', 'Raster', 'Frontier', 'Frontier+S', 'IG', 'IG+S', 'IG-A', 'IG-A+S']
    summaries = [uncertainty_threshold_summary([row for row in rows if row['method'] == method])
                 for method in methods]
    for metric, ylabel, filename in [
        ('first_capped', 'First threshold crossing, unreached = 801 actions',
         'v5_uncertainty_thresholds.png'),
        ('reached', 'Conditions reaching threshold / 70', 'v5_uncertainty_threshold_rates.png'),
    ]:
        fig, axis = _geometry_plt.subplots(figsize=(11, 4.5))
        for index, threshold in enumerate(UNCERTAINTY_THRESHOLDS):
            values = [summary[f'{threshold:.2f}'][metric] for summary in summaries]
            bars = axis.bar(np.arange(len(methods)) + (index - 1) * 0.25, values, width=0.24,
                            label=f'R < {threshold:.2f}')
            axis.bar_label(bars, fmt='%.1f' if metric == 'first_capped' else '%.0f', fontsize=7)
        axis.set(xticks=range(len(methods)), xticklabels=labels, ylabel=ylabel,
                 ylim=(0, 880 if metric == 'first_capped' else 78))
        axis.legend(frameon=False)
        _sweep_finish_v3(fig, output, filename)
    fig, axes = _geometry_plt.subplots(1, 2, figsize=(13, 4.5))
    for method, label in zip(methods, labels):
        group = [row for row in rows if row['method'] == method]
        curves = np.asarray([row['risk'] for row in group], dtype=float)
        axes[0].plot(np.arange(801), curves.mean(axis=0), color=_sweep_COLORS[method], label=label)
        first = [uncertainty_first_step(row, 0.10) for row in group]
        fractions = [np.mean([step is not None and step <= action for step in first])
                     for action in range(801)]
        axes[1].plot(np.arange(801), fractions, color=_sweep_COLORS[method], label=label)
    axes[0].axhline(0.10, color='black', linestyle='--', linewidth=1, label='R = 0.10')
    axes[0].set(xlabel='Total actions', ylabel='Mean internal uncertainty R', ylim=(0, 1.02))
    axes[1].set(xlabel='Total actions', ylabel='Fraction ever reaching R < 0.10', ylim=(0, 1.02))
    axes[0].legend(fontsize=8, ncol=2, frameon=False)
    _sweep_finish_v3(fig, output, 'v5_uncertainty_trajectories.png')


def documented_validation(args):  # 固定说明文档的八方法、十种子、七比例和800步条件。
    checkpoint = args.checkpoint or Path(tempfile.gettempdir()) / 'v5_documented_threshold_rows'
    checkpoint = checkpoint.resolve()
    if checkpoint == ROOT.resolve() or ROOT.resolve() in checkpoint.parents:
        raise ValueError('Detailed checkpoints must remain outside the project')
    if args.profile is not None:
        raise ValueError('Documented validation fixes a separate profile for each method')
    tasks = [
        (DOCUMENTED_PROFILES[method], (seed, solid, method, 800, 1, seed == 10, 0))
        for seed in range(10, 20)
        for solid in range(1, 8)
        for method in _sweep_METHODS
    ]
    rows = run_batch(tasks, checkpoint, args.workers)
    expected = {(seed, solid, method) for seed in range(10, 20)
                for solid in range(1, 8) for method in _sweep_METHODS}
    assert len(rows) == 560 and {(row['seed'], row['solid_count'], row['method'])
                                for row in rows} == expected
    for row in rows:
        assert row['budget'] == 800 and row['v5_profile'] == DOCUMENTED_PROFILES[row['method']]
    summary = summarize(rows)
    (checkpoint.parent / (checkpoint.name + '_summary.json')).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    uncertainty_threshold_plots(args.output, rows)
    return rows


def markdown_table(headers, records):  # 定义函数：把记录转换为Markdown表格。
    return ('\n').join(
        ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |']
        + ['| ' + ' | '.join(map(str, record)) + ' |' for record in records]
    )


def audit_v5_batch(rows, args):  # 定义函数：使用当前工具排序规则审计完整批次。
    global _sweep_audit_switches  # 声明需临时替换并恢复的共享函数或类绑定，保持整合前的作用域效果。
    previous = _sweep_audit_switches
    try:
        _sweep_audit_switches = audit_tool_order
        _sweep_audit_batch(rows, args)  # 核对预算、条件唯一性与实验完整性。
    finally:  # 无论成功或异常都执行清理并恢复共享绑定。
        _sweep_audit_switches = previous


def efficiency_pipeline_description():  # 定义函数：返回当前扫掠装配IG的执行流程说明。
    return (
        '**本轮工具排序配置怎样经过同一个闭环。** `tool_first`沿用本节原有全域／局部位置调度、\n'
        '18个局部位置、已有扫掠姿态比较和`recovery`的96动作／9步触发条件；它没有扩大工作范围、\n'
        '改动接触几何或降低装配门限。变化首先发生在初始化：以本次公开库存的真实材料形状确定完整顺序，\n'
        '再在模板拟合时拒绝与已知公母角色相矛盾的解释。随后仍按接触与自由证据构造有限地图，\n'
        '由探索效用与原$8p+I_A$比较选出一个动作。失败后留在同一夹持阶段，继续通过观测更新位姿；\n'
        '只有成功才进入排序中的下一件。单次探索和单次装配均各计一个总动作，合计不超过800。\n'
        '\n'
        '**开发分支怎样减少重复探索。** `tool_surface`／`tool_depth`／`tool_aligned`另用`surface_candidate()`。\n'
        '先按实测簇检查是否已有成功装配位姿解释该曲面：若某已装配模板的平均绝对表面残差小于0.3 mm，\n'
        '该簇不再参与局部补采样；这只使用已确认的指令位姿与实测点，不读取真实对象ID。\n'
        '对其余簇，以点数$n_g$、中心11 mm邻域访问数$v_g$和在线估计计算优先级\n'
        '\n'
        '$$P_g=\\frac{40}{n_g+2}+\\frac{2}{\\sqrt{v_g+1}}+\n'
        '\\min(2,\\operatorname{tr}\\Sigma_{tt}+20\\Omega_g)+3\\,\\mathbf1[k_g=k_t].$$\n'
        '\n'
        '无匹配估计时去掉后两项。簇与在线轨迹中心距离须小于9 mm，多个估计取最低分者。\n'
        '若没有剩余簇，或当前件尚无此类估计且总动作序号为3的倍数，则执行公开全域覆盖；\n'
        '否则对最高优先簇生成原18个局部黄金角候选，仍用原IG、位姿收益、新颖度与扫掠分数挑选。\n'
        '这一分支的覆盖触发与原调度不同，并未把所有动作强制用于当前件，且可能被错误的在线身份估计影响。\n'
        '`tool_aligned`只在每三个局部位置中追加一个按在线对象旋转构造的姿态，再重算真实工具最低支撑点补偿；\n'
        '它没有读取场景真姿态。所有候选实际执行仍受连续碰撞和原安全旋转认证限制。\n'
        '\n'
        '**覆盖密度与姿态的独立改进。** `tool_grid2`在`tool_first`基础上将公开位置间距改为2 mm，\n'
        '$x=2,4,\\ldots,118$、$y=2,4,\\ldots,78$，共2301个候选位置；这改变候选集合，\n'
        '不扩大原120×80 mm工作范围，也不改变永久自由中心网格的2 mm分辨率。\n'
        '原覆盖入口读取`grid`，部分开发调度读取`search_grid`，代码同时更新两者，避免参数只改到未使用变量。\n'
        '覆盖时机、历史距离和已知簇11 mm邻域抑制均沿用原规则，并非在800动作内穷举2301个位置。\n'
        '`tool_neutral`沿用4 mm位置，仅在实际生成覆盖候选且总动作序号为6的倍数时，\n'
        '把该候选改为当前工具中性姿态（圆锥公头仍尖端向下），重算支撑点和扫掠指标；\n'
        '其他动作不变。`tool_grid2_neutral`同时启用两项，仍只生成一个最终探索候选与装配效用比较。\n'
        '这些动作不会换夹持件，失败不能触发换件，也不新增免费物理读数。三配置的完整开发与正式结果分开列示。\n'
        '\n'
        '**轴向深度分支的精确限制。** `tool_depth`和`tool_aligned`仅在当前夹持圆柱且已成功完成七件，\n'
        '当前轨迹至少12个实测点时，才调用`terminal_hypotheses()`。沿拟合圆柱轴而非固定世界Z轴平移\n'
        '$\\{0,\\pm1.5,\\pm3,\\pm4.5,\\pm6,\\pm7.5\\}$ mm，保留接触均方残差加4倍自由不等式均方残差\n'
        '不大于本组最小值加0.025的候选，并限制中心在公开范围内。权重为残差除0.01的负指数；\n'
        '每条已失败螺旋若会命中某假设，该假设对数权重减6。候选装配概率由这些离散假设求和，再跨地图混合，\n'
        '二值信息仍按成功／失败熵差计算。每个被实际选中的假设都消耗一次正常装配动作与原3 mm螺旋，\n'
        '不能在一次动作内免费穷举深度。工具排序可能使圆柱早于最后一件完成，此时该分支不会启用；\n'
        '它也没有额外估计倾角，不能据配置名称声称解决了所有轴向和姿态歧义。\n'
        '\n'
        '**独立中性覆盖记忆与非末件圆柱深度。** `tool_independent`在`tool_grid2`基础上，\n'
        '每当总动作序号为3的倍数，直接生成当前工具的中性覆盖候选，不以原始簇数不足8为前提。\n'
        '覆盖距离只参考历史中实际执行并标记`independent_coverage`的动作，其他倾斜姿态与装配访问\n'
        '不替代中性进入试验；实测簇11 mm邻域距离乘0.05，仍按最远点选择。它是单独的几何进入覆盖\n'
        '调度，不声称对全栅格计算IG。候选仍与全部装配候选作同一步效用仲裁，落选候选被撤回，\n'
        '不消耗动作、不产生观测，也不留下访问记录。其他时钟完全沿用原调度与恢复规则。\n'
        '\n'
        '`tool_independent_depth`在该方案上另启用`cylinder_depth`；`tool_neutral_depth`则在\n'
        '`tool_grid2_neutral`上启用同一深度机制。新标志只去掉“已成功七件”的前提，保留当前件必须是\n'
        '圆柱、至少12实测点、原轴向偏移集合、实测残差筛选、失败路径降权与逐动作装配成本。\n'
        '这修正了工具排序后圆柱提前出现、原末件深度分支根本不触发的问题；没有扩大螺旋或放宽容差。\n'
        '其他形状仍使用原位姿候选和概率表示；此改进不等于已经解决所有对象的姿态多解。\n'
    )


def cylinder_candidate_description():  # 定义函数：返回圆柱深度候选的构造说明。
    return (
        '**圆柱轴向候选的单独分支。** `cylinder_depth=True`时，当前圆柱及其至少12点的有效轨迹\n'
        '可在任意库存阶段启用步骤4.7的轴向假设；旧`terminal_depth=True`仍要求已完成七件。\n'
        '偏移沿拟合轴，保留接触和自由残差容许的多解，既不把已确认的侧壁误当作唯一深度，也不读取真值深度。\n'
        '扩展候选与原候选的中心差小于0.2 mm且方向差小于0.5°时去重；与任一已失败圆柱名义位姿满足同样\n'
        '邻近条件时，不再由此扩展分支重复加入。这不同于原候选按最近64条失败及新增3点判断重试的规则；\n'
        '原候选入口仍保留自身规则。每个入选深度必须独立执行原有有界螺旋并接受二值反馈。'
    )


def cylinder_probability_description():  # 定义函数：返回圆柱装配候选概率的计算说明。
    return (
        '**圆柱轴向分支怎样替换装配概率。** 当`terminal_hypotheses()`实际返回候选时，\n'
        '以实测接触与自由残差、全部历史失败前缀构造归一化深度质量$\\omega_{mr}$，令\n'
        '\n'
        '$$p_m^{axis}(a)=\\sum_r\\omega_{mr}\\,\\mathbf1[\\operatorname{spiral\\_hit}(a,\\xi_{mr})\\ne\\varnothing].$$\n'
        '\n'
        '仅对能够产生有效轴向假设的地图重新归一化地图权重，再计算$p(a)$与原成功／失败地图互信息。\n'
        '此分支没有围绕各深度再做13点积分，也不额外乘原$\\gamma_m$点数／代价因子；至少12点与\n'
        '残差筛选是其入口约束。若没有地图满足条件，则保留父类原预测。它是针对侧壁轴向歧义的离散\n'
        '工程近似，权重并未校准为真实成功频率；效用仍为$8p+I_A$，不强制某个深度一定被执行。\n'
        '其他模板仍使用相应原配置的概率表示，不能把圆柱的结果泛化成全部形状的多模态推断。'
    )


def translation_guard_description():  # 定义函数：返回初始接触平移安全保护说明。
    return (
        '**近接触起点的平移认证修正。** 旧`translation_prefix()`在进入时间小于$-10^{-8}$、\n'
        '起点交叠不超过原接触容差时直接跳过该凸片对。这不区分离开接触与继续向内；实际复现中，\n'
        '种子14、凸体数7的球圆锥公头起点交叠仅约$10^{-10}$ mm，仍因此进入约0.001709 mm。\n'
        '原代码的最终穿透审计正确拒绝了该动作，不能增大容差使其通过。\n'
        '\n'
        'v5的`certified_translation_prefix()`保留原连续SAT确定的前缀$\\lambda$，仅对上述被跳过的\n'
        '近接触对补充整段认证。取双方全部面法向和棱边叉积并单位化，每轴的两个交叠端点差都可写为\n'
        '$g_i(t)=a_i+b_it$，单位mm，$0\\le t\\le\\lambda$。穿透超过原\n'
        '$\\epsilon=2\\times10^{-7}$ mm，要求全部$g_i(t)>\\epsilon$在同一时刻成立。\n'
        '分别对正、负斜率求这些线性不等式的时间交集；若某不增大的间隔已不超过$\\epsilon$，\n'
        '该轴直接证明整个平移不可能超过容差。若最终严格交集非空，控制器停在本段起点，\n'
        '并将`translation_guard_blocks`加一；否则保留原前缀。它认证整段而不是只看终点，\n'
        '允许原有合法退让与切向移动，不把可能穿透的中间段写为自由空间。\n'
        '\n'
        '修正只在模拟执行／碰撞层读取真实材料凸分解，策略仍只接收原实测点、停止反馈和已认证自由证据，\n'
        '未增加真值位姿输入或免费观测，也没有改变工具、工作范围、旋转角、螺旋半径及装配门限。\n'
        '本次v5运行启用该认证，`v4_reference`保留冻结执行用于旧版等价对照；之前批次仍按各自真实\n'
        '数值指纹列示，不能借用修正前结果冒充修正后的70条件成绩。'
    )


def result_table(rows):  # 定义函数：生成八种方法的汇总结果表。
    records = []
    for method in _sweep_METHODS:
        group = [row for row in rows if row['method'] == method]
        if not group:
            continue
        records.append(
            [
                method,
                len(group),
                sum((row['assembly_complete'] for row in group)),
                sum((row['final_complete'] for row in group)),
                f"{np.mean([row['completion'] or 801 for row in group]):.3f}",
                f"{np.mean([row['first'] or 801 for row in group]):.3f}",
                f"{np.mean([row['assembled_count'] for row in group]):.3f}",
                f"{np.mean([row['exploration_steps'] for row in group]):.1f}",
                f"{np.mean([row['total_touch_queries'] for row in group]):.1f}",
            ]
        )
    return markdown_table(
        [
            '方法',
            '条件数',
            '八件装配',
            '末步MAP全定位',
            '完成截断步数',
            '首次MAP截断步数',
            '末步装配件数',
            '普通探索动作',
            '触觉读数',
        ],
        records,
    )


def report_v5(  # 定义函数：在保持既定章节结构的条件下生成报告。
    document,
    output,
    rows=None,
    reference=None,
    development=None,
    profile=None,
    reference_provenance=None,
    selection_metadata=None,
    prior_formal=None,
):
    (
        "Preserve the current v4 document's heading hierarchy and section order.\n"
        '\n'
        'No stale v4 outcome is copied into a v5 results section: a draft explicitly says\n'
        'pending; formal tables and inferences require the complete audited design.\n'
    )
    profile = profile or SELECTED_PROFILE
    if rows is not None:
        if isinstance(profile, str):
            profile = {method: profile for method in TASK_METHODS}
        from types import SimpleNamespace  # 导入SimpleNamespace，供本文件直接使用。

        audit_v5_batch(  # 使用当前工具排序规则审计完整批次。
            rows,
            SimpleNamespace(
                seeds=10,
                seed_start=10,
                solid_counts=list(range(1, 8)),
                methods=_sweep_METHODS,
                start_tool=1,
            ),
        )
        if any((row['budget'] != 800 for row in rows)):
            raise ValueError('Formal report requires the unchanged 800-action budget')
    original = _REFIT_REPORT_TEMPLATE
    headings = list(re.finditer('^#{2,4} .+$', original, re.M))
    sections = [
        (
            match.group(),
            original[
                match.end() : headings[index + 1].start() if index + 1 < len(headings) else len(original)
            ].strip(),
        )
        for (index, match) in enumerate(headings)
    ]
    pending = '正式实验尚未全部完成；本节不引用旧版数值作为v5结果，结论待完整560条件和140项v4配对对照核验后填写。'
    first_paragraph = (
        'v5在v4冻结refit后端上增加装配过程的实测几何观测。装配成功／失败仍由原有限螺旋容差接口确认；新增接触和自由证据来自安全接近到首次碰撞的物理查询，两者不会混写。原八方法主表保持种子10—19、七种凹凸比例、每方法7'
        '0次、每次最多800步，沿用旧固定顺序。本轮工具选择复验按公开库存几何预排顺序，阶段内仍固定工具、公母，成功才换件；场景、工具实体、种子、比例、800步预算、1 mm／5°容差和3 '
        'mm螺旋半径均不变。旧版源码、说明和图表只读保留，历史结果与本轮结果分开列示。'
    )
    sensor_description = (
        'v5的`assembly_observations()`在已执行螺旋前缀上，按索引等距选取最多1或4个位置。选点只读取机器人自身的`spiral_path`，不读取目标真实中心、姿态或身份。每个位置保持名义旋转，将下降命'
        '令终点设为z=−12 mm，从其上方70 mm开始，使用现有连续SAT首次碰撞停止；再沿原已认证无碰撞前缀反向退出，随后在板上安全高度转移到下一个起点。扫掠装配IG在停止附近继续使用原balanced旋转：16°、4分支'
        '、0.35 mm退让；非扫掠装配IG不新增旋转。每次物理读数最多3个特征点；同一宏动作可以合并多个读数。路径材料内部的2 mm网格中心经0.03 '
        'mm内缩后记为自由，母头只计真实壳体材料。容差螺旋本身仍没有连续插入力、摩擦或侧向碰撞模型，不能将其轨迹直接写成自由空间。'
    )
    fusion_description = (
        '`execute_observed()`把新增公开观测放入`GeometryBelief.pending_assembly`。原执行循环先接受二值反馈，再调用`GeometryBelief.update()`：合并真实接'
        '触点，收集各次物理停止／微动作的材料样本，对本次扫掠中心去重取并集，并启用实测自由约束后端。两种装配IG都这样融合装配自由证据；非扫掠版的普通探索动作仍不采连续扫掠。随后复用v4周期重拟合、动态分簇、八模板联合残差、一对'
        '一库存指派、六张有限地图和反馈条件化。不会以平均停止位姿生成虚假工具材料样本。新增端点材料样本在v4恢复调用前已可见；新增接触和永久自由网格在父更新中吸收。一次装配宏动作仍只推进一次高层时钟，不为每次内部采样重复递增`b'
        'elief.steps`。'
    )
    new_loop = (
        '```text\n'
        '初始化原场景、八种工具与v4 refit信念；旧对照用原顺序，tool_*按公开库存几何排序\n'
        'for step in 0..799:\n'
        '    生成原探索候选；开发focus配置可优先观测当前件\n'
        '    生成当前件的装配候选，固定原3 mm有限螺旋\n'
        '    计算UE和8p+二值MI；gain配置另加明确标记的几何收益代理\n'
        '    严格比较两者，记录一个最终动作，高层时钟仅加1\n'
        '    若探索：执行原连续下降，扫掠版执行原balanced微动作\n'
        '    若装配：原容差接口给二值反馈并记录已执行螺旋前缀\n'
        '            从自身前缀选择有限位置，安全下降／退出并采集真实几何\n'
        '            接受二值反馈，成功后切换下一库存件\n'
        '    合并实测接触、各端点材料样本与实际扫掠自由中心\n'
        '    执行v4周期重拟合、八模板拟合、库存指派、反馈条件化\n'
        '    策略外用真值记录MAP定位，不向在线策略泄露真值\n'
        '    八件全部成功则停止实际执行，否则继续至800步\n'
        '```\n'
    )
    config_text = markdown_table(
        [
            '开发配置',
            '装配观测位置上限',
            '当前件定向探索',
            '几何收益权重',
            '全域姿态轮换',
            '装配位姿候选',
            '启用前阶段动作数',
        ],
        [
            [
                name,
                config['sensors'],
                str(config['focus']),
                config['assembly_gain'],
                str(config.get('discovery', False)),
                config.get('modes', '原13点局部协方差积分'),
                config.get('mode_after', 0),
            ]
            for (name, config) in PROFILES.items()
        ],
    )
    for index, (heading, body) in enumerate(sections):
        number = re.match('^#+ (\\d+(?:\\.\\d+)*)\\.', heading)
        number = number.group(1) if number else None
        if number == '1':
            body = first_paragraph + (
                '\n'
                '\n'
                '唯一新入口为`simulate_assembly_3d_v5.py`，几何、扫掠与重拟合实现均直接定义在本文件中。'
            )
        elif number == '3':
            body += '\n' '\n' '所有回放固定展示种子10，不按成绩挑选；总体表覆盖种子10—19。'
            body += (
                '\n'
                '\n'
                'v5装配帧沿用原容差宏动作的终止指令位姿和螺旋前缀，新增点为该宏动作内真实传感器读数的合并。回放没有逐一展开内部安全下降、退出和旋转采样位姿，因此它不是连续插入运动或受力过程的回放；这些内部观测的真实几何与成本由独立审计'
                '和第7.1节统计核验。'
            )
        elif number == '4':
            body = first_paragraph + ('\n' '\n') + sensor_description + ('\n' '\n') + fusion_description
            if rows and isinstance(profile, dict):
                body += (
                    '\n'
                    '\n'
                    '上一轮固定顺序正式主表采用以下分支，阅读步骤4.11—4.12时据此区分；本轮工具排序配置在第5.3节单列：\n'
                    '\n'
                ) + markdown_table(
                    ['方法', '冻结配置', '装配位姿表示', '阶段启用时钟', '全域姿态轮换'],
                    [
                        [
                            method,
                            name,
                            PROFILES[name].get('modes', '原13点协方差积分'),
                            PROFILES[name].get('mode_after', 0),
                            PROFILES[name].get('discovery', False),
                        ]
                        for (method, name) in profile.items()
                    ],
                )
        elif number == '4.1':
            body = body.replace(
                'IG-A 不启用永久 $F_t$，但仍有 $Q_t$，因此它同样使用停止位姿的工具材料空闲约束。',
                'v5的IG-A在第一次装配几何观测后也保留装配路径的永久自由集合；其普通探索仍只加入端点空闲样本。',
            )
            body = body.replace('固定库存顺序为', '旧固定顺序对照的库存顺序为')
            body += ('\n' '\n') + tool_selection_description()
        elif number == '4.2':
            body += (
                '\n'
                '\n'
                'v5变化：装配物理查询的端点材料样本已在恢复前并入Q；接触点和新自由中心随后由父更新吸收。'
            )
        elif number == '4.3':
            paragraphs = body.split(('\n' '\n'))
            paragraphs[0] = (
                '本步骤同时吸收探索与装配的实测几何；装配二值容差反馈与物理传感器观测分开记录。'
                + fusion_description
            )
            body = (
                ('\n' '\n')
                .join(paragraphs)
                .replace('IG-A-S 的永久网格', '两种装配IG共享尺寸相同的永久网格')
            )
        elif number == '4.7':
            body += (
                '\n'
                '\n'
                'v5的focus开发配置保留缺少八簇时每三步一次的全域发现。局部分支若存在当前件的在线匹配轨迹，围绕其最低代价解释生成同样18个黄金角位置；没有匹配轨迹则回退原调度。该变化使用在线匹配，不使用真值对象位置。未启用focu'
                's时局部探索保持原调度。'
            )
            body += (
                '\n'
                '\n'
                'sense1_discovery额外只改变全域动作的工具姿态：覆盖位置、发现调度和局部18候选保持原样，按总动作序号轮换已有倾角族，并以黄金角推进公开偏航。每次重新补偿实际工具支撑点；当前夹持件不变，不增加普通探索读数。'
                '此方案针对未发现对象，区别于只在错误装配候选附近重复观测。'
            )
            body += (
                '\n'
                '\n'
                'sense1_recovery进一步限制姿态变化：当前库存阶段已执行至少96个动作，且总动作序号为9的倍数，并且原调度本身选择全域发现时才轮换。前96步及其他动作仍使用原姿态候选规则。该触发只读取实际动作历史，不读取评价'
                '真值，也不为落选的探索候选提前递增阶段时钟。其目的是检验间歇补充方向能否缓解持续轮换对早期有效拟合的干扰；效果由完整开发结果判断。'
            )
            body += ('\n' '\n') + efficiency_pipeline_description()
        elif number == '4.13':
            body = body.replace('装配环境只反馈', '装配的容差确认子接口反馈')
            body += (
                '\n'
                '\n'
                'v5的sense4_gain开发配置另加入0.5倍的有界几何收益代理，使用在线地图预测的MI和位姿收益，以`geometry_information`单独记录；`binary_mi`继续只表示二值信息。其他配置仍用8p+'
                'IA。该代理不是严格的装配全路径联合互信息，不能将两者混为一个校准概率。'
            )
        elif number == '4.11':
            body += (
                '\n'
                '\n'
                'v5进一步测试`depth`／`pose`多位姿配置。原单一拟合并不保证深度和小倾角已唯一确定；\n'
                '`pose_modes(item)`从同一在线拟合构造深度偏移$\\Delta z\\in\\{-4,-2,-1,0,1,2,4\\}$ mm，\n'
                '`pose`另加绕世界X或Y轴的$\\pm0.16$ rad相对旋转。每个假设使用该簇全部保留接触点$P_g$及\n'
                '13 mm邻域、正确板面半空间的实测自由池$Q_g$计算\n'
                '\n'
                '$$C(\\xi)=|P_g|^{-1}\\sum_{p\\in P_g}f_k(p;\\xi)^2+\n'
                '4|Q_g|^{-1}\\sum_{q\\in Q_g}[v_{male}(q;\\xi)]^2.$$\n'
                '\n'
                '没有自由点时省略第二项，凸体$v=\\max(-f,0)$，凹孔$v=\\max(f,0)$。\n'
                '仅保留$C\\le\\min C+0.04$的候选；基础质量正比于$\\exp(-C/0.01)$。\n'
                '每条与假设预测成功相矛盾的真实失败前缀使质量再乘$\\exp(-4)$，最后归一化。\n'
                '证据、名义位姿或配置变化会重新评分；失败权重每次重新条件化。只缓存最近24组几何计算。\n'
                '这组离散偏移是工程搜索尺度，不是新放宽的装配容差，也不使用场景生成器的实际高度。\n'
                '候选仍满足至少5点、当前库存公母匹配、原重复失败抑制及位姿去重规则。\n'
                '每个获选偏移单独消耗一个原有高层动作，并执行相同3 mm螺旋；没有一次覆盖多个深度的免费动作。\n'
                '它只扩展装配的位姿候选和概率预测，探索预测、六张库存地图、原拟合器和MAP评价保持原后端。'
            )
            body += (
                '\n'
                '\n'
                '`depth_discovery`／`pose_discovery`把上述候选与全域姿态轮换组合，检验发现与局部装配是否为独立瓶颈。`pose_stalled`则保留原13点积分直到当前库存阶段已执行48个动作，之后才使'
                '用多位姿；换件后时钟重新计算。它检验过早离散化局部不确定性是否导致无效尝试，仍由同一个探索／装配效用仲裁决定动作，不强制插入装配尝试。'
            )
            body += ('\n' '\n') + cylinder_candidate_description()
        elif number == '4.12':
            body += (
                '\n'
                '\n'
                '上述13点协方差积分适用于未启用`modes`的配置。`depth`／`pose`开发分支改为对步骤4.11的\n'
                '有限位姿集合直接积分$\\widehat p_m(a)=r_m\\sum_h w_{mh}\\mathbf1[\\mathrm{spiral\\_hit}(a,\\xi_{mh})]$，\n'
                '其中$r_m=\\min(1,n_m/12)\\exp[-\\min(10,c_m/0.1)]$仍沿用原可靠度折减。\n'
                '这里没有在每个离散位姿周围再叠加13点局部积分；它是替换式多位姿近似，不能解释为严格贝叶斯改进。\n'
                '随后继续按六张地图权重平均并计算原地图与二值反馈的互信息，效用仍为$8p+I_A$。\n'
                '因此这是候选生成与装配概率表示的联合消融，不能将效果全部归因于增加接触或自由证据。'
            )
            body += ('\n' '\n') + cylinder_probability_description()
        elif number == '4.15':
            heading = heading.replace(
                '将二值反馈返回同一地图后端', '将二值反馈与实测几何返回同一地图后端'
            )
            body = (
                sensor_description
                + ('\n' '\n')
                + fusion_description
                + (
                    '\n'
                    '\n'
                    '成功仍仅保存满足原容差的实际终止指令位姿和容差尺度协方差，不保存目标真值；失败保存整条失败前缀。新增接触和自由证据参与同一个环境模板匹配流程。所有已装配物体仍留在碰撞场景中，换件规则保持不变。'
                )
            )
        elif number == '4.14':
            body += ('\n' '\n') + translation_guard_description()
        elif number == '4.17':
            body += (
                '\n'
                '\n'
                'v5另报告装配传感器下降次数、旋转读数、累计旋转角、额外安全往返平移以及新增接触／自由中心。高层步数下降只证明本宏动作预算下的效率，不自动证明同触觉读数或同运动时间下的效率。'
            )
        elif number == '4.18':
            body = new_loop + ('\n') + fusion_description
        elif number == '5':
            body = first_paragraph + ('\n' '\n') + result_table(rows) if rows else pending
            if rows:
                body += (
                    '\n'
                    '\n'
                    '未完成统一计801；表中普通探索动作不含装配内部物理读数，触觉读数包含两者的旋转重接触。'
                )
                body += (
                    '\n'
                    '\n'
                    '![八方法装配进度](results_v5/assembly_progress.png)\n'
                    '\n'
                    '![定位结果](results_v5/overall_comparison.png)'
                )
        elif number == '5.1':
            body = _sweep_swept_analysis(rows, 800) if rows else pending
            body += (
                '\n'
                '\n'
                '两种装配IG均新增装配几何通道，且各自配置由独立开发集选择；此处评价完整策略组合，不单独隔离自由空间表示的因果贡献。'
            )
        elif number == '5.2':
            body = (
                '独立开发使用种子30、31，凸体数1、4、7；每配置每方法6条件，每次完整800步上限。正式种子10—19不参与开发选择。主要选择目标为不减少全装配和末步全定位次数的条件下，降低完成截断步数。“大幅降低”的目标按相对v4'
                '至少20%报告，实际结果达不到时明确说明，不改容差或删除失败种子。\n'
                '\n'
            ) + config_text
            if development:
                body += f"\n\n完整开发合计{sum((entry['runs'] for entry in development))}次，覆盖{len({entry['profile'] for entry in development})}种配置；它们单列用于方案比较，不计入八方法560项正式主表。"
                body += ('\n' '\n') + markdown_table(
                    ['配置', '方法', '次数', '全装配', '全定位', '完成截断步数', '首次定位截断步数'],
                    [
                        [
                            entry['profile'],
                            entry['method'],
                            entry['runs'],
                            entry['assembled'],
                            entry['localized'],
                            f"{entry['completion_capped']:.3f}",
                            f"{entry['first_capped']:.3f}",
                        ]
                        for entry in development
                    ],
                )
                if isinstance(profile, dict):
                    body += ('\n' '\n' '正式冻结配置：\n' '\n') + markdown_table(
                        ['方法', '开发选定配置'], list(profile.items())
                    )
                    body += (
                        '\n'
                        '\n'
                        '两种装配IG分别选择配置：每种方法先要求全装配及末步全定位次数均不低于其开发参考，再最小化本方法完成截断均值；相同时优先减少内部传感器读数。最初考虑共享配置，但开发发现普通版的全域发现瓶颈与扫掠版已有姿态候选不同，因此首'
                        '轮在启动改进方法的正式条件前改为分别选择。开发筛选符合条件不代表正式结果必然达到目标，正式效果以第5.3节为准。'
                    )
                body += (
                    '\n'
                    '\n'
                    '后续depth／pose配置是在检查首轮正式失败现象后提出，仍仅以种子30、31的开发结果选择参数；但种子10—19已被检查，若以它们验证后续新方案，只能视为自适应开发后的探索性配对比较，不能再宣称是完全未见测试集。最终'
                    '没有新多位姿配置入选时，只保留原冻结配置的首轮正式结果。第5.3节的区间与p值只描述当前配置，Holm校正没有覆盖整个自适应研发过程。不追加新正式种子、不筛掉失败条件，八方法主表始终各70次。'
                )
                body += (
                    '\n'
                    '\n'
                    '这些消融同时检验三个不同问题：增加装配观测次数是否提供更多有效约束，全域姿态变化能否帮助发现当前件，以及单一局部位姿能否充分表示深度／倾斜歧义。观测数量和候选数量增多都不保证改善；直接多位姿近似可能丢失原局部协方差的保守'
                    '性，使稀疏或错误拟合得到过高成功预测，反而增加失败尝试。组合与延迟方案就是针对这些风险的消融。开发表中的失败配置保留，不因局部成功例子而省略。'
                )
                body += '\n' '\n' '![独立开发比较](results_v5/v5_development_profiles.png)'
            else:
                body += '\n' '\n' '开发批次正在运行，尚未冻结正式配置。'
        elif number == '5.3':
            heading = heading.replace('与v3', '与v4')
            body = pending
            if rows and reference:
                stats = [
                    record
                    for method in TASK_METHODS
                    for record in _refit_paired_statistics(rows, reference, method)
                ]
                main = [
                    record
                    for record in stats
                    if record['metric'] in ['completion', 'assembly_complete', 'final_complete']
                ]
                maximum = 0.0
                for rank, record in enumerate(sorted(main, key=lambda entry: entry['p'])):
                    maximum = max(maximum, min(1.0, (len(main) - rank) * record['p']))
                    record['p_holm'] = maximum
                body = (
                    '两种v4装配IG各70次配对复验，共140次，不混入主表560条件。以10个布局种子为独立单位，先平均七比例，再做1024种精确符号翻转；两方法×完成截断步数、全装配率、末步全定位率共六项主要检验做Holm校正。\n'
                    '\n'
                )
                if reference_provenance and reference_provenance.get('unchanged_selection'):
                    body += (
                        '最终156项开发没有改变首轮冻结配置；本节复用首轮完整140条件，不是第二次独立重复试验，代码等价核对与复用指纹见第8节。\n'
                        '\n'
                    )
                body += markdown_table(
                    ['方法', '指标', 'v5−v4', '95%布局bootstrap区间', '精确p', 'Holm p'],
                    [
                        [
                            entry['method'],
                            entry['metric'],
                            f"{entry['difference']:+.4f}",
                            f"[{entry['low']:+.4f}, {entry['high']:+.4f}]",
                            f"{entry['p']:.4f}",
                            f"{entry['p_holm']:.4f}" if 'p_holm' in entry else '探索性',
                        ]
                        for entry in stats
                    ],
                )
                for method in TASK_METHODS:
                    (new, old) = (
                        [row for row in dataset if row['method'] == method]
                        for dataset in [rows, reference]
                    )
                    (a, b) = (
                        np.mean([row['completion'] or 801 for row in dataset]) for dataset in [new, old]
                    )
                    body += f"\n\n`{method}`：完成截断步数{b:.3f}→{a:.3f}（{(a / b - 1) * 100:+.2f}%）；全装配{sum((row['assembly_complete'] for row in old))}→{sum((row['assembly_complete'] for row in new))}；末步全定位{sum((row['final_complete'] for row in old))}→{sum((row['final_complete'] for row in new))}。"
                    preserved = all(
                        (
                            sum((row[key] for row in new)) >= sum((row[key] for row in old))
                            for key in ['assembly_complete', 'final_complete']
                        )
                    )
                    body += (
                        ' 宏动作步数相对降幅达到20%目标。'
                        if a <= 0.8 * b
                        else ' 宏动作步数相对降幅未达到20%目标。'
                    )
                    body += (
                        ' 两项成功次数均保持或增加。'
                        if preserved
                        else ' 至少一项成功次数降低，未满足成功次数保持要求。'
                    )
                    (q_new, q_old) = (
                        np.mean([row['total_touch_queries'] for row in dataset])
                        for dataset in [new, old]
                    )
                    body += f' 全部实际触觉读数均值{q_old:.2f}→{q_new:.2f}；需与宏动作步数共同判断代价。'
                body += '\n' '\n' '![v5与v4配对复验](results_v5/v5_against_v4.png)'
                body += '\n' '\n' '![前七件与末件阶段分解](results_v5/v5_stage_decomposition.png)'
                if prior_formal:
                    body += (
                        '\n' '\n' '为避免只呈现后续较优结果，保留首轮已完成的140次装配IG比较：\n' '\n'
                    ) + markdown_table(
                        [
                            '方法',
                            'v4完成截断步数',
                            '首轮v5完成截断步数',
                            'v4/首轮全装配',
                            'v4/首轮全定位',
                        ],
                        [
                            [
                                entry['method'],
                                f"{entry['reference_completion']:.3f}",
                                f"{entry['new_completion']:.3f}",
                                f"{entry['reference_assembly']}/{entry['new_assembly']}",
                                f"{entry['reference_map']}/{entry['new_map']}",
                            ]
                            for entry in prior_formal
                        ],
                    )
                    body += (
                        '\n'
                        '\n'
                        '首轮扫掠版前七件完成时钟（不足七件计801）476.657→443.814，最后一件额外时钟33.800→59.443；两者相加恰为完成截断均值。这是全部70条件的阶段分解，不是只统计成功试验。末件圆柱的高度和部分倾斜歧'
                        '义，促成了后续多位姿方案；不能据此反推其一定有效。首轮结果不并入最终560主表。'
                    )
        elif number == '6':
            body = '七种比例分别汇总，正式条件与v4完全一致。' if rows else pending
        elif heading.startswith('### 孔:凸'):
            solid = int(heading.split('=')[1].strip().split(':')[1])
            body = (
                result_table([row for row in rows if row['solid_count'] == solid]) if rows else pending
            )
            if rows:
                folder = f'results_v5/holes_{8 - solid}_solids_{solid}'
                body += ('\n' '\n') + f'![该比例装配进度]({folder}/assembly_progress.png)'
                body += ('\n' '\n') + ' · '.join(
                    (f'[{method}回放]({folder}/exploration_{method}.gif)' for method in _sweep_METHODS)
                )
        elif number == '7':
            body = pending
            if rows:
                body = f"全部执行的最大交叠{max((row['max_penetration'] for row in rows)):.3e} mm，最大边界残差{max((row['max_boundary_residual'] for row in rows)):.3e} mm。新增装配观测由相同连续碰撞后端取得；装配容差确认仍是理想宏动作，不宣称完整插入力学。"
                records = []
                for method in _sweep_METHODS:
                    group = [row for row in rows if row['method'] == method]
                    errors = [error for row in group for error in row['errors'] if not error['correct']]
                    records.append(
                        [
                            method,
                            len(errors),
                            sum((error['observed'] < 5 for error in errors)),
                            sum((not error['assembled'] for row in group for error in row['errors'])),
                        ]
                    )
                body += ('\n' '\n') + markdown_table(
                    ['方法', '未正确定位对象', '其中不足5点', '未装配对象'], records
                )
        elif number == '7.1':
            body = '所有装配物理接近／退出及新增读数单独计费；宏动作步数与实际传感器／运动成本是不同指标。原螺旋内部容差检查不作为XYZ触觉读数，新增真实传感器读数另计，避免混淆。'
            if rows:
                records = []
                for method in _sweep_METHODS:
                    group = [row for row in rows if row['method'] == method]
                    records.append(
                        [method]
                        + [
                            f'{np.mean([row[key] for row in group]):.2f}'
                            for key in [
                                'assembly_sensor_queries',
                                'assembly_rotation_queries',
                                'assembly_sensing_distance',
                                'assembly_new_contacts',
                                'assembly_new_free',
                                'total_touch_queries',
                                'mean_step_seconds',
                            ]
                        ]
                    )
                body += ('\n' '\n') + markdown_table(
                    [
                        '方法',
                        '装配下降/运行',
                        '装配旋转读数',
                        '新增往返平移/mm',
                        '保留接触净增加',
                        '新增自由中心',
                        '全部触觉读数',
                        '秒/高层动作',
                    ],
                    records,
                )
                body += ('\n' '\n') + markdown_table(
                    [
                        '方法',
                        '装配微动作平移/mm',
                        '装配累计旋转/rad',
                        '装配旋转安全检查',
                        '全部累计旋转/rad',
                    ],
                    [
                        [method]
                        + [
                            f"{np.mean([row[key] for row in rows if row['method'] == method]):.2f}"
                            for key in [
                                'assembly_rotation_translation',
                                'assembly_rotation_radians',
                                'assembly_rotation_checks',
                                'total_rotation_radians',
                            ]
                        ]
                        for method in TASK_METHODS
                    ],
                )
                body += (
                    '\n'
                    '\n'
                    '保留接触净增加为各次装配更新后点集长度增量的非负部分之和；原2000点上限不变，发生裁减时它不等于全部新测坐标数。新增自由中心由永久布尔集合差计数，不受18000个拟合样本上限影响。新增往返平移与装配微动作平移分开列出；'
                    '两者之和才是这两类新增物理平移成本。'
                )
                body += (
                    '\n'
                    '\n'
                    '秒/高层动作是并行批次中的壁钟记录，受同时运行任务的负载影响，不能作为独立计算性能基准。'
                )
                body += '\n' '\n' '![装配实测几何证据与查询量](results_v5/v5_assembly_evidence.png)'
        elif number == '7.2':
            body = pending
            if rows:
                body = markdown_table(
                    ['方法', '重拟合簇/模板次数', '替换次数'],
                    [
                        [
                            method,
                            sum((row['refit_count'] for row in rows if row['method'] == method)),
                            sum((row['refit_changes'] for row in rows if row['method'] == method)),
                        ]
                        for method in TASK_METHODS
                    ],
                )
                body += ('\n' '\n') + markdown_table(
                    ['方法', '多位姿残差评估总次数'],
                    [
                        [
                            method,
                            sum(
                                (
                                    row.get('pose_mode_evaluations', 0)
                                    for row in rows
                                    if row['method'] == method
                                )
                            ),
                        ]
                        for method in TASK_METHODS
                    ],
                )
        elif number == '8':
            body = (
                '唯一新入口为`simulate_assembly_3d_v5.py`。原版、v2、v3、v4源码、文档与结果均只读保留。\n'
                '\n'
                '```bash\n'
                'python -B simulate_assembly_3d_v5.py --self-test\n'
                'python -B simulate_assembly_3d_v5.py --mode development --workers 32\n'
                'python -B simulate_assembly_3d_v5.py --mode reference --workers 28\n'
                'python -B simulate_assembly_3d_v5.py --mode formal --workers 32 --development-summary '
                '/tmp/v5_development_rows_summary.json\n'
                '```\n'
                '\n'
                'reference运行原v4八方法；formal复用其中420个完全不变的基线条件，只新增两种装配IG的140个条件。\n'
                '正式主表依旧560次，另有140个v4装配IG配对参考；不是把参考加入主表增加样本数。\n'
                '正式入口根据完整开发汇总分别选择两方法配置，并在首个正式条件启动前写入临时选择锁；后续续跑拒绝更换开发汇总或选择。\n'
                '可用`--profile`核验两者是否都选中了同一指定配置，若与固定筛选结果冲突则拒绝运行。\n'
                '检查点仅在操作系统临时目录，带数值源码指纹；结果目录只保存PNG/GIF，不保存逐步日志和大体量点云。\n'
                '输出完成且完整性和图片核验通过后，才清除临时详细数据。统计结果必须来自完整条件笛卡尔积。\n'
            )
            body += (
                ('\n' '\n' '数值版本指纹（数值源码前缀与v4、v3、原几何模块的SHA-256）为`')
                + fingerprint()
                + '`。历史v4参考可通过`--reference-checkpoint`与`--reference-certificate`导入：必须逐项核验历史源码证书、所有未改依赖及参考条件；只允许迁移关闭新增功能的v4参考，不迁移旧数值版本的改进方法结果。'
            )
            if reference_provenance:
                body += f"\n\n本次参考续跑复用了{reference_provenance['conditions']}个已完成条件，其历史数值指纹为`{reference_provenance['old_source']}`；其余参考条件重新运行。原v4、v3及几何模块的完整字节一致，关闭新增功能的配置一致。完整560项参考、560项主表及140项装配配对都必须分别通过条件集合核验，才生成最终结果。"
                equivalence = reference_provenance.get('unchanged_selection')
                if equivalence:
                    body += f"\n\n本次有{equivalence['conditions']}项主表装配IG结果复用首轮完整实测条件，没有重新执行以增加样本数：完整156项开发后，选中配置与首轮完全相同。逐项确认原配置、依赖字节、旧源码证书和条件集合；对新增分支作显式关闭归约后，全部有效数值代码的语法树与首轮一致，差别仅为未使用的新分支和零值诊断计数。这不属于上述通用检查点迁移接口；它是对有效算法未变化的完整既有试验的复用。新多位姿分支均仅列开发结果，没有借用旧配置结果充当自身正式结果。旧有效版本指纹为`{equivalence['old_source']}`。"
            if selection_metadata:
                assert selection_metadata['profiles'] == profile  # 核对profiles字段等于配置名称，失败时保留原有断言行为。
                body += (
                    ('\n' '\n' '启动正式条件前锁定的开发汇总SHA-256为`')
                    + selection_metadata['development_sha256']
                    + '`。完成后的临时选择锁虽然随详细检查点清理，本节保留其哈希和第5.2节的实际配置，便于复核。'
                )
        sections[index] = (heading, body.replace('results_v4/', 'results_v5/'))
    title = '# 三维装配触觉探索v5：装配实测几何、自由空间融合与八方法实验分析\n' '\n'
    text = (
        title + ('\n' '\n').join((heading + ('\n' '\n') + body for (heading, body) in sections)) + ('\n')
    )

    def structure(line):  # 定义函数：提取报告章节结构以核对更新前后一致。
        number = re.match('^(#{2,4}) (\\d+(?:\\.\\d+)*)\\.', line)
        return (number.group(1), number.group(2)) if number else line

    expected = [structure(match.group()) for match in headings]
    observed = [structure(match.group()) for match in re.finditer('^#{2,4} .+$', text, re.M)]
    if expected != observed:
        raise AssertionError('Document heading structure changed')
    document.write_text(text, encoding='utf-8')  # 写入文本结果。


def export_results(  # 定义函数：导出已完成实验的图表与报告。
    output,
    rows,
    reference,
    development,
    profile,
    workers,
    reference_provenance=None,
    selection_metadata=None,
    prior_formal=None,
):
    global _sweep_report_v3  # 声明需临时替换并恢复的共享函数或类绑定，保持整合前的作用域效果。
    from types import SimpleNamespace  # 导入SimpleNamespace，供本文件直接使用。

    if output.resolve() != (ROOT / 'results_v5').resolve():
        raise ValueError('Export is restricted to the new results_v5 directory')
    args = SimpleNamespace(
        seeds=10,
        seed_start=10,
        solid_counts=list(range(1, 8)),
        methods=_sweep_METHODS,
        start_tool=1,
        budget=800,
        workers=workers,
        smoke_test=False,
        sweep_profile='balanced',
    )
    audit_v5_batch(rows, args)  # 使用当前工具排序规则审计完整批次。
    if (
        len(reference) != 140
        or len({(row['seed'], row['solid_count'], row['method']) for row in reference}) != 140
    ):
        raise ValueError('140 paired v4 assembly reference conditions required')
    for row in rows:
        assert row['budget'] == 800  # 核对总动作预算字段等于800，失败时保留原有断言行为。
        assert row['max_penetration'] <= _geometry_CONTACT_EPS  # 核对max_penetration字段不大于_geometry_CONTACT_EPS，失败时保留原有断言行为。
    saved_report = _sweep_report_v3

    def report_callback(unused_document, target, selected, unused_args, elapsed, hashes, benchmark):  # 定义函数：将基础图表导出回调转接到当前报告生成器。
        geometry_plots(target, selected, reference, development)  # 绘制几何观测、参考对比与装配阶段结果。
        report_v5(  # 在保持既定章节结构的条件下生成报告。
            ROOT / 'simulate_assembly_3d_v5代码详细解读与结果分析.md',
            target,
            selected,
            reference,
            development,
            profile,
            reference_provenance,
            selection_metadata,
            prior_formal,
        )

    _sweep_report_v3 = report_callback
    try:
        _sweep_export_results(output, rows, args, sum((row['elapsed'] for row in rows)), {})  # 导出已完成实验的图表与报告。
    finally:  # 无论成功或异常都执行清理并恢复共享绑定。
        _sweep_report_v3 = saved_report


def geometry_plots(output, rows, reference, development):  # 定义函数：绘制几何观测、参考对比与装配阶段结果。
    (fig, axes) = _geometry_plt.subplots(1, 3, figsize=(15, 4.5))
    for axis, metric, label in zip(
        axes,
        ['completion', 'assembly_complete', 'final_complete'],
        ['Completion actions (failure = 801)', 'All-eight assembly rate', 'Final full MAP rate'],
    ):
        for index, method in enumerate(TASK_METHODS):
            for version, dataset in enumerate([reference, rows]):
                group = [row for row in dataset if row['method'] == method]
                values = [
                    row[metric] or 801 if metric == 'completion' else float(row[metric]) for row in group
                ]
                axis.bar(  # 绘制柱状图。
                    index + (version - 0.5) * 0.34,
                    np.mean(values),
                    width=0.32,
                    color=['#99a4ae', '#2679a5'][version],
                    label=['v4 reference', 'v5'][version] if index == 0 else None,
                )
        axis.set(xticks=[0, 1], xticklabels=['IG assembly', 'IG assembly + sweep'], ylabel=label)
        axis.legend(loc='lower center', bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False)  # 绘制图例。
    _sweep_finish_v3(fig, output, 'v5_against_v4.png')  # 统一导出图表布局与清晰度。
    (fig, axes) = _geometry_plt.subplots(1, 3, figsize=(15, 4.5))
    for index, method in enumerate(TASK_METHODS):
        group = [row for row in rows if row['method'] == method]
        for axis, metric in zip(
            axes, ['assembly_new_contacts', 'assembly_new_free', 'assembly_sensor_queries']
        ):
            axis.bar(index, np.mean([row[metric] for row in group]), color='#2679a5')  # 绘制柱状图。
    for axis, label in zip(
        axes,
        [
            'Net retained assembly contacts / run',
            'New measured free centers / run',
            'Assembly approach queries / run',
        ],
    ):
        axis.set(xticks=[0, 1], xticklabels=['IG assembly', 'IG assembly + sweep'], ylabel=label)
    _sweep_finish_v3(fig, output, 'v5_assembly_evidence.png')  # 统一导出图表布局与清晰度。
    (fig, axes) = _geometry_plt.subplots(1, 2, figsize=(12, 4.8))
    for axis, method in zip(axes, TASK_METHODS):
        for index, dataset in enumerate([reference, rows]):
            group = [row for row in dataset if row['method'] == method]
            seventh = []
            last = []
            for row in group:
                successes = [event['step'] for event in row['events'] if event['success']]
                stage = successes[6] if len(successes) >= 7 else 801
                seventh.append(stage)
                last.append((row['completion'] or 801) - stage)
            axis.bar(  # 绘制柱状图。
                index,
                np.mean(seventh),
                color='#2679a5',
                label='Through first seven' if index == 0 else None,
            )
            axis.bar(  # 绘制柱状图。
                index,
                np.mean(last),
                bottom=np.mean(seventh),
                color='#df9b42',
                label='Additional final stage' if index == 0 else None,
            )
            axis.text(  # 添加图中文字。
                index,
                np.mean(seventh) + np.mean(last) + 10,
                f'{np.mean(seventh):.1f} + {np.mean(last):.1f}',
                ha='center',
                fontsize=9,
            )
        axis.set(
            xticks=[0, 1],
            xticklabels=['v4 reference', 'v5'],
            ylim=(0, 850),
            ylabel='Mean capped actions (failure = 801)',
            title=method.replace('information_gain_', 'IG '),
        )
        axis.legend(frameon=False, fontsize=8)  # 绘制图例。
    _sweep_finish_v3(fig, output, 'v5_stage_decomposition.png')  # 统一导出图表布局与清晰度。
    development_plot(output, development)  # 绘制已提供的开发配置汇总。


def development_plot(output, development):  # 定义函数：绘制已提供的开发配置汇总。
    if development:
        names = sorted({record['profile'] for record in development})
        (fig, axes) = _geometry_plt.subplots(
            1, 2, figsize=(15, max(5.0, len(names) * 0.65)), sharey=True
        )
        for index, method in enumerate(TASK_METHODS):
            group = {record['profile']: record for record in development if record['method'] == method}
            for axis, metric in zip(axes, ['completion_capped', 'assembled']):
                axis.barh(
                    np.arange(len(names)) + (index - 0.5) * 0.36,
                    [group[name][metric] for name in names],
                    height=0.34,
                    label=['IG assembly', 'IG assembly + sweep'][index],
                )
        for axis, label in zip(
            axes,
            [
                'Development completion actions (failure = 801)',
                'Development all-eight completions / 6 conditions',
            ],
        ):
            axis.set(yticks=range(len(names)), yticklabels=names, xlabel=label)
            axis.tick_params(axis='y', labelsize=9)
            axis.legend(loc='lower center', bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False)  # 绘制图例。
        _sweep_finish_v3(fig, output, 'v5_development_profiles.png')  # 统一导出图表布局与清晰度。


def select_profile(summary):  # 定义函数：按既定筛选规则选择正式实验配置。
    lookup = {(entry['profile'], entry['method']): entry for entry in summary}
    if len(lookup) != len(summary) or any((entry['runs'] != 6 for entry in summary)):
        raise ValueError(
            'Selection requires six complete independent development conditions per profile/method'
        )
    profiles = {entry['profile'] for entry in summary}
    if any(((profile, method) not in lookup for profile in profiles for method in TASK_METHODS)):
        raise ValueError('Every development profile must include both methods')
    if any((('v4_reference', method) not in lookup for method in TASK_METHODS)):
        raise ValueError('Development selection needs both v4 reference methods')
    selected = {}
    for method in TASK_METHODS:
        eligible = [
            profile
            for profile in PROFILES
            if profile != 'v4_reference'
            and (profile, method) in lookup
            and (lookup[profile, method]['assembled'] >= lookup['v4_reference', method]['assembled'])
            and (lookup[profile, method]['localized'] >= lookup['v4_reference', method]['localized'])
        ]
        if not eligible:
            return None
        selected[method] = min(
            eligible,
            key=lambda name: (
                lookup[name, method]['completion_capped'],
                lookup[name, method]['sensor_queries'],
            ),
        )
    return selected


def recovery_self_test():  # 定义函数：验证停滞恢复与固定工具规则。
    saved = os.environ.get('ASSEMBLY_V5_PROFILE')
    os.environ['ASSEMBLY_V5_PROFILE'] = 'sense1_recovery'
    try:
        for age, same_stage, expected in [
            (0, 0, False),
            (90, 90, False),
            (99, 99, True),
            (108, 5, False),
        ]:
            belief = GeometryBelief()
            policy = GeometryPolicy(TASK_METHODS[0], 32, belief)
            policy.action_steps = age
            policy.actions = [
                dict(
                    kind=0 if i < age - same_stage else 1,
                    pose=np.array([10.0, 10.0, -12.0, 0.0, 0.0, 0.0]),
                    target_xy=np.array([10.0, 10.0]),
                    mode='explore',
                )
                for i in range(age)
            ]
            command = policy.exploration_candidate()
            assert bool(command.get('global_pose_variant')) == expected  # 核对bool(command.get('global_pose_variant'))等于expected，失败时保留原有断言行为。
            assert len(policy.actions) == age + 1 and policy.action_steps == age
    finally:  # 无论成功或异常都执行清理并恢复共享绑定。
        if saved is None:
            os.environ.pop('ASSEMBLY_V5_PROFILE', None)  # 取出并删除对应记录。
        else:
            os.environ['ASSEMBLY_V5_PROFILE'] = saved
    print('SELFTEST recovery preserves early stages and resets at inventory changes', flush=True)


def pose_modes_self_test():  # 定义函数：验证位姿多模式构造及预测信息。
    saved = os.environ.get('ASSEMBLY_V5_PROFILE')
    os.environ['ASSEMBLY_V5_PROFILE'] = 'sense1_depth'
    try:
        belief = GeometryBelief()
        policy = GeometryPolicy(TASK_METHODS[0], 32, belief, 0, {kind: True for kind in range(8)})
        vertices = np.vstack([part['vertices'] for part in _geometry_POLY_TEMPLATES[0]])
        ring = np.unique(vertices[:, :2], axis=0)
        belief.points = np.c_[ring + np.array([50.0, 40.0]), np.full(len(ring), 3.0)]
        belief.tracks = [dict(indices=np.arange(len(ring)))]
        item = dict(
            kind=0,
            male=True,
            track=0,
            pose=np.array([50.0, 40.0, 2.0, 0.0, 0.0, 0.0]),
            points=len(ring),
            cost=0.0,
            covariance=np.eye(6),
            score=0.0,
        )
        (modes, weights) = policy.pose_modes(item)
        assert len(modes) > 1 and np.isclose(weights.sum(), 1.0)
        assert any((abs(mode['pose'][2] - item['pose'][2]) > 1.0 for mode in modes))
        command = dict(mode='assembly', kind=0, female=True, pose=item['pose'].copy())
        command['spiral_path'] = _sweep_spiral_poses(command)
        predicted = np.array(
            [_sweep_spiral_hit(command, mode, command['spiral_path']) is not None for mode in modes]
        )
        assert predicted.any() and (not predicted.all())
        belief.feedback = [(command, False)]
        (same, conditioned) = policy.pose_modes(item)
        assert len(same) == len(modes) and conditioned[predicted].sum() < weights[predicted].sum()
        count = policy.mode_evaluations
        policy.pose_modes(item)  # 构造有限位姿扰动并融合接触与自由空间证据。
        assert policy.mode_evaluations == count  # 核对policy.mode_evaluations等于数量，失败时保留原有断言行为。
        belief.empty = np.array([[50.0, 40.0, 10.0]])
        (free_constrained, unused) = policy.pose_modes(item)
        assert all((mode['pose'][2] <= 2.0 + 1e-08 for mode in free_constrained))
        belief.empty = np.empty((0, 3))
        belief.points = np.vstack([belief.points, [50.0, 40.0, 9.5]])
        belief.tracks[0]['indices'] = np.arange(len(belief.points))
        (constrained, masses) = policy.pose_modes(item)
        assert all((mode['pose'][2] <= 2.0 + 1e-08 for mode in constrained))
        assert policy.mode_evaluations > count and np.isfinite(masses).all()
        policy.geometry_config['mode_after'] = 48
        policy.actions = [dict(kind=0) for unused in range(47)]
        assert not policy.use_pose_modes()  # 核对policy.use_pose_modes()不成立，失败时保留原有断言行为。
        policy.actions.append(dict(kind=0))
        assert policy.use_pose_modes()  # 核对判断当前配置及停滞程度是否启用位姿多模式成立，失败时保留原有断言行为。
        policy.actions = [dict(kind=1) for unused in range(50)] + [dict(kind=0)]
        assert not policy.use_pose_modes()  # 核对policy.use_pose_modes()不成立，失败时保留原有断言行为。
    finally:  # 无论成功或异常都执行清理并恢复共享绑定。
        if saved is None:
            os.environ.pop('ASSEMBLY_V5_PROFILE', None)  # 取出并删除对应记录。
        else:
            os.environ['ASSEMBLY_V5_PROFILE'] = saved
    print(
        'SELFTEST multimode depth ambiguity, measured cap rejection and failed-path conditioning passed',
        flush=True,
    )


def tool_selection_self_test():  # 定义函数：验证工具几何评分、排序和覆盖网格。
    male_scores = tool_exploration_scores({kind: False for kind in range(8)})
    assert male_scores[0]['kind'] == 1  # 核对几何模板编号字段等于1，失败时保留原有断言行为。
    assert 2.0 < male_scores[0]['leading_width'] < 4.0  # 核对2.0 < male_scores[0]['leading_width'] < 4.0成立，失败时保留原有断言行为。
    for kind in range(8):
        for female in [False, True]:
            inventory = {index: not female for index in range(8)}
            inventory[kind] = female
            scores = tool_exploration_scores(inventory)
            assert sorted((entry['kind'] for entry in scores)) == list(range(8))  # 核对sorted((entry['kind'] for entry in scores))等于list(range(8))，失败时保留原有断言行为。
            assert all(
                (
                    np.isfinite(entry['exploration_score']) and entry['leading_width'] > 0.0
                    for entry in scores
                )
            )
    saved = os.environ.get('ASSEMBLY_V5_PROFILE')
    os.environ['ASSEMBLY_V5_PROFILE'] = 'tool_aligned'
    try:
        inventory = {kind: kind % 2 == 0 for kind in range(8)}
        belief = GeometryBelief()
        policy = GeometryPolicy(TASK_METHODS[1], 32, belief, inventory=inventory)
        assert policy.order == [entry['kind'] for entry in tool_exploration_scores(inventory)]  # 核对排序索引或工具顺序等于[entry['kind'] for entry in tool_exploration_scores(inv，失败时保留原有断言行为。
        kind = policy.current_kind
        for direction in range(9):
            command = policy.oriented_command([50.0, 40.0], direction)
            assert command['kind'] == kind and command['female'] == inventory[kind]
        incompatible = next((index for index in range(8) if inventory[index]))  # 从当前候选地图中查找对应模板；不存在时使用缺省值。
        points = np.array([[40.0, 40.0, -2.0], [41.0, 40.0, -2.0], [40.0, 41.0, -2.0]])
        candidate = belief.fit_free(points, incompatible, male=False)
        assert candidate['score'] == 1000000.0  # 核对候选综合评分字段等于1000000.0，失败时保留原有断言行为。
        assert belief.known_inventory == inventory  # 核对belief.known_inventory等于已知公母工具库存，失败时保留原有断言行为。
    finally:  # 无论成功或异常都执行清理并恢复共享绑定。
        if saved is None:
            os.environ.pop('ASSEMBLY_V5_PROFILE', None)  # 取出并删除对应记录。
        else:
            os.environ['ASSEMBLY_V5_PROFILE'] = saved
    print(
        'SELFTEST known-inventory ranking, exact leading sections, held-role invariance and role filtering passed',
        flush=True,
    )


def independent_depth_self_test():  # 定义函数：验证独立覆盖记录和圆柱深度候选。
    saved = os.environ.get('ASSEMBLY_V5_PROFILE')
    try:
        os.environ['ASSEMBLY_V5_PROFILE'] = 'tool_independent_depth'
        belief = GeometryBelief()
        policy = GeometryPolicy(TASK_METHODS[1], 32, belief, inventory={k: False for k in range(8)})
        policy.actions = [dict(kind=policy.current_kind, target_xy=np.array([2.0, 2.0]))]
        command = policy.exploration_candidate()
        np.testing.assert_array_equal(command['target_xy'], [2.0, 2.0])  # 核对数组逐项一致。
        assert command['independent_coverage'] and policy.decisions[-1]['coverage']
        policy.action_steps = 3
        second = policy.exploration_candidate()
        assert np.linalg.norm(second['target_xy'] - command['target_xy']) > 100.0  # 核对np.linalg.norm(second['target_xy'] - command['target_xy大于100.0，失败时保留原有断言行为。
        policy.actions.pop()  # 取出并删除对应记录。
        policy.decisions.pop()  # 取出并删除对应记录。
        np.testing.assert_array_equal(policy.exploration_candidate()['target_xy'], second['target_xy'])  # 核对数组逐项一致。
        policy.order = [0] + list(range(1, 8))
        vertices = np.vstack([part['vertices'] for part in _geometry_POLY_TEMPLATES[0]])
        ring = np.unique(vertices[:, :2], axis=0)
        belief.points = np.c_[ring + [50.0, 40.0], np.full(len(ring), -3.0)]
        belief.tracks = [dict(indices=np.arange(len(ring)))]
        item = dict(kind=0, male=False, track=0, pose=np.array([50.0, 40.0, -2.0, 0.0, 0.0, 0.0]))
        (modes, weights) = policy.terminal_hypotheses(item)
        assert len(modes) > 1 and np.isclose(weights.sum(), 1.0)
        policy.geometry_config = dict(policy.geometry_config, cylinder_depth=False, terminal_depth=True)
        assert policy.terminal_hypotheses(item) is None  # 核对policy.terminal_hypotheses(item)为None，失败时保留原有断言行为。
        policy.geometry_config['cylinder_depth'] = True
        trial = dict(mode='assembly', kind=0, female=False, pose=item['pose'].copy())
        trial['spiral_path'] = _sweep_spiral_poses(trial)
        hits = [_sweep_spiral_hit(trial, entry, trial['spiral_path']) is not None for entry in modes]
        belief.feedback = [(trial, False)]
        (unchanged, conditioned) = policy.terminal_hypotheses(item)
        assert len(unchanged) == len(modes)  # 核对len(unchanged)等于len(modes)，失败时保留原有断言行为。
        assert conditioned[hits].sum() < weights[hits].sum()  # 核对conditioned[hits].sum()小于weights[hits].sum()，失败时保留原有断言行为。
        belief.points = np.vstack([belief.points, [50.0, 40.0, -9.5]])
        belief.tracks[0]['indices'] = np.arange(len(belief.points))
        (constrained, unused) = policy.terminal_hypotheses(item)
        assert all((entry['pose'][2] <= -2.0 + 1e-08 for entry in constrained))
    finally:  # 无论成功或异常都执行清理并恢复共享绑定。
        if saved is None:
            os.environ.pop('ASSEMBLY_V5_PROFILE', None)  # 取出并删除对应记录。
        else:
            os.environ['ASSEMBLY_V5_PROFILE'] = saved
    print(
        'SELFTEST independent executed coverage and nonterminal cylinder depth constraints passed',
        flush=True,
    )


def batch_error_self_test():  # 定义函数：验证失败条件记录及检查点保存行为。
    """A failed future must not discard other completed simulation results."""
    from concurrent.futures import Future  # 导入Future，供本文件直接使用。

    class FinishedExecutor:  # 定义类：提供自检用的已完成任务执行器。

        def __init__(self, max_workers):  # 定义函数：初始化对象状态并保留继承层的既有配置。
            pass  # 保留该空分支的原有行为。

        def __enter__(self):  # 定义函数：处理__enter__对应的运行步骤。
            return self

        def __exit__(self, *unused):  # 定义函数：处理__exit__对应的运行步骤。
            pass  # 保留该空分支的原有行为。

        def submit(self, function, task):  # 定义函数：处理submit对应的运行步骤。
            future = Future()
            if task[1][0] == 31:
                future.set_exception(AssertionError('synthetic physical audit failure'))
            else:
                future.set_result(dict(seed=task[1][0]))
            return future

    names = ['ProcessPoolExecutor', 'audit_geometry_row', 'audit_tool_order', 'compact']
    saved = {name: globals()[name] for name in names}
    try:
        globals().update(  # 吸收本次观测并更新接触、自由空间与候选地图。
            ProcessPoolExecutor=FinishedExecutor,
            audit_geometry_row=lambda row: None,
            audit_tool_order=lambda row: None,
            compact=lambda row: row,
        )
        with tempfile.TemporaryDirectory(prefix='v5_error_regression_') as folder:  # 在受控上下文中管理文件或执行器的生命周期。
            checkpoint = Path(folder)
            tasks = [
                ('tool_independent', (seed, 1, TASK_METHODS[1], 800, 1, False, 0))
                for seed in [30, 31, 32]
            ]
            try:
                run_batch(tasks, checkpoint, 1)  # 并行执行条件并原子保存临时压缩检查点。
                raise AssertionError('An incomplete batch must refuse success')
            except RuntimeError as error:
                assert '1 conditions failed' in str(error)  # 核对'1 conditions failed'属于str(error)，失败时保留原有断言行为。
            rows = [pickle.load(gzip.open(path, 'rb')) for path in checkpoint.glob('*.pkl.gz')]
            assert {row['seed'] for row in rows} == {30, 32}  # 核对{row['seed'] for row in rows}等于{30, 32}，失败时保留原有断言行为。
            errors = json.loads((checkpoint / 'condition_errors.json').read_text())
            assert len(errors) == 1 and '_31_' in errors[0]['condition']
    finally:  # 无论成功或异常都执行清理并恢复共享绑定。
        globals().update(saved)  # 吸收本次观测并更新接触、自由空间与候选地图。
    print(
        'SELFTEST failed-condition reporting retains other rows and refuses incomplete export',
        flush=True,
    )


def translation_guard_self_test():  # 定义函数：验证初始接触下的平移不会进入材料。

    def penetration(command, pose, environment):  # 定义函数：计算工具与环境的最大交叠深度。
        maximum = 0.0
        for piece in _geometry_probe_cells(command['kind'], command['female']):
            moving = _geometry_move_poly(piece, pose)
            for fixed in environment:
                (enter, leave, unused_axis, depth) = _geometry_pair_sweep(moving, fixed, np.zeros(3))
                if enter <= leave:
                    maximum = max(maximum, depth)
        return maximum

    board = [_geometry_box_poly([0.0, 0.0, -20.0], [120.0, 80.0, 0.0])]
    for kind in range(8):
        for female in [False, True]:
            command = dict(kind=kind, female=female)
            vertices = np.vstack([part['vertices'] for part in _geometry_probe_cells(kind, female)])
            start = np.array(
                [50.0, 40.0, -vertices[:, 2].min() - _geometry_CONTACT_EPS / 2.0, 0.0, 0.0, 0.0]
            )
            for velocity in [[0.0, 0.0, -1.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]:
                target = start.copy()
                target[:3] += velocity
                (end, fraction) = certified_translation_prefix(command, start, target, board)
                assert penetration(command, end, board) <= _geometry_CONTACT_EPS  # 核对penetration(command, end, board)不大于_geometry_CONTACT_EPS，失败时保留原有断言行为。
                assert fraction == (0.0 if velocity[2] < 0.0 else 1.0)  # 核对可安全执行的路径比例等于0.0 if velocity[2] < 0.0 else 1.0，失败时保留原有断言行为。
    environment = _geometry_collision_environment(_geometry_make_scene(14, 7))
    command = dict(kind=5, female=False)
    start = np.array(
        [
            78.6151382313399,
            17.926593985569244,
            13.746402803513313,
            -0.05399627406471497,
            0.2545543225086704,
            0.0,
        ]
    )
    target = start.copy()
    target[2] -= 1.05
    (old, unused) = _sweep_translation_prefix(command, start, target, environment)
    assert penetration(command, old, environment) > 0.001  # 核对penetration(command, old, environment)大于0.001，失败时保留原有断言行为。
    diagnostics = dict(translation_guard_blocks=0)
    (new, fraction) = certified_translation_prefix(command, start, target, environment, diagnostics)
    assert fraction == 0.0 and diagnostics['translation_guard_blocks'] == 1
    assert penetration(command, new, environment) <= _geometry_CONTACT_EPS  # 核对penetration(command, new, environment)不大于_geometry_CONTACT_EPS，失败时保留原有断言行为。
    print('SELFTEST 48 tool/role motions and exact physical recontact regression passed', flush=True)


def self_test():  # 定义函数：执行现有几何、策略、工具与批次自检。
    scene = _geometry_make_scene(32, 4)
    environment = _geometry_collision_environment(scene)
    for site in scene:
        command = dict(mode='assembly', kind=site['kind'], female=site['male'], pose=site['pose'].copy())
        assert ORIGINAL_ASSEMBLY(scene, command)
        (observations, audits, distance) = assembly_observations(scene, command, environment, 4)
        assert observations and distance >= 0.0
        for observation, audit in zip(observations, audits):
            assert len(observation['points']) <= 3  # 核对len(observation['points'])不大于3，失败时保留原有断言行为。
            assert audit['max_penetration'] <= _geometry_CONTACT_EPS  # 核对max_penetration字段不大于_geometry_CONTACT_EPS，失败时保留原有断言行为。
            points = _sweep_VOXEL_CENTERS[observation['sweep_ids']]
            for fixed in environment:
                if len(points):
                    interior = (points.dot(fixed['normals'].T) - fixed['offsets']).max(axis=1) < -1e-07
                    assert not np.any(interior)  # 核对np.any(interior)不成立，失败时保留原有断言行为。
        belief = GeometryBelief()
        belief.pending_assembly = observations
        incoming = dict(
            points=np.empty((0, 3)), executed_pose=command['executed_pose'].copy(), blocked=False
        )
        belief.update(incoming)  # 吸收本次观测并更新接触、自由空间与候选地图。
        assert len(incoming['points']) == len(belief.points)  # 核对len(incoming['points'])等于len(belief.points)，失败时保留原有断言行为。
        assert belief.free_mask.any() and len(belief.empty) > 0
        assert not belief.pending_assembly  # 核对待合并的装配接近观测不成立，失败时保留原有断言行为。
    for method in TASK_METHODS:
        condition = (32, 4, method, 8, 1, False, 0)
        old = _refit_run_one(('refit', condition))
        reference = run_one(('v4_reference', condition))
        for key in ['risk', 'located', 'assembled', 'contact_counts', 'attempts_curve']:
            np.testing.assert_array_equal(old[key], reference[key])  # 核对数组逐项一致。
    saved_profile = os.environ.get('ASSEMBLY_V5_PROFILE')
    os.environ['ASSEMBLY_V5_PROFILE'] = 'sense1_discovery'
    try:
        for kind in range(8):
            for female in [False, True]:
                belief = GeometryBelief()
                policy = GeometryPolicy(TASK_METHODS[0], 32, belief, kind, {k: female for k in range(8)})
                policy.action_steps = 9
                command = policy.exploration_candidate()
                assert command['kind'] == kind and command['female'] == female
                assert command['global_pose_variant'] and policy.decisions[-1]['coverage']
                vertices = np.vstack([part['vertices'] for part in _geometry_probe_cells(kind, female)])
                transformed = _geometry_transform(vertices, command['pose'])
                support = transformed[transformed[:, 2] <= transformed[:, 2].min() + 1e-06].mean(axis=0)
                np.testing.assert_allclose(support[:2], command['target_xy'], atol=1e-08)  # 核对数值结果满足原有容差。
                assert len(policy.actions) == len(policy.decisions) == 1  # 核对len(policy.actions) == len(policy.decisions) == 1成立，失败时保留原有断言行为。
    finally:  # 无论成功或异常都执行清理并恢复共享绑定。
        if saved_profile is None:
            os.environ.pop('ASSEMBLY_V5_PROFILE', None)  # 取出并删除对应记录。
        else:
            os.environ['ASSEMBLY_V5_PROFILE'] = saved_profile
    recovery_self_test()  # 验证停滞恢复与固定工具规则。
    pose_modes_self_test()  # 验证位姿多模式构造及预测信息。
    tool_selection_self_test()  # 验证工具几何评分、排序和覆盖网格。
    independent_depth_self_test()  # 验证独立覆盖记录和圆柱深度候选。
    batch_error_self_test()  # 验证失败条件记录及检查点保存行为。
    translation_guard_self_test()  # 验证初始接触下的平移不会进入材料。
    print(
        'SELFTEST physical assembly sensing, free-center validity and v4 reference equivalence passed',
        flush=True,
    )
# 运行入口：固定正式种子、凹凸比例与800步预算，按模式选择方法并核对条件完整性。
def main():  # 定义函数：解析命令行并调度自检或相应实验模式。
    parser = argparse.ArgumentParser(description=MODULE_DOC)
    parser.add_argument(  # 登记命令行参数及其默认值。
        '--mode',
        choices=['development', 'diagnostic', 'efficiency', 'formal-assembly', 'formal', 'reference', 'documented'],
        default='development',
    )
    parser.add_argument('--profiles', nargs='+', choices=PROFILES, default=list(PROFILES))  # 登记命令行参数及其默认值。
    parser.add_argument('--profile', choices=PROFILES)  # 登记命令行参数及其默认值。
    parser.add_argument('--seeds', type=int, nargs='+', default=[30, 31])  # 登记命令行参数及其默认值。
    parser.add_argument('--solid-counts', type=int, nargs='+', choices=range(1, 8), default=[1, 4, 7])  # 登记命令行参数及其默认值。
    parser.add_argument('--methods', nargs='+', choices=_sweep_METHODS, default=list(TASK_METHODS))  # 登记命令行参数及其默认值。
    parser.add_argument('--budget', type=int, default=800)  # 登记命令行参数及其默认值。
    parser.add_argument('--workers', type=int, default=32)  # 登记命令行参数及其默认值。
    parser.add_argument('--checkpoint', type=Path)  # 登记命令行参数及其默认值。
    parser.add_argument('--output', type=Path, default=ROOT / 'results_v5')  # 登记命令行参数及其默认值。
    parser.add_argument('--development-summary', type=Path)  # 登记命令行参数及其默认值。
    parser.add_argument('--reference-checkpoint', type=Path)  # 登记命令行参数及其默认值。
    parser.add_argument('--reference-certificate', type=Path)  # 登记命令行参数及其默认值。
    parser.add_argument(  # 登记命令行参数及其默认值。
        '--prior-formal-summary',
        type=Path,
        help='Retain the earlier full comparison and disclose adaptive reuse of formal seeds',
    )
    parser.add_argument('--self-test', action='store_true')  # 登记命令行参数及其默认值。
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.workers < 1 or not 1 <= args.budget <= 800 or min(args.seeds) < 0:
        parser.error('Positive workers, nonnegative seeds, budget 1..800 required')
    if args.mode == 'documented':
        documented_validation(args)
        return
    if any(
        (
            len(set(values)) != len(values)
            for values in [args.seeds, args.solid_counts, args.methods, args.profiles]
        )
    ):
        parser.error('Repeated conditions would duplicate experiments')
    development = None
    if args.mode in ['formal', 'formal-assembly']:
        if args.profile == 'v4_reference' or args.development_summary is None:
            parser.error(
                'Freeze an improved profile using an independent --development-summary before formal runs'
            )
        development = json.loads(args.development_summary.read_text(encoding='utf-8'))
        winner = select_profile(development)
        if winner is None:
            parser.error(
                'No development profile preserves both completion and final localization counts; more development is required'
            )
        if args.profile is not None and any((name != args.profile for name in winner.values())):
            parser.error(
                f'The frozen per-method development selection is {winner!r}, not {args.profile!r}'
            )
        args.profile = winner
    if args.mode == 'efficiency':  # 效率模式固定十种子、七档比例和800步，只验证扫掠装配IG。
        if args.profile is None:
            parser.error('Efficiency validation requires an explicitly frozen --profile')
        if args.development_summary is not None:
            development = json.loads(args.development_summary.read_text(encoding='utf-8'))
        (seeds, solids, methods, profiles, budget) = (
            range(10, 20),
            range(1, 8),
            [TASK_METHODS[1]],
            [args.profile],
            800,
        )
    elif args.mode in ['formal', 'formal-assembly', 'reference']:
        (seeds, solids, methods, profiles, budget) = (
            range(10, 20),
            range(1, 8),
            _sweep_METHODS,
            [None],
            800,
        )
        if args.mode == 'reference':
            profiles = ['v4_reference']
        elif args.mode == 'formal-assembly':
            methods = TASK_METHODS
    else:
        (seeds, solids, methods, profiles, budget) = (
            args.seeds,
            args.solid_counts,
            args.methods,
            args.profiles,
            args.budget,
        )
        if args.mode == 'development' and set(seeds).intersection(range(10, 20)):
            parser.error('Development seeds must be independent of formal seeds 10..19')
    checkpoint = args.checkpoint or Path(tempfile.gettempdir()) / (
        'v5_formal_rows' if args.mode == 'reference' else 'v5_' + args.mode + '_rows'
    )
    if ROOT.resolve() in checkpoint.resolve().parents or checkpoint.resolve() == ROOT.resolve():
        parser.error('Detailed temporary checkpoints must be outside the project')
    if args.reference_checkpoint is not None:
        if args.mode != 'formal' or args.reference_certificate is None:
            parser.error('Reference import requires formal mode and an explicit --reference-certificate')
        import_reference_checkpoint(args.reference_checkpoint, checkpoint, args.reference_certificate)  # 核验来源证书并迁移禁用改进项的参考检查点。
    if args.mode in ['formal', 'formal-assembly']:
        selection = dict(
            profiles=args.profile,
            development_sha256=hashlib.sha256(args.development_summary.read_bytes()).hexdigest(),
            seeds=list(seeds),
            solids=list(solids),
            budget=800,
        )
        if args.prior_formal_summary is not None:
            selection['prior_formal_sha256'] = hashlib.sha256(
                args.prior_formal_summary.read_bytes()
            ).hexdigest()
        checkpoint.mkdir(parents=True, exist_ok=True)  # 创建输出或检查点目录。
        selection_path = checkpoint / 'selection.json'
        if selection_path.exists() and json.loads(selection_path.read_text()) != selection:
            parser.error(
                'Formal development selection changed after the first formal condition was scheduled'
            )
        selection_path.write_text(json.dumps(selection, sort_keys=True, indent=2), encoding='utf-8')  # 写入文本结果。
    tasks = [
        (
            (
                ('v4_reference' if method not in TASK_METHODS else args.profile[method])
                if args.mode in ['formal', 'formal-assembly']
                else profile
            ),
            (
                seed,
                solid,
                method,
                budget,
                1,
                args.mode in ['formal', 'formal-assembly', 'reference'] and seed == 10,
                0,
            ),
        )
        for profile in profiles
        for seed in seeds
        for solid in solids
        for method in methods
    ]
    rows = run_batch(tasks, checkpoint, args.workers)
    summary = summarize(rows)
    if args.mode == 'efficiency':  # 效率模式固定十种子、七档比例和800步，只验证扫掠装配IG。
        assert len(rows) == 70  # 核对len(rows)等于70，失败时保留原有断言行为。
        assert {(row['seed'], row['solid_count']) for row in rows} == {  # 核对{(row['seed'], row['solid_count']) for row in rows}等于{(seed, solid) for seed in range(10, 20) for solid in r，失败时保留原有断言行为。
            (seed, solid) for seed in range(10, 20) for solid in range(1, 8)
        }
        result = summary[0]
        achieved = result['localized'] > 62 and result['exploration_actions'] < 500.0
        completion = result['completion_capped'] < 500.0
        print(
            'EFFICIENCY_TARGET '
            + json.dumps(
                dict(
                    achieved=achieved,
                    final_map=result['localized'],
                    runs=70,
                    mean_exploration_actions=result['exploration_actions'],
                    mean_completion_capped=result['completion_capped'],
                    stronger_completion_target=completion,
                ),
                ensure_ascii=False,
            ),
            flush=True,
        )
        export_efficiency_results(  # 导出当前扫掠装配IG的效率图与指定报告小节。
            rows,
            args.output.resolve(),
            development,
            executed_source=json.loads((checkpoint / 'manifest.json').read_text())['source'],
        )
    (checkpoint.parent / (checkpoint.name + '_summary.json')).write_text(  # 写入文本结果。
        json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    if args.mode == 'development':
        if {entry['profile'] for entry in summary} >= {'v4_reference'}:
            print('DEVELOPMENT_SELECTED ' + str(select_profile(summary)), flush=True)
        else:
            print(
                'DEVELOPMENT_EXTENSION complete; combine with the certified first-round summary before selection',
                flush=True,
            )
    if args.mode == 'formal-assembly':
        print(
            'FORMAL_ASSEMBLY 140 conditions ready; resume --mode formal with the same checkpoint to export',
            flush=True,
        )
    if args.mode == 'formal':
        reference = []
        for seed in range(10, 20):
            for solid in range(1, 8):
                for method in TASK_METHODS:
                    path = (
                        checkpoint
                        / f'v4_reference_{seed}_{solid}_{method}_800_1_{int(seed == 10)}.pkl.gz'
                    )
                    with gzip.open(path, 'rb') as stream:  # 在受控上下文中管理文件或执行器的生命周期。
                        reference.append(pickle.load(stream))
        provenance_path = checkpoint / 'reference_provenance.json'
        provenance = json.loads(provenance_path.read_text()) if provenance_path.exists() else None
        export_results(  # 导出已完成实验的图表与报告。
            args.output.resolve(),
            rows,
            reference,
            development,
            args.profile,
            args.workers,
            provenance,
            selection,
            (
                json.loads(args.prior_formal_summary.read_text())
                if args.prior_formal_summary is not None
                else None
            ),
        )
        for path in checkpoint.glob('*.pkl.gz'):
            path.unlink()  # 清理对应文件。
        (checkpoint / 'manifest.json').unlink()  # 清理对应文件。
        (checkpoint / 'reference_provenance.json').unlink(missing_ok=True)  # 清理对应文件。
        (checkpoint / 'selection.json').unlink(missing_ok=True)  # 清理对应文件。
        checkpoint.rmdir()
        print(
            'FORMAL verified: 560 main conditions, 140 paired v4 references; temporary states removed',
            flush=True,
        )


if __name__ == '__main__':
    main()  # 解析命令行并调度自检或相应实验模式。
