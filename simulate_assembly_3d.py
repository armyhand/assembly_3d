# -*- coding: utf-8 -*-
"""三维无分组接触探索：单文件几何、接触、动态匹配、四策略、实验和报告。

只将图表写入results目录；全部逐步记录在内存中使用并随进程释放。
依赖numpy、scipy、matplotlib和Pillow，兼容本项目Python 3.7环境。
"""
import os  # 导入操作系统环境接口。
for _variable in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:  # 在导入数值库前依次设置三个常见并行线程环境变量。
    os.environ[_variable] = '1'  # 把底层数学库线程数限制为1，避免多进程实验时线程过度竞争。
import argparse  # 导入命令行参数解析工具。
import hashlib  # 导入源码哈希核对工具。
import itertools  # 导入组合、笛卡尔积与枚举工具。
import math  # 导入标准数学工具。
import time  # 导入高精度计时工具。
from pathlib import Path  # 导入跨平台路径操作类型。
from concurrent.futures import ProcessPoolExecutor, as_completed  # 导入进程池并行执行器、按完成顺序收集任务的接口。
import numpy as np  # 导入数组和线性代数工具。
from scipy.optimize import least_squares, linear_sum_assignment  # 导入带边界的非线性最小二乘求解器、库存一对一匹配的匈牙利求解器。
from scipy.spatial import cKDTree, ConvexHull  # 导入点云近邻查询结构、凸包构建工具。
from scipy.spatial.qhull import QhullError  # 导入凸包数值异常类型。
from scipy.ndimage import map_coordinates  # 导入体素场插值接口。
import matplotlib  # 导入离线绘图后端。
matplotlib.use('Agg')  # 使用无需显示窗口的离线绘图后端。
import matplotlib.pyplot as plt  # 导入图形与坐标轴操作接口。
from mpl_toolkits.mplot3d import Axes3D  # 注册旧版matplotlib的三维坐标系。
from PIL import Image  # 导入GIF编码与图像校验接口。
from numba import njit  # 导入数值循环即时编译装饰器。
from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection  # 导入三维面片集合类型、三维棱线集合类型。

METHODS = ['random', 'raster', 'frontier', 'information_gain']  # 设置或计算四种策略的运行及绘图顺序。
COLORS = dict(zip(METHODS, ['#8b93a2', '#d49a35', '#4480bd', '#b33d57']))  # 设置或计算策略到图表颜色的映射。
NAMES = ['cylinder', 'cone', 'sphere', 'cylinder_sphere', 'cylinder_cone',  # 设置或计算八类几何模板名称。
         'sphere_cone', 'two_cylinders', 'triple_union']  # 续：构造八类几何模板名称的参数或元素。
WIDTH, HEIGHT = 120., 80.  # 设置或计算探索区域的平面宽度，单位毫米、探索区域的平面高度，单位毫米。
NOISE = 0.  # 设置或计算无噪声配置标记；当前接触查询不加坐标噪声。
CONTACT_EPS = 2e-7  # 设置或计算真实接触浮点容差，单位毫米。
GEOMETRY_VERSION = 'convex-csg-ccd-v3-rim-free-space'  # 设置或计算几何后端版本标记。


def rotation(vector):  # 用Rodrigues公式把三维旋转向量转换成旋转矩阵。
    """Rodrigues公式；三维旋转向量不依赖新版scipy Rotation接口。"""  # 说明当前模块或函数的用途，不参与数值计算。
    vector = np.asarray(vector, float)  # 将输入转为浮点旋转向量，保证后续线性代数类型一致。
    angle = np.linalg.norm(vector)  # 向量模长即旋转角，单位弧度。
    x, y, z = vector / max(angle, 1e-15)  # 归一化得到旋转轴三个分量，并防止零角度时除零。
    skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])  # 构造旋转轴对应的叉积反对称矩阵。
    return np.eye(3) + np.sin(angle)*skew + (1.-np.cos(angle))*skew.dot(skew)  # 按单位阵加正弦项和余弦项组合Rodrigues旋转矩阵。


def transform(points, pose):  # 把局部点集按六维位姿变换到世界坐标系。
    return np.asarray(points).dot(rotation(pose[3:]).T) + pose[:3]  # 点采用行向量：先右乘旋转矩阵转置，再加平移。


def primitive(kind, radius, halfheight=0., center=(0., 0., 0.), rv=(0., 0., 0.)):  # 封装单个解析几何基元的尺寸、中心和朝向。
    return dict(kind=kind, radius=float(radius), halfheight=float(halfheight),  # 返回封装单个解析几何基元的尺寸、中心和朝向的结果。
                center=np.asarray(center, float), matrix=rotation(rv))  # 续：补全返回给调用方的结果字段。


def templates():  # 定义原有八类库存形状及组合关系。
    """八个已知库存模板；组合体是实体并集，不能把内部相交面当作接触面。"""  # 说明当前模块或函数的用途，不参与数值计算。
    return [  # 返回定义原有八类库存形状及组合关系的结果。
        [primitive('cylinder', 6., 7.5)],  # 0号圆柱：半径6毫米、总高度15毫米。
        [primitive('cone', 8., 8.5)],  # 1号圆锥：底半径8毫米、总高度17毫米，原局部尖端位于正高度。
        [primitive('sphere', 7.)],  # 2号球体：半径7毫米，旋转在定位评价中不可观测。
        [primitive('cylinder', 4.8, 7.), primitive('sphere', 4., center=(5., 0., 3.))],  # 3号组合体：圆柱并上中心偏移到(5,0,3)毫米的球体。
        [primitive('cylinder', 4.7, 7.), primitive('cone', 4.5, 6., (0., 4., 3.))],  # 4号组合体：圆柱并上平移后的圆锥，组合关系是实体并集。
        [primitive('sphere', 5.3), primitive('cone', 4.8, 7., (4., 0., 2.))],  # 5号组合体：球体并上偏置圆锥。
        [primitive('cylinder', 4., 7., (-3., 0., 0.)),  # 6号组合体的第一个圆柱中心沿负横向偏移3毫米。
         primitive('cylinder', 3., 5., (3., 3., 3.), (.6, 0., 0.))],  # 6号组合体的第二个圆柱带平移和绕横轴0.6弧度的倾斜。
        [primitive('cylinder', 4.2, 7.), primitive('cone', 4.8, 5., (4., 0., 3.)),  # 7号组合体先并合圆柱和偏置圆锥。
         primitive('sphere', 3.6, center=(-2., 4., 4.))]]  # 再加入偏置球体，得到三基元并集；库存几何尺寸保持不变。


TEMPLATES = templates()  # 设置或计算八类解析模板的基元库存。


def primitive_field(points, part):  # 计算球、封闭圆柱或封闭圆锥的解析隐式场。
    """球、封闭圆柱、封闭圆锥的有符号距离，负值表示实体内部，单位mm。"""  # 说明当前模块或函数的用途，不参与数值计算。
    points = (np.asarray(points)-part['center']).dot(part['matrix'])  # 把查询点逆变换到当前基元的局部坐标系。
    radius, halfheight = part['radius'], part['halfheight']  # 设置或计算基元半径或当前局部采样半径、基元半高度。
    if part['kind'] == 'sphere':  # 球体使用中心径向距离计算隐式场。
        return np.linalg.norm(points, axis=-1)-radius  # 球面距离等于到球心距离减半径，内部为负。
    q = np.stack([np.linalg.norm(points[..., :2], axis=-1), points[..., 2]], axis=-1)  # 设置或计算径向距离与轴向高度组成的二维截面坐标。
    if part['kind'] == 'cylinder':  # 封闭圆柱同时考虑侧壁和上下端盖。
        d = np.stack([q[..., 0]-radius, np.abs(q[..., 1])-halfheight], axis=-1)  # 设置或计算柱体截面的径向和轴向边界残差。
        return np.linalg.norm(np.maximum(d, 0.), axis=-1) + np.minimum(np.max(d, axis=-1), 0.)  # 外部用截面正残差的欧氏模，内部用最大负残差，得到封闭柱体有符号距离。
    # 有限圆锥：底半径radius、顶半径0；沿侧线投影并同时考虑端盖。
    k1, k2 = np.array([0., halfheight]), np.array([-radius, 2.*halfheight])  # 设置或计算圆锥截面顶端参考向量、圆锥侧边方向向量。
    ca = np.stack([q[..., 0]-np.minimum(q[..., 0], np.where(q[..., 1]<0., radius, 0.)),  # 设置或计算到圆锥端盖的截面距离分量。
                   np.abs(q[..., 1])-halfheight], axis=-1)  # 续：构造到圆锥端盖的截面距离分量的参数或元素。
    fraction = np.clip(np.sum((k1-q)*k2, axis=-1)/np.dot(k2, k2), 0., 1.)  # 把截面查询点投影到有限圆锥侧线，截断到侧边端点范围。
    cb = q-k1 + fraction[..., None]*k2  # 设置或计算到圆锥侧边的截面距离分量。
    sign = np.where((cb[..., 0]<0.) & (ca[..., 1]<0.), -1., 1.)  # 设置或计算圆锥场的内外符号。
    return sign*np.sqrt(np.minimum(np.sum(ca*ca, axis=-1), np.sum(cb*cb, axis=-1)))  # 取端盖与侧边的较近距离，再按圆锥内外赋予符号。


def field(points, kind, pose=None):  # 以最小值组合各基元的并集隐式场。
    """CSG并集的符号/零集精确；并集内部的幅值不总是精确欧氏距离。"""  # 说明当前模块或函数的用途，不参与数值计算。
    points = np.asarray(points, float)  # 设置或计算当前处理的三维点集。
    if pose is not None:  # 存在对象位姿时，先把世界查询点转回模板坐标。
        points = (points-pose[:3]).dot(rotation(pose[3:]))  # 逆平移后乘旋转矩阵，得到模板局部查询坐标。
    return np.minimum.reduce([primitive_field(points, part) for part in TEMPLATES[kind]])  # 各基元场取最小值实现实体并集；内部幅值不保证为精确欧氏距离。


def normals(points, kind, pose=None):  # 用中心差分计算并归一化曲面梯度。
    epsilon = 1e-3  # 设置或计算法向估计的中心差分步长。
    gradient = np.stack([(field(points+np.eye(3)[j]*epsilon, kind, pose)-  # 设置或计算有限差分估计的曲面梯度。
                          field(points-np.eye(3)[j]*epsilon, kind, pose))/(2.*epsilon)  # 续：构造有限差分估计的曲面梯度的参数或元素。
                         for j in range(3)], axis=-1)  # 续：构造有限差分估计的曲面梯度的参数或元素。
    return gradient/np.maximum(np.linalg.norm(gradient, axis=-1, keepdims=True), 1e-12)  # 返回用中心差分计算并归一化曲面梯度的结果。


def primitive_mesh(part, resolution=24):  # 采样解析基元的三角网格以便展示。
    """解析参数曲面采样成小三角面，保留面片邻接以提取交线。"""  # 说明当前模块或函数的用途，不参与数值计算。
    n = resolution  # 设置或计算周向离散数。
    angles = np.linspace(0., 2.*np.pi, n, endpoint=False)  # 设置或计算周向采样角。
    if part['kind'] == 'sphere':  # 球体用经纬角采样三维表面。
        levels = np.linspace(0., np.pi, n//2+1)  # 设置或计算沿高度或极角的采样层。
        vertices = np.array([[part['radius']*np.sin(a)*np.cos(b),  # 设置或计算凸片或网格顶点坐标。
                              part['radius']*np.sin(a)*np.sin(b), part['radius']*np.cos(a)]  # 续：构造凸片或网格顶点坐标的参数或元素。
                             for a in levels for b in angles])  # 续：构造凸片或网格顶点坐标的参数或元素。
    else:  # 处理前述条件不成立的另一分支。
        levels = np.linspace(-part['halfheight'], part['halfheight'], 9)  # 设置或计算沿高度或极角的采样层。
        vertices = np.array([[part['radius']*(1. if part['kind']=='cylinder' else  # 设置或计算凸片或网格顶点坐标。
                               (part['halfheight']-z)/(2.*part['halfheight']))*np.cos(a),  # 续：构造凸片或网格顶点坐标的参数或元素。
                              part['radius']*(1. if part['kind']=='cylinder' else  # 续：构造凸片或网格顶点坐标的参数或元素。
                               (part['halfheight']-z)/(2.*part['halfheight']))*np.sin(a), z]  # 续：构造凸片或网格顶点坐标的参数或元素。
                             for z in levels for a in angles])  # 续：构造凸片或网格顶点坐标的参数或元素。
    faces = []  # 设置或计算三角面片顶点索引。
    for i in range(len(levels)-1):  # 遍历相邻两层采样环，为侧面建立三角形。
        for j in range(n):  # 遍历环上的相邻角度，首尾按模运算闭合。
            a, b, c, d = i*n+j, i*n+(j+1)%n, (i+1)*n+j, (i+1)*n+(j+1)%n  # 取一个网格四边形的四个顶点索引。
            faces.extend([[a, b, c], [b, d, c]])  # 把每个四边形拆成两个三角面。
    if part['kind'] != 'sphere':  # 圆柱和圆锥额外封闭上下端盖，球面由极点闭合。
        for level in [0, len(levels)-1]:  # 分别处理底层与顶层端面。
            index = len(vertices)  # 设置或计算当前候选、面片、回放帧或采样层编号。
            vertices = np.vstack([vertices, [0., 0., levels[level]]])  # 设置或计算凸片或网格顶点坐标。
            faces.extend([[index, level*n+j, level*n+(j+1)%n] for j in range(n)])  # 把本轮生成的各项补入三角面片顶点索引。
    return vertices.dot(part['matrix'].T)+part['center'], np.asarray(faces, int)  # 把采样顶点按基元局部朝向和中心变换，返回顶点与三角面索引。


def shape_mesh(kind, resolution=24):  # 组合基元网格并剔除位于实体内部的面片。
    vertices, faces = [], []  # 设置或计算凸片或网格顶点坐标、三角面片顶点索引。
    for part in TEMPLATES[kind]:  # 遍历当前基元或凸片，逐项完成当前组合基元网格并剔除位于实体内部的面片。
        points, triangles = primitive_mesh(part, resolution)  # 设置或计算当前处理的三维点集、三角剖分面片。
        # 并集内部三角形不属于真实外表面；跨相交缝面片保留交线采样。
        centers = points[triangles].mean(axis=1)  # 设置或计算面片中心或局部双簇中心。
        keep = field(centers, kind)>-.22  # 按面片中心排除明显埋在并集内部的三角形；该展示筛选使用0.22毫米宽限。
        faces.extend((triangles[keep]+len(vertices)).tolist())  # 合并保留面片，并把其局部索引平移到总顶点数组。
        vertices.extend(points.tolist())  # 把本轮生成的各项补入凸片或网格顶点坐标。
    return compact_mesh(np.asarray(vertices), np.asarray(faces, int))  # 返回组合基元网格并剔除位于实体内部的面片的结果。


def compact_mesh(vertices, faces):  # 清除未被面片引用的顶点并重排面片索引。
    """移除被布尔裁剪废弃的顶点，避免IG把实体内部点当成工具表面。"""  # 说明当前模块或函数的用途，不参与数值计算。
    used, inverse = np.unique(faces.ravel(), return_inverse=True)  # 设置或计算被有效面片使用的顶点编号、旧索引到紧凑顶点数组的映射。
    return vertices[used], inverse.reshape(-1, 3)  # 返回清除未被面片引用的顶点并重排面片索引的结果。


MESHES = [shape_mesh(kind) for kind in range(8)]  # 设置或计算用于展示和边界检查的模板三角网格。


def tool_mesh(kind, female, resolution=24):  # 构造公头表面或外圆柱减配合体的母头网格。
    """母头严格由外圆柱减去已知配合体构成；外圆柱z=0处为开口。"""  # 说明当前模块或函数的用途，不参与数值计算。
    if not female:  # 检查当前数据、几何或运行条件，选择相应处理分支。
        return shape_mesh(kind, resolution)  # 返回构造公头表面或外圆柱减配合体的母头网格的结果。
    inner, inner_faces = shape_mesh(kind, resolution)  # 设置或计算母头内腔边界顶点、母头内腔有效面片。
    inner_faces = inner_faces[np.all(inner[inner_faces, 2]>=-1e-8, axis=1)]  # 设置或计算母头内腔有效面片。
    outer, outer_faces = primitive_mesh(primitive('cylinder', 14., 7., (0., 0., 7.)), resolution)  # 设置或计算母头外圆柱几何、母头外圆柱有效面片。
    # 圆柱减去K：只保留外圆柱中不落入K内部的面。
    # 删除粗扇形端盖，改用径向环带；避免整块扇形跨过孔后把真实环形端面漏掉。
    side_count = 8*resolution*2  # 设置或计算外圆柱侧壁面片数。
    outer_faces = outer_faces[:side_count]  # 设置或计算母头外圆柱有效面片。
    cap_vertices, cap_faces = [], []  # 设置或计算母头端面环带顶点、母头端面环带三角形。
    angles = np.linspace(0., 2.*np.pi, resolution, endpoint=False)  # 设置或计算周向采样角。
    for z in [0., 14.]:  # 遍历当前高度坐标，逐项完成当前构造公头表面或外圆柱减配合体的母头网格。
        offset = len(cap_vertices)  # 设置或计算当前顶点索引偏移或半空间偏置。
        for radius in np.linspace(0., 14., 15):  # 遍历基元半径或当前局部采样半径，逐项完成当前构造公头表面或外圆柱减配合体的母头网格。
            cap_vertices.extend([[radius*np.cos(a), radius*np.sin(a), z] for a in angles])  # 把本轮生成的各项补入母头端面环带顶点。
        for level in range(14):  # 为端面构造14层径向环带，避免粗扇形跨越内腔。
            for j in range(resolution):  # 遍历当前内层元素索引，逐项完成当前构造公头表面或外圆柱减配合体的母头网格。
                a, b = offset+level*resolution+j, offset+level*resolution+(j+1)%resolution  # 设置或计算当前凸片、边端点或第一组向量、另一个凸片、边端点或第二组向量。
                c, d = a+resolution, b+resolution  # 取相邻外圈的两个顶点，与内圈端点构成一个环带四边形。
                cap_faces.extend([[a, b, c], [b, d, c]])  # 把本轮生成的各项补入母头端面环带三角形。
    cap_vertices, cap_faces = np.asarray(cap_vertices), np.asarray(cap_faces)  # 设置或计算母头端面环带顶点、母头端面环带三角形。
    cap_faces = cap_faces[np.all(field(cap_vertices[cap_faces], kind)>=-.02, axis=1)]  # 设置或计算母头端面环带三角形。
    return compact_mesh(np.vstack([inner, outer, cap_vertices]), np.vstack([  # 返回构造公头表面或外圆柱减配合体的母头网格的结果。
        inner_faces, outer_faces+len(inner), cap_faces+len(inner)+len(outer)]))  # 续：补全返回给调用方的结果字段。


TOOLS = {(kind, female):tool_mesh(kind, female) for kind in range(8) for female in [False, True]}  # 设置或计算各模板公母头的展示网格。


def tool_field(points, kind, female):  # 计算公头或母头实体的隐式场。
    if not female:  # 检查当前数据、几何或运行条件，选择相应处理分支。
        return field(points, kind)  # 返回计算公头或母头实体的隐式场的结果。
    outer = primitive_field(points, primitive('cylinder', 14., 7., (0., 0., 7.)))  # 设置或计算母头外圆柱几何。
    return np.maximum(outer, -field(points, kind))  # 返回计算公头或母头实体的隐式场的结果。


def convex(vertices):  # 建立凸多面体半空间、真实棱边和包围盒。
    """闭合凸多面体；合并共面法向，剔除三角剖分中的共面假边。"""  # 说明当前模块或函数的用途，不参与数值计算。
    vertices=np.asarray(vertices,dtype=float)  # 设置或计算凸片或网格顶点坐标。
    # 多次半空间裁剪会产生相差1e-10的重复顶点；直接交给旧版Qhull会导致
    # 错误退化甚至丢掉有体积的整个凸片。只按键去重，保留原始几何坐标。
    _,unique=np.unique(np.round(vertices,7),axis=0,return_index=True)  # 用小数点后7位的键找近重复顶点，仅使用键判重而不修改真实坐标。
    vertices=vertices[np.sort(unique)]  # 按原顺序保留各键的首个真实顶点，避免坐标舍入改变几何。
    if len(vertices)<4:  # 少于4个不同顶点不可能构成有体积的三维凸片。
        return None  # 返回建立凸多面体半空间、真实棱边和包围盒的结果。
    try:  # 尝试构造凸包，显式处理数值退化而不静默丢失材料。
        hull = ConvexHull(vertices,qhull_options='Qx')  # 用Qhull构建闭合凸包，并启用精确合并预处理。
    except QhullError:  # 捕获凸包构建失败，进一步区分平面退化与真正错误。
        singular=np.linalg.svd(vertices-vertices.mean(axis=0),compute_uv=False)  # 设置或计算退化检测用的奇异值。
        if singular[-1]<1e-8:  # 最小奇异值过小表示本片确实接近平面退化，可以舍弃。
            return None  # 返回建立凸多面体半空间、真实棱边和包围盒的结果。
        raise RuntimeError('Full-dimensional convex geometry failed; refusing to silently drop material')  # 显式报告非退化凸体构建失败，禁止静默丢弃真实材料。
    if hull.volume<1e-9:  # 忽略体积小于数值阈值的退化残片。
        return None  # 返回建立凸多面体半空间、真实棱边和包围盒的结果。
    vertices = vertices[hull.vertices]  # 设置或计算凸片或网格顶点坐标。
    hull = ConvexHull(vertices,qhull_options='Qx')  # 用Qhull构建闭合凸包，并启用精确合并预处理。
    equations = np.unique(np.round(hull.equations, 10), axis=0)  # 合并同一平面的三角面法向和偏置，减少冗余半空间。
    edge_set = set()  # 设置或计算从三角剖分收集的无向边集合。
    triangles = hull.simplices  # 设置或计算三角剖分面片。
    for triangle in triangles:  # 从凸包三角面枚举候选边，随后剔除共面剖分假边。
        for a, b in [(triangle[0], triangle[1]), (triangle[1], triangle[2]), (triangle[2], triangle[0])]:  # 遍历一个三角面的三条边，端点顺序不代表几何方向。
            edge_set.add(tuple(sorted((int(a), int(b)))))  # 按排序后的端点编号收集无向边，避免重复计数。
    edges = []  # 设置或计算真实凸片棱边索引。
    distances = abs(vertices.dot(equations[:, :3].T)+equations[:, 3])  # 设置或计算点到各半空间或各候选轮廓的残差。
    for a, b in sorted(edge_set):  # 逐个候选边检查是否位于两个不同凸包平面的交线上。
        active = (distances[a]<1e-6)&(distances[b]<1e-6)  # 设置或计算同时位于两个端点的有效面约束或跨裁剪面的边掩码。
        if np.sum(active)>=2:  # 只有同时贴着至少两个不同平面的边才是真实棱边。
            edges.append([a, b])  # 将本项加入真实凸片棱边索引。
    edges = np.array(edges, int).reshape(-1, 2)  # 设置或计算真实凸片棱边索引。
    directions = vertices[edges[:, 1]]-vertices[edges[:, 0]]  # 设置或计算去重后的真实棱边单位方向。
    directions /= np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1e-15)  # 累计或修正去重后的真实棱边单位方向。
    for j in range(len(directions)):  # 逐条统一棱边方向的符号，便于平行边去重。
        axis = int(np.argmax(abs(directions[j])))  # 用绝对值最大的方向分量确定规范符号，减少近零抖动。
        if directions[j, axis]<0.:  # 最大分量为负时翻转方向，正负相反的轴视为同一轴。
            directions[j] *= -1.  # 累计或修正去重后的真实棱边单位方向的相应位置。
    directions = np.unique(np.round(directions, 8), axis=0)  # 设置或计算去重后的真实棱边单位方向。
    return dict(vertices=vertices, normals=equations[:, :3], offsets=-equations[:, 3],  # 返回建立凸多面体半空间、真实棱边和包围盒的结果。
                edges=edges, directions=directions, faces=hull.simplices,  # 续：补全返回给调用方的结果字段。
                lower=vertices.min(axis=0), upper=vertices.max(axis=0))  # 续：补全返回给调用方的结果字段。


def sphere_vertices():  # 生成一次细分二十面体的球面顶点。
    """一次细分的正二十面体：42顶点80面；球面弦差明确计入模型误差。"""  # 说明当前模块或函数的用途，不参与数值计算。
    golden = (1.+np.sqrt(5.))*.5  # 设置或计算二十面体顶点所需黄金比例。
    points = []  # 设置或计算当前处理的三维点集。
    for a in [-1., 1.]:  # 遍历当前凸片、边端点或第一组向量，逐项完成当前生成一次细分二十面体的球面顶点。
        for b in [-golden, golden]:  # 遍历另一个凸片、边端点或第二组向量，逐项完成当前生成一次细分二十面体的球面顶点。
            points.extend([[0., a, b], [a, b, 0.], [b, 0., a]])  # 把本轮生成的各项补入当前处理的三维点集。
    points = np.array(points)  # 设置或计算当前处理的三维点集。
    points /= np.linalg.norm(points, axis=1, keepdims=True)  # 累计或修正当前处理的三维点集。
    hull = ConvexHull(points)  # 设置或计算当前点集的凸包。
    mids = [(points[a]+points[b])*.5 for f in hull.simplices for a, b in  # 设置或计算球面细分的原始边中点。
            [(f[0], f[1]), (f[1], f[2]), (f[2], f[0])]]  # 续：构造球面细分的原始边中点的参数或元素。
    points = np.unique(np.round(np.vstack([points, mids]), 12), axis=0)  # 设置或计算当前处理的三维点集。
    return points/np.linalg.norm(points, axis=1, keepdims=True)  # 返回生成一次细分二十面体的球面顶点的结果。


def primitive_poly(part):  # 把基元转为实际碰撞使用的有限凸多面体。
    radius, halfheight = part['radius'], part['halfheight']  # 设置或计算基元半径或当前局部采样半径、基元半高度。
    if part['kind']=='sphere':  # 球体使用42顶点的有限多面体，而不是解析球面碰撞。
        points = sphere_vertices()*radius  # 设置或计算当前处理的三维点集。
    else:  # 处理前述条件不成立的另一分支。
        angles = np.arange(16)*2.*np.pi/16.  # 圆柱和圆锥周向离散为16边形。
        base = np.c_[radius*np.cos(angles), radius*np.sin(angles), np.full(16, -halfheight)]  # 设置或计算柱体或圆锥底面多边形顶点。
        top = np.c_[radius*np.cos(angles), radius*np.sin(angles), np.full(16, halfheight)]  # 设置或计算柱体顶面多边形顶点。
        points = np.vstack([base, top if part['kind']=='cylinder' else [[0., 0., halfheight]]])  # 圆柱连接两个16边形端面；圆锥连接底面和单个顶点。
    return convex(points.dot(part['matrix'].T)+part['center'])  # 返回把基元转为实际碰撞使用的有限凸多面体的结果。


POLY_TEMPLATES = [[primitive_poly(p) for p in parts] for parts in TEMPLATES]  # 设置或计算实际碰撞与最终拟合共同使用的凸多面体模板。


def poly_field(points, kind, pose=None):  # 计算与碰撞模型一致的多面体并集场。
    """与碰撞模型一致的凸半空间CSG隐式场；零集正确，外部不是精确欧氏距离。"""  # 说明当前模块或函数的用途，不参与数值计算。
    points = np.asarray(points)  # 设置或计算当前处理的三维点集。
    if pose is not None:  # 检查当前数据、几何或运行条件，选择相应处理分支。
        points = (points-pose[:3]).dot(rotation(pose[3:]))  # 把世界查询点逆变换到对象模板坐标，保持和碰撞相同的姿态定义。
    return np.minimum.reduce([np.max(points.dot(p['normals'].T)-p['offsets'], axis=-1)  # 每凸基元先取最大半空间违约，再跨基元取最小值形成并集场。
                              for p in POLY_TEMPLATES[kind]])  # 遍历实际有限多面体基元，零集与碰撞实体一致。


def clip_convex(poly, normal, offset):  # 用单个半空间裁剪一个凸多面体。
    values = poly['vertices'].dot(normal)-offset  # 设置或计算当前条件全部运行的曲线或标量集合。
    if np.max(values)<=1e-8:  # 全部顶点已经处于保留半空间内，直接复用当前凸片。
        return poly  # 返回用单个半空间裁剪一个凸多面体的结果。
    if np.min(values)>=-1e-8:  # 全部顶点在被删一侧或仅数值相切，不保留有体积片段。
        return None  # 返回用单个半空间裁剪一个凸多面体的结果。
    edges = poly['edges']  # 设置或计算真实凸片棱边索引。
    active = values[edges[:, 0]]*values[edges[:, 1]]<0.  # 只有两端异号的棱边才穿过当前裁剪平面。
    a, b = edges[active, 0], edges[active, 1]  # 设置或计算当前凸片、边端点或第一组向量、另一个凸片、边端点或第二组向量。
    fractions = values[a]/(values[a]-values[b])  # 设置或计算跨裁剪面棱边的交点比例。
    crossed = poly['vertices'][a]+fractions[:, None]*(poly['vertices'][b]-poly['vertices'][a])  # 设置或计算裁剪产生的交点或自检中的轻微穿透体。
    return convex(np.vstack([poly['vertices'][values<=1e-9], crossed]))  # 用保留顶点加新交点重建闭合凸片，避免开放面片。


def subtract_convex(poly, cutter):  # 对凸体差集进行无体积重叠的凸分解。
    """P减凸体Q的无体积重叠凸分解；依次输出每个半空间外侧。"""  # 说明当前模块或函数的用途，不参与数值计算。
    remaining = poly  # 设置或计算仍需继续裁剪的内部剩余凸片。
    outside = []  # 设置或计算差集在各切割面外侧的凸片。
    if np.any(poly['upper']<cutter['lower']-1e-8) or np.any(cutter['upper']<poly['lower']-1e-8):  # 轴对齐包围盒已不相交时，差集无需裁剪。
        return [poly]  # 返回对凸体差集进行无体积重叠的凸分解的结果。
    order = np.argsort(cutter['offsets']-cutter['normals'].dot((poly['lower']+poly['upper'])*.5))  # 设置或计算半空间处理次序或点集确定性排序索引。
    for plane in order:  # 逐个切割面分离其外侧材料，并把内侧继续交给后续面处理。
        normal, offset = cutter['normals'][plane], cutter['offsets'][plane]  # 设置或计算当前裁剪面法向、当前顶点索引偏移或半空间偏置。
        if remaining is None:  # 检查当前数据、几何或运行条件，选择相应处理分支。
            break  # 已满足停止条件，结束当前最内层循环。
        piece = clip_convex(remaining, -normal, -offset)  # 取切割体当前半空间外侧，这一块属于差集材料。
        if piece is not None:  # 检查当前数据、几何或运行条件，选择相应处理分支。
            outside.append(piece)  # 将本项加入差集在各切割面外侧的凸片。
        remaining = clip_convex(remaining, normal, offset)  # 仅把仍处于切割体该半空间内部的剩余块继续裁剪。
    return outside  # 返回所有外侧凸片，舍弃最终落在切割体内部的部分。


def subtract_shape(polys, cutters):  # 逐一从凸片集合中减去全部切割基元。
    for cutter in cutters:  # 遍历待减去的凸切割体，逐项完成当前逐一从凸片集合中减去全部切割基元。
        polys = [piece for poly in polys for piece in subtract_convex(poly, cutter)]  # 设置或计算当前剩余的凸片集合。
    return polys  # 返回逐一从凸片集合中减去全部切割基元的结果。


@njit(cache=False)  # 即时编译几何数值内核，禁用磁盘缓存以免产生过程文件。
def environment_gap(points, normals_, offsets):  # 批量求点相对一个凸片的最大半空间违约。
    result = np.empty(len(points))  # 设置或计算求解器结果或批量查询结果数组。
    for i in range(len(points)):  # 逐个查询点计算最大半空间违约，避免创建大中间张量。
        value = -1e30  # 设置或计算当前投影、场值或边界残差。
        for j in range(len(normals_)):  # 遍历这个凸片的所有有效面约束。
            value = max(value, np.dot(points[i], normals_[j])-offsets[j])  # 设置或计算当前投影、场值或边界残差。
        result[i] = value  # 设置或计算求解器结果或批量查询结果数组的相应位置。
    return result  # 返回批量求点相对一个凸片的最大半空间违约的结果。


def move_poly(poly, pose):  # 刚性变换凸片顶点、半空间与边方向。
    matrix = rotation(pose[3:])  # 设置或计算旋转矩阵或局部信息矩阵。
    vertices = poly['vertices'].dot(matrix.T)+pose[:3]  # 设置或计算凸片或网格顶点坐标。
    normals_ = poly['normals'].dot(matrix.T)  # 设置或计算变换后的凸片面法向。
    return dict(poly, vertices=vertices, normals=normals_,  # 返回刚性变换凸片顶点、半空间与边方向的结果。
                offsets=poly['offsets']+normals_.dot(pose[:3]),  # 续：补全返回给调用方的结果字段。
                directions=poly['directions'].dot(matrix.T),  # 续：补全返回给调用方的结果字段。
                lower=vertices.min(axis=0), upper=vertices.max(axis=0))  # 续：补全返回给调用方的结果字段。


def box_poly(lower, upper):  # 根据长方体上下界创建闭合凸片。
    return convex(np.array(list(itertools.product(*zip(lower, upper)))))  # 返回根据长方体上下界创建闭合凸片的结果。


PROBE_CELLS = {}  # 设置或计算探针实际材料凸分解的缓存。
PROBE_SAMPLES = {}  # 设置或计算探针预测表面点的缓存。


def probe_cells(kind, female):  # 按探针类型缓存公头实体或母头差集凸片。
    key = (kind, female)  # 设置或计算探针缓存键或当前统计指标名。
    if key not in PROBE_CELLS:  # 首次使用该工具角色时计算凸分解，随后在进程内复用。
        if female:  # 母头实际材料是半径14毫米外圆柱减去全部配合几何。
            outer = primitive_poly(primitive('cylinder', 14., 7., (0., 0., 7.)))  # 设置或计算母头外圆柱几何。
            PROBE_CELLS[key] = subtract_shape([outer], POLY_TEMPLATES[kind])  # 从外圆柱实体逐一扣去模板凸基元，得到真实母头壳体材料。
        else:  # 处理前述条件不成立的另一分支。
            PROBE_CELLS[key] = POLY_TEMPLATES[kind]  # 设置或计算探针实际材料凸分解的缓存的相应位置。
    return PROBE_CELLS[key]  # 返回按探针类型缓存公头实体或母头差集凸片的结果。


def probe_samples(kind,female):  # 缓存仅来自实际探针CSG外边界的预测样本。
    """预测也只采实际探针CSG的外边界，不把凸分解内部面当作观测表面。"""  # 说明当前模块或函数的用途，不参与数值计算。
    key=(kind,female)  # 设置或计算探针缓存键或当前统计指标名。
    if key not in PROBE_SAMPLES:  # 检查当前数据、几何或运行条件，选择相应处理分支。
        dense=[]  # 设置或计算工具表面的稠密候选点。
        for p in probe_cells(kind,female):  # 从工具实际材料的每个凸片收集表面候选样本。
            vertices=p['vertices'];dense.extend(vertices)  # 把本轮生成的各项补入工具表面的稠密候选点。
            for fraction in [.25,.5,.75]:  # 每条棱边额外取四分之一、中点和四分之三位置。
                dense.extend((1.-fraction)*vertices[p['edges'][:,0]]+fraction*vertices[p['edges'][:,1]])  # 把本轮生成的各项补入工具表面的稠密候选点。
            dense.extend(vertices[p['faces']].mean(axis=1))  # 把本轮生成的各项补入工具表面的稠密候选点。
        points=np.asarray(dense)  # 设置或计算当前处理的三维点集。
        values=poly_field(points,kind)  # 设置或计算当前条件全部运行的曲线或标量集合。
        if female:  # 检查当前数据、几何或运行条件，选择相应处理分支。
            outer=primitive_poly(primitive('cylinder',14.,7.,(0.,0.,7.)))  # 设置或计算母头外圆柱几何。
            outer_values=np.max(points.dot(outer['normals'].T)-outer['offsets'],axis=1)  # 设置或计算点相对母头外圆柱的场值。
            values=np.maximum(outer_values,-values)  # 设置或计算当前条件全部运行的曲线或标量集合。
        points=voxel_unique(points[abs(values)<1e-6],.3,2000)  # 只保留工具CSG零集附近的点，以0.3毫米体素去重并限制2000点。
        PROBE_SAMPLES[key]=points[np.linspace(0,len(points)-1,min(len(points),80)).astype(int)]  # 沿保留数组均匀取最多80点作快速预测，不用于实际连续碰撞。
    return PROBE_SAMPLES[key]  # 返回缓存仅来自实际探针CSG外边界的预测样本的结果。


def collision_environment(scene):  # 创建平板减孔并加板上突起的实际碰撞实体。
    """连续平板减孔＋板上突起；平板接触阻挡运动，但不作为算法输入。"""  # 说明当前模块或函数的用途，不参与数值计算。
    cells = []  # 设置或计算环境实际材料的凸片集合。
    for site in scene:  # 遍历真实对象的背景板分区，仅在执行模拟器内使用隐藏布局。
        slot = site['slot']  # 设置或计算场景分区编号，仅供几何构造和离线审计使用。
        lower = np.array([[0., 32., 60., 88.][slot%4], 0. if slot<4 else 40., -20.])  # 设置或计算坐标、包围盒或优化变量下界。
        upper = np.array([[32., 60., 88., 120.][slot%4], 40. if slot<4 else 80., 0.])  # 设置或计算坐标、包围盒或优化变量上界。
        box = box_poly(lower, upper)  # 设置或计算当前分区的背景平板凸片。
        shape = [move_poly(p, site['pose']) for p in POLY_TEMPLATES[site['kind']]]  # 设置或计算刚性变换后的对象凸片集合。
        if site['male']:  # 凸体保留完整板体，再添加裁至板面上方的模板实体。
            pieces = [box]  # 设置或计算当前分区扣孔或添加突起后的材料凸片。
            for p in shape:  # 对组合体每个凸基元分别截取板上部分。
                clipped = clip_convex(p, np.array([0., 0., -1.]), 0.)  # 设置或计算裁去板下部分后的突起凸片。
                if clipped is not None:  # 检查当前数据、几何或运行条件，选择相应处理分支。
                    pieces.append(clipped)  # 将本项加入当前分区扣孔或添加突起后的材料凸片。
        else:  # 处理前述条件不成立的另一分支。
            pieces = subtract_shape([box], shape)  # 凹孔从连续背景板块中扣除整个模板并集，孔口必须从上方进入。
        cells.extend(dict(p, owner=site['slot']) for p in pieces)  # 把本轮生成的各项补入环境实际材料的凸片集合。
    return cells  # 返回创建平板减孔并加板上突起的实际碰撞实体的结果。


def audit_material(scene,cells,seed):  # 独立核对凸分解实体与原始CSG材料归属。
    """独立按CSG逻辑验证分解实体，防止数值退化时静默丢失板体材料。"""  # 说明当前模块或函数的用途，不参与数值计算。
    rng=np.random.RandomState(seed+6321)  # 设置或计算当前用途独立且可复现的随机数发生器。
    points=rng.uniform([0.,0.,-19.],[120.,80.,19.],(500,3))  # 设置或计算当前处理的三维点集。
    # 固定保留曾暴露旧Qhull近重复顶点错误的回归点。
    points=np.vstack([points,[[87.41429475,60.5336102,-9.00294481],  # 设置或计算当前处理的三维点集。
                            [83.88547686,60.37129645,-3.94083819],  # 续：构造当前处理的三维点集的参数或元素。
                            [87.81653025,57.80923956,-4.18669422]]])  # 续：构造当前处理的三维点集的参数或元素。
    expected=points[:,2]<0.  # 设置或计算按原始CSG逻辑计算的材料归属。
    for site in scene:  # 遍历当前真实环境对象，仅在模拟器或离线评价中读取，逐项完成当前独立核对凸分解实体与原始CSG材料归属。
        inside=poly_field(points,site['kind'],site['pose'])<0.  # 设置或计算样本处于目标模板内部的掩码。
        if site['male']:  # 检查当前数据、几何或运行条件，选择相应处理分支。
            expected=expected|((points[:,2]>0.)&inside)  # 设置或计算按原始CSG逻辑计算的材料归属。
        else:  # 处理前述条件不成立的另一分支。
            expected=expected&~inside  # 设置或计算按原始CSG逻辑计算的材料归属。
    measured=np.any([np.max(points.dot(p['normals'].T)-p['offsets'],axis=1)<-1e-8 for p in cells],axis=0)  # 设置或计算按凸分解计算的材料归属或实测工具空闲样本。
    assert np.array_equal(expected,measured), ('CSG material mismatch',seed,np.where(expected!=measured)[0])  # 核对当前物理、数值或实验约束；失败时明确停止。
    return len(points)  # 返回独立核对凸分解实体与原始CSG材料归属的结果。


@njit(cache=False)  # 即时编译几何数值内核，禁用磁盘缓存以免产生过程文件。
def sat_axis(a, b, axis, velocity, enter, leave):  # 计算一条分离轴上的连续重叠时间区间。
    norm = np.sqrt(np.dot(axis, axis))  # 设置或计算当前分离轴长度。
    if norm<1e-10:  # 平行棱边叉积可能接近零轴，不把无效方向当作分离证据。
        return enter, leave, False, 1e20  # 返回计算一条分离轴上的连续重叠时间区间的结果。
    lowa, higha = 1e30, -1e30  # 设置或计算第一凸片在分离轴上的投影下界、第一凸片在分离轴上的投影上界。
    lowb, highb = 1e30, -1e30  # 设置或计算第二凸片在分离轴上的投影下界、第二凸片在分离轴上的投影上界。
    for i in range(len(a)):  # 投影第一凸片所有顶点，求其一维最小和最大坐标。
        value = np.dot(a[i], axis)  # 设置或计算当前投影、场值或边界残差。
        lowa, higha = min(lowa, value), max(higha, value)  # 设置或计算第一凸片在分离轴上的投影下界、第一凸片在分离轴上的投影上界。
    for i in range(len(b)):  # 投影第二凸片所有顶点，求对应一维区间。
        value = np.dot(b[i], axis)  # 设置或计算当前投影、场值或边界残差。
        lowb, highb = min(lowb, value), max(highb, value)  # 设置或计算第二凸片在分离轴上的投影下界、第二凸片在分离轴上的投影上界。
    speed = np.dot(velocity, axis)  # 设置或计算运动在当前分离轴或裁剪面法向上的投影速度。
    depth = min(higha-lowb, highb-lowa)/norm  # 设置或计算当前分离轴上的归一化交叠深度。
    if abs(speed)<1e-12:  # 沿该轴几乎没有相对运动，只检查静态区间是否分离。
        if higha<lowb-1e-9 or highb<lowa-1e-9:  # 投影区间不相交且不会靠近，判定整条运动无碰撞。
            return enter, leave, True, depth  # 返回计算一条分离轴上的连续重叠时间区间的结果。
        return enter, leave, False, depth  # 返回计算一条分离轴上的连续重叠时间区间的结果。
    first, last = (lowb-higha)/speed, (highb-lowa)/speed  # 由两区间的端点求相遇和离开的两个候选时刻。
    enter = max(enter, min(first, last))  # 交叠时间必须不早于所有轴的进入下界。
    leave = min(leave, max(first, last))  # 交叠时间必须不晚于所有轴的离开上界。
    return enter, leave, enter>leave+1e-12, depth  # 返回计算一条分离轴上的连续重叠时间区间的结果。


@njit(cache=False)  # 即时编译几何数值内核，禁用磁盘缓存以免产生过程文件。
def sat_sweep(a, an, ae, b, bn, be, velocity):  # 用完整凸多面体分离轴求首次碰撞时间。
    """完整凸多面体分离轴：双方所有面法向＋所有边方向叉积。"""  # 说明当前模块或函数的用途，不参与数值计算。
    enter, leave = -1e20, 1e20  # 设置或计算所有已处理分离轴的最晚进入时间、所有已处理分离轴的最早离开时间。
    best_axis = np.zeros(3)  # 设置或计算决定最晚进入时间的分离轴。
    minimum_depth = 1e20  # 设置或计算各分离轴的最小交叠深度。
    for group in range(3):  # 依次处理第一凸片面法向、第二凸片面法向和边方向叉积。
        size = len(an) if group==0 else len(bn) if group==1 else len(ae)*len(be)  # 设置或计算当前分离轴组的数量。
        for index in range(size):  # 遍历当前分离轴组，任一轴分离即可提前退出。
            if group==0:  # 第一组直接使用运动凸片的面法向。
                axis = an[index]  # 设置或计算当前分离轴、坐标索引或绘图坐标轴。
            elif group==1:  # 第二组使用静态凸片的面法向。
                axis = bn[index]  # 设置或计算当前分离轴、坐标索引或绘图坐标轴。
            else:  # 处理前述条件不成立的另一分支。
                x, y = ae[index//len(be)], be[index%len(be)]  # 设置或计算当前横向坐标或并查集根节点、当前纵向坐标或相邻并查集根节点。
                axis = np.array([x[1]*y[2]-x[2]*y[1], x[2]*y[0]-x[0]*y[2], x[0]*y[1]-x[1]*y[0]])  # 设置或计算当前分离轴、坐标索引或绘图坐标轴。
            old = enter  # 设置或计算上一轮进入时间或可热启动的历史轨迹。
            enter, leave, separated, depth = sat_axis(a, b, axis, velocity, enter, leave)  # 将当前轴投影重叠区间与之前所有轴的时间区间取交集。
            minimum_depth = min(minimum_depth, depth)  # 设置或计算各分离轴的最小交叠深度。
            if enter>old:  # 检查当前数据、几何或运行条件，选择相应处理分支。
                best_axis = axis.copy()  # 设置或计算决定最晚进入时间的分离轴。
            if separated:  # 某轴排除共同交叠时间，两个凸片在该直线段上不会碰撞。
                return 2., -1., best_axis, minimum_depth  # 用进入时刻大于结束时刻的哨兵值表示无连续碰撞。
    return enter, leave, best_axis, minimum_depth  # 返回用完整凸多面体分离轴求首次碰撞时间的结果。


def pair_sweep(a, b, velocity):  # 将两个凸片的几何数组交给连续SAT内核。
    return sat_sweep(a['vertices'], a['normals'], a['directions'],  # 返回将两个凸片的几何数组交给连续SAT内核的结果。
                     b['vertices'], b['normals'], b['directions'], np.asarray(velocity, float))  # 续：补全返回给调用方的结果字段。


def clip_segment(a, b, poly, tolerance=CONTACT_EPS):  # 把线段裁剪到凸片全部半空间的交集。
    direction = b-a  # 设置或计算线段方向或探针倾角编号。
    numerator = poly['offsets']-poly['normals'].dot(a)  # 设置或计算线段起点到半空间边界的剩余距离。
    denominator = poly['normals'].dot(direction)  # 设置或计算线段方向与面法向点积。
    low, high = 0., 1.  # 设置或计算线段有效参数下界或预测占据高度界、线段有效参数上界或预测无占据高度界。
    for value, speed in zip(numerator, denominator):  # 依次用每个半空间收紧线段有效参数区间。
        if abs(speed)<1e-12:  # 线段与当前裁剪面平行时，只判断是否完全处于外侧。
            if value < -tolerance:  # 平行且在凸体外侧，整条线段没有共同部分。
                return []  # 返回把线段裁剪到凸片全部半空间的交集的结果。
        elif speed>0.:  # 沿线段向外穿出当前半空间，需要收紧上界。
            high = min(high, value/speed)  # 设置或计算线段有效参数上界或预测无占据高度界。
        else:  # 处理前述条件不成立的另一分支。
            low = max(low, value/speed)  # 设置或计算线段有效参数下界或预测占据高度界。
    if low>high+tolerance:  # 所有半空间的有效线段参数区间已无交集。
        return []  # 返回把线段裁剪到凸片全部半空间的交集的结果。
    return [a+np.clip(low, 0., 1.)*direction, a+np.clip(high, 0., 1.)*direction]  # 返回把线段裁剪到凸片全部半空间的交集的结果。


def common_boundary(a, b):  # 在停止位姿提取两个凸片的真实共同边界点。
    """仅在停止位姿求两个闭凸体的交集顶点，不在穿透位姿采样交线。"""  # 说明当前模块或函数的用途，不参与数值计算。
    points = []  # 设置或计算当前处理的三维点集。
    for x, y in [(a, b), (b, a)]:  # 交换双方各处理一次，既收集内部顶点也收集棱边与对方面的交点。
        residual = x['vertices'].dot(y['normals'].T)-y['offsets']  # 设置或计算预测停止点的材料场残差。
        points.extend(x['vertices'][np.max(residual, axis=1)<=CONTACT_EPS])  # 把本轮生成的各项补入当前处理的三维点集。
        for i, j in x['edges']:  # 遍历当前凸片真实棱边，避免三角剖分内部假边影响边界采样。
            points.extend(clip_segment(x['vertices'][i], x['vertices'][j], y))  # 把本轮生成的各项补入当前处理的三维点集。
    return voxel_unique(points, 1e-5, 100) if points else np.empty((0, 3))  # 返回在停止位姿提取两个凸片的真实共同边界点的结果。


def query_scene(scene, command, rng=None, environment=None):  # 执行无穿透首次接触并分开返回公开观测与审计真值。
    """从无碰撞起点沿固定朝向直线运动，完整CSG凸分解上的首次接触即停止。

    返回的交点同时属于两实体边界，无噪声坐标保证几何一致；实际停止姿态和
    blocked是机器人可测信息。背景接触同样停止，但只把特征边界点交给算法。
    """
    if environment is None:  # 调用方未缓存环境时才构造真实材料凸分解。
        environment = collision_environment(scene)  # 设置或计算不向策略公开的真实碰撞材料凸片。
    if not environment:  # 空环境直接返回命令终点和空接触，便于接口与无真值输入自检。
        return dict(points=np.empty((0, 3)), executed_pose=command['pose'].copy(), blocked=False), dict(  # 返回执行无穿透首次接触并分开返回公开观测与审计真值的结果。
            owners=np.empty(0, int), first_fraction=1., start_pose=command['pose'].copy(), raw_vertices=0,  # 空环境审计只记录空归属、完整执行比例和零交点数。
            max_penetration=0., max_boundary_residual=0., background_blocked=False)  # 空环境没有穿透、边界残差和板面阻挡。
    endpoint = command['pose'].copy()  # 设置或计算用户命令要求的探针中心终点。
    approach = np.asarray(command.get('approach', [0., 0., 1.]), float)  # 设置或计算归一化接近方向，当前默认从上向下。
    approach /= np.linalg.norm(approach)  # 累计或修正归一化接近方向，当前默认从上向下。
    start = endpoint.copy()  # 设置或计算安全起始位姿或优化初值。
    start[:3] += approach*70.  # 从中心终点上方70毫米的安全位姿开始，禁止瞬移到孔内。
    velocity = endpoint[:3]-start[:3]  # 设置或计算从安全起点到终点的平移向量。
    moving = [move_poly(p, start) for p in probe_cells(command['kind'], command['female'])]  # 设置或计算处于安全起始位姿的探针材料凸片。
    candidates = []  # 设置或计算可能首次碰撞的凸片对或模板拟合候选。
    first = 1.  # 设置或计算首次有效接触时间比例或首次完整定位步数。
    # 场景凸片的AABB批量过滤，避免对母头每个凸片逐个扫描远处环境。
    lowers = np.array([p['lower'] for p in environment])  # 设置或计算全部环境凸片的包围盒下界。
    uppers = np.array([p['upper'] for p in environment])  # 设置或计算全部环境凸片的包围盒上界。
    for i, a in enumerate(moving):  # 逐个处理安全起点处的探针材料凸片，连续扫描整个下降路径。
        lower = np.minimum(a['lower'], a['lower']+velocity)  # 取起点与终点包围盒的逐轴较小值，形成运动扫掠包围盒下界。
        upper = np.maximum(a['upper'], a['upper']+velocity)  # 取起点与终点包围盒的逐轴较大值，形成运动扫掠包围盒上界。
        relevant = np.where(np.all(lower<=uppers+CONTACT_EPS, axis=1)&np.all(upper>=lowers-CONTACT_EPS, axis=1))[0]  # 设置或计算通过运动包围盒初筛的环境凸片编号。
        for j in relevant:  # 只对与工具扫掠包围盒可能相交的环境凸片执行精确连续检测。
            b = environment[j]  # 设置或计算另一个凸片、边端点或第二组向量。
            if first<1.:  # 已有较早碰撞时，进一步缩短包围盒检测到该时刻以减少计算。
                envelope_lower = np.minimum(a['lower'], a['lower']+first*velocity)  # 设置或计算截至当前最早碰撞时刻的包围盒下界。
                envelope_upper = np.maximum(a['upper'], a['upper']+first*velocity)  # 设置或计算截至当前最早碰撞时刻的包围盒上界。
                if np.any(envelope_lower>b['upper']+CONTACT_EPS) or np.any(envelope_upper<b['lower']-CONTACT_EPS):  # 检查当前数据、几何或运行条件，选择相应处理分支。
                    continue  # 跳过无效或无需进一步处理的当前项。
            enter, leave, axis, depth = pair_sweep(a, b, velocity)  # 设置或计算所有已处理分离轴的最晚进入时间、所有已处理分离轴的最早离开时间、当前分离轴、坐标索引或绘图坐标轴、当前分离轴上的归一化交叠深度。
            if enter<=leave and leave>=0. and enter<=1.+1e-12:  # 凸片对在实际运动时间区间内存在共同交叠起点时，登记候选碰撞。
                assert enter>=-1e-8, '探针初态已穿透，禁止将内部位姿当作有效动作'  # 确认安全起始位姿没有穿透材料，禁止把内部状态作为有效探索起点。
                t = max(enter, 0.)  # 设置或计算当前凸片对首次接触时间比例。
                first = min(first, t)  # 设置或计算首次有效接触时间比例或首次完整定位步数。
                candidates.append((i, j, t))  # 将本项加入可能首次碰撞的凸片对或模板拟合候选。
    executed = start.copy()  # 设置或计算按全环境最早碰撞时间计算的实际停止位姿。
    executed[:3] += first*velocity  # 按全环境最早首次碰撞时间计算实际停止平移。
    # 探针已进入板下时，板面上的首次接触可能就是孔口，不能全部删除。
    # 是否进入板下由已知工具与实测停止位姿计算，不使用对象身份。
    entered_board = min(np.min(p['vertices'][:,2]+first*velocity[2]) for p in moving)<-CONTACT_EPS  # 设置或计算根据已知工具和实测位姿判断是否真正进入板下。
    contacts, owners = [], []  # 设置或计算通过真实特征边界核对的接触点、只用于离线审计的真实对象编号。
    max_penetration, max_residual = 0., 0.  # 设置或计算运行中最大的数值交叠深度、运行中最大的特征边界残差。
    for i, j, t in candidates:  # 重新检查与全局最早接触时刻一致的工具与环境凸片对。
        if abs(t-first)>1e-8:  # 后于全局首次接触的凸片对未被实际到达，不产生观测。
            continue  # 跳过无效或无需进一步处理的当前项。
        stopped = dict(moving[i], vertices=moving[i]['vertices']+first*velocity,  # 设置或计算移动到首次接触时刻的工具凸片或预测停止表面样本。
                       offsets=moving[i]['offsets']+moving[i]['normals'].dot(first*velocity))  # 续：构造移动到首次接触时刻的工具凸片或预测停止表面样本的参数或元素。
        b = environment[j]  # 设置或计算另一个凸片、边端点或第二组向量。
        _, _, _, depth = pair_sweep(stopped, b, np.zeros(3))  # 在停止位姿做零速度分离轴检查，只读取数值交叠深度。
        max_penetration = max(max_penetration, depth)  # 设置或计算运行中最大的数值交叠深度。
        assert depth<CONTACT_EPS, ('停止位姿发生实体穿透', depth)  # 检查实际停止位姿没有超过容差的实体穿透。
        points = common_boundary(stopped, b)  # 设置或计算当前处理的三维点集。
        for point in points:  # 逐个核对共同边界交点是否属于真正的对象特征表面。
            site = scene[b['owner']]  # 设置或计算当前真实环境对象，仅在模拟器或离线评价中读取。
            value = abs(poly_field(point[None], site['kind'], site['pose'])[0])  # 设置或计算当前投影、场值或边界残差。
            # 孔口仍是严格共同边界。仅当工具实际进入板下时接收孔口点；
            # 纯板面触碰不作为对象接触。输出不携带所属对象或凹凸标签。
            halfspace = point[2]>CONTACT_EPS if site['male'] else (  # 设置或计算当前凹凸角色对应的有效观测高度半空间。
                point[2]<-CONTACT_EPS or (entered_board and abs(point[2])<=CONTACT_EPS*4.))  # 续：构造当前凹凸角色对应的有效观测高度半空间的参数或元素。
            if value<=CONTACT_EPS*4. and halfspace:  # 同时满足真实模板边界和有效高度半空间才输出对象特征点。
                contacts.append(point)  # 将本项加入通过真实特征边界核对的接触点。
                owners.append(b['owner'])  # 将本项加入只用于离线审计的真实对象编号。
                max_residual = max(max_residual, value)  # 设置或计算运行中最大的特征边界残差。
    points = np.asarray(contacts).reshape(-1, 3)  # 设置或计算当前处理的三维点集。
    raw_count = len(points)  # 设置或计算严格去重和最多三点筛选前的交点数量。
    if len(points):  # 存在特征接触时进行确定性去重及最多三点的分散抽取。
        # 普通首次接触通常一个点；严格共边/共面时仅取最多3个分散的真实交集代表点。
        rounded = np.round(points, 6)  # 设置或计算用于去除浮点重复交点的坐标键。
        _, indices = np.unique(rounded, axis=0, return_index=True)  # 设置或计算不再使用的占位返回值、点去重后的保留编号。
        points, owners = points[indices], np.asarray(owners, int)[indices]  # 设置或计算当前处理的三维点集、只用于离线审计的真实对象编号。
        if len(points)>3:  # 严格共同边界多于3点时，只保留三个分散的代表点。
            selected = [0]  # 设置或计算均匀裁减后的点集或当前统计条件子集。
            for _ in range(2):  # 首点固定后再执行两次最远点选择，最多保留三个代表交点。
                distance = np.min(np.linalg.norm(points[:, None]-points[np.array(selected)][None], axis=2), axis=1)  # 设置或计算最近历史目标距离、可达点模板残差或点集间距离。
                selected.append(int(np.argmax(distance)))  # 将本项加入均匀裁减后的点集或当前统计条件子集。
            points, owners = points[selected], owners[selected]  # 设置或计算当前处理的三维点集、只用于离线审计的真实对象编号。
        order = np.lexsort((points[:, 2], points[:, 1], points[:, 0]))  # 按横、纵、高度的字典序排序，不通过输出次序泄露真实对象分组。
        points, owners = points[order], owners[order]  # 设置或计算当前处理的三维点集、只用于离线审计的真实对象编号。
    else:  # 处理前述条件不成立的另一分支。
        owners = np.empty(0, int)  # 设置或计算只用于离线审计的真实对象编号。
    observation = dict(points=points, executed_pose=executed, blocked=bool(first<1.-1e-10))  # 设置或计算只含接触点、实测停止位姿及阻挡反馈的公开观测。
    audit = dict(owners=owners, first_fraction=first, start_pose=start, raw_vertices=raw_count,  # 设置或计算与公开观测隔离的材料和接触审计。
                 max_penetration=max_penetration, max_boundary_residual=max_residual,  # 续：构造与公开观测隔离的材料和接触审计的参数或元素。
                 background_blocked=bool(first<1.-1e-10 and not len(points)))  # 续：构造与公开观测隔离的材料和接触审计的参数或元素。
    return observation, audit  # 将无标签公开观测与含真值归属的独立审计分开返回。


analytic_field = field  # 先保留解析平滑场，后续只用它搜索优化初始盆地。
field = poly_field  # 将后续拟合、预测和真值评价统一切换到实际碰撞所用的多面体场。


def voxel_unique(points, spacing=.65, limit=1800):  # 每个体素保留一个点并限制点集规模。
    """每个占据体素只留一个实测点，避免曲面采样密度支配拟合与存储。"""  # 说明当前模块或函数的用途，不参与数值计算。
    points = np.asarray(points, float).reshape(-1, 3)  # 设置或计算当前处理的三维点集。
    if not len(points):  # 检查当前数据、几何或运行条件，选择相应处理分支。
        return points  # 返回每个体素保留一个点并限制点集规模的结果。
    _, indices = np.unique(np.floor(points/spacing).astype(int), axis=0, return_index=True)  # 设置或计算不再使用的占位返回值、点去重后的保留编号。
    selected = points[np.sort(indices)]  # 设置或计算均匀裁减后的点集或当前统计条件子集。
    if len(selected)>limit:  # 检查当前数据、几何或运行条件，选择相应处理分支。
        selected = selected[np.linspace(0, len(selected)-1, limit).astype(int)]  # 设置或计算均匀裁减后的点集或当前统计条件子集。
    return selected  # 返回每个体素保留一个点并限制点集规模的结果。


def make_scene(seed, solid_count):  # 按共享种子生成八对象布局及凹凸角色。
    """共享布局种子；角色在8种子块内平衡，且几何完整落入探索域。"""  # 说明当前模块或函数的用途，不参与数值计算。
    rng = np.random.RandomState(seed+301)  # 设置或计算当前用途独立且可复现的随机数发生器。
    kinds = rng.permutation(8)  # 设置或计算八种模板的随机布局顺序。
    roles = set((np.arange(solid_count)+seed)%8)  # 设置或计算本配置中分配为凸体的模板编号集合。
    scene = []  # 设置或计算离线模拟器的固定真实场景。
    for slot, kind in enumerate(kinds):  # 把八个不同模板依次放入预设分区，策略并不知道该分区布局。
        xy = np.array([18.+28.*(slot%4), 23.+34.*(slot//4)])+rng.uniform(-1.6, 1.6, 2)  # 设置或计算当前对象的平面中心。
        male = int(kind) in roles  # 设置或计算由接触高度推断的凹凸角色或场景凸体标记。
        pose = np.r_[xy, (2. if male else -2.)+rng.uniform(-.7, .7),  # 设置或计算平移与旋转向量组成的六维位姿。
                     rng.uniform(-.25, .25, 2), rng.uniform(-np.pi, np.pi)]  # 续：构造平移与旋转向量组成的六维位姿的参数或元素。
        cloud = transform(MESHES[kind][0], pose)  # 设置或计算当前接触簇或待展示点云。
        assert np.all(cloud[:, 0]>0.) and np.all(cloud[:, 0]<WIDTH)  # 核对当前物理、数值或实验约束；失败时明确停止。
        assert np.all(cloud[:, 1]>0.) and np.all(cloud[:, 1]<HEIGHT)  # 核对当前物理、数值或实验约束；失败时明确停止。
        scene.append(dict(kind=int(kind), male=male, pose=pose, slot=slot))  # 将本项加入离线模拟器的固定真实场景。
    for a, b in itertools.combinations(scene, 2):  # 离线核对每一对场景对象的平面中心间隔。
        assert np.linalg.norm(a['pose'][:2]-b['pose'][:2])>23.  # 核对当前物理、数值或实验约束；失败时明确停止。
    return scene  # 返回按共享种子生成八对象布局及凹凸角色的结果。


def components(points, radius=3.2):  # 以近邻图和并查集建立动态连通分量。
    """每次对当前稀疏点云重新构建邻接，可随新接触合并之前断开的簇。"""  # 说明当前模块或函数的用途，不参与数值计算。
    if not len(points):  # 检查当前数据、几何或运行条件，选择相应处理分支。
        return []  # 返回以近邻图和并查集建立动态连通分量的结果。
    parent = np.arange(len(points))  # 设置或计算连通分量并查集的父节点数组。
    def root(i):  # 通过路径压缩查询并查集根节点。
        while parent[i]!=i:  # 沿父节点向上查找，直到找到连通分量根节点。
            parent[i] = parent[parent[i]]  # 执行路径折半压缩，降低后续根查询代价。
            i = parent[i]  # 继续向已压缩后的父节点移动。
        return i  # 返回通过路径压缩查询并查集根节点的结果。
    for a, b in cKDTree(points).query_pairs(radius):  # 用近邻索引枚举距离不超过阈值的点对，并进行连通合并。
        x, y = root(a), root(b)  # 设置或计算当前横向坐标或并查集根节点、当前纵向坐标或相邻并查集根节点。
        if x!=y:  # 只有根节点不同才合并两个连通分量。
            parent[x] = y  # 设置或计算连通分量并查集的父节点数组的相应位置。
    labels = np.array([root(i) for i in range(len(points))])  # 设置或计算点的连通根编号或当前估计模板标签。
    return [np.where(labels==value)[0] for value in np.unique(labels)]  # 返回以近邻图和并查集建立动态连通分量的结果。


def contact_groups(points):  # 按投影连通、尺度合并和双中心拆分接触簇。
    """按平面位置分簇并合并碎片，避免同一孔的孔口和孔底因高度差被分开。"""  # 说明当前模块或函数的用途，不参与数值计算。
    groups=[]  # 设置或计算动态生成的接触簇索引集合。
    for positive in [False,True]:  # 先按板面以上和非正高度分开处理，防止凹孔与凸体点混合。
        selected=np.where((points[:,2]>1e-5)==positive)[0]  # 仅凭实测接触高度推断角色分组，不读取真实对象标签。
        for subset in components(points[selected,:2],4.):groups.append(selected[subset])  # 按平面4毫米近邻连通，孔口与孔底不因高度差而分开。
    changed=True  # 设置或计算本轮合并是否改变了接触簇。
    while changed:  # 在条件仍满足时继续迭代，直到合并或根节点查找稳定。
        changed=False  # 设置或计算本轮合并是否改变了接触簇。
        for i in range(len(groups)):  # 遍历第一个待合并的平面接触簇。
            for j in range(i+1,len(groups)):  # 与后续每个簇检查中心距离及合并后投影尺度。
                a,b=points[groups[i]],points[groups[j]]  # 设置或计算当前凸片、边端点或第一组向量、另一个凸片、边端点或第二组向量。
                if bool(np.max(a[:,2])>1e-5)!=bool(np.max(b[:,2])>1e-5):continue  # 跳过无效或无需进一步处理的当前项。
                combined=np.r_[groups[i],groups[j]]  # 设置或计算准备合并的两簇点索引。
                if np.linalg.norm(a[:,:2].mean(axis=0)-b[:,:2].mean(axis=0))<11. and np.max(np.ptp(points[combined,:2],axis=0))<21.:  # 检查当前数据、几何或运行条件，选择相应处理分支。
                    groups[i]=combined;del groups[j];changed=True;break  # 合并两簇并删除旧索引，标记重扫以允许后续链式合并。
            if changed:break  # 已满足停止条件，结束当前最内层循环。
    # 邻近对象可能被连通链串在一起；超过模板投影直径时按平面双中心拆分。
    result=[]  # 设置或计算求解器结果或批量查询结果数组。
    for group in groups:  # 遍历当前选中的接触簇索引，逐项完成当前按投影连通、尺度合并和双中心拆分接触簇。
        cloud=points[group,:2]  # 设置或计算当前接触簇或待展示点云。
        if len(group)>10 and np.max(np.ptp(cloud,axis=0))>22.:  # 点数超过10且投影跨度大于22毫米时，怀疑连通链串联了多个对象。
            axis=int(np.argmax(np.ptp(cloud,axis=0)))  # 设置或计算当前分离轴、坐标索引或绘图坐标轴。
            centers=cloud[[np.argmin(cloud[:,axis]),np.argmax(cloud[:,axis])]].copy()  # 设置或计算面片中心或局部双簇中心。
            for unused in range(12):  # 固定迭代12次双中心划分，把过大平面簇拆成两部分。
                labels=np.argmin(np.linalg.norm(cloud[:,None]-centers[None],axis=2),axis=1)  # 设置或计算点的连通根编号或当前估计模板标签。
                for j in range(2):  # 更新两个非空子簇各自的均值中心。
                    if np.any(labels==j):centers[j]=cloud[labels==j].mean(axis=0)  # 设置或计算面片中心或局部双簇中心的相应位置。
            result.extend(group[labels==j] for j in range(2) if np.any(labels==j))  # 把本轮生成的各项补入求解器结果或批量查询结果数组。
        else:result.append(group)  # 将本项加入求解器结果或批量查询结果数组。
    return sorted(result,key=len,reverse=True)  # 返回按投影连通、尺度合并和双中心拆分接触簇的结果。


def free_samples(command, pose):  # 由已知探针在实测停止位姿生成空闲空间证据。
    """已知探针在实测停止位姿占据的空间；无对象标签，无真值法向。"""  # 说明当前模块或函数的用途，不参与数值计算。
    cloud=[]  # 设置或计算当前接触簇或待展示点云。
    for part in probe_cells(command['kind'],command['female']):  # 从实际工具材料凸片取样；工具在停止位姿占据之处不得是环境材料。
        vertices=part['vertices']  # 设置或计算凸片或网格顶点坐标。
        cloud.extend(vertices)  # 把本轮生成的各项补入当前接触簇或待展示点云。
        cloud.extend(vertices[part['faces']].mean(axis=1))  # 加入凸片三角面重心，为工具边界附近提供空闲约束。
        cloud.append(vertices.mean(axis=0))  # 加入凸片内部平均点，提供材料内部同样不可穿透的空闲证据。
    return voxel_unique(transform(cloud,pose),.6,240)  # 返回由已知探针在实测停止位姿生成空闲空间证据的结果。


def fit_candidate(points, kind, initial=None, nfev=60, empty=None, male=None):  # 结合接触等式与空闲不等式拟合一个模板的六维位姿。
    """表面等式＋探针无穿透不等式；多深度/多朝向启动后精确多面体优化。"""  # 说明当前模块或函数的用途，不参与数值计算。
    points=np.asarray(points)  # 设置或计算当前处理的三维点集。
    if len(points)>120:  # 每个模板优化最多用120个接触点控制计算量。
        points=points[np.linspace(0,len(points)-1,120).astype(int)]  # 设置或计算当前处理的三维点集。
    center=np.mean(points,axis=0)  # 设置或计算当前点云均值或对象中心误差。
    if male is None:male=bool(np.max(points[:,2])>1e-5)  # 设置或计算由接触高度推断的凹凸角色或场景凸体标记。
    empty=np.empty((0,3)) if empty is None else np.asarray(empty)  # 设置或计算空闲证据或无环境自检中的空接触观测。
    if len(empty)>120:  # 局部空闲证据同样最多抽取120点，避免数量压过接触等式。
        empty=empty[np.linspace(0,len(empty)-1,120).astype(int)]  # 设置或计算空闲证据或无环境自检中的空接触观测。
    lower=np.array([0.,0.,-18.,-6.3,-6.3,-6.3])  # 限定中心平移和旋转向量的搜索下界；平移单位毫米、旋转单位弧度。
    upper=np.array([120.,80.,18.,6.3,6.3,6.3])  # 限定中心平移和旋转向量的搜索上界，避免优化跑出预设范围。
    def residual(pose, smooth=False):  # 构造表面残差和按点数归一化的材料违约残差。
        evaluate_field=analytic_field if smooth else field  # 设置或计算当前阶段使用的平滑场或最终多面体场。
        contact=evaluate_field(points,kind,pose)  # 设置或计算接触点相对模板表面的等式残差。
        if len(empty):  # 存在实测工具材料空闲证据时加入材料不重叠不等式。
            signed=evaluate_field(empty,kind,pose)  # 设置或计算空闲样本相对模板的带符号场。
            violation=np.minimum(signed,0.) if male else np.maximum(signed,0.)  # 凸体要求探针材料在模板外，凹孔要求板下探针材料在空腔内。
            return np.r_[contact,violation*np.sqrt(len(points)/float(len(empty)))*2.]  # 按样本数量归一化空闲违约并乘2，与接触等式拼接成联合残差。
        return contact  # 没有可用空闲证据时，仅用接触点的模板表面等式残差。
    if initial is not None:  # 有可靠历史候选时热启动，否则执行多盆地初始化。
        starts=[np.asarray(initial)]  # 设置或计算本模板的多起点优化初始位姿。
    else:  # 处理前述条件不成立的另一分支。
        # 观测均值往往位于顶盖/孔口，不能直接当作模板中心。
        vertices=np.vstack([p['vertices'] for p in POLY_TEMPLATES[kind]])  # 设置或计算凸片或网格顶点坐标。
        zlevels=[float(np.max(points[:,2])-np.max(vertices[:,2])),  # 设置或计算按接触最高点、最低点和均值构造的深度初值。
                 float(np.min(points[:,2])-np.min(vertices[:,2])),float(center[2])]  # 续：构造按接触最高点、最低点和均值构造的深度初值的参数或元素。
        if len(points)<8:zlevels=zlevels[:2]  # 点很少时只保留由最高和最低接触构造的两个高度初值。
        yaws=np.linspace(-np.pi,np.pi,12 if kind>=3 else 4,endpoint=False)  # 设置或计算覆盖多个偏航盆地的初始角。
        starts=[]  # 设置或计算本模板的多起点优化初始位姿。
        for yaw in yaws:  # 遍历偏航初值，组合体用12档、简单体用4档。
            for z in zlevels:  # 对每个偏航再遍历由观测极值构造的中心高度初值。
                visible=vertices[vertices[:,2]>=-z] if male else vertices[vertices[:,2]<=-z]  # 设置或计算当前凹凸角色下可暴露的模板顶点。
                shift=visible.mean(axis=0)[:2] if len(visible) else vertices.mean(axis=0)[:2]  # 设置或计算由可见模板顶点均值估计的平面偏移。
                shift=rotation([0.,0.,yaw])[:2,:2].dot(shift)  # 设置或计算由可见模板顶点均值估计的平面偏移。
                starts.append(np.r_[center[:2]-shift,z,0.,0.,yaw])  # 将本项加入本模板的多起点优化初始位姿。
        if kind==1:  # 圆锥补充四个正负倾斜初值，覆盖孔口近椭圆时的相似盆地。
            # 孔口近似椭圆时存在相近轴向盆地，显式覆盖不同倾斜符号。
            for tilt in [[.25,0.],[-.25,0.],[0.,.25],[0.,-.25]]:  # 遍历圆锥倾斜初值或候选倾角，逐项完成当前结合接触等式与空闲不等式拟合一个模板的六维位姿。
                starts.append(np.r_[center[:2],center[2]-2.,tilt,0.])  # 将本项加入本模板的多起点优化初始位姿。
        # 平滑场仅用于初始盆地搜索，不替代最终多面体接触模型。
        ranked=[]  # 设置或计算按精确多面体残差排序的平滑场优化结果。
        for start in starts:  # 逐个优化保留初值，最终保留联合残差最低者。
            start=np.clip(start,lower+1e-5,upper-1e-5)  # 设置或计算安全起始位姿或优化初值。
            fit=least_squares(lambda p:residual(p,True),start,max_nfev=24,  # 设置或计算平滑场阶段的局部优化结果。
                bounds=(lower,upper),x_scale=[6.,6.,6.,1.,1.,1.],loss='linear')  # 续：构造平滑场阶段的局部优化结果的参数或元素。
            ranked.append((float(np.mean(residual(fit.x)**2)),fit.x))  # 将本项加入按精确多面体残差排序的平滑场优化结果。
        starts=[]  # 设置或计算本模板的多起点优化初始位姿。
        for cost,pose in sorted(ranked,key=lambda item:item[0]):  # 按精确多面体残差排序初始化结果，并剔除几乎重合的启动点。
            if not starts or min(np.linalg.norm((pose-other)/[6.,6.,6.,1.,1.,1.]) for other in starts)>.1:  # 检查当前数据、几何或运行条件，选择相应处理分支。
                starts.append(pose)  # 将本项加入本模板的多起点优化初始位姿。
            if len(starts)>=6:break  # 最多保留6个不同初始盆地交给精确场优化。
    best=None  # 设置或计算多个优化初值中代价最低的拟合结果。
    for start in starts:  # 逐个优化保留初值，最终保留联合残差最低者。
        result=least_squares(residual,np.clip(start,lower+1e-5,upper-1e-5),max_nfev=nfev,  # 设置或计算求解器结果或批量查询结果数组。
            bounds=(lower,upper),x_scale=[6.,6.,6.,1.,1.,1.],diff_step=1e-5)  # 续：构造求解器结果或批量查询结果数组的参数或元素。
        cost=float(np.mean(residual(result.x)**2))  # 设置或计算接触与空闲残差的均方代价或地图未扰动总成本。
        if best is None or cost<best['cost']:  # 当前精确多面体优化结果更好时替换最佳候选并计算局部不确定性。
            jacobian=result.jac  # 设置或计算残差对六维位姿的局部雅可比矩阵。
            precision=jacobian.T.dot(jacobian)/(.08**2)+np.diag([.002]*3+[.008]*3)  # 用0.08毫米工程残差尺度与平移旋转正则先验构造局部信息矩阵。
            best=dict(kind=kind,pose=result.x,cost=cost,covariance=np.linalg.inv(precision),  # 设置或计算多个优化初值中代价最低的拟合结果。
                score=cost/.01,rank=int(np.sum(np.linalg.eigvalsh(jacobian.T.dot(jacobian))>.03)),  # 续：构造多个优化初值中代价最低的拟合结果的参数或元素。
                surface_cost=float(np.mean(field(points,kind,result.x)**2)))  # 续：构造多个优化初值中代价最低的拟合结果的参数或元素。
    return best  # 返回结合接触等式与空闲不等式拟合一个模板的六维位姿的结果。


def softmax(values):  # 稳定归一化对数分数得到离散权重。
    values = np.asarray(values, float)  # 设置或计算当前条件全部运行的曲线或标量集合。
    values = np.exp(values-np.max(values))  # 设置或计算当前条件全部运行的曲线或标量集合。
    return values/values.sum()  # 返回稳定归一化对数分数得到离散权重的结果。


def entropy(probability):  # 用自然对数计算离散分布的熵。
    probability = np.asarray(probability)  # 设置或计算待计算熵的离散概率分布。
    return float(-np.sum(probability*np.log(np.maximum(probability, 1e-15))))  # 返回用自然对数计算离散分布的熵的结果。


class Belief:  # 保存无真值输入的接触点、候选模板和有限地图。
    """紧凑隐式模板＋稀疏观测点云＋有限多假设地图，在线不持有真实scene。"""  # 说明当前模块或函数的用途，不参与数值计算。
    def __init__(self):  # 初始化空观测、轨迹、地图和风险状态。
        self.points = np.empty((0, 3))  # 设置或计算累计无标签接触点。
        self.tracks = []  # 设置或计算当前拟合轨迹。
        self.estimates = []  # 设置或计算首张地图的对象估计。
        self.labels = np.empty(0, int)  # 设置或计算接触点的估计模板标签。
        self.steps = 0  # 设置或计算累计更新步数。
        self.maps = []  # 设置或计算有限候选地图。
        self.previous = []  # 设置或计算用于热启动的上一轮拟合轨迹。
        self.last_uncertainty = None  # 设置或计算最新综合与分项风险。
        self.empty=np.empty((0,3))  # 设置或计算累计实测探针空闲证据。

    def update(self, observation):  # 每步更新空闲证据、聚类、模板拟合和库存指派。
        self.steps += 1  # 累计或修正累计更新步数。
        new = observation['points']  # 设置或计算本动作新增的无分组接触点。
        if 'command' in observation:  # 观测带已知执行命令时，能根据工具材料推导环境空闲空间。
            samples=free_samples(observation['command'],observation['executed_pose'])  # 设置或计算实测空闲样本或预测高度展开的探针点集。
            self.empty=voxel_unique(np.vstack([self.empty,samples]),.6,18000)  # 每步以0.6毫米体素累积探针材料已占据的环境空闲证据，最多18000点。
        if len(new):  # 只有真实新增特征点才加入累计接触点云。
            self.points = voxel_unique(np.vstack([self.points, new]), .25, 2000)  # 以0.25毫米体素累积无标签真实接触，最多保留2000个点。
        if not len(self.points):  # 还没有对象接触点时保持高风险，空闲证据仍已被保存。
            self.last_uncertainty = self.uncertainty()  # 设置或计算最新综合与分项风险。
            return self.last_uncertainty  # 返回每步更新空闲证据、聚类、模板拟合和库存指派的结果。
        groups = contact_groups(self.points)  # 设置或计算动态生成的接触簇索引集合。
        groups = [group for group in groups if len(group)>=5]  # 至少5个去重点才启动模板拟合；少点簇仍由策略独立保留用于补采样。
        groups = sorted(groups, key=len, reverse=True)[:12]  # 优先拟合点数较多的最多12簇，允许出现多于8个的暂时碎片。
        tracks = []  # 设置或计算最多十二个有足够点的拟合轨迹。
        for group in groups:  # 逐个有足够接触点的空间簇拟合模板，不使用真实对象分组。
            points = self.points[group]  # 设置或计算当前处理的三维点集。
            center = points.mean(axis=0)  # 设置或计算当前点云均值或对象中心误差。
            male=bool(np.max(points[:,2])>1e-5)  # 设置或计算由接触高度推断的凹凸角色或场景凸体标记。
            nearby=np.linalg.norm(self.empty[:,:2]-center[:2],axis=1)<13.  # 设置或计算当前簇或候选动作附近的证据和对象筛选。
            halfspace=self.empty[:,2]>1e-4 if male else self.empty[:,2]<-1e-4  # 设置或计算当前凹凸角色对应的有效观测高度半空间。
            empty=self.empty[nearby&halfspace]  # 设置或计算空闲证据或无环境自检中的空接触观测。
            old = min(self.previous, key=lambda item:np.linalg.norm(item['center']-center)) if self.previous else None  # 设置或计算上一轮进入时间或可热启动的历史轨迹。
            warm = old is not None and np.linalg.norm(old['center']-center)<8.  # 设置或计算历史轨迹中心足够接近、允许热启动的标记。
            candidates = []  # 设置或计算可能首次碰撞的凸片对或模板拟合候选。
            for kind in range(8):  # 对当前簇尝试全部八种库存模板，后续用全局一对一指派消除冲突。
                previous = next((c for c in old['candidates'] if c['kind']==kind), None) if warm else None  # 设置或计算本模板上一轮候选拟合结果。
                if previous is not None and len(points)==old.get('count') and len(empty)==old.get('empty_count') and np.allclose(center, old['center'], atol=1e-8):  # 点数、空闲证据数和中心未变化时复用旧候选，减少重复拟合。
                    candidate = dict(previous)  # 设置或计算当前模板对当前空间簇的位姿拟合。
                elif previous is not None:  # 根据另一种几何、策略或数据条件选择对应处理。
                    candidate = fit_candidate(points, kind, previous['pose'], 85,empty,male)  # 设置或计算当前模板对当前空间簇的位姿拟合。
                    # 按该簇新增点数触发重启，避免与全局步数错位而永久不重启。
                    last_restart=previous.get('restart_count',5)  # 设置或计算最近一次多起点重启时的簇点数。
                    if len(points)>=last_restart+8 and candidate['cost']>1e-10:  # 本簇新增至少8点且残差仍非零时重新多起点搜索，而不是按全局步数触发。
                        fresh = fit_candidate(points, kind,empty=empty,male=male)  # 重新执行该簇该模板的多起点拟合，以脱离旧局部极小值。
                        if fresh['cost']<candidate['cost']:  # 检查当前数据、几何或运行条件，选择相应处理分支。
                            candidate = fresh  # 设置或计算当前模板对当前空间簇的位姿拟合。
                        last_restart=len(points)  # 设置或计算最近一次多起点重启时的簇点数。
                    candidate['restart_count']=last_restart  # 设置或计算当前模板对当前空间簇的位姿拟合的相应位置。
                else:  # 处理前述条件不成立的另一分支。
                    candidate = fit_candidate(points, kind, nfev=70,empty=empty,male=male)  # 设置或计算当前模板对当前空间簇的位姿拟合。
                    candidate['restart_count']=len(points)  # 设置或计算当前模板对当前空间簇的位姿拟合的相应位置。
                candidate['points'] = len(points)  # 设置或计算当前模板对当前空间簇的位姿拟合的相应位置。
                candidates.append(candidate)  # 将本项加入可能首次碰撞的凸片对或模板拟合候选。
            tracks.append(dict(center=center, count=len(points), empty_count=len(empty), indices=group, candidates=candidates))  # 将本项加入最多十二个有足够点的拟合轨迹。
        self.tracks = tracks  # 设置或计算当前拟合轨迹。
        self.previous = tracks  # 设置或计算用于热启动的上一轮拟合轨迹。
        self.maps = []  # 设置或计算有限候选地图。
        self.estimates = []  # 设置或计算首张地图的对象估计。
        self.labels = np.full(len(self.points), -1, int)  # 设置或计算接触点的估计模板标签。
        if tracks:  # 存在足够点的拟合轨迹时，才建立库存全局指派和有限候选地图。
            scores = np.array([[c['score'] for c in track['candidates']] for track in tracks])  # 设置或计算各空间簇到八模板及拒绝列的指派代价矩阵。
            # 已知每类恰好一个；虚拟列允许拒绝错误/碎片簇，不强塞到模板上。
            scores = np.hstack([scores, np.full((len(tracks), len(tracks)), 5.)])  # 为每条轨迹增加拒绝列，避免高残差碎片被强制塞入八个模板。
            map_rng = np.random.RandomState(870+self.steps)  # 设置或计算当前步生成扰动地图的独立随机源。
            for sample in range(6):  # 生成1张原始最优指派地图和5张扰动指派地图，可能含重复项。
                perturb = np.zeros_like(scores) if sample==0 else map_rng.gumbel(size=scores.shape)*.6  # 首图使用原代价，后5图加入0.6尺度Gumbel扰动以表示有限指派歧义。
                row, col = linear_sum_assignment(scores+perturb)  # 设置或计算匈牙利指派的行号或一条完整运行记录、匈牙利指派的模板或拒绝列号。
                items, cost = [], 0.  # 设置或计算一张候选地图中的对象估计列表、接触与空闲残差的均方代价或地图未扰动总成本。
                for i, j in zip(row, col):  # 遍历该地图的簇到模板或拒绝列的一对一指派。
                    cost += scores[i, j]  # 累计或修正接触与空闲残差的均方代价或地图未扰动总成本。
                    if j<8:  # 真实库存列才生成对象估计，拒绝列只计代价而不产生模板。
                        items.append(dict(tracks[i]['candidates'][j], track=i,  # 将本项加入一张候选地图中的对象估计列表。
                                          male=bool(np.max(self.points[tracks[i]['indices'],2])>1e-5)))  # 续：补全将本项加入一张候选地图中的对象估计列表的参数。
                self.maps.append(dict(items=items, score=float(cost)))  # 将本项加入有限候选地图。
            weights = softmax(-np.array([m['score'] for m in self.maps]))  # 设置或计算有限地图或联合观测假设的归一化权重。
            for m, weight in zip(self.maps, weights):  # 把依据未扰动总代价计算的归一化权重写入各候选地图。
                m['weight'] = float(weight)  # 保存各地图的归一化权重，供联合假设信息预测使用。
            self.estimates = self.maps[0]['items']  # 首张未扰动最优指派作为当前MAP估计，不按扰动后的代价重排。
            for estimate in self.estimates:  # 遍历当前地图中的一个对象估计，逐项完成当前每步更新空闲证据、聚类、模板拟合和库存指派。
                self.labels[tracks[estimate['track']]['indices']] = estimate['kind']  # 设置或计算接触点的估计模板标签的相应位置。
                # 竞争指派间隙、可观测秩和协方差共同决定是否可接受定位。
                alternative=scores.copy()  # 设置或计算禁止当前指派后用于检验竞争解释的代价矩阵。
                alternative[estimate['track'],estimate['kind']]=1e6  # 禁止当前簇模板组合，再求竞争指派以评价分配间隙。
                altrow,altcol=linear_sum_assignment(alternative)  # 设置或计算竞争解释的指派行号、竞争解释的指派列号。
                gap=float(alternative[altrow,altcol].sum()-self.maps[0]['score'])  # 设置或计算禁止当前指派后增加的全局最优代价。
                needed=3 if estimate['kind']==2 else 5 if estimate['kind'] in [0,1] else 6  # 球体要求平移3维秩；圆柱圆锥要求5维；非对称组合体要求6维。
                translation=3.*np.sqrt(max(0.,np.linalg.eigvalsh(estimate['covariance'][:3,:3])[-1]))  # 设置或计算局部协方差给出的三倍最大平移标准差。
                angular=3.*np.sqrt(max(0.,orientation_variance(estimate)))  # 设置或计算局部协方差给出的三倍可观测角度标准差。
                estimate['assignment_gap']=gap  # 设置或计算当前地图中的一个对象估计的相应位置。
                estimate['confirmed']=bool(estimate['points']>=12 and estimate['rank']>=needed  # 在线接受首先要求至少12点且满足模板可观测秩。
                    and gap>1. and estimate['surface_cost']<.015 and translation<1.  # 再要求竞争指派间隙大于1、表面均方残差小于0.015及三倍平移标准差小于1毫米。
                    and angular<np.deg2rad(5.))  # 最后要求三倍可观测角度标准差小于5度；这仍是工程接受判据。
        self.last_uncertainty = self.uncertainty()  # 设置或计算最新综合与分项风险。
        return self.last_uncertainty  # 返回每步更新空闲证据、聚类、模板拟合和库存指派的结果。

    def uncertainty(self):  # 评估点轮廓关联、位姿、缺失、未解释与指派分歧。
        """每步评价点到全部现有轮廓的匹配，另报缺失、姿态及分簇分歧。"""  # 说明当前模块或函数的用途，不参与数值计算。
        if not len(self.points) or not self.estimates:  # 缺少接触点或任何模板估计时，五项风险及综合风险均记1。
            return dict(overall=1., association=1., pose=1., missing=1., partition=1., unexplained=1.)  # 返回评估点轮廓关联、位姿、缺失、未解释与指派分歧的结果。
        distances = np.array([np.abs(field(self.points, e['kind'], e['pose'])) for e in self.estimates]).T  # 设置或计算点到各半空间或各候选轮廓的残差。
        likelihood = np.exp(-.5*(distances/.4)**2)  # 设置或计算点对现有轮廓及未解释类别的匹配似然。
        likelihood = np.hstack([likelihood, np.full((len(self.points), 1), .025)])  # 设置或计算点对现有轮廓及未解释类别的匹配似然。
        probabilities = likelihood/likelihood.sum(axis=1, keepdims=True)  # 设置或计算按每个点归一化的轮廓关联概率。
        association = float(np.mean(-np.sum(probabilities*np.log(np.maximum(probabilities, 1e-15)), axis=1))/np.log(9.))  # 设置或计算按九类上限归一化的平均关联熵。
        unexplained = float(np.mean(probabilities[:, -1]))  # 设置或计算点归属于未解释类别的平均概率。
        pose = float(np.mean([min(np.trace(e['covariance'][:3, :3])/12.+  # 位姿风险汇总平移方差迹和可观测旋转方差，注意此处pose是风险标量。
                                  orientation_variance(e)/.06, 1.) for e in self.estimates]))  # 旋转项用0.06尺度归一化，每个对象风险截断到1后取均值。
        missing = 1.-len(self.estimates)/8.  # 设置或计算当前没有估计的库存模板比例。
        partitions = []  # 设置或计算各地图对当前接触点的模板标签解释。
        for m in self.maps:  # 逐地图构造当前同一批接触点的模板指派标签。
            labels = np.full(len(self.points), -1)  # 设置或计算点的连通根编号或当前估计模板标签。
            for e in m['items']:  # 把该地图中对象的模板编号分配给所属空间簇的点。
                labels[self.tracks[e['track']]['indices']] = e['kind']  # 设置或计算点的连通根编号或当前估计模板标签的相应位置。
            partitions.append(labels)  # 将本项加入各地图对当前接触点的模板标签解释。
        partition = float(np.mean([np.mean(labels!=partitions[0]) for labels in partitions]))  # 在共享分簇上比较地图模板标签分歧；这不是不同聚类划分的完整后验熵。
        overall = .2*association+.2*pose+.25*missing+.2*unexplained+.15*partition  # 按关联0.20、位姿0.20、缺失0.25、未解释0.20和指派分歧0.15合成工程风险。
        return dict(overall=overall, association=association, pose=pose, missing=missing,  # 返回评估点轮廓关联、位姿、缺失、未解释与指派分歧的结果。
                    partition=partition, unexplained=unexplained)  # 续：补全返回给调用方的结果字段。


def orientation_variance(estimate):  # 只在可观测旋转方向汇总位姿风险。
    """只计可观测旋转方向；球体旋转和回转体绕自身轴转动不制造虚假风险。"""  # 说明当前模块或函数的用途，不参与数值计算。
    if estimate['kind']==2:  # 球体的全部旋转都不可观测，旋转风险直接记零。
        return 0.  # 返回只在可观测旋转方向汇总位姿风险的结果。
    cov = estimate['covariance'][3:, 3:]  # 设置或计算旋转向量的局部协方差子块。
    if estimate['kind']>=3:  # 非对称组合体保留完整三维旋转向量协方差迹。
        return float(np.trace(cov))  # 返回只在可观测旋转方向汇总位姿风险的结果。
    rv = estimate['pose'][3:]  # 设置或计算Rodrigues旋转向量。
    jacobian = np.stack([(rotation(rv+np.eye(3)[j]*1e-4)[:, 2]-  # 设置或计算残差对六维位姿的局部雅可比矩阵。
                          rotation(rv-np.eye(3)[j]*1e-4)[:, 2])/2e-4 for j in range(3)], axis=1)  # 续：构造残差对六维位姿的局部雅可比矩阵的参数或元素。
    return float(np.trace(jacobian.dot(cov).dot(jacobian.T)))  # 把旋转向量协方差投影到轴方向变化，只评价圆柱圆锥的可观测轴倾斜。


def command_at(xyz, step, start_kind=0, direction=0):  # 把候选锥尖位置和倾角转换为下降命令。
    """首先执行指定初始工具；随后使用库存中已有的锥尖进行可达性更好的探索。"""  # 说明当前模块或函数的用途，不参与数值计算。
    kind=start_kind if step==0 else 1  # 第0步用指定原有工具，以后均使用库存1号圆锥，不增加细探针。
    female=False  # 当前探索动作均使用公头；母头几何仍保留用于模型与展示。
    rv=[np.pi,0.,0.] if kind==1 else [0.,0.,0.]  # 设置或计算Rodrigues旋转向量。
    # 多方向小倾角提供不同侧壁/孔底约束；不改变任何工具几何尺寸。
    if kind==1:  # 检查当前数据、几何或运行条件，选择相应处理分支。
        tilt=[0.,.18,-.18,.32,-.32][int(direction)%5]  # 设置或计算圆锥倾斜初值或候选倾角。
        rv=[np.pi+tilt,.12*np.sin(direction*2.399963),0.]  # 设置或计算Rodrigues旋转向量。
    xyz = np.asarray(xyz, float).copy()  # 设置或计算转换前候选目标坐标或中心终点坐标。
    target_xy=xyz[:2].copy()  # 设置或计算补偿工具倾斜前的锥尖目标平面位置。
    if kind==1:  # 检查当前数据、几何或运行条件，选择相应处理分支。
        # 动作候选表示希望探测的锥尖位置，倾斜时补偿尖端相对中心的平面偏移。
        xyz[:2]-=rotation(rv).dot(np.array([0.,0.,8.5]))[:2]  # 补偿倾斜后锥尖相对中心的平面位移，使候选坐标对应锥尖目标。
    # 孔只能从板上开口进入，不允许将探针瞬移到板下后横向穿墙。
    xyz[2] = -12.  # 统一设置期望中心终点高度；真实执行会在此前首次接触时停止。
    return dict(kind=kind, female=female, pose=np.r_[xyz, rv], approach=np.array([0., 0., 1.]),target_xy=target_xy)  # 返回把候选锥尖位置和倾角转换为下降命令的结果。


def public_grid():  # 创建不依赖隐藏布局的四毫米公开覆盖栅格。
    # 4mm覆盖栅格不使用隐藏布局单元、中心、种子或角色。
    return np.array([[x,y,-12.] for y in np.arange(2.,HEIGHT,4.)  # 返回创建不依赖隐藏布局的四毫米公开覆盖栅格的结果。
                     for x in np.arange(2.,WIDTH,4.)])  # 续：补全返回给调用方的结果字段。


class Policy:  # 封装四策略及有限假设信息预测。
    def __init__(self, method, seed, belief, start_kind=0):  # 初始化策略随机源、历史动作与公开栅格。
        self.method, self.belief = method, belief  # 设置或计算策略名称、在线估计状态引用。
        self.rng = np.random.RandomState(seed+1907)  # 设置或计算策略独立随机源。
        self.start_kind = start_kind  # 设置或计算指定初始探针编号。
        self.actions = []  # 设置或计算历史实际命令。
        self.grid = public_grid()  # 设置或计算四毫米公开覆盖栅格。
        self.decisions = []  # 设置或计算IG动作诊断记录。
        self.target_visits={}  # 设置或计算局部访问预留字典，当前按历史动作现算次数。

    def information(self, command):  # 预测候选动作的有限观测互信息和局部位姿奖励。
        """预测实际可达的停止高度与接触，再计算有限观测通道的互信息。"""  # 说明当前模块或函数的用途，不参与数值计算。
        belief=self.belief  # 读取在线估计状态，不访问真实场景或对象身份。
        if not belief.maps:return 0.,0.,0.  # 没有候选地图时无法预测信息，返回零互信息、零位姿奖励和零编码数。
        tool=transform(probe_samples(command['kind'],command['female']),command['pose'])  # 将最多80个真实工具外边界样本放到候选终点位姿。
        heights=np.linspace(42.,0.,29)  # 在终点上方42至0毫米生成29档预测高度，区别于实际70毫米接近路径。
        samples=(tool[None,:,:]+heights[:,None,None]*np.array([0.,0.,1.])).reshape(-1,3)  # 一次展开所有高度下的工具表面点，供材料场批量查询。
        codes=[];weights=[];pose_gain=[]  # 分别收集有限观测编码、联合假设权重及可达位姿奖励。
        rng=np.random.RandomState(117)  # 各候选重置同一预测随机源，减少动作评分间的抽样波动。
        for m in belief.maps[:3]:  # 仅取生成列表前3张地图；不是按权重排序后的前三名。
            nearby=[e for e in m['items'] if np.linalg.norm(e['pose'][:2]-command['pose'][:2])<23.]  # 仅预测距探针中心终点平面距离23毫米内的已估计对象。
            for draw in range(2):  # 每张地图产生原估计及一次对角协方差扰动，共最多6份联合假设。
                items=[]  # 准备这份联合假设的局部对象和采样位姿。
                for e in nearby:  # 逐个复制邻近对象，避免改动在线候选地图。
                    pose=e['pose'].copy()  # 复制六维位姿；第一份假设直接使用当前估计。
                    if draw:  # 仅第二份假设加入有限位姿扰动。
                        deviation=np.minimum(np.sqrt(np.maximum(np.diag(e['covariance']),0.)),[1.5,1.5,1.5,.2,.2,.2])  # 仅用协方差对角，平移标准差封顶1.5毫米、旋转向量标准差封顶0.2弧度。
                        pose+=rng.normal(size=6)*deviation  # 独立扰动六个位姿分量，未采样协方差相关性。
                    items.append((e,pose))  # 保存原估计与本次位姿样本的对应关系。
                def material_at(cloud):  # 依据局部候选对象组合平板、突起和孔的材料场。
                    material=-cloud[:,2]  # 以板面零高度为边界，板下负场表示背景平板材料。
                    for e,pose in items:  # 根据这份联合假设的邻近对象逐一组合材料。
                        signed=field(cloud,e['kind'],pose)  # 求当前对象的多面体模板场，零为表面、负为形状内部。
                        material=np.minimum(material,np.maximum(signed,-cloud[:,2])) if e['male'] else np.maximum(material,-signed)  # 凸体取板上形状与平板并集，凹孔则从背景材料中减去模板空腔。
                    return material  # 返回用于快速预测的局部CSG材料场，不查询真实环境。
                occupied=(material_at(samples).reshape(len(heights),len(tool))<=0.).any(axis=1)  # 若任一工具表面样本进入材料，就标记该预测高度被占据。
                stages=np.where(occupied)[0]  # 从高到低收集发生预测材料阻挡的高度档位。
                if not len(stages):  # 处理全部预测高度均未发现阻挡的情况。
                    codes.append((-999,0));weights.append(m['weight']*.5);continue  # 无预测阻挡时写哨兵编码，仍保留该地图二分之一权重并继续下一假设。
                stage=int(stages[0])  # 选择沿下降路径的第一档预测占据位置。
                low=heights[stage];high=heights[max(stage-1,0)]  # 用占据层和其上一层夹住首次阻挡；最高层已占据时区间退化。
                for unused in range(7):  # 在采样得到的高度区间内再进行7次二分。
                    mid=(low+high)*.5  # 取当前占据界和无占据界的中间高度。
                    if np.min(material_at(tool+[0.,0.,mid]))<=0.:low=mid  # 中间高度有工具样本进入材料，抬高占据侧边界。
                    else:high=mid  # 中间高度没有占据，降低无占据侧边界。
                stopped=tool+[0.,0.,high]  # 在无占据一侧构造预测停止表面；不作为真实观测输出。
                residual=material_at(stopped)  # 计算预测停止表面各点的材料场残差。
                hit=stopped[np.argsort(abs(residual))[:3]]  # 取最多3个残差最小的近接触样本，不保证它们是真实共同边界点。
                feature=False  # 先假定该联合假设只能产生背景停止反馈。
                for e,pose in items:  # 检查预测近接触点是否接近某个局部候选模板。
                    distance=abs(field(hit,e['kind'],pose))  # 计算近接触样本到当前候选模板零集的场残差。
                    reachable=hit[distance<.25]  # 只保留场绝对值小于0.25毫米的预测可达特征样本。
                    if len(reachable):  # 存在候选特征样本时才计算该对象的位姿奖励。
                        feature=True  # 有限观测编码包含特征接触有无，不包含对象身份或完整坐标。
                        if draw==0:  # 位姿奖励只在原估计计算一次，扰动位姿不再累加。
                            jacobian=[]  # 逐列构造预测接触场对六维位姿的导数。
                            for j in range(6):  # 依次扰动3个平移和3个旋转向量分量。
                                delta=np.eye(6)[j]*(.005 if j<3 else .001)  # 平移采用0.005毫米、旋转向量采用0.001弧度中心差分步长。
                                jacobian.append((field(reachable,e['kind'],pose+delta)-field(reachable,e['kind'],pose-delta))/(2.*delta[j]))  # 用中心差分估计当前位姿分量对可达接触残差的影响。
                            jacobian=np.asarray(jacobian).T  # 组织为可达点数乘6的残差雅可比矩阵。
                            matrix=np.eye(len(reachable))+jacobian.dot(e['covariance']).dot(jacobian.T)/(.15**2)  # 构造局部高斯信息矩阵；0.15毫米是设计尺度而非真实接触噪声。
                            pose_gain.append(m['weight']*.5*np.linalg.slogdet(matrix)[1])  # 累加原地图权重乘二分之一的对数行列式，未对前3张地图重新归一化。
                # 即使没有对象接触，实际停止高度仍然是公开的机器人执行反馈。
                codes.append((int(round(high/.25)),int(feature)))  # 把停止高度偏移按0.25毫米量化，并附加是否预测到特征接触。
                weights.append(m['weight']*.5)  # 每份联合假设先分得所属地图的一半权重。
        weights=np.asarray(weights);weights/=weights.sum()  # 离散互信息单独在选中的联合假设内重新归一化权重。
        unique=sorted(set(codes))  # 去重预测观测编码，编码种数用于诊断。
        channel=np.full((len(codes),len(unique)),.08/max(1,len(unique)))  # 为每个观测类别加入总计0.08的均匀混淆概率。
        for i,code in enumerate(codes):channel[i,unique.index(code)]+=.92  # 在当前假设预测的编码上加0.92，得到每行和为1的有限观测通道。
        outcome=weights.dot(channel)  # 对联合假设边缘化，得到动作之后的预测观测分布。
        mutual=entropy(outcome)-sum(w*entropy(row) for w,row in zip(weights,channel))  # 计算边缘熵减逐联合假设条件熵；并未先合并同一地图的两次位姿预测。
        return max(0.,mutual),float(sum(pose_gain)),float(len(unique))  # 返回非负离散互信息、局部位姿奖励和不同观测编码数。


    def next(self, step):  # 在全域发现与局部补采样之间调度并选择下一动作。
        """先发现，再围绕观测簇补采样；IG同时选择接触位置和探针倾角。"""  # 说明当前模块或函数的用途，不参与数值计算。
        if self.method == 'random':  # 随机基线在公开范围均匀选位置，最终终点高度仍由命令生成器固定。
            xyz = self.rng.uniform([5., 5., -9.], [115., 75., 10.])  # 设置或计算转换前候选目标坐标或中心终点坐标。
            command = command_at(xyz, step, self.start_kind, self.rng.randint(4))  # 设置或计算当前候选或最终执行的完整下降命令。
        elif self.method == 'raster':  # 栅格基线按固定跳步遍历公开位置。
            # 同一矩阵中改变z、工具和朝向，不使用真实特征位置。
            index = (step*137)%len(self.grid)  # 137与600互素；前600步覆盖整个公开栅格且不重复索引。
            command = command_at(self.grid[index], step, self.start_kind, step//len(self.grid))  # 设置或计算当前候选或最终执行的完整下降命令。
        else:  # 其余两种主动策略共享全域发现、选簇和局部候选生成。
            belief=self.belief  # 设置或计算策略持有的在线估计状态。
            groups=contact_groups(belief.points)  # 根据全部无分组接触点重新生成空间簇，包括不足5点的簇。
            groups=[g for g in groups if len(g)]  # 局部调度保留所有非空簇，不要求已能拟合模板。
            # 发现阶段在公开栅格上优先覆盖；已观测簇只用于降低其邻域重复搜索。
            history=np.array([c.get('target_xy',c['pose'][:2]) for c in self.actions]).reshape(-1,2)  # 历史按目标尖端平面坐标记账，不把实际停止深度当作覆盖坐标。
            distance=np.full(len(self.grid),50.) if not len(history) else cKDTree(history).query(self.grid[:,:2])[0]  # 求每个公开栅格点到历史目标的最近平面距离；初始统一取50毫米。
            uncovered=distance.copy()  # 以距历史位置的距离作为未覆盖分数。
            for group in groups:  # 遍历当前选中的接触簇索引，逐项完成当前在全域发现与局部补采样之间调度并选择下一动作。
                center=belief.points[group].mean(axis=0)  # 设置或计算当前点云均值或对象中心误差。
                uncovered[np.linalg.norm(self.grid[:,:2]-center[:2],axis=1)<11.]*=.05  # 已有簇11毫米范围内的覆盖分数乘0.05，以加强未知区域发现。
            global_point=self.grid[int(np.argmax(uncovered))]  # 选择当前覆盖分数最高的公开位置，平分时取第一个。
            coverage=not groups or (len(groups)<8 and step%3==0)  # 没有簇时始终发现；不足8簇时每三步至少安排一次全域覆盖。
            if groups and len(groups)<8:  # 尚缺对象时进一步检查已知区域是否达到局部访问配额。
                # 已知区域反复采样也找不到尚未发现的小孔，达到局部配额后加强全域覆盖。
                local_visits=[sum(np.linalg.norm(c.get('target_xy',c['pose'][:2])-belief.points[g,:2].mean(axis=0))<11. for c in self.actions) for g in groups]  # 统计每簇均值周围11毫米内的历史目标数量，不使用真实对象中心。
                if all(v>=40 for v in local_visits):coverage=True  # 全部已知簇附近均访问40次以上时优先继续发现未知区域。
            if coverage:  # 全域发现分支跳过信息增益候选评分。
                # 全域覆盖保持锥尖竖直，已探测位置即尖端平面坐标；倾角仅用于局部探索。
                command=command_at(global_point,step,self.start_kind,0)  # 全域覆盖使用竖直圆锥尖端，方向编号固定为0。
                record=dict(mi=0.,pose=0.,novelty=float(np.max(uncovered)/12.),score=float(np.max(uncovered)),distinct=0.,coverage=True)  # 将覆盖动作单独标记；这里的信息项为占位零，未做实际IG预测。
            else:  # 其余两种主动策略共享全域发现、选簇和局部候选生成。
                # 优先补齐少点簇；达到数量门限后转向姿态/模板仍不确定的簇。
                priorities=[]  # 局部阶段先比较簇优先级，再只为所选一个簇生成候选。
                for group in groups:  # 遍历当前选中的接触簇索引，逐项完成当前在全域发现与局部补采样之间调度并选择下一动作。
                    center=belief.points[group].mean(axis=0)  # 设置或计算当前点云均值或对象中心误差。
                    track_index=int(np.argmin([np.linalg.norm(t['center']-center) for t in belief.tracks])) if belief.tracks else -1  # 找与当前空间簇均值最近的拟合轨迹；无轨迹时用-1。
                    track=belief.tracks[track_index] if track_index>=0 else None  # 保留最近拟合轨迹供后续协方差、残差和确认状态检查。
                    visit=sum(np.linalg.norm(c.get('target_xy',c['pose'][:2])-center[:2])<11. for c in self.actions)  # 统计当前调度中心十一毫米邻域的历史目标次数。
                    priority=40./(len(group)+2.)+2./np.sqrt(visit+1.)+2.  # 少点簇、少访问簇具有更高基础优先级。
                    if track is not None and np.linalg.norm(track['center']-center)<8.:  # 仅在拟合轨迹中心距当前簇均值8毫米内时使用其定位质量。
                        estimate=next((e for e in belief.estimates if e['track']==track_index),None)  # 取该轨迹在首张未扰动MAP地图中的对象估计。
                        if estimate is not None:  # 该轨迹未被库存指派拒绝时才使用位姿不确定性。
                            pv=np.trace(estimate['covariance'][:3,:3])+20.*orientation_variance(estimate)  # 汇总平移方差及已剔除对称旋转的可观测方向方差。
                            priority+=min(2.,pv)-2.+min(2.,estimate['cost']*20.)  # 按位姿方差和拟合残差修正优先级，各修正均限制幅度。
                            if estimate.get('confirmed',False) and len(group)>=18:priority*=.04  # 接受且已有18个点的簇保留少量复查机会，将其优先级降至4%。
                    priorities.append(priority)  # 记录该空间簇的局部补采样优先级。
                group=groups[int(np.argmax(priorities))]  # 本步只围绕优先级最高的一个簇搜索局部动作。
                cloud=belief.points[group];center=cloud.mean(axis=0)  # 取所选簇点云并准备候选中心；高度随后会被固定终点覆盖。
                center[:2]=(np.max(cloud[:,:2],axis=0)+np.min(cloud[:,:2],axis=0))*.5  # 平面中心改用接触投影包围盒中点，减小单侧观测均值偏移。
                visit=sum(np.linalg.norm(c.get('target_xy',c['pose'][:2])-center[:2])<11. for c in self.actions)  # 统计当前调度中心十一毫米邻域的历史目标次数。
                # 黄金角环采样覆盖孔口、中心和外围，而非不断远离已有接触点。
                points=[]  # 准备十八个局部候选锥尖目标位置。
                extent=float(np.clip(np.max(np.ptp(cloud[:,:2],axis=0))*.5+1.,2.5,7.))  # 半个最大投影跨度加1毫米，并截断到2.5至7毫米。
                for j in range(18):  # 生成18个位置候选，并非18乘5个位置朝向组合。
                    angle=(visit+j)*2.399963  # 以黄金角和访问次数推进局部采样方位。
                    radius=[0.,.25,.5,.75,1.,1.25][(visit+j)%6]*extent  # 轮换中心至1.25倍尺度的六档半径，兼顾孔心和周边。
                    points.append(center+np.array([radius*np.cos(angle),radius*np.sin(angle),0.]))  # 在当前簇平面包围盒中心附近生成一个候选尖端目标。
                points=np.asarray(points);points[:,:2]=np.clip(points[:,:2],[1.,1.],[119.,79.])  # 限制尖端目标在探索范围内；不等于保证整个倾斜工具包围盒在域内。
                novelty=np.ones(len(points)) if not len(history) else np.clip(cKDTree(history).query(points[:,:2])[0]/2.,0.,1.)  # 距历史目标达到2毫米的新位置获得满额位置新颖性1。
                if self.method=='frontier':  # 局部前沿基线直接选择位置新颖性最高的候选。
                    index=int(np.argmax(novelty))  # 前沿基线不调用互信息预测器。
                    command=command_at(points[index],step,self.start_kind,visit%5)  # 前沿基线所选位置的倾角按访问次数轮换。
                    record=None  # 前沿基线不写入IG专用诊断。
                else:  # 其余两种主动策略共享全域发现、选簇和局部候选生成。
                    records=[];commands=[]  # IG分支缓存十八个候选的完整命令及效用分量。
                    for j,point in enumerate(points):  # 逐一评价当前簇的18个位置。
                        trial=command_at(point,step,self.start_kind,(visit+j)%5)  # 每位置绑定一个轮换倾角；没有对该位置穷举全部倾角。
                        mi,pose,distinct=self.information(trial)  # 预测联合假设互信息、局部位姿奖励与不同观测编码数。
                        score=mi+.10*pose+.5*novelty[j]  # 按互信息加0.10倍位姿项加0.5倍位置新颖性合成局部效用。
                        records.append(dict(mi=mi,pose=pose,novelty=float(novelty[j]),score=float(score),distinct=distinct,coverage=False))  # 保留当前候选的评分分量；这是局部预测而非全风险的实际下降量。
                        commands.append(trial)  # 保存与这份评分严格对应的候选动作。
                    index=int(np.argmax([r['score'] for r in records]));command=commands[index];record=records[index]  # 执行综合效用最大的一个候选，平分时取首项，并取其诊断。
            if self.method=='information_gain':self.decisions.append(record)  # 只有IG记录覆盖或局部动作的信息预测，用于后续诊断图。
        self.actions.append(command)  # 将最终命令加入历史，下一步覆盖与局部新颖性据此计算。
        return command  # 返回唯一一个待实际连续碰撞执行的动作。


def pose_error(estimated, true, kind):  # 评价中心误差和考虑形状对称性的角度误差。
    center = float(np.linalg.norm(estimated[:3]-true[:3]))  # 设置或计算当前点云均值或对象中心误差。
    if kind == 2:  # 球体全部旋转等价，只评价球心误差。
        return center, 0.  # 球体SO(3)旋转不可观测，整个旋转群视为等价。
    a, b = rotation(estimated[3:]), rotation(true[3:])  # 设置或计算当前凸片、边端点或第一组向量、另一个凸片、边端点或第二组向量。
    if kind in [0, 1]:  # 圆柱和圆锥忽略绕自身对称轴的旋转，仅比较轴方向。
        dot = np.dot(a[:, 2], b[:, 2])  # 设置或计算估计轴与真实轴的方向点积。
        if kind == 0:  # 等端圆柱还允许轴方向正负互换，圆锥则不能翻转。
            dot = abs(dot)  # 封闭等端圆柱的轴向正负也等价。
        angle = np.arccos(np.clip(dot, -1., 1.))  # 设置或计算旋转角或对称等价后的姿态误差。
    else:  # 处理前述条件不成立的另一分支。
        angle = np.arccos(np.clip((np.trace(a.T.dot(b))-1.)*.5, -1., 1.))  # 设置或计算旋转角或对称等价后的姿态误差。
    return center, float(np.rad2deg(angle))  # 返回评价中心误差和考虑形状对称性的角度误差的结果。


def evaluate(belief, scene):  # 离线使用真值评价MAP定位与接受判据。
    true = {site['kind']:site for site in scene}  # 设置或计算按模板编号索引的离线场景真值。
    correct, confirmed_correct, accepted, centers, angles = 0, 0, 0, [], []  # 设置或计算同时满足类型、凹凸角色、中心和角度容差的对象数量或标记、被接受且经离线真值确认正确的对象数、在线接受判据通过的对象数、面片中心或局部双簇中心、周向采样角。
    for estimate in belief.estimates:  # 遍历当前地图中的一个对象估计，逐项完成当前离线使用真值评价MAP定位与接受判据。
        error, angle = pose_error(estimate['pose'], true[estimate['kind']]['pose'], estimate['kind'])  # 设置或计算中心位置误差或曲线运行离散性、旋转角或对称等价后的姿态误差。
        centers.append(error)  # 将本项加入面片中心或局部双簇中心。
        angles.append(angle)  # 将本项加入周向采样角。
        passed=bool(error<1. and angle<5. and estimate['male']==true[estimate['kind']]['male'])  # 设置或计算当前对象是否通过离线完整定位标准。
        correct+=int(passed)  # 累计或修正同时满足类型、凹凸角色、中心和角度容差的对象数量或标记。
        accepted+=int(estimate.get('confirmed',False))  # 累计或修正在线接受判据通过的对象数。
        confirmed_correct+=int(passed and estimate.get('confirmed',False))  # 累计或修正被接受且经离线真值确认正确的对象数。
    return dict(located=correct, complete=correct==8, confirmed_located=confirmed_correct,  # 返回离线使用真值评价MAP定位与接受判据的结果。
                accepted=accepted, seen_estimates=len(belief.estimates),  # 续：补全返回给调用方的结果字段。
                center_error=float(np.mean(centers)) if centers else float('nan'),  # 续：补全返回给调用方的结果字段。
                angle_error=float(np.mean(angles)) if angles else float('nan'))  # 续：补全返回给调用方的结果字段。


def run_one(task):  # 运行一个种子、比例、策略和初始探针条件。
    """Large histories stay in memory; return compact curves and selected replay frames."""  # 说明当前模块或函数的用途，不参与数值计算。
    seed, ratio, method, budget, start_kind, example = task  # 设置或计算本次独立布局种子、凸体数量，对应孔数为八减该值、当前策略名称、每次实验的动作预算、第零步使用的原有探针类型、是否保留该运行的代表回放帧。
    scene = make_scene(seed, ratio)  # 设置或计算离线模拟器的固定真实场景。
    environment = collision_environment(scene)  # 设置或计算不向策略公开的真实碰撞材料凸片。
    material_checks=audit_material(scene,environment,seed)  # 设置或计算本次独立材料归属核对点数。
    belief = Belief()  # 设置或计算策略持有的在线估计状态。
    policy = Policy(method, seed, belief, start_kind)  # 设置或计算当前四方法策略实例。
    risk, located = [1.], [0]  # 设置或计算每步综合不确定性曲线、每步正确定位对象数量曲线。
    confirmed_located,accepted=[0],[0]  # 设置或计算每步接受且正确的对象数量曲线、在线接受判据通过的对象数。
    uncertainty = [dict(overall=1., association=1., pose=1., missing=1., partition=1., unexplained=1.)]  # 设置或计算每步五个分项及综合风险记录。
    first, frames = None, []  # 设置或计算首次有效接触时间比例或首次完整定位步数、仅在内存保留的代表回放帧。
    step_times, observations, contact_counts = [], 0, []  # 设置或计算各动作实际耗时列表、全部动作产生的特征接触点总数、每动作实际特征接触点数。
    max_penetration, max_residual, background, blocked = 0., 0., 0, 0  # 设置或计算运行中最大的数值交叠深度、运行中最大的特征边界残差、板面阻挡且没有特征点的动作总数、实际运动被环境提前阻挡的动作总数。
    started = time.perf_counter()  # 设置或计算整次运行或批次的高精度起始时刻。
    for step in range(budget):  # 完整执行固定动作预算，不因首次成功就提前终止统计。
        tick = time.perf_counter()  # 设置或计算当前动作或基准查询的起始时刻。
        command = policy.next(step)  # 设置或计算当前候选或最终执行的完整下降命令。
        observation, audit = query_scene(scene, command, environment=environment)  # 设置或计算只含接触点、实测停止位姿及阻挡反馈的公开观测、与公开观测隔离的材料和接触审计。
        max_penetration = max(max_penetration, audit['max_penetration'])  # 设置或计算运行中最大的数值交叠深度。
        max_residual = max(max_residual, audit['max_boundary_residual'])  # 设置或计算运行中最大的特征边界残差。
        background += int(audit['background_blocked'])  # 累计或修正板面阻挡且没有特征点的动作总数。
        blocked += int(observation['blocked'])  # 累计或修正实际运动被环境提前阻挡的动作总数。
        observations += len(observation['points'])  # 累计或修正全部动作产生的特征接触点总数。
        contact_counts.append(len(observation['points']))  # 将本项加入每动作实际特征接触点数。
        assert len(observation['points'])<=3  # 核对当前物理、数值或实验约束；失败时明确停止。
        command['executed_pose'] = observation['executed_pose'].copy()  # 在命令中保存实测停止位姿，供空闲证据和回放使用。
        observation['command']=command  # 把已知工具和执行命令附到公开观测，供空闲空间推断使用。
        u = belief.update(observation)  # 无论有没有新增对象接触，每步都更新估计与环境不确定性。
        evaluation = evaluate(belief, scene)  # 在独立离线通道用真值评价定位，结果不回传动作策略。
        risk.append(u['overall'])  # 将本项加入每步综合不确定性曲线。
        located.append(evaluation['located'])  # 将本项加入每步正确定位对象数量曲线。
        confirmed_located.append(evaluation['confirmed_located'])  # 将本项加入每步接受且正确的对象数量曲线。
        accepted.append(evaluation['accepted'])  # 将本项加入在线接受判据通过的对象数。
        uncertainty.append(u)  # 将本项加入每步五个分项及综合风险记录。
        if evaluation['complete'] and first is None:  # 只在第一次实际达到八对象定位容差时登记首次达标。
            first = step+1  # 把零起始循环索引转为人可读的动作步数。
        if example and (step%max(budget//24, 1)==0 or step==budget-1):  # 检查当前数据、几何或运行条件，选择相应处理分支。
            frames.append(dict(step=step+1, command=command, points=belief.points.copy(),  # 将本项加入仅在内存保留的代表回放帧。
                latest=observation['points'].copy(), start=audit['start_pose'],  # 续：补全将本项加入仅在内存保留的代表回放帧的参数。
                estimates=[dict(kind=e['kind'], pose=e['pose'].copy(), male=e['male'],confirmed=e.get('confirmed',False)) for e in belief.estimates],  # 续：补全将本项加入仅在内存保留的代表回放帧的参数。
                labels=belief.labels.copy()))  # 续：补全将本项加入仅在内存保留的代表回放帧的参数。
        step_times.append(time.perf_counter()-tick)  # 将本项加入各动作实际耗时列表。
    errors = []  # 设置或计算逐对象中心、方向、接触数量和接受状态的离线诊断。
    for site in scene:  # 预算结束后逐个真值对象归纳失败现象，诊断不参与在线动作选择。
        estimate = next((e for e in belief.estimates if e['kind']==site['kind']), None)  # 设置或计算当前地图中的一个对象估计。
        center, angle = pose_error(estimate['pose'], site['pose'], site['kind']) if estimate else (float('nan'), float('nan'))  # 设置或计算当前点云均值或对象中心误差、旋转角或对称等价后的姿态误差。
        observed = int(np.sum(np.abs(field(belief.points, site['kind'], site['pose']))<1e-5)) if len(belief.points) else 0  # 设置或计算当前统计量绝对值或真值模板上的接触数量。
        correct = bool(estimate is not None and center<1. and angle<5. and estimate['male']==site['male'])  # 设置或计算同时满足类型、凹凸角色、中心和角度容差的对象数量或标记。
        errors.append(dict(kind=site['kind'], male=site['male'], center=center, angle=angle, observed=observed,  # 将本项加入逐对象中心、方向、接触数量和接受状态的离线诊断。
            correct=correct,confirmed=bool(estimate is not None and estimate.get('confirmed',False))))  # 续：补全将本项加入逐对象中心、方向、接触数量和接受状态的离线诊断的参数。
    return dict(seed=seed, solid_count=ratio, method=method, start_kind=start_kind, budget=budget,  # 返回运行一个种子、比例、策略和初始探针条件的结果。
        risk=np.asarray(risk), located=np.asarray(located), first=first, final_complete=located[-1]==8,  # 返回完整预算内风险、正确数量曲线和真实首次达标步数，并单列末步成功。
        confirmed_located=np.asarray(confirmed_located),accepted=np.asarray(accepted),  # 同时保留接受且正确与全部被接受数量，以独立评价误确认。
        final_located=located[-1], uncertainty=uncertainty, risk_auc=float(np.trapz(risk)/budget),  # 保存末步正确数、逐步分项风险及按预算归一化的梯形风险面积。
        elapsed=time.perf_counter()-started, mean_step_seconds=float(np.mean(step_times)),  # 记录总运行耗时和每步平均耗时，供并发条件下的计算代价分析。
        retained_points=len(belief.points), raw_points=observations, contact_counts=contact_counts,  # 区分末态保留点数、累计原始特征点数与每动作实际点数。
        max_penetration=max_penetration, max_boundary_residual=max_residual,  # 返回真实执行的最大数值交叠与特征边界残差审计量。
        material_checks=material_checks,  # 记录本布局真实材料归属核对数量。
        background_blocked=background, blocked=blocked, decisions=policy.decisions,  # 返回无特征板面阻挡计数、全部阻挡计数与IG预测诊断。
        errors=errors, example=dict(scene=scene, frames=frames) if example else None)  # 逐对象离线诊断始终返回，真实场景与抽帧仅对代表运行保留在内存。


def finish(fig, output, name):  # 统一排版并保存PNG后关闭图形。
    fig.tight_layout()  # 自动调整图面留白和子图间距。
    fig.savefig(str(output/name), dpi=150)  # 将当前图保存为结果目录中的PNG。
    plt.close(fig)  # 释放当前图形或图像对象，避免批量绘图累积内存。


def representation_benchmark(output):  # 对同一多面体比较隐式场、点云和体素查询。
    """同时比较查询时间、构建时间、距离误差和载荷；不只比较理论复杂度。"""  # 说明当前模块或函数的用途，不参与数值计算。
    rng = np.random.RandomState(621)  # 设置或计算当前用途独立且可复现的随机数发生器。
    queries = rng.uniform(-11., 11., (3500, 3))  # 设置或计算表示基准共享的三千五百个查询点。
    kind = 7  # 设置或计算当前库存模板编号。
    # 基准中的点云/体素必须取自同一有限多面体；不混用旧圆滑曲面网格。
    surface=[]  # 设置或计算来自同一有限多面体边界的基准表面点。
    for part in POLY_TEMPLATES[kind]:  # 遍历当前基元或凸片，逐项完成当前对同一多面体比较隐式场、点云和体素查询。
        triangles=part['vertices'][part['faces']]  # 设置或计算三角剖分面片。
        for u in np.linspace(0.,1.,9):  # 遍历三角形第一个重心插值系数，构建统一多面体表面点云。
            for v in np.linspace(0.,1.-u,9):  # 遍历第二个重心插值系数，剩余系数为1减前两项。
                surface.extend((u*triangles[:,0]+v*triangles[:,1]+(1.-u-v)*triangles[:,2]).tolist())  # 把本轮生成的各项补入来自同一有限多面体边界的基准表面点。
    surface=np.asarray(surface)  # 设置或计算来自同一有限多面体边界的基准表面点。
    surface=surface[abs(poly_field(surface,kind))<1e-7]  # 设置或计算来自同一有限多面体边界的基准表面点。
    samples = voxel_unique(surface, .25, 12000)  # 设置或计算实测空闲样本或预测高度展开的探针点集。
    tick = time.perf_counter()  # 设置或计算当前动作或基准查询的起始时刻。
    tree = cKDTree(samples)  # 设置或计算表面点云或历史动作的近邻索引。
    tree_build = time.perf_counter()-tick  # 设置或计算构建点云近邻索引的实测耗时。
    tick = time.perf_counter()  # 设置或计算当前动作或基准查询的起始时刻。
    exact = np.abs(field(queries, kind))  # 设置或计算多面体隐式场绝对值基准，非处处精确欧氏距离。
    analytic_time = time.perf_counter()-tick  # 设置或计算半空间CSG场的查询耗时。
    tick = time.perf_counter()  # 设置或计算当前动作或基准查询的起始时刻。
    cloud_distance = tree.query(queries)[0]  # 设置或计算点云近邻查询距离。
    cloud_time = time.perf_counter()-tick  # 设置或计算点云近邻查询耗时。
    side = 64  # 设置或计算体素栅格每轴采样数量。
    axis = np.linspace(-12., 12., side)  # 设置或计算当前分离轴、坐标索引或绘图坐标轴。
    tick = time.perf_counter()  # 设置或计算当前动作或基准查询的起始时刻。
    grid_points = np.stack(np.meshgrid(axis, axis, axis, indexing='ij'), axis=-1)  # 设置或计算三维体素中心查询坐标。
    grid = field(grid_points, kind).astype(np.float32)  # 设置或计算公开覆盖栅格或基准体素隐式场。
    voxel_build = time.perf_counter()-tick  # 设置或计算构建体素场的实测耗时。
    tick = time.perf_counter()  # 设置或计算当前动作或基准查询的起始时刻。
    voxel_distance = np.abs(map_coordinates(grid, ((queries+12.)*(side-1)/24.).T, order=1, mode='nearest'))  # 设置或计算线性插值得到的体素场绝对值。
    voxel_time = time.perf_counter()-tick  # 设置或计算体素插值查询耗时。
    rows = [dict(name='Halfspace CSG', milliseconds=analytic_time*1000., build_ms=0.,  # 设置或计算完整运行的内存结果或表示基准记录。
                 kib=sum(value.nbytes for part in POLY_TEMPLATES[kind] for value in part.values()  # 续：构造完整运行的内存结果或表示基准记录的参数或元素。
                         if isinstance(value,np.ndarray))/1024., error=0.),  # 续：构造完整运行的内存结果或表示基准记录的参数或元素。
            dict(name='Surface cloud + KD', milliseconds=cloud_time*1000., build_ms=tree_build*1000.,  # 续：构造完整运行的内存结果或表示基准记录的参数或元素。
                 kib=samples.nbytes/1024., error=float(np.mean(abs(cloud_distance-exact)))),  # 续：构造完整运行的内存结果或表示基准记录的参数或元素。
            dict(name='64 cubed SDF', milliseconds=voxel_time*1000., build_ms=voxel_build*1000.,  # 续：构造完整运行的内存结果或表示基准记录的参数或元素。
                 kib=grid.nbytes/1024., error=float(np.mean(abs(voxel_distance-exact))))]  # 续：构造完整运行的内存结果或表示基准记录的参数或元素。
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))  # 设置或计算当前离线绘图对象、当前图的多个坐标轴。
    for ax, key, label in zip(axes, ['milliseconds', 'kib', 'error'],  # 遍历当前绘图坐标轴、探针缓存键或当前统计指标名、当前图的指标轴标签，逐项完成当前对同一多面体比较隐式场、点云和体素查询。
                              ['3500 distance queries [ms]', 'Data payload [KiB, excludes index]', 'MAE versus analytic field [mm]']):  # 续：确定当前循环的数据范围或参数。
        ax.bar(range(3), [row[key] for row in rows], color=['#438a68', '#6388ad', '#d49a35'])  # 绘制分组或方法对照柱状图。
        ax.set_xticks(range(3))  # 设置当前统计图的坐标范围、标签或刻度，使图示对应实际统计量。
        ax.set_xticklabels([row['name'] for row in rows], rotation=20, ha='right', fontsize=8)  # 设置当前统计图的坐标范围、标签或刻度，使图示对应实际统计量。
        ax.set_ylabel(label)  # 设置当前统计图的坐标范围、标签或刻度，使图示对应实际统计量。
    finish(fig, output, 'representation_benchmark.png')  # 统一排版并保存PNG后关闭图形。
    return rows  # 返回对同一多面体比较隐式场、点云和体素查询的结果。


def poly_wire(axis, polygons, color, alpha=1., linewidth=.65, zfilter=None):  # 绘制经高度半空间裁剪的实体棱线。
    """独立、连续的实体棱线；不再用稀疏散点伪装几何轮廓。"""  # 说明当前模块或函数的用途，不参与数值计算。
    segments = []  # 设置或计算待绘制的真实棱线段集合。
    for poly in polygons:  # 遍历待展示的每一个凸多面体。
        for a, b in poly['edges']:  # 遍历当前凸片、边端点或第一组向量、另一个凸片、边端点或第二组向量，逐项完成当前绘制经高度半空间裁剪的实体棱线。
            segment = poly['vertices'][[a,b]]  # 设置或计算当前待裁剪或绘制的棱线段。
            if zfilter is not None:  # 检查当前数据、几何或运行条件，选择相应处理分支。
                keep = segment[:,2]*zfilter>=0.  # 设置或计算保留真实外表面或有效半空间的掩码。
                if not np.any(keep):  # 检查当前数据、几何或运行条件，选择相应处理分支。
                    continue  # 跳过无效或无需进一步处理的当前项。
                if not np.all(keep):  # 检查当前数据、几何或运行条件，选择相应处理分支。
                    i = int(np.where(~keep)[0][0])  # 设置或计算当前元素索引。
                    t = segment[0,2]/(segment[0,2]-segment[1,2])  # 设置或计算当前凸片对首次接触时间比例。
                    segment[i] = segment[0]+t*(segment[1]-segment[0])  # 设置或计算当前待裁剪或绘制的棱线段的相应位置。
            segments.append(segment)  # 将本项加入待绘制的真实棱线段集合。
    axis.add_collection3d(Line3DCollection(segments, colors=color, linewidths=linewidth, alpha=alpha))  # 把真实实体棱线段集合加入三维坐标系。


def axes_3d(axis, local=None):  # 设置全局或局部三维坐标范围与视角。
    if local is None:  # 检查当前数据、几何或运行条件，选择相应处理分支。
        axis.set(xlim=(0,120),ylim=(0,80),zlim=(-20,30))  # 设置当前统计图的坐标范围、标签或刻度，使图示对应实际统计量。
    else:  # 处理前述条件不成立的另一分支。
        lo, hi = local  # 设置或计算局部展示范围下界、局部展示范围上界。
        center = (lo+hi)*.5  # 设置或计算当前点云均值或对象中心误差。
        radius = max(np.max(hi-lo)*.6, 5.)  # 设置或计算基元半径或当前局部采样半径。
        axis.set(xlim=(center[0]-radius,center[0]+radius),ylim=(center[1]-radius,center[1]+radius),  # 设置当前统计图的坐标范围、标签或刻度，使图示对应实际统计量。
                 zlim=(center[2]-radius,center[2]+radius))  # 续：补全设置当前统计图的坐标范围、标签或刻度，使图示对应实际统计量的参数。
    axis.set(xlabel='x [mm]',ylabel='y [mm]',zlabel='z [mm]')  # 设置当前统计图的坐标范围、标签或刻度，使图示对应实际统计量。
    axis.view_init(32,-58)  # 统一三维图的观察仰角和方位角。
    axis.tick_params(labelsize=7)  # 设置三维图刻度字号以减少遮挡。


def draw_scene(axis, scene, estimates=None, points=None, labels=None, command=None):  # 组合绘制真实场景、估计轮廓、点云与探针中心。
    for site in scene:  # 遍历当前真实环境对象，仅在模拟器或离线评价中读取，逐项完成当前组合绘制真实场景、估计轮廓、点云与探针中心。
        polygons = [move_poly(p, site['pose']) for p in POLY_TEMPLATES[site['kind']]]  # 设置或计算刚性变换后的绘图凸片集合。
        poly_wire(axis, polygons, '#31556c' if site['male'] else '#ae6d30', .7, .6,  # 绘制经高度半空间裁剪的实体棱线。
                  1. if site['male'] else -1.)  # 续：补全绘制经高度半空间裁剪的实体棱线的参数。
        axis.text(site['pose'][0],site['pose'][1],19.,str(site['kind']),fontsize=8)  # 给环境对象标出模板编号，标签仅用于离线展示。
    if points is not None and len(points):  # 检查当前数据、几何或运行条件，选择相应处理分支。
        axis.scatter(points[:,0],points[:,1],points[:,2],c=labels,cmap='tab10',vmin=-1,vmax=8,  # 绘制接触点或指标关系散点。
                     s=14,edgecolors='k',linewidths=.15,depthshade=False)  # 续：补全绘制接触点或指标关系散点的参数。
    if estimates:  # 检查当前数据、几何或运行条件，选择相应处理分支。
        for estimate in estimates:  # 遍历当前地图中的一个对象估计，逐项完成当前组合绘制真实场景、估计轮廓、点云与探针中心。
            polygons = [move_poly(p,estimate['pose']) for p in POLY_TEMPLATES[estimate['kind']]]  # 设置或计算刚性变换后的绘图凸片集合。
            poly_wire(axis,polygons,'#c23149',.9,.9)  # 绘制经高度半空间裁剪的实体棱线。
    if command is not None:  # 检查当前数据、几何或运行条件，选择相应处理分支。
        pose = command.get('executed_pose',command['pose'])  # 设置或计算平移与旋转向量组成的六维位姿。
        axis.scatter([pose[0]],[pose[1]],[pose[2]],c='#e5a629',s=65,edgecolors='k',depthshade=False)  # 绘制接触点或指标关系散点。
    axes_3d(axis)  # 设置全局或局部三维坐标范围与视角。


def geometry_gallery(output, scene):  # 逐类展示当前凹凸配置的环境几何。
    fig = plt.figure(figsize=(13,9))  # 设置或计算当前离线绘图对象。
    for i,site in enumerate(sorted(scene,key=lambda x:x['kind'])):  # 遍历当前元素索引、当前真实环境对象，仅在模拟器或离线评价中读取，逐项完成当前逐类展示当前凹凸配置的环境几何。
        axis=fig.add_subplot(2,4,i+1,projection='3d')  # 设置或计算当前分离轴、坐标索引或绘图坐标轴。
        pose=site['pose'].copy(); pose[:3]=[0.,0.,2. if site['male'] else -2.]  # 设置或计算平移与旋转向量组成的六维位姿的相应位置。
        polygons=[move_poly(p,pose) for p in POLY_TEMPLATES[site['kind']]]  # 设置或计算刚性变换后的绘图凸片集合。
        poly_wire(axis,polygons,'#31556c' if site['male'] else '#ae6d30',1.,.85,  # 绘制经高度半空间裁剪的实体棱线。
                  1. if site['male'] else -1.)  # 续：补全绘制经高度半空间裁剪的实体棱线的参数。
        axes_3d(axis,(np.array([-12.,-12.,-15.]),np.array([12.,12.,15.])))  # 设置全局或局部三维坐标范围与视角。
        axis.set_title('{}: {}\n{}'.format(site['kind'],NAMES[site['kind']],  # 标注当前图的实验条件、几何角色或评价指标。
            'solid above plate' if site['male'] else 'cavity below plate'),fontsize=9)  # 续：补全标注当前图的实验条件、几何角色或评价指标的参数。
    finish(fig,output,'environment_geometry.png')  # 统一排版并保存PNG后关闭图形。


def tool_gallery(output):  # 展示八类探针的公头与母头外壳内腔。
    fig=plt.figure(figsize=(18,8))  # 设置或计算当前离线绘图对象。
    for kind in range(8):  # 遍历当前库存模板编号，逐项完成当前展示八类探针的公头与母头外壳内腔。
        for row,female in enumerate([False,True]):  # 每个模板分别画公头和母头；这里只是几何展示，不表示运行中切换工具。
            axis=fig.add_subplot(2,8,row*8+kind+1,projection='3d')  # 设置或计算当前分离轴、坐标索引或绘图坐标轴。
            if not female:  # 检查当前数据、几何或运行条件，选择相应处理分支。
                poly_wire(axis,POLY_TEMPLATES[kind],'#337b9a',1.,.7)  # 绘制经高度半空间裁剪的实体棱线。
            else:  # 处理前述条件不成立的另一分支。
                outer=primitive_poly(primitive('cylinder',14.,7.,(0.,0.,7.)))  # 设置或计算母头外圆柱几何。
                poly_wire(axis,[outer],'#b48225',.6,.6)  # 绘制经高度半空间裁剪的实体棱线。
                # 清晰展示内腔，不把数百凸分片的内部裁剪面画成外壳。
                poly_wire(axis,POLY_TEMPLATES[kind],'#b43b57',1.,.65,zfilter=1.)  # 绘制经高度半空间裁剪的实体棱线。
            axes_3d(axis,(np.array([-15.,-15.,-8.]),np.array([15.,15.,16.])))  # 设置全局或局部三维坐标范围与视角。
            axis.set_title('{}\n{}'.format(NAMES[kind],'female shell + cavity' if female else 'male tool'),fontsize=8)  # 标注当前图的实验条件、几何角色或评价指标。
            axis.set_xticklabels([]);axis.set_yticklabels([]);axis.set_zticklabels([])  # 设置当前统计图的坐标范围、标签或刻度，使图示对应实际统计量。
    finish(fig,output,'probe_geometry.png')  # 统一排版并保存PNG后关闭图形。


def replay_frame(row,index):  # 绘制环境、实际探针、新增接触和估计的四窗回放帧。
    frame=row['example']['frames'][index]  # 设置或计算当前代表运行的抽样回放帧。
    scene=row['example']['scene']  # 设置或计算离线模拟器的固定真实场景。
    fig=plt.figure(figsize=(12,9),dpi=75)  # 设置或计算当前离线绘图对象。
    axis=fig.add_subplot(2,2,1,projection='3d')  # 设置或计算当前分离轴、坐标索引或绘图坐标轴。
    draw_scene(axis,scene,command=frame['command'])  # 组合绘制真实场景、估计轮廓、点云与探针中心。
    axis.set_title('A | Environment only + actual tool center',fontsize=10)  # 标注当前图的实验条件、几何角色或评价指标。
    axis=fig.add_subplot(2,2,2,projection='3d')  # 设置或计算当前分离轴、坐标索引或绘图坐标轴。
    pose=frame['command']['executed_pose']  # 设置或计算平移与旋转向量组成的六维位姿。
    kind,female=frame['command']['kind'],frame['command']['female']  # 设置或计算当前库存模板编号、探针是否为母头，当前动作生成固定为公头。
    if female:  # 检查当前数据、几何或运行条件，选择相应处理分支。
        outer=primitive_poly(primitive('cylinder',14.,7.,(0.,0.,7.)))  # 设置或计算母头外圆柱几何。
        poly_wire(axis,[move_poly(outer,pose)],'#a87722',.85,1.)  # 绘制经高度半空间裁剪的实体棱线。
        poly_wire(axis,[move_poly(p,pose) for p in POLY_TEMPLATES[kind]],'#b83b56',.9,.65)  # 绘制经高度半空间裁剪的实体棱线。
    else:  # 处理前述条件不成立的另一分支。
        poly_wire(axis,[move_poly(p,pose) for p in POLY_TEMPLATES[kind]],'#bd8c20',1.,1.1)  # 绘制经高度半空间裁剪的实体棱线。
    if len(frame['latest']):  # 检查当前数据、几何或运行条件，选择相应处理分支。
        cloud=frame['latest'];axis.scatter(cloud[:,0],cloud[:,1],cloud[:,2],c='red',s=90,marker='*',depthshade=False)  # 绘制接触点或指标关系散点。
    axes_3d(axis,(pose[:3]-[16.,16.,10.],pose[:3]+[16.,16.,17.]))  # 设置全局或局部三维坐标范围与视角。
    axis.set_title('B | Executed tool + exact new contacts ({})'.format(len(frame['latest'])),fontsize=10)  # 标注当前图的实验条件、几何角色或评价指标。
    axis=fig.add_subplot(2,2,3,projection='3d')  # 设置或计算当前分离轴、坐标索引或绘图坐标轴。
    cloud=frame['points']  # 设置或计算当前接触簇或待展示点云。
    if len(cloud):  # 检查当前数据、几何或运行条件，选择相应处理分支。
        axis.scatter(cloud[:,0],cloud[:,1],cloud[:,2],c=frame['labels'],cmap='tab10',vmin=-1,vmax=8,  # 绘制接触点或指标关系散点。
                     s=25,edgecolors='k',linewidths=.2,depthshade=False)  # 续：补全绘制接触点或指标关系散点的参数。
    axes_3d(axis)  # 设置全局或局部三维坐标范围与视角。
    axis.set_title('C | Accumulated contact cloud (no true contours)',fontsize=10)  # 标注当前图的实验条件、几何角色或评价指标。
    axis=fig.add_subplot(2,2,4,projection='3d')  # 设置或计算当前分离轴、坐标索引或绘图坐标轴。
    for estimate in frame['estimates']:  # 遍历当前地图中的一个对象估计，逐项完成当前绘制环境、实际探针、新增接触和估计的四窗回放帧。
        color=plt.cm.tab10(estimate['kind']/9.)  # 设置或计算当前模板的展示颜色。
        poly_wire(axis,[move_poly(p,estimate['pose']) for p in POLY_TEMPLATES[estimate['kind']]],color,.9,.8)  # 绘制经高度半空间裁剪的实体棱线。
        selected=cloud[frame['labels']==estimate['kind']]  # 设置或计算均匀裁减后的点集或当前统计条件子集。
        if len(selected):  # 检查当前数据、几何或运行条件，选择相应处理分支。
            axis.scatter(selected[:,0],selected[:,1],selected[:,2],c=[color],s=30,edgecolors='k',linewidths=.25,depthshade=False)  # 绘制接触点或指标关系散点。
    axes_3d(axis)  # 设置全局或局部三维坐标范围与视角。
    axis.set_title('D | Estimated shapes + assigned cloud (no truth)',fontsize=10)  # 标注当前图的实验条件、几何角色或评价指标。
    fig.suptitle('{} | step {} | holes:solids = {}:{} | tool {}'.format(row['method'],frame['step'],  # 为整张回放图标明策略、步数、凹凸比例与工具。
        8-row['solid_count'],row['solid_count'],NAMES[kind]),fontsize=12)  # 续：补全为整张回放图标明策略、步数、凹凸比例与工具的参数。
    fig.tight_layout(rect=[0,0,1,.96])  # 自动调整图面留白和子图间距。
    return fig  # 返回绘制环境、实际探针、新增接触和估计的四窗回放帧的结果。


def plot_examples(output,rows):  # 为代表运行保存末态对照、回放GIF及细节图。
    examples=[row for row in rows if row['example'] is not None]  # 设置或计算具有代表回放数据的运行记录。
    if not examples:  # 检查当前数据、几何或运行条件，选择相应处理分支。
        return  # 返回为代表运行保存末态对照、回放GIF及细节图的结果。
    # 总目录也只展示同一比例下的各方法，避免子集运行时重复覆盖同名动图。
    anchor=examples[0]['solid_count']  # 设置或计算根目录代表图使用的凹凸比例。
    examples=[row for row in examples if row['solid_count']==anchor]  # 设置或计算具有代表回放数据的运行记录。
    geometry_gallery(output,examples[0]['example']['scene'])  # 逐类展示当前凹凸配置的环境几何。
    count=min(4,len(examples));columns=min(2,count);panels=(count+columns-1)//columns  # 设置或计算末态对照图的行数。
    fig=plt.figure(figsize=(7*columns,5*panels))  # 设置或计算当前离线绘图对象。
    for i,row in enumerate(examples[:4]):  # 遍历当前元素索引、匈牙利指派的行号或一条完整运行记录，逐项完成当前为代表运行保存末态对照、回放GIF及细节图。
        axis=fig.add_subplot(panels,columns,i+1,projection='3d')  # 设置或计算当前分离轴、坐标索引或绘图坐标轴。
        frame=row['example']['frames'][-1]  # 设置或计算当前代表运行的抽样回放帧。
        draw_scene(axis,row['example']['scene'],frame['estimates'],frame['points'],frame['labels'],frame['command'])  # 组合绘制真实场景、估计轮廓、点云与探针中心。
        axis.set_title('{} | located {}/8'.format(row['method'],row['final_located']))  # 标注当前图的实验条件、几何角色或评价指标。
    finish(fig,output,'scene_comparison.png')  # 统一排版并保存PNG后关闭图形。
    for row in examples[:4]:  # 遍历匈牙利指派的行号或一条完整运行记录，逐项完成当前为代表运行保存末态对照、回放GIF及细节图。
        frames=[]  # 设置或计算仅在内存保留的代表回放帧。
        try:  # 尝试构造凸包，显式处理数值退化而不静默丢失材料。
            for index in range(len(row['example']['frames'])):  # 遍历当前候选、面片、回放帧或采样层编号，逐项完成当前为代表运行保存末态对照、回放GIF及细节图。
                fig=replay_frame(row,index)  # 设置或计算当前离线绘图对象。
                fig.canvas.draw()  # 渲染回放画布，准备提取RGB帧。
                bitmap=Image.frombytes('RGB',fig.canvas.get_width_height(),fig.canvas.tostring_rgb())  # 设置或计算从画布抓取的RGB位图。
                frames.append(bitmap.convert('P',palette=Image.ADAPTIVE,colors=128))  # 将本项加入仅在内存保留的代表回放帧。
                bitmap.close();plt.close(fig)  # 释放当前图形或图像对象，避免批量绘图累积内存。
            frames[0].save(str(output/('exploration_'+row['method']+'.gif')),save_all=True,  # 把内存抽帧编码为可循环播放的GIF。
                           append_images=frames[1:],duration=240,loop=0,optimize=True)  # 续：补全把内存抽帧编码为可循环播放的GIF的参数。
            fig=replay_frame(row,len(row['example']['frames'])-1)  # 设置或计算当前离线绘图对象。
            fig.savefig(str(output/('detail_'+row['method']+'.png')),dpi=115)  # 将当前图保存为结果目录中的PNG。
            plt.close(fig)  # 释放当前图形或图像对象，避免批量绘图累积内存。
        finally:  # 无论GIF编码是否成功都释放已经创建的图像帧。
            for frame in frames:frame.close()  # 释放当前图形或图像对象，避免批量绘图累积内存。


def summary_plots(output, rows, budget, ratios):  # 按真实运行数据绘制定位、风险和代价统计图。
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))  # 设置或计算当前离线绘图对象、当前图的多个坐标轴。
    for method in METHODS:  # 遍历当前策略名称，逐项完成当前按真实运行数据绘制定位、风险和代价统计图。
        selected = [row for row in rows if row['method']==method]  # 设置或计算均匀裁减后的点集或当前统计条件子集。
        for ax, key in zip(axes[:2], ['risk', 'located']):  # 遍历当前绘图坐标轴、探针缓存键或当前统计指标名，逐项完成当前按真实运行数据绘制定位、风险和代价统计图。
            values = np.array([row[key] for row in selected])  # 设置或计算当前条件全部运行的曲线或标量集合。
            mean = values.mean(axis=0)  # 设置或计算运行曲线在同一步的平均值。
            # 条件共享种子，阴影仅描述运行离散性，不冒充独立布局置信区间。
            error = values.std(axis=0)  # 设置或计算中心位置误差或曲线运行离散性。
            ax.plot(range(budget+1), mean, color=COLORS[method], label=method)  # 绘制当前指标的曲线。
            ax.fill_between(range(budget+1), mean-error, mean+error, color=COLORS[method], alpha=.1)  # 以阴影展示运行标准差，不当作独立布局置信区间。
        first = [row['first'] if row['first'] is not None else budget+1 for row in selected]  # 设置或计算首次有效接触时间比例或首次完整定位步数。
        axes[2].bar(METHODS.index(method), np.mean(first), color=COLORS[method])  # 绘制分组或方法对照柱状图。
    axes[0].set(xlabel='Actions', ylabel='Internal composite uncertainty')  # 设置当前统计图的坐标范围、标签或刻度，使图示对应实际统计量。
    axes[1].set(xlabel='Actions', ylabel='Correct shape and symmetry-aware pose / 8')  # 设置当前统计图的坐标范围、标签或刻度，使图示对应实际统计量。
    axes[2].set(xticks=range(len(METHODS)), ylabel='First all-object localization, failures = B+1')  # 设置当前统计图的坐标范围、标签或刻度，使图示对应实际统计量。
    axes[2].set_xticklabels(METHODS, rotation=25, ha='right')  # 设置当前统计图的坐标范围、标签或刻度，使图示对应实际统计量。
    axes[0].legend(fontsize=8)  # 显示当前方法或MAP与接受结果的图例。
    finish(fig, output, 'overall_comparison.png')  # 统一排版并保存PNG后关闭图形。
    fig,axes=plt.subplots(1,3,figsize=(14,4))  # 设置或计算当前离线绘图对象、当前图的多个坐标轴。
    for method in METHODS:  # 遍历当前策略名称，逐项完成当前按真实运行数据绘制定位、风险和代价统计图。
        group=[r for r in rows if r['method']==method]  # 取当前方法的全部运行记录，这里的group不是接触点簇。
        correct=np.array([r['located'] for r in group])  # 设置或计算同时满足类型、凹凸角色、中心和角度容差的对象数量或标记。
        confirmed=np.array([r['confirmed_located'] for r in group])  # 设置或计算每步接受且正确的对象数量曲线。
        accepted=np.array([r['accepted'] for r in group])  # 设置或计算在线接受判据通过的对象数。
        axes[0].plot(range(budget+1),correct.mean(axis=0),c=COLORS[method],label=method+' MAP')  # 绘制当前指标的曲线。
        axes[0].plot(range(budget+1),confirmed.mean(axis=0),'--',c=COLORS[method],label=method+' accepted')  # 绘制当前指标的曲线。
        axes[1].plot(range(budget+1),(accepted-confirmed).mean(axis=0),c=COLORS[method],label=method)  # 绘制当前指标的曲线。
        x=METHODS.index(method)  # 设置或计算当前横向坐标或并查集根节点。
        axes[2].bar(x-.15,float(correct[:,-1].mean()),width=.3,color=COLORS[method])  # 绘制分组或方法对照柱状图。
        axes[2].bar(x+.15,float(confirmed[:,-1].mean()),width=.3,color=COLORS[method],alpha=.45)  # 绘制分组或方法对照柱状图。
    axes[0].set(xlabel='Actions',ylabel='Correct objects / 8')  # 设置当前统计图的坐标范围、标签或刻度，使图示对应实际统计量。
    axes[0].legend(fontsize=6)  # 显示当前方法或MAP与接受结果的图例。
    axes[1].set(xlabel='Actions',ylabel='Accepted but incorrect objects / 8')  # 设置当前统计图的坐标范围、标签或刻度，使图示对应实际统计量。
    axes[2].set(ylabel='Final correct MAP / accepted',xticks=range(len(METHODS)))  # 设置当前统计图的坐标范围、标签或刻度，使图示对应实际统计量。
    axes[2].set_xticklabels(METHODS,rotation=20,ha='right',fontsize=8)  # 设置当前统计图的坐标范围、标签或刻度，使图示对应实际统计量。
    finish(fig,output,'localization_reliability.png')  # 统一排版并保存PNG后关闭图形。
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))  # 设置或计算当前离线绘图对象、当前图的多个坐标轴。
    for axis, key in zip(axes.ravel(), ['overall', 'association', 'pose', 'missing', 'partition', 'unexplained']):  # 遍历当前分离轴、坐标索引或绘图坐标轴、探针缓存键或当前统计指标名，逐项完成当前按真实运行数据绘制定位、风险和代价统计图。
        for method in METHODS:  # 遍历当前策略名称，逐项完成当前按真实运行数据绘制定位、风险和代价统计图。
            data = np.array([[u[key] for u in row['uncertainty']] for row in rows if row['method']==method])  # 设置或计算某个不确定性分项的跨运行曲线。
            axis.plot(range(budget+1), data.mean(axis=0), c=COLORS[method], label=method)  # 绘制当前指标的曲线。
        axis.set(title=key, xlabel='Actions')  # 设置当前统计图的坐标范围、标签或刻度，使图示对应实际统计量。
    axes[0, 0].legend(fontsize=7)  # 显示当前方法或MAP与接受结果的图例。
    finish(fig, output, 'uncertainty_components.png')  # 统一排版并保存PNG后关闭图形。
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))  # 设置或计算当前离线绘图对象、当前图的多个坐标轴。
    for method in METHODS:  # 遍历当前策略名称，逐项完成当前按真实运行数据绘制定位、风险和代价统计图。
        groups = [[row for row in rows if row['method']==method and row['solid_count']==ratio] for ratio in ratios]  # 设置或计算动态生成的接触簇索引集合。
        ys = [[np.mean([row['final_complete'] for row in group]) for group in groups],  # 设置或计算各比例成功率、正确数量和风险面积的汇总。
              [np.mean([row['final_located'] for row in group]) for group in groups],  # 续：构造各比例成功率、正确数量和风险面积的汇总的参数或元素。
              [np.mean([row['risk_auc'] for row in group]) for group in groups]]  # 续：构造各比例成功率、正确数量和风险面积的汇总的参数或元素。
        for axis, y in zip(axes, ys):  # 遍历当前分离轴、坐标索引或绘图坐标轴、当前纵向坐标或相邻并查集根节点，逐项完成当前按真实运行数据绘制定位、风险和代价统计图。
            axis.plot(ratios, y, 'o-', c=COLORS[method], label=method)  # 绘制当前指标的曲线。
    for axis, label in zip(axes, ['All-eight localization fraction', 'Correctly localized objects / 8', 'Internal risk AUC']):  # 遍历当前分离轴、坐标索引或绘图坐标轴、当前图的指标轴标签，逐项完成当前按真实运行数据绘制定位、风险和代价统计图。
        axis.set(xlabel='Solids (holes = 8 - solids)', ylabel=label, xticks=ratios)  # 设置当前统计图的坐标范围、标签或刻度，使图示对应实际统计量。
    axes[0].legend(fontsize=7)  # 显示当前方法或MAP与接受结果的图例。
    finish(fig, output, 'ratio_comparison.png')  # 统一排版并保存PNG后关闭图形。
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))  # 设置或计算当前离线绘图对象、当前图的多个坐标轴。
    for axis, key, label in zip(axes, ['mean_step_seconds', 'retained_points'], ['Mean seconds / action', 'Retained voxel points']):  # 遍历当前分离轴、坐标索引或绘图坐标轴、探针缓存键或当前统计指标名、当前图的指标轴标签，逐项完成当前按真实运行数据绘制定位、风险和代价统计图。
        axis.bar(range(len(METHODS)), [np.mean([row[key] for row in rows if row['method']==method]) for method in METHODS], color=[COLORS[m] for m in METHODS])  # 绘制分组或方法对照柱状图。
        axis.set_xticks(range(len(METHODS)))  # 设置当前统计图的坐标范围、标签或刻度，使图示对应实际统计量。
        axis.set_xticklabels(METHODS, rotation=20, ha='right')  # 设置当前统计图的坐标范围、标签或刻度，使图示对应实际统计量。
        axis.set_ylabel(label)  # 设置当前统计图的坐标范围、标签或刻度，使图示对应实际统计量。
    finish(fig, output, 'runtime_and_memory.png')  # 统一排版并保存PNG后关闭图形。
    ig = [decision for row in rows if row['method']=='information_gain' for decision in row['decisions']]  # 设置或计算信息增益运行的动作诊断或当前配对IG记录。
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))  # 设置或计算当前离线绘图对象、当前图的多个坐标轴。
    if ig:  # 检查当前数据、几何或运行条件，选择相应处理分支。
        axes[0].hist([d['mi'] for d in ig], bins=20, color=COLORS['information_gain'])  # 统计所选动作预测信息的分布。
        axes[0].set(xlabel='Predicted discrete map MI [nats]', ylabel='Executed actions')  # 设置当前统计图的坐标范围、标签或刻度，使图示对应实际统计量。
        axes[1].scatter([d['pose'] for d in ig], [d['mi'] for d in ig], s=8, alpha=.3)  # 绘制接触点或指标关系散点。
        axes[1].set(xlabel='Local Gaussian pose information [nats]', ylabel='Discrete map MI [nats]')  # 设置当前统计图的坐标范围、标签或刻度，使图示对应实际统计量。
    finish(fig, output, 'information_gain_diagnostics.png')  # 统一排版并保存PNG后关闭图形。
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))  # 设置或计算当前离线绘图对象、当前图的多个坐标轴。
    for method in METHODS:  # 遍历当前策略名称，逐项完成当前按真实运行数据绘制定位、风险和代价统计图。
        error_rows = [e for row in rows if row['method']==method for e in row['errors']]  # 设置或计算某种方法的全部逐对象离线评价。
        rates = [np.mean([e['correct'] for e in error_rows if e['kind']==kind]) for kind in range(8)]  # 设置或计算八类模板各自的正确定位比例。
        axes[0].plot(range(8), rates, 'o-', color=COLORS[method], label=method)  # 绘制当前指标的曲线。
        mode = [sum(row['contact_counts'].count(count) for row in rows if row['method']==method) for count in range(4)]  # 设置或计算每动作零至三接触点的数量直方统计。
        axes[1].bar(np.arange(4)+(METHODS.index(method)-1.5)*.19, mode, width=.18, color=COLORS[method], label=method)  # 绘制分组或方法对照柱状图。
    axes[0].set_xticks(range(8))  # 设置当前统计图的坐标范围、标签或刻度，使图示对应实际统计量。
    axes[0].set_xticklabels(NAMES, rotation=35, ha='right', fontsize=8)  # 设置当前统计图的坐标范围、标签或刻度，使图示对应实际统计量。
    axes[0].set_ylabel('Correctly localized fraction per template')  # 设置当前统计图的坐标范围、标签或刻度，使图示对应实际统计量。
    axes[0].legend(fontsize=7)  # 显示当前方法或MAP与接受结果的图例。
    axes[1].set_xticks(range(4))  # 设置当前统计图的坐标范围、标签或刻度，使图示对应实际统计量。
    axes[1].set_xticklabels(['0','1','2','3'])  # 设置当前统计图的坐标范围、标签或刻度，使图示对应实际统计量。
    axes[1].set_ylabel('Actions by number of exact contacts')  # 设置当前统计图的坐标范围、标签或刻度，使图示对应实际统计量。
    finish(fig, output, 'shape_and_contact_diagnostics.png')  # 统一排版并保存PNG后关闭图形。
    fig, axes = plt.subplots(1, len(sorted({r['start_kind'] for r in rows})), figsize=(11, 4), squeeze=False)  # 设置或计算当前离线绘图对象、当前图的多个坐标轴。
    for axis, kind in zip(axes.ravel(), sorted({r['start_kind'] for r in rows})):  # 遍历当前分离轴、坐标索引或绘图坐标轴、当前库存模板编号，逐项完成当前按真实运行数据绘制定位、风险和代价统计图。
        values = [np.mean([r['final_located'] for r in rows if r['start_kind']==kind and r['method']==method]) for method in METHODS]  # 设置或计算当前条件全部运行的曲线或标量集合。
        axis.bar(range(len(METHODS)), values, color=[COLORS[m] for m in METHODS])  # 绘制分组或方法对照柱状图。
        axis.set_xticks(range(len(METHODS)))  # 设置当前统计图的坐标范围、标签或刻度，使图示对应实际统计量。
        axis.set_xticklabels(METHODS, rotation=20, ha='right', fontsize=8)  # 设置当前统计图的坐标范围、标签或刻度，使图示对应实际统计量。
        axis.set(title='Initial tool: '+NAMES[kind], ylabel='Correctly localized objects / 8', ylim=(0, 8))  # 设置当前统计图的坐标范围、标签或刻度，使图示对应实际统计量。
    finish(fig, output, 'initial_tool_comparison.png')  # 统一排版并保存PNG后关闭图形。
    plot_examples(output, rows)  # 为代表运行保存末态对照、回放GIF及细节图。


def signflip_probability(deltas):  # 以独立布局种子为单位做双侧符号翻转检验。
    """共享布局种子作为独立单位；条件重复不能虚增独立样本数。"""  # 说明当前模块或函数的用途，不参与数值计算。
    deltas = np.asarray(deltas, float)  # 设置或计算按独立种子汇总的配对差值。
    if not len(deltas):  # 检查当前数据、几何或运行条件，选择相应处理分支。
        return float('nan')  # 返回以独立布局种子为单位做双侧符号翻转检验的结果。
    if len(deltas)>16:  # 检查当前数据、几何或运行条件，选择相应处理分支。
        rng = np.random.RandomState(901)  # 设置或计算当前用途独立且可复现的随机数发生器。
        signs = rng.choice([-1., 1.], (20000, len(deltas)))  # 设置或计算双侧符号翻转枚举或蒙特卡洛符号矩阵。
    else:  # 处理前述条件不成立的另一分支。
        signs = np.asarray(list(itertools.product([-1., 1.], repeat=len(deltas))))  # 设置或计算双侧符号翻转枚举或蒙特卡洛符号矩阵。
    observed = abs(np.mean(deltas))  # 设置或计算当前统计量绝对值或真值模板上的接触数量。
    return float(np.mean(abs(signs.dot(deltas)/len(deltas))>=observed-1e-12))  # 返回以独立布局种子为单位做双侧符号翻转检验的结果。


def paired_statistics(rows):  # 在相同布局和配置下汇总IG相对各基线的配对差异。
    if not any(r['method']=='information_gain' for r in rows):return []  # 返回在相同布局和配置下汇总IG相对各基线的配对差异的结果。
    by_key = {(r['seed'], r['solid_count'], r['start_kind'], r['method']):r for r in rows}  # 设置或计算以布局、比例、工具、方法索引的配对结果。
    pairs = []  # 设置或计算IG与各基线的配对统计结果。
    for method in [m for m in METHODS if m!='information_gain']:  # 遍历当前策略名称，逐项完成当前在相同布局和配置下汇总IG相对各基线的配对差异。
        records = []  # 设置或计算十八个局部候选的信息评分记录。
        for ig in [r for r in rows if r['method']=='information_gain']:  # 遍历信息增益运行的动作诊断或当前配对IG记录，逐项完成当前在相同布局和配置下汇总IG相对各基线的配对差异。
            baseline = by_key[(ig['seed'], ig['solid_count'], ig['start_kind'], method)]  # 设置或计算与当前IG共享同一布局和配置的对照运行。
            first = lambda row:row['first'] if row['first'] is not None else row['budget']+1  # 设置或计算首次有效接触时间比例或首次完整定位步数。
            records.append(dict(seed=ig['seed'], located=ig['final_located']-baseline['final_located'],  # 将本项加入十八个局部候选的信息评分记录。
                auc=ig['risk_auc']-baseline['risk_auc'], first=first(ig)-first(baseline),  # 续：补全将本项加入十八个局部候选的信息评分记录的参数。
                success=int(ig['final_complete'])-int(baseline['final_complete'])))  # 续：补全将本项加入十八个局部候选的信息评分记录的参数。
        seeds = sorted({r['seed'] for r in records})  # 设置或计算独立布局种子集合。
        seed_deltas = [np.mean([r['located'] for r in records if r['seed']==seed]) for seed in seeds]  # 设置或计算每个布局内先跨条件平均的正确对象数差。
        pairs.append(dict(comparator=method, count=len(records), seeds=len(seeds),  # 将本项加入IG与各基线的配对统计结果。
            located=float(np.mean([r['located'] for r in records])),  # 续：补全将本项加入IG与各基线的配对统计结果的参数。
            auc=float(np.mean([r['auc'] for r in records])), first=float(np.mean([r['first'] for r in records])),  # 续：补全将本项加入IG与各基线的配对统计结果的参数。
            success=sum(r['success'] for r in records), p=signflip_probability(seed_deltas)))  # 续：补全将本项加入IG与各基线的配对统计结果的参数。
    return pairs  # 返回在相同布局和配置下汇总IG相对各基线的配对差异的结果。


def markdown_table(headers, rows):  # 把表头和记录编码为Markdown表格。
    return '\n'.join(['| '+' | '.join(headers)+' |', '| '+' | '.join(['---']*len(headers))+' |']+  # 返回把表头和记录编码为Markdown表格的结果。
                     ['| '+' | '.join(str(cell) for cell in row)+' |' for row in rows])  # 续：补全返回给调用方的结果字段。


def self_test():  # 小规模核对连续碰撞、材料差集、接触与无标签输入。
    """Continuous collision, complement material, exact contact and no truth-input tests."""  # 说明当前模块或函数的用途，不参与数值计算。
    box = box_poly([-1., -1., -1.], [1., 1., 1.])  # 设置或计算当前分区的背景平板凸片。
    left = move_poly(box, np.array([-5., 0., 0., 0., 0., 0.]))  # 设置或计算位于障碍左侧的自检凸片。
    t, leave, axis, depth = pair_sweep(left, box, np.array([10., 0., 0.]))  # 设置或计算当前凸片对首次接触时间比例、所有已处理分离轴的最早离开时间、当前分离轴、坐标索引或绘图坐标轴、当前分离轴上的归一化交叠深度。
    assert abs(t-.3)<1e-8 and leave>.3  # 核对当前物理、数值或实验约束；失败时明确停止。
    stopped = move_poly(left, np.array([10.*t, 0., 0., 0., 0., 0.]))  # 设置或计算移动到首次接触时刻的工具凸片或预测停止表面样本。
    assert pair_sweep(stopped, box, np.zeros(3))[3]<CONTACT_EPS  # 核对当前物理、数值或实验约束；失败时明确停止。
    points = common_boundary(stopped, box)  # 设置或计算当前处理的三维点集。
    assert len(points)>=4 and np.max(abs(points[:, 0]+1.))<CONTACT_EPS  # 核对当前物理、数值或实验约束；失败时明确停止。
    crossed = move_poly(left, np.array([3.01, 0., 0., 0., 0., 0.]))  # 设置或计算裁剪产生的交点或自检中的轻微穿透体。
    assert pair_sweep(crossed, box, np.zeros(3))[3]>.005  # 核对当前物理、数值或实验约束；失败时明确停止。
    miss = move_poly(left, np.array([0., 4., 0., 0., 0., 0.]))  # 设置或计算与障碍在侧向错开的自检凸片。
    assert pair_sweep(miss, box, np.array([10., 0., 0.]))[0]>1.  # 核对当前物理、数值或实验约束；失败时明确停止。
    # 独立线性规划最大内切球，核对接触处交集无正体积，轻微推进后出现穿透。
    from scipy.optimize import linprog  # 导入独立线性规划求解器。
    def interior_radius(a,b):  # 用独立线性规划检验交集是否存在正体积。
        planes=np.vstack([a['normals'],b['normals']])  # 设置或计算交集凸体线性规划的半空间法向。
        offsets=np.r_[a['offsets'],b['offsets']]  # 设置或计算交集凸体半空间偏置。
        result=linprog([0.,0.,0.,-1.],A_ub=np.c_[planes,np.ones(len(planes))],b_ub=offsets,  # 设置或计算求解器结果或批量查询结果数组。
                       bounds=[(None,None)]*3+[(None,None)],options={'tol':1e-9})  # 续：构造求解器结果或批量查询结果数组的参数或元素。
        assert result.success  # 核对当前物理、数值或实验约束；失败时明确停止。
        return result.x[3]  # 返回用独立线性规划检验交集是否存在正体积的结果。
    assert abs(interior_radius(stopped,box))<1e-7  # 核对当前物理、数值或实验约束；失败时明确停止。
    assert interior_radius(crossed,box)>.004  # 核对当前物理、数值或实验约束；失败时明确停止。
    # 母头内腔必须为空，周围环形壳壁必须仍属于实际材料的凸分解。
    cavity = probe_cells(0, True)  # 设置或计算母头实际材料的差集凸片。
    def inside(point):  # 检查一个点是否处于母头实际材料内部。
        return any(np.max(p['normals'].dot(point)-p['offsets'])<-1e-6 for p in cavity)  # 返回检查一个点是否处于母头实际材料内部的结果。
    assert not inside(np.array([0., 0., 2.]))  # 核对当前物理、数值或实验约束；失败时明确停止。
    assert inside(np.array([10., .2, 2.]))  # 核对当前物理、数值或实验约束；失败时明确停止。
    empty, audit = query_scene([], command_at([60., 40., 0.], 0), environment=[])  # 设置或计算空闲证据或无环境自检中的空接触观测、与公开观测隔离的材料和接触审计。
    assert len(empty['points'])==0 and set(empty)=={'points','executed_pose','blocked'}  # 核对当前物理、数值或实验约束；失败时明确停止。
    assert not hasattr(Belief(), 'scene')  # 核对当前物理、数值或实验约束；失败时明确停止。
    assert pose_error(np.zeros(6), np.r_[np.zeros(3), 1., 2., .3], 2)[1]==0.  # 核对当前物理、数值或实验约束；失败时明确停止。
    scene = make_scene(4, 4)  # 设置或计算离线模拟器的固定真实场景。
    env = collision_environment(scene)  # 设置或计算自检使用的实际环境凸片。
    for step in range(4):  # 只用四个下降动作检查实际接触约束，不进行完整实验。
        observation, audit = query_scene(scene, command_at([18.+28.*step, 23., -12.], step), environment=env)  # 设置或计算只含接触点、实测停止位姿及阻挡反馈的公开观测、与公开观测隔离的材料和接触审计。
        assert len(observation['points'])<=3  # 核对当前物理、数值或实验约束；失败时明确停止。
        assert audit['max_penetration']<CONTACT_EPS  # 核对当前物理、数值或实验约束；失败时明确停止。
        assert audit['max_boundary_residual']<CONTACT_EPS*4.  # 核对当前物理、数值或实验约束；失败时明确停止。
    regression_scene=make_scene(10,1)  # 设置或计算孔口与材料差集的固定回归场景。
    audit_material(regression_scene,collision_environment(regression_scene),10)  # 独立核对凸分解实体与原始CSG材料归属。
    # 回归：真正进入孔口后的z=0接触必须保留，且孔口/孔底属于同一空间簇。
    site=next(x for x in regression_scene if x['kind']==1)  # 设置或计算当前真实环境对象，仅在模拟器或离线评价中读取。
    rim_command=command_at(np.r_[site['pose'][:2],-12.],1,1,0)  # 设置或计算对准已知回归孔口的自检动作，非在线策略输入。
    rim,check=query_scene(regression_scene,rim_command,environment=collision_environment(regression_scene))  # 设置或计算回归自检实际返回的孔口接触观测、孔口回归动作的独立审计记录。
    assert len(rim['points'])>0 and np.max(abs(rim['points'][:,2]))<CONTACT_EPS*4.  # 核对当前物理、数值或实验约束；失败时明确停止。
    layered=np.array([[10.,10.,0.],[11.,10.,0.],[10.,10.,-10.],[40.,10.,0.]])  # 设置或计算核对孔口与孔底归为同簇的合成点集。
    assert sorted(map(len,contact_groups(layered)))==[1,3]  # 核对当前物理、数值或实验约束；失败时明确停止。
    measured=free_samples(rim_command,rim['executed_pose'])  # 设置或计算按凸分解计算的材料归属或实测工具空闲样本。
    below=measured[measured[:,2]<-1e-4]  # 设置或计算实测探针材料中位于板下的空闲空间样本。
    assert len(below) and np.max(field(below,1,site['pose']))<CONTACT_EPS*8.  # 核对当前物理、数值或实验约束；失败时明确停止。
    print('CCD tests passed: no tunnelling, exact shared boundary, complementary cavity, background filtering, <=3 contacts.',flush=True)  # 在终端输出自检、运行进度或最终核验信息，不写详细过程日志。


def ig_method_steps():  # 保存IG实现解读正文，供说明文档与自动报告使用。
    """返回与当前策略实现同步的IG步骤，供说明文档生成器复用。"""  # 保存IG实现解读正文，供说明文档与自动报告使用。
    return [  # 返回返回第5节的IG实现详细解读，供报告生成复用的结果。
        '## 5. 四策略与IG动作生成',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '',  # 保留Markdown段落或公式之间的空行。
        '### 5.1. 策略入口、状态和一次动作的含义',  # 写入当前IG实现的步骤小节标题。
        '',  # 保留Markdown段落或公式之间的空行。
        '当前IG对应`Policy.next()`的信息增益分支，单个候选动作由`command_at()`生成，并由`Policy.information()`评分。一次动作是：选定探针、目标平面位置和固定朝向，从板上安全位置竖直下降，首次接触环境材料后停止。一次动作不包含接触后的横向滑动、绕障或插入装配。下面按当前实现逐步说明，不把文献中的理想IG直接当成本程序的实现。',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '',  # 保留Markdown段落或公式之间的空行。
        '策略只读取`Belief`保存的接触点、动态空间簇、模板拟合结果、局部位姿协方差和候选地图，以及公开探索范围与历史动作；不读取真实对象ID、真实中心或场景生成时的分区。`run_one()`中的真值评价和几何审计在策略外执行。',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '',  # 保留Markdown段落或公式之间的空行。
        '四种方法共享碰撞后端、几何和预算。`random`均匀产生候选平面位置；`raster`按`(step*137)%len(grid)`遍历公开栅格。其输入中的z最终都被`command_at()`改成-12 mm，因此随机z不构成高度搜索，raster也没有独立扫描不同终点高度。`frontier`与IG共享发现调度、局部选簇和候选位置，主要区别在局部候选的评分及倾角分配。',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '',  # 保留Markdown段落或公式之间的空行。
        '### 5.2. 第一步：建立当前有限候选地图',  # 写入当前IG实现的步骤小节标题。
        '',  # 保留Markdown段落或公式之间的空行。
        '每次实际执行后，`Belief.update()`重新聚类；对至少5点的簇逐一拟合8个库存模板。每个候选记录模板编号、六维位姿、拟合代价和协方差。候选代价`score=cost/0.01`，其中`cost`来自接触表面残差与空闲空间违约残差。',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '',  # 保留Markdown段落或公式之间的空行。
        '把“空间簇—模板”代价组成矩阵，每个真实模板最多指派一次，并给每簇增加代价为5的拒绝列。第一张地图是未加扰动代价的Hungarian最优指派；另外5张来自幅度0.6的Gumbel扰动指派。地图记录其对象估计列表以及未加扰动的总成本$C_m$，并用$w_m=\\exp(-C_m)/\\sum_j\\exp(-C_j)$归一化。',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '',  # 保留Markdown段落或公式之间的空行。
        '这里的“候选地图”是一种对当前已观测簇的模板指派及位姿解释，不是环境真值地图，也不是栅格占据图。各地图共享当前的分簇结果；它们没有独立采样不同的聚类划分，也没有给尚未发现的对象生成完整位姿假设。扰动可能产生重复地图，代码没有去重，重复项仍占据权重。',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '',  # 保留Markdown段落或公式之间的空行。
        '### 5.3. 第二步：决定全域发现还是局部补采样',  # 写入当前IG实现的步骤小节标题。
        '',  # 保留Markdown段落或公式之间的空行。
        '`public_grid()`在120×80 mm范围内生成间距4 mm的600个公开位置。记栅格点到历史目标平面位置的最近距离为$d(x)$；没有历史时统一取50。若栅格点距某个已有接触簇的均值小于11 mm，就把该处覆盖分数乘0.05；多个簇影响可以叠乘。选覆盖分数最大的栅格点作为全域动作位置。',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '',  # 保留Markdown段落或公式之间的空行。
        '以下情况直接执行全域覆盖：尚无空间簇；已有簇不足8个且`step%3==0`；或者簇不足8个且每个簇11 mm邻域内的历史动作均不少于40次。后一个条件用于避免只在已知对象附近重复采样而遗漏小孔。“8个簇”不保证“8个真实对象”，因为这里仍使用在线聚类结果。',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '',  # 保留Markdown段落或公式之间的空行。
        '全域分支不调用信息增益预测，直接使用`direction=0`的竖直锥尖，并把本步诊断的`mi`、`pose`和`distinct`记为0，`coverage=True`。因此IG图中的零信息分数可能来自主动覆盖动作，不必然表示预测器认为该位置没有信息。',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '',  # 保留Markdown段落或公式之间的空行。
        '### 5.4. 第三步：按证据不足程度选择一个局部簇',  # 写入当前IG实现的步骤小节标题。
        '',  # 保留Markdown段落或公式之间的空行。
        '若进入局部分支，先对每个簇计算启发式优先级。设簇内点数为$n_g$、11 mm邻域历史访问次数为$v_g$，基础优先级为：',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '',  # 保留Markdown段落或公式之间的空行。
        '$$',  # 标记Markdown显示公式的边界，不参与仿真运算。
        'P_g=\\frac{40}{n_g+2}+\\frac{2}{\\sqrt{v_g+1}}+2.',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '$$',  # 标记Markdown显示公式的边界，不参与仿真运算。
        '',  # 保留Markdown段落或公式之间的空行。
        '若找到中心距离小于8 mm的拟合轨迹，且该轨迹有当前MAP估计，则令$V_g=\\operatorname{tr}(\\Sigma_{tt})+20\\,\\operatorname{orientation\\_variance}(e)$，并补充$\\min(2,V_g)-2+\\min(2,20\\,\\mathrm{cost})$。平移协方差、可观测角度方差和拟合残差较大时，会提高继续采样的优先级；若估计已`confirmed`且簇内至少18点，最后将优先级乘0.04。',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '',  # 保留Markdown段落或公式之间的空行。
        '选择优先级最高的一个簇；并未对所有对象的所有候选动作共同最大化全地图IG。少于5点、尚不能拟合的簇仍能凭点数与访问次数获得补采样机会。',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '',  # 保留Markdown段落或公式之间的空行。
        '### 5.5. 第四步：围绕所选簇生成18个位置',  # 写入当前IG实现的步骤小节标题。
        '',  # 保留Markdown段落或公式之间的空行。
        '平面采样中心$c_{xy}$采用接触点投影包围盒的中点，避免把偏在一侧的点云均值直接当成几何中心。令最大投影跨度为$L_g$，尺度为$e_g=\\operatorname{clip}(L_g/2+1,2.5,7)$ mm；再以这个中心重新统计11 mm邻域访问次数$v$。',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '',  # 保留Markdown段落或公式之间的空行。
        '对$j=0,\\ldots,17$，令$\\theta_j=(v+j)\\times2.399963$，$r_j=e_g\\,[0,0.25,0.5,0.75,1,1.25]_{(v+j)\\bmod6}$，生成$c_{xy}+r_j(\\cos\\theta_j,\\sin\\theta_j)$。位置限制在$x\\in[1,119]$、$y\\in[1,79]$ mm。黄金角与6档半径使候选包含中心、小半径和外围位置；最大采样半径为8.75 mm。',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '',  # 保留Markdown段落或公式之间的空行。
        '位置新颖性为$N_j=\\operatorname{clip}(d_j/2,0,1)$，$d_j$是候选尖端目标到任一历史目标的最近平面距离；没有历史时取1。它鼓励换位置，不直接计算接触点新颖性，也不意味着新位置一定能产生新接触。',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '',  # 保留Markdown段落或公式之间的空行。
        '### 5.6. 第五步：将位置和倾角转换为完整动作',  # 写入当前IG实现的步骤小节标题。
        '',  # 保留Markdown段落或公式之间的空行。
        '第0步使用命令行指定的`start_kind`，以后固定使用已有的1号圆锥公头；`female=False`。最近280次实验的初始工具本身也是1号圆锥。因此当前IG并未在线选择8种模板中的最佳探针，也未探索公母头切换。',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '',  # 保留Markdown段落或公式之间的空行。
        'IG第$j$个位置只绑定一个`direction=(v+j)%5`，不是对18个位置各穷举5种朝向。取$\\tau=[0,0.18,-0.18,0.32,-0.32]_{\\mathrm{direction}\\bmod5}$，旋转向量为$(\\pi+\\tau,\\ 0.12\\sin(2.399963\\,\\mathrm{direction}),\\ 0)$，单位rad；这是Rodrigues旋转向量，不是直接的欧拉角。`frontier`则先选位置新颖性最大者，再用`v%5`分配倾角。',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '',  # 保留Markdown段落或公式之间的空行。
        '候选平面坐标表示希望锥尖经过的位置。`command_at()`减去旋转后局部锥尖$(0,0,8.5)$ mm相对探针中心的平面偏移，得到探针中心终点；终点中心z固定为-12 mm。真实执行从该终点上方70 mm开始，即中心z=58 mm，保持朝向不变向下运动。最终停止高度由碰撞决定，不能把-12 mm误认为每次都实际达到的深度。',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '',  # 保留Markdown段落或公式之间的空行。
        '### 5.7. 第六步：准备探针表面与有限位姿假设',  # 写入当前IG实现的步骤小节标题。
        '',  # 保留Markdown段落或公式之间的空行。
        '`probe_samples()`从实际凸分解收集顶点、每条边的1/4、1/2、3/4插值点以及三角面重心；用探针CSG边界筛掉内部分片面，以0.3 mm体素去重后最多保留2000点，再均匀按索引取最多80点。缓存按`(kind,female)`复用，随后变换到候选终点位姿。',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '',  # 保留Markdown段落或公式之间的空行。
        '`Policy.information()`只用`belief.maps[:3]`，这是生成列表的前3张，并未按权重重新排序。每张地图仅保留中心平面距离探针中心终点小于23 mm的对象。每张地图产生两份预测：第一份使用原估计位姿；第二份按六维协方差的对角标准差独立加入正态扰动，平移标准差每轴上限1.5 mm、旋转向量每轴上限0.2 rad。这里没有使用协方差的相关项，也没有把球体的对称旋转专门从采样中消去。',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '',  # 保留Markdown段落或公式之间的空行。
        '每次候选评分使用固定`RandomState(117)`，减小候选间随机抽样波动；它并不替代实验布局种子，也不是真实物理噪声。最多得到6份“地图指派＋位姿样本”联合假设，每份初始权重为对应地图权重的1/2。没有地图时预测函数直接返回三个0。',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '',  # 保留Markdown段落或公式之间的空行。
        '### 5.8. 第七步：预测首次阻挡和有限观测',  # 写入当前IG实现的步骤小节标题。
        '',  # 保留Markdown段落或公式之间的空行。
        '对每份联合假设，`material_at()`用隐式CSG场表示材料。初始$F(q)=-q_z$，板下为材料；对凸体更新$F\\leftarrow\\min(F,\\max(f_e(q),-q_z))$，加入板上的突起；对凹孔更新$F\\leftarrow\\max(F,-f_e(q))$，挖去空腔。$F\\le0$视为材料或边界。这里只使用当前候选地图中的局部对象，未知对象和被截去的远处对象不参与预测。',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '',  # 保留Markdown段落或公式之间的空行。
        '把探针表面样本从终点向上平移$h\\in\\operatorname{linspace}(42,0,29)$ mm，按从高到低寻找第一次有表面样本进入材料的高度区间，再二分7次，采用尚未占据一侧的`high`作为停止偏移。其区间内细化分辨率约为$1.5/128=0.0117$ mm，但80点表面采样和粗高度搜索仍可能漏掉局部材料，不能据此宣称预测碰撞精度为0.0117 mm。',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '',  # 保留Markdown段落或公式之间的空行。
        '预测从中心z=30 mm开始，真实执行从z=58 mm开始；预测区间更短。如果预测最高处已占据，代码会停留在首个高度而不向上扩展。该近似与真实连续SAT碰撞要分开理解。',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '',  # 保留Markdown段落或公式之间的空行。
        '在预测停止位置，取绝对材料场残差最小的最多3个探针样本；它们是预测近接触点，不是实际执行返回的严格共同边界点。若它们与某个候选模板表面的场绝对值小于0.25 mm，就将`feature=True`。这里没有完全复用`query_scene()`对孔口、板面和凹凸半空间的过滤，因此可能把纯板面附近的预测判成特征接触。',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '',  # 保留Markdown段落或公式之间的空行。
        '有限观测编码为$Y=(\\operatorname{round}(h/0.25),\\,\\mathbf{1}_{\\mathrm{feature}})$。其中$h$是相对终点的停止偏移；终点中心z固定为-12 mm，所以它与停止中心高度只差常量。编码不包含完整接触坐标或对象身份。若所有29档都没有预测阻挡，编码取`(-999,0)`。即使实际只碰到板面，停止位姿本身仍是可测执行反馈。',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '',  # 保留Markdown段落或公式之间的空行。
        '### 5.9. 第八步：计算离散观测互信息',  # 写入当前IG实现的步骤小节标题。
        '',  # 保留Markdown段落或公式之间的空行。
        '将最多6份联合假设的权重在所选子集中重新归一化，记为$\\widetilde w_i$。设不同观测编码共有$K$种；第$i$个假设预测编码为$y_i$，通道按下式平滑：',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '',  # 保留Markdown段落或公式之间的空行。
        '$$',  # 标记Markdown显示公式的边界，不参与仿真运算。
        'P(Y=k\\mid H=i)=0.92\\,\\mathbf{1}_{k=y_i}+\\frac{0.08}{K}.',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '$$',  # 标记Markdown显示公式的边界，不参与仿真运算。
        '',  # 保留Markdown段落或公式之间的空行。
        '先计算$P(Y)=\\sum_i\\widetilde w_iP(Y\\mid H=i)$，然后计算：',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '',  # 保留Markdown段落或公式之间的空行。
        '$$',  # 标记Markdown显示公式的边界，不参与仿真运算。
        'I_{\\mathrm{discrete}}=\\max\\left(0,\\ H(Y)-\\sum_i\\widetilde w_i H(Y\\mid H=i)\\right).',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '$$',  # 标记Markdown显示公式的边界，不参与仿真运算。
        '',  # 保留Markdown段落或公式之间的空行。
        '`entropy()`使用自然对数，信息单位为nat；代码中的`distinct`就是$K$。当所有假设预测相同编码时，离散互信息为0；不同假设预测不同停止高度或特征接触有无时，通常能得到正值。0.08是防止有限通道过于确定的工程平滑量，不表示真实接触坐标加入了噪声。',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '',  # 保留Markdown段落或公式之间的空行。
        '严格说，这里随机变量$H$包含“地图编号＋两次位姿取样编号”。程序没有先把同一地图的两次预测合并成$P(Y\\mid M=m)$再计算纯地图$I(M;Y)$，因此此项也会奖励同一地图内部的位姿差异。图中沿用的“map MI”标签应按这个联合假设含义解读，不能视为严格的纯模板身份互信息。',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '',  # 保留Markdown段落或公式之间的空行。
        '### 5.10. 第九步：计算局部位姿的log-det信息项',  # 写入当前IG实现的步骤小节标题。
        '',  # 保留Markdown段落或公式之间的空行。
        '仅对每张地图的原估计位姿，即`draw==0`，使用上述0.25 mm范围内的预测可达点。对模板场关于六维位姿做中心差分，平移扰动0.005 mm、旋转向量扰动0.001 rad，得到$J\\in\\mathbb{R}^{r\\times6}$，其中$r\\le3$。利用当前拟合协方差$\\Sigma_e$构造：',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '',  # 保留Markdown段落或公式之间的空行。
        '$$',  # 标记Markdown显示公式的边界，不参与仿真运算。
        'A_e=I_r+\\frac{J\\Sigma_eJ^\\mathsf{T}}{0.15^2},\\qquad',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        'G_{\\mathrm{pose}}=\\sum_{m,e\\;\\mathrm{reachable}}\\frac{w_m}{2}\\log\\det A_e.',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '$$',  # 标记Markdown显示公式的边界，不参与仿真运算。
        '',  # 保留Markdown段落或公式之间的空行。
        "这正对应代码的`pose_gain.append(m['weight']*.5*slogdet(matrix)[1])`；可把它理解为局部高斯线性化下的位姿信息奖励。权重使用原来6张地图归一化后的$w_m$，没有再除以被选前3张地图的权重和；第二份扰动位姿也不累计此项。因此不能把它写成与离散项相同权重体系下的完整期望信息增益。",  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '',  # 保留Markdown段落或公式之间的空行。
        '0.15 mm是设计位姿信息尺度，不是实际观测噪声。拟合协方差还来自0.08 mm的残差尺度和正则先验；它是局部近似，可能受局部极小值与可观测性影响。实现对完整六维协方差计算此奖励，没有像风险函数那样显式剔除所有对称方向。离散项已包含部分位姿采样影响，再加log-det可能重复奖励位姿差异，当前权重属于经验设置。',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '',  # 保留Markdown段落或公式之间的空行。
        '### 5.11. 第十步：合成效用并选择局部动作',  # 写入当前IG实现的步骤小节标题。
        '',  # 保留Markdown段落或公式之间的空行。
        '对18个“位置＋指定倾角”候选分别计算：',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '',  # 保留Markdown段落或公式之间的空行。
        '$$',  # 标记Markdown显示公式的边界，不参与仿真运算。
        'U(a_j)=I_{\\mathrm{discrete}}(a_j)+0.10\\,G_{\\mathrm{pose}}(a_j)+0.5\\,N_j.',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '$$',  # 标记Markdown显示公式的边界，不参与仿真运算。
        '',  # 保留Markdown段落或公式之间的空行。
        '`np.argmax()`选得分最大的动作，平分时取候选列表中的首项。离散项倾向于区分当前有限假设；位姿项倾向于约束协方差较大的方向；新颖性项抑制位置重复。没有模板地图时，两个信息项为0，局部选择退化为位置新颖性选择。',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '',  # 保留Markdown段落或公式之间的空行。
        '代码只优化已经选中簇的这18个候选，不是全动作空间优化。它也没有对每个候选真正调用一次`Belief.update()`后再评价整体风险下降；全域发现与局部簇优先级是评分外的调度规则。`decisions`记录执行动作的`mi`、`pose`、`novelty`、`score`、`distinct`和`coverage`，用于IG诊断图。',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '',  # 保留Markdown段落或公式之间的空行。
        '### 5.12. 第十一步：真实执行、更新与下一步闭环',  # 写入当前IG实现的步骤小节标题。
        '',  # 保留Markdown段落或公式之间的空行。
        '`run_one()`将选中动作交给`query_scene()`，用完整凸分解和连续SAT求真实首次接触。每动作最多返回3个无对象标签的共同边界点，并返回实测停止位姿。预测近接触点不会被直接加入真实接触点云；真实隐藏几何只在执行模拟器与离线审计中使用。',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '',  # 保留Markdown段落或公式之间的空行。
        '随后`Belief.update()`加入接触点和已知探针材料占据的空闲证据，重新聚类、拟合、库存指派并评估每个点对所有现有轮廓及未解释类的匹配。即使本步没有特征接触，也更新空闲证据并重新评估不确定性。空闲证据通过拟合与地图间接影响之后的IG；当前观测编码没有单独表示完整负观测点集。',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '',  # 保留Markdown段落或公式之间的空行。
        '每步综合风险为$R=0.20A+0.20P+0.25M+0.20E+0.15D$，分别为点轮廓关联熵、可观测位姿风险、缺失模板比例、未解释比例以及候选地图标签分歧。这里$D$是在同一组空间簇上比较不同模板指派，不是独立聚类后验。IG的$U$与这个$R$不是同一个目标函数，因此预测信息较高不保证本步$R$下降，也不保证真实定位更准确。',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '',  # 保留Markdown段落或公式之间的空行。
        '完整循环可按以下伪代码对应源程序：',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '',  # 保留Markdown段落或公式之间的空行。
        '```text',  # 标记IG流程伪代码块的边界。
        '读取当前接触点、历史动作和Belief候选地图',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '若达到全域覆盖条件：选公开栅格覆盖分数最大点，生成竖直动作',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '否则：按点数、访问、协方差和残差选择一个簇',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '      在簇附近生成18个黄金角位置，每位置绑定一个倾角',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '      对每个动作：取前3张地图×2份位姿，预测停止偏移与特征接触',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '                  计算联合假设互信息、局部位姿log-det和位置新颖性',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '      执行综合效用最大的候选',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '用连续碰撞模拟实际停止，只采集真实共同边界点',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '更新空闲证据、动态聚类、模板匹配、候选地图及逐步风险',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '记录离线定位结果，进入下一步',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '```',  # 标记IG流程伪代码块的边界。
        '',  # 保留Markdown段落或公式之间的空行。
        '### 5.13. 当前方法的适用边界与本批实验的对应关系',  # 写入当前IG实现的步骤小节标题。
        '',  # 保留Markdown段落或公式之间的空行。
        '当前方法是带有限假设信息预测的分层主动探索；信息增益真实参与局部动作排序，但并非对完整场景后验、动态聚类和所有未知对象求精确期望熵下降。主要近似包括共享单一聚类、只取前3张地图、每地图两份位姿、最多80个工具表面样本、有限停止观测编码、预测与真实碰撞过滤差异，以及经验位姿权重和覆盖调度。',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '',  # 保留Markdown段落或公式之间的空行。
        '这些限制与最近280次实验的结果一致：IG末步完整定位60/70，frontier为57/70；IG首次完整定位截断均值527.243步，frontier为552.614步。但风险AUC分别为0.1342与0.1286，第160步正确对象数为2.957与3.543。当前IG具有小幅最终定位优势，却没有使综合不确定性比frontier下降更快；仅能依据第6—8节的最新实验如实评价，不能因采用IG公式而宣称全面更优。仅使用现有8种探针时，部分孔内表面仍可能无法通过这些直线动作观测。',  # 保存IG实现解读正文，供说明文档与自动报告使用。
        '',  # 保留Markdown段落或公式之间的空行。
    ]  # 结束当前数组、调用或数据结构的构造。


def write_report(document, output, rows, benchmark, args, elapsed):  # 只依据本批实验数据生成说明、图表链接和分析表格。
    """依据本批内存汇总写说明，结果目录本身只含图表。"""  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
    prefix=os.path.relpath(str(output),str(document.parent)).replace('\\','/')+'/'  # 设置或计算说明文档到结果目录的相对路径前缀。
    def figure(name,title):return '![{}]({}{})'.format(title,prefix,name)  # 返回根据报告到结果目录的相对路径生成图像链接的结果。
    summaries=[]  # 设置或计算各策略最新批次的总体结果表记录。
    for method in METHODS:  # 遍历当前策略名称，逐项完成当前只依据本批实验数据生成说明、图表链接和分析表格。
        group=[r for r in rows if r['method']==method]  # 汇总当前方法的全部运行记录，这里的group不是接触点簇。
        summaries.append((method,len(group),sum(r['final_complete'] for r in group),  # 将本项加入各策略最新批次的总体结果表记录。
            '%.3f'%np.mean([r['final_located'] for r in group]),  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
            '%.3f'%np.mean([r['first'] if r['first'] is not None else r['budget']+1 for r in group]),  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
            '%.4f'%np.mean([r['risk_auc'] for r in group]),'%.3f'%np.mean([r['mean_step_seconds'] for r in group])))  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
    lines=['# 三维装配触觉探索：无穿透首次接触、代码解读与实验分析','',  # 设置或计算待写入的Markdown说明行。
        '## 1. 任务和本次版本','',  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
        '唯一运行入口为`simulate_assembly_3d.py`。已知8类互补模板，凹凸对象位姿固定且未知；获得接触点时没有对象身份或同对象分组。环境为连续平板上的突起或挖出的孔。球、圆柱、圆锥及组合体以封闭凸多面体CSG表示，探针母头是外圆柱减去配合几何形成的真实壳体。', '',  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
        '本版使用无穿透首次接触，不对点/线/面分类。每次从板上安全起点沿固定姿态直线下降，首次碰到任意环境实体即停止，返回双方真实共同边界点。仅使用现有8种探针，不增加细触针，也不改变环境几何或定位容差。纯板面接触不进入对象匹配；探针已经进入板下后的真实孔口接触予以保留。', '',  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
        '## 2. 几何离散、连续碰撞和接触点','',  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
        '`primitive_poly()`将圆柱/圆锥离散为16边棱柱/棱锥，球体为42顶点80面的二十面体细分。组合体使用凸基元并集；孔和平板用逐半空间裁剪做凸分解，母头也采用真实外壳减去全部配合基元。分解的内部面不作为额外观测边界。碰撞和拟合使用同一多面体模型；对理想连续曲面的逼近误差仍存在，不能把多面体精度宣称为精确CAD球面。', '',  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
        '`sat_sweep()`使用双方全部面法向以及全部边方向叉积构成完整分离轴集合。对每个凸体对，沿固定朝向平移的投影区间求出重叠时间区间；全环境最早进入时间决定停止位姿。这是连续检测，不会因终点穿过细小障碍或步长过大而漏检。路径中不改变姿态，接触前没有物理穿透。', '',  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
        '停止后`common_boundary()`将双方顶点与边按对方全部半空间裁剪，求共同边界。只在几何共边/共面时才可能出现多个交集点，不利用宽距离门限把邻近或穿越曲面判作重合。接触容差2e-7 mm用于浮点运算；点再经工具与环境的CSG特征边界核对。普通首次接触通常一个点；严格重合时最多返回3个分散的真实交集代表点。此采样上限不等于声称重合接触集合只含3个数学点。', '',  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
        '本版接触坐标不加噪声。机器人实际停止位姿和blocked状态属于公开执行反馈。query_scene不返回真实对象ID或同对象分组；owners只留在独立审计通道，用于离线评价。工具是否已进入板下由实测停止位姿与已知工具顶点计算，不能把所有z=0点删除：孔口边缘也是几何真实边界。纯板面阻挡仍停止运动，工具不会被瞬移到板下。', '',  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
        '## 3. 形状、探针和动图表现','',figure('probe_geometry.png','独立探针形状与母头壳体/内腔'),'',  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
        '各比例子目录分别保存环境几何图。实际运行的每种策略各有一个四视窗动图：A为环境真实轮廓及实际探针中心；B为实际夹持物体与本步新增精确接触点；C为累计接触点云；D为估计形状与匹配点云。C/D不画真实几何背景，B单独放大工具，新增点用红色星标。只为实际运行的方法生成回放和结果分析。', '',  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
        '## 4. 动态聚类与位姿匹配','',  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
        'Belief.update先以0.25 mm体素去重接触点，最多2000点。contact_groups按板面投影连接邻近点，并用模板投影尺度约束合并/拆分。正高度突起接触和非正高度孔接触分别处理；同一孔的z=0孔口与深处孔底不因高度差而被拆成两个对象。此过程每步重新执行，不读取真实标签。至少5点开始拟合，少点簇继续参与动作选择，不被丢弃。', '',  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
        'free_samples用已知工具的真实凸片顶点、面重心和片内部点，在实测停止位姿构建空闲空间证据。探针材料不可能与环境材料重叠：对凸体，板上探针样本必须位于模板外；对凹孔，板下探针样本必须位于孔模板内。每步将这些样本以0.6 mm体素加入内存，最多18000点；每簇只取其附近对应半空间的最多120个样本参与拟合。纯板面动作虽然没有对象接触点，也可能通过空闲空间约束排除错误候选。', '',  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
        'fit_candidate对每簇和每个模板最小化表面零集残差与空闲空间不等式违约。设接触为p，工具空闲样本为q，模板隐式场为f：凸体违约为min(f(q),0)，凹孔违约为max(f(q),0)。空闲残差按样本数归一化后乘2，与接触等式一起优化六维位姿。先用平滑基元场、多深度和多偏航初始值搜索盆地，保留不同姿态的较优启动，再用与碰撞相同的多面体场优化；圆锥额外覆盖不同倾斜符号。平滑场只用于初始化。', '',  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
        '热启动最多85次函数评估；候选残差未收敛且本簇新增至少8点时，重新进行多起点搜索。按簇新增点触发重启，避免全局步数与局部更新错位导致永不重启。Hungarian一对一库存指派及拒绝列生成候选地图，六个扰动指派表示有限模板歧义；高残差簇允许拒绝。此实现仍是有限多假设局部优化，不保证全局最优。', '',  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
        '每个MAP估计额外报告confirmed：至少12点、满足模板的可观测秩、禁止当前指派后的替代代价间隙>1、表面均方残差<0.015、局部协方差给出的3倍最大平移标准差<1 mm且3倍可观测角度标准差<5度。球体忽略旋转，圆柱和圆锥只计可观测轴方向。confirmed是基于局部线性化及工程尺度的接受判据，不是经过统计校准的概率保证。MAP正确、被接受且正确、被接受但错误分别评价，证据不足时保留未确认状态。', '',  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
        '成功要求所有8类及凹凸角色正确，中心误差<1 mm，对称等价姿态误差<5°。球体旋转不可观测而视为等价，圆柱绕轴旋转和轴向正负等价，圆锥绕轴旋转等价；组合体按完整三维旋转评价。', '',  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
        *ig_method_steps(),  # 复用详细IG实现章节，保证重新生成报告时保留这部分解读。
        '## 6. 实验配置与总体结果','',  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
        '种子{}；凸体数{}；初始工具{}；方法{}；每次{}步；共{}次、{}次动作。墙钟时间{:.1f}s。源码SHA256={}。{}'.format(  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
            list(range(args.seed_start,args.seed_start+args.seeds)),args.solid_counts,args.start_tools,METHODS,args.budget,  # 续：构造待写入的Markdown说明行的参数或元素。
            len(rows),len(rows)*args.budget,elapsed,args.source_sha256,  # 续：构造待写入的Markdown说明行的参数或元素。
            '这是指定单种子的完整条件对照，不能作为跨布局统计结论。' if args.single_seed else  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
            '这是小规模输出验证，不属于正式10种子实验。' if args.smoke_test else '正式实验满足至少10种子、至少160步。'),'',  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
        '本文结果与分析仅来自上述最新批次，不混入任何历史版本或早期验证数据。同一种子在四方法间共享几何布局、角色配置与初始工具，七种凹凸比例也共享该布局；独立布局数量是种子数，各比例不能额外充当独立布局。所有方法使用相同800步默认预算、后端与几何精度，本批实际步数以上述配置为准。', '',  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
        markdown_table(['策略','运行数','末步八对象成功','平均正确对象/8','首次完整定位截断步数','风险AUC','平均秒/步'],summaries),'',  # 将本批图表链接或统计表加入说明文档。
        '本批末步完整定位{}次；预算内曾达到完整定位{}次。首次完整定位只对成功运行存在；汇总表将未达标运行按预算加1计入，不表示预算外成功。第160步平均正确对象数为{:.3f}，末步平均为{:.3f}；扩大预算带来的收益不能全部归因于算法修改。'.format(  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
            sum(r['final_complete'] for r in rows),sum(r['first'] is not None for r in rows),  # 续：构造待写入的Markdown说明行的参数或元素。
            np.mean([r['located'][min(160,r['budget'])] for r in rows]),np.mean([r['final_located'] for r in rows])),'',  # 续：构造待写入的Markdown说明行的参数或元素。
        markdown_table(['策略','平均被接受数量','被接受且正确','被接受但错误'],[  # 将本批图表链接或统计表加入说明文档。
            (method,'%.3f'%np.mean([r['accepted'][-1] for r in rows if r['method']==method]),  # 续：构造待写入的Markdown说明行的参数或元素。
             '%.3f'%np.mean([r['confirmed_located'][-1] for r in rows if r['method']==method]),  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
             '%.3f'%np.mean([r['accepted'][-1]-r['confirmed_located'][-1] for r in rows if r['method']==method]))  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
            for method in METHODS]),'',  # 续：构造待写入的Markdown说明行的参数或元素。
        markdown_table(['策略','第160步正确/8','预算内曾完整定位','成功运行首次达标均值','全过程最大误确认数'],[  # 将本批图表链接或统计表加入说明文档。
            (method,'%.3f'%np.mean([r['located'][min(160,r['budget'])] for r in rows if r['method']==method]),  # 续：构造待写入的Markdown说明行的参数或元素。
             sum(r['first'] is not None for r in rows if r['method']==method),  # 续：构造待写入的Markdown说明行的参数或元素。
             '%.3f'%np.mean([r['first'] for r in rows if r['method']==method and r['first'] is not None])  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
                if any(r['first'] is not None for r in rows if r['method']==method) else '未达标',  # 续：构造待写入的Markdown说明行的参数或元素。
             max(int(np.max(r['accepted']-r['confirmed_located'])) for r in rows if r['method']==method))  # 续：构造待写入的Markdown说明行的参数或元素。
            for method in METHODS]),'',  # 续：构造待写入的Markdown说明行的参数或元素。
        '成功运行首次达标均值只统计预算内实际达标的运行，需与成功数量一起阅读。误确认数以离线真值评价；末步误确认数为0不代表探索全过程均无误确认。', '',  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
        markdown_table(['策略','末步成功率','正确对象均值±运行标准差','成功运行首次定位中位数','末步全定位连续保持步数均值'],[  # 将本批图表链接或统计表加入说明文档。
            (method,'%.1f%%'%(100.*np.mean([r['final_complete'] for r in rows if r['method']==method])),  # 续：构造待写入的Markdown说明行的参数或元素。
             '%.3f ± %.3f'%(np.mean([r['final_located'] for r in rows if r['method']==method]),  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
                 np.std([r['final_located'] for r in rows if r['method']==method])),  # 续：构造待写入的Markdown说明行的参数或元素。
             '%.1f'%np.median([r['first'] for r in rows if r['method']==method and r['first'] is not None])  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
                if any(r['first'] is not None for r in rows if r['method']==method) else '未达标',  # 续：构造待写入的Markdown说明行的参数或元素。
             '%.1f'%np.mean([len(r['located'])-1-int(np.where(r['located']!=8)[0][-1]) for r in rows if r['method']==method]))  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
            for method in METHODS]),'',  # 续：构造待写入的Markdown说明行的参数或元素。
        '运行标准差描述条件间波动，不是独立布局置信区间；最终连续保持步数统计末步之前连续满足八对象条件的动作数，末步失败计0。首次达标、末步达标和稳定保持反映不同方面，不能互相替代。', '',  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
        figure('overall_comparison.png','总体对照'),'',figure('uncertainty_components.png','逐步不确定性'),'',  # 将本批图表链接或统计表加入说明文档。
        figure('localization_reliability.png','MAP正确定位与接受判据对照'),'',  # 将本批图表链接或统计表加入说明文档。
        figure('ratio_comparison.png','七档凹凸数量对照'),'',figure('information_gain_diagnostics.png','IG实际预测信息'),'',  # 将本批图表链接或统计表加入说明文档。
        figure('shape_and_contact_diagnostics.png','各形状定位与每步交点数'),'',  # 将本批图表链接或统计表加入说明文档。
        '## 7. 逐比例结果与回放入口','']  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
    ratio_table=[]  # 设置或计算七档凹凸比例的逐方法汇总表。
    for ratio in args.solid_counts:  # 遍历凸体数量，对应孔数为八减该值，逐项完成当前只依据本批实验数据生成说明、图表链接和分析表格。
        folder='holes_{}_solids_{}'.format(8-ratio,ratio)  # 设置或计算当前凹凸比例对应的图表子目录。
        for method in METHODS:  # 遍历当前策略名称，逐项完成当前只依据本批实验数据生成说明、图表链接和分析表格。
            selected=[r for r in rows if r['solid_count']==ratio and r['method']==method]  # 设置或计算均匀裁减后的点集或当前统计条件子集。
            ratio_table.append(('{}:{}'.format(8-ratio,ratio),method,len(selected),sum(r['final_complete'] for r in selected),  # 将本项加入七档凹凸比例的逐方法汇总表。
                '%.3f'%np.mean([r['final_located'] for r in selected]),  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
                '%.1f'%np.mean([r['first'] if r['first'] is not None else r['budget']+1 for r in selected]),  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
                '%.4f'%np.mean([r['risk_auc'] for r in selected])))  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
        lines.extend(['### 孔:凸 = {}:{}'.format(8-ratio,ratio),'',  # 把本轮生成的各项补入待写入的Markdown说明行。
            figure(folder+'/environment_geometry.png','环境独立形状'),'',figure(folder+'/scene_comparison.png','最终点云与估计对照'),'',  # 将本批图表链接或统计表加入说明文档。
            ' · '.join('[{}动图]({}{}/exploration_{}.gif)'.format(m,prefix,folder,m) for m in METHODS),''])  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
    lines.extend([markdown_table(['孔:凸','方法','运行数','全定位成功','正确对象均值','首次完整定位截断均值','风险AUC'],ratio_table),'',  # 把本轮生成的各项补入待写入的Markdown说明行。
        markdown_table(['种子','孔:凸','方法','初始工具','首次八对象达标步数','末步正确/8','末步接受且正确/8'],[  # 将本批图表链接或统计表加入说明文档。
            (r['seed'],'{}:{}'.format(8-r['solid_count'],r['solid_count']),r['method'],NAMES[r['start_kind']],  # 续：补全把本轮生成的各项补入待写入的Markdown说明行的参数。
             r['first'] if r['first'] is not None else '未达标',r['final_located'],r['confirmed_located'][-1]) for r in rows]),'',  # 续：补全把本轮生成的各项补入待写入的Markdown说明行的参数。
        '## 8. 无穿透核对、失败与计算代价','',  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
        '全批最大浮点穿透深度{:.3e} mm，最大全特征共同边界残差{:.3e} mm；每步点数最大{}，总特征点{}；背景阻挡而无特征点的动作数{}。'.format(  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
            max(r['max_penetration'] for r in rows),max(r['max_boundary_residual'] for r in rows),  # 续：补全把本轮生成的各项补入待写入的Markdown说明行的参数。
            max(max(r['contact_counts']) for r in rows),sum(r['raw_points'] for r in rows),sum(r['background_blocked'] for r in rows)),''])  # 续：补全把本轮生成的各项补入待写入的Markdown说明行的参数。
    lines.extend(['每次运行还独立比较凸分解实体与原CSG逻辑的503个空间归属点，全批共{}次材料归属核对；重复角色配置不当作独立随机布局。裁剪产生的近重复顶点按1e-7 mm键去重但保留原坐标；非退化几何的Qhull失败会明确报错，不再静默丢弃有体积的凸片。'.format(sum(r['material_checks'] for r in rows)),''])  # 把本轮生成的各项补入待写入的Markdown说明行。
    failures=[]  # 设置或计算按接触不足、中心模板和姿态问题分类的失败对象统计。
    for method in METHODS:  # 遍历当前策略名称，逐项完成当前只依据本批实验数据生成说明、图表链接和分析表格。
        errors=[e for row in rows if row['method']==method for e in row['errors'] if not e['correct']]  # 设置或计算逐对象中心、方向、接触数量和接受状态的离线诊断。
        failures.append((method,len(errors),sum(e['observed']<5 for e in errors),  # 将本项加入按接触不足、中心模板和姿态问题分类的失败对象统计。
            sum(e['observed']>=5 and (not np.isfinite(e['center']) or e['center']>=1.) for e in errors),  # 续：补全将本项加入按接触不足、中心模板和姿态问题分类的失败对象统计的参数。
            sum(e['observed']>=5 and e['center']<1. and e['angle']>=5. for e in errors)))  # 续：补全将本项加入按接触不足、中心模板和姿态问题分类的失败对象统计的参数。
    lines.extend([markdown_table(['方法','失败对象实例','不足5接触点','有接触但中心/模板失败','中心达标但姿态失败'],failures),'',  # 把本轮生成的各项补入待写入的Markdown说明行。
        '本批失败诊断以末步未达标对象为单位：不足5个去重接触点通常意味着覆盖或采样不足；接触较多但中心/模板错误还可能涉及形状相似、局部优化、错误关联与不充分的观测方向；中心达标但姿态失败则需检查方向可观测性和拟合精度。该划分描述现象，不单凭接触数量断言唯一原因。有限点数不保证约束独立，孔口近椭圆、单个顶盖和仅一个组合基元上的接触都可能留下歧义。', '',  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
        '仅使用现有8种探针时，部分孔底或隐藏侧壁可能不可达；对证据不足的估计继续保留未确认状态，不能因低表面残差直接宣布定位成功。MAP正确率、接受判据、内部风险与空闲空间一致性需要结合阅读。真实对象标签只用于上述离线诊断，不参与聚类、动作或匹配。', '',  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
        markdown_table(['策略','特征点/动作','零特征接触动作比例','板面阻挡且无特征点比例','末步平均保留点数'],[  # 将本批图表链接或统计表加入说明文档。
            (method,'%.3f'%np.mean([r['raw_points']/float(r['budget']) for r in rows if r['method']==method]),  # 续：补全把本轮生成的各项补入待写入的Markdown说明行的参数。
             '%.1f%%'%(100.*np.mean([r['contact_counts'].count(0)/float(r['budget']) for r in rows if r['method']==method])),  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
             '%.1f%%'%(100.*np.mean([r['background_blocked']/float(r['budget']) for r in rows if r['method']==method])),  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
             '%.1f'%np.mean([r['retained_points'] for r in rows if r['method']==method])) for method in METHODS]),'',  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
        markdown_table(['IG对照','配对条件','独立种子','正确对象数差','截断步数差','风险AUC差','成功数差','种子符号翻转p'],  # 将本批图表链接或统计表加入说明文档。
            [(p['comparator'],p['count'],p['seeds'],'%+.3f'%p['located'],'%+.3f'%p['first'],'%+.4f'%p['auc'],p['success'],  # 续：补全把本轮生成的各项补入待写入的Markdown说明行的参数。
              '不报告（单种子）' if p['seeds']<2 else '%.4f'%p['p'])  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
             for p in paired_statistics(rows)]) if paired_statistics(rows) else '本批仅运行IG，不提供与其他策略的新配对检验结果。', '',  # 续：补全把本轮生成的各项补入待写入的Markdown说明行的参数。
        '差值均为IG减对照；预算内失败按B+1计入截断均值。七种凹凸角色配置共享同一seed布局，不是七个独立布局；单种子仅报告描述性差异，不作显著性或泛化结论。' if args.single_seed else  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
        '配对检验以布局种子均值为单位；预算内失败按B+1计入截断均值。' if paired_statistics(rows) else '', '',  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
        figure('runtime_and_memory.png','实测计算代价'),'',figure('representation_benchmark.png','表示查询基准'),'',  # 将本批图表链接或统计表加入说明文档。
        markdown_table(['表示','查询ms','构建ms','载荷KiB','相对隐式场MAE'],  # 将本批图表链接或统计表加入说明文档。
            [(r['name'],'%.3f'%r['milliseconds'],'%.3f'%r['build_ms'],'%.2f'%r['kib'],'%.5f'%r['error']) for r in benchmark]),'',  # 续：补全把本轮生成的各项补入待写入的Markdown说明行的参数。
        '表示基准对同一多面体组合模板执行3500次查询。CSG载荷包括保存的全部模板数组，点云不含KD索引，体素只计64³个float32值；CSG构建0表示复用已有模板。MAE以半空间隐式场绝对值为参照，该场不是处处精确欧氏距离。时间是本机基准，不能视为跨机器结论。', '',  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
        '当前场景和动作空间仍有明确限制：仅模拟固定姿态直线接近和接触停止，没有摩擦、变形或动力学控制；背景平板阻挡被保留。探索策略没有完整路径规划，也未保证每种孔形均能用当前工具和直线动作获取足够信息。多面体接触是离散实体上的严格几何接触，不等于对理想曲面无限精度运算。', '',  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
        '## 9. 运行、存储与复核','',  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
        '```powershell','python simulate_assembly_3d.py --self-test',  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
        'python -B simulate_assembly_3d.py --seeds {} --seed-start {} --budget {} --workers {} --solid-counts {} --start-tools {} --methods {}{}'.format(  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
            args.seeds,args.seed_start,args.budget,args.workers,' '.join(map(str,args.solid_counts)),  # 续：补全把本轮生成的各项补入待写入的Markdown说明行的参数。
            ' '.join(map(str,args.start_tools)),' '.join(METHODS),' --single-seed' if args.single_seed else ' --smoke-test' if args.smoke_test else ''),'```','',  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
        '默认10种子、800步、7档比例、2种初始工具和四策略，共560次运行；可用--methods仅选所需方法。--single-seed要求--seeds 1且预算不少于160步，用于用户指定布局的完整实验；多种子正式模式要求至少10种子和160步，--smoke-test仅供流程检查。当前文档只代表第6节实际批次；单种子不冒充多种子统计，图表不与旧版本混合。', '',  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
        'results只保存PNG/GIF，Markdown位于结果目录外；完整逐步点云、候选地图、CSV/JSON、检查点和详细过程文件不落盘。所有过程记录在内存使用并随进程释放；python -B可避免生成Python字节码缓存。保留的GIF为抽帧展示，全部动作仍参加指标统计。', '',  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
        '本批保存图表{}个（PNG {}张、GIF {}个），合计约{:.2f} MiB。'.format(  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
            sum(p.is_file() for p in output.rglob('*')),sum(p.suffix.lower()=='.png' for p in output.rglob('*')),  # 续：补全把本轮生成的各项补入待写入的Markdown说明行的参数。
            sum(p.suffix.lower()=='.gif' for p in output.rglob('*')),  # 续：补全把本轮生成的各项补入待写入的Markdown说明行的参数。
            sum(p.stat().st_size for p in output.rglob('*') if p.is_file())/1024.**2),'',  # 续：补全把本轮生成的各项补入待写入的Markdown说明行的参数。
        '自检覆盖连续碰撞时间、终点越过障碍仍不能穿透、严格共面边界、错开障碍的无接触情况、母头内腔为空而环形实体存在、背景过滤、对称姿态评价和最大3点限制。运行中每次接触均检查首次碰撞时间、停止后实体重叠量以及特征边界残差。报告不承诺所有场景均能达到完整定位，须依据表格如实判断。',''])  # 组织当前批次的说明段落、表头或指标格式，不混入历史实验。
    document.write_text('\n'.join(lines),encoding='utf-8')  # 以UTF-8写入结果目录外的Markdown说明。


def main():  # 解析命令、组织批量实验并仅保存图表与独立说明。
    global METHODS  # 使用本进程统一的方法列表，保证运行、绘图与报告顺序一致。
    parser=argparse.ArgumentParser(description=__doc__)  # 设置或计算运行参数与约束校验器。
    parser.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parent/'results')  # 注册命令行参数--output-dir，用于图表输出目录。
    parser.add_argument('--seeds',type=int,default=10)  # 注册命令行参数--seeds，用于独立布局种子数量。
    parser.add_argument('--seed-start',type=int,default=10)  # 注册命令行参数--seed-start，用于首个布局种子。
    parser.add_argument('--budget',type=int,default=800)  # 注册命令行参数--budget，用于每次运行的动作预算。
    parser.add_argument('--workers',type=int,default=8)  # 注册命令行参数--workers，用于并行工作进程数量。
    parser.add_argument('--solid-counts',type=int,nargs='+',choices=range(1,8),default=list(range(1,8)))  # 注册命令行参数--solid-counts，用于需运行的凸体数量列表。
    parser.add_argument('--start-tools',type=int,nargs='+',choices=range(8),default=[0,7])  # 注册命令行参数--start-tools，用于原有八种探针中的初始工具列表。
    parser.add_argument('--methods',nargs='+',choices=METHODS,default=None)  # 注册命令行参数--methods，用于需执行的策略子集。
    parser.add_argument('--self-test',action='store_true')  # 注册命令行参数--self-test，用于仅执行小规模物理与接口自检。
    parser.add_argument('--smoke-test',action='store_true')  # 注册命令行参数--smoke-test，用于允许小规模流程验证。
    parser.add_argument('--single-seed',action='store_true',help='Complete fixed-layout comparison; requires --seeds 1 and budget >=160.')  # 注册命令行参数--single-seed，用于允许单个指定布局的完整条件对照。
    args=parser.parse_args()  # 设置或计算解析后的运行配置。
    if args.methods is not None:  # 检查当前数据、几何或运行条件，选择相应处理分支。
        METHODS=[method for method in METHODS if method in args.methods]  # 设置或计算四种策略的运行及绘图顺序。
    if args.self_test:  # 检查当前数据、几何或运行条件，选择相应处理分支。
        self_test();return  # 只做小规模自检后立即退出，不启动完整实验或改写既有结果。
    if min(args.seeds,args.budget,args.workers)<1:  # 检查当前数据、几何或运行条件，选择相应处理分支。
        parser.error('seeds, budget and workers must be positive')  # 拒绝不满足实验协议或存储约束的命令行配置。
    if args.single_seed and (args.seeds!=1 or args.budget<160 or args.smoke_test):  # 检查当前数据、几何或运行条件，选择相应处理分支。
        parser.error('--single-seed requires --seeds 1, budget >=160, and no --smoke-test.')  # 拒绝不满足实验协议或存储约束的命令行配置。
    if not args.smoke_test and not args.single_seed and (args.seeds<10 or args.budget<160):  # 检查当前数据、几何或运行条件，选择相应处理分支。
        parser.error('Formal runs require at least 10 seeds and 160 actions; --smoke-test is validation only.')  # 拒绝不满足实验协议或存储约束的命令行配置。
    if len(set(args.solid_counts))!=len(args.solid_counts) or len(set(args.start_tools))!=len(args.start_tools):  # 检查当前数据、几何或运行条件，选择相应处理分支。
        parser.error('duplicate ratio/tool')  # 拒绝不满足实验协议或存储约束的命令行配置。
    self_test()  # 小规模核对连续碰撞、材料差集、接触与无标签输入。
    args.source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()  # 设置或计算本次运行源码SHA256。
    output=args.output_dir.resolve();output.mkdir(parents=True,exist_ok=True)  # 创建当前图表输出目录，已存在时复用。
    if any(p.is_file() and p.suffix.lower() not in ['.png','.gif'] for p in output.rglob('*')):  # 检查当前数据、几何或运行条件，选择相应处理分支。
        parser.error('output must contain charts only')  # 拒绝不满足实验协议或存储约束的命令行配置。
    tasks=[]  # 设置或计算种子、凹凸比例、工具和方法的实验任务笛卡尔积。
    for seed in range(args.seed_start,args.seed_start+args.seeds):  # 逐个独立布局种子构造配对实验，同一布局在各方法间共享。
        for ratio in args.solid_counts:  # 遍历用户指定凸体数，孔数为八减凸体数。
            for start_kind in args.start_tools:  # 遍历指定的原有初始探针，不增加新工具。
                for method in METHODS:  # 对相同布局、凹凸角色和初始探针执行全部选定策略。
                    example=seed==args.seed_start and start_kind==args.start_tools[0]  # 设置或计算是否保留该运行的代表回放帧。
                    tasks.append((seed,ratio,method,args.budget,start_kind,example))  # 将本项加入种子、凹凸比例、工具和方法的实验任务笛卡尔积。
    print('Running {} CCD experiments; {} seeds; {} actions; no raw traces.'.format(len(tasks),args.seeds,args.budget),flush=True)  # 在终端输出自检、运行进度或最终核验信息，不写详细过程日志。
    rows=[];started=time.perf_counter()  # 设置或计算整次运行或批次的高精度起始时刻。
    with ProcessPoolExecutor(max_workers=args.workers) as executor:  # 在受控资源上下文内执行进程池或图表文件操作。
        futures={executor.submit(run_one,task):task for task in tasks}  # 设置或计算进程池任务句柄到配置的对应表。
        for future in as_completed(futures):  # 按任务实际完成次序取回结果，并在内存中累计。
            row=future.result();rows.append(row)  # 将本项加入完整运行的内存结果或表示基准记录。
            print('{}/{} seed={} holes:solids={}:{} initial={} {} located={}/8 contacts={} penetration={:.2e} seconds={:.1f}'.format(  # 在终端输出自检、运行进度或最终核验信息，不写详细过程日志。
                len(rows),len(tasks),row['seed'],8-row['solid_count'],row['solid_count'],row['start_kind'],row['method'],  # 续：补全在终端输出自检、运行进度或最终核验信息，不写详细过程日志的参数。
                row['final_located'],row['raw_points'],row['max_penetration'],row['elapsed']),flush=True)  # 续：补全在终端输出自检、运行进度或最终核验信息，不写详细过程日志的参数。
    rows.sort(key=lambda r:(r['seed'],r['solid_count'],r['start_kind'],METHODS.index(r['method'])))  # 按固定条件顺序整理并发完成的结果，确保表格和代表回放可核查。
    assert hashlib.sha256(Path(__file__).read_bytes()).hexdigest()==args.source_sha256,'source changed during batch'  # 核对批量运行期间源码没有变化，避免混合不同实现的结果。
    # 清理同目录旧图表，避免旧穿透模型结果混入；不删除非图表文件。
    for p in output.rglob('*'):  # 遍历输出目录文件，只处理协议允许保留的图表。
        if p.is_file() and p.suffix.lower() in ['.png','.gif']:p.unlink()  # 在新实验全部完成后删除输出目录内的旧图表，准备写入本批结果。
    tool_gallery(output)  # 展示八类探针的公头与母头外壳内腔。
    summary_plots(output,rows,args.budget,args.solid_counts)  # 按真实运行数据绘制定位、风险和代价统计图。
    benchmark=representation_benchmark(output)  # 设置或计算本次表示查询基准记录。
    for ratio in args.solid_counts:  # 遍历用户指定凸体数，孔数为八减凸体数。
        folder=output/'holes_{}_solids_{}'.format(8-ratio,ratio);folder.mkdir(parents=True,exist_ok=True)  # 创建当前图表输出目录，已存在时复用。
        selected=[r for r in rows if r['solid_count']==ratio]  # 设置或计算均匀裁减后的点集或当前统计条件子集。
        summary_plots(folder,selected,args.budget,[ratio])  # 按真实运行数据绘制定位、风险和代价统计图。
    document=output.parent/'simulate_assembly_3d代码详细解读与结果分析.md'  # 设置或计算位于结果目录外的说明Markdown路径。
    write_report(document,output,rows,benchmark,args,time.perf_counter()-started)  # 只依据本批实验数据生成说明、图表链接和分析表格。
    count=0  # 设置或计算面板数量、记录数或已核验的图表数。
    for p in output.rglob('*'):  # 遍历输出目录文件，只处理协议允许保留的图表。
        if p.is_file():  # 检查当前数据、几何或运行条件，选择相应处理分支。
            assert p.suffix.lower() in ['.png','.gif']  # 核对当前物理、数值或实验约束；失败时明确停止。
            with Image.open(str(p)) as im:im.verify()  # 检查生成图表的文件结构能否被图像库正常读取。
            count+=1  # 累计或修正面板数量、记录数或已核验的图表数。
    print('Complete: {} runs; {} charts; max penetration {:.3e} mm.'.format(len(rows),count,  # 在终端输出自检、运行进度或最终核验信息，不写详细过程日志。
        max(r['max_penetration'] for r in rows)),flush=True)  # 续：补全在终端输出自检、运行进度或最终核验信息，不写详细过程日志的参数。


if __name__=='__main__':main()  # 解析命令、组织批量实验并仅保存图表与独立说明。

