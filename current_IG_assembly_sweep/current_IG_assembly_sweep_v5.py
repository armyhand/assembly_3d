# -*- coding: utf-8 -*-
"""current_IG_assembly_sweep_v5.py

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
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment  # 库存一对一匹配
from scipy.spatial import cKDTree  # 近邻查询
from scipy.spatial.transform import Rotation  # scipy 旋转接口

if __package__:
    from . import stl_contact_v5 as stl_contact, stl_registration_v5 as stl_registration
    from .cad_axes_v5 import DEFAULT_BOARD, DEFAULT_PEG, load_geometry
else:
    import stl_contact_v5 as stl_contact
    import stl_registration_v5 as stl_registration
    from cad_axes_v5 import DEFAULT_BOARD, DEFAULT_PEG, load_geometry

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------
WIDTH = HEIGHT = None
CONTACT_EPS = 2e-07              # 连续接触的浮点容差，不放宽装配定位标准
NAMES = ()


CENTER_TOL = 1.0          # 三维中心容差 mm
ANGLE_TOL = 5.0           # 对称等价姿态容差 度
SPIRAL_RADIUS = 3.0       # 平面螺旋最大半径 mm
SPIRAL_PITCH = 0.6        # 螺旋圈距 mm
SPIRAL_SPACING = 0.4      # 螺旋弧长采样间距 mm
ASSEMBLY_REWARD = 8.0     # 一件成功装配的任务效用权重
SWEEP_INFO_WEIGHT = 0.35  # 扫掠信息量在探索评分中的权重
SWEEP_NOVELTY_WEIGHT = 0.75  # 扫掠新颖度在探索评分中的权重
VOXEL_SIZE = 2.0          # 自由空间体素边长 mm
VOXEL_SHAPE = VOXEL_ORIGIN = VOXEL_CENTERS = None


ASSEMBLY_METHODS = {'information_gain_assembly', 'information_gain_assembly_sweep'}  # 两种装配 IG
SWEEP_METHODS = {'frontier_sweep', 'information_gain_sweep', 'information_gain_assembly_sweep'}  # 三种扫掠变体

# 扫掠装配配置；截面识别与装配轴向深度确认分别处理。
GEOMETRY_CONFIG = dict(
    sensors=1,             # 每次装配后沿螺旋做 1 次安全接近观测
    focus=False,           # 关闭“聚焦当前工具”调度
    assembly_gain=0.0,     # 不附加装配接近几何收益
    discovery='recovery',  # 覆盖发现采用恢复姿态变体
    tool_order=True,       # 用工具几何覆盖评分确定整轮换件顺序
    coverage_grid=2.0,     # 独立覆盖栅格间距 2mm
    independent_coverage=True,  # 每 3 个总动作做一次独立全域覆盖
    cylinder_depth=False,  # STL 配准直接估计装配深度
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


CAD_TARGETS = None
CAD_SCENE = None
CAD_BOARD = None
CAD_PARTITIONS = None
CAD_ENVIRONMENT = None
CAD_ROTATIONS = None


def station_cells(points, partitions=None):
    """只使用公开面板分区划分九个工位，不使用孔心或模板编号。"""
    partitions = CAD_PARTITIONS if partitions is None else partitions
    columns = np.searchsorted(partitions[0], points[:, 0])
    rows = 2 - np.searchsorted(partitions[1], points[:, 1])
    return rows * 3 + columns


def station_reference(points):
    cell = int(station_cells(points[:1])[0])
    horizontal = np.r_[0., CAD_PARTITIONS[0], CAD_BOARD['width']]
    vertical = np.r_[0., CAD_PARTITIONS[1], CAD_BOARD['height']]
    column, row = cell % 3, 2 - cell // 3
    return np.array([horizontal[column:column + 2].mean(), vertical[row:row + 2].mean()])


def field(points, kind, pose=None):
    """计算 STL 截面和深度的有符号场。"""
    return stl_registration.field(points, CAD_TARGETS[kind], pose)


PROBE_CELLS = {}   # 探针凸分解缓存
PROBE_SAMPLES = {}  # 探针表面预测样本缓存


def probe_cells(kind, female):
    """取得夹持件的 STL 网格。"""
    if female:
        raise ValueError('STL 场景使用公头夹持件与固定孔板')
    key = (kind, female)
    if key not in PROBE_CELLS:
        PROBE_CELLS[key] = [CAD_TARGETS[kind]['mesh']]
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
    """由探针 STL 表面采样，最多保留 80 点。"""
    key = (kind, female)
    if key not in PROBE_SAMPLES:
        dense = []
        for p in probe_cells(kind, female):
            vertices = p['vertices']
            dense.extend(vertices)
            for fraction in [0.25, 0.5, 0.75]:  # 棱边四分位点
                dense.extend((1.0 - fraction) * vertices[p['edges'][:, 0]] + fraction * vertices[p['edges'][:, 1]])
            dense.extend(vertices[p['faces']].mean(axis=1))  # 面片重心
        points = voxel_unique(dense, 0.3, 2000)
        PROBE_SAMPLES[key] = points[np.linspace(0, len(points) - 1, min(len(points), 80)).astype(int)]
    return PROBE_SAMPLES[key]


def make_scene(seed, solid_count):
    """复制固定 STL 孔板的工位位姿，种子仅影响探索策略。"""
    if solid_count:
        raise ValueError('STL 场景为固定孔板，solid_count 应为 0。')
    ensure_cad_scene()
    return [dict(site, pose=site['pose'].copy()) for site in CAD_SCENE]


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
    return voxel_unique(transform(cloud, pose), 0.6, 240)


def contact_field(points, kind, pose=None, smooth=False):
    """计算接触点与 STL 孔轮廓的残差。"""
    return field(points, kind, pose)


def fit_candidate(points, kind, initial=None, nfev=60, empty=None, male=None):
    """截面配准与自由证据联合拟合。"""
    return stl_registration.fit(points, CAD_TARGETS[kind], initial, nfev, empty, station_reference(points))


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
    """多边形柱须评价完整旋转风险；只有回转体绕轴转动不制造虚假风险。"""
    cov = estimate['covariance'][3:, 3:]
    return float(np.trace(cov)) if CAD_TARGETS[estimate['kind']]['order'] else 0.


def public_grid():
    """创建不依赖隐藏布局的四毫米公开覆盖栅格。"""
    return np.array(
        [[x, y, -12.0] for y in np.arange(2.0, HEIGHT, 4.0) for x in np.arange(2.0, WIDTH, 4.0)]
    )


def pose_error(estimated, true, kind):
    """评价中心误差和考虑形状对称性的角度误差（度）。"""
    center = float(np.linalg.norm(estimated[:3] - true[:3]))
    (a, b) = (rotation(estimated[3:]), rotation(true[3:]))
    if not CAD_TARGETS[kind]['order']:
        angle = np.arccos(np.clip(np.dot(a[:, 2], b[:, 2]), -1., 1.))
    else:
        traces = np.einsum('ij,nji->n', a.T.dot(b), CAD_ROTATIONS[kind])
        angle = np.arccos(np.clip((traces.max() - 1.) * .5, -1., 1.))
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
        located=correct, complete=correct == len(scene), confirmed_located=confirmed_correct,
        accepted=accepted, seen_estimates=len(belief.estimates),
        center_error=float(np.mean(centers)) if centers else float('nan'),
        angle_error=float(np.mean(angles)) if angles else float('nan'),
    )


# ---------------------------------------------------------------------------
# 扫掠 / 接触旋转 / 装配螺旋
# ---------------------------------------------------------------------------
def pivot_pose(pose, pivot, axis, angle):
    """计算绕接触支点旋转 angle 后的工具位姿（[xyz, rotvec]）。"""
    matrix = rotation(np.asarray(axis) * angle)
    translation = pivot + matrix.dot(pose[:3] - pivot)  # 位置绕支点旋转
    orientation = Rotation.from_matrix(matrix.dot(rotation(pose[3:]))).as_rotvec()  # 姿态左乘 R
    return np.r_[translation, orientation]


def rotation_prefix(command, pose, pivot, axis, angle, environment):
    """通过区间细分认证安全旋转前缀，返回安全终点位姿、安全比例与检查次数。"""
    return stl_contact.rotation_prefix(CAD_TARGETS[command['kind']], pose, pivot, axis, angle,
                                       environment, pivot_pose)


def certified_translation_prefix(command, start, target, environment, diagnostics=None):
    """计算 STL 碰撞约束下的安全平移前缀。"""
    return stl_contact.translation(CAD_TARGETS[command['kind']], start, target, environment)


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
    physical, features, owners, penetration = stl_contact.contacts(
        CAD_TARGETS[command['kind']], pose, environment, command.get('surface_slide', False))
    return spread_points(physical), spread_points(features), penetration, 0.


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


def swept_voxels(command, start_pose, end_pose):
    """把实际执行的 STL 工具扫掠体编码为自由空间体素。"""
    if not np.allclose(start_pose[3:], end_pose[3:], atol=1e-12):
        raise ValueError('Swept evidence requires fixed orientation')
    return stl_contact.swept_voxels(CAD_TARGETS[command['kind']], start_pose, end_pose,
                                    VOXEL_ORIGIN, VOXEL_SIZE, VOXEL_SHAPE)


def spiral_poses(command):
    """生成半径受限的平面装配螺旋（阿基米德螺旋，路径不读取真实目标）。(螺旋过程中姿态不改变)"""
    origin = np.asarray(command['pose'], float)
    poses = [origin.copy()]  # 首先检查名义位姿
    theta = 0.0
    slope = SPIRAL_PITCH / (2.0 * np.pi)  # 半径 = 斜率 × 展开角
    maximum = SPIRAL_RADIUS / slope  # 达到最大半径时结束
    while theta < maximum:
        theta = min(maximum, theta + min(0.4, SPIRAL_SPACING / np.sqrt(slope**2 + (slope * theta) ** 2)))
        pose = origin.copy()
        pose[:2] += slope * theta * np.array([np.cos(theta), np.sin(theta)])  # 只在参考平面内搜索
        if np.all(pose[:2] >= [1.0, 1.0]) and np.all(pose[:2] <= [WIDTH - 1., HEIGHT - 1.]):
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
    if len(indices):
        template = CAD_TARGETS[item['kind']]
        if 'slot' in item:
            for index in indices:
                if stl_contact.fits(template, poses[index], CAD_ENVIRONMENT):
                    return int(index)
            return None
        for index in indices:
            if stl_registration.compatible(template, poses[index], item['pose']):
                return int(index)
        return None
    return None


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
        """复制已注册的 STL 场景，并检查碰撞几何。"""
        self.seed = seed
        self.solid_count = solid_count
        self.scene = make_scene(seed, solid_count)
        self.environment = CAD_ENVIRONMENT
        self.material_checks = stl_contact.check_geometry(self.environment, CAD_TARGETS, self.scene)
        self.contact_search_history = []  # 仅记录实际探测目标，不读取隐藏场景布局。
        self.contact_search_serial = 0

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
        if 'retained_points' in command:
            observation, audit = self._search_contacts(command, observation, audit)
        return (observation, audit)

    def _search_contacts(self, command, observation, audit):
        """保持板面切向接触搜索；途中检测凸体阻挡、孔口轮廓和支撑丢失。"""
        retained = np.asarray(command['retained_points'], float).reshape(-1, 3)
        retained_ids = set(map(tuple, np.floor(retained / 0.25).astype(np.int64)))
        desired = max(2, int(command.get('target_samples', 10)))
        pieces = [observation['points']]
        identifiers = [observation.get('sweep_ids', np.empty(0, int))]
        micros = list(observation.get('micro_observations', []))
        initial_command = dict(command)
        initial_command.pop('retained_points', None)
        initial_command['pose'] = command['pose'].copy()
        for micro in micros:
            micro.setdefault('command', initial_command)
        micros.append(dict(points=observation['points'], executed_pose=observation['executed_pose'].copy(),
                           command=initial_command))
        previous_pose = observation['executed_pose'].copy()
        path = [previous_pose.copy()]
        target = np.asarray(command.get('target_xy', command['pose'][:2]), float)
        trial_targets = [target.copy()]
        self.contact_search_history.append(target.copy())
        self.contact_search_serial += 1
        moving_vertices = np.vstack([part['vertices'] for part in probe_cells(command['kind'], command['female'])])
        moved = moving_vertices.dot(rotation(previous_pose[3:]).T)
        support = moved[moved[:, 2] <= moved[:, 2].min() + 1e-6].mean(axis=0)
        board_level = -moved[:, 2].min() ##版面高度
        sensor = dict(initial_command, surface_slide=True)
        sensor['pose'] = previous_pose.copy()
        trials = backgrounds = checks = 0
        travel = horizontal = vertical = 0.0
        events = []
        last_feature = (np.mean(observation['points'][:, :2], axis=0)
                        if len(observation['points']) else target.copy())
        pivot_rotations = 0
        support_lost = False

        def new_count():
            ids = set(map(tuple, np.floor(np.vstack(pieces) / 0.25).astype(np.int64)))
            return len(ids - retained_ids)

        def move_to(destination):
            """只执行连续认证的平移；不改变工具姿态或抬到高空。"""
            nonlocal previous_pose, checks, travel, horizontal, vertical
            start = previous_pose.copy()
            endpoint, fraction = certified_translation_prefix(sensor, start, destination, self.environment)
            checks += 1
            delta = endpoint[:3] - start[:3]
            travel += np.linalg.norm(delta)
            horizontal += np.linalg.norm(delta[:2])
            vertical += abs(delta[2])
            if np.linalg.norm(delta) > 1e-10:
                path.append(endpoint.copy())
                if command.get('collect_sweep'):
                    identifiers.append(swept_voxels(sensor, start, endpoint))
            previous_pose = endpoint.copy()
            return fraction

        def read_contact(event=None):
            """读取当前实际接触；孔口轮廓对应现有理想接触点传感器。"""
            nonlocal trials, backgrounds, last_feature
            physical, points, penetration, residual = contacts_at_pose(
                self.scene, self.environment, sensor, previous_pose)
            sensor_command = dict(sensor, pose=previous_pose.copy(), executed_pose=previous_pose.copy())
            micros.append(dict(points=points, executed_pose=previous_pose.copy(), command=sensor_command))
            pieces.append(points)
            trials += 1
            backgrounds += int(len(physical) > 0 and not len(points))
            audit['max_penetration'] = max(audit['max_penetration'], penetration)
            audit['max_boundary_residual'] = max(audit['max_boundary_residual'], residual)
            audit['raw_vertices'] += len(points)
            point = previous_pose[:2] + support[:2]
            trial_targets.append(point.copy())
            self.contact_search_history.append(point.copy())
            if len(points):
                last_feature = np.mean(points[:, :2], axis=0)
                event = event or ('rim' if np.max(np.abs(points[:, 2])) <= CONTACT_EPS * 5. else 'geometry')
            if event:
                events.append(dict(kind=event, pose=previous_pose.copy(), points=len(points)))
            return physical, points

        def pivot_tool():
            """绕实测支点倾转，缩小宽底支撑；支点不移动，整个旋转连续认证。"""
            nonlocal previous_pose, support, board_level, pivot_rotations
            physical, unused = read_contact()
            if not len(physical):
                return False
            origin = previous_pose.copy()
            vertices = transform(moving_vertices, origin)
            lowest = vertices[vertices[:, 2] <= vertices[:, 2].min() + 1e-6]
            for index in range(24):
                angle = (index + self.contact_search_serial) * 2.0 * np.pi / 24.0 + .031
                axis = np.array([np.cos(angle), np.sin(angle), 0.])
                slope = np.array([-axis[1], axis[0], 0.])
                pivot = lowest[np.argmin(lowest.dot(slope))]
                if np.min(np.linalg.norm(physical - pivot, axis=1)) > 1e-5:
                    continue
                end, accepted, tested = rotation_prefix(sensor, origin, pivot, axis, .3, self.environment)
                observation['rotation_checks'] = observation.get('rotation_checks', 0) + tested
                if accepted < .1:
                    continue
                actual = .3 * accepted
                count = max(1, int(np.ceil(np.rad2deg(actual))))
                for sample in range(1, count + 1):
                    pose = pivot_pose(origin, pivot, axis, actual * sample / count)
                    path.append(pose.copy())
                    if command.get('collect_sweep'):
                        identifiers.append(swept_voxels(sensor, pose, pose))
                previous_pose = end.copy()
                sensor['pose'][3:] = end[3:]
                moved_now = moving_vertices.dot(rotation(end[3:]).T)
                support = moved_now[moved_now[:, 2] <= moved_now[:, 2].min() + 1e-6].mean(axis=0)
                board_level = -moved_now[:, 2].min()
                observation['rotation_radians'] = observation.get('rotation_radians', 0.) + actual
                pivot_rotations += 1
                read_contact('contact_pivot')
                return True
            return False

        def approach_at(point, stop_on_feature=False):
            """固定当前姿态，以至多0.75mm切向步长平移，逐步检查接触变化。"""
            nonlocal previous_pose, support_lost
            initial_novel = new_count()
            # 已探入孔内时只退回孔口高度，以免侧移撞壁；不做背景板上的反复抬起。
            if previous_pose[2] < board_level - CONTACT_EPS:
                destination = previous_pose.copy()
                destination[2] = board_level
                move_to(destination)
            origin = previous_pose.copy()
            destination = origin.copy()
            destination[:2] = np.asarray(point) - support[:2]
            count = max(1, int(np.ceil(np.linalg.norm(destination[:2] - origin[:2]) / 0.75)))
            found = False
            for index in range(1, count + 1):
                next_pose = previous_pose.copy()
                next_pose[:2] = origin[:2] + (destination[:2] - origin[:2]) * index / count
                fraction = move_to(next_pose)
                physical, points = read_contact('obstacle' if fraction < 1. - 1e-8 else None)
                found |= bool(len(points))
                if not len(physical):
                    # 支撑丢失：以原固定姿态向下跟随至实际孔壁/孔底，检测凹孔。
                    if not support_lost:
                        follow = previous_pose.copy()
                        follow[2] = min(command['pose'][2], board_level - 1.0)
                        before = previous_pose[2]
                        move_to(follow)
                        unused, points = read_contact('support_loss')
                        found |= bool(len(points))
                        if previous_pose[2] < before - CONTACT_EPS:
                            events[-1]['drop'] = float(before - previous_pose[2])
                    support_lost = True
                elif previous_pose[2] > board_level + CONTACT_EPS and fraction >= 1. - 1e-8:
                    # 从凸体顶面离开时向下顺应，直到重新接触背景板或下一表面。
                    follow = previous_pose.copy()
                    follow[2] = board_level
                    move_to(follow)
                    unused, points = read_contact()
                    found |= bool(len(points))
                    support_lost = False
                else:
                    support_lost = False
                if new_count() >= desired or (stop_on_feature and new_count() > initial_novel):
                    break
                if fraction < 1. - 1e-8:
                    break  # 遇凸体立即停止；后续目标改变切向方向，不能穿过去。
                if previous_pose[2] < board_level - CONTACT_EPS:
                    destination_up = previous_pose.copy()
                    destination_up[2] = board_level
                    move_to(destination_up)
            return new_count() > initial_novel

        # 宽底工具可在实际支点处倾转为点/边支撑，改善孔口和狭臂的可达性。
        if new_count() < desired and np.sum(moved[:, 2] <= moved[:, 2].min() + 1e-6) > 2:
            pivot_tool()
        # 原命中特征附近换方向滑动，收集多个侧面；目标只由实测点构造。
        center = last_feature.copy()
        for index in range(48 if len(observation['points']) else 0):
            if new_count() >= desired:
                break
            radius = [0.7, 1.4, 2.4, 3.8, 5.5, 7.5][index // 8 % 6]
            angle = (index + self.contact_search_serial * 3) * 2.399963229728653
            point = np.clip(center + radius * np.array([np.cos(angle), np.sin(angle)]), [1., 1.], [WIDTH - 1., HEIGHT - 1.])
            approach_at(point)
        # 保留原公开网格与历史新颖度顺序，仅将移动执行改为贴板连续探测。
        gx, gy = np.meshgrid(np.arange(2., WIDTH, 2.), np.arange(2., HEIGHT, 2.), indexing='ij')
        grid = np.c_[gx.ravel(), gy.ravel()]
        history = np.asarray(self.contact_search_history).reshape(-1, 2)
        distance = cKDTree(history).query(grid)[0] if len(history) else np.full(len(grid), 50.)
        priority = np.linalg.norm(grid - target, axis=1) + 30.0 * np.exp(-distance / 1.5)
        for candidate_index, point in enumerate(grid[np.argsort(priority, kind='stable')]):
            if new_count() >= 2:
                break
            if np.min(np.linalg.norm(np.asarray(trial_targets) - point, axis=1)) < 0.3:
                continue
            if candidate_index and candidate_index % 24 == 0 and new_count() < 2:
                pivot_tool()
            if approach_at(point, stop_on_feature=True):
                center = last_feature.copy()
                for index in range(32):
                    radius = [0.7, 1.4, 2.4, 3.8][index // 8]
                    angle = (index + self.contact_search_serial * 3) * 2.399963229728653
                    nearby = np.clip(center + radius * np.array([np.cos(angle), np.sin(angle)]), [1., 1.], [WIDTH - 1., HEIGHT - 1.])
                    approach_at(nearby)
                    if new_count() >= desired:
                        break
        count = new_count()
        if count < 2:
            raise RuntimeError('Surface contact search exhausted the public plane without two novel feature points')
        observation['points'] = voxel_unique(np.vstack(pieces), 0.25, 10000)
        observation['executed_pose'] = previous_pose
        command['pose'][3:] = previous_pose[3:]
        observation['sweep_ids'] = np.unique(np.concatenate(identifiers))
        observation['micro_observations'] = micros
        observation['search_path'] = np.asarray(path)
        observation['slide_path'] = observation['search_path']
        observation['slide_events'] = events
        observation['slide_distance'] = float(horizontal)
        observation['slide_vertical_distance'] = float(vertical)
        observation['slide_checks'] = checks
        observation['slide_pivots'] = pivot_rotations
        observation['contact_search_targets'] = np.asarray(trial_targets)
        observation['contact_search_final_target'] = trial_targets[-1].copy()
        observation['contact_search_queries'] = trials
        observation['contact_search_backgrounds'] = backgrounds
        observation['contact_search_translation'] = float(travel)
        observation['new_contact_voxels'] = count
        observation['physical_readouts'] = 1 + int(observation.get('rotation_queries', 0)) + trials
        audit['contact_search_queries'] = trials
        audit['new_contact_voxels'] = count
        return observation, audit


    def _query_scene(self, command):
        """首次接触查询（等价 v5 _geometry_query_scene）。"""
        environment = self.environment
        template = CAD_TARGETS[command['kind']]
        endpoint = command['pose'].copy()
        approach = np.array(command.get('approach', [0., 0., 1.]), float)
        start = endpoint.copy()
        start[:3] += approach / np.linalg.norm(approach) * command.get('approach_distance', 70.)
        executed, fraction = stl_contact.translation(template, start, endpoint, environment)
        physical, features, owners, penetration = stl_contact.contacts(template, executed, environment, False)
        points = spread_points(features)
        blocked = bool(fraction < 1. - 1.e-10)
        observation = dict(points=points, executed_pose=executed, blocked=blocked)
        audit = dict(owners=owners, first_fraction=fraction, start_pose=start, raw_vertices=len(features),
                     max_penetration=penetration, max_boundary_residual=0.,
                     background_blocked=blocked and not len(points))
        return observation, audit


    def _explore_contact(self, command, observation, audit, angle_degrees=16.0, branches=4, release=0.35):
        """接触后绕支点做有界旋转 + 再接触 + 安全返回（探索操作：先接触后偏转）。"""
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
        """沿装配螺旋执行安全接近/撤回，采集实测几何（装配操作）。"""
        path = command['spiral_path']
        indices = np.unique(np.linspace(0, len(path) - 1, min(count, len(path))).astype(int))  # 沿已执行前缀均匀取观测点
        (observations, audits) = ([], [])
        travel = 0.0
        previous_start = None
        for index in indices:
            pose = path[index].copy()
            if count == 1:
                pose = path[-1].copy()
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
        ensure_cad_scene()
        self.points = np.empty((0, 3))   # 累计无标签接触点
        self.tracks = []                  # 拟合轨迹（每个空间簇 × 各类模板候选）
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
    def groups(self, points):
        """按公开工位分区聚合接触点。"""
        if not len(points):
            return []
        station = station_cells(points)
        return [np.flatnonzero(station == index) for index in np.unique(station)]


    def local_free(self, points, male, empty=None):
        """选择拟合邻域及对应半空间内的自由证据。"""
        cloud = VOXEL_CENTERS[self.free_mask & (VOXEL_CENTERS[:, 2] < 0.) &
                               (VOXEL_CENTERS[:, 2] > -CAD_BOARD['thickness'])]
        if empty is not None and len(empty):
            cloud = np.vstack([cloud, empty[(empty[:, 2] < 0.) & (empty[:, 2] > -CAD_BOARD['thickness'])]])
        same_cell = station_cells(cloud) == station_cells(points[:1])[0]
        return voxel_unique(cloud[same_cell], .6, 2400)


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
            modes = []
            for pose in candidate.get('pose_modes', [candidate['pose']]):
                signed = field(cloud, kind, pose)
                violation = np.maximum(-signed if measured_male else signed, 0.0)
                if float(np.mean(violation**2)) <= penalty + 0.0025:
                    modes.append(pose)
            candidate['pose_modes'] = modes or [candidate['pose']]
        candidate['cross_section_score'] = candidate['score']
        return candidate

    def rejection_costs(self):
        """一致且有多方向支撑的密集簇保留为待解释对象，拒绝代价随证据而增加。"""
        values = []
        for track in self.tracks:
            cloud = self.points[track['indices']]
            singular = np.linalg.svd(cloud - cloud.mean(axis=0), compute_uv=False)
            diversity = len(singular) > 1 and singular[1] > 0.6
            values.append(5.0 + (min(20.0, len(cloud) * 0.35) if diversity else 0.0))
        return np.asarray(values)

    def confirm_cross_section(self, estimate, gap):
        """截面模板确认与完整装配位姿确认分开，轴向深度交给装配操作确认。"""
        estimate['assignment_gap'] = gap
        estimate['section_confirmed'] = bool(
            estimate['points'] >= 10 and gap > 0.35 and estimate['surface_cost'] < 0.015
            and estimate.get('free_cost', 0.0) < 0.015
            and estimate.get('section_rank', estimate['rank']) >= 3)
        axis = rotation(estimate['pose'][3:])[:, 2]
        projector = np.eye(3) - np.outer(axis, axis)
        estimate['section_translation_variance'] = float(np.trace(
            projector.dot(estimate['covariance'][:3, :3]).dot(projector)))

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
            scores = np.c_[scores, np.repeat(self.rejection_costs()[:, None], len(self.tracks), axis=1)]
            used_tracks = set()
            for kind, known in self.completed.items():  # 已确认对象关联到最近轨迹并锁定
                distances = [np.mean(abs(field(self.points[t['indices']], kind, known['pose']))) for t in self.tracks]
                index = int(np.argmin(distances))
                if distances[index] < 0.3:
                    used_tracks.add(index)
                    known['track'] = index
                scores[:, kind] = 1000000.0  # 已完成模板不再抢占未完成对象
            for index in used_tracks:
                scores[index, :len(NAMES)] = 1000000.0
            rng = np.random.RandomState(870 + self.steps)
            maps = []
            for sample in range(6):
                perturb = np.zeros_like(scores) if sample == 0 else rng.gumbel(size=scores.shape) * 0.6
                (rr, cc) = linear_sum_assignment(scores + perturb)  # 对剩余库存重新一对一匹配
                items = []
                for i, j in zip(rr, cc):
                    if j < len(NAMES):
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
                assigned_tracks = {item.get('track') for item in items}
                unexplained = [dict(track=index, center=track['center'].copy(), points=track['count'])
                               for index, track in enumerate(self.tracks)
                               if index not in assigned_tracks and index not in used_tracks]
                maps.append(dict(items=items, score=cost, unexplained=unexplained))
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
                needed = 6
                translation = 3.0 * np.sqrt(max(0.0, np.linalg.eigvalsh(estimate['covariance'][:3, :3])[-1]))
                angular = 3.0 * np.sqrt(max(0.0, orientation_variance(estimate)))
                self.confirm_cross_section(estimate, gap)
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
                    (free_samples(micro.get('command', entry['command']), micro['executed_pose'])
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
                for track in self.previous:
                    if np.any(np.linalg.norm(sweep[:, :2] - track['center'][:2], axis=1) < 13.0):
                        track['empty_count'] = -1  # 附近出现新自由证据时使缓存失效
            if 'command' in observation:
                samples = [
                    free_samples(micro.get('command', observation['command']), micro['executed_pose'])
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
            self.points = voxel_unique(np.vstack([self.points, new]), 0.25,
                                       max(2000, len(self.points) + len(new)))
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
            for kind in range(len(NAMES)):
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
                    if len(points) >= last_restart + 12 and (candidate['cost'] > 1e-10
                            or previous.get('depth_unresolved') or previous.get('rank', 0) < 6):
                        fresh = self.fit_free(points, kind, empty=empty, male=male)  # 新增点后重新多起点搜索
                        if fresh['score'] < candidate['score']:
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
            scores = np.hstack([scores, np.repeat(self.rejection_costs()[:, None], len(tracks), axis=1)])
            map_rng = np.random.RandomState(870 + self.steps)
            for sample in range(6):  # 1 张原始 + 5 张扰动指派地图
                perturb = np.zeros_like(scores) if sample == 0 else map_rng.gumbel(size=scores.shape) * 0.6
                (row, col) = linear_sum_assignment(scores + perturb)
                (items, cost) = ([], 0.0)
                for i, j in zip(row, col):
                    cost += scores[i, j]
                    if j < len(NAMES):
                        items.append(dict(
                            tracks[i]['candidates'][j], track=i,
                            male=bool(np.max(self.points[tracks[i]['indices'], 2]) > 1e-05),
                        ))
                assigned_tracks = {item['track'] for item in items}
                unexplained = [dict(track=index, center=track['center'].copy(), points=track['count'])
                               for index, track in enumerate(tracks) if index not in assigned_tracks]
                self.maps.append(dict(items=items, score=float(cost), unexplained=unexplained))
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
                needed = 6
                translation = 3.0 * np.sqrt(max(0.0, np.linalg.eigvalsh(estimate['covariance'][:3, :3])[-1]))
                angular = 3.0 * np.sqrt(max(0.0, orientation_variance(estimate)))
                self.confirm_cross_section(estimate, gap)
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
        association = float(np.mean(-np.sum(probabilities * np.log(np.maximum(probabilities, 1e-15)), axis=1)) / np.log(len(NAMES) + 1.))
        unexplained = float(np.mean(probabilities[:, -1]))
        pose = float(np.mean([  # 平移方差迹 + 可观测旋转方差
            min(np.trace(e['covariance'][:3, :3]) / 12.0 + orientation_variance(e) / 0.06, 1.0)
            for e in self.estimates
        ]))
        missing = 1.0 - len(self.estimates) / len(NAMES)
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
        self.order = list(range(start_kind, len(NAMES))) + list(range(start_kind))  # 成功后固定顺序切换
        self.exploration_steps = 0
        self.action_steps = 0             # 探索和装配共享的高层动作时钟
        self.last_attempt = -100
        self.failed = []                  # 保存失败位姿和证据量
        self.assembly_decisions = []
        self.last_decision = None
        self.inventory = dict(inventory or {k: False for k in range(len(NAMES))})  # 已知互补库存公母属性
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
        (grid_x, grid_y) = np.meshgrid(np.arange(2.0, WIDTH, spacing), np.arange(2.0, HEIGHT, spacing), indexing='ij')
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
            (grid_x, grid_y) = np.meshgrid(np.arange(2.0, WIDTH, spacing), np.arange(2.0, HEIGHT, spacing), indexing='ij')
            self.search_grid = np.c_[grid_x.ravel(), grid_y.ravel()]  # 2mm 独立覆盖栅格
            self.grid = np.c_[self.search_grid, np.zeros(len(self.search_grid))]

        spacing = 8.0
        gx, gy = np.meshgrid(np.arange(spacing / 2, WIDTH, spacing),
                             np.arange(spacing / 2, HEIGHT, spacing), indexing='ij')
        self.coverage_candidates = np.c_[gx.ravel(), gy.ravel()]
        self.coverage_candidates = self.coverage_candidates[self.rng.permutation(len(self.coverage_candidates))]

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
            nearby = [e for e in m['items'] if np.linalg.norm(e['pose'][:2] - command['pose'][:2]) < 78.]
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
                    material = cloud[:, 2].copy()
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
                if np.linalg.norm(item['pose'][:2] - command['pose'][:2]) >= 78.:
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
                if np.linalg.norm(item['pose'][:2] - command['target_xy']) > 46.:
                    continue
                signed = field(points, item['kind'], item['pose'])
                near = unseen & (np.abs(signed) < 3.0)  # 未观测且距预测表面 <3mm 的体素
                uncertainty = min(3.0, item.get('section_translation_variance', np.trace(item['covariance'][:3, :3]))
                                  + 20.0 * orientation_variance(item))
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
        coverage = not groups or (len(groups) < len(NAMES) and step % 3 == 0)
        if groups and len(groups) < len(NAMES):  # 尚缺对象时检查局部访问配额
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
                        pv = estimate.get('section_translation_variance', np.trace(estimate['covariance'][:3, :3])) + 20.0 * orientation_variance(estimate)
                        priority += min(2.0, pv) - 2.0 + min(2.0, estimate['cost'] * 20.0)
                        if estimate.get('section_confirmed', estimate.get('confirmed', False)) and len(group) >= 18:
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
            points[:, :2] = np.clip(points[:, :2], [1.0, 1.0], [WIDTH - 1., HEIGHT - 1.])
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
        """保留原来的 18 个位置和每点的三个朝向。"""
        groups = self.belief.groups(self.belief.points)
        if not groups:
            return None, None
        priorities = []
        contexts = []
        for group in groups:
            center = self.belief.points[group, :2].mean(axis=0)
            track = min(range(len(self.belief.tracks)),
                        key=lambda i: np.linalg.norm(self.belief.tracks[i]['center'][:2] - center),
                        default=None)
            if track is not None and np.linalg.norm(self.belief.tracks[track]['center'][:2] - center) >= 8.0:
                track = None
            masses = np.zeros(len(NAMES) + 1)
            for candidate_map in self.belief.maps:
                item = next((e for e in candidate_map['items'] if e['track'] == track), None)
                masses[item['kind'] if item is not None else -1] += candidate_map['weight']
            if masses.sum():
                masses /= masses.sum()
            else:
                masses[-1] = 1.0
            estimate = next((e for e in self.belief.estimates if e['track'] == track), None)
            confirmed = estimate is not None and (estimate.get('assembled') or estimate.get('section_confirmed'))
            uncertainty = entropy(masses) / np.log(len(masses))
            if not confirmed:
                uncertainty = max(uncertainty, 0.5, 1.0 - masses[:-1].max())
            visit = sum(action.get('exploration_scope') == 'local'
                        and np.linalg.norm(action['target_xy'] - center) < 11.0 for action in self.actions)
            priority = uncertainty * 24.0 / (24.0 + len(group)) / np.sqrt(1.0 + visit)
            if confirmed and (estimate['kind'] != self.current_kind or estimate.get('assembled')):
                priority *= 0.15
            priorities.append(priority)
            contexts.append((uncertainty, float(masses[self.current_kind])))
        index = int(np.argmax(priorities))
        priority = priorities[index]
        uncertainty, held_mass = contexts[index]
        cloud = self.belief.points[groups[index]]
        center = cloud.mean(axis=0)
        center[:2] = (cloud[:, :2].max(axis=0) + cloud[:, :2].min(axis=0)) * 0.5
        visit = sum((np.linalg.norm(entry.get('target_xy', entry['pose'][:2]) - center[:2]) < 11.0 for entry in self.actions))
        extent = float(np.clip(np.ptp(cloud[:, :2], axis=0).max() * 0.5 + 1.0, 2.5, 32.))
        (commands, records) = ([], [])
        for index in range(18):  # 18 个位置 × 3 个朝向
            angle = (visit + index) * 2.399963
            radius = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25][(visit + index) % 6] * extent
            point = center + np.array([radius * np.cos(angle), radius * np.sin(angle), 0.0])
            point[:2] = np.clip(point[:2], [1.0, 1.0], [WIDTH - 1., HEIGHT - 1.])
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
            (mi, pose, distinct) = self.information(command)
            metrics = self.sweep_metrics(command)
            score = mi + 0.1 * pose + SWEEP_INFO_WEIGHT * metrics['sweep_ig']
            commands.append(command)
            records.append(dict(
                mi=mi, pose=pose, distinct=distinct,
                score=float(score), coverage=False, **metrics,
            ))
        selected = int(np.argmax([record['score'] for record in records]))
        record = records[selected]
        record.update(priority=priority, template_uncertainty=uncertainty, held_template_mass=held_mass)
        return commands[selected], record

    def exploration_candidate(self):
        """同一步并行评估全局和局部候选，只在决定后提交历史。"""
        self.sweep_cache = {}
        coverage, coverage_record = self.independent_coverage_candidate()
        local, local_record = self._swept_exploration_candidate()
        return coverage, coverage_record, local, local_record

    def independent_coverage_candidate(self):
        """比较均匀网格上各点的位置新颖度和扫掠新颖度。"""
        grid = self.coverage_candidates
        history = [action.get('contact_search_targets', [action['target_xy']]) for action in self.actions]
        distance = cKDTree(np.concatenate(history, axis=0)).query(grid)[0] if history else np.full(len(grid), 12.)
        position = distance / (distance + 4.0)
        for item in self.belief.estimates:
            if item.get('assembled') or item.get('section_confirmed'):
                position[np.linalg.norm(grid - item['pose'][:2], axis=1) < 8.0] *= 0.25
        # 扫掠新颖度不高于 1，按上界筛掉无法胜出的候选。
        bounds = 0.5 * position + SWEEP_NOVELTY_WEIGHT
        best = -1.0
        orientation = (0, 0, 0, 1, 2, 3, 4)[self.global_actions % 7]
        for index in np.argsort(-bounds, kind='stable'):
            if bounds[index] <= best:
                break
            command = self.oriented_command(grid[index], orientation)
            sweep = self.sweep_metrics(command)['sweep_novelty'] if self.use_sweep else 0.0
            score = 0.5 * position[index] + SWEEP_NOVELTY_WEIGHT * sweep
            if score > best:
                best = score
                best_command = command
                record = dict(score=float(score), coverage=True, novelty=float(position[index]), sweep_novelty=sweep)
        return best_command, record

    # ---- 装配候选与信息 ---- #
    def local_evidence_count(self, pose):
        """统计目标邻域的已测接触证据数量。"""
        return int(np.sum(np.linalg.norm(self.belief.points[:, :2] - pose[:2], axis=1) < 13.0))

    def attempts(self):
        """按截面生成装配候选，同时保留柱体可行的轴向深度模式。"""
        kind = self.current_kind
        if kind is None:
            return []
        result = []
        seen = set()
        for candidate_map in self.belief.maps:
            for item in candidate_map['items']:
                if item['kind'] != kind or item.get('assembled') or item['points'] < 8:
                    continue
                if item.get('axis_support', 0) < len(CAD_TARGETS[kind]['holes']):
                    continue
                if bool(item['male']) != self.inventory[kind]:
                    continue
                alternatives = self.terminal_hypotheses(item)
                hypotheses = alternatives[0] if alternatives is not None else [item]
                for hypothesis in hypotheses:
                    pose = hypothesis['pose']
                    signature = tuple(np.round(pose / [.15, .15, .15, .025, .025, .025]).astype(int))
                    if signature in seen:
                        continue
                    seen.add(signature)
                    repeated = any(
                        previous['kind'] == kind and
                        pose_error(pose, previous['pose'], kind)[0] < .55 and
                        pose_error(pose, previous['pose'], kind)[1] < 2.0
                        for previous, count in self.failed)
                    if repeated:
                        continue
                    result.append(dict(mode='assembly', kind=kind, female=self.inventory[kind],
                                       pose=pose.copy(), target_xy=pose[:2].copy(),
                                       section_confirmed=item.get('section_confirmed', False)))
        return result

    def terminal_hypotheses(self, item):
        """沿已识别截面的轴测试深度，用装配二值反馈消除不兼容模式。"""
        kind = item['kind']
        if kind == 1 or not self.geometry_config.get('cylinder_depth'):
            return None
        track = item.get('track', -1)
        if not 0 <= track < len(self.belief.tracks) or item['points'] < 8:
            return None
        key = (kind, item['pose'].tobytes(), self.belief.steps, len(self.failed))
        if key in self.mode_cache:
            return self.mode_cache[key]
        points = self.belief.points[self.belief.tracks[track]['indices']]
        if len(points) > 160:
            points = points[np.linspace(0, len(points)-1, 160).astype(int)]
        free = self.belief.local_free(points, item['male'])
        if len(free) > 240:
            free = free[np.linspace(0, len(free)-1, 240).astype(int)]
        hypotheses, costs = [], []
        modes = item.get('pose_modes', [item['pose']])
        offsets = [0.] + [sign * depth for depth in np.arange(.75, 10.51, .75) for sign in [-1., 1.]]
        for mode in modes:
            axis = rotation(mode[3:])[:, 2]
            for depth in offsets:
                pose = np.asarray(mode).copy()
                pose[:3] += depth * axis
                if np.any(pose[:3] < [0., 0., -18.]) or np.any(pose[:3] > [WIDTH, HEIGHT, 18.]):
                    continue
                residual = float(np.mean(field(points, kind, pose) ** 2))
                if len(free):
                    signed = field(free, kind, pose)
                    residual += 4. * float(np.mean(np.maximum(-signed if item['male'] else signed, 0.) ** 2))
                hypotheses.append(dict(item, pose=pose))
                costs.append(residual)
        costs = np.asarray(costs)
        keep = costs <= costs.min() + .025
        hypotheses = [hypothesis for hypothesis, valid in zip(hypotheses, keep) if valid]
        log_mass = -costs[keep] / .01
        for index, hypothesis in enumerate(hypotheses):
            for failed, unused_count in self.failed:
                if failed['kind'] == kind and spiral_hit(failed, hypothesis, failed.get('spiral_path')) is not None:
                    log_mass[index] -= 8.
        result = (hypotheses, softmax(log_mass))
        self.mode_cache[key] = result
        return result

    def assembly_information(self, command):
        """估计装配二值反馈的信息增益与收益（等价 v5 _sweep_AssemblyPolicy.assembly_information + 深度候选）。"""
        # 柱体不能用单一轴向高斯近似吞掉整个可行深度区间；直接测试有限深度后验。
        if command['kind'] != 1 and self.geometry_config.get('cylinder_depth'):
            probability = 0.0
            total_weight = 0.0
            poses = spiral_poses(command)
            for candidate_map in self.belief.maps:
                weight = candidate_map['weight']
                total_weight += weight
                item = next((entry for entry in candidate_map['items']
                             if entry['kind'] == command['kind'] and bool(entry['male']) == command['female']), None)
                if item is None or item.get('assembled'):
                    continue
                alternatives = self.terminal_hypotheses(item)
                hypotheses, masses = alternatives if alternatives is not None else ([item], np.array([1.]))
                angles = np.array([pose_error(command['pose'], hypothesis['pose'], item['kind'])[1]
                                   for hypothesis in hypotheses])
                locations = np.array([hypothesis['pose'][:3] for hypothesis in hypotheses])
                distances = np.min(np.sum((locations[:, None] - poses[None, :, :3]) ** 2, axis=2), axis=1)
                compatible = masses.dot((distances < CENTER_TOL ** 2) & (angles < ANGLE_TOL))
                reliability = min(1., item['points'] / 18.) * np.exp(-min(10., item['surface_cost'] / .05))
                probability += weight * compatible * reliability
            if total_weight:
                probability /= total_weight
            probability = float(np.clip(probability, 0., 1.))
            # 给定截面/深度模式，二值确认是确定性的；模式内信息同样计入互信息。
            return probability, entropy([probability, 1. - probability])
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
        return (probability, information)

    # ---- 主仲裁 ---- #
    def next(self, step):
        """对全局探索、局部探索和局部装配进行一次动作仲裁。"""
        if self.current_kind is None:
            raise RuntimeError('All objects already assembled')
        self.belief.current_kind = self.current_kind
        assert step == self.action_steps
        self.mode_cache = {}
        attempts = self.attempts()
        coverage, coverage_record, local, local_record = self.exploration_candidate()
        global_utility = -np.expm1(-coverage_record['score'])
        local_utility = 0.0
        if local is not None:
            context = min(1.0, 2.0 * local_record['priority'])
            local_utility = -np.expm1(-local_record['score']) * (0.30 + 0.70 * context) + 0.60 * context

        # Repeated failures at the current tool make new geometric evidence more valuable.
        retries = 0
        for action in reversed(self.actions):
            if action['kind'] != self.current_kind or action['mode'] != 'assembly':
                break
            retries += 1  
        best_assembly = 0.0
        assembly_raw = 0.0
        best_probability = best_information = 0.0
        assembly = None
        for trial in attempts:
            probability, information = self.assembly_information(trial)
            raw = ASSEMBLY_REWARD * probability + information
            utility = raw * (1.0 if trial['section_confirmed'] else 0.80) / (1.0 + 0.16 * retries)
            if utility > best_assembly:
                assembly, best_assembly, assembly_raw = trial, utility, raw
                best_probability, best_information = probability, information

        if assembly is not None and best_assembly > max(global_utility, local_utility):
            command, scope, utility = assembly, 'assembly', best_assembly
            self.last_attempt = step
        else:
            use_local = local is not None and local_utility > global_utility
            command, record = (local, local_record) if use_local else (coverage, coverage_record)
            scope, utility = ('local', local_utility) if use_local else ('global', global_utility)
            command.update(mode='explore', held_kind=self.current_kind, exploration_scope=scope)
            self.decisions.append(record)
            self.exploration_steps += 1
            self.global_actions += int(scope == 'global')
            best_probability = best_information = 0.0

        self.last_decision = dict(
            mode=command['mode'], probability=best_probability, binary_mi=best_information,
            utility=utility, source=scope, global_utility=global_utility, local_utility=local_utility,
            exploration_utility=max(global_utility, local_utility), assembly_utility=best_assembly,
            global_score=coverage_record['score'], local_score=None if local is None else local_record['score'],
            local_priority=None if local is None else local_record['priority'],
            template_uncertainty=None if local is None else local_record['template_uncertainty'],
            held_template_mass=None if local is None else local_record['held_template_mass'],
            assembly_score=assembly_raw, assembly_candidates=len(attempts),
            global_candidates=len(self.coverage_candidates), local_candidates=18 if local is not None else 0,
        )
        self.actions.append(command)
        self.action_steps += 1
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
    for kind in range(len(NAMES)):
        female = bool(inventory[kind])
        parts = probe_cells(kind, female)
        vertices = np.vstack([part['vertices'] for part in parts])
        leading = []
        for tilt in [0.0, 0.3, -0.3, 0.6, -0.6]:  # 五个公开腕部倾角
            matrix = rotation([tilt, 0.0, 0.0])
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
    lower, upper = np.array([0., 0., -65.]), np.array([WIDTH, HEIGHT, 115.])
    if center is not None:
        lower, upper = center - [105., 105., 55.], center + [105., 105., 112.]
    axis.set(xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]),
             zlim=(lower[2], upper[2]), xlabel='x (mm)', ylabel='y (mm)', zlabel='z (mm)')
    axis.set_box_aspect(upper - lower)
    axis.view_init(elev=28, azim=-62)
    axis.tick_params(labelsize=6)


def _live_shape(axis, item, color=None, clip=True):
    """在 z=0 绘制配准得到的孔壁。"""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    color = color or ('#247ca8' if item['male'] else '#dc8634')
    pose = item['pose'].copy()
    pose[2] = 0.
    faces = stl_contact.moved(np.vstack(CAD_TARGETS[item['kind']]['walls']), pose)
    axis.add_collection3d(Poly3DCollection(faces, facecolors=color, edgecolors='none', alpha=.45))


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
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    axes[0].add_collection3d(Poly3DCollection(CAD_BOARD['triangles'], facecolors='#759aaf',
                                              edgecolors='none', alpha=.72))
    axes[0].set_title('A | STL panel and openings', fontsize=10)
    axes[1].set_title('B | Executed held tool (initial state)', fontsize=10)
    if command is not None:
        pose = command['executed_pose']
        _live_axes(axes[1], pose[:3])
        for part in probe_cells(command['kind'], command['female']):
            vertices = transform(part['vertices'], pose)
            axes[1].add_collection3d(Line3DCollection(
                vertices[part['edges']], colors='#ab831d', linewidths=0.55))
        axes[0].scatter(*pose[:3], color='#d5ad22', edgecolors='k', s=45)
        for key, color in [('spiral_path', '#a221c6'), ('rotation_path', '#008c95'), ('search_path', '#687aaf')]:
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
                 'assembled {}/{total} | located {}/{total} | risk {:.3f} | contacts {}'.format(
                     seed, step, len(scene) - sum(s['male'] for s in scene), sum(s['male'] for s in scene),
                     len(belief.completed), located, risk, len(cloud), total=len(scene)), fontsize=12)
    fig.tight_layout(rect=[0., 0.015, 1., 0.93])
    fig.canvas.draw()
    fig.canvas.flush_events()
    return fig


def run_one(seed, solid_count=0, method='information_gain_assembly_sweep', budget=800,
            progress=False, progress_every=10, visualize=True, scene_factory=None):
    """在固定 STL 面板上运行一个种子，返回逐步曲线与关键指标。"""
    if solid_count:
        raise ValueError('STL 场景为固定孔板，solid_count 应为 0。')
    ensure_cad_scene()
    belief = Belief()
    if scene_factory is None:
        if __package__:
            from .local_supplement_v5 import LocalSceneObservation
        else:
            from local_supplement_v5 import LocalSceneObservation
        scene_factory = LocalSceneObservation
    scene_obs = scene_factory(seed, solid_count, belief)
    scene = scene_obs.scene ##设置环境，包含几何凹凸、分布
    inventory = {site['kind']: bool(site['male']) for site in scene}  # 公开互补库存公母属性
    policy = Policy(method, seed, belief, start_kind=1, inventory=inventory)

    (risk, located, assembled) = ([1.0], [0], [0])  # 逐步曲线（含初始步）
    uncertainty = [belief.uncertainty()]
    first = completion = None  # 首次全定位步、全部装配完成步
    attempts = failures = 0
    rotation_queries = rotation_checks = 0
    rotation_radians = rotation_translation = 0.0
    penetration = residual = 0.0
    exploration_contacts = []
    contact_search_queries = physical_readouts = 0
    contact_search_translation = 0.0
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
            command['success'] = success
            attempts += 1
            failures += int(not success)
            # 装配接近几何观测（sensors>0 且装配 IG）。
            if policy.assembly_geometry_enabled:
                (observations, audits, travel) = scene_obs.assembly_observations(
                    command, policy.geometry_config['sensors'], rotate=policy.use_sweep
                )
                belief.pending_assembly = observations
                if observations:
                    command['approach_start'] = audits[-1]['start_pose'].copy()
                    command['approach_end'] = observations[-1]['executed_pose'].copy()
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
            command['retained_points'] = belief.points.copy()
            if policy.use_sweep:
                command['sweep_profile'] = 'balanced'
            (observation, audit) = scene_obs.query(command)  # 探索接触查询 + 扫掠 + 接触旋转
            command.pop('retained_points', None)
            command['approach_start'] = audit['start_pose'].copy()
            before_contacts = len(belief.points)
            contact_search_queries += observation.get('contact_search_queries', 0)
            contact_search_translation += observation.get('contact_search_translation', 0.0)
            physical_readouts += observation.get('physical_readouts', 1 + observation.get('rotation_queries', 0))
            rotation_queries += observation.get('rotation_queries', 0)
            rotation_checks += observation.get('rotation_checks', 0)
            rotation_radians += observation.get('rotation_radians', 0.0)
            rotation_translation += observation.get('rotation_translation', 0.0)
            penetration = max(penetration, audit['max_penetration'])
            residual = max(residual, audit['max_boundary_residual'])
            command['executed_pose'] = observation['executed_pose'].copy()
            for key in ['rotation_path', 'rotation_queries', 'rotation_checks',
                        'rotation_radians', 'rotation_translation', 'rotation_mode',
                        'search_path', 'contact_search_targets', 'contact_search_queries',
                        'contact_search_translation', 'physical_readouts', 'slide_vertical_distance']:
                if key in observation:
                    command[key] = observation[key]
            observation['command'] = command
            u = belief.update(observation)
            added = len(belief.points) - before_contacts
            if added < 2:
                raise RuntimeError('Exploration must retain at least two novel contact points; got {}'.format(added))
            exploration_contacts.append(added)
        evaluation = evaluate(belief, scene)  # 离线真值评价
        risk.append(u['overall'])
        command['error_mm'] = evaluation['center_error']
        command['error_deg'] = evaluation['angle_error']
        command['retained_count'] = len(belief.points)
        command['free_count'] = int(belief.free_mask.sum())
        uncertainty.append(u)
        located.append(evaluation['located'])
        assembled.append(len(belief.completed))
        if first is None and evaluation['complete']:  # 首次全部定位
            first = step + 1
        if len(belief.completed) == len(scene):  # 全部装配完成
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
                '  [seed={}] step={:4d}  assembled={}/{total}  located={}/{total}  attempts={}  points={}  risk={:.3f}'.format(
                    seed, step + 1, assembled[-1], located[-1], attempts, len(belief.points), u['overall'], total=len(scene)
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
        exploration_contacts=np.asarray(exploration_contacts, int),
        contact_search_queries=contact_search_queries, physical_readouts=physical_readouts,
        contact_search_translation=contact_search_translation,
        policy=policy, belief=belief, scene=scene,
    )


# ---------------------------------------------------------------------------
# 主程序
# ---------------------------------------------------------------------------
def configure_cad_scene(targets, board, width=None, height=None):
    """面板与夹持件均用输入网格，算法只接收局部模板和公开探索范围。"""
    global WIDTH, HEIGHT, VOXEL_ORIGIN, VOXEL_SHAPE, VOXEL_CENTERS
    global CAD_BOARD, CAD_SCENE, CAD_TARGETS, CAD_ROTATIONS, CAD_PARTITIONS, CAD_ENVIRONMENT, NAMES
    width = float(board['width'] if width is None else width)
    height = float(board['height'] if height is None else height)
    if not np.all(np.isfinite([width, height])) or width < board['width'] or height < board['height']:
        raise ValueError('探索范围必须包含整块 STL 面板')
    depth = max(board['thickness'], max(target['depth'] for target in targets))
    voxel_origin = np.array([0., 0., -np.ceil(depth / VOXEL_SIZE) * VOXEL_SIZE])
    voxel_shape = tuple(np.ceil(np.array([width, height, 30. - voxel_origin[2]]) / VOXEL_SIZE).astype(int))
    voxel_centers = (np.indices(voxel_shape).reshape(3, -1).T + .5) * VOXEL_SIZE + voxel_origin
    partitions = np.round(np.outer([board['width'], board['height']], [1., 2.]) / 30.) * 10.
    scene, templates, rotations = [], [], []
    for kind, target in enumerate(targets):
        center = target['board_center']
        scene.append(dict(kind=kind, slot=kind, male=False, name=target['name'],
                          pose=np.r_[center, -target['depth'], 0., 0., 0.]))
        template = {key: target[key] for key in ('kind', 'name', 'english', 'order', 'depth',
                                                'holes', 'tips', 'walls', 'tool', 'length')}
        template['mesh'] = stl_contact.index_mesh(template['tool'])
        template['profile'] = stl_registration.profile_data(template['holes'])
        template['thickness'] = board['thickness']
        templates.append(template)
        count = max(target['order'], 1)
        rotations.append(np.array([rotation([0., 0., 2. * np.pi * index / count]) for index in range(count)]))
        cells = station_cells(np.vstack(target['holes']) + center, partitions)
        if not np.all(cells == kind):
            raise ValueError('公开分区切断了工位 {}'.format(target['name']))
    environment = stl_contact.environment(board, templates, scene)
    stl_contact.check_geometry(environment, templates, scene)

    WIDTH, HEIGHT = width, height
    VOXEL_ORIGIN, VOXEL_SHAPE, VOXEL_CENTERS = voxel_origin, voxel_shape, voxel_centers
    CAD_BOARD, CAD_SCENE, CAD_TARGETS, CAD_ROTATIONS = board, scene, templates, rotations
    CAD_PARTITIONS, CAD_ENVIRONMENT = partitions, environment
    NAMES = [target['name'] for target in targets]
    PROBE_CELLS.clear()
    PROBE_SAMPLES.clear()


def geometry(args):
    targets, peg, board = load_geometry(args.peg_path, args.board_path)
    configure_cad_scene(targets, board, args.scene_width, args.scene_height)
    return targets, peg, board


def ensure_cad_scene():
    """为直接调用仿真函数的代码加载默认 STL 场景。"""
    if CAD_SCENE is None:
        targets, _, board = load_geometry()
        configure_cad_scene(targets, board)


def run_seed(seed, args):
    _, peg, board = geometry(args)
    start = time.perf_counter()
    row = run_one(seed, budget=args.budget, progress=args.progress, visualize=not args.no_display)
    policy = row.pop('policy')
    row.update(duration_seconds=time.perf_counter() - start, scene_width=WIDTH, scene_height=HEIGHT,
               source_hashes=(peg['sha256'], board['sha256']), completed_kinds=sorted(row.pop('belief').completed),
               actions=policy.actions, decisions=policy.assembly_decisions, tool_order=policy.order)
    return row


def _run_seed_with_log(seed, args):
    output = StringIO()
    with redirect_stdout(output):
        row = run_seed(seed, args)
    return row, output.getvalue()


def main():
    """用固定 STL 面板运行实验，或生成几何预览。"""
    parser = argparse.ArgumentParser(description='current_IG_assembly_sweep_v5')
    parser.add_argument('--seeds', type=int, default=10, help='场景种子个数（默认 10）')
    parser.add_argument('--solid-count', type=int, choices=(0,), default=0, help='固定 STL 孔板的凸体个数为 0')
    parser.add_argument('--budget', type=int, default=800, help='每步动作预算（默认 800）')
    parser.add_argument('--seed-start', type=int, default=10, help='种子起始编号')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--peg-path', type=Path, default=DEFAULT_PEG)
    parser.add_argument('--board-path', type=Path, default=DEFAULT_BOARD)
    parser.add_argument('--scene-width', type=float)
    parser.add_argument('--scene-height', type=float)
    parser.add_argument('--preview-only', action='store_true', help='只生成几何审核图')
    parser.add_argument('--no-display', action='store_true', help='关闭实时窗口，仅运行计算')
    parser.add_argument('--progress', action='store_true', default=True, help='每 10 步打印进度（默认）')
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent / 'v5_实验结果')
    args = parser.parse_args()

    if not args.preview_only:
        if min(args.seeds, args.budget, args.workers) < 1:
            parser.error('seeds, budget and workers must be positive')
        if args.workers > 1 and not args.no_display:
            parser.error('parallel runs require --no-display')
    targets, peg, board = geometry(args)
    if args.preview_only:
        if __package__:
            from .stl_views_v5 import write_previews
        else:
            from stl_views_v5 import write_previews
        for path in write_previews(targets, peg, board, args.output):
            print(path, flush=True)
        return

    if __package__:
        from .report_v5 import write_report
    else:
        from report_v5 import write_report

    seeds = list(range(args.seed_start, args.seed_start + args.seeds))
    print('=== current_IG_assembly_sweep_v5 ===', flush=True)
    print('seeds={} solid_count={} budget={}'.format(seeds, args.solid_count, args.budget), flush=True)
    rows = []
    with ExitStack() as stack:
        futures = {}
        if args.workers > 1:
            executor = stack.enter_context(ProcessPoolExecutor(max_workers=args.workers))
            futures = {seed: executor.submit(_run_seed_with_log, seed, args) for seed in seeds}
        for seed in seeds:
            print('\n--- seed {} ---'.format(seed), flush=True)
            if futures:
                row, progress_log = futures[seed].result()
                if progress_log:
                    sys.stdout.write(progress_log)
            else:
                row = run_seed(seed, args)
            if row['source_hashes'] != (peg['sha256'], board['sha256']):
                raise ValueError('实验过程中 STL 文件发生变化')
            rows.append(row)
            print('探索新增点: 最少={} 平均={:.2f} | 内部搜索={} 触觉读数={} 搜索平移={:.1f}mm'.format(
                int(row['exploration_contacts'].min()) if len(row['exploration_contacts']) else 0,
                float(row['exploration_contacts'].mean()) if len(row['exploration_contacts']) else 0.,
                row['contact_search_queries'], row['physical_readouts'], row['contact_search_translation']))
            # 单个种子结束：打印装配成功、末步全定位数、首次截断步数、完成步数。
            print(
                'seed={}: 装配成功={}  末步MAP全定位数={}/{}  首次MAP截断步数={}  完成MAP阶段步数={}'.format(
                    seed,
                    '是' if row['assembly_complete'] else '否',
                    row['final_located'],
                    len(row['scene']),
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
    print('平均末步MAP全定位数: {:.2f}/{}'.format(mean_located, len(rows[0]['scene']) if rows else 0))
    print('平均首次MAP截断步数: {:.1f}'.format(float(np.mean(firsts))))
    print('平均完成MAP阶段步数: {:.1f}'.format(float(np.mean(completions))))
    write_report(rows, args.output, targets, peg, board)
    if not args.no_display:
        import matplotlib.pyplot as plt
        plt.show(block=True)


if __name__ in {'__main__', '__mp_main__'}:
    sys.modules[__spec__.name if __spec__ else 'current_IG_assembly_sweep_v5'] = sys.modules[__name__]


if __name__ == '__main__':
    main()
