"""v6 九工位 STL 触觉装配。用摩擦约束下的接触力估计孔缘流形并选择探索位姿。"""

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, redirect_stdout
from io import StringIO
from pathlib import Path

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

if __package__:
    from . import manifold_v6 as manifold
    from . import stl_contact_v5 as stl_contact, stl_registration_v5 as stl_registration
    from .cad_axes_v5 import load_geometry
    from .contact_mechanics_v6 import DEFAULT, ContactEpisode
    from .fmb_small_v6 import load_fmb_small
    from .local_supplement_v6 import CONTACT_EPS, LOCAL_DIRECTIONS, LOCAL_HEADINGS, LOCAL_STEP_MM, SupportSearch
    from .stl_views_v5 import write_previews
else:
    import manifold_v6 as manifold
    import stl_contact_v5 as stl_contact
    import stl_registration_v5 as stl_registration
    from cad_axes_v5 import load_geometry
    from contact_mechanics_v6 import DEFAULT, ContactEpisode
    from fmb_small_v6 import load_fmb_small
    from local_supplement_v6 import CONTACT_EPS, LOCAL_DIRECTIONS, LOCAL_HEADINGS, LOCAL_STEP_MM, SupportSearch
    from stl_views_v5 import write_previews


ROOT = Path(__file__).resolve().parent
DEFAULT_PEG = ROOT / 'v6_inputs' / 'fmb_small'
DEFAULT_BOARD = DEFAULT_PEG / 'peg_board_small.stl'
DEFAULT_OUTPUT = ROOT / 'v6_FMB_small_实验结果'
METHOD = 'information_gain_assembly_sweep'

WIDTH = HEIGHT = None
NAMES = ()


CENTER_TOL = 1.0
ANGLE_TOL = 5.0
SPIRAL_RADIUS = 3.0
SPIRAL_PITCH = 0.6
SPIRAL_SPACING = 0.4
ASSEMBLY_REWARD = 8.0
SWEEP_INFO_WEIGHT = 0.35
SWEEP_NOVELTY_WEIGHT = 0.75
RIM_ANCHORS = ((.3, 0.), (.6, -.12), (.9, .12))
RIM_REFINEMENT = ((.15, .06), (.075, .03), (.0375, .015))
VOXEL_SIZE = 2.0
VOXEL_SHAPE = VOXEL_ORIGIN = VOXEL_CENTERS = None


ASSEMBLY_METHODS = {'information_gain_assembly', 'information_gain_assembly_sweep'}
SWEEP_METHODS = {'frontier_sweep', 'information_gain_sweep', 'information_gain_assembly_sweep'}

GEOMETRY_CONFIG = dict(
    sensors=1,
    focus=False,
    assembly_gain=0.0,
    discovery='recovery',
    tool_order=True,
    coverage_grid=2.0,
    independent_coverage=True,
    cylinder_depth=False,
)

REFIT_DEFAULTS = dict(
    radius=7.0, radial_scale=1.25, candidates=18, grid=4.0, novelty=0.5,
    adaptive=False, refit=False, predictor=False, orientations=False,
    stall=48, memory=120, revisit=0.04,
)
REFIT_CONFIG = dict(REFIT_DEFAULTS, refit=True)

SWEEP_PROFILES = {
    'light': dict(angle_degrees=8.0, branches=2, release=0.2),
    'balanced': dict(angle_degrees=16.0, branches=4, release=0.35),
    'wide': dict(angle_degrees=28.0, branches=6, release=0.6),
}

def rotation(vector):
    """Rodrigues 公式：把三维旋转向量转换成旋转矩阵。"""
    vector = np.asarray(vector, float)
    angle = np.linalg.norm(vector)
    (axis_x, axis_y, axis_z) = vector / max(angle, 1e-15)
    skew = np.array([[0.0, -axis_z, axis_y], [axis_z, 0.0, -axis_x], [-axis_y, axis_x, 0.0]])
    return np.eye(3) + np.sin(angle) * skew + (1.0 - np.cos(angle)) * skew.dot(skew)


def transform(points, pose):
    """把局部点集按六维位姿（[xyz, rotvec]）刚性变换到世界坐标系。"""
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


def cell_bounds(cell):
    horizontal = np.r_[0., CAD_PARTITIONS[0], CAD_BOARD['width']]
    vertical = np.r_[0., CAD_PARTITIONS[1], CAD_BOARD['height']]
    column, row = cell % 3, 2 - cell // 3
    return np.array([[horizontal[column], vertical[row]], [horizontal[column + 1], vertical[row + 1]]])


def station_reference(points):
    return cell_bounds(int(station_cells(points[:1])[0])).mean(axis=0)


def field(points, kind, pose=None):
    """计算 STL 截面和深度的有符号场。"""
    return stl_registration.field(points, CAD_TARGETS[kind], pose)


PROBE_CELLS = {}
PROBE_SAMPLES = {}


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
        for part in probe_cells(kind, female):
            vertices = part['vertices']
            dense.extend(vertices)
            for fraction in [0.25, 0.5, 0.75]:
                dense.extend((1.0 - fraction) * vertices[part['edges'][:, 0]] + fraction * vertices[part['edges'][:, 1]])
            dense.extend(vertices[part['faces']].mean(axis=1))
        points = voxel_unique(dense, 0.3, 2000)
        PROBE_SAMPLES[key] = points[np.linspace(0, len(points) - 1, min(len(points), 80)).astype(int)]
    return PROBE_SAMPLES[key]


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
    partitions = board.get('partitions')
    if partitions is None:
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


def read_scene(peg_path, board_path):
    loader = load_fmb_small if Path(peg_path).is_dir() else load_geometry
    return loader(peg_path, board_path)


def geometry(args):
    targets, peg, board = read_scene(args.peg_path, args.board_path)
    configure_cad_scene(targets, board, args.scene_width, args.scene_height)
    return targets, peg, board


def ensure_scene():
    if CAD_SCENE is None:
        targets, _, board = read_scene(DEFAULT_PEG, DEFAULT_BOARD)
        configure_cad_scene(targets, board)


def make_scene(seed, solid_count):
    """复制固定 STL 孔板的工位位姿，种子仅影响探索策略。"""
    if solid_count:
        raise ValueError('STL 场景为固定孔板，solid_count 应为 0。')
    ensure_scene()
    return [dict(site, pose=site['pose'].copy()) for site in CAD_SCENE]


def free_samples(command, pose):
    """由已知探针在停止位姿生成自由空间占据样本（无对象标签、无真值法向）。"""
    cloud = []
    for part in probe_cells(command['kind'], command['female']):
        vertices = part['vertices']
        cloud.extend(vertices)
        cloud.extend(vertices[part['faces']].mean(axis=1))
    return voxel_unique(transform(cloud, pose), 0.6, 240)


def fit_candidate(points, kind, initial=None, nfev=60, empty=None, male=None):
    """截面配准与自由证据联合拟合。"""
    return stl_registration.fit(points, CAD_TARGETS[kind], initial, nfev, empty, station_reference(points))


def softmax(values):
    """稳定归一化对数分数得到离散权重。"""
    values = np.asarray(values, float)
    values = np.exp(values - np.max(values))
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
        [[axis_x, axis_y, -12.0] for axis_y in np.arange(2.0, HEIGHT, 4.0) for axis_x in np.arange(2.0, WIDTH, 4.0)]
    )


def pose_error(estimated, true, kind):
    """评价中心误差和考虑形状对称性的角度误差（度）。"""
    center = float(np.linalg.norm(estimated[:3] - true[:3]))
    (estimated_rotation, true_rotation) = (rotation(estimated[3:]), rotation(true[3:]))
    if not CAD_TARGETS[kind]['order']:
        angle = np.arccos(np.clip(np.dot(estimated_rotation[:, 2], true_rotation[:, 2]), -1., 1.))
    else:
        traces = np.einsum('ij,nji->n', estimated_rotation.T.dot(true_rotation), CAD_ROTATIONS[kind])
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
        passed = bool(error < CENTER_TOL and angle < ANGLE_TOL and (estimate['male'] == true[estimate['kind']]['male']))
        correct += int(passed)
        accepted += int(estimate.get('confirmed', False))
        confirmed_correct += int(passed and estimate.get('confirmed', False))
    return dict(
        located=correct, complete=correct == len(scene), confirmed_located=confirmed_correct,
        accepted=accepted, seen_estimates=len(belief.estimates),
        center_error=float(np.mean(centers)) if centers else float('nan'),
        angle_error=float(np.mean(angles)) if angles else float('nan'),
    )


def pivot_pose(pose, pivot, axis, angle):
    """计算绕接触支点旋转 angle 后的工具位姿（[xyz, rotvec]）。"""
    matrix = rotation(np.asarray(axis) * angle)
    translation = pivot + matrix.dot(pose[:3] - pivot)
    orientation = Rotation.from_matrix(matrix.dot(rotation(pose[3:]))).as_rotvec()
    return np.r_[translation, orientation]


def rotation_prefix(command, pose, pivot, axis, angle, environment):
    """通过区间细分认证安全旋转前缀，返回安全终点位姿、安全比例与检查次数。"""
    return stl_contact.rotation_prefix(CAD_TARGETS[command['kind']], pose, pivot, axis, angle,
                                       environment, pivot_pose)


def certified_translation_prefix(command, start, target, environment):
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
        selected.append(int(np.argmax(distance)))
    return points[selected]


def contacts_at_pose(scene, environment, command, pose):
    """提取执行位姿的真实接触点：物理接触与特征接触，以及穿透深度与边界残差。"""
    physical, features, _, penetration = stl_contact.contacts(
        CAD_TARGETS[command['kind']], pose, environment, command.get('surface_slide', False))
    return spread_points(physical), spread_points(features), penetration, 0.


def contact_axes(points, pose):
    """从接触点分布构造旋转支点与轴（用 SVD 判断点云维度）。"""
    if not len(points):
        return (pose[:3].copy(), np.eye(3)[:2], 'none')
    pivot = points.mean(axis=0)
    centered = points - pivot
    (_, singular, directions) = np.linalg.svd(centered, full_matrices=True)
    rank = int(np.sum(singular > 0.03))
    if rank == 1:
        return (pivot, directions[:1], 'line')
    if rank >= 2:
        return (pivot, directions[:2], 'noncoplanar' if rank == 3 else 'plane')
    radial = pose[:3] - pivot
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
    poses = [origin.copy()]
    theta = 0.0
    slope = SPIRAL_PITCH / (2.0 * np.pi)
    maximum = SPIRAL_RADIUS / slope
    while theta < maximum:
        theta = min(maximum, theta + min(0.4, SPIRAL_SPACING / np.sqrt(slope**2 + (slope * theta) ** 2)))
        pose = origin.copy()
        pose[:2] += slope * theta * np.array([np.cos(theta), np.sin(theta)])
        if np.all(pose[:2] >= [1.0, 1.0]) and np.all(pose[:2] <= [WIDTH - 1., HEIGHT - 1.]):
            poses.append(pose)
    return np.asarray(poses)

def spiral_hit(command, item, poses=None):
    """判断给定目标假设是否被有限螺旋命中，返回路径上最早可配合样本索引。"""
    if command['kind'] != item['kind'] or command['female'] != bool(item['male']):
        return None
    poses = spiral_poses(command) if poses is None else poses
    (_, angle) = pose_error(poses[0], item['pose'], item['kind'])
    if angle >= ANGLE_TOL:
        return None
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
    hits = [spiral_hit(command, site, poses) for site in scene]
    hits = [index for index in hits if index is not None]
    stop = min(hits) if hits else len(poses) - 1
    command['spiral_path'] = poses[: stop + 1].copy()
    command['executed_pose'] = poses[stop].copy()
    command['spiral_queries'] = stop + 1
    command['spiral_distance'] = float(np.linalg.norm(np.diff(poses[: stop + 1, :3], axis=0), axis=1).sum())
    return bool(hits)


class WallReaction:
    """局部孔壁法向只用于仿真。量测通道从平均力提取方向，屏蔽纯平面反力。"""

    def __init__(self, triangles, seed, noise_deg=0., dropout=0.):
        if not np.isfinite(noise_deg) or noise_deg < 0. or not 0. <= dropout <= 1.:
            raise ValueError('力向噪声应非负，丢失率必须在 [0,1] 内')
        self.rng = np.random.RandomState((seed + 60931) % 2**32)
        self.noise = np.deg2rad(noise_deg)
        self.dropout = dropout
        normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        lengths = np.linalg.norm(normals, axis=1)
        lateral = (lengths > 1.e-12) & (abs(normals[:, 2]) < .1 * lengths)
        self.normals = normals[lateral] / lengths[lateral, None]
        self.faces = triangles[lateral]
        self.lower = self.faces.min(axis=1) - 2.e-5
        self.upper = self.faces.max(axis=1) + 2.e-5

    def _normal(self, point):
        indices = np.flatnonzero(np.all((self.lower <= point) & (point <= self.upper), axis=1))
        if not len(indices):
            return np.zeros(2)
        faces = self.faces[indices]
        normals = self.normals[indices]
        edges = np.roll(faces, -1, axis=1) - faces
        side = np.sum(np.cross(edges, point - faces) * normals[:, None, :], axis=2)
        inside = np.all(side >= -2.e-5 * np.linalg.norm(edges, axis=2), axis=1)
        touching = abs(np.sum((point - faces[:, 0]) * normals, axis=1)) <= 2.e-5
        candidates = normals[inside & touching, :2]
        if not len(candidates) or np.min(candidates @ candidates.T) < np.cos(np.deg2rad(25.)):
            return np.zeros(2)
        direction = np.unique(candidates.round(7), axis=0).mean(axis=0)
        return direction / np.linalg.norm(direction)

    def measure(self, forces, wall):
        """保留牛顿单位，不用法向替代力读数。方向噪声和丢失不影响停机控制。"""
        directions = np.asarray(forces, float)[:, :2].copy()
        directions[~np.asarray(wall, bool)] = 0.
        offsets = self.rng.normal(0., self.noise, len(directions))
        cosine, sine = np.cos(offsets), np.sin(offsets)
        result = np.column_stack((cosine * directions[:, 0] - sine * directions[:, 1],
                                  sine * directions[:, 0] + cosine * directions[:, 1]))
        result[self.rng.rand(len(directions)) < self.dropout] = 0.
        return result


class HapticScene(SupportSearch):
    """为搜索、偏转及装配观测扩充逐点测向，并用位姿后验引导短滑。"""

    read_contacts = staticmethod(contacts_at_pose)
    _swept_voxels = staticmethod(swept_voxels)
    _translation_prefix = staticmethod(certified_translation_prefix)
    _voxel_unique = staticmethod(voxel_unique)
    sweep_profiles = SWEEP_PROFILES

    def __init__(self, seed, solid_count, belief, noise_deg=0., dropout=0., params=DEFAULT):
        self.seed = seed
        self.solid_count = solid_count
        self.scene = make_scene(seed, solid_count)
        self.environment = CAD_ENVIRONMENT
        self.material_checks = stl_contact.check_geometry(self.environment, CAD_TARGETS, self.scene)
        super().__init__(WIDTH, HEIGHT)
        self.belief = belief
        self.sensor = WallReaction(self.environment['tree'][0], seed, noise_deg, dropout)
        self.params = params
        self._events = []
        self._measurements = {}
        self._on_plane = False

    @staticmethod
    def _forecast_environment(items):
        return stl_contact.environment(CAD_BOARD, CAD_TARGETS, items, forecast=True)

    @staticmethod
    def _support_geometry(command, pose):
        vertices = np.vstack([part['vertices'] for part in probe_cells(command['kind'], command['female'])])
        moved = vertices.dot(rotation(pose[3:]).T)
        lowest = moved[:, 2].min()
        support = moved[moved[:, 2] <= lowest + 1.e-6].mean(axis=0)
        return support, -lowest

    def query(self, command):
        """先测接近事件，探索时把偏转推迟到入孔后，试装时按指令直接偏转。"""
        self._events = []
        self._measurements = {}
        self._on_plane = False
        exploring = 'retained_points' in command
        if exploring:
            local_maps = self.belief.maps
            if 'prediction' in command and not local_maps:
                posterior = self.belief.posteriors[command['manifold_cell']]
                pose = posterior.map_pose
                estimate = dict(kind=posterior.map_kind, pose=np.r_[pose[:2], 0., 0., 0., pose[2]])
                local_maps = [dict(items=[estimate], weight=1.)]
            sensor = dict(command, local_maps=local_maps, rotate_contact=False,
                          rotate_after_entry=command.get('rotate_contact', True))
        else:
            sensor = command
        observation, audit = self._query_scene(sensor)
        if sensor.get('collect_sweep'):
            approach = np.asarray(sensor.get('approach', [0., 0., 1.]), float)
            start = sensor['pose'].copy()
            start[:3] += approach / np.linalg.norm(approach) * 70.
            observation['sweep_ids'] = swept_voxels(sensor, start, observation['executed_pose'])
            if sensor.get('rotate_contact', True) and observation['blocked']:
                profile = SWEEP_PROFILES[sensor.get('sweep_profile', 'balanced')]
                observation, audit = self._explore_contact(sensor, observation, audit, **profile)
        if exploring:
            observation, audit = self._search_contacts(sensor, observation, audit)
            for key in ('local_first_feature', 'local_first_contact', 'local_position_decisions',
                        'local_position_distance_mm', 'plane_contact', 'hole_entry'):
                command[key] = observation[key]
        keys = [tuple(point) for point in observation['points']]
        observations = [self._measurements[key] for key in keys]
        observation['force_xy'] = np.array([entry[0] for entry in observations]).reshape(-1, 2)
        observation['force_xyz'] = np.array([entry[1] for entry in observations]).reshape(-1, 3)
        observation['contact_events'] = self._events
        return observation, audit

    def _publish(self, episode, positions, pose, phase, features, wall):
        """将特征点绑定到同一停机事件的局部平均力，平面支持点不作为孔缘方向。"""
        event = episode.reading(positions, pose, phase)
        if event is None:
            return np.empty((0, 3))
        event['wall'] = np.asarray(wall, bool)
        event['features'] = np.asarray(features, bool)
        measured = self.sensor.measure(event['point_average_N'], wall)
        event['measured_xy_N'] = measured
        self._events.append(event)
        for index in np.flatnonzero(features):
            self._measurements.setdefault(tuple(positions[index]), (measured[index], event['point_average_N'][index]))
        return positions[features]

    def _press(self, command, pose, physical, points, drive, phase, glide=None):
        """在认证过的刚体接触位姿上积分剩余行程。弹性变形保存在接触斑，不穿透 STL。"""
        if not len(physical):
            self._on_plane = False
            return np.empty((0, 3))
        matrix = rotation(pose[3:])
        vertices = CAD_TARGETS[command['kind']]['mesh']['vertices']
        lowest = float(np.min(vertices @ matrix[2]) + pose[2])
        self._on_plane = abs(lowest) <= 4. * CONTACT_EPS
        positions = points if len(points) else physical
        features = np.full(len(positions), bool(len(points)))
        normals = np.zeros_like(positions)
        normals[:, 2] = 1.
        wall = np.zeros(len(normals), bool)
        if not self._on_plane and len(points):
            for index, point in enumerate(points):
                inward = self.sensor._normal(point)
                if not np.any(inward):
                    continue
                slope = max(0., -matrix[:2, 2] @ inward / max(matrix[2, 2], 1.e-6))
                if point[2] < -CONTACT_EPS:
                    slope = 0.
                if slope > 1.e-5 or np.dot(drive[:2], inward) < -1.e-8:
                    normals[index] = np.r_[inward, slope] / np.hypot(1., slope)
                    wall[index] = True
        episode = ContactEpisode(normals, self.params)
        if glide is not None and self._on_plane:
            episode.advance([0., 0., -self.params.preload_mm])
            episode.advance(glide)
        if np.any(wall) and abs(drive[2]) > 1.e-9:
            constrained = np.tile(drive, (len(positions), 1))
            selected = normals[wall]
            tangent = np.cross([0., 0., 1.], selected)
            tangent /= np.linalg.norm(tangent, axis=1)[:, None]
            constrained[wall] = ((selected @ drive)[:, None] * selected +
                                 (tangent @ drive)[:, None] * tangent)
            episode.advance(constrained)
        else:
            episode.advance(drive)
        if not episode.stopped:
            return np.empty((0, 3))
        active = (episode.compression > 1.e-8)
        return self._publish(episode, positions, pose, phase, features & active, wall & active)

    def _wall_slide(self, command, start, drive):
        """横向遇到单个孔壁时先解粘滑。用完整网格截断触及另一表面的滑移。"""
        _, points, _, _ = self.read_contacts(self.scene, self.environment, command, start)
        if not len(points):
            return None
        normals = np.array([self.sensor._normal(point) for point in points])
        closing = -normals @ drive[:2]
        if not np.any(closing > 1.e-8):
            return None
        index = int(np.argmax(closing))
        normal = normals[index]
        if np.any((closing > 1.e-8) & (normals @ normal < .9999)):
            return None
        episode = ContactEpisode(np.r_[normal, 0.], self.params)
        shift = episode.advance(drive)[0]
        goal = start.copy()
        goal[:3] += shift
        endpoint, fraction = certified_translation_prefix(command, start, goal, self.environment)
        if drive[2] < 0. and fraction < 1.:
            vertices = CAD_TARGETS[command['kind']]['mesh']['vertices']
            board_level = -np.min(vertices @ rotation(endpoint[3:])[2])
            if start[2] >= board_level and 0. < board_level - endpoint[2] <= 4. * CONTACT_EPS:
                endpoint[2] = board_level
                fraction = (board_level - start[2]) / drive[2]
        return endpoint, fraction, episode, normal

    def _controlled_translation(self, command, start, target):
        """卸载后重新建立轻预压。先扣除粘着位移，仅把动摩擦阶段的滑移交给连续碰撞器。"""
        drive = target[:3] - start[:3]
        glide = None
        horizontal = abs(drive[2]) < 1.e-10 and np.linalg.norm(drive[:2]) > 1.e-10
        goal = target.copy()
        if horizontal and self._on_plane and self.params.preload_mm > 0.:
            episode = ContactEpisode([0., 0., 1.], self.params)
            episode.advance([0., 0., -self.params.preload_mm])
            slip = episode.advance(drive)[0]
            goal[:3] = start[:3] + slip
            glide = drive
        endpoint, fraction = certified_translation_prefix(command, start, goal, self.environment)
        if drive[2] < 0. and fraction < 1. and np.array_equal(start[:2], goal[:2]):
            vertices = CAD_TARGETS[command['kind']]['mesh']['vertices']
            board_level = -np.min(vertices @ rotation(start[3:])[2])
            if start[2] >= board_level - 1.e-10 and 0. < board_level - endpoint[2] <= 4. * CONTACT_EPS:
                endpoint[2] = min(start[2], board_level)
                fraction = (endpoint[2] - start[2]) / drive[2]
        residual = target[:3] - endpoint[:3]
        sliding = None
        corner = None
        if horizontal and fraction < 1. - 1.e-8 and glide is None:
            sliding = self._wall_slide(command, endpoint, residual)
            if sliding is not None:
                corner = endpoint
                endpoint, allowed, episode, normal = sliding
                sliding = (episode, normal) if allowed >= 1. - 1.e-8 else None
                residual = np.zeros(3)
        if glide is not None and fraction < 1.:
            glide = drive - slip * (1. - fraction)
        if horizontal and fraction >= 1. - 1.e-8:
            residual = np.array([0., 0., -.8])
        if horizontal and not self._on_plane and np.linalg.norm(endpoint[:3] - start[:3]) > 1.e-10:
            vertices = CAD_TARGETS[command['kind']]['mesh']['vertices']
            lift = endpoint.copy()
            lift[2] = -np.min(vertices @ rotation(endpoint[3:])[2])
            if endpoint[2] < lift[2] - CONTACT_EPS:
                _, escape = certified_translation_prefix(command, endpoint, lift, self.environment)
                if escape < 1. - 1.e-8:
                    return start.copy(), 0., (np.zeros(3), None, True, None), None
        return endpoint, fraction, (residual, glide, horizontal, sliding), corner

    def _read_motion(self, command, pose, physical, points, motion):
        residual, glide, horizontal, sliding = motion
        if sliding is not None and len(points):
            episode, normal = sliding
            if episode.stopped:
                for point in points:
                    if self.sensor._normal(point) @ normal > .9999:
                        self._on_plane = False
                        active = np.ones(1, bool)
                        return self._publish(episode, point[None], pose, 'wall_slide', active, active)
            return np.empty((0, 3))
        phase = 'glide' if horizontal else 'follow'
        if not horizontal and residual[2] >= -1.e-9:
            vertices = CAD_TARGETS[command['kind']]['mesh']['vertices']
            lowest = np.min(vertices @ rotation(pose[3:])[2]) + pose[2]
            self._on_plane = bool(len(physical)) and abs(lowest) <= 4. * CONTACT_EPS
            return np.empty((0, 3))
        return self._press(command, pose, physical, points, residual, phase, glide)

    def _query_scene(self, command):
        """确定首次接触位姿。板面附近消除数值误差后再积分剩余驱动。"""
        environment = self.environment
        template = CAD_TARGETS[command['kind']]
        endpoint = command['pose'].copy()
        approach = np.array(command.get('approach', [0., 0., 1.]), float)
        start = endpoint.copy()
        start[:3] += approach / np.linalg.norm(approach) * command.get('approach_distance', 70.)
        pose, fraction = stl_contact.translation(template, start, endpoint, environment)
        physical, features, owners, penetration = stl_contact.contacts(template, pose, environment, False)
        audit = dict(owners=owners, first_fraction=fraction, start_pose=start, raw_vertices=len(features),
                     max_penetration=penetration, max_boundary_residual=0.,
                     background_blocked=bool(fraction < 1. - 1.e-10 and not len(features)))
        board_level = -np.min(template['mesh']['vertices'] @ rotation(pose[3:])[2])
        snap_to_board = (np.array_equal(start[:2], pose[:2]) and start[2] >= board_level
                         and 0. < board_level - pose[2] <= 4. * CONTACT_EPS)  
        if snap_to_board:
            pose[2] = board_level
            audit['first_fraction'] = (start[2] - pose[2]) / (start[2] - endpoint[2])
        if snap_to_board or command.get('surface_slide'):
            physical, features, _, _ = self.read_contacts(self.scene, environment, command, pose)
        else:
            physical, features = spread_points(physical), spread_points(features)
        drive = endpoint[:3] - pose[:3]
        phase = 'assembly' if 'retained_points' not in command else 'approach'
        points = self._press(command, pose, physical, features, drive, phase)
        observation = dict(points=points, executed_pose=pose, blocked=bool(self._events))
        return observation, audit

    def _explore_contact(self, command, observation, audit, angle_degrees=16., branches=4, release=.35):
        """沿用认证偏转轨迹。卸载转动，分支终点沿原接近轴再加载，剔除未越限的几何点。"""
        on_plane = self._on_plane
        anchor = observation['executed_pose'].copy()
        (physical, _, penetration, residual) = contacts_at_pose(
            self.scene, self.environment, command, anchor
        )
        if not len(physical):
            observation['micro_observations'] = []
            observation['points'] = voxel_unique(observation['points'], .03, 3 + 6 * branches)
            return observation, audit
        (pivot, axes, mode) = contact_axes(physical, anchor)
        direction = np.asarray(command.get('approach', [0.0, 0.0, 1.0]), float)
        direction /= np.linalg.norm(direction)
        features = [observation['points']]
        identifiers = [observation['sweep_ids']]
        (samples, path) = ([], [anchor.copy()])
        checks = queries = 0
        angular_distance = linear_distance = 0.0
        for branch in range(branches):
            axis = axes[branch // 2 % len(axes)]
            angle = np.deg2rad(angle_degrees) * (1.0 if branch % 2 == 0 else -1.0)
            origin = anchor.copy()
            (end, fraction, tested) = rotation_prefix(command, origin, pivot, axis, angle, self.environment)
            checks += tested
            if fraction < 0.08:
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
                (origin, _) = certified_translation_prefix(
                    command, anchor, release_pose, self.environment
                )
                identifiers.append(swept_voxels(command, anchor, origin))
                linear_distance += 2.0 * np.linalg.norm(origin[:3] - anchor[:3])
                (end, fraction, tested) = rotation_prefix(command, origin, pivot, axis, angle, self.environment)
                checks += tested
            actual_angle = angle * fraction
            sample_count = max(1, int(np.ceil(abs(np.rad2deg(actual_angle)))))
            arc = [
                pivot_pose(origin, pivot, axis, actual_angle * sample / sample_count)
                for sample in range(sample_count + 1)
            ]
            for pose in arc:
                identifiers.append(swept_voxels(command, pose, pose))
            angular_distance += 2.0 * abs(actual_angle)
            path.extend(arc)
            _, _, depth, boundary = self.read_contacts(self.scene, self.environment, command, end)
            penetration, residual = max(penetration, depth), max(residual, boundary)
            samples.append(dict(points=np.empty((0, 3)), executed_pose=end.copy()))
            queries += 1
            target = end.copy()
            target[:3] -= max(0.6, release * 3.0) * direction
            (stopped, _) = certified_translation_prefix(command, end, target, self.environment)
            identifiers.append(swept_voxels(command, end, stopped))
            physical, points, depth, boundary = self.read_contacts(self.scene, self.environment, command, stopped)
            penetration, residual = max(penetration, depth), max(residual, boundary)
            drive = target[:3] - stopped[:3]
            points = self._press(command, stopped, physical, points, drive, 'pivot')
            samples.append(dict(points=points, executed_pose=stopped.copy()))
            features.append(points)
            queries += 1
            linear_distance += 2.0 * np.linalg.norm(stopped[:3] - end[:3])
            path.extend([stopped.copy(), end.copy()] + list(reversed(arc)) + [anchor.copy()])
        self._on_plane = on_plane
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
        indices = np.unique(np.linspace(0, len(path) - 1, min(count, len(path))).astype(int))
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
            travel += 2.0 * np.linalg.norm(start[:3] - observation['executed_pose'][:3])
            if previous_start is not None:
                travel += np.linalg.norm(start[:3] - previous_start[:3])
            previous_start = start
            observations.append(observation)
            audits.append(audit)
        return (observations, audits, float(travel))

    def choose_direction(self, sensor, pose, support, observation, retained, initial_command, audit,
                         separation_reference, budget, excluded):
        """流形引导的局部落点在板面被挡时，在原 16 条短滑射线内重新求期望移距。"""
        if 'prediction' in sensor:
            posterior = self.belief.posteriors[sensor['manifold_cell']]
            start = pose[:2] + support[:2]
            steps = np.arange(LOCAL_STEP_MM, budget + 1.e-8, LOCAL_STEP_MM)
            endpoints = np.array([self.local_ray_target(start, direction, budget) for direction in LOCAL_DIRECTIONS])
            limits = np.linalg.norm(endpoints - start, axis=1)
            distances = np.minimum(steps[None], limits[:, None])
            paths = start + distances[:, :, None] * LOCAL_DIRECTIONS[:, None]
            novel = np.ones_like(distances, bool)
            if len(retained):
                novel = cKDTree(retained[:, :2]).query(paths)[0] >= .5
            metrics = posterior.slide_metrics(paths, distances, novel, budget)
            valid = [index for index, heading in enumerate(LOCAL_HEADINGS)
                     if heading not in excluded and limits[index] >= LOCAL_STEP_MM and metrics[index, 2] > 0.]
            if valid:
                normal = sensor['prediction']['normal']
                best = max(valid, key=lambda index: (metrics[index, 2], LOCAL_DIRECTIONS[index] @ normal))
                return LOCAL_HEADINGS[best], LOCAL_DIRECTIONS[best], metrics[best]
        return super().choose_direction(sensor, pose, support, observation, retained, initial_command, audit,
                                        separation_reference, budget, excluded)


class Belief:
    """从实测触点、扫掠空间及装配反馈更新配准地图，单独维护供探索使用的流形后验。"""

    def __init__(self, use_force=True):
        ensure_scene()
        self.points = np.empty((0, 3))
        self.tracks = []
        self.estimates = []
        self.labels = np.empty(0, int)
        self.steps = 0
        self.maps = []
        self.previous = []
        self.last_uncertainty = None
        self.empty = np.empty((0, 3))
        self.completed = {}
        self.feedback = []
        self.free_mask = np.zeros(len(VOXEL_CENTERS), bool)
        self.sweep_enabled = False
        self.config = dict(REFIT_CONFIG)
        self.current_kind = 1
        self.restart_steps = {}
        self.refit_count = 0
        self.refit_changes = 0
        self.pending_assembly = []
        self.assembly_new_contacts = 0
        self.assembly_new_free = 0
        self.task_config = {}
        self.known_inventory = None
        self.use_force = use_force
        self.profiles = tuple(manifold.Profile(template) for template in CAD_TARGETS)
        self.readings = {}
        self.forces = np.empty((0, 2))
        self.forces_N = np.empty((0, 3))
        self.widths = np.empty(0)
        self.posteriors = {}
        self._signatures = {}

    def update(self, observation):
        for sample in [observation] + list(self.pending_assembly):
            points = sample['points']
            forces = sample.get('force_xyz')
            planar = sample.get('force_xy')
            if planar is None and forces is not None:
                planar = np.asarray(forces, float)[:, :2]
            values = manifold.unit_forces(planar if self.use_force else None, len(points))
            widths = manifold.cone_widths(values, forces)
            values[widths >= .5 * np.pi] = 0.
            if forces is None:
                forces = np.zeros((len(points), 3))
                if planar is not None:
                    forces[:, :2] = np.where(np.isfinite(planar), planar, 0.)
            for point, direction, force, width in zip(points, values, forces, widths):
                key = tuple(np.floor(point / .25).astype(np.int64))
                if key not in self.readings:
                    self.readings[key] = direction, force, width
        result = self._update_geometry(observation)
        keys = np.floor(self.points / .25).astype(np.int64)
        readings = [self.readings[tuple(key)] for key in keys]
        self.forces = np.asarray([value[0] for value in readings]).reshape(-1, 2)
        self.forces_N = np.asarray([value[1] for value in readings]).reshape(-1, 3)
        self.widths = np.asarray([value[2] for value in readings])
        self._infer_contacts()
        return result

    def _infer_contacts(self):
        locked = {int(station_cells(item['pose'][None])[0]) for item in self.completed.values()}
        tracks = {int(station_cells(self.points[track['indices'][:1]])[0]): track
                  for track in self.tracks}
        for group in self.groups(self.points):
            points = self.points[group]
            cell = int(station_cells(points[:1])[0])
            if cell in locked:
                self.posteriors.pop(cell, None)
                continue
            free = self.local_free(points, False, self.empty)
            signature = (len(group), len(free), tuple(self.completed))
            if self._signatures.get(cell) == signature:
                continue
            warm = {}
            for candidate in tracks.get(cell, {}).get('candidates', []):
                warm[candidate['kind']] = [candidate['pose'][[0, 1, 5]]]
            previous = self.posteriors.get(cell)
            if previous is not None:
                for kind, pose in zip(previous.kinds, previous.poses):
                    warm.setdefault(kind, []).append(pose)
            posterior = manifold.infer(self.profiles, points, self.forces[group],
                                       cell_bounds(cell), free, warm, self.completed, self.widths[group])
            self._signatures[cell] = signature
            if posterior is None:
                self.posteriors.pop(cell, None)
            else:
                self.posteriors[cell] = posterior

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
            spread = np.linspace(0, len(cloud) - 1, 80).astype(int)
            if pose is None:
                importance = -np.abs(cloud[:, 2])
            else:
                signed = field(cloud, kind, pose)
                importance = -signed if measured_male else signed
            active = np.argsort(importance, kind='stable')[-40:]
            return cloud[np.unique(np.r_[spread, active])]

        candidate = fit_candidate(points, kind, initial, nfev, select(initial), measured_male)
        if len(cloud):
            signed = field(cloud, kind, candidate['pose'])
            violation = np.maximum(-signed if measured_male else signed, 0.0)
            if violation.max() > 0.08 and len(cloud) > 120:
                candidate = fit_candidate(points, kind, candidate['pose'], nfev, select(candidate['pose']), measured_male)
                signed = field(cloud, kind, candidate['pose'])
                violation = np.maximum(-signed if measured_male else signed, 0.0)
            penalty = float(np.mean(violation**2))
            candidate['free_cost'] = penalty
            candidate['score'] += penalty / 0.01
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

    def accept_feedback(self, command, success):
        """保存装配反馈并更新已完成库存；成功后把执行位姿记为已装配对象。"""
        self.feedback.append((dict(command, pose=command['pose'].copy()), bool(success)))
        if success:
            estimate = next((entry for entry in self.estimates if entry['kind'] == command['kind']), None)
            covariance = np.diag(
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
        self.condition()
        self.last_uncertainty = self.uncertainty()

    def condition(self):
        """根据装配反馈约束候选地图：固定已完成对象、失败路径降权、重算权重与确认。"""
        if not self.feedback:
            return
        if not self.maps and (not self.completed):
            return
        if self.tracks:
            scores = np.array([[candidate['score'] for candidate in track['candidates']] for track in self.tracks])
            scores = np.c_[scores, np.repeat(self.rejection_costs()[:, None], len(self.tracks), axis=1)]
            used_tracks = set()
            for kind, known in self.completed.items():
                distances = [np.mean(abs(field(self.points[track['indices']], kind, known['pose']))) for track in self.tracks]
                index = int(np.argmin(distances))
                if distances[index] < 0.3:
                    used_tracks.add(index)
                    known['track'] = index
                scores[:, kind] = 1000000.0
            for index in used_tracks:
                scores[index, :len(NAMES)] = 1000000.0
            rng = np.random.RandomState(870 + self.steps)
            maps = []
            for sample in range(6):
                perturb = np.zeros_like(scores) if sample == 0 else rng.gumbel(size=scores.shape) * 0.6
                (rr, cc) = linear_sum_assignment(scores + perturb)
                items = []
                for track_index, kind_index in zip(rr, cc):
                    if kind_index < len(NAMES):
                        items.append(dict(
                            self.tracks[track_index]['candidates'][kind_index], track=track_index,
                            male=bool(np.max(self.points[self.tracks[track_index]['indices'], 2]) > 1e-05),
                        ))
                cost = float(scores[rr, cc].sum())
                for command, success in self.feedback[-32:]:
                    if command['kind'] in self.completed:
                        continue
                    prediction = any(
                        (spiral_hit(command, entry, command.get('spiral_path')) is not None for entry in items)
                    )
                    if prediction != success:
                        cost += 4.0
                items.extend((dict(entry) for entry in self.completed.values()))
                assigned_tracks = {item.get('track') for item in items}
                unexplained = [dict(track=index, center=track['center'].copy(), points=track['count'])
                               for index, track in enumerate(self.tracks)
                               if index not in assigned_tracks and index not in used_tracks]
                maps.append(dict(items=items, score=cost, unexplained=unexplained))
            weights = softmax(-np.array([candidate_map['score'] for candidate_map in maps]))
            for item, weight in zip(maps, weights):
                item['weight'] = float(weight)
            self.maps = maps
            self.estimates = maps[int(np.argmax(weights))]['items']
            for estimate in self.estimates:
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
                continue
            self.restart_steps[key] = self.steps
            self.refit_count += 1
            nearby = np.linalg.norm(self.empty[:, :2] - track['center'][:2], axis=1) < 13.0
            halfspace = self.empty[:, 2] > 0.0001 if male else self.empty[:, 2] < -0.0001
            empty = self.empty[nearby & halfspace]
            fitter = self.fit_free if self.sweep_enabled else fit_candidate
            fresh = fitter(points, kind, nfev=100, empty=empty, male=male)
            candidates = [old, fresh]
            phase = (self.refit_count - 1) % 4
            for offset in range(4):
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
            if best is not old:
                best.update(points=len(points), restart_count=len(points))
                track['candidates'][kind] = best
                track['empty_count'] = -1
                self.refit_changes += 1

    def _update_geometry(self, observation):
        """吸收本次观测并更新接触、自由空间与候选地图（含装配接近合并）。"""
        if self.pending_assembly:
            (pending, self.pending_assembly) = (self.pending_assembly, [])
            (before_points, before_free) = (len(self.points), int(self.free_mask.sum()))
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
            new_ids = sweep_ids[~self.free_mask[sweep_ids]]
            if len(new_ids):
                self.free_mask[new_ids] = True
                sweep = VOXEL_CENTERS[new_ids]
                self.empty = voxel_unique(np.vstack([self.empty, sweep]), 0.6, 18000)
                for track in self.previous:
                    if np.any(np.linalg.norm(sweep[:, :2] - track['center'][:2], axis=1) < 13.0):
                        track['empty_count'] = -1
            if 'command' in observation:
                samples = [
                    free_samples(micro.get('command', observation['command']), micro['executed_pose'])
                    for micro in observation.get('micro_observations', [])
                ]
                if samples:
                    self.empty = voxel_unique(np.vstack([self.empty] + samples), 0.6, 18000)
        return self._fit_maps(observation)

    def _fit_maps(self, observation):
        """基础更新：累积接触/自由空间，重新聚类、拟合模板、生成候选地图与确认。"""
        self.steps += 1
        new = observation['points']
        if 'command' in observation:
            samples = free_samples(observation['command'], observation['executed_pose'])
            self.empty = voxel_unique(np.vstack([self.empty, samples]), 0.6, 18000)
        if len(new):
            self.points = voxel_unique(np.vstack([self.points, new]), 0.25,
                                       max(2000, len(self.points) + len(new)))
        if not len(self.points):
            self.last_uncertainty = self.uncertainty()
            return self.last_uncertainty
        groups = self.groups(self.points)
        groups = [group for group in groups if len(group) >= 5]
        groups = sorted(groups, key=len, reverse=True)[:12]
        tracks = []
        for group in groups:
            points = self.points[group]
            center = points.mean(axis=0)
            male = bool(np.max(points[:, 2]) > 1e-05)
            nearby = np.linalg.norm(self.empty[:, :2] - center[:2], axis=1) < 13.0
            halfspace = self.empty[:, 2] > 0.0001 if male else self.empty[:, 2] < -0.0001
            empty = self.empty[nearby & halfspace]
            old = (
                min(self.previous, key=lambda item: np.linalg.norm(item['center'] - center))
                if self.previous
                else None
            )
            warm = old is not None and np.linalg.norm(old['center'] - center) < 8.0
            candidates = []
            for kind in range(len(NAMES)):
                previous = next((candidate for candidate in old['candidates'] if candidate['kind'] == kind), None) if warm else None
                if (
                    previous is not None
                    and len(points) == old.get('count')
                    and (len(empty) == old.get('empty_count'))
                    and np.allclose(center, old['center'], atol=1e-08)
                ):
                    candidate = dict(previous)
                elif previous is not None:
                    candidate = self.fit_free(points, kind, previous['pose'], 85, empty, male)
                    last_restart = previous.get('restart_count', 5)
                    if len(points) >= last_restart + 12 and (candidate['cost'] > 1e-10
                            or previous.get('depth_unresolved') or previous.get('rank', 0) < 6):
                        fresh = self.fit_free(points, kind, empty=empty, male=male)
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
            scores = np.array([[candidate['score'] for candidate in track['candidates']] for track in tracks])
            scores = np.hstack([scores, np.repeat(self.rejection_costs()[:, None], len(tracks), axis=1)])
            map_rng = np.random.RandomState(870 + self.steps)
            for sample in range(6):
                perturb = np.zeros_like(scores) if sample == 0 else map_rng.gumbel(size=scores.shape) * 0.6
                (row, col) = linear_sum_assignment(scores + perturb)
                (items, cost) = ([], 0.0)
                for track_index, kind_index in zip(row, col):
                    cost += scores[track_index, kind_index]
                    if kind_index < len(NAMES):
                        items.append(dict(
                            tracks[track_index]['candidates'][kind_index], track=track_index,
                            male=bool(np.max(self.points[tracks[track_index]['indices'], 2]) > 1e-05),
                        ))
                assigned_tracks = {item['track'] for item in items}
                unexplained = [dict(track=index, center=track['center'].copy(), points=track['count'])
                               for index, track in enumerate(tracks) if index not in assigned_tracks]
                self.maps.append(dict(items=items, score=float(cost), unexplained=unexplained))
            weights = softmax(-np.array([candidate_map['score'] for candidate_map in self.maps]))
            for candidate_map, weight in zip(self.maps, weights):
                candidate_map['weight'] = float(weight)
            self.estimates = self.maps[0]['items']
            for estimate in self.estimates:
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
        self.condition()
        self.last_uncertainty = self.uncertainty()
        return self.last_uncertainty

    def uncertainty(self):
        """场景不确定度：点轮廓关联、位姿、缺失、未解释与指派分歧合成风险。"""
        if not len(self.points) or not self.estimates:
            return dict(overall=1.0, association=1.0, pose=1.0, missing=1.0, partition=1.0, unexplained=1.0)
        distances = np.array([np.abs(field(self.points, entry['kind'], entry['pose'])) for entry in self.estimates]).T
        likelihood = np.exp(-0.5 * (distances / 0.4) ** 2)
        likelihood = np.hstack([likelihood, np.full((len(self.points), 1), 0.025)])
        probabilities = likelihood / likelihood.sum(axis=1, keepdims=True)
        association = float(np.mean(-np.sum(probabilities * np.log(np.maximum(probabilities, 1e-15)), axis=1)) / np.log(len(NAMES) + 1.))
        unexplained = float(np.mean(probabilities[:, -1]))
        pose = float(np.mean([
            min(np.trace(entry['covariance'][:3, :3]) / 12.0 + orientation_variance(entry) / 0.06, 1.0)
            for entry in self.estimates
        ]))
        missing = 1.0 - len(self.estimates) / len(NAMES)
        partitions = []
        for candidate_map in self.maps:
            labels = np.full(len(self.points), -1)
            for entry in candidate_map['items']:
                labels[self.tracks[entry['track']]['indices']] = entry['kind']
            partitions.append(labels)
        partition = float(np.mean([np.mean(labels != partitions[0]) for labels in partitions]))
        overall = 0.2 * association + 0.2 * pose + 0.25 * missing + 0.2 * unexplained + 0.15 * partition
        return dict(
            overall=overall, association=association, pose=pose,
            missing=missing, partition=partition, unexplained=unexplained,
        )


class Policy:
    """比较全局覆盖、流形引导的局部探索和试装效用，按装配反馈切换工具。"""

    def __init__(self, method, seed, belief, start_kind=1, inventory=None, adaptive_tilt=True):
        """初始化策略随机源、历史动作、公开栅格、工具排序与配置。"""
        self.method = method
        self.name = method
        self.external_name = method
        self.belief = belief
        self.rng = np.random.RandomState(seed + 1907)
        self.start_kind = start_kind
        self.actions = []
        self.grid = public_grid()
        self.decisions = []
        self.target_visits = {}
        self.order = list(range(start_kind, len(NAMES))) + list(range(start_kind))
        self.exploration_steps = 0
        self.action_steps = 0
        self.last_attempt = -100
        self.failed = []
        self.assembly_decisions = []
        self.last_decision = None
        self.inventory = dict(inventory or {kind: False for kind in range(len(NAMES))})
        self.use_sweep = method in SWEEP_METHODS
        self.belief.sweep_enabled = self.use_sweep
        self.sweep_cache = {}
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
        self.search_grid = np.c_[grid_x.ravel(), grid_y.ravel()]
        self.geometry_config = dict(GEOMETRY_CONFIG)
        self.assembly_geometry_enabled = method in ASSEMBLY_METHODS and self.geometry_config['sensors'] > 0
        self.geometry_rewards = {}
        self.mode_cache = {}
        self.mode_evaluations = 0
        self.belief.task_config = self.geometry_config
        self.belief.known_inventory = dict(self.inventory)
        self.tool_scores = tool_exploration_scores(self.inventory)
        if self.geometry_config.get('tool_order') and method in ASSEMBLY_METHODS:
            self.order = [entry['kind'] for entry in self.tool_scores]
        if self.geometry_config.get('coverage_grid') and method in ASSEMBLY_METHODS:
            spacing = self.geometry_config['coverage_grid']
            (grid_x, grid_y) = np.meshgrid(np.arange(2.0, WIDTH, spacing), np.arange(2.0, HEIGHT, spacing), indexing='ij')
            self.search_grid = np.c_[grid_x.ravel(), grid_y.ravel()]
            self.grid = np.c_[self.search_grid, np.zeros(len(self.search_grid))]

        spacing = 8.0
        gx, gy = np.meshgrid(np.arange(spacing / 2, WIDTH, spacing),
                             np.arange(spacing / 2, HEIGHT, spacing), indexing='ij')
        self.coverage_candidates = np.c_[gx.ravel(), gy.ravel()]
        self.coverage_candidates = self.coverage_candidates[self.rng.permutation(len(self.coverage_candidates))]
        self.tip_cache = {}
        self.adaptive_tilt = adaptive_tilt

    @property
    def current_kind(self):
        """返回当前尚未完成、且按工具覆盖排序的阶段工具类型。"""
        return next((kind for kind in self.order if kind not in self.belief.completed), None)

    def held_command(self, xyz, step, start_kind=1, direction=0):
        """用当前固定公母工具构造探索指令；目标按工具支撑点定位。"""
        kind = self.current_kind
        female = self.inventory[kind]
        direction = int(direction) % 5
        tilt = [0.0, 0.18, -0.18, 0.32, -0.32][direction]
        rv = np.array([tilt, 0.12 * np.sin(direction * 2.399963), 0.0])
        vertices = np.vstack([part['vertices'] for part in probe_cells(kind, female)])
        rotated = vertices.dot(rotation(rv).T)
        low = rotated[:, 2].min()
        support = rotated[rotated[:, 2] <= low + 1e-06].mean(axis=0)
        xyz = np.asarray(xyz, float).copy()
        target_xy = xyz[:2].copy()
        xyz[:2] -= support[:2]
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
        command['pose'][:2] = np.asarray(point)[:2] - support[:2]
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

    def information(self, command):
        """信息增益入口：扫掠方法用扫掠指标，其余方法用基础接触互信息。"""
        if not self.use_sweep:
            return self._contact_information(command)
        metrics = self.sweep_metrics(command)
        return (metrics['contact_mi'], metrics['pose_gain'], metrics['predicted_distinct'])

    def _contact_information(self, command):
        """预测候选动作的有限观测互信息与局部位姿奖励。"""
        belief = self.belief
        if not belief.maps:
            return (0.0, 0.0, 0.0)
        tool = transform(probe_samples(command['kind'], command['female']), command['pose'])
        heights = np.linspace(42.0, 0.0, 29)
        samples = (tool[None, :, :] + heights[:, None, None] * np.array([0.0, 0.0, 1.0])).reshape(-1, 3)
        codes, weights, pose_gain = [], [], []
        rng = np.random.RandomState(117)
        for candidate_map in belief.maps[:3]:
            nearby = [entry for entry in candidate_map['items'] if np.linalg.norm(entry['pose'][:2] - command['pose'][:2]) < 78.]
            for draw in range(2):
                items = []
                for entry in nearby:
                    pose = entry['pose'].copy()
                    if draw:
                        deviation = np.minimum(
                            np.sqrt(np.maximum(np.diag(entry['covariance']), 0.0)),
                            [1.5, 1.5, 1.5, 0.2, 0.2, 0.2],
                        )
                        pose += rng.normal(size=6) * deviation
                    items.append((entry, pose))

                def material_at(cloud):
                    """依据局部候选对象组合平板、突起和孔的材料场。"""
                    material = cloud[:, 2].copy()
                    for entry, pose in items:
                        signed = field(cloud, entry['kind'], pose)
                        material = (
                            np.minimum(material, np.maximum(signed, -cloud[:, 2]))
                            if entry['male'] else np.maximum(material, -signed)
                        )
                    return material

                occupied = (material_at(samples).reshape(len(heights), len(tool)) <= 0.0).any(axis=1)
                stages = np.where(occupied)[0]
                if not len(stages):
                    codes.append((-999, 0))
                    weights.append(candidate_map['weight'] * 0.5)
                    continue
                stage = int(stages[0])
                low = heights[stage]
                high = heights[max(stage - 1, 0)]
                for unused in range(7):
                    mid = (low + high) * 0.5
                    if np.min(material_at(tool + [0.0, 0.0, mid])) <= 0.0:
                        low = mid
                    else:
                        high = mid
                stopped = tool + [0.0, 0.0, high]
                residual = material_at(stopped)
                hit = stopped[np.argsort(abs(residual))[:3]]
                feature = False
                for entry, pose in items:
                    distance = abs(field(hit, entry['kind'], pose))
                    reachable = hit[distance < 0.25]
                    if len(reachable):
                        feature = True
                        if draw == 0:
                            jacobian = []
                            for axis_index in range(6):
                                delta = np.eye(6)[axis_index] * (0.005 if axis_index < 3 else 0.001)
                                jacobian.append(
                                    (field(reachable, entry['kind'], pose + delta)
                                     - field(reachable, entry['kind'], pose - delta)) / (2.0 * delta[axis_index])
                                )
                            jacobian = np.asarray(jacobian).T
                            matrix = np.eye(len(reachable)) + jacobian.dot(entry['covariance']).dot(jacobian.T) / 0.15**2
                            pose_gain.append(candidate_map['weight'] * 0.5 * np.linalg.slogdet(matrix)[1])
                codes.append((int(round(high / 0.25)), int(feature)))
                weights.append(candidate_map['weight'] * 0.5)
        weights = np.asarray(weights)
        weights /= weights.sum()
        unique = sorted(set(codes))
        channel = np.full((len(codes), len(unique)), 0.08 / max(1, len(unique)))
        for index, code in enumerate(codes):
            channel[index, unique.index(code)] += 0.92
        outcome = weights.dot(channel)
        mutual = entropy(outcome) - sum((weight * entropy(row) for (weight, row) in zip(weights, channel)))
        return (max(0.0, mutual), float(sum(pose_gain)), float(len(unique)))

    def sweep_metrics(self, command):
        """预测扫掠自由空间的信息增益与新颖度。"""
        key = command['pose'].tobytes()
        if key in self.sweep_cache:
            return self.sweep_cache[key]
        tool = transform(probe_samples(command['kind'], command['female']), command['pose'])
        heights = np.linspace(70.0, 0.0, 36)
        cloud = (tool[None, :, :] + heights[:, None, None] * np.array([0.0, 0.0, 1.0])).reshape(-1, 3)
        maps = self.belief.maps[:3] or [dict(items=[], weight=1.0)]
        weights = np.array([entry['weight'] for entry in maps], float)
        weights /= weights.sum()
        information = novelty = volume = pose_gain = 0.0
        codes = []
        for candidate_map, weight in zip(maps, weights):
            material = cloud[:, 2].copy()
            for item in candidate_map['items']:
                if np.linalg.norm(item['pose'][:2] - command['pose'][:2]) >= 78.:
                    continue
                signed = field(cloud, item['kind'], item['pose'])
                material = (
                    np.minimum(material, np.maximum(signed, -cloud[:, 2]))
                    if item['male'] else np.maximum(material, -signed)
                )
            stages = np.flatnonzero((material.reshape(len(heights), len(tool)) <= 0.0).any(axis=1))
            height = heights[max(0, int(stages[0]) - 1)] if len(stages) else 0.0
            (start, end) = (command['pose'].copy(), command['pose'].copy())
            start[2] += 70.0
            end[2] += height
            identifiers = swept_voxels(command, start, end)
            points = VOXEL_CENTERS[identifiers]
            relevance = np.exp(-np.abs(points[:, 2]) / 5.0)
            unseen = ~self.belief.free_mask[identifiers]
            information += weight * float(relevance[unseen].sum()) * np.log(2.0) / 100.0
            novelty += weight * float(relevance[unseen].sum()) / max(1.0, float(relevance.sum()))
            volume += weight * float(relevance.sum()) * VOXEL_SIZE**3
            codes.append(int(round(height / 2.0)))
            for item in candidate_map['items']:
                if item.get('assembled') or not len(points):
                    continue
                if np.linalg.norm(item['pose'][:2] - command['target_xy']) > 46.:
                    continue
                signed = field(points, item['kind'], item['pose'])
                near = unseen & (np.abs(signed) < 3.0)
                uncertainty = min(3.0, item.get('section_translation_variance', np.trace(item['covariance'][:3, :3]))
                                  + 20.0 * orientation_variance(item))
                pose_gain += weight * uncertainty * float(relevance[near].sum()) / 10.0
        probability = [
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

    def _tip_frame(self, tilt):
        """在工具局部偏航中选取最低点附近截面最窄的支点，避免长棱提前触板。"""
        key = (self.current_kind, tilt)
        if key not in self.tip_cache:
            mesh = CAD_TARGETS[self.current_kind]['mesh']
            best_width = np.inf
            for angle in np.linspace(0., 2. * np.pi, 72, endpoint=False):
                matrix = rotation([0., tilt, 0.]) @ rotation([0., 0., angle])
                vertices = mesh['vertices'] @ matrix.T
                low = np.min(vertices[:, 2])
                support = vertices[vertices[:, 2] <= low + 1.e-6].mean(axis=0)
                edges = vertices[mesh['edges']]
                height = low + 1.25
                crossing = edges[(edges[:, 0, 2] < height) != (edges[:, 1, 2] < height)]
                if not len(crossing):
                    continue
                spans = crossing[:, 1] - crossing[:, 0]
                fraction = (height - crossing[:, 0, 2]) / spans[:, 2]
                section = crossing[:, 0] + spans * fraction[:, None]
                width = np.max(abs(section[:, 1] - support[1]))
                if width < best_width:
                    self.tip_cache[key] = matrix, support
                    best_width = width
        return self.tip_cache[key]

    def _priority(self, cell, posterior):
        estimates = [item for item in self.belief.estimates
                     if int(station_cells(item['pose'][None])[0]) == cell]
        estimate = next(iter(estimates), None)
        count = len(posterior.points)
        held = float(posterior.masses[self.current_kind])
        uncertainty = min(1., posterior.entropy / np.log(12.))
        missing_axis = bool(estimate and estimate.get('axis_support', 0) <
                            len(posterior.profiles[estimate['kind']].loops))
        confirmed = bool(estimate and estimate.get('section_confirmed') and not missing_axis)
        visits = sum(action.get('manifold_cell') == cell for action in self.actions)
        need = max(uncertainty, .6 if count < 8 or missing_axis else .4)
        if confirmed and estimate['kind'] != self.current_kind:
            need *= .12
        return need * (1. + .4 * held) * 24. / (24. + count) / np.sqrt(1. + .5 * visits)

    def _rim_command(self, proposal, tilt, azimuth_offset):
        """以当前工具最低支点定位，轴体向预测孔壁倾斜，接近方向仍为竖直向下。"""
        normal = proposal['normal']
        raw = proposal['rim'] + 1.25 * normal
        point = np.clip(raw, 1., [WIDTH - 1., HEIGHT - 1.])
        yaw = np.arctan2(-normal[1], -normal[0]) + azimuth_offset
        local, tip = self._tip_frame(tilt)
        alignment = rotation([0., 0., yaw])
        matrix, support = alignment @ local, alignment @ tip
        pose = np.r_[point - support[:2], -12., Rotation.from_matrix(matrix).as_rotvec()]
        return dict(kind=self.current_kind, female=False, pose=pose, approach=np.array([0., 0., 1.]),
                    target_xy=point, held_kind=self.current_kind)

    def _optimize_rim_pose(self, proposals):
        """按原局部分数联合选点、倾角与方位。先保留三姿态基准，再细化仍有胜算的点。"""
        evaluations = 0

        def evaluate(proposal, tilt, offset):
            nonlocal evaluations
            command = self._rim_command(proposal, tilt, offset)
            metrics = self.sweep_metrics(command)
            original = (metrics['contact_mi'] + .1 * metrics['pose_gain'] +
                        SWEEP_INFO_WEIGHT * metrics['sweep_ig'])
            score = proposal['gain'] + .35 * (-np.expm1(-original))
            command.update(tilt_rad=tilt, azimuth_offset_rad=offset)
            evaluations += 1
            return score, command, proposal, metrics

        def score_of(candidate):
            return candidate[0]

        initial = [max((evaluate(proposal, tilt, offset) for tilt, offset in RIM_ANCHORS),
                       key=score_of) for proposal in proposals]
        best = max(initial, key=score_of)
        baseline = best[0]
        if self.adaptive_tilt:
            for local in sorted(initial, key=lambda item: item[2]['gain'], reverse=True):
                proposal = local[2]
                if proposal['gain'] + .35 <= best[0]:
                    break
                for tilt, _ in RIM_ANCHORS:
                    for _, offset in RIM_ANCHORS:
                        if (tilt, offset) not in RIM_ANCHORS:
                            local = max(local, evaluate(proposal, tilt, offset), key=score_of)
                for tilt_step, offset_step in RIM_REFINEMENT:
                    center = local[1]
                    for delta_tilt, delta_offset in ((-tilt_step, 0.), (tilt_step, 0.),
                                                     (0., -offset_step), (0., offset_step)):
                        tilt = round(center['tilt_rad'] + delta_tilt, 6)
                        offset = round(center['azimuth_offset_rad'] + delta_offset, 6)
                        if .3 <= tilt <= .9 and abs(offset) <= .12:
                            local = max(local, evaluate(proposal, tilt, offset), key=score_of)
                best = max(best, local, key=score_of)
        best[1].update(orientation_evaluations=evaluations, fixed_pose_score=float(baseline),
                       optimized_pose_score=float(best[0]))
        return best

    def _swept_exploration_candidate(self):
        posteriors = self.belief.posteriors
        if not posteriors:  
            return self._geometric_exploration_candidate()
        priority, cell = max((self._priority(key, value), key) for key, value in posteriors.items())
        posterior = posteriors[cell]
        proposals = posterior.candidates(18, bool(np.any(posterior.forces))) ## 18个候选点
        if not proposals:
            return self._geometric_exploration_candidate()
        score, command, proposal, metrics = self._optimize_rim_pose(proposals)
        command.update(manifold_cell=cell, prediction=proposal, posterior=posterior.as_record())
        record = dict(score=score, coverage=False, priority=priority,
                      template_uncertainty=posterior.entropy / np.log(len(posterior.profiles) * manifold.MAX_MODES),
                      held_template_mass=float(posterior.masses[self.current_kind]),
                      candidate_count=len(proposals), **metrics)
        return command, record

    def _geometric_exploration_candidate(self):
        """没有流形提议时，围绕已测触点评价 18 个位置、每点三个朝向。"""
        groups = self.belief.groups(self.belief.points)
        if not groups:
            return None, None
        priorities = []
        contexts = []
        for group in groups:
            center = self.belief.points[group, :2].mean(axis=0)
            track = min(range(len(self.belief.tracks)),
                        key=lambda index: np.linalg.norm(self.belief.tracks[index]['center'][:2] - center),
                        default=None)
            if track is not None and np.linalg.norm(self.belief.tracks[track]['center'][:2] - center) >= 8.0:
                track = None
            masses = np.zeros(len(NAMES) + 1)
            for candidate_map in self.belief.maps:
                item = next((entry for entry in candidate_map['items'] if entry['track'] == track), None)
                masses[item['kind'] if item is not None else -1] += candidate_map['weight']
            if masses.sum():
                masses /= masses.sum()
            else:
                masses[-1] = 1.0
            estimate = next((entry for entry in self.belief.estimates if entry['track'] == track), None)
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
        for index in range(18):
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
            command = max(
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
        """估计装配二值反馈的信息增益与收益。"""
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
            return probability, entropy([probability, 1. - probability])
        (probabilities, weights) = ([], [])
        poses = spiral_poses(command)
        for candidate_map in self.belief.maps:
            item = next((entry for entry in candidate_map['items'] if entry['kind'] == command['kind']), None)
            probability = 0.0
            if item is not None and command['female'] == bool(item['male']):
                covariance = 0.5 * (item['covariance'] + item['covariance'].T)
                (values, vectors) = np.linalg.eigh(covariance)
                offsets = vectors * np.sqrt(np.maximum(values, 0.0) * 8.0)
                hypotheses = [item['pose']] + [item['pose'] + sign * offsets[:, axis] for axis in range(6) for sign in [-1.0, 1.0]]
                masses = np.array([0.25] + [0.0625] * 12)
                outcomes = []
                for sample_index, pose in enumerate(hypotheses):
                    hypothesis = dict(item, pose=pose)
                    if self.use_sweep:
                        free = self.belief.local_free(item['pose'][None, :3], item['male'])
                        if len(free):
                            signed = field(free, item['kind'], pose)
                            violation = np.maximum(-signed if item['male'] else signed, 0.0)
                            masses[sample_index] *= np.exp(-min(40.0, float(np.mean(violation**2)) / 0.01))
                    for failed, observed_count in self.failed[-32:]:
                        if (failed['kind'] == command['kind']
                                and spiral_hit(failed, hypothesis, failed.get('spiral_path')) is not None):
                            masses[sample_index] *= np.exp(-4.0)
                    outcomes.append(spiral_hit(command, hypothesis, poses) is not None)
                masses /= masses.sum()
                probability = float(masses.dot(outcomes))
                probability *= min(1.0, item['points'] / 12.0) * np.exp(-min(10.0, item['cost'] / 0.1))
            probabilities.append(float(np.clip(probability, 0.0, 1.0)))
            weights.append(candidate_map['weight'])
        weights = np.asarray(weights, float)
        if not len(weights):
            return (0.0, 0.0)
        weights /= weights.sum()
        probability = float(weights.dot(probabilities))

        def binary_entropy(value):
            return entropy([value, 1.0 - value])

        information = max(
            0.0,
            binary_entropy(probability)
            - sum((weight * binary_entropy(value) for (weight, value) in zip(weights, probabilities))),
        )
        return (probability, information)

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
        for tilt in [0.0, 0.3, -0.3, 0.6, -0.6]:
            matrix = rotation([tilt, 0.0, 0.0])
            transformed = vertices.dot(matrix.T)
            plane = transformed[:, 2].min() + 2.0
            section = [transformed[transformed[:, 2] <= plane]]
            for part in parts:
                transformed_part = part['vertices'].dot(matrix.T)
                for edge in part['edges']:
                    (first, last) = transformed_part[edge]
                    if (first[2] - plane) * (last[2] - plane) < 0.0:
                        section.append((first + (last - first) * (plane - first[2]) / (last[2] - first[2]))[None])
            near = np.vstack(section)
            leading.append(float(np.linalg.norm(np.ptp(near[:, :2], axis=0))))
        reach = float(np.ptp(vertices[:, 2]))
        width = float(np.linalg.norm(np.ptp(vertices[:, :2], axis=0)))
        clearance = min(leading)
        score = reach / (1.0 + clearance**2)
        records.append(dict(kind=kind, name=NAMES[kind], female=female, leading_width=clearance,
                            reach=reach, envelope_width=width, exploration_score=float(score)))
    return sorted(records, key=lambda record: (-record['exploration_score'], record['kind']))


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
    axes = [fig.add_subplot(2, 2, index, projection='3d') for index in range(1, 5)]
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
                     seed, step, len(scene) - sum(site['male'] for site in scene), sum(site['male'] for site in scene),
                     len(belief.completed), located, risk, len(cloud), total=len(scene)), fontsize=12)
    fig.tight_layout(rect=[0., 0.015, 1., 0.93])
    fig.canvas.draw()
    fig.canvas.flush_events()
    return fig


def run_one(seed, solid_count=0, budget=800, progress=False, progress_every=10, visualize=True,
            use_force=True, noise_deg=0., dropout=0., scene_factory=None, adaptive_tilt=True):
    """九工位 STL 单场闭环。可传入含 points 和 force_xy 的传感器工厂。"""
    if solid_count or budget < 1:
        raise ValueError('九工位纯孔板要求 solid_count=0，预算必须为正')
    belief = Belief(use_force)
    if scene_factory is None:
        scene_obs = HapticScene(seed, solid_count, belief, noise_deg, dropout)
    else:
        scene_obs = scene_factory(seed, solid_count, belief)
    scene = scene_obs.scene
    inventory = {kind: False for kind in range(len(CAD_TARGETS))}
    policy = Policy(METHOD, seed, belief, start_kind=1, inventory=inventory, adaptive_tilt=adaptive_tilt)
    (risk, located, assembled) = ([1.0], [0], [0])
    uncertainty = [belief.uncertainty()]
    first = completion = None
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
        if completion is not None:
            risk.append(risk[-1])
            located.append(located[-1])
            assembled.append(assembled[-1])
            uncertainty.append(dict(uncertainty[-1]))
            continue
        command = policy.next(step)
        before_contacts = len(belief.points)
        if command['mode'] == 'assembly':
            success = execute_assembly(scene, command)
            command['success'] = success
            attempts += 1
            failures += int(not success)

            if policy.assembly_geometry_enabled:
                (observations, audits, travel) = scene_obs.assembly_observations(
                    command, policy.geometry_config['sensors'], rotate=policy.use_sweep
                )
                belief.pending_assembly = observations
                command['contact_events'] = [event for sample in observations for event in sample.get('contact_events', [])]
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
            uncertainty_step = belief.update(observation)
        else:
            command['collect_sweep'] = policy.use_sweep
            command['retained_points'] = belief.points.copy()
            if policy.use_sweep:
                command['sweep_profile'] = 'balanced'
            (observation, audit) = scene_obs.query(command)
            command.pop('retained_points', None)
            command['approach_start'] = audit['start_pose'].copy()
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
                        'contact_search_translation', 'physical_readouts', 'slide_vertical_distance',
                        'support_releases', 'contact_events']:
                if key in observation:
                    command[key] = observation[key]
            observation['command'] = command
            uncertainty_step = belief.update(observation)
            added = len(belief.points) - before_contacts
            if added < 2:
                raise RuntimeError('Exploration must retain at least two novel contact points; got {}'.format(added))
            exploration_contacts.append(added)
        command['new_points'] = belief.points[before_contacts:].copy()
        command['new_forces'] = belief.forces[before_contacts:].copy()
        command['new_forces_N'] = belief.forces_N[before_contacts:].copy()
        command['new_half_angles'] = belief.widths[before_contacts:].copy()
        evaluation = evaluate(belief, scene)
        risk.append(uncertainty_step['overall'])
        command['error_mm'] = evaluation['center_error']
        command['error_deg'] = evaluation['angle_error']
        command['retained_count'] = len(belief.points)
        command['free_count'] = int(belief.free_mask.sum())
        uncertainty.append(uncertainty_step)
        located.append(evaluation['located'])
        assembled.append(len(belief.completed))
        if first is None and evaluation['complete']:
            first = step + 1
        if len(belief.completed) == len(scene):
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
                    seed, step + 1, assembled[-1], located[-1], attempts, len(belief.points), uncertainty_step['overall'], total=len(scene)
                ),
                flush=True,
            )
    return dict(
        seed=seed, solid_count=solid_count, method=METHOD, budget=budget,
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


def run_seed(seed, args):
    _, peg, board = geometry(args)
    start = time.perf_counter()
    row = run_one(seed, budget=args.budget, progress=args.progress, visualize=not args.no_display,
                  use_force=not args.no_force, noise_deg=args.force_noise_deg, dropout=args.force_dropout,
                  adaptive_tilt=not args.fixed_tilts)
    policy = row.pop('policy')
    row.update(duration_seconds=time.perf_counter() - start, scene_width=WIDTH, scene_height=HEIGHT,
               source_hashes=(peg['sha256'], board['sha256']), completed_kinds=sorted(row.pop('belief').completed),
               actions=policy.actions, decisions=policy.assembly_decisions, tool_order=policy.order,
               use_force=not args.no_force, noise_deg=args.force_noise_deg, dropout=args.force_dropout)
    return row


def arguments(argv=None):
    parser = argparse.ArgumentParser(description='current_IG_assembly_sweep_v6')
    parser.add_argument('--seeds', type=int, default=10)
    parser.add_argument('--seed-start', type=int, default=10)
    parser.add_argument('--budget', type=int, default=800)
    parser.add_argument('--solid-count', type=int, choices=(0,), default=0)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--peg-path', type=Path, default=DEFAULT_PEG, help='FMB 独立工具目录或原版合并工具 STL')
    parser.add_argument('--board-path', type=Path, default=DEFAULT_BOARD)
    parser.add_argument('--scene-width', type=float)
    parser.add_argument('--scene-height', type=float)
    parser.add_argument('--preview-only', action='store_true', help='只生成 STL 几何审核图')
    parser.add_argument('--study', action='store_true', help='保留旧版参数，当前入口只运行主实验')
    parser.add_argument('--no-display', action='store_true', help='无实时窗口，批量运行')
    parser.add_argument('--progress', action='store_true', default=True)
    parser.add_argument('--no-force', action='store_true', help='只用几何观测与二值命中预测的流形消融')
    parser.add_argument('--fixed-tilts', action='store_true', help='对照实验使用原来的三组固定倾角和方位')
    parser.add_argument('--force-noise-deg', type=float, default=0., help='各点反力方向高斯误差标准差（度）')
    parser.add_argument('--force-dropout', type=float, default=0., help='反力方向独立丢失概率')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    if args.output is None:
        name = ('v6_几何消融' if args.no_force else
                'v6_力向扰动' if args.force_noise_deg or args.force_dropout else DEFAULT_OUTPUT.name)
        args.output = ROOT / name
    if not args.preview_only and min(args.seeds, args.budget, args.workers) < 1:
        parser.error('seeds, budget and workers must be positive')
    if args.workers > 1 and not args.no_display and not args.preview_only:
        parser.error('parallel runs require --no-display')
    if args.study and (args.no_force or args.force_noise_deg or args.force_dropout or args.preview_only):
        parser.error('--study 以无扰动力向为主实验，请移除消融、扰动和预览选项')
    if not np.isfinite(args.force_noise_deg) or args.force_noise_deg < 0 or not 0 <= args.force_dropout <= 1:
        parser.error('invalid --force-noise-deg or --force-dropout')
    return args


def _run_seed_with_log(seed, args):
    output = StringIO()
    with redirect_stdout(output):
        row = run_seed(seed, args)
    return row, output.getvalue()


def batch(args, source_hashes=None):
    """按种子顺序打印每场数据，在汇总时按预算截断未完成场次。"""
    if source_hashes is None:
        _, peg, board = geometry(args)
        source_hashes = peg['sha256'], board['sha256']
    seeds = list(range(args.seed_start, args.seed_start + args.seeds))
    print('=== current_IG_assembly_sweep_v6 ===', flush=True)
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
            if row['source_hashes'] != source_hashes:
                raise ValueError('实验过程中 STL 文件发生变化')
            rows.append(row)
            print('探索新增点: 最少={} 平均={:.2f} | 内部搜索={} 触觉读数={} 搜索平移={:.1f}mm'.format(
                int(row['exploration_contacts'].min()) if len(row['exploration_contacts']) else 0,
                float(row['exploration_contacts'].mean()) if len(row['exploration_contacts']) else 0.,
                row['contact_search_queries'], row['physical_readouts'], row['contact_search_translation']))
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
    successes = sum(entry['assembly_complete'] for entry in rows)
    mean_located = float(np.mean([entry['final_located'] for entry in rows]))
    firsts = [entry['first'] if entry['first'] is not None else args.budget for entry in rows]
    completions = [entry['completion'] if entry['completion'] is not None else args.budget for entry in rows]
    print('\n=== 汇总 ===')
    print('装配成功率: {}/{} = {:.1f}%'.format(successes, len(rows), 100.0 * successes / len(rows)))
    print('平均末步MAP全定位数: {:.2f}/{}'.format(mean_located, len(rows[0]['scene']) if rows else 0))
    print('平均首次MAP截断步数: {:.1f}'.format(float(np.mean(firsts))))
    print('平均完成MAP阶段步数: {:.1f}'.format(float(np.mean(completions))))
    return rows


def main(argv=None):
    args = arguments(argv)
    targets, peg, board = geometry(args)
    if args.preview_only:
        for path in write_previews(targets, peg, board, args.output):
            print(path, flush=True)
        return

    batch(args, (peg['sha256'], board['sha256']))
    if not args.no_display:
        import matplotlib.pyplot as plt
        plt.show(block=True)


if __name__ == '__main__':
    main()
