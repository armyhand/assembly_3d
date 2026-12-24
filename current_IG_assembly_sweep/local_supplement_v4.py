"""v4 贴板补采。先平移验证入孔，再执行接触偏转。

用途与接入
----------
上层选定探索位姿并完成接近后，局部补采用尽量短的移距获取新触点，再把观测交回
Belief。调用 run_expected_distance() 时，通过原版 run_one() 的 scene_factory
传入 LocalSceneObservation，继续复用上层增益、选点、试插和地图更新。

选方向
------
1. 读取实测接近位姿、累计触点和 Belief 的带权候选地图。在板面内每隔 22.5°
   取一个方向，共 16 个候选方向。
2. 在各候选地图上模拟至多 9 mm 的滑动，记录首个新特征点或新阻挡的预测距离。
   遇板边时提前截断，未预测到命中的地图按该段预算计。
3. 按地图加权平均预计移距选方向。从实测停止位置重算，单轮至多执行三段地图引导滑动。

执行与退出
----------
沿选定方向按约 0.75 mm 的步长直滑并读取实际接触。接近和补采读到的新触点一并
按 0.25 mm 体素去重，累计到 2 点即结束。新阻挡可计入首接触预测，采样点数按
实际得到坐标的新触点统计。连续空滑达到 9 mm 时重新选路。地图引导结束仍不足
2 点时，将网格和最近特征邻域的短段一并评分，用沿途探测历史估算首点期望移距，
并计入未命中后的续搜代价。
高层探索首次接触后先固定姿态试滑，垂向质心下降大于 0.2 mm 或横移被孔缘截停时，
才允许调用原有的接触偏转动作。装配接近观测沿用原本的查询流程。

调用示例
--------
从工程根目录运行：

    from current_IG_assembly_sweep.local_supplement import run_expected_distance

    result = run_expected_distance(
        seed=18, solid_count=4, budget=120, visualize=False
    )

返回值沿用 run_one() 的结果结构。assembled_count、completion、attempts 和
failures 分别记录装配件数、完成步数、试插次数和失败次数。
"""

import numpy as np
from scipy.spatial import cKDTree

if __package__:
    from . import current_IG_assembly_sweep_v3 as base
else:
    import current_IG_assembly_sweep_v3 as base


CONTACT_EPS = base.CONTACT_EPS
WIDTH, HEIGHT = base.WIDTH, base.HEIGHT
LOCAL_STEP_MM = .75
LOCAL_FIRST_RAY_BUDGET_MM = .5 * max(WIDTH, HEIGHT)
# 0.50 mm 是首个新接触的预测判据。实际退出点数按 0.25 mm 体素去重。
LOCAL_FIRST_FEATURE_MM = .50
LOCAL_EMPTY_SLIDE_MM = 9.
HOLE_DROP_MM = .2
LOCAL_HEADINGS = np.arange(0., 360., 22.5)
LOCAL_DIRECTIONS = np.c_[np.cos(np.deg2rad(LOCAL_HEADINGS)), np.sin(np.deg2rad(LOCAL_HEADINGS))]

def local_ray_target(start, direction, budget=LOCAL_FIRST_RAY_BUDGET_MM):
    """将首点滑动射线截到公开边界，保留原方向。"""
    bounds = np.where(direction > 0., [WIDTH - 1., HEIGHT - 1.], [1., 1.])
    boundary_distance = np.full(2, np.inf)
    np.divide(bounds - start, direction, out=boundary_distance, where=np.abs(direction) > 1.e-10)
    length = np.clip(boundary_distance.min(), 0., budget)
    return start + length * direction

def recover_tangent_contacts(a, b):
    """已确认相切但几何裁剪为空时，按空间容差恢复共同边界点。"""
    points = []
    for x, y in ((a, b), (b, a)):
        for i, j in x['edges']:
            segment = base.clip_segment(x['vertices'][i], x['vertices'][j], y, tolerance=0.,
                                   plane_padding=CONTACT_EPS)
            if segment:
                points.append((segment[0] + segment[1]) * .5)
    return base.voxel_unique(points, 1e-05, 100) if points else np.empty((0, 3))


def contacts_at_pose(scene, environment, command, pose):
    return base.contacts_at_pose(scene, environment, command, pose,
                                 recover_tangency=recover_tangent_contacts)

def candidate_worlds(command, start):
    """裁剪候选地图到滑动范围，并合并裁剪后相同的几何模型及其权重。"""
    moving_vertices = np.vstack([base.transform(part['vertices'], start)
                                 for part in base.probe_cells(command['kind'], command['female'])])
    lower = moving_vertices[:, :2].min(axis=0) - LOCAL_FIRST_RAY_BUDGET_MM
    upper = moving_vertices[:, :2].max(axis=0) + LOCAL_FIRST_RAY_BUDGET_MM
    groups = {}
    for model in command['local_maps']:
        items = []
        for item in model['items']:
            parts = [base.move_poly(part, item['pose']) for part in base.POLY_TEMPLATES[item['kind']]]
            if any(np.all(part['upper'][:2] >= lower) and np.all(part['lower'][:2] <= upper) for part in parts):
                items.append((item, parts))
        key = tuple(sorted((item['kind'], item['male'], *item['pose']) for item, _ in items))
        if key not in groups:
            groups[key] = [items, 0.]
        groups[key][1] += model['weight']
    # 先统计全部候选权重。搜索范围内没有候选物体的地图保留其未命中权重。
    total = sum(weight for _, weight in groups.values())
    for items, weight in groups.values():
        if not items or weight <= 0.:
            continue
        lo, hi = lower - 2., upper + 2.
        cells = [base.box_poly([max(0., lo[0]), max(0., lo[1]), -20.],
                              [min(WIDTH, hi[0]), min(HEIGHT, hi[1]), 0.])]
        for item, parts in items:
            if not item['male']:
                cells = base.subtract_shape(cells, parts)
        for item, parts in items:
            if item['male']:
                for part in parts:
                    clipped = base.clip_convex(part, np.array([0., 0., -1.]), 0.)
                    if clipped is not None:
                        cells.append(clipped)
        yield [item for item, _ in items], cells, weight / total


class LocalForecastComplete(Exception):
    """结束一次候选地图预测，携带首接触距离。空读时距离为空。"""


class LocalSceneObservation(base.Scene_observation):
    """复用原版接近和试插观测，替换探索时的局部搜索。"""

    def __init__(self, seed, solid_count, belief):
        super().__init__(seed, solid_count)
        self.belief = belief

    read_contacts = staticmethod(contacts_at_pose)

    def query(self, command):
        if 'retained_points' not in command:
            return super().query(command)
        # 只在探索分支借用上层地图。原版 query 完成接近后会调用本类的局部补采。
        observation, audit = super().query(dict(
            command, local_maps=self.belief.maps, rotate_contact=False,
            rotate_after_entry=command.get('rotate_contact', True),
        ))
        for key in ('local_first_feature', 'local_first_contact', 'local_position_decisions',
                    'local_position_distance_mm', 'plane_contact', 'hole_entry'):
            command[key] = observation[key]
        return observation, audit

    def choose_direction(self, sensor, pose, support, observation, retained, initial_command, audit,
                         separation_reference, budget, excluded):
        """在预测到接触的候选方向中最小化加权平均移距。"""
        directions = [(h, d) for h, d in zip(LOCAL_HEADINGS, LOCAL_DIRECTIONS) if h not in excluded]
        # 依次记录近距离命中权重、总命中权重、预期节省距离、有效预测权重。
        # 前两项用于诊断，实际选方向只比较预期节省距离。
        results = {heading: [0., 0., 0., 0.] for heading, _ in directions}
        max_trials = 3 * int(round(budget / LOCAL_STEP_MM)) + 1
        for items, cells, weight in candidate_worlds(sensor, pose):
            model = LocalSceneObservation.__new__(LocalSceneObservation)
            model.scene, model.environment = items, cells
            worlds = [[dict(cell, owner=index) for cell in cells] for index in range(len(items))]
            for heading, direction in directions:
                model.contact_search_history = self.contact_search_history[:-1]
                model.contact_search_serial = self.contact_search_serial - 1
                forecast = dict(
                    budget=budget, aim=local_ray_target(pose[:2] + support[:2], direction, budget),
                    contact_environments=worlds, separation_reference=separation_reference,
                    max_trials=max_trials,
                )
                trial = dict(initial_command, collect_sweep=False, retained_points=retained)
                sample = dict(points=observation['points'], executed_pose=pose.copy())
                try:
                    model._search_contacts(trial, sample, dict(audit), forecast=forecast)
                except LocalForecastComplete as outcome:
                    distance = outcome.args[0]
                except AssertionError:
                    continue
                # 命中时节省的距离为预算减去首接触移距。未命中按走满预算计，节省量为零。
                near, hit, saved, valid = results[heading]
                valid += weight
                if distance is not None:
                    near += weight * (distance <= LOCAL_STEP_MM + 1.e-8)
                    hit += weight
                    saved += weight * (budget - distance)
                results[heading] = [near, hit, saved, valid]
        eligible = [row for row in directions if results[row[0]][2] > 0.]
        if not eligible:
            return None
        # 期望移距等于预算减去预期节省距离，按后者排序可保留数值精度。
        heading, direction = min(eligible, key=lambda row: budget - results[row[0]][2])
        return heading, direction, results[heading]

    def _search_contacts(self, command, observation, audit, *, forecast=None):
        """直滑收集两个新点，点数不足时继续原版局部搜索。"""
        retained = np.asarray(command['retained_points'], float).reshape(-1, 3)
        retained_ids = set(map(tuple, np.floor(retained / 0.25).astype(np.int64)))
        desired = 2
        # 接近阶段新读到的触点也计入本轮累计点数。
        pieces = [observation['points']]
        identifiers = [observation.get('sweep_ids', np.empty(0, int))]
        micros = list(observation.get('micro_observations', []))
        initial_command = dict(command, target_samples=desired)
        initial_command.pop('retained_points', None)
        initial_command.pop('local_maps', None)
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
        moving_vertices = np.vstack([part['vertices'] for part in base.probe_cells(command['kind'], command['female'])])
        moved = moving_vertices.dot(base.rotation(previous_pose[3:]).T)
        support = moved[moved[:, 2] <= moved[:, 2].min() + 1e-6].mean(axis=0)
        board_level = -moved[:, 2].min()
        sensor = dict(initial_command, surface_slide=True)
        sensor['pose'] = previous_pose.copy()
        trials = backgrounds = checks = 0
        travel = horizontal = vertical = 0.0
        events = []
        last_feature = (np.mean(observation['points'][:, :2], axis=0)
                        if len(observation['points']) else target.copy())
        contact_z = previous_pose[2]
        planar_contact_z = min(contact_z, board_level)
        plane_contact = None
        hole_entry = None
        support_lost = False
        search_limit = None
        local_first_contact = None
        local_decisions = []
        scored_travel = 0.
        first_reference = cKDTree(retained) if forecast is None else None

        def record_first_point(points, source):
            nonlocal local_first_contact
            if first_reference is None or local_first_contact is not None or not len(points):
                return
            distances = first_reference.query(points)[0]
            if np.max(distances) >= LOCAL_FIRST_FEATURE_MM - 1.e-8:
                local_first_contact = dict(kind='feature', read=trials, distance_mm=float(travel),
                                           pose=previous_pose.tolist(), source=source)

        if forecast is None:
            record_first_point(np.vstack([observation['points'], *[x['points'] for x in micros]]), 'approach')

        def new_count():
            # 同一体素只计一个点，剔除进入本轮前已经掌握的体素。
            ids = set(map(tuple, np.floor(np.vstack(pieces) / 0.25).astype(np.int64)))
            return len(ids - retained_ids)

        def move_to(destination):
            """只执行连续认证的平移；不改变工具姿态或抬到高空。"""
            nonlocal previous_pose, checks, travel, horizontal, vertical
            start = previous_pose.copy()
            travel_limit = forecast['budget'] if forecast is not None else search_limit
            if travel_limit is not None:
                distance = np.linalg.norm(destination[:3] - start[:3])
                remaining = max(0., travel_limit - travel)
                if distance > remaining:
                    destination = start + (destination - start) * (remaining / distance)
            endpoint, fraction = base.certified_translation_prefix(sensor, start, destination, self.environment)
            checks += 1
            delta = endpoint[:3] - start[:3]
            travel += np.linalg.norm(delta)
            horizontal += np.linalg.norm(delta[:2])
            vertical += abs(delta[2])
            if np.linalg.norm(delta) > 1e-10:
                path.append(endpoint.copy())
                if command.get('collect_sweep'):
                    identifiers.append(base.swept_voxels(sensor, start, endpoint))
            previous_pose = endpoint.copy()
            return fraction

        def read_contact(event=None):
            """读取当前实际接触；孔口轮廓对应现有理想接触点传感器。"""
            nonlocal trials, backgrounds, last_feature
            if forecast is None:
                physical, points, penetration, residual = contacts_at_pose(
                    self.scene, self.environment, sensor, previous_pose)
            else:
                # [2026-12-10 新增] 预测只查询候选地图，用品质检查区分空读和模型无效。
                points, physical = [], []
                for world in forecast['contact_environments']:
                    observed, features, _, _ = contacts_at_pose(self.scene, world, sensor, previous_pose)
                    physical.extend(observed)
                    points.extend(features)
                physical = base.spread_points(physical)
                points = base.spread_points(points)
                reference = forecast['separation_reference']
                if np.any(reference.query(points)[0] >= LOCAL_FIRST_FEATURE_MM - 1.e-8):
                    raise LocalForecastComplete(float(travel))
                if travel >= forecast['budget'] - 1.e-8 or trials >= forecast['max_trials']:
                    raise LocalForecastComplete(None)
                penetration = residual = 0.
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
            record_first_point(points, 'slide')
            return physical, points

        def detect_hole(physical, points, rim_blocked):
            nonlocal hole_entry
            drop = float(max(0., planar_contact_z - previous_pose[2]))
            if hole_entry is None and (drop > HOLE_DROP_MM + CONTACT_EPS or rim_blocked):
                hole_entry = dict(
                    reason='drop' if drop > HOLE_DROP_MM + CONTACT_EPS else 'rim',
                    drop_mm=drop, first_contact_z_mm=float(contact_z), reference_z_mm=float(planar_contact_z),
                    pose=previous_pose.tolist(), horizontal_mm=float(horizontal), slide_read=trials,
                )
            if hole_entry is None or 'rotation_read' in hole_entry or not len(physical):
                return
            if not (command.get('rotate_after_entry') and command.get('collect_sweep')):
                return
            rotation = dict(points=points, executed_pose=previous_pose.copy(), sweep_ids=np.empty(0, int))
            profile = base.SWEEP_PROFILES[command.get('sweep_profile', 'balanced')]
            rotation, _ = self._explore_contact(sensor, rotation, audit, **profile)
            if 'rotation_path' not in rotation:
                return
            hole_entry['rotation_read'] = trials
            identifiers.append(rotation['sweep_ids'])
            pieces.append(rotation['points'])
            for sample in rotation.get('micro_observations', []):
                micros.append(dict(sample, command=dict(sensor, pose=sample['executed_pose'].copy())))
            for key in ('rotation_mode', 'rotation_path', 'rotation_checks', 'rotation_queries',
                        'rotation_radians', 'rotation_translation'):
                if key in rotation:
                    observation[key] = rotation[key]

        def approach_at(point, stop_on_feature=False, bounded_prefix=False, empty_limit=None):
            """固定当前姿态，以至多0.75mm切向步长平移，逐步检查接触变化。"""
            nonlocal support_lost, local_first_contact, plane_contact
            initial_novel = last_novel = new_count()
            last_hit_position = horizontal
            # 已探入孔内时只退回孔口高度，以免侧移撞壁；不做背景板上的反复抬起。
            if (forecast is not None or 'rotation_path' in observation) and previous_pose[2] < board_level - CONTACT_EPS:
                destination = previous_pose.copy()
                destination[2] = board_level
                fraction = move_to(destination)
                if search_limit is not None and fraction < 1.-1e-8:
                    return False
            origin = previous_pose.copy()
            destination = origin.copy()
            destination[:2] = np.asarray(point) - support[:2]
            distance = np.linalg.norm(destination[:2] - origin[:2])
            if forecast is None and distance <= CONTACT_EPS:
                return False
            count = max(1, int(np.ceil(distance / LOCAL_STEP_MM - (1.e-9 if bounded_prefix else 0.))))
            for index in range(1, count + 1):
                next_pose = previous_pose.copy()
                next_pose[:2] = origin[:2] + (destination[:2] - origin[:2]) * index / count
                before = travel
                direction = next_pose[:2] - previous_pose[:2]
                fraction = move_to(next_pose)
                blocked = fraction < 1. - 1.e-8
                # 已沿切向前进后才被截停，计为本轮的新阻挡；原地受限不计。
                new_obstruction = blocked and travel - before > CONTACT_EPS
                if new_obstruction and forecast is not None:
                    raise LocalForecastComplete(float(travel))
                physical, points = read_contact('obstacle' if blocked else None)
                if forecast is None:
                    if plane_contact is None:
                        plane_contact = dict(
                            landing_z_mm=float(contact_z), start_z_mm=float(origin[2]),
                            requested_xy_mm=float(np.linalg.norm(direction)),
                            executed_xy_mm=float(travel - before), slide_read=trials,
                        )
                    rim_blocked = blocked and np.any(points[:, 2] <= 0.)
                    detect_hole(physical, points, rim_blocked)
                if forecast is None and new_obstruction and local_first_contact is None:
                    local_first_contact = dict(kind='obstruction', read=trials, distance_mm=float(travel),
                                               pose=previous_pose.tolist(), source='slide',
                                               direction_xy=(direction / np.linalg.norm(direction)).tolist())
                # 实测首次累计到两点就结束该轮，避免继续下探或执行后续滑动。
                if forecast is None and len(physical) and new_count() >= desired:
                    break
                if not len(physical):
                    # 支撑丢失：以原固定姿态向下跟随至实际孔壁/孔底，检测凹孔。
                    if not support_lost:
                        follow = previous_pose.copy()
                        follow[2] = min(command['pose'][2], board_level - 1.0)
                        before = previous_pose[2]
                        move_to(follow)
                        physical, points = read_contact('support_loss')
                        if previous_pose[2] < before - CONTACT_EPS:
                            events[-1]['drop'] = float(before - previous_pose[2])
                        if forecast is None:
                            detect_hole(physical, points, False)
                    support_lost = True
                elif previous_pose[2] > board_level + CONTACT_EPS and fraction >= 1. - 1e-8:
                    # 从凸体顶面离开时向下顺应，直到重新接触背景板或下一表面。
                    follow = previous_pose.copy()
                    follow[2] = board_level
                    move_to(follow)
                    read_contact()
                    support_lost = False
                else:
                    support_lost = False
                current_novel = new_count()
                if current_novel >= desired or (stop_on_feature and current_novel > initial_novel):
                    break
                if empty_limit is not None:
                    if current_novel > last_novel:
                        last_novel, last_hit_position = current_novel, horizontal
                    elif horizontal - last_hit_position >= empty_limit - 1.e-8:
                        break
                if fraction < 1. - 1e-8:
                    break  # 遇凸体立即停止；后续目标改变切向方向，不能穿过去。
                if bounded_prefix and travel >= search_limit - 1.e-8:
                    break
                if ((forecast is not None or 'rotation_path' in observation)
                        and previous_pose[2] < board_level - CONTACT_EPS):
                    destination_up = previous_pose.copy()
                    destination_up[2] = board_level
                    move_to(destination_up)
            return new_count() > initial_novel

        if forecast is not None:
            search_limit = forecast['budget']
            approach_at(forecast['aim'], bounded_prefix=True)
            raise LocalForecastComplete(None)

        rejected = set()
        if command.get('local_maps'):
            search_limit = LOCAL_FIRST_RAY_BUDGET_MM
            while ((plane_contact is None or new_count() < desired) and len(local_decisions) < 3
                   and search_limit - travel >= LOCAL_STEP_MM
                   and abs(previous_pose[2] - board_level) <= 4. * CONTACT_EPS):
                budget = min(search_limit - travel, LOCAL_EMPTY_SLIDE_MM)
                known_points = np.vstack([retained, *pieces])
                selected = self.choose_direction(
                    dict(sensor, local_maps=command['local_maps']), previous_pose, support,
                    dict(points=np.empty((0, 3))), known_points, initial_command, audit,
                    cKDTree(known_points), budget, rejected,
                )
                if selected is None:
                    break
                heading, direction, prediction = selected
                rejected.update((heading, (heading + 180.) % 360.))
                start = previous_pose[:2] + support[:2]
                point = local_ray_target(start, direction, budget)
                first_pose = previous_pose.copy()
                first_pose[:2] += direction * min(LOCAL_STEP_MM, np.linalg.norm(point - start))
                target_pose = previous_pose.copy()
                target_pose[:2] = point - support[:2]
                before, reads, previous_count = travel, trials, new_count()
                approach_at(point, bounded_prefix=True, empty_limit=LOCAL_EMPTY_SLIDE_MM)
                gained = new_count() - previous_count
                local_decisions.append(dict(
                    heading=float(heading), score=prediction[2], nominal_mm=budget,
                    predicted_contact=prediction[1], expected_distance=budget - prediction[2],
                    predicted_near=prediction[0],
                    first_pose=first_pose.tolist(), target_pose=target_pose.tolist(),
                    continuous_ray=dict(distance_mm=float(travel - before), reads=trials - reads,
                                        outcome='new_contact' if gained else 'no_contact', new_voxels=gained,
                                        exit='target_reached' if new_count() >= desired else 'replan'),
                ))
            search_limit = None
            scored_travel = float(travel)

        # 网格和特征邻域候选统一按到下一个新点的期望移距评分。
        if plane_contact is None or new_count() < desired:
            gx, gy = np.meshgrid(np.arange(2., WIDTH, 2.), np.arange(2., HEIGHT, 2.), indexing='ij')
            grid = np.c_[gx.ravel(), gy.ravel()]
            grid_tried = np.zeros(len(grid), dtype=bool)
            blocked_targets = []
            for _ in range(len(grid)):
                if plane_contact is not None and new_count() >= desired:
                    break
                start = previous_pose[:2] + support[:2]
                history = cKDTree(self.contact_search_history)
                current_trace = cKDTree(trial_targets)
                recent = current_trace.query(grid)[0]
                candidates = np.flatnonzero(~grid_tried & (recent >= .3))
                if not len(candidates):
                    break
                distance = np.linalg.norm(grid[candidates] - start, axis=1)
                candidates = candidates[np.argsort(distance, kind='stable')[:32]]
                endpoints = grid[candidates]
                if len(observation['points']) or new_count():
                    nearby = last_feature + np.array([.7, 1.4, 2.4])[:, None, None] * LOCAL_DIRECTIONS
                    nearby = np.clip(nearby.reshape(-1, 2), [1., 1.], [WIDTH-1., HEIGHT-1.])
                    nearby = nearby[current_trace.query(nearby)[0] >= .3]
                    if blocked_targets:
                        nearby = nearby[cKDTree(blocked_targets).query(nearby)[0] >= .3]
                    endpoints = np.vstack((endpoints, nearby))
                delta = endpoints - start
                distance = np.linalg.norm(delta, axis=1)
                length = np.minimum(distance, LOCAL_EMPTY_SLIDE_MM)
                steps = int(np.ceil(LOCAL_EMPTY_SLIDE_MM / LOCAL_STEP_MM))
                stations = np.minimum(length[:, None], LOCAL_STEP_MM * np.arange(1, steps + 1))
                probes = start + delta[:, None] * (stations / np.maximum(distance[:, None], 1.e-8))[:, :, None]
                novelty = history.query(probes.reshape(-1, 2))[0].reshape(stations.shape)
                novelty = np.clip(novelty / 2., 0., 1.)
                segment = np.diff(stations, axis=1, prepend=0.)
                survival = np.exp(-np.cumsum(segment * novelty / 3., axis=1))
                expected = np.sum(segment * np.c_[np.ones(len(length)), survival[:, :-1]], axis=1)
                expected += 3. * LOCAL_EMPTY_SLIDE_MM * survival[:, -1]
                expected[distance < .3] = np.inf
                best = int(np.argmin(expected))
                if not np.isfinite(expected[best]):
                    break
                if best < len(candidates):
                    grid_tried[candidates[best]] = True
                before, previous_count = travel, new_count()
                approach_at(probes[best, -1], stop_on_feature=True, empty_limit=LOCAL_EMPTY_SLIDE_MM)
                if travel - before < .3 and new_count() == previous_count:
                    blocked_targets.append(endpoints[best].copy())
        count = new_count()
        if count < desired:
            raise RuntimeError('Surface contact search exhausted the public plane without two novel feature points')
        observation['points'] = base.voxel_unique(np.vstack(pieces), 0.25, 10000)
        observation['local_first_contact'] = local_first_contact
        observation['plane_contact'] = plane_contact
        observation['hole_entry'] = hole_entry
        observation['executed_pose'] = previous_pose
        command['pose'][3:] = previous_pose[3:]
        observation['sweep_ids'] = np.unique(np.concatenate(identifiers))
        observation['micro_observations'] = micros
        observation['local_first_feature'] = None
        observation['local_position_decisions'] = local_decisions
        observation['local_position_distance_mm'] = scored_travel
        observation['search_path'] = np.asarray(path)
        observation['slide_path'] = observation['search_path']
        observation['slide_events'] = events
        observation['slide_distance'] = float(horizontal)
        observation['slide_vertical_distance'] = float(vertical)
        observation['slide_checks'] = checks
        observation['slide_pivots'] = int('rotation_path' in observation)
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


# [2026-12-11 新增] 期望距离评分与两点退出的调用入口。
def run_expected_distance(seed, **options):
    """运行期望距离最小的补采，累计采到两个新点即停。"""
    return base.run_one(seed, scene_factory=LocalSceneObservation, **options)
