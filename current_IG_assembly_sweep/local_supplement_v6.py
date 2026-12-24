"""v6 贴板补采。运动接受摩擦约束，只有越过合力阈值的读数可以进入地图。"""

import numpy as np
from scipy.spatial import cKDTree

if __package__:
    from . import current_IG_assembly_sweep_v5 as base
    from .local_supplement_v5 import (CONTACT_EPS, HOLE_DROP_MM, LOCAL_DIRECTIONS, LOCAL_EMPTY_SLIDE_MM,
                                      LOCAL_FIRST_FEATURE_MM, LOCAL_STEP_MM, LocalForecastComplete,
                                      LocalSceneObservation, first_ray_budget, local_ray_target)
else:
    import current_IG_assembly_sweep_v5 as base
    from local_supplement_v5 import (CONTACT_EPS, HOLE_DROP_MM, LOCAL_DIRECTIONS, LOCAL_EMPTY_SLIDE_MM,
                                     LOCAL_FIRST_FEATURE_MM, LOCAL_STEP_MM, LocalForecastComplete,
                                     LocalSceneObservation, first_ray_budget, local_ray_target)


class SupportSearch(LocalSceneObservation):
    def _search_contacts(self, command, observation, audit, *, forecast=None):
        """直滑收集两个新点，点数不足时继续原版局部搜索。"""
        retained = np.asarray(command['retained_points'], float).reshape(-1, 3)
        retained_ids = set(map(tuple, np.floor(retained / 0.25).astype(np.int64)))
        desired = 2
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
        motion = None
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
        releases = []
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
            record_first_point(np.vstack([observation['points'], *[sample['points'] for sample in micros]]), 'approach')
        def new_count():
            ids = set(map(tuple, np.floor(np.vstack(pieces) / 0.25).astype(np.int64)))
            return len(ids - retained_ids)
        def move_to(destination):
            """只执行连续认证的平移；不改变工具姿态或抬到高空。"""
            nonlocal previous_pose, checks, travel, horizontal, vertical, motion
            start = previous_pose.copy()
            travel_limit = forecast['budget'] if forecast is not None else search_limit
            if travel_limit is not None:
                distance = np.linalg.norm(destination[:3] - start[:3])
                remaining = max(0., travel_limit - travel)
                if distance > remaining:
                    destination = start + (destination - start) * (remaining / distance)
            corner = None
            if forecast is None:
                endpoint, fraction, motion, corner = self._controlled_translation(sensor, start, destination)
            else:
                endpoint, fraction = base.certified_translation_prefix(sensor, start, destination, self.environment)
            checks += 1
            if corner is not None:
                checks += 1
                segment = corner[:3] - start[:3]
                travel += np.linalg.norm(segment)
                horizontal += np.linalg.norm(segment[:2])
                if np.linalg.norm(segment) > 1.e-10:
                    path.append(corner.copy())
                    if command.get('collect_sweep'):
                        identifiers.append(base.swept_voxels(sensor, start, corner))
                start = corner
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
            """几何支撑供底层控制使用，只有停机事件可发布孔缘特征。"""
            nonlocal trials, backgrounds, last_feature
            physical, points, penetration, residual = self.read_contacts(
                self.scene, self.environment, sensor, previous_pose)
            if forecast is None:
                points = self._read_motion(sensor, previous_pose, physical, points, motion)
            else:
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
            if hole_entry is None or 'rotation_read' in hole_entry or not len(points):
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
                if forecast is None and len(physical) and new_count() >= desired:
                    break
                if not len(physical):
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
                    break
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
        if command.get('local_maps') and new_count() < desired:
            search_limit = first_ray_budget()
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
        if new_count() < desired:
            gx, gy = np.meshgrid(np.arange(2., base.WIDTH, 2.), np.arange(2., base.HEIGHT, 2.), indexing='ij')
            grid = np.c_[gx.ravel(), gy.ravel()]
            grid_tried = np.zeros(len(grid), dtype=bool)
            blocked_targets = []
            stalled = 0
            for _ in range(len(grid)):
                if new_count() >= desired:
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
                    nearby = np.clip(nearby.reshape(-1, 2), [1., 1.], [base.WIDTH - 1., base.HEIGHT - 1.])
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
                stalled = stalled + 1 if travel - before < 1.e-6 and new_count() == previous_count else 0
                if stalled >= 8 and previous_pose[2] < board_level - CONTACT_EPS:
                    destination = previous_pose.copy()
                    destination[2] = board_level
                    start_height = previous_pose[2]
                    fraction = move_to(destination)
                    if fraction < 1. - 1.e-8:
                        raise RuntimeError('工具受阻后未能沿接近轴安全退回支撑高度')
                    releases.append(float(previous_pose[2] - start_height))
                    read_contact('support_release')
                    stalled = 0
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
        observation['support_releases'] = releases
        observation['new_contact_voxels'] = count
        observation['physical_readouts'] = 1 + int(observation.get('rotation_queries', 0)) + trials
        audit['contact_search_queries'] = trials
        audit['new_contact_voxels'] = count
        return observation, audit
