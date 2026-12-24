"""仿真侧接触控制。逐次加载、测三维合力，停机后才公布接触点和平均力。"""

import numpy as np

if __package__:
    from . import current_IG_assembly_sweep_v5 as base
    from .contact_mechanics_v6 import DEFAULT, ContactEpisode
    from .local_supplement_v5 import LOCAL_DIRECTIONS, LOCAL_HEADINGS, LOCAL_STEP_MM, local_ray_target
    from .local_supplement_v6 import SupportSearch
else:
    import current_IG_assembly_sweep_v5 as base
    from contact_mechanics_v6 import DEFAULT, ContactEpisode
    from local_supplement_v5 import LOCAL_DIRECTIONS, LOCAL_HEADINGS, LOCAL_STEP_MM, local_ray_target
    from local_supplement_v6 import SupportSearch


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

    def __init__(self, seed, solid_count, belief, noise_deg=0., dropout=0., params=DEFAULT):
        super().__init__(seed, solid_count, belief)
        self.sensor = WallReaction(self.environment['tree'][0], seed, noise_deg, dropout)
        self.params = params
        self._events = []
        self._measurements = {}
        self._on_plane = False

    def query(self, command):
        self._events = []
        self._measurements = {}
        self._on_plane = False
        observation, audit = super().query(command)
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
        matrix = base.rotation(pose[3:])
        vertices = base.CAD_TARGETS[command['kind']]['mesh']['vertices']
        lowest = float(np.min(vertices @ matrix[2]) + pose[2])
        self._on_plane = abs(lowest) <= 4. * base.CONTACT_EPS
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
                if point[2] < -base.CONTACT_EPS:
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
        physical, points, _, _ = base.contacts_at_pose(self.scene, self.environment, command, start)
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
        endpoint, fraction = base.certified_translation_prefix(command, start, goal, self.environment)
        if drive[2] < 0. and fraction < 1.:
            vertices = base.CAD_TARGETS[command['kind']]['mesh']['vertices']
            board_level = -np.min(vertices @ base.rotation(endpoint[3:])[2])
            if start[2] >= board_level and 0. < board_level - endpoint[2] <= 4. * base.CONTACT_EPS:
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
        endpoint, fraction = base.certified_translation_prefix(command, start, goal, self.environment)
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
            vertices = base.CAD_TARGETS[command['kind']]['mesh']['vertices']
            lift = endpoint.copy()
            lift[2] = -np.min(vertices @ base.rotation(endpoint[3:])[2])
            if endpoint[2] < lift[2] - base.CONTACT_EPS:
                _, escape = base.certified_translation_prefix(command, endpoint, lift, self.environment)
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
            vertices = base.CAD_TARGETS[command['kind']]['mesh']['vertices']
            lowest = np.min(vertices @ base.rotation(pose[3:])[2]) + pose[2]
            self._on_plane = bool(len(physical)) and abs(lowest) <= 4. * base.CONTACT_EPS
            return np.empty((0, 3))
        return self._press(command, pose, physical, points, residual, phase, glide)

    def _query_scene(self, command):
        observation, audit = super()._query_scene(command)
        pose = observation['executed_pose']
        vertices = base.CAD_TARGETS[command['kind']]['mesh']['vertices']
        board_level = -np.min(vertices @ base.rotation(pose[3:])[2])
        if (np.array_equal(audit['start_pose'][:2], pose[:2]) and audit['start_pose'][2] >= board_level
                and 0. < board_level - pose[2] <= 4. * base.CONTACT_EPS):
            pose[2] = board_level
            audit['first_fraction'] = (audit['start_pose'][2] - pose[2]) / (audit['start_pose'][2] - command['pose'][2])
        physical, points, depth, residual = base.contacts_at_pose(self.scene, self.environment, command, pose)
        drive = command['pose'][:3] - pose[:3]
        phase = 'assembly' if 'retained_points' not in command else 'approach'
        observation['points'] = self._press(command, pose, physical, points, drive, phase)
        observation['blocked'] = bool(self._events)
        return observation, audit

    def _explore_contact(self, command, observation, audit, angle_degrees=16., branches=4, release=.35):
        """沿用认证偏转轨迹。卸载转动，分支终点沿原接近轴再加载，剔除未越限的几何点。"""
        initial = observation['points']
        on_plane = self._on_plane
        result, audit = super()._explore_contact(command, observation, audit, angle_degrees, branches, release)
        samples = result['micro_observations']
        pieces = [initial]
        for end, stopped in zip(samples[::2], samples[1::2]):
            end['points'] = np.empty((0, 3))
            pose = stopped['executed_pose']
            direction = np.array(command.get('approach', [0., 0., 1.]), float)
            direction /= np.linalg.norm(direction)
            drive = end['executed_pose'][:3] - max(.6, 3. * release) * direction - pose[:3]
            physical, points, depth, residual = base.contacts_at_pose(self.scene, self.environment, command, pose)
            stopped['points'] = self._press(command, pose, physical, points, drive, 'pivot')
            pieces.append(stopped['points'])
        self._on_plane = on_plane
        result['points'] = base.voxel_unique(np.vstack(pieces), .03, 3 + 6 * branches)
        return result, audit

    def _search_contacts(self, command, observation, audit, *, forecast=None):
        if forecast is None and 'prediction' in command and not command.get('local_maps'):
            posterior = self.belief.posteriors[command['manifold_cell']]
            pose = posterior.map_pose
            estimate = dict(kind=posterior.map_kind, pose=np.r_[pose[:2], 0., 0., 0., pose[2]])
            command = dict(command, local_maps=[dict(items=[estimate], weight=1.)])
        return super()._search_contacts(command, observation, audit, forecast=forecast)

    def choose_direction(self, sensor, pose, support, observation, retained, initial_command, audit,
                         separation_reference, budget, excluded):
        """流形引导的局部落点在板面被挡时，在原 16 条短滑射线内重新求期望移距。"""
        if 'prediction' in sensor:
            posterior = self.belief.posteriors[sensor['manifold_cell']]
            start = pose[:2] + support[:2]
            steps = np.arange(LOCAL_STEP_MM, budget + 1.e-8, LOCAL_STEP_MM)
            endpoints = np.array([local_ray_target(start, direction, budget) for direction in LOCAL_DIRECTIONS])
            limits = np.linalg.norm(endpoints - start, axis=1)
            distances = np.minimum(steps[None], limits[:, None])
            paths = start + distances[:, :, None] * LOCAL_DIRECTIONS[:, None]
            novel = np.ones_like(distances, bool)
            if len(retained):
                from scipy.spatial import cKDTree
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
