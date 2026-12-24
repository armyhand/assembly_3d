"""v6 九工位 STL 触觉装配。引入力向约束的孔缘流形，复用 v5 执行器和装配判据。"""

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from . import current_IG_assembly_sweep_v5 as base, manifold_v6 as manifold
    from .haptic_sensor_v6 import HapticScene
    from .stl_views_v5 import write_previews
else:
    import current_IG_assembly_sweep_v5 as base
    import manifold_v6 as manifold
    from haptic_sensor_v6 import HapticScene
    from stl_views_v5 import write_previews


ROOT = Path(__file__).resolve().parent
DEFAULT_PEG = ROOT / 'v6_inputs' / 'peg.stl'
DEFAULT_BOARD = ROOT / 'v6_inputs' / 'peg_board.stl'
DEFAULT_OUTPUT = ROOT / 'v6_实验结果'
METHOD = 'information_gain_assembly_sweep'


def ensure_scene():
    if base.CAD_SCENE is None:
        targets, _, board = base.load_geometry(DEFAULT_PEG, DEFAULT_BOARD)
        base.configure_cad_scene(targets, board)


def cell_bounds(cell):
    horizontal = np.r_[0., base.CAD_PARTITIONS[0], base.CAD_BOARD['width']]
    vertical = np.r_[0., base.CAD_PARTITIONS[1], base.CAD_BOARD['height']]
    column, row = cell % 3, 2 - cell // 3
    return np.array([[horizontal[column], vertical[row]], [horizontal[column + 1], vertical[row + 1]]])


class Belief(base.Belief):
    """装配仍使用 v5 的实测配准。预测点始终单独保管，不写入接触或自由空间。"""

    def __init__(self, use_force=True):
        ensure_scene()
        super().__init__()
        self.use_force = use_force
        self.profiles = tuple(manifold.Profile(template) for template in base.CAD_TARGETS)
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
        result = super().update(observation)
        keys = np.floor(self.points / .25).astype(np.int64)
        readings = [self.readings[tuple(key)] for key in keys]
        self.forces = np.asarray([value[0] for value in readings]).reshape(-1, 2)
        self.forces_N = np.asarray([value[1] for value in readings]).reshape(-1, 3)
        self.widths = np.asarray([value[2] for value in readings])
        self._infer_contacts()
        return result

    def _infer_contacts(self):
        locked = {int(base.station_cells(item['pose'][None])[0]) for item in self.completed.values()}
        tracks = {int(base.station_cells(self.points[track['indices'][:1]])[0]): track
                  for track in self.tracks}
        for group in self.groups(self.points):
            points = self.points[group]
            cell = int(base.station_cells(points[:1])[0])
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


class Policy(base.Policy):
    """替换局部探索位姿生成，保留 v5 全局覆盖、效用仲裁与试装反馈。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.tip_cache = {}

    def _tip_frame(self, tilt):
        """在工具局部偏航中选取最低点附近截面最窄的支点，避免长棱提前触板。"""
        key = (self.current_kind, tilt)
        if key not in self.tip_cache:
            mesh = base.CAD_TARGETS[self.current_kind]['mesh']
            best_width = np.inf
            for angle in np.linspace(0., 2. * np.pi, 72, endpoint=False):
                matrix = base.rotation([0., tilt, 0.]) @ base.rotation([0., 0., angle])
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
                     if int(base.station_cells(item['pose'][None])[0]) == cell]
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
        point = np.clip(raw, 1., [base.WIDTH - 1., base.HEIGHT - 1.])
        yaw = np.arctan2(-normal[1], -normal[0]) + azimuth_offset
        local, tip = self._tip_frame(tilt)
        alignment = base.rotation([0., 0., yaw])
        matrix, support = alignment @ local, alignment @ tip
        pose = np.r_[point - support[:2], -12., Rotation.from_matrix(matrix).as_rotvec()]
        return dict(kind=self.current_kind, female=False, pose=pose, approach=np.array([0., 0., 1.]),
                    target_xy=point, held_kind=self.current_kind)

    def _swept_exploration_candidate(self):
        posteriors = self.belief.posteriors
        if not posteriors:
            return super()._swept_exploration_candidate()
        priority, cell = max((self._priority(key, value), key) for key, value in posteriors.items())
        posterior = posteriors[cell]
        proposals = posterior.candidates(18, bool(np.any(posterior.forces)))
        if not proposals:
            return super()._swept_exploration_candidate()
        best = None
        for proposal in proposals:
            for tilt, offset in ((.3, 0.), (.6, -.12), (.9, .12)):
                command = self._rim_command(proposal, tilt, offset)
                metrics = self.sweep_metrics(command)
                original = (metrics['contact_mi'] + .1 * metrics['pose_gain'] +
                            base.SWEEP_INFO_WEIGHT * metrics['sweep_ig'])
                score = proposal['gain'] + .35 * (-np.expm1(-original))
                if best is None or score > best[0]:
                    best = score, command, proposal, metrics
        score, command, proposal, metrics = best
        command.update(manifold_cell=cell, prediction=proposal, posterior=posterior.as_record())
        record = dict(score=score, coverage=False, priority=priority,
                      template_uncertainty=posterior.entropy / np.log(len(posterior.profiles) * manifold.MAX_MODES),
                      held_template_mass=float(posterior.masses[self.current_kind]),
                      candidate_count=len(proposals), **metrics)
        return command, record


def run_one(seed, solid_count=0, budget=800, progress=False, progress_every=10, visualize=True,
            use_force=True, noise_deg=0., dropout=0., scene_factory=None):
    """与 v5 同口径的单场闭环。可传入含 points 和 force_xy 的传感器工厂。"""
    if solid_count or budget < 1:
        raise ValueError('九工位纯孔板要求 solid_count=0，预算必须为正')
    belief = Belief(use_force)
    if scene_factory is None:
        scene_obs = HapticScene(seed, solid_count, belief, noise_deg, dropout)
    else:
        scene_obs = scene_factory(seed, solid_count, belief)
    scene = scene_obs.scene
    inventory = {kind: False for kind in range(len(base.CAD_TARGETS))}
    policy = Policy(METHOD, seed, belief, start_kind=1, inventory=inventory)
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
    figure = (base._live_frame(scene, belief, None, seed, 0, risk[-1], located[-1])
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
            success = base.execute_assembly(scene, command)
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
        evaluation = base.evaluate(belief, scene)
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
                base._live_frame(scene, belief, command, seed, step + 1, risk[-1], located[-1], figure)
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
    _, peg, board = base.geometry(args)
    start = time.perf_counter()
    row = run_one(seed, budget=args.budget, progress=args.progress, visualize=not args.no_display,
                  use_force=not args.no_force, noise_deg=args.force_noise_deg, dropout=args.force_dropout)
    policy = row.pop('policy')
    row.update(duration_seconds=time.perf_counter() - start, scene_width=base.WIDTH, scene_height=base.HEIGHT,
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
    parser.add_argument('--peg-path', type=Path, default=DEFAULT_PEG)
    parser.add_argument('--board-path', type=Path, default=DEFAULT_BOARD)
    parser.add_argument('--scene-width', type=float)
    parser.add_argument('--scene-height', type=float)
    parser.add_argument('--preview-only', action='store_true', help='只生成 STL 几何审核图')
    parser.add_argument('--study', action='store_true', help='同时复跑 v5、几何消融、力向扰动和固定触点回放')
    parser.add_argument('--no-display', action='store_true', help='无实时窗口，批量运行')
    parser.add_argument('--progress', action='store_true', default=True)
    parser.add_argument('--no-force', action='store_true', help='只用几何观测与二值命中预测的流形消融')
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


def batch(args):
    seeds = range(args.seed_start, args.seed_start + args.seeds)
    if args.workers == 1:
        rows = [run_seed(seed, args) for seed in seeds]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            jobs = [executor.submit(run_seed, seed, args) for seed in seeds]
            rows = [job.result() for job in jobs]
    for row in rows:
        print('seed={seed} 装配={assembled_count}/9 全定位={first} 全装配={completion} '
              '探索={exploration_steps} 试装={attempts} 失败={failures} '
              '平移={contact_search_translation:.1f} mm 触觉读数={physical_readouts}'.format(**row))
    print('完成 {}/{} 场，平均全定位 {:.1f} 步，全装配 {:.1f} 步（未完成按预算截断）'.format(
        sum(row['assembly_complete'] for row in rows), len(rows),
        np.mean([row['first'] or args.budget for row in rows]),
        np.mean([row['completion'] or args.budget for row in rows])))
    return rows


def main(argv=None):
    args = arguments(argv)
    targets, peg, board = base.geometry(args)
    if args.preview_only:
        for path in write_previews(targets, peg, board, args.output):
            print(path)
        return

    print('=== current_IG_assembly_sweep_v6 ===', flush=True)
    rows = batch(args)

    if not args.no_display:
        import matplotlib.pyplot as plt
        plt.show(block=True)


if __name__ == '__main__':
    main()
