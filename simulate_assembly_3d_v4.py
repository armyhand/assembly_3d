# -*- coding: utf-8 -*-
"""V4: controlled IG_assembly exploration and fitting experiments; v3 stays read-only."""
import os

for thread_key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[thread_key] = '1'

import argparse
import gzip
import hashlib
import json
import pickle
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

import simulate_assembly_3d_v3 as v3

base = v3.base
ROOT = Path(__file__).resolve().parent
TASK_METHODS = ('information_gain_assembly', 'information_gain_assembly_sweep')
DEFAULTS = dict(radius=7., radial_scale=1.25, candidates=18, grid=4.,
                novelty=.5, adaptive=False, refit=False, predictor=False,
                orientations=False, stall=48, memory=120, revisit=.04)
PROFILES = {
    'baseline': dict(DEFAULTS),
    'range': dict(DEFAULTS, radius=10., radial_scale=1.6, candidates=24,
                  grid=3., orientations=True),
    'dense': dict(DEFAULTS, radius=6., radial_scale=1.25, candidates=24,
                  grid=2., novelty=.9, orientations=True),
    'adaptive': dict(DEFAULTS, radius=9., radial_scale=1.5, grid=3.,
                     orientations=True, adaptive=True, revisit=.3),
    'refit': dict(DEFAULTS, refit=True),
    'combined': dict(DEFAULTS, radius=9., radial_scale=1.5, grid=3.,
                     orientations=True, adaptive=True, revisit=.3,
                     refit=True, predictor=True),
}
SELECTED_PROFILE = 'refit'
ORIGINAL_BELIEF = v3.AssemblyBelief
ORIGINAL_POLICY = v3.AssemblyPolicy


class ImprovedBelief(ORIGINAL_BELIEF):
    def __init__(self):
        super().__init__()
        self.config = dict(DEFAULTS)
        self.current_kind = 1
        self.restart_steps = {}
        self.refit_count = 0
        self.refit_changes = 0

    def candidate_merit(self, candidate, male):
        hypothesis = dict(candidate, male=male)
        contradictions = sum(
            not success and command['kind'] == candidate['kind'] and
            v3.spiral_hit(command, hypothesis, command.get('spiral_path')) is not None
            for command, success in self.feedback[-32:])
        return candidate['score'] + 4.*contradictions

    def recover_candidates(self):
        if not self.config['refit'] or self.current_kind is None:
            return
        kind = self.current_kind
        if kind in self.completed:
            return
        for track in self.previous:
            points = self.points[track['indices']]
            male = bool(np.max(points[:, 2]) > 1e-5)
            old = track['candidates'][kind]
            key = (kind, tuple(np.round(track['center'][:2]/6.).astype(int)))
            last = self.restart_steps.get(key, 0)
            if len(points) < 8 or self.steps-last < 48:
                continue
            self.restart_steps[key] = self.steps
            self.refit_count += 1
            nearby = np.linalg.norm(self.empty[:, :2]-track['center'][:2], axis=1) < 13.
            halfspace = self.empty[:, 2] > 1e-4 if male else self.empty[:, 2] < -1e-4
            empty = self.empty[nearby & halfspace]
            fitter = self.fit_free if self.sweep_enabled else v3._FIT_CANDIDATE
            fresh = fitter(points, kind, nfev=100, empty=empty, male=male)
            candidates = [old, fresh]
            phase = (self.refit_count-1) % 4
            for offset in range(4):
                start = old['pose'].copy()
                angle = (phase*4+offset)*2.399963
                start[:2] += 2.*np.array([np.cos(angle), np.sin(angle)])
                start[2] += [-2., 2., -1., 1.][offset]
                perturb = Rotation.from_rotvec([.45*np.cos(angle), .45*np.sin(angle),
                                                (offset-1.5)*.4])
                start[3:] = (perturb*Rotation.from_rotvec(start[3:])).as_rotvec()
                candidates.append(fitter(points, kind, start, 100, empty, male))
            best = min(candidates, key=lambda item: self.candidate_merit(item, male))
            if best is not old:
                best.update(points=len(points), restart_count=len(points))
                track['candidates'][kind] = best
                track['empty_count'] = -1
                self.refit_changes += 1

    def update(self, observation):
        self.recover_candidates()
        return super().update(observation)


class ImprovedPolicy(ORIGINAL_POLICY):
    def __init__(self, method, seed, belief, start_kind=1, inventory=None):
        super().__init__(method, seed, belief, start_kind, inventory)
        self.profile = os.environ.get('ASSEMBLY_V4_PROFILE', SELECTED_PROFILE)
        self.config = dict(PROFILES[self.profile]) if method in TASK_METHODS else dict(DEFAULTS)
        belief.config = self.config
        self.signature = None
        self.last_progress = 0
        self.stage_start = 0
        self.stage_kind = self.current_kind
        self.local_counts = {}
        self.global_actions = 0
        self.recovery_actions = 0
        spacing = self.config['grid']
        grid_x, grid_y = np.meshgrid(np.arange(2., 120., spacing),
                                     np.arange(2., 80., spacing), indexing='ij')
        self.search_grid = np.c_[grid_x.ravel(), grid_y.ravel()]

    def next(self, step):
        self.belief.current_kind = self.current_kind
        counts = dict(self.local_counts)
        global_actions, recovery_actions = self.global_actions, self.recovery_actions
        command = super().next(step)
        if command['mode'] == 'assembly':
            self.local_counts = counts
            self.global_actions, self.recovery_actions = global_actions, recovery_actions
        return command

    def contact_information(self, command):
        if not self.belief.maps:
            return 0., 0., 0.
        tool = base.transform(base.probe_samples(command['kind'], command['female']), command['pose'])
        heights = np.linspace(70., 0., 36)
        cloud = (tool[None, :, :]+heights[:, None, None]*[0., 0., 1.]).reshape(-1, 3)
        weights, codes, gains = [], [], []
        rng = np.random.RandomState(117)
        for candidate_map in self.belief.maps[:3]:
            nearby = [entry for entry in candidate_map['items']
                      if np.linalg.norm(entry['pose'][:2]-command['pose'][:2]) < 23.]
            for draw in range(2):
                items = []
                for entry in nearby:
                    pose = entry['pose'].copy()
                    if draw:
                        deviation = np.minimum(np.sqrt(np.maximum(np.diag(entry['covariance']), 0.)),
                                               [1.5, 1.5, 1.5, .2, .2, .2])
                        pose += rng.normal(size=6)*deviation
                    items.append((entry, pose))

                def material(samples):
                    values = samples[:, 2].copy()
                    for entry, pose in items:
                        signed = base.field(samples, entry['kind'], pose)
                        values = (np.minimum(values, np.maximum(signed, -samples[:, 2]))
                                  if entry['male'] else np.maximum(values, -signed))
                    return values

                occupied = (material(cloud).reshape(len(heights), len(tool)) <= 0.).any(axis=1)
                stages = np.flatnonzero(occupied)
                weight = candidate_map['weight']*.5
                weights.append(weight)
                if not len(stages):
                    codes.append((-999, 0))
                    continue
                stage = int(stages[0])
                low, high = heights[stage], heights[max(stage-1, 0)]
                for unused in range(7):
                    middle = (low+high)*.5
                    if material(tool+[0., 0., middle]).min() <= 0.:
                        low = middle
                    else:
                        high = middle
                stopped = tool+[0., 0., high]
                hit = stopped[np.argsort(np.abs(material(stopped)))[:3]]
                feature = False
                for entry, pose in items:
                    reachable = hit[np.abs(base.field(hit, entry['kind'], pose)) < .25]
                    if not len(reachable):
                        continue
                    feature = True
                    if draw or entry.get('assembled'):
                        continue
                    jacobian = []
                    for axis in range(6):
                        delta = np.eye(6)[axis]*(.005 if axis < 3 else .001)
                        jacobian.append((base.field(reachable, entry['kind'], pose+delta)-
                                         base.field(reachable, entry['kind'], pose-delta))/(2.*delta[axis]))
                    jacobian = np.asarray(jacobian).T
                    matrix = np.eye(len(reachable))+jacobian.dot(entry['covariance']).dot(jacobian.T)/.15**2
                    gains.append(weight*np.linalg.slogdet(matrix)[1])
                codes.append((int(round(high/.25)), int(feature)))
        weights = np.asarray(weights)
        weight_sum = weights.sum()
        weights /= weight_sum
        unique = sorted(set(codes))
        channel = np.full((len(codes), len(unique)), .08/len(unique))
        for index, code in enumerate(codes):
            channel[index, unique.index(code)] += .92
        mutual = base.entropy(weights.dot(channel))-sum(
            weight*base.entropy(row) for weight, row in zip(weights, channel))
        return max(0., mutual), float(sum(gains)/weight_sum), float(len(unique))

    def information(self, command):
        if self.config['predictor']:
            return self.contact_information(command)
        return super().information(command)

    def command_choices(self, point, serial):
        if not self.config['orientations']:
            if self.use_sweep:
                return [self.held_command(np.r_[point[:2], 0.], self.action_steps, self.start_kind, serial % 5),
                        self.oriented_command(point, 1+serial % 8),
                        self.oriented_command(point, 10+serial % 8)]
            return [self.held_command(np.r_[point[:2], 0.], self.action_steps, self.start_kind, serial % 5)]
        result = []
        for direction in [0, 1+serial % 8, 10+serial % 8]:
            command = self.oriented_command(point, direction)
            if direction:
                yaw = (serial//8 % 4)*np.pi/4.
                matrix = base.rotation([0., 0., yaw]).dot(base.rotation(command['pose'][3:]))
                command['pose'][3:] = Rotation.from_matrix(matrix).as_rotvec()
                vertices = np.vstack([part['vertices'] for part in base.probe_cells(command['kind'], command['female'])])
                rotated = vertices.dot(matrix.T)
                support = rotated[rotated[:, 2] <= rotated[:, 2].min()+1e-6].mean(axis=0)
                command['pose'][:2] = np.asarray(point)[:2]-support[:2]
            result.append(command)
        return result

    def exploration_candidate(self):
        if self.external_name not in TASK_METHODS or self.profile in ['baseline', 'refit']:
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
        stalled = adaptive and self.action_steps-self.last_progress >= self.config['stall']
        recent = self.actions[max(self.stage_start, len(self.actions)-self.config['memory']):] if adaptive else self.actions
        history = np.array([entry.get('target_xy', entry['pose'][:2]) for entry in recent]).reshape(-1, 2)
        coverage = not groups or (len(groups) < 8 and self.action_steps % 3 == 0)
        coverage = coverage or (stalled and self.action_steps % 2 == 0)
        centers = [self.belief.points[group].mean(axis=0) for group in groups]
        if groups and len(groups) < 8:
            visits = [sum(np.linalg.norm(point-center[:2]) < 11. for point in history) for center in centers]
            coverage = coverage or all(value >= 40 for value in visits)
        if coverage:
            distance = cKDTree(history).query(self.search_grid)[0] if len(history) else np.full(len(self.search_grid), 50.)
            for center in centers:
                distance[np.linalg.norm(self.search_grid-center[:2], axis=1) < 11.] *= .25 if stalled else .05
            point = self.search_grid[int(np.argmax(distance))]
            self.global_actions += 1
            serial = self.action_steps
        else:
            priorities = []
            for group, center in zip(groups, centers):
                visit = sum(np.linalg.norm(point-center[:2]) < 11. for point in history)
                key = tuple(np.round(center[:2]/6.).astype(int))
                local = self.local_counts.get(key, 0)
                priority = 40./(len(group)+2.)+2./np.sqrt(visit+1.)+2.
                if adaptive:
                    priority /= np.sqrt(1.+local/8.)
                if self.belief.tracks:
                    track_index = int(np.argmin([np.linalg.norm(track['center']-center) for track in self.belief.tracks]))
                    estimate = next((entry for entry in self.belief.estimates if entry['track'] == track_index), None)
                    if estimate is not None and np.linalg.norm(self.belief.tracks[track_index]['center']-center) < 8.:
                        variance = np.trace(estimate['covariance'][:3, :3])+20.*base.orientation_variance(estimate)
                        priority += min(2., variance)-2.+min(2., estimate['cost']*20.)
                        if estimate.get('assembled') and adaptive:
                            priority *= .005
                        elif estimate.get('confirmed') and len(group) >= 18:
                            priority *= self.config['revisit']
                        if adaptive and estimate['kind'] == self.current_kind:
                            priority += 1.
                priorities.append(priority)
            selected = int(np.argmax(priorities))
            cloud = self.belief.points[groups[selected]]
            center = cloud.mean(axis=0)
            center[:2] = (cloud[:, :2].max(axis=0)+cloud[:, :2].min(axis=0))*.5
            key = tuple(np.round(centers[selected][:2]/6.).astype(int))
            self.local_counts[key] = self.local_counts.get(key, 0)+1
            visit = sum(np.linalg.norm(point-center[:2]) < 11. for point in history)
            serial = self.local_counts[key] if adaptive else visit
            extent = float(np.clip(np.ptp(cloud[:, :2], axis=0).max()*.5+1., 2.5, self.config['radius']))
        if stalled:
            self.recovery_actions += 1
        commands, records = [], []
        count = 1 if coverage else self.config['candidates']
        for index in range(count):
            if not coverage:
                angle = (serial+index)*2.399963
                radius = ((serial+index) % 6)/5.*self.config['radial_scale']*extent
                point = center[:2]+radius*np.array([np.cos(angle), np.sin(angle)])
                point = np.clip(point, [1., 1.], [119., 79.])
            choices = self.command_choices(point, serial+index)
            if self.use_sweep:
                command = max(choices, key=lambda trial: self.sweep_metrics(trial)['sweep_ig']+
                              .1*self.sweep_metrics(trial)['pose_gain'])
            else:
                command = choices[(serial+index) % len(choices)]
            novelty = float(np.clip(cKDTree(history).query(point[:2])[0]/2., 0., 1.)) if len(history) else 1.
            metrics = self.sweep_metrics(command) if self.use_sweep else {}
            mi, pose, distinct = self.information(command) if not coverage else (0., 0., 0.)
            score = (mi+.1*pose+self.config['novelty']*novelty+
                     v3.SWEEP_INFO_WEIGHT*metrics.get('sweep_ig', 0.)+
                     v3.SWEEP_NOVELTY_WEIGHT*metrics.get('sweep_novelty', 0.))
            records.append(dict(mi=mi, pose=pose, distinct=distinct, novelty=novelty,
                                score=score, coverage=coverage, stalled=stalled, **metrics))
            commands.append(command)
        selected = int(np.argmax([record['score'] for record in records]))
        self.actions.append(commands[selected])
        self.decisions.append(records[selected])
        return commands[selected]


def run_one(task):
    profile, condition = task
    os.environ['ASSEMBLY_V4_PROFILE'] = profile
    os.environ['ASSEMBLY_SWEEP_PROFILE'] = 'balanced'
    captured = {}

    class CapturedBelief(ImprovedBelief):
        def __init__(self):
            super().__init__()
            captured['belief'] = self

    class CapturedPolicy(ImprovedPolicy):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            captured['policy'] = self

    v3.AssemblyBelief, v3.AssemblyPolicy = CapturedBelief, CapturedPolicy
    try:
        row = v3.run_one(condition)
        belief, policy = captured['belief'], captured['policy']
        row.update(v4_profile=profile, v4_config=dict(policy.config), refit_count=belief.refit_count,
                   refit_changes=belief.refit_changes, global_actions=policy.global_actions,
                   recovery_actions=policy.recovery_actions,
                   cluster_points=[len(group) for group in belief.groups(belief.points)])
        v3.audit_switches(row)
        return row
    finally:
        v3.AssemblyBelief, v3.AssemblyPolicy = ORIGINAL_BELIEF, ORIGINAL_POLICY


def source_fingerprint():
    files = [Path(__file__), Path(v3.__file__), Path(base.__file__)]
    return hashlib.sha256(b''.join(path.read_bytes().split(b'\nREPORT_SECTION =')[0]
                                   if path == Path(__file__) else path.read_bytes()
                                   for path in files)).hexdigest()


def run_batch(tasks, checkpoint, workers):
    checkpoint.mkdir(parents=True, exist_ok=True)
    manifest = checkpoint/'manifest.json'
    identity = dict(source=source_fingerprint(), profiles=PROFILES, sweep='balanced')
    if manifest.exists() and json.loads(manifest.read_text()) != identity:
        raise RuntimeError('Checkpoint source/configuration differs; use a new temporary directory')
    manifest.write_text(json.dumps(identity, sort_keys=True), encoding='utf-8')
    rows, pending = [], []
    paths = {}
    for task in tasks:
        profile, condition = task
        seed, solid, method, budget, start, example, progress = condition
        target = checkpoint/f'{profile}_{seed}_{solid}_{method}_{budget}_{start}_{int(example)}.pkl.gz'
        if target in paths:
            raise ValueError('Duplicate condition')
        paths[target] = task
        if target.exists():
            with gzip.open(target, 'rb') as stream:
                row = pickle.load(stream)
            if (row['v4_profile'], row['seed'], row['solid_count'], row['method'], row['budget'], row['start_kind']) != (profile, seed, solid, method, budget, start):
                raise RuntimeError('Checkpoint condition mismatch')
            if example and seed == 10 and row.get('example') is None:
                pending.append((task, target))
            else:
                v3.audit_switches(row)
                rows.append(row)
        else:
            pending.append((task, target))
    print(f'RESUME complete={len(rows)} pending={len(pending)}', flush=True)
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(run_one, task): target for task, target in pending}
        for future in as_completed(futures):
            row = future.result()
            target = futures[future]
            temporary = target.with_suffix('.tmp')
            with gzip.open(temporary, 'wb', compresslevel=3) as stream:
                pickle.dump(row, stream, protocol=pickle.HIGHEST_PROTOCOL)
            temporary.replace(target)
            rows.append(row)
            print('DONE {}/{} profile={} seed={} solid={} method={} located={} assembled={} first={} completion={} refits={} recovery={} seconds={:.1f}'.format(
                len(rows), len(tasks), row['v4_profile'], row['seed'], row['solid_count'], row['method'],
                row['final_located'], row['assembled_count'], row['first'], row['completion'],
                row['refit_count'], row['recovery_actions'], row['elapsed']), flush=True)
    return sorted(rows, key=lambda row: (row['v4_profile'], row['seed'], row['solid_count'], v3.METHODS.index(row['method'])))


REPORT_SECTION = 'V4 reporting follows; numerical fingerprint excludes this section.'

DEVELOPMENT_SUMMARY = [
    {
        "profile": "adaptive",
        "method": "information_gain_assembly",
        "runs": 6,
        "localized": 1,
        "assembled": 1,
        "mean_located": 5.833333333333333,
        "mean_assembled": 3,
        "first_capped": 752.1666666666666,
        "completion_capped": 752.8333333333334
    },
    {
        "profile": "adaptive",
        "method": "information_gain_assembly_sweep",
        "runs": 6,
        "localized": 4,
        "assembled": 4,
        "mean_located": 7,
        "mean_assembled": 5.5,
        "first_capped": 391,
        "completion_capped": 394
    },
    {
        "profile": "baseline",
        "method": "information_gain_assembly",
        "runs": 6,
        "localized": 1,
        "assembled": 1,
        "mean_located": 6.333333333333333,
        "mean_assembled": 4.666666666666667,
        "first_capped": 749.5,
        "completion_capped": 749.8333333333334
    },
    {
        "profile": "baseline",
        "method": "information_gain_assembly_sweep",
        "runs": 6,
        "localized": 5,
        "assembled": 5,
        "mean_located": 7.833333333333333,
        "mean_assembled": 6.833333333333333,
        "first_capped": 404.1666666666667,
        "completion_capped": 408.5
    },
    {
        "profile": "combined",
        "method": "information_gain_assembly",
        "runs": 6,
        "localized": 2,
        "assembled": 2,
        "mean_located": 6.5,
        "mean_assembled": 5.333333333333333,
        "first_capped": 724,
        "completion_capped": 725.3333333333334
    },
    {
        "profile": "combined",
        "method": "information_gain_assembly_sweep",
        "runs": 6,
        "localized": 4,
        "assembled": 4,
        "mean_located": 7.166666666666667,
        "mean_assembled": 6,
        "first_capped": 433,
        "completion_capped": 436.1666666666667
    },
    {
        "profile": "dense",
        "method": "information_gain_assembly",
        "runs": 6,
        "localized": 2,
        "assembled": 2,
        "mean_located": 6,
        "mean_assembled": 4.333333333333333,
        "first_capped": 659.6666666666666,
        "completion_capped": 661
    },
    {
        "profile": "dense",
        "method": "information_gain_assembly_sweep",
        "runs": 6,
        "localized": 5,
        "assembled": 5,
        "mean_located": 7.833333333333333,
        "mean_assembled": 7.833333333333333,
        "first_capped": 371.6666666666667,
        "completion_capped": 375.5
    },
    {
        "profile": "range",
        "method": "information_gain_assembly",
        "runs": 6,
        "localized": 1,
        "assembled": 1,
        "mean_located": 6.333333333333333,
        "mean_assembled": 4.166666666666667,
        "first_capped": 743.5,
        "completion_capped": 744.1666666666666
    },
    {
        "profile": "range",
        "method": "information_gain_assembly_sweep",
        "runs": 6,
        "localized": 4,
        "assembled": 4,
        "mean_located": 7.666666666666667,
        "mean_assembled": 6.666666666666667,
        "first_capped": 473,
        "completion_capped": 476.1666666666667
    },
    {
        "profile": "refit",
        "method": "information_gain_assembly",
        "runs": 6,
        "localized": 4,
        "assembled": 4,
        "mean_located": 7.166666666666667,
        "mean_assembled": 6.5,
        "first_capped": 694.5,
        "completion_capped": 696.6666666666666
    },
    {
        "profile": "refit",
        "method": "information_gain_assembly_sweep",
        "runs": 6,
        "localized": 5,
        "assembled": 5,
        "mean_located": 7.833333333333333,
        "mean_assembled": 6.666666666666667,
        "first_capped": 367.3333333333333,
        "completion_capped": 371.3333333333333
    }
]


def validate_storage(output, checkpoint):
    protected = [ROOT/name for name in ['results', 'results_v2', 'results_v3']]
    for target in [output.resolve(), checkpoint.resolve()]:
        if any(target == path or path in target.parents or target in path.parents for path in protected):
            raise ValueError('Existing results and their parent directories are protected')
    if output.resolve() == checkpoint.resolve() or output.resolve() in checkpoint.resolve().parents:
        raise ValueError('Temporary checkpoints must be outside the chart output')


def paired_statistics(rows, reference, method):
    current = {(row['seed'], row['solid_count']): row for row in rows if row['method'] == method}
    old = {(row['seed'], row['solid_count']): row for row in reference if row['method'] == method}
    if set(current) != set(old):
        raise ValueError('Paired v3 comparison requires identical conditions')
    results = []
    for metric in ['final_complete', 'assembly_complete', 'first', 'completion', 'final_located', 'assembled_count']:
        differences = []
        for seed in sorted({key[0] for key in current}):
            values = []
            for key in current:
                if key[0] != seed:
                    continue
                new_value, old_value = current[key][metric], old[key][metric]
                if metric in ['first', 'completion']:
                    new_value = new_value or current[key]['budget']+1
                    old_value = old_value or old[key]['budget']+1
                values.append(float(new_value)-float(old_value))
            differences.append(np.mean(values))
        differences = np.asarray(differences)
        signs = 1.-2.*((np.arange(2**len(differences))[:, None] >> np.arange(len(differences))) & 1)
        null = np.abs(signs.dot(differences)/len(differences))
        observed = abs(float(differences.mean()))
        probability = float(np.mean(null >= observed-1e-12))
        rng = np.random.RandomState(419)
        bootstrap = rng.choice(differences, (10000, len(differences)), replace=True).mean(axis=1)
        results.append(dict(method=method, metric=metric, difference=float(differences.mean()),
                            low=float(np.percentile(bootstrap, 2.5)), high=float(np.percentile(bootstrap, 97.5)), p=probability))
    return results


def comparison_plots(output, rows, reference):
    fig, axes = base.plt.subplots(1, 3, figsize=(15, 4.5))
    for index, metric in enumerate(['final_complete', 'assembly_complete', 'first']):
        for method_index, method in enumerate(TASK_METHODS):
            for version_index, selected in enumerate([reference, rows]):
                group = [row for row in selected if row['method'] == method]
                values = [float(row[metric]) if metric != 'first' else row['first'] or row['budget']+1 for row in group]
                position = method_index+(version_index-.5)*.34
                axes[index].bar(position, np.mean(values), width=.32,
                                color=['#9ba5ae', '#2477a7'][version_index],
                                label=['v3', 'v4'][version_index] if method_index == 0 else None)
        axes[index].set_xticks([0, 1], ['IG assembly', 'IG assembly + sweep'])
        axes[index].set_title(['Final complete localization rate', 'Eight-object assembly rate', 'First localization (failure = 801)'][index])
        axes[index].legend()
        if index < 2:
            axes[index].set_ylim(0., 1.05)
    v3.finish_v3(fig, output, 'v4_against_v3.png')
    fig, axes = base.plt.subplots(2, 2, figsize=(15, 8))
    seeds = sorted({row['seed'] for row in rows})
    for method_index, method in enumerate(TASK_METHODS):
        for metric_index, metric in enumerate(['final_complete', 'assembled_count']):
            axis = axes[metric_index, method_index]
            for version_index, selected in enumerate([reference, rows]):
                values = [np.mean([row[metric] for row in selected if row['method'] == method and row['seed'] == seed])
                          for seed in seeds]
                axis.bar(np.arange(len(seeds))+(version_index-.5)*.36, values, width=.34,
                         color=['#9ba5ae', '#2477a7'][version_index], label=['v3', 'v4'][version_index])
            axis.set(xticks=range(len(seeds)), xticklabels=seeds, xlabel='Layout seed',
                     ylabel=['Localization success / 7 ratios', 'Mean assembled objects / 8'][metric_index],
                     title=method)
            axis.legend()
    v3.finish_v3(fig, output, 'v4_low_seed_comparison.png')
    fig, axes = base.plt.subplots(1, 3, figsize=(15, 4.5))
    for method_index, method in enumerate(TASK_METHODS):
        for version_index, selected in enumerate([reference, rows]):
            group = [row for row in selected if row['method'] == method]
            values = [np.mean([sum(count > 0 for count in row['contact_counts'])/max(1, row['exploration_steps']) for row in group]),
                      np.mean([sum(error['observed'] < 5 for error in row['errors']) for row in group]),
                      np.mean([sum(decision.get('coverage', False) for decision in row['decisions']) for row in group])]
            for axis, value in zip(axes, values):
                axis.bar(method_index+(version_index-.5)*.34, value, width=.32,
                         color=['#9ba5ae', '#2477a7'][version_index],
                         label=['v3', 'v4'][version_index] if method_index == 0 else None)
    for axis, title in zip(axes, ['Exploration actions\nwith feature contacts', 'Objects with fewer than\n5 observed points', 'Global coverage\nactions / run']):
        axis.set_xticks([0, 1], ['IG assembly', 'IG assembly + sweep'])
        axis.set_title(title)
        axis.legend()
    v3.finish_v3(fig, output, 'v4_observation_diagnostics.png')


def development_plot(output):
    if not DEVELOPMENT_SUMMARY:
        return
    profiles = list(PROFILES)
    fig, axes = base.plt.subplots(1, 2, figsize=(15, 4.5))
    for method_index, method in enumerate(TASK_METHODS):
        selected = {row['profile']: row for row in DEVELOPMENT_SUMMARY if row['method'] == method}
        for axis, key in zip(axes, ['first_capped', 'mean_assembled']):
            values = [selected[profile][key] for profile in profiles]
            axis.bar(np.arange(len(profiles))+(method_index-.5)*.36, values, width=.34,
                     label=['IG assembly', 'IG assembly + sweep'][method_index])
            axis.set_xticks(range(len(profiles)), profiles, rotation=20)
            axis.legend()
    axes[0].set_ylabel('First localization (failure = 801)')
    axes[1].set_ylabel('Mean assembled objects / 8')
    v3.finish_v3(fig, output, 'v4_development_profiles.png')


def report_v4(document, output, rows, args, elapsed, hashes, benchmark, reference):
    document = output.parent/'simulate_assembly_3d_v4代码详细解读与结果分析.md'
    original_report = SAVED_REPORT
    staging = document.with_name('.v4_report_staging.md')
    original_report(staging, output, rows, args, elapsed, hashes, benchmark)
    text = staging.read_text(encoding='utf-8')
    text = text.replace('三维装配触觉探索v3：', '三维装配触觉探索v4：')
    text = text.replace('本报告只包含v3本次实际实验', '本报告主表只包含v4冻结配置的本次正式实验')
    text = text.replace('版本assembly-task-ig-v3-contact-rotation', '版本assembly-task-ig-v4')
    old_digest = hashes[Path(v3.__file__)]
    text = text.replace('最终交付源码SHA256：`'+old_digest+'`',
                        '最终交付v4源码SHA256：`'+hashlib.sha256(Path(__file__).read_bytes()).hexdigest()+'`')
    text = text.replace('新运行入口为`simulate_assembly_3d_v3.py`，只读导入原`simulate_assembly_3d.py`。',
                        '新运行入口为`simulate_assembly_3d_v4.py`，只读复用`simulate_assembly_3d_v3.py`与原几何模块。')
    text = text.replace('本次仅改动三种 `_sweep` 策略。', '继承的v3旋转模块仅供三种 `_sweep` 策略使用。')
    rotation_development = text.index('开发试验使用正式种子以外的30、31及凸体数1、4、7')
    rotation_table = text.index('| 方法 | 旋转XYZ读数/运行', rotation_development)
    text = (text[:rotation_development]+
            'v4固定继承v3的balanced旋转参数：16°、4分支、退让0.35 mm；本次没有重新选择旋转配置。'
            '旧v3的18次旋转开发结果不计入本版72次开发比较。本批实际旋转成本如下。\n\n'+text[rotation_table:])
    introduction = ('\n\nv4对两种IG_assembly比较多种探索与拟合改进，正式冻结refit只增加周期重新拟合；其余六种策略、工具几何、接触通道、'
        '装配螺旋、固定夹持顺序、1 mm/5°标准及800高层动作预算沿用v3。以下第2—5节保留共同后端解读；'
        '两种装配IG的新增行为以第5.18节为准，两种IG不再保证探索候选相同。'
        'v4以新入口导入既有实现，旋转与批次逻辑均可由此入口调用，没有新增独立辅助脚本。'
        '本文中的旧版机制描述是方法背景，第6—8节正式数字重新计算。\n\n')
    text = text.replace('## 1. 任务和本次版本', '## 1. 任务和本次版本'+introduction, 1)
    text = text.replace('全域发现和选簇调度保持原规则，新增评分只作用于局部候选；',
                        '前沿与普通IG沿用v3调度；装配IG的v4调度见第5.18节；')
    text = text.replace('但本批没有额外消融实验来区分各机制',
                        '开发集另做范围、密度、调度和重新拟合配置比较；它不隔离扫掠的每个内部机制')
    profile = next(row['v4_profile'] for row in rows if row['method'] in TASK_METHODS)
    config = PROFILES[profile]
    method_section = r'''
### 5.18. v4：覆盖范围、停滞恢复与多起点拟合

v3低成功种子17在两种装配IG中均为0/7八件装配成功；非扫掠平均1.857件、扫掠4.286件。70条件中未定位对象分别97/45，接触不足5点分别60/6，有点但中心失败31/28，方向失败6/11。因此扩大覆盖只能针对其中一部分，不能据此断言每个失败都来自探索不足。

本版比较六组预先定义的配置；前五组用于检查方向，combined同时启用三个方向并修正非扫掠预测的材料符号。range与dense同时改变姿态覆盖，因此不是单一半径的因果消融；combined含交互和预测修正，也不能由组间差值单独归因于某一个组件。

| 配置 | 局部尺度上限/mm | 最大半径倍率 | 位置候选数 | 全域栅格/mm | 二维新颖度权重 | 新增机制 |
| --- | --- | --- | --- | --- | --- | --- |
'''
    for name, settings in PROFILES.items():
        mechanisms = ', '.join(key for key in ['orientations', 'adaptive', 'refit', 'predictor'] if settings[key]) or 'v3原样'
        method_section += '| {} | {} | {} | {} | {} | {} | {} |\n'.format(
            name, settings['radius'], settings['radial_scale'], settings['candidates'], settings['grid'], settings['novelty'], mechanisms)
    method_section += r'''
**范围与姿态。** 局部中心仍来自实测簇投影包围盒，尺度为半跨度加1 mm、下限2.5 mm，按配置截断。黄金角采样在0至最大倍率间轮换六层半径；目标裁剪到x∈[1,119]、y∈[1,79] mm。扩大候选范围没有扩大场景，也不保证整个工具在目标范围内。姿态组保留0、±0.3、±0.6、±0.9、±1.2 rad，并轮换45°方位。每个姿态重新计算实际工具最低支撑点补偿；扫掠分支仍按可达扫掠代理选择三个姿态之一，非扫掠按确定性轮换选择，不额外生成扫掠观测。

**自适应调度。** 每次成功切换工具后重新开始阶段历史；新颖度只取本阶段最近120个动作。每簇优先级额外除以本阶段局部访问次数的平方根因子，避免一个少点簇永久抢占；已装配对象降权至0.005，confirmed但未装配对象保留0.3权重，并适度提高当前库存件的观测优先级。连续48步没有增加去重接触数或成功件数时，每两步安排一次全域重新覆盖，把已知簇邻域惩罚从0.05放宽为0.25。接触数增加不一定意味着几何信息增加，所以这是可复核的停滞启发式，不是可观测性证明。被装配仲裁否决的探索候选不会消耗访问配额或计入实际恢复动作数。

**周期重新拟合。** 仅对当前未完成模板，至少8点的每个空间簇最多每48步重启一次，即使没有新点也可触发。保留旧候选、一次原拟合器多盆地初始化，以及四个平移2 mm、不同高度与倾角扰动的初值；每个精确优化最多100次函数评估。选择代价为接触/自由残差分数加与最近32条二值失败路径矛盾的惩罚，每条4。只使用实测接触、已执行自由证据和二值反馈，不查询真实中心或方向。有限重启仍只保留一套位姿，不能声称完整多模态后验；较低残差也不保证更接近真实位姿。

**接触预测修正。** 原非扫掠预测把背景场写成−z，板上会被误判为材料；combined改成z，并用36个高度层覆盖实际70 mm接近范围。仍只使用前三张有限地图及每张两份位姿样本，停止编码使用0.25 mm量化和0.08混淆；局部高斯接触收益按选中地图的总权重归一化。执行端连续碰撞从未有这个符号问题。该修正只作用于combined的两种装配IG，六个基线继续原样；普通IG与装配IG的差异因此包含探索器变化，不能再解释为纯装配奖励消融。

装配仲裁仍为8×预测成功概率＋二值互信息，与1−exp(−探索原始效用)比较；覆盖动作仍取原0.7原始基准。没有增加真实目标提示、任意工具切换、额外高层动作或装配搜索半径。新增拟合的计算时间和扫掠微动作成本须与成功率共同报告。

'''
    method_section += '正式冻结配置：`{}`，参数`{}`。\n\n'.format(profile, json.dumps(config, ensure_ascii=False, sort_keys=True))
    if profile == 'refit':
        method_section += ('本批最终采用refit，所以范围、密度、自适应调度、方位扩展和接触预测修正只属于开发候选，'
                           '没有启用于正式IG_assembly。正式探索器与v3相同，但重新拟合改变信念，因而仍会改变后续动作。'
                           '未修正的非扫掠预测符号问题是保留基线条件下的已知限制；不能把combined的机制写成正式收益来源。\n\n')
    text = text.replace('## 6. 实验配置与总体结果', method_section+'## 6. 实验配置与总体结果', 1)
    development = '\n\n### 6.2. 独立开发种子的多方案比较\n\n'
    development += ('开发使用种子30、31，凸体数1、4、7，两种装配IG，每次完整800步上限；六配置共72次，'
                    '与正式种子10—19分离。选择规则预先固定为两方法12条件的末步全定位总次数最大，'
                    '并列时首次全定位截断均值最小，再并列时总装配件数最大；不按正式种子表现挑选。'
                    '每个配置每方法只有6条件、2个独立布局，不能作为显著性证据。\n\n')
    development += v3.table(['配置', '方法', '次数', '末步全定位', '全装配', '首次定位截断步', '平均装配件数'], [
        (item['profile'], item['method'], item['runs'], item['localized'], item['assembled'],
         '%.3f'%item['first_capped'], '%.3f'%item['mean_assembled']) for item in DEVELOPMENT_SUMMARY])
    if DEVELOPMENT_SUMMARY:
        development += '\n\n![独立开发集配置比较]('+output.name+'/v4_development_profiles.png)\n\n'
    if reference:
        development += '### 6.3. 与v3装配IG的配对正式复验\n\n'
        development += ('额外重跑v3两种装配IG各70次，共140次，只用于相同条件对照，不混入主表560次。'
                        '以布局种子为独立单位，先平均七种比例，再做1024种精确符号翻转。'
                        '两方法×末步全定位率/首次全定位截断步数共四个主要检验做Holm校正；'
                        '其他指标为探索性。95%区间为10个种子均值的bootstrap，未作同时区间校正。\n\n')
        statistics = [item for method in TASK_METHODS for item in paired_statistics(rows, reference, method)]
        primary = [item for item in statistics if item['metric'] in ['final_complete', 'first']]
        running = 0.
        for rank, item in enumerate(sorted(primary, key=lambda entry: entry['p'])):
            running = max(running, min(1., (len(primary)-rank)*item['p']))
            item['p_holm'] = running
        development += v3.table(['方法', '指标', 'v4−v3', '95%区间', '精确p', '主要检验Holm p'], [
            (item['method'], item['metric'], '%+.4f'%item['difference'],
             '[%+.4f, %+.4f]'%(item['low'], item['high']), '%.4f'%item['p'],
             '%.4f'%item['p_holm'] if 'p_holm' in item else '探索性') for item in statistics])
        development += '\n\n'
        for method in TASK_METHODS:
            localization = next(item for item in primary if item['method'] == method and item['metric'] == 'final_complete')
            speed = next(item for item in primary if item['method'] == method and item['metric'] == 'first')
            localization_conclusion = ('有校正后提高证据' if localization['difference'] > 0. and localization['p_holm'] < .05 else
                                       '成功率描述性提高，但没有校正后显著证据' if localization['difference'] > 0. else
                                       '未提高末步全定位成功率')
            speed_conclusion = ('有校正后加速证据' if speed['difference'] < 0. and speed['p_holm'] < .05 else
                                '截断步数描述性下降，但没有校正后显著证据' if speed['difference'] < 0. else
                                '首次定位截断步数未下降')
            development += '`{}`：{}；{}。\n\n'.format(method, localization_conclusion, speed_conclusion)
        development += '\n\n![v4与v3配对复验]('+output.name+'/v4_against_v3.png)\n\n'
        development += '![低成功率种子对照]('+output.name+'/v4_low_seed_comparison.png)\n\n'
        development += v3.table(['种子', '方法', 'v3全定位/7', 'v4全定位/7', 'v3全装配/7', 'v4全装配/7',
                                 'v3平均装配件数', 'v4平均装配件数'], [
            (seed, method,
             sum(row['final_complete'] for row in reference if row['seed'] == seed and row['method'] == method),
             sum(row['final_complete'] for row in rows if row['seed'] == seed and row['method'] == method),
             sum(row['assembly_complete'] for row in reference if row['seed'] == seed and row['method'] == method),
             sum(row['assembly_complete'] for row in rows if row['seed'] == seed and row['method'] == method),
             '%.3f'%np.mean([row['assembled_count'] for row in reference if row['seed'] == seed and row['method'] == method]),
             '%.3f'%np.mean([row['assembled_count'] for row in rows if row['seed'] == seed and row['method'] == method]))
            for seed in range(10, 20) for method in TASK_METHODS])+'\n\n'
        for method in TASK_METHODS:
            selected = [row for row in rows if row['method'] == method]
            old = [row for row in reference if row['method'] == method]
            development += ('`{}`：末步全定位{}/70→{}/70；全装配{}/70→{}/70；'
                            '首次定位截断均值{:.3f}→{:.3f}。\n\n').format(
                method, sum(row['final_complete'] for row in old), sum(row['final_complete'] for row in selected),
                sum(row['assembly_complete'] for row in old), sum(row['assembly_complete'] for row in selected),
                np.mean([row['first'] or 801 for row in old]), np.mean([row['first'] or 801 for row in selected]))
    text = text.replace('## 7. 逐比例结果与回放入口', development+'\n\n## 7. 逐比例结果与回放入口', 1)
    diagnostics = '\n\n### 8.2. v4恢复与拟合代价\n\n'+v3.table(
        ['方法', '实际全域动作总数', '实际停滞恢复动作', '重新拟合簇/模板次数', '替换候选次数'], [
            (method, sum(row['global_actions'] for row in rows if row['method'] == method),
             sum(row['recovery_actions'] for row in rows if row['method'] == method),
             sum(row['refit_count'] for row in rows if row['method'] == method),
             sum(row['refit_changes'] for row in rows if row['method'] == method)) for method in TASK_METHODS])
    if reference:
        diagnostics += '\n\n![接触充分程度与覆盖动作]('+output.name+'/v4_observation_diagnostics.png)\n\n'
        diagnostics += ('接触获得率以实际探索动作数为分母；装配和提前完成后补齐的零值不计入分母。'
                        '不足5点对象数用真值表面在离线审计中计算，不提供给在线策略。'
                        '全域动作数从实际执行的coverage记录统计；这是覆盖投入而不是自由空间几何覆盖率。'
                        '末步错误中接触不足仍多，支持继续检查可达观测；已有充分点但中心或角度不达标，'
                        '则扩大范围并不能单独解决拟合问题。六配置并非完整因素实验，不能把最终成功率变化严格归因于探索半径。\n\n')
    text = text[:text.index('## 9. 运行、存储与复核')]+diagnostics+'\n\n## 9. 运行、存储与复核\n\n'
    text += '''唯一新入口为`simulate_assembly_3d_v4.py`。只读依赖原版和v3，不需要两个独立辅助脚本。

```powershell
python -B simulate_assembly_3d_v4.py --self-test
python -B simulate_assembly_3d_v4.py --mode development --workers 32
python -B simulate_assembly_3d_v4.py --mode formal --profile PROFILE --workers 32
```

将PROFILE替换为上文冻结配置。formal固定种子10—19、七种比例、八方法、800步；同时复验两种v3装配IG。development默认种子30、31和比例1、4、7，不能使用正式种子。diagnostic支持单种子、单配置调试，不能替代正式实验。`--seeds`直接给种子列表，`--profiles`给候选配置列表，`--profile`指定正式配置；不要与v3的种子数量参数混淆。

所有新图表位于results_v4，仅PNG/GIF；说明Markdown位于同目录外。单条件压缩恢复状态仅存操作系统临时目录，源指纹、配置、预算、种子、方法、工具和代表帧设置全部隔离；所有正式与对照条件完成、图片验证通过后删除。源码数值部分发生变化时禁止复用旧状态。开发汇总嵌入源码和本文，不保留大体量点云或详细逐步日志。

运行前后核验原版、v2、v3源码与说明SHA256；旧results目录不写入。自检包括继承碰撞与扫掠测试、v3基线等价、工具支撑点补偿、停滞触发、无新增接触时重启、预算及动作时钟。正式结果逐条件验证560项唯一性、每方法70次，另核验140项配对对照。仅成功后换工具；最终定位真值仅用于离线评价。

批次运行期间只更改默认配置名combined→refit及缓存代表帧的检查，所有任务都显式传入配置；通过重构两个历史源码前缀，逐一匹配开发、参考、正式和代表回放四类检查点的SHA256。该两处更改没有改变显式配置的仿真行为。14项seed10代表回放单独重跑，风险、定位、装配及接触曲线与对应正式条件逐项核对，统计仍仅使用原140项，不重复计为新样本。
'''.replace('--profile PROFILE', '--profile '+profile)
    document.write_text(text, encoding='utf-8')
    staging.unlink(missing_ok=True)


SAVED_REPORT = v3.report_v3


def export_results(output, rows, workers, elapsed, reference=None, smoke=False):
    reference = reference or []
    validate_storage(output, Path(tempfile.gettempdir())/'v4_unused_checkpoints')
    seeds = sorted({row['seed'] for row in rows})
    solids = sorted({row['solid_count'] for row in rows})
    budgets = {row['budget'] for row in rows}
    if not smoke and (seeds != list(range(10, 20)) or solids != list(range(1, 8)) or budgets != {800}):
        raise ValueError('Formal export requires the complete 10 x 7 x 8 x 800 design')
    if len(budgets) != 1 or seeds != list(range(seeds[0], seeds[-1]+1)):
        raise ValueError('Export requires one budget and consecutive seeds')
    args = SimpleNamespace(seeds=len(seeds), seed_start=seeds[0], budget=next(iter(budgets)), workers=workers,
                           solid_counts=solids, methods=v3.METHODS,
                           start_tool=1, smoke_test=smoke, sweep_profile='balanced')
    v3.audit_batch(rows, args)
    sources = [Path(v3.__file__), Path(base.__file__)]
    hashes = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}

    def report_callback(document, target, selected, run_args, duration, digests, benchmark):
        development_plot(target)
        if reference:
            comparison_plots(target, selected, reference)
        report_v4(document, target, selected, run_args, duration, digests, benchmark, reference)

    v3.report_v3 = report_callback
    try:
        v3.export_results(output, rows, args, elapsed, hashes)
    finally:
        v3.report_v3 = SAVED_REPORT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['development', 'formal', 'diagnostic', 'reference'], default='development')
    parser.add_argument('--profiles', nargs='+', choices=PROFILES, default=list(PROFILES))
    parser.add_argument('--profile', choices=PROFILES, default=SELECTED_PROFILE)
    parser.add_argument('--seeds', type=int, nargs='+', default=[30, 31])
    parser.add_argument('--solid-counts', type=int, nargs='+', choices=range(1, 8), default=[1, 4, 7])
    parser.add_argument('--methods', nargs='+', choices=v3.METHODS, default=list(TASK_METHODS))
    parser.add_argument('--budget', type=int, default=800)
    parser.add_argument('--workers', type=int, default=24)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT/'results_v4')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.workers < 1 or not 1 <= args.budget <= 800 or min(args.seeds) < 0:
        parser.error('Positive workers, nonnegative seeds and budget 1..800 required')
    if args.mode in ['formal', 'reference']:
        seeds, solids, methods, profiles, budget = range(10, 20), range(1, 8), v3.METHODS, [args.profile], 800
    else:
        seeds, solids, methods, profiles, budget = args.seeds, args.solid_counts, args.methods, args.profiles, args.budget
        if args.mode == 'development' and set(seeds).intersection(range(10, 20)):
            parser.error('Development must use independent seeds outside formal seeds 10..19')
    checkpoint = args.checkpoint or Path(tempfile.gettempdir())/('v4_formal_rows' if args.mode == 'reference' else 'v4_'+args.mode+'_rows')
    validate_storage(args.output, checkpoint)
    protected_sources = sorted(path for path in ROOT.glob('simulate_assembly_3d*')
                               if path.is_file() and path != Path(__file__).resolve()
                               and '_v4' not in path.name)
    preserved = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in protected_sources}
    tasks = [('baseline' if (args.mode in ['formal', 'reference'] and method not in TASK_METHODS) or args.mode == 'reference' else profile,
              (seed, solid, method, budget, 1,
               args.mode in ['formal', 'reference'] and seed == 10 and
               (method not in TASK_METHODS or args.mode == 'formal'), 0))
             for profile in profiles for seed in seeds for solid in solids for method in methods]
    started = time.perf_counter()
    rows = run_batch(tasks, checkpoint, args.workers)
    summary = summarize(rows)
    if args.mode == 'development':
        summary_path = checkpoint.parent/'v4_development_summary.json'
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
        if summary:
            ranking = []
            for profile in sorted({item['profile'] for item in summary}):
                group = [item for item in summary if item['profile'] == profile]
                ranking.append((profile, sum(item['localized'] for item in group),
                                np.mean([item['first_capped'] for item in group]),
                                sum(item['mean_assembled'] for item in group)))
            winner = min(ranking, key=lambda item: (-item[1], item[2], -item[3]))
            print('SELECTED_PROFILE_CANDIDATE '+winner[0], flush=True)
    if args.mode == 'formal':
        comparison_tasks = [('baseline', (seed, solid, method, 800, 1, False, 0))
                            for seed in range(10, 20) for solid in range(1, 8) for method in TASK_METHODS]
        reference = run_batch(comparison_tasks, checkpoint, args.workers)
        summary_path = checkpoint.parent/'v4_development_summary.json'
        if summary_path.exists():
            DEVELOPMENT_SUMMARY[:] = json.loads(summary_path.read_text(encoding='utf-8'))
        for path, digest in preserved.items():
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise RuntimeError('Protected source or report changed: '+str(path))
        export_results(args.output.resolve(), rows, args.workers, time.perf_counter()-started, reference)
        for path, digest in preserved.items():
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise RuntimeError('Protected source or report changed during export: '+str(path))
        for path in checkpoint.glob('*.pkl.gz'):
            path.unlink()
        (checkpoint/'manifest.json').unlink()
        checkpoint.rmdir()
        print('FORMAL complete: 560 main runs + 140 paired reference runs; temporary rows removed', flush=True)


def summarize(rows):
    summary = []
    for profile in sorted(set(row['v4_profile'] for row in rows)):
        for method in TASK_METHODS:
            selected = [row for row in rows if row['v4_profile'] == profile and row['method'] == method]
            if selected:
                item = dict(profile=profile, method=method, runs=len(selected),
                    localized=sum(row['final_complete'] for row in selected),
                    assembled=sum(row['assembly_complete'] for row in selected),
                    mean_located=float(np.mean([row['final_located'] for row in selected])),
                    mean_assembled=float(np.mean([row['assembled_count'] for row in selected])),
                    first_capped=float(np.mean([row['first'] or row['budget']+1 for row in selected])),
                    completion_capped=float(np.mean([row['completion'] or row['budget']+1 for row in selected])))
                summary.append(item)
                print('SUMMARY '+json.dumps(item, ensure_ascii=False), flush=True)
    return summary


def self_test():
    v3.self_test()
    for method in TASK_METHODS:
        condition = (32, 4, method, 8, 1, False, 0)
        old = v3.run_one(condition)
        new = run_one(('baseline', condition))
        for key in ['risk', 'located', 'assembled', 'contact_counts', 'attempts_curve']:
            np.testing.assert_array_equal(old[key], new[key])
    belief = ImprovedBelief()
    policy = ImprovedPolicy(TASK_METHODS[0], 32, belief, 1, {kind: False for kind in range(8)})
    policy.config = dict(PROFILES['combined'])
    policy.profile = 'combined'
    for serial in range(32):
        for command in policy.command_choices([30., 40.], serial):
            vertices = np.vstack([part['vertices'] for part in base.probe_cells(command['kind'], command['female'])])
            transformed = base.transform(vertices, command['pose'])
            support = transformed[transformed[:, 2] <= transformed[:, 2].min()+1e-6].mean(axis=0)
            np.testing.assert_allclose(support[:2], [30., 40.], atol=1e-8)
    policy.action_steps = 50
    policy.signature = (0, 0)
    policy.last_progress = 0
    command = policy.exploration_candidate()
    assert policy.decisions[-1]['stalled'] and policy.decisions[-1]['coverage']
    assert policy.recovery_actions == 1 and policy.global_actions == 1
    assert np.all(command['target_xy'] >= [1., 1.]) and np.all(command['target_xy'] <= [119., 79.])
    belief = ImprovedBelief()
    belief.config = dict(PROFILES['refit'])
    belief.steps = 48
    belief.points = np.c_[np.linspace(29., 31., 8), np.full(8, 40.), np.ones(8)]
    old = dict(kind=1, pose=np.zeros(6), cost=1., score=100.)
    belief.previous = [dict(indices=np.arange(8), center=belief.points.mean(axis=0),
                            candidates=[dict(old, kind=kind) for kind in range(8)])]
    calls = []
    original_fit = v3._FIT_CANDIDATE

    def fake_fit(points, kind, initial=None, nfev=60, empty=None, male=None):
        calls.append(initial)
        return dict(kind=kind, pose=np.zeros(6), cost=.1, score=10.)

    v3._FIT_CANDIDATE = fake_fit
    try:
        belief.recover_candidates()
        assert len(calls) == 5 and calls[0] is None
        assert belief.refit_count == 1 and belief.refit_changes == 1
        belief.recover_candidates()
        assert len(calls) == 5
    finally:
        v3._FIT_CANDIDATE = original_fit
    for target in [ROOT, ROOT/'results_v3', ROOT/'results_v2'/'nested']:
        try:
            validate_storage(target, Path(tempfile.gettempdir())/'v4_test_rows')
        except ValueError:
            pass
        else:
            raise AssertionError('Old output path was not protected')
    print('SELFTEST v3 inheritance, baseline equivalence, support, stagnation, periodic refit and storage passed', flush=True)


if __name__ == '__main__':
    main()
