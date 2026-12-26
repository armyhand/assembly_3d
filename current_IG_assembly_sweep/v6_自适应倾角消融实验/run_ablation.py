"""Run the paired v6 ablations in isolated processes. Source files stay read-only."""

import argparse
import hashlib
import json
import platform
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

import current_IG_assembly_sweep_v6 as sim
import numba
import numpy as np
import scipy
from contact_mechanics_v6 import DEFAULT, validate_event

SEEDS = tuple(range(10, 20))
BUDGET = 800
GROUPS = {
    'full': dict(manifold=True, sweep=True, endpoints=True, force=True),
    'no_manifold': dict(manifold=False, sweep=True, endpoints=True, force=True),
    'no_sweep': dict(manifold=True, sweep=False, endpoints=True, force=True),
    'neither': dict(manifold=False, sweep=False, endpoints=True, force=True),
    'no_force': dict(manifold=True, sweep=True, endpoints=True, force=False),
    'no_free': dict(manifold=True, sweep=False, endpoints=False, force=True),
    'neither_no_free': dict(manifold=False, sweep=False, endpoints=False, force=True),
    'fixed_tilts': dict(manifold=True, sweep=True, endpoints=True, force=True),
}
for group_name, switches in GROUPS.items():
    switches['adaptive_tilt'] = group_name != 'fixed_tilts'
INPUTS = (
    'current_IG_assembly_sweep_v6.py', 'manifold_v6.py', 'local_supplement_v6.py',
    'contact_mechanics_v6.py', 'cad_axes_v5.py', 'stl_contact_v5.py',
    'stl_registration_v5.py', 'stl_views_v5.py', 'v6_inputs/peg.stl', 'v6_inputs/peg_board.stl',
)
RUNS = HERE / 'runs'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def input_hashes():
    return {name: digest(ROOT / name) for name in INPUTS}


def manifest():
    return dict(seeds=SEEDS, budget=BUDGET, groups=GROUPS, method=sim.METHOD,
                inputs=input_hashes(), runner_sha256=digest(Path(__file__)),
                anchors=sim.RIM_ANCHORS, refinement=sim.RIM_REFINEMENT,
                physics=asdict(DEFAULT), python=platform.python_version(),
                numpy=np.__version__, scipy=scipy.__version__, numba=numba.__version__)


def write_json(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)
                         + '\n', encoding='utf-8')
    temporary.replace(path)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def skip_inference(belief):
    require(not belief.posteriors, 'Unexpected manifold state')


def no_voxels(command, start_pose, end_pose):
    return np.empty(0, dtype=int)


def no_samples(command, pose):
    return np.empty((0, 3), dtype=float)


def forbid_inference(*args, **kwargs):
    raise AssertionError('Manifold inference in a disabled group')


@contextmanager
def settings(config):
    """Mask paths in memory for one run, including the early-bound slide callback."""
    with ExitStack() as scope:
        if not config['manifold']:
            scope.enter_context(patch.object(sim.Belief, '_infer_contacts', skip_inference))
            scope.enter_context(patch.object(sim.manifold, 'infer', forbid_inference))
        if not config['sweep']:
            scope.enter_context(patch.object(sim, 'swept_voxels', no_voxels))
            scope.enter_context(patch.object(sim.HapticScene, '_swept_voxels', staticmethod(no_voxels)))
            scope.enter_context(patch.object(sim, 'SWEEP_NOVELTY_WEIGHT', 0.))
            scope.enter_context(patch.object(sim, 'SWEEP_INFO_WEIGHT', 0.))
            original = sim.Policy.sweep_metrics

            def checked_metrics(policy, command):
                metrics = original(policy, command)
                require(all(metrics[key] == 0. for key in
                            ('sweep_ig', 'sweep_novelty', 'pose_gain', 'predicted_sweep_volume')),
                        'Unexpected sweep utility')
                return metrics

            scope.enter_context(patch.object(sim.Policy, 'sweep_metrics', checked_metrics))
        if not config['endpoints']:
            scope.enter_context(patch.object(sim, 'free_samples', no_samples))
        yield


def collect(row, group, elapsed):
    config = GROUPS[group]
    policy, belief = row['policy'], row['belief']
    require(len(row['scene']) == 9, 'STL scene differs')
    require(len(policy.actions) == len(policy.assembly_decisions), 'Missing decisions')
    require(len(policy.actions) == (row['completion'] or BUDGET), 'Incomplete trace')
    require(row['max_penetration'] <= sim.CONTACT_EPS, 'Penetration')
    require(config['manifold'] or not belief.posteriors, 'Unexpected posterior')
    require(config['endpoints'] or not len(belief.empty), 'Unexpected endpoint evidence')
    require(config['sweep'] or not belief.free_mask.any(), 'Unexpected swept evidence')
    records = []
    phases = Counter()
    for step, (action, decision) in enumerate(zip(policy.actions, policy.assembly_decisions), 1):
        events = action['contact_events']
        for event in events:
            validate_event(event)
            phases[event['phase']] += 1
        guided = 'prediction' in action
        require(config['manifold'] or not any(key in action for key in
                ('prediction', 'posterior', 'manifold_cell')), 'Unexpected guided action')
        require(config['sweep'] or action['free_count'] == 0, 'Unexpected swept voxel')
        require(action['mode'] == 'assembly' or len(action['new_points']) >= 2, 'Missing contacts')
        require(config['force'] or not np.any(action['new_forces']), 'Unexpected force input')
        if guided:
            pose = (action['tilt_rad'], action['azimuth_offset_rad'])
            require(.3 <= pose[0] <= .9 and abs(pose[1]) <= .12, 'Invalid rim pose')
            require(np.isclose(np.cos(pose[0]), sim.rotation(action['pose'][3:])[2, 2]), 'Tilt mismatch')
            require(action['optimized_pose_score'] >= action['fixed_pose_score'], 'Reduced score')
            require(action['orientation_evaluations'] <= 18 * 21, 'Too many evaluations')
            if not config['adaptive_tilt']:
                require(pose in sim.RIM_ANCHORS and action['orientation_evaluations'] <= 54, 'New pose in fixed mode')
                require(action['fixed_pose_score'] == action['optimized_pose_score'], 'Fixed score changed')
        entry = action.get('hole_entry')
        records.append(dict(
            tilt_rad=action.get('tilt_rad'), offset_rad=action.get('azimuth_offset_rad'),
            evaluations=action.get('orientation_evaluations'), fixed_score=action.get('fixed_pose_score'),
            optimized_score=action.get('optimized_pose_score'),
            step=step, tool=int(action['kind']) + 1, mode=decision['source'],
            guided=int(guided), success=int(action['success']) if 'success' in action else None,
            located=int(row['located'][step]), assembled=int(row['assembled'][step]),
            new_contacts=len(action['new_points']), retained=int(action['retained_count']),
            swept_count=int(action['free_count']), force_events=len(events),
            readouts=int(action.get('physical_readouts', 0)),
            search_mm=float(action.get('contact_search_translation', 0.)),
            spiral_mm=float(action.get('spiral_distance', 0.)),
            releases=len(action.get('support_releases', [])),
            slide_plans=len(action.get('local_position_decisions', [])),
            pivot_queries=int(action.get('rotation_queries', 0)),
            hole_reason=entry['reason'] if entry else None,
            global_utility=float(decision['global_utility']), local_utility=float(decision['local_utility']),
            assembly_utility=float(decision['assembly_utility']),
            target_x=float(action['target_xy'][0]), target_y=float(action['target_xy'][1])))
    counts = Counter(item['mode'] for item in records)
    require(counts['assembly'] == row['attempts'], 'Assembly step mismatch')
    require(sum(item['readouts'] for item in records) == row['physical_readouts'], 'Readout mismatch')
    require(np.isclose(sum(item['search_mm'] for item in records), row['contact_search_translation']),
            'Search translation mismatch')
    first = next((item['step'] for item in records if item['located'] == 9), None)
    require(first == row['first'], 'First localization mismatch')
    guided_count = sum(item['guided'] for item in records)
    summary = dict(
        group=group, seed=int(row['seed']), budget=BUDGET, success=int(row['assembly_complete']),
        first=first, completion=row['completion'], first_capped=first or BUDGET,
        completion_capped=row['completion'] or BUDGET,
        final_located=int(row['final_located']), assembled=int(row['assembled_count']),
        exploration_steps=int(row['exploration_steps']), global_steps=counts['global'],
        local_steps=counts['local'], guided=guided_count,
        attempts=int(row['attempts']), failures=int(row['failures']),
        search_mm=float(row['contact_search_translation']), readouts=int(row['physical_readouts']),
        spiral_mm=sum(item['spiral_mm'] for item in records),
        force_events=sum(phases.values()), pivots=int(row['rotation_queries']),
        retained=int(row['retained_points']), swept_count=int(belief.free_mask.sum()),
        free_samples=len(belief.empty), releases=sum(item['releases'] for item in records),
        new_tilts=sum(item['guided'] and item['tilt_rad'] not in (.3, .6, .9) for item in records),
        improved=sum(item['guided'] and item['optimized_score'] > item['fixed_score'] for item in records),
        evaluations=sum(item['evaluations'] or 0 for item in records),
        max_penetration=float(row['max_penetration']), duration_s=round(elapsed, 3))
    return dict(summary=summary, order=[int(kind) + 1 for kind in policy.order],
                event_types=dict(phases), actions=records)


def simulate(group, seed, expected):
    require(input_hashes() == expected, 'Input files changed')
    config = GROUPS[group]
    started = time.perf_counter()
    with settings(config):
        row = sim.run_one(seed, budget=BUDGET, visualize=False, use_force=config['force'],
                          adaptive_tilt=config['adaptive_tilt'], progress=True, progress_every=100)
        result = collect(row, group, time.perf_counter() - started)
    require(input_hashes() == expected, 'Input files changed during simulation')
    write_json(RUNS / '{}_{}.json'.format(group, seed), result)
    return result['summary']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=10)
    parser.add_argument('--groups', nargs='+', choices=list(GROUPS), default=list(GROUPS))
    parser.add_argument('--seeds', nargs='+', type=int, choices=SEEDS, default=SEEDS)
    args = parser.parse_args()
    RUNS.mkdir(exist_ok=True)
    config = manifest()
    metadata = HERE / 'manifest.json'
    if metadata.exists():
        require(json.loads(metadata.read_text(encoding='utf-8')) == json.loads(json.dumps(config)),
                'Different code, inputs or runtime. Run in a fresh experiment directory.')
    else:
        write_json(metadata, config)
    jobs = [(group, seed) for seed in dict.fromkeys(args.seeds) for group in dict.fromkeys(args.groups)
            if not (RUNS / '{}_{}.json'.format(group, seed)).exists()]
    jobs.sort(key=lambda pair: (pair[1] not in (10, 18), pair[0] not in ('no_manifold', 'full', 'no_force')))
    print('{} pending runs'.format(len(jobs)), flush=True)
    errors = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = {pool.submit(simulate, group, seed, config['inputs']): (group, seed) for group, seed in jobs}
        for index, task in enumerate(as_completed(tasks), 1):
            try:
                row = task.result()
                print('{:2d}/{} {group} seed {seed} first {first} done {completion} '
                      'failed trials {failures} elapsed {duration_s}s'.format(index, len(tasks), **row),
                      flush=True)
            except Exception as error:
                print('ERROR', tasks[task], repr(error), error.__cause__, flush=True)
                errors.append(tasks[task])
    require(not errors, 'Failed simulations: {}'.format(errors))


if __name__ == '__main__':
    main()
