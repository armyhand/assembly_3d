"""运行当前 v6 默认场景，在本目录保存种子 10 至 19 的验证结果。"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
import time
import traceback

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent
sys.path.insert(0, str(SOURCE))
import current_IG_assembly_sweep_v6 as sim
from contact_mechanics_v6 import validate_event
import numpy as np

SEEDS = tuple(range(10, 20))
BUDGET = 800
RUNS = HERE / 'runs'
ERRORS = HERE / 'errors'

SUMMARY_FIELDS = (
    'seed', 'status', 'budget', 'stations', 'scene_width', 'scene_height',
    'first', 'first_capped', 'completion', 'completion_capped', 'success',
    'final_located', 'assembled', 'exploration_steps', 'global_steps', 'local_steps',
    'guided', 'attempts', 'failures', 'search_mm', 'readouts', 'contact_search_queries',
    'retained', 'force_events', 'min_new_points', 'min_stop_force_N', 'max_stop_force_N',
    'max_prior_force_N', 'max_penetration_mm', 'max_boundary_residual_mm', 'duration_s',
    'error_stage', 'error_type', 'error_message',
)


def default_arguments():
    """从 v6 的常规命令行入口读取场景及策略默认值。"""
    return sim.arguments(['--no-display', '--budget', str(BUDGET)])


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def input_files(path):
    path = path.resolve()
    if path.is_dir():
        files = sorted(path.glob('peg_*-pin.stl'))
        require(bool(files), '工具目录没有 peg_*-pin.stl 文件')
        return {item.name: fingerprint(item) for item in files}
    return {path.name: fingerprint(path)}


def manifest():
    args = default_arguments()
    modules = [sim, sim.manifold, sim.stl_contact, sim.stl_registration]
    for entry in (sim.load_geometry, sim.load_fmb_small, sim.HapticScene.__bases__[0], validate_event):
        modules.append(sys.modules[entry.__module__])
    sources = {Path(module.__file__).name: fingerprint(module.__file__) for module in modules}
    return dict(schema=1, method=sim.METHOD, budget=BUDGET, seeds=list(SEEDS),
                source_sha256=sources, python=sys.version.split()[0], numpy=np.__version__,
                scipy=sys.modules['scipy'].__version__, numba=sys.modules['numba'].__version__,
                use_force=not args.no_force, noise_deg=args.force_noise_deg, dropout=args.force_dropout,
                adaptive_tilt=not args.fixed_tilts, solid_count=args.solid_count,
                scene_width=args.scene_width, scene_height=args.scene_height,
                inputs={name: dict(path=str(path.resolve()), sha256=input_files(path))
                        for name, path in (('peg', args.peg_path), ('board', args.board_path))})


def configuration_id(expected):
    return hashlib.sha256(json.dumps(expected, sort_keys=True).encode('utf-8')).hexdigest()


def atomic_write(path, write, encoding='utf-8'):
    """只在完整输出关闭后替换目标，让中断续跑读取完整的记录。"""
    temporary = None
    try:
        with NamedTemporaryFile(mode='w', encoding=encoding, newline='', dir=str(path.parent),
                                prefix=path.name + '.', suffix='.tmp', delete=False) as handle:
            temporary = Path(handle.name)
            write(handle)
        os.replace(str(temporary), str(path))
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def write_json(path, data):
    atomic_write(path, lambda handle: json.dump(data, handle, indent=2, ensure_ascii=False, allow_nan=False))


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def station(point):
    if point is None:
        return None
    return int(sim.station_cells(np.asarray(point, float)[None, :2])[0]) + 1


def action_record(step, action, decision, located, assembled, check):
    mode = action.get('mode')
    points = action.get('new_points')
    count = len(points) if points is not None else None
    events = action.get('contact_events', [])
    if check:
        require(mode in ('explore', 'assembly'), '动作 {} 的类型无效'.format(step))
        require(mode == 'assembly' or (count is not None and count >= 2),
                '探索动作 {} 未保留至少两个新触点'.format(step))
        for event in events:
            validate_event(event)
    forces = [float(np.linalg.norm(event['instantaneous_N'])) for event in events]
    tilt = action.get('tilt_rad')
    guided = action.get('manifold_cell')
    target = action.get('target_xy')
    position = action.get('executed_pose')
    return dict(
        step=step, tool=int(action['kind']) + 1,
        mode=decision.get('source', action.get('exploration_scope', mode)),
        target_station=station(target), executed_station=station(position),
        guided_station=int(guided) + 1 if guided is not None else None,
        target_xy=np.asarray(target).tolist() if target is not None else None,
        success=bool(action['success']) if 'success' in action else None,
        located=int(located) if located is not None else None,
        assembled=int(assembled) if assembled is not None else None, new_points=count,
        contact_events=len(events),
        min_stop_force_N=min(forces, default=None), max_stop_force_N=max(forces, default=None),
        max_prior_force_N=max((float(event['peak_before_N']) for event in events), default=None),
        search_mm=float(action.get('contact_search_translation', 0.)),
        readouts=int(action.get('physical_readouts', 0)),
        tilt_rad=float(tilt) if tilt is not None else None,
    )


def records(policy, located, assembled, check):
    result = []
    for index, action in enumerate(policy.actions):
        step = index + 1
        decision = policy.assembly_decisions[index] if index < len(policy.assembly_decisions) else {}
        result.append(action_record(step, action, decision,
                                    located[step] if step < len(located) else None,
                                    assembled[step] if step < len(assembled) else None, check))
    return result


def collect(row, elapsed):
    policy, total = row['policy'], len(row['scene'])
    completion = row['completion']
    require(len(policy.actions) == len(policy.assembly_decisions) == (completion or BUDGET),
            '动作轨迹长度与完成步数不一致')
    require(0 <= row['max_penetration'] <= sim.CONTACT_EPS, 'STL 穿透超过数值容差')
    trace = records(policy, row['located'], row['assembled'], check=True)
    first = next((item['step'] for item in trace if item['located'] == total), None)
    done = next((item['step'] for item in trace if item['assembled'] == total), None)
    require(first == row['first'] and done == completion, '轨迹与完整定位或装配步号不一致')
    require(bool(row['assembly_complete']) == (done is not None), '完成标记不一致')
    require(sum(item['readouts'] for item in trace) == row['physical_readouts'], '探索读数总数不一致')
    require(np.isclose(sum(item['search_mm'] for item in trace), row['contact_search_translation']),
            '探索平移距离不一致')
    explore = [item for item in trace if item['mode'] != 'assembly']
    require(len(explore) == row['exploration_steps'] and len(trace) == len(explore) + row['attempts'],
            '探索与装配动作数不一致')
    require([item['new_points'] for item in explore] == row['exploration_contacts'].tolist(),
            '逐动作新触点与场次统计不一致')

    def force_values(key):
        return [item[key] for item in trace if item[key] is not None]

    summary = dict(
        seed=row['seed'], status='completed' if done is not None else 'budget_exhausted',
        budget=BUDGET, stations=total, scene_width=sim.WIDTH, scene_height=sim.HEIGHT,
        first=first, first_capped=first or BUDGET, completion=done, completion_capped=done or BUDGET,
        success=done is not None, final_located=int(row['final_located']), assembled=int(row['assembled_count']),
        exploration_steps=row['exploration_steps'],
        global_steps=sum(item['mode'] == 'global' for item in trace),
        local_steps=sum(item['mode'] == 'local' for item in trace),
        guided=sum(item['guided_station'] is not None for item in trace),
        attempts=row['attempts'], failures=row['failures'], search_mm=row['contact_search_translation'],
        readouts=row['physical_readouts'], contact_search_queries=row['contact_search_queries'],
        retained=row['retained_points'], force_events=sum(item['contact_events'] for item in trace),
        min_new_points=min((item['new_points'] for item in explore), default=None),
        min_stop_force_N=min(force_values('min_stop_force_N'), default=None),
        max_stop_force_N=max(force_values('max_stop_force_N'), default=None),
        max_prior_force_N=max(force_values('max_prior_force_N'), default=None),
        max_penetration_mm=row['max_penetration'], max_boundary_residual_mm=row['max_boundary_residual'],
        duration_s=round(elapsed, 3),
    )
    return dict(summary=summary, actions=trace, tool_order=[int(kind) + 1 for kind in policy.order],
                audits=dict(threshold_N=sim.DEFAULT.threshold, penetration_tolerance_mm=sim.CONTACT_EPS,
                            stop_events_validated=True, exploration_points_validated=True,
                            penetration_validated=True))


def partial_trace(error, row):
    if row is not None:
        return records(row['policy'], row['located'], row['assembled'], check=False)
    stack = error.__traceback__
    while stack is not None:
        if stack.tb_frame.f_code is sim.run_one.__code__:
            progress = stack.tb_frame.f_locals
            if 'policy' in progress:
                return records(progress['policy'], progress['located'], progress['assembled'], check=False)
        stack = stack.tb_next
    return []


def failed(seed, stage, error, started, config_id, keep_partial=False, row=None):
    summary = dict(seed=seed, status='error', budget=BUDGET, error_stage=stage,
                   error_type=type(error).__name__, error_message=str(error),
                   duration_s=round(time.perf_counter() - started, 3))
    data = dict(summary=summary, config_sha256=config_id, traceback=traceback.format_exc())
    if keep_partial:
        try:
            data['partial_actions'] = partial_trace(error, row)
        except Exception as trace_error:
            data['partial_trace_error'] = str(trace_error)
    write_json(ERRORS / 'seed_{}.json'.format(seed), data)
    return summary


def run(seed, expected, keep_partial):
    started = time.perf_counter()
    config_id = configuration_id(expected)
    stage, row = 'scene_setup', None
    try:
        require(manifest() == expected, '当前代码或输入已变更')
        args = default_arguments()
        sim.geometry(args)
        stage = 'strategy'
        started = time.perf_counter()
        row = sim.run_one(seed, solid_count=args.solid_count, budget=args.budget,
                          progress=args.progress, visualize=False, use_force=not args.no_force,
                          noise_deg=args.force_noise_deg, dropout=args.force_dropout,
                          adaptive_tilt=not args.fixed_tilts)
        stage = 'validation'
        result = collect(row, time.perf_counter() - started)
        result['config_sha256'] = config_id
        require(manifest() == expected, '实验过程中代码或输入变更')
        stage = 'output'
        write_json(RUNS / 'seed_{}.json'.format(seed), result)
        return result['summary']
    except Exception as error:
        return failed(seed, stage, error, started, config_id, keep_partial, row)


def saved_summaries(config_id):
    result = []
    for seed in SEEDS:
        name = 'seed_{}.json'.format(seed)
        for folder in (RUNS, ERRORS):
            path = folder / name
            if path.is_file():
                saved = read_json(path)
                require(saved.get('config_sha256') == config_id, '结果来自不同的配置 {}'.format(path))
                row = saved['summary']
                require((row['seed'], row['budget']) == (seed, BUDGET), '结果标签不一致 {}'.format(path))
                result.append(row)
                break
    return result


def save_summary(config_id):
    rows = saved_summaries(config_id)

    def write(handle):
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    atomic_write(HERE / 'summary.csv', write, encoding='utf-8-sig')


def report(row, config_id):
    save_summary(config_id)
    if row['status'] == 'error':
        print('seed {} 错误 [{}] {}'.format(row['seed'], row['error_stage'], row['error_message']), flush=True)
        return False
    print('seed {seed} {status} 所有定位={first} 完成装配={completion} 搜索={search_mm:.1f} mm '
          '读数={readouts} 用时={duration_s:.1f} s'.format(**row), flush=True)
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=1, help='并行进程数（默认 1）')
    parser.add_argument('--seeds', nargs='+', type=int, choices=SEEDS, default=SEEDS,
                        help='指定 10 至 19 内的种子子集')
    parser.add_argument('--keep-partial', action='store_true', help='尽量保存异常前的动作记录')
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error('--workers 必须为正整数')
    expected = manifest()
    config_id = configuration_id(expected)
    manifest_path = HERE / 'manifest.json'
    if manifest_path.exists():
        require(read_json(manifest_path) == expected, '实验清单与当前代码或默认输入不同')
    else:
        write_json(manifest_path, expected)
    RUNS.mkdir(exist_ok=True)
    ERRORS.mkdir(exist_ok=True)
    done = {row['seed'] for row in saved_summaries(config_id) if row['status'] != 'error'}
    pending = [seed for seed in dict.fromkeys(args.seeds) if seed not in done]
    print('默认场景预算 {} 步，待运行种子 {}'.format(BUDGET, pending), flush=True)
    save_summary(config_id)
    passed = True
    if args.workers == 1:
        for seed in pending:
            passed = report(run(seed, expected, args.keep_partial), config_id) and passed
    elif pending:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(pending))) as pool:
            tasks = {pool.submit(run, seed, expected, args.keep_partial): seed for seed in pending}
            for task in as_completed(tasks):
                try:
                    row = task.result()
                except Exception as error:
                    row = failed(tasks[task], 'worker', error, time.perf_counter(), config_id)
                passed = report(row, config_id) and passed
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
