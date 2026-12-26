"""Audit v6 ablation traces, compute paired effects, and export tables and figures."""

import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
META = json.loads((HERE / 'manifest.json').read_text(encoding='utf-8'))
SEEDS = META['seeds']
GROUPS = META['groups']
BOOT_SEED = 62026
DRAWS = 50000
LABELS = {
    'full': '完整 v6', 'no_manifold': '去流形', 'no_sweep': '去扫掠', 'neither': '两项均去',
    'no_force': '流形不用力向', 'no_free': '去全部自由样本', 'neither_no_free': '无流形及自由样本',
    'fixed_tilts': '固定三姿态'
}
COMPARISONS = {
    'manifold_given_sweep': {'no_manifold': 1, 'full': -1},
    'manifold_without_sweep': {'neither': 1, 'no_sweep': -1},
    'sweep_given_manifold': {'no_sweep': 1, 'full': -1},
    'sweep_without_manifold': {'neither': 1, 'no_manifold': -1},
    'joint': {'neither': 1, 'full': -1},
    'interaction': {'no_manifold': 1, 'no_sweep': 1, 'full': -1, 'neither': -1},
    'manifold_mean': {'no_manifold': .5, 'neither': .5, 'full': -.5, 'no_sweep': -.5},
    'sweep_mean': {'no_sweep': .5, 'neither': .5, 'full': -.5, 'no_manifold': -.5},
    'adaptive_tilt': {'fixed_tilts': 1, 'full': -1},
    'force': {'no_force': 1, 'full': -1},
    'geometry_manifold': {'no_manifold': 1, 'no_force': -1},
    'endpoint_given_manifold': {'no_free': 1, 'no_sweep': -1},
    'endpoint_without_manifold': {'neither_no_free': 1, 'neither': -1},
    'all_free_given_manifold': {'no_free': 1, 'full': -1},
    'all_free_without_manifold': {'neither_no_free': 1, 'no_manifold': -1},
    'joint_including_endpoints': {'neither_no_free': 1, 'full': -1},
}
METRICS = ('completion_capped', 'first_capped', 'exploration_steps', 'global_steps',
           'local_steps', 'failures', 'search_mm', 'readouts', 'spiral_mm', 'force_events',
           'global_mm', 'local_mm', 'releases', 'long_steps', 'max_search_mm')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def csv_out(name, rows):
    with (HERE / name).open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_data():
    for name, expected in META['inputs'].items():
        require(hashlib.sha256((HERE.parent / name).read_bytes()).hexdigest() == expected, name)
    require(hashlib.sha256((HERE / 'run_ablation.py').read_bytes()).hexdigest() ==
            META['runner_sha256'], 'Runner changed')
    summaries, actions, orders = [], [], set()
    for group, config in GROUPS.items():
        for seed in SEEDS:
            path = HERE / 'runs' / '{}_{}.json'.format(group, seed)
            data = json.loads(path.read_text(encoding='utf-8'))
            row, trace = data['summary'], data['actions']
            orders.add(tuple(data['order']))
            require((row['group'], row['seed'], row['budget']) == (group, seed, META['budget']), path)
            require(len(trace) == row['completion_capped'] == row['exploration_steps'] + row['attempts'], path)
            require([act['step'] for act in trace] == list(range(1, len(trace) + 1)), path)
            for metric, state in [('first', 'located'), ('completion', 'assembled')]:
                reached = next((act['step'] for act in trace if act[state] == 9), None)
                require(row[metric] == reached, path)
                require(row[metric + '_capped'] == (reached if reached is not None else META['budget']), path)
            row['assembled_at_first'] = trace[row['first'] - 1]['assembled'] if row['first'] else None
            row['steps_after_first'] = len(trace) - row['first'] if row['first'] else None
            row['lost_after_first'] = (int(any(act['located'] < 9 for act in trace[row['first']:]))
                                       if row['first'] else None)
            require(row['assembled'] == row['attempts'] - row['failures'] == trace[-1]['assembled'], path)
            require(row['success'] == (row['assembled'] == 9) == (row['completion'] is not None), path)
            require(row['exploration_steps'] == row['global_steps'] + row['local_steps'], path)
            require(row['force_events'] == sum(data['event_types'].values()), path)
            require(config['manifold'] or row['guided'] == 0, path)
            require(config['sweep'] or row['swept_count'] == 0, path)
            require(config['endpoints'] or row['free_samples'] == 0, path)
            guided = [act for act in trace if act['guided']]
            require(row['guided'] == len(guided), path)
            row['new_pairs'] = sum([act['tilt_rad'], act['offset_rad']] not in META['anchors'] for act in guided)
            row['score_delta_sum'] = sum(act['optimized_score'] - act['fixed_score'] for act in guided)
            row['max_evaluations'] = max((act['evaluations'] for act in guided), default=0)
            require(row['evaluations'] == sum(act['evaluations'] for act in guided), path)
            require(row['improved'] == sum(act['optimized_score'] > act['fixed_score'] for act in guided), path)
            require(row['new_tilts'] == sum(act['tilt_rad'] not in (.3, .6, .9) for act in guided), path)
            require(config['adaptive_tilt'] or not (row['improved'] or row['new_tilts']), path)
            for mode in ('global', 'local'):
                row[mode + '_mm'] = sum(act['search_mm'] for act in trace if act['mode'] == mode)
            require(np.isclose(row['global_mm'] + row['local_mm'], row['search_mm']), path)
            row['long_steps'] = sum(act['search_mm'] >= 100 for act in trace)
            row['max_search_mm'] = max(act['search_mm'] for act in trace)
            row['long_mm'] = sum(act['search_mm'] for act in trace if act['search_mm'] >= 100)
            summaries.append(row)
            for act in trace:
                actions.append(dict(group=group, seed=seed, **{key: value for key, value in act.items()
                             if key not in ('slide_plans', 'hole_reason')}))
    require(len(orders) == 1, 'Different inventories')
    return summaries, actions


def read_csv(path):
    with path.open(encoding='utf-8-sig') as handle:
        return list(csv.DictReader(handle))


def archive_check(summaries, actions):
    references = HERE.parent / 'v6_倾角验证'
    adaptive = {int(row['seed']): row for row in read_csv(references / 'summary.csv')}
    decisions = {(int(row['seed']), int(row['step'])): row for row in read_csv(references / 'guided.csv')}
    fixed = {(row['group'], int(row['seed'])): row for row in
             read_csv(HERE.parent / 'v6_消融实验' / 'runs.csv')}
    checks, changes = [], []
    guided_fields = {'tool': 'tool', 'tilt_rad': 'tilt_rad', 'offset_rad': 'offset_rad',
                     'evaluations': 'evaluations', 'fixed_score': 'original', 'optimized_score': 'adapted'}
    metrics = ('first', 'completion', 'search_mm', 'readouts', 'failures', 'guided')
    for row in summaries:
        seed, group = row['seed'], row['group']
        if group != 'fixed_tilts':
            history = fixed[group, seed]
            change = dict(group=group, seed=seed)
            for metric in metrics:
                change['prior_' + metric] = history[metric]
                change['current_' + metric] = row[metric]
                change['delta_' + metric] = (None if row[metric] is None or not history[metric] else
                                             round(row[metric] - float(history[metric]), 8))
            changes.append(change)
        if group not in ('full', 'fixed_tilts'):
            continue
        previous = adaptive[seed] if group == 'full' else fixed['full', seed]
        fields = {metric: metric for metric in metrics}
        if group == 'full':
            fields.update(new_tilts='new_tilts', improved='better')
        errors = [name for name, other in fields.items() if row[name] is None or not previous[other]
                  or not np.isclose(row[name], float(previous[other]), rtol=0, atol=1e-8)]
        matched = None
        if group == 'full':
            matched = 0
            for action in actions:
                if action['group'] != group or action['seed'] != seed or not action['guided']:
                    continue
                prior = decisions.get((seed, action['step']))
                if prior and all(np.isclose(action[name], float(prior[other]), rtol=0, atol=1e-8)
                                 for name, other in guided_fields.items()):
                    matched += 1
                else:
                    errors.append('step_{}'.format(action['step']))
            if matched != sum(number == seed for number, step in decisions):
                errors.append('count')
        checks.append(dict(group=group, seed=seed, reference='tilt_validation' if group == 'full' else 'legacy_full',
                           fields=len(fields), matched_guided=matched, match=int(not errors),
                           mismatches=','.join(errors)))
    return checks, changes


def describe(summaries):
    result = []
    for group in GROUPS:
        rows = [row for row in summaries if row['group'] == group]
        totals = {key: sum(row[key] for row in rows) for key in
                  ('success', 'assembled', 'attempts', 'failures', 'force_events', 'guided',
                   'new_tilts', 'new_pairs', 'improved', 'evaluations')}
        result_row = dict(group=group, runs=len(rows), located=sum(row['first'] is not None for row in rows),
                          **totals)
        result_row['mean_score_delta'] = (round(sum(row['score_delta_sum'] for row in rows) /
                                                totals['guided'], 8) if totals['guided'] else None)
        result_row['max_evaluations'] = max(row['max_evaluations'] for row in rows)
        for name in ('assembled_at_first', 'steps_after_first', 'lost_after_first'):
            observed = [row[name] for row in rows if row[name] is not None]
            result_row[name + '_mean'] = round(float(np.mean(observed)), 6) if observed else None
        for key in METRICS + ('guided', 'retained', 'pivots', 'swept_count', 'free_samples', 'long_mm'):
            values = [row[key] for row in rows]
            result_row[key + '_mean'] = round(float(np.mean(values)), 6)
            if key in ('completion_capped', 'first_capped', 'search_mm', 'readouts'):
                result_row[key + '_sd'] = round(float(np.std(values, ddof=1)), 6)
                result_row[key + '_median'] = round(float(np.median(values)), 6)
                result_row[key + '_min'] = round(float(min(values)), 6)
                result_row[key + '_max'] = round(float(max(values)), 6)
        result.append(result_row)
    return result


def paired(summaries):
    lookup = {(row['group'], row['seed']): row for row in summaries}
    resamples = np.random.RandomState(BOOT_SEED).randint(len(SEEDS), size=(DRAWS, len(SEEDS)))
    effects, differences = [], []
    for name, weights in COMPARISONS.items():
        pairs = [dict(contrast=name, seed=seed) for seed in SEEDS]
        for metric in METRICS:
            values = np.array([sum(factor * lookup[group, seed][metric] for group, factor in weights.items())
                               for seed in SEEDS])
            values[np.abs(values) < 1e-8] = 0
            for pair, value in zip(pairs, values):
                pair[metric] = round(float(value), 8)
            lower, upper = np.percentile(values[resamples].mean(axis=1), [2.5, 97.5])
            leave_one_out = (values.sum() - values) / (len(values) - 1)
            effects.append(dict(contrast=name, metric=metric, mean=round(values.mean(), 6),
                                ci_low=round(lower, 6), ci_high=round(upper, 6), median=round(np.median(values), 6),
                                positive=int(sum(values > 0)), zero=int(sum(values == 0)),
                                negative=int(sum(values < 0)), loo_min=round(min(leave_one_out), 6),
                                loo_max=round(max(leave_one_out), 6), pairs=len(values),
                                draws=DRAWS, random_seed=BOOT_SEED, coefficients=json.dumps(weights)))
        differences.extend(pairs)
    return effects, differences


def figures(summaries, effects):
    from tempfile import TemporaryDirectory
    with TemporaryDirectory(dir=str(HERE)) as cache:
        os.environ['MPLCONFIGDIR'] = cache
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
        available = {entry.name for entry in font_manager.fontManager.ttflist}
        font = next(name for name in ('Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'SimSun')
                    if name in available)
        ink, muted, line = '#172F47', '#425F74', '#DDE6EC'
        colors = ['#087972', '#B75322', '#3374AA', '#76569B', '#556E87', '#556E87', '#556E87', '#AC5B3A']
        plt.rcParams.update({'font.family': font, 'axes.unicode_minus': False, 'font.size': 11,
                             'text.color': ink, 'axes.titlecolor': ink, 'xtick.color': muted,
                             'ytick.color': ink, 'axes.labelcolor': ink})

        def make_axes(title, subtitle, names, headings):
            figure, axes = plt.subplots(1, 2, figsize=(13.6, 6.6))
            figure.subplots_adjust(left=.19, right=.969, bottom=.105, top=.745, wspace=.20)
            figure.text(.038, .91, title, fontsize=19, weight='bold')
            figure.text(.038, .85, subtitle, fontsize=11, color=muted)
            for index, axis in enumerate(axes):
                axis.set_title(headings[index], fontsize=13, loc='left', pad=13, weight='bold')
                axis.set_ylim(len(names) - .55, -.55)
                axis.set_yticks(np.arange(len(names)))
                axis.set_yticklabels(names if index == 0 else [''] * len(names))
                axis.tick_params(length=0, pad=8)
                for spine in axis.spines.values():
                    spine.set_visible(False)
                axis.set_axisbelow(True)
                axis.grid(axis='x', color=line, lw=.8)
            return figure, axes

        figure, axes = make_axes('九工位装配  /  八组实验的逐场分布',
                                 '每行 10 个配对种子，圆点表示单场，菱形和右侧数字表示均值。横轴越靠左，成本越低。',
                                 [LABELS[group] for group in GROUPS], ['全装配步数', '贴板搜索平移  (mm)'])
        for axis, metric in zip(axes, ('completion_capped', 'search_mm')):
            for index, group in enumerate(GROUPS):
                values = [row[metric] for row in summaries if row['group'] == group]
                axis.scatter(values, index + np.linspace(-.195, .195, len(values)), s=29,
                             color=colors[index], alpha=.56, edgecolor='white', linewidths=.4)
                axis.scatter(np.mean(values), index, marker='D', s=87, color=colors[index],
                             edgecolor='white', linewidths=1.35, zorder=4)
                axis.text(1.015, index, '{:.1f}'.format(np.mean(values)), transform=axis.get_yaxis_transform(),
                          color=colors[index], va='center', fontsize=10, weight='bold')
            axis.axhline(3.5, color=line, lw=1.4)
            axis.margins(x=.055)
        figure.savefig(HERE / 'distributions.png', dpi=170, bbox_inches='tight', pad_inches=.25)
        plt.close(figure)

        keys = ['manifold_given_sweep', 'manifold_without_sweep', 'sweep_given_manifold',
                'sweep_without_manifold', 'joint', 'interaction', 'force', 'adaptive_tilt']
        names = ['流形（有扫掠）', '流形（无扫掠）', '扫掠（有流形）', '扫掠（无流形）',
                 '两项同时启用', '交互项', '流形中的力向', '自适应倾角']
        figure, axes = make_axes('同一种子内的成本差  /  正值表示节省',
                                 '点为平均差，线段为配对自助法 95% 区间。交互项为有扫掠时的流形节省量减去无扫掠时的节省量。',
                                 names, ['节省的装配总步数', '节省的贴板搜索平移  (mm)'])
        for axis, metric in zip(axes, ('completion_capped', 'search_mm')):
            axis.axvline(0, color=ink, lw=1.0, ls='--')
            for index, key in enumerate(keys):
                point = next(row for row in effects if row['metric'] == metric and row['contrast'] == key)
                tint = ['#087972', '#087972', '#3374AA', '#3374AA', '#76569B', '#76569B', '#556E87', '#AC5B3A'][index]
                axis.plot([point['ci_low'], point['ci_high']], [index, index], color=tint, lw=2.3)
                axis.scatter(point['mean'], index, s=78, color=tint, edgecolor='white', linewidth=1.2, zorder=3)
                axis.text(1.015, index, '{:+.1f}'.format(point['mean']), transform=axis.get_yaxis_transform(),
                          color=tint, va='center', fontsize=10, weight='bold')
            for divider in [1.5, 3.5, 5.5]:
                axis.axhline(divider, color=line, lw=1)
            axis.margins(x=.06)
        figure.savefig(HERE / 'paired_effects.png', dpi=170, bbox_inches='tight', pad_inches=.25)
        plt.close(figure)

        indexed = {(row['group'], row['seed']): row for row in summaries}
        figure, axes = make_axes('自适应倾角  /  当步评分与整场装配',
                                 '左图统计执行的流形动作中评分提高的比例。右图按种子比较完成九件装配的总步数，正值表示自适应更省步。',
                                 ['种子  {}'.format(seed) for seed in SEEDS],
                                 ['局部评分提高的动作占比  (%)', '固定三姿态步数 − 自适应步数'])
        axes[0].set_xlim(0, 103)
        axes[1].axvline(0, color=ink, lw=1)
        for index, seed in enumerate(SEEDS):
            current = indexed['full', seed]
            reference = indexed['fixed_tilts', seed]
            saved = reference['completion_capped'] - current['completion_capped']
            if current['guided']:
                fraction = current['improved'] / current['guided']
                axes[0].barh(index, 100 * fraction, color='#3374AA', height=.5)
            axes[0].text(1.015, index, '{improved}/{guided}'.format(**current),
                         transform=axes[0].get_yaxis_transform(), color=muted, va='center')
            tint = '#087972' if saved > 0 else ('#B75322' if saved < 0 else muted)
            axes[1].plot([0, saved], [index, index], lw=3, color=tint)
            axes[1].scatter(saved, index, s=55, color=tint, zorder=3)
            axes[1].text(1.015, index, '{:+d}'.format(saved) if saved else '0',
                         transform=axes[1].get_yaxis_transform(), color=tint, va='center')
        figure.savefig(HERE / 'tilt_by_seed.png', dpi=170, bbox_inches='tight', pad_inches=.25)
        plt.close(figure)


def main():
    summaries, actions = read_data()
    checks, changes = archive_check(summaries, actions)
    grouped = describe(summaries)
    effects, differences = paired(summaries)
    csv_out('runs.csv', summaries)
    csv_out('actions.csv', actions)
    csv_out('summary.csv', grouped)
    csv_out('paired_effects.csv', effects)
    csv_out('paired_differences.csv', differences)
    csv_out('archive_check.csv', checks)
    csv_out('vs_prior.csv', changes)
    print('{} runs, {} actions, {} matched archive rows out of {}'.format(
        len(summaries), len(actions), sum(item['match'] for item in checks), len(checks)))
    for row in grouped:
        print('{group:16s} success {success}  first {first_capped_mean:.1f}  done {completion_capped_mean:.1f}'
              '  search {search_mm_mean:.1f}  readouts {readouts_mean:.1f}  failures {failures}'.format(**row))
    figures(summaries, effects)


if __name__ == '__main__':
    main()
