"""根据同一套 STL 与实测动作记录生成 v5 图表、动图和中文报告。"""

import os
import re
from base64 import b64encode
from html import escape
from io import BytesIO
from pathlib import Path
from statistics import median

os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parent / '.matplotlib'))

import numpy as np
from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.patches import Polygon
from PIL import Image, ImageDraw

if __package__:
    from . import stl_views_v5 as view
    from .stl_contact_v5 import moved
else:
    import stl_views_v5 as view
    from stl_contact_v5 import moved


REPORT_NAME = 'current_IG_assembly_sweep_v5_实验分析报告.md'
BLUE, TEAL, AMBER, RED, GREY = '#346997', view.SINGLE, view.MULTIPLE, '#ae4d51', '#627486'
CHARTS = (
    ('stl_assembly_progress.png', '定位、装配与不确定度'),
    ('stl_seed_variability.png', '各随机种子的动作与探索成本'),
    ('stl_assembly_targets.png', '各工位成功次数和单轴、多轴累计装配率'),
    ('uncertainty_components.png', '不确定度各分量随动作的变化'),
    ('localization_reliability.png', '定位误差和全定位比例'),
    ('swept_space_comparison.png', '接触点、扫掠自由空间及触觉读数'),
    ('assembly_utility_comparison.png', '三类候选动作的效用'),
    ('assembly_ig_diagnostics.png', '装配成功概率、反馈信息增益和实际结果'),
    ('spiral_search_diagnostics.png', '螺旋检验次数与累计搜索距离'),
    ('rotation_costs.png', '接触偏转和装配接近成本'),
    ('tool_switching_audit.png', '各场次的工具切换及实际装配步骤'),
    ('stl_scene.png', '实际探索落点及成功装配位置'),
    ('v5_stage_decomposition.png', '全定位后的装配进度与各工具探索次数'),
)


def _success_steps(row):
    return {action['kind']: step for step, action in enumerate(row['actions'], 1)
            if action['mode'] == 'assembly' and action['success']}


def _verified_insertions(rows, targets):
    measurements = []
    for row in rows:
        for step, action in enumerate(row['actions'], 1):
            if action['mode'] != 'assembly' or not action['success']:
                continue
            target = targets[action['kind']]
            pose = action['executed_pose']
            observed = action['approach_end']
            expected = np.r_[target['board_center'], -target['depth']]
            distance = float(np.linalg.norm(observed[:3] - expected))
            order = target['order']
            period = 360. / max(1, order)
            angle = abs((np.degrees(observed[5]) + .5 * period) % period - .5 * period) if order else 0.
            if (np.max(abs(observed - pose)) > 2.e-6 or np.max(abs(observed[3:5])) > 1.e-8
                    or abs(observed[2] - expected[2]) > 2.e-6 or distance >= 1. or angle >= 5.):
                raise ValueError('成功装配未通过深度与位姿核验，seed {}，第 {} 步'.format(row['seed'], step))
            measurements.append((row['seed'], step, target['kind'], distance, angle))
    return measurements


def _validate(rows, targets, peg, board):
    if not rows or len({row['seed'] for row in rows}) != len(rows):
        raise ValueError('种子记录为空或重复')
    number = len(targets)
    kinds = set(range(number))
    if (number != peg['body_count'] or [target['kind'] for target in targets] != list(range(number))
            or {target['source_index'] for target in targets} != kinds
            or any(len(target['holes']) != len(target['tips']) for target in targets)):
        raise ValueError('STL 夹持件、工位及轴孔对应关系不一致')
    for row in rows:
        if (len(row['scene']) != number or sorted(row['tool_order']) != sorted(kinds)
                or any(action['kind'] not in kinds for action in row['actions'])):
            raise ValueError('工位数量或夹持件库存与 STL 不一致，seed {}'.format(row['seed']))
        for key, milestone, final in (('located', 'first', 'final_located'),
                                      ('assembled', 'completion', 'assembled_count')):
            curve = np.asarray(row[key])
            hits = np.flatnonzero(curve == number)
            if (len(curve) != row['budget'] + 1 or curve[0] != 0 or curve[-1] != row[final]
                    or not np.all((curve >= 0) & (curve <= number))
                    or (int(hits[0]) if len(hits) else None) != row[milestone]):
                raise ValueError('目标数或完成步序与曲线不一致，seed {}'.format(row['seed']))
        steps = _success_steps(row)
        if row['source_hashes'] != (peg['sha256'], board['sha256']):
            raise ValueError('数据源与审核几何不符')
        if (len(steps) != row['assembled_count'] or sorted(steps) != row['completed_kinds']
                or row['attempts'] - row['failures'] != len(steps)
                or row['exploration_steps'] + row['attempts'] != len(row['actions'])
                or len(row['actions']) != len(row['decisions'])
                or len(row['actions']) != (row['completion'] or row['budget'])
                or (row['completion'] is not None) != (len(steps) == len(targets))):
            raise ValueError('动作与库存记录不一致，seed {}'.format(row['seed']))
        if not np.array_equal(np.flatnonzero(np.diff(row['assembled'])) + 1, sorted(steps.values())):
            raise ValueError('逐步装配曲线与成功动作不一致')
        for site, target in zip(row['scene'], targets):
            expected = np.r_[target['board_center'], -target['depth'], 0., 0., 0.]
            if site['kind'] != target['kind'] or not np.allclose(site['pose'], expected):
                raise ValueError('不同种子之间面板发生变化')


def _panels(labels, width=13.):
    figure = Figure(figsize=(width, 4.1), constrained_layout=True)
    axes = figure.subplots(1, len(labels), squeeze=False).ravel()
    for axis, title in zip(axes, labels):
        axis.set_title(title, loc='left', fontsize=13, pad=13, color=view.INK, fontweight='bold')
        axis.grid(axis='y', alpha=.24)
        axis.set_axisbelow(True)
        axis.spines['top'].set_visible(False)
        axis.spines['right'].set_visible(False)
        axis.spines['left'].set_color('#b5c4cc')
        axis.spines['bottom'].set_color('#b5c4cc')
    return figure, axes


def _save(figure, files, index):
    buffer = BytesIO()
    figure.savefig(buffer, format='png', dpi=165, facecolor='white')
    files[CHARTS[index][0]] = buffer.getvalue()
    figure.clear()


def _band(axis, history, color, title=None):
    history = np.asarray(history, float)
    counts = np.sum(np.isfinite(history), axis=0)
    keep = counts > 0
    if not np.any(keep):
        axis.text(.5, .5, '无可用估计', transform=axis.transAxes, ha='center')
        return
    steps = np.arange(history.shape[1])[keep]
    lower, upper = np.nanquantile(history[:, keep], [.25, .75], axis=0)
    axis.fill_between(steps, lower, upper, color=color, alpha=.15, lw=0.)
    axis.plot(steps, np.nanmean(history[:, keep], axis=0), color=color, lw=2., label=title or '均值')
    axis.set(xlabel='高层动作序号', xlim=(0, max(1, history.shape[1] - 1)))


def _series(rows, last, key, cumulative=False):
    result = []
    for row in rows:
        data = [action.get(key, 0.) for action in row['actions']]
        if cumulative:
            data = np.cumsum(data)
        initial = np.nan if key.startswith('error_') else 0.
        result.append(np.pad(np.r_[initial, data], (0, last - len(data)), mode='edge'))
    return np.asarray(result)


def _charts(rows, targets, representative, board, files):
    last = max(len(row['actions']) for row in rows)
    seeds = [str(row['seed']) for row in rows]
    figure, axes = _panels(['已定位目标数', '已装配目标数', '总体不确定度'])
    for axis, key, color in zip(axes, ('located', 'assembled', 'risk'), (BLUE, TEAL, AMBER)):
        _band(axis, [row[key][:last + 1] for row in rows], color)
        axis.set_ylim(-.04, 1.04 if key == 'risk' else len(targets) + .35)
    axes[0].set_yticks(range(len(targets) + 1))
    axes[1].set_yticks(range(len(targets) + 1))
    _save(figure, files, 0)

    figure, axes = _panels(['动作构成（步）', '贴板搜索平移（mm）', '探索触觉读数（次）'])
    bottom = np.zeros(len(rows))
    for key, color, label in (('exploration_steps', BLUE, '探索'), ('failures', RED, '试装失败'),
                              ('assembled_count', TEAL, '试装成功')):
        values = np.array([row[key] for row in rows])
        axes[0].bar(seeds, values, bottom=bottom, color=color, label=label)
        bottom += values
    axes[0].set_ylim(0, 1.22 * max(bottom))
    axes[0].legend(ncol=3, loc='upper center', frameon=False, fontsize=8)
    axes[1].bar(seeds, [row['contact_search_translation'] for row in rows], color=BLUE)
    axes[2].bar(seeds, [row['physical_readouts'] for row in rows], color=TEAL)
    for axis in axes:
        axis.set_xlabel('随机种子')
    _save(figure, files, 1)

    finish = [_success_steps(row) for row in rows]
    figure, axes = _panels(['各目标装配成功场数', '各类目标累计成功比例'])
    for target in targets:
        kind = target['kind']
        count = sum(kind in result for result in finish)
        axes[0].bar(kind + 1, count, color=view.color_for(target))
        axes[0].text(kind + 1, count + .15, str(count), ha='center')
    axes[0].set(xlabel='工位编号', xticks=np.arange(1, len(targets) + 1), ylim=(0, len(rows) * 1.16 + .25))
    for multiple, label, color in ((False, '单轴', TEAL), (True, '多轴', AMBER)):
        kinds = [target['kind'] for target in targets if (len(target['holes']) > 1) == multiple]
        hits = [result[kind] for kind in kinds for result in finish if kind in result]
        cumulative = np.cumsum(np.bincount(np.asarray(hits, int), minlength=last + 1))
        axes[1].step(np.arange(last + 1), cumulative / (len(kinds) * len(rows)),
                     where='post', color=color, lw=2., label=label)
    axes[1].set(xlabel='高层动作序号', ylim=(-.02, 1.03))
    axes[1].legend(loc='lower right', frameon=False)
    _save(figure, files, 2)

    figure, axes = _panels(['缺失和未解释分量', '关联、位姿及分组分量'])
    for number, key, label, color in ((0, 'missing', '目标缺失', BLUE), (0, 'unexplained', '未解释接触', AMBER),
                                      (1, 'association', '接触关联', BLUE), (1, 'pose', '位姿', TEAL),
                                      (1, 'partition', '分组分歧', AMBER)):
        history = [[entry[key] for entry in row['uncertainty'][:last + 1]] for row in rows]
        _band(axes[number], history, color, label)
    for axis in axes:
        axis.legend(frameon=False, loc='upper right')
        axis.set_ylim(-.025, 1.05)
    _save(figure, files, 3)

    figure, axes = _panels(['平均中心误差（mm）', '对称等价角误差（度）', '全定位场次占比'])
    for axis, key, limit in zip(axes, ('error_mm', 'error_deg'), (1., 5.)):
        _band(axis, _series(rows, last, key), BLUE)
        axis.axhline(limit, ls='--', lw=1.25, color=RED, label='单件阈值')
        axis.legend(frameon=False, loc='upper right')
    axes[2].plot(np.mean([row['located'][:last + 1] == len(targets) for row in rows], axis=0), color=TEAL, lw=2.)
    axes[2].set(xlim=(0, last), xlabel='高层动作序号', ylim=(-.02, 1.03))
    _save(figure, files, 4)

    figure, axes = _panels(['累计去重接触点', '累计自由体积（cm³）', '累计探索触觉读数'])
    _band(axes[0], _series(rows, last, 'retained_count'), BLUE)
    _band(axes[1], _series(rows, last, 'free_count') * 2.**3 / 1000., TEAL)
    _band(axes[2], _series(rows, last, 'physical_readouts', True), AMBER)
    _save(figure, files, 5)

    decisions = representative['decisions']
    steps = np.arange(1, len(decisions) + 1)
    figure, axes = _panels(['全局与局部探索效用', '探索和装配的仲裁'])
    for number, key, label, color in ((0, 'global_utility', '全局探索', BLUE), (0, 'local_utility', '局部探索', AMBER),
                                      (1, 'exploration_utility', '探索', BLUE), (1, 'assembly_utility', '装配', TEAL)):
        axes[number].plot(steps, [entry[key] for entry in decisions], color=color, label=label, lw=1.4)
    for axis in axes:
        axis.set_xlabel('种子 {} 的高层动作序号'.format(representative['seed']))
        axis.legend(frameon=False, loc='best')
    _save(figure, files, 6)

    figure, axes = _panels(['试装前的成功概率估计', '二值反馈信息增益（nat）'])
    for success, label, color in ((True, '试装成功', TEAL), (False, '试装失败', RED)):
        selected = [entry for row in rows for action, entry in zip(row['actions'], row['decisions'])
                    if action['mode'] == 'assembly' and bool(action['success']) == success]
        for axis, key in zip(axes, ('probability', 'binary_mi')):
            axis.scatter([entry['step'] for entry in selected], [entry[key] for entry in selected],
                         color=color, alpha=.66, s=20, label=label)
            axis.set_xlabel('高层动作序号')
    for axis in axes:
        axis.legend(frameon=False)
        axis.set_xlim(0, last + 1)
    _save(figure, files, 7)

    figure, axes = _panels(['累计螺旋位置检验次数', '累计平面螺旋距离（mm）'])
    _band(axes[0], _series(rows, last, 'spiral_queries', True), BLUE)
    _band(axes[1], _series(rows, last, 'spiral_distance', True), AMBER)
    _save(figure, files, 8)

    figure, axes = _panels(['偏转读数（次）', '累计角行程（度）', '偏转阶段往复平移（mm）'])
    for axis, key, factor, color in zip(axes, ('rotation_queries', 'rotation_radians', 'rotation_translation'),
                                        (1., 180. / np.pi, 1.), (BLUE, TEAL, AMBER)):
        axis.bar(seeds, [factor * row[key] for row in rows], color=color)
        axis.set_xlabel('随机种子')
    _save(figure, files, 9)

    figure = Figure(figsize=(12., 5.2), constrained_layout=True)
    axis = figure.subplots()
    for index, row in enumerate(rows):
        previous = 0
        for kind in row['tool_order']:
            if previous >= len(row['actions']):
                break
            end = finish[index].get(kind, len(row['actions']))
            axis.barh(index, end - previous, left=previous, height=.73, color=view.color_for(targets[kind]),
                      alpha=.8 if kind in finish[index] else .28, edgecolor='white')
            if end - previous > .026 * last:
                axis.text((previous + end) * .5, index, '{:02d}'.format(kind + 1), va='center',
                          ha='center', color='white' if kind in finish[index] else view.INK, fontsize=9)
            previous = end
    axis.set(yticks=np.arange(len(rows)), yticklabels=seeds, ylabel='随机种子', xlabel='高层动作序号',
             xlim=(0, last), title='工具持有阶段及工位编号    青色为单轴，橙色为多轴，浅色为未完成阶段')
    axis.invert_yaxis()
    _save(figure, files, 10)

    figure, axes = _panels(['探索的目标落点', '按实际成功位姿叠加插入端'], width=12.)
    figure.set_size_inches(12., 5.9)
    for axis in axes:
        axis.grid(False)
        axis.add_patch(Polygon(board['outline'], color='#e5edf2'))
        for target in targets:
            for hole in target['holes']:
                axis.add_patch(Polygon(hole + target['board_center'], facecolor='white', edgecolor='#7797ad'))
        axis.set(aspect='equal', xlim=(0., board['width']), ylim=(0., board['height']), xlabel='X（mm）', ylabel='Y（mm）')
    for number, action in enumerate(representative['actions'], 1):
        target = targets[action['kind']]
        if action['mode'] == 'explore':
            path = action.get('contact_search_targets', [])
            if len(path):
                axes[0].plot(path[:, 0], path[:, 1], color=GREY, lw=.6, alpha=.42)
            axes[0].scatter(*action['target_xy'], color=BLUE if action['exploration_scope'] == 'global' else AMBER,
                            s=11, alpha=.78)
        elif action['success']:
            pose = action['executed_pose']
            for tip in target['tips']:
                footprint = moved(np.c_[tip, np.zeros(len(tip))], pose)[:, :2]
                axes[1].add_patch(Polygon(footprint, color=view.color_for(target)))
            center = target['board_center']
            axes[1].text(center[0], center[1] + np.vstack(target['holes'])[:, 1].max() + 3.,
                         '第 {} 步'.format(number), ha='center', fontsize=8)
    _save(figure, files, 11)

    figure, axes = _panels(['各场首次全定位与全装配步序', '不同夹持件的探索动作数'])
    plotted_labels = set()
    for index, row in enumerate(rows):
        start, end = row['first'], row['completion']
        if start is not None and end is not None:
            axes[0].plot([start, end], [index, index], color='#c3d2dc', lw=3., zorder=1)
        for value, color, label, marker in ((start, BLUE, '首次全定位', 'o'), (end, TEAL, '全装配', 's')):
            if value is not None:
                axes[0].scatter(value, index, color=color, label=label if label not in plotted_labels else None,
                                marker=marker, s=39, zorder=2)
                plotted_labels.add(label)
    axes[0].set(yticks=np.arange(len(rows)), yticklabels=seeds, ylabel='随机种子', xlabel='高层动作序号',
                xlim=(0., 1.05 * last))
    axes[0].invert_yaxis()
    if plotted_labels:
        axes[0].legend(frameon=False, loc='lower left')
    ordering = representative['tool_order']
    counts = [sum(action['mode'] == 'explore' and action['kind'] == kind
                  for row in rows for action in row['actions']) for kind in ordering]
    positions = np.arange(len(ordering))
    axes[1].bar(positions, counts, color=[view.color_for(targets[kind]) for kind in ordering])
    axes[1].set(xticks=positions, xticklabels=['{:02d}'.format(kind + 1) for kind in ordering],
                xlabel='按换件次序排列的工位编号', ylabel='探索动作合计（步）',
                ylim=(0., max(1., max(counts) * 1.15)))
    for position, count in zip(positions, counts):
        axes[1].text(position, count + .016 * max(counts), str(count), ha='center')
    _save(figure, files, 12)


def _representative(rows):
    achieved = max(row['assembled_count'] for row in rows)
    candidates = [row for row in rows if row['assembled_count'] == achieved]
    middle = median(len(row['actions']) for row in candidates)
    return min(candidates, key=lambda row: (abs(len(row['actions']) - middle), row['seed']))


def _replay(row, targets, board):
    """按已执行的接近轨迹和贴板搜索轨迹采样，回放时不插入额外的试装。"""
    actions = row['actions']
    selected = {step for step, action in enumerate(actions) if action.get('success')}
    for mode, limit in (('explore', 9), ('assembly', 4)):
        pool = [step for step, action in enumerate(actions) if action['mode'] == mode and not action.get('success')]
        if pool:
            selected.update(pool[index] for index in np.linspace(0, len(pool) - 1, min(limit, len(pool))).astype(int))
    palette_mode = Image.Palette.ADAPTIVE if hasattr(Image, 'Palette') else Image.ADAPTIVE
    frames, delays, complete = [], [], set()
    focus = np.array([board['width'] * .5, board['height'] * .5, 28.])

    def render(step, target, pose, status, delay):
        page = Image.new('RGB', (1080, 660), view.PAPER)
        draw = ImageDraw.Draw(page)
        objects = [(board['triangles'], view.BOARD)]
        at_end = target is None and step > 0
        if target is not None:
            objects.append((moved(target['tool'], pose), view.color_for(target)))
        elif at_end:
            for action in actions:
                if action.get('success'):
                    installed = targets[action['kind']]
                    objects.append((moved(installed['tool'], action['approach_end']), view.color_for(installed)))
        model = view.mesh_view(objects, (690, 610), azimuth=18., elevation=43., scale=1.49, focus=focus)
        page.paste(model, (0, 40), model.getchannel('A'))
        view.label(draw, (32, 38), 'STL 装配回放   /   种子 {}'.format(row['seed']), 26, bold=True)
        draw.rounded_rectangle((708, 24, 1054, 636), radius=18, fill='white', outline=view.LINE, width=1)
        view.label(draw, (734, 62), '第 {} 步   /   {} 步'.format(step, len(actions)), 21, view.MUTED)
        view.label(draw, (734, 112), status, 28, bold=True)
        name = '{:02d}   {}'.format(target['kind'] + 1, target['name']) if target is not None else '九个工位'
        view.label(draw, (734, 160), '成功位姿叠加' if at_end else name, 22, view.MUTED)
        view.label(draw, (734, 218), '已装配    {} / {}'.format(len(complete), len(targets)), 24, TEAL, True)
        for item in targets:
            number = item['kind']
            left = 734 + (number % 3) * 101
            top = 254 + (number // 3) * 94
            done = number in complete
            held = target is not None and target['kind'] == number
            draw.rounded_rectangle((left, top, left + 89, top + 81), radius=9,
                                   fill=TEAL if done else '#eef3f6', outline=AMBER if held else view.LINE, width=3)
            view.label(draw, (left + 44, top + 40), '{:02d}'.format(number + 1), 25,
                       'white' if done else view.INK, True, 'mm')
        if target is not None:
            depth_label = '轴尖参考高度  {:.1f} mm'.format(pose[2])
        else:
            depth_label = '左图汇总全部成功位姿' if at_end else '面板上表面高度为 0 mm'
        view.label(draw, (734, 561), depth_label, 17, view.MUTED)
        view.label(draw, (734, 596), '绿色工位表示已通过装配检验', 17, view.MUTED)
        frames.append(page.convert('P', palette=palette_mode, colors=160))
        delays.append(delay)

    render(0, None, None, '初始面板', 780)
    for index in sorted(selected):
        action = actions[index]
        target = targets[action['kind']]
        if action['mode'] == 'assembly':
            start, end = action['approach_start'], action['approach_end']
            for fraction in np.linspace(0., 1., 11 if action['success'] else 5)[:-1]:
                render(index + 1, target, start + fraction * (end - start), '装配接近', 70)
            if action['success']:
                complete.add(action['kind'])
            render(index + 1, target, end, '装配成功' if action['success'] else '试装未通过', 610)
        else:
            path = action['search_path']
            for position in np.linspace(0, len(path) - 1, min(6, len(path))).astype(int):
                render(index + 1, target, path[position], '贴板探索', 110)
    if complete != set(row['completed_kinds']):
        raise ValueError('回放未覆盖全部成功记录')
    render(len(actions), None, None, '全部装配完成' if row['assembly_complete'] else '动作预算用完', 1400)
    buffer = BytesIO()
    frames[0].save(buffer, format='GIF', save_all=True, append_images=frames[1:], duration=delays,
                   loop=0, disposal=2, optimize=False)
    return buffer.getvalue()


def _mean(values):
    return '{:.1f}'.format(float(np.mean(values))) if len(values) else '—'


def _result_header(rows, targets):
    """按独立夹持件计数，工位、孔数和试装次数分别统计。"""
    number, count = len(targets), len(rows)
    holes = sum(len(target['holes']) for target in targets)
    single, twin, triple = (sum(len(target['holes']) == axes for target in targets) for axes in (1, 2, 3))
    reached = sum(row['assembled_count'] for row in rows)
    attempts = sum(row['attempts'] for row in rows)
    finishes = [row['completion'] for row in rows if row['completion'] is not None]
    localized = [row['first'] for row in rows if row['first'] is not None]
    return [
        '# v5 单轴与多轴混合装配实验（每场 {} 件）'.format(number),
        '',
        '**每场共 {} 个装配目标。** {} 件夹持物中有 {} 件单轴件、{} 件双轴件和 {} 件三轴件，'
        '对应面板上的 {} 个通孔。多轴件整体配准，所有轴同时插入后计为装配成功 1 件。'.format(
            number, number, single, twin, triple, holes),
        '',
        '{} 场实验中，{} 场实现全部目标同时定位，{} 场完成全部装配。'
        '累计完成 **{}/{} 件**。共试装 {} 次，其中 {} 次失败，重复试装不增加目标数。'.format(
            count, len(localized), len(finishes), reached, number * count, attempts, attempts - reached),
        '',
        '| 指标 | 结果 |',
        '|---|---:|',
        '| 每场装配目标数 | {} 件 |'.format(number),
        '| 全装配率（每场 {0}/{0} 件） | {1}/{2}（{3:.1%}） |'.format(number, len(finishes), count, len(finishes) / count),
        '| 全定位率（同时定位 {0}/{0} 件） | {1}/{2}（{3:.1%}） |'.format(number, len(localized), count, len(localized) / count),
        '| 首次全定位平均步数 | {} |'.format(_mean(localized)),
        '| 全装配平均步数 | {} |'.format(_mean(finishes)),
        '| 全装配步数中位数 | {} |'.format(median(finishes) if finishes else '—'),
        '| 单次试装成功率 | {} |'.format('{}/{}（{:.1%}）'.format(reached, attempts, reached / attempts)
                                     if attempts else '无试装'),
    ]


def _axis_totals(targets, by_kind, count):
    lines = ['', '| 夹持件类型 | 每场件数 | 每场对应通孔数 | 累计成功件数 / 目标件数 |',
             '|---|---:|---:|---:|']
    for axes, name in ((1, '单轴件'), (2, '双轴件'), (3, '三轴件')):
        kinds = [target['kind'] for target in targets if len(target['holes']) == axes]
        lines.append('| {} | {} | {} | {}/{} |'.format(name, len(kinds), axes * len(kinds),
                                                       sum(by_kind[kind] for kind in kinds), count * len(kinds)))
    lines.append('| 合计 | {} | {} | {}/{} |'.format(len(targets), sum(len(t['holes']) for t in targets),
                                                   sum(by_kind), count * len(targets)))
    multi = [t['kind'] for t in targets if len(t['holes']) > 1]
    lines.extend(['', '双轴件和三轴件合计每场 {} 件，{} 场共完成 {}/{} 件多轴装配。'.format(
        len(multi), count, sum(by_kind[kind] for kind in multi), len(multi) * count)])
    return lines


def _per_seed_table(rows, number):
    lines = []
    lines.extend(['', '## 逐场结果', '', '每个种子使用相同的 STL 和工具库存，探索候选次序受种子影响。'
                  '每场最多 {} 个高层动作，未达到的里程碑用“—”表示。'.format(rows[0]['budget']),
                  '', '| 种子 | 首次全定位步序 | 全装配步序 | 末步定位（件） | 完成装配（件） | 探索步数 | 试装次数 | 失败次数 | 搜索平移（mm） | 探索读数 |',
                  '|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for row in rows:
        lines.append('| {} | {} | {} | {}/{} | {}/{} | {} | {} | {} | {:.1f} | {} |'.format(
            row['seed'], row['first'] or '—', row['completion'] or '—', row['final_located'], number,
            row['assembled_count'], number, row['exploration_steps'], row['attempts'], row['failures'],
            row['contact_search_translation'], row['physical_readouts']))
    return lines


def _markdown(rows, representative, targets, peg, board):
    finishes = [row['completion'] for row in rows if row['completion'] is not None]
    reached = sum(row['assembled_count'] for row in rows)
    count = len(rows)
    number = len(targets)
    completed = [_success_steps(row) for row in rows]
    lines = _result_header(rows, targets)
    for key, name in (('exploration_steps', '探索动作数'), ('attempts', '试装次数'), ('failures', '试装失败次数'),
                      ('contact_search_translation', '贴板搜索平移（mm）'), ('physical_readouts', '探索触觉读数'),
                      ('retained_points', '保留接触点数')):
        lines.append('| 每场平均{} | {} |'.format(name, _mean([row[key] for row in rows])))
    lines.extend(_per_seed_table(rows, number))
    lines.extend(['', '## 结果解读', ''])
    if finishes:
        fastest = min(finishes)
        longest = max(finishes)
        lines.append('在完成全部装配的场次中，最快用 {} 步，最慢用 {} 步。'.format(fastest, longest))
    delays = [row['completion'] - row['first'] for row in rows if row['completion'] and row['first']]
    if delays:
        lines.append('从首次全定位到完成装配平均还需 {} 步，范围为 {} 到 {} 步。'
                     '首次全定位由真值离线评估，策略仍需积累可用于试装的证据并按库存顺序逐件确认。'.format(
                         _mean(delays), min(delays), max(delays)))
    counts = [sum(action['mode'] == 'explore' and action['kind'] == target['kind']
                  for row in rows for action in row['actions']) for target in targets]
    main_tools = np.argsort(counts)[::-1][:2]
    if sum(counts):
        lines.extend(['', '共执行 {} 步探索，其中持有{}时执行 {} 步，持有{}时执行 {} 步，合计占 {:.1%}。'
                      '这反映了工具使用顺序和接触证据的积累过程。一个工具的探索也会为其他工位提供定位证据。'.format(
                          sum(counts), targets[main_tools[0]]['name'], counts[main_tools[0]],
                          targets[main_tools[1]]['name'], counts[main_tools[1]],
                          sum(counts[index] for index in main_tools) / sum(counts))])
    failures = [(row, step, action) for row in rows for step, action in enumerate(row['actions'], 1)
                if action['mode'] == 'assembly' and not action['success']]
    direct = sum(action.get('success') and action['spiral_queries'] == 1
                 for row in rows for action in row['actions'] if action['mode'] == 'assembly')
    lines.extend(['', '共 {} 次成功试装，其中 {} 次在名义位姿首次检验时命中，{} 次经螺旋修正后命中。'.format(
        reached, direct, reached - direct)])
    if failures:
        lines.extend(['', '各次失败试装按名义落点所在的公开分区复核，表中距离按落点到正确工位中心计算。', '',
                      '| 种子 | 失败步序 | 夹持件 | 落点所在工位 | 偏离正确中心（mm） | 螺旋检验次数 | 该件成功步序 |',
                      '|---:|---:|---|---|---:|---:|---:|'])
        offsets = []
        for row, step, action in failures:
            held = targets[action['kind']]
            point = action['pose'][:2]
            column, level = np.searchsorted([80., 150.], point)
            location = targets[(2 - level) * 3 + column]
            offsets.append(float(np.linalg.norm(point - held['board_center'])))
            lines.append('| {} | {} | {} | {:02d} {} | {:.1f} | {} | {} |'.format(
                row['seed'], step, held['name'], location['kind'] + 1, location['name'], offsets[-1],
                action['spiral_queries'], _success_steps(row).get(held['kind'], '—')))
        if min(offsets) > 4.:
            lines.extend(['', '每次失败的初始落点与正确中心相差至少 {:.1f} mm，超出 3 mm 螺旋半径和 1 mm 中心容差'
                          '可覆盖的范围。这些失败来自早期工位识别偏差，局部平移无法修正。'.format(min(offsets))])
    lines.extend(['', '## 按工位和轴数分析', '',
                  '工位编号从 01 到 {:02d}，每行对应一件夹持物。多轴件的各根轴共享同一位姿。'.format(number),
                  '', '| 工位 | 夹持件 | 轴数 | 插入深度（mm） | 最小端面间隙（mm） | 成功场数 | 首次成功平均步序 | 试装总次数 |',
                  '|---:|---|---:|---:|---:|---:|---:|---:|'])
    for target in targets:
        kind = target['kind']
        hits = [result[kind] for result in completed if kind in result]
        trials = sum(action['mode'] == 'assembly' and action['kind'] == kind
                     for row in rows for action in row['actions'])
        lines.append('| {:02d} | {} | {} | {:.0f} | {:.3f} | {}/{} | {} | {} |'.format(
            kind + 1, target['name'], len(target['holes']), target['depth'], min(target['gaps']),
            len(hits), count, _mean(hits), trials))
    by_kind = [sum(target['kind'] in result for result in completed) for target in targets]
    lines.extend(_axis_totals(targets, by_kind, count))
    measurements = _verified_insertions(rows, targets)
    if measurements:
        maximum_position = max(measurements, key=lambda entry: entry[3])
        maximum_angle = max(measurements, key=lambda entry: entry[4])
        lines.extend(['', '## 成功位姿复核', '',
                      '逐次比对螺旋命中位姿与三维网格接近的实际停止位姿。'
                      '共 {} 次成功记录通过插入深度和位姿复核。最大中心误差为 {:.3e} mm'
                      '（种子 {}，工位 {:02d}），最大对称等价角误差为 {:.3e}°（种子 {}，工位 {:02d}）。'
                      '此处只统计成功位姿，包含螺旋搜索的修正量。'.format(
                          len(measurements), maximum_position[3], maximum_position[0], maximum_position[2] + 1,
                          maximum_angle[4], maximum_angle[0], maximum_angle[2] + 1),
                      '', '| 工位 | 成功次数 | 中心误差均值（mm） | 最大中心误差（mm） | 最大等价角误差（°） |',
                      '|---|---:|---:|---:|---:|'])
        for target in targets:
            measured = [record for record in measurements if record[2] == target['kind']]
            if measured:
                lines.append('| {:02d} {} | {} | {:.2e} | {:.2e} | {:.2e} |'.format(
                    target['kind'] + 1, target['name'], len(measured),
                    np.mean([entry[3] for entry in measured]), max(entry[3] for entry in measured),
                    max(entry[4] for entry in measured)))
    lines.extend(['', '### 实验边界', '',
                  '接触点来自确定性的三角网格相交计算，未额外引入传感噪声、摩擦、加工公差或执行器误差。'
                  '模板与仿真面板取自同一几何来源，且已知板面法向和目标插入深度，因此成功位姿的微小数值残差'
                  '只说明仿真中的几何一致性。实际装配精度仍需实物实验测量。'
                  '全部种子共用一块固定面板，成功率反映此次布局下的重复表现。',
                  '', '夹持件按工具前端宽度和轴向跨度评分排序。只有当前件完成后才更换夹持件，'
                  '后续工位可能尚未获得试装机会。首次成功步序包含先前工位耗时，不能用它单独判断某一几何的装配难度。',
                  '', '## 场景、配准和装配判据', '',
                  '面板直接读取 peg_board.stl 的 {:,} 个三角面，外形尺寸为 {:.0f} × {:.0f} × {:.0f} mm。'
                  '板面平移至 z = 0，保留原始圆角、13 个通孔和孔壁。'
                  '探索范围为 {:.0f} × {:.0f} mm。peg.stl 共 {:,} 个三角面，按连通性提取九件夹持物。'.format(
                      board['triangle_count'], board['width'], board['height'], board['thickness'],
                      rows[0]['scene_width'], rows[0]['scene_height'], peg['triangle_count']),
                  '', '采用已知板面法向、轴段长度和 3 × 3 粗分区。沿 X、Y 方向的分界均为 80、150 mm。'
                  '每个分区收集实测触点，用轮廓到接触点的有符号距离与已测自由空间共同拟合。'
                  '多轴件的全部轮廓共用同一平移与偏航，并以一对一指派匹配库存。'
                  '圆轴仅考察轴向，其他零件按截面旋转对称性计算等价角误差。',
                  '', '高层沿用 v4 的探索与装配效用仲裁、先试滑后偏转、扫掠和装配反馈。'
                  '多轴件每条轴都要有轮廓支撑才提出装配候选。全定位要求全部目标同时满足中心误差小于 1 mm、'
                  '等价角误差小于 5°且角色正确。试装还要在最大半径 3 mm 的平面螺旋中找到通过整件三维网格'
                  '连续插入检测的位姿。等截面单轴件按板厚插入 50 mm，多轴件以连接座到达板面为准。'
                  '成功后锁定该目标，沿用 v4 的固定孔板，已完成件不作为后续探索的障碍物。',
                  '', '![原始夹持件和名义装配姿态](stl_overview.png)', '',
                  '![装配面板](stl_panel.png)', '', '![九件夹持物](stl_pegs.png)', '',
                  '![插入端和孔口的名义配合](stl_fit.png)', '',
                  '## 装配过程', '',
                  '选取完成件数最多的场次中，实际动作数最接近中位数的种子 {}，并列时取较小种子。'
                  '动图展示该场全部 {} 件成功装配的过程，并选取部分贴板探索轨迹。接近过程按记录到的起止位姿插值，'
                  '帧间时间经过压缩。右侧工位编号记录已通过装配检验的目标。末帧将各次成功的实际停止位姿叠加在同一面板上。'.format(
                      representative['seed'], representative['assembled_count']),
                  '', '![装配动作回放](stl_assembly_process.gif)', '',
                  '## 逐步曲线与诊断图', '',
                  '多场曲线的实线表示均值，阴影表示第 25 至 75 百分位。较早完成的场次保持终态，'
                  '横轴截止到最后一场的实际结束步骤。误差曲线只统计当步已存在的估计，缺失目标另计。'
                  '偏转成本同时包含探索与试装接近。散点图中相同位置的点可能重叠。'
                  '成功确认后，程序用装配容差构造保守的位姿协方差，因此随确认件数上升，位姿不确定度分量可能回升。'
                  '轨迹图以蓝色标示全局探索落点，以橙色标示局部探索落点。'])
    for filename, title in CHARTS:
        lines.extend(['', '### ' + title, '', '![{}]({})'.format(title, filename)])
    lines.extend(['', '## 复现信息', '',
                  '使用 v5 主程序，种子为 {}。图表直接由本轮内存中的动作和统计记录生成。'.format(
                      '、'.join(str(row['seed']) for row in rows)), '',
                  '    python current_IG_assembly_sweep_v5.py --no-display --seed-start {} --seeds {} --budget {}'.format(
                      rows[0]['seed'], len(rows), rows[0]['budget']), '',
                  '| 输入文件 | SHA-256 |', '|---|---|',
                  '| peg.stl | {} |'.format(peg['sha256']), '| peg_board.stl | {} |'.format(board['sha256']), ''])
    return '\n'.join(lines)


def _standalone(markdown, output, rows):
    """嵌入所有图片，单独复制 HTML 也可以离线查看。"""
    elements = []
    headings = []
    table_open = False
    table_header = False
    for line in markdown.splitlines():
        if line.startswith('|'):
            if not table_open:
                elements.append('<div class="table"><table>')
                table_open = table_header = True
            if re.match(r'^\|[-:| ]+\|$', line):
                continue
            tag = 'th' if table_header else 'td'
            cells = [escape(value.strip()) for value in line[1:-1].split('|')]
            elements.append('<tr>' + ''.join('<{0}>{1}</{0}>'.format(tag, value) for value in cells) + '</tr>')
            table_header = False
            continue
        if table_open:
            elements.append('</table></div>')
            table_open = False
        if not line:
            continue
        picture = re.fullmatch(r'!\[([^]]*)\]\(([\w.]+)\)', line)
        if picture:
            caption, filename = picture.groups()
            content = b64encode((output / filename).read_bytes()).decode('ascii')
            media = 'gif' if filename.endswith('.gif') else 'png'
            elements.append('<figure><img loading="lazy" alt="{}" src="data:image/{};base64,{}"></figure>'.format(
                escape(caption), media, content))
        elif line.startswith('# '):
            elements.append('<header><div>FMB &nbsp; / &nbsp; STL &nbsp; / &nbsp; {} 组种子</div><h1>{}</h1></header>'.format(
                len(rows), escape(line[2:])))
        elif line.startswith('## '):
            identifier = 'part-{}'.format(len(headings) + 1)
            headings.append('<a href="#{}">{}</a>'.format(identifier, escape(line[3:])))
            elements.append('<h2 id="{}">{}</h2>'.format(identifier, escape(line[3:])))
        elif line.startswith('### '):
            elements.append('<h3>{}</h3>'.format(escape(line[4:])))
        elif line.startswith('    '):
            elements.append('<pre>{}</pre>'.format(escape(line.strip())))
        else:
            body = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', escape(line))
            elements.append('<p>{}</p>'.format(body))
    if table_open:
        elements.append('</table></div>')
    page = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>""" + escape(markdown.splitlines()[0].lstrip('# ')) + """</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f2f6f8;color:#172f42;font:16px/1.8 "Microsoft YaHei",sans-serif}
main{max-width:1160px;margin:28px auto;background:#fff;padding:clamp(18px,5vw,60px)}
header{border-top:5px solid #28847e;padding-top:24px}header div{color:#28766f;font-size:14px;letter-spacing:2px}
h1{font-size:clamp(24px,4vw,38px);line-height:1.35;margin:8px 0 20px}h2{border-top:1px solid #d8e4e8;margin:46px 0 14px;padding-top:20px;font-size:24px}
h3{margin:32px 0 10px;font-size:19px}strong{color:#1c716b}nav{display:flex;flex-wrap:wrap;gap:6px 20px;padding:10px 0;margin-bottom:18px}
a{color:#28678b;text-underline-offset:4px;font-size:14px}p{max-width:64em}.table{overflow:auto;margin:20px 0}
table{border-collapse:collapse;width:100%;font-size:14px;white-space:nowrap;font-variant-numeric:tabular-nums}
th,td{text-align:right;border-bottom:1px solid #dce5ea;padding:9px 12px}th:first-child,td:first-child{text-align:left}
th{background:#193f54;color:white;font-weight:500}tr:nth-child(odd) td{background:#f4f8fa}
figure{margin:12px 0 24px;break-inside:avoid}img{display:block;width:100%;height:auto;border:1px solid #e4ebee}
pre{font-size:14px;white-space:pre-wrap;overflow-wrap:anywhere;padding:14px;background:#f2f6f8}
@media print{main{padding:0;margin:0}body{font-size:11pt;background:white}nav{display:none}h2,h3{break-after:avoid}table{font-size:8pt}th,td{padding:4px}}
</style></head><body><main>"""
    elements.insert(1, '<nav>' + ''.join(headings) + '</nav>')
    return page + '\n'.join(elements) + '</main></body></html>'


def write_report(rows, output_dir, targets, peg, board):
    rows = sorted(rows, key=lambda row: row['seed'])
    _validate(rows, targets, peg, board)
    representative = _representative(rows)
    files = {}
    with rc_context({'font.family': 'Microsoft YaHei', 'axes.unicode_minus': False, 'font.size': 10,
                     'xtick.color': GREY, 'ytick.color': GREY, 'axes.labelcolor': view.INK}):
        _charts(rows, targets, representative, board, files)
    files['stl_assembly_process.gif'] = _replay(representative, targets, board)
    markdown = _markdown(rows, representative, targets, peg, board)
    for name, data in files.items():
        if name not in markdown:
            raise ValueError('报告没有引用图像 {}'.format(name))
        with Image.open(BytesIO(data)) as picture:
            if name.endswith('.gif'):
                if picture.n_frames < 2:
                    raise ValueError('装配动图缺少动作帧')
                picture.seek(picture.n_frames - 1)
            picture.load()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    view.write_previews(targets, peg, board, output)
    for name, data in files.items():
        (output / name).write_bytes(data)
    report = output / REPORT_NAME
    report.write_text(markdown, encoding='utf-8')
    (output / 'report_v5.html').write_text(_standalone(markdown, output, rows), encoding='utf-8')
    return report
