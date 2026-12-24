"""v6 实验报告、逐步审计数据与流形图。基础图表和动画使用 v5 原生成器。"""

import csv
import json
import platform
from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import numba
import scipy

if __package__:
    from .contact_mechanics_v6 import DEFAULT, ContactEpisode, validate_event
    from . import report_v5 as common, manifold_v6 as manifold, research_v6 as research
else:
    from contact_mechanics_v6 import DEFAULT, ContactEpisode, validate_event
    import report_v5 as common
    import manifold_v6 as manifold
    import research_v6 as research

from matplotlib import rc_context
from matplotlib import __version__ as matplotlib_version
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from PIL import Image, __version__ as pillow_version


REPORT_NAME = 'current_IG_assembly_sweep_v6_实验分析报告.md'
STAGE = 'v6_stage_decomposition.png'
INK, BLUE, TEAL, AMBER, RED, GREY = (common.view.INK, common.BLUE, common.TEAL,
                                    common.AMBER, common.RED, common.GREY)
PALETTE = dict(v5=GREY, geometry=BLUE, v6=TEAL, noise=AMBER)


def _json(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value))


def _csv(path, records):
    if not records:
        return
    keys = dict.fromkeys(key for row in records for key in row)
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(records)


def _audit(rows, targets, output):
    actions, plans = [], []
    with (output / 'observations_v6.jsonl').open('w', encoding='utf-8') as stream, \
            (output / 'contact_events_v6.jsonl').open('w', encoding='utf-8') as event_file:
        for row in rows:
            contacts = 0
            for step, (action, decision) in enumerate(zip(row['actions'], row['decisions']), 1):
                points, forces = action['new_points'], action['new_forces']
                contacts += len(points)
                if (len(forces) != len(points) or contacts != action['retained_count'] or
                        not np.isfinite(forces).all() or np.any(np.linalg.norm(forces, axis=1) > 1.000001)):
                    raise ValueError('接触点、方向或累计点数不匹配')
                if action['mode'] == 'explore' and len(points) < 2:
                    raise ValueError('探索新增接触点不足')
                fields = research.evaluate_plan(action, targets)
                events = action.get('contact_events', [])
                fired = {}
                for index, event in enumerate(events, 1):
                    validate_event(event)
                    line = dict(seed=row['seed'], step=step, event=index, tool=action['kind'] + 1, **event)
                    event_file.write(json.dumps(line, default=_json, allow_nan=False, separators=(',', ':')) + '\n')
                    for spot in np.flatnonzero(event['features']):
                        fired.setdefault(tuple(event['positions'][spot]), event['point_average_N'][spot])
                if len(action['new_forces_N']) != len(points) or any(
                        tuple(point) not in fired or not np.allclose(fired[tuple(point)], force)
                        for point, force in zip(points, action['new_forces_N'])):
                    raise ValueError('新增特征点或平均力无法追溯到停机记录')
                entry = dict(seed=row['seed'], step=step, tool=action['kind'] + 1, mode=decision['source'],
                             success=action.get('success'), target_x=action['target_xy'][0],
                             target_y=action['target_xy'][1], new_contacts=len(points),
                             directions=int(np.count_nonzero(np.linalg.norm(forces, axis=1) > .5)),
                             force_events=len(events),
                             slipped_events=sum(event['sliding_samples'] > 0 for event in events),
                             restick_events=sum(event['resticks'] > 0 for event in events),
                             contact_time_s=sum(event['duration_s'] for event in events),
                             located=row['located'][step], assembled=row['assembled'][step],
                             search_mm=action.get('contact_search_translation', 0.),
                             releases=len(action.get('support_releases', ())),
                             release_mm=sum(action.get('support_releases', ())),
                             readouts=action.get('physical_readouts', 0),
                             global_utility=decision['global_utility'], local_utility=decision['local_utility'],
                             assembly_utility=decision['assembly_utility'], **fields)
                actions.append(entry)
                if fields:
                    prior = action['posterior']
                    weights = prior['modes'][:, -1]
                    reconstructed = np.bincount(prior['modes'][:, 0].astype(int), weights, len(targets))
                    if (not np.isclose(weights.sum(), 1.) or np.any(weights < 0.) or
                            not np.allclose(prior['masses'], reconstructed) or
                            len(prior['points']) > contacts - len(points)):
                        raise ValueError('流形权重或观测时序不一致')
                    plans.append(entry)
                trace = dict(seed=row['seed'], step=step, mode=decision['source'], tool=entry['tool'],
                             commanded_pose=action['pose'], executed_pose=action['executed_pose'],
                             target_xy=action['target_xy'], prior=action.get('posterior'),
                             prediction=action.get('prediction'), new_points=points, new_forces=forces,
                             new_forces_N=action['new_forces_N'], new_half_angles=action['new_half_angles'],
                             force_events=len(events))
                stream.write(json.dumps(trace, ensure_ascii=False, default=_json, allow_nan=False) + '\n')
    _csv(output / 'actions_v6.csv', actions)
    return actions, plans


def _save(figure, files, name):
    stream = BytesIO()
    figure.savefig(stream, format='png', facecolor='white', dpi=160, bbox_inches='tight', pad_inches=.14)
    files[name] = stream.getvalue()
    figure.clear()


def _case(row):
    choices = {}
    for step, action in enumerate(row['actions'], 1):
        if 'prediction' in action:
            choices.setdefault(action['manifold_cell'], []).append((step, action))
    if not choices:
        return []
    group = max(choices.values(), key=lambda items: (len(items), -items[0][0]))
    return [group[0], group[-1]] if len(group) > 1 else group


def _posterior_plot(row, targets, files):
    case = _case(row)
    if not case:
        return
    profiles = tuple(manifold.Profile(target) for target in targets)
    figure = Figure(figsize=(13.4, 5.3 * len(case)), constrained_layout=True)
    axes = figure.subplots(len(case), 3, squeeze=False, gridspec_kw={'width_ratios': [1.1, 1., .87]})
    palette = LinearSegmentedColormap.from_list('rim', ['#f3f6f8', '#9cd2ce', '#188985', '#09485e'])
    for line, (step, action) in enumerate(case):
        prior = action['posterior']
        proposals, centers, shapes = axes[line]
        modes = prior['modes']
        data = manifold.Posterior(profiles, prior['points'], prior['forces'], prior['bounds'],
                                  modes[:, 0].astype(int), modes[:, 1:4], modes[:, 4], prior['masses'])
        lower, upper = data.bounds
        horizontal, vertical = np.meshgrid(*(np.linspace(left, right, 97) for left, right in zip(lower, upper)))
        grid = np.column_stack((horizontal.ravel(), vertical.ravel()))
        field = np.concatenate([data.predict(part, False)['hit'] for part in np.array_split(grid, 10)])
        image = proposals.pcolormesh(horizontal, vertical, field.reshape(horizontal.shape),
                                    shading='auto', vmin=0., vmax=1., cmap=palette)
        figure.colorbar(image, ax=proposals, orientation='horizontal', pad=.11, aspect=34, shrink=.85,
                        label='靠近预测轮廓的加权响应')
        points, forces = data.points, data.forces
        proposals.scatter(*points.T, s=26, color=INK, edgecolors='white', linewidths=.75, zorder=3)
        if np.any(forces):
            proposals.quiver(*points.T, *forces.T, angles='xy', scale_units='xy', scale=.14,
                             color=RED, width=.007, headwidth=4., zorder=4)
        proposals.scatter(*action['prediction']['rim'], marker='*', s=160, color=AMBER,
                          edgecolor=INK, linewidth=.7, zorder=5)
        proposals.set_title('第 {} 步前 · {} 个触点'.format(step, len(points)), loc='left', color=INK, weight='bold')
        selected = data.kinds == data.map_kind
        conditional = data.weights[selected] / data.masses[data.map_kind]
        poses = data.poses[selected]
        for pose, mass in zip(poses, conditional):
            if mass > .001:
                for loop in profiles[data.map_kind].loops:
                    world = manifold.rotate(np.vstack([loop, loop[0]]), pose[2]) + pose[:2]
                    centers.plot(*world.T, color=BLUE, alpha=min(.9, .06 + mass), lw=1.45)
        centers.scatter(*poses[:, :2].T, s=300 * conditional + 4, color=TEAL, edgecolor='white', lw=.6)
        for loop in targets[action['manifold_cell']]['holes']:
            world = np.vstack([loop, loop[0]]) + targets[action['manifold_cell']]['board_center']
            centers.plot(*world.T, color=GREY, ls='--', lw=1.)
        centers.scatter(*action['new_points'][:, :2].T, s=38, marker='x', color=RED, zorder=4)
        centers.set_title('条件位姿 · {}'.format(targets[data.map_kind]['name']), loc='left', color=INK, weight='bold')
        centers.legend(handles=[Line2D([], [], marker='o', color=TEAL, lw=0., label='中心权重'),
                                Line2D([], [], color=GREY, ls='--', label='离线真值'),
                                Line2D([], [], marker='x', color=RED, lw=0., label='新触点')],
                       loc='upper center', bbox_to_anchor=(.5, -.15), frameon=False, ncol=3,
                       fontsize=8, handlelength=1.3, columnspacing=1.)
        for axis in (proposals, centers):
            axis.set(xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]), aspect='equal',
                     xlabel='X（mm）', ylabel='Y（mm）')
            axis.tick_params(labelsize=8)
        shapes.barh(range(len(targets)), data.masses, color=[TEAL if index == data.map_kind else BLUE
                                                             for index in range(len(targets))])
        shapes.set_yticks(range(len(targets)), labels=[item['name'] for item in targets])
        shapes.invert_yaxis()
        shapes.set(xlim=(0., 1.22), xticks=[0., .25, .5, .75, 1.], xlabel='模板权重')
        shapes.set_title('模板边缘分布', loc='left', color=INK, weight='bold')
        for index, mass in enumerate(data.masses):
            shapes.text(mass + .025, index, '{:.1%}'.format(mass), va='center', fontsize=9, color=INK)
        shapes.spines['top'].set_visible(False)
        shapes.spines['right'].set_visible(False)
    _save(figure, files, 'manifold_prediction.png')


def _quality_plot(plans, files):
    figure, axes = common._panels(['预测点到真实孔缘', '预测点到当步最近新增触点', '按已有点数分层的模板识别率'])
    for axis, key in zip(axes[:2], ('rim_error_mm', 'new_contact_error_mm')):
        sample = np.sort([entry[key] for entry in plans])
        axis.step(np.r_[0., sample, max(10., sample[-1])], np.r_[0., np.arange(1, len(sample) + 1) / len(sample), 1.],
                  where='post', lw=2., color=TEAL)
        axis.axvline(3., ls='--', lw=1., color=AMBER)
        axis.set(xlim=(0., 10.), ylim=(0., 1.04), ylabel='累计比例', xlabel='平面距离（mm）')
    for index, (start, end) in enumerate(((1, 2), (3, 4), (5, 7), (8, 1000))):
        subset = [entry for entry in plans if start <= entry['known_points'] <= end]
        if subset:
            rate = np.mean([entry['map_template'] == entry['cell'] for entry in subset])
            axes[2].bar(index, rate, width=.65, color=BLUE)
            axes[2].text(index, rate + .035, '{:.0%}\n{} 次'.format(rate, len(subset)), ha='center', fontsize=9)
    axes[2].set(xticks=range(4), xticklabels=['1–2', '3–4', '5–7', '≥8'], ylim=(0., 1.23),
                xlabel='决策前接触点数', ylabel='最高权重模板正确率')
    _save(figure, files, 'manifold_quality.png')


def _force_plot(rows, files):
    figure, axes = common._panels(['平面加载示例 · 瞬时力与平均力', '切向粘着、滑动与再粘着', '本次实验 · 触发与读数'])
    episode = ContactEpisode([0., 0., 1.])
    trace = [[0.] * 6]
    for segment in ([0., 0., -.2], [.75, 0., 0.], [0., 0., -.8]):
        parts = int(round(np.linalg.norm(segment) / DEFAULT.sample_mm))
        for _ in range(parts):
            episode.advance(np.asarray(segment) / parts)
            trace.append([episode.elapsed * 1000., np.linalg.norm(episode.resultant),
                          np.linalg.norm(episode.mean_resultant), abs(episode.resultant[0]),
                          episode.resultant[2] * DEFAULT.friction, episode.slip_mm])
            if episode.stopped:
                break
    time, norm, average, tangent, limit, travel = np.asarray(trace).T
    first, second, third = axes
    first.plot(time, norm, lw=2., color=TEAL, label='瞬时合力模长')
    first.plot(time, average, lw=2., color=BLUE, label='平均力矢量模长')
    first.axhline(DEFAULT.threshold, color=RED, lw=1.5, ls='--', label='停机阈值')
    first.scatter(time[-1], norm[-1], color=RED, zorder=5)
    first.set(xlabel='加载时间（ms）', ylabel='力（N）')
    first.legend(frameon=False, loc='upper left', bbox_to_anchor=(0., .88), fontsize=9)
    second.plot(time, limit, color=BLUE, ls='--', lw=2., label='静摩擦上限')
    second.plot(time, tangent, color=TEAL, lw=2., label='切向力模长')
    moving = np.flatnonzero(np.diff(travel) > 1.e-10)
    if len(moving):
        second.axvspan(time[moving[0]], time[moving[-1]+1], color=AMBER, alpha=.14, label='滑动阶段')
    second.set(xlabel='加载时间（ms）', ylabel='力（N）')
    second.legend(frameon=False, loc='upper left', fontsize=9)
    events = [event for row in rows for action in row['actions'] for event in action['contact_events']]
    for mask, label, color in ((False, '未滑动', BLUE), (True, '出现滑动', TEAL)):
        data = [event for event in events if bool(event['sliding_samples']) == mask]
        if data:
            third.scatter([np.linalg.norm(event['instantaneous_N']) for event in data],
                          [np.linalg.norm(event['average_N']) for event in data], s=15,
                          c=color, label=label, alpha=.6, edgecolors='none')
    third.axvline(DEFAULT.threshold, ls='--', color=RED, lw=1.2)
    third.set(xlabel='停机瞬时合力模长（N）', ylabel='平均力矢量模长（N）')
    if events:
        third.legend(frameon=False, fontsize=9)
    third.ticklabel_format(useOffset=False, axis='x')
    _save(figure, files, 'force_diagnostics.png')


def _force_text(rows):
    events = [event for row in rows for action in row['actions'] for event in action['contact_events']]
    lines = ['', '### 双侧柔顺与接触停机', '',
             '两物体的刚度各为 6000 N/m，串联后为 3 N/mm。静、动摩擦系数均为 0.18。'
             '切向弹性试算力越过静摩擦限值时发生滑移。对同时接触的力做三维矢量求和，'
             '在合力模长首次严格超过 2 N 的采样时刻停止本次探测，记录该时刻的位置。'
             '读出的力是加载开始至停机时刻的时间平均矢量，模长可低于阈值。'
             '控制器卸载后才发起下一次探测。未越限的几何相切不计为特征读数。', '',
             '单侧纯孔壁的摩擦锥半角约 10.20°。孔口斜接触根据三维平均力向板面的投影扩大方位范围。'
             '估计器对范围内法向等权，另外用稳健误差吸收测向与离散误差，排除与有效测向点积非正的候选。']
    if events:
        peak = [np.linalg.norm(event['instantaneous_N']) for event in events]
        mean = [np.linalg.norm(event['average_N']) for event in events]
        lines.extend(['', '| 主实验接触量 | 结果 |', '|---|---:|',
                      '| 越限停机事件 | {} |'.format(len(events)),
                      '| 出现过滑动 / 有再粘着的事件 | {} / {} |'.format(
                          sum(event['sliding_samples'] > 0 for event in events),
                          sum(event['resticks'] > 0 for event in events)),
                      '| 含有效孔壁载荷的事件 | {} |'.format(sum(any(event['wall']) for event in events)),
                      '| 停机瞬时合力模长范围（N） | {:.6f} – {:.6f} |'.format(min(peak), max(peak)),
                      '| 平均力矢量模长中位数（N） | {:.4f} |'.format(np.median(mean)),
                      '| 首次越限前最大模长（N） | {:.6f} |'.format(max(event['peak_before_N'] for event in events))])
    lines.extend(['', '前两图为同一接触模型的单点算例，先法向预压 0.20 mm，再切向驱动 0.75 mm，最后继续法向加载。'
                  '右图来自全部停机记录。每个事件可以包含多个接触斑，多次停机也可能落在同一体素。'
                  '下文沿用的探索读数包含空读和偏转检查，与越限事件计数不同。', '',
                  '![双侧刚度、摩擦与停机测力](force_diagnostics.png)'])
    return lines


def _groups(study):
    return {key: sorted([entry for entry in study['summary'] if entry['variant'] == key],
                        key=lambda item: item['seed']) for key in research.VARIANTS}


def _average(rows, key):
    return np.mean([row[key] if row[key] is not None else row['budget'] for row in rows])


def _study_charts(study, files):
    groups = _groups(study)
    figure, axes = common._panels(['全装配步数', '搜索平移（mm）', '探索读数（次）'])
    indices = np.arange(len(groups['v6']))
    for axis, key in zip(axes, ('completion', 'contact_search_translation', 'physical_readouts')):
        for variant, subset in groups.items():
            values = [entry[key] if entry[key] is not None else entry['budget'] for entry in subset]
            axis.plot(indices, values, '-o', ms=4, color=PALETTE[variant],
                      lw=2.5 if variant == 'v6' else 1.1, label=research.NAMES[variant])
        axis.set(xticks=indices, xticklabels=[entry['seed'] for entry in groups['v6']], xlabel='随机种子')
        axis.margins(y=.14)
    axes[0].legend(loc='upper center', bbox_to_anchor=(.5, -.17), frameon=False, ncol=2, fontsize=9)
    _save(figure, files, 'paired_study.png')
    figure, axes = common._panels(['未见孔缘区分度（AUC）', '真模板的平均权重', '多类别 Brier 分数（越低越好）'])
    for variant in ('geometry', 'v6', 'noise'):
        selected = [entry for entry in study['held_out'] if entry['variant'] == variant]
        levels = sorted({record['contacts'] for record in selected})
        for axis, key in zip(axes, ('auc', 'true_mass', 'brier')):
            averages = [_average([record for record in selected if record['contacts'] == count], key)
                        for count in levels]
            axis.plot(levels, averages, '-o', color=PALETTE[variant], lw=2., label=research.NAMES[variant])
            axis.set(xticks=levels, xlabel='实测触点前缀长度')
    axes[0].set_ylim(0.4, 1.025)
    axes[1].set_ylim(-.02, 1.025)
    axes[2].set_ylim(bottom=0.)
    axes[1].legend(loc='upper center', bbox_to_anchor=(.5, -.17), frameon=False, ncol=3, fontsize=9)
    _save(figure, files, 'held_out_rim.png')


def _study_text(study):
    groups = _groups(study)
    lines = ['## 同种子对照与力向消融', '',
             '四组均从同一批 STL 重新运行，保持库存顺序、两点退出、装配检验和预算一致。'
             'v5 保留原有刚性几何接触，v6 三组均启用双侧柔顺、摩擦和合力停机。'
             '仅几何组保留 v6 的接触控制、多位姿、支点选择与短滑，关闭流形推断的力向输入和方向预测。'
             '扰动组叠加标准差 15° 的独立高斯角误差，每个方向另有 20% 概率缺失。'
             '各组动作会随证据改变。闭环差异包括策略改变后取得的不同观测。', '',
             '| 组别 | 全装配场数 | 首次全定位步数 | 全装配步数 | 探索步数 | 搜索平移（mm） | 探索读数 | 试装失败总数 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for variant, records in groups.items():
        stats = [_average(records, key) for key in ('first', 'completion', 'exploration_steps',
                                                    'contact_search_translation', 'physical_readouts')]
        lines.append('| {} | {}/{} | {:.1f} | {:.1f} | {:.1f} | {:.1f} | {:.1f} | {} |'.format(
            research.NAMES[variant], sum(entry['completion'] is not None for entry in records), len(records),
            *stats, sum(entry['failures'] for entry in records)))
    lines.extend(['', '当板外缘微小下沉导致连续八段原地受阻且无新增触点时，v6 先沿接近轴安全退回板面支撑高度。'
                  '回撤与补采都计入搜索成本。'
                  '各组安全回撤次数为 ' + '、'.join('{} {} 次'.format(research.NAMES[variant],
                                                          sum(entry['releases'] for entry in records))
                                                for variant, records in groups.items()) + '。',
                  '', '除场数和失败总数外均为每场均值。未达里程碑的场次在本节按预算截断。'
                  '负差值表示 v6 力向组的成本更低。以种子为配对单位，有放回抽样 10,000 次，列出均值差的百分位区间。'
                  '区间描述这一组种子的变化，不代表不同板型的泛化范围。', '',
                  '| v6 力向组减去 | 指标 | 平均差 | 95% 配对自助区间 | 降低 / 不变 / 上升 |',
                  '|---|---|---:|---:|---:|'])
    for reference in ('v5', 'geometry'):
        for key, title in (('first', '全定位步数'), ('completion', '全装配步数'),
                           ('contact_search_translation', '搜索平移（mm）'), ('physical_readouts', '探索读数')):
            result = research.paired(groups[reference], groups['v6'], key)
            equal = len(groups['v6']) - result['better'] - result['worse']
            lines.append('| {} | {} | {difference:+.1f} | [{lower:+.1f}, {upper:+.1f}] | '
                         '{better} / {} / {worse} |'.format(research.NAMES[reference], title, equal, **result))
    contrast = research.paired(groups['geometry'], groups['v6'], 'completion')
    interpretation = ('该区间跨过零，本组数据不足以确认方向观测能单独降低全装配步数。'
                      if contrast['lower'] <= 0. <= contrast['upper'] else
                      '该区间未跨过零，但仍需在不同板型和传感条件下复核。')
    lines.extend(['', '整套方法与 v5 的差值同时包含支点、局部候选和短滑策略的变化。'
                  '单独加入力向后，全装配步数的平均变化为 {:+.1f} 步。'.format(contrast['difference']) +
                  interpretation, '', '![同种子装配与感知成本对照](paired_study.png)', '',
                  '## 相同触点下的轮廓预测验证', '',
                  '把主实验各工位按记录顺序收到的探索触点固定下来，仅重放前 1、2、4、8 点。'
                  '三种估计器共享完全相同的坐标，独立从九种模板开始，均不使用装配反馈、历史热启动和自由空间。'
                  '同次动作内按保留顺序截取。扰动来自新的固定随机序列。这项检验把力向信息和动作差异分开。', '',
                  '正样本取真实轮廓的等弧长采样点，负样本来自 2 mm 网格且距真实轮廓至少 4 mm。'
                  '两类都排除距已知触点 5 mm 内的位置。按混合轮廓响应排序，以并列计半的 ROC AUC 衡量区分能力。'
                  'Brier 分数取九个模板的权重与真值独热向量之差的平方和。每个种子内的每个工位等权，'
                  '触点不足的工位不进入该行。', '',
                  '| 触点数 | 估计器 | 工位样本数 | ROC AUC | 真模板权重 | Brier | 孔缘响应 | 远离孔缘响应 |',
                  '|---:|---|---:|---:|---:|---:|---:|---:|'])
    for count in (1, 2, 4, 8):
        for variant in ('geometry', 'v6', 'noise'):
            selected = [entry for entry in study['held_out'] if entry['variant'] == variant
                        and entry['contacts'] == count]
            if not selected:
                continue
            stats = [_average(selected, key) for key in ('auc', 'true_mass', 'brier', 'rim_response',
                                                        'background_response')]
            lines.append('| {} | {} | {} | {:.3f} | {:.3f} | {:.3f} | {:.3f} | {:.3f} |'.format(
                count, research.NAMES[variant], len(selected), *stats))
    lines.extend(['', '![固定观测的未见轮廓评估](held_out_rim.png)', '',
                  '### 同一孔缘与尚未触及的轴', '',
                  '离线将最后一个已知触点归入最近的真实孔环。针对该环其余位置，用同环加权响应计算 AUC。'
                  '对多轴件上从未触及的真实孔环，另用未覆盖轴的加权响应计算 AUC。负样本沿用前述远离孔缘的网格。'
                  '已测遍全部轴的前缀不计入未触轴列，缺少相应正样本时留空。每列的样本数按工位与种子的组合计。', '',
                  '| 触点 | 同环样本 | 同环 AUC 仅几何 | 同环 AUC 力向 | 同环 AUC 扰动 | 未触轴样本 | 未触轴 AUC 仅几何 | 未触轴 AUC 力向 | 未触轴 AUC 扰动 |',
                  '|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for count in (1, 2, 4, 8):
        subset = [entry for entry in study['held_out'] if entry['contacts'] == count]
        if not subset:
            continue
        columns = [str(count)]
        for metric in ('same_auc', 'new_axis_auc'):
            valid = [entry for entry in subset if entry[metric] is not None]
            columns.append(str(sum(entry['variant'] == 'v6' for entry in valid)))
            for variant in ('geometry', 'v6', 'noise'):
                values = [entry[metric] for entry in valid if entry['variant'] == variant]
                columns.append('{:.3f}'.format(np.mean(values)) if values else '—')
        lines.append('| ' + ' | '.join(columns) + ' |')
    contrast = research.paired_contour(study['held_out'], 2)
    if contrast is not None:
        lines.extend(['', '在两点前缀下，力向组相对仅几何组的同环 AUC 平均变化为 {:+.3f}，'
                      '95% 配对自助区间为 [{:+.3f}, {:+.3f}]。'
                      '先在相同种子、工位内配对，再求每个种子的工位平均差，最后按种子重采样。'.format(*contrast)])
    lines.extend(['',
                  '抽样自力向组的轨迹，样本分布受其策略影响。测试位置未用于本次拟合，模板和面板仍同源。'
                  '较高的 AUC 说明轮廓位置排序更可靠，无法直接推断工具在某个落点一定会读到力。'])
    lines.extend(['', '### 形状与位姿能否同时恢复', '',
                  '对每个种子和工位，除原始位姿外，再在形状的对称等价周期内均匀抽取一个可行偏航，'
                  '然后在轮廓不越出分区的可行矩形内均匀抽取中心。圆轴只平移。'
                  '同步变换触点和方向，所有前缀和估计器共用这一变换。模型只接收变换后的观测、分区和模板库。'
                  '这项离线检验不重新执行工具运动，不能解释为新布局的装配成功率。', '',
                  '合格模式要求模板正确，中心误差严格小于 1 mm，等价偏航误差严格小于 5°。'
                  '覆盖率统计至少保留一个合格模式的工位比例。合格权重是这些模式的形状与位姿联合权重之和的均值。'
                  '首选命中率按最高权重模板下的首选位姿统计。模板并列时采用程序的固定顺序。', '',
                  '| 触点 | 估计器 | 样本数 | 标称首选命中率 | 随机位姿覆盖率 | 随机位姿合格权重 | 随机位姿首选命中率 |',
                  '|---:|---|---:|---:|---:|---:|---:|'])
    for count in (1, 2, 4, 8):
        for variant in ('geometry', 'v6', 'noise'):
            selected = [entry for entry in study['held_out'] if entry['variant'] == variant
                        and entry['contacts'] == count]
            if selected:
                stats = [_average(selected, key) for key in ('nominal_match', 'moved_cover', 'moved_mass', 'moved_match')]
                lines.append('| {} | {} | {} | {:.1%} | {:.1%} | {:.3f} | {:.1%} |'.format(
                    count, research.NAMES[variant], len(selected), *stats))
    return '\n'.join(lines)


def _markdown(rows, representative, targets, peg, board, actions, plans, study):
    document = common._markdown(rows, representative, targets, peg, board)
    method = '力向引导' if rows[0]['use_force'] else '仅几何流形引导'
    document = document.replace('# v5 单轴与多轴混合装配实验', '# v6 ' + method + '的单轴与多轴混合装配实验')
    document = document.replace('v5_stage_decomposition.png', STAGE)
    document = document.replace('高层沿用 v4 的探索与装配效用仲裁、先试滑后偏转、扫掠和装配反馈。',
                                '高层保留 v5 的效用仲裁、扫掠和装配反馈，流形模型参与局部位姿和短滑方向选择。')
    document = document.replace('沿用 v4 的固定孔板', '沿用 v5 的固定孔板')
    document = document.replace('未额外引入传感噪声、摩擦、加工公差或执行器误差',
                                '触点坐标无噪声，力向噪声按组设置，采用准静态库仑摩擦，忽略加工公差和执行器误差')
    introduction = _manifold_text(rows, actions, plans, representative, targets)
    if study:
        introduction += '\n\n' + _study_text(study)
    document = document.replace('## 逐场结果', introduction + '\n\n## 逐场结果')
    document = document.replace('使用 v5 主程序', '使用 v6 主程序')
    config = rows[0]
    flags = ' --study' if study else ''
    if not config['use_force']:
        flags += ' --no-force'
    if config['noise_deg'] or config['dropout']:
        flags += ' --force-noise-deg {:g} --force-dropout {:g}'.format(config['noise_deg'], config['dropout'])
    if (config['scene_width'], config['scene_height']) != (board['width'], board['height']):
        flags += ' --scene-width {:g} --scene-height {:g}'.format(config['scene_width'], config['scene_height'])
    document = document.replace('current_IG_assembly_sweep_v5.py --no-display',
                                'current_IG_assembly_sweep_v6.py --no-display' + flags)
    return document + (
        '\n逐次停机记录见 contact_events_v6.jsonl。逐步动作、触点和规划前的位姿分布分别保存在 actions_v6.csv 与 observations_v6.jsonl。'
        '各组逐场数据见 summary_v6.csv。' + ('固定观测和随机位姿的逐工位明细见 held_out_v6.csv。' if study else '') +
        '\n\n方法来源为 Yang 等，Adaptive Manipulation Potential and Haptic Estimation for Tool-Mediated Interaction，'
        'arXiv:2603.10352v1（2026），第 IV、V 节。此处将形状与条件位姿分解用于孔缘探索，'
        '采用局部反力方向和几何残差近似。\n')


def _interactive(rows, targets):
    seeds = {}
    for row in rows:
        frames = []
        for step, action in enumerate(row['actions'], 1):
            if 'prediction' not in action:
                continue
            prediction, prior = action['prediction'], action['posterior']
            new = action['new_points'][:, :2]
            lower, upper = prior['bounds']
            inside = np.all((new >= lower) & (new <= upper), axis=1)
            note = '其中 {} 点在此工位外。'.format(np.count_nonzero(~inside)) if not inside.all() else ''
            frames.append(dict(step=step, cell=action['manifold_cell'], points=prior['points'],
                               forces=prior['forces'], widths=prior['widths'], best=prior['map_kind'], bounds=prior['bounds'],
                               masses=prior['masses'], modes=prior['modes'], rim=prediction['rim'],
                               mi=prediction['information'], hit=prediction['hit'], target=action['target_xy'],
                               after=new, offscreen=note, measured=action['new_forces_N'],
                               events=len(action.get('contact_events', [])),
                               error=np.min(np.linalg.norm(new - prediction['rim'], axis=1))))
        if frames:
            seeds[row['seed']] = frames
    if not seeds:
        return ''
    geometry = [dict(name=target['name'], loops=target['holes'], center=target['board_center'],
                     order=target['order']) for target in targets]
    data = json.dumps(dict(seeds=seeds, geometry=geometry), ensure_ascii=False, default=_json,
                      allow_nan=False, separators=(',', ':')).replace('<', '\\u003c')
    template = Path(__file__).with_name('manifold_replay_v6.html.in').read_text(encoding='utf-8')
    return template.replace('__REPLAY_DATA__', data)


def _html(markdown, output, rows, targets):
    page = common._standalone(markdown, output, rows)
    marker = '<figure><img loading="lazy" alt="孔缘预测精度和采集位置"'
    return page.replace(marker, _interactive(rows, targets) + marker, 1)


def _manifest(output, rows, peg, board, study):
    root = Path(__file__).resolve().parent
    modules = list(root.glob('*_v6.py')) + list(root.glob('*_v5.py')) + [root / 'manifold_replay_v6.html.in']
    config = rows[0]
    metadata = dict(version='v6', study=bool(study), budget=config['budget'], seeds=[row['seed'] for row in rows],
                    scene_mm=[config['scene_width'], config['scene_height']], use_force=config['use_force'],
                    force_noise_deg=config['noise_deg'], force_dropout=config['dropout'],
                    inputs={Path(entry['path']).name: entry['sha256'] for entry in (peg, board)},
                    runtime=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                                 numba=numba.__version__, matplotlib=matplotlib_version, pillow=pillow_version),
                    source_sha256={path.name: sha256(path.read_bytes()).hexdigest() for path in sorted(modules)})
    metadata['contact'] = dict(**asdict(DEFAULT), series_stiffness_N_mm=DEFAULT.stiffness_mm,
                               half_angle_deg=np.rad2deg(DEFAULT.half_angle), trigger='norm(sum(F_xyz)) > threshold',
                               averaging='time integral of each force vector since loading onset / duration')
    if study:
        metadata['perturbation'] = dict(force_noise_deg=15., force_dropout=.2)
    (output / 'run_v6.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2,
                                                  default=_json, allow_nan=False) + '\n', encoding='utf-8')


def write_report(rows, output_dir, targets, peg, board, study=None):
    rows = sorted(rows, key=lambda row: row['seed'])
    common._validate(rows, targets, peg, board)
    common._verified_insertions(rows, targets)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    representative = common._representative(rows)
    actions, plans = _audit(rows, targets, output)
    variant = ('geometry' if not rows[0]['use_force'] else
               'noise' if rows[0]['noise_deg'] or rows[0]['dropout'] else 'v6')
    summary = study['summary'] if study else [research.summarize(row, variant) for row in rows]
    _csv(output / 'summary_v6.csv', summary)
    if study:
        _csv(output / 'held_out_v6.csv', study['held_out'])
    files = {}
    with rc_context({'font.family': 'Microsoft YaHei', 'axes.unicode_minus': False, 'font.size': 10,
                     'xtick.color': GREY, 'ytick.color': GREY, 'axes.labelcolor': INK}):
        common._charts(rows, targets, representative, board, files)
        _force_plot(rows, files)
        files[STAGE] = files.pop('v5_stage_decomposition.png')
        if plans:
            _posterior_plot(representative, targets, files)
            _quality_plot(plans, files)
        if study:
            _study_charts(study, files)
    files['stl_assembly_process.gif'] = common._replay(representative, targets, board)
    markdown = _markdown(rows, representative, targets, peg, board, actions, plans, study)
    common.view.write_previews(targets, peg, board, output)
    for name, data in files.items():
        if name not in markdown:
            raise ValueError('未引用图像 {}'.format(name))
        with Image.open(BytesIO(data)) as picture:
            if name.endswith('.gif'):
                if picture.n_frames < 2:
                    raise ValueError('回放缺少动作帧')
                picture.seek(picture.n_frames - 1)
            picture.load()
        (output / name).write_bytes(data)
    report = output / REPORT_NAME
    report.write_text(markdown, encoding='utf-8')
    (output / 'report_v6.html').write_text(_html(markdown, output, rows, targets), encoding='utf-8')
    _manifest(output, rows, peg, board, study)
    return report


def _manifold_text(rows, actions, plans, representative, targets):
    directions = sum(entry['directions'] for entry in actions)
    total = sum(entry['new_contacts'] for entry in actions)
    config = rows[0]
    lines = ['## 力向约束与探索决策', '',
             '本次{}。方向证据来自停机时的局部时间平均力。'
             '纯平面摩擦、棱角法向冲突或横向分量不足时仅使用位置。'
             '此处假定可分辨各接触斑的力，未使用真实腕部六维力传感器。'.format(
                 '采用标准差 {:g}° 的方向噪声，额外丢失率为 {:.0%}'.format(config['noise_deg'], config['dropout'])
                 if config['use_force'] else '仅使用几何观测，关闭力向通道'), '',
             '累计保留 {} 个特征触点，其中 {} 个具有可用方向。{} 次探索动作中，{} 次由流形后验引导。'
             '所有装配判据和接触计数仅使用实际执行反馈。'.format(
                 total, directions, sum(row['exploration_steps'] for row in rows), len(plans))]
    lines.extend(_force_text(rows))
    if not plans:
        lines.extend(['', '这组动作尚无流形引导落点，暂不统计预测误差。'])
        return '\n'.join(lines)
    distance = np.array([item['rim_error_mm'] for item in plans])
    observed = np.array([item['new_contact_error_mm'] for item in plans])
    lines.extend(['', '| 引导动作指标 | 结果 |', '|---|---:|',
                  '| 最高权重模板识别正确率 | {:.1%} |'.format(
                      np.mean([entry['map_template'] == entry['cell'] for entry in plans])),
                  '| 预测点到真实孔缘距离的中位数 / 第 90 百分位（mm） | {:.3f} / {:.3f} |'.format(
                      *np.percentile(distance, [50, 90])),
                  '| 距真实孔缘不超过 1.5 mm | {:.1%} |'.format(np.mean(distance <= 1.5)),
                  '| 当步 3 mm 内获得新触点 | {:.1%} |'.format(np.mean(observed <= 3.)),
                  '| 平均预测互信息（nat） | {:.3f} |'.format(np.mean([item['information_nat'] for item in plans])),
                  '', '按动作汇总，频繁访问的工位权重更大。第一项用公开分区事后核对真实模板，'
                  '两项距离都以预测孔缘点为起点，按板平面计算。实际工具支点向内偏置 1.25 mm。'
                  '命中邻域允许当步的短滑和偏转补采，图中距离横轴只显示前 10 mm。', '',
                  '![孔缘预测精度和采集位置](manifold_quality.png)'])
    case = _case(representative)
    if case:
        lines.extend(['', '### 一次工位推断的演化', '',
                      '选取回放种子 {} 中流形引导次数最多的工位 {:02d}。'
                      '左图的深色代表更强的孔缘响应，点为已有触点，红箭头为可用反力，星号为本次预测目标。'
                      '中图只展开最高权重模板，实线和圆点显示候选轮廓和对应中心，圆点面积随条件权重增加。'
                      '灰虚线和红叉分别是事后查看的真值与本次新增触点。右图给出各模板权重。'.format(
                          representative['seed'], case[0][1]['manifold_cell'] + 1),
                      '', '![探索决策前的轮廓分布、条件位姿和模板权重](manifold_prediction.png)'])
        cell = case[0][1]['manifold_cell'] + 1
        lines.extend(['', '| 步序 | 已知点数 | 最可能模板 | 模板权重 | 真实模板权重 | 预测点（mm） | 最近新点偏差（mm） |',
                      '|---:|---:|---|---:|---:|---|---:|'])
        for entry in plans:
            if entry['seed'] == representative['seed'] and entry['cell'] == cell:
                lines.append('| {step} | {known_points} | {name} | {map_mass:.1%} | {true_mass:.1%} | '
                             '({rim_x:.2f}, {rim_y:.2f}) | {new_contact_error_mm:.2f} |'.format(
                                 name=targets[entry['map_template'] - 1]['name'], **entry))
    return '\n'.join(lines)
