"""Summarize matching v1/v2 experiment results, with running seeds labeled."""

import argparse
from datetime import datetime, timedelta, timezone
import json
import re
from statistics import mean, median

from run_ig_experiment import RESULTS, VERSIONS, defaults, sha256


REPORT = RESULTS.parent / 'current_IG_assembly_sweep_v2_实验分析报告.md'
FIGURE = RESULTS / 'comparison.png'
LEGACY_V2_SHA256 = '49f8fef5ad6bc336880102d4ca56ed188ecd82ee6b0348fd6dd93ba619fff8ee'
TRIAL_V2_SHA256 = 'd579df747e36c68ac5d25aaf1533f4b3e848a3480a2d8398fea8160d060a581e'
ADAPTIVE = RESULTS / 'adaptive'
NAMES = ['圆柱', '圆锥', '五棱柱', '六棱柱', 'L 形柱', 'T 形柱', '矩形柱', '十字柱']
PROGRESS = re.compile(r'step=\s*(\d+)\s+assembled=(\d+)/8\s+located=(\d+)/8\s+attempts=(\d+)')


def validate(row, version, seed, solids, budget, digest):
    assert (row['version'], row['seed'], row['solid_count'], row['budget'], row['sha256']) == (
        version, seed, solids, budget, digest)
    decisions = row['decisions']
    actual_steps = row['completion'] if row['completion'] is not None else budget
    assert actual_steps == row['total_steps'] == row['exploration_steps'] + row['attempts']
    assert len(decisions) == actual_steps
    assert sum(d['mode'] == 'assembly' for d in decisions) == row['attempts']
    assert row['attempts'] - row['failures'] == row['assembled_count']
    assert len(row['exploration_contacts']) == row['exploration_steps']
    if 'feedback_profile' not in row or version == 'v1':
        assert all(value >= 2 for value in row['exploration_contacts'])
    for key, final in [('assembled', row['assembled_count']), ('located', row['final_located']),
                       ('risk', row['risk'][actual_steps])]:
        assert len(row[key]) == budget + 1
        assert all(value == final for value in row[key][actual_steps:])
    assert row['first'] == next((step for step, count in enumerate(row['located']) if count == 8), None)
    assert row['completion'] == next((step for step, count in enumerate(row['assembled']) if count == 8), None)
    deferred = 0
    profile = row.get('feedback_profile')
    for step, decision in enumerate(decisions, 1):
        assert decision['step'] == step
        explore = decision['exploration_utility']
        assembly = decision['assembly_utility']
        assert decision['mode'] == ('assembly' if assembly > explore else 'explore')
        assert decision['utility'] == max(explore, assembly)
        if version == 'v2':
            weight = decision.get('assembly_feedback_weight', 0.4)
            stop_information = decision.get('assembly_stop_information', 0.0)
            expected = 0.6 * decision['assembly_explore_score'] + weight * (decision['assembly_binary_mi'] + stop_information)
            assert abs(assembly - expected) <= 1e-12
            assert 0 <= decision['assembly_binary_mi'] <= 0.69314718056
            assert stop_information >= 0.0
            if profile:
                ramp = 2 if profile in ('release', 'calibrated_fast') else 7
                maximum = 0.4 if profile in ('fixed', 'geometry') else 3.2
                assert abs(weight - (0.4 + (maximum - 0.4) * min(deferred / ramp, 1.0))) <= 1e-12
                deferred = deferred + 1 if decision['mode'] == 'explore' and decision['assembly_candidates'] else 0


def first_attempt(row):
    return next((d['step'] for d in row['decisions'] if d['mode'] == 'assembly'), None)


def comparable_means(rows, key):
    return '{:.2f}'.format(mean(row[key] for row in rows)) if rows else '—'


def summarize(rows, budget):
    if not rows:
        return '—'
    full = sum(row['completion'] is not None for row in rows)
    located = sum(row['final_located'] == 8 for row in rows)
    first = mean(row['first'] or budget for row in rows)
    completion = mean(row['completion'] or budget for row in rows)
    cost = [row['completion'] for row in rows if row['completion'] is not None]
    return (full, located, first, completion, mean(cost) if cost else None)


def latest_progress(path):
    if not path.is_file():
        return '等待批跑', None
    data = path.read_text(encoding='utf-8', errors='replace')
    matches = PROGRESS.findall(data)
    if 'Traceback (most recent call last)' in data:
        return '运行异常，见日志', None
    if not matches:
        return '等待首个进度记录', None
    step, assembled, located, attempts = map(int, matches[-1])
    status = '第 {} 步，定位 {}，装配 {}，尝试 {}'.format(step, located, assembled, attempts)
    if 'CONTROL STOPPED' in data:
        status = '消融已停止，最后日志' + status
    return status, step


def plot(rows, budget, output=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.3), constrained_layout=True)
    for version, runs in rows.items():
        color = '#34659e' if version == 'v1' else '#b9532c'
        label = 'Original' if version == 'v1' else 'v2'
        for axis, key, title in zip(axes, ('located', 'assembled', 'risk'),
                                    ('Correct MAP poses', 'Objects assembled', 'Belief risk')):
            curves = np.asarray([row[key] for row in runs])
            axis.plot(curves.mean(axis=0), label=label, color=color, linewidth=2)
            axis.set(title=title, xlabel='High-level action', xlim=(0, budget))
            axis.grid(alpha=0.2)
    axes[0].set(ylim=(0, 8.2))
    axes[1].set(ylim=(0, 8.2))
    axes[2].set(ylim=(0, 1))
    axes[0].legend(frameon=False)
    fig.savefig(output or FIGURE, dpi=180, facecolor='white')
    plt.close(fig)


def write_report(rows, seeds, solids, budget, digests, stopped=False):
    complete = all(len(runs) == len(seeds) for runs in rows.values())
    by_seed = {version: {row['seed']: row for row in runs} for version, runs in rows.items()}
    v2 = rows['v2']
    paired = sorted(by_seed['v1'].keys() & by_seed['v2'].keys())
    paired_successes = [seed for seed in paired if all(by_seed[v][seed]['completion'] for v in rows)]
    completed = {version: sum(row['completion'] is not None for row in runs) for version, runs in rows.items()}
    timestamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M')
    if stopped and not complete:
        status_line = ('**批跑停止时的实验报告。** 原版已保存 {}/{} 个完整结果，v2 已保存 {}/{} 个完整结果。'
                       '其余 v2 场景列出停止前最后一条已保存的进度日志。'
                       .format(len(rows['v1']), len(seeds), len(v2), len(seeds)))
    else:
        status_line = ('在同一组 {} 个场景、每个场景 {} 步预算下，原版全装配 **{}/{}**，v2 全装配 **{}/{}**。'
                       .format(len(seeds), budget, completed['v1'], len(seeds), completed['v2'], len(seeds)) if complete
                       else '**阶段报告。** 已取得原版 {}/{} 个和 v2 {}/{} 个完整运行结果。待结束的 seed 单列最近日志进度。'
                            .format(len(rows['v1']), len(seeds), len(v2), len(seeds)))
    lines = ['# v2 探索与装配统一评分实验', '', '更新于 {}（北京时间）。'.format(timestamp), '',
             status_line, '',
             '## 评分方式', '',
             '原版在跨动作比较时采用压缩后的探索分数，覆盖分支给固定原始分 0.7。装配分数还包含预测成功概率乘以 8。v2 使用原扫掠探索的未压缩组合分数作为共同尺度，覆盖候选也按实际位姿打分。', '',
             '$$G(c)=I_{\\mathrm{contact}}(c)+0.1G_{\\mathrm{pose}}(c)+0.5N_{\\mathrm{xy}}(c)+0.35G_{\\mathrm{sweep}}(c)+0.75N_{\\mathrm{sweep}}(c)$$',
             '',
             '空间新颖度由候选目标到最近已执行动作目标的平面距离除以 2 mm，并截断到 [0, 1]。扫掠信息与新颖度仍用预测下降和自由体素评估。', '',
             '$$S_{\\mathrm{explore}}=G(c_E),\\qquad S_{\\mathrm{assembly}}(c_A)=0.6G(c_A)+0.4I_{\\mathrm{feedback}}(c_A)$$',
             '',
             '每个现有装配候选都按其完整位姿计算 $G$，并沿用原二值反馈估计。预测成功概率通过原反馈模型影响 $I_{\\mathrm{feedback}}$。取分数最高的装配候选，只有严格超过探索候选才执行装配，平分时执行探索。该评分由多个加权项组成，反馈项采用自然对数的熵，几何项含工程代理和新颖度。', '',
             '## 实验设置', '',
             '- seed {}–{}，每个场景 {} 个凹孔、{} 个凸体，每个 seed 最多 {} 个探索或装配宏动作。'.format(
                 seeds[0], seeds[-1], 8 - solids, solids, budget),
             '- 两版调用同一结构的 `run_one`，关闭实时绘图，记录逐步定位、装配、风险和决策。碰撞几何、工具顺序、拟合、候选生成和反馈更新沿用原实现。',
             '- MAP 定位以中心误差 <1 mm、对称等价角差 <5° 且凹凸角色正确为准。全装配指八件均确认成功。每次探索包含的内部滑动和采样另计。',
             '- 未在预算内达到的事件记为“—”，截断步数按预算计。程序在全装配后停止执行，曲线保留末值至预算处。',
             '',
             '## 逐 seed 结果', '',
             '| Seed | 原版首次全定位 | 原版全装配 | v2 实际动作 | v2 末步或最近日志 | v2 首次全定位 / 全装配 | v2 探索 / 装配尝试 |',
             '|---:|---:|---:|---:|:---:|:---:|:---:|']
    pending = {}
    for seed in seeds:
        old, new = (by_seed[version].get(seed) for version in ('v1', 'v2'))
        if new:
            result = '{} | {} / {} | {} / {} | {} / {}'.format(
                new['total_steps'], new['final_located'], new['assembled_count'], new['first'] or '—',
                new['completion'] or '—', new['exploration_steps'], new['attempts'])
        else:
            status, last_step = latest_progress(RESULTS / 'v2' / 'seed_{:02d}.log'.format(seed))
            if last_step is not None:
                pending[seed] = last_step
            prefix = '已停止' if stopped else '待取得终态'
            result = '{} | {} | — | —'.format(prefix, status)
        lines.append('| {} | {} | {} | {} |'.format(seed, old and old['first'] or '—',
                     old and old['completion'] or '—', result))

    lines.extend(['', '## 汇总', '',
                  '| 指标 | 原版（{} 个结果） | v2（{} 个结果） |'.format(len(rows['v1']), len(v2)),
                  '|---|---:|---:|'])
    for label, key in [('末步平均正确定位件数', 'final_located'), ('末步平均装配件数', 'assembled_count'),
                       ('平均实际动作数', 'total_steps'), ('平均探索动作数', 'exploration_steps'),
                       ('平均装配尝试数', 'attempts'), ('平均失败尝试数', 'failures'),
                       ('平均保留接触点数', 'retained_points'), ('平均触觉读数（程序计数）', 'physical_readouts'),
                       ('平均贴板搜索平移（mm）', 'contact_search_translation')]:
        lines.append('| {} | {} | {} |'.format(label, *(comparable_means(rows[v], key) for v in rows)))
    summary = {version: summarize(runs, budget) for version, runs in rows.items()}
    for version, name in [('v1', '原版'), ('v2', 'v2')]:
        if not rows[version]:
            continue
        full, located, first, completion, successful = summary[version]
        lines.extend(['', '{}在 {} 个已结束的场景中全装配 {} 个，末步全定位 {} 个。首次全定位与全装配的截断均值分别为 {:.1f} 和 {:.1f} 步。'
                      .format(name, len(rows[version]), full, located, first, completion)])
        if successful is not None:
            lines.append('该版全装配场景的平均完成步数为 {:.1f}。'.format(successful))
    if not complete:
        lines.extend(['', '上述 v2 汇总使用有完整逐步记录的场景。'])
        if len(rows['v1']) == len(seeds):
            v1_steps = sum(row['total_steps'] for row in rows['v1'])
            v2_steps_lower_bound = sum(row['total_steps'] for row in v2) + sum(pending.values())
            difference = v2_steps_lower_bound - v1_steps
            lines.append('将没有完整记录的 v2 场景按最近日志步数计入，全部 {} 个场景共记录 v2 至少 {} 个动作，原版共 {} 个。'
                         '因此每场景的平均动作数差（v2 减原版）下限为 {:+.1f}。'
                         .format(len(seeds), v2_steps_lower_bound, v1_steps, difference / len(seeds)))
        lagging = [seed for seed, step in pending.items()
                   if seed in by_seed['v1'] and by_seed['v1'][seed]['completion'] is not None
                   and step >= by_seed['v1'][seed]['completion']]
        if lagging:
            label = '已停止的 seed' if stopped else '仍在运行的 seed'
            lines.append('{} {} 已达到原版全装配的步数，日志中仍有未装配对象。'
                         .format(label, '、'.join(map(str, lagging))))
    if paired_successes:
        changes = [by_seed['v2'][s]['completion'] - by_seed['v1'][s]['completion'] for s in paired_successes]
        lines.extend(['', '两版均全装配的 {} 个配对场景中，v2 完成步数变化的中位数为 {:+.0f}，范围为 {:+d} 至 {:+d} 步。'
                      .format(len(changes), median(changes), min(changes), max(changes))])
        explore_change = mean(by_seed['v2'][s]['exploration_steps'] - by_seed['v1'][s]['exploration_steps']
                              for s in paired_successes)
        attempt_change = mean(by_seed['v2'][s]['attempts'] - by_seed['v1'][s]['attempts']
                              for s in paired_successes)
        lines.append('在这组配对场景中，v2 平均增加 {:.1f} 个总动作，探索动作和装配尝试分别变化 {:+.1f} 和 {:+.1f} 步。'
                     .format(mean(changes), explore_change, attempt_change))
    if complete or (stopped and paired):
        lines.extend(['', '![两版平均定位、装配与风险曲线](ig_v2_experiment/comparison.png)',
                      '', '*图表按两版均有完整记录的 {} 个 seed（{}）取均值。提前全装配的场景保持末值。*'
                          .format(len(paired), '、'.join(map(str, paired))),
                      '', '| 动作步 | 原版平均定位 / 装配 | v2 平均定位 / 装配 |',
                      '|---:|:---:|:---:|'])
        for step in sorted({min(budget, point) for point in (50, 100, 200, 400, budget)}):
            values = [mean(by_seed[version][seed][key][step] for seed in paired)
                      for version in ('v1', 'v2') for key in ('located', 'assembled')]
            lines.append('| {} | {:.2f} / {:.2f} | {:.2f} / {:.2f} |'.format(step, *values))

    lines.extend(['', '## 动作选择诊断', '',
                  '| Seed | 首次尝试（原版 / v2） | 首次装配成功（原版 / v2） | v2 无候选步数 | v2 有候选仍探索步数 | v2 最终未完成的当前工具 |',
                  '|---:|:---:|:---:|---:|---:|:---:|'])
    for seed in paired:
        old, new = (by_seed[version][seed] for version in ('v1', 'v2'))
        decisions = new['decisions']
        no_candidate = sum(d['assembly_candidates'] == 0 for d in decisions)
        lost = sum(d['assembly_candidates'] > 0 and d['mode'] == 'explore' for d in decisions)
        first_success = [next((step for step, count in enumerate(run['assembled']) if count), '—')
                         for run in (old, new)]
        lines.append('| {} | {} / {} | {} / {} | {} | {} | {} |'.format(
            seed, first_attempt(old) or '—', first_attempt(new) or '—', *first_success, no_candidate, lost,
            NAMES[new['final_tool']] if new['final_tool'] is not None else '—'))
    if paired:
        delayed = sum((first_attempt(by_seed['v2'][s]) or budget + 1) >
                      (first_attempt(by_seed['v1'][s]) or budget + 1) for s in paired)
        lines.extend(['', '在 {} 个已结束的配对场景中，{} 个 v2 场景的首次装配尝试更晚，或到预算结束仍未尝试。'
                      .format(len(paired), delayed)])

    if v2:
        considered = [d for row in v2 for d in row['decisions'] if d['assembly_candidates'] > 0]
        if considered:
            won = sum(d['mode'] == 'assembly' for d in considered)
            feedback_decisive = sum(d['mode'] == 'assembly'
                                    and 0.6 * d['assembly_explore_score'] <= d['exploration_utility']
                                    for d in considered)
            lines.extend(['', 'v2 有装配候选的 {} 步中，装配得分胜出 {} 步（{:.1%}）。'.format(
                len(considered), won, won / len(considered)),
                '其中 {} 步的胜出候选依靠反馈项才超过探索得分。这个计数比较当步胜出候选的分数。'
                .format(feedback_decisive)])
        longest = max(v2, key=lambda row: first_attempt(row) or budget + 1)
        attempt = first_attempt(longest)
        prefix = longest['decisions'][:attempt - 1] if attempt else longest['decisions']
        eligible = [d for d in prefix if d['assembly_candidates'] > 0]
        lines.extend(['', '例如 seed {} 在首次装配尝试之前执行了 {} 个探索动作，其中 {} 步已有装配候选。'
                      .format(longest['seed'], len(prefix), len(eligible))])
        if eligible:
            closest = min(eligible, key=lambda d: d['exploration_utility'] - d['assembly_utility'])
            lines.append('该段分数最接近的是第 {} 步，探索得分 {:.4f}，最佳装配得分 {:.4f}。'
                         .format(closest['step'], closest['exploration_utility'], closest['assembly_utility']))
        rejected = [d for d in considered if d['mode'] == 'explore']
        if rejected:
            high_probability = max(rejected, key=lambda d: d['assembly_probability'])
            lines.append('被探索压过的当步最佳装配候选中，最高预测成功概率为 {:.1%}。该步装配得分 {:.4f}、探索得分 {:.4f}。'
                         .format(high_probability['assembly_probability'], high_probability['assembly_utility'],
                                 high_probability['exploration_utility']))
        lines.extend(['',
                      '二元熵的上限是 $\\ln 2$，因此反馈最多给装配评分增加约 0.2773。若两类候选的几何分相同且至少为 $\\ln 2$，装配无法严格超过探索。该阈值与去掉成功奖励共同解释了为什么高预测成功概率也可能伴随较晚的装配尝试。',
                      '',
                      '## 验证与复现', '',
                      '汇总从每个 seed 的 JSON 读取。脚本核对动作计数、末态曲线、每次探索的新增点下限、逐步仲裁与 v2 的 0.6 / 0.4 公式。数据覆盖这一组全凹孔场景。'])
    lines.extend(['', '- [v2 源码](current_IG_assembly_sweep_v2.py)',
                  '- [批跑与逐步记录代码](run_ig_experiment.py)',
                  '- [批跑日志](ig_v2_experiment/batch.stdout.log)',
                  '- [原版逐 seed 数据](ig_v2_experiment/v1)和 [v2 逐 seed 数据](ig_v2_experiment/v2)',
                  '- 原版 SHA-256 `{}`'.format(digests['v1']),
                  '- v2 SHA-256 `{}`'.format(digests['v2']), '',
                  '在项目根目录可重跑批处理并生成完整结果报告。', '',
                  '```powershell',
                  '.\\.venv\\Scripts\\python.exe -B .\\current_IG_assembly_sweep\\run_ig_experiment.py --workers 10',
                  '.\\.venv\\Scripts\\python.exe -B .\\current_IG_assembly_sweep\\report_ig_experiment.py --require-complete',
                  '```', ''])
    if stopped and not complete:
        lines.extend(['根据已保存的日志和 JSON 重建本报告时，单独运行报告脚本并传入 `--stopped`。', ''])
    profile = RESULTS / '.profiling' / 'seed8.profile'
    if profile.is_file():
        samples = [line.rsplit(' ', 1) for line in profile.read_text(encoding='utf-8').splitlines() if line]
        count = sum(int(frequency) for _, frequency in samples)
        counting = sum(int(frequency) for stack, frequency in samples if ';new_count (' in stack)
        if count:
            lines.extend(['## 运行耗时诊断', '',
                          '对 v2 的 seed 8 做了 5 秒 CPU 调用栈采样。{} 次采样中有 {} 次（{:.1%}）位于贴板搜索的新增接触点计数函数 `new_count()`。该函数在滑动过程中反复拼接接触数组并对体素去重。这里的比例仅描述抽样时段。'
                          .format(count, counting, counting / count), ''])
    reruns = RESULTS / 'incremental' / 'v2'
    rerun_rows = []
    for seed in seeds:
        path = reruns / 'seed_{:02d}.json'.format(seed)
        if path.is_file():
            rerun = json.loads(path.read_text(encoding='utf-8'))
            validate(rerun, 'v2', seed, solids, budget, digests['v2'])
            assert rerun['incremental_contact_count']
            standard = by_seed['v2'].get(seed)
            comparison = '正式批跑已停止' if stopped else '正式运行中'
            if standard:
                comparable_fields = (standard.keys() | rerun.keys()) - {'seconds', 'incremental_contact_count'}
                matched = all(standard.get(key) == rerun.get(key) for key in comparable_fields)
                comparison = '逐步记录一致' if matched else '记录有差异'
            rerun_rows.append('| {} | {} | {} / {} | {} |'.format(
                seed, rerun['total_steps'], rerun['final_located'], rerun['assembled_count'], comparison))
            continue
        log = reruns / 'seed_{:02d}.log'.format(seed)
        if log.is_file():
            data = log.read_text(encoding='utf-8', errors='replace')
            if 'RuntimeError: Surface contact search exhausted the public plane without two novel feature points' in data:
                comparison = '接触搜索耗尽，未找到两个新增特征点'
            elif 'Traceback (most recent call last)' in data:
                comparison = '异常中止，详见日志'
            else:
                comparison = '复跑已停止' if stopped else '暂无完整结果'
            rerun_rows.append('| {} | — | — | {} |'.format(seed, comparison))
    if rerun_rows:
        lines.extend(['## 增量计数复跑', '',
                      '复跑仅在实验脚本内用增量集合更新新增接触点计数。报告主表使用正式批次。两批运行的并发负载不同。', '',
                      '| Seed | 复跑动作数 | 定位 / 装配 | 与正式结果核对 |', '|---:|---:|:---:|:---|',
                      *rerun_rows, ''])
    temp = REPORT.with_suffix('.md.tmp')
    temp.write_text('\n'.join(lines), encoding='utf-8')
    temp.replace(REPORT)


def report_adaptive(seeds, solids, budget, digests, require_complete):
    release_digest = digests['v2']
    profiles = {'原版': (RESULTS / 'v1', 'v1', digests['v1'], None),
                '旧 v2': (RESULTS / 'v2', 'v2', LEGACY_V2_SHA256, None),
                '仅动态权重': (ADAPTIVE / 'dynamic' / 'v2', 'v2', TRIAL_V2_SHA256, 'dynamic'),
                '固定权重与观测修正': (ADAPTIVE / 'geometry' / 'v2', 'v2', TRIAL_V2_SHA256, 'geometry'),
                '校准与七步升权': (ADAPTIVE / 'calibrated' / 'v2', 'v2', TRIAL_V2_SHA256, 'calibrated'),
                '校准与两步升权': (ADAPTIVE / 'calibrated_fast' / 'v2', 'v2', TRIAL_V2_SHA256, 'calibrated_fast'),
                '组合方案': (ADAPTIVE / 'combined' / 'v2', 'v2', TRIAL_V2_SHA256, 'combined'),
                '最终 v2': (ADAPTIVE / 'release' / 'v2', 'v2', release_digest, 'release')}
    results = {}
    for label, (folder, version, digest, profile) in profiles.items():
        runs = results[label] = {}
        for seed in seeds:
            path = folder / 'seed_{:02d}.json'.format(seed)
            if path.is_file():
                row = json.loads(path.read_text(encoding='utf-8'))
                validate(row, version, seed, solids, budget, digest)
                assert row.get('feedback_profile') == profile
                assert not row.get('incremental_contact_count', False)
                runs[seed] = row
    baseline, old, combined, release = (results[label] for label in ('原版', '旧 v2', '组合方案', '最终 v2'))
    complete = len(baseline) == len(release) == len(seeds)
    if require_complete and not complete:
        raise SystemExit('Incomplete final v2 experiment: {}'.format(len(release)))
    historical = [d for row in old.values() for d in row['decisions']]
    eligible = [d for d in historical if d['assembly_candidates']]
    missed = [d for d in eligible if d['mode'] == 'explore']
    zero = [d for d in missed if d['assembly_binary_mi'] < 1e-12]
    thresholds = [(d['exploration_utility'] - 0.6 * d['assembly_explore_score']) / d['assembly_binary_mi']
                  for d in missed if d['assembly_binary_mi'] >= 1e-12]
    lines = ['# v2 动态装配信息增益实验', '',
             '更新于 {}（北京时间）。'.format(datetime.now(timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M')), '',
             '原版保存了 {}/{} 组完整结果，最终 v2 已保存 {}/{} 组。'.format(len(baseline), len(seeds), len(release), len(seeds)), '',
             '## 为什么旧 v2 多探索、少尝试装配', '',
             '在旧 v2 的 {} 组完整记录中，有装配候选的 {} 步里，{} 步仍选择探索。另有 {} 步没有候选。'
             .format(len(old), len(eligible), len(missed), len(historical) - len(eligible)), '',
             '上述落选步中，{} 步的最佳装配候选二值互信息小于 $10^{{-12}}$，其中 {} 步发生在圆锥阶段。'
             '当成功或失败几乎可确定时，二值反馈可消除的不确定性很小。旧权重 0.4 对反馈项的最大贡献是 $0.4\\ln 2\\approx 0.277$。'
             .format(len(zero), sum(d['held'] == 1 for d in zero)), '',
             '固定旧记录的每一步和当步最佳装配候选，将反馈权重从 0.4 提到 1.0、2.0、3.2，可翻转 {}、{}、{} 个落选步。'
             '正互信息候选的权重阈值中位数为 {:.2f}。这些是逐步重新计分，实际改变决策后会走出不同轨迹。'
             .format(*(sum(th < w for th in thresholds) for w in (1., 2., 3.2)), median(thresholds)), '',
             '原版还给装配预测成功概率乘以 8 的任务奖励。旧 v2 删除了奖励，同时使用未压缩的探索组合分数。'
             '独立覆盖候选按实际位姿评分，新颖度在距离历史目标达到 2 mm 后即取满分。装配多在已知目标邻域进行，因此几何分常偏低。', '',
             '旧 v2 只用宏动作目标建立新颖度历史，遗漏滑动已测得的接触点。候选装配的几何分还使用了配合位姿高度，'
             '而实际接近观测在相同 XY 和朝向下以 −12 mm 为名义终点。晚装配也会推迟固定当前位姿、重整候选地图和换工具。', '',
             '贴板搜索的原计数在每个内部探测后重新合并观测。两组独立复跑还出现遍历网格后不足两个新增特征点的情形。', '',
             '## 代码修改', '',
             '探索公式的各项系数保持原样，两类候选共用同一评分函数。装配仍按 $0.6G(c_A) + w_t I_{\\mathrm{feedback}}$ '
             '与探索 $G(c_E)$ 直接比较，平分时选探索。', '',
             '- 连续 $d$ 步有装配候选且仍选探索时，$w_t=0.4+(3.2-0.4)\\min(d/R,1)$。尝试任一候选后或当步无候选时清零。'
             '最终 v2 采用 $R=2$，即 0.4、1.8、3.2。0.6 为固定几何系数，权重为无量纲乘子。',
             '- 几何评分使用装配已有的接近观测位姿。两类候选的 XY 新颖度均加入已测接触点，仍使用原 2 mm 归一化。',
             '- 反馈信息组合原二值互信息与 $P(B=1)H(J\\mid B=1)$，$J$ 是控制器记录的螺旋成功停点索引。'
             '在有限后验样本内模拟各假设首次命中，按原可靠性加权。这是自然对数的条件熵，只有多种成功停点时才增加评分。'
             '原探索分仍含新颖度与几何代理，因此整个组合分是统一的评分尺度，熵分量使用 nat。',
             '- 搜索按原 0.25 mm 体素增量维护新增接触点集合。穷尽网格时保留实际获得的观测，并继续下一高层动作。统计新增不足 2 点的探索。', '',
             '最终 v2 额外设置一个未被当前候选地图覆盖的位姿假设。若当前有 $m$ 张候选地图，'
             '保留质量 $\\gamma=m/(m+0.5)$ 给原候选分布，剩余质量代表装配容差外的位姿。'
             '二值互信息变为 $h(\\gamma p)-\\gamma[h(p)-I_B]$，成功停点项乘以 $\\gamma$。'
             '这是用于检验零熵退化的假设，0.5 为试验先验质量。', '',
             '## 实验设置', '',
             'seed {}–{}，每个场景 {} 个凹孔、{} 个凸体，预算 {} 步。关闭实时绘图。首次 MAP 指全部八个目标首次正确定位。'
             '原版结果来自同一代码哈希、同一组初始条件的已保存基线。组合方案、两步升权校准和最终源码运行全部 seed。'
             '其余消融使用 seed 0、2、7。组合方案使用七步升权、观测修正和停点信息。'
             .format(seeds[0], seeds[-1], 8 - solids, solids, budget), '',
             '## 逐 seed 结果', '',
             '每格依次为首次 MAP、全装配、探索次数、装配尝试数。`—` 表示完整运行中未达到该事件。', '',
             '| seed | 原版 | 旧 v2 | 仅动态权重 | 固定权重与观测修正 | 校准与七步升权 | 校准与两步升权 | 组合方案 | 最终 v2 |',
             '|---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|']
    for seed in seeds:
        cells = []
        for label, (folder, _, _, profile) in profiles.items():
            row = results[label].get(seed)
            if row:
                cells.append('{} / {} / {} / {}'.format(row['first'] or '—', row['completion'] or '—',
                                                       row['exploration_steps'], row['attempts']))
            elif profile and (profile in ('combined', 'calibrated_fast', 'release') or seed in (0, 2, 7)):
                cells.append(latest_progress(folder / 'seed_{:02d}.log'.format(seed))[0])
            else:
                cells.append('无完整记录' if not profile else '未安排')
        lines.append('| {} | {} |'.format(seed, ' | '.join(cells)))
    lines.extend(['', '## 配对与消融', '',
                  '| 方案 | 与原版配对数 | 全定位 / 全装配 | 首次 MAP 平均变化 | 全装配平均变化 | 探索 / 尝试平均变化 |',
                  '|---|---:|:---:|---:|---:|:---:|'])
    for label, runs in list(results.items())[1:]:
        common = sorted(baseline.keys() & runs.keys())
        if common:
            events = [sum(runs[s][event] is not None for s in common) for event in ('first', 'completion')]
            changes = [mean((runs[s][field] if runs[s][field] is not None else budget)
                            - (baseline[s][field] if baseline[s][field] is not None else budget) for s in common)
                       for field in ('first', 'completion', 'exploration_steps', 'attempts')]
            lines.append('| {} | {} | {} / {} | {:+.1f} | {:+.1f} | {:+.1f} / {:+.1f} |'.format(
                label, len(common), *events, *changes))
    lines.extend(['', '配对表中，运行满预算仍未达到事件的场景按预算步数计。'])
    schedule = results['校准与两步升权']
    common = sorted(schedule.keys() & combined.keys())
    if common:
        lines.extend(['', '在与组合方案相同的 {} 个已保存 seed 上，两步升权校准的首次 MAP 和全装配步数分别平均变化 {:+.1f}、{:+.1f}，'
                      '装配尝试平均变化 {:+.1f}。'.format(
                          len(common), *(mean((schedule[s][k] if schedule[s][k] is not None else budget)
                                              - (combined[s][k] if combined[s][k] is not None else budget)
                                              for s in common) for k in ('first', 'completion', 'attempts')))])
    common = sorted(release.keys() & schedule.keys())
    if common:
        metadata = {'sha256', 'seconds', 'feedback_profile'}
        matched = sum(all(release[s].get(k) == schedule[s].get(k)
                          for k in (release[s].keys() | schedule[s].keys()) - metadata) for s in common)
        lines.extend(['', '最终源码与试验脚本两步校准实现共有 {} 个已保存配对，其中 {} 个逐步决策及结果完全一致。'
                      .format(len(common), matched)])
    common = sorted(release.keys() & old.keys())
    if common:
        first_delta, end_delta = [mean((release[s][k] or budget) - (old[s][k] or budget) for s in common)
                                  for k in ('first', 'completion')]
        lines.extend(['', '在旧 v2 和最终 v2 均有完整记录的 {} 个 seed 上，首次 MAP 平均变化 {:+.1f} 步，全装配平均变化 {:+.1f} 步。'
                      .format(len(common), first_delta, end_delta)])
    common = sorted(release.keys() & baseline.keys())
    if common:
        lines.extend(['', '### 最终 v2 与原版的绝对指标', '',
                      '| 指标（配对场景均值） | 原版 | 最终 v2 |', '|---|---:|---:|'])
        for label, key in [('首次 MAP 步数', 'first'), ('全装配步数', 'completion'),
                           ('探索次数', 'exploration_steps'), ('装配尝试数', 'attempts'),
                           ('失败装配尝试数', 'failures'), ('探索触觉读数', 'physical_readouts')]:
            values = [mean(runs[s][key] if runs[s][key] is not None else budget for s in common)
                      for runs in (baseline, release)]
            lines.append('| {} | {:.1f} | {:.1f} |'.format(label, *values))
        rates = [mean(runs[s]['attempts'] / runs[s]['total_steps'] for s in common) for runs in (baseline, release)]
        lines.append('| 装配尝试占比 | {:.1%} | {:.1%} |'.format(*rates))
        old_wait, new_wait = [median(next((i for i, count in enumerate(runs[s]['assembled']) if count), budget)
                                     for s in common) for runs in (baseline, release)]
        lines.extend(['', '首件装配成功步数的中位数为原版 {:.1f}、最终 v2 {:.1f}。'
                      .format(old_wait, new_wait)])
        if complete:
            lines.extend(['', '剩余完成步数差主要来自额外探索。'
                          '原版直接计入预测成功奖励，最终 v2 根据观测可消除的模型不确定性排序，因此两版仍会选择不同的装配位姿。'
                          '先验质量和升权速度是在本组场景选择的，结果适用于这里的 10 个全凹孔场景。'])
    ablation = results['仅动态权重']
    common = sorted(ablation.keys() & old.keys())
    if common:
        lines.extend(['', '同一组 seed {} 上，动态权重相对旧 v2 的装配尝试平均变化 {:+.1f}，'
                      '装配尝试占比平均变化 {:+.1%}。'
                      .format('、'.join(map(str, common)), mean(ablation[s]['attempts'] - old[s]['attempts'] for s in common),
                              mean(ablation[s]['attempts'] / ablation[s]['total_steps']
                                   - old[s]['attempts'] / old[s]['total_steps'] for s in common))])
    plotted = release or schedule or combined
    plotted_name = '最终 v2' if release else '校准与两步升权' if schedule else '组合方案'
    paired = sorted(baseline.keys() & plotted.keys())
    if paired:
        decisions = [d for row in plotted.values() for d in row['decisions'] if d['assembly_candidates']]
        wins = [d for d in decisions if d['mode'] == 'assembly']
        weight_decisive = sum(0.6*d['assembly_explore_score'] + 0.4*(d['assembly_binary_mi'] + d['assembly_stop_information'])
                              <= d['exploration_utility'] for d in wins)
        terminal_decisive = sum(0.6*d['assembly_explore_score'] + d['assembly_feedback_weight']*d['assembly_binary_mi']
                                <= d['exploration_utility'] for d in wins)
        weak = sum(n < 2 for row in plotted.values() for n in row['exploration_contacts'])
        lines.extend(['', '{}的完整记录中，有候选的 {} 步里选择装配 {} 次。以当步同一胜出候选重新计分，'
                      '{} 次依靠动态权重，{} 次依靠成功停点信息。新增不足 2 点的探索共有 {} 次。'
                      .format(plotted_name, len(decisions), len(wins), weight_decisive, terminal_decisive, weak), ''])
        horizon = max(runs[s]['total_steps'] for runs in (baseline, plotted) for s in paired)
        plot({'v1': [baseline[s] for s in paired], 'v2': [plotted[s] for s in paired]}, horizon,
             output=ADAPTIVE / 'comparison.png')
        lines.extend(['', '![匹配 seed 的定位、装配、风险曲线](ig_v2_experiment/adaptive/comparison.png)', '',
                      '曲线比较原版和{}，使用两版均已保存结果的 seed {}。'.format(plotted_name, '、'.join(map(str, paired)))])
    lines.extend(['', '## 数据与复现', '',
                  '- [修改后的 v2 源码](current_IG_assembly_sweep_v2.py)',
                  '- [批跑脚本](run_ig_experiment.py)',
                  '- [旧实验报告](current_IG_assembly_sweep_v2_实验分析报告.md)',
                  '- [新实验日志和 JSON](ig_v2_experiment/adaptive)',
                  '- 原版 SHA-256 `{}`'.format(digests['v1']),
                  '- 最终 v2 SHA-256 `{}`'.format(release_digest), '',
                  '在项目根目录复现最终 v2。复现实验阶段的配置时，传入 `--v2-source` 指向归档的试验源码，'
                  '再指定 `--feedback-profile` 为 `combined`、`calibrated_fast`、`dynamic`、`geometry` 或 `calibrated`。'
                  '后三个配置使用 `--seed 0 2 7`。',
                  '[试验阶段源码归档](../.codex_artifacts/ig_adaptive_release/trial_source.py)', '',
                  '```powershell',
                  '.\\.venv\\Scripts\\python.exe -B .\\current_IG_assembly_sweep\\run_ig_experiment.py --versions v2',
                  '.\\.venv\\Scripts\\python.exe -B .\\current_IG_assembly_sweep\\report_ig_experiment.py --adaptive --require-complete',
                  '```', ''])
    destination = RESULTS.parent / 'current_IG_assembly_sweep_v2_动态权重分析报告.md'
    temporary = destination.with_suffix('.md.tmp')
    temporary.write_text('\n'.join(lines), encoding='utf-8')
    temporary.replace(destination)
    print('Adaptive report written: {}'.format({k: len(v) for k, v in results.items()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--require-complete', action='store_true')
    parser.add_argument('--stopped', action='store_true', help='将未完成 seed 标记为已停止')
    parser.add_argument('--adaptive', action='store_true', help='汇总动态权重和消融实验')
    options = parser.parse_args()
    settings = defaults()
    seeds = range(settings['--seed-start'], settings['--seed-start'] + settings['--seeds'])
    solids, budget = settings['--solid-count'], settings['--budget']
    digests = {version: sha256(path) for version, path in VERSIONS.items()}
    if options.adaptive:
        report_adaptive(seeds, solids, budget, digests, options.require_complete)
        return
    digests['v2'] = LEGACY_V2_SHA256
    rows = dict(v1=[], v2=[])
    for version, runs in rows.items():
        for seed in seeds:
            path = RESULTS / version / 'seed_{:02d}.json'.format(seed)
            if path.is_file():
                row = json.loads(path.read_text(encoding='utf-8'))
                validate(row, version, seed, solids, budget, digests[version])
                runs.append(row)
    complete = all(len(runs) == len(seeds) for runs in rows.values())
    if options.require_complete and not complete:
        parser.error('Incomplete experiment: {}'.format({v: len(r) for v, r in rows.items()}))
    if complete or options.stopped:
        paired_seeds = set.intersection(*(set(row['seed'] for row in runs) for runs in rows.values()))
        if paired_seeds:
            plot({version: [row for row in runs if row['seed'] in paired_seeds]
                  for version, runs in rows.items()}, budget)
    write_report(rows, seeds, solids, budget, digests, stopped=options.stopped)
    print('Report written (complete={}, results={})'.format(complete, {v: len(r) for v, r in rows.items()}))


if __name__ == '__main__':
    main()
