# -*- coding: utf-8 -*-
"""五策略三维探索与装配：复用原几何后端，新增装配反馈和任务信息增益。

原simulate_assembly_3d.py只读导入；所有新图表写入results_v2，说明另存。
装配先确认名义位姿，失败后在3毫米半径内螺旋搜索；仍为二值容差宏动作，不模拟插入力和摩擦。
"""
import os  # 在数值库加载前限制底层线程，避免进程并发时过度竞争。
for _key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[_key] = '1'  # 每工作进程的数值计算只使用一个底层线程。
import argparse  # 提供实验与自检命令行入口。
import hashlib  # 核对原代码、原说明及运行期间的新源码未变化。
import math  # 计算局部高斯成功概率的误差函数。
import time  # 统计动作和实验的真实耗时。
from pathlib import Path  # 用绝对路径隔离新旧输出。
from concurrent.futures import ProcessPoolExecutor, as_completed  # 并行运行独立条件。
import numpy as np  # 处理点云、协方差与曲线。
import simulate_assembly_3d as base  # 只读复用原程序的几何、碰撞、匹配与四策略。
from scipy.optimize import linear_sum_assignment  # 对成功反馈约束后的库存重新指派。
from scipy.spatial import cKDTree  # 查询历史位置和点云的新颖性。
from PIL import Image  # 保存抽帧GIF并核验输出。

METHODS = ['random', 'raster', 'frontier', 'information_gain', 'information_gain_assembly']  # 五种比较方法。
COLORS = dict(base.COLORS, information_gain_assembly='#27865e')  # 新IG使用绿色。
ROOT = Path(__file__).resolve().parent  # 以源程序位置确定默认输出根目录。
CENTER_TOL = 1.  # 三维中心容差，单位毫米，沿用原定位标准。
ANGLE_TOL = 5.  # 对称等价姿态容差，单位度，沿用原定位标准。
VERSION = 'assembly-task-ig-v7-spiral-shared-ig'  # 有界螺旋和共同IG候选不变，验证较高任务收益权重。
SPIRAL_RADIUS = 3.  # 平面螺旋最大半径为3毫米，不调整高度和姿态。
SPIRAL_PITCH = .6  # 相邻螺旋圈的径向间距为0.6毫米。
SPIRAL_SPACING = .4  # 螺旋弧长采样间距约为0.4毫米。
ASSEMBLY_REWARD = 8.  # 一件成功的任务效用权重，与互信息明确区分；不修改探索候选与评分。


def mate_compatible(command, item):
    """只比较给定命令与给定地图项；可用于预测，不依赖隐藏场景。"""
    if command['kind'] != item['kind'] or command['female'] != bool(item['male']):
        return False  # 凸体需要母头、凹孔需要公头，模板也必须相同。
    center, angle = base.pose_error(command['pose'], item['pose'], item['kind'])
    return bool(center < CENTER_TOL and angle < ANGLE_TOL)  # 容差为严格小于。


def spiral_poses(command):
    """由公开指令生成固定有界阿基米德螺旋，路径不读取真实目标。"""
    origin = np.asarray(command['pose'], float)  # 名义六维位姿由当前地图提供。
    poses = [origin.copy()]  # 首先检查名义位姿，成功则不移动。
    theta = 0.  # 螺旋从名义中心开始。
    slope = SPIRAL_PITCH/(2.*np.pi)  # 半径等于此斜率乘展开角度。
    maximum = SPIRAL_RADIUS/slope  # 达到最大半径时结束。
    while theta < maximum:
        theta = min(maximum, theta+min(.4, SPIRAL_SPACING/np.sqrt(slope**2+(slope*theta)**2)))  # 限制角度增量，避免中心第一步跳过内圈。
        pose = origin.copy()  # 高度与旋转保持名义值。
        pose[:2] += slope*theta*np.array([np.cos(theta), np.sin(theta)])  # 只在参考平面内搜索。
        if np.all(pose[:2] >= [1., 1.]) and np.all(pose[:2] <= [119., 79.]):
            poses.append(pose)  # 不查询探索平面边界以外的搜索中心。
    return np.asarray(poses)  # 首点与后续搜索样本按实际执行顺序排列。


def spiral_hit(command, item, poses=None):
    """在指定螺旋样本中找首次满足容差的索引，不返回目标位姿。"""
    if command['kind'] != item['kind'] or command['female'] != bool(item['male']):
        return None  # 模板或公母角色不兼容时整条路径均不成功。
    poses = spiral_poses(command) if poses is None else poses  # 预测和执行共用完全相同的路径。
    unused_center, angle = base.pose_error(poses[0], item['pose'], item['kind'])  # 螺旋不改变方向。
    if angle >= ANGLE_TOL:
        return None  # 平面搜索不能修复超出容差的方向误差。
    indices = np.flatnonzero(np.linalg.norm(poses[:, :3]-item['pose'][:3], axis=1) < CENTER_TOL)  # 三维球形中心容差。
    return int(indices[0]) if len(indices) else None  # 选择沿路径最早的可配合样本。


def execute_assembly(scene, command):
    """先确认名义位姿，再执行有限螺旋；外部反馈仍只有成功/失败。"""
    if command.get('mode') != 'assembly':
        raise ValueError('Only assembly commands enter the mating-confirmation interface')
    poses = spiral_poses(command)  # 在读取场景之前固定整条动作路径。
    hits = [spiral_hit(command, site, poses) for site in scene]  # 真值仅在模拟器内部检验容差。
    hits = [index for index in hits if index is not None]  # 空集合表示完整螺旋均失败。
    stop = min(hits) if hits else len(poses)-1  # 成功立即停止，否则执行至搜索终点。
    command['spiral_path'] = poses[:stop+1].copy()  # 记录自身执行轨迹，不是目标真实轨迹。
    command['executed_pose'] = poses[stop].copy()  # 控制器已知的实际终止指令位姿。
    command['spiral_queries'] = stop+1  # 内部容差检查次数与高层动作计步分开报告。
    command['spiral_distance'] = float(np.linalg.norm(np.diff(poses[:stop+1, :3], axis=0), axis=1).sum())  # 螺旋平移长度。
    return bool(hits)  # 不返回真实中心、方向、对象身份或伪接触点。


class AssemblyBelief(base.Belief):
    """保留原拟合器；成功只固定命令位姿，失败只约束实际尝试的候选解释。"""
    def __init__(self):
        super().__init__()  # 初始化与原程序完全相同的接触和空闲空间表示。
        self.completed = {}  # 以模板编号保存通过二值确认的命令位姿，绝不保存真值。
        self.feedback = []  # 二值装配历史仅在内存中用于条件化地图。

    def update(self, observation):
        super().update(observation)  # 即使装配动作没有新接触也评估一次在线不确定性。
        self.condition()  # 将已经得到的装配反馈与当前有限地图结合。
        self.last_uncertainty = self.uncertainty()  # 保存反馈条件化后的逐步风险。
        return self.last_uncertainty  # 统一探索动作与装配动作的更新接口。

    def accept_feedback(self, command, success):
        self.feedback.append((dict(command, pose=command['pose'].copy()), bool(success)))
        if success:
            estimate = next((e for e in self.estimates if e['kind'] == command['kind']), None)
            covariance = np.diag([CENTER_TOL**2/3.]*3 + [np.deg2rad(ANGLE_TOL)**2/3.]*3)
            item = dict(estimate or {}, kind=command['kind'], male=command['female'],
                        pose=command.get('executed_pose', command['pose']).copy(), covariance=covariance, cost=0., score=0.,
                        surface_cost=0., rank=6, confirmed=True, assembled=True,
                        points=(estimate or {}).get('points', 0), track=(estimate or {}).get('track', -1))
            self.completed[command['kind']] = item  # 保存螺旋成功终止指令，仅保证容差内，不假设零协方差。
        self.condition()  # 立即利用新二值反馈，不等待下一次表面接触。
        self.last_uncertainty = self.uncertainty()  # 当前动作的风险包含本次装配反馈。

    def condition(self):
        if not self.feedback:
            return  # 第一条装配反馈到来前完全保留原后端与原地图。
        if not self.maps and not self.completed:
            return  # 尚无对象解释时保留原来的高不确定性。
        if self.tracks:
            scores = np.array([[c['score'] for c in t['candidates']] for t in self.tracks])
            scores = np.c_[scores, np.full((len(self.tracks), len(self.tracks)), 5.)]
            used_tracks = set()  # 已确认空间对象不能被重新分配到别的库存类别。
            for kind, known in self.completed.items():
                distances = [np.mean(abs(base.field(self.points[t['indices']], kind, known['pose'])))
                             for t in self.tracks]  # 仅将真实已观测点和成功命令比较。
                index = int(np.argmin(distances))
                if distances[index] < .3:
                    used_tracks.add(index)  # 关联确认对象的轨迹，仍不依赖审计归属。
                    known['track'] = index
                scores[:, kind] = 1e6  # 已完成模板不再抢占未完成对象的指派。
            for index in used_tracks:
                scores[index, :8] = 1e6  # 该空间簇留作已装配对象，不重复计数。
            rng = np.random.RandomState(870+self.steps)  # 与原地图扰动协议保持一致。
            maps = []
            for sample in range(6):
                perturb = np.zeros_like(scores) if sample == 0 else rng.gumbel(size=scores.shape)*.6
                rr, cc = linear_sum_assignment(scores+perturb)  # 对剩余库存做一对一匹配。
                items = []
                for i, j in zip(rr, cc):
                    if j < 8:
                        items.append(dict(self.tracks[i]['candidates'][j], track=i,
                                          male=bool(np.max(self.points[self.tracks[i]['indices'], 2]) > 1e-5)))
                cost = float(scores[rr, cc].sum())
                for command, success in self.feedback[-32:]:
                    if command['kind'] in self.completed:
                        continue  # 后续已成功的对象无需再用此前失败抑制。
                    prediction = any(spiral_hit(command, e, command.get('spiral_path')) is not None for e in items)  # 失败约束整条已执行搜索路径。
                    if prediction != success:
                        cost += 4.  # 只惩罚与实际二值反馈不符的假设，不注入真实位姿。
                items.extend(dict(e) for e in self.completed.values())
                maps.append(dict(items=items, score=cost))
            weights = base.softmax(-np.array([m['score'] for m in maps]))
            for item, weight in zip(maps, weights):
                item['weight'] = float(weight)  # 所有在线地图使用归一化反馈权重。
            self.maps = maps
            self.estimates = maps[int(np.argmax(weights))]['items']  # 反馈后的最大权重地图。
            for estimate in self.estimates:
                if estimate.get('assembled'):
                    continue
                alternative = scores.copy()
                alternative[estimate['track'], estimate['kind']] = 1e6
                ar, ac = linear_sum_assignment(alternative)
                primary_rows, primary_cols = linear_sum_assignment(scores)
                gap = float(alternative[ar, ac].sum()-scores[primary_rows, primary_cols].sum())
                needed = 3 if estimate['kind'] == 2 else 5 if estimate['kind'] in [0, 1] else 6
                translation = 3.*np.sqrt(max(0., np.linalg.eigvalsh(estimate['covariance'][:3, :3])[-1]))
                angular = 3.*np.sqrt(max(0., base.orientation_variance(estimate)))
                estimate['confirmed'] = bool(estimate['points'] >= 12 and estimate['rank'] >= needed and
                    gap > 1. and estimate['surface_cost'] < .015 and translation < 1. and angular < np.deg2rad(5.))
            self.labels = np.full(len(self.points), -1, int)
            for estimate in self.estimates:
                index = estimate.get('track', -1)
                if 0 <= index < len(self.tracks):
                    self.labels[self.tracks[index]['indices']] = estimate['kind']


class AssemblyPolicy(base.Policy):
    """五方法共用同一装配接口；只有新IG把装配动作作为信息与任务收益候选。"""
    def __init__(self, method, seed, belief, start_kind=1, inventory=None):
        super().__init__('information_gain' if method == METHODS[-1] else method,
                         seed, belief, start_kind)  # 原四种探索器直接复用。
        self.name = method  # 保留新IG的独立方法名称。
        self.order = list(range(start_kind, 8)) + list(range(start_kind))  # 成功后固定顺序切换。
        self.exploration_steps = 0  # 独立统计实际表面探索动作数。
        self.action_steps = 0  # 探索和装配共享的高层动作时钟，每个动作只推进一次。
        self.last_attempt = -100  # 仅供原四方法的公共周期装配协议计时。
        self.failed = []  # 保存尝试位姿和证据量，抑制没有新证据的重复失败。
        self.assembly_decisions = []  # 与原IG诊断分开记录任务成功概率和二值信息。
        self.last_decision = None  # 当前步最终被执行动作的完整效用分解。
        self.inventory = dict(inventory or {k: False for k in range(8)})  # 已知夹持库存的公母属性，不含环境位姿。

    @property
    def current_kind(self):
        return next((k for k in self.order if k not in self.belief.completed), None)

    def held_command(self, xyz, step, start_kind=1, direction=0):
        """同一个夹持零件用于本阶段所有探索；目标按工具支撑点定位。"""
        kind = self.current_kind  # 无论探索器内部步数如何，都禁止退回固定圆锥。
        female = self.inventory[kind]  # 公母角色来自已知库存，不随地图候选任意切换。
        direction = int(direction) % 5  # 各方法共享相同的有限工具姿态族。
        tilt = [0., .18, -.18, .32, -.32][direction]
        rv = np.array([tilt, .12*np.sin(direction*2.399963), 0.])
        if kind == 1 and not female:
            rv[0] += np.pi  # 公头圆锥保持尖端向下，尺寸及几何完全不变。
        vertices = np.vstack([p['vertices'] for p in base.probe_cells(kind, female)])
        rotated = vertices.dot(base.rotation(rv).T)
        low = rotated[:, 2].min()
        support = rotated[rotated[:, 2] <= low+1e-6].mean(axis=0)
        xyz = np.asarray(xyz, float).copy()
        target_xy = xyz[:2].copy()  # 对圆锥为尖端；对平端和母头为最低支撑集合的平均点。
        xyz[:2] -= support[:2]  # 倾斜时补偿当前实际工具的支撑点偏移。
        xyz[2] = -12.  # 仅为期望终点；实际仍由连续碰撞在首次接触时停止。
        return dict(kind=kind, female=female, pose=np.r_[xyz, rv],
                    approach=np.array([0., 0., 1.]), target_xy=target_xy, held_kind=kind)

    def exploration_candidate(self):
        """临时注入当前工具命令工厂，仅影响本工作进程内本次候选生成。"""
        previous = base.command_at  # 只替换内存函数引用，不改动原源文件。
        base.command_at = self.held_command  # 原四策略的全部候选与IG预测接收实际夹持几何。
        try:
            return super().next(self.action_steps)  # 两种IG都按全部实际动作推进候选索引。
        finally:
            base.command_at = previous  # 即使候选生成失败也恢复导入模块，防止跨任务污染。

    def attempts(self):
        kind = self.current_kind  # 只允许尝试当前夹持物体，成功才切换下一件。
        if kind is None:
            return []
        result = []
        for m in self.belief.maps:
            for item in m['items']:
                if item['kind'] != kind or item.get('assembled') or item['points'] < 5:
                    continue  # 尚无足够接触证据时，不做纯随机插入查询。
                if bool(item['male']) != self.inventory[kind]:
                    continue  # 不允许为了某个估计临时把当前公头变成母头，反之亦然。
                command = dict(mode='assembly', kind=kind, female=self.inventory[kind],
                               pose=item['pose'].copy(), target_xy=item['pose'][:2].copy())
                local_count = self.local_evidence_count(command['pose'])
                repeated = any(c['kind'] == kind and c['female'] == command['female'] and
                               base.pose_error(command['pose'], c['pose'], kind)[0] < .15 and
                               base.pose_error(command['pose'], c['pose'], kind)[1] < .5 and
                               local_count < count+3 for c, count in self.failed[-64:])
                duplicate = any(base.pose_error(command['pose'], c['pose'], kind)[0] < .05 and
                                base.pose_error(command['pose'], c['pose'], kind)[1] < .2
                                for c in result)
                if not repeated and not duplicate:
                    result.append(command)  # 相同位姿只保留一次，不按坐标排序打乱MAP顺序。
        return result

    def assembly_information(self, command):
        """用确定性协方差样本预测整条螺旋的成功概率及二值反馈互信息。"""
        probabilities, weights = [], []  # 逐地图的预测成功率及地图权重。
        poses = spiral_poses(command)  # 与执行器共享有限搜索范围和离散采样。
        for candidate_map in self.belief.maps:
            item = next((entry for entry in candidate_map['items'] if entry['kind'] == command['kind']), None)  # 当前夹持模板的地图解释。
            probability = 0.  # 缺失或公母不匹配的地图不能预测成功。
            if item is not None and command['female'] == bool(item['male']):
                covariance = .5*(item['covariance']+item['covariance'].T)  # 消除浮点非对称。
                values, vectors = np.linalg.eigh(covariance)  # 六维局部协方差的确定性采样。
                offsets = vectors*np.sqrt(np.maximum(values, 0.)*8.)  # 中心权重1/4，十二个侧点各1/16，保持二阶矩。
                hypotheses = [item['pose']] + [item['pose']+sign*offsets[:, axis] for axis in range(6) for sign in [-1., 1.]]  # 同时传播位置与角度不确定性。
                masses = np.array([.25]+[.0625]*12)  # 非负归一化积分权重。
                outcomes = []  # 样本是否能在有限螺旋中配合。
                for sample_index, pose in enumerate(hypotheses):
                    hypothesis = dict(item, pose=pose)  # 只替换在线假设，禁止读取真实场景。
                    for failed, observed_count in self.failed[-32:]:
                        if failed['kind'] == command['kind'] and spiral_hit(failed, hypothesis, failed.get('spiral_path')) is not None:
                            masses[sample_index] *= np.exp(-4.)  # 与实际失败矛盾的局部样本降权。
                    outcomes.append(spiral_hit(command, hypothesis, poses) is not None)  # 预测整条路径而非仅名义点。
                masses /= masses.sum()  # 在已知失败反馈下重新归一化。
                probability = float(masses.dot(outcomes))  # 对局部位姿不确定性边缘化。
                probability *= min(1., item['points']/12.)*np.exp(-min(10., item['cost']/.1))  # 稀疏点和残差抑制不可靠拟合。
            probabilities.append(float(np.clip(probability, 0., 1.)))  # 保留确定失败和确定成功的端点。
            weights.append(candidate_map['weight'])  # 地图权重已包含接触和装配反馈。
        weights = np.asarray(weights, float)  # 可归一化浮点向量。
        if not len(weights):
            return 0., 0.  # 无地图时不声称存在装配成功收益。
        weights /= weights.sum()  # 使用全部有限地图的归一化权重。
        probability = float(weights.dot(probabilities))  # 边缘成功概率。
        def binary_entropy(value):
            return base.entropy([value, 1.-value])  # Bernoulli熵，单位为nat。
        information = max(0., binary_entropy(probability)-sum(weight*binary_entropy(value) for weight, value in zip(weights, probabilities)))  # 地图与二值反馈的互信息。
        return probability, information  # 成功收益与信息收益分别返回。


    def next(self, step):
        """两种IG共享探索候选，新IG每步仅比较探索效用与装配效用。"""
        if self.current_kind is None:
            raise RuntimeError('All objects already assembled')  # 全部完成后不再产生动作。
        assert step == self.action_steps  # 不允许装配后沿用旧探索索引。
        attempts = self.attempts()  # 五种方法共用地图位姿与失败重复抑制规则。
        due = step-self.last_attempt >= 5  # 原四方法保留公共周期确认。
        record = None  # 只有最终执行探索时才记录探索评分。
        if self.name != METHODS[-1] and due and attempts:
            command = attempts[0]  # 周期基线尝试首个地图候选。
            self.last_decision = dict(mode='assembly', probability=None, binary_mi=0., utility=0., source='common_periodic')  # 区分周期触发与效用选择。
        else:
            old_count = len(self.actions)  # 候选生成前的已执行动作数。
            old_decisions = len(self.decisions)  # 候选落选时需撤销临时诊断。
            exploration = self.exploration_candidate()  # 完全调用继承的原IG或对应基线。
            self.actions.pop()  # 候选尚未执行，先撤回父类自动写入的历史。
            if len(self.decisions) > old_decisions:
                record = self.decisions.pop()  # 保留候选评分，但尚不计为实际执行。
            assert len(self.actions) == old_count  # 候选生成不改变最终动作计数。
            command = dict(exploration, mode='explore', held_kind=self.current_kind)  # 当前工具贯穿探索与装配。
            raw_score = float(record['score']) if record and not record.get('coverage') else .7  # 覆盖分支无互信息，用固定调度效用。
            best = 1.-np.exp(-max(0., raw_score))  # 单调压缩不改变原IG内部候选排序。
            self.last_decision = dict(mode='explore', probability=0., binary_mi=0., utility=best, source='exploration', exploration_utility=best)  # 保存探索比较基准。
            best_assembly = 0.  # 保存全部装配候选的最大效用。
            if self.name == METHODS[-1]:
                for trial in attempts:
                    probability, information = self.assembly_information(trial)  # 螺旋成功概率与二值信息。
                    utility = ASSEMBLY_REWARD*probability+information  # 任务收益加信息收益，无冷却或失败后专用策略。
                    best_assembly = max(best_assembly, utility)  # 包含最终落选的装配候选。
                    if utility > best:
                        command, best = trial, utility  # 与同一步探索收益直接比较。
                        self.last_decision = dict(mode='assembly', probability=probability, binary_mi=information, utility=utility, source='task_information_gain', exploration_utility=1.-np.exp(-max(0., raw_score)))  # 保留完整决策证据。
            self.last_decision.update(assembly_utility=best_assembly, assembly_candidates=len(attempts))  # 离线诊断不改变决策。
        if command['mode'] == 'assembly':
            self.last_attempt = step  # 仅更新公共周期协议的上次尝试时刻。
        else:
            self.exploration_steps += 1  # 真实表面接触探索单独计数。
            if record is not None:
                self.decisions.append(record)  # 只保留最终执行的探索评分。
        self.actions.append(command)  # 装配无论结果如何，都作为一个实际访问进入共同历史。
        self.action_steps += 1  # 任意高层动作恰好消耗一个步数。
        self.assembly_decisions.append(dict(self.last_decision, step=step+1, held=self.current_kind))  # 一步一个最终动作记录。
        return command  # 下一步仍进入同一个选择函数。


    def feedback_result(self, command, success):
        if not success:
            self.failed.append((dict(command, pose=command['pose'].copy()), self.local_evidence_count(command['pose'])))  # 保存完整失败路径和当时局部证据量。
        self.belief.accept_feedback(command, success)  # 成功保存终止指令并立即改变当前夹持件。


    def local_evidence_count(self, pose):
        return int(np.sum(np.linalg.norm(self.belief.points[:, :2]-pose[:2], axis=1) < 13.))


def run_one(task):
    """固定动作总预算；每一步都评估不确定性，完成后仅把曲线保持至预算末端。"""
    seed, solids, method, budget, start_kind, example, progress = task
    scene = base.make_scene(seed, solids)
    environment = base.collision_environment(scene)  # 与原程序相同的真实场景及几何精度。
    checks = base.audit_material(scene, environment, seed)
    belief = AssemblyBelief()
    inventory = {site['kind']: bool(site['male']) for site in scene}  # 仅公开已知互补库存的公母属性，不公开位姿。
    policy = AssemblyPolicy(method, seed, belief, start_kind, inventory)
    risk, located, accepted, confirmed = [1.], [0], [0], [0]
    uncertainty = [belief.uncertainty()]
    assembled, attempts_curve, failed_curve = [0], [0], [0]
    contact_counts, frames, events, timings = [], [], [], []
    first = completion = None
    raw_points = background = blocked = attempts = failures = 0
    penetration = residual = 0.
    started = time.perf_counter()
    frame_steps = set(np.linspace(0, budget-1, 26).astype(int))
    switches = []
    held_history = []
    for step in range(budget):
        tick = time.perf_counter()
        if completion is not None:
            risk.append(risk[-1]); located.append(located[-1]); accepted.append(accepted[-1]); confirmed.append(confirmed[-1])
            uncertainty.append(dict(uncertainty[-1])); assembled.append(assembled[-1])
            attempts_curve.append(attempts); failed_curve.append(failures); contact_counts.append(0)
            continue  # 全部完成后不执行额外动作，统计曲线显式保持。
        expected_kind = policy.current_kind
        command = policy.next(step)
        held_history.append(dict(step=step+1, kind=command['kind'], female=command['female'], mode=command['mode']))
        assert command['kind'] == expected_kind
        assert command['kind'] == policy.current_kind  # 装配和探索都必须使用同一当前夹持件。
        assert command['female'] == policy.inventory[policy.current_kind]  # 工具角色在阶段内固定。
        if command['mode'] == 'assembly':
            success = execute_assembly(scene, command)
            attempts += 1; failures += int(not success)
            policy.feedback_result(command, success)
            if success:
                assert policy.current_kind != command['kind']
                switches.append(dict(step=step+1, previous=command['kind'], next=policy.current_kind))
            else:
                assert policy.current_kind == expected_kind
            observation = dict(points=np.empty((0, 3)), executed_pose=command['executed_pose'].copy(), blocked=False)  # 装配不生成几何接触点。
            events.append(dict(step=step+1, kind=command['kind'], female=command['female'],
                               pose=command['executed_pose'].copy(), success=success, nominal_pose=command['pose'].copy(),
                               spiral_queries=command['spiral_queries'], spiral_distance=command['spiral_distance'],
                               probability=policy.last_decision['probability']))  # 自身命令和二值结果。
            if progress and success:
                print('SWITCH seed={} solids={} {} step={} success_kind={} next_kind={}'.format(
                    seed, solids, method, step+1, command['kind'], policy.current_kind), flush=True)
            u = belief.update(observation)  # 装配确认不生成几何相交点或伪空闲样本。
        else:
            observation, audit = base.query_scene(scene, command, environment=environment)
            penetration = max(penetration, audit['max_penetration'])
            residual = max(residual, audit['max_boundary_residual'])
            background += int(audit['background_blocked']); blocked += int(observation['blocked'])
            command['executed_pose'] = observation['executed_pose'].copy()
            observation['command'] = command
            u = belief.update(observation)
        raw_points += len(observation['points']); contact_counts.append(len(observation['points']))
        evaluation = base.evaluate(belief, scene)  # 真值仅用于离线评价，不回传策略。
        risk.append(u['overall']); uncertainty.append(u); located.append(evaluation['located'])
        accepted.append(evaluation['accepted']); confirmed.append(evaluation['confirmed_located'])
        assembled.append(len(belief.completed)); attempts_curve.append(attempts); failed_curve.append(failures)
        if first is None and evaluation['complete']:
            first = step+1
        if len(belief.completed) == 8:
            completion = step+1
        if example and (step in frame_steps or completion is not None or (switches and step+1 in [switches[-1]['step'], switches[-1]['step']+1])):
            command['executed_pose'] = observation['executed_pose'].copy()
            frames.append(dict(step=step+1, command=command, points=belief.points.copy(),
                latest=observation['points'].copy(), start=command['pose'].copy(),
                estimates=[dict(e, pose=e['pose'].copy()) for e in belief.estimates],
                labels=belief.labels.copy(), completed=sorted(belief.completed), held=policy.current_kind))
        timings.append(time.perf_counter()-tick)
        if progress and (step+1)%progress == 0:
            print('PROGRESS seed={} solids={} {} step={} located={}/8 assembled={}/8 attempts={} points={} seconds={:.1f}'.format(
                seed, solids, method, step+1, located[-1], assembled[-1], attempts, len(belief.points), time.perf_counter()-started), flush=True)
    errors = []
    for site in scene:
        estimate = next((e for e in belief.estimates if e['kind'] == site['kind']), None)
        center, angle = base.pose_error(estimate['pose'], site['pose'], site['kind']) if estimate else (float('nan'), float('nan'))
        correct = bool(estimate is not None and center < CENTER_TOL and angle < ANGLE_TOL and estimate['male'] == site['male'])
        observed = int(np.sum(abs(base.field(belief.points, site['kind'], site['pose'])) < 1e-5)) if len(belief.points) else 0
        errors.append(dict(kind=site['kind'], male=site['male'], center=center, angle=angle,
                           correct=correct, observed=observed, confirmed=bool(estimate and estimate.get('confirmed')),
                           assembled=site['kind'] in belief.completed))
    return dict(seed=seed, solid_count=solids, method=method, start_kind=start_kind, budget=budget,
        risk=np.array(risk), located=np.array(located), accepted=np.array(accepted), confirmed_located=np.array(confirmed),
        uncertainty=uncertainty, assembled=np.array(assembled), attempts_curve=np.array(attempts_curve),
        failed_curve=np.array(failed_curve), first=first, completion=completion, first_assembly=events[0]['step'] if events else None,
        final_complete=located[-1] == 8, final_located=located[-1], assembly_complete=completion is not None,
        assembled_count=assembled[-1], attempts=attempts, failures=failures, actions_taken=completion or budget,
        exploration_steps=policy.exploration_steps, risk_auc=float(np.trapz(risk)/budget),
        elapsed=time.perf_counter()-started, mean_step_seconds=float(np.mean(timings)), retained_points=len(belief.points),
        raw_points=raw_points, contact_counts=contact_counts, max_penetration=penetration, max_boundary_residual=residual,
        material_checks=checks, background_blocked=background, blocked=blocked, decisions=policy.decisions,
        assembly_decisions=policy.assembly_decisions, errors=errors, events=events, switches=switches, held_history=held_history,
        example=dict(scene=scene, frames=frames) if example else None)


def audit_switches(row):
    """逐动作核对成功才切换，以及下一动作确实拿新零件探索或装配。"""
    expected = row['start_kind']
    order = list(range(expected, 8))+list(range(expected))
    done = set()
    events = {event['step']: event for event in row['events']}
    for record in row['held_history']:
        assert record['kind'] == expected
        event = events.get(record['step'])
        if event and event['success']:
            assert event['kind'] == expected
            done.add(expected)
            expected = next((kind for kind in order if kind not in done), None)
    assert len(done) == row['assembled_count']
    assert len(row['held_history']) == row['actions_taken']
    assert row['attempts']+row['exploration_steps'] == row['actions_taken']
    assert len(row['assembly_decisions']) == row['actions_taken']  # 每个实际动作仅一次仲裁和一次计步。
    if row['method'] == METHODS[-1]:
        for decision in row['assembly_decisions']:
            chosen_assembly = decision['assembly_utility'] > decision['exploration_utility']  # 与执行代码相同的严格比较。
            assert chosen_assembly == (decision['mode'] == 'assembly')  # 全部步数禁止隐式周期或失败后专用触发。
    for event in row['events']:
        assert event['spiral_queries'] >= 1 and event['spiral_distance'] >= 0.  # 内部成本与高层步数分别记录。


def shared_ig_self_test():
    """对所有八类公母工具核对两种IG的全部候选及数值评分。"""
    for kind in range(8):
        for female in [False, True]:
            belief = AssemblyBelief()  # 合成在线状态，不把测试场景传给策略。
            belief.points = np.array([[59., 39., 4.], [60., 39., 4.], [61., 39., 4.], [59., 40., 4.], [60., 40., 4.], [61., 40., 4.]])  # 一个有局部候选的接触簇。
            item = dict(kind=kind, male=female, pose=np.array([60., 40., 3., 0., 0., 0.]), covariance=np.eye(6)*.001, points=6, cost=0.)  # 可供真实IG预测器使用的候选地图。
            belief.maps = [dict(items=[item], weight=1.)]  # 两种方法共享相同地图。
            traces, choices, records = [], [], []  # 缓存完整候选序列及评分。
            for method in METHODS[-2:]:
                policy = AssemblyPolicy(method, 123, belief, kind, {index: female for index in range(8)})  # 同一随机源和库存。
                policy.action_steps = 7  # 包含装配在内的同一总动作索引。
                policy.actions = [dict(kind=kind, female=female, pose=np.array([45., 40., 0., 0., 0., 0.]), mode='assembly')]  # 相同装配访问历史。
                trace = []  # 当前策略的完整候选轨迹。
                inherited_information = policy.information  # 使用真实信息预测，测试不替换评分公式。
                def capture(command):
                    result = inherited_information(command)  # 调用原实现计算MI与位姿项。
                    trace.append((command['pose'].copy(), result, command['kind'], command['female']))  # 记录候选顺序和全部返回值。
                    return result  # 不改动策略数值。
                policy.information = capture  # 只为测试观测调用序列。
                choices.append(policy.exploration_candidate())  # 两种方法通过同一入口产生候选。
                traces.append(trace)  # 保存该方法全部18个局部候选。
                records.append(policy.decisions[-1])  # 保存包含新颖性的最终探索评分。
                assert policy.method == 'information_gain' and base.command_at is not policy.held_command  # 不允许复用frontier或遗留注入。
            assert len(traces[0]) == len(traces[1]) == 18  # 两种方法逐一评价同一数量候选。
            for first, second in zip(traces[0], traces[1]):
                assert np.array_equal(first[0], second[0]) and first[1:] == second[1:]  # 位姿、真实评分和夹持件完全一致。
            assert np.array_equal(choices[0]['pose'], choices[1]['pose']) and records[0] == records[1]  # 最终探索选择亦完全一致。
    for success in [False, True]:
        belief = AssemblyBelief()  # 分别测试失败和成功后的同一时钟。
        policy = AssemblyPolicy(METHODS[-1], 5, belief, 1)  # 新IG每步仍走同一选择规则。
        trial = dict(mode='assembly', kind=1, female=False, pose=np.array([60., 40., -3., 0., 0., 0.]))  # 已知候选指令。
        policy.attempts = lambda: [trial]  # 隔离测试动作仲裁，不测试接触拟合。
        policy.assembly_information = lambda command: (1., 0.)  # 确保装配收益超过探索收益。
        command = policy.next(0)  # 选择第一次装配宏动作。
        assert command['mode'] == 'assembly' and policy.action_steps == len(policy.actions) == 1  # 每次装配只计一个总动作。
        policy.feedback_result(command, success)  # 无论反馈如何都保持同一个下一步入口。
        assert policy.current_kind == (2 if success else 1)  # 成功立即换件，失败保持当前件。
        policy.attempts = lambda: []  # 下一个动作测试普通探索。
        command = policy.next(1)  # 不重置时钟，也不引入失败专用探索。
        assert command['mode'] == 'explore' and policy.action_steps == len(policy.actions) == 2  # 下一探索接续总步数。
        assert policy.exploration_steps == 1 and command['kind'] == policy.current_kind  # 实际探索数和当前夹持件正确。


def self_test():
    """复用原物理自检，再检查二值装配接口、切换、对称性与预算记账。"""
    base.self_test()
    shared_ig_self_test()  # 覆盖八类公母工具、逐候选真实评分及成功失败后的统一时钟。
    scene = base.make_scene(10, 4)
    for site in scene:
        command = dict(mode='assembly', kind=site['kind'], female=site['male'], pose=site['pose'].copy())
        assert execute_assembly(scene, command)
        wrong = dict(command, female=not command['female'])
        assert not execute_assembly(scene, wrong)
        offset = dict(command, pose=command['pose']+np.array([2., 0., 0., 0., 0., 0.]))  # 名义失败而螺旋可恢复。
        assert not mate_compatible(offset, site) and execute_assembly(scene, offset)
        assert offset['spiral_queries'] > 1 and mate_compatible(dict(offset, pose=offset['executed_pose']), site)
        wrong = dict(command, pose=command['pose']+np.array([4.01, 0., 0., 0., 0., 0.]))  # 超过搜索半径加容差。
        assert not execute_assembly(scene, wrong)
        wrong = dict(command, pose=command['pose']+np.array([0., 0., 1.01, 0., 0., 0.]))  # 平面螺旋不能修正高度。
        assert not execute_assembly(scene, wrong)
    edge_command = dict(mode='assembly', kind=1, female=False, pose=np.array([1.1, 1.1, 0., 0., 0., 0.]))  # 边界附近仍保持搜索中心在公开范围内。
    edge_path = spiral_poses(edge_command)  # 验证路径在不读取场景时可确定。
    assert np.all(edge_path[:, :2] >= [1., 1.]) and np.all(edge_path[:, :2] <= [119., 79.])
    assert np.max(np.linalg.norm(edge_path[:, :2]-edge_command['pose'][:2], axis=1)) <= SPIRAL_RADIUS+1e-10
    site = next(item for item in scene if item['kind'] == 1)  # 圆锥方向具有可观测正负。
    tilted = dict(mode='assembly', kind=1, female=site['male'], pose=site['pose']+np.array([0., 0., 0., np.pi/2., 0., 0.]))  # 搜索不能修正错误方向。
    assert not execute_assembly(scene, tilted)
    belief = AssemblyBelief()
    policy = AssemblyPolicy(METHODS[-1], 10, belief, 1)
    site = next(s for s in scene if s['kind'] == 1)
    pose = site['pose']+np.array([.2, 0., 0., 0., 0., 0.])
    command = dict(mode='assembly', kind=1, female=site['male'], pose=pose)
    policy.feedback_result(command, execute_assembly(scene, command))
    assert policy.current_kind == 2 and np.array_equal(belief.completed[1]['pose'], pose)
    assert not np.array_equal(belief.completed[1]['pose'], site['pose'])  # 成功不会泄露真实中心。
    assert not hasattr(belief, 'scene') and not hasattr(policy, 'scene')
    recovered = dict(mode='assembly', kind=site['kind'], female=site['male'], pose=site['pose']+np.array([2., 0., 0., 0., 0., 0.]))  # 独立验证螺旋成功后的估计。
    recovered_belief = AssemblyBelief()  # 避免污染后续换件测试。
    recovered_belief.accept_feedback(recovered, execute_assembly(scene, recovered))  # 只提供二值反馈与自身命令轨迹。
    assert np.array_equal(recovered_belief.completed[site['kind']]['pose'], recovered['executed_pose'])
    assert not np.array_equal(recovered['executed_pose'], recovered['pose']) and not np.array_equal(recovered['executed_pose'], site['pose'])  # 不保存错误名义点或真实中心。
    original_command = base.command_at
    held = policy.held_command([60., 40., -12.], 100, 1, 2)
    assert held['kind'] == 2 and held['kind'] != 1  # 圆锥完成后，探索工具必须是球体。
    generated = policy.exploration_candidate()
    assert generated['kind'] == 2 and base.command_at is original_command
    for kind in range(2, 8):
        policy.belief.completed[kind] = dict(kind=kind)  # 仅测试切换状态机，不作为真实成功。
        next_kind = policy.current_kind
        if next_kind is not None:
            assert policy.held_command([60., 40., -12.], 200)['kind'] == next_kind
    for method in METHODS:
        row = run_one((10, 4, method, 2, 1, False, 0))
        assert len(row['risk']) == 3 and len(row['assembled']) == 3
        assert row['attempts']+row['exploration_steps'] == row['actions_taken']
        assert max(row['contact_counts']) <= 3
    args = argparse.Namespace(seed_start=10, seeds=10, solid_counts=list(range(1, 8)),
                              methods=METHODS, budget=800, start_tool=1, no_plots=False, progress_every=0)
    tasks = experiment_tasks(args)
    assert len(tasks) == 350 and len({task[:3] for task in tasks}) == 350
    assert {task[0] for task in tasks} == set(range(10, 20))
    assert sum(task[5] for task in tasks) == 35
    print('V2 self-tests passed: bounded spiral, binary feedback, terminal commanded pose, held tools, shared action clock, five-method accounting.', flush=True)


def experiment_tasks(args):
    """种子、凹凸比例与方法取笛卡尔积，每个条件实际独立运行一次。"""
    return [(seed, count, method, args.budget, args.start_tool,
             not args.no_plots and seed == args.seed_start, args.progress_every)
            for seed in range(args.seed_start, args.seed_start+args.seeds)
            for count in args.solid_counts for method in args.methods]


def audit_batch(rows, args):
    """禁止漏跑、重复跑以及把一个种子的结果复制成多次实验。"""
    expected = {(seed, count, method, args.start_tool)
                for seed in range(args.seed_start, args.seed_start+args.seeds)
                for count in args.solid_counts for method in args.methods}
    observed = [(row['seed'], row['solid_count'], row['method'], row['start_kind']) for row in rows]
    assert len(rows) == len(expected) and set(observed) == expected
    for row in rows:
        audit_switches(row)
    for count in args.solid_counts:
        for method in args.methods:
            assert sum(r['solid_count'] == count and r['method'] == method for r in rows) == args.seeds


def main():
    """默认10个独立种子、七档比例、五方法，每次最多800个总动作。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, default=10, help='Number of independent layout seeds.')
    parser.add_argument('--seed-start', type=int, default=10, help='First seed; default seeds are 10..19.')
    parser.add_argument('--budget', type=int, default=800)
    parser.add_argument('--workers', type=int, default=7)
    parser.add_argument('--solid-counts', type=int, nargs='+', choices=range(1, 8), default=list(range(1, 8)))
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS)
    parser.add_argument('--start-tool', type=int, choices=range(8), default=1)
    parser.add_argument('--output-dir', type=Path, default=ROOT/'results_v2')
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--progress-every', type=int, default=100)
    parser.add_argument('--no-plots', action='store_true')
    parser.add_argument('--smoke-test', action='store_true', help='Allow small validation batches, not formal results.')
    args = parser.parse_args()
    if args.self_test:
        self_test(); return
    if not 1 <= args.budget <= 800 or min(args.workers, args.seeds) < 1 or args.seed_start < 0:
        parser.error('budget must be 1..800; workers/seeds positive; seed-start nonnegative')
    if not args.smoke_test and (args.seeds < 10 or args.budget < 160):
        parser.error('Formal batches require at least 10 seeds and 160 actions; use --smoke-test only for validation.')
    if len(set(args.methods)) != len(args.methods) or len(set(args.solid_counts)) != len(args.solid_counts):
        parser.error('Repeated methods or ratios would duplicate experiments')
    output = args.output_dir.resolve()
    if output == ROOT/'results' or ROOT/'results' in output.parents:
        parser.error('Existing results must remain untouched')
    hashes = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__), ROOT/'simulate_assembly_3d.py', ROOT/'simulate_assembly_3d代码详细解读与结果分析.md']}
    tasks = experiment_tasks(args)
    print('BATCH seeds={} ratios={} methods={} experiments={} budget={} representative_seed={}'.format(
        list(range(args.seed_start, args.seed_start+args.seeds)), args.solid_counts,
        args.methods, len(tasks), args.budget, args.seed_start), flush=True)
    started = time.perf_counter(); rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(run_one, task) for task in tasks]
        for future in as_completed(futures):
            row = future.result(); rows.append(row)
            print('DONE {}/{} seed={} solids={} {} localized={}/8 assembled={}/8 first={} completion={} attempts={} failures={} seconds={:.1f}'.format(
                len(rows), len(tasks), row['seed'], row['solid_count'], row['method'], row['final_located'], row['assembled_count'],
                row['first'], row['completion'], row['attempts'], row['failures'], row['elapsed']), flush=True)
    rows.sort(key=lambda r: (r['seed'], r['solid_count'], METHODS.index(r['method'])))
    audit_batch(rows, args)
    print('AUDIT passed {} unique runs; {} seeds per method x ratio; every held-tool action checked.'.format(
        len(rows), args.seeds), flush=True)
    for path, digest in hashes.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, 'Source or original document changed during batch'
    if not args.no_plots:
        export_results(output, rows, args, time.perf_counter()-started, hashes)
    for method in args.methods:
        group = [r for r in rows if r['method'] == method]
        print('SUMMARY {} success={}/{} assembled={:.3f} completion_capped={:.3f} localized={:.3f} first_capped={:.3f} risk_auc={:.5f} seconds_per_action={:.4f}'.format(
            method, sum(r['assembly_complete'] for r in group), len(group), np.mean([r['assembled_count'] for r in group]),
            np.mean([r['completion'] or args.budget+1 for r in group]), np.mean([r['final_located'] for r in group]),
            np.mean([r['first'] or args.budget+1 for r in group]), np.mean([r['risk_auc'] for r in group]),
            np.mean([r['mean_step_seconds'] for r in group])), flush=True)


SOLID_COLOR = '#2379b3'
CAVITY_COLOR = '#d07821'
PLANE_COLOR = '#92a6ac'


def reference_plane(axis, bounds=(0., 120., 0., 80.)):
    """半透明零高度参照，不把该绘图网格解释为真实碰撞材料。"""
    xmin, xmax, ymin, ymax = bounds
    corners = np.array([[xmin, ymin, 0.], [xmax, ymin, 0.], [xmax, ymax, 0.], [xmin, ymax, 0.]])
    axis.add_collection3d(base.Poly3DCollection([corners], facecolors=[(.57, .65, .67, .07)],
                                               edgecolors=[(.39, .49, .52, .65)], linewidths=.7))
    segments = []
    for x in np.arange(np.ceil(xmin/10.)*10., xmax+.1, 10.):
        segments.append([[x, ymin, 0.], [x, ymax, 0.]])
    for y in np.arange(np.ceil(ymin/10.)*10., ymax+.1, 10.):
        segments.append([[xmin, y, 0.], [xmax, y, 0.]])
    axis.add_collection3d(base.Line3DCollection(segments, colors='#667d84', linewidths=.4, alpha=.38))
    axis.text(xmin, ymax, .4, 'z = 0 reference', fontsize=7, color='#405c65')


def clip_display_face(face, male):
    """只裁展示面到板上/板下，不产生把孔口封死的新端盖。"""
    output = []
    sign = 1. if male else -1.
    for a, b in zip(face, np.roll(face, -1, axis=0)):
        ia, ib = sign*a[2] >= -1e-8, sign*b[2] >= -1e-8
        if ia:
            output.append(a)
        if ia != ib:
            output.append(a+a[2]/(a[2]-b[2])*(b-a))
    return np.asarray(output)


def draw_object_v2(axis, item, annotated=False):
    """蓝色为零平面上方突起，橙色为零平面下方空腔；加粗真实截口。"""
    kind, pose, male = item['kind'], item['pose'], item['male']
    polygons = [base.move_poly(p, pose) for p in base.POLY_TEMPLATES[kind]]
    color = SOLID_COLOR if male else CAVITY_COLOR
    faces, rims = [], []
    for poly in polygons:
        for indices in poly['faces']:
            face = poly['vertices'][indices]
            center = face.mean(axis=0)
            if base.field(center[None], kind, pose)[0] < -.015:
                continue
            clipped = clip_display_face(face, male)
            if len(clipped) >= 3:
                faces.append(clipped)
            crossings = []
            for a, b in zip(face, np.roll(face, -1, axis=0)):
                if a[2]*b[2] < 0.:
                    crossings.append(a+a[2]/(a[2]-b[2])*(b-a))
            if len(crossings) == 2:
                midpoint = np.mean(crossings, axis=0)
                if abs(base.field(midpoint[None], kind, pose)[0]) < .02:
                    rims.append(crossings)
    rgb = base.matplotlib.colors.to_rgb(color)
    axis.add_collection3d(base.Poly3DCollection(faces, facecolors=[rgb+(.20 if male else .25,)], edgecolors='none'))
    base.poly_wire(axis, polygons, color, .85, .55, 1. if male else -1.)
    if rims:
        axis.add_collection3d(base.Line3DCollection(rims, colors=color, linewidths=1.7, alpha=1.))
    if annotated:
        vertices = np.vstack([p['vertices'] for p in polygons])
        z = float(vertices[:, 2].max() if male else vertices[:, 2].min())
        axis.plot([pose[0], pose[0]], [pose[1], pose[1]], [0., z], '--', c=color, lw=1.)
        axis.text(pose[0], pose[1], z+(1.5 if male else -2.5),
                  '{} {} {:+.1f}'.format(kind, 'solid' if male else 'cavity', z), color=color, fontsize=7)


def scene_legend(axis):
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], color=SOLID_COLOR, lw=2, label='Solid: above z=0'),
               Line2D([0], [0], color=CAVITY_COLOR, lw=2, label='Cavity: below z=0'),
               Line2D([0], [0], color='#647d85', lw=1, label='Reference plane: z=0')]
    axis.legend(handles=handles, loc='upper left', fontsize=6, framealpha=.8)


def draw_scene_v2(axis, scene, estimates=None, points=None, labels=None, command=None):
    reference_plane(axis)
    for site in scene:
        draw_object_v2(axis, site, annotated=True)
    if points is not None and len(points):
        axis.scatter(points[:, 0], points[:, 1], points[:, 2], c='#343648', s=9, depthshade=False)
    if estimates:
        for estimate in estimates:
            polys = [base.move_poly(p, estimate['pose']) for p in base.POLY_TEMPLATES[estimate['kind']]]
            base.poly_wire(axis, polys, '#229452' if estimate.get('assembled') else '#a53462', .75, .7,
                           1. if estimate['male'] else -1.)
    if command is not None:
        pose = command.get('executed_pose', command['pose'])
        axis.scatter([pose[0]], [pose[1]], [pose[2]], c='#e2b629', marker='o', s=55, edgecolors='k', depthshade=False)
        if command.get('spiral_path') is not None:
            path = command['spiral_path']  # 本次实际执行的螺旋前缀。
            axis.plot(path[:, 0], path[:, 1], path[:, 2], color='#a221c6', lw=1.8)  # 紫色区分探索接触点。
    base.axes_3d(axis)
    scene_legend(axis)


def geometry_gallery_v2(output, scene):
    fig = base.plt.figure(figsize=(16, 9))
    for index, site in enumerate(sorted(scene, key=lambda e: e['kind'])):
        axis = fig.add_subplot(2, 4, index+1, projection='3d')
        item = dict(site, pose=site['pose'].copy())
        item['pose'][:2] = 0.
        reference_plane(axis, (-13., 13., -13., 13.))
        draw_object_v2(axis, item)
        base.axes_3d(axis, (np.array([-12., -12., -15.]), np.array([12., 12., 15.])))
        axis.set_title('{}: {}\n{} | z=0 reference plane'.format(site['kind'], base.NAMES[site['kind']],
                       'SOLID / above plane' if site['male'] else 'CAVITY / below plane'), fontsize=9)
    base.finish(fig, output, 'environment_geometry.png')


def replay_frame_v2(row, index):
    frame = row['example']['frames'][index]
    scene = row['example']['scene']
    command = frame['command']
    pose = command['executed_pose']
    fig = base.plt.figure(figsize=(15, 11), dpi=75)
    axis = fig.add_subplot(2, 2, 1, projection='3d')
    draw_scene_v2(axis, scene, command=command)
    axis.set_title('A | Environment: blue solids +z / orange cavities -z', fontsize=10)
    axis = fig.add_subplot(2, 2, 2, projection='3d')
    reference_plane(axis, (max(0., pose[0]-18.), min(120., pose[0]+18.),
                           max(0., pose[1]-18.), min(80., pose[1]+18.)))
    kind, female = command['kind'], command['female']
    if female:
        outer = base.primitive_poly(base.primitive('cylinder', 14., 7., (0., 0., 7.)))
        base.poly_wire(axis, [base.move_poly(outer, pose)], '#947423', .9, 1.)
        base.poly_wire(axis, [base.move_poly(p, pose) for p in base.POLY_TEMPLATES[kind]], '#ba405f', .9, .7)
    else:
        base.poly_wire(axis, [base.move_poly(p, pose) for p in base.POLY_TEMPLATES[kind]], '#ab831d', 1., 1.)
    if command.get('spiral_path') is not None:
        path = command['spiral_path']  # 工具窗口详细展示实际搜索前缀。
        axis.plot(path[:, 0], path[:, 1], path[:, 2], color='#a221c6', lw=2.)
        axis.scatter([path[0, 0]], [path[0, 1]], [path[0, 2]], marker='x', color='#a221c6', s=55)  # 叉号表示名义位姿。
    latest = frame['latest']
    if len(latest):
        axis.scatter(latest[:, 0], latest[:, 1], latest[:, 2], color='#ec2828', marker='*', s=90, depthshade=False)
    base.axes_3d(axis, (pose[:3]-[17., 17., 11.], pose[:3]+[17., 17., 17.]))
    axis.set_title('B | Executed held tool: {} {} | {} new contacts'.format(base.NAMES[kind],
                   'female' if female else 'male', len(latest)), fontsize=10)
    axis = fig.add_subplot(2, 2, 3, projection='3d')
    reference_plane(axis)
    cloud = frame['points']
    if len(cloud):
        colors = [SOLID_COLOR if z > 1e-5 else CAVITY_COLOR for z in cloud[:, 2]]
        axis.scatter(cloud[:, 0], cloud[:, 1], cloud[:, 2], c=colors, s=16, depthshade=False)
    base.axes_3d(axis)
    axis.set_title('C | Accumulated measured points + reference (no truth shapes)', fontsize=10)
    axis = fig.add_subplot(2, 2, 4, projection='3d')
    reference_plane(axis)
    for estimate in frame['estimates']:
        draw_object_v2(axis, estimate)
        if estimate.get('assembled'):
            axis.text(estimate['pose'][0], estimate['pose'][1], 18., '{} OK'.format(estimate['kind']),
                      color='#157942', fontsize=8)
    if len(cloud):
        axis.scatter(cloud[:, 0], cloud[:, 1], cloud[:, 2], color='#333342', s=6, alpha=.65, depthshade=False)
    base.axes_3d(axis)
    scene_legend(axis)
    axis.set_title('D | Estimated geometry: +z solids / -z cavities (no truth)', fontsize=10)
    next_kind = frame['held']
    next_name = 'complete' if next_kind is None else base.NAMES[next_kind]
    fig.suptitle('{} | seed {} | action {} | holes:solids = {}:{} | mode: {}\nassembled {}/8 | next held: {}'.format(
        row['method'], row['seed'], frame['step'], 8-row['solid_count'], row['solid_count'], command['mode'],
        len(frame['completed']), next_name), fontsize=12)
    fig.tight_layout(rect=[0., .015, 1., .93])
    return fig


def plot_examples_v2(output, rows):
    """替代旧四面板导出：五种方法全部展示，并加装配阶段说明。"""
    examples = [r for r in rows if r['example']]
    if not examples:
        return
    anchor = examples[0]['solid_count']
    examples = [r for r in examples if r['solid_count'] == anchor]
    geometry_gallery_v2(output, examples[0]['example']['scene'])
    fig = base.plt.figure(figsize=(17, 10))
    for index, row in enumerate(examples):
        axis = fig.add_subplot(2, 3, index+1, projection='3d')
        frame = row['example']['frames'][-1]
        draw_scene_v2(axis, row['example']['scene'], frame['estimates'], frame['points'], frame['labels'], frame['command'])
        axis.set_title('{} | representative seed {}\nlocalized {}/8 | assembled {}/8 | end {}'.format(
            row['method'], row['seed'], row['final_located'], row['assembled_count'], row['actions_taken']), fontsize=9)
    base.finish(fig, output, 'scene_comparison.png')
    for row in examples:
        images = []
        try:
            for index, frame in enumerate(row['example']['frames']):
                fig = replay_frame_v2(row, index)
                held = 'complete' if frame['held'] is None else base.NAMES[frame['held']]
                fig.text(.5, .005, 'mode: {} | assembled {}/8 | next held: {} | assembly is binary confirmation, no insertion trajectory'.format(
                    frame['command']['mode'], len(frame['completed']), held), ha='center', fontsize=8)
                fig.canvas.draw()
                bitmap = Image.frombytes('RGB', fig.canvas.get_width_height(), fig.canvas.tostring_rgb())
                images.append(bitmap.convert('P', palette=Image.ADAPTIVE, colors=128))
                bitmap.close()
                if index == len(row['example']['frames'])-1:
                    fig.savefig(str(output/('detail_'+row['method']+'.png')), dpi=115)
                base.plt.close(fig)
            images[0].save(str(output/('exploration_'+row['method']+'.gif')), save_all=True,
                           append_images=images[1:], duration=240, loop=0, optimize=True)
        finally:
            for image in images:
                image.close()


def assembly_plots(output, rows, budget):
    """把定位成功与实际配合成功分开画，失败计预算加一。"""
    fig, axes = base.plt.subplots(1, 3, figsize=(15, 4))
    for method in METHODS:
        group = [r for r in rows if r['method'] == method]
        if not group:
            continue
        seeds = sorted({r['seed'] for r in group})
        counts = np.array([np.mean([r['assembled'] for r in group if r['seed'] == seed], axis=0) for seed in seeds])
        success = np.array([np.mean([r['assembled'] == 8 for r in group if r['seed'] == seed], axis=0) for seed in seeds])
        for axis, values in zip(axes[:2], [counts, success]):
            mean, deviation = values.mean(axis=0), values.std(axis=0)
            axis.plot(range(budget+1), mean, c=COLORS[method], label=method)
            axis.fill_between(range(budget+1), np.maximum(0., mean-deviation),
                              np.minimum(8. if axis is axes[0] else 1., mean+deviation),
                              color=COLORS[method], alpha=.08)
        completion = [np.mean([r['completion'] or budget+1 for r in group if r['seed'] == seed]) for seed in seeds]
        axes[2].bar(METHODS.index(method), np.mean(completion), color=COLORS[method],
                    yerr=np.std(completion), capsize=3)
    axes[0].set(xlabel='Total actions, including assembly attempts', ylabel='Successfully mated objects / 8')
    axes[1].set(xlabel='Total actions', ylabel='All-eight assembly fraction')
    axes[2].set(ylabel='Completion actions, failures = B+1', xticks=range(5))
    axes[2].set_xticklabels(METHODS, rotation=25, ha='right', fontsize=7)
    axes[0].legend(fontsize=6)
    base.finish(fig, output, 'assembly_progress.png')
    fig, axes = base.plt.subplots(1, 3, figsize=(15, 4))
    for method in METHODS:
        group = [r for r in rows if r['method'] == method]
        if not group:
            continue
        x = METHODS.index(method)
        axes[0].bar(x, np.mean([r['attempts'] for r in group]), color=COLORS[method])
        axes[1].bar(x, np.mean([r['failures'] for r in group]), color=COLORS[method])
        axes[2].bar(x, np.mean([r['elapsed'] for r in group]), color=COLORS[method])
    for axis, label in zip(axes, ['Assembly attempts', 'Failed assembly attempts', 'Measured run wall seconds']):
        axis.set(ylabel=label, xticks=range(5))
        axis.set_xticklabels(METHODS, rotation=25, ha='right', fontsize=7)
    base.finish(fig, output, 'assembly_cost.png')
    fig, axes = base.plt.subplots(1, 2, figsize=(12, 4))
    for method in ['information_gain', 'information_gain_assembly']:
        decisions = [d for r in rows if r['method'] == method for d in r['decisions']]
        if decisions:
            axes[0].hist([d['mi'] for d in decisions], bins=20, alpha=.5, color=COLORS[method], label=method)
        events = [e for r in rows if r['method'] == method for e in r['events'] if e['probability'] is not None]
        if events:
            axes[1].scatter([e['probability'] for e in events], [int(e['success']) for e in events],
                            s=15, alpha=.4, color=COLORS[method], label=method)
    axes[0].set(xlabel='Predicted exploration MI [nats]', ylabel='Executed exploration actions')
    axes[1].set(xlabel='Predicted assembly success probability (heuristic)', ylabel='Observed binary result')
    axes[0].legend(fontsize=7)
    base.finish(fig, output, 'assembly_ig_diagnostics.png')


def spiral_plots(output, rows, budget):
    """区分高层动作效率、螺旋内部查询成本以及同一步效用比较。"""
    fig, axes = base.plt.subplots(1, 3, figsize=(16, 4))  # 三个成本视角使用相同方法顺序。
    for method in METHODS:
        group = [row for row in rows if row['method'] == method]  # 当前方法全部运行。
        if not group:
            continue  # 小规模验证允许部分方法。
        events = [event for row in group for event in row['events']]  # 装配事件仅用于离线图表。
        index = METHODS.index(method)  # 固定横轴位置。
        nominal = sum(event['success'] and event['spiral_queries'] == 1 for event in events)  # 名义点即成功。
        recovered = sum(event['success'] and event['spiral_queries'] > 1 for event in events)  # 螺旋恢复成功。
        axes[0].bar(index, nominal, color=COLORS[method])  # 实色为名义成功。
        axes[0].bar(index, recovered, bottom=nominal, color=COLORS[method], hatch='///', alpha=.6)  # 斜纹为恢复成功。
        axes[1].bar(index, np.mean([sum(event['spiral_queries'] for event in row['events']) for row in group]), color=COLORS[method])  # 平均内部查询。
        axes[2].bar(index, np.mean([sum(event['spiral_distance'] for event in row['events']) for row in group]), color=COLORS[method])  # 平均搜索长度。
    for axis, title in zip(axes, ['Successes: nominal + hatched spiral recovery', 'Internal mating checks per run', 'Spiral translation per run [mm]']):
        axis.set(ylabel=title, xticks=range(len(METHODS)))  # 不将内部查询误作高层步数。
        axis.set_xticklabels(METHODS, rotation=25, ha='right', fontsize=7)  # 方法标签。
    base.finish(fig, output, 'spiral_search_diagnostics.png')  # 静态成本图。
    fig, axes = base.plt.subplots(1, 2, figsize=(13, 4))  # 动作仲裁及概率诊断。
    selected = [row for row in rows if row['method'] == METHODS[-1]]  # 仅新IG有逐步效用比较。
    records = [record for row in selected for record in row['assembly_decisions'] if 'assembly_utility' in record]  # 筛选完整诊断。
    for mode, color in [('explore', '#2264a4'), ('assembly', '#27865e')]:
        subset = [record for record in records if record['mode'] == mode]  # 按最后选择分类。
        axes[0].scatter([record['exploration_utility'] for record in subset], [record['assembly_utility'] for record in subset], s=6, alpha=.2, color=color, label=mode)  # 同一步双方效用。
    axes[0].plot([0., 1.], [0., 1.], '--', color='black', lw=1.)  # 决策边界。
    axes[0].set(xlabel='Best exploration utility', ylabel='Best assembly utility')  # 工程效用并非物理量。
    axes[0].legend(fontsize=8)  # 最终动作类别。
    for index in range(10):
        lower, upper = index/10., (index+1)/10.  # 固定十档概率。
        events = [event for row in selected for event in row['events'] if event['probability'] is not None and lower <= event['probability'] <= upper and (index == 0 or event['probability'] > lower)]  # 边界不重复。
        if events:
            axes[1].scatter(np.mean([event['probability'] for event in events]), np.mean([event['success'] for event in events]), s=20.+4.*np.sqrt(len(events)), color=COLORS[METHODS[-1]])  # 仅统计实际尝试。
    axes[1].plot([0., 1.], [0., 1.], '--', color='black', lw=1.)  # 理想校准参照。
    axes[1].set(xlabel='Mean predicted success probability', ylabel='Observed success fraction', xlim=(0., 1.), ylim=(0., 1.))  # 启发式概率诊断。
    base.finish(fig, output, 'assembly_utility_comparison.png')  # 保存决策诊断图。


def table(headers, rows):
    return base.markdown_table(headers, rows)


def mean_deviation(values, digits=3):
    """逐运行均值与样本标准差；不会把标准差标成均值置信区间。"""
    values = np.asarray(values, float)
    deviation = float(np.std(values, ddof=1)) if len(values) > 1 else 0.
    return ('{0:.'+str(digits)+'f} ± {1:.'+str(digits)+'f}').format(float(np.mean(values)), deviation)


def paired_seed_statistics(rows, comparator, budget):
    """严格按种子和比例配对，再以独立种子的平均差计算区间与检验。"""
    reference = {(r['seed'], r['solid_count'], r['start_kind']):r for r in rows if r['method'] == comparator}
    records = []
    for row in rows:
        if row['method'] != METHODS[-1]:
            continue
        other = reference[(row['seed'], row['solid_count'], row['start_kind'])]
        records.append(dict(seed=row['seed'], completion=(row['completion'] or budget+1)-(other['completion'] or budget+1),
                            success=int(row['assembly_complete'])-int(other['assembly_complete']),
                            risk=row['risk_auc']-other['risk_auc']))
    seeds = sorted({r['seed'] for r in records})
    deltas = np.array([np.mean([r['completion'] for r in records if r['seed'] == seed]) for seed in seeds])
    if len(seeds) > 1:
        rng = np.random.RandomState(901)
        bootstrap = deltas[rng.randint(len(deltas), size=(10000, len(deltas)))].mean(axis=1)
        interval = np.percentile(bootstrap, [2.5, 97.5])
        probability = base.signflip_probability(deltas)
    else:
        interval, probability = [np.nan, np.nan], np.nan
    return dict(records=records, seeds=seeds, delta=float(np.mean(deltas)), interval=interval, p=probability)


def seed_variability_plots(output, rows, budget):
    """逐种子展示成功率及失败惩罚步数，区分均值优势与布局离散性。"""
    seeds = sorted({r['seed'] for r in rows})
    methods = [m for m in METHODS if any(r['method'] == m for r in rows)]
    success, completion = [], []
    for seed in seeds:
        success.append([np.mean([r['assembly_complete'] for r in rows if r['seed'] == seed and r['method'] == m]) for m in methods])
        completion.append([np.mean([r['completion'] or budget+1 for r in rows if r['seed'] == seed and r['method'] == m]) for m in methods])
    fig, axes = base.plt.subplots(1, 2, figsize=(14, max(4., len(seeds)*.43+1.5)))
    for axis, matrix, maximum, caption in zip(axes, [success, completion], [1., budget+1],
            ['All-eight assembly fraction within seed', 'Mean capped completion actions within seed']):
        image = axis.imshow(matrix, aspect='auto', vmin=0., vmax=maximum, cmap='viridis')
        axis.set(xticks=range(len(methods)), yticks=range(len(seeds)), ylabel='Independent layout seed', title=caption)
        axis.set_xticklabels(methods, rotation=25, ha='right', fontsize=7)
        axis.set_yticklabels(seeds)
        for row_index, values in enumerate(matrix):
            for column_index, value in enumerate(values):
                axis.text(column_index, row_index, '{:.2f}'.format(value) if maximum == 1. else '{:.1f}'.format(value),
                          ha='center', va='center', color='white' if value < .55*maximum else '#202020', fontsize=8)
        fig.colorbar(image, ax=axis)
    base.finish(fig, output, 'seed_variability.png')


def analysis_text(rows, args):
    """从最终配对结果生成实质性分析，不能预先声明新策略一定获胜。"""
    groups = {method:[r for r in rows if r['method']==method] for method in args.methods}
    summaries = {method:dict(success=sum(r['assembly_complete'] for r in group),
        capped=float(np.mean([r['completion'] or args.budget+1 for r in group])),
        count=float(np.mean([r['assembled_count'] for r in group])),
        risk=float(np.mean([r['risk_auc'] for r in group])),
        compute=float(np.mean([r['mean_step_seconds'] for r in group]))) for method,group in groups.items()}
    lines = []
    for method in args.methods:
        group, summary = groups[method], summaries[method]
        done = [r['completion'] for r in group if r['completion']]
        lines.append('{}：八件完成{}/{}，平均完成{:.3f}件，含失败惩罚的完成步数{:.3f}；成功子集真实完成均值{}，只能与成功数量一起阅读。'.format(
            method,summary['success'],len(group),summary['count'],summary['capped'],
            '{:.1f}步'.format(np.mean(done)) if done else '不存在'))
    new = summaries.get(METHODS[-1])
    if new:
        peers = [v for k,v in summaries.items() if k!=METHODS[-1]]
        best_success = all(new['success']>=v['success'] for v in peers)
        best_steps = all(new['capped']<=v['capped'] for v in peers)
        lines.append('新IG在本批的八件完成数量{}，截断完成步数{}。这里的“效率”首先指包括失败装配尝试在内的动作预算效率；计算耗时另外比较，不能因为少用动作就声称计算更快。'.format(
            '达到五方法最高（允许并列）' if best_success else '尚未达到五方法最高',
            '达到五方法最低（允许并列）' if best_steps else '尚未达到五方法最低'))
        for comparator in ['frontier','information_gain']:
            if comparator not in groups:
                continue
            old = summaries[comparator]
            wins=ties=losses=0
            for r in groups[METHODS[-1]]:
                other = next(v for v in groups[comparator] if v['solid_count']==r['solid_count'] and
                             v['seed']==r['seed'] and v['start_kind']==r['start_kind'])
                delta=(r['completion'] or args.budget+1)-(other['completion'] or args.budget+1)
                wins+=int(delta<0);ties+=int(delta==0);losses+=int(delta>0)
            lines.append('与{}按相同种子、比例及初始夹持件配对：新IG截断完成更快/相同/更慢为{}/{}/{}，成功数差{:+d}，平均完成步数差{:+.3f}，风险AUC差{:+.4f}，每实际动作耗时差{:+.4f} s。'.format(
                comparator,wins,ties,losses,new['success']-old['success'],new['capped']-old['capped'],new['risk']-old['risk'],new['compute']-old['compute']))
            paired = paired_seed_statistics(rows, comparator, args.budget)
            lines.append('先在每个种子内跨比例平均，再以{}个布局种子为单位：截断完成步数差的种子bootstrap 95%区间为[{:+.3f}, {:+.3f}]，双侧符号翻转检验p={:.4f}。区间使用10000次种子重采样；检验未作多重比较校正，不能解释为普遍最优或独立验证集表现。'.format(
                len(paired['seeds']), paired['interval'][0], paired['interval'][1], paired['p']))
        reference = summaries.get('information_gain')  # 与同一批公共周期IG比较，不混用旧方法数字。
        if reference:
            lines.append('相对本批原IG，新IG的截断完成步数变化为{:+.2f}%，八件成功率变化为{:+.2f}个百分点。失败统一按预算加1处理，共同失败不能被解释为两者在实际完成时间上相同。'.format(
                100.*(new['capped']/reference['capped']-1.), 100.*(new['success']/len(groups[METHODS[-1]])-reference['success']/len(groups['information_gain']))))  # 不预填任何一批的实际次数。
            lines.append('种子bootstrap区间与双侧符号翻转检验使用不同的有限样本假设，结论可能不一致；不能仅挑选有利的一项宣称显著。只有10个独立布局，且参数开发使用了其中部分条件，本表是同一实验集的配对比较，不是无偏的留出泛化评估。')  # 明确统计证据的范围。
        for method in args.methods:
            group = groups[method]  # 各方法的对象总数均由实际运行数乘8得到。
            correct = sum(row['final_located'] for row in group)  # 真值仅用于离线评价。
            events = [event for row in group for event in row['events']]  # 实际宏动作事件。
            recovered = sum(event['success'] and event['spiral_queries'] > 1 for event in events)  # 区分名义成功与搜索恢复。
            successes = sum(event['success'] for event in events)  # 成功件数不等于八件全部成功的运行数。
            lines.append('{}：末步正确定位对象{}/{}，累计成功配合{}件，其中螺旋恢复{}件；平均每运行内部容差查询{:.1f}次、搜索平移{:.1f} mm。三类计数分别为对象级、运行级和宏动作内部成本，不能互换。'.format(
                method, correct, 8*len(group), successes, recovered,
                np.mean([sum(event['spiral_queries'] for event in row['events']) for row in group]),
                np.mean([sum(event['spiral_distance'] for event in row['events']) for row in group])))  # 把新图表的关键值明确写入正文。
        lines.append('本版沿用相同探索器，按每步探索效用与装配任务收益加二值信息比较选动作。任务权重8在先前数值验证后，以种子11的1:7、种子13的3:5、种子15的6:2及种子16的3:5作针对性敏感性检查，比较了权重2、4、8；这些条件属于开发集，不能把其中的改善当作独立验证。当前第6—8节所有数字和图表都来自最终权重8的完整350次重跑，未混入开发试验的结果。')  # 公开参数选择过程但不保留过时结果表。
    return '\n\n'.join(lines)


def ratio_analysis(rows, budget):
    """每档比例按同种子配对解释收益、失败和内部成本，而非只列数字。"""
    reference = {row['seed']: row for row in rows if row['method'] == 'information_gain'}  # 同比例原IG参考。
    selected = [row for row in rows if row['method'] == METHODS[-1] and row['seed'] in reference]  # 只比较真实存在的配对。
    if not selected:
        return '本档没有完整的两种IG配对，不能计算方法差。'  # 小批验证不虚构缺失结果。
    differences = [(row['completion'] or budget+1)-(reference[row['seed']]['completion'] or budget+1) for row in selected]  # 共同失败只对应相同惩罚。
    newly_completed = [row['seed'] for row in selected if row['assembly_complete'] and not reference[row['seed']]['assembly_complete']]  # 仅新IG完成。
    lost_completion = [row['seed'] for row in selected if not row['assembly_complete'] and reference[row['seed']]['assembly_complete']]  # 新IG退步条件。
    objects = sum(row['final_located']-reference[row['seed']]['final_located'] for row in selected)  # 对象级定位变化。
    failures = sum(row['failures']-reference[row['seed']]['failures'] for row in selected)  # 实际失败宏动作变化。
    failed = [error for row in selected for error in row['errors'] if not error['correct']]  # 当前比例末步定位失败对象。
    scarce = sum(error['observed'] < 5 for error in failed)  # 观测不足不直接等价于不可观测证明。
    return ('与同档原IG按种子配对，新IG完成截断均值差{:+.2f}步，更快/相同惩罚/更慢为{}/{}/{}；仅新IG完成的种子为{}，仅原IG完成的种子为{}。'
            '末步正确定位对象净变化{:+d}，失败宏动作净变化{:+d}。新IG剩余{}个定位失败对象，其中{}个真实表面接触不足5点；其余仍需区分中心、方向和模板拟合错误。'
            '共同未完成不表示真实完成时间相同，代表动图也不能代替本档10种子统计。').format(
                np.mean(differences), sum(value < 0 for value in differences), sum(value == 0 for value in differences), sum(value > 0 for value in differences),
                newly_completed or '无', lost_completion or '无', objects, failures, len(failed), scarce)  # 同时报告改善和退步。


def switching_plots(output, rows, budget):
    """展示逐件完成时刻与成功后使用新工具的完整核查结果。"""
    fig, axes = base.plt.subplots(1, 2, figsize=(16, min(30., max(6., len(rows)*.13))))
    matrix = np.full((len(rows), 8), np.nan)
    ordered = sorted(rows,key=lambda r:(r['seed'],r['solid_count'],METHODS.index(r['method'])))
    for index,row in enumerate(ordered):
        for event in row['events']:
            if event['success']:
                matrix[index,event['kind']]=event['step']
    cmap=base.plt.cm.viridis.copy() if hasattr(base.plt.cm.viridis,'copy') else base.plt.cm.viridis
    cmap.set_bad('#eeeeee')
    image=axes[0].imshow(np.ma.masked_invalid(matrix),aspect='auto',cmap=cmap,vmin=1,vmax=budget)
    axes[0].set(xticks=range(8),xlabel='Template kind (grey = not assembled)',ylabel='Seed x ratio x method condition')
    stride = max(1, int(np.ceil(len(ordered)/70.)))
    indices = list(range(0, len(ordered), stride))
    axes[0].set_yticks(indices)
    axes[0].set_yticklabels(['s{} {}:{} {}'.format(ordered[i]['seed'],8-ordered[i]['solid_count'],
                             ordered[i]['solid_count'],ordered[i]['method']) for i in indices],fontsize=5)
    fig.colorbar(image,ax=axes[0],label='Actual successful assembly action')
    for method in METHODS:
        group=[r for r in rows if r['method']==method]
        if not group:
            continue
        counts=[sum(len(r['switches']) for r in group),sum(len(r['held_history']) for r in group)]
        x=METHODS.index(method)
        axes[1].bar(x-.18,counts[0],width=.35,color=COLORS[method])
        axes[1].bar(x+.18,counts[1],width=.35,color=COLORS[method],alpha=.35)
    axes[1].set(xticks=range(5),ylabel='Successful switches / checked actual commands',yscale='symlog')
    axes[1].set_xticklabels(METHODS,rotation=25,ha='right',fontsize=7)
    base.finish(fig,output,'tool_switching_audit.png')


def report_v2(document, output, rows, args, elapsed, hashes, benchmark):
    """严格保持旧报告九节结构，只写本次v2的五方法配对结果。"""
    prefix = os.path.relpath(str(output), str(document.parent)).replace('\\', '/')+'/'
    image = lambda name, caption: '![{}]({}{})'.format(caption, prefix, name)
    original = (ROOT/'simulate_assembly_3d代码详细解读与结果分析.md').read_text(encoding='utf-8')
    beginning = original[:original.index('## 5.')]
    beginning = beginning.replace('# 三维装配触觉探索：无穿透首次接触、代码解读与实验分析',
        '# 三维装配触觉探索v2：装配动作信息增益、代码解读与五方法实验分析')
    beginning = beginning.replace('唯一运行入口为`simulate_assembly_3d.py`。',
        '新运行入口为`simulate_assembly_3d_v2.py`，只读导入原`simulate_assembly_3d.py`。原代码、原说明和原results均不改动。')
    beginning = beginning.replace('(results/', '('+prefix)
    beginning = beginning.replace('六个扰动指派表示有限模板歧义', '一张未扰动加五张扰动指派表示有限模板歧义')
    beginning += ('v2新增`AssemblyBelief`对二值配合反馈条件化。成功后保存命令位姿及容差尺度协方差，'
        '禁止把该空间簇和库存类别再次分配给别的对象；失败只按实际二值反馈抑制不一致地图。'
        '并未从模拟器提取真值位姿。已成功对象仍保留为环境实体，不从碰撞世界消失。\n\n')
    section = '\n'.join(base.ig_method_steps()).strip()
    section = section[:section.index('### 5.13.')]
    section = section.replace('## 5. 四策略与IG动作生成', '## 5. 五策略与IG及assembly动作生成')
    section = section.replace('当前IG对应`Policy.next()`的信息增益分支，单个候选动作由`command_at()`生成，', '第5.1—5.12节解读复用的探索器，原IG对应`base.Policy.next()`的信息增益分支；v2总入口为`AssemblyPolicy.next()`，先比较探索与装配，详见第5.13—5.15节。探索候选通过注入的`held_command()`生成，')
    section = section.replace('一次动作不包含接触后的横向滑动、绕障或插入装配。', '一次表面探索不包含接触后的横向滑动、绕障或插入装配；装配确认是另外一种占一步预算的宏动作。')
    section = section.replace('旋转向量为$(\\pi+\\tau,\\ 0.12\\sin(2.399963\\,\\mathrm{direction}),\\ 0)$', 'v2中圆锥公头的旋转向量为$(\\pi+\\tau,\\ 0.12\\sin(2.399963\\,\\mathrm{direction}),\\ 0)$，其他当前工具为$(\\tau,\\ 0.12\\sin(2.399963\\,\\mathrm{direction}),\\ 0)$')
    section = section.replace('第0步使用命令行指定的`start_kind`，以后固定使用已有的1号圆锥公头；`female=False`。最近280次实验的初始工具本身也是1号圆锥。因此当前IG并未在线选择8种模板中的最佳探针，也未探索公母头切换。',
        'v2把原探索器的命令生成器在本进程中临时替换为`held_command()`，由当前夹持库存件生成全部候选。初始默认为圆锥；每次成功后切换下一库存件，之后的探索、探针表面采样、信息预测和真实碰撞都使用该件的实际几何及固定公母角色。原四种探索位置算法复用，工具工厂按同一规则替换。')
    section = section.replace('候选平面坐标表示希望锥尖经过的位置。`command_at()`减去旋转后局部锥尖$(0,0,8.5)$ mm相对探针中心的平面偏移，得到探针中心终点；终点中心z固定为-12 mm。',
        '候选平面坐标表示当前工具最低支撑点集均值的目标。`held_command()`对实际公头或母头凸片旋转后求最低点，减去其平面偏移得到中心终点；圆锥对应尖端，平端工具对应最低端面中心。终点中心z固定为-12 mm。')
    section = section.replace('全域分支不调用信息增益预测，直接使用`direction=0`的竖直锥尖',
        '全域分支不调用信息增益预测，直接使用`direction=0`的当前夹持件中性姿态')
    section = section.replace('因此IG的$U$与这个$R$不是同一个目标函数', '因此IG的$U$与这个$R$不是同一个目标函数')
    section += '''### 5.13. 有界螺旋装配、反馈与当前夹持件

`AssemblyPolicy.order`从初始模板开始循环库存。当前夹持件是第一个未装配成功的模板，初始默认圆锥。只要配合成功，立即切换下一库存件；此后所有探索、预测和装配都使用新件，不能退回圆锥。库存已知模板和公母角色，但不包含目标位姿。五方法共享八种现有工具、同一场景、固定顺序和同一装配接口。

`spiral_poses(command)`先保留名义位姿，再生成参考平面XY方向的阿基米德螺旋：$r=b\\theta$，$b=0.6/(2\\pi)$ mm/rad，最大半径3 mm，相邻圈径向间距0.6 mm。每次角度增加$\\min(0.4,0.4/\\sqrt{b^2+(b\\theta)^2})$，外圈弧长间隔约0.4 mm；内圈另以0.4 rad限制角度，避免首次采样跨过小半径区域。只保留XY中心落在$[1,119]\\times[1,79]$ mm的后续样本。所有样本的z和旋转向量保持名义值。路径仅由指令和公开边界决定，不能向真实孔心偏移。

`execute_assembly()`先检查名义点，若失败则按这条有限路径顺序确认，找到首个满足配合容差的样本立即停止，否则搜索到末点。`spiral_hit()`要求模板一致、公母互补、三维中心误差严格小于1 mm、对称等价方向误差严格小于5°。球体不评价方向，等端圆柱轴向正负等价，圆锥轴向正负不同。螺旋可修正有限平面偏差，不能修复高度偏差、姿态偏差、错误类型或错误公母。离散采样不等于连续范围内每一点都被确认。

这仍是简化的装配宏动作：每个样本执行容差确认，没有模拟摩擦、力控、连续插入、搜索时侧向碰撞或到达路径。公头搜凹孔与母头搜凸体采用同一二维相对对齐模型。一次宏动作无论内部检查多少样本、最终成功或失败，都只消耗一个高层步数；内部查询次数和螺旋路径长度单独统计。因此高层步数更少不自动意味着机械运动时间更短。

环境反馈只有成功/失败。`executed_pose`、`spiral_path`、`spiral_queries`和`spiral_distance`是机器人自身已执行指令的记录，不是环境提供的真实目标信息。成功后，`accept_feedback()`保存实际成功样本的指令位姿，而不是名义位姿或目标真值；平移各轴方差为$1^2/3$，旋转各轴方差为$(5\\pi/180)^2/3$。这是容差尺度的近似协方差，不是严格截断后验。已完成对象仍保留在碰撞环境中，不会从世界消失。

失败表示整条实际执行螺旋没有满足容差。`condition()`在最近32条记录上检查每张地图的路径预测，一条不一致反馈增加4的代价，再归一化地图权重；这是软惩罚。成功模板与已关联空间簇从未完成指派中移出，避免重复匹配。装配没有生成额外接触点和空闲空间样本。成功路径之前的样本虽然实际失败，当前地图后端并未对这些前缀失败作精细贝叶斯更新；成功以终止指令和容差近似固定对象。

### 5.14. 两种IG的共同探索标准与统一计步

`AssemblyPolicy.__init__()`将`information_gain_assembly`的继承探索方法设置为`information_gain`。两种IG调用同一个`base.Policy.next()`：相同的全域覆盖、少点簇调度、18个黄金角局部位置、每位置绑定的倾角、当前工具支撑点补偿、接触预测、互信息、位姿项及新颖性评分。局部探索评分仍为$r=I+0.10P+0.5N$。全域分支仍是原IG自身的覆盖调度，并不是切换到frontier。当前代码没有失败后另设的定向探索入口，也没有仅供新IG的位姿抖动装配候选。

“完全一致”指相同信念、相同夹持件、相同总动作索引和相同访问历史下，探索候选和评分逐项一致。两种方法一旦选择不同动作，后续接触、反馈、夹持件与历史会不同，因此实际运行轨迹可以分化。自检对八类工具的公头和母头逐一记录18个候选，调用真实IG预测器，比对候选位姿、评分、最终选择及工具角色；另验证成功和失败之后都返回同一动作入口。

`action_steps`每个实际动作加1，装配与探索共同推进覆盖/栅格索引。`actions`每次只增加一个宏动作；螺旋内部样本不分别当作探索。覆盖历史使用宏动作的名义`target_xy`，不把没有几何接触的螺旋路径当作一批额外已探索点。`exploration_steps`仅统计真正执行的表面探索数，满足“表面探索次数 + 装配次数 = 实际总动作数”。失败后不会暂停或重置这个时钟。

五方法共用`attempts()`：从全部候选地图抽取当前件的位姿，至少5个接触点且公母角色匹配；中心差小于0.05 mm、对称角差小于0.2°的候选去重。最近64个失败中，名义中心变化不足0.15 mm、方向变化不足0.5°且13 mm邻域未增加至少3个点的重复候选暂不重试。该过滤只约束装配候选，对探索没有定向覆盖或额外规则。

随机、栅格、前沿和原IG继续采用公共周期协议：有候选且距上次尝试至少5个总动作时执行螺旋装配。新IG每步比较两个动作类别的收益，不使用周期触发、成功后等待、失败冷却或附加定向探索。全部完成后停止实际执行，统计曲线保持到800步。

### 5.15. 新IG每一步的完整实现

1. **确定当前件和信念。** 读取已完成集合，确定当前夹持模板与公母属性；读取接触点、簇、候选地图和反馈权重。不读取真实环境。
2. **产生普通探索候选。** 调用共同的`exploration_candidate()`，内部临时把工具工厂注入为`held_command()`，并在`finally`中恢复。获得原IG选出的最佳探索动作及其评分，然后撤回父类临时添加的历史，直到实际执行动作确定。
3. **确定探索效用。** 对局部原始评分使用$U_E=1-\\exp[-\\max(0,r)]$；单调变换不改变原IG内部候选顺序。全域覆盖分支不计算接触信息，用于跨动作仲裁的原始效用固定为0.7，对应$U_E\\approx0.5034$。该调度常数不是实测信息增益。
4. **生成公共装配候选集。** 每个候选附带确定的有限螺旋路径。新IG不能为装配失败另起一套探索策略，也不能读取真值选择螺旋中心。
5. **估计逐地图成功概率。** 对当前件的六维局部协方差作特征分解，生成中心和沿六个特征方向正负偏移的13个积分点。中心权重1/4，其余每点1/16，偏移为$\\pm\\sqrt{8\\lambda_j}v_j$，保持局部均值和协方差。旋转使用现有旋转向量坐标中的局部加法，是工程近似。每点预测整条螺旋是否至少一次成功。与最近32次同模板失败路径矛盾的积分点乘$\\exp(-4)$，重新归一化后累加成功质量。再乘$\\min(1,n/12)\\exp[-\\min(10,c/0.1)]$，以点数$n$和拟合代价$c$抑制过早确定。
6. **合成任务与信息收益。** 设地图权重$w_m$、条件成功概率$p_m$，$p=\\sum_mw_mp_m$，二值互信息$I_A=h(p)-\\sum_mw_mh(p_m)$，其中$h$用自然对数。装配效用$U_A=8p+I_A$，权重8是显式任务偏好，不是装配互信息。13点积分与可靠性折减不是校准概率，报告另画实际成功率对照。互信息只针对地图和二值反馈，不包含成功停止索引的额外信息。
7. **在同一步直接仲裁。** 将最大$U_A$与$U_E$比较，严格更大则装配，否则探索。没有失败后定向探索或长期未尝试奖励。`assembly_decisions`保存双方效用、候选数和最后选择，图中可核验决策边界。没有装配候选时直接执行原IG普通探索。
8. **执行、更新、继续。** 探索返回最多3个真实共同边界点和停止信息；装配返回二值结果，并记录自身已执行螺旋。两者都只占一个高层步数，之后更新信念并评估不确定性。成功立即换件，失败保持当前件；下一步仍从步骤1开始。离线真值只用于定位评价。

该方法在共同候选标准下比较继续观测与直接尝试配合，没有全局最优保证。局部地图错误、候选缺失、孔内不可观测或概率过于保守仍会阻止成功。效率应按含失败惩罚的配对完成步数、成功次数、内部搜索成本与计算耗时一起判断。

### 5.16. 夹持件审计、参考平面与螺旋可视化

`run_one()`逐动作断言命令模板和公母角色等于当前库存件。成功后断言立即换件，失败则不变；`audit_switches()`重新遍历历史，核对固定顺序、成功数、总动作及预算。代表回放额外保留成功步及下一步，避免均匀抽帧漏掉换件。

`reference_plane()`绘制半透明z=0网格。突起蓝色、位于板上；空腔橙色、位于板下，零高度截线加粗。A窗为离线真实环境，B窗为实际工具和当前接触；C/D只显示实测点、估计形状和参考平面，不注入真值轮廓。紫色折线为实际执行的螺旋前缀，叉号为名义点，终点为已知执行位姿。绿色OK表示已通过配合确认。螺旋曲线不是已经验证的无碰撞连续插入轨迹。

'''

    lines = [beginning.rstrip(), '', section.rstrip(), '', '## 6. 实验配置与总体结果', '',
        '本报告只包含v2本次实际实验：{}个种子{}；孔:凸比例7:1至1:7中的{}；方法{}；每次最多{}个总动作；初始库存件{}；共{}次。每种方法、每种比例各运行{}次，每种方法总计{}次。仿真计算墙钟时间{:.1f} s（不含随后导图）。版本{}。'.format(
            args.seeds, list(range(args.seed_start,args.seed_start+args.seeds)), args.solid_counts, args.methods,
            args.budget, base.NAMES[args.start_tool], len(rows), args.seeds,
            args.seeds*len(args.solid_counts), elapsed, VERSION), '',
        '同一seed的七种角色配置共享一个布局，五种方法在相同seed和比例下共享场景。独立布局数为种子数，不把70个条件当作70个独立布局。正式结果先核对完整的种子×比例×方法笛卡尔积，禁止缺项或重复项。第6—8节仅来自本批多种子实验，已替换旧单种子结果和分析。', '',
        '源码SHA256：`{}`。只读依赖SHA256：`{}`。'.format(hashes[Path(__file__)], hashes[ROOT/'simulate_assembly_3d.py']), '']
    summaries = []
    for method in args.methods:
        group = [r for r in rows if r['method'] == method]
        summaries.append((method, len(group), sum(r['assembly_complete'] for r in group),
            mean_deviation([r['assembled_count'] for r in group]),
            mean_deviation([r['completion'] or args.budget+1 for r in group]),
            sum(r['final_complete'] for r in group), '%.3f'%np.mean([r['first'] or args.budget+1 for r in group]),
            '%.4f'%np.mean([r['risk_auc'] for r in group]), '%.4f'%np.mean([r['mean_step_seconds'] for r in group])))
    lines += [table(['方法','条件数','八件装配成功','末步完成件数','完成截断步数','末步MAP全定位','首次MAP截断步数','风险AUC','秒/实际动作'], summaries), '',
        '未完成的截断步数为预算加1（本批为{}），这是失败惩罚，不表示该步真实完成。表格中的±为逐运行样本标准差，不是置信区间；总体跨比例标准差同时包含角色配置与布局差异。完成效率以所有条件的截断均值比较，另报成功子集步数。装配进度图阴影及柱图误差线来自先在每个种子内跨比例平均后的种子间标准差；原探索汇总图阴影仍为逐运行总体标准差。'.format(args.budget+1), '',
        image('assembly_progress.png','五方法装配进度与完成效率'), '', image('overall_comparison.png','五方法定位与逐步风险'), '',
        image('localization_reliability.png','MAP与在线接受判据'), '', image('uncertainty_components.png','环境不确定性分项'), '',
        image('ratio_comparison.png','逐凹凸比例定位对照'), '', image('assembly_cost.png','装配尝试失败与计算代价'), '',
        image('assembly_ig_diagnostics.png','两种IG预测与装配二值反馈'), '', image('spiral_search_diagnostics.png','名义成功、螺旋恢复与内部成本'), '', image('assembly_utility_comparison.png','新IG逐步效用与概率校准'), '', image('shape_and_contact_diagnostics.png','各模板匹配与实际接触点数'), '',
        analysis_text(rows, args), '', image('seed_variability.png', '独立种子间的成功率与截断完成步数'), '',
        table(['种子','方法','条件数','八件完成次数','平均完成件数','平均截断完成步数','风险AUC'],[
            (seed, method, len([r for r in rows if r['seed']==seed and r['method']==method]),
             sum(r['assembly_complete'] for r in rows if r['seed']==seed and r['method']==method),
             '%.3f'%np.mean([r['assembled_count'] for r in rows if r['seed']==seed and r['method']==method]),
             '%.3f'%np.mean([r['completion'] or args.budget+1 for r in rows if r['seed']==seed and r['method']==method]),
             '%.4f'%np.mean([r['risk_auc'] for r in rows if r['seed']==seed and r['method']==method]))
            for seed in range(args.seed_start,args.seed_start+args.seeds) for method in args.methods]), '',
        image('tool_switching_audit.png', '全部种子逐件成功时刻与实际夹持零件审计'), '',
        '## 7. 逐比例结果与回放入口', '']
    for solids in args.solid_counts:
        folder = 'holes_{}_solids_{}'.format(8-solids, solids)
        group = [r for r in rows if r['solid_count'] == solids]
        lines += ['### 孔:凸 = {}:{}'.format(8-solids, solids), '',
            table(['方法','运行数','八件完成次数','首次MAP截断步数','装配截断步数','末步MAP正确/8','完成/8','平均尝试','平均失败','风险AUC'],[
                (method, len([r for r in group if r['method']==method]),
                 sum(r['assembly_complete'] for r in group if r['method']==method),
                 mean_deviation([r['first'] or args.budget+1 for r in group if r['method']==method]),
                 mean_deviation([r['completion'] or args.budget+1 for r in group if r['method']==method]),
                 mean_deviation([r['final_located'] for r in group if r['method']==method]),
                 mean_deviation([r['assembled_count'] for r in group if r['method']==method]),
                 '%.2f'%np.mean([r['attempts'] for r in group if r['method']==method]),
                 '%.2f'%np.mean([r['failures'] for r in group if r['method']==method]),
                 '%.4f'%np.mean([r['risk_auc'] for r in group if r['method']==method])) for method in args.methods]), '',
            ratio_analysis(group, args.budget), '',
            '逐种子完成步数（未完成按{}记入截断均值）：'.format(args.budget+1), '',
            table(['种子']+args.methods, [
                (seed,)+tuple(next(r['completion'] or '未完成' for r in group if r['seed']==seed and r['method']==method)
                              for method in args.methods) for seed in range(args.seed_start,args.seed_start+args.seeds)]), '',
            '以下环境图、末态对照和动图固定为首个种子{}的代表回放；上面的统计及进度图包含全部{}次/方法实验，代表回放不能代替总体统计。'.format(args.seed_start,args.seeds), '',
            image(folder+'/environment_geometry.png','当前比例的八类环境几何'), '',
            image(folder+'/scene_comparison.png','五方法最终探索与装配状态'), '',
            image(folder+'/assembly_progress.png','该比例逐步装配确认'), '',
            image(folder+'/spiral_search_diagnostics.png','该比例螺旋内部成本'), '',
            image(folder+'/assembly_utility_comparison.png','该比例新IG效用比较'), '',
            ' · '.join('[{}动图]({}{}/exploration_{}.gif)'.format(m, prefix, folder, m) for m in args.methods), '']
    lines += ['## 8. 无穿透核对、失败与计算代价', '',
        '全部实际表面探索的最大浮点交叠为{:.3e} mm，最大特征边界残差{:.3e} mm，每探索动作特征点最多{}，材料归属核对{}点。装配宏动作是单独的二值容差查询，不把它纳入连续插入物理正确性的宣称。'.format(
            max(r['max_penetration'] for r in rows), max(r['max_boundary_residual'] for r in rows),
            max(max(r['contact_counts']) for r in rows), sum(r['material_checks'] for r in rows)), '',
        table(['方法','未正确定位对象','接触不足5点','有点但中心不达标','中心达标但方向失败','未装配对象'],[
            (m, sum(not e['correct'] for r in rows if r['method']==m for e in r['errors']),
             sum(not e['correct'] and e['observed']<5 for r in rows if r['method']==m for e in r['errors']),
             sum(not e['correct'] and e['observed']>=5 and (not np.isfinite(e['center']) or e['center']>=1.) for r in rows if r['method']==m for e in r['errors']),
             sum(not e['correct'] and e['observed']>=5 and e['center']<1. and e['angle']>=5. for r in rows if r['method']==m for e in r['errors']),
             sum(8-r['assembled_count'] for r in rows if r['method']==m)) for m in args.methods]), '',
        '失败分析须同时检查：当前夹持件是否缺少可达观测；库存模板是否混淆；局部位姿优化是否收敛到相似表面；失败反馈是否只降低地图权重而未产生新的高度和方向假设；固定顺序是否让其后已能定位的零件等待。接触数不足与不可观测不等价，点数很多也可能只约束同一顶盖或孔口。', '',
        '末步MAP全定位是离线用真值检查八类几何、凹凸角色与1 mm/5°容差；八件装配成功则要求固定顺序下逐件实际执行配合确认。定位结果刚在末步达标时可能没有剩余预算确认，当前夹持件未完成也会阻塞后续库存。因此不能用末步定位数量替代装配成功率；一次装配成功后只保留满足容差的执行指令，并没有获取精确目标真值。', '',
        '平面螺旋固定高度与朝向，不能消除孔口/顶盖单侧观测导致的高度、轴倾斜或模板歧义；半径3 mm也不能覆盖任意中心偏差。失败虽约束整条实际搜索路径，后端仍是有限地图软降权与局部协方差采样，不会凭空补出缺失的目标模式。成功率预测图若系统性位于对角线下方，说明局部模型过于乐观，不能把数值概率解释为保证成功。当前仅使用既有八种工具，已接受部分几何可能缺少可达观测。', '',
        image('runtime_and_memory.png','实测动作耗时与保留点云'), '', image('representation_benchmark.png','同一几何上的表示查询基准'), '',
        table(['表示','查询ms','构建ms','载荷KiB','相对隐式场MAE'],[(r['name'],'%.3f'%r['milliseconds'],'%.3f'%r['build_ms'],'%.2f'%r['kib'],'%.5f'%r['error']) for r in benchmark]), '',
        table(['方法','名义点成功','螺旋恢复成功','失败宏动作','每运行内部查询','每运行搜索长度/mm'], [
            (method, sum(event['success'] and event['spiral_queries']==1 for row in rows if row['method']==method for event in row['events']),
             sum(event['success'] and event['spiral_queries']>1 for row in rows if row['method']==method for event in row['events']),
             sum(row['failures'] for row in rows if row['method']==method),
             mean_deviation([sum(event['spiral_queries'] for event in row['events']) for row in rows if row['method']==method]),
             mean_deviation([sum(event['spiral_distance'] for event in row['events']) for row in rows if row['method']==method]))
            for method in args.methods]), '',
        '名义成功与螺旋恢复之和等于累计成功件数。查询次数包含名义点，失败会耗尽有限路径；搜索长度不含移动至名义点、换件或插入。一次宏动作仍计一步，内部开销不能据此忽略。', '',
        '半空间场的MAE参照并非处处精确的欧氏距离；并发计时不能直接解释为单机器人实时延迟。装配次数节省与策略计算时间节省分别评价。', '',
        '## 9. 运行、存储与复核', '', '```powershell', 'python -B simulate_assembly_3d_v2.py --self-test',
        'python -B simulate_assembly_3d_v2.py --seeds {} --seed-start {} --budget {} --workers {} --solid-counts {} --start-tool {} --methods {}'.format(
            args.seeds,args.seed_start,args.budget,args.workers,' '.join(map(str,args.solid_counts)),args.start_tool,' '.join(args.methods)), '```', '',
        '`--seeds`表示种子数量，`--seed-start`表示首个种子。默认10个种子10—19、七档比例、五种方法，共350次。正式模式至少10个种子；小规模流程核对必须显式使用`--smoke-test`，不作为正式实验。`experiment_tasks()`逐项生成任务，`audit_batch()`检查唯一条件集合及每个方法×比例的运行数。', '',
        '新结果目录为`{}`，只保存PNG/GIF；本说明位于该目录外。逐步点云、候选地图、二值事件和运行曲线只在内存中用于统计与绘图，不保存CSV/JSON、检查点或详细轨迹。'.format(output.name), '',
        '原代码、原说明与原results未改动；新程序运行前后校验原代码和原说明SHA256。自检覆盖原连续碰撞、真实共同边界、母头差集、最大3点约束，以及装配角色、严格容差、有限螺旋恢复、边界与半径、高度及方向不能修复、成功终止指令保留、八类公母工具下两种IG的18个候选及真实评分一致性、反馈后的统一时钟和五方法计步。', '',
        '本批图表{}个，合计{:.2f} MiB。GIF以26个均匀计划步数为基础，额外保留每次成功及其下一步、提前完成帧；实际帧数可超过26，回放不是全部详细轨迹。'.format(
            len([p for p in output.rglob('*') if p.is_file()]), sum(p.stat().st_size for p in output.rglob('*') if p.is_file())/1024.**2), '']
    document.write_text('\n'.join(lines), encoding='utf-8')


def export_results(output, rows, args, elapsed, hashes):
    """全部计算完成后导出本批图表，不覆盖旧程序的结果目录。"""
    output.mkdir(parents=True, exist_ok=True)
    if any(p.is_file() and p.suffix.lower() not in ['.png', '.gif'] for p in output.rglob('*')):
        raise ValueError('V2 output must contain charts only')
    for path in output.rglob('*'):
        if path.is_file():
            path.unlink()  # 仅清理显式指定的新图表目录中的旧图。
    base.METHODS = args.methods
    base.COLORS.update(COLORS)  # 只修改当前导入进程的绘图配置，不写原源文件。
    base.plot_examples = plot_examples_v2  # 避免旧导出器截断到四种方法。
    base.tool_gallery(output)
    base.summary_plots(output, rows, args.budget, args.solid_counts)
    assembly_plots(output, rows, args.budget)
    spiral_plots(output, rows, args.budget)  # 螺旋成本和逐步效用诊断。
    switching_plots(output, rows, args.budget)
    seed_variability_plots(output, rows, args.budget)
    benchmark = base.representation_benchmark(output)
    for count in args.solid_counts:
        folder = output/'holes_{}_solids_{}'.format(8-count, count)
        folder.mkdir(exist_ok=True)
        selected = [r for r in rows if r['solid_count'] == count]
        base.summary_plots(folder, selected, args.budget, [count])
        assembly_plots(folder, selected, args.budget)
        spiral_plots(folder, selected, args.budget)  # 每档比例使用相同口径。
        switching_plots(folder, selected, args.budget)
        seed_variability_plots(folder, selected, args.budget)
    report_v2(output.parent/'simulate_assembly_3d_v2代码详细解读与结果分析.md', output, rows, args, elapsed, hashes, benchmark)
    for path in output.rglob('*'):
        if path.is_file():
            assert path.suffix.lower() in ['.png', '.gif']
            with Image.open(str(path)) as image:
                image.verify()
    print('EXPORT verified charts={} output={}'.format(len([p for p in output.rglob('*') if p.is_file()]), output), flush=True)


if __name__ == '__main__':
    main()  # 只在直接执行新程序时启动新实验。
