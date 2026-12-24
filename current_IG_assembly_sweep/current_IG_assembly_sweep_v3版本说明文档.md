# current_IG_assembly_sweep v3 说明

## 版本定位

v3 保留场景生成、接触检测、`Belief` 更新、装配反馈和实时显示结构。动作选择仍由全局探索、局部探索和装配三类效用共同决定。本版本新增的贴板滑移改动位于 `local_supplement.py`，由 `current_IG_assembly_sweep_v3.py` 的 `run_expected_distance()` 接入。

默认实验使用 seed 10–19、8 个凹孔、0 个凸体、800 个高层动作预算。`--no-display` 可关闭实时图窗。

## 高层动作选择

每个高层动作执行以下流程。

1. `Policy.next()` 读取当前接触点、自由空间体素、候选地图、历史动作和装配反馈。
2. 全局探索在 120×80 mm 区域的 150 个 8 mm 网格中心中，使用位置新颖度和扫掠新颖度计算

   $$G=0.5N_{xy}+0.75N_{sweep},qquad U_G=1-e^{-G}.$$

3. 局部探索从接触簇中按模板熵、接触点数和历史访问次数选择一个簇，为该簇生成 18 个位置和 3 个朝向。局部原始分为

   $$L=I_{contact}+0.1G_{pose}+0.35I_{sweep}.$$

   令簇优先级为 $P$，则局部效用为

   $$U_L=(1-e^{-L})(0.30+0.70c)+0.60c,qquad c=\min(1,2P).$$

4. 装配候选要求模板匹配、凹凸互补、接触点至少 8 个，并跳过历史失败位姿。装配原始分和连续失败折减为

   $$A=8p+I_{binary},qquad U_A=A\frac{s_{section}}{1+0.16r}.$$

5. 若 $U_A>\max(U_G,U_L)$，执行装配。否则若 $U_L>U_G$，执行局部探索。其余情况执行全局探索。最高分相同时，按全局探索、局部探索、装配的顺序选择。

## 贴板滑移策略

### 1. 固定候选方向

贴板滑移方向固定为每隔 22.5° 的 16 个方向。方向由 `LOCAL_HEADINGS` 和 `LOCAL_DIRECTIONS` 生成，选路不使用随机数。随机数只出现在场景生成和候选地图采样中，不会随机生成贴板移动轨迹。

### 2. 地图引导的平均预计移距

从实际接近位姿开始，对每个方向在候选地图上进行预测。设地图 $m$ 的权重为 $w_m$，首次新特征点或新阻挡的距离为 $d_m$。未预测到提前命中的地图按本段预算计。候选方向的评分是

$$E_{ray}=\sum_m w_md_m.$$

在预测能提前命中的候选方向中选择 $E_{ray}$ 最小者。当前实现每个直滑段最多 9 mm，板边会提前截断。执行过程中以不超过 0.75 mm 的步长读取接触。

### 3. 无新增点时换向

如果连续滑移达到 9 mm 仍没有新增体素，当前直线段立即结束。策略从实际停下的位置重新计算方向和候选地图预测，不再继续运动到板边再返回。上一段的方向及反向方向加入本轮排除集合，避免在同一位置来回重复。

每轮最多执行三段地图引导滑移。任何一段获得两个新的去重接触点后，当前高层探索动作立即结束。

### 4. 网格和特征邻域短段

地图引导不足以获得两个新点时，策略对当前支撑位置附近的网格候选和最近特征邻域候选统一评分。特征邻域使用固定的 0.7、1.4 和 2.4 mm 偏移，仍然没有随机轨迹。

对候选路径按 0.75 mm 采样，令第 $i$ 个小段长度为 $\Delta s_i$，历史距离估计的新颖度为 $\nu_i$。累计未命中概率为

$$S_i=\exp\left(-\sum_{j=1}^{i}\frac{\Delta s_j\nu_j}{3}\right),qquad S_0=1.$$

候选短段的期望代价为

$$E_{short}=\sum_i\Delta s_iS_{i-1}+27S_J.$$

第一项是到获得新点或本段结束的期望平移距离。第二项是本段没有新点时继续搜索的代价。程序选择 $E_{short}$ 最小的候选，并在每段结束后重新评分。

### 5. 接触、碰撞和退出

- 接近阶段、滑移阶段和支点顺应阶段的接触都计入当前动作。
- 新点按 0.25 mm 体素去重，并扣除进入本轮前已经掌握的点。
- 遇到凸体时由连续碰撞检测截停。
- 失去板面支撑时沿当前姿态向下跟随。
- 宽底工具仍可绕实测支点倾转。
- 每个探索动作至少保留两个新接触点，否则保持原有错误检查。

## 代码改动范围

本次贴板策略改动只写入 `local_supplement.py`。

- 增加 9 mm 空滑阈值和固定方向表。
- 扩展 `local_ray_target()` 支持短段预算。
- 将 `choose_direction()` 改为按候选地图加权平均预计移距选方向。
- 在 `_search_contacts()` 中加入短段执行、无新增点换向和网格短段期望代价。
- 保留 `Scene_observation`、`Belief`、`Policy`、碰撞认证和上层动作仲裁结构。

## 验证结果

使用同一 v3 高层策略，对 seed 10–19 进行 10 个场景的基线与短段策略对照。每场均达到 8/8 定位和 8/8 装配，短段策略每次探索仍至少保留两个新点。

| 指标 | 原单方向策略 | 当前短段策略 |
|---|---:|---:|
| 平均探索步数 | 53.5 | 49.2 |
| 平均全装配步数 | 90.5 | 89.1 |
| 平均搜索平移 | 8907.7 mm | 3066.3 mm |
| 平均探索触觉读数 | 12774.6 | 4703.4 |

10 个配对场景的搜索平移距离均缩短，均值下降 65.6%。平均探索步数下降 8.0%，其中 4 个 seed 的探索步数增加。seed 14 的探索步数由 48 增至 57，全装配由 87 步增至 123 步。 [基线逐 seed 结果](../.codex_artifacts/slide_comparison/baseline) · [当前源码复跑结果](../.codex_artifacts/slide_comparison/final) · [完整实验分析报告](current_IG_assembly_sweep_v3_实验分析报告.md)

## 运行命令

```powershell
.\.venv\Scripts\python.exe -B .\current_IG_assembly_sweep\current_IG_assembly_sweep_v3.py --no-display
```

以下命令分别复跑当前策略和单方向基线，逐 seed 结果保存到独立目录。

```powershell
.\.venv\Scripts\python.exe -B .\.codex_artifacts\run_slide_comparison.py --output .\.codex_artifacts\slide_comparison\recheck --seeds 10 11 12 13 14 15 16 17 18 19 --workers 6
.\.venv\Scripts\python.exe -B .\.codex_artifacts\run_slide_comparison.py --baseline --output .\.codex_artifacts\slide_comparison\recheck_baseline --seeds 10 11 12 13 14 15 16 17 18 19 --workers 6
```
