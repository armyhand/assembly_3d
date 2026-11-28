# 贴板滑动搜索：修改与验证

本轮仅调整背景板接触后的运动执行与相应接触检测。搜索过程中保持板面切向接触，不再反复抬至高处再下探。遇凸体时连续碰撞检测截停；遇孔口时检测接触轮廓，失去支撑时向下跟随，取得真实接触。

2026-11-27 完成验收：当前默认场景修改前后均 **10/10** 全装配、全定位；修改后的全凹孔回归也为 **10/10**。最终主程序 SHA-256：`3c682c2ae6fea5ebaf72745e751e1991e3bd52c39be742f371f36faabe3521e2`。全部正式测试使用同一冻结源码。

## 修改范围

修改前基线为本轮开始时实际文件的副本 `diagnostics/sliding/before_sliding.py`，SHA-256 为 `3a60d569c91e6b8aa357437db5c1898cd6f8e5723a1e82729462472a957631b5`。

当前文件实际命令行默认值是 **7 个凸体、1 个凹孔**。本轮保留该值；原帮助字符串仍写默认 0，未调整参数或其他主程序逻辑。验证命令明确传入凹凸数量，避免混淆。

AST 对照只发现以下变更：

1. 新增 `_static_separating_axis()`，为贴板切向运动提供整段 SAT 分离轴认证。
2. `certified_translation_prefix()` 增加由 `surface_slide=True` 启用的切向接触处理，解决跨板面凸分解单元时的误阻挡。其他运动保留原规则，向材料内部移动仍停止，初始穿透仍报错。
3. `contacts_at_pose()` 在滑动模式允许采集工具未入孔时的真实板面孔口边缘，仍要求工具与环境的实际共同边界和模板边界一致。仅将数值容差内的板面高度规范为 0，避免 `0/-1e-14` 被体素去重误认为两层新点。
4. 替换 `Scene_observation._search_contacts()` 中的内部运动方式，保留其返回接口。

`Scene_observation` 其他方法、整个 `Belief`、整个 `Policy`、几何模板、全部模块配置、`run_one/main`、1 mm/5° 成功门槛与每 5 步实时刷新均与本轮基线一致。可重复运行 [check_scope.py](diagnostics/sliding/check_scope.py)，结果见 [scope_check.json](diagnostics/sliding/scope_check.json)。

## 滑动与检测

- **方向选择**：保留原公开 2 mm 网格、距离及历史新颖度排序；在实测特征附近采用不同方向和半径的局部搜索。滑动每段最长 0.75 mm，每段都做连续碰撞认证并读取接触，不会只检查远处目标点。
- **遇到凸体**：按原连续 SAT 计算实际可执行前缀，在首次碰撞处停止并采集触点，随后尝试其他切向方向。接触凸体不会被当作可穿过的板面接缝。
- **遇到凹孔**：窄支撑工具可能失去板面支撑，程序检测后向下跟随至孔壁或孔底；宽底工具可能架在孔上，程序还读取接触面内实际孔口边缘，因此不要求工具中心必须掉入孔内才能发现孔。
- **孔内恢复**：下压取得接触后，后续横移前退回孔口高度，避免工具已入孔时直接侧移穿过孔壁。这种局部恢复不使用原 25 mm 净空高度。
- **姿态选择**：宽底工具优先绕已经测得的最低接触支点倾转 0.3 rad。支点不移动，整段旋转仍由原 `rotation_prefix()` 认证；无法确认支点或旋转受阻时不能强行执行。仍缺新点时，有限尝试其他公开支点方向。
- **停止条件**：继续使用至少两个实际新增的 0.25 mm 体素接触点；通常目标为 10 点。重复接触旧边缘不会再作为发现新特征而提前停止移动。公开搜索耗尽仍不足时明确报错。

孔口轮廓检测沿用程序已有的理想接触点传感模型：接触面内可返回局部触点／边缘位置。现实中若只有腕部合力传感器，宽工具架桥时未必能恢复接触面内部孔口轮廓，需要触觉阵列或额外探测；当前修改未添加力学或摩擦模型。

初次接近和原 `_explore_contact()` 的有界接触旋转流程保持原样。本轮减少的是探索宏内部反复高抬、换位、重下探的搜索行程。

## 独立验证与复现

修改前后都使用 seed 0–9、每个 seed 800 个探索／装配总动作，并单独计算真实中心与对称等价角度误差，核验八件全部装配及完整定位。修改后额外运行全凹孔的十个 seed。

```powershell
.\.venv\Scripts\python.exe -B -u diagnostics/sliding/validation.py --source diagnostics/sliding/before_sliding.py --solid-count 7 --seeds 10 --budget 800 --workers 3 --output diagnostics/sliding/baseline_default
.\.venv\Scripts\python.exe -B -u diagnostics/sliding/validation.py --solid-count 7 --seeds 10 --budget 800 --workers 3 --output diagnostics/sliding/default_validation
.\.venv\Scripts\python.exe -B -u diagnostics/sliding/validation.py --solid-count 0 --seeds 10 --budget 800 --workers 3 --output diagnostics/sliding/all_holes_validation
```

验证器只记录原运行结果，真值用于离线审核，不反馈给策略。它逐段独立计算平移路径的严格材料重叠区间，并对固定支点旋转恢复真实圆弧重新认证。每次探索还检查实际保留的新体素、触点来源、真实场景边界和最终完整位姿。

专项测试证据：

- [surface_motion_checks.json](diagnostics/sliding/surface_motion_checks.json)：80 段运动、1680 个中间位姿，覆盖 16 种公母工具的切向通行、凸体截停、向内运动阻挡和初始穿透拒绝。
- [contact_pivot_checks.json](diagnostics/sliding/contact_pivot_checks.json)：16 种公母工具的接触支点倾转检查。
- [rim_support_probe.json](diagnostics/sliding/rim_support_probe.json)：160 个规范凹孔／工具接触位姿；允许滑动孔口读数后，宽工具可在未入孔时检测真实边缘，8 个人工板缝位置未产生几何特征误检。
- [live_smoke/result.json](diagnostics/sliding/live_smoke/result.json)：真实 Tk 窗口正常显示第 0、5、6 步，当前搜索路径可绘制；主程序未新增 GIF 保存。

加强触点审核也保留了一个既有数值边界问题：全凸体专项测试的某次原始裁剪读数中，有一点偏离工具边界约 `1.40e-6 mm`。修改前 helper 对同一位姿也返回完全相同的点；该点随后被 0.25 mm 去重丢弃，实际保留的是同次先返回的有效点。没有放宽审核界或修改无关裁剪算法。严格原始读数失败记录及保留证据见 [tool_contact_origin.json](diagnostics/sliding/tool_contact_origin.json)。

## 结果与成本

当前默认场景的完整对照已完成，修改前后均为 **10/10** 八件装配并独立完整定位，中心和角度门槛仍为 **1 mm／5°**。每次探索实际保留的新体素点均不少于 2 个。

| seed | 修改前完成动作 | 贴板滑动版完成动作 |
| --- | --- | --- |
| 0 | 57 | 97 |
| 1 | 37 | 49 |
| 2 | 59 | 47 |
| 3 | 68 | 55 |
| 4 | 58 | 52 |
| 5 | 44 | 51 |
| 6 | 41 | 50 |
| 7 | 66 | 55 |
| 8 | 59 | 44 |
| 9 | 52 | 47 |
| 平均 | 54.1 | 54.7 |

十个 seed 同口径搜索成本如下，路径违规、场景边界／来源不符及新增点不足均为 0。

| 指标 | 修改前 | 贴板滑动版 |
| --- | --- | --- |
| 探索宏动作 | 354 | 301 |
| 搜索上下行程 | 462.379 m | 0.555 m |
| 搜索水平行程 | 45.399 m | 43.831 m |
| 实际搜索路径总长 | 507.778 m | 44.252 m |
| 底层接近下探查询 | 9931 | 547 |
| 接触位姿读数 | 4845 | 77570 |

搜索路径总长减少 **91.3%**，上下行程减少 **99.88%**。接触读数增加到 **16.0 倍**，连续碰撞计算也增加；这是把反复高抬、下探的运动换成沿途密集感知，并不代表仿真计算时间或实际硬件总时长必然缩短。详见 [default_comparison.json](diagnostics/sliding/default_comparison.json)。

![修改前后动作和搜索行程](diagnostics/sliding/comparison.png)

全凹孔补充回归同样使用 seed 0–9、预算 800，十个种子完成动作分别为 `102、74、72、82、45、66、94、89、84、115`，平均 **82.3**。全部八件装配及独立完整定位通过，每次探索最少新增 2 个体素点，无路径安全、场景边界／来源或新增点审计违规。该组为凹孔检测回归，未与本轮基线的混合场景混算成功率。详见 [全凹孔结果](diagnostics/sliding/all_holes_validation/batch_summary.json)。

完整逐 seed 结果、同口径行程与查询计数由 `diagnostics/sliding/summarize.py` 汇总到 [comparison.json](diagnostics/sliding/comparison.json)。搜索行程仅包含 `_search_contacts()` 的子动作，不包含宏最初接近、原接触旋转支路或装配动作；不能称为全部机器人运动距离。

贴板滑动减少高抬和重新下探，但以更密的触觉读数换取途中检测。最终说明需同时考虑成功率、总动作、搜索水平／垂直行程和触觉调用数。仿真的实际墙钟时间也包含大量独立路径审核，不等同于硬件执行时间。
