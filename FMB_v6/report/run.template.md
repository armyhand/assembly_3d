<!-- 运行卷 · v6 -->
# 机械臂触觉盲装配代码运行报告
FMB_small　·　种子 10–29 的闭环、重放与数据归档
20 板 · 同一套冻结配置 ｜ {frames_short} · 双指观测帧 ｜ {wall_h} h · 首次启动至末次核验

本批在 Isaac Sim 内取得 **20 板盲操作闭环记录**。每次控制结束后，在新场景原样重放指令，核对反馈，再由独立程序评分。保护停止也进入统计，原动作重放不增加任务样本数。整份名单交给一次批处理，各板分别建场。

![控制闭环与事后核对](figures/boundary.svg)

**结果索引**　按整板口径通过 {ok}/20，按加严口径通过 {strict}/20。{finished} 板由控制器自行运行到终点。逐板原因和触觉精度见独立《实验结果分析报告》。本卷说明这些结论所依赖的代码、日志和测量记录。

<div class="overview"><a href="#p02"><b>02</b>运行环境和模型</a><a href="#p03"><b>03</b>入口和实际命令</a><a href="#p05"><b>05</b>一致性与计分</a><a href="#p06"><b>06</b>逐板运行时间</a><a href="#p09"><b>09</b>同名节点与 ROS 2</a><a href="#p10"><b>10</b>数据压缩与恢复</a></div>

<!-- PAGE -->
<!-- 环境与模型 -->
## 物理进程使用 CPU 刚体求解
导读　每板在独立的 Isaac Sim 实例中创建同一套场景。记录种子决定装夹微扰、料盘微扰和传感器误差。策略随机种子固定，控制器收不到环境种子。

|层级|实际运行设置|
|---|---|
|操作系统|Ubuntu 22.04.5 LTS，Linux 6.8.0-110-generic，x86-64|
|计算资源|双路 Xeon Gold 6246R，64 个逻辑 CPU，约 62.5 GiB 内存。每个 Kit 配置 CPU 线程上限 4。|
|仿真入口|Isaac Sim 5.1.0.0，Isaac Lab 工作树 `VERSION` 为 2.3.2，Python 发行包 `isaaclab` 元数据为 0.54.3。加载 `apps/isaaclab.python.headless.kit`。|
|Python 环境|3.11.15，NumPy 1.26.0，SciPy 1.15.3，Numba 0.59.1，llvmlite 0.42.0|
|求解设置|CPU PhysX，MBP 宽相检测，TGS 求解器，增强确定性，重力 9.81 m/s²，1 ms 物理步长。接触偏置设置 0.006 mm。|
|机构与材料|七轴 iiwa 14、两条滑轨、双指内部标记、九件十二轴。树脂刚体代理密度 1180 kg/m³，静、动摩擦系数 0.30 和 0.24，恢复系数 0.02。|

### 随机化范围与几何含义

水平工装中心 X、Y 各在 ±1.8 mm 内，Z 在 ±0.4 mm 内，绕板法线偏航在 ±1.3° 内。料盘平面位置各在 ±0.12 mm 内，偏航 ±0.20°。实装原点还包含绕中心偏航造成的平移。板固定放置，孔型和真实布局不随种子重排。树脂密度、摩擦与指垫参数为工程设定，未做真实批次的材料鉴定。

### 如何理解启动日志

本批显式隐藏 CUDA 设备，关闭 GPU 动力学和视口更新。Kit 仍会尝试初始化图形和 CUDA 插件。{log_note} 这些消息保存在日志。任务完整性取决于物理时钟推进、记录闭合和三方测量一致性。各阶段另记进程返回值。

出处　`results/environment.json`、`sim/start.py`、`sim/scene.py`、`sim/plant.py`、`configs/resin.json` 与各板 `setup.json`。全部时间使用 UTC，仿真时刻用 s 标注。

<!-- PAGE -->
<!-- 调度与复现 / compact -->
## 冻结名单后由同一批处理依次调度
导读　本批于 {start_utc} 启动。每个种子只分配一次，闭环、物理重放、评分与归档依次执行。不同种子可同时运行，启动先后不影响计分权重。

{batches}

### 实际命令与参数

本批最多并行处理 {workers} 板。每条工作线程依次启动一板的四个阶段子进程，完成读档检查后再接手队列下一板。下列命令与 `results/environment.json` 中的调用对应。

```bash
export PATH="$HOME/anaconda3/envs/env_isaaclab_2/bin:$PATH"
export ISAACLAB_PATH="$HOME/IsaacLab"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
unset PYTHONPATH
D='../FMB_v6_记录'
python -u -m tools.v6_batch --root "$D" --workers {workers} \
  --select {selection}
```

### 冻结范围

`protocol.json` 锁定 {locked} 个文件、策略种子 271828、环境种子 10–29、每板 800 次操作、每件最多 22 次试装和计分定义。正式协议 SHA-256 为

```
{protocol}
```

以上路径按工程相对位置展示。复现闭环须将 D 指向新的空目录。只复核已有成绩可直接使用第 11 页的读取命令。核心物理、控制与评分文件受冻结约束。离线汇总、ROS 读取器、视频和文稿另由交付清单登记。

出处　`tools/v6_batch.py`、`tools/v6_run.py`、`tools/guarded_run.py`、`results/protocol.json`。每板的分阶段日志保留当时的绝对路径与时间戳。

<!-- PAGE -->
<!-- 数据通道 -->
## 控制器读到哪些数值
导读　进程间只有一条固定宽度的本地套接字。每发出一条目标指令，仿真端推进 20 个物理子步，返回一帧已缓存的测量。这个顺序带来一拍反馈延迟。

|方向|小端 binary64 字段|字节|
|---|---|---:|
|控制器 → 物理端|七个目标关节角 rad，目标半开度 mm|64|
|物理端 → 控制器|仿真时刻 s，七个关节读数 rad，两指半开度 mm|80|
|同一返回包的其余部分|两侧各 400 点 × 三轴标记位移 mm，失跟用 NaN|19,200|

返回总长 19,280 字节。没有场景图、语义编号、物体精确位姿、腕部测力、触碰布尔值或渲染图像。控制器依据取件顺序维护在手物料编号。公开模板与料盘先验可以使用。物理端内部需要刚体状态以积分指垫形变，状态本身不会放进反馈包。

### 进程隔离与记录

1. `tools/guarded_run.py` 按允许列表复制源码、几何字典、机器人模型和碰撞网格，核对摘要，在新的临时目录中以 `python -I -B` 启动策略。未复制 `plant.npz` 与 `sim/`。
2. `tools/v6_policy.py` 装载 `profiles/interleaved.py`。规划和拟合可在静止时交给后台计算，主循环仍执行接触和夹持监视。观测周期 20 ms，模拟时钟可以等待。
3. 指令和测量两端各自累计数据流摘要。控制器结束后记录导入模块检查、遥测、原始单精度标记、事件和时延。保护异常保留原始调用栈。

> 文件列表、接口宽度、导入检查和摘要能说明本代码的输入路径。这里没有把 Python 的隔离开关当作操作系统安全沙箱。`telemetry.force` 是指垫变形反演的估计量。

出处　`tools/wire.py`、`tools/guarded_policy.py`、`tools/journal.py`、`sim/plant.py` 与 `boundary.json`。

<!-- PAGE -->
<!-- 独立核对 -->
## 重放只能核对原动作，不能补做失败动作
导读　闭环退出之后才加载同一物理配置，将原始目标序列逐拍送给重新创建的场景。重放不再运行探索策略，不修改下一次动作，也不续接失败局面。

|阶段|实际入口|完成条件|
|---|---|---|
|闭环|`tools.v6_run`|生成 `status.json` 和原始指令。控制器保护停止同样写入终态。|
|重放|`tools.replay_physics --save-f64`|原指令、原测量与重放摘要一致。逐拍比对传感器并生成 `audit.npz`。|
|评分|`tools.evaluate`|按全板、定位、释放与真实保持、干涉及误报口径写入 `score.json`。|
|压缩|`tools.digital_archive pack`|逐块反解并复查两种精度。批处理再核对文件与数据摘要，写入 `storage.json`。|

### 实际一致性记录

- {frames} 帧全部对齐。控制器、物理端与重放三份指令摘要和测量摘要逐板一致。单精度标记不一致 {mismatches} 帧。时间、关节、夹爪读数的最大回放差分别为 0 s、0 rad、0 mm。
- 每个 `audit.stamp` 比遥测多一拍。最后物理状态来自最终目标推进后的缓存，闭环未收到它。按 `audit.stamp[:-1]` 对齐遥测，避免把未来状态配到当前决策。
- 物理回放在每个求解步收集销销、机器人与其他刚体之间的报告。仅在测量拍另存当前物件与面板的接触流形。接触集合不能提供唯一真值支点，窄小且稳定的子集才用于三维点误差。

### 任务判定与软件退出分开读

本轮 {closed} 个阶段日志完整闭合。{zero_exits} 个控制阶段的进程退出码为 0，其中 {zero_failures} 板未通过整板验收。应先读 `status.complete`，再读 `score.complete`，最后检查 `strict`。严格口径要求全部肩面绝对间隙小于 0.06 mm，且所有入孔声明通过最浅深度及投影检查。

出处　`sim/recorder.py`、`tools/replay_physics.py`、`tools/evaluate.py`、`tools/v6_results.py` 和 `results/boards.csv`。

<!-- PAGE -->
<!-- 运行账目 / compact -->
## 二十板用时和记录长度
导读　列中的闭环和重放为子进程调用耗时，含启动与关闭。时刻列为闭环终止时的模拟时间。并发回合有时间重叠，各行之和不等于等待时间。

{runtime_table}

首板启动至末次核验跨度 **{wall}**。按各阶段的子进程用时求和，闭环合计 {control_h} h，重放 {replay_h} h，评分 {score_s} s，压缩 {pack_min} min。外层调度器另行读档核对、清除重复副本。

出处　`results/stages.csv`、`results/execution.json`、`results/boards.csv`。各板 `wall_seconds` 在应用退出前计时，与本表的进程用时略有差异。

<!-- PAGE -->
<!-- 调度轨迹 -->
## 各回合在何时结束闭环和重放
导读　每行对应一块板的任务。前一段运行闭环，后一段重放同一指令序列。{finished} 板完成九件装配。各板用时可与结果报告中的探测次数和各阶段仿真时长对照。

![图 1　按实际启动时刻排列，同一时刻按种子号排序。圆点标出数字档核验完成时刻。横轴用连续的 UTC 时间。](figures/schedule.svg)

评分和归档一般比两段物理运行短。图中橙色段从评分开始，延伸到数字档核验完毕，包含调度开销。

{schedule_note}

{delays}

出处　`results/stages.csv` 的 UTC 起止和 `storage.json` 的 `checked_utc`。核验完成时间为 {end_utc}。

<!-- PAGE -->
<!-- 实时性边界 / compact -->
## 反馈为 50 Hz，墙钟计算能否跟上
导读　每个间隔从收到一帧测量的字节开始，到发送下一条指令之前为止。首条指令没有上一帧，按板各少一个样本。物理求解、重放和仿真时钟等待时间不包括在这个间隔内。

在 {intervals} 个间隔中，{gt20} 个超过 20 ms，占 **{slow_pct}**。全量中位数 {p50} ms，P99 为 {p99} ms，最长 {max_ms} ms。下表给出按超过 20 ms 次数排序的主要阶段，最后一行合并全部阶段。

{latency_table}

### 这些时延如何解释

{delay_note}P99 来自合并后的原始样本，不取逐板分位数的平均。阶段标签对应测量时刻，阶段切换及下一条指令的准备开销也可能计入本行。

{contact_delay}仅看总体 P99 会漏掉这些低频事件。

仿真只在收到目标后推进。即使中位数很小，也不能把这里的连续运行视为真机控制柜可接受的硬实时证据。真机应由独立伺服、看门狗和安全接管承担最迟响应约束，策略或估计迟到时禁止沿旧目标继续深入。

出处　`tools/guarded_policy.py` 的 `exchange`，各板 `compute_time.npz`，`results/latency.csv` 与 `results/timing.csv`。

<!-- PAGE -->
<!-- 传感器记录复算 -->
## 同名 v2 节点能否从原始标记重建候选点
导读　在 ROS 2 Humble 中构建并安装 `fmb_blind_contact`。用同一节点的 Python 文件回放入口读取两份指定的存档。没有启动新场景，未增加试验样本。

{reader_table}

{reader_note}

### 复算输入及核对顺序

1. 节点读取原始标记位移、关节角、指间开度、时间、工具编号与控制阶段。由测得的夹爪姿态、标记和已知扫掠方向核查撤离，不使用关节目标代替实测运动。每次抓持单独去皮和估计重力基准。
2. 由 N2 恢复板高，按最后连续的 N1、可选贴板段、N3 及 N4 重建孔缘点。只有卸载通过才提交候选。先生成整份结果，之后另一个脚本再读取控制器原候选，按同一事件号和物料核对。
3. 对比口径为估计器候选。地图还有距离去重和工位范围检查，最终写图数可能更少。相同代码路径的一致性不代表触点的物理准确度，后者见独立分析。

```bash
D='../FMB_v6_记录'
OUT=$(mktemp -d)
python -m ros2.pose_planning_node_realtime_contact_line_v2 replay "$D/seed13" \
  --method gravity --defer-fit --raw64 --out "$OUT/points.json"
python -m tools.v6_estimates "$D/seed13" "$OUT/points.json" \
  --out "$OUT/check.json"
```

### 软件层检查

{tests} 项软件检查通过。覆盖隔离、仲裁、定向排序、固定区、半周转腕、导纳限幅、板面与孔壁区分、预期触壁行程、测高点扩展和预载骤降等。真实传感器和柜端安全链不在验证范围内。实物接口每次新抓持都需要复核板高，运动端仍负责退让指令与安全停止。

出处　`results/software_checks.txt`、`results/ros2_build.txt`、`results/reader*.json`。构建步骤、单位与握手协议见 `docs/接触点估计与ROS2.md`。

<!-- PAGE -->
<!-- 存储管理 -->
## 在清除临时文件前核对两种精度
导读　指垫原始读出由离散亚像素位置产生。数字档存储相对于参考位置的三个整数差、失跟码和异常读数标志，不需要重跑物理、生成噪声或填补缺失点。

{storage_table}

两份临时测量容器均已压缩，核对后合并为可逆数字档。按文件字节计算，测量数据净减 **{saved_gib} GiB**，减少 {saving_pct}。上述数值不含运行日志、遥测、源码、文稿和历史成果，也不等同于系统磁盘空闲量变动。

### 删除条件和恢复记录

压缩器逐块反解到 binary64，比对字节、全流摘要和连续索引，向下转换后再比对单精度闭环测量，包括失跟位置。数字档临时文件通过后再改名。调度器复查摘要并记录三个容器的原始大小和 SHA-256，才移除两份冗余档。

需要兼容旧工具时，可以在临时目录重建两种精度的容器。下例只读取种子 13 已有记录。跨平台重建应优先比较样本字节，压缩器版本可能影响容器字节。

```bash
D='../FMB_v6_记录'
OUT=$(mktemp -d)
python -m tools.v6_archive check "$D/seed13"
python -m tools.v6_archive restore64 "$D/seed13" --out "$OUT/seed13"
python -m tools.v6_archive restore32 "$D/seed13" --out "$OUT/seed13"
```

只做同名节点复算时，可以直接读取 `markers_digital.npz`。完整原始记录独立留存，交付压缩包不再重复包含这些大文件。

出处　`tools/optical_tape.py`、`tools/digital_archive.py`、`tools/v6_archive.py`、各板 `storage.json`。GiB 按 2³⁰ 字节计算。

<!-- PAGE -->
<!-- 复核路线 -->
## 从整板判定追到某一次动作
导读　先验文件用于说明程序如何运行，原始测量用于重建当时可见的事实，最后再打开离线物理结果。读取或汇总原始记录无需安装 Isaac Sim。

### 只读复算

在 `FMB_v6` 根目录执行。使用新的输出目录以保留原始汇总。程序从全部二十板重新读取，核对源文件和逐板摘要，按记录重算效用、时间、持件和统计量。它不会发出新的运动指令。

```bash
D='../FMB_v6_记录'
OUT=$(mktemp -d)
python -m tools.v6_results "$D" --out "$OUT"
python -m tools.v6_evidence "$D" --out "$OUT"
python -m tools.v6_failure_trace "$D" --out "$OUT"
python -m tools.v6_recovery "$D" --out "$OUT"
```

|要核对的事实|最短路径|
|---|---|
|整板是否通过|`boards.csv` → 该板 `score.json` 的 `complete`、`parts`、`trials` 和 `interferences`。|
|动作如何选择|`decisions.csv` 按 `seed,step` 查效用和在手物料，`actions.csv` 查完整事件。无事件编号的最后决策见 `status.json`。|
|是否在 N1 触板后继续|`directed.csv` 查初判、认证、主轴与侧向行程、N3 定高和非探测区净空。|
|点是否真实入图|`contacts.csv` 看 `accepted,added,compact`，回到 `probe` 的支撑窗口和撤回记录。|
|何时装入或停下|`attempts.csv`、`progress.csv`、`endpoints.csv`，再查同板 `status.json` 及 `telemetry.npz`。|
|如何判断已分离|`probe_guards.csv` 查支撑时限、反向反力和低载拍，`unload_examples.csv` 查示例时序。停机末段见 `failure_trace.csv`。|
|释放后是否保持|`parts.csv` 看首尾投影、全过程深度和漂移。核实 `replay.json` 的刚体接触对、`audit.npz` 的物理位姿。|

### 复算范围

现有重放说明同一机器、版本和原始指令下能复现测量。更换软件栈、CPU、积分、调度、CAD 分片或设置均可能改变轨迹。重跑结果应单独留存，不能覆盖本批原始记录。没有新增对照组或消融实验。

出处　`docs/数据字典.md`、`README.md`。可编辑报告在 `report/`，三份主报告、停机分析附报告和源码压缩包在外层交付目录。全部统计表使用同一份冻结名单。

<!-- PAGE -->
<!-- 版本与历史证据 -->
## 如何确认没有混合不同版本的成绩
导读　正式名单由协议和二十份记录共同限定。汇总前逐个比对配置、控制文件摘要、场景设置、完成状态、通信与重放一致性。历史档案不参与计分。

{version_table}

表中展示摘要前 32 位。完整值可在 `results/recovery.json` 和 `results/protocol.json` 核查。{version_note}

### 同号记录的用途

{age_note} 上一版已发布的逐板和分件计数仅保留必要的汇总与文件摘要，用来说明探测次数变化。原始视频、历史工程、未完成开发运行和重复测量副本不随本版保留。

由于策略开发已经接触过这些种子，这二十板不构成独立的未知场景测试集。对同号回合的分析限于任务是否完成、保护是否遵守及失败现象是否仍可观测。

### 调用顺序

1. `tools.v6_results` 逐板检查协议和闭环证据，汇总主判据和加严判据。
2. `tools.v6_evidence` 重算阶段时间、终止状态和逐工位证据。`tools.v6_failure_trace` 对照每个工位探测的原始测量、告警和入图资格。
3. `tools.v6_recovery` 核对上一版统计的配置及程序摘要，按种子和工具计算探测次数与每点成本变化。它不改写主结果表。

出处　`results/recovery.json`、`results/previous_summary.json`、`results/recovery.csv`、`results/development_stop.json` 与 `results/development_guards.json`。

<!-- PAGE -->
<!-- 录像与复核 / compact -->
## 从既有记录生成五段全过程视频
导读　正式评分完成后，优先更新原五个种子。若有未通过的板，由其余成功板中用时最长者递补。每段从起始反馈到末次静置，包含取件、探测、试装和换件。

{movie_table}

¹ 这里的关键帧数指入孔确认、肩面检查、验证卸载、复座、放松和开爪六类阶段保留的原始采样数。另保留阶段边界、认证末四拍、触壁持位、骤降历史及关键事件。编码器的视频压缩帧类型不参与这项统计。

### 离线绘制和编码

从 `audit.npz` 读取七轴、双指和九件刚体状态，用 CAD 重绘场景。标记图、动作和地图依据同一时刻的测量与日志更新。渲染使用 EGL、ModernGL 5.13.0、glcontext 3.3.0、OpenCV 4.11.0、Pillow 11.3.0 与 FFmpeg 7.0.2，输出无声 H.264，1920 × 1080，30 fps。

触觉地图独立读取 `events.jsonl`，逐次恢复九格分配，并与每次记录的候选及试装位姿核对。触点和轮廓按同一比例绘制。新结果先叠合，9 帧后出分。再解码检查首个匹配与每次试装的局部图和九格表。

本次按 `--select` 并发编码，每段 6 个编码线程。下列命令在空目录中依次生成五段和帧索引。

```bash
unset CUDA_VISIBLE_DEVICES
export GL_PLATFORM=egl
OUT=$(mktemp -d)
cp results/boards.csv "$OUT/"
python -m tools.assembly_movie --records ../FMB_v6_记录 \
  --results "$OUT" --output "$OUT" --threads 6
```

{video_note} 五段合计 {video_size} GiB，保存在报告同一目录。索引中的 `first` 与 `after` 定义每一显示帧覆盖的源半开区间。最后一个区间包含控制器未收到的最终物理采样。文件不重复装入源码压缩包。

出处　`results/videos.json`、`results/videos/seed*_map.csv`、`tools/movie_map.py`、`tools/assembly_movie.py`。时码和读分实例见结果报告第 20、21、29 页。
