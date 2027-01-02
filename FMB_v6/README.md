# FMB_small 触觉盲装配 · 固定探测区与定向认证

本工程对应 `interleaved_v6_horizontal` 一套配置。KUKA LBR iiwa 14 R820 从固定料盘取件，使用双指内部标记和实测运动学，在水平固定的 FMB_small 上连续装配九件十二轴。环境种子为 10 至 29，策略种子为 271828。保留每板终态，按同一个版本的 `score.complete` 计分。已装件留在物理场景中。

**本轮完成 19/20 板，前版同组完成 20/20 板。** 种子 20 装好三件后，第 104 步在贴板认证转卸载时触发载荷保护。详见[停机分析第 10 页](report/failures.md)及[末段测量](results/failure_trace.csv)。两版均完成的 19 板中，[工位探测](results/recovery.csv)从 5,076 次降至 1,975 次，减少 61.1%。本轮 1,513 个入图点到物理孔缘的平面距离中位数为 0.041 mm，P95 为 0.108 mm。该距离由独立重放计算，未输入策略。

## 本版动作

1. **先确定探测方向和接触部位。** 从 v6 的 16 向候选选择可执行的主轴。局部目标沿候选射线或预测壁面外向，全局覆盖按后验短滑收益排序。尚无可靠后验时使用工位几何与已通过的空域。有至少四点等证据后，增加倾斜截面入孔、首个预计出界位置、入射角及余程筛选。每件固定一个尖角或外凸弧，预先对准方向。0.64 mm 下探后固定区外仍须有 1.28 mm 的竖向余量。
2. **N1 后独立认证。** 首次工位下探遇实料、浅探受阻或深度不足时，沿原方向贴板。主轴、水平横向和竖向的虚拟刚度为 18、0.62、0.145 N/mm。走完经过检查的许可范围或触发保护后卸载。通过认证要有连续四拍深度、低载和握持证据。
3. **定高寻壁及支点复核。** N3 的 Z 指令保持不变，低刚度横向允许受限微移。触板区间不参与偏转。三圆轴连续受载后力矩骤降会触发卸载。N4 启动前检查预载、点模型和多轴件实际支点到轴端面的余量。若低于 0.48 mm，放弃该点。通过无滑移偏转、因子图估计、卸载与去重后才写图。
4. **每一步重新仲裁。** 沿用前版 `arbitration` 与 `Policy.next`，按全局覆盖、局部信息和当前件试装效用竞争，已放件持续作为障碍物。工位浅入认证只允许开始寻壁，实际试装独立复核所有轴的入孔与复座。换件测高会依次搜索四角正交方向及扩展外缘位置，仍须以当次握持实触。详细参数见控制策略报告。

## 阅读入口

- [实验结果分析](report/results.md) 先回答能否完成任务、失败停在何处、换件后是否还在获取信息。
- [未完成种子原因与改进方案](report/failures.md) 解释整板停止、局部支撑不足与安全退出。实际未完成板见 [failures.csv](results/failures.csv)，附[末段测量](results/failure_trace.csv)。
- [换件触高](results/height_checks.csv)给出每次新握持的实触位置和末三拍复核结果。
- [定向动作](results/directed.csv)、[复核汇总](results/directed.json) 和[卸载与余量](results/probe_guards.csv)按 `seed,step` 关联。与前版已发布计数的差异见[逐板成本](results/recovery.csv)、[分件成本](results/recovery_tools.csv)和[汇总](results/recovery.json)。
- [完整控制策略](report/control.md) 说明从原始指垫运动、支点估计、几何后验和三项效用，到入孔、复座、松爪和留置的实施逻辑。
- [代码运行报告](report/run.md) 说明实际配置、环境、阶段耗时、边界核查、归档及复现方法。公式和分页图优先看随附 PDF。
- [上游对照](docs/上游与实现.md) 对应 v6 数值仿真与 v2 接触节点。[接触点算法和 ROS 2 接入](docs/接触点估计与ROS2.md) 包含报文、阶段握手和回放命令。[同名 v2 源码](ros2/pose_planning_node_realtime_contact_line_v2.py) 采用分模块实现，安装时需要保留依赖目录。
- [整板结果](results/boards.csv)、[逐件结果](results/parts.csv)、[汇总](results/summary.json)、[数据字典](docs/数据字典.md)。完整测量档另放在同级 `FMB_v6_记录`，交付包内保留汇总和长表。
- [五个完整视频的清单与时序检查](results/videos.json)。视频与 PDF 放在同一目录。用[逐动作索引](results/videos/actions.csv)定位偏转、入图、出分、入孔和开爪。[分区匹配表](results/videos/matches.csv)可按工位核对当时已有的触点、候选、支持数和三种分值。源采样、控制阶段、播放帧和章节映射见 [videos](results/videos)。视频只展示原有物理运动，未再运行仿真。

## 工程结构

|路径|用途|
|---|---|
|`assets/`、`configs/`|FMB_small STL、机械臂、材料与指垫配置。`plant.npz` 含安装布局，仅物理端及事后评分使用。|
|`blind/`|运动学、标记解码、触点估计、地图、三项效用、包络、前瞻及装配。|
|`blind/feature.py`、`blind/heading.py`、`blind/directed.py`|连续截边和净空下界、预选方向、同向贴板与四拍认证。|
|`profiles/integrated.py`、`profiles/compliant.py`|连接首次浅探与认证、定高寻壁、偏转窗口、跟随检查与受控退出。|
|`profiles/interleaved.py`|本批唯一控制入口，安装继承的标定、卸载、复座和保护逻辑。其他模块文件名不代表本批运行过其他方案。|
|`sim/`|无界面 Isaac Sim、刚体、指垫耦合、单拍滞后测量及事后物理重放观察器。|
|`tools/v6_batch.py`、`tools/v6_run.py`|固定名单、进程隔离、阶段调度。每板单独建场。|
|`tools/replay_physics.py`、`tools/evaluate.py`|控制器退出后按原指令重放和评分。|
|`tools/v6_results.py`、`tools/v6_evidence.py`|只读汇总已封存记录，提取时延、工位分布、停止末段和运行日志。|
|`tools/v6_failure_trace.py`、`tools/directed_audit.py`|由目标关节角重建定高、横向和主轴指令，核查四拍认证、物理净空、接触、卸载、已写图点和停止末段。|
|`tools/v6_recovery.py`|使用 `results/previous_summary.json` 中的历史计数，核查高层仲裁函数、物理和评分版本，再计算前后探测成本。|
|`tools/assembly_movie.py`|按记录选片和编码。`movie_timeline` 保留关键采样和阶段，`replay_scene` 从 CAD 和实测轨迹重绘，`movie_graphics` 合成触觉图与标注。|
|`tools/movie_map.py`、`tools/movie_panel.py`|在板面坐标下叠合触点、候选插销和孔缘，先绘轮廓后显示匹配分，并核对历史匹配及绘图误差。|
|`ros2/`、`ros2_pkg/`|同名 v2 被动估计节点、带时戳和原七路接口、CMake 安装包。|
|`tests/`|纯软件不变量，本次运行输出在 `results/software_checks.txt`。|
|`report/`|可编辑文稿、插图和本地排版程序。|

## 已有数据的只读复算

从本目录执行。以下命令使用 Python 3.11、NumPy、SciPy、Numba，不启动机械臂或物理仿真。校验全档会顺序读取大文件。`D` 指向原始目录，`OUT` 使用新目录。

```bash
D='../FMB_v6_记录'
OUT=$(mktemp -d)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -m tools.v6_results "$D" --out "$OUT"
python -m tools.v6_evidence "$D" --out "$OUT"
python -m tools.v6_failure_trace "$D" --out "$OUT"
python -m tools.v6_recovery "$D" --out "$OUT"
python -m tools.v6_archive check "$D/seed13"
```

统计程序会检查恰好 20 个指定回合、源文件摘要、时间戳、数字标记档、重放摘要、库存、工位锁和动作仲裁。若要恢复给旧数据读取器，使用 `python -m tools.v6_archive restore64 "$D/seed13" --out "$OUT/seed13"` 或 `restore32`。解压后的 `markers_f64.npz` 与 `markers.npz` 可放在同一个空的外部目录，原有文件不会被覆盖。直接用同名 v2 节点读取数字档无需恢复。

## 物理仿真复现入口

原始批次已经执行，查看成绩只需读取报告和 CSV。以下为复现命令，运行会重新消耗 CPU、磁盘和数小时至更长的时间。只在独立新目录中使用，避免覆盖封存数据。先按 [环境记录](results/environment.json) 配置 Isaac Sim 5.1.0、Isaac Lab 工作树及 Python 包，并把 `ISAACLAB_PATH` 指向该工作树。

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
D=$(mktemp -d)
python -u -m tools.v6_batch --root "$D" --workers 1
```

该示例使用一个工作进程顺序执行同一份名单，原批次并发方式见运行报告。不要把已有的空目录作为 `tools.v6_run --out`，该单回合入口会自行创建目标子目录。控制运行时采集完整标记并在回合结束压缩，内存峰值随动作数上升。应根据可用内存控制并行数。单回合入口只执行闭环。`tools.v6_batch` 还负责完整物理重放、离线评分、逐字节数字压缩和删除冗余标记档。执行器退出码只能反映程序层的运行情况。整板判定以 `score.json` 的 `complete` 为准。

## 录像复查和复现

不启动仿真。完整目录下直接打开五个 MP4，即可用播放器内九个章节跳转。优先更新原种子 11、13、14、20、28 的完整任务，只有该板未通过时才从其他成功板按较长用时补足。各片按仿真用时排列，章节时码见实验结果分析报告。两台虚拟观察相机图像全部来自任务结束后的三维重建。回放按 50 Hz 反馈与末次物理状态分段，按 30 fps 变速显示。源时间连续，控制阶段不删减，入孔确认、肩面支撑、卸载复查、复座、放松和开爪保留逐拍记录。

**读图。** 绿色点保留入图时的板面坐标。蓝线为当时选出的孔缘轮廓，左侧放大图还以浅色画出对应插销截面。二者之间有设计间隙。触点不吸附到任何边上，多个孔共用同一位姿。橙色箭头表示在手件的探测部位和指令方向。没有合适的候选时显示横线，新配准先显示轮廓，9 个播放帧后再出分。侧栏蓝点表示匹配证据已通过，绿勾表示已登记释放。是否启动试装仍须经过动作仲裁和可达性检查。

**读分。** 拟合分来自格内候选的几何和方向损失。分配分衡量禁止该项配对后整板分配代价的增加。匹配分取拟合分与 0.98 倍分配分中的较高者，范围为 0 至 100。分值用于控制决策，并非成功概率。种子 28 第 138 和 142 步的分数都显示 100.0，第三轴支持数从 1 变为 2 后才通过匹配。实验结果分析报告第 29 页给出截图和出分时刻。

复现视频需要可用的 EGL 和 OpenGL 环境、Noto Sans CJK 字体、与记录相同的 NumPy、SciPy 和 Numba 版本、ModernGL 5.13.0、glcontext 3.3.0、opencv-python-headless 4.11.0.86、Pillow 11.3.0、imageio-ffmpeg 0.6.0。以下命令将原 `results/boards.csv` 复制到空目录，在该目录下生成视频和帧索引，保留原交付文件的摘要。`--select` 仅允许自动选定的五板之一或其子集。编码耗时与显卡、处理器有关，渲染版本变化可能改变像素和文件摘要。

```bash
unset CUDA_VISIBLE_DEVICES
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export GL_PLATFORM=egl
OUT=$(mktemp -d)
cp results/boards.csv "$OUT/"
python -m tools.assembly_movie --records ../FMB_v6_记录 --results "$OUT" --output "$OUT" --threads 8
```

`results/videos/seedNN.npz` 的 `first` 和 `after` 为每一显示帧对应的源区间。`first[0]` 为零，`after[:-1]` 等于 `first[1:]`，`after[-1]` 等于该板审计帧总数。加速时不是逐个物理步渲染。完整性检查还要求保留每段首尾、贴板认证的末四拍、孔壁触发后持位、预载骤降的四拍历史和所有指定关键时刻。

若要从现有发布记录重新导出视频逐动作索引与分区匹配表，可在工程副本内执行 `python -m report.video_index`。它读取 `results/videos.json`、各板时间映射、匹配更新、动作与测量表格，不访问相机或物理引擎。执行 `python -m report.findings` 也会写出这两份索引。

## 文稿与排版

`report/*.md` 为中文可编辑文本。修改正文后可以直接在工程根目录按以下方式重排。需 `markdown-it-py`、Node.js、Playwright、KaTeX、Chrome、Noto Sans CJK SC 字体。`CHROME` 可设置浏览器可执行文件路径。`report/print.cjs` 只加载本地文件，先检查公式、图片和溢出，再写 A4 PDF。

```bash
OUT=$(mktemp -d)
for name in control run results failures; do
  python -m report.layout "$name" "$OUT/$name.html"
  node report/print.cjs "$OUT/$name.html" "$OUT/$name.pdf"
done
```

## 实验边界

工装名义几何、库存槽序、运动学和双指内部标记是可用信息。控制器看不到真实装夹变换、物理接触列表、物体精确位姿、腕部六维力或外部相机。双指载荷由位移估计。标记模型是指垫软接触和封闭光路的仿真代理。树脂采用刚体接触、假设的摩擦和密度。仿真可以暂停等待控制计算，未验证真机实时安全、具体打印批次或商业传感器等效性。实物接口仅提供被动估计与数据契约。

开发阶段查阅过相同编号的停机记录。整板率只描述本次冻结版本在指定 20 组上的表现。早期轨迹不参与正式计分，不能据此推断新种子上的成功率或某一项修改的独立贡献。

## 从原始记录重新生成图表

以下命令只读原始档，在工程副本中重新生成汇总、图表和可编辑正文。保留 `results/` 内的环境、调度、前版摘要、开发停机摘要、软件测试、估计节点复算、视频索引和 `report/figures/` 下的 `replay.jpg`、`match_examples.png`。四份正文来自对应 `*.template.md`、逐项统计及实际案例。重新排版请用上文命令。

```bash
D='../FMB_v6_记录'
python -m tools.v6_results "$D" --out results
python -m tools.v6_evidence "$D" --out results
python -m tools.v6_failure_trace "$D" --out results
python -m tools.v6_recovery "$D" --out results
python -m report.diagrams
python -m report.direction_diagrams
python -m report.charts
python -m report.control_case "$D"
python -m report.runbook
python -m report.findings
python -m report.stops
```

排版时使用的本机工具版本为 `markdown-it-py 4.0.0`、Node.js 24.15.0、Playwright 1.62.1、KaTeX 0.16.22、Chrome 136.0.7103.113。JS 依赖可通过项目的模块搜索路径解析。为节省空间交付包中未夹带虚拟环境和第三方模块目录。
