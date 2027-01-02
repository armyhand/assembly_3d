# FMB_small 触觉盲装配 · 当前手持件交替探测和装配

本工程对应 `interleaved_v6_horizontal` 一套配置。KUKA LBR iiwa 14 R820 从固定料盘取件，使用双指内部标记和实测运动学，在水平固定的 FMB_small 上连续装配九件十二轴。环境种子为 10 至 29，策略种子为 271828。保留每板终态，按同一个版本的 `score.complete` 计分。已装件留在物理场景中。

## 阅读入口

- [实验结果分析](report/results.md) 先回答能否完成任务、失败停在何处、换件后是否还在获取信息。
- [未完成种子原因与改进方案](report/failures.md) 保留上次九板的[停机证据](results/historical_stops.csv)，说明本次已实施的修改，并核查同号记录。开发阶段的[参考过期](results/recovery.csv)、[偏转附近停机](results/pivot_stops.csv)、[余量检查](results/partial_development.csv)和[候选耗尽](results/coverage_development.csv)单列。正式批次的[细分探测](results/coverage.csv)按真实操作计入全局探索。
- [完整控制策略](report/control.md) 说明从原始指垫运动、支点估计、几何后验和三项效用，到入孔、复座、松爪和留置的实施逻辑。
- [代码运行报告](report/run.md) 说明实际配置、环境、阶段耗时、边界核查、归档及复现方法。公式和分页图优先看随附 PDF。
- [上游对照](docs/上游与实现.md) 对应 v6 数值仿真与 v2 接触节点。[接触点算法和 ROS 2 接入](docs/接触点估计与ROS2.md) 包含报文、阶段握手和回放命令。[同名 v2 源码](ros2/pose_planning_node_realtime_contact_line_v2.py) 采用分模块实现，安装时需要保留依赖目录。
- [整板结果](results/boards.csv)、[逐件结果](results/parts.csv)、[汇总](results/summary.json)、[数据字典](docs/数据字典.md)。完整测量档另放在同级 `FMB_v6_记录`，交付包内保留汇总和长表。
- [五个完整视频的清单与时序检查](results/videos.json)。视频与 PDF 放在同一目录。可在[视频逐动作索引](results/videos/actions.csv)中按种子、步骤或工位定位偏转、入图、入孔和开爪。对应的源采样、控制阶段、播放帧和章节映射见 [videos](results/videos)。视频只展示原有物理运动，未再运行仿真。

## 工程结构

|路径|用途|
|---|---|
|`assets/`、`configs/`|FMB_small STL、机械臂、材料与指垫配置。`plant.npz` 含安装布局，仅物理端及事后评分使用。|
|`blind/`|运动学、标记解码、触点估计、地图、三项效用、包络、前瞻及装配。|
|`profiles/interleaved.py`|本批唯一控制入口，安装继承的标定、卸载、复座和保护逻辑。其他模块文件名不代表本批运行过其他方案。|
|`sim/`|无界面 Isaac Sim、刚体、指垫耦合、单拍滞后测量及事后物理重放观察器。|
|`tools/v6_batch.py`、`tools/v6_run.py`|固定名单、进程隔离、阶段调度。每板单独建场。|
|`tools/replay_physics.py`、`tools/evaluate.py`|控制器退出后按原指令重放和评分。|
|`tools/v6_results.py`、`tools/v6_evidence.py`|只读汇总已封存记录，提取时延、工位分布、停止末段和运行日志。|
|`tools/v6_failure_trace.py`|从工位探测时序核查制动、参考更新、低载位移和写图条件，提取未完成板的末段。|
|`tools/v6_recovery.py`|读取 `lineage.zip` 中的上次停机与开发证据，检查本次高层、模型和评分未被替换。|
|`tools/assembly_movie.py`|按记录选片和编码。`movie_timeline` 保留关键采样和阶段，`replay_scene` 从 CAD 和实测轨迹重绘，`movie_graphics` 合成触觉图与标注。|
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
python -m tools.v6_recovery "$D" --out "$OUT"
python -m tools.v6_failure_trace "$D" --out "$OUT"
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

该示例使用一个工作进程顺序执行同一份名单，原批次并发方式见运行报告。不要把已有的空目录作为 `tools.v6_run --out`，该单回合入口会自行创建目标子目录。单回合入口只执行闭环。`tools.v6_batch` 还负责完整物理重放、离线评分、逐字节数字压缩和删除冗余标记档。执行器退出码只能反映程序层的运行情况。整板判定以 `score.json` 的 `complete` 为准。

## 录像复查和复现

不启动仿真。完整目录下直接打开五个 MP4，即可用播放器内九个章节跳转。各文件按仿真用时选择，时码表见实验结果分析报告第 21 页。两台虚拟观察相机图像全部来自任务结束后的三维重建。回放按 50 Hz 反馈与末次物理状态分段，按 30 fps 变速显示。源时间连续，控制阶段不删减，入孔确认、肩面支撑、卸载复查、复座、放松和开爪保留逐拍记录。

复现视频需要可用的 EGL 和 OpenGL 环境、Noto Sans CJK 字体、NumPy、SciPy、ModernGL 5.13.0、glcontext 3.3.0、opencv-python-headless 4.11.0.86、Pillow 11.3.0、imageio-ffmpeg 0.6.0。以下命令将原 `results/boards.csv` 复制到空目录，在该目录下生成视频和帧索引，保留原交付文件的摘要。`--select` 仅允许自动选定的五板之一或其子集。编码耗时与显卡、处理器有关，渲染版本变化可能改变像素和文件摘要。

```bash
unset CUDA_VISIBLE_DEVICES
export GL_PLATFORM=egl
OUT=$(mktemp -d)
cp results/boards.csv "$OUT/"
python -m tools.assembly_movie --records ../FMB_v6_记录 --results "$OUT" --output "$OUT" --threads 8
```

`results/videos/seedNN.npz` 的 `first` 和 `after` 为每一显示帧对应的源区间。`first[0]` 为零，`after[:-1]` 等于 `first[1:]`，`after[-1]` 等于该板审计帧总数。加速时不是逐个物理步渲染。完整性检查还要求保留每段首尾和所有指定关键时刻。

若要从现有发布记录重新导出视频逐动作索引，可在工程副本内执行 `python -m report.video_index`。它读取 `results/videos.json`、各板时间映射、动作与测量表格，不访问相机或物理引擎。执行 `python -m report.findings` 也会写出这份索引。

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

以下命令只读原始档，在工程副本中重新生成汇总、图表和可编辑正文。保留 `results/reader*.json`、`results/environment.json`、`results/videos.json` 和 `report/figures/replay.jpg`。四份正文来自对应 `*.template.md`、逐项统计及实际案例。重新排版请用上文命令。

```bash
D='../FMB_v6_记录'
python -m tools.v6_results "$D" --out results
python -m tools.v6_evidence "$D" --out results
python -m tools.v6_recovery "$D" --out results
python -m tools.v6_failure_trace "$D" --out results
python -m report.diagrams
python -m report.charts
python -m report.failure_figures
python -m report.control_case "$D"
python -m report.runbook
python -m report.findings
python -m report.stops
```

排版时使用的本机工具版本为 `markdown-it-py 4.0.0`、Node.js 24.15.0、Playwright 1.62.1、KaTeX 0.16.22、Chrome 136.0.7103.113。JS 依赖可通过项目的模块搜索路径解析。为节省空间交付包中未夹带虚拟环境和第三方模块目录。
