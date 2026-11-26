# 运行 current_IG_assembly_sweep.py

依赖为 NumPy、SciPy、Numba 和 Matplotlib，版本要求见 `requirements.txt`。
`Rotation` 位于 `scipy.spatial.transform`；旧版 SciPy 1.1.0 不提供该模块。

在项目目录的 PowerShell 中创建环境并安装依赖：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

小规模验证和完整运行：

```powershell
.\.venv\Scripts\python.exe current_IG_assembly_sweep.py --seeds 1 --budget 1
.\.venv\Scripts\python.exe current_IG_assembly_sweep.py
```

VS Code 已配置默认解释器为 `.venv\Scripts\python.exe`。如果此前选过其他解释器，
请在命令面板执行 `Python: Select Interpreter`，选择项目 `.venv` 中的 Python。
首次运行需要进行 Numba 编译，耗时会较长。

默认在运行时为每个 seed 打开一个四视窗实时图，每 5 个动作刷新一次，
同时显示初始状态和最终状态，不保存 GIF。全部计算结束后窗口保留，关闭窗口即可退出。
运行中关闭窗口不会中断计算。无图形界面时可添加 `--no-display` 仅运行计算。
