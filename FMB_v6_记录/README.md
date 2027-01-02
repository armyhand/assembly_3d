# 水平 FMB_small · 种子 10 至 29 原始记录

完整目录下，`protocol.json` 固定本批控制和物理源文件、种子与计分。`seed10` 至 `seed29` 各含独立闭环、按原目标重放、评分、可逆数字标记档与完整性凭据。`seedNN.*.log.gz` 是各自的运行日志。与[程序](../FMB_v6/README.md)和[数据字典](../FMB_v6/docs/数据字典.md)配套。

- [整板验收](../FMB_v6/results/boards.csv) · [三项效用和动作](../FMB_v6/results/decisions.csv) · [定向认证](../FMB_v6/results/directed.csv) · [支点与卸载检查](../FMB_v6/results/probe_guards.csv)
- [原名 v2 估计节点与数字档回放](../FMB_v6/docs/接触点估计与ROS2.md) · [逐动作视频时码](../FMB_v6/results/videos/actions.csv)

在完整记录目录执行 `sha256sum -c SHA256SUMS`。在同级 `FMB_v6` 目录执行 `python -m tools.v6_archive check ../FMB_v6_记录/seed13` 可逐块核对原标记流。`restore64` 和 `restore32` 需指定记录树之外的 `--out` 目录。通常可直接使用数字测量档。

交付包仅含本目录说明、清单和冻结协议。大体积原始记录和五段 MP4 另存于原文件夹。只检查压缩包内容时请用 `FMB_v6_包内SHA256SUMS`。
