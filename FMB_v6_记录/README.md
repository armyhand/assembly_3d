# 水平 FMB_small · 环境种子 10–29 原始记录

本目录与同级 `FMB_v6` 源码配套。`protocol.json` 固定单一策略版本。`seed10` 至 `seed29` 各保存一板闭环、同指令事后重放、评分、可逆数字标记档和核验凭据。所有回合使用同一整板判定。`seedNN.*.log.gz` 为无损压缩的阶段日志。

**交付包只含本目录的索引文件。** 如果只解开了交付包，请使用包内的 `FMB_v6_包内SHA256SUMS` 核对报告和工程。只有完整原始目录含 20 个分板目录、数字测量档及全部阶段日志，以下原始档核对和恢复命令面向完整目录。

- [记录字段、单位和索引](../FMB_v6/docs/数据字典.md)
- [汇总结果](../FMB_v6/results/boards.csv)
- [控制策略](../FMB_v6/report/control.md)、[运行报告](../FMB_v6/report/run.md) 和 [实验结果分析](../FMB_v6/report/results.md)
- [未完成种子原因与改进方案](../FMB_v6/report/failures.md) 及 [逐段撤离检查](../FMB_v6/results/probe_guards.csv)
- [接触点节点和原始标记回放](../FMB_v6/docs/接触点估计与ROS2.md)

在此目录执行 `sha256sum -c SHA256SUMS` 可校验所有封存文件。单板恢复在 `FMB_v6` 目录使用 `python -m tools.v6_archive check ../FMB_v6_记录/seed13` 或 `restore64`、`restore32` 加 `--out` 选项。目标目录应位于原始记录树之外。数字档已保留双精度原始测量，直接读取不需要展开成两份副本。

`lineage.zip` 为历史诊断压缩档，含上次九板停机的精简表、开发时参考过期、偏转异常、支点余量和全局候选耗尽的证据。这些历史行均不在本次计分范围内。详见 [历史索引](../FMB_v6/results/recovery.json) 及 [数据字典](../FMB_v6/docs/数据字典.md)。

五段 MP4 与报告同级。视频取自本目录成功板的原始记录，选片、源时刻和输出帧映射见 [视频清单](../FMB_v6/results/videos.json)。
