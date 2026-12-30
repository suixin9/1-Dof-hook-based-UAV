本目录是独立的模拟动捕 PX4 SITL 验证，不包含真机或实际 Hook 接触。

完整结论、数据口径、代码版本区别和复现命令见 [PX4_MOCAP_TRACKING_VALIDATION.md](PX4_MOCAP_TRACKING_VALIDATION.md)。

正式汇总为 `comparison_checked/`；四次飞行原始记录在 `runs/{ideal,rate_50hz,delay_30ms,noise_only}/`。成功的未解锁接口记录为 `runs/interface_check/`，其他失败/中间记录保留。

当前整数时隙采样修复只经过离线回归；本报告闭环指标来自各格 `implementation_at_run/` 保存的实际飞行代码。
