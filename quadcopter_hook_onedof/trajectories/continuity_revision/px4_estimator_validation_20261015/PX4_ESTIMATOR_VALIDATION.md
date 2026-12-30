# PX4 SITL 状态估计一致性的最小验证

本轮完成了诊断记录扩展和 **1 次独立启动、延长悬停的 SITL 飞行**。1.5 m/s C5 参考、固定 Margin、PX4 控制增益、GPS/IMU 配置均未修改。试验完成连续减速、AUTO.LAND 和解除武装；未连接真实飞控。

结论：**Y 真实偏移、Roll 与 Vy 估计偏差在动态接近前已存在。等待期间部分偏差减小，但不能认为估计已整体收敛，也不能把本次变化全部归因于延长悬停。** 预先规定的早期窗口内发生一次 EKF 主实例切换，且只有一次独立启动。本次还暴露出明显的真实 Z 误差。应优先核对估计输入的一致性，暂不调整 PID。

## 1. 实验边界与修改内容

- 新增被动真值记录器、单次试验记录入口及离线分析；ULog 使用独立 rootfs 内的诊断 topic 列表，记录 146 个 topic/实例订阅。
- 播放器增加可选 `estimator_observation_hover_s`，默认 0。本轮在原初始化流程之后、原严格稳态确认之前，保持同一初始参考 30 s；随后重新通过原严格确认，才启动原 C5 时序。
- 原始健康检查、定位和通信超时、发布间隔检查、空间边界、跟踪误差中止、异常降落均保留。仅将总体执行期限从 90 s 增至 130 s，以容纳观察；未放宽单项健康门限。
- 严格启动要求：估计三维位置误差模长 ≤0.04 m、速度误差模长 ≤0.05 m/s，连续 2 s 新鲜样本。Gazebo 真值仅记录和离线分析，未用于控制或稳态门限。
- 没有重新规划、调参、修改传感器噪声或展开额外参数试验。日志配置改变了诊断采样负载，因此不是完全不加观测的旧飞行复刻。

配置差异见 [EXPERIMENT_AUDIT.json](EXPERIMENT_AUDIT.json)。原、新试验共有的已记录初始参数全部一致，其中 MPC_/MC_/EKF2_/COM_OF 共 207 项一致。旧日志有 `GPS_DUMP_COMM=0`、新日志未记录该条目：这是记录覆盖差异，不能据此断言参数被修改，也不能宣称两份完整参数映射逐项相等。新日志的参数变更事件均在启动 HRT=0.2 s，属于自动启动配置；观察及飞行期间没有参数变更。

PX4 二进制、empty.world、iris.sdf 的 SHA256 与上一轮一致。GPS、磁场等源文件和消息定义另存于 `source_evidence/`、`log_schema/`。旧轮没有对每个依赖插件单独取证，不能追溯证明所有依赖构建完全相同。

## 2. 记录、坐标与时间基准

| 数据层 | 实际保存内容 | 原始时间 |
|---|---|---|
| 原始参考与发送 | `playback.csv`、bag 的原始 local setpoint、参考事件、轨迹时间 | ROS 仿真时间、轨迹时间、单调墙钟 |
| Gazebo 真值 | `gazebo_truth.csv`：世界 ENU 位置、线速度、FLU→ENU 四元数、世界角速度；另录 model_states | GetModelState 服务端 Header 的 ROS 仿真时间；请求/返回 ROS 与 monotonic 时间、最近 /clock |
| PX4 估计 | vehicle_local_position、vehicle_attitude，全部 EKF 实例相关状态 | ULog HRT 微秒，保留 timestamp_sample 等原始字段 |
| PX4 内部参考/输出 | trajectory_setpoint、vehicle_local_position_setpoint、vehicle_attitude_setpoint、vehicle_rates_setpoint、actuator_controls_0、actuator_outputs、rate_ctrl_status | ULog HRT；字段定义存档 |
| 传感器/融合 | sensor_gps、vehicle_gps_position、sensor_combined、sensor_accel/gyro/mag、estimator_sensor_bias/status/states/innovations/test_ratios、selector、ekf2_timestamps | 原始 HRT、采样时间及 GPS UTC 等各自字段 |
| ROS 反馈 | MAVROS pose/velocity/odom、target_local/attitude/actuator、IMU/mag、GPS、timesync、状态 | 消息 Header 和 bag 接收时间均保留于 bag |

记录先启动，确认未武装后采集 5 s 地面数据，再启动播放器。真值 CSV 首样本 ROS=81.556 s，首条 MAVROS raw 参考为 87.564 s；7 条前置飞行状态样本均未武装。CSV 有 7,974 条真值样本，bag 内诊断 Pose/Twist 各 7,953 条（订阅建立期间的起始覆盖差异），分析以完整原始 CSV 为准。

时间映射通过外发与 PX4 接收的 **p/v 数值身份匹配**确定，并用 MAVROS timesync 交叉核对，未用跟踪误差拟合时间平移：

- `ROS_sim = PX4_HRT + 0.384 s`，823 个匹配，偏移范围 4 ms。
- timesync 偏移中位数 0.3839003615 s，最大往返 4 ms。
- Gazebo 服务头是服务端仿真时间，不是精确的物理子步采样时刻。最大服务墙钟耗时约 3.725 ms；服务头可比客户端缓存的返回 ROS 时钟领先 4 ms。原始请求/返回边界完整保留，未宣称零延迟同步。
- 悬停命令持续墙钟 30.000085 s；首末发布的仿真时间跨度 29.972 s。因此最后窗口用真实采集终点截断，而非外推至第 30.000 s。

位置/速度统一至 C5 启动时的固定 EKF **ENU** 原点：纬度 47.397742°，经度 8.5455939°，高程 488.1226501465 m。Gazebo world 零点由记录的 home 环境与本机模型默认值确定为 47.397742°、8.545594°、488 m；world→固定 EKF ENU 平移为 `[+0.00752684, 0, -0.12265015] m`。PX4 NED→ENU 为 `[E,N,U]=[y,x,-z]`，每个样本依其自身 geographic origin 变换；没有按首点消除偏差。观察与飞行内原点未变化。姿态对比统一到 **NED/FRD 的 Roll/Pitch/Yaw**，包含世界 ENU 和机体 FLU 的两次旋转；姿态误差为估计减真值并处理角度环绕。

完整精度 Gazebo 与 PX4 HIL groundtruth 的交叉核对：位置三维 RMSE 8.19 mm、速度 9.47 mm/s、姿态 0.0221°；保留 HIL 量化及仿真子步/消息延迟差异。主要一致性计算使用全精度服务真值，避免用厘米级 HIL 位置量化解释估计残差。

数据质量：ULog **0 dropout**；PX4 状态、姿态、控制输出通常 100 Hz，EKF status 50 Hz。trajectory_setpoint 在观察/飞行有效记录率约 97.83 Hz、最大间隔 20 ms，不能当成每条 ROS 消息均独立写入 ULog。播放器悬停实际 99.9998 Hz，C5 99.9972 Hz；C5 最大墙钟发布间隔 10.524 ms。

本版 PX4 没有直接发布位置控制器速度积分器/滤波导数的完整内部状态；`rate_ctrl_status` 是角速度控制器状态，不能冒充位置控制积分项。所保存的内部加速度是目标/控制量，不能称为真实加速度。

## 3. 预先规定窗口与估计误差

窗口在飞行前写入 [PROTOCOL_BEFORE_FLIGHT.json](PROTOCOL_BEFORE_FLIGHT.json)，不是看结果后裁剪。所有偏差均为 **估计−真值**，各轴均值可正可负；括号内为该轴 RMS。C5 加速窗口从 C5=1 s 至虚拟接触 3.67 s。

| 窗口 | Roll ° 均值（RMS） | Pitch ° 均值 | Yaw ° 均值 | Vy m/s 均值（RMS） |
|---|---:|---:|---:|---:|
| 早期悬停 5–10 s | +0.5073 (0.5112) | −0.2217 | +0.7927 | −0.07780 (0.07835) |
| 中期悬停 10–20 s | +0.2297 (0.2504) | −0.3496 | +0.8695 | −0.04501 (0.04668) |
| 后期悬停 20–29.972 s | −0.0153 (0.0442) | −0.3385 | +1.0034 | −0.01616 (0.02133) |
| C5 启动前严格确认最后 2 s | −0.2331 (0.2332) | −0.2264 | +0.9123 | −0.00340 (0.00553) |
| C5 上升 0–1 s | −0.2458 (0.2458) | −0.2317 | +0.8988 | +0.01481 (0.01531) |
| C5 加速 1–3.67 s | −0.2409 (0.2411) | −0.2743 | +0.9324 | +0.01454 (0.01502) |

**EKF 切换是重要混杂因素。** 主实例在观察开始前 4.052 s 从 4→2，又在观察开始后 **5.956 s 从 2→1**，落在早期 5–10 s 窗口内部。中期、后期、严格确认和整个 C5 接近均为实例 1。降落时再发生 1→0。不能将早/晚全部差异解释为等待本身或单一滤波器收敛；同一实例 1 的中期到后期、再到严格确认仍有演化。后期 Roll 均值接近零后继续变成负值，因此“某个窗口均值接近零”不等于达到长期无偏稳态。

30 s 观察之后，原严格门限仍额外等待 **14.905 s**，以 61 个新鲜样本持续确认 2.0087 s 才开始 C5。最后门限样本估计 p 误差 `[+0.02789,+0.00969,+0.00866] m`、v 误差 `[−0.02876,−0.00753,−0.01130] m/s`。这是估计空间的启动条件，不是独立真值校准。

![三轴参考、估计与真值](analysis_final/hover_and_c5_xyz.png)

![姿态与速度估计偏差](analysis_final/attitude_and_velocity_bias.png)

## 4. Y 真实运动和位置/速度一致性

Y 真实位置在观察开始已为 **+0.08093 m**；早期 5 s 时 +0.11003 m，10 s 时 +0.10872 m，早期窗口均值 +0.12485 m。观察结束为 +0.02703 m，整体回移 −0.05391 m。严格确认最后 2 s 中，真实 Y 从 +0.04172 m 变至 +0.01226 m，真实 Vy 仍约 −0.00924→−0.01465 m/s。故漂移在动态前已经存在，估计稳态门限通过也不保证真实速度为零。

用各源的原生时间节点、同一物理时间端点计算 `R_Y = Δp_Y − ∫v_Y dt`；积分为梯形，端点插值，不先将真值位置量化或求导。详见 JSON 中 `estimate_consistency` 与 `truth_consistency`。

| 窗口 | 估计 R_Y m | 全精度真值 R_Y m |
|---|---:|---:|
| 整段观察 | +1.395574 | +0.000002 |
| 早期 5–10 s | +0.395344 | −0.000058 |
| 中期 10–20 s | +0.469701 | +0.000025 |
| 后期 20–29.972 s | +0.174712 | +0.000007 |
| 严格确认最后 2 s | +0.022886 | −0.000011 |
| C5 0–3.67 s | −0.047686 | +0.000041 |
| C5 加速 1–3.67 s | −0.040966 | +0.000059 |

真值位置和速度在上述窗口闭合到约 0.06 mm 内；大残差主要存在于融合输出的估计 p/v。估计位置和速度受到不同融合修正，不能把估计 Vy 当成估计位置的严格时间导数，也不能把 +1.396 m 残差称为真实位移。时间与坐标统一后残差仍存在，且与持续 Vy 偏差相符；但本轮尚未把每一份残差逐项分解到每次 GPS/惯性融合更新，不能仅凭残差给某个传感器定责。

实例 1 的 GPS 北向速度 innovation 均值在中期 −0.04908、后期 −0.01415、C5 加速 +0.01373 m/s，与 ENU Vy 偏差演化相符。中后期及 C5 选中实例的 fault/innovation-check 标志为零；这不表示估计绝对准确。

## 5. 动态接近结果与本轮的负面证据

虚拟接触仅是原规划时刻；没有接触物体或挂接成功判断。下表为该物理时刻直接从原生数据插值得到，非二次重采样近似。

| 量 | X | Y | Z |
|---|---:|---:|---:|
| 参考 p m | 2.000000 | 0 | 1.138000 |
| 估计 p m | 1.795382 | −0.011423 | 1.202799 |
| 真值 p m | 1.857028 | −0.014625 | 1.318770 |
| 参考 v m/s | 1.500000 | 0 | 0 |
| 估计 v m/s | 1.440223 | +0.011012 | −0.066688 |
| 真值 v m/s | 1.487428 | +0.004203 | −0.012430 |

本次真实 X 欠量 **0.14297 m**，估计 X 欠量 0.20462 m。真实 Y 虚拟点偏差变为 −0.01463 m，但此前确实存在真实横向偏移。真实 Z 超高 **0.18077 m**，估计仅显示 +0.06480 m；不能因 Y 变小或估计 RMSE 降低就宣称系统整体改进。

预接触估计位置三维 RMSE 0.11091 m，真值位置 RMSE 0.16581 m；估计速度 RMSE 0.14927 m/s，真值速度 RMSE 0.11344 m/s。整个预接触平均 Z 位置估计偏差约 −0.10715 m、Z 速度估计偏差约 −0.07118 m/s（按完整 0–3.67 s 口径）。执行墙钟误差 +0.000820 s。RMSE 使用统一 100 Hz 物理时间网格，虚拟时刻使用原生源直接插值，最大误差统计与精确端点因此可能略有差异。

与旧飞行的真实 X 欠量约 0.219 m、真实 Y 约 +0.156 m、平均 Roll 偏差约 +0.768° 相比，本次表现不同。但启动噪声实现、主 EKF 实例历史和记录负载均不构成配对控制，只有一个新样本，**不能证明延长悬停必然带来上述改进，更不能比较成功率**。当前证据支持估计偏差与真实跟踪误差并存，不能把全部 X 欠量归到估计或控制器。

## 6. 两条输入一致性线索

第一条是 GPS 时序。模型 GPS 标称更新率为 5 Hz，但新旧 `vehicle_gps_position` 的消息间隔及 GPS UTC 间隔中位数均为 **0.4 s，约 2.5 Hz**；新 `sensor_gps` 也支持此结果。源码中传感器回调之外还存在 `>` 周期门控，可能与传感器触发叠加，值得核对实际采样/交付链路。模型 GPS 延迟 0.12 s，EKF 配置 GPS delay 0.11 s。这里确认了有效速率差异，尚未证明它造成 Roll/Vy 偏差，不应直接改变 GPS 噪声或 delay。

第二条是磁场模型一致性，见 [MAGNETIC_INPUT_AUDIT.json](MAGNETIC_INPUT_AUDIT.json)。本机 Gazebo 查表与 PX4/ECL 查表在当前坐标的读数不同：

| 来源 | 磁偏角 ° | 磁倾角 ° | 强度 gauss |
|---|---:|---:|---:|
| Gazebo 源表 | 2.563678 | 63.252301 | 0.480739 |
| PX4/ECL 源表 | 2.888290 | 63.099307 | 0.480780 |

磁偏角差 **0.324612°**。后期悬停原始磁传感器 0 经真值姿态转回 NED，磁偏角均值 **2.569056°**；经估计姿态转回为 **2.902944°**。单样本标准差约 1.05°，不是逐样本无噪声测量。sensor_mag0 与选中 EKF 的磁设备 ID 均为 197388。测量均值支持模型差异真实进入估计输入，而不仅是查阅了两份无关文件。

这支持继续研究**姿态估计输入的一致性**；磁偏角差不能解释全部约 0.9° Yaw 偏差，更不能单独定量解释 Roll/Vy：倾斜补偿、噪声、偏置估计和融合路径仍需核对。当前源文件取证不是对历史全部插件编译来源的证明，本轮没有修改模型或传感器。

## 7. 对五个问题的直接回答

1. **Y 漂移是否在动态前存在？** 是；观察起点 +8.09 cm、早期窗口均值 +12.48 cm，均为全精度真实位置。
2. **Roll/Vy 偏差是否悬停时已形成？** 是；早期均值 +0.507°、−0.0778 m/s，且该窗口含一次主 EKF 切换。
3. **延长悬停后是否减小？** 同次试验中 Roll/Vy 的部分幅值减小，但 Roll 随后反向，Pitch/Yaw 和 Z 误差仍明显；单次试验不足以证明因果或整体收敛。
4. **是否主要在动态加速时出现？** 否，动态前已有明显偏差；动态加速时 Roll/Vy 偏差均值约 −0.241°、+0.01454 m/s，幅值和符号均与早期不同。动态影响存在，不能解释全部现象。
5. **继续查 GPS 还是姿态输入？** 两者都有线索；当前优先开展已发现磁场参考模型差异的单因素验证，并保留 GPS 有效速率/时间戳审计作为独立问题。暂不调 PX4 控制器。

## 8. 尚未执行的最小后续验证

建议确认后只进行 **1 项磁场参考模型一致性对照**：在独立的 Gazebo 插件/模型构建中，仅将生成磁场所用参考表与当前 PX4/ECL 参考模型一致；保持磁噪声、IMU/GPS、PX4 参数、严格门限、30 s 观察、100 Hz、水平 FF、同一 1.5 m/s C5 不变。先离线验证表值/坐标，再按本轮预先定义窗口检查 Yaw/Roll/Pitch、Vy 和三轴真实误差；记录全部实例切换，出现切换需明确其混杂影响。该构建还未实施，**本轮没有第二次飞行**。

单次对照仍不能精确评估随机噪声因果效应；若结果不支持假设或不确定，应停止扩展、汇报证据，再决定是否需要配对噪声实现或单独 GPS 门控实验。不要把 GPS 速率、噪声、磁场、控制器一起改动。具体未执行方案见 [NEXT_MINIMAL_EXPERIMENT.json](NEXT_MINIMAL_EXPERIMENT.json)。

进入真实实验前至少需要：估计与独立真值在悬停和高速接近时的三轴一致性达到明确实验精度；解释本次 Z 误差和残留 X 欠量；建立稳定且可复现的姿态/速度偏差证据与时间同步界限；对实际定位、机体、推力和实验空间另行测量验证。本次 SITL 结果不提供真机能力或挂接性能声明。

## 9. 复现与文件索引

从仓库根目录执行。使用 `/usr/bin/python3` 的 ROS Noetic/pyulog 环境。以下飞行命令仅用于本机经过 manifest 核实的 PX4 v1.12 SITL；不要复用已完成目录。

```bash
source /opt/ros/noetic/setup.bash
VALIDATION=quadcopter_hook_onedof/trajectories/continuity_revision/px4_estimator_validation_20261015
RUN_ROOT=/tmp/px4_estimator_validation_reproduction_01

# 只检查参考，不发飞控命令
/usr/bin/python3 -m quadcopter_hook_onedof.sitl.player \
  --validate-only --config "$VALIDATION/extended_hover_config.json" \
  --rate 100 --output "$RUN_ROOT/offline_validation"

# 终端 1：本机独立 SITL，端口须空闲；试验结束并解除武装后 Ctrl-C
/usr/bin/python3 -m quadcopter_hook_onedof.sitl.launch_sitl \
  --output "$RUN_ROOT/sitl_instance" --logger-topics "$VALIDATION/logger_topics.txt"

# 终端 2：同样设置上述变量和 ROS 环境；只运行这一次
/usr/bin/python3 -m quadcopter_hook_onedof.sitl.run_estimator_validation \
  --sitl-manifest "$RUN_ROOT/sitl_instance/sitl_manifest.json" \
  --config "$VALIDATION/extended_hover_config.json" --output "$RUN_ROOT/flight"
```

历史数据只读重分析（新输出目录；不会再次飞行）：

```bash
/usr/bin/python3 -m quadcopter_hook_onedof.sitl.estimator_validation_analysis \
  "$VALIDATION" --analysis-output /tmp/px4_estimator_reanalysis_01
```

本轮测试汇总：[test_results.json](test_results.json)，**78 项通过、0 failures/errors**。其中新增 6 项覆盖私有 logger 不写共享 etc、拒绝危险 symlink、ENU/FLU→NED/FRD、逐样本原点和未知原点、真值通路隔离、额外观察不改变 C5 p/v/a/j 与 1.5 m/s 目标。离线磁输入审计另外完成真实日志集成运行；不把它计为新增单元测试。

最终复核也为 78 项通过，见 [final_test_results.json](final_test_results.json)。可在独立目录复跑同一范围：

```bash
PYTHONPATH="$PWD" /home/sx/anaconda3/envs/hook_env/bin/python \
  "$VALIDATION/run_validation_tests.py" --output /tmp/px4_estimator_tests_01
```

- [analysis_final/estimator_validation.json](analysis_final/estimator_validation.json)：最终权威数值，含全部窗口、三轴统计、实例切换、时钟、质量、话题覆盖。
- [analysis_final/aligned_observation_and_flight.csv](analysis_final/aligned_observation_and_flight.csv)：统一物理时间、观察/C5 相对时间、三轴参考/估计/真值及内部目标。
- `analysis_final/native_px4/`：原始 HRT 字段和全部相关 EKF 实例；`gazebo_native_common_origin.csv`：全精度真值。
- `flight/flight.bag`、`flight/gazebo_truth.csv`、`flight/playback.csv`、`flight/execution_status.json`：原始数据及完整状态。
- `sitl_instance/rootfs/log/2026-10-15/07_26_18.ulg`：原始 ULog；`implementation_at_run/`：实际执行时源码/配置/CSV 快照。
- `analysis/` 是保留的初次中间分析；精确虚拟时刻插值等修正位于 `analysis_final/`，本文只引用后者。
- `implementation_before/`、`implementation_changes.patch`、`source_sha256.json`、`DATA_AUDIT.json` 和 `outputs.sha256.json`：修改前快照、差异及可追溯校验。原历史结果和规划器/控制器保护清单共 263 个文件，逐项验证未变化。
