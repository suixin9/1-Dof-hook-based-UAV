# 基于模拟动捕定位的 PX4 SITL 预接触轨迹跟踪验证

已完成模拟动捕位姿链路、未解锁接口验证，以及 **4 次无接触 C5 闭环飞行**：理想源、仅降低测量更新率、仅增加延迟、仅增加测量噪声。四次均正常减速、AUTO.LAND、解除武装，本轮全部 SITL 实例已停止。

主要结论：**外部位姿明显改善了估计位置、Yaw 和真实 Y/Z 跟踪，但没有解决 X 动态欠量。** 理想工况预接触估计位置三维 RMSE 从 GPS 基线约 0.10682 m 降至 0.01220 m；虚拟点真实三维误差仅从 0.23094 m 降至 0.21780 m（下降约 5.69%），剩余几乎全部是 X 欠量。不能据此宣称整体高速跟踪问题已解决或达到真机部署精度。

本阶段**仅验证 PX4 SITL 外部定位链路及闭环跟踪**。输入由 Gazebo 生成，不是真实动捕测量；未连接实物、未加入 Hook/接触、未验证实物动捕精度或挂接性能。

## 1. 实验范围与保留项

- PX4 v1.12.0、Gazebo Classic 11.15.1、ROS Noetic、MAVROS 1.20.1；本机独立 iris 空场 SITL。
- C5、固定 10 mm Margin、原始参考 CSV、1.5 m/s 目标、动力学模型、控制增益和全部原 GPS/IMU/磁噪声保持不变。没有继续优化 GPS 或磁场。
- 原播放器的位置+速度+水平加速度前馈、约 100 Hz 更新、30 s 额外观察、严格初始化、连续减速、终端保持、自动降落全部保留。
- 所有新增代码在 `sim_mocap/`，配置、日志、数据和本报告均位于本独立目录。原共享 `sitl/`、规划器、控制器、历史结果未改写。
- 独立播放器只调整 import 路径和观察状态的说明文字，控制 AST 与已验证播放器一致，由单元测试核对。

原 CSV SHA256 为 `803c454f598e392d046fe221ad398164f9e7e058b7df6a781c34633fef81930d`。虚拟时刻保持 C5=3.67 s，质心参考 p=`[2,0,1.138] m`、v=`[1.5,0,0] m/s`；其后沿原连续减速方案，不在虚拟点停车。

正式 GPS 基线是 `px4_estimator_validation_20261015` 的 30 s 观察试验：它使用与本轮相同的原始 Gazebo 插件/模型。没有把另一个改变了磁场插件的试验混入定位单因素比较。磁场一致化 GPS 试验约 0.22990 m 的虚拟点三维误差可作历史背景，不能作为相同模型的配对基线。每格只有一次独立启动，不是噪声配对或统计显著性研究。

## 2. 外部定位接口与实际融合范围

采用链路：

```text
Gazebo GetModelState(iris, world)
  → 独立模拟动捕采样、刚体坐标变换、可选测量噪声/投递延迟
  → ROS /mavros/vision_pose/pose_cov
  → MAVROS VISION_POSITION_ESTIMATE
  → PX4 vehicle_visual_odometry
  → EKF2
  → PX4 位置/姿态控制器
```

另一个独立 Gazebo 服务读取器记录真值用于离线评价；播放器读取的是 **PX4 估计状态**，不直接使用这个评价真值，不发布或覆盖 PX4 估计位置/姿态。两个软件支路来自同一仿真物理世界，并不构成两套真实独立传感器。

选择 vision_pose 通道有版本依据：PX4 v1.12 EKF2 订阅 `vehicle_visual_odometry`，不能仅因 MAVROS 有 `mocap` 命名通道就假设 `ATT_POS_MOCAP` 会被 EKF2 使用。[PX4 v1.12 官方接口说明](https://docs.px4.io/v1.12/en/ros/external_position_estimation)、[MAVROS 1.20.1 插件源码](https://raw.githubusercontent.com/mavlink/mavros/1.20.1/mavros_extras/src/plugins/vision_pose_estimate.cpp) 与本机 receiver/EKF2 源码已交叉核对；本轮还用实际 ULog 验证了接收内容。

本轮只在**私有 SITL rootfs 启动参数**中改变三项：

| 参数 | GPS 基线 → 外部位姿 | 原因 |
|---|---:|---|
| EKF2_AID_MASK | 1 → 24 | 启用 EV 位置及 Yaw，停止 GPS 融合 |
| EKF2_HGT_MODE | 0 → 3 | 使用外部位姿高度 |
| EKF2_EV_DELAY | 175 → 0 ms | 源时间戳已记录采样时刻，不再施加旧的 175 ms 假设延迟 |

四个 EV 工况的参数完全相同。655 项已记录参数中，与 GPS 基线的差异仅为这三项；MC_/MPC_ 增益及已有 EKF 噪声参数均未修改。`EKF2_EVP_NOISE≈0.1 m`、`EKF2_EVA_NOISE≈0.05 rad` 的原下限仍存在，因此“理想测量源”不等于“理想 EKF 输出”。

**实际融合的是外部 XYZ 位置/高度和 Yaw。** 完整四元数已送入 PX4，但该版本这条路径不直接融合外部 Roll/Pitch；它们仍由惯性估计产生。没有伪称所有外部姿态分量均已融合，也没有注入外部速度。四次整个 C5 窗口选中实例的 EV position/Yaw/height 标志占比均为 100%，GPS、磁航向、三轴磁融合均为 0。

## 3. 坐标、参考原点和时间

Gazebo 真值为 world ENU、机体 FLU→world ENU 四元数，读取 iris 根模型位姿；MAVROS 输入保持 ENU/FLU。MAVROS 完成 ENU→NED 和 FLU→FRD，PX4 内部四元数表示 FRD→NED；分析也统一到这套姿态约定。

动捕 map 与 Gazebo world 没有额外旋转，固定平移为：

```text
p_map_ENU = p_world_ENU + [0.0075268399, 0, -0.1226501465] m
```

该平移取自已记录的 GPS 基线原点映射并在飞行前固定，使比较的物理参考位置一致；不是从每次启动首点估计或消除误差。GPS 重分析使用逐样本原点的逆/正投影；EV 分析直接用已验证的本地 ENU map，不依赖可能无效的 geographic ref_lat/lon。位置误差均相对原参考，不扣除启动偏差。

桥接器保留 Gazebo 服务端采样 Header 时间戳；延迟工况只延后投递，不用发送时刻重标记旧数据。CSV 同时保存采样、请求/返回、投递 ROS 仿真时间及 monotonic 时间。Gazebo 服务头仍存在物理子步/回调界限，不能宣称零采集延迟。

启动期发现并修复了时间链问题：首次未解锁试验虽然融合成功，但 MAVROS 受初始墙钟→仿真时钟切换影响，PX4 尚未完成时间同步，`timestamp_sample` 退回接收时刻。该记录保存在 `runs/interface_unconverged_time_01/`，未飞行。现在先等 `/clock`，再要求 MAVROS 偏移稳定，并等待 PX4 的冷启动 HRT≥65 s；依据是该版 TIMESYNC 收敛窗口 500 个有效样本和 10 Hz 链路，之后再核对原始接收日志，不能仅等待固定秒数就宣称同步正确。

飞行分析通过外发/接收 p/v 的身份匹配确定每次时钟映射，再由 timesync 交叉核对，未用跟踪误差拟合时间平移：

| 工况 | ROS_sim−HRT s | 输入身份匹配数 | EV 采样时间最大核对误差 |
|---|---:|---:|---:|
| GPS | 0.384 | 823 | 不适用 |
| 理想 EV | 0.360 | 821 | 1.494 ms |
| 仅 50 Hz | 0.192 | 820 | 1.769 ms |
| 仅 30 ms 延迟 | 0.392 | 820 | 1.477 ms |
| 仅噪声 | 0.392 | 821 | 0.692 ms |

零延迟工况的 PX4 接收−采样时间中位数约 −0.7 至 −1.7 ms，这是残余时钟估计误差范围，不是使用未来真值。30 ms 工况的桥接投递年龄中位数为 32 ms（4 ms 物理步量化），PX4 内部年龄中位数约 **30.567 ms**，证实采样时间被保留而非回退为接收时间。

## 4. 未解锁接口阶段

成功的 `runs/interface_check/` 全程未武装、未启动播放器、bag 中 Offboard raw setpoint 为 0。连续有效融合超过 5.30 s；529 条接收样本核对结果：

- 坐标转换后的位置最大差约 9.45e−10 m。
- 完整四元数转换最大角差约 8.83e−6°。
- 采样时间最大差约 0.658 ms，ULog 0 dropout。
- 外部位置、高度、Yaw 融合有效，GPS 与磁融合关闭。

结果见 [INTERFACE_VALIDATION.json](runs/interface_check/interface_analysis/INTERFACE_VALIDATION.json)。这是“无解锁接口验证”的 SITL 对应，不是实物无桨作业流程验证。

另保留了首轮 ROS Python 路径启动失败、过早检查首条姿态及进程清理/端口检查失败的记录；它们均发生在任何飞行前。后续增加了首消息等待、独立启动器进程组和只关闭本 manifest 实例的清理流程。四次实际飞行没有失败重试或参数搜索。一个四元数角差中间分析的 float32 精度误报也已修正并保留中间目录，由新增数值回归测试覆盖。

## 5. 四个固定测量工况

| 工况 | C5 期间实测源频率 | 附加投递延迟 | 注入位置噪声 | 注入姿态噪声 |
|---|---:|---:|---:|---:|
| 理想 | 100 Hz | 0 | 0 | 0 |
| 更新率 | 50 Hz | 0 | 0 | 0 |
| 延迟 | 100 Hz | 30 ms | 0 | 0 |
| 噪声 | 100 Hz | 0 | 每轴 σ=2 mm | 各旋转向量分量 σ=0.1° |

噪声固定 seed=20261015；这些是合成诊断数值，**不是测量所得的真实动捕能力**。位置与姿态协方差声明固定为每轴 5 mm、0.2°，但 EKF 原噪声下限更大。噪声工况实测注入位置标准差约 `[2.011,2.003,2.011] mm`。传感器自身的 GPS/IMU/磁噪声均未改。

每个工况使用独立冷启动，均保留相同 30 s 额外观察和 2 s 严格稳态确认；稳态门限仍为估计位置模长≤0.04 m、速度≤0.05 m/s。EV 观察结束后等待约 2.01–2.03 s 即通过；GPS 基线为 14.91 s。不能因此假设实际初态、EKF 内部历史或噪声实现相同。

四次 EV 均维持实例 0，C5 内无主实例切换；GPS 基线有 0→4→2→1 的历史、C5 用实例 1。该差异属于比较的混杂因素，不能将独立启动的全部变化精确归因于定位源或比较统计显著性。

## 6. 真实运动与估计误差

虚拟时刻误差使用 native 数据直接插值，定义为状态−原参考；虚拟时刻不代表实际接触。

| 工况 | 真实 X m | 真实 Y m | 真实 Z m | 真实三维位置误差 m | 真实三维速度误差 m/s |
|---|---:|---:|---:|---:|---:|
| GPS | −0.14297 | −0.01463 | +0.18077 | 0.23094 | 0.01817 |
| 理想 EV | −0.21775 | −0.00438 | +0.00037 | 0.21780 | 0.03992 |
| 仅 50 Hz | −0.22056 | −0.00465 | +0.00017 | 0.22061 | 0.04092 |
| 仅 30 ms 延迟 | −0.22052 | −0.00338 | +0.00063 | 0.22054 | 0.04587 |
| 仅噪声 | −0.23186 | −0.00459 | +0.00175 | 0.23191 | 0.05591 |

理想 EV 的真实终端速度约 `[1.47721,0.01897,-0.02673] m/s`，参考仍为 `[1.5,0,0] m/s`。终端速度接近参考不代表此前累计的位置欠量已经消失。

| 工况 | 预接触真实位置 RMSE m | 完整 C5 真实位置 RMSE m | 全 Offboard 飞行位置 RMSE m | 预接触估计位置偏差 RMSE m | 估计速度偏差 RMSE m/s |
|---|---:|---:|---:|---:|---:|
| GPS | 0.16581 | 0.17478 | 0.20338 | 0.10682 | 0.08941 |
| 理想 EV | 0.11321 | 0.11652 | 0.21916 | 0.01220 | 0.01961 |
| 仅 50 Hz | 0.11373 | 0.11820 | 0.21871 | 0.01205 | 0.01937 |
| 仅 30 ms 延迟 | 0.11169 | 0.11833 | 0.21913 | 0.01064 | 0.01944 |
| 仅噪声 | 0.11551 | 0.12663 | 0.22001 | 0.00924 | 0.01960 |

口径：预接触=C5 0–3.67 s；完整 C5 包括接近、连续减速及终端保持，至 7.37 s；全 Offboard 额外包含起飞、观察和严格初始化，保留全部早期误差。自主降落由另一目标控制，不拿旧 C5 终点当作其参考计算误差。各源按明确物理时间重采样到 100 Hz，端点指标用 native 源直接插值。

**全 Offboard 指标并未改善。** 不同初始化等待时长改变了全程阶段权重，起飞阶段也有真实跟踪滞后；不能只展示更好的预接触/完整 C5 指标，也不能把这个时长不同的汇总直接当作公平控制器排名。噪声格的估计 RMSE 更小同样不能推导“加噪声反而更好”。

理想 EV 的预接触平均 Roll/Pitch/Yaw 估计偏差约 `[+0.3564,-0.3520,-0.0117]°`；Yaw RMS 从 GPS 0.9236° 降至 0.0243°，但 Roll/Pitch 偏差仍在，符合只融合外部 Yaw 的实现。估计 Vy 平均偏差从 GPS +0.01461 降至约 −0.00400 m/s。Y 的 `Δp−∫vdt` 残差从约 −0.04769 m 变为 +0.01292 m，独立真值残差均约 0.00004 m；估计 p/v 的融合修正仍不等价于严格积分关系。

## 7. 剩余 X 欠量形成与控制链

首先保留初始误差，而不是平移曲线：

| X 误差分解 | GPS | 理想 EV |
|---|---:|---:|
| C5 起点真实误差 m | +0.05264 | −0.01029 |
| 虚拟点真实误差 m | −0.14297 | −0.21775 |
| 动态阶段新增误差 m | −0.19562 | −0.20746 |
| 虚拟点 X 估计−真值 m | −0.06165 | −0.00984 |

两者在动态阶段都新增约 0.20 m 欠量。EV 终点 X 比 GPS 更负的约 7.48 cm 中，约 6.29 cm 已表现为起点差异；不能简单认定 EV 让控制动态变差，也不能扣除起点后再把结果称为正式跟踪误差。

在理想 EV 虚拟点附近：ROS 原输入 vx=1.5 m/s；PX4 内部速度目标约 1.709 m/s；估计 vx≈1.487、真实 vx≈1.477 m/s。位置反馈已经提高速度目标，不支持“只发布了 ROS 消息、PX4 没收到前馈”的解释。PX4 内部 ax 目标约 0.63 m/s²，但真实净加速度更小，需继续沿执行器和动力学分析。

### 7.1 原模型阻力的离线核对

未改模型，只读取当前 iris/GPS SDF 和 motor/mavlink/simulator 源码：模型总质量 1.55 kg，四旋翼 `motorConstant=5.84e−6`、`rotorDragCoefficient=0.000175`，电机上升/下降时间常数 0.0125/0.025 s。插件明确施加 `F_drag = −|omega| * coefficient * v_perpendicular`。

从实际记录的 PWM，经原 simulator 的 1000–2000→0–1、Gazebo 的 scaling=1000/armed idle=100 映射，按原电机时间常数重建转速，再用真实姿态/速度计算模型力。**转速与力是重建值，不是独立实测值**；还近似用了共同旋翼轴和根模型线速度。

理想 EV 接触前最后 0.1 s：

| X 方向量 | m/s² |
|---|---:|
| PX4 内部加速度目标均值 | +0.64065 |
| 原模型重建推力加速度 | +0.63651 |
| 原模型重建旋翼阻力加速度 | −0.53537 |
| 重建净加速度 | +0.10114 |
| 独立真值速度增量 / 0.1 s | +0.09615 |

完整 C5 模型净加速度与真值速度差分的 X RMSE 约 0.00527 m/s²。这个闭合结果支持**阻力与当前加速度前馈/速度环响应的不匹配，是剩余 X 动态欠量的重要机制**，不是只能继续调定位。参考加速度是运动学净加速度；实际推力还要克服速度相关阻力。现有位置/速度反馈逐步补偿，但短暂高速接近已累计位置欠量。

证据不等于独立力传感器定责：电机转速、各旋翼 link force 未直接记录，瞬态姿态响应也存在；理想 EV 预接触真实 Pitch 对目标的 RMS 误差约 0.784°。不能把全部欠量归为某个 PID 参数，也不能据此直接部署未验证的阻力补偿。

见 [X_DYNAMICS_AUDIT.json](runs/ideal/dynamics_audit/X_DYNAMICS_AUDIT.json)、[force_balance.csv](runs/ideal/dynamics_audit/force_balance.csv)。下一步宜先记录/核对实际仿真转速、link force 和已识别的阻力关系，再单独设计现有控制链的前馈一致性对照；本轮没有增加新的控制器、阻力补偿、调增益或改 C5 时间。

## 8. 推力、姿态约束与安全退出

四次控制发布频率约 99.994–100.004 Hz，最大间隔约 10.27–10.52 ms。ULog 均为 0 dropout。四次都无中止，原样执行连续减速、终端保持、AUTO.LAND 并记录 armed_at_exit=false。

理想工况最大归一化推力目标约 0.770，配置 MPC_THR_MAX=1.0；最大真实倾角约 8.22°，配置上限 45°，触及上述上限的采样比例均为 0。其余工况最大 collective 约 0.768–0.770、倾角约 8.08–8.25°。Mixer saturation_status=1 只表示状态有效，实际饱和位未置位，不支持“最大推力/倾角限制是主要瓶颈”的说法。归一化指令不是实物推力能力。

连接、Offboard/解锁确认、定位有效性与超时、通信/发布间隔、速度/加速度/空间限制、跟踪误差中止、轨迹超时及异常 LAND 路径保持原样。额外监测外部位姿桥接心跳和选中 EKF 的 EV 融合状态；丢失会中断播放器并走原降落路径。没有通过取消健康检测保持飞行。此次没有主动注入丢帧/遮挡，因此不宣称已实飞验证所有失效保护分支。

## 9. 当前代码与飞行版本的区别

四次飞行 C5 段的原生采样间隔已逐条核对：100 Hz 格为 8/12 ms 交替（250 Hz 物理步），50 Hz 格为固定 20 ms，平均频率准确。

审计同时发现，运行时版本的浮点时隙计算在更早的静态阶段会偶尔多采一个点，使整份记录平均值约为 102.1/52.36 Hz。没有把这个整段均值伪称成精确的 100/50 Hz，也没有删掉样本。交付代码已改用整数纳秒时隙，两项回归测试在 250 Hz 物理时钟上验证目标频率；该定时器修正**未再进行闭环飞行**。本报告所有飞行指标来自已保存的运行时版本，C5 段频率核对不受影响；后续若评价修正版本全程行为，仍应重新验证。

精确飞行代码见各格 `data/implementation_at_run/`。现行 `sim_mocap/` 与运行快照分别哈希取证，不把事后诊断/时隙修正伪装成飞行前代码。

## 10. 图表与数据索引

正式配对汇总使用 `comparison_checked/`；较早的 `comparison/` 保留。所有横轴按实际记录的 C5 epoch 显示，无优化时间平移。

![三轴真实跟踪误差](comparison_checked/physical_tracking_errors.png)

![三轴估计偏差](comparison_checked/estimation_bias.png)

![GPS 与理想外部位姿控制链](comparison_checked/gps_vs_ideal_control_chain.png)

![理想工况完整起飞、观察及 C5 位置/速度](runs/ideal/analysis/full_xyz.png)

![原模型力平衡诊断](runs/ideal/dynamics_audit/model_force_balance.png)

- [comparison_checked/summary.csv](comparison_checked/summary.csv)、[comparison_checked/comparison.json](comparison_checked/comparison.json)：全部指标、工况配置、实际更新率、时钟、实例、姿态、约束和 X 误差分解。
- 各格 `runs/<case>/analysis/`：`report.json`、`aligned.csv`、`full_xyz.png`、`estimator_bias.png`、`control_chain.png`、原生 `native_px4/*.csv`、参数与时钟匹配。
- 各格 `data/flight.bag`、`gazebo_truth.csv`、`bridge/measurements.csv`：原始独立真值、输入消息、双时钟和实际测量；`execution_status.json`、`fusion_monitor.json`、`preflight_validation.json`：初始化和安全记录。
- 各格 `sitl_instance/rootfs/log/.../*.ulg`：原 ULog；`gps_baseline_analysis/` 是本轮写入新目录的 GPS 基线重分析。
- [PROTOCOL_EXECUTION.json](PROTOCOL_EXECUTION.json)：四次实际飞行正常完成；`source_evidence/` 保存本机主源文件、版本、接口来源及哈希。
- [TEST_RESULTS.json](TEST_RESULTS.json)：原有 83 项及新增 11 项，共 **94 项通过**。新增覆盖测量配置、原点、噪声复现、真值通路权限、控制 AST 一致性、四元数小角误差、整数采样时隙。
- `DATA_AUDIT.json`、`PROCESS_AUDIT.json`、`protected_inputs.sha256.json`、`source_sha256.json`、`outputs.sha256.json`：历史保护、实际主机进程检查及源码/输出取证。

## 11. 可复现命令

从仓库根目录开始，使用新目录；原历史不能覆盖。保留 ROS 自带 PYTHONPATH，避免丢失 rosmaster/rospy 路径。

```bash
source /opt/ros/noetic/setup.bash
MOCAP_ROOT="$PWD/quadcopter_hook_onedof/trajectories/continuity_revision/px4_mocap_validation_20261015"
REPRO="$PWD/quadcopter_hook_onedof/trajectories/continuity_revision/px4_mocap_reproduction_01"
mkdir "$REPRO"
cp -a "$MOCAP_ROOT/sim_mocap" "$MOCAP_ROOT/configs" "$REPRO/"
cp "$MOCAP_ROOT/player_config.json" "$MOCAP_ROOT/logger_topics.txt" \
   "$MOCAP_ROOT/fusion_parameters.json" "$MOCAP_ROOT/PROTOCOL_BEFORE_FLIGHT.json" "$REPRO/"
export PYTHONPATH="$REPRO:$PWD:$PYTHONPATH"

# 如需严格使用本报告的飞行桥接器版本，先执行这一行；否则为已修正时隙的新版本
cp "$MOCAP_ROOT/runs/ideal/data/implementation_at_run/bridge.py" "$REPRO/sim_mocap/bridge.py"

# 终端 A：仅启动独立 localhost SITL
/usr/bin/python3 -m sim_mocap.launcher \
  --output "$REPRO/runs/interface_check/sitl_instance" \
  --logger-topics "$REPRO/logger_topics.txt" --fusion-parameters "$REPRO/fusion_parameters.json"

# 终端 B：同样设置 ROS 环境、REPRO、PYTHONPATH；仅未解锁接口检查
/usr/bin/python3 -m sim_mocap.session \
  --sitl-manifest "$REPRO/runs/interface_check/sitl_instance/sitl_manifest.json" \
  --measurement-config "$REPRO/configs/ideal.json" --player-config "$REPRO/player_config.json" \
  --output "$REPRO/runs/interface_check/data" --interface-only
/usr/bin/python3 -m sim_mocap.stop \
  --sitl-manifest "$REPRO/runs/interface_check/sitl_instance/sitl_manifest.json" \
  --data "$REPRO/runs/interface_check/data"
/usr/bin/python3 -m sim_mocap.analysis interface "$REPRO/runs/interface_check"

# 只有上述未解锁内部接收、时间及融合检查通过，才允许以下四次有界 SITL 试验
/usr/bin/python3 -m sim_mocap.run_protocol --variants ideal rate_50hz delay_30ms noise_only

# 全部实例停止后离线分析；数据只写新目录
for CASE in ideal rate_50hz delay_30ms noise_only
do
  /usr/bin/python3 -m sim_mocap.analysis flight "$REPRO/runs/$CASE"
done
/usr/bin/python3 -m sim_mocap.analysis gps \
  "$PWD/quadcopter_hook_onedof/trajectories/continuity_revision/px4_estimator_validation_20261015" \
  --output "$REPRO/gps_baseline_analysis"
/usr/bin/python3 -m sim_mocap.compare "$REPRO" --output "$REPRO/comparison_checked"
/usr/bin/python3 -m sim_mocap.x_dynamics "$REPRO/runs/ideal"
```

session 自动录制所需 ROS bag，也可在未解锁查看 `/mavros/vision_pose/pose_cov`、`/mavros/local_position/pose` 和 timesync；最终融合结论以保存的 uORB/ULog 为准，不以 ROS 发布数量替代。所有飞行入口要求本地 manifest、进程启动标识、可执行文件、rootfs 与 UDP 端口所有者匹配；不提供串口或远程真机模式。

测试（无需飞行）：

```bash
PYTHONPATH="$MOCAP_ROOT:$PWD" /home/sx/anaconda3/envs/hook_env/bin/python \
  -m unittest sim_mocap.tests -v
PYTHONPATH="$PWD" /home/sx/anaconda3/envs/hook_env/bin/python \
  quadcopter_hook_onedof/trajectories/continuity_revision/px4_magnetic_validation_20261015/run_validation_tests.py \
  --output /tmp/px4_mocap_existing_tests_01
```

## 12. 进入真实实验前仍缺少什么

需要实测动捕外参/质心与 marker 的杆臂、源时间基准、延迟分布、更新率、协方差、遮挡和丢帧；在实际 PX4 v1.15 上重新做未解锁接口/坐标/融合及故障退出验证。这里的 v1.12 理想源结果不代表真实动捕精度。

还需在保持 1.5 m/s 与原 C5 的前提下，完成剩余 X 控制/动力学前馈一致性的独立验证，并为三轴误差设定经实验空间和实际机体能力支持的准入门限。Roll/Pitch 惯性估计残差、真实推力能力、安全空间与实物接触动力学均未被本轮替代验证。当前证据支持继续使用外部定位链路开展 SITL 研究，**不支持直接进入实物高速挂接**。
