# PX4高速C5预接触跟踪误差诊断与最小修正

原约0.5m虚拟点误差主要由X加速阶段的闭环动态滞后积累，**不是初始X偏差或已证实的坐标/时间映射错误**。严格初始化必要，但单独使用不能解决X滞后。随后仅增加水平加速度前馈的单次SITL对照减小了滞后与制动超调，仍不足以支持精确挂接或真机部署。

顺序是：读取原bag/ULog/源码→冻结`BASELINE_FINDINGS.md`→仅初始化对照→检查其结果→冻结`HORIZONTAL_FF_PROTOCOL.md`→水平FF对照。没有调PX4增益，没有改原始C5/CSV，没有降速，没有更改制动形状或增加接触点停车。

## 结果与完整统计口径

| 工况 | 位置RMSE m | 速度RMSE m/s | 虚拟点位置误差模长 m | 虚拟点X误差 m | 停止后X超调 m |
|---|---:|---:|---:|---:|---:|
| 原始P+V | 0.285536 | 0.252450 | 0.498394 | -0.483140 | 0.755340 |
| 仅严格初始化P+V | 0.311157 | 0.256282 | 0.623919 | -0.619783 | 0.593494 |
| 严格初始化+水平加速度FF | 0.147268 | 0.134475 | 0.270347 | -0.251729 | 0.128035 |


全部统计保留C5起始0～3.67s数据，不扣除初始误差、不移动实际遥测以最小化误差、不截取“已跟上”的片段。减速/终端保持另统计于各`diagnosis.json`的total字段。虚拟点按参考自身时间插值到实际发布ROS时刻，并对估计状态作时间插值；不是实际接触时刻。100Hz三次分别约100.000536/99.999439/99.999434Hz。

| 工况 | 启动位置误差XYZ m | 启动速度误差XYZ m/s | 虚拟点位置误差XYZ m | 虚拟点速度误差XYZ m/s |
|---|---|---|---|---|
| 原始 | [-0.004780, -0.020436, -0.146184] | [-0.001577, +0.035415, +0.082581] | [-0.483140, +0.017522, +0.121100] | [+0.197447, +0.004316, +0.115652] |
| 严格初始化 | [+0.025108, -0.022367, +0.002241] | [-0.005301, +0.015893, -0.001885] | [-0.619783, +0.050848, +0.050582] | [+0.132179, -0.031141, -0.050849] |
| 水平FF | [+0.022624, +0.030996, -0.006762] | [-0.015839, -0.024511, +0.007772] | [-0.251729, +0.098199, -0.008795] | [-0.017565, -0.089607, +0.008421] |


| 工况 | 位置RMSE XYZ m | 速度RMSE XYZ m/s | 位置最大绝对误差XYZ m |
|---|---|---|---|
| 原始 | [+0.269613, +0.011768, +0.093280] | [+0.215401, +0.024368, +0.129381] | [+0.516695, +0.021760, +0.184475] |
| 严格初始化 | [+0.306626, +0.030394, +0.043308] | [+0.244311, +0.018877, +0.075077] | [+0.625130, +0.050731, +0.053617] |
| 水平FF | [+0.122600, +0.079947, +0.016292] | [+0.093801, +0.063335, +0.072619] | [+0.251500, +0.103251, +0.051765] |


![三次全部轴误差](comparison_errors.png)

两次复验均completed=true、AUTO.LAND、armed_at_exit=false。一次额外的25秒初始化尝试未通过稳态门，**没有开始C5**；不能算成成功的跟踪复验，见后文。所有新增数据独立保存，原实验和1102份历史输入逐文件SHA检查不变。

## 原误差从何时增长，如何区分初始化与动态过程

原启动p误差[-.004780,-.020436,-.146184]m，v误差[-.001577,+.035415,+.082581]m/s，位置范数约0.148m刚进入原0.15m门限，明显尚未收敛。X初值仅−4.8mm，不可能解释后续−.483m；Z初始−.146m则直接影响早段高度统计。原Y误差维持厘米量级；Z随初始爬升滞后、后段上升超调变号，见完整三轴曲线。

C5在1s进入X接近加速，X误差超过5/10/20/40cm分别在1.770/2.010/2.300/2.770s。2.51s速度误差最低−.434m/s；到3.35s速度误差才转正，虚拟点仍欠位置−.483m，但实际vx已1.697m/s。参考X加速度峰1.070m/s²在2.34s，内部X加速度目标峰约1.673m/s²在2.97s；这个峰时刻差是动态响应证据，不用于事后时间校准。

关系`e_p(t)=e_p(0)+积分(e_v) + 估计修正/采样残差`：原0～最后预接触样本X速度误差积分−.476262m，位置误差变化约−.477236m，残差−.000973m。这说明主要X位置欠量是此前速度欠量积累。Y/Z同类残差−.043066/−.025961m不能忽略；EKF位置校正和积分数值误差使它们不等于纯运动积分。初始化复验X误差仍−.620m且预接触无主滤波器切换，进一步否定“全由初始高度或EKF切换造成”的解释。

## 外部参考到PX4内部的逐层核对

| 层次 | 实际证据与解释 |
|---|---|
| CSV/ROS规划参考 | 质心p/v/a，固定同一C5文件SHA803c454f598e392d046fe221ad398164f9e7e058b7df6a781c34633fef81930d；终端vx=1.5m/s |
| MAVROS送出 | `/hook_tip/reference`与`/mavros/setpoint_raw/local`的header+payload逐行相等，bag接收时间不要求相等；原mask2496、frame1 |
| PX4接收输入 | 本v1.12 ULog实际存在`trajectory_setpoint`；转NED→ENU后27个非重复运动样本P/V与已发送样本六分量身份匹配，最大差约1.09e−7。未发现坐标轴/符号错误或位置速度替换 |
| PX4估计状态 | `vehicle_local_position`与ROS pose/velocity时间映射后位置RMSE0.000852m、速度RMSE0.002777m/s；差异与10Hz ULog插值相容 |
| PX4控制目标 | `vehicle_local_position_setpoint`含位置反馈后的速度及PID加速度，不等同于外部FF；`vehicle_attitude_setpoint`、`actuator_controls_0`、`actuator_outputs`另保留 |
| MAVROS目标反馈 | `/mavros/setpoint_raw/target_local`来自**处理后**`vehicle_local_position_setpoint`；位置/速度与内部插值比较RMSE0.001507m/0.002258m/s。其mask0及有限acceleration是内部PID目标，不证明原输入启用了加速度FF |

`PositionControl::_positionControl`按`v_control = v_FF + Kp*(p_ref−p_est)`再限幅；原KpXY=.95、Z=1。对ULog重构该式的三维残差RMSE0.008918m/s，原内部X速度峰1.966m/s，**超过外部1.5m/s是位置反馈追回欠量，不是1.5被内部替换的证据**。原输入acceleration三轴均NaN，P/V有效，位置+速度FF确实进入控制器。

原与严格/FF复验的MPC_/MC_/EKF2_/COM_OF参数逐项一致。实际Offboard约束为MPC_XY_VEL_MAX=12、UP=3、DN=1m/s；空中倾角45°、归一化推力上限1。原控制目标倾角峰9.690°、推力范数峰.797，roll/pitch/yaw控制幅值峰约[.00312,.00882,.00112]；四个电机输出范围1664～1799。`multirotor_motor_limits`已记录样本只有valid位1，无饱和标志。**日志未提供饱和解释，稀疏日志不能排除极短瞬态饱和**。这些是SITL配置/输出，不是真机能力。

严格初始化bag的reference有5458条、raw有5457条：结束稳态保持与首次C5发布共用ROS181.300s时间戳，raw queue_size=1只记录后者。二者位置相同、速度差仅约1e−21m/s；5457个唯一header的最终payload全部一致。不能写成该bag所有消息逐条都被记录；该细节见`strict_bag_stream_join_audit.json`，未删除首个C5误差样本。原和水平FF两组则完整行数组一致。

MPC_ACC_HOR/MAX=3/5、MPC_JERK_AUTO/MAX=4/8虽存在参数，不能据其值断言raw Offboard参考经过相同轨迹整形；本地接收器直接发布trajectory_setpoint，位置控制源码实际限制速度、倾角和推力。输入身份对照未见参考形状限幅。加速度FF实验仍经过现有推力/倾角保护。

原ULog记录接收输入约5Hz、位置/处理后目标约10Hz，bag发送100Hz、ROS位置约30Hz；不是所有内部样本都已记录。反馈与ULog没有同一采样相位的完全相同六分量样本，故报告插值误差，而不伪称逐包完全一致。内部/反馈垂直加速度插值误差较大（原RMSE约.309m/s²），其主要尖变与悬停推力估计状态变化相邻；不能从稀疏记录断言所有控制输出毫无异常。

![原外部参考/内部控制](analysis_baseline/internal_external.png)

## 时间与坐标对齐

原精确运动P/V身份配对得到`ROS = HRT + .388s`，遥测相同位置样本独立验证约.387985s；新两次对应.392s。每次单独推导映射，不沿用上一实例常数。完整配对在`clock_matches.json`，没有以跟踪误差最小化选择“最佳延迟”。原全部统计复现用户所述.285536/.252450/.498394。

ROS原始消息采用ENU，MAVROS按frame1转换到NED，PX4内部(N,E,D)→(ENU x=E,y=N,z=−D)。yaw也由MAVROS转换。原本地origin ref_timestamp=996000，播放范围ref_lat/ref_lon/ref_alt未变。CSV已通过明确Rz和平移映射到同一local ENU，不把Gazebo世界原点等同于EKF原点。

三次wall执行时长误差分别+.538/+.627/+.607ms，虚拟ROS时间相对epoch偏差分别−6.075/−6.058/−2.060ms；原高速相当于约9mm的参考时间差，无法解释.483m。原MAVROS同步器reset提示在ROS51.8s，距轨迹epoch177.728s甚远；原bag未录timesync状态，只能用输入/遥测身份映射核对。新bag增加`timesync_status`与`time_reference`，原始记录和汇总可查。

PX4真值话题`vehicle_local_position_groundtruth`也在原ULog，已独立导出。真值和EKF原点不同，本报告只比较速度和**起始锚定的估计−真值位置漂移**，不拿绝对z直接作跟踪误差。原整个播放窗估计−真值速度RMSE约.046m/s，X起始锚定漂移峰约.080m，明显小于X动态欠量。

## EKF切换、重置与悬停推力估计

原selector依次0→4→2→3→1，对应相对C5时刻−9.812、+.196、+9.592、+19.596s。必须区分日志文本特别指出的**2→3在降落时**，与预接触早段实际发生的**4→2**。后者在HRT177.536s、ROS177.924s，随后reset counters在HRT177.564s变化；ENU位置reset delta约[−.000188,+.000216,−.009262]m，速度delta约[−.00000394,+.0000703,−.001841]m/s。水平跳变量为亚毫米，不能解释半米X误差。本地参考原点不变，不能把counter变化说成local origin大幅换位。

两次成功复验预接触都没有selector变化或这些reset-counter新增，X仍有显著欠量。尚未排除持续GPS/IMU融合误差、位置校正、偏置估计和传感器噪声。尤其水平FF本次Y估计−真值速度RMSE约.080m/s、虚拟Y误差+.098m，Y位置变化与速度积分残差约+.284m；没有reset也会有连续估计修正，**不能忽略这一残余问题或未经深入重放指认某个EKF参数**。

原HTE第一次已记录样本在C5+1.172s，valid=false，+2.972s首次变true（约.707悬停推力）；此前首次样本前状态不完整。该段内部Z加速度目标约+4m/s²，随HTE有效改变而骤变；这是控制器悬停推力/积分补偿表示，**不是实测Z加速度，也不是原规划突然跳变**。源码`updateHoverThrust`同步补偿积分，仍需查看实际thrust而非只看acceleration字段判断动力跳变。严格初始化和FF复验HTE均在C5启动前已有valid=true记录，Z初始误差和RMSE较小；没有把HTE或EKF直接当成X主因。

## 初始化修正及一次未启动记录

新增`InitialSteadyGate`保持位置误差模长≤.04m、速度误差模长≤.05m/s，**两种新鲜源时间戳同时更新并连续保持2s**。重复缓存样本不推进确认；越界、非有限、时间倒退或样本间隙重置窗口；所有原连接/定位/时间戳/空间/模式检查继续逐帧执行。配置在解锁前验证，不创建真实飞控模式。

第一次25s等待只得到最长连续合格1.170846s，故主动中止，没有开始C5。保留`strict_initialization_flight`完整记录和`strict_abort_terminal_audit.json`中PX4 Landing/Disarmed证据。随后只把等待截止改40s（执行总超时90s），不放宽误差/稳定时间；通过时等待38.769s、持续2.027s、62个新鲜样本。水平FF对照用相同门限，通过时等待21.694s、持续2.038s、62样本。

异常LAND流程补充等待并保存最终mode/armed；录制包装器增加显式config/csv参数、逐次源码/配置/CSV快照、同步话题录制。默认历史配置保留，严格方案由新config显式选择；旧运行源码保存在原`implementation_at_run`和本目录`implementation_before`，没有覆盖历史脚本或数据。

![启动到固定C5起点的误差/速度](initialization_comparison.png)

## 制动超调机理与水平前馈最小对照

制动参考3.77s开始，5.37s在x=3.35m连续停止。原3.77s还欠X位置.458m，实际vx1.748，内部追赶速度目标1.923，内部ax仍+1.002；负制动指令到4.33s才出现。参考负加速度峰在4.57s，内部负峰约5.08s。参考已停时实际x4.037m、vx+.414m/s，继续前进到5.73s的x4.105m，最终超调.755m。主要是此前欠量被位置反馈追赶叠加制动响应滞后；没有“CSV末点突置零”的参考缺陷证据，制动连接依旧C3连续。

严格初始化对照仍到4.35s才出现内部负ax，超调.593m。水平FF只将同一Hermite解析ax/ay送入P+V目标，mask2496→2304；AFZ继续忽略、FORCE bit未开。setup/稳态流仍mask2496，播放阶段才启用XY。ULog本次36个非重复可匹配输入样本ax/ay有限、az为NaN，数值与送出值匹配误差见DATA_AUDIT（约float32精度），证明PX4实际收到了该前馈。

水平FF本次内部負ax到4.06s出现；停止参考时actual vx约+.090m/s、x误差+.0256m，整个停止/保持窗X超调.128m。保留所有轴的反面结果：Y位置RMSE从严格对照.030m升到.080m，虚拟Y误差+.098m。该参考ay本身接近0，不能把Y变坏简单归因于更大的Y加速度命令。不同独立启动的传感器噪声/滤波器选择/等待时长及初态并非逐样本相同，只有配置与飞控参数受控一致；**这是单次支持前馈方向的证据，不是成功率或最终因果量化结论**。

![水平FF外部参考/内部控制](analysis_horizontal_ff/internal_external.png)

建议当前保留可配置严格初始化和水平FF作为下一步SITL候选。没有加入垂直加速度FF、MPC、增益修改、低速替代、接触后路径、在线捕获检测或真机arm入口。本轮停止于两次完整同速复验和一次稳态门中止，不自动展开参数搜索。

## 复现与文件索引

系统Python3.8用于Noetic/rosbag/pyulog，hook_env Python3.10用于原MuJoCo测试。新源文件为`initialization.py`、`setpoint_policy.py`、`diagnose_tracking.py`、`summarize_diagnosis.py`；`player.py`/录制/统计模块修改前后都有源码快照及hash。PX4 v1.12/Gazebo11.15.1/MAVROS1.20.1，binary/world/model SHA与原实验一致，全部MPC/MC/EKF2/Offboard-loss参数无差异。

从仓库根目录执行（用**全新**实例/flight/analysis目录，示例`/tmp`；不要重用本次目录）：

```bash
source /opt/ros/noetic/setup.bash
# 终端A：仅本地实例，自有进程清理
/usr/bin/python3 -m quadcopter_hook_onedof.sitl.launch_sitl --output /tmp/c5_diagnosis_instance_new
# 终端B：严格初始化、原P+V对照
/usr/bin/python3 -m quadcopter_hook_onedof.sitl.run_experiment --sitl-manifest /tmp/c5_diagnosis_instance_new/sitl_manifest.json --rate 100 --config quadcopter_hook_onedof/trajectories/continuity_revision/px4_tracking_diagnosis_20261015/strict_initialization_40s_config.json --output /tmp/c5_strict_flight_new
# 水平FF须单独新实例/目录；唯一配置变化：acceleration_feedforward=horizontal
/usr/bin/python3 -m quadcopter_hook_onedof.sitl.run_experiment --sitl-manifest /tmp/c5_ff_instance_new/sitl_manifest.json --rate 100 --config quadcopter_hook_onedof/trajectories/continuity_revision/px4_tracking_diagnosis_20261015/horizontal_acceleration_ff_config.json --output /tmp/c5_ff_flight_new
# 用该新实例实际ULog路径；不要用另一次启动的ULog
MPLCONFIGDIR=/tmp/hook-tip-matplotlib /usr/bin/python3 -m quadcopter_hook_onedof.sitl.diagnose_tracking --flight /tmp/c5_ff_flight_new --ulog /tmp/c5_ff_instance_new/rootfs/log/YYYY-MM-DD/HH_MM_SS.ulg --output /tmp/c5_ff_analysis_new
# 默认Dry-run仍不创建FCU服务/目标发布器；另用新输出目录
ROS_MASTER_URI=http://127.0.0.1:11411 ROS_IP=127.0.0.1 /usr/bin/python3 -m quadcopter_hook_onedof.sitl.player --rate 100 --config quadcopter_hook_onedof/trajectories/continuity_revision/px4_tracking_diagnosis_20261015/horizontal_acceleration_ff_config.json --output /tmp/c5_ff_dry_new
```

实例须经过manifest的localhost URL、PID/start_ticks/exe/cwd、UDP所有权核对；player仅有dry-run/sitl两种模式。不支持连接实物v1.15，不能把示例URL照抄到未核实实例。复验后先确认降落/disarm再Ctrl-C自有launcher。录制器已自动包含`/mavros/state`、pose、velocity、estimator_status、extended_state、raw/local与target_local、hook_tip三话题、clock、timesync_status、time_reference；原bag为历史列表，未补造未记录的话题。

核心数据：

- `analysis_baseline/`、`analysis_strict/`、`analysis_horizontal_ff/`：diagnosis JSON、完整p/v/a时间序列、内部与外部曲线、PX4参数/消息/实际话题inventory、时钟身份配对和输入/反馈逐层CSV；CSV NaN表示该内部输入轴被忽略，JSON未知量为null。
- `strict_40s_flight/`、`horizontal_ff_flight/`：原bag、逐帧playback、状态、源码/配置/CSV快照、常规tracking报告；对应`*_sitl_instance/rootfs/log`保存ULog，未覆盖原实例。
- `comparison_metrics.json`、`DATA_AUDIT.json`、`test_results.json`、`source_sha256.json`、`outputs.sha256.json`：数值、参数/配置差异、bag话题和同步记录、测试及追溯。66项测试通过（原59+新7）；仅hook_env旧SciPy/NumPy兼容范围提示，不影响此次通过，但环境版本应锁定后续复现。
- `BASELINE_FINDINGS.md`、`HORIZONTAL_FF_PROTOCOL.md`、25s/40s配置及超时审计：保留每项修正前的判断与真实中止记录。早期`baseline_analysis/baseline_final/strict_40s_analysis`为中间诊断版本，最终比较统一采用`analysis_*`。

原PX4源码支持判读：[位置控制及FF组合](/home/sx/PX4-Autopilot/src/modules/mc_pos_control/PositionControl/PositionControl.cpp)、[Offboard约束/重置处理](/home/sx/PX4-Autopilot/src/modules/mc_pos_control/MulticopterPositionControl.cpp)、[MAVLink目标反馈来源](/home/sx/PX4-Autopilot/src/modules/mavlink/streams/POSITION_TARGET_LOCAL_NED.hpp)。[MAVROS 1.20.1转换源码](https://github.com/mavlink/mavros/blob/1.20.1/mavros/src/plugins/setpoint_raw.cpp)、[PX4 v1.12 Offboard文档](https://docs.px4.io/v1.12/en/flight_modes/offboard)。日志证据优先于“支持某功能”的文档说明。

## 尚需满足的真机实验条件

当前最佳单次虚拟点误差仍.270m，X欠.252m、Y偏.098m，不具备已验证的Hook几何容差；终端目标1.5保持，实际虚拟vx约1.482，但位置误差仍显著。要进入真机前需在独立重复SITL中验证同一高速参考与严格初态、量化估计器连续偏置和Y误差、确认最差闭环制动空间；随后分别验证v1.15的软件接口/时钟/坐标与控制约束，标定实物定位和Hook/质心几何，实测质量/推力/速度/加速度/倾角能力及实验空间，并确定与捕获几何相符的通过门限。不能把SITL实验包络3m/s、3m/s²或MuJoCo推力限制当实物能力。

没有实物飞行结果，没有SITL实际接触，没有机械锁止或抓取成功声明。后续优先继续单因素日志驱动验证，避免一次更改多项控制参数。
