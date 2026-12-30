# PX4 SITL 磁场模型一致性的单因素验证

已完成离线检查、私有插件构建、未武装运行验证和 **1 次完整 SITL 飞行**。配置层面的唯一物理变化是 Gazebo **生成磁场参考的模型**（磁偏角、磁倾角、强度共同改为当前 ECL 查表）。PX4 固件、EKF/PID 参数、GPS/IMU/磁噪声、C5、固定 Margin、原 CSV、100 Hz、水平加速度前馈、30 s 额外观察和严格初始化门限均保持不变。正常连续减速、自动降落并解除武装。

结果支持“磁场模型差异可能贡献了部分 Yaw 偏差”，**不支持整体跟踪问题已经解决**：后期悬停 Yaw 偏差降低约 0.346°；C5 加速段 Roll/Vy 偏差减小，但后期悬停 Roll/Vy 更差；虚拟接触点真实 X/Y 误差绝对值增大、Z 绝对误差减小，三维误差几乎不变。两次主 EKF 及选用设备不同，不能用单次结果证明因果或计算该因素的独立贡献率。

## 1. 版本、基线与可追溯性

基线是上一轮 `px4_estimator_validation_20261015` 的 30 s 观察试验，不是更早未延长悬停的 horizontal_ff_flight。全部新增数据位于本目录，旧实验未覆盖。

- PX4 v1.12.0；Gazebo Classic 11.15.1；ROS Noetic/MAVROS；本机空场 iris SITL，无捕获物体。
- 本轮与基线使用相同 PX4 二进制、iris.sdf、empty.world SHA256。原共享插件和源文件未覆盖。
- 两次完整播放器配置及 ULog topic 列表逐字节相同。655 项已记录初始 PX4 参数逐项相同，参数覆盖也相同；启动后观察/飞行期间无参数变更。启动自动配置事件不属于本轮调参。
- 原 CSV SHA256：`803c454f598e392d046fe221ad398164f9e7e058b7df6a781c34633fef81930d`。虚拟时刻 3.67 s，参考质心 p=`[2,0,1.138] m`、v=`[1.5,0,0] m/s`。
- 控制播放器 `player.py`、`reference.py`、`guard.py`、初始化逻辑均未修改；启动器新增可选私有磁库加载，试验入口新增“同一实例未武装磁场检查通过”的强制门禁。
- [DATA_AUDIT.json](DATA_AUDIT.json)：537 个保护文件逐项校验未变，包含历史结果、规划器/控制器及共享仿真资产。`implementation_before/` 是修改前源码；`flight/implementation_at_run/` 是实际飞行源码/配置/CSV；`implementation_changes.patch` 是本轮代码差异。

“初始化条件不变”指相同参考、初始化策略及门限；实际估计状态、等待时长、噪声实现和实例选择并不完全相同。本次没有强制实例选择，也未为配对而更改任何 PX4 参数。

## 2. 离线磁场与融合配置

Gazebo 原查表来自 2018 年 IGRF 数据，表的角度只有整数度；插件注释称 WMM2018。当前 PX4/ECL 的实际表头标明 WMM-2020，version 0.5.1.11、date 2021.2356；其表值采用 1e−4 rad 和 1e−4 Gauss。应以实际源表和数值为准，不能仅依赖旧注释。

当前 home 为纬度 47.397742°、经度 8.545594°、高程 488 m。下表为链接到实际旧库/独立新实现的 C++ 探针输出；与上一轮 Python 双精度结果存在正常 float32 尾数差异。

| 生成参考 | 磁偏角 ° | 磁倾角 ° | 强度 Gauss |
|---|---:|---:|---:|
| 原 Gazebo 库 | 2.563678265 | 63.25230408 | 0.480738819 |
| ECL 一致化对照 | 2.888289690 | 63.09930420 | 0.480780125 |

磁偏角变化约 **+0.324611°**，倾角变化约 −0.153°。本轮检验的是整个参考模型一致性，**不是只改磁偏角的实验**，不能把所有变化独立分配给 0.325°。

坐标：参考场在 NED 中，`H=B cos(I)`、`N=H cos(D)`、`E=H sin(D)`、`D_down=B sin(I)`；Gazebo 插件用原有 ENU 世界/FLU 机体姿态变换为 FRD 机体磁场，再加原噪声。MAVROS `/imu/mag` 为 FLU、Tesla；未武装验证用**真值** FLU→ENU 四元数旋转后，再换为 NED/Gauss，未采用待评估的估计姿态。

关键配置：`EKF2_MAG_TYPE=0` 自动模式、`EKF2_DECL_TYPE=7`、`EKF2_AID_MASK=1`、`EKF2_MULTI_IMU=3`、`EKF2_MULTI_MAG=2`、`EKF2_HGT_MODE=0`。DECL_TYPE 的位含义为：GPS 可用时使用 geo_lookup 偏角、允许解除武装时保存偏角、三轴磁融合时将偏角用作观测。参数值及源码定义保存在 [OFFLINE_MAGNETIC_AUDIT.json](OFFLINE_MAGNETIC_AUDIT.json) 和 `source_evidence/`。

**实际融合状态也已核对**：两次后期悬停与 C5 加速的选中实例均为 GPS 融合、磁航向融合、气压主高度融合，窗口内占比 100%；三轴磁融合、合成磁偏角观测、GPS 主高度、测距主高度占比均为 0。自动配置不代表本次实际启用了三轴磁融合。相关 fault/innovation-check 标志为零，也不表示绝对估计准确。

## 3. 独立构建及实际加载验证

`build_magnetic_variant.py` 只在 `magnetic_build/` 写文件：

1. 从原构建复制 **原 magnetometer 编译对象，逐字节复用**。噪声、随机游走、发布门控、坐标变换等实现没有重写。
2. 复制 ECL 的原查表 cpp/header、原磁表和原 `Limits.hpp` 数学辅助；以私有 include 入口编译。三函数桥接只适配原调用者的度/强度单位。
3. 复用原链接依赖，将新查表对象与原传感器对象链接到私有 `lib/`。该目录仅含磁插件一份 so，其他插件仍从原目录加载。没有重建或覆盖 PX4。

构建输入、完整命令、探针结果和 SHA256 见 [magnetic_build/build_manifest.json](magnetic_build/build_manifest.json)。本轮私有库 SHA256：`4e9650c06faeb024fc99846005205c33be5bcf1619425338bb0a9ba6e41767cd`。

飞行前的独立 20 s 检查没有模式/解锁调用：先验证本地进程、UDP 端口所有者和未武装状态；检查 `/proc/<gzserver>/maps`；只读采集 MAVROS 原始磁数据和 Gazebo 真值姿态，并保存独立 bag/CSV。分析丢弃预先规定的前 2 s 建链阶段，747 个样本全部未武装，最大磁/姿态时间戳差 4 ms。

| 量 | 静态目标 | 未武装日志均值 | 单样本标准差 | 预设均值容差 |
|---|---:|---:|---:|---:|
| 磁偏角 ° | 2.888290 | 2.931142 | 0.697345 | ±0.12 |
| 磁倾角 ° | 63.099304 | 63.089228 | 0.325888 | ±0.12 |
| 强度 Gauss | 0.480780 | 0.480847 | 0.002576 | ±0.0006 |

三项通过；实际进程映射只有本轮私有磁库，路径和哈希与构建一致，采样前后均核验。原偏角 2.563678° 无法通过该偏角容差。飞行入口还核对相同 PID/启动标识及库摘要，不能复用另一实例的检查结果。见 [preflight/preflight_validation.json](preflight/preflight_validation.json)、`preflight/ground_magnetic.bag`、`ground_magnetic.csv`、`gazebo_maps_before.txt`、`gazebo_maps_after.txt`。

后期悬停 ULog `sensor_mag[0]` 原始磁数据经真值姿态还原：基线均值 `[2.569056°,63.253536°,0.480441 Gauss]`，对照 `[2.813852°,63.063247°,0.480670 Gauss]`；偏角单样本标准差分别 1.0503°/0.9777°。实际选中磁通道的偏角均值分别为 2.569056°（基线通道 0）、2.813563°（对照通道 1），两通道完整核对见 [ALL_MAGNETOMETERS_AUDIT.json](ALL_MAGNETOMETERS_AUDIT.json)。均值受不同启动的噪声实现和有限窗口影响，不等于无噪声表值。它们与未武装加载证据一起支持修改真实生效，不能仅凭源码变化判定。

## 4. 时间、原点和一次离线诊断修正

两次都通过发送/接收 p/v 数值身份匹配确定时钟，并用 timesync 核对；**没有通过平移曲线最小化误差**。

| 项目 | 基线 | 对照 |
|---|---:|---:|
| ROS_sim − PX4_HRT s | 0.384 | 0.180 |
| 匹配数量 | 823 | 820 |
| 偏移范围 / 最大 timesync RTT | 4 ms / 4 ms | 4 ms / 4 ms |
| 观察开始 ROS s | 97.560 | 89.364 |
| C5 开始 ROS s | 142.424 | 124.288 |
| 额外观察墙钟时长 s | 30.000085 | 30.000083 |
| 观察后原严格确认等待 s | 14.9050 | 4.9615 |

观察窗口预先固定为 5–10、10–20、20–30 s；最后窗口按真实首末发布跨度 29.972 s 截断。该额外观察接在原 6 s 起飞设置之后、严格确认之前，**前期仍可能包含起飞后的高度收敛/超调，不能把全部 30 s 称为已稳态悬停**。严格确认的最后 2 s 单独报告。初始化策略和额外时间相同，不代表实际起飞历史、噪声实现及 boot-to-arm 时间完全一致；新增未武装检查也改变了观测历史。

位置/速度采用固定 C5 起点 EKF ENU，姿态误差采用统一 NED/FRD，偏差定义为估计−真值。每个 native PX4 位置先从自身原点逆投影到经纬度，再投影到固定原点。两次原点纬经度相同至记录精度 `[47.397742,8.5455939]`，高程分别 488.1226501/488.1167297 m；Gazebo world→各自固定 ENU 平移为 `[+0.00752684,0,−0.12265015]` / `[+0.00752684,0,−0.11672974] m`。未用首点去偏。将参考也转换到 world 时误差相同，不是把原点差当成跟踪改善。

本轮发现 HIL-local groundtruth 的 native 原点为 `[0°,0°,0 m]`，x 约 5,286,006 m、y 约 722,344 m。旧诊断用近原点的简单平移处理这个远原点，会产生约 350 km **转换伪差**，不是飞机或 EKF 跳变。离线工具已改为正确的逆/正投影；原中间结果保留。HIL-local 大坐标的 float32 量化使其位置核对 RMSE 仍约 0.132 m；改用原日志 HIL-global 经纬高交叉核对为 **0.00801 m**（基线 0.00820 m）。HIL 速度、姿态与服务真值 RMSE 约 0.00970 m/s、0.0246°。原始服务真值和 PX4 估计的主要误差统计不受这个 HIL 诊断换算问题影响。

正式结果使用 **`analysis_checked/`、`baseline_checked/`、`comparison/`**。基线也用同一修正算法重分析到本轮目录，未改写基线历史。`analysis_final/`、`comparison_intermediate_*` 是保留的中间产物。详见 [GROUNDTRUTH_FRAME_AUDIT.json](GROUNDTRUTH_FRAME_AUDIT.json)。

## 5. EKF 实例与设备的混杂影响

| 阶段/事件 | 基线 | 对照 |
|---|---|---|
| 观察前实例 | 0→4→2，2 在观察前 4.052 s 接管 | 0→5，5 在观察前 4.524 s 接管 |
| 观察期切换 | +5.956 s：2→1，位于早期窗口 | 无，始终 5 |
| 中后期、严格确认、C5 | 实例 1 | 实例 5 |
| 后续切换 | 观察后 +54.404 s：1→0，降落阶段 | +44.276 s：5→3，降落阶段 |
| 中后期/动态选中 IMU ID | 1310996 | 1311004 |
| 同期磁设备 ID | 197388 | 197644 |
| 气压设备 ID | 6620172 | 6620172 |

仅改变参考模型的配置目标已实现，但实例选择是闭环输出的一部分；不同实例的状态和启动历史会混杂估计偏差比较。这里的设备 ID 是虚拟设备，源码表明两磁通道由同一 HIL 磁输入更新，不能因 ID 不同就推断有两套独立物理噪声源；记录子采样仍可略有差异。不能把所有差异都归因于磁表，也不能因后期窗口无切换就忽略此前历史。未为了得到更好数据而强制选择实例。

## 6. 姿态与 Vy 估计偏差

下表均为窗口均值，格式“基线 → 对照”，完整 RMS/峰值及三轴指标在 JSON/CSV。

| 窗口 | Roll ° | Pitch ° | Yaw ° | Vy m/s |
|---|---:|---:|---:|---:|
| 早期 5–10 s | +0.5073 → +0.5914 | −0.2217 → −0.3035 | +0.7927 → +0.5185 | −0.07780 → +0.00397 |
| 中期 10–20 s | +0.2297 → +0.4286 | −0.3496 → −0.2852 | +0.8695 → +0.5361 | −0.04501 → −0.06962 |
| 后期 20–29.972 s | −0.0153 → +0.1259 | −0.3385 → −0.3840 | +1.0034 → +0.6571 | −0.01615 → −0.04174 |
| 严格确认最后 2 s | −0.2331 → −0.0714 | −0.2264 → −0.3558 | +0.9123 → +0.7312 | −0.00340 → −0.00540 |
| C5 上升 0–1 s | −0.2458 → −0.0906 | −0.2317 → −0.3612 | +0.8988 → +0.7222 | +0.01481 → −0.00138 |
| C5 加速 1–3.67 s | −0.2409 → −0.0801 | −0.2743 → −0.3412 | +0.9324 → +0.7368 | +0.01454 → −0.00673 |

| RMS 指标 | 后期 基线→对照 | C5 加速 基线→对照 |
|---|---:|---:|
| Roll ° | 0.04419 → 0.15256 | 0.24108 → 0.08023 |
| Pitch ° | 0.33875 → 0.38465 | 0.28256 → 0.34320 |
| Yaw ° | 1.00349 → 0.66080 | 0.93260 → 0.73678 |
| Vy m/s | 0.02133 → 0.04292 | 0.01502 → 0.00887 |

后期 Yaw 均值下降 **0.34638°**，与 0.32461° 的模型偏角差数量级和方向相符；C5 加速仅下降 **0.19562°**，仍有约 0.737° 偏差。故“可能解释部分”有数据支持，“精确解释 0.325° 或全部 Yaw 误差”没有充分证据。

Roll/Vy 动态窗口改善，悬停中后期不一致，Pitch 动态偏差增大。早期 Vy 均值接近零也含正负抵消，其 RMS 仍为 0.04020 m/s。不能挑选一个均值作为整体估计改善依据。

## 7. Y 真实漂移和位置/速度积分

| 30 s 观察指标 | 基线 | 对照 |
|---|---:|---:|
| 真实 Y 起点→终点 m | +0.08093 → +0.02703 | +0.02102 → +0.06144 |
| 真实 Y 均值 m | +0.07325 | +0.03933 |
| 真实 Y RMS m | 0.08039 | 0.08319 |
| 最大绝对 Y m | 0.13386 | 0.12586 |
| Y 峰峰范围 m | 0.11257 | 0.24978 |

平均值和最大绝对值下降，但 RMS 略增、峰峰运动范围显著增大；本轮真实 Y 在负、正两侧运动。**没有一致证据表明 Y 真实漂移减少。** 动态前已有运动，不能归为高速阶段新产生。

使用 native 采样、同一物理端点及梯形积分计算 `R=Δp−∫v dt`，无删点、无漂移锚定：

| Y 残差 m | 基线估计 | 对照估计 | 基线真值 | 对照真值 |
|---|---:|---:|---:|---:|
| 整段观察 | +1.395574 | +0.873810 | +0.000002 | +0.000057 |
| 后期观察 | +0.174712 | +0.422077 | +0.000007 | +0.000036 |
| 严格确认最后 2 s | +0.022886 | +0.004348 | −0.000011 | +0.000044 |
| C5 0–3.67 s | −0.047686 | +0.029598 | +0.000041 | +0.000016 |

对照估计的 C5 三轴 R 约 `[-0.04598,+0.02960,-0.09788] m`，真值约 `[+0.00303,+0.000016,+0.000094] m`；X 真值积分的毫米级残差包括跨加速段的服务采样/时间子步及积分离散效应，不应与 Y 约几十微米的特定结果混称所有轴都闭合到微米。

估计 p/v 含不同融合修正，不要求严格互为积分；它们与真实运动的一致性问题仍存在。整段残差减小但后期残差更大，不能据此宣称已修复速度估计。两次 GPS 有效消息间隔仍为 0.4 s，约 2.5 Hz，未改动 GPS。

## 8. 高速预接触与虚拟时刻误差

位置误差为状态−原参考，真值为独立 Gazebo 服务，经统一原点变换；虚拟点直接由 native 源插值，非二次网格采样。它是规划标记，不是实际碰撞或机械接合。

| 虚拟时刻指标 | 基线 | 对照 | 判断 |
|---|---:|---:|---|
| 真实 X 误差 m | −0.142972 | −0.213053 | 欠量增大 |
| 真实 Y 误差 m | −0.014625 | +0.030933 | 绝对值增大 |
| 真实 Z 误差 m | +0.180770 | −0.080647 | 绝对值减小、符号反转 |
| 真实三维位置误差 m | 0.230938 | 0.229896 | 仅差约 1 mm，整体未解决 |
| 估计三维位置误差 m | 0.214937 | 0.263419 | 增大 |
| 真实三维速度误差 m/s | 0.018172 | 0.027483 | 增大 |

对照虚拟时刻真值 p=`[1.786947,0.030933,1.057353] m`，v=`[1.489468,0.007158,-0.024355] m/s`；估计 p=`[1.739068,0.015790,1.105521] m`，v=`[1.499211,-0.007104,0.032943] m/s`。目标 vx 仍为 **1.5 m/s**，未降速。

| 整个 C5 0–3.67 s 的真值 RMSE | 基线 | 对照 |
|---|---:|---:|
| X 位置 m | 0.07580 | 0.10650 |
| Y 位置 m | 0.01687 | 0.01995 |
| Z 位置 m | 0.14650 | 0.04463 |
| 三维位置 m | 0.16581 | 0.11719 |

三维 RMSE 下降主要与 Z 有关，X/Y 同时变差；它不能证明控制器整体更好，更不能证明磁表单因素独立解决了 Z。两次实际气压高度/惯性融合误差与选中 IMU 历史不同，应独立核对。

**X 终点变化还需要区分启动状态。** 严格门限相同，但并不保证两次从相同真实状态起飞：

| C5 epoch 状态/变化 | 基线 XYZ | 对照 XYZ |
|---|---|---|
| 估计位置误差 m | `[+0.02777,+0.00968,+0.00864]` | `[−0.02364,−0.00957,+0.00544]` |
| 真实位置误差 m | `[+0.05264,+0.01226,+0.05611]` | `[−0.02062,+0.01584,+0.02904]` |
| 真实速度 m/s | `[+0.00914,−0.01465,+0.04777]` | `[+0.01414,−0.00014,−0.02697]` |

真实 X 从启动到虚拟点新增的误差分别为 **−0.19562 m、−0.19243 m**，基本相近；终点 X 差异主要表现为启动真实 X 相差约 7.33 cm 的延续，而非本轮证明了动态响应变差。这里仅做离线分解，未平移曲线或从正式误差中扣除初始误差。见 [INITIAL_CONDITIONS_AUDIT.json](INITIAL_CONDITIONS_AUDIT.json)。

## 9. 安全完成与判定

- **模型一致化实施/加载验证：通过。** 独立构建、原对象复用、实际 maps、同实例未武装日志均支持。
- **本次执行安全流程：通过。** completed=true、abort=null、AUTO.LAND、armed_at_exit=false；执行墙钟误差 +0.000727 s。本轮实例已停止。
- **发布/记录：** C5 实测 100.0011 Hz、最大墙钟间隔 10.311 ms；观察 99.9998 Hz；ULog 0 dropout。没有通过取消健康检测保持飞行。
- **Yaw 部分改善：观察到，因果尚未独立确认。** Roll/Vy 改善仅限部分阶段。
- **整体高速精确跟踪问题解决：不支持。** 真实虚拟点仍约 0.230 m；未预设或虚构真机精度合格门限。

原 Offboard 状态、定位/通信超时、发布间隔、速度/空间限制、跟踪误差中止、异常降落逻辑均保留。预飞磁场验证失败或属于其他实例/库时不会启动播放器。无真机、无真实接触、无挂接成功声明。

## 10. 后续优先级

目前无需直接调整 PID。建议先利用现有日志做选中 **IMU/磁设备与融合创新**的分解：对齐相同 IMU 的 gyro/accel bias、姿态误差与 GPS 速度 innovation，确认 Roll/Vy 演化是否与惯性输入和 GPS 修正一致；实际只有磁航向融合，不能把全部 Roll 现象直接归为三轴磁融合。

Z 应独立检查气压主高度、气压/加速度偏差、垂向 innovation 与真值；原点换算已显式核对，不应靠平移 Z 曲线消除误差。GPS 标称/有效速率及时间戳门控仍值得只读核查，暂不改噪声。剩余 X 欠量还需保留内部目标→姿态/推力→真实响应的控制链分析，不应因估计改善或终端速度接近目标就忽略已累计的位置欠量。

若要进一步识别磁表的独立因果效应，需先制定同噪声实现/同选中传感器历史的配对方法，并明确是否会改变原多实例策略；**本轮没有开展第二次飞行或参数搜索，也不建议直接固定实例以凑出更好结果**。新的试验方案应另行确认。磁场一致化可作为明确的仿真模型一致性修正保留候选，但本次不足以宣称它带来稳定的整体跟踪收益。

## 11. 图表与数据

所有图采用实际记录的事件时间，紫线表示实例切换；两列的 C5 启动位置可不同。C5 误差图仅按各自记录的轨迹 epoch 显示，不做误差拟合平移。

![完整三轴位置](comparison/full_position.png)

![完整三轴速度](comparison/full_velocity.png)

![完整姿态](comparison/full_attitude.png)

![完整姿态和 Vy 偏差](comparison/full_estimation_bias.png)

![C5 接近、连续减速与终端保持误差](comparison/c5_tracking_errors.png)

- [comparison/magnetic_comparison.json](comparison/magnetic_comparison.json)：全部窗口、三轴均值/RMS/峰值、真值漂移、积分一致性、融合位、设备、实例事件、参数比较及虚拟时刻指标。
- [comparison/window_summary.csv](comparison/window_summary.csv)：紧凑配对窗口统计。
- [analysis_checked/aligned_observation_and_flight.csv](analysis_checked/aligned_observation_and_flight.csv)：本轮参考/估计/真值、姿态和内部速度/加速度目标，统一时间；内部位置目标也保存在 native_px4 原始字段中。
- [analysis_checked/estimator_validation.json](analysis_checked/estimator_validation.json)：本轮详细结果；`baseline_checked/` 为相同算法的基线重分析。
- `analysis_checked/native_px4/`、`baseline_checked/native_px4/`：原始时间字段和全部相关 EKF 实例；`flight/gazebo_truth.csv`：全精度服务原始时间/姿态/运动；`flight/flight.bag`：原 ROS 数据。
- `sitl_instance/rootfs/log/2026-10-15/08_47_51.ulg`：本次 ULog；`flight/execution_status.json`：完整初始化和安全退出状态。
- `magnetic_build_failed_01..03/`、早期 comparison 日志和中间目录保留的是离线链接/诊断准备过程，未产生额外飞行。
- [tests_final/final_test_results.json](tests_final/final_test_results.json)：最终 **83 项通过**，包含新增预飞门禁拒绝旧磁场/错误实例/错误库的测试，以及远原点逆投影与零点测试。飞行前 81 项通过；后两项是本轮发现诊断换算问题后增加，未改飞行代码或数据。

## 12. 可复现命令

从仓库根目录执行；新目录必须不存在。以下为本机已核实的 PX4 v1.12 SITL 流程，不接受串口/远程飞控。不需要重编 PX4，也不写共享插件或参数。

```bash
source /opt/ros/noetic/setup.bash
BASE=quadcopter_hook_onedof/trajectories/continuity_revision/px4_estimator_validation_20261015
ORIGINAL=quadcopter_hook_onedof/trajectories/continuity_revision/px4_magnetic_validation_20261015
RUN_ROOT=quadcopter_hook_onedof/trajectories/continuity_revision/px4_magnetic_reproduction_01
mkdir "$RUN_ROOT"
cp "$BASE/extended_hover_config.json" "$BASE/logger_topics.txt" "$RUN_ROOT/"
cp "$ORIGINAL/PROTOCOL_BEFORE_FLIGHT.json" "$RUN_ROOT/"
/usr/bin/python3 -m quadcopter_hook_onedof.sitl.build_magnetic_variant \
  --output "$RUN_ROOT/magnetic_build"
/usr/bin/python3 -m quadcopter_hook_onedof.sitl.player --validate-only \
  --config "$RUN_ROOT/extended_hover_config.json" --rate 100 \
  --output "$RUN_ROOT/offline_validation"

# 终端 A：保持运行；完成降落并确认解除武装后 Ctrl-C，只停止本实例
/usr/bin/python3 -m quadcopter_hook_onedof.sitl.launch_sitl \
  --output "$RUN_ROOT/sitl_instance" --logger-topics "$RUN_ROOT/logger_topics.txt" \
  --magnetic-build-manifest "$RUN_ROOT/magnetic_build/build_manifest.json"

# 终端 B：同样 source ROS 并设置上述变量，先通过未武装验证
export ROS_MASTER_URI=http://127.0.0.1:11411
export ROS_IP=127.0.0.1
/usr/bin/python3 -m quadcopter_hook_onedof.sitl.magnetic_preflight \
  --sitl-manifest "$RUN_ROOT/sitl_instance/sitl_manifest.json" \
  --protocol "$RUN_ROOT/PROTOCOL_BEFORE_FLIGHT.json" --output "$RUN_ROOT/preflight"
/usr/bin/python3 -m quadcopter_hook_onedof.sitl.run_estimator_validation \
  --sitl-manifest "$RUN_ROOT/sitl_instance/sitl_manifest.json" \
  --magnetic-preflight "$RUN_ROOT/preflight/preflight_validation.json" \
  --config "$RUN_ROOT/extended_hover_config.json" --output "$RUN_ROOT/flight"

# 本实例停止、日志封存后，只读分析；基线衍生结果也写入新目录
/usr/bin/python3 -m quadcopter_hook_onedof.sitl.estimator_validation_analysis \
  "$RUN_ROOT" --analysis-output "$RUN_ROOT/analysis_checked"
/usr/bin/python3 -m quadcopter_hook_onedof.sitl.estimator_validation_analysis \
  "$BASE" --analysis-output "$RUN_ROOT/baseline_checked"
/usr/bin/python3 -m quadcopter_hook_onedof.sitl.compare_magnetic_validation \
  "$RUN_ROOT" --baseline "$BASE" --analysis-name analysis_checked \
  --baseline-analysis "$PWD/$RUN_ROOT/baseline_checked"
```

只复跑测试可使用下面的独立输出，无需启动 ROS 或飞行：

```bash
PYTHONPATH="$PWD" /home/sx/anaconda3/envs/hook_env/bin/python \
  "$ORIGINAL/run_validation_tests.py" --output /tmp/px4_magnetic_tests_01
```

`source_sha256.json`、`protected_inputs.sha256.json`、`outputs.sha256.json` 提供源文件、保护输入及最终输出的 SHA256。飞行时源码与离线修正后的源码分别取证，未把后改的诊断算法伪装成飞行前版本。
