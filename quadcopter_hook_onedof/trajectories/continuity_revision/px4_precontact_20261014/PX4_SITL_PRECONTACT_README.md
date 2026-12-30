# C5预接触ROS播放与PX4 v1.12 SITL验证

已完成CSV离线检查、真实ROS Dry-run（50/100Hz）和**一次本机PX4/Gazebo闭环100Hz跟踪**，正常连续减速后AUTO.LAND，最终解除武装。本次不连接实物v1.15飞控、不验证挂接、不执行带载荷提升。结果不证明跟踪精度足够用于动态挂接。

## 文件与环境

独立代码位于`quadcopter_hook_onedof/sitl/`：

| 模块 | 功能 |
|---|---|
| `reference.py` | 按列名读质心p/v/a；PVAJ Hermite插值；单独coast+连续制动；连续空间/速度/加速度检查与离线CSV |
| `precontact_config.json` | ENU刚体变换、虚拟时刻、减速时间、实验空间和超时/有效性门限 |
| `guard.py` | PX4/Gazebo/MAVROS进程PID/启动时刻/可执行文件/cwd/UDP所有权、local FCU URL、健康状态 |
| `player.py` | 默认Dry-run；显式SITL才创建FCU服务和目标发布器；日志及异常AUTO.LAND交接 |
| `launch_sitl.py` | 使用已有构建启动独立ROS master/Gazebo/iris/PX4/MAVROS，写workspace rootfs，退出只关闭自有子进程 |
| `run_experiment.py` | 对已核对实例运行一次SITL并录制rosbag，不覆盖已有flight结果 |
| `analyze_tracking.py` | telemetry header时间对齐、丢包段排除、误差/虚拟点/频率/执行时间与PNG |

本机Ubuntu20.04.6、ROS Noetic、MAVROS **1.20.1**、PX4 **v1.12.0**、Gazebo Classic **11.15.1**。ROS运行使用`/usr/bin/python3`（3.8），MuJoCo分析使用hook_env（3.10、MuJoCo2.1.5），不可把conda Python直接用于Noetic。没有编译或修改PX4、没有更改飞控健康/控制参数，也没有覆盖`/home/sx/px4_learning/scripts/`中的Minimum Jerk脚本。

## 原CSV、坐标和消息

默认只读`continuity_revision/revised_success/hook_tip_reference.csv`及对应C5导出：t,x,y,z,vx,vy,vz,ax,ay,az,yaw。**x/y/z是四旋翼质心**，不读hook_x作目标。全部1102行schema/有限值/时间严格递增检查，使用0～3.67s的368行与解析jerk列；没有读入提升段。CSV和原metadata没有改动。

CSV模拟z-up坐标经配置Rz与平移映射为ROS local ENU；默认平移[2.04,−.001,.5]m，把原初始Q映射到[0,0,1]m、虚拟点到[2,0,1.138]m。这是明确的软件实验变换，**不是已测量的实物坐标标定**。Gazebo world对象只包含ground_plane、asphalt_plane、iris，无Hook或载荷，见`gazebo_scene_audit.json`。飞行反馈是PX4估计位置/速度，没有冒充Gazebo真值。

发布`mavros_msgs/PositionTarget`，`coordinate_frame=FRAME_LOCAL_NED`、`type_mask=2496`：三个position与三个velocity均有效，yaw有效；AFX/AFY/AFZ及yaw_rate忽略。ROS消息中p/v填ENU；MAVROS在local raw callback里做ENU→NED变换，因此**不要额外手动交换xy或反转z**。[MAVROS 1.20.1官方源码](https://github.com/mavlink/mavros/blob/1.20.1/mavros/src/plugins/setpoint_raw.cpp)

PX4 v1.12支持位置与速度组合，把速度作为位置控制的前馈；进入/保持Offboard需要持续高于2Hz的setpoint流。本程序先流送2s，再核对模式/解锁确认，全程50或100Hz；加速度仅用于诊断和约束检查，不启用前馈。[PX4 v1.12官方Offboard说明](https://docs.px4.io/v1.12/en/flight_modes/offboard)

## 一致插值和独立连续减速

使用归一化七次Hermite同时匹配CSV每相邻采样的p/v/a/j；无jerk列时使用五次PVA。发布速度是同一多项式位置的解析导数，而非分别线性插值的位置和速度。验证所有结点p/v/a/j最大跳变约[0,2.2e−16,2.2e−16,1.8e−15]，导数一致有测试。

虚拟contact时刻3.67s仍保留vx=**1.5m/s**。此后先前进.10s（.15m），再1.60s制动：

```
u=(t−t_brake)/T
v=v0(1−10u^3+15u^4−6u^5)
p=p_brake+T v0(u−2.5u^4+3u^5−u^6)
```

制动端点v/a/j均0，保持正向速度，额外制动距离1.20m；**默认停止位置在虚拟点后1.35m**，ENU x=3.35m，不在接触点停车。源预接触C5参考与该附加实验段严格区分，未重规划或平滑原CSV。没有提升、试探捕获或在线成功判断。

`virtual_contact_time_s`可选0～3.67s内任意分析时刻（不必在10ms网格）；`virtual_contact_position_enu_m`可独立指定分析目标，null时用该时刻参考位置。二者**只改变标记/误差对照**。实际播放前缀与制动连接由`precontact_end_time_s=3.67`确定，移动标记不会改变路径、在标记点停车或降低原规划接触目标速度；该独立性有逐点相等测试。

连续极值点及采样双重检查：xyz范围约x[0,3.35]、y≈0、z[1,1.138]m；速度峰1.5m/s、加速度峰1.757813m/s²、jerk峰14.942812m/s³。实验包络速度3m/s、参考加速度3m/s²、空间x[−1,5],y[−3,3],z[−.5,3]m；它们是本次**SITL门限，不是真实无人机测量能力**。启动时地面local估计z约−.274m，z下界包含这一已观察local原点偏移；没有取消geofence。Gazebo平地中无阻挡，给停止目标至x上界留下1.65m；实际首轮x最大约4.105m仍在边界内，但明显超过参考终点，不能把名义减速距离当闭环停止距离保证。

SITL初始化另外用6s连续七次段从当前ground pose到原参考起点，然后检查位置/速度各≤.15后启动C5。这个初始化不用于C5段RMSE；当前门限允许最多.15m初始偏差，首轮实际z仍约.85m，**不代表零初始误差**，后续精度验证应先采用更严格且持续确认的初始稳态协议。本轮没有事后剔除该误差来美化结果。

## 安全门与默认Dry-run

Dry-run只发布`/hook_tip/reference`、`/hook_tip/trajectory_time`、`/hook_tip/event`，不创建arm/set_mode ServiceProxy，也不发布`/mavros/setpoint_raw/local`。真实ROS图审计`ros_dry_run_audit.json`核对100Hz默认模式无MAVROS发布、armed前后均False、AUTO.LAND模式前后不变；50Hz另一次Dry-run在AUTO.LOITER未解锁完成。Dry-run遥测不当作飞行指标，分析报告RMSE=null。

显式`--mode sitl`还须提供本启动器生成的manifest。拒绝serial、TCP、非127.0.0.1 FCU、其他ROS master；核对活进程exe、PID启动tick、防PID复用、PX4工作rootfs及14580/14540 socket所有权，再核对ROS中的fcu_url。没有“real”模式。正常缺省启动URL取本实例`udp://:14540@127.0.0.1:14580`，当前PX4日志也显示这一对端口；其他实例不能照抄。

health门保留连接/State新鲜度、估计器姿态/速度/水平与垂直定位有效位、GPS glitch/accel error/const-pos拒绝、pose/velocity源时间戳和.5s超时、OFFBOARD且armed持续确认、有限值与四元数、实际空间及速度、参考速度/加速度、.20s发流间隙、1m跟踪误差和40s执行超时。参考加速度为硬包络，实际EKF速度不经数值微分冒充实物加速度能力。

失去mode/定位/连接或异常时停止轨迹，只有此播放器已解锁且身份/连接仍核对通过的**本地SITL**可以请求AUTO.LAND；不在空中解锁复位/直接disarm、不合成陈旧pose急停命令。完全失联时保留PX4自身Offboard-loss行为，具体原生参数未覆盖。正常结束在连续停止后交AUTO.LAND，并保存最终解除武装状态。不能保证异常时通信仍能完成模式交接；原因保存在execution_status。

## 实际闭环结果（100Hz，只有一次，未调参）

`flight_100hz/flight.bag`与PX4 ULog保留。完成跟踪、停止、降落，`execution_status.json` actual_flight=true、completed=true、abort_reason=null、armed_at_exit=false。全bag实际模式含AUTO.LOITER/OFFBOARD/AUTO.LAND；所有送出setpoint均忽略加速度，见`bag_audit.json`。

| 统计窗口 | 三维RMSE | 三维最大误差 |
|---|---:|---:|
| C5起飞/接近位置 | 0.285536 m | 0.520188 m |
| C5起飞/接近速度 | 0.252450 m/s | 0.434816 m/s |
| 接近+减速+终端保持位置 | 0.420078 m | 0.768223 m |
| 接近+减速+终端保持速度 | 0.422979 m/s | 1.021521 m/s |

虚拟3.67s误差（实际估计−参考）：位置[-.483140,+.017522,+.121100]m，模长.498394m；速度[+.197447,+.004316,+.115652]m/s，模长.228866m/s。它是计划虚拟标记，不是实际contact检测。发流均值约100.0005Hz、最大间隙10.313ms；总播放结束wall执行时间误差+.538ms；虚拟标记ROS执行时间偏差−6.075ms，ROS仿真时钟与wall时钟分开报告，不把它当接触误差。

分析按bag **header时间戳**对齐p/v与实际发出的参考，重复时间去重、不外推、不跨>.5s telemetry间隙；738个有效对齐参考样本。C5-only只取0～3.67，初始化与减速/保持另分开，不只挑成功跟踪片段。位置与速度分别报告各轴及三维；图`flight_100hz/tracking.png`明确显示接近滞后和制动后超调。源码执行未使用加速度前馈，也没有调飞控增益。

PX4日志出现一次primary EKF filter切换警告，实际公开EstimatorStatus健康门未触发中止；保留原log与ULog供复查，没有据“完成飞行”断言估计器完全无异常。**本轮约.5m虚拟点位置误差不能支持精确挂接或真机部署声明**；应先固定更严格初态、核对时钟/估计器/内部轨迹限制与误差来源，再决定跟踪策略。没有为消除误差降低1.5m/s目标或加入MPC。

## Minimum Jerk背景对比

保存原`/home/sx/px4_learning/analysis/compare_results/metrics.csv`，不重写旧脚本或bag。本轮只是语义对照：

| axis | 旧Minimum Jerk位置+速度FF位置RMSE m | 本轮C5-only位置RMSE m |
|---|---:|---:|
| x | 0.034370 | 0.269613 |
| y | 0.013116 | 0.011768 |
| z | 0.104938 | 0.093280 |

旧轨迹1m/10s、实际峰vx≈.206m/s；本轮虚拟目标1.5m/s、快速加速及独立停止。旧FF脚本忽略VZ，新模块包含三轴V；initial状态、难度、统计窗口/环境记录均不同。因此这些数字**不能作为同一控制器公平排名**。原表未给旧速度RMSE，不补造。原文件hash与语义见`minimum_jerk_context.json`。

## 启动、播放、录制与分析命令

仓库根目录；先加载Noetic，不覆盖HOME或旧ROS工作区。新launcher使用独立ROS master11411/Gazebo master11346、现成binary/plugins，不运行旧sitl_run.sh中的全局pkill。

```bash
source /opt/ros/noetic/setup.bash
/usr/bin/python3 -m quadcopter_hook_onedof.sitl.reference
# 默认仅ROS参考发布；先启动下面实例或其他仅用于Dry-run的ROS master
ROS_MASTER_URI=http://127.0.0.1:11411 ROS_IP=127.0.0.1 /usr/bin/python3 -m quadcopter_hook_onedof.sitl.player --rate 50 --output /tmp/hook_tip_dry_example
# 终端A：Ctrl-C只清理本启动器自有子进程
/usr/bin/python3 -m quadcopter_hook_onedof.sitl.launch_sitl --output /tmp/hook_tip_sitl_instance
# 终端B：显式SITL，一次受身份保护的播放和自动bag录制；使用新目录
/usr/bin/python3 -m quadcopter_hook_onedof.sitl.run_experiment --sitl-manifest /tmp/hook_tip_sitl_instance/sitl_manifest.json --rate 100 --output /tmp/hook_tip_new_flight
MPLCONFIGDIR=/tmp/hook-tip-matplotlib /usr/bin/python3 -m quadcopter_hook_onedof.sitl.analyze_tracking /tmp/hook_tip_new_flight
```

手动rosbag命令（实例URL/port以该manifest与PX4日志为准）：

```bash
ROS_MASTER_URI=http://127.0.0.1:11411 ROS_IP=127.0.0.1 rosbag record -O /tmp/hook_tip_manual.bag /mavros/state /mavros/local_position/pose /mavros/local_position/velocity_local /mavros/estimator_status /mavros/extended_state /mavros/setpoint_raw/local /mavros/setpoint_raw/target_local /hook_tip/reference /hook_tip/trajectory_time /hook_tip/event /clock
```

如果不使用录制包装器，直接player必须显式`--mode sitl --sitl-manifest ... --fcu-url ...`并设置匹配ROS_MASTER_URI；默认绝不解锁。更新率仅允许50/100。生产真实飞控不在模块支持范围内。

## 输出与测试

`dry_run_50hz.csv/dry_run_100hz.csv`为独立离线实验参考（包含附加停止段）；原CSV未动。`ros_dry_run*`内是实际ROS发布时间和Dry状态；`flight_100hz/`是唯一闭环flight、bag、完整逐帧playback、对齐数据、误差JSON、PNG与执行状态。`sitl_instance_v2/rootfs/log`为PX4日志；`sitl_instance_v2/*.log`保留Gazebo/MAVROS输出。第一实例因MAVROS重复namespace未取得标准topic，未解锁，原日志在`sitl_instance/`保留；修正后v2才执行飞行。

`flight_100hz/implementation_at_run/`保存本次实际飞行时的源码与hash。最后新增的独立虚拟标记配置及统计窗口兼容性改动已做离线测试，默认轨迹不变，没有再冒充执行第二次飞行；飞行记录保留原始执行版本与原metadata。

本机沙箱最初禁止socket，已通过执行审批使用本地套接字运行授权SITL，没有因此删除健康检测。59项相关测试通过，包含新12项时间插值/制动C3/正向速度/标记独立性/空间与速度加速度限制/定位过期/模式丢失/非法实物URL/遥测插值/误差统计；真实ROS默认无FCU发布另有图审计。没有做实物测试，也没有在50Hz跑第二次真实SITL飞行；50Hz支持已验证Dry-run，100Hz才有闭环结果。
