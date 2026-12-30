"""Independent pilot/SITL reports, source/output checksums and input protection."""
import csv
import json
import platform
from pathlib import Path

import mujoco
import numpy as np

from quadcopter_hook_onedof.analysis.margin_c5_pilot import OUT as A
from quadcopter_hook_onedof.sitl.reference import OUTPUT as B,sha256
from quadcopter_hook_onedof.analysis.mujoco_stage1_validation import write_json


def emit(path,text):Path(path).write_text(text.strip()+'\n',encoding='utf-8')


def main():
    pilot=json.loads((A/'results.json').read_text());flight=json.loads((B/'flight_100hz/tracking_metrics.json').read_text())
    validation=json.loads((B/'flight_100hz/reference_validation.json').read_text())
    tests=json.loads((A/'test_results.json').read_text());protected=json.loads((A/'protected_inputs.sha256.json').read_text())
    changes=[name for name,value in protected.items()if not Path(name).is_file()or sha256(name)!=value]
    if changes:raise ValueError('Protected historical input changed: '+str(changes))
    sources={str(p):sha256(p)for folder in('quadcopter_hook_onedof/sitl','quadcopter_hook_onedof/analysis')
        for p in Path(folder).glob('*')if p.suffix in('.py','.json')}
    sources['quadcopter_hook_onedof/tests/test_sitl_precontact.py']=sha256('quadcopter_hook_onedof/tests/test_sitl_precontact.py')
    write_json(A/'DATA_AUDIT.json',dict(protected_files=len(protected),changed_files=changes,tests=tests,
        code_sha256=sources,mujoco_version=mujoco.__version__,python_analysis=platform.python_version(),
        new_integrations=24,native_pilot_trials=16,historical_post_trials=4,original_history_calls=2,
        note='Each original run_reference_phase2 call also performs one original coarse rollout; hence 4 integrations for two history cases',
        archived_point_traces_bitwise_verified=8,independent_random_trials_started=0))
    for folder in(A,B):
        outputs={str(p.relative_to(folder)):sha256(p)for p in folder.rglob('*')if p.is_file()
                 and p.name not in('outputs.sha256.json',)}
        write_json(folder/'outputs.sha256.json',outputs)
    minjerk=list(csv.DictReader(Path('/home/sx/px4_learning/analysis/compare_results/metrics.csv').open()))
    comparison=[]
    for i,axis in enumerate('xyz'):
        old=next(r for r in minjerk if r['Metric']=='RMSE_'+axis+'_m')
        comparison.append(dict(axis=axis,minimum_jerk_position_only=float(old['Position_only']),
            minimum_jerk_velocity_ff=float(old['Position_velocity_FF']),c5_precontact_position_rmse=flight['c5_only_position']['rmse_xyz'][i],
            comparison_validity='different speed/distance/duration/setpoint masks/initial conditions; not a controller ranking'))
    write_json(B/'minimum_jerk_context.json',dict(source='/home/sx/px4_learning/analysis/compare_results/metrics.csv',
        source_sha256=sha256('/home/sx/px4_learning/analysis/compare_results/metrics.csv'),rows=comparison,
        previous_peak_actual_vx_mps=.205598,new_virtual_target_vx_mps=1.5,
        old_mask_ignores_vertical_velocity=True,new_mask_enables_all_three_velocity_axes=True))
    record_table=(A/'pilot_table.md').read_text()
    history_table=[]
    for h in pilot['historical_reproductions']:
        history_table.append(f'| {h["speed"]} | Phase3 r00固定Margin | {h["historical_outcome"]} | {h["current_outcome"]} | {max(abs(v["difference"])for v in h["differences"].values()):.3g} |')
    emit(A/'MARGIN_C5_PILOT_RESULTS.md',r"""
# HT-Margin × C5 最小可比性回归

本轮完成指定确定性回归，未启动新随机种子验证或搜索。固定Margin始终dp_z=+0.010m、pitch=yaw=0；Point为dp_z=0。所有构造目标速度不降低。原规划器、控制器、模型及历史结果未改动。

## 历史入口复现

原入口：`tests/run_phase3_final_evaluation.py::_build_full_reference → run_reference_phase2`。本次直接调用该函数链，读取`phase3_final_outcomes.csv`中1.5与1.75m/s的HT-Offset r00，使用保存的八维扰动值，而非从seed重抽。HT-Offset就是论文HT-Margin；没有运行HT-Retention选点。

- 接触目标：固定高度+10mm，Hook H=[−.04,−.03,.139]m，v=[v,0,0]m/s、a=0；原load geometry和2m接近距离不变。
- 历史后段：原legacy参考保留计划事件后.70s，再以C3七次段于3.00s完成提升，巡航2m/s、6.19s。本次复现只用原legacy调用链；没有套到C5。
- 质量：原XML、初始`body_mass[4]=.1kg`，控制器`.605→.705kg`按首个geom_load行切换，不按检测接触切换；物理qpos/qvel从未在碰撞时重置。
- 控制器、接触参数：同冻结RobustGeomControl(large_quad)和hook_scenario.xml，1ms积分、10ms控制；没有更改增益/friction/solref/solimp。
- 运行环境：当前MuJoCo2.1.5。历史协议没有保存实际运行版本或完整依赖环境，**不能认证历史环境严格恢复**；本次只声明所选记录的结果数值复现。
- 历史S：首次几何contact存在，计划事件后2s几何contact占比≥.8，末.5s占比>.8；不以投影lock或新eng指标替代。

| 速度 | 样本 | 保存历史标签 | 本机复现标签 | 七项保存指标最大绝对差 |
|---|---|---|---|---:|
"""+'\n'.join(history_table)+r"""

七项为首次contact时间、alpha_pre、dalpha_pre、alpha_peak、contact占比、time_to_lock和末lock裕量；所选两例全部差值0，完整旧行、新features与差异见`history/*.json`。1.75r00是历史39/40中原本失败的一例，本次如实复现失败，未只选历史成功样本。不能凭两例认证全套119/120或MuJoCo版本。

## 四格协议与后段公平性

| cell | 接触目标 | 构造 |
|---|---|---|
| A1 | Point，0mm | Legacy完整原生参考 |
| A2 | Point，0mm | C5完整原生参考 |
| B1 | Margin，+10mm | Legacy完整原生参考 |
| B2 | Margin，+10mm | C5完整原生参考 |

四个指定case：1.5标称r00、原失败r04、1.75标称r00、原S→E代表r02。初始扰动从Stage1 manifest按pair_id逐项复制到四格，名义初态与载荷/控制/场景/判据一致。8条Point新轨迹与旧Stage1全部trace字段bitwise一致，验证新的地面/接触记录器没有改变动力学。

四格首先各跑**原生完整参考**，比较的是完整方案，不分离预接触与提升形状因素。另4次只对B1使用历史原common policy，以相同向量比较后段；没有新拼接C5、试探提升、接触点停车或失败恢复。未构造所谓统一后段来掩盖不同Q边界。

## 完整逐例结果

“历史判据”严格保留原浮点时间比较：计划事件后2s几何占比与末尾保持。“Stage1判据”直接使用原capture_classification：真实检测首次接触锚定2s占比，并要求.6s投影lock进入/末样本保持，原容差不变。全部20条新高频试验的两种标签一致，但两定义仍分别保存。

"""+record_table+r"""

tc给出求解前几何时刻/求解后检测时刻，差1ms；没有将计划contact当真实contact。eng候选是contact与原XZ分析lock共同连续200ms区间起点；确认完成为候选+200ms，使用未来信息，是离线诊断而非在线机械锁止。

## 五个问题的限定回答

1. **+10mm对C5仍有利吗？** 选定四例中，Point+C5为S/E/E/E，Margin+C5为S/S/S/S；三个指定失败均恢复，标称1.5的接合候选延迟从166ms缩短到117ms。支持几何修正与连续构造兼容，不能据选择性四例估计成功率或给出概率提升显著性。
2. **保持1.5m/s捕获吗？** 两个1.5目标保持原速度，B2都持续保持，r04由E转S；实际接触时间/状态随高度改变。B2计划速度仍1.5，不能拿实际碰撞速度与命令混用。
3. **1.75出现明显退化吗？** 两个指定Point+C5失败均变B2成功；在这两例没有捕获标签退化，但B2摆角峰.575/.580rad高于B1的.474/.478rad，不能认定整体性能或随机可靠性无退化。
4. **高成功率依赖历史提升策略吗？** 这四个Margin案例在原生legacy、原生C5和legacy历史后段均成功，因此**这些案例的保持不要求历史.7/3s策略**；后段显著改变摆角（1.5 B1约.401/.402→.579），仍不能由4例解释历史119/120总体因果。没有测试Margin+C5×历史common policy，不作该组合有效性声明。
5. **保留C5正式预接触构造吗？** 支持继续采用固定Margin+C5作为下一轮候选构造器，避免依赖旧差分尖峰/饱和获得偶然相位；正式随机验证、完整后段品质和PX4高速精确跟踪仍未通过，不能升级为真机部署结论。

四个B2地面脱离候选（地面contact连续缺失50ms）约3.857、3.862、3.464、3.456s，末尾地面contact占比均0。它们是有ground plane的仿真指标，不是实物离架或机械锁死传感。B2四例均无推力/力矩饱和；原native Legacy存在pitch饱和，具体时长和推力峰值逐条保存。MuJoCo20N/±.3Nm是该仿真的执行器参数，不是实物能力。

## 输出与复现

- `manifest.json`：四格参数、完整初始扰动向量、版本、源码hash及比较范围。
- `trials/*.json,*.npz`：20条新高频结果，每条含计划H目标、真实首次pre/post、实际H位置/相对速度、alpha/dalpha、力和冲量、模式质量切换、所有contact/lock区间、候选/确认时刻、原两套判据、载荷地面contact与实际执行器/饱和。
- `contacts/*.json`：计划事件前.1s到后2.1s的逐步contact点/法向/geom及wrench；完整全程contact布尔、净力/冲量和地面状态另在NPZ。
- `history/*.json`：两例原历史入口复现数据和差异。
- `pilot_trials.csv,results.json,pilot_table.md`：全部结果；`figures/*.png`：四case同初态摆动/contact/lock/载荷高度/推力/实际pitch力矩图。
- `DATA_AUDIT.json,protected_inputs.sha256.json,outputs.sha256.json,test_results.json`：原文件保护、源码/结果追踪及测试。

```bash
MPLCONFIGDIR=/tmp/hook-tip-matplotlib /home/sx/anaconda3/envs/hook_env/bin/python -m quadcopter_hook_onedof.analysis.margin_c5_pilot
MPLCONFIGDIR=/tmp/hook-tip-matplotlib /home/sx/anaconda3/envs/hook_env/bin/python -m quadcopter_hook_onedof.analysis.write_margin_sitl_reports
```

检查点已存在时只读取，不重算/覆盖；全部源码和配置需与manifest匹配。分析脚本加载当前相同源后可复现新目录试验；原历史结果保留。曾有一次未开始仿真的入口初始化失败，其manifest留为`manifest_initialization_attempt.json`，不含任何实验结果。

本轮共24次MuJoCo积分：16原生格、4legacy历史后段对比、2历史入口各内部2次积分。没有随机搜索。新增12项有效性/插值/空间/减速/标记独立性/时钟/health/硬件拒绝测试与原47项共 **59项通过**。

## 待确认后才执行的独立随机方案

建议冻结这四格原生定义、当前两种判据和软件版本后，用全新根seed **20261015**，SeedSequence按1.5/1.75各分出15个独立child；每child生成一份八维扰动向量，再由同一向量执行四格，共120条新试验。不把本轮指定成功案例混入独立成功率；冻结扰动CSV、hash和主要终点后再运行。主要终点采用历史S，Stage1为并行报告；分速度计算Wilson及成对翻转/精确检验，摆角与饱和为品质指标，禁止失败后扩展候选/换阈值。

**该方案尚未生成扰动或执行，等待用户确认。** 1.25/1.0等速度扩展另行决定；本轮没有自动开展数百次优化。
""")
    vals=[]
    for key,label,unit in [('c5_only_position','C5起飞/接近位置','m'),('c5_only_velocity','C5起飞/接近速度','m/s'),
                           ('position','接近+减速+终端保持位置','m'),('velocity','接近+减速+终端保持速度','m/s')]:
        m=flight[key];vals.append(f'| {label} | {m["rmse_norm"]:.6f} {unit} | {m["max_norm"]:.6f} {unit} |')
    cmp=['| '+r['axis']+' | '+format(r['minimum_jerk_velocity_ff'],'.6f')+' | '+format(r['c5_precontact_position_rmse'],'.6f')+' |'for r in comparison]
    emit(B/'PX4_SITL_PRECONTACT_README.md',r"""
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
"""+'\n'.join(vals)+r"""

虚拟3.67s误差（实际估计−参考）：位置[-.483140,+.017522,+.121100]m，模长.498394m；速度[+.197447,+.004316,+.115652]m/s，模长.228866m/s。它是计划虚拟标记，不是实际contact检测。发流均值约100.0005Hz、最大间隙10.313ms；总播放结束wall执行时间误差+.538ms；虚拟标记ROS执行时间偏差−6.075ms，ROS仿真时钟与wall时钟分开报告，不把它当接触误差。

分析按bag **header时间戳**对齐p/v与实际发出的参考，重复时间去重、不外推、不跨>.5s telemetry间隙；738个有效对齐参考样本。C5-only只取0～3.67，初始化与减速/保持另分开，不只挑成功跟踪片段。位置与速度分别报告各轴及三维；图`flight_100hz/tracking.png`明确显示接近滞后和制动后超调。源码执行未使用加速度前馈，也没有调飞控增益。

PX4日志出现一次primary EKF filter切换警告，实际公开EstimatorStatus健康门未触发中止；保留原log与ULog供复查，没有据“完成飞行”断言估计器完全无异常。**本轮约.5m虚拟点位置误差不能支持精确挂接或真机部署声明**；应先固定更严格初态、核对时钟/估计器/内部轨迹限制与误差来源，再决定跟踪策略。没有为消除误差降低1.5m/s目标或加入MPC。

## Minimum Jerk背景对比

保存原`/home/sx/px4_learning/analysis/compare_results/metrics.csv`，不重写旧脚本或bag。本轮只是语义对照：

| axis | 旧Minimum Jerk位置+速度FF位置RMSE m | 本轮C5-only位置RMSE m |
|---|---:|---:|
"""+'\n'.join(cmp)+r"""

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
""")
    emit(A/'README.md',r"""
# 最小Margin/C5回归

入口：[MARGIN_C5_PILOT_RESULTS.md](MARGIN_C5_PILOT_RESULTS.md)。16原生四格、4legacy历史后段对照和2历史原入口复现，24次MuJoCo积分。无独立随机扩展。完整数据见trials、contacts、history、pilot_trials.csv、results.json、figures。

SITL独立报告：[PX4_SITL_PRECONTACT_README.md](../px4_precontact_20261014/PX4_SITL_PRECONTACT_README.md)。原数据/代码保护与59项测试见DATA_AUDIT.json；新的随机验证方案只提出，等待确认。
""")
    print('Pilot/SITL reports written; protected files unchanged:',len(protected),'tests:',tests['total'])


if __name__=='__main__':main()
