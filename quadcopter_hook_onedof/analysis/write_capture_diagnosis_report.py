"""Reproduce Chinese diagnostic reports from independently stored analysis."""
import csv
import json
from pathlib import Path
import platform

import mujoco
import numpy as np
import scipy

from quadcopter_hook_onedof.analysis.capture_diagnosis import OUTPUT,INPUT,wilson
from quadcopter_hook_onedof.analysis.trajectory_feasibility import digest
from quadcopter_hook_onedof.analysis.mujoco_stage1_validation import write_json


def read(name):return json.loads((OUTPUT/name).read_text())
def emit(name,text):(OUTPUT/name).write_text(text.strip()+'\n',encoding='utf-8')
def ms(value):return '未满足/右删失'if value is None else f'{1000*value:.1f}'


def main():
    rows=list(csv.DictReader((OUTPUT/'main_trial_joint_states.csv').open()))
    stats=read('timing_sensitivity.json');events=read('event_episodes.json')
    replay=read('contact_replay_summary.json');eventmap={r['trial_id']:r for r in events}
    preservation=read('protected_inputs.sha256.json')
    changed=[name for name,sha in preservation.items()if not Path(name).is_file()or digest(Path(name))!=sha]
    if changed:raise RuntimeError('Protected input changed: '+str(changed))
    model=mujoco.MjModel.from_xml_path(str(INPUT.parents[2]/'assets/hook_scenario.xml'))
    env=dict(python=platform.python_version(),mujoco=mujoco.__version__,numpy=np.__version__,scipy=scipy.__version__,
        model_timestep=model.opt.timestep,integrator=int(model.opt.integrator),solver=int(model.opt.solver),
        iterations=int(model.opt.iterations),tolerance=float(model.opt.tolerance),
        hook_geom_friction=model.geom_friction[3],hook_geom_solref=model.geom_solref[3],
        hook_geom_solimp=model.geom_solimp[3],hook_geom_condim=int(model.geom_condim[3]))
    write_json(OUTPUT/'DATA_AUDIT.json',dict(protected_files=len(preservation),changed_files=changed,
        all_main_traces_verified=128,independent_replays_bitwise_verified=6,
        original_core_and_results_unchanged=True,environment=env,
        execution_scripts=['analysis.capture_diagnosis','analysis.replay_capture_contacts',
                           'analysis.audit_capture_factorization','analysis.write_capture_diagnosis_report'],
        tests=read('test_results.json')))

    emit('HISTORICAL_EXPERIMENT_AUDIT.md',r"""
# 历史高成功率实验溯源

本报告依据保存的原始表、pickle、冻结协议和实际调用链。原始文件均未改动；933 个输入文件的 SHA-256 复查见 `DATA_AUDIT.json`。文中路径相对于 `quadcopter_hook_onedof/`。

## 名称与结果来源

| 实验 | 入口 / 原始数据 | 保存结果及真正含义 |
|---|---|---|
| Phase 1 | `tests/test_hook_tip_flatness_phase1.py`；`tests/data/simu_phase1_hook_tip_flatness.pickle`、`simu_phase1_hook_tip_supplements.pickle` | 1.5 m/s、15 个随机扰动：COM 14/15，COM 固定 x 偏置 15/15，单点 Hook-tip 10/15。不是 HT-Margin 的结果。 |
| Phase 2 | `tests/test_hook_capture_phase2.py`；`phase2_capture_state_rows.csv` | 60 行混合标称、扰动、速度扫描、消融；不能把 19 行混合单点样本当独立同速度成功率。首次接触、实际状态和锁区分析均来自 MuJoCo。 |
| Phase 2 区域 | `test_hook_capture_boundary_phase2.py`、`test_phase2b_capture_region.py`；`phase2_capture_boundary_rows_v2.csv`、`phase2b_capture_region_rows.csv` | 边界网格/局部重复/后续区域学习是开发数据，不是独立验证。命令窗口与实现的实际四维捕获状态是两层对象。 |
| Phase 2C / HT-Window | `tests/test_hook_capture_phase2c.py`；`phase2c_four_method_rows.csv` | 15 个扰动：COM 14/15，COM 固定偏置 15/15，HT-Point 10/15，capture-window 15/15。窗口中心 `(dp_z,vn,vt)=(0,0.7,0.15)`；Hook-tip 命令速度模长 **0.715891 m/s**，不是 1.5 m/s。 |
| 论文 HT-Margin | `tests/plot_paper_fig7_independent_evaluation.py::DISPLAY_NAMES`；`run_phase3_final_evaluation.py`、`phase3_final_protocol.py`；`phase3_final_outcomes.csv` | **HT-Margin 对应固定 `HT-Offset`，高度 +10 mm、pitch/yaw=0**。1.25/1.5/1.75 m/s 为 40/40、40/40、39/40。119/120 是三个速度的描述性汇总，不是一个速度的成功率。 |
| HT-Retention | 同一 Phase 3 冻结入口；`phase3_final_selections.csv`、`phase3_final_rollouts.csv` | 另一个逐次候选模型回放与冻结评分策略，也为 40/40、40/40、39/40。111/120 选 +10 mm、零角度；1.5 m/s 全部选同一 +10 mm。不能把固定 Margin 的高成功率归功于在线选点。 |
| 当前主复验 | `analysis/mujoco_stage1_validation.py`；`stage1_revalidation_20261014/trials/` | 固定单点 dp_z=0、目标速度 `[1,1.25,1.5,1.75]`，每速度 1 个标称+15 随机，两构造器共 128 次；未使用窗口、Margin 或 Retention。 |

Phase 2C 的显式 `capture_velocity` 覆盖了默认 `target_speed * travel_dir`，并通过水平速度模长重新决定接近/提升时间。参数表仍出现 `target_speed=1.5` 不代表真实终端命令速度为 1.5。Phase 2C 还用 capture-window 标称真实首次接触相对规划事件的插入延迟校准其期望接触时刻，不能把校准后的误差当作当前单点计划时刻误差。默认 hold_duration=0，没有另加保持段。

## 配置逐项比较

| 项目 | 历史 HT-Margin / Phase 3 | 当前 legacy / C5 主试验 | 可比性 |
|---|---|---|---|
| 构造器 | 原 `construct_cable_equivalent_hook_tip_reference`，五次 PVA | legacy 同函数；C5 新 11 次 Hermite+解析重建 | legacy 源码一致；C5 是实验因素 |
| 捕获几何 | x=-40 mm，y=-30 mm，高度 margin=-30 mm，另 **dp_z=+10 mm** | x/y/margin 相同；**dp_z=0** | 捕获目标不同 |
| Hook 终端状态 | speed=v，方向 +x，a=0；Margin tip z=0.139 m | speed=v，+x，a=0；Point tip z=0.129 m | 速度不变，但高度改变捕获路径 |
| 起点、接近距离、终点 | Q 起点 [-2.04,0.001,0.5] m；距离 2 m；原 Hook 提升距离 2 m、Q 高度 1 m | 名义起点/距离相同，Margin 接近高度更高；主试验原提升+巡航 | 初始名义 Q 相同，路径和后半段不同 |
| 后接触参考 | 计划事件后先保留 0.70 s，再以 C3 七次曲线于 3.00 s 完成提升，2 m/s 巡航 | 原 legacy 全后段或 C5 全后段；约 1.07～1.34 s 提升 | 2 s 接触占比和终端判据可能受其影响 |
| 控制器 | RobustGeomControl(large_quad)：k_r=6,k_v=3,k_R=1.7,k_w=0.2,k_i=0；delta_r=delta_R=0 | 同源码与参数 | 冻结哈希一致；实际输入响应不同 |
| 质量 | XML load1 原 0.06 kg，初始化 body_mass[4]=0.1；控制器 .605→.705 kg | 同初始化及计划 geom_load 行切换 | 计划切换而非真实检测触发；没有碰撞状态重置 |
| 模型与接触 | `hook_scenario.xml`，1 ms；没有显式自定义 friction/solref/solimp | 同 XML；本次运行 MuJoCo **2.1.5** | 冻结 XML、模型网格、控制代码均匹配；历史真实运行版本未保存，默认求解器跨环境不能认证相同 |
| 初始扰动范围 | 各位置±10 mm；各速度±0.03 m/s；pitch±2°；Hook alpha±3°，初始角速度 0 | 同范围与分布 | 范围一致，随机向量不同 |
| 随机协议 | 最终种子 20261118，SeedSequence 分出 120 子种子，每速度 40 独立扰动，四方法内配对 | 根种子 20260714，一个流依次给四速度各 15 个扰动，两方法内配对 | 不同种子/样本量；当前每速度另加非随机标称 |
| 成功条件 | 首次几何 contact 存在；**规划事件**后 2 s contact 占比≥.8；末 .5 s占比>.8 | 主标签另外要求真实首次接触后 .6 s 锁区进入且末样本仍在；contact 占比锚定**真实检测首次接触** | 定义不是逐字相同；128 次主标签与兼容标签恰好一致，仍不应改历史标签凑口径 |
| 力/冲量指标 | 10 ms site Jacobian 最小二乘重建全模型 qfrc_constraint 的等效力 | 1 ms `mj_contactForce` 匹配 hook-payload 对的实际净力和冲量 | 不可混用力峰值和冲量数值 |
| 命令 vs 实际状态 | 终端命令；窗口/Retention 描述符来自模型实现/预测的实际接触或锁区状态 | 单点命令；JSON 保存真实同步 pre/post，实际 H-tip 速度单独计算 | 命令速度不能冒充实际首次接触速度 |

Phase 1 的 `success` 使用旧等效力超过 0.2 N 的 2 s 占比，不要求末 .5 s 保持；Phase 2/2C/3 则使用几何 contact 占比和末尾保持。Phase 1 高成功率与后续持续捕获必须分开。

## 相同 seed 也不是相同扰动

从保存的 Phase 1 `compact_results` 核对：历史 1.5 m/s 的 15 个扰动向量，与当前 **1.0 m/s** 的 15 个向量逐项相同；与当前 **1.5 m/s** 同编号向量为 **0/15** 相同。当前 1.5 m/s 消耗的是第三个 15 次随机块。旧 10/15 与当前 legacy 随机 12/15 因而不是原来的同一组回放。

名义 Phase 1 单点参考与当前 legacy 形状和目标一致，位置/速度/加速度数组并非bitwise相同，最大绝对差分别约1.78e−15 m、1.11e−13 m/s、9.99e−12 m/s²（浮点计算精度量级），见 `phase1_reference_and_rng_audit.json`；Phase 3 的全部冻结源文件哈希核对通过，见 `historical_frozen_source_verification.json`。这些证明代码/部分参考可追溯，并不证明不同随机协议和历史运行环境严格一致。

## 审计结论

历史 Margin 高成功率由 **区域分析支持的固定高度修正** 获得独立验证；当前在未经该修正的单点上比较连续性因素。Phase 2C 则改变了终端速度矢量和时序。规划策略、扰动向量、样本量、后段参考、统计标签及未记录的历史运行环境共同使两批结果不满足严格配对条件。现有数据不能把差异唯一归因于 C5，更不能称 C5 毁掉了 Margin 策略。历史独立评价也没有证明 Retention 比固定 Margin 更可靠。

Phase 2 区域开发种子 20260922；多速度 Retention 开发种子 20261008。开发网格的训练诊断 8/8 不作为最终独立成功率。`aborted_phase3_final_v1_preoutcome/` 是无最终结果的弃用版本，未纳入本审计。
""")

    emit('C5_CHANGE_AUDIT.md',r"""
# C5 源码与实际响应审计

审计函数均只读；没有修改控制器、模型、原版/C5构造器或 CSV。以 1.5 m/s 标称为主要证据；原来全部解析边界状态另存 `boundary_state_source_audit.json`。

## A–H 修改链路

| 类别 | 原函数/新函数 | 变化及影响 |
|---|---|---|
| A 边界条件 | 原 `construct_cable_equivalent_hook_tip_reference` / 新 `make_segments` | 保留每个 Hook-tip p/v/a 端点；共享 jerk/snap/五阶导数设零。捕获 H=[-.04,-.03,.129]、v=[1.5,0,0]、a=0 不变；该零高阶约束不是原来五次多项式的端点高阶状态。 |
| B 多项式 | `_quintic_segment` / `HermiteSegment.__post_init__,evaluate` | 原 5 次 PVA Hermite→11 次 C5 Hermite；Bernstein 控制点由新端点约束重算。整个段内形状都改变，不能称只修三处采样点。原 `_cubic_segment` 是 PV 消融分支，不是当前主工况；C5仅接受 PVA。 |
| C 时间 | 原各段 `arange` / `sample_segments` | 旧理论 `[1,2.666667,1.142857,6.19]` s；各段拼接的 CSV/控制边界 1、3.67、4.82 s。新把多项式本身时长设为 `[1,2.67,1.15,6.19]`，再采全局 10 ms 网格。控制边界相同，理论时钟一致化。 |
| D 求导 | 原 `cable_equivalent_quad_reference` / 新 `reconstruct_analytic` | 原 Q 位置拼接后全局两次 gradient；新使用 H 到五阶解析重建 Q 到三阶。旧接触后状态会参与接触前两侧差分样本；新消除此数值污染并修复真实 Q 速度跳变。 |
| E 虚拟绳 | q=−(H''+g e3)/norm | 公式与长度 L=.509、固定侧偏置 b 未变；H'' 的段内形状改变，q段内不同，共享边界 q=[0,0,-1] 不变。C5连 q 的前三阶导数；虚拟绳不是实际被动 Hook 姿态传感值。 |
| F 质心参考 | Q=H−b−Lq | Q p/v/a/jerk 曲线改变；接触参考 Qv 原有限差分≈[1.286406,0,.000062]→[1.5,0,0]。这不是降低/改变 Hook-tip 1.5 m/s目标，而是改变 Q 重建导数。 |
| G 实际 Hook | 仿真同一个 `rollout`、控制器和扰动 | qpos/qvel 连续积分，真实 H 的位移/速度、alpha/dalpha/pitch、接触时间随新的输入响应改变。没有直接给实际 Hook 强行设为新参考。 |
| H 后段 | 原提升五次 / 新提升十一阶 | 相同空间端点、终端 2 m/s和大致时长；垂直/水平加速幅值和相位改变。C5不是只修预接触。success/failure 分支能力保留，主试验仍按计划走 success 后段，并非已实现在线抓取判断。 |

`capture_tip_from_nominal_geometry`、`_rot_z`、几何常量、`cable_equivalent_tension` 的名义关系没有修改；没有把真实碰撞当成平滑运动。原函数忽略 init_pos_load 的 z 行为也保留，本次只提出审计提醒，不改核心。

## 为什么只保持 Hook-tip PVA 不够

固定 yaw，令 w=H''+g e3，r=norm(w)，n=w/r，P=I−nnᵀ，Q=H−b+Ln。则

```
n'  = P H''' / r
n'' = P H'''' / r − 2(r'/r)n' − n||n'||²
Q'  = H' + L n'
Q'' = H'' + L n''
```

所以横向 Hook jerk 跳变导致真实的名义 Q 速度跳变；snap 不匹配影响 Q 加速度。旧三个理论连接的 Q 速度跳变分别 0.065668、0.184843、0.119175 m/s。大差分加速度含真实连接缺陷的离散表现和取整时钟/跨段差分污染，不能统称无害伪尖峰。C5在非奇异重建下令 H0…5 及 Q0…3 连接；原峰值 20.923/39.575 m/s² 消失，但段内速度/加速度包络仍可能上升。

## 实际 pre-contact 角速度差异的时序证据

| 1.5 m/s 标称，真实首次求解前 | legacy | C5 |
|---|---:|---:|
| 几何求解时刻 / 检测时刻 s | 3.668 / 3.669 | 3.667 / 3.668 |
| alpha rad | .039180 | −.000551 |
| dalpha rad/s | 3.525068 | .011944 |
| pitch rad | −.036658 | −.005631 |
| 实际 H-tip vx m/s | 1.503433 | 1.506629 |
| 初次 contact 的法向相对速度 m/s | 1.267628 | 1.292850 |

旧轨迹在 **物理 3.651～3.670 s**（参考行 3.65/3.66 s）已发送异常负 x 加速度。标称实际接触前的记录中：Q ax=-11.980436、随后 -7.427556 m/s²；pitch 力矩命令约 −1.292434、−.716247 Nm，执行器实际限幅 −.3 Nm。首次几何碰撞发生在 3.668 s，因此碰撞前已有 **17 个饱和积分步**。接触前 .01 s dalpha≈1.472912，首次前上升到3.525068，而 .02 s 前只有 .028919。C5同窗口 ax≈.00167→.000429，命令约 .000678→.000741 Nm，未饱和，dalpha≈.016804→.011944。

起飞连接还在 legacy 的 1.011～1.030 s 引发 20 个饱和步；全预接触共37步，C5为0。`nominal_precontact_response.json` 保存这些时间，图 `c5_actual_precontact_and_response.png` 给出同步 pre-state 时钟。

**数据支持的链条**：旧跨段差分异常在计划接触前进入前馈控制→姿态指令/力矩饱和→被动 Hook 随机体响应迅速改变角速度。C5通过新的全段参考与解析连续重建消除了这一刺激。实际角速度大差异不能归因于后来首次碰撞或后来提升，因为在碰撞前已经存在。尚未做“只换差分”“只修高阶边界”“只换十一阶形状”的分因子干预，不能断言某一个代码更改独占全部因果贡献；较早起飞/接近形状也会改变残余摆动。

## 后接触高摆角的证据与限制

标称首步净冲量模长 legacy .000237375、C5 .000253081 N·s，C5略大；前50 ms净矢量积分模长 .0157378→.0128953 N·s，摆角峰值 .202338→.145806 rad。这是软接触/前50 ms窗口统计，**不是完整碰撞冲量的隔离测量**：计划提升已在3.671 s应用，和碰撞演化重叠。

随后 .05～.6 s 摆角峰值 .424402→.504483；.6～2 s .354487→.552114。全2 s峰值由首次后 .365 s 改成1.073 s、负摆动峰，增加约30%。C5早段 vz峰值 .8314 vs旧 .5921 m/s、az峰值3.0297 vs1.5958 m/s²，输入相位改变。

已有32次提升诊断不能作为新方法成功率：迟置 .7 s/总3 s版本16/16失败，存在参考 vx反向；保留前 .1 s、原总提升时长版本14/16成功且到拼接前实际状态逐位一致，标称峰值 .525592（仅比C5降低4.8%，仍高于旧版），峰时移到 .373 s。它支持后段形状影响峰值和相位，却没有证明提升是唯一来源，也不能从低初始冲量直接推断最终低摆角。

## 图与可复核数据

- `figures/c5_hook_and_virtual_cable.png`：H p/v/a及虚拟绳方向，标记三个阶段边界。
- `figures/c5_quad_reference.png`：Q p/v/a，标记1、3.67、4.82 s。
- `figures/c5_actual_precontact_and_response.png`：同真实时钟下参考、力矩及实际 Hook响应。
- `reference_parameter_audit.json`、`boundary_state_source_audit.json`、`nominal_precontact_response.json`：参数、两侧极限和实际状态；后接触曲线另见六例接触演化图和原 Stage-1 图。
""")

    thresholds=[]
    for v in ('1','1.25','1.5','1.75'):
        a=stats[v]['threshold_groups']
        for convention in ('recorded_raw_strict','detected_1ms_resolution','solver_geometry_1ms_resolution'):
            b=[r for r in a if r['convention']==convention and r['subset']=='all_descriptive']
            near=next(r for r in b if r['within_5ms']);far=next(r for r in b if not r['within_5ms'])
            thresholds.append(f'| {v} | {convention} | {near["successes"]}/{near["trials"]} | {far["successes"]}/{far["trials"]} |')
    correlations=[]
    for v in ('1','1.25','1.5','1.75'):
        for r in stats[v]['correlations']:
            if r['method']=='within_speed_both_methods'and r['x']=='abs_et_detected_s'and r['y']in('success','alpha_peak'):
                rho=r['spearman_random_only'];ci=r['random_pair_bootstrap_95_percentile']
                correlations.append(f'| {v} | {r["y"]} | {"未定义"if rho is None else f"{rho:.3f}"} | {"未定义"if ci is None else f"[{ci[0]:.3f}, {ci[1]:.3f}]"} | {r["bootstrap_valid"]}/400 |')
    rates=[]
    for v in ('1.0','1.25','1.5','1.75'):
        for method in ('legacy','c5_continuous'):
            a=[r for r in rows if float(r['speed'])==float(v)and r['method']==method and int(r['repeat'])>0]
            k=sum(r['success']=='True'for r in a);ci=wilson(k,len(a))
            rates.append(f'| {float(v):g} | {method} | {k}/{len(a)} | [{ci[0]:.3f}, {ci[1]:.3f}] |')
    emit('CONTACT_TIMING_SENSITIVITY.md',r"""
# 接触时序敏感性：128 次主试验

所有结果使用保存的真实首次接触，未改成功标签；每速度16对以内两构造器有依赖，包含1个非随机标称。主表 `main_trial_joint_states.csv` 保存命令、检测、几何时刻和首次真实同步状态；图按速度独立，S绿色、E红色，legacy圆点、C5三角；成对变化图紫色为结果翻转。

## 时间口径与5 ms边界

`t_c,geometry=first_contact.solver_geometry_time_s` 是本次 mj_step 使用的前状态几何时刻；`t_c,detected` 是求解/积分后记录 contact 时的 data.time，两者相差1 ms。`t_c,d=planned_contact_time_s` 是参考行时刻；控制应用晚1 ms另记，不能把该时间偏移自动解释为碰撞预测误差。无步内根定位，真实首次表面触碰只能定位在1 ms分辨率内。

原字段 `metrics.first_contact_delay_s` 的浮点原值直接用于 `abs(e)<=.005`，复现原讨论。另给出与1 ms记录精度相容的边界容差以及几何时钟；没有修改原记录。

| 速度 m/s | 口径 | abs(e)≤5 ms成功/总数 | >5 ms成功/总数 |
|---|---|---:|---:|
"""+ '\n'.join(thresholds)+r"""

1.5 m/s 中 `v1.5_r04_legacy` 是失败，原检测误差 **−0.005000000000292548 s**。原严格浮点比较把它分到>5 ms，产生25/25与2/7；按采样精度应纳入≤5 ms，成为25/26与2/6。几何时钟的25/25与2/7又是不同的成员划分。1.75 m/s原比较8/16与8/16同样不等于容差处理的分组。完整边界样本见 `threshold_boundary_samples.json`。5 ms是探索性切分，不能作为安全或捕获保证。

1.25 m/s仅 `v1.25_r15` 这一对成功：legacy检测误差+13 ms/几何+12 ms，C5检测+14 ms/几何+13 ms。同一个扰动对的两个成功不是两次独立发现。1 m/s没有成功，成功相关系数不可计算。

## 描述性关联和不确定性

不混合四速度。下表用每速度随机15对、30条相关观察作描述，bootstrap按整对重抽400次；标称排除。函数对常数结果给出未定义，不填0。每方法独立相关及signed误差、法/切向速度、alpha/dalpha、pitch、冲量联合结果均在 `timing_sensitivity.json`。

| 速度 | abs检测误差关联量 | Spearman随机样本 | 成对bootstrap百分位区间 | 非退化重复数 |
|---|---|---:|---|---:|
"""+ '\n'.join(correlations)+r"""

**区间限制**：包含零成功或全成功的重抽样对二元相关系数未定义，表中的区间是对非退化重抽样的条件区间。尤其1.25只有一个成功扰动对，不能把其正相关区间当可靠显著性证据。400次bootstrap仅用于探索性不确定性展示，未进行阈值预注册或多重比较校正。该区间也不控制方法切换造成的混杂。

单方法的随机试验成功率及Wilson 95%区间（每速度方法独立15个扰动；两个方法区间不能当作独立差异检验）：

| 速度 | 方法 | 随机成功/15 | Wilson 95% |
|---|---|---:|---|
"""+ '\n'.join(rates)+r"""

## 数据支持什么

1.5 m/s较大abs误差与失败相关；方法内几何误差与成功的随机Spearman为legacy约−.701、C5约−.546。较早/较晚触碰都同时对应不同Hook相位、初始扰动、法/切向速度和参考控制刺激；不能把时间单独当作干预变量。摆角与abs误差的关系弱于成功标签：随机合并两方法rho≈.209，区间跨0。

1.75 m/s的随机合并rho≈−.131、区间跨0，原5 ms切分两组成功率相同；标称C5在几乎零检测误差下失败，legacy约−7 ms反而成功。其预接触dalpha、接触/再接触几何以及提升形状明显不同。数据否定“所有速度误差越小越能捕获”的当前证据说法，但小样本也不能证明时间在该速度完全没有作用。

1.25的大正延迟成功与1.5的关系方向不一致，符合速度条件化的捕获状态区域/相位解释，不支持普适5 ms阈值。已有Phase4C受控等待相位探索报告可支持相位参与的假设，但该报告属于另一协议，不能用于确证当前C5的独立因果作用。

若下一步验证时序因果，应冻结参考、物理初态和判据，只施加可审计的计划相位/等待因素，记录实现的接触状态并成对比较。此阶段没有实施这样的新试验，更没有按失败结果调整阈值或扰动。

## 图表

每速度三个PNG：`speed_*_timing_joint_states.png`、`speed_*_signed_and_joint.png`、`speed_*_paired_changes.png`，分别覆盖绝对误差/摆角、实际首次联合状态与signed误差、成对legacy→C5变化。用于显示标称与随机样本的描述性分布；正式统计另排除标称。
""")

    eventtable=[];casetable=[]
    for case in replay['cases']:
        e=eventmap[case['trial_id']]
        confirmation='无'if e['t_eng_confirmation_s']is None else format(e['t_eng_confirmation_s'],'.3f')
        eventtable.append(f'| {case["trial_id"]} | {e["tc_geometry_s"]:.3f} / {e["tc_detected_s"]:.3f} | {ms(e["lock_delay_s"])} | {ms(e["engagement_delay_s"])} | {ms(e["lift_delay_s"])} | {confirmation} |')
        gap=case['early_gaps_peak_hook_surface_distance_m']
        departure='无'if case['ground_contact_absence_candidate_s']is None else format(case['ground_contact_absence_candidate_s'],'.3f')
        casetable.append(f'| {case["trial_id"]} | {case["outcome"]} | {gap*1000:.2f} | {departure} |')
    emit('CONTACT_EVOLUTION_ANALYSIS.md',r"""
# 首次碰撞、分离、再接触与稳定接合

复用全部128个1kHz NPZ；仅为缺失的连续接触点/法向/表面相对速度补充6次独立确定性回放：1.5标称成功、1.5 r04两方法失败、1.75标称legacy成功→C5失败，成对初态与原试验相同。回放没有新参数点或选优。

## 定义和数据时钟

- t_c：首次hook0–(hook1/load1)几何contact，分别存几何和检测时钟。所有本节事件差值统一在**几何/pre-state时钟**，检测区间另列。
- t_lock：首次 H-tip 在原局部XZ分析锁区的严格内部：x∈(5,45)mm，z∈(−55,−5)mm。原判据忽略y，不能把进入这个投影矩形当作力学锁死。
- t_recontact：每次接触间断后新contact区间起点；所有起点/持续时长/间隙逐次保存在 `event_episodes.json`。
- t_eng：本次新的**离线诊断**，contact存在与上述lock同时连续保持200ms的第一个区间起点。样本代表[state_t,state_t+1ms)；确认完成是起点+200ms，必须看未来，不是当时在线确认。未满足记null/右删失，不用仿真末尾时间伪装接合时刻。该条件不是原成功标签，也不承诺终端机械保持。
- t_lift：规划参考提升开始；另存首次控制应用时刻（计划+1ms）。所有主试验继续按计划提升，并未等待t_eng。

| 代表工况 | 首次几何/检测 s | lock−tc ms | eng候选−tc ms | 计划lift−tc ms | 事后确认 s |
|---|---|---:|---:|---:|---|
"""+ '\n'.join(eventtable)+r"""

全128次事件表在 `event_times.csv`。1/1.25/1.5/1.75 m/s满足上述200ms条件分别0/2/27/16次；在本批数据恰好与最终S数量相同，**不是通过该条件重新定义了S**。1.5满足者的候选延迟范围134～171ms、中位154ms；1.75为119～139ms、中位126.5ms。几何时刻和检测时刻都保留，不把计划时刻当实际时刻。

## 1.5 m/s C5标称：还原3.668～3.834 s

| 区间事件 | 原检测时钟 | 求解几何时钟 | 接触支撑时长/间隙 |
|---|---|---|---|
| 首次接触 | 3.668～3.722 | 3.667～3.721 | 55ms（按样本积分区间计） |
| 首次间隙 | 3.723～3.749的非contact样本 | 3.722～3.748 | 27ms |
| 第二次接触 | 3.750～3.793 | 3.749～3.792 | 44ms |
| 第二次间隙 | 3.794～3.833的非contact样本 | 3.793～3.832 | 40ms |
| 长期第三次接触 | 3.834至仿真结束11.011 | 3.833至最后pre-state11.010 | 7.178s |
| 首次进入分析锁区 | 同步pre-state为3.784 | 3.784 | 比首次几何晚117ms，在第二次接触附近 |
| 接合候选/未来确认 | 3.833 / 4.033（统一几何时钟） | 同左 | 晚166ms，再观察200ms |

lock在第二个间隙中仍保持正值，直接说明分析锁区与接触布尔不是同一事件。legacy标称为56ms首次contact、27ms间隙、39ms第二段、38ms间隙，再从几何3.828/检测3.829长期保持；eng候选晚160ms、确认4.028 s。

## 接触面机制的直接证据

原NPZ有H-tip局部位置、同步世界速度、净接触力、contact/lock；只有首次contact点和法向，没有连续contact.pos/frame。因此原接触次数不够证明滑动。新独立回放保存每一个匹配geom对的点、法向、接触坐标系力、世界力与逐步冲量，并用接触点Jacobian和**pre-step qvel**计算双方表面相对速度。read-only观察器附在既有mj_step调用后；每一条已存trace数组，包括qpos/qvel、控制、执行力和净contact力，均与原NPZ **bitwise相同**，才接受新日志。

初次接触发生在无人机hook0的stem/邻接胶囊(geom3/4)与载荷hook1上侧弯曲胶囊geom15附近；并非H-tip site自身接触。局部初次contact点约x=−.52～−1.24mm、y=−16.46mm、z=−16.12～−16.54mm；此时H-tip site投影尚在锁区外。可描述“先发生外部部件碰撞，再进入分析锁区”，但分析box不是挂钩内外壁模型，不能仅靠x<5mm严格认定某个机械外壁/内壁。

标称C5首段同geom3–15接触点路径约11.78mm、净位移10.63mm，切向表面相对速度中位.134m/s；geom4–15约11.63mm、中位.147m/s。变化法向和非零切向相对运动支持首个接触段存在沿胶囊表面的滑移/滚滑。contact.pos是几何最近位置而非固定材料标记；多contact并存、geom切换及胶囊曲率仍使“唯一材料点沿某条边”的路径不能确定。CSV和3D图保留局部XYZ、每个geom pair和法向，没有跨间隙连接为假连续轨迹。

挂钩所有5×8 capsule对的有限轴段距离减半径，给出独立的最小表面间隙。平行/内部交叉/端点情况有单元测试。标称C5两个无contact段最大正间隙约 **14.45mm**，持续27/40ms，远超过单步1ms。这是显著真实几何分离；不支持“全过程始终贴边连续滑入”的强说法。初段滑移、真实脱离、再次碰撞、再进入并最终保持是更符合记录的描述。

| 代表工况 | 原终端标签 | 首次后0.2s无contact段最大挂钩表面间隙 mm | payload无地面contact≥50ms候选 s |
|---|---|---:|---|
"""+ '\n'.join(casetable)+r"""

1.5 r04的两个版本都在首碰撞后进入分析锁区，但第二段之后没有足够长的joint contact+lock，分别约几何3.826/3.790后不再形成长期contact，锁区又在3.903/3.853退出。失败发生于已经按计划开始的提升过程中，**未证明先稳定锁死再被提升甩脱**。1.75标称legacy第三次接触长期保持，而C5第三段仅37ms，随后失去保持；其计划时间误差近0也没有挽救捕获。二者初始滑移路径都存在，说明“多次接触/滑动”本身不保证成功。

## 载荷跟随与离架限制

模型只有ground plane，没有支架对象或离架传感器。补充回放记录load1/hook1–plane接触：标称legacy/C5首次持续50ms无地面contact候选3.838/3.843，确认各晚50ms；1.75legacy为3.440。1.5 r04及1.75C5在观察段未满足。无地面contact也可能是短暂弹跳，因此只称模型地面脱离指标，不称真实离架。

全量数据给出payload root相对首次contact高度变化、末.5s相对速度RMS和lock占比；1.5标称终端root较首次contact高约.306m并保持hook-payload contact，支持载荷随飞行运动。仿真根坐标不能直接等同实验物理质心/支架高度；现有数据不能说明真实挂钩抗扰动或机械锁止能力。

## 图与结论层级

每例四个PNG：`*_contact_evolution`（局部投影、点路径、XYZ位置/相对速度、alpha/dalpha、力和lock）；`*_hold_and_lift`（长期contact、摆动、力、载荷高度）；`*_gap_and_normals`（间隙和法向）；`*_local_3d`（局部XYZ和法向）。`replays/*_contact_points.csv`及JSON保存未降采样日志。

**事实**：首次碰撞先于锁区进入；同一胶囊对存在切向相对运动；有数十ms、毫米级真实分离；成功者最终出现长期接触。**支持的假设**：初碰撞中的滑移加再接触共同促成进入保持位置。**仍未知**：唯一材料点滑入路径、严格机械form closure、真实支架离架、单独改变时序/提升后的因果效果。不能把接触次数当成滑入机理证明。
""")

    emit('CAPTURE_FACTORIZATION_PLAN.md',r"""
# 参数化速度框架与Point/Margin × legacy/C5方案

本阶段完成源码审计与10个已有/固定命令的离线构造兼容性检查（`factorization_compatibility.json`），**没有启动2×2仿真或参数搜索**。

## 相同算法怎样随速度变化

两个构造器均接受target_speed和可选capture_velocity。默认速度v只改变末端Hook速度及接近/提升时间，不改变捕获位置、起点、2m距离和既有空间waypoint。时间变化又改变所有段内H导数、q方向、Q重建状态和实际Hook相位，不是简单把同一路径按时间缩放。

| v m/s | 计划capture s | 原理论approach s | C5 approach s | 原理论lift s | C5 lift s |
|---|---:|---:|---:|---:|---:|
|1.00|5.00|4.000000|4.00|1.333333|1.34|
|1.25|4.20|3.200000|3.20|1.230769|1.24|
|1.50|3.67|2.666667|2.67|1.142857|1.15|
|1.75|3.29|2.285714|2.29|1.066667|1.07|

起飞1s、巡航6.19s及巡航2m/s保持；控制器质量增加的计划时序随capture行变化。实物没有新增质量切换或接触复位。SpeedPreservingCommand若改变pitch/yaw，命令速度模长仍为v，但水平模长变小会增加接近/提升时间；dp_z改变捕获高度和接近/起飞形状。更换框架参数不会自动做物理Hook相位补偿。

## W_cap(v)的证据边界

`planning/capture_region.py::CaptureState4D`是实际预接触截面状态[dp_z,vn,vt,beta]；Retention在实际锁区预测状态[vn,vt,beta,dbeta]上打分。`capture_window.py`则是命令窗口，不能直接充当实际W_cap。

历史多速度开发数据中成功/失败在entry vn/vt、beta/dbeta空间的支持不同；`historical_speed_conditioned_capture_support.png`和JSON按速度独立显示，JSON成功样本min/max只是支持范围，不是矩形保证区域。动态相位和速度参与捕获结果有数据支持，但没有闭式、可保证的W_cap(v)，也不能用旧legacy训练分布保证C5实现状态的成功率。

## 可以结合什么

论文 **HT-Margin固定+10mm** 可以作为A因素直接输入两个构造器的capture_z_offset；C5数学上保留给定p/v/a。10个不同速度、dp_z、已冻结Retention角度命令的离线构造均通过目标p/v/a一致与速度模长守恒检查，包括已保存的−8°yaw偏离，不改变selector或做新评分。这个检查证明参数接口兼容，不证明实际捕获状态/概率兼容。

HT-Retention是另一个问题：若原封不动应用旧评分器到C5，实际lock-entry状态分布会改变。原冻结策略以候选模型rollout的预测entry状态评分；允许替换rollout所用构造器后仍使用原候选集合、feasibility gate、score、容差和jerk tie-break规则，但这必须明确作为新的算法组合，记录选点变化，不能声称它保留了原来选出的命令。第一步宜先用冻结保存的选点做开环兼容回放，再独立检查C5预测误差/分布外比例；不得重新拟合或扩大窗口后拿旧结果证明高成功率。

## 最小2×2设计（尚未执行）

| A接触参考 | B=legacy | B=C5 |
|---|---|---|
| HT-Point：dp_z=0、pitch=yaw=0 | 原单点构造 | 同一单点目标C5 |
| HT-Margin：固定dp_z=+10mm、pitch=yaw=0 | 原Margin构造 | 同一固定Margin目标C5 |

先选1.5标称和已存1.5失败r04、1.75翻转r00，原manifest扰动完整复用；不用这几个挑选案例估计总体成功率。阶段性最小回归通过后，若获后续授权再预注册随机配对集。控制器/模型/运行环境/质量/速度/几何及判据全部冻结；A仅改变原定义的+10mm，B明确是否替换全参考或只替换预接触。记录原全部标签，另统一明确的判据，不能重命名或重阈值制造改进。

**后段公平性先解决**：历史Margin的common policy保留.7s、3s完成，而当前C5主后段不同。直接将现成common policy套C5已在旧16次诊断中产生负vx及全部失败，不能称公平良好完成段。若B采用全legacy/C5，报告B包含后段形状影响；另设预接触连续性子实验才可隔离它。若B只预接触，两种Q状态在capture边界不同，不能硬拼同一后段、重置真实状态或忽略过渡；需先从双方可达参考边界构造满足同一任务/保持目标的连续后段，并逐项检查单调性、导数、速度和geometry，再进行回放。本阶段仅提出方案，不自动修改核心。

建议用**原历史计划时钟2s几何contact+末.5s**作为预注册统一主要终点，同时报告实际tc锚定版本与.6s分析lock状态（两个secondary）；或预注册当前主标准并明确重算所有四格的新试验，不能把历史原成功率直接填入新四格。稳定eng候选/未来确认只作为机理指标。

最低检查项包括目标速度模长、末端geometry、参考连续性、实际pre-state、contact点/法向、t_c/t_lock/t_eng、锁区退出、力/冲量、摆动及载荷跟随。所有参考/候选/模型/版本/perturbation/成功定义及hash先保存，结果目录独立。
""")

    emit('HOOK_TIP_CAPTURE_DIAGNOSIS.md',r"""
# Hook-tip 捕获差异、接触时序与机理诊断

本次完成诊断；没有更改原/C5核心规划器、接触模型、控制器、质量或摩擦，没有降低速度、平滑CSV或启动新提升搜索。原128次主试验与32次独立提升诊断保持原样；本次新增的只有**6次相同参数确定性补充回放**，所有trace数组逐项bitwise一致。

## 必须回答的11个问题

1. **历史Margin为什么高而当前一些速度低？** 历史论文Margin是区域分析指导后冻结的+10mm高度修正（代码HT-Offset），当前仍是dp_z=0单点。历史1.25/1.5/1.75为40/40、40/40、39/40，当前legacy/C5为1/16与1/16、13/16与14/16、9/16与7/16。Phase2C窗口15/15使用约.716m/s命令而非1.5。扰动向量、种子、后段policy和判据亦有差异；相同root seed20260714的旧1.5扰动恰好是当前1.0那一块，而不是当前1.5。不能把差异解释成C5破坏Margin或控制器退化。源码和冻结hash可验证，历史运行版本无法认证。

2. **C5改变了什么？** 保留Hook捕获p/v/a和1.5m/s目标，增加高阶零端点约束；五次→十一阶、理论时长对齐10ms网格、全局差分→解析Q导数，因而整段H/q/Q以及提升包络改变。实际pre-contact alpha/dalpha和pitch随控制响应改变，无物理状态复位。legacy接触前约17ms已有负ax异常和pitch饱和，与dalpha由约.03升到3.525的时序相符；C5没有这段异常。尚未单因素分离数学连接、差分和整段形状贡献。

3. **1.5时序误差为什么与失败相关？** 现有成对数据表明较大abs误差和失败相关，且实现相位/角速度/接触速度也改变。e_t是联合捕获状态的代理量，不是已经隔离的原因。原5ms切分25/25与2/7可复现，但一个失败数值为−5ms减极小浮点偏差；按1ms分辨率变为25/26与2/6，没有硬阈值保证。

4. **为什么不推广到1.75？** 原同阈值两组均8/16，随机Spearman区间跨0；C5标称近零检测误差失败，legacy−7ms成功。速度改变碰撞路径、实现的Hook相位和提升响应，当前样本不支持单一普适时间阈值，也不足以证明时间完全无影响。1.25唯一成功对反而是较大正延迟+13/+14ms。

5. **多次接触支持滑入吗？** 同一胶囊对连续点位置迁移且有切向相对速度，支持碰撞段内滑移；随后27/40ms且最大14.45mm正表面间隙证明真实分离再接触。更准确假设是“外部部件碰撞及滑移→脱离→再碰撞/进入→长期保持”。没有固定材料点追踪或机械锁止证据，不证明连续贴边滑入，也不能仅据接触次数判挂接。

6. **稳定接合比首次晚多少？** 以contact与原投影分析lock共同连续200ms的离线定义，1.5标称legacy候选晚160ms、C5晚166ms；未来确认再晚200ms，几何时钟4.028/4.033s。C5首次contact检测3.668、长期段检测3.834，几何时钟均早1ms。全量每次事件/间隙/锁区进出见CSV/JSON；该定义不替代原成功标签。

7. **高摆角来自碰撞还是提升？** C5初50ms摆角和净矢量积分较小，但全2s峰值由.4244增到.5521、发生在首次后1.073s，支持后续提升/耦合响应参与；已有严格相同碰撞前缀的提升诊断改变峰时并略降峰值。初始冲量与后段已经交叠，不能据两标称唯一定因或断言碰撞完全不重要。原阶段1高摆角峰不发生于首个接触步。

8. **继续保留C5预接触吗？** 应保留作为连续性构造候选，修复了真实Q导数缺陷并消除预接触异常力矩响应。1.75配对有5个S→E和3个E→S，不保证捕获区域兼容；不能回退依赖旧差分尖峰偶然获得好相位，也不能宣称C5已是真机可执行轨迹。

9. **Margin可与C5结合吗？** 固定+10mm接口数学可组合，10个冻结/已有命令的离线p/v/a/速度守恒检查通过。实际捕获概率仍未验证。HT-Retention在线候选评分是另一策略：C5会改变实际entry分布，需冻结原候选/评分规则独立检查，不能把Margin改成新选点器或直接沿用旧99.2%概率。

10. **不同速度可用同一框架吗？** 可以输入速度自动生成：默认固定几何，速度同时改变接近/提升时长、导数、q方向和质量计划时序及物理Hook相位。需要速度条件化的捕获状态指导，未得到保证的W_cap(v)，不必立即写四个互不相关规划器。

11. **下一步改规划器还是开始SITL？** 可以开始C5起飞/接近段的PX4 SITL跟踪验证准备，先验证坐标/时间戳/接口与仿真模型能力限制。测试须采用距载荷仍有明确几何间隔的结束状态，并事先明确连续的停止/脱离策略；**计划接触时刻不等于实际触碰，非零速度参考不能简单截断后当成安全悬停**。本次未生成该停止参考或写/运行PX4控制，原导出文件还不能直接当完成部署的任务。完整高速挂接/提升部署仍需固定Margin×连续性的小规模可比回归、后段单调/连续任务构造及接合事件策略验证，不能用旧成功率宣布准备就绪。

## 结论层级与最小建议

**已证实**：命名对应固定+10mm；Window降低了真正命令速度；旧随机协议不同；所有当前主试验真实发生contact；C5预接触避免旧参考诱发的饱和段；阈值浮点边界敏感；接合候选显著晚于首次；接触间隔是毫米级真实分离；六回放与旧状态完全一致。

**有证据的假设**：捕获结果更适合由速度条件化的实际相位/接触状态联合解释；初接触滑移和后续再碰撞有助于进入保持区域；提升参考与被动Hook耦合放大后期摆动。

**目前不能判断**：每项C5数学修改的独立因果份额、旧评分器的C5分布外可靠性、接触点唯一材料滑动路径、真实机械锁止/离架、真实无人机推力/倾角/加速度能力和历史真实MuJoCo运行版本。

只建议以下最小修复/验证，不自动修改核心：

- 后处理统一保存几何/检测/控制时钟；阈值按采样分辨率定义，保留raw值；nominal与random分开统计。
- 实验manifest以后加Python/NumPy/SciPy/MuJoCo版本及编译后默认接触参数；模型源码hash不能替代运行环境冻结。
- 原init_pos_load z在几何及物理初态中未使用；旧日志hook_actual_vx实际是CoM速度；旧等效力及其10ms标签有错位。下一阶段明确命名/坐标含义并重做只读回归，不在本阶段修改核心或历史数据。
- 捕获选择先按论文固定+10mm定义进行2×2最小回归；单独分析预接触和后段因素，避免把已证实反向vx的common policy套用C5，禁止物理状态重置来凑连续。
- 如拟引入t_eng在线判断，必须用因果的当前/过去数据确认并记录200ms确认滞后；接触点离线未来信息不能直接用作在线控制触发。

## 输出、脚本和验证

本目录是唯一新增结果目录。四份主要专题报告：

- [HISTORICAL_EXPERIMENT_AUDIT.md](HISTORICAL_EXPERIMENT_AUDIT.md)
- [C5_CHANGE_AUDIT.md](C5_CHANGE_AUDIT.md)
- [CONTACT_TIMING_SENSITIVITY.md](CONTACT_TIMING_SENSITIVITY.md)
- [CONTACT_EVOLUTION_ANALYSIS.md](CONTACT_EVOLUTION_ANALYSIS.md)
- [CAPTURE_FACTORIZATION_PLAN.md](CAPTURE_FACTORIZATION_PLAN.md)

运行的模块：`analysis.capture_diagnosis`（128次只读分析、分速统计/事件/参考与状态图）；`analysis.replay_capture_contacts`（6次新回放；后续绘图复运行复用回放JSON）；`analysis.audit_capture_factorization`（10个命令离线检查和历史速度区域图，无新试验）；`analysis.write_capture_diagnosis_report`（报告、输入保护与环境审计）。本次没有运行新2×2或大规模搜索，原32次提升诊断仅用于已有证据。

40个unittest（原相关32个+本次8个）与原7个函数式测试共 **47项通过**。执行环境 `/home/sx/anaconda3/envs/hook_env/bin/python`；已有SciPy对NumPy版本的兼容范围警告保留，未改环境；本次实际测试、分析和bitwise回放均完成，不据此证明历史环境一致。

`DATA_AUDIT.json`记录933个保护输入全部未变、128 trace哈希、6回放全字段一致、环境/编译模型参数与测试结果。图在`figures/`，原始新增接触点在`replays/`；索引与复现命令见[README.md](README.md)。
""")

    emit('README.md',r"""
# 独立捕获差异与接触机理诊断

主入口：[HOOK_TIP_CAPTURE_DIAGNOSIS.md](HOOK_TIP_CAPTURE_DIAGNOSIS.md)。保留原128次主试验、32次提升诊断及全部历史结果；未修改核心规划器/模型/控制器。

| 文件 | 内容 |
|---|---|
| `HISTORICAL_EXPERIMENT_AUDIT.md` | 历史来源、HT-Margin命名、速度/偏置/seed/判据/环境可比性 |
| `C5_CHANGE_AUDIT.md` | A–H源码差异，预接触负ax和实际Hook角速度时序 |
| `CONTACT_TIMING_SENSITIVITY.md` | 128次分速统计、5ms原值/精度/几何时钟分组、不确定性 |
| `CONTACT_EVOLUTION_ANALYSIS.md` | 首次/再接触/lock/接合/提升、6例几何与表面运动证据 |
| `CAPTURE_FACTORIZATION_PLAN.md` | 速度参数化、W_cap(v)支持、固定Margin×连续性2×2方案 |
| `main_trial_joint_states.csv` | 128行原标签、三时钟、首次真实状态、速度/角度/冲量/摆动 |
| `event_times.csv`, `event_episodes.json` | 每次contact/lock/joint区间与候选/未来确认时刻，载荷跟随指标 |
| `timing_sensitivity.json` | 分速/分方法相关、按整对bootstrap、原阈值与分辨率分组 |
| `threshold_boundary_samples.json` | ±5ms边界浮点原值及结果 |
| `reference_parameter_audit.json`, `boundary_state_source_audit.json` | 原/C5参数、名义参考、完整历史解析边界状态 |
| `nominal_precontact_response.json` | 1.5标称真实pre-state与预接触饱和发生时刻 |
| `historical_*`, `phase1_reference_and_rng_audit.json` | 冻结源验证、原始成功率、速度区域开发支持、参考及随机块比较 |
| `factorization_compatibility.json` | 10个固定/冻结命令的数学兼容检查；零新仿真 |
| `replays/*.json`, `*_contact_points.csv` | 6次已与原trace逐位核对的接触点/法向/相对表面速度/力/冲量/地面contact日志 |
| `contact_replay_summary.json` | 距离、同geom点路径、切向速度和载荷ground脱离指标 |
| `DATA_AUDIT.json`, `protected_inputs.sha256.json`, `test_results.json` | 原文件保护、运行环境、测试与回放验证 |

`figures/`内40张PNG：每速度3张时序/联合状态/成对变化，共12；C5参考/实际响应3；六例每例4张接触/保持/间隙/3D，共24；历史速度条件化支持1。S绿色、E红色；相对速度为 `R_L^T(v_H−v_payload)`，不是旋转坐标位置的一阶导数；高频动力学未滤波，作图插值不用于指标。

复现（仓库根目录；独立目录内报告可更新，历史输入仅只读）：

```bash
MPLCONFIGDIR=/tmp/hook-tip-matplotlib /home/sx/anaconda3/envs/hook_env/bin/python -m quadcopter_hook_onedof.analysis.capture_diagnosis
MPLCONFIGDIR=/tmp/hook-tip-matplotlib /home/sx/anaconda3/envs/hook_env/bin/python -m quadcopter_hook_onedof.analysis.replay_capture_contacts
MPLCONFIGDIR=/tmp/hook-tip-matplotlib /home/sx/anaconda3/envs/hook_env/bin/python -m quadcopter_hook_onedof.analysis.audit_capture_factorization
/home/sx/anaconda3/envs/hook_env/bin/python -m quadcopter_hook_onedof.analysis.write_capture_diagnosis_report
```

回放JSON已有时第二步复用，不新增MuJoCo积分；缺失的单例才重跑相同参数。运行环境与输入校验见审计JSON。历史runtime版本缺失，不能由当前参数冒充历史环境。

测试：`python -m unittest`指定`test_capture_diagnosis`、`test_hook_tip_export`、`test_trajectory_feasibility`、`test_hook_tip_continuous`、`test_mujoco_stage1_analysis`五个完整模块（40项）；另用unittest.FunctionTestCase运行`test_retention_protocol_unit`和`test_phase3_final_protocol_unit`内7个test_函数。共47项通过。
""")
    print('Reports written; protected inputs unchanged:',len(preservation),flush=True)


if __name__=='__main__':main()
