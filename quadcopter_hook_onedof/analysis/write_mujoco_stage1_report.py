"""Write the Stage-1 findings with explicit evidence and trial-level links."""

import argparse
import json
from pathlib import Path

import numpy as np

from quadcopter_hook_onedof.analysis.mujoco_stage1_validation import DEFAULT_OUTPUT
from quadcopter_hook_onedof.analysis.analyze_mujoco_stage1 import flatten_trial, paired_outcomes


def report(directory=DEFAULT_OUTPUT):
    directory = Path(directory)
    summary = json.loads((directory / "analysis_summary.json").read_text())
    trials = json.loads((directory / "all_trials.json").read_text())
    if (directory / "lift_shape_diagnostic_trials.json").exists():
        trials.extend(json.loads((directory / "lift_shape_diagnostic_trials.json").read_text()))
    rows = [flatten_trial(t) for t in trials]
    main = [r for r in rows if r['method'] in ('legacy', 'c5_continuous')]
    rates = summary['success_rates']
    nominal = {r['method']: r for r in rows if r['target_speed_mps'] == 1.5 and r['repeat'] == 0}
    lookup = {(r['speed_mps'],r['method'],r['metric']):r for r in summary['distributions']}
    text = []
    def add(value):text.append(value)
    def f(value,n=4):return '—' if value is None else f'{value:.{n}f}'
    def table(headers, records):
        add('| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |')
        for record in records:add('| '+' | '.join(map(str,record))+' |')
        add('')

    add('# MUJOCO_REVALIDATION_RESULTS\n')
    add('第一阶段已完成：128 次原版/C5 主对照，另有 16 次通用后段策略负面诊断与 16 次保留提升完成时刻的正向速度形状诊断，共 160 次 rollout。没有进入 ROS/PX4 第二阶段。\n')
    add('**结论：C5 数学连续性修正值得保留，1.5 m/s 的持续捕获未退化，但 1.75 m/s 观察到 12.5 个百分点下降。摆角增加主要表现为提升过程中更强的后续摆动，不能把较小参考加速度或消失的饱和当作抓取性能已经通过。暂不放行完整动态抓取部署，也不降低目标速度或修改捕获几何来掩盖退化。**\n')
    add('## 参数、数据来源与不变项\n')
    add('- 原始模型、接触参数、控制器、两版规划器均保留；所有新结果在本独立目录。原论文数据和此前报告未覆盖。\n- 目标 Hook-tip 速度为 1.0、1.25、1.5、1.75 m/s；每速度 1 个标称加 15 个成对扰动，种子 20260714。manifest 保存每组扰动值与生成前 RNG 状态，原版/C5 共用相同初始化。\n- 扰动：质心位置各轴 ±0.01 m，速度各轴 ±0.03 m/s，俯仰 ±2°，Hook 初始角 ±3°，复用原 Phase-1 生成器。\n- MuJoCo 步长 0.001 s，控制调用 0.01 s。记录完整 1 kHz 物理状态、实际接触、控制命令、实际执行力与原参考。\n- 原模型控制器基础质量 0.605 kg、载荷参数 0.1 kg；这是仿真参数，未把用户提供的约 1.5 kg 真机质量替换进模型。\n- 控制器/模型推力限制 0～20 N、三轴力矩限制 ±0.3 N·m，均来自既有模型；不是实物能力认定。\n- 1.5 m/s 的 C5 参考预接触加速度峰值 1.554090 m/s²、完整峰值 3.603596 m/s²，捕获 Hook-tip 速度仍为 [1.5,0,0] m/s，三个解析边界仍连续。\n- 原有 32 项检查加新增 7 项统计/判据测试共 39 项通过。记录入口与历史标称结果在原采样时刻的 alpha、质心速度逐点一致，说明高频记录未改变仿真。\n')
    add('## 捕获判据与时间定义\n')
    add('主判据复用 Phase-2 几何接触、锁定区域与保持逻辑：实际 Hook/载荷几何接触占比在首次接触后 2 s 内至少 0.8；末端 0.5 s 占比严格大于 0.8；Hook-tip 在首次接触后 0.6 s 内进入既有局部锁定区域并在该窗口末仍处于其中。局部 X/Z 范围为 [0.005,0.045] / [-0.055,-0.005] m。**不是接触力占比。** 本批数据中新增几何核对和 Phase-2 兼容接触标签完全一致。\n')
    add('无首次几何接触记为“未接触”；存在接触但未满足保持条件记为“短暂接触后脱离”；满足上述条件记为“持续捕获”。首次实际接触记录与规划事件时间分别保存。记录的实际 t_c 是首次接触求解完成后检测到该接触的时刻，同时保存求解所用的几何时间、碰撞前/后状态，二者相差 1 ms；不把末端规划状态冒充碰撞前状态。\n')
    add('**该持续捕获判据允许短暂断开后复接，不代表全程连续接合。** 所有主对照的持续捕获案例都有至少一次短暂几何接触断开，本批严格“首次接触后 2 s 全程无断开”的数量为 0。每次试验另外保存首次保持时长、最长接触/锁定时长、全部接触区间、脱离与重接次数及观察窗口。区间时长按有效积分区间数×1 ms 计算。\n')
    for method in ('legacy','c5_continuous'):
        t = next(t for t in trials if t['method']==method and t['repeat']==0 and t['target_speed_mps']==1.5)
        episodes=t['capture']['contact_episodes']
        add(f"1.5 m/s 标称 {method}：初次接触区间约 {episodes[0]['duration_s']:.3f} s，接着有短暂断开与第二次接触；从 {episodes[-1]['start_s']:.3f} s 至 {episodes[-1]['end_s']:.3f} s 再次持续几何接触，末段时长 {episodes[-1]['duration_s']:.3f} s。\n")
    add('## 持续捕获率与置信区间\n')
    records=[]
    for speed in (1,1.25,1.5,1.75):
        for method in ('legacy','c5_continuous'):
            r=next(r for r in rates if r['speed_mps']==speed and r['method']==method)
            lo,hi=r['wilson95_perturbations']
            records.append([speed,method,f"{r['sustained_capture']}/16 ({100*r['rate_all_trials']:.1f}%)",r['transient_escape'],r['no_contact'],r['nominal_outcome'],f"{r['perturbed_sustained']}/15",f"[{100*lo:.1f}%, {100*hi:.1f}%]"])
    table(['速度 m/s','方法','全部试验持续捕获','短暂/脱离','未接触','标称结果','扰动持续捕获','扰动 Wilson 95% CI'],records)
    add('16 次总计含一个确定的标称工况，正式随机扰动置信区间只对 15 个扰动计算；all-16 描述性区间也保存在 CSV/JSON。样本较少，区间较宽，不作实物可靠性承诺。\n')
    table(['速度 m/s','均成功','原成功→C5失败','原失败→C5成功','均失败','总体变化'],[[r['speed_mps'],r['both_success'],r['original_success_c5_failure'],r['original_failure_c5_success'],r['both_failure'],f"{100*r['success_rate_delta_c5_minus_original']:+.1f} pp"] for r in summary['paired_success_changes']])
    add('1.75 m/s 的 5 个成功转失败案例为 `v1.75_r00/r02/r03/r13/r14`，同时有 3 个失败转成功。all-16 描述性配对 McNemar 精确双侧 p=0.7266；仅对 15 个随机扰动计算时 p=1.0。观察到下降，但这批小样本不足以认定统计显著退化。1.5 m/s 有 1 个失败转成功，没有成功转失败。低速两组总体结果不变，但两版都未获得良好的捕获表现，不能简单用降低速度解决。\n')
    add('![持续捕获率与成对变化](01_capture_rates_and_pairs.png)\n')
    add('## 实际首次接触状态、冲量和控制响应\n')
    a,b=nominal['legacy'],nominal['c5_continuous']
    metrics=[('实际首次接触 t_c（s）','first_contact_time_s'),('实际−规划接触时间（s）','first_contact_delay_s'),('碰撞前实际 Hook-tip vx（m/s）','pre_hook_tip_vel_x'),
        ('碰撞前相对法向速度（m/s）','relative_velocity_normal_mps'),('碰撞前相对切向速度（m/s）','relative_velocity_tangent_mps'),
        ('碰撞前 Hook alpha（rad）','pre_alpha'),('碰撞前 Hook alpha_dot（rad/s）','pre_dalpha'),('碰撞前无人机俯仰（rad）','pre_quad_pitch_rad'),
        ('首个求解步实际接触冲量模长（N·s）','first_step_impulse_norm_ns'),('首个步 alpha_dot 变化（rad/s）','first_step_dalpha_change_radps'),
        ('首次接触后 50 ms 净冲量模长（N·s）','immediate_contact_impulse_vector_norm_ns'),('首次接触后 2 s 直接接触力峰值（N）','post_contact_contact_force_peak_n'),
        ('全段位置 RMS 模长（m）','position_rms_norm_m'),('推力命令峰值（N）','thrust_peak_n'),('俯仰力矩饱和占比','saturation_pitch_fraction')]
    table(['1.5 m/s 标称观测','原版','C5'],[[label,f(a[key],6),f(b[key],6)] for label,key in metrics])
    add('碰撞前 Hook-tip 速度来自实际 site Jacobian×qvel，载荷挂接点位置/速度亦独立测得；这里不会沿用旧变量名中 `hook_actual_vx` 实际记录质心速度的混淆。完整无人机位置/速度/四元数、Hook-tip/载荷相对位置速度、首次接触点/法向、控制输出均在每试验 JSON 和 NPZ 中。\n')
    add('直接接触力用 `mj_contactForce` 对 Hook 与载荷的所有接触求和，按接触坐标基变换到世界坐标、统一为作用在 Hook 上的力，排除地面和其他约束。冲量为明确窗口内 F·dt 积分，另保存向量积分模长和力模长积分，不能把它们混为一谈。50 ms 积分含该窗口内持续接触作用，不等于唯一瞬时碰撞冲量或旧 site 约束力代理。\n')
    add('主对照原版 64/64 出现模型俯仰力矩饱和，C5 0/64；两版主对照均没有推力饱和。饱和比较分别保存裁剪前推力、控制器命令和实际 actuator force，并按既有范围判定，不能解释为真机执行裕量。\n')
    add('![碰撞前实际状态分布](02_precontact_distributions.png)\n\n![冲量与摆动分布](03_impulse_and_swing.png)\n\n![跟踪与控制分布](04_tracking_and_control.png)\n')
    add('## 摆角增加的分解与提升阶段影响\n')
    table(['实际接触后观测','原版标称','C5 标称'],[[label,f(a[key],6),f(b[key],6)] for label,key in [
        ('0～50 ms 摆角峰值 rad','immediate_alpha_peak_rad'),('50～600 ms 摆角峰值 rad','early_lift_alpha_peak_rad'),
        ('600 ms～2 s 摆角峰值 rad','late_lift_alpha_peak_rad'),('0～2 s 总峰值 rad','post_contact_alpha_peak_rad'),
        ('总峰值发生时间 t−t_c（s）','post_contact_alpha_peak_time_after_contact_s')]])
    increase=(b['post_contact_alpha_peak_rad']/a['post_contact_alpha_peak_rad']-1)*100
    add(f"1 kHz 标称峰值由 {a['post_contact_alpha_peak_rad']:.6f} 增至 {b['post_contact_alpha_peak_rad']:.6f} rad（+{increase:.2f}%）。原版峰值在接触后约 {a['post_contact_alpha_peak_time_after_contact_s']:.3f} s，C5 负向峰值在约 {b['post_contact_alpha_peak_time_after_contact_s']:.3f} s，即提升末段。1.5 m/s 全部 16 次均值由 {lookup[(1.5,'legacy','post_contact_alpha_peak_rad')]['mean']:.6f} 增至 {lookup[(1.5,'c5_continuous','post_contact_alpha_peak_rad')]['mean']:.6f} rad。\n")
    add('冲量影响与入射状态并非不变：C5 的入射 Hook 角速度明显更接近零，首步冲量略增加，但首步角速度增量、50 ms 净冲量和瞬时摆角反而减小。因此不能把较大的后续摆角直接归因为“碰撞更猛烈”。同时，入射角速度/姿态/法向速度改变会影响后续振动相位，不能声称完全无贡献。\n')
    table(['1.5 m/s 标称参考提升指标','原版','C5'],[[label,f(a[key],5),f(b[key],5)] for label,key in [
        ('50～600 ms 参考 vx 峰值 m/s','early_lift_reference_velocity_abs_peak_x_mps'),
        ('50～600 ms 参考 vz 峰值 m/s','early_lift_reference_velocity_abs_peak_z_mps'),
        ('50～600 ms 参考 ax 绝对峰值 m/s²','early_lift_reference_acceleration_abs_peak_x_mps2'),
        ('50～600 ms 参考 az 绝对峰值 m/s²','early_lift_reference_acceleration_abs_peak_z_mps2'),
        ('600 ms～2 s 参考 az 绝对峰值 m/s²','late_lift_reference_acceleration_abs_peak_z_mps2')]])
    add('C5 消除了边界伪尖峰，却改变了段内 X/Z 速度、加速度的幅值和相位，尤其增加了垂直速度及正负垂直加速度，并改变后半段横向加速度与姿态力矩响应。标称推力峰值也提高，不能只根据全局加速度峰值下降推断所有提升激励减弱。证据更支持“提升参考形状与控制跟踪耦合是后续摆动增加的重要来源”，而非初次冲量增大；尚不能给出 30% 中各因素的唯一百分比分摊。\n')
    add('![标称实际接触后摆动](05_nominal_swing.png)\n\n![扰动逐试验摆动及中位数/IQR](06_perturbed_swing.png)\n\n![原参考 X/Z 对比](07_reference_comparison.png)\n')
    add('## 同前缀、同提升时刻的独立诊断\n')
    shape=nominal.get('c5_lift_shape_diagnostic')
    if shape is not None:
        shape_rate=next(r for r in rates if r['method']=='c5_lift_shape_diagnostic')
        add('使用已有 `apply_common_post_capture_policy` 构造参考副本，保持 C5 捕获前与规划捕获后 0.1 s 的参考不变，提升终点、目标巡航速度和完成时刻均保留；只以已有 C3 质心多项式连接剩余提升。没有在线检测、接触点停车、试探提升、状态/冲量重置，也没有写回核心规划器。\n')
        table(['1.5 m/s 观测','C5 主参考','同提升时刻形状诊断'],[['持续捕获',f"14/16",f"{shape_rate['sustained_capture']}/16"],
            ['标称摆角峰值 rad',f(b['post_contact_alpha_peak_rad'],6),f(shape['post_contact_alpha_peak_rad'],6)],
            ['标称 50 ms 净冲量 N·s',f(b['immediate_contact_impulse_vector_norm_ns'],6),f(shape['immediate_contact_impulse_vector_norm_ns'],6)]])
        add('16 对诊断在分支前的实际 qpos/qvel 逐点完全一致，首次碰撞前实际状态也完全一致；这是一组独立物理演化，不是把仿真状态重置成主试验的状态。它隔离了固定初次碰撞及前段历史后的提升参考影响。标称峰值降低约 4.8%，但仍比原版高约 23.8%；因此只能证明参考形状会改变后续摆动，不能解释成已经消除了全部约 30% 增幅。诊断结果不能自动提升为主规划器修正，尤其仍须关注捕获与摆动的联合表现。\n')
    add('另一组仅复用通用默认 3 s 提升策略的 16 次诊断全部脱离，标称摆角峰值约 0.936 rad。其 vx 最低 -1.203 m/s，违反持续向前运输要求，故明确作为不可采用的负面诊断保留，不作为候选改进，也不据此单独证明原始约 30% 增大的全部原因。\n')
    add('![提升诊断与控制输出](08_nominal_lift_ablation_and_controls.png)\n')
    add('## 质量切换与失败案例\n')
    add('保留的旧策略仅按 `geom_load` 规划边界把 **controller.mass** 从 0.605 改为 0.705 kg；物理载荷质量只在初始化设置，没有在接触后改变。计划事件不等于挂接成功；本批所有失败工况也按旧时刻切换控制质量。这是主对照一致性条件，不是可用于真机的挂接识别方案。实际质量切换时刻、规划事件和首次物理接触时刻分列保存；本阶段未执行事件触发切换诊断。\n')
    add(f"主对照失败 {sum(r['outcome']!='sustained_capture' for r in main)} 次，通用诊断失败 16 次。每一例均有完整记录、判据未满足条件和 PNG/PDF，而非只选代表案例：[全部失败分析](FAILURE_CASES.md)、[失败 CSV](failure_cases.csv)、`failure_figures/`。所有主对照都实际接触并进入早期锁定区域，失败主要为随后退出并失去末端接触，不是未接触；不能将这项现象唯一归因为位置规划误差。\n")
    add('## 对八个问题的结论\n')
    add('1. **是否影响持续捕获率：** 影响依速度而异。1.5 m/s 13/16→14/16；1.75 m/s 9/16→7/16。\n2. **哪些速度下降：** 本批只有 1.75 m/s 总体下降；5 个成功转失败与 3 个失败转成功并存，样本不足以宣称统计显著。\n3. **实际接触状态变化：** Hook-tip 仍保持约目标非零入射速度；角速度、俯仰和法/切向状态改变，C5 标称入射角速度大幅减小。完整分布已保存。\n4. **约 30% 摆角增大的原因：** 不是单纯首次冲量增大；增长主要出现在后续提升，段内 Z 激励、X/Z 相位与控制跟踪均改变。同历史的后段形状诊断提供更直接证据，入射/冲量和控制器影响尚不能完全量化拆分。\n5. **是否集中在提升：** 大摆角及主失败确实在初次进入锁区后的提升演化中形成；1.75 m/s 仍可能受到入射状态变化影响，不把“主要在提升”解释为预接触已完全无问题。\n6. **是否保留预接触参考：** 值得保留为下一轮基线：目标/几何未变、数学连续、减少边界控制饱和，并维持标称 1.5 m/s 非零挂接。\n7. **是否调整提升：** 有必要优先检查保留正向运动、原提升时刻与终点的段内参考形状。此阶段仅做独立诊断，未批准或自动写回任何新核心算法。\n8. **是否进入 PX4 SITL：** 暂不放行完整动态抓取部署验证。可以另行准备不含接触/载荷的预接触四旋翼跟踪验证，但那只验证位置/速度控制链路，不能宣称抓取已通过；本次没有开始第二阶段。\n')
    add('## 复现命令、输出与限制\n')
    add('```bash\n# 新独立目录：128 主对照 + 16 默认后段负面诊断\nMPLCONFIGDIR=/tmp/hook-tip-matplotlib /home/sx/anaconda3/envs/hook_env/bin/python \\\n  -m quadcopter_hook_onedof.analysis.mujoco_stage1_validation --ablation\n# 同样目录断点续跑需加 --resume；完整复跑用 --output-dir 新目录。\n\n# 补充 16 次保留完成时刻、正向速度的提升形状诊断（禁止覆盖已存在试验）\nMPLCONFIGDIR=/tmp/hook-tip-matplotlib /home/sx/anaconda3/envs/hook_env/bin/python \\\n  -m quadcopter_hook_onedof.analysis.mujoco_stage1_lift_diagnostic\n\n# 生成逐试验 CSV、统计、PNG/PDF、Markdown\nMPLCONFIGDIR=/tmp/hook-tip-matplotlib /home/sx/anaconda3/envs/hook_env/bin/python \\\n  -m quadcopter_hook_onedof.analysis.analyze_mujoco_stage1\npython3 -m quadcopter_hook_onedof.analysis.write_mujoco_stage1_report\n```\n')
    add('入口默认目录是 `trajectories/continuity_revision/stage1_revalidation_20261014/`。`manifest.json` 保存参数、扰动、源文件哈希；每试验 `trials/*.json` 保存碰撞前后状态与任务结果，`trials/*.npz` 保存完整 1 kHz 状态和控制。主/默认消融为 `all_trials.json`，补充诊断为 `lift_shape_diagnostic_trials.json`。统计见 `trial_results.csv`、`capture_rates.csv`、`paired_success_changes.csv`、`paired_metric_deltas.csv`、`metric_distributions.csv`、`analysis_summary.json`；所有汇总图均同时输出 PNG/PDF。\n')
    add('阶段限制：每速度仅 15 个随机扰动；持续捕获判据允许复接且采用既有简化锁区；主控制策略是计划时刻切换质量；部分旧依赖存在 SciPy/NumPy 版本警告，未改变依赖且实际计算完成；仅仿真模型参数，未做动捕、真机或 PX4 SITL 实测。未通过更改目标速度、捕获几何或接触模型追求成功。\n')
    (directory/'MUJOCO_REVALIDATION_RESULTS.md').write_text('\n'.join(text),encoding='utf-8')
    failures=['# 所有失败案例的逐试验分析\n','每例只列已观察到的失败条件，不能将单个条件当作已经识别的唯一因果。完整实际首次接触前/后状态见对应 JSON；完整物理时序见 NPZ。主对照与两个独立诊断以 method 分列。\n']
    for r in summary['failures']:
        failures += [f"## {r['trial_id']}\n",f"- 方法 `{r['method']}`，目标速度 {r['target_speed_mps']} m/s，repeat={r['repeat']}，seed={r['random_seed']}，结果 `{r['outcome']}`。",
            f"- 首次实际接触 {f(r['first_contact_time_s'],6)} s；相对规划时刻 {f(r['first_contact_delay_s'],6)} s。观察窗起点 {f(r['observation_start_s'],6)} s，时长 {r['observation_duration_s']} s。",
            f"- 观察到的失败条件：{r['observed_failure_conditions']}。",
            f"- 几何接触占比 {f(r['geometric_contact_fraction'],4)}，末端占比 {f(r['terminal_contact_fraction'],4)}；脱离 {r['contact_breaks']} 次，复接 {r['contact_reentries']} 次，首次保持 {f(r['first_contact_episode_s'],3)} s，最长保持 {f(r['longest_contact_episode_s'],3)} s。",
            f"- 碰撞前相对法向/切向速度 {f(r['relative_velocity_normal_mps'],5)}/{f(r['relative_velocity_tangent_mps'],5)} m/s；alpha={f(r['pre_alpha'],5)} rad，alpha_dot={f(r['pre_dalpha'],5)} rad/s。",
            f"- 接触后摆角峰值 {f(r['post_contact_alpha_peak_rad'],5)} rad，在 t−t_c={f(r['post_contact_alpha_peak_time_after_contact_s'],4)} s；位置 RMS={f(r['position_rms_norm_m'],5)} m，饱和标记={r['saturation_any']}。",
            f"- [完整状态 JSON](trials/{r['trial_id']}.json) · [完整时序 NPZ](trials/{r['trial_id']}.npz) · [诊断 PNG](failure_figures/{r['trial_id']}.png) · [PDF](failure_figures/{r['trial_id']}.pdf)\n"]
    (directory/'FAILURE_CASES.md').write_text('\n'.join(failures),encoding='utf-8')
    print(directory/'MUJOCO_REVALIDATION_RESULTS.md')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir',type=Path,default=DEFAULT_OUTPUT)
    args=parser.parse_args()
    report(args.input_dir)
