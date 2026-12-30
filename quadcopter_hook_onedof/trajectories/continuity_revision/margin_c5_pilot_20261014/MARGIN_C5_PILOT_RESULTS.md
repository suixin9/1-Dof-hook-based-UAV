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
| 1.5 | Phase3 r00固定Margin | sustained_capture | sustained_capture | 0 |
| 1.75 | Phase3 r00固定Margin | transient_escape | transient_escape | 0 |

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

| case | cell | post | 历史判据 | Stage1判据 | 几何/检测tc s | eng候选延迟ms | alpha峰rad |
|---|---|---|---|---|---|---:|---:|
| v1.5_r00 | A1 | native | sustained_capture | sustained_capture | 3.668 / 3.669 | 160 | 0.424 |
| v1.5_r00 | A2 | native | sustained_capture | sustained_capture | 3.667 / 3.668 | 166 | 0.552 |
| v1.5_r00 | B1 | native | sustained_capture | sustained_capture | 3.680 / 3.681 | 118 | 0.402 |
| v1.5_r00 | B2 | native | sustained_capture | sustained_capture | 3.679 / 3.680 | 117 | 0.536 |
| v1.5_r00 | B1 | historical_common_0.7_3.0 | sustained_capture | sustained_capture | 3.680 / 3.681 | 118 | 0.579 |
| v1.5_r04 | A1 | native | transient_escape | transient_escape | 3.664 / 3.665 | 未满足 | 0.448 |
| v1.5_r04 | A2 | native | transient_escape | transient_escape | 3.662 / 3.663 | 未满足 | 0.950 |
| v1.5_r04 | B1 | native | sustained_capture | sustained_capture | 3.676 / 3.677 | 120 | 0.401 |
| v1.5_r04 | B2 | native | sustained_capture | sustained_capture | 3.674 / 3.675 | 119 | 0.535 |
| v1.5_r04 | B1 | historical_common_0.7_3.0 | sustained_capture | sustained_capture | 3.676 / 3.677 | 120 | 0.579 |
| v1.75_r00 | A1 | native | sustained_capture | sustained_capture | 3.282 / 3.283 | 132 | 0.495 |
| v1.75_r00 | A2 | native | transient_escape | transient_escape | 3.289 / 3.290 | 未满足 | 0.561 |
| v1.75_r00 | B1 | native | sustained_capture | sustained_capture | 3.292 / 3.293 | 112 | 0.474 |
| v1.75_r00 | B2 | native | sustained_capture | sustained_capture | 3.298 / 3.299 | 102 | 0.575 |
| v1.75_r00 | B1 | historical_common_0.7_3.0 | sustained_capture | sustained_capture | 3.292 / 3.293 | 112 | 0.507 |
| v1.75_r02 | A1 | native | sustained_capture | sustained_capture | 3.291 / 3.292 | 129 | 0.497 |
| v1.75_r02 | A2 | native | transient_escape | transient_escape | 3.298 / 3.299 | 未满足 | 0.535 |
| v1.75_r02 | B1 | native | sustained_capture | sustained_capture | 3.301 / 3.302 | 105 | 0.478 |
| v1.75_r02 | B2 | native | sustained_capture | sustained_capture | 3.309 / 3.310 | 97 | 0.580 |
| v1.75_r02 | B1 | historical_common_0.7_3.0 | sustained_capture | sustained_capture | 3.301 / 3.302 | 105 | 0.505 |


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
