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
