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
