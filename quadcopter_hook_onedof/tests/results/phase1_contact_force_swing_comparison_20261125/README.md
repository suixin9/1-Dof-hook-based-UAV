# 质心规划与钩尖规划的接触力和摆角对比

左图是无人机挂钩与载荷的有效物理接触**合力模长**（N），只绘制大于 0 N 的物理步；没有接触的时刻留空。力由 MuJoCo 的 `mj_contactForce` 逐接触对转换至世界系后合成，包含接触切向分量。此处的“挂钩接触力”来自真实碰撞胶囊，**并非**钩尖 site 力传感器或旧 `constraint_force` 最小二乘折算值。右图是 1-DoF 被动关节的有符号摆角（°）。

比较使用 `tests/data/simu_phase1_hook_tip_flatness.pickle` 中的 `baseline_com` 和 `hook_tip_flatness` 两组同条件参考，分别重新运行完整的 11 s Phase-1 闭环仿真。两组重跑的首次接触时刻分别为 3.648 s、3.669 s，与旧结果逐项一致；摆角数组与旧结果的最大误差为 0 rad。力按 1 ms 物理步采样，摆角按 10 ms 控制周期采样。两组接触力峰值为 4.603 N、3.921 N，摆角绝对峰值为 29.93°、24.31°。这些仅是此两次具体运行的数值比较，不代表总体成功率或统计显著性。

本图沿用原 Phase-1 的模型与载荷设置（`LOAD_MASS = 0.1 kg`），**不是**后续 35 g / 1.5 m/s 视频工况。论文使用时应与前一张 Phase-1 规划轨迹图配对，并在图注中明确工况。

`contact_force_and_swing_comparison.pdf` 是矢量图；PNG 是 300 dpi 预览。各方法的接触力正值 CSV、摆角 CSV 和 `summary.json` 记录了原始曲线与核查结果。

复现：

```bash
cd /home/sx/quadrotor-hook-1DoF
/home/sx/hook_env/bin/python -m quadcopter_hook_onedof.tests.plot_phase1_contact_force_swing_comparison
```
