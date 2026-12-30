# 论文最终仿真实验｜0.75 m

正式统计来自 50 组配对初态。三种方法均使用 Phase 2.4 刚体模型、0.0608 kg 载荷、半径 14.698 mm 的目标圆域、5 ms 钩间接触时间常数、0.5 ms 物理步长和 10 ms 控制周期。两条动态参考直接读取 Phase 2.4，名义终端速度为 1.50 m/s、加速度为零。对 CoM 方法，终端条件施加于其规划对象质心，实际钩尖速度以逐次测量为准。随机样本作用于初始状态，三种方法使用同一实际初态和同一载荷初态；各自采用固定名义参考。位置各轴均匀分布 ±10 mm，线速度各轴 ±0.03 m/s，俯仰 ±2°，被动关节角 ±3°。使用既有扰动协议和根种子 20261110，运行前保存了 50 组子种子和完整样本。

悬停基线到达 Phase 1 几何验证路径的入口后停住。实际钩尖距对准点不大于 5 mm、速度不大于 0.03 m/s 时，在第一个满足条件的控制时刻出发，经圆心插入并竖向就位。横向插入和竖向就位采用各自限速的五次多项式，悬停对准最多允许 2 s。就位后采用相同的 3 s 五次起吊生成器，终点与存档 CoM 方法相同，从其自己的抓取末态连接。两条动态方法保留各自原起吊参考。

## 成功判据与统计区间

任务从第一帧控制更新计时。箱底离地 0.10 m 是统一的任务高度，采用既有论文场景中用于识别载荷抬升的物理高度标记，和无人机参考上升 1 m 属于不同的量。沿用 Phase 2.4 的接触占比筛选，计划起吊开始后前 2 s 的钩间接触比例至少 80%，最终 0.5 s 超过 80%，且最终窗口箱底持续高于或等于任务高度。任务完成时刻是最终连续抬升段首次达到 0.10 m 的时刻，阈值时间由相邻物理步线性插值。最后确认用来判定是否成功，确认窗口不额外加到已达到高度的完成时间上。接近与抓取计时从开始到最终连续离地段的 1 mm 箱底阈值，包含悬停、对准、等待及挂接，此后至 0.10 m 阈值记为起吊时间。

成功试验的性能和计时采用均值与样本标准差。CoM 三维位置 RMSE 为从任务起点到完成时刻的时间加权误差，接触力峰值和被动关节角绝对峰值取相同区间。接触力为机载系统作用于载荷的世界系接触合力模，地面反力单独存档。目标平面径向误差使用实际运动的载荷局部目标平面，取钩尖第一次由负到非负穿越的插值径向距离。首次物理接触单独记录。没有穿越时径向误差为空，论文表显示 N/A 或只统计有效样本，并给出 n。失败试验的诊断按同样的指标定义保留至各自完整计划结束、对准超时或数值中止时刻。

## 批量结果

- **CoM with hovering** 成功 3/50（6.0%）。平均总时间 4.4593 ± 0.0002 s，接近与抓取 4.0085 ± 0.0042 s，起吊 0.4508 ± 0.0041 s。CoM RMSE 为 30.532 ± 0.418 mm，平面径向误差 3.153 ± 0.014 mm（有效成功样本 3/3），接触力峰值 0.944 ± 0.008 N，被动关节角峰值 14.842 ± 0.342°。按首个失败标记归类，悬停对准超时 47 次。全部并存标记见逐次记录。
- **CoM without hovering** 成功 50/50（100.0%）。平均总时间 2.0018 ± 0.0014 s，接近与抓取 1.5833 ± 0.0017 s，起吊 0.4185 ± 0.0016 s。CoM RMSE 为 41.639 ± 1.229 mm，平面径向误差 5.049 ± 1.050 mm（有效成功样本 50/50），接触力峰值 4.928 ± 0.481 N，被动关节角峰值 40.032 ± 0.071°。
- **Hook tip without hovering** 成功 50/50（100.0%）。平均总时间 2.1715 ± 0.0076 s，接近与抓取 1.7910 ± 0.0158 s，起吊 0.3805 ± 0.0155 s。CoM RMSE 为 59.561 ± 2.421 mm，平面径向误差 6.239 ± 0.711 mm（有效成功样本 50/50），接触力峰值 2.953 ± 0.657 N，被动关节角峰值 32.974 ± 0.654°。

动态方法的 50 个配对样本中，只有 CoM 成功的有 0 组，只有 Hook tip 成功的有 0 组。在本组工况中，Hook tip 的平均峰值接触力低 40.1%，平均峰值关节角低 17.6%，平均总时间长 0.170 s，CoM 跟踪 RMSE 和过目标平面径向误差均较大。表 II–III 是各方法自己的成功子样本统计，不能解释为只在共同成功样本上的配对差。

47 次悬停超时中，47 次在进入正式对准检查窗口前已发生钩间接触。47 次曾分别达到位置和速度容差，但二者在任何一个检查时刻都未同时满足。这说明该项比较受本次 CoM 接近轨迹的被动钩尖摆动及对准策略影响，悬停组的成功率不宜外推至采用其他策略的悬停抓取。

图 C–E 使用同一无扰动初始状态，分别复用两条 Phase 2.4 动态记录，并补跑一条悬停记录。这三条名义运行不计入 50 组成功率。图 C 标示静止载荷的初始目标中心和平面，轨迹沿 x 取目标附近的连续区间。图 D–E 保留完整记录和统一任务时钟。
- 默认工况 CoM with hovering 未成功（悬停对准超时）。
- 默认工况 CoM without hovering 成功。
- 默认工况 Hook tip without hovering 成功。

## 引用既有稳定性结果

- 无接触 HT-PVA 接近段的 \(\|a_H-a_E\|\) RMS 和峰值分别为 0.3626 和 0.5606 m/s²。相对 \(\|a_E+ge_z\|\) 的 RMS 和峰值为 3.694% 和 5.872%。
- 最小参考轴向拉力 13.5622 mN，最小恢复系数 \(k_p=23.37653\,\mathrm{s^{-2}}\)。常数 \(\epsilon\) 可行开区间为 (0.1015805, 0.4464286) s⁻¹。固定 \(\epsilon=0.27400455\) s⁻¹ 时，图 B 存档节点最小裕量 4.10653 s⁻³。
- 参考动力学残差 RMS 为 0.36389 rad/s²。等效非线性模型在零初始误差下的杆角 RMS / 峰值为 1.082° / 1.538°，钩尖几何误差 RMS / 峰值为 9.148 / 13.002 mm。

这些结果限定于给定参考轨迹的预接触等效模型。完整刚体闭环和接触过程的渐近稳定性不在结论范围内。

## 文件与复现

- Table I [CSV](table_I_grasping_success_rate.csv) · [LaTeX](table_I_grasping_success_rate.tex)
- Table II [CSV](table_II_task_completion_time.csv) · [LaTeX](table_II_task_completion_time.tex)
- Table III [CSV](table_III_grasping_performance.csv) · [LaTeX](table_III_grasping_performance.tex)
- Figure A [PDF](figure_A_acceleration.pdf) · [PNG](figure_A_acceleration.png) · [CSV](figure_A_acceleration.csv)
- Figure B [PDF](figure_B_lyapunov_margin.pdf) · [PNG](figure_B_lyapunov_margin.png) · [CSV](figure_B_lyapunov_margin.csv)
- Figure C [PDF](figure_C_hook_tip_trajectory.pdf) · [PNG](figure_C_hook_tip_trajectory.png) · [CSV](figure_C_hook_tip_trajectory.csv)
- Figure D [PDF](figure_D_contact_force.pdf) · [PNG](figure_D_contact_force.png) · [CSV](figure_D_contact_force.csv)
- Figure E [PDF](figure_E_joint_angle.pdf) · [PNG](figure_E_joint_angle.png) · [CSV](figure_E_joint_angle.csv)
- [冻结协议](protocol.json) · [配对随机样本](paired_samples.csv) · [逐次试验指标与失败记录](trials.csv) · [名义工况指标](nominal_metrics.csv) · [完整状态、控制、参考和接触原始 NPZ](raw/)
- [实验脚本](../../run_paper_final_grasping.py) · [表格、论文图和报告脚本](../../export_paper_final_grasping.py)

LaTeX 表格使用 booktabs，Overleaf 导言区需有 `\usepackage{booktabs}`。运行以下命令可在新目录复现。仅重导出现有结果时执行最后一行并指向已有输出目录。

~~~bash
out=tests/results/paper_final_grasping_reproduced
PYTHONPATH=.. /home/sx/hook_env/bin/python tests/run_paper_final_grasping.py prepare --output "$out"
PYTHONPATH=.. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /home/sx/hook_env/bin/python tests/run_paper_final_grasping.py run --output "$out" --workers 12
PYTHONPATH=.. /home/sx/hook_env/bin/python tests/export_paper_final_grasping.py --output "$out"
~~~
