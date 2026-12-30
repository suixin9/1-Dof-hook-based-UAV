# 论文正式仿真数据与图表

正式默认工况为 **1.40 m、1.00 m/s、G3 闭合圆环**。有效开口半径为 5 mm，物理步长为 0.5 ms，控制周期为 10 ms，钩间接触参数为 `solref=(0.005, 1)`。全部 300 条正式试验及 3 条名义记录使用原始归档。冻结文件记录几何、模型、规划器、控制器、初态、定位误差协议和成功判据，并提供原始文件的 SHA-256 清单。[默认配置](formal_default.json) · [原始文件校验清单](archive_sha256.csv) · [原实验协议与数据](../g3_closed_ring_antal_paper_20261208/README.md)

## 三线表

- [Table I · Grasping success rate](tables/table_I_grasping_success_rate.tex) · [CSV](tables/table_I_grasping_success_rate.csv)
- [Table II · Task completion time](tables/table_II_task_completion_time.tex) · [CSV](tables/table_II_task_completion_time.csv)
- [Table III · Performance comparison](tables/table_III_performance_comparison.tex) · [CSV](tables/table_III_performance_comparison.csv)

每张英文表均含目标准确、目标平面内 (y,z) 两轴分别存在 ±3 mm 均匀估计误差两组。导入 Overleaf 时在导言区使用 `\usepackage{booktabs}`。每组每方法 50 次。CoM with hovering、CoM without hovering、Hook tip without hovering 在目标准确组分别成功 50、21、50 次，带误差组分别成功 36、18、50 次。成功按原持续挂接和起吊判据判定。时间和性能以成功试验的均值和样本标准差报告。钩尖误差是在真实目标平面内插值测得的径向误差，表中括号给出有效样本数。任务计时含悬停，持续离地达到 1 mm 为起吊段开始，持续达到 0.10 m 为任务完成。[逐次试验](raw_data/trials.csv) · [初态与误差样本](raw_data/paired_samples.csv)

## 六张独立图

- 杆端 E 与钩尖 H 的加速度 x 分量。[PDF](figures/acceleration_x.pdf) · [300 dpi PNG](figures/acceleration_x.png) · [CSV](raw_data/acceleration_x.csv)
- 杆端 E 与钩尖 H 的加速度 z 分量。[PDF](figures/acceleration_z.pdf) · [300 dpi PNG](figures/acceleration_z.png) · [CSV](raw_data/acceleration_z.csv)
- 两种动态规划的实际钩尖 x-z 轨迹，圆环用其中心平面上的侧投影表示。[PDF](figures/hook_tip_trajectory.pdf) · [300 dpi PNG](figures/hook_tip_trajectory.png) · [CSV](raw_data/hook_tip_trajectory.csv)
- 目标准确组的首次穿越位置。[PDF](figures/target_plane_crossings_clean.pdf) · [300 dpi PNG](figures/target_plane_crossings_clean.png) · [CSV](raw_data/target_plane_crossings_clean.csv)
- 带目标位置估计误差组的首次穿越位置。[PDF](figures/target_plane_crossings_noisy.pdf) · [300 dpi PNG](figures/target_plane_crossings_noisy.png) · [CSV](raw_data/target_plane_crossings_noisy.csv)
- 三种方法全程被动关节角 α。[PDF](figures/passive_joint_angle.pdf) · [300 dpi PNG](figures/passive_joint_angle.png) · [CSV](raw_data/passive_joint_angle.csv)

代表性曲线统一采用原先归档的无扰动名义试验。动态轨迹分别截在与载荷首次实际接触之前，CoM 和 HT-PVA 的首次接触时间分别为 2.1305 s 和 1.9330 s。关节角为机体相对关节角，全程使用实际秒数与角度。

加速度根据 HT-PVA 名义试验保存的位姿、速度和控制输入重算，使用世界坐标与统一的重力约定，并以刚体运动学独立交叉核对。统计用 0–1.9325 s 的 3866 个物理步。以 (a_H-a_E) 为差值，x 方向 RMS / 峰值为 **0.242 / 0.494 m/s²**，z 方向为 **0.067 / 0.167 m/s²**，三维差值模长为 **0.251 / 0.496 m/s²**。相对于 $\|a_E+ge_z\|$ 的误差 RMS / 峰值为 **2.55% / 5.08%**。[三轴时序](raw_data/precontact_acceleration_xyz.csv) · [误差统计](raw_data/precontact_acceleration_statistics.csv)

散点均为相邻物理步插值所得的第一次向前穿越，以载荷实际位姿定义当时的目标平面。圆形记号表示在首次机载组件与载荷接触之前穿越，三角形表示在接触时或之后穿越。实心表示抓取并持续起吊成功，空心表示失败。目标准确组 150 次均有穿越，其中 101 次在接触前。带估计误差组 149 次有穿越，其中 72 次在接触前。唯一未穿越的是带误差组动态 CoM 第 49 号，归档 CSV 保留该试验。[分组计数](raw_data/target_plane_crossing_counts.csv)

## 预接触稳定性复核

使用 HT-PVA 名义轨迹的 0–1.9330 s 区间，右端按接触前参考的左极限处理。实际 XML 给出 $m_E=0.0014$ kg、$L=0.40$ m、$c=10^{-4}$ N·m·s/rad。关节中心和无人机质心重合。$k_d=0.446429\ \mathrm{s}^{-1}$，$k_p$ 范围为 24.1767–24.7479 s⁻²，$\max \dot k_p=4.1785\ \mathrm{s}^{-3}$，最小参考轴向拉力为 0.013734 N。代码沿用前倾为正的惯性杆角，论文后倾为正的杆角与其互为相反数。按这一符号关系核对，两种恢复系数公式的最大差值为 $1.78\times10^{-14}\ \mathrm{s}^{-2}$。

现有 Lyapunov 充分条件在该等效杆齐次线性误差模型上成立。常数 $\epsilon$ 的可行开区间为 **(0.085188, 0.446429) s⁻¹**。使用此前的 $\epsilon=0.27400455\ \mathrm{s}^{-1}$ 时，最小采样裕量为 **4.6307 s⁻³**。参考等效杆动力学残差 RMS 为 **0.5372 rad/s²**，峰值为 **1.2868 rad/s²**。结果范围限于预接触等效模型及该参考轨迹。[数值结果](stability.json) · [解析时序](raw_data/stability_reference.csv)

## 0.25 ms 复核

在已有带误差组中，按方法和原成功状态分别选取编号最小的一次可执行试验。Hook tip without hovering 在原组没有失败试验，因此共复核五组。在 0.25 ms 下五组的实际挂接起吊判定均保持一致。以下深度为全程最大穿透，按 **0.50 ms → 0.25 ms** 记录。

- CoM with hovering #1 成功，0.371 → 0.370 mm。#9 失败，0.103 → 0.103 mm。
- CoM without hovering #3 成功，0.834 → 0.788 mm。#1 失败，0.665 → 0.621 mm。
- Hook tip without hovering #1 成功，1.203 → 1.209 mm。

细步长时序和判据单独存档。三张论文表均基于原 0.50 ms 全部 300 条正式试验。[选样记录](timestep_check/selection.csv) · [复核 CSV](timestep_check/comparison.csv) · [0.25 ms 原始数据](timestep_check/raw/)

## 动画

三个无扰动名义试验均回放至保存的任务末帧。视频为 1920×1080、60 fps 的 MP4，使用相同固定侧视相机、视场与光照，白色背景、灰色格子地面和深灰模型。每张原始 PNG 帧旁有对应的 `frame_times.csv`，记录播放时刻、原始仿真时刻和物理步索引。[相机和源数据](animations/camera_and_sources.json)

- [CoM with hovering · MP4](animations/com_with_hovering_side.mp4) · [PNG 帧与时刻](animations/frames/com_with_hovering_side/)
- [CoM without hovering · MP4](animations/com_without_hovering_side.mp4) · [PNG 帧与时刻](animations/frames/com_without_hovering_side/)
- [Hook tip without hovering · MP4](animations/hook_tip_without_hovering_side.mp4) · [PNG 帧与时刻](animations/frames/hook_tip_without_hovering_side/)

## 复现

从 `quadcopter_hook_onedof/` 运行以下命令。`raw_data/trials.csv` 中的 `source_npz` 路径以[原完整实验目录](../g3_closed_ring_antal_paper_20261208/)为基准。渲染可使用系统 `ffmpeg` 或通过 `--ffmpeg /path/to/ffmpeg` 指定编解码器。

```bash
export PYTHONPATH=.. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python_hook=/home/sx/hook_env/bin/python
out=tests/results/g3_closed_ring_paper_release_reproduced
"$python_hook" tests/export_antal_paper_figures.py --output "$out"
"$python_hook" tests/recheck_antal_paper_timestep.py --output "$out"
MUJOCO_GL=egl "$python_hook" tests/render_antal_paper_side.py --output "$out"
```

[图表生成脚本](../../export_antal_paper_figures.py) · [步长复核脚本](../../recheck_antal_paper_timestep.py) · [动画渲染脚本](../../render_antal_paper_side.py)
