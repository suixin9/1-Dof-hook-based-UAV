# 新版 HT-PVA 论文正式仿真

冻结方案为名义目标平面穿越前向加速度 **+0.75 m/s²**，接近距离 1.40 m，名义过平面前向速度 1.00 m/s，载荷采用 G3 闭合圆环。沿用原控制器、0.50 ms 物理步长、10 ms 控制周期、接触配置、定位误差范围和挂接起吊判据。两种 CoM 方法的 200 条正式记录直接复用，新版 HT-PVA 的 100 条正式记录均重新仿真。名义图使用同一无扰动初态的已归档轨迹。原 HT-PVA 的 100 条正式记录保留在原目录。[冻结协议及源文件校验](protocol.json) · [原正式试验](../g3_closed_ring_antal_paper_20261208/README.md) · [优化试验记录](../ht_pva_closed_ring_contact_optimization_20261208/README.md)

## 三张论文表

- [Table I · Grasping success rate](tables/table_I_grasping_success_rate.tex) · [CSV](tables/table_I_grasping_success_rate.csv)
- [Table II · Task completion time](tables/table_II_task_completion_time.tex) · [CSV](tables/table_II_task_completion_time.csv)
- [Table III · Hook tip position error](tables/table_III_hook_tip_position_error.tex) · [CSV](tables/table_III_hook_tip_position_error.csv)

在目标准确及目标平面内两轴各施加 ±3 mm 定位估计误差的两组中，新版 HT-PVA 均为 **50/50**。CoM with hovering 为 50/50 和 36/50，CoM without hovering 为 21/50 和 18/50。计时从任务开始，包含悬停，对离地高度持续达到 1 mm 和 0.10 m 的两个时刻分别插值，得到起吊开始和任务完成。位置误差统计成功试验中任务完成前的第一次向前穿越，采用真实载荷运动定义的目标平面内径向误差。表 II、III 使用均值和样本标准差，表 III 另列有效样本数。导入 LaTeX 时需加载 booktabs 宏包。[正式逐次数据](trials.csv) · [100 条新版 HT-PVA 记录](optimized_ht_pva_trials.csv) · [配对初态和噪声](paired_samples.csv)

新版 HT-PVA 目标准确组和带误差组的总任务时间分别为 3.100 ± 0.002 s 和 3.099 ± 0.002 s，径向误差分别为 **2.046 ± 0.511 mm** 和 **2.487 ± 1.353 mm**。带误差组径向误差较旧版的 2.124 ± 1.053 mm 略大。两组新版试验均完成任务。旧版与新版对比，准确组平均峰值接触力为 5.468 → 2.442 N，带误差组为 4.951 → 2.130 N。带误差组平均峰值关节角为 28.04° → 26.03°，平均首次接触钩尖前向速度为 1.070 → 1.050 m/s。接触力、关节角、速度和失败诊断保留在逐次数据中。

## 四组独立曲线图

每张图单独输出单栏尺寸的矢量 PDF、300 dpi PNG 和 CSV。参考轨迹用虚线，实际轨迹用实线。图仅使用归档的仿真数据与基于新版参考的等效方程积分数据。参考与实际轨迹的呈现借鉴 Antal 等人的 Fig. 6、8，速度事件标记借鉴 Swooper 的 Fig. 7，轨迹方法对照参考 Zhou 等人的 Fig. 8。[Antal 等人](https://arxiv.org/pdf/2304.02444#page=8) · [Swooper](https://arxiv.org/html/2603.05935v1#S5.F7) · [Zhou 等人](https://arxiv.org/pdf/1907.01531#page=7)

### 1. Validation of the dynamic approximation

- 水平加速度 $a_{E,x}$、$a_{H,x}$。[PDF](figures/acceleration_x.pdf) · [PNG](figures/acceleration_x.png) · [CSV](raw_data/acceleration_x.csv)
- 竖直加速度 $a_{E,z}$、$a_{H,z}$。[PDF](figures/acceleration_z.pdf) · [PNG](figures/acceleration_z.png) · [CSV](raw_data/acceleration_z.csv)

使用新版名义试验保存的状态及控制输入重算世界坐标加速度，并与刚体运动学交叉核对。预接触窗口严格取 $t<1.955$ s，共 3910 个物理步。$a_H-a_E$ 的 x 分量 RMS / 峰值为 0.220 / 0.455 m/s²，z 分量为 0.057 / 0.089 m/s²。三维差值模长的 RMS / 峰值为 **0.228 / 0.457 m/s²**，相对 $\|a_E+g e_z\|$ 的 RMS / 峰值为 **2.31% / 4.65%**。最小实际轴向拉力为 **0.01350 N**。[完整加速度时序](raw_data/precontact_acceleration_xyz.csv) · [误差统计](raw_data/precontact_acceleration_statistics.csv)

### 2. Hook tip trajectory planning and quadrotor trajectory reconstruction

- 预接触的水平重建补偿量及实际相对位移变化。两条曲线均取质心相对于钩尖的前向位移变化，分别扣除各自初值，即 $\Delta d_x=[x_Q(t)-x_H(t)]-[x_Q(0)-x_H(0)]$。参考和实际相对位移均从 0 mm 起画，纵轴为 Horizontal compensation (mm)。[PDF](figures/horizontal_reconstruction.pdf) · [PNG](figures/horizontal_reconstruction.png) · [CSV](raw_data/horizontal_reconstruction.csv)
- 预接触的期望和实际惯性杆倾角 $\beta$，以前倾为负、后倾为正。用保存的刚体位姿重算 $\beta=\operatorname{atan2}(-\ell_x,-\ell_z)$，其中 $\ell$ 为从关节到杆端的惯性系方向。参考角则由归档的钩尖期望加速度独立计算。两者均与现有图的符号和数值一致。杆角跟踪误差 RMS 为 1.56°，峰值为 2.88°。[PDF](figures/rod_angle_tracking.pdf) · [PNG](figures/rod_angle_tracking.png) · [CSV](raw_data/rod_angle_tracking.csv)
- 钩尖和无人机质心的三维位置跟踪误差。[PDF](figures/tracking_error.pdf) · [PNG](figures/tracking_error.png) · [CSV](raw_data/tracking_error.csv)

使用同一名义试验，钩尖和质心的预接触位置误差 RMS 分别为 **17.69 mm** 和 **13.02 mm**，峰值分别为 30.34 mm 和 29.16 mm。该时域跟踪误差和表 III 的首次穿越径向误差采用各自的统计定义。[名义数据摘要](nominal_summary.json)

### 3. Stability analysis of the passive hook

- 等效齐次线性模型的杆角误差。[PDF](figures/angular_error.pdf) · [PNG](figures/angular_error.png) · [CSV](raw_data/angular_error.csv)
- 同一组响应的 Lyapunov 函数值，纵坐标从 0 起画。[PDF](figures/lyapunov_function.pdf) · [PNG](figures/lyapunov_function.png) · [CSV](raw_data/lyapunov_function.csv)

从实际模型得到 $m_E=0.0014$ kg、$L=0.40$ m、$c=10^{-4}$ N·m·s/rad 和 $k_d=0.446429$ s⁻¹。用新版名义参考轨迹在实际预接触区间重新计算，内部分段点取两侧单边导数。$k_p=24.1763$–$24.8083$ s⁻²，$\max\dot k_p=4.1785$ s⁻³，参考轴向拉力最小值为 0.01364 N。**充分条件成立**，$\epsilon$ 可行开区间为 **(0.085188, 0.446429) s⁻¹**，绘图值取 0.27400455 s⁻¹，最小采样裕量为 4.6307 s⁻³。参考动力学残差 RMS / 峰值为 **0.5811 / 1.2868 rad/s²**。

两图对等效齐次线性误差方程积分至首碰撞左极限。分别施加 $\pm3^\circ$ 初始杆角误差和 $\pm0.3$ rad/s 初始杆角速度误差，另一初值置零。正负同幅扰动的 $V$ 曲线重合。两组 $V$ 在最后一帧约为初值的 42.5% 和 41.1%。结论的范围为预接触等效模型在该参考轨迹附近的齐次线性化误差响应。[稳定性数值](stability.json) · [参考系数与残差 CSV](raw_data/stability_reference.csv)

#### 20 s 等效误差模型延拓

- [Angular error extended · PDF](figures/angular_error_extended.pdf) · [PNG](figures/angular_error_extended.png) · [CSV](raw_data/angular_error_extended.csv)
- [Lyapunov function extended · PDF](figures/lyapunov_function_extended.pdf) · [PNG](figures/lyapunov_function_extended.png) · [CSV](raw_data/lyapunov_function_extended.csv)

延拓继续积分 $\ddot e_\beta+k_d\dot e_\beta+k_p(t)e_\beta=0$。在 $0\le t<1.955$ s 使用新版 HT-PVA 参考的时变系数，在 $t\ge1.955$ s 冻结为预接触终点左极限 **$k_p^-=24.581696\ \mathrm{s}^{-2}$**。两段均使用真实阻尼系数 **$k_d=0.446429\ \mathrm{s}^{-1}$**。竖虚线标出切换时刻。实色和浅色曲线分别对应时变参考区间和终端系数固定区间。该积分只描述无外力的等效齐次线性误差模型。

固定系数段满足 $k_d>0$ 和 $k_p^->0$，极点为 **$-0.223214\pm4.952966i\ \mathrm{s}^{-1}$**，故延拓模型的误差渐近趋于零。取 $\epsilon=0.27400455\ \mathrm{s}^{-1}$ 时，固定段 $\dot k_p=0$，$\epsilon k_p^-=6.735497\ \mathrm{s}^{-3}$。时变段与固定段均满足 $\epsilon<k_d$ 和 $\epsilon k_p-\dot k_p/2>0$。切换时状态与 $k_p$ 连续，$V$ 因此连续。四个非零扰动的解析 $\dot V$ 在两段均为负，数值序列均严格单调下降。

| 初始扰动 | 20 s 角误差绝对值 (deg) | 20 s 角速度误差绝对值 (rad/s) | $V(20)/V(0)$ |
| --- | ---: | ---: | ---: |
| 初始角度 ±3° | 0.00166 | 0.00301 | 0.0135% |
| 初始角速度 ±0.3 rad/s | 0.03942 | 0.000389 | 0.0130% |

正负成对初值的末态互为相反数，$V$ 曲线重合。原 1.955 s 图与 CSV 保留，延拓结果独立存档。[延拓数值与杆角符号核查](stability_extended.json)

### 4. Comparison of different trajectory planning methods

- 两种不悬停方法的实际钩尖 x–z 轨迹。[PDF](figures/hook_tip_comparison.pdf) · [PNG](figures/hook_tip_comparison.png) · [CSV](raw_data/hook_tip_comparison.csv)
- 实际钩尖前向速度及各自首次接触时刻。[PDF](figures/velocity_comparison.pdf) · [PNG](figures/velocity_comparison.png) · [CSV](raw_data/velocity_comparison.csv)

比较图中的 CoM 和 Hook tip 均指不悬停方法。空间图以十字标记圆环中心，以空心圆标记各自首碰撞时的钩尖位置。速度图以竖虚线标记首次实际接触时刻。两图的接触后曲线为浅色实线，统一显示到两个方法中较晚首次接触后的 0.25 s。无扰动名义试验中，CoM 和新版 Hook tip 的第一次向前过平面速度分别为 0.123 m/s 和 1.037 m/s，首次接触分别发生在 2.1305 s 和 1.9550 s。[事件时刻与位置](raw_data/nominal_events.csv)

#### 前向速度核查

两种方法的名义目标平面时刻均为 **1.9500 s**，计划起吊均从 **2.1000 s** 开始。CoM 方法按静态挂钩几何进行对准，从 1.10 s 到 2.10 s 的质心参考为 **1.000 m/s、0 m/s²**。Hook tip 方法在 1.9500 s 给钩尖指定 **1.000 m/s、+0.75 m/s²**。相同名义速度施加在各自的规划对象上。优化后的钩尖及重建质心参考速度都随时间变化，在名义过平面时二者前向速度正好均为 1.000 m/s。记录的控制周期指令与归档参考逐项核对一致。

| 方法及事件 | 时刻 (s) | 质心参考速度 (m/s) | 实际质心速度 (m/s) | 实际钩尖速度 (m/s) | 钩尖相对质心速度 (m/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| CoM · 接触前钩尖速度峰值 | 1.2490 | 1.000 | 1.063 | 1.983 | +0.919 |
| CoM · 峰值后的接触前谷值 | 1.9345 | 1.000 | 0.969 | 0.033 | −0.936 |
| CoM · 实际过平面 | 2.0208 | 1.000 | 0.982 | 0.123 | −0.859 |
| CoM · 首次接触 | 2.1305 | 1.000 | 0.993 | 0.443 | −0.551 |
| Hook tip · 实际过平面 | 1.9502 | 1.000 | 1.016 | 1.037 | +0.021 |
| Hook tip · 首次接触 | 1.9550 | 1.003 | 1.013 | 1.042 | +0.029 |

CoM 工况从峰值到谷值，实际钩尖减速 **1.949 m/s**，实际质心减速 **0.094 m/s**。惯性杆角速度由 −1.899 rad/s 变为 +1.939 rad/s，钩尖相对质心的前向速度由 +0.919 m/s 转为 −0.936 m/s，贡献了峰谷速度差的 **95.2%**。杆角速度是由保存的刚体状态和运动学雅可比计算的，直杆和弯钩共同给出的运动学相对速度与日志一致。峰值和谷值均发生于接触前，且都处于 CoM 的恒速参考段。CoM 实际过平面比名义晚 **70.8 ms**，而 Hook tip 仅晚 **0.21 ms**。因此，峰谷主要来自加速后被动挂钩的前后摆动，两种规划对象及重建方式则决定了抵达目标时这种相对运动有多大。[事件速度 CSV](raw_data/velocity_audit_events.csv) · [CoM 速度时序](raw_data/velocity_audit_com.csv) · [Hook tip 速度时序](raw_data/velocity_audit_ht.csv)

## 复现

从项目目录执行以下命令。全新目录中先生成 100 条新版物理步数据，再导出图表。已有数据目录可直接重新运行导出脚本。

~~~bash
export PYTHONPATH=.. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python_hook=/home/sx/hook_env/bin/python
out=tests/results/g3_closed_ring_optimized_paper_reproduced
"$python_hook" tests/run_final_ht_pva_paper_trials.py --output "$out" --workers 16
"$python_hook" tests/export_final_ht_pva_paper.py --output "$out"
~~~

已有数据目录中，可使用 --figure-revision-only，仅更新本轮指定的新图、Lyapunov 纵轴和速度诊断 CSV。

仅更新水平重建纵轴并导出 20 s 等效模型图时，在相同环境中运行以下命令。

~~~bash
"$python_hook" tests/export_extended_ht_pva_stability.py --output "$out"
~~~

[正式试验脚本](../../run_final_ht_pva_paper_trials.py) · [图表导出及积分脚本](../../export_final_ht_pva_paper.py) · [原始时序](raw/) · [参考轨迹](references/)

[20 s 延拓脚本](../../export_extended_ht_pva_stability.py)
