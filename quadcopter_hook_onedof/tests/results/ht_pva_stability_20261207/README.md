# HT-PVA 稳定性分析｜第一阶段

## 结论

按 Phase 2.4 的角度约定换算后，两种 \(k_p\) 表达式在五个工况的所有存档时刻吻合，最大绝对差为 \(2.13\times10^{-14}\ \mathrm{s^{-2}}\)。**0.75 m 主工况的常数 \(\epsilon\) 可行区间为 \((0.1015805,\,0.4464286)\ \mathrm{s^{-1}}\)**（显示数值经舍入）。1.00、1.50 和 2.00 m 也存在可行区间。0.50 m 的理论下限 \(0.7054632\ \mathrm{s^{-1}}\) 超过上限 \(k_d=0.4464286\ \mathrm{s^{-1}}\)，因此无法由此充分条件认证其齐次误差系统。

该判据适用于以参考质心加速度和参考俯仰为给定输入的**等效平面模型的齐次线性化方程**。HT-PVA 参考在含阻尼的平面方程中存在非零残差，真实刚体挂钩也具有不同的转动惯量和重力力臂。数值结果不能直接推断完整闭环的轨迹跟踪稳定性、接触后的稳定性或 0.50 m 工况的不稳定性。

## 1. 数据与模型

读取 [Phase 2.4 协议](../phase24_maneuver_20261206/protocol.json) 和五份 [HT-PVA 参考存档](../phase24_maneuver_20261206/reference/)。五组的名义终端钩尖速度均为 \((1.50,0,0)\ \mathrm{m/s}\)，终端钩尖加速度均为零。分析覆盖完整规划接近段 \([0,T_a]\)，两端采用从接近段求得的单侧导数。通过存档的边界条件评价同一条五次多项式参考，细化极值的数值搜索。没有执行仿真步进或扰动试验。

| 量 | 核查值 | 来源 |
| --- | ---: | --- |
| \(m_E\) | \(0.001400\ \mathrm{kg}\) | `rod` 质量为零，质量来自机载 `hook0` 的五段胶囊 |
| \(L\) | \(0.400000\ \mathrm{m}\) | 铰轴中心至直杆末端 `rod_end` |
| \(c\) | \(1.0000\times10^{-4}\ \mathrm{N\,m\,s/rad}\) | `hook_hinge` 的 MuJoCo 自由度阻尼 |
| \(g\) | \(9.81\ \mathrm{m/s^2}\) | MuJoCo 世界重力沿 \(-z\) |
| \(I_E=m_E L^2\) | \(2.2400\times10^{-4}\ \mathrm{kg\,m^2}\) | 等效端点质量的铰轴惯量 |
| \(k_d=c/I_E\) | \(0.4464285714\ \mathrm{s^{-1}}\) | 等效平面模型阻尼系数 |
| 铰轴相对无人机质心偏置 | \((0,0,0)\ \mathrm{m}\) | 编译后 `hook_hinge` 锚点与 `drone` 惯性中心坐标一致 |
| 铰轴方向 | \((0,1,0)\) | MuJoCo 机体系 \(+y\)，右手规则 |
| 零角时 \(H-E\) | \((28.578,0,-83.500)\ \mathrm{mm}\) | 编译后的钩尖和直杆末端 site |

XML 与重建代码的 SHA-256 与 Phase 2.4 协议一致。编译参数见 [model_audit.json](model_audit.json)。参见 [场景](../../../assets/hook_scenario_phase1.xml)、[几何测量](../../../planning/phase1_geometry.py)、[杆方向定义](../../../planning/phase1_trajectory.py)、[Approx 重建](../../../planning/phase22_approx.py) 和 [质心高阶导数](../../../planning/phase23_boundary.py)。

## 2. 理论公式核查

### 2.1 转角与切向动力学

取世界 \(+x\) 为前进方向，世界 \(+z\) 向上。存档的惯性系杆角 \(\beta\) 以前倾为正。沿杆由质心 \(Q\) 指向直杆末端 \(E\) 的单位向量与切向基为

\[
\boldsymbol\ell=(\sin\beta,0,-\cos\beta)^\top,\qquad
\mathbf t=\partial_\beta\boldsymbol\ell=(\cos\beta,0,\sin\beta)^\top.
\]

主动右手旋转 \(R_y(\psi)\) 满足 \(R_y(\psi)(0,0,-1)^\top=(-\sin\psi,0,-\cos\psi)^\top\)。设 \(\theta_M\) 是机体的世界俯仰（`pitch`），\(\alpha_M\) 是 MuJoCo 相对关节角（`alpha`）。姿态复合给出 \(\boldsymbol\ell=R_y(\theta_M)R_y(\alpha_M)(0,0,-1)^\top\)，故 \(\alpha_M=-\beta-\theta_M\)。五份存档均满足该关系。绕关节的黏性力矩为 \(-c\dot\alpha_M\)，对应 \(\beta\) 的广义力为 \((-c\dot\alpha_M)\partial\alpha_M/\partial\beta=-c(\dot\beta+\dot\theta_M)\)。

由 \(x_E=x_Q+L\boldsymbol\ell\) 可得 \(a_E=a_Q+L(\mathbf t\ddot\beta-\boldsymbol\ell\dot\beta^2)\)。在点质量模型中沿 \(\mathbf t\) 投影，得到存档角度下的方程

\[
m_E L^2\ddot\beta+c(\dot\beta+\dot\theta_M)
+m_E L\big[(g+a_{Qz})\sin\beta+a_{Qx}\cos\beta\big]=0.
\]

将 \(a_Q^d,\theta_M^d\) 作为给定输入，按 \(\beta\) 线性化，得到

\[
k_d=\frac{c}{m_E L^2},\qquad
k_p^{\rm kin}(t)=\frac{(g+a_{Qz}^d)\cos\beta_d-a_{Qx}^d\sin\beta_d}{L}.
\]

论文给出的公式在 **\(\beta_{\rm paper}=-\beta\)**、\(\theta_{\rm paper}=\theta_M\) 时成立。此时杆向量为 \((-\sin\beta_{\rm paper},0,-\cos\beta_{\rm paper})^\top\)，相对关节角为 \(\alpha_M=\beta_{\rm paper}-\theta_M\)。如采用存档的前倾正方向和右手俯仰，应使用上面推导的动力学及 \(k_p^{\rm kin}\)。直接把存档角度代入论文的 \(+a_{Qx}^d\sin\beta_d\) 项，造成 \(0.341\) 至 \(1.584\ \mathrm{s^{-2}}\) 的逐工况最大绝对偏差。

### 2.2 参考轴向拉力与径向恒等式

存档 `tension` 是以 \(-\boldsymbol\ell_d\) 为正方向的端点等效轴向拉力

\[
T_d=-m_E\boldsymbol\ell_d^\top(a_E^d+ge_z),\qquad
a_E^d=a_H^d-\ddot D.
\]

它使用包含真实弯钩位置关系的重建参考。存档 `tension_approx` 是 \(m_E\|a_H^d+ge_z\|\)，对应 Approx 用于重建杆方向的钩尖加速度。主工况中两种存档拉力最大相差 \(1.7180\times10^{-4}\ \mathrm{N}\)。`tension` 也与完整刚体仿真的关节反力属于不同量。

沿杆投影 \(a_E^d=a_Q^d+L(\mathbf t_d\ddot\beta_d-\boldsymbol\ell_d\dot\beta_d^2)\)，得到

\[
\frac{T_d}{m_E}=(g+a_{Qz}^d)\cos\beta_d-a_{Qx}^d\sin\beta_d+L\dot\beta_d^2,\qquad
k_p^{\rm radial}=\frac{T_d}{m_E L}-\dot\beta_d^2=k_p^{\rm kin}.
\]

减去 \(\dot\beta_d^2\) 的符号正确。等式源于运动学和拉力的径向投影，在参考轨迹存在切向动力学残差时仍成立。

### 2.3 误差方程与充分条件

对 \(e=\beta-\beta_d\)，给定 \(a_Q=a_Q^d,\ \theta_M=\theta_M^d\) 时，等效模型满足

\[
\ddot e+k_d\dot e+k_p(t)e=-\rho_d(t)+O(e^2),\qquad
\rho_d=\ddot\beta_d+k_d(\dot\beta_d+\dot\theta_M^d)
+\frac{(g+a_{Qz}^d)\sin\beta_d+a_{Qx}^d\cos\beta_d}{L}.
\]

\(\rho_d\) 是参考代入含阻尼模型后除以 \(m_E L^2\) 的残差。实际机体加速度与俯仰的跟踪误差还会形成附加输入。

对齐次方程 \(\ddot e+k_d\dot e+k_p e=0\)，论文的 \(V\) 可配方为 \(\tfrac12(\dot e+\epsilon e)^2+\tfrac12(k_p+\epsilon k_d-\epsilon^2)e^2\)。所以 \(k_p>0\) 且 \(0<\epsilon<k_d\) 时 \(V\) 正定。沿齐次系统求导得

\[
\dot V=-(k_d-\epsilon)\dot e^2
-\big(\epsilon k_p-\tfrac12\dot k_p\big)e^2.
\]

给出的三个条件是正确的充分条件。只要全段 \(k_p>0\)，常数 \(\epsilon\) 的可行集合便是开区间 \(\big(\max(0,\epsilon_{\min}),\,k_d\big)\)，其中 \(\epsilon_{\min}=\max_{[0,T_a]}\dot k_p/(2k_p)\)。上下界相同或次序反转时，区间为空。含残差时，\(\dot V\) 另含 \(-\rho_d(\dot e+\epsilon e)\)。有限接近区间上的通过结果给出该齐次系统在该区间内的 Lyapunov 衰减证书。

## 3. 数值方法

从 NPZ 提取参考质心加速度、jerk 和 snap、\(\beta_d\)、\(\dot\beta_d\)、\(\ddot\beta_d\)、俯仰和轴向拉力。定义 \(\mathbf w=a_Q^d+g e_z\)，使用存档约定下的解析导数

\[
\dot{k}_p=-\frac{j_Q^d\cdot\boldsymbol\ell_d+
\dot\beta_d\,\mathbf w\cdot\mathbf t_d}{L}.
\]

先在历史 0.5 ms 节点用存档 PVA 和原求值函数复算参考，所检查的轨迹字段与存档逐点相同。对同一解析参考在 0.25 ms 和 0.05 ms 网格上括住极值的一阶导数变号点，用 Brent 求根，并检查两个单侧端点。两种搜索步长所得极值在 \(10^{-9}\) 的绝对容差内一致。全区间的判定基于这一数值搜索和网格复核。

0.75 m 主工况另用内部中心差分及端点二阶单侧差分校验 \(\dot{k}_p\)。0.5 ms 下内部和端点最大误差分别为 \(7.95\times10^{-6}\) 和 \(1.59\times10^{-5}\ \mathrm{s^{-3}}\)，0.25 ms 下分别为 \(1.99\times10^{-6}\) 和 \(3.98\times10^{-6}\ \mathrm{s^{-3}}\)。步长减半后误差约降为四分之一。判定使用解析值。

## 4. 数值结果

### 4.1 全接近段的常数 \(\epsilon\) 可行区间

| 接近距离 (m) | \(T_a\) (s) | 最小 \(T_d\) (mN) | 最小 \(k_p\) (s⁻²) | 最大 \(k_p\) (s⁻²) | 最大 \(\dot k_p\) (s⁻³) | \(\epsilon_{\min}\) (s⁻¹) | 可行开区间 (s⁻¹) | 充分条件 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| 2.00 | 2.67 | 13.7281 | 24.4977 | 24.6085 | 0.12135 | 0.002472 | (0.002472, 0.446429) | 成立 |
| 1.50 | 2.00 | 13.7187 | 24.4450 | 24.6696 | 0.32543 | 0.006631 | (0.006631, 0.446429) | 成立 |
| 1.00 | 1.33 | 13.6694 | 24.1338 | 24.8329 | 1.51297 | 0.031015 | (0.031015, 0.446429) | 成立 |
| **0.75** | **1.00** | **13.5622** | **23.3765** | **25.0373** | **4.84904** | **0.101581** | **(0.101581, 0.446429)** | **成立** |
| 0.50 | 0.67 | 12.9588 | 18.7535 | 25.5322 | 28.85202 | 0.705463 | 空集 | 不成立 |

所有工况的参考拉力和 \(k_p\) 全段为正。0.75 m 工况在约 0.103867 s 达到最大的 \(\dot{k}_p/(2k_p)\)，可行区间宽 \(0.3448480\ \mathrm{s^{-1}}\)。图 (d) 取区间中点 \(\epsilon=0.27400455\ \mathrm{s^{-1}}\)，存档节点上的最小裕量为 \(4.10653\ \mathrm{s^{-3}}\)。0.50 m 在约 0.031481 s 已要求 \(\epsilon>0.7054632\ \mathrm{s^{-1}}\)，比理论上限高 \(0.2590346\ \mathrm{s^{-1}}\)。该行以 \(\epsilon=k_d\) 作诊断标尺，CSV 标记为 `epsilon_used_diagnostic_only=True`，可行区间两端留空。Phase 2.4 中 0.50 m 未发生目标平面穿越是独立实验观测。

### 4.2 刚度表达式误差与参考残差

下表的 \(k_p\) 误差以 \(\mathrm{s^{-2}}\) 表示，残差以 \(\mathrm{rad/s^2}\) 表示。RMS 和观测峰值使用历史 0.5 ms 网格。

| 接近距离 (m) | 换算后最大绝对差 | 换算后 RMS | 直接将存档 \(\beta\) 代论文式的最大绝对差 | 直接代入 RMS | \(\rho_d\) RMS | \(\rho_d\) 绝对峰值 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2.00 | \(2.13\times10^{-14}\) | \(5.16\times10^{-15}\) | 0.34080 | 0.21573 | 0.01976 | 0.02013 |
| 1.50 | \(1.78\times10^{-14}\) | \(5.65\times10^{-15}\) | 0.57850 | 0.36388 | 0.04664 | 0.04744 |
| 1.00 | \(1.78\times10^{-14}\) | \(5.14\times10^{-15}\) | 1.12775 | 0.69284 | 0.15560 | 0.15865 |
| **0.75** | **\(1.78\times10^{-14}\)** | **\(4.96\times10^{-15}\)** | **1.58429** | **0.92825** | **0.36387** | **0.39090** |
| 0.50 | \(1.78\times10^{-14}\) | \(4.84\times10^{-15}\) | 1.50021 | 0.95826 | 1.23836 | 1.60993 |

HT-PVA 用 \(a_H^d+ge_z\) 重建杆方向，并保留真实弯钩几何，但没有施加含阻尼的切向动力学约束。即使质心与俯仰输入精确跟踪参考，\(\rho_d\ne 0\) 时 \(e=\dot e=0\) 也不是受迫误差方程的解。残差随距离缩短而增大，在 0.50 m 最明显。

编译后的刚体模型将弯钩质量分布于多个胶囊。零角时，其质心相对铰轴为 \((-2.784,0,-435.893)\ \mathrm{mm}\)，绕铰轴惯量 \(2.67398\times10^{-4}\ \mathrm{kg\,m^2}\)，比等效点质量值高约 19.4%。重力平衡对应惯性杆角 \(+0.36588^\circ\)。完整刚体平面模型的切向项应采用弯钩真实质心的雅可比和真实惯量。实际参考误差还受机体闭环响应影响。

## 5. 论文建议

1. 在 C 节明确 \(\beta\) 的正方向、\(R_y\) 的约定及 \(\alpha\) 与 \(\theta\) 的关系。可保留论文式并将存档 \(\beta\) 反号，也可沿用代码的前倾正方向并使用第 2.1 节的动力学和刚度式。
2. 将结论限定为等效平面模型齐次线性化在预接触区间内的充分条件。列出 \(\rho_d\)，并报告 0.75 m 的可行区间和 0.50 m 的空区间。
3. 若后续要证明完整系统的跟踪性质，可将 \(\rho_d\) 和机体跟踪误差作为输入，推导有限区间误差界，再以实际刚体参数和扰动试验验证。

## 6. 文件与复现

- [汇总 CSV](summary.csv)和原采样率时序 [2.00 m](d2.00_reference.csv)、[1.50 m](d1.50_reference.csv)、[1.00 m](d1.00_reference.csv)、[0.75 m](d0.75_reference.csv)、[0.50 m](d0.50_reference.csv)
- (a) 参考轴向拉力 [PDF](a_reference_tension.pdf) · [PNG](a_reference_tension.png)
- (b) 两种 \(k_p\) 算法 [PDF](b_stiffness_coefficient.pdf) · [PNG](b_stiffness_coefficient.png)
- (c) 解析 \(\dot k_p\) [PDF](c_stiffness_rate.pdf) · [PNG](c_stiffness_rate.png)
- (d) Lyapunov 裕量 [PDF](d_lyapunov_margin.pdf) · [PNG](d_lyapunov_margin.png)
- [计算与绘图脚本](../../analyze_ht_pva_stability.py)

在 `quadcopter_hook_onedof` 目录使用冻结实验的 Python 环境，将数据和图复算到一个新目录。

~~~bash
PYTHONPATH=.. /home/sx/hook_env/bin/python tests/analyze_ht_pva_stability.py \
  --output tests/results/ht_pva_stability_reproduced
~~~
