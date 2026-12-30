# Phase 1 模型修订与动态抓取初测

新版 MuJoCo 场景的钩尖运动学、目标圆域与张紧模型通过预接触验证。在 1.50 m/s 的初速度下，COM、HT-Center 和 HT-Region 在 1 ms 步长均达到抓取和起吊判据。HT-Region 的 0.5 ms 复核出现脱钩，两种步长都出现接近钩体直径的重叠。当前结果验证了预接触规划可行性，动态挂接的物理可信度仍待验证。

## 模型与版本

起始 Git 提交为 `2f4ba55896caaf002e658adbb8e88bb4d9115a1f`，工作树已有未提交修改。旧模型和实验保留原有路径，本目录记录了 [原工作树已跟踪文件的补丁](baseline_tracked.patch) 和 [相关文件校验值](baseline_sha256.txt)。附件路径指向 Word 临时锁文件，建模参考取自同目录完整开题报告第 3、4.1、4.2 节。可访问的论文旧稿沿用旧挂接区域和保留裕度。未找到可确认版本的 V3 正文，以下按开题报告中的直杆末端受力式独立推导，V3 逐式核对仍待原文。

| 文件 | 职责 |
| --- | --- |
| [assets/hook_scenario_phase1.xml](../../../assets/hook_scenario_phase1.xml) | 新版场景、碰撞胶囊、运动学和圆域 site |
| [planning/phase1_geometry.py](../../../planning/phase1_geometry.py) | 编译后几何测量、圆域与前向运动学 |
| [planning/phase1_trajectory.py](../../../planning/phase1_trajectory.py) | 五次多项式、倾角积分、候选筛选、公共起吊段 |
| [tests/run_phase1_revision.py](../../run_phase1_revision.py) | Test A/B/C、步长复核与数据记录 |
| [tests/plot_phase1_revision.py](../../plot_phase1_revision.py) | 矢量图、420 dpi PNG 和 MuJoCo 仿真帧 |

| 几何项 | 原工作模型 | Phase 1 |
| --- | --- | --- |
| 机载钩尖 | 朝机体 −y | 绕杆轴旋转约 90°，尖端朝机体 +x |
| 被动关节 | 机体 +y 轴 | 保留同一转轴和 0.0001 N·m·s/rad 阻尼。零角度时杆与弯钩位于机体 x–z 平面 |
| 钩尖 site | 距离判断用近似点 | 最后一个碰撞胶囊自由端的圆头球心，半径 5 mm |
| 载荷钩 | 航向 −1.57 rad，弯钩平面约为世界 x–z | 航向 0，弯钩平面为世界 y–z，法向沿 +x |
| 杆与质量 | 杆长 0.400 m、直径 0.010 m，机载钩 0.0014 kg，载荷 0.0608 kg | 保留杆和胶囊尺寸、质量及接触参数，编译后质心与惯量张量符合轴向旋转 |

零角度下机载钩质心相对关节的位置由约 $(0,2.784,-435.893)$ mm 转为 $(-2.784,0,-435.893)$ mm。钩体主惯量为 $(1.38311,1.25381,0.14629)\times10^{-6}\ \mathrm{kg\,m^2}$。机体水平时自然下垂角约为 $-0.366^\circ$。初始箱体中心高 0.05 m，箱底与地面相切且速度为零。无接触对照中，箱底约 0.108 mm 的静态下沉来自 MuJoCo 的地面接触柔顺性。

## Test A 运动学与圆域验证

$x_Q$ 为无人机质心，$x_J$ 为铰链中心，$x_E$ 为直杆末端，$x_H$ 为钩尖圆头球心，$x_P$ 为目标圆心。测量给出 $L=0.400000\ \mathrm m$、$p_J=(0,0,0)\ \mathrm m$、$d_H=(0.028578413,0,-0.083499924)\ \mathrm m$。MuJoCo 铰链的正方向为 +y，$R_h=R_y(\alpha)$。对应 site 为 `drone_cog`、`hook_joint_center`、`rod_end`、`hook0_tip` 和 `capture_center`。

令 $s=R_h(-Le_z+d_H)$、$r=p_J+s$、$u=e_y\times s$。以机体系角速度和角加速度 $\omega,\dot\omega$ 求导得到

$$
\begin{aligned}
x_J &= x_Q+Rp_J, & x_E &= x_J-LRR_he_z,\\
x_H &= x_Q+Rr,\\
v_H &= v_Q+R(\omega\times r+u\dot\alpha),\\
a_H &= a_Q+R[\dot\omega\times r+\omega\times(\omega\times r)
        +2\omega\times u\dot\alpha+u\ddot\alpha+
          (e_y\times u)\dot\alpha^2].
\end{aligned}
$$

使用四组机体姿态、五个铰链角及非零线速度和角速度，比较解析量与 MuJoCo site 位置、雅可比速度、去除重力偏置的 `mj_objectAcceleration`。20 组样本的最大三维误差依次为 $4.61\times10^{-16}\ \mathrm m$、$4.79\times10^{-16}\ \mathrm{m/s}$ 和 $7.51\times10^{-15}\ \mathrm{m/s^2}$。 [解析实现](../../../planning/phase1_geometry.py) · [真值数据](kinematics.npz)

| 目标圆域参数 | 测量值 |
| --- | --- |
| 初始世界中心 $x_P$ | $(1,0,0.173272232)$ m |
| 载荷钩局部中心 | $(0,0,0.073272232)$ m |
| 平面基 $B_P$ 与法向 $n_P$ | $[e_y,e_z]$，$e_x$ |
| 开口保守内接半径 | 19.6977 mm |
| 机载钩尖圆头半径 | 5.0000 mm |
| 有效半径 $r_{\rm cap}$ | 14.6977 mm |
| 平面外对准诊断容差 | 5.0000 mm |

以胶囊轴线和开口封口弦构成保守边界，在载荷对称平面 $y=0$ 求最大内接圆，校验所有实际胶囊的有限轴段间隙，再扣除钩尖半径。平面外容差取两侧胶囊半径的较小值，使钩尖中心位于开口厚度带且圆头仍能触及中面。规划终点位于精确中面上的圆域 $x_P+B_P\rho,\ \|\rho\|_2\le r_{\rm cap}$。MuJoCo 用非碰撞 site 显示圆域。y–z 圆域与 x–z 运动平面相交于竖直直径，候选为圆心及 $z_P\pm r_{\rm cap}/2$，即 ±7.349 mm。

水平钩尖沿 +x 穿过圆心的 121 个采样点均无钩对碰撞，最小胶囊表面间隙为 3.761 mm。继续将机载钩抬升 31.024 mm，首次接触载荷钩顶部，静态抽样重叠为 0.048 mm，四个接触法向在载荷侧的向上分量均约 0.815。该构型具备无穿透进入路径和向上承载方向。 [圆域参数](protocol.json) · [几何间隙和接触姿态](geometry.npz)

## 倾角动力学与质心重建

惯性倾角 $\beta$ 朝 +x 为正，机体俯仰 $\theta$ 与关节角满足 $\beta=-(\theta+\alpha)$。令 $l=(\sin\beta,0,-\cos\beta)$、$t=\partial l/\partial\beta=(\cos\beta,0,\sin\beta)$，$d_H=(d_x,0,d_z)$。则

$$
\begin{aligned}
D &= d_x t-d_z l, & D_\beta&=-d_x l-d_z t,& D_{\beta\beta}&=-D,\\
x_E&=x_H-D,&x_J&=x_E-Ll,&x_Q&=x_J-Rp_J,\\
m_E(a_E+ge_z)&=-Tl,&&a_E=a_H-D_\beta\ddot\beta+D\dot\beta^2 .
\end{aligned}
$$

向 $t$ 投影消去拉力，再向 $l$ 投影求得 $T$。

$$
d_z\ddot\beta=-t^\top(a_H+ge_z)-d_x\dot\beta^2,\qquad
T=-m_E l^\top(a_E+ge_z).
$$

质心的参考速度与加速度由 $l_\beta=t$、$l_{\beta\beta}=-l$ 及 $D$ 的导数解析计算。当前场景的铰链穿过机体质心，因此 $Rp_J=0$。逆解显式检查这一条件，前向运动学支持一般的 $p_J$。$m_E=1.4$ g 取机载悬挂体质量，等效模型将其集中于 $E$。俯仰与推力参考估算采用现有控制器的无接触前馈关系 $\theta=\operatorname{atan2}(a_{Q,x},g+a_{Q,z})$ 和 $F=m_Q\|a_Q+ge_z\|$。

二阶系数为**有符号的垂向偏置** $d_z=-83.500$ mm。$d_z=0$ 时方程降阶，积分器显式报出奇异。$T\le0$ 时张紧分支失效。关于竖直杆和零钩尖加速度线性化得到 $\ddot\beta\simeq(g/|d_z|)\beta$，误差增长的时间尺度约 0.092 s。实验以水平机体和零关节角起步，因此 $\beta(0)=\dot\beta(0)=0$。钩尖初始位置、速度、加速度取自同一初态与标称悬停推力下的 MuJoCo 状态。等效质点忽略真实钩体的分布惯量、质心偏置和铰链阻尼，因此重建的初始倾角加速度与刚体模型存在差异。 [重建与筛选实现](../../../planning/phase1_trajectory.py)

三种方法共用 1.50 m/s 的前向初速和 0.40 s 的接近段。初始钩尖距圆域 0.60 m，且比圆心高 $r_{\rm cap}/3$。COM 用零姿态几何映射获得终端质心位置，直接规划质心。HT 方法规划实际钩尖，末端速度为 $(1.50,0,0)\ \mathrm{m/s}$，末端加速度为零。自 $t_p=0.400$ s 起，各方法用终端质心状态接入同规格起吊段，在 3 s 内前进 2 m、抬升 1 m。各方法使用同一 `RobustGeomControl(large_quad)`、原控制增益、10 ms 更新周期和固定基准质量。

| 候选 | 终端 $\Delta z$ (mm) | 最小参考拉力 (mN) | 峰值 CoM 加速度 (m/s²) | 峰值参考俯仰 (°) | 峰值参考推力 (N) | $\int\lVert a_Q\rVert^2dt$ (m²/s³) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 圆心 | 0.000 | 13.485 | 2.135 | 12.527 | 6.020 | 0.227182 |
| 下方 | −7.349 | 13.114 | 2.121 | 12.444 | 6.179 | 0.256936 |
| 上方 | +7.349 | 13.511 | 2.149 | 12.607 | 5.987 | **0.226097** |

三条轨迹保持平面运动、正前向机体速度和正张力，参考推力低于 20 N。质心的位置、速度和加速度连续拼接。最大位置闭合残差为 $1.15\times10^{-16}\ \mathrm m$，最大张紧力平衡残差为 $1.05\times10^{-17}\ \mathrm N$。HT-Region 仅按机体加速度平方积分选中上方点。 [圆心数据](candidate_center.npz) · [下方数据](candidate_lower.npz) · [上方数据](candidate_upper.npz)

## Test B 无接触跟踪

仅关闭机载杆钩与载荷箱及载荷钩之间的碰撞。误差统计至 $t_p$。实测轴向力为 MuJoCo 铰链传递到杆体子树的内力沿杆末端指向关节方向的投影。

| 方法 | 质心位置 RMS (mm) | 钩尖位置 RMS (mm) | 最小实测轴向拉力 (mN) | $t_p$ 实际惯性杆倾角 (°) |
| --- | ---: | ---: | ---: | ---: |
| COM | 0.480 | — | 13.461 | 0.458 |
| HT-Center | 2.684 | 2.141 | 13.458 | 1.671 |

HT-Center 在 $t_p$ 的实际钩尖相对圆心为约 $(4.346,0,-0.925)$ mm，实际惯性杆倾角比参考 $2.121^\circ$ 低约 $0.450^\circ$，实际前向机体速度为 1.398 m/s。 [COM 时序](B_COM_1ms.npz) · [HT-Center 时序](B_HT-Center_1ms.npz)

## Test C 动态抓取与步长复核

执行前确定的判据要求从 $t_p$ 开始的 2 s 内钩对存在正接触力的样本比例至少为 80%，最后 0.5 s 的比例高于 80%，且末段每个样本的箱底距地均超过 1 mm。箱底取旋转后箱体最低顶点。三种方法的任务时长均为 3.400 s。表中接触力是机载杆钩作用于载荷的所有接触力和摩擦力之世界坐标合力的模，摆角为接触后被动关节角绝对值峰值。

| 方法 | 步长 (ms) | 抓取并起吊 | 首次接触 (s) | 接触前向速度 (m/s) | 首次离地超过 1 mm (s) | 末端箱底高度 (m) | 接触力峰值 (N) | 摆角峰值 (°) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| COM | 1.0 | 达到判据 | 0.421 | 1.500 | 0.635 | 0.870 | 1.451 | 37.03 |
| HT-Center | 1.0 | 达到判据 | 0.420 | 1.373 | 0.800 | 0.871 | 1.084 | 35.02 |
| HT-Region | 1.0 | 达到判据 | 0.427 | 1.362 | 0.786 | 0.876 | 1.229 | 35.28 |
| HT-Region | 0.5 | 失败，脱钩 | 0.427 | 1.362 | — | −0.000108 | 0.686 | 29.12 |

HT-Region 两步长在 $t_p$ 的钩尖位置约相差 0.008 mm，首次接触时前向速度约相差 0.00014 m/s。到 0.442–0.445 s，机载钩侧段 `drone_hook_2` 与载荷上缘 `payload_hook_5` 或 `payload_hook_6` 的胶囊重叠达到 9.97 mm 或 9.78 mm，接近两胶囊半径之和 10 mm。0.5 ms 的最后一次钩对接触在 0.485 s。1 ms 的 COM 和 HT-Center 也出现 5.88 mm 和 5.70 mm 的最大重叠。现有数据无法确认 1 ms 的保持来自可靠互锁，也无法据此判断圆域法的成功优势。 [汇总 CSV](summary.csv) · [HT-Region 1 ms](C_HT-Region_1ms.npz) · [HT-Region 0.5 ms](C_HT-Region_0.5ms.npz)

下一阶段宜先检查钩侧段与载荷上缘的碰撞法向、重叠和相对姿态，依据真实材质与几何标定接触柔顺性，再用相同规划和控制器复核小重叠条件下的互锁。随后用 V3 原文核对有符号偏置、等效质量和倾角初值，再评估逆解的初值敏感性。

## 图表和复现

| 图 | PDF | PNG | 原始数据 |
| --- | --- | --- | --- |
| 1 系统几何 | [PDF](figure1_revised_system_geometry.pdf) | [PNG](figure1_revised_system_geometry.png) | [间隙、法向和姿态](geometry.npz) |
| 附图 新旧侧视、自然下垂、−15°/0°/+15° | [PDF](supplement_model_views.pdf) | [PNG](supplement_model_views.png) | [旧 XML](../../../assets/hook_scenario.xml) · [新 XML](../../../assets/hook_scenario_phase1.xml) |
| 2 运动学验算 | [PDF](figure2_kinematic_model_validation.pdf) | [PNG](figure2_kinematic_model_validation.png) | [直接比对数据](kinematics.npz) |
| 3 钩尖轨迹和质心重建 | [PDF](figure3_hook_tip_and_com_reconstruction.pdf) | [PNG](figure3_hook_tip_and_com_reconstruction.png) | [COM 参考](reference_COM.npz) · [HT-Center 参考](reference_HT-Center.npz) · [COM 实测](B_COM_1ms.npz) · [HT-Center 实测](B_HT-Center_1ms.npz) |
| 4 圆域内规划 | [PDF](figure4_target_region_planning.pdf) | [PNG](figure4_target_region_planning.png) | [圆心](candidate_center.npz) · [下方](candidate_lower.npz) · [上方](candidate_upper.npz) |
| 5 动态抓取和起吊 | [PDF](figure5_preliminary_dynamic_pickup.pdf) | [PNG](figure5_preliminary_dynamic_pickup.png) | [COM](C_COM_1ms.npz) · [HT-Center](C_HT-Center_1ms.npz) · [HT-Region](C_HT-Region_1ms.npz) · [步长复核](C_HT-Region_0.5ms.npz) |

Figure 5 的九张 MuJoCo 原始帧位于 `frames/`。PDF 曲线和文字为矢量，仿真帧按原像素嵌入。仿真 NPZ 按物理步长保存时间、质心及钩尖状态、载荷位置、轴向力、接触合力、最深接触距离和对应几何 ID、`qpos`、`qvel`、`control`。参考 NPZ 的 `com_*` 覆盖完整 3.40 s，其余 HT 参考量覆盖预接触时段。原始数据采用 SI 单位，角度为弧度，`pose_deg` 和 CSV 显式标注的字段除外。

同一配置独立重跑后，14 个 NPZ 中的数组、协议 JSON 和汇总 CSV 一致。已有轨迹连续性与导出回归测试通过 16 项。

在 Git 根目录运行。验证环境为 Python 3.8、MuJoCo 2.1.5、NumPy 1.22.3、SciPy 1.8.0 和 Matplotlib 3.5.2。

```bash
cd /home/sx/quadrotor-hook-1DoF
phase1_python=/home/sx/hook_env/bin/python
phase1_results=quadcopter_hook_onedof/tests/results/phase1_revised_reproduction

"$phase1_python" -m quadcopter_hook_onedof.tests.run_phase1_revision \
  --output "$phase1_results"
MUJOCO_GL=egl "$phase1_python" -m quadcopter_hook_onedof.tests.plot_phase1_revision \
  --output "$phase1_results"
"$phase1_python" -m unittest \
  quadcopter_hook_onedof.tests.test_hook_tip_continuous \
  quadcopter_hook_onedof.tests.test_hook_tip_export
```
