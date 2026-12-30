# 最终论文仿真代码审查：锁区、接触、分类和独立扰动

本审查只依据工作区代码、冻结协议、XML 和已有结果文件。没有修改仿真实现。最终数据入口是 `tests/run_phase3_final_evaluation.py:441-467`：它验证 `phase3_independent_final_v2` 清单，读取冻结扰动和候选图，先做候选 rollout，再由 `run_reference_phase2()` 生成各方法的完整结果（同文件 `:352-409`）。最终结果有三个速度、每速度 40 个扰动、四种方法，共 480 行。论文图 7 展示的 **HT-Margin** 对应代码中的固定 `HT-Offset`（`dp_z=+0.010 m`），**不**对应 `HT-Retention` 在线选择器；冻结协议实际保存四种方法（`tests/phase3_final_protocol.py:18-29,182-201`）。

下文源路径均相对于 `quadcopter_hook_onedof/`。`tests/test_hook_capture_phase2.py` 是最终分类和锁区的主实现，虽然文件名含 Phase2，最终入口确实调用了它。冻结清单的文件哈希经 `phase3_final_protocol.load_and_verify_manifest()` 只读验证通过，协议哈希为 `5eadb25837da6604a8f22fae5244cb9cd18dca6587fad623b7f1379836ad508d`。本次没有重跑仿真；当前 `python3` 缺少 SciPy，完整 CLI 的 `--verify` 导入阶段不能启动，但直接调用不依赖 SciPy 的协议验证函数已通过。

## 1. `d_lock` 的精确定义

### 1.1 文件、函数和关键代码

代码里原始字段名是 `escape_margin`，在后续机制图脚本中被命名为 `d_lock_m`，例如 `tests/analyze_phase4b_speed_offset_map.py:263-267` 直接取 `high["escape_margin"]`。其计算位于 `tests/test_hook_capture_phase2.py:596-610`：

```python
def _signed_distance_to_box(point, lower, upper):
    outside = np.maximum(np.maximum(lower - point, point - upper), 0.0)
    if np.any(outside > 0.0):
        return -float(np.linalg.norm(outside))
    return float(np.min(np.minimum(point - lower, upper - point)))

def _escape_margin_from_payload_frame(hook_tip_payload_frame):
    point_xz = np.asarray(hook_tip_payload_frame, dtype=float)[[0, 2]]
    margin = _signed_distance_to_box(point_xz, LOCK_REGION_XZ_MIN, LOCK_REGION_XZ_MAX)
    return float(np.clip(margin, -ESCAPE_MARGIN_SATURATION, ESCAPE_MARGIN_SATURATION))
```

常量为 `LOCK_REGION_XZ_MIN=[0.005,-0.055] m`、`LOCK_REGION_XZ_MAX=[0.045,-0.005] m` 和 `ESCAPE_MARGIN_SATURATION=0.03 m`（同文件 `:42-49`）。逐时刻调用和记录见同文件 `:750-758`。`_snapshot()` 在 `:124-145` 定义相对坐标

\[
\mathbf p^L_H(t)=R_L(t)^\mathsf T[\mathbf p_{\mathrm{hook0\_tip}}(t)-\mathbf p_{\mathrm{payload\_hook\_point}}(t)],\qquad
\mathbf u=(u_x,u_z)=(p^L_{H,x},p^L_{H,z}).
\]

其中 `R_L=data.xmat[payload_hook_body_id]` 是 `hook1` body 的世界旋转矩阵。两个位置来自 MuJoCo 的 **site 世界位置** `data.site_xpos`，不是 geom 接触点。

### 1.2 从代码逐项翻译的完整公式

令 \(\boldsymbol\ell=(0.005,-0.055)\,\mathrm m\)，\(\mathbf h=(0.045,-0.005)\,\mathrm m\)，并逐分量定义

\[
o_i=\max\{\ell_i-u_i,\;u_i-h_i,\;0\},\quad i\in\{x,z\}.
\]

未截断的矩形带符号距离是

\[
s(\mathbf u)=
\begin{cases}
-\sqrt{o_x^2+o_z^2},& o_x>0\ \text{或}\ o_z>0,\\
\min\{u_x-\ell_x,h_x-u_x,u_z-\ell_z,h_z-u_z\},& o_x=o_z=0.
\end{cases}
\]

最终代码保存的量是

\[
\boxed{d_{\rm lock}(t)=\operatorname{clip}\bigl(s(\mathbf u(t)),-0.030,0.030\bigr)\;\mathrm m.}
\]

这是真实代码的完整运算。\(s\) 是 **二维闭矩形边界** 的带符号欧氏距离；由于最终值被截断，\(d_{\rm lock}\) **不是全局真正的 signed distance**：离边界超过 30 mm 后它保持 ±30 mm，不能再反映实际距离。可称“截断的二维矩形带符号裕量”。在矩形内部，最大裕量仅为 20 mm（x 向半宽），所以正侧的 +30 mm 截断在这个矩形内实际上不会触发；负侧会触发。

### 1.3 几何量、符号和形状

| 问题 | 代码事实 |
|---|---|
| hook tip / free endpoint / centerline | 使用 `hook0_tip` **site** 位置。它标记 hook 自由端附近，但不是从胶囊中心线或碰撞表面算距离。 |
| payload ring center / inner / outer radius | 使用 `payload_hook_point` **site** 为相对原点、`hook1` body 姿态为坐标系；不读取环中心、内径、外径或任何半径。XML 也没有圆环 primitive 或单一内外半径。 |
| contact site / contact point | 不使用 `contact.pos`、法向、`contact.dist` 或 `mj_contactForce` 计算 \(d_{\rm lock}\)。两个 site 仅作几何标记，不承担碰撞。 |
| 坐标 | 只使用 payload hook 局部系的 x、z；局部 y 被完全忽略。 |
| \(d_{\rm lock}>0\) | site 投影严格在 \(0.005<u_x<0.045\)、\(-0.055<u_z<-0.005\) 的二维矩形**内部**。不保证 y 方向接近、接触存在或物理卡住。 |
| \(d_{\rm lock}=0\) | 投影落在矩形边界；代码的“进入”用 `>0`，边界不算进入。 |
| \(d_{\rm lock}<0\) | 投影在矩形外，绝对值是至矩形边界的二维距离，最多只报告 30 mm。 |

几何 lock region 因而是 payload-hook 局部坐标中的 **x–z 矩形柱**（对 y 无界），不是圆形、环内区域或到接触面的阈值。其 x 宽 40 mm、z 高 50 mm、中心为 (25,-30) mm。它在 `tests/test_hook_capture_phase2.py` 中**明确写死为后处理分析条件**，不是 XML 的碰撞对象、MuJoCo contact region 或 planner target。`LOCK_RIM_Z_REL=0.08061-0.109` 只供 `_lock_depth_from_payload_frame()` 的旧单轴指标使用（同文件 `:42,590-593`），不进入 `d_lock` 公式。论文宜直接写：

> 令 \(\mathbf p_H^L=R_L^\mathsf T(\mathbf p_{\rm hook0\_tip}-\mathbf p_{\rm payload\_hook\_point})\)。定义分析锁区 \(\mathcal L=\{\mathbf p_H^L: 5<p_x^L<45\,\mathrm{mm},\,-55<p_z^L<-5\,\mathrm{mm}\}\)，对 \(p_y^L\) 不设限；\(d_{\rm lock}\) 为其 x–z 矩形边界的带符号欧氏距离，截断在 ±30 mm。\(d_{\rm lock}>0\) 表示 hook-tip site 的 x–z 投影进入该分析区域，不表示 MuJoCo 接触或机械锁定。

## 2. MuJoCo 接触与力的真实实现

### 2.1 版本、步长、求解器和默认值

`setup.py:8` 固定依赖 `mujoco==2.1.5`；**当前可导入环境**的 `mujoco.__version__` 是 **3.2.3**。冻结协议 `tests/results/final_protocol.json` 未保存实际运行时版本，因此**仅凭代码和清单无法唯一确定生成既有结果时加载的 MuJoCo 版本**。下表的默认参数值是使用当前环境 3.2.3 编译实际 `assets/hook_scenario.xml` 后读取到的值；不能冒充已证实的历史运行版本。

| 项 | 最终代码/XML 明确设置 | 当前编译模型读值及状态 |
|---|---|---|
| MuJoCo timestep | `assets/hook_scenario.xml:3` 的 `timestep="0.001"` | 0.001 s，显式 |
| 控制/参考采样 | `tests/test_preimpact_state_transportation.py:23` 的 `DT=0.01` | 0.01 s；`run_reference_phase2()` 每约 10 个仿真步更新一次控制（`:663-675,702-724`） |
| integrator | XML 未设置 | `mjINT_EULER`，MuJoCo default |
| solver | XML 未设置 | `mjSOL_NEWTON`，MuJoCo default |
| iterations / tolerance | XML 未设置 | `100` / `1e-8`，MuJoCo default |
| geom `condim` | hook/payload geom 未设置 | 3，MuJoCo default；法向及两个切向接触维度 |
| geom friction `(sliding,torsional,rolling)` | hook/payload geom 未设置 | `(1,0.005,0.0001)`，MuJoCo default；`condim=3` 时只有 sliding 维度参与该对接触约束，torsional/rolling 数值虽存于 geom 默认数组却未启用 |
| geom `solref` | hook/payload geom 未设置 | `(0.02,1)`，MuJoCo default |
| geom `solimp` | hook/payload geom 未设置 | `(0.9,0.95,0.001,0.5,2)`，MuJoCo default |
| restitution / elasticity | 无此显式设置 | **没有显式恢复系数或弹性参数**；不要把 `solref`/`solimp` 改称“恢复系数” |

上述摩擦三元组和 `condim` 语义见 [MuJoCo 官方接触参数说明](https://mujoco.readthedocs.io/en/stable/modeling.html#contact-parameters)。XML 中没有自定义 `<pair>`、`<default>` 接触设置，也没有用户实现的 normal/tangential force law；接触和约束力由 MuJoCo 的 collision/constraint solver 处理。`assets/large_quad.xml` 的 0.005 s 步长不是最终场景的值；它没有被最终入口加载。

### 2.2 碰撞对象、形状和尺寸

最终 `run_reference_phase2()` 加载 `assets/hook_scenario.xml`（`tests/test_hook_capture_phase2.py:620-623`）。MuJoCo 实际碰撞由 **geom** 发生，site 不发生碰撞。代码的 hook–payload contact 观察器 `_contact_info()`（同文件 `:71-121`）只接受 body `hook0` 的任一 geom 与 body `hook1` **或** `load1` 的任一 geom 组成的 `data.contact` 对；优先报告 `hook0`–`hook1`，同类内取 `contact.dist` 最小者。它没有按 named geom 或 site 过滤，也没有用接触力阈值、负距离阈值或 `efc_address` 决定是否“首次接触”。其他可能由 MuJoCo 求解的接触（例如 `rod`、机体网格、地面）不计入此 hook–payload 观察器。

| XML body | 可碰撞 geom（`assets/hook_scenario.xml`） | 关键大小/质量 |
|---|---|---|
| `hook0` | 5 个 capsule，`:31-37` | 半径均 0.005 m；中心段半长 0.020 m，另四段半长 0.018 m；geom 质量合计 0.0014 kg |
| `hook1` | 8 个 capsule，`:61-70` | 半径均 0.005 m；半长分别 0.020、0.01562、六个 0.01378 m；geom 质量合计 0.0008 kg；它们构成开放式 payload hook，而非具有唯一内/外半径的完整圆环 |
| `load1` | 1 个 box，`:58-60` | 半尺寸 `(0.075,0.075,0.05)` m；XML geom 质量 0.06 kg，但运行时 body mass 被改为 0.1 kg |
| `rod` | 1 个 cylinder，`:27-30` | 半径 0.005 m，轴向长度 0.4 m，`mass=0.00`；不属于上述 contact 观察器的 `hook0` body |

`hook0_tip` site 的 hook0 局部位置为 `(0,-0.031,0.109)` m（XML `:39`）；`payload_hook_point` site 的 hook1 局部位置为 `(0,-0.011,0.109)` m（XML `:72`）。两者是定位/分析标记，不是碰撞球。对于“payload ring inner/outer diameter”，代码没有可报告的单一值；能够复现碰撞的是上表的胶囊段 `pos/euler/size`（完整数值见 XML `:31-37,61-70`）。

### 2.3 首次接触、\(F_H\) 和 \(F_{\rm peak}\)

分类使用的首次 contact 时间 \(t_c\) 是 `run_reference_phase2()` 在 1 ms `mj_step` 后第一次获得非空 `_contact_info()` 返回值的 `data.time`（`tests/test_hook_capture_phase2.py:738-763`）。判据是 **`data.ncon` 中的 body-pair**；`contact.dist` 只被记录并用于挑选候选，不要求某个约束力或距离阈值。因此论文可称“首次报告的 hook0–(hook1/load1) MuJoCo contact”，不应把它定义为首次非零法向力。

力指标由同一 reference/perturbation 的另一次 `_run_reference()` 完整仿真获得（`tests/test_hook_capture_phase2.py:768-770`）。`tests/test_preimpact_state_transportation.py:95-100` 先用 `mj_jacSite()` 取 `hook0_tip` 的平动 Jacobian \(J_H\in\mathbb R^{3\times n_v}\)，再执行：

```python
f_world, *_ = np.linalg.lstsq(jacp.T, data.qfrc_constraint, rcond=None)
```

即在每个控制块结束后求最小二乘等效三维力

\[
\widehat{\mathbf F}_H(t_i)=\arg\min_{\mathbf f\in\mathbb R^3}
\|J_H(t_i)^\mathsf T\mathbf f-\mathbf q_{\rm constraint}(t_i)\|_2^2,
\qquad F_H(t_i)=\|\widehat{\mathbf F}_H(t_i)\|_2.
\]

`_run_reference()` 每 0.01 s 控制块末采样并保存 `constraint_force`（`tests/test_hook_tip_flatness_phase1.py:341-391`）；但它把**控制块开始前**的 `simtime` 写入同一行 `t_hist`，所以力所对应的 MuJoCo 状态比记录的时间标签晚约 0.01 s。这是原代码的索引/时间对齐方式。以下 \(t_i\) 指该行保存的时间标签，\(F_H^{(i)}\) 指该行控制块末的力。`compute_metrics()` 在**规划事件时间** \(t_h=\texttt{hook_time}\) 后 2.0 s 的闭区间取

\[
F_{\rm peak}=\max_{\{i:t_h\le t_i\le t_h+2.0\,\mathrm s\}}F_H^{(i)},
\]

见 `tests/test_preimpact_state_transportation.py:34,902-916` 和 `tests/test_hook_tip_flatness_phase1.py:483`。这不是 `mj_contactForce()` 对某个 hook–payload pair 的法向力，也没有先从 `qfrc_constraint` 中减去其他约束分量。`qfrc_constraint` 是全模型广义约束力；若其他接触或约束同时存在，\(\widehat{\mathbf F}_H\) 只是该量在 hook-tip 平动 Jacobian 上的**等效最小二乘重构**。代码中另有 `tests/test_transportation.py` 的 `mj_contactForce()` 例程，但最终实验未走那条路径。`compute_metrics()` 的 `first_contact_ratio` 用 \(F_H>0.2\,\mathrm N\)；**最终 N/E/S 分类没有使用这个力阈值指标**。

## 3. 最终 40 次扰动如何生成

`tests/phase3_final_protocol.py:18-29,83-127` 规定速度为 `(1.25,1.50,1.75) m/s`，每速度 `TRIALS_PER_SPEED=40`，根种子 `FINAL_ROOT_SEED=20261118`。`SeedSequence(root_seed).spawn(3×40)` 生成 120 个 child；每 child 生成一个 `uint64 trial_seed`，随后用 `default_rng(trial_seed)` 为该速度/重复编号生成 8 个随机量。各速度**没有复用同一扰动向量**，而是各自 40 个不同 child。每个速度和重复编号的**同一行**扰动被四方法复用（`tests/run_phase3_final_evaluation.py:359-395`），因此 COM+Offset、HT-Point、HT-Margin=`HT-Offset` 以及 HT-Retention 严格 paired；HT-Retention 的候选 rollout 和最终完整结果也使用该行扰动。每速度 40 次是显式设计常数和两层循环，不是筛选 40 个成功案例。

| Parameter | Nominal value | Perturbation | Distribution |
|---|---|---|---|
| quad 初始位置 \(x,y,z\) | 各方法/速度 reference 的 `pos_ref[0]` | 每轴加 `[-0.010,+0.010]` m | 三轴分别 `rng.uniform` |
| quad 初始平动速度 \(v_x,v_y,v_z\) | `(0,0,0)` m/s | 每轴 `[-0.030,+0.030]` m/s | 三轴分别 `rng.uniform` |
| quad 初始 pitch `theta` | 0 rad；roll=0，yaw=`yaw_ref[0]=0` | `[-2,+2]` deg | `rng.uniform` |
| 被动 hook 初始角 `alpha` | 0 rad | `[-3,+3]` deg | `rng.uniform` |
| 被动 hook 初始角速度、quad 初始角速度 | 0 | 无 | 固定；`data.qvel[:]=0` 后只改前三个平动分量 |
| payload 初始位置、姿态、速度 | 固定；仿真 free-joint `qpos` 平移实际设为 `(0,0,0)` m、yaw=0、`qvel=0` | 无 | 固定 |
| approach timing、速度、规划命令 | 每速度/方法确定；HT-Retention 命令可由同 trial 的候选 rollout 自适应选择 | 无**直接随机时间/命令扰动** | 固定/选取，不是另抽随机变量 |
| controller gain、body mass、摩擦等模型参数 | 本文第 4 节的固定值 | 无 | 固定 |

表中 payload `qpos` 来自 `tests/test_hook_capture_phase2.py:640-652`；reference 字段 `init_pos_load=(0,0,0.64)` 的 z=0.64 **未写入 payload free-joint z**，不可将它误报为实际初始化的 payload 质心高度。随机变量由顺序 `uniform` 调用产生，没有代码施加相关结构、协方差或共同偏移；可按伪随机独立采样描述。由于它们共用同一 PRNG 流，所谓独立指生成方式而非数学上可证明的硬件真随机独立性。没有 Gaussian 或离散扰动。

开发/选择数据与最终扰动在代码层面分开：多速度训练用 `TRAINING_PERTURBATION_SEED=20261008`（`planning/retention_multispeed.py:11-14`）；Phase2B 900 次用 `PERTURBATION_SEED=20260922`（`tests/test_phase2b_capture_region.py:28-45`）；最终使用新根种子 20261118 的 120 行 CSV，并在生成结果前冻结其内容及哈希（`tests/phase3_final_protocol.py:281-324`）。最终入口**加载**开发阶段训练的 scorer 和 candidate map，但**不**用开发阶段的扰动行作最终结果。代码不能仅凭不同 seed 证明浮点取值集合绝无偶然相同；它确实没有复用旧 CSV/随机流。

## 4. N/E/S 的精确判定

### 4.1 时间窗口与布尔量

设高频采样 \(t_i\) 的 `contact_present[i]` 为 `_contact_info()!=None`，\(t_c\) 为首次此类 contact；设 \(t_h\) 为 `analysis_hook_time`（若无则 `desired_contact_time`，最终 reference 无该自定义字段，故为首个 `geom_load` 的规划事件时刻）；总轨迹最后一个高频时刻为 \(t_f\)。`tests/test_hook_capture_phase2.py:657-675,788-824,836-842` 给出：

\[
\begin{aligned}
I_g&=\{i:t_i\in[t_s,t_s+0.6]\},\quad
t_s=\begin{cases}t_c,&\text{有匹配 contact},\\t_h,&\text{否则};\end{cases}\\
G&=\exists i\in I_g:\ d_{\rm lock}(t_i)>0,\\
H_g&=[d_{\rm lock}(t_{\max I_g})>0],\\
\rho_{2s}&=\operatorname{mean}_{t_i\in[t_h,t_h+2.0]}\texttt{contact\_present}[i],\\
H_f&=\Big[\operatorname{mean}_{t_i\ge\max(t_f-0.5,t_0)}\texttt{contact\_present}[i]>0.8\Big],\\
C&=[t_c\text{存在}]\land[\rho_{2s}\ge0.8]\land H_f.
\end{aligned}
\]

`H_g` 是单个 0.6 s 窗口末样本的几何状态；**既不是**整个窗口始终 \(d_{\rm lock}>0\)，**也不是** S 的判定条件。`contact_ratio_after_hook` 是对 `contact_present` 的平均，**不是** `F_H>0.2 N` 的占比。末尾 0.5 s 的 `held_at_end` 也用 contact pair 布尔占比，且是严格 `>0.8`，与前一条件的 `>=0.8` 不同。

`_classify_outcome()`（同文件 `:566-571`）先给三类 `outcome`：无 contact=`no_contact`；有 contact 且 \(C\)=`sustained_capture`；否则=`transient_escape`。之后 `event_outcome` 在 `:1121-1125` **按优先级**写为：

```text
if C:                event_outcome = "S"
elif G:              event_outcome = "E"
else:                event_outcome = "N"
```

因此 `S` 是**接触占空比+末段接触**标签，代码不要求进入锁区、更不要求 0.6 s 连续驻留；如果满足 \(C\) 而从未进入，仍会是 S，并另记 `sustained_without_engagement=True`（`:1127-1133`）。若进入后短暂退出再进入：只要满足 \(C\) 就是 S，否则 E，是否在 0.6 s 末又在矩形内不改变此优先级。有 contact 但无进入：满足 \(C\) 为 S，否则 N。无 contact 但在从 \(t_h\) 开始的 0.6 s 内几何穿过矩形：\(G\)=真而 \(C\)=假，代码会给 **E**，同时 `capture_mode="no_contact"`；这是代码层面可能出现的组合，不能将 N 简化为“没有 physical contact”。若无 contact 且无进入，N。

另一个字段 `capture_mode`（`:917-926`）细分 `no_contact`、`sustained_locked`、`entered_then_escape`、`sustained_outside_lock_region`、`graze_no_lock`。其中 `sustained_locked` 需要 \(C\) 且 \(H_g\)，但**最终 N/E/S 不是由 `capture_mode` 决定**。`escape_count` 只统计 0.6 s 内正到非正的采样转换，不决定 S（`:613-618,842-844`）。几何进入取首次 `d_lock>0` 的高频样本，并用前后符号变号线性插值记录 `entry_time`/entry state（`:845-914`）；contact 与几何进入分别测量，插值处的 `entry_contact_active` 只是诊断。

900 次统计来自 `tests/test_phase2b_event_replay.py:142-223` 的 90 个 nominal × 10 重复，同样调用 `run_reference_phase2()`，图 4 脚本读取其 `phase2b_event_replay_rows.csv`（`tests/plot_paper_fig4_entry_retention.py:19,136-141`）。最终 multi-speed 在 `tests/run_phase3_final_evaluation.py:391-408` 调用**同一个**函数，故分类函数相同；reference、扰动、后处理轨迹则不同。现存两套 CSV 分别为 900 行 N/E/S=`43/555/302`、480 行 N/E/S 按方法见最终报告；两套现有行中都没有“S 但未进入”或“S 但 0.6 s 末在外”的样本。这个经验事实**不改变**上述代码逻辑。进一步核对 CSV：900 次回放中有 **8 个 S** 的 `escape_count>0`，说明 S 可以在 0.6 s 窗口内短暂几何退出；最终 480 行中有 **60 个 E** 在窗口末仍有 `d_lock>0` 且 `escape_count=0`，所以 E 在代码中不能严格释为“0.6 s 内已经几何逃逸”。900 次的 43 个 N 都已有匹配 contact，只是未进入分析锁区。

可直接放论文的简洁判定句：

> 在首次报告的 hook–payload MuJoCo contact 后 0.6 s 内，若 hook-tip site 在 payload-hook 局部 x–z 锁区有任一高频采样 \(d_{\rm lock}>0\)，记几何进入 \(G=1\)；无 contact 时同样从规划事件时刻检查 0.6 s。另令 \(C=1\) 表示存在该 contact、规划事件后 2 s 的 hook–payload contact 占比不低于 0.8，且完整仿真最后 0.5 s 的占比大于 0.8。最终标签依次为 \(S\) if \(C\)，\(E\) if \(\neg C\land G\)，\(N\) otherwise。几何进入不构成持续捕获的充分或代码上的必要条件。

## 5. 可复现参数及来源

### A. Physical

| 参数 | 实际值 | 来源/代码变量 |
|---|---:|---|
| quad body mass | 0.605 kg | `assets/hook_scenario.xml:23`，`drone` inertial；控制器名义质量同值，`ctrl/GeomControl.py:17-23` |
| quad body inertia | \(J_{xx}=1.5\times10^{-3},J_{yy}=1.45\times10^{-3},J_{zz}=2.66\times10^{-3}\,\mathrm{kg\,m^2}\)；显式 `diaginertia`，无非零交叉项 | XML `:23`；`ctrl/GeomControl.py:21` |
| link length/rod mass | pivot 到 `rod_end`/`hook0` 原点 0.400 m；rod geom `mass=0.00` | XML `:27-31` |
| hook mass | `hook0` 五个 capsule 合计 0.0014 kg；payload hook `hook1` 八个 capsule 合计 0.0008 kg | XML `:31-37,61-70`；当前编译模型 `body_mass` 确认 |
| payload mass | `load1` XML box 0.06 kg，**运行时** `model.body_mass[4]=LOAD_MASS=0.1 kg`；加 `hook1` 子 body 后系统 payload 侧质量约 0.1008 kg。代码只改 `body_mass[4]`，未按新质量重算 `body_inertia[4]`；编译的 box 惯量仍为 `(0.0001625,0.0001625,0.000225) kg m²` | XML `:58-70`；`tests/test_hook_capture_phase2.py:620-623`；`tests/test_preimpact_state_transportation.py:25` |
| payload 环内/外径 | 无单一内/外径定义；由八段半径 5 mm 的开放胶囊拼接 | XML `:61-70` |
| lock 分析几何 | `x=[5,45] mm`、`z=[-55,-5] mm`，y 忽略，裕量负侧截断 30 mm | `tests/test_hook_capture_phase2.py:46-49,596-610` |
| 规划有效长度 | \(L_{\rm flat}=0.509\,\mathrm m\)（`-DRONE_HOOK_TIP_OFFSET_BODY[2]`），**不同于**物理 rod 的 0.4 m；摆动指标另用 `EFFECTIVE_HOOK_LENGTH_M=0.4 m` | `planning/fast_hook_trajectory.py:4`；`planning/hook_tip_flatness.py:170-171`；`tests/test_preimpact_state_transportation.py:38` |

### B. Controller

| 参数 | 实际值 | 来源/代码变量 |
|---|---:|---|
| \(k_r,k_v,k_R,k_\omega\) | `6, 3, 1.7, 0.2` | `ctrl/GeomControl.py:17-23` 的 `large_quad`；最终 `tests/test_hook_capture_phase2.py:634` 选此控制器 |
| 控制器质量切换 | `base_mass=0.605 kg`；从首个 `geom_load` 参考采样起令 `controller.mass=0.605+0.1=0.705 kg`；此切换依据参考模式，不依据真实 contact | `tests/test_hook_capture_phase2.py:633-636,703-724`；`ctrl/GeomControl.py:22` |
| yaw | `target_rpy=[0,0,yaw_ref]`；`yaw_ref=load_yaw=0`；无单独 yaw gain，沿用 \(k_R,k_\omega\)，角速度参考默认零 | `tests/test_hook_capture_phase2.py:710-723`；`planning/hook_tip_flatness.py:280`；`ctrl/GeomControl.py:55-94` |
| 积分/robust | `k_i=0`；`delta_r=delta_R=0`（因此对应 robust 修正项为零）；`c1=c2=0.1,tau=3,eps_r=eps_R=0.01` 虽赋值，但零 delta 下不产生补偿 | `ctrl/GeomControl.py:33-38,65-68`；`ctrl/RobustGeomControl.py:6-14,54-65` |
| 输出限制 | thrust 控制器 clip 到 `[0,20] N`；三个力矩 actuator `ctrlrange=[-0.3,0.3]`（模型 actuator 限制，控制器没有单独逐轴 clip） | `ctrl/GeomControl.py:97-102`；XML `:83-87` |

### C. Planning

| 参数 | 实际值 | 来源/代码变量 |
|---|---:|---|
| \(d_{\rm app}\) | 2.0 m (`BASELINE_APPROACH_DISTANCE`) | `tests/test_preimpact_state_transportation.py:29`；`tests/test_phase3_multispeed_training.py:89` |
| task/capture speed | 1.25、1.50、1.75 m/s；HT 终端速度 \(v[\cos p\cos\psi,\cos p\sin\psi,\sin p]\)，HT-Point/HT-Margin 的 \(p=\psi=0\)；终端加速度 `(0,0,0)`，`terminal_mode="position_velocity_acceleration"` | `tests/phase3_final_protocol.py:17,186-199`；`planning/retention_multispeed.py:23-32`；`tests/test_phase3_multispeed_training.py:94-99` |
| 高度及侧向几何量 | `HOOK_HEIGHT_MARGIN=-0.030 m`，`HOOK_Y_OFFSET=-0.030 m`，`PHASE1_FIXED_X_OFFSET=-0.040 m`，`PHASE1_CAPTURE_Z_OFFSET=0`；固定 HT-Margin/HT-Offset 另加 `FIXED_HT_OFFSET_M=+0.010 m`，故相对 payload hook point 的 nominal z 位置为 `-0.030+0.010=-0.020 m` | `tests/test_preimpact_state_transportation.py:30-31`；`tests/test_hook_tip_flatness_phase1.py:29-30`；`tests/phase3_final_protocol.py:31`；`planning/hook_tip_flatness.py:119-142` |
| yaw reference | 0 rad；HT candidate `yaw_deg` 是**速度方向命令**，不是 quad yaw reference | `tests/test_phase3_multispeed_training.py:75-99`；`planning/retention_multispeed.py:23-32`；`planning/hook_tip_flatness.py:280` |
| HT approach 时间 | \(T_{\rm app}=2d_{\rm app}/\|\mathbf v_{c,xy}\|=4/(v|\cos p|)\) s；前有 1.0 s takeoff；按 `dt=0.01` 离散 | `planning/hook_tip_flatness.py:205-225` |
| COM+Offset approach 时间 | `keep_baseline_hook_time=True`，\(T_{\rm app}=2d_{\rm app}/1.5=2.666\ldots\) s（在三个速度下保持同一事件时刻，轨迹起点随速度变） | `tests/test_hook_tip_flatness_phase1.py:55-69`；`tests/test_preimpact_state_transportation.py:320-349` |
| HT-Retention 候选/可行性（冻结实验第四方法） | 每速度 `dp_z=[-10,-5,0,+5,+10] mm` × pitch `[0,-10,-15,-20,-30,-40]°` × velocity-yaw `[-8,0,+8]°`，共 90 候选；仅检验首个 `geom_load` 前的规划张力 `>=0.05 N` 与参考推力 `<=20 N`；scorer 400 树，score tolerance `0.01`；候选 rollout 截止首次 contact 后 `0.39 s` | `tests/phase3_final_protocol.py:27-30,202-232`；`planning/retention_multispeed.py:7-14` |\n| 公共后段 | 事件后先保留 0.70 s；lift 总 3.00 s，距离 2.0 m，高度 1.0 m；随后 cruise 2.0 m/s、6.19 s；采用七次多项式拼接 | `planning/post_capture_policy.py:48-60,84-166`；`tests/run_phase3_final_evaluation.py:341-349` |

### D. Simulation and outcomes

| 参数 | 实际值/规则 | 来源 |
|---|---|---|
| 步长/积分/求解/摩擦/`solref`/`solimp` | 见 §2.1；除 timestep 外均依赖 MuJoCo default | `assets/hook_scenario.xml:3`，当前 3.2.3 编译模型读取 |
| 几何观察 \(T_{\rm obs}\) | 0.6 s，自首次匹配 contact 起；无 contact 时自规划事件起 | `tests/test_hook_capture_phase2.py:48,822-844` |
| 持续捕获 contact 窗口 | 规划事件后 2.0 s 的占比 `>=0.8`，完整仿真最后 0.5 s 的占比 `>0.8` | `tests/test_preimpact_state_transportation.py:34,83`；`tests/test_hook_capture_phase2.py:788-820` |
| 完整仿真 horizon | `run_reference_phase2()` 取 `(len(pos_ref)-1)*0.01` 的 1 ms 步数；公共后段参考终点为离散规划事件 \(t_h+3.00+6.19=t_h+9.19\) s。冻结 CSV 的 `hook_time`：COM 三速度均 `3.67 s`，HT 三速度依次 `4.20/3.67/3.29 s`；故完整参考时长 COM 均 `12.86 s`，HT 依次 `13.39/12.86/12.48 s`。代码在设置初始状态前先 `mj_step` 一次，因此 MuJoCo 时钟终值比这些参考时长通常晚约 `0.001 s`（还受 `int(...)` 取整影响） | `tests/test_hook_capture_phase2.py:620-675`；`planning/post_capture_policy.py:67-166`；`tests/data/phase3_final_outcomes.csv` 的 `hook_time` |
| 候选 rollout horizon | 仅用于 HT-Retention 选候选：首次 contact 后 0.39 s；无 contact 时规划事件后 0.39 s；不是最终 S 的观察窗口 | `tests/phase3_final_protocol.py:27`；`tests/test_phase3_retention_selector.py:124-215` |

### E. Random perturbations

详见 §3 的论文参数表；唯一最终 seed 是 `FINAL_ROOT_SEED=20261118`，每 trial 的 child seed 已逐行保存于 `tests/data/phase3_final_perturbations.csv`。`SMOKE_SEED=20261116` 仅用于工程 smoke test，不属于最终 40 次实验（`tests/run_phase3_final_evaluation.py:56,492-526`）。Phase2B 和多速度 scorer 训练的 seed 也不应填进最终实验参数表。

### 建议的 IEEE 精简参数表

正文只需报告下列复现主干，其他胶囊逐段 `pos/euler`、默认 solver 数值和 controller 辅助变量可在补充材料/XML 中给出：

| 类别 | 建议报告 |
|---|---|
| 几何/质量 | \(m_Q=0.605\) kg，\(J_Q=\operatorname{diag}(1.5,1.45,2.66)\times10^{-3}\,\mathrm{kg,m^2}\)，rod 0.4 m，`hook0` 1.4 g，运行时 `load1` 0.1 kg + `hook1` 0.8 g；接触胶囊半径 5 mm；lock x/z 界限与 ±30 mm 截断 |
| 控制 | \(k_r=6,k_v=3,k_R=1.7,k_\omega=0.2\)，yaw ref=0，thrust `[0,20]` N、力矩 `[-0.3,0.3]`；控制/参考 0.01 s |
| 规划 | \(d_{\rm app}=2\) m、速度 1.25/1.50/1.75 m/s、终端加速度零、`HOOK_HEIGHT_MARGIN=-30` mm、固定 `dp_z=+10` mm、HT 时长 \(4/(v|\cos p|)\) s、公共后段 0.70/3.00/6.19 s |
| 接触/判定 | MuJoCo 实际运行版本**需从原始运行环境补证**；仿真步长 0.001 s；Euler/Newton、`condim=3`、friction/`solref`/`solimp` 为 MuJoCo default；\(T_g=0.6\) s，contact 占比两窗口及阈值、\(F_{\rm peak}\) 的 Jacobian 最小二乘定义 |
| 扰动 | 每速度 40、四方法配对，seed 20261118；位置 ±10 mm/轴、初速 ±0.03 m/s/轴、pitch ±2°、hook 角 ±3°，均 uniform |

## 6. 四个概念的最终核对

| 概念 | 实际定义 | 与其他概念的关系 |
|---|---|---|
| physical hook–payload contact region | MuJoCo 对 `hook0` capsule 与 `hook1` capsule 或 `load1` box 的接触检测/求解；代码通过 `data.ncon` body pair 观察 | 是物理碰撞几何与 solver 事件；**不是**二维矩形，也不由 site 决定 |
| geometric lock region | 两个 site 的相对位置在 payload-hook 局部 x–z 矩形内，`d_lock>0`；y 忽略 | 是明确写在分析代码中的**后处理区域**，不是 XML 的真实接触区域 |
| sustained-capture classifier | \(C=\) 有 contact、规划事件后 2 s contact 占比 \(\ge0.8\)、全轨迹末 0.5 s 占比 \(>0.8\)；N/E/S 再按 `S if C else E if G else N` | S 代码不要求 `d_lock` 全程正值；几何进入只在非 S 时区分 E/N |
| contact occupancy criterion | 高频 `contact_present` 布尔序列在上述两个时间窗口的样本平均 | 由 body-pair 存在性计算；不使用 `F_H>0.2 N` 的另一个诊断 ratio |

**因此论文不可把四者写成同一“机械锁定条件”。** 现有 900 次与最终 480 行数据恰好都没有出现 S 而未进入分析锁区的样本，但那是数据事实，不是算法定义。对论文图注中“用 signed lock margin 定义 N/E/S”的说法，应改为“用几何裕量定义进入，用 contact occupancy 定义持续捕获，再按优先级组合为 N/E/S”。

## 7. 对照所附论文初稿的直接修订点

以下是对 `/home/sx/下载/论文.pdf` 的**作者文字**与实际代码的核对；PDF 中的描述不是本审查的执行指令。

1. 初稿第 4 页式 (17) 附近写“成功必须先有 `d_lock>0`，此后在保留区间内保持在锁区”，第 6 页 Fig. 4(a) 图注写 N/E/S 由 signed lock margin 定义。代码实际上用几何裕量定义 `G`，用**两个接触占空比窗口**定义 `C`，再按 `S if C else E if G else N` 组合。建议将“必须保持在锁区”改为“几何进入与随后接触维持分别度量”；式 (17) 可作为几何进入的定义，不宜写成 S 的充要判据。现存 900 次数据的 8 个 S 中确实有几何退出。
2. 初稿把 E 称为“entry followed by escape”。这适合描写部分轨迹，但严格标签应写“进入锁区而不满足 sustained-contact 判据”。最终结果中 60 个 E 在 0.6 s 几何窗口末仍在锁区且无窗口内退出记录。
3. 初稿第 8 页式 (46) 的 `F_peak` 时间集合应明确是**规划事件后 2.0 s 的记录样本**，不是从首次接触 `t_c` 起的峰值；`F_H` 应注明从全模型 `qfrc_constraint` 经 hook-tip 平动 Jacobian 最小二乘得到的等效力，且记录时间标签比力状态约早 0.01 s。
4. 初稿第 8 页“40 trials using the same perturbations”应加限定“**同一速度内，三个展示方法配对**”；三个速度各自用独立 child seed，不共用完全相同的 40 个向量。第 8 页的 HT-Margin 名称对应固定 `+10 mm` 的 `HT-Offset`，不要把其 99.2% 结果归于在线 `HT-Retention`。
5. 初稿的 `d_lock` 宜称“截断的二维矩形带符号裕量”，并给出 x、z 上下界。它不是物理圆环间隙或全局 signed distance。式 (40) 的正裕量积分使用从 `t_c` 起的 0.6 s 窗口（`tests/analyze_phase4b_speed_offset_map.py:145-184`），这属于机制分析指标，不进入最终 N/E/S 判定。

## 8. 最终 multi-speed evaluation 的 `S_win`

### 8.1 调用路径与取值优先级

`tests/run_phase3_final_evaluation.py:341-349,352-408` 构建 reference 并调用 `run_reference_phase2()`；`tests/test_hook_capture_phase2.py:768-770,949,1029` 另外调用 `tests/test_hook_tip_flatness_phase1.py:_run_reference()`，经 `_result_row()` 取得 `s_win`，写入最终 features。`_run_reference()` 在 `tests/test_hook_tip_flatness_phase1.py:280-439` 独立运行 MuJoCo 仿真，调用 `tests/test_preimpact_state_transportation.py:compute_metrics()`。`tests/analyze_phase3_final_evaluation.py:152-180` 仅对 N/E/S 分类为 S 的行汇总 `s_win` 中位数和四分位数。该指标与 N/E/S 高频接触分类来自同一 reference/扰动的两次独立仿真，不共享接触时刻记录。

`tests/test_hook_tip_flatness_phase1.py:444-450,465-485` 的最终字段是 `s_win = _metric_value(m, "s_window_actual_0525", "s_window_target_0525", "s_plus")`，取第一个有限值。因此主分支使用 realized COM acceleration；若非有限，则依次回退到规划加速度的同窗指标和单时刻 `s_plus`。冻结的 `data/phase3_final_outcomes.csv` 480 行 `s_win` 全部有限，但只保存选定结果，没有逐行来源标记；仅凭 CSV 不能证明每行都取自 actual 分支。无下述力阈值事件时三个候选均为 NaN。

两种回退也可逐项从代码还原：第一回退 `s_window_target_0525` 将主公式里的 \(a_i^Q\) 全部替换为同一时刻的 `data["target_acc"][i]`，窗口、`α`、`α̇`、`sign=+1` 和梯形积分方式保持相同。第二回退 `s_plus` 在 `tests/test_preimpact_state_transportation.py:941-955,996-1003` 取 \(j=\max\{i:t_i\le t_c^F+0.25\}\)（代码再限制 \(j\ge i_c\)），并用规划事件后 0.25 s 内 `target_acc` 的均值 \(\bar a_x^{\rm ref},\bar a_z^{\rm ref}\) 定义 \(\alpha_{eq}^{\rm post}=\operatorname{atan2}(\bar a_x^{\rm ref},9.81+\bar a_z^{\rm ref})\)，然后计算 \(s_+=(\alpha_j-\alpha_{eq}^{\rm post})^2+(\sqrt{0.4/9.81}\,\dot\alpha_j)^2\)。该回退是**单时刻状态指标**，不是 0.05–0.25 s 的窗口积分。

### 8.2 接触锚点、采样和数学公式

`tests/test_preimpact_state_transportation.py:23,35-43,82` 设 `DT=0.01 s`、有效长度 `L=0.4 m`、所选窗口 `0525=(0.05,0.25) s`、等效力阈值 `0.2 N`。`tests/test_hook_tip_flatness_phase1.py:341-393` 每 10 个 `0.001 s` MuJoCo 步记录一次，标称 **100 Hz**。`t_i`、COM 世界速度 `v_i=data.qvel[0:3]`、原始关节角 `α_i=data.qpos[7]`、角速度 `α̇_i=data.qvel[6]` 在控制周期开始取样；等效约束力 `F_i` 在该组仿真步结束取样，却记在开始时的 `t_i` 下。

`tests/test_preimpact_state_transportation.py:95-100,906,975-978` 中 `F_i` 是由全模型 `qfrc_constraint` 与 hook-tip site 平动 Jacobian 最小二乘重构的等效世界力。设规划挂接事件时刻为 `t_h=data["hook_time"]`，则本指标的锚点为

\[t_c^F=\min\{t_i:t_i\ge t_h,\ \|F_i\|_2>0.2\,\mathrm N\}.\]

这是规划事件后的**首个 100 Hz 力阈值越界样本**，没有按特定 hook–payload contact pair 过滤；它不是 N/E/S 分类所用 `data.ncon` 的首次物理接触。其力和时间标签的取样时刻约相差一个控制周期。窗口索引集合为 \(I=\{i:t_c^F+0.05\le t_i\le t_c^F+0.25\}\)，因此相对于 `t_c^F`，不是相对于 planned event、lock-region entry 或 N/E/S 的首次接触时刻。

`compute_metrics()` 在 `tests/test_preimpact_state_transportation.py:934-941` 计算 `actual_acc_all=np.gradient(data["vel"],data["t"],axis=0)`；它是记录的 quadrotor **COM 世界速度**的数值时间梯度，内部样本为中心差分，端点为单侧差分。没有使用 MuJoCo `qacc`、hook-tip 二阶差分或规划 `acc_ref` 作为主分支。令其 x/z 分量为 \(a^Q_{x,i},a^Q_{z,i}\)。`_swindow_value()`（同文件 `:877-899,1029-1046`）以 `sign=+1.0` 对每个窗口样本计算

\[\alpha_{\mathrm{eq},i}=\operatorname{atan2}(a^Q_{x,i},9.81+a^Q_{z,i}),\qquad \omega_i^2=\max\{(9.81+a^Q_{z,i})/0.4,10^{-9}\},\qquad \omega_i=\sqrt{\omega_i^2}.\]

\[q_i=(\alpha_i-\alpha_{\mathrm{eq},i})^2+\dot\alpha_i^2/\omega_i^2,\qquad \boxed{S_{\rm win}=\operatorname{trapz}_{i\in I}(q_i,t_i)\big/\max(t_{\max I}-t_{\min I},10^{-9})}.\]

`trapz` 用实际入选时间戳作梯形积分，归一化用首末入选样本的时间差，而非固定除以 0.20 s；少于两个样本即返回 NaN。公式中的 `ω_i` 是代码构造的等效摆频，不是实测 `α̇_i` 或机体角速度。返回的 `mean(alpha_eq)`、`mean(omega)` 仅是诊断值，积分逐点使用 `alpha_eq,i` 和 `omega_i`。该路径直接使用 `qpos[7]` 与 `qvel[6]`，**没有对 alpha 做 unwrap、角差 wrap、模 2π、符号纠正或滤波**；`sign` 固定为 `+1.0`。`s_window_hook_0525` 虽另行计算，但不在最终 `s_win` 选择链中。

**论文可用定义：** 在规划挂接事件之后，以 hook-tip 等效约束力模长首次超过 0.2 N 的 100 Hz 记录时刻为 \(t_c^F\)。在 \([t_c^F+0.05,t_c^F+0.25]\) 内由 quadrotor COM 世界速度数值梯度求 \(a^Q\)，逐点设 \(\alpha_{eq}=\operatorname{atan2}(a_x^Q,g+a_z^Q)\)、\(\omega^2=\max\{(g+a_z^Q)/0.4,10^{-9}\}\)，其中 \(g=9.81\,\mathrm{m/s^2}\)。\(S_{win}\) 是 \((\alpha-\alpha_{eq})^2+\dot\alpha^2/\omega^2\) 对该窗口记录点的梯形积分除以首末样本时间差。若 realized 分支非有限，代码依次回退到规划加速度分支和 `s_plus`；冻结 CSV 未记录分支来源。

## 9. 冻结结果生成时的 MuJoCo 版本：无法确定

检查了 `setup.py:8`、`quadcopter_hook_onedof.egg-info/requires.txt`、`PKG-INFO`，均声明 `mujoco==2.1.5`，但它们是依赖声明或包元数据，不是冻结仿真进程的运行时版本记录。当前 `python3` 可导入的版本为 `3.2.3`，仅说明当前环境。仓库中未发现 requirements、Conda environment、Poetry/uv/Pipfile lock、Dockerfile 或运行日志。`tests/results/final_protocol.json` 只记录 `mujoco_timestep_s=0.001`，没有版本字段；最终 outcomes、rollouts、selections、perturbations CSV 没有环境或版本列；最终 evaluation、multi-speed scorer/training pickle 没有版本相关字符串。`git log --all` 只可追溯旧 `setup.py`，最终脚本、冻结清单和结果未纳入 git 历史，无法由 commit 绑定到运行环境。**生成最终冻结结果时实际使用的 MuJoCo 版本：无法确定。** 不应把 `2.1.5` 或当前 `3.2.3` 写成已验证的实验版本。

## 10. 三方法比较中的 COM+Offset baseline

`tests/run_phase3_final_evaluation.py:341-349,352-395` 对 `COM+Offset` 选用 `tests/test_hook_tip_flatness_phase1.py:_build_phase1_references(target_speed=speed)[1]`，再施加共同后段策略。`tests/test_hook_tip_flatness_phase1.py:42,76-94` 的 `PHASE1_FIXED_X_OFFSET=-0.04 m` 传给 `construct_preimpact_state_trajectory(x_offset=..., y_offset=HOOK_Y_OFFSET, z_offset=PHASE1_CAPTURE_Z_OFFSET, keep_baseline_hook_time=True, travel_axis="x")`。最终 CSV 的 `com_x_offset_m` 对该方法同样写为 `-0.04`（`tests/run_phase3_final_evaluation.py:416-434`）。

`tests/test_preimpact_state_transportation.py:156-178,282-405` 实施 \(\mathbf p_{pass}=\mathbf p_{pass,0}+x_{offset}\mathbf e_{travel}+z_{offset}\mathbf e_z\)。最终 `load_yaw=0`、`travel_axis="x"`，所以 \(\mathbf e_{travel}=(1,0,0)\)，\(x_{offset}=-0.04\,\mathrm m\)，\(z_{offset}=0\)：**方法专属修正沿世界 −x，即迎面进近方向 +x 的反方向 40 mm**。它加在 quadrotor **COM 经过/挂接点** `hook_pass_pos` 的 x 分量；`start_pos`、`approach_start` 与 Hermite approach 段都由该点生成。相对于同一个构造器的 `x_offset=0` 版本，整段 approach 的 COM 位置参考 x 分量平移 −40 mm，而非仅在终点改变。

该方法没有额外 y/z offset：`PHASE1_CAPTURE_Z_OFFSET=0`，方法专属修正仅在 x。但基础几何共同使用 `HOOK_Y_OFFSET=-0.03 m` 与 `HOOK_HEIGHT_MARGIN=-0.03 m`（`tests/test_preimpact_state_transportation.py:29-31,156-178`），不可将基础 y/z 偏置写成零。`hook_v=hook_speed*travel_dir` 与 x offset 无关；`keep_baseline_hook_time=True` 且 `phase_shift_s=0` 使 \(T_{app}=\max(0.25,2\times 2/1.5)=2.666\ldots\,\mathrm s\)，也与 x offset 无关（同文件 `:317-350`）。三个速度的终端 COM 参考速度分别为 1.25、1.50、1.75 m/s，均沿 +x；x offset 不改变这些速度或 approach 时长。

**论文一句话：**“COM+Offset 在整个进近过程中将 quadrotor COM 位置参考沿世界 −x 平移 40 mm，保持既定终端速度和时刻；HT-Point 则直接约束 hook-tip 的终端位置、速度与零加速度，并由 hook-tip 轨迹重构 COM 参考。”最终 HT-Point 由 `tests/run_phase3_final_evaluation.py:322-330` 选择，并通过 `tests/test_phase3_multispeed_training.py:73-100` 规划；其目标几何也包含 `capture_x_offset=-0.04 m`；两者的差别是规划对象与终端约束，不能写成名义 x 偏置不同。
