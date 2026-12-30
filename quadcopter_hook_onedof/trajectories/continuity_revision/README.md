# Hook-tip 阶段连续性修正版

新增规划器为 `planning/hook_tip_continuous.py`，原 `hook_tip_flatness.py`、原导出程序、
原 CSV、metadata 和原可执行性报告均保留。修正版从 Hook-tip 边界条件构造轨迹，
没有对 CSV 滤波、删除异常点或插入人为状态重置。

## 使用与配置切换

生成原版对照、修正后的成功/失败参考、边界检查 JSON 和对比图：

```bash
python3 -m quadcopter_hook_onedof.analysis.compare_hook_tip_continuity
```

默认配置：`planning/config/hook_tip_continuous.json`。调用入口：

```python
import json
from quadcopter_hook_onedof.planning.hook_tip_continuous import construct_hook_tip_reference

config = json.load(open("quadcopter_hook_onedof/planning/config/hook_tip_continuous.json"))
pos, vel, acc, yaw, modes, durations, debug = construct_hook_tip_reference(config)
time = debug["t_ref"]  # 修正版的显式时间轴
```

`variant="legacy"` 调用完全未修改的原规划器，`variant="c5_continuous"` 选择修正版。
缺少 `variant` 时，公共构造入口默认原版，避免隐式改变已有实验。
原导出命令仍导出原版；修正结果通过新命令保存到独立目录。

`continuity.post_capture_branch` 可为 `success` 或 `failure`；
对比命令默认生成两条分支，但存在锁定保持阶段时只生成成功分支。
`continuity.timing_mode` 可为 `grid_aligned` 或 `exact_boundaries`。
修改配置后用 `--config` 指定，并用 `--output-dir` 保存到另一目录。

## 原构造链路审查

| 函数 | 边界或计算方式 | 发现 |
| --- | --- | --- |
| `construct_cable_equivalent_hook_tip_reference` | 起飞、接近、可选保持、提升、巡航分别构造 | 标称 PVA 模式只共享 Hook-tip 的 p/v/a，未连接更高阶导数 |
| `_quintic_segment` | 每侧 p/v/a 六项约束、五次多项式；解析 p/v/a | C2，但 Jerk/Snap/五阶导数通常在连接处改变 |
| `_cubic_segment` | 每侧 p/v 四项约束、三次多项式；加速度由速度差分 | 仅 C1，`position_velocity` 消融模式甚至不能保证 Hook-tip 加速度和虚拟绳方向连续 |
| `cable_equivalent_quad_reference` | 根据 Hook-tip 加速度得到虚拟绳方向及质心位置；全数组两次固定 dt 差分 | 跨段差分混合不同侧状态，也把分段时钟取整问题放大 |
| `cable_equivalent_tension` | `m * norm(a_H + g e3)` | 不直接产生连接缺陷；修正版保持该名义关系，但不解释为实际接触力 |
| `capture_tip_from_nominal_geometry` | 原捕获偏置、载荷挂钩点与世界方向 | 捕获几何原样复用；原函数忽略载荷初始 z 的行为保留 |
| `_rot_z` 与几何常量 | 固定 yaw 和名义挂钩几何 | 在本任务中未改动 |

`fast_hook_trajectory` 的其他轨迹构造函数并未被 Hook-tip flatness 构造入口调用；
此入口只使用其旋转函数与几何常量，COM 基线轨迹保持不变。

标称 PVA 模式的 Hook-tip 边界状态在左右两侧完全相同：

| 连接 | Hook-tip p（m） | v（m/s） | a（m/s²） | 虚拟绳方向 |
| --- | --- | --- | --- | --- |
| 起飞 → 接近 | [-2.04, -0.03, 0.129] | [0, 0, 0] | [0, 0, 0] | [0, 0, -1] |
| 接近 → 提升 | [-0.04, -0.03, 0.129] | [1.5, 0, 0] | [0, 0, 0] | [0, 0, -1] |
| 提升 → 巡航 | [1.96, -0.03, 0.491] | [2, 0, 0] | [0, 0, 0] | [0, 0, -1] |

但原多项式的高阶边界不匹配。对原多项式解析计算得到：

| 原理论连接时刻（s） | Hook-tip Jerk 跳变模长（m/s³） | 质心速度跳变模长（m/s） | 质心加速度两侧差（m/s²） |
| --- | ---: | ---: | ---: |
| 1.000000000 | 8.376169 | 0.065668 | 0.049974 |
| 3.666666667 | 14.980466 | 0.184843 | 0.513208 |
| 4.809523810 | 14.730872 | 0.119175 | 0.147638 |

这些是解析两侧极限，不是之前 CSV 局部拟合的估计。CSV 中 20.923 和 39.575 m/s²
的加速度峰值远大于解析两侧正常加速度，但不能全部解释为无害数值误差：
质心速度确实不连续，任何有限 dt 差分都会把这个连接缺陷表现为大加速度。
时钟取整还进一步引入额外的差分污染。
JSON 同时保存原 `position`、`position_velocity`、PVA 三种模式的全部边界状态。

## 质心重建导数推导

固定 yaw、固定名义侧向偏置 b、有效长度 L 下，记 Hook-tip 位置为 H：

```text
w = H'' + g e3,   r = ||w||,   n = w/r,   q = -n
Q = H - b - L q = H - b + L n
P = I - n nᵀ
```

则：

```text
r' = nᵀ H'''
n' = P H''' / r
n'' = P H'''' / r - 2(r'/r)n' - n||n'||²
Q' = H' + L n'
Q'' = H'' + L n''
```

所以 Hook-tip Jerk 的横向分量跳变会直接产生质心速度跳变，Snap 不匹配还会
影响质心加速度。仅有 Hook-tip p/v/a 连续不够。

实现使用等价的递推关系计算至三阶，避免对参考数组求导：

```text
w = r n
n^(k) = [w^(k) - Σ(j=1..k) C(k,j) r^(j) n^(k-j)] / r
w^(0..3) = [H''+g e3, H''', H'''', H''''']
r'   = (wᵀ w') / r
r''  = (||w'||² + wᵀ w'' - r'²) / r
r''' = (3 w'ᵀ w'' + wᵀ w''' - 3 r' r'') / r
Q''' = H''' + L n'''
```

在 `r > 0` 的非奇异条件下，Hook-tip C3 足以使质心速度连续，C4 足以使
质心加速度连续，C5 则进一步使质心 Jerk 连续。
这些结论针对名义重建关系，不描述实际碰撞瞬间的速度重置或载荷冲量。

## 修正方法

每段使用 **11 次 Hermite 多项式**，两端指定位置至五阶导数，共 12 个边界约束。
采用 Bernstein 控制点形式计算，避免直接求解高阶幂基系数时的较大条件数。

- 原 p/v/a 边界目标保留。
- 共享边界的 Jerk、Snap 和五阶导数设为相同的零值，包括规划接触点。
- 虚拟绳方向及其三阶导数、质心 p/v/a/Jerk 全部解析重建。
- 奇异 `norm(H''+g e3)` 明确报错，不用归一化下限掩盖奇异点。
- 原消融模式仍留在原版；修正版要求 PVA 模式，避免暗中把接触速度改为零。

修正版三个连接处 Hook-tip 0～5 阶、质心 0～3 阶的左右边界差均为零。
额外测试检查了靠近边界但未到端点的两侧极限，以及解析导数与独立中心差分，
没有靠强行覆盖导出样本来消除尖峰。

## 分段时间和采样

原版每段单独 `arange`，但下游统一按 `row_index * dt` 执行。
例如接近段最后样本 3.66 s 与下一段理论起点 3.666666667 s 之间只有 6.667 ms，
CSV 却赋予 10 ms；提升末端类似，造成更严重的局部速度和加速度差分问题。

默认 `grid_aligned` **显式重新设定各段时长**，向上取整到 dt 的整数倍，再重新
求解原端点目标下的高阶多项式，整条轨迹用同一个全局时间轴求值。
这不是只改时间标签；实际多项式也使用新时长。默认结果：

| 段 | 原理论时长（s） | 修正时长（s） | 变化（ms） |
| --- | ---: | ---: | ---: |
| 起飞 | 1.000000000 | 1.00 | 0 |
| 接近 | 2.666666667 | 2.67 | +3.333333 |
| 提升 | 1.142857143 | 1.15 | +7.142857 |
| 巡航 | 6.190000000 | 6.19 | 0 |

因此原 CSV 的执行边界 **1.00、3.67、4.82 s** 保留，修正版的理论/CSV 时刻一致；
规划接触仍为 3.67 s，最终时刻仍为 11.01 s。原理论接触时刻则明确改变了 3.333 ms。
metadata 保存原理论时长、实际使用时长与所有变化。

可选 `exact_boundaries` 保留全部原理论时长，用全局 dt 网格并加入精确事件时刻，
形成含少量较短间隔的严格单调显式时间轴，没有重复点或末端外推。
该模式必须由按时间戳执行的消费者读取，不能交给原按索引/固定 dt 执行的 MuJoCo
脚本；旧可执行性检查器也按固定 index 时钟检查，不能直接用于此模式。
修正对比模块本身使用显式时间戳，可分析这两种采样模式。

## 捕获目标与数值对比

默认规划目标完全保留：

| 量 | 原版与修正版 |
| --- | --- |
| Hook-tip 捕获位置 | [-0.04, -0.03, 0.129] m |
| Hook-tip 捕获速度 | **[1.5, 0, 0] m/s** |
| Hook-tip 捕获加速度 | [0, 0, 0] m/s² |
| 载荷挂钩目标点 | [-0.011, 0, 0.159] m |
| 捕获几何偏置 | x=-0.04、y=-0.03、z=0、height margin=-0.03 m |
| 有效长度 / 固定侧向偏置 | 0.509 m / [0, -0.031, 0] m |

CSV 接触点的质心规划位置仍为 [-0.04, 0.001, 0.638] m。
质心规划速度从旧差分值约 1.286406 m/s 改为解析值 1.5 m/s，加速度从约
20.923 m/s² 改为 0。这是名义参考状态的修正，**不是把实际接触后速度或加速度
强行设成这些数值**。

| 默认采样对比 | 原版 | 修正版成功参考 |
| --- | ---: | ---: |
| 预接触加速度峰值（m/s²，含接触点） | 20.923377 | 1.554090 |
| 完整加速度峰值（m/s²） | 39.574955 | 3.603596 |
| 预接触 Jerk 峰值（m/s³，完整上下文差分） | 1645.190649 | 14.918918 |
| 完整 Jerk 峰值（m/s³，同一差分方法） | 3651.286151 | 43.518321 |
| 修正版解析预接触 / 完整 Jerk 峰值（m/s³） | 原版在连接处无普通连续 Jerk | 14.942813 / 43.814179 |
| 完整速度模长峰值（m/s） | 2.000000 | **2.090724** |

每段另取 1001 个点复核：修正版加速度峰值约 3.609216 m/s²、Jerk 峰值约
44.005680 m/s³。采样峰值不是连续时间全局最优上界，这个密集检查仍是数值检查。

预接触的主要加速度峰值现在来自起飞段；接近段密集峰值约 1.070818 m/s²。
轨迹形状确实改变，且完整速度峰值略增，不能声称所有运动指标都降低。
原截断文件单侧末端 Jerk 峰值约 4024.996 m/s³，属于截断上下文差异；
本表用完整上下文差分作公平对照，另保存修正版解析 Jerk。

修正版解析参考与 0.01 s 二阶差分的最大模长误差为：速度约 0.000729 m/s，
加速度约 0.014338 m/s²。原版误差接近浮点精度，是因为原参考直接由同类差分
生成；不能用这点反推原版比解析修正版更连续。

## 接触成功／失败分支

成功候选在保留原提升和巡航端点目标的情况下，按 C5 连接提升 → 巡航。
失败候选从同一名义捕获状态开始，沿原方向行进 2 m 并减速到零，再保持 2 s，
不执行提升。默认失败减速时长也按 dt 对齐，终端速度、加速度、Jerk 均为零。

两条分支截至捕获点（含该点）的 p/v/a/Jerk、Hook-tip 高阶参考与 CSV 完全相同。
因此提前准备不同后续轨迹不会影响预接触参考。

这里没有实现接触事件检测、载荷状态估计、实物控制器或冲量状态映射。
实际碰撞允许物理状态发生跳变；未来须依据测得的捕获成功/失败和当前状态选择
分支，并处理实际状态与名义分支起点的偏差，不能用连续名义参考替代接触动力学。
失败时仍可能发生瞬态接触，也不能仅凭计划分支名称认定没有载荷。

## 验证情况与后续限制

原有 22 项单元测试及新增 10 项全部通过：原导出与可执行性检查、原保持策略与
协议测试、原 cubic/quintic 一致性、高阶端点与解析导数、精确边界、采样模式、
捕获目标不变、分支前缀一致及奇异/不兼容输入。

```bash
python3 -m unittest quadcopter_hook_onedof.tests.test_hook_tip_continuous \
  quadcopter_hook_onedof.tests.test_hook_tip_export \
  quadcopter_hook_onedof.tests.test_trajectory_feasibility -v
```

另外 7 项原函数式单元测试使用现有 conda hook_env 中的 `unittest.FunctionTestCase`
执行，无需安装 pytest；模块为 `test_retention_protocol_unit` 和
`test_phase3_final_protocol_unit`。该环境现有 SciPy/NumPy 版本组合有兼容性警告，
本次未改依赖，所执行测试及标称仿真均完成。

修正版的原离线筛查结果中，三个边界均无连接/差分尖峰分类，能力和空间约束
仍为待测；结论仍是 `not_ready_for_direct_sitl_tracking`，主要剩余原因包括
非零终端速度与未测参数，不能把边界修复说成已经获得部署认证。

已执行两次标称 MuJoCo 对照，模型/控制器/按时刻切换质量的旧策略均保持：

| 标称工况观测 | 原版 | 修正版 |
| --- | ---: | ---: |
| 首次实际挂钩接触时刻（s） | 3.669 | 3.668 |
| 旧指标中的初始接触力占比 | 0.950 | 0.945 |
| 初始接触窗口摆角峰值（rad） | 0.424265 | **0.552114** |
| 初始接触窗口力峰值（N，仿真值） | 3.727212 | 3.213200 |
| 全段质心跟踪 RMS（m） | 0.028833 | 0.024354 |

单次标称接触不证明稳定抓取成功率。**修正版摆角峰值上升是当前明确的动力学
风险**，需要按 [MuJoCo 重新验证计划](MUJOCO_REVALIDATION.md) 重验捕获与保持，
不能用较小的参考加速度掩盖它。本次没有重置实际冲量后的 qpos/qvel。

真实无人机的最大推力、加速度、倾角和空间能力仍未知；本次没有加入这些参数，
没有宣称满足真机条件。成功分支末端仍以 2 m/s 巡航，需要单独接续/停止策略。

## 输出文件

- [JSON 对比及解析边界状态](continuity_comparison.json)
- [修正版成功轨迹](revised_success/hook_tip_reference.csv) · [预接触轨迹](revised_success/hook_tip_precontact_reference.csv) · [metadata](revised_success/hook_tip_reference.metadata.json)
- [失败后减速保持候选](revised_failure/hook_tip_reference.csv)
- [独立目录中的原版对照](legacy/hook_tip_reference.csv)
- [预接触对比图](comparison_precontact.png) · [完整对比图](comparison_full.png) · [接触附近](comparison_capture.png) · [提升至巡航](comparison_lift_cruise.png)
- [修正版离线可执行性检查](revised_success/feasibility/trajectory_feasibility.json)
- [MuJoCo 标称对照报告](mujoco_nominal_recheck.json)

修正 CSV 保留原 27 列，并增加质心解析 `jx/jy/jz` 与 Hook-tip 的 Jerk/Snap/五阶导数列。
图中原版 Jerk 使用原加速度差分，修正版使用解析 Jerk，JSON 另提供相同差分方法
对照；灰色虚线为原 CSV 阶段边界，红线为规划接触时刻，若理论时钟模式的边界
不同则额外用绿色线标记。成功/失败前缀曲线重叠是因为预接触参考相同。
