# Hook-tip 参考轨迹的 PX4 可执行性检查

`trajectory_feasibility.py` 是独立的离线分析模块，只读取两份 CSV、导出 metadata
和约束配置。分析不导入规划器，不启动 MuJoCo/ROS/PX4，不修改原始数据，
不生成平滑轨迹或飞行控制程序。

在仓库根目录执行：

```bash
python3 -m quadcopter_hook_onedof.analysis.trajectory_feasibility
```

依赖 NumPy 和 Matplotlib。默认输出到 `quadcopter_hook_onedof/trajectories/feasibility/`：

| 文件 | 内容 |
| --- | --- |
| `trajectory_feasibility.json` | 两份轨迹的数据完整性、各轴/模长峰值、异常点、边界、接触窗口、空间范围、状态、约束和结论 |
| `full_overview.png` / `precontact_overview.png` | 位置、速度、加速度、Jerk，含阶段与接触标记 |
| `full_contact.png` / `precontact_contact.png` | 接触时刻前后 0.25 s 的四种曲线；截断文件缺少的后半窗口用灰色标出 |
| `full_consistency.png` / `precontact_consistency.png` | 与单阶段位置/速度差分相比的参考导数误差 |

参数可以显式指定：

```bash
python3 -m quadcopter_hook_onedof.analysis.trajectory_feasibility \
  --full-csv quadcopter_hook_onedof/trajectories/hook_tip_reference.csv \
  --precontact-csv quadcopter_hook_onedof/trajectories/hook_tip_precontact_reference.csv \
  --metadata quadcopter_hook_onedof/trajectories/hook_tip_reference.metadata.json \
  --config quadcopter_hook_onedof/planning/config/trajectory_feasibility.json \
  --output-dir /tmp/hook_tip_feasibility
```

同名分析报告及图表会被覆盖；原 CSV、metadata、配置和规划器文件的哈希在运行前后
核对，并记录于报告的 `input_immutability`。遇到时间不单调、缺失值、阶段/接触
标记错误等问题，会在 JSON 中列出错误，并跳过对应轨迹的微分与绘图，避免给出无效结论。

## 数据与差分方法

逐行检查缺失/非数值/非有限数据、列结构、严格递增时间、实际与声明的采样间隔、
原仿真的 index 时钟、行数、阶段完整覆盖、阶段时刻、接触唯一标记、接触状态、
CSV 哈希以及预接触数据是否为完整文件的精确前缀。报告行号从 0 开始，不包含标题行。

同时提供三类差分检查：

1. **全局 CSV 时钟**：使用实际时间戳计算中心差分，文件两端采用二阶单侧差分。
2. **单阶段检查**：在每个阶段内部独立计算差分，阶段两端采用二阶单侧差分。
   阶段只有 2 点时采用一阶差分，只有 1 点时标记数据不足，不跨阶段借点。
3. **内部与边界分开报告**：内部排除每段首末 2 行；边界误差与内部误差分别输出
   各轴最大绝对值、RMSE、模长最大值、RMS 和超出检查阈值的行。

Jerk 是对原 CSV 的加速度求时间导数。报告同时保存全局、单阶段和排除边界影响后的
阶段内部 Jerk。**单阶段 Jerk 仍可能含原加速度中已有的边界污染**，并不能消除它。
异常点还记录逐区间 `Δa/Δt`，避免中心差分抵消正负尖峰。曲线中的三维模长包含
位置模长；位置模长依赖坐标原点，空间范围另行报告。

## 如何区分连接与数值微分问题

每个阶段连接同时输出原 CSV 相邻样本的 p/v/a 增量、边界附近异常点以及两侧估计。
不能把正常运动时的有限位置增量直接称为位置跳变。

分析仅为诊断，对阶段两侧的位置样本分别做局部三次拟合，估计同一连接时刻的
位置、速度、加速度极限。默认每侧 6 点，再用 8 点估计拟合敏感度；推断跳变时
同时考虑检查阈值与拟合敏感度。拟合结果不会作为新轨迹保存。

对同一组样本分别使用：

- **CSV 时钟**：原仿真实际按数组索引执行的时间。
- **理论分段时钟**：metadata 中 `start_nominal_s + 段内索引 * dt`。

理论时钟下的位置连续、CSV 时钟下的位置外推不吻合，说明分段时间取整对执行
时间产生了影响。理论时钟下的速度两侧估计不吻合，说明重建后的质心参考存在
段间速度连接问题。导出加速度在附近远大于两侧位置拟合得到的加速度，则提示
跨边界有限差分尖峰。多个分类可以同时成立。

这些是有限样本支持的诊断推断，不是对解析连续性的证明。
Hook-tip 位置的 C2 连续性一般不足以保证重建的质心速度/加速度连续：
虚拟绳方向取决于 Hook-tip 加速度，其导数进一步依赖 Jerk 等高阶量。

## 接触窗口与截断文件

默认检查 `3.67 ± 0.25 s`，完整文件覆盖 3.42～3.92 s，51 个样本。
JSON 保存窗口全部 p/v/a/Jerk 样本、峰值、相邻变化、梯形积分一致性缺陷及
接触阶段边界两侧的连续性估计。窗口半宽可配置，但不得小于 0.2 s。

预接触文件在 3.67 s 结束，无法提供接触后 0.2 s 数据；这不是读取错误。
它的终端速度、加速度来自原完整规划器的全局差分，依赖后续样本。因此：

- 单独对截断文件采用单侧末端差分，与原导出参考存在误差。
- 确认两份文件为同一前缀后，报告额外提供完整数据上下文的差分核对。
- 截断末端的 Jerk 使用单侧公式，与完整上下文的中心差分值不同。

报告不把这个差异误判为 CSV 被破坏，也不偷偷重算或替换末端参考。

## 可配置能力与空间约束

编辑 `planning/config/trajectory_feasibility.json`，或复制配置后用 `--config` 指定。
默认的速度、加速度、Jerk、倾角、推力、质量和空间能力均为 `null`（待测）。
这些数值应来自目标 SITL 机型/控制器设置或实测实物能力，不能沿用 MuJoCo 质量
推定实物推力，也不能把 PX4 归一化油门直接当作 N。

| 配置 | 含义 |
| --- | --- |
| `vehicle_limits.speed_norm_mps` / `speed_axis_mps` | 三维速度模长上限 / 各轴绝对值上限 |
| `acceleration_norm_mps2` / `acceleration_axis_mps2` | 运动学加速度模长 / 各轴绝对值上限，不含重力 |
| `jerk_norm_mps3` | 三维 Jerk 模长上限，可选但默认待测 |
| `tilt_deg` | 倾角上限，小于 90° |
| `thrust_min_n` / `thrust_max_n` | 总推力上下限，N |
| `model.total_mass_kg` | 用于估计推力需求的总质量，默认待测 |
| `model.mass_by_phase_kg` | 用阶段 ID 字符串设置质量，覆盖公共质量；仍不包含接触力模型 |
| `space.min_xyz_m` / `max_xyz_m` | 与 CSV 同一坐标系下的空间范围 |
| `space.clearance_margin_m` | 在质心与边界间预留的空间余量，默认待测；0 表示明确仅检查质心 |

所有缺失参数均单独标为 `pending_measurement`。已知约束违反时报告 `fail`，
不会因为其他参数未知而隐藏已经确认的违反。全部通过仅表示点质量模型下的必要
条件通过，不能替代闭环 SITL 验证。

倾角和推力采用 **无外力、无载荷的理想点质量需求估计**：

```text
f_specific = a + [0, 0, g]
tilt = atan2(norm(f_specific_xy), f_specific_z)
thrust = mass * norm(f_specific)
```

默认 `g=9.81 m/s²` 是重力计算常数，不是实物能力假设。模型省略了挂钩/接触外力、
气动阻力、姿态动态、误差反馈及控制余量。倾角需求不是 PX4 最终输出姿态；
PX4 v1.15 还包含倾角/推力限幅和水平/竖直加速度解耦选项，详见
[官方 PositionControl.cpp](https://github.com/PX4/PX4-Autopilot/blob/v1.15.0/src/modules/mc_pos_control/PositionControl/PositionControl.cpp)。

`analysis.*` 中的增量、Jerk、连续性及误差阈值仅用于筛查异常样本，
不代表无人机飞行限值。默认结论结合数据完整性、阶段连接、异常样本、差分一致性、
接触窗口覆盖、能力/空间约束，以及非零终端速度是否需要处理；
`candidate_for_controlled_sitl_validation` 也只表示可以进入受控 SITL 验证。

## 默认数据的结论

当前两份轨迹均**不适合直接作为完整执行流程送入 PX4 SITL 做跟踪验证**。
完整性检查通过，但阶段连接、差分尖峰和终端处理需要先审查；所有实物/目标
SITL 能力与空间参数仍待填。完整结果见
[默认检查报告](../trajectories/feasibility/README.md)。

验证命令：

```bash
python3 -m unittest quadcopter_hook_onedof.tests.test_trajectory_feasibility \
  quadcopter_hook_onedof.tests.test_hook_tip_export -v
```
