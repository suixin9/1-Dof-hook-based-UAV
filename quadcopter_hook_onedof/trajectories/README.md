# Hook-tip 真实规划参考轨迹导出

这里的“真实规划”指项目现有 Hook-tip 规划器生成的参考量，而非实测轨迹。
数据来源是 `planning/hook_tip_flatness.py` 中的
`construct_cable_equivalent_hook_tip_reference`，采用
`tests/test_hook_tip_flatness_phase1.py` 的标称 Hook-tip flatness 实验参数。
没有替换成通用四旋翼 Minimum Jerk 轨迹，也没有读取仿真日志冒充规划结果。

规划链路：挂钩末端位置/速度/加速度 → 虚拟绳方向 → 四旋翼质心位置 →
原规划器的数值微分速度/加速度。导出程序只依赖 Python 标准库和 NumPy；
绘图额外需要 Matplotlib，不需要启动 MuJoCo、ROS 或 Mosek。

## 生成方式

在仓库根目录执行：

```bash
python3 -m quadcopter_hook_onedof.planning.export_hook_tip_reference --plot
```

默认使用 0.01 s 采样间隔，与现有实验一致。若需要 0.02 s：

```bash
python3 -m quadcopter_hook_onedof.planning.export_hook_tip_reference \
  --dt 0.02 --output-dir /tmp/hook_tip_50hz --plot
```

`--dt` 会重新运行原规划器，数值微分得到的速度/加速度也随采样间隔变化。
它不是对默认 CSV 简单抽行。指定输出目录中的同名导出文件会被覆盖。

修改 `planning/config/hook_tip_export.json` 可设置规划参数；也可以通过
`--config /path/to/config.json` 选择另一份配置。

## 输出文件

| 文件 | 内容 |
| --- | --- |
| `hook_tip_reference.csv` | 完整参考轨迹，默认 1102 行，0～11.01 s |
| `hook_tip_precontact_reference.csv` | 起始至规划挂接采样点，默认 368 行，0～3.67 s，含端点 |
| `hook_tip_reference.metadata.json` | 完整参数、坐标变换、各段时间、接触参考状态、数据检查、源码与 CSV 哈希 |
| `hook_tip_reference.png` | 四旋翼/Hook-tip 路径和四旋翼位置、速度、加速度曲线 |

CSV 的前 11 列固定为：

```text
t,x,y,z,vx,vy,vz,ax,ay,az,yaw
```

其中位置、速度、加速度均为**四旋翼质心的规划参考量**。
额外列 `hook_x/y/z`、`hook_vx/vy/vz`、`hook_ax/ay/az` 是挂钩末端参考量；
`cable_dx/dy/dz` 是虚拟绳单位方向，`specific_tension` 是比张力（m/s²）。
长度单位 m，时间单位 s，yaw 单位 rad。

`phase_id` 默认对应 0 起飞、1 接近、2 提升、3 巡航。
若配置了 `capture_hold_duration > 0`，则 2 为锁定保持、3 为提升、4 为巡航；
具体映射以 metadata 的 `sampling.phases` 为准。

`t_contact` 为 CSV 时钟下的规划接触时刻，每行重复保存。
`is_planned_capture=1` 标识该时刻对应的唯一一行；它不代表仿真或实物已发生接触。
这些额外列应供分析使用，未来发布器应按列名读取前 11 列。

## 时间与接触状态

原仿真按 `row_index * dt` 执行参考；各轨迹段分别通过 `arange` 采样。
因此段时长不是 dt 整数倍时，理论分段时刻与实际执行参考的采样时刻有差别。
导出保留这个行为，避免将理论时刻错标在原参考数据上。

默认理论接近终点为 **3.666666667 s**，CSV 规划接触行的时刻为 **3.67 s**，
差 **0.003333333 s**。对应参考状态为：

| 量 | 默认值 |
| --- | --- |
| 四旋翼位置 | `[-0.04, 0.001, 0.638]` m |
| 四旋翼速度 | `[1.286406334, 0, 0.000062432]` m/s |
| Hook-tip 位置 | `[-0.04, -0.03, 0.129]` m |
| Hook-tip 速度 | `[1.5, 0, 0]` m/s |
| Hook-tip 加速度 | `[0, 0, 0]` m/s² |

Hook-tip 与四旋翼的参考速度不同，这是末端规划及重建的结果。
预接触文件包含接触端点；该点原本是下一段的起点。
其中的四旋翼速度/加速度保留完整参考的全局数值微分，因此会使用接触点之后的邻近样本。
本次没有另行平滑、截断后重算导数或附加刹停段；完整轨迹末端仍具有巡航速度。
原规划器最后一段也保留既有的端点取整方式，最后时间可能略超过理论总时长。

## 坐标变换

现有模型是右手、z 向上的世界坐标，水平轴没有地理朝向定义。
默认明确采用“planner +x 对齐局部 East，+y 对齐 North，+z 对齐 Up，原点重合”
的约定，不能把这个默认约定解释为已经标定了实际 ROS/动捕坐标。

导出使用：

```text
p_ENU = Rz(enu_yaw_deg) @ p_planner + enu_offset_m
v_ENU = Rz(enu_yaw_deg) @ v_planner
a_ENU = Rz(enu_yaw_deg) @ a_planner
yaw_ENU = wrap(yaw_planner + enu_yaw_deg)
```

四旋翼与 Hook-tip 位置都加平移，速度、加速度及方向向量只旋转。
这里支持保持 z 向上的水平旋转与三维平移。例如将 planner +x 转到局部 North、
将整个轨迹抬高 1 m，导出到另一目录：

```bash
python3 -m quadcopter_hook_onedof.planning.export_hook_tip_reference \
  --enu-yaw-deg 90 --enu-offset 0 0 1 \
  --output-dir /tmp/hook_tip_transformed --plot
```

原有几何函数忽略 `init_pos_load[2]`，将载荷世界根位置 z 设为 0。
因此抬高整条轨迹应使用 `--enu-offset` 的第三项。
导出保持 ENU，未提前转换为 PX4 的 NED。

## 检查结果与后续影响

已验证 CSV 读回与导出数组逐元素一致；6 项自动检查覆盖原规划器数据一致性、
ENU 旋转/平移、非整数分段时刻、保持阶段、CSV/元数据、无仿真依赖及无效参数。

```bash
python3 -m unittest quadcopter_hook_onedof.tests.test_hook_tip_export -v
```

原参考存在阶段边界尖峰：默认完整轨迹最大加速度约 **39.575 m/s²**（4.82 s），
截至规划接触点最大加速度约 **20.923 m/s²**（3.67 s）。
相邻样本最大速度变化约 0.731 m/s；metadata 中保存了各边界与全局的检查量。
这些是原参考的数据特征，导出没有删除或修正。
Hook-tip 多项式的 C2 连续性不能保证重建后四旋翼位置的各阶导数连续，
分段采样取整与全局数值微分也会影响尖峰。

CSV 已完成离线迁移，但这些边界需要在后续轨迹可执行性检查中处理，
不能据此认定已经完成 PX4 轨迹跟踪验证。
此处采用的虚拟绳近似也不等同于真实刚性 1DoF 挂钩的实测运动。
