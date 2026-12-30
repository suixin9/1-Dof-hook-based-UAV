# 论文仿真图 Figure 3–5

本批图表使用已归档的五次多项式 **COM** 和 **Hook Tip** 工况。代表性场景为 **0.75 m** 接近距离、**1.50 m/s** 名义终端前向速度及圆心目标。曲线和抓取帧均取自既有数据。

| 图号 | 论文图 | 矢量 PDF | 600 dpi PNG |
| --- | --- | --- | --- |
| Figure 3 | Validation of the Dynamic Approximation | [PDF](figure3_dynamic_approximation.pdf) | [PNG](figure3_dynamic_approximation.png) |
| Figure 4 | Comparison of COM and Hook Tip Trajectory Planning | [PDF](figure4_trajectory_planning.pdf) | [PNG](figure4_trajectory_planning.png) |
| Figure 5 | Dynamic Grasping Performance | [PDF](figure5_dynamic_grasping.pdf) | [PNG](figure5_dynamic_grasping.png) |

三张图的 PDF 宽度均为 **180 mm**，嵌入 **Times New Roman**。COM 为橙色，HT 为蓝色，参考轨迹为虚线，目标圆域按 x–z 截线以浅绿色绘制。Figure 5 的曲线、文字和标注为矢量，MuJoCo 帧以 1152×700 px 原像素嵌入。两个挂接特写分别取自 [COM 接触力峰值](frames/COM_contact_detail_1.1245s.png) 和 [HT 接触力峰值](frames/HT_contact_detail_1.1720s.png)。

## 数据口径

- **Figure 3(a–b)** 取 0.75 m HT 的无接触重放，截止到同控制条件下动态试验首次挂钩接触前一个物理步。已逐样本核对两次重放在此之前的状态。等效轴向拉力由实测钩尖加速度计算，刚体轴向力取节间力在杆轴向上的投影，范围为 **13.245–15.287 mN**。等效估计与刚体量的 RMS 差为 **0.223 mN**。Figure 3(c) 用各自名义接近时段的 RMS 和峰值描述 0.75、1.00、1.50、2.00 m 四个距离。
- **Figure 4** 使用无接触重放隔离接近阶段与碰撞效应。姿态轮廓从四帧 HT 实际状态生成。目标平面穿越点使用相邻的 0.5 ms 物理步线性插值。COM 和 HT 的实际穿越径向误差分别为 **4.732 mm** 和 **6.279 mm**，两者均位于目标圆域内。
- **Figure 5** 使用开启接触的 0.5 ms 工况。接近帧统一取 **0.9000 s**，接触帧取首个钩对接触，起吊帧取箱底首次升至 **0.10 m**，运输帧取在继续前向运动时箱底首次升至 **0.45 m**。运输是同一段带载起吊中的前移状态。竖直点线标注名义接近终点 **1.00 s**。0.25 ms 复核值随表提供。

| 0.75 m 代表性工况 | COM | Hook Tip |
| --- | ---: | ---: |
| 接近峰值实际前向加速度 (m/s²) | 2.799 | 2.256 |
| 最大惯性杆倾角绝对值 (°) | 26.22 | 21.32 |
| 穿越目标平面时惯性杆倾角 (°) | −14.99 | −4.37 |
| 目标平面穿越延迟 (ms) | 76.49 | 26.08 |
| 首次接触的实际钩尖前向速度 (m/s) | 2.538 | 2.130 |
| 接触合力峰值 (N) | 5.497 | 2.792 |
| 抓取后被动关节摆角峰值 (°) | 40.09 | 32.55 |
| 任务确认时间 (s) | 2.083 | 2.283 |
| 0.5 ms／0.25 ms 最大穿透 (mm) | 3.324／3.613 | 0.967／0.988 |
| 0.5 ms／0.25 ms 抓取并起吊 | 成功／成功 | 成功／成功 |

表内数字为确定性代表工况结果。Figure 5 当前包含 COM 与 HT 两行，COM-H 行待悬停基线就绪。Figure 6 及正式成功率和任务时长统计待同扰动批量试验完成。重复试验组织可参考用户提供的 Swooper 论文。 [Swooper](https://arxiv.org/abs/2603.05935)

## 论文文字、源数据与复现

[可直接纳入手稿的英文方法段落和图注](manuscript_text.md) · [图表时序 NPZ](figure_source_data.npz) · [代表性单次结果 CSV](representative_case_metrics.csv) · [近似误差 CSV](approximation_by_distance.csv) · [逐帧索引](frame_index.csv) · [源文件和字体校验值](provenance.json)

[绘图脚本](../../plot_manuscript_simulation.py) 从 Phase 2.4 存档读取数据并渲染已保存的位姿。Times New Roman 取已安装的 Microsoft Core Fonts 私有用户目录，必要时可通过 `--font-dir` 指向本机 Times New Roman TrueType 字体。MuJoCo 使用 EGL 后端，绘图过程只重放记录状态，不推进仿真。

```bash
cd /home/sx/quadrotor-hook-1DoF
MUJOCO_GL=egl /home/sx/hook_env/bin/python \
  -m quadcopter_hook_onedof.tests.plot_manuscript_simulation \
  --output quadcopter_hook_onedof/tests/results/manuscript_simulation_figures
```
