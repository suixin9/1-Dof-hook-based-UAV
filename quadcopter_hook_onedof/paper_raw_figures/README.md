# 论文仿真曲线与动画原始导出

数据来自已保存的 Phase 2.4 实验，代表工况为 0.75 m 接近距离和 1.50 m/s 名义终端速度。COM 和 Hook Tip 分别对应存档中的 COM 与 HT-PVA。曲线脚本使用 Matplotlib 默认设置，每张图为独立的 6.4 × 4.8 英寸图，PNG 为默认 640 × 480。曲线使用存档时序或直接计算的派生量，未作平滑或拟合。动画使用逐帧保存的位姿更新模型的渲染坐标，没有推进仿真。

## 曲线与数据

| 图 | PDF | PNG | CSV |
| --- | --- | --- | --- |
| 01 轴向拉力 | [PDF](dynamic_approximation/01_axial_tension.pdf) | [PNG](dynamic_approximation/01_axial_tension.png) | [CSV](raw_data/01_axial_tension.csv) |
| 02 杆端与钩尖加速度 | [PDF](dynamic_approximation/02_acceleration_comparison.pdf) | [PNG](dynamic_approximation/02_acceleration_comparison.png) | [CSV](raw_data/02_acceleration_comparison.csv) |
| 03 加速度近似误差 | [PDF](dynamic_approximation/03_approximation_error.pdf) | [PNG](dynamic_approximation/03_approximation_error.png) | [CSV](raw_data/03_approximation_error.csv) |
| 04 x-z 轨迹 | [PDF](trajectory_planning/04_spatial_trajectory.pdf) | [PNG](trajectory_planning/04_spatial_trajectory.png) | [CSV](raw_data/04_spatial_trajectory.csv) |
| 05 前向加速度 | [PDF](trajectory_planning/05_forward_acceleration.pdf) | [PNG](trajectory_planning/05_forward_acceleration.png) | [CSV](raw_data/05_forward_acceleration.csv) |
| 06 惯性杆倾角 β | [PDF](trajectory_planning/06_rod_inclination.pdf) | [PNG](trajectory_planning/06_rod_inclination.png) | [CSV](raw_data/06_rod_inclination.csv) |
| 07 HT 钩尖三维跟踪误差 | [PDF](trajectory_planning/07_hook_tip_tracking.pdf) | [PNG](trajectory_planning/07_hook_tip_tracking.png) | [CSV](raw_data/07_hook_tip_tracking.csv) |
| 08 质心与钩尖前向速度 | [PDF](dynamic_grasping/08_forward_velocity.pdf) | [PNG](dynamic_grasping/08_forward_velocity.png) | [CSV](raw_data/08_forward_velocity.csv) |
| 09 载荷箱底离地高度 | [PDF](dynamic_grasping/09_payload_height.pdf) | [PNG](dynamic_grasping/09_payload_height.png) | [CSV](raw_data/09_payload_height.csv) |
| 10 载荷接触合力 | [PDF](dynamic_grasping/10_contact_force.pdf) | [PNG](dynamic_grasping/10_contact_force.png) | [CSV](raw_data/10_contact_force.csv) |
| 11 被动关节角 α | [PDF](dynamic_grasping/11_passive_joint_angle.pdf) | [PNG](dynamic_grasping/11_passive_joint_angle.png) | [CSV](raw_data/11_passive_joint_angle.csv) |

图 01–02 取 0.75 m HT 在首次钩对接触（1.037 s）之前的物理步，逐样本核对了无接触与接触存档在这段时间内的状态一致性。估计拉力由实测钩尖加速度按 $m_E\lVert a_H+ge_z\rVert_2$ 计算。图 03 直接使用 Phase 2.4 无接触汇总的四个距离。图 04–07 使用无接触轨迹。HT 期望钩尖在 1.00 s 结束，因此图 04 的 CSV 在之后将相关列留空，图 07 仅用实际与参考时间完全重合的样本。

图 08、09、11 使用 0.5 ms 实验的全程 0–4.00 s。图 10 对两种方法使用同一个 0.95–2.70 s 窗口，包含各次接触开始的冲击及随后起吊阶段的脉冲。CSV 保留每个展示物理步上的合力模。 [Phase 2.4 来源与工况](../tests/results/phase24_maneuver_20261206/README.md)

## HT 回放动画

- [固定侧视角 MP4](animations/ht_side_view.mp4)
- [跟随构型中心的斜侧视角 MP4](animations/ht_perspective_view.mp4)
- [两视角共用的帧时间映射 CSV](raw_data/animation_frame_times.csv)
- 侧视十帧叠图。[原图](animations/ht_side_stroboscopic_10frames_even_spacing.png) · [带轨迹 PNG](animations/ht_side_stroboscopic_10frames_even_spacing_with_tracks.png) · [带轨迹 PDF](animations/ht_side_stroboscopic_10frames_even_spacing_with_tracks.pdf)

两个视频均为 **1920×1080、60 fps**，使用 0–4.000 s 的完整 HT 已保存状态。每个播放时刻选择最近的已保存物理步，CSV 记录索引及实际仿真时间。末帧显示 4.000 s 的状态并占一个帧间隔，两文件均为 241 帧。固定侧视角按整个任务的几何范围取景。斜侧视角保持斜向和距离固定，取景中心随保存的机载系统与载荷位置平移。白色背景、深浅灰交替的格子地面和黑色部件通过渲染属性设置，目标圆域及辅助标记均隐藏。

带轨迹的叠图以原十帧图为底图。蓝线为仿真实测无人机质心，橙线为仿真实测钩尖。两条曲线采用原固定侧视相机投影，覆盖 0–4.000 s，在单栏 PDF 中保留为矢量。可运行 [轨迹叠加脚本](render_stroboscopic_tracks.py)复现。

钩尖规划试图采用同一固定侧视机位，裁切放大任务区域，底图为仿真首帧的空中初态。橙色虚线在 0–1 s 直接使用 HT-PVA 钩尖参考，1–4 s 由存档的质心起吊参考加上挂接终点的名义钩尖相对偏移获得。 [规划图 PNG](animations/ht_planned_hook_tip_side_closeup.png) · [规划图 PDF](animations/ht_planned_hook_tip_side_closeup.pdf) · [绘制脚本](render_planned_hook_tip.py)

## 复现

从项目的 `quadcopter_hook_onedof` 目录运行 [曲线脚本](plot_raw_figures.py) 和 [回放脚本](render_animations.py)。脚本默认读取同一工作区的 Phase 2.4 数据，并写入本目录。视频编码支持 PATH 中的 FFmpeg、显式指定 `--ffmpeg` 或 Python 环境中的 `imageio-ffmpeg`。

```bash
cd /home/sx/quadrotor-hook-1DoF/quadcopter_hook_onedof
/home/sx/hook_env/bin/python paper_raw_figures/plot_raw_figures.py
MUJOCO_GL=egl /home/sx/hook_env/bin/python paper_raw_figures/render_animations.py \
  --ffmpeg /tmp/quad_paper_video/imageio_ffmpeg/binaries/ffmpeg-linux64-v4.2.2
```
