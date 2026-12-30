# G3 闭合圆环双圆柱动态挂接

一条 **8.400 s** 的名义仿真。无人机从 `(-2.35, 1.45)` m 出发，绕过两个圆柱后转入圆环法向的 +x 方向。避障段使用手设路径点和分段 Hermite 多项式，航向在进入挂接段前转回 0°。4.800 s 接入正式 HT-PVA 参考的运动段，使用原过平面钩尖参考速度 **1.00 m/s** 和前向加速度 **+0.75 m/s²**。起吊初段沿用原参考，之后接较短的减速抬升段。全过程连续积分，不重置姿态、杆角或杆角速度，中途无悬停。

- 6.0160 s 首次挂接接触，7.2538 s 达到持续离地 0.10 m。计划起吊后 2 s 接触占比 **97.375%**，末 0.5 s 接触占比 **100%**，载荷离地 **28.6–33.0 cm**，满足原正式判据。
- 全部物理步中，无人机、杆、挂钩和载荷与两圆柱的碰撞记录均为零。按各部件投影外包框计算，最小水平净距下界为 **0.127 m**，距第二根柱子的下界为 **0.407 m**。
- 避障段内部及切入 HT-PVA 时，质心参考连续到 snap。正式起吊接缝保持位置、速度、加速度连续，之后接入短起吊段时连续到 jerk。实际推力峰值 **6.86 N**，最大单轴力矩 **0.0712 N·m**。预接触最小实际轴向拉力为 **11.58 mN**，其中局部 HT-PVA 段为 **13.38 mN**。完整检查见 [summary.json](summary.json)。

## 视频与原始帧

[论文单栏图 PDF](keyframes_single_column.pdf) · [600 dpi PNG](keyframes_single_column.png) · [LaTeX 小节](obstacle_grasping_subsection.tex)

单栏图宽 **88 mm**，使用俯角约 **15.1°** 的侧视机位，展示从起点到末张起吊帧 **7.6160 s** 的 13 个转弯、挂接与起吊姿态。灰色棋盘格沿用原起吊序列图，机身、挂钩和载荷采用 **30% 透明度**。两根柱子与轨迹线从单栏图中移除。 [原起吊序列图](../../../paper_raw_figures/animations/ht_side_stroboscopic_10frames_even_spacing.png)

[13 帧叠图](keyframes_overlay.png) · [完整侧视 MP4](obstacle_capture_side.mp4) · [场景截图](scene_side.png) · [固定相机参数](camera.json) · [视频逐帧时间索引](video_frame_times.csv)

视频与 PNG 共用高度 2.35 m、俯角约 22° 的固定侧视相机，无人机和载荷采用深灰色，地面为白底浅灰网格。统一裁掉画面上下的空白网格，输出 1920 × 556 的宽幅画面，视频为 60 fps。第二根柱子位于 `(-0.43, 1.16)` m，在经过时自然遮挡部分挂钩。

叠图保留一层静态背景，按时间顺序直接覆盖 13 帧前景像素。载荷在接触前的初始位置只显示一次，接触后的入选帧显示载荷实际位置。最后一张截在 7.6160 s，载荷质心在上一张左侧约 98 px，对应向左摆动的端点。以下原始关键帧直接取对应物理步渲染，并使用与视频相同的裁切范围，PNG 写出时关闭压缩。

1. [起点](keyframes/01_start.png)
2. [绕过第一个圆柱](keyframes/02_bypass_cylinder_1.png)
3. [两柱之间](keyframes/03_between_cylinders.png)
4. [转弯](keyframes/04_turn.png)
5. [绕过第二个圆柱](keyframes/05_bypass_cylinder_2.png)
6. [调整航向](keyframes/06_heading_alignment.png)
7. [进入平面挂接段](keyframes/07_aligned_entry.png)
8. [接近加速](keyframes/08_approach_acceleration.png)
9. [动态接近](keyframes/09_dynamic_approach.png)
10. [首次挂接接触](keyframes/10_first_hook_contact.png)
11. [挂接后推进](keyframes/11_hook_engaged.png)
12. [载荷抬离 0.10 m](keyframes/12_load_lift_100mm.png)
13. [回摆前的起吊画面](keyframes/13_lift_before_swing_back.png)

[关键帧与物理步索引](keyframes.csv) · [实际质心、钩尖、载荷质心轨迹](actual_trajectory.csv) · [物理步状态](rollout.npz) · [质心与航向参考](reference.npz)

## 复现

从项目目录运行 [实验脚本](../../run_closed_ring_obstacles.py)。[新 MJCF](../../../assets/g3_closed_ring_obstacles.xml)直接包含原 G3 正式模型。渲染环境需要 FFmpeg 或 `imageio-ffmpeg`，也可用 `--ffmpeg` 指定本机的可执行文件。

```bash
MUJOCO_GL=egl PYTHONPATH=.. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /home/sx/hook_env/bin/python tests/run_closed_ring_obstacles.py \
  --output tests/results/g3_closed_ring_obstacles_reproduced
```

已有仿真存档时，可直接复现[论文单栏图](../../render_closed_ring_column_figure.py)。

```bash
MUJOCO_GL=egl PYTHONPATH=.. /home/sx/hook_env/bin/python tests/render_closed_ring_column_figure.py
```
