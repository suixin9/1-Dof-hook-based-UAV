# G3 开口挂钩转弯挂接

沿用闭合圆环版本的转弯路径、HT-PVA 参考和控制器，将载荷侧圆环换回原 G3 开口挂钩后重新运行。首次挂接接触发生在 **6.0235 s**，载荷在 **7.2374 s** 达到持续离地 **0.10 m**，末 0.5 s 接触占比为 **100%**。仿真按原场景验证，两根圆柱的碰撞记录为零。 [闭合圆环版本](../g3_closed_ring_obstacles_20261213/README.md) · [本次结果](summary.json)

单栏图沿用原机位和灰色棋盘格。13 帧以 **20% 透明度**叠加，图中只呈现转弯、挂接与起吊。 [单栏 PDF](keyframes_single_column.pdf) · [600 dpi PNG](keyframes_single_column.png) · [关键帧索引](keyframes.csv) · [侧视回放](obstacle_capture_side.mp4)

从项目目录运行以下命令可重现。视频编码需安装 FFmpeg 或使用 `--ffmpeg` 指定可执行文件。

```bash
MUJOCO_GL=egl PYTHONPATH=.. /home/sx/hook_env/bin/python \
  tests/run_closed_ring_obstacles.py --open-hook --output tests/results/g3_open_hook_turn_reproduced
MUJOCO_GL=egl PYTHONPATH=.. /home/sx/hook_env/bin/python \
  tests/render_closed_ring_column_figure.py --archive tests/results/g3_open_hook_turn_reproduced
```
