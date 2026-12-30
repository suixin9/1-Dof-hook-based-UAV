# 1 m 直线挂接的首触姿态

使用 G3 闭合圆环与无扰动 HT-PVA，从静止自然下垂出发。1 m 是初始实际钩尖到圆环目标平面的前向距离。三档使用同形的 0.95 s 平滑加速段，随后进入匀速参考段，计划过平面至少 0.15 s 后接原起吊段。将规划钩尖速度设为 1.050、1.499、1.839 m/s，使首触实际钩尖前向速度分别达到 1.0002、1.5000、2.0004 m/s。物理步长为 0.5 ms，控制周期为 10 ms。

取钩与载荷侧挂接件第一次出现正法向接触力的物理步。三档均按原判据完成起吊并保持 0.10 m 离地高度。2.0 m/s 档在首触时低头约 15.1°，1.5 m/s 档低头约 3.6°，1.0 m/s 档抬头约 2.5°。

[50% 叠图](contact_overlay_50pct.png)左侧使用同一固定侧视相机和世界坐标，右侧平移到共同质心后放大机身。两图均按 1.0、1.5、2.0 m/s 的顺序叠加，三个几何图层各使用 50% 不透明度。单帧 PNG 保留同一相机及画布，背景为透明。 [1.0 m/s](contact_1.0mps.png) · [1.5 m/s](contact_1.5mps.png) · [2.0 m/s](contact_2.0mps.png)

[首触与起吊数据](first_contact.csv) · [首触广义位置](first_contact_poses.npz) · [复现脚本](../../render_closed_ring_speed_keyframes.py)

从项目目录运行，环境需包含 MuJoCo 2.1.5、Pillow 和 Noto Sans CJK。

```bash
MUJOCO_GL=egl PYTHONPATH=.. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /home/sx/hook_env/bin/python tests/render_closed_ring_speed_keyframes.py
```
