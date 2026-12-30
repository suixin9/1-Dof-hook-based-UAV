# 1 m 直线挂接的 1、2、3 m/s 首触姿态

沿用 [上次的 G3 闭合圆环和 HT-PVA 设置](../g3_closed_ring_speed_keyframes_20261213/README.md)，从静止自然下垂出发，初始实际钩尖到目标平面距离为 1 m。使用同形的 0.95 s 平滑加速段，按首触的实际钩尖前向速度校准。物理步长 0.5 ms，控制周期 10 ms。3 m/s 档的参考在加速段内过平面，其余两档在参考匀速段过平面。

| 首触钩尖前向速度 (m/s) | 首触机身质心前向速度 (m/s) | 首触俯仰 | 持续离地 0.10 m 的时刻 (s) |
| ---: | ---: | --- | ---: |
| 1.0002 | 1.095 | 抬头 2.54° | 2.565 |
| 2.0004 | 1.800 | 低头 15.07° | 2.146 |
| 3.0000 | 1.957 | 低头 23.27° | 1.982 |

三档均通过起吊判据。叠图左侧保留实际相对位置，右侧将质心对齐后放大机身。每帧使用 50% 不透明度。 [叠图](contact_overlay_50pct.png) · [数据 CSV](first_contact.csv) · [原始关键帧位姿](first_contact_poses.npz)

```bash
MUJOCO_GL=egl PYTHONPATH=.. OPENBLAS_NUM_THREADS=1 /home/sx/hook_env/bin/python \
  tests/render_closed_ring_speed_keyframes.py --speed-set 1-2-3
```
