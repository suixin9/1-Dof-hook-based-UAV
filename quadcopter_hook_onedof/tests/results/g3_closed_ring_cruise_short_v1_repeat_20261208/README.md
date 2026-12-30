# 闭合圆环｜1.00 m/s 匀速挂接复验

复用上一批 1.2、1.3、1.4 m 的同样五组配对初态，每距离、每方法各五次。闭合圆环、控制器、接触参数、起吊轨迹与判据保持不变。参考加速时长固定为 1.10 s，匀速设定从 1.50 改为 1.00 m/s，计划过平面后继续匀速至少 0.15 s。保留同一加速时长意味着降速也降低了加速度，并改变了到达载荷时的摆动相位。 [协议](protocol.json) · [初态](paired_samples.csv)

| 距离 | CoM 1.50 → 1.00 m/s | HT-PVA 1.50 → 1.00 m/s | 1.00 m/s 的首穿径向误差 CoM / HT-PVA (mm) |
| ---: | ---: | ---: | --- |
| 1.2 m | 5/5 → 0/5 | 5/5 → 5/5 | 44.74–50.29 / 3.57–3.96 |
| 1.3 m | 5/5 → 0/5 | 5/5 → 5/5 | 47.17–51.45 / 2.87–3.75 |
| 1.4 m | 0/5 → 2/5 | 5/5 → 5/5 | 0.50–48.75 / 1.82–3.33 |

1.2 和 1.3 m 的 CoM 在 1.00 m/s 下均先从圆心上方通过，再由机载弯钩胶囊 `drone_hook_3` 撞到圆环上缘，最终没有离地。过平面时杆前倾约 23–25°。1.4 m 则有两次恢复挂接（#3 和 #5），过平面径向误差分别为 3.84 mm 与 0.50 mm，另外三次均未起吊。较低速度没有一致改善 CoM 挂接。HT-PVA 三个距离共 15/15 成功，同时各距离的平均峰值力均下降，分别由 10.75、8.32、6.14 N 降至 3.36、3.90、4.75 N。 [原 1.50 m/s 对照](../g3_closed_ring_cruise_short_repeat_20261208/README.md)

[逐次结果 CSV](comparison.csv) · [原始仿真](raw/) · [参考轨迹](reference/) · [复现脚本](../../run_closed_ring_cruise_trials.py)

~~~bash
PYTHONPATH=.. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /home/sx/hook_env/bin/python \
  tests/run_closed_ring_cruise_trials.py --speed 1 --repeat-distances 1.2 1.3 1.4 \
  --output tests/results/g3_closed_ring_cruise_short_v1_repeat_reproduced
~~~
