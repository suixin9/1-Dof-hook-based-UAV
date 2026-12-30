# 闭合圆环｜1.2、1.3、1.4 m 五组配对试验

每个距离采用与 2 m 复验相同的前 5 组冻结初态，CoM 不悬停与 HT-PVA 各跑一遍，共 30 次。沿用最小闭合圆环、1.10 s 加速到 1.50 m/s、匀速通过平面再接相同起吊段。无新增目标噪声或外力扰动。 [初态](paired_samples.csv) · [协议](protocol.json)

| 名义起始距离 | CoM 起吊成功 | CoM 首穿径向误差 (mm) | HT-PVA 起吊成功 | HT-PVA 首穿径向误差 (mm) |
| ---: | ---: | ---: | ---: | ---: |
| 1.2 m | 5/5 | 0.77–2.95 | 5/5 | 0.45–3.00 |
| 1.3 m | 5/5 | 0.71–6.48 | 5/5 | 2.18–4.43 |
| 1.4 m | 0/5 | 113.24–240.42（碰撞后） | 5/5 | 4.00–5.05 |

CoM 在 1.2 m 先过平面再碰下缘，五次均挂接。1.3 m 的五次先碰上缘，碰前一物理步的钩尖高于圆心 5.22–8.25 mm，仍然挂住。1.4 m 到上缘接触时杆前倾约 15–17°，碰前钩尖已高于圆心 16.88–22.35 mm。五次均未形成持续挂接，载荷没有离地。首穿发生在撞击约 294–411 ms 之后，所以 113–240 mm 是被碰撞改变轨迹后的过平面误差。HT-PVA 在三个距离的首触均位于载荷环下缘，15 次均完成挂接起吊。该结果给出所测 1.3 与 1.4 m 的区别，区间内的精确转换距离尚未测试。

[逐次结果 CSV](comparison.csv) · [原始仿真](raw/) · [参考轨迹](reference/) · [复现脚本](../../run_closed_ring_cruise_trials.py)

~~~bash
PYTHONPATH=.. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /home/sx/hook_env/bin/python \
  tests/run_closed_ring_cruise_trials.py --repeat-distances 1.2 1.3 1.4 \
  --output tests/results/g3_closed_ring_cruise_short_repeat_reproduced
~~~
