# 闭合圆环｜1.5 m 与 2.5 m 五组配对试验

每个距离采用与 2 m 复验相同的前 5 组冻结初态，两种方法各跑一次，共 20 条记录。沿用最小闭合圆环（内径 20 mm，有效钩尖圆域半径 5 mm）、1.10 s 加速到 1.50 m/s、匀速越过目标再接起吊的设置。无新增定位噪声或外力扰动。 [初态](paired_samples.csv) · [协议](protocol.json)

| 名义起始距离 | 方法 | 挂接并起吊 | 首次过平面径向误差 (mm) | 过平面杆倾角 (deg) |
| ---: | --- | ---: | ---: | ---: |
| 1.5 m | CoM 不悬停 | 0/5 | 35.42–41.86 | +20.93 至 +22.72 |
| 1.5 m | HT-PVA | 5/5 | 0.22–5.15 | −10.30 至 −1.21 |
| 2.5 m | CoM 不悬停 | 0/5 | 45.60–49.10 | −30.39 至 −29.45 |
| 2.5 m | HT-PVA | 5/5 | 0.02–1.62 | +2.19 至 +3.87 |

惯性杆角向前倾为正。CoM 在 **1.5 m** 时从圆心上方约 35–42 mm 过平面，随后五次都撞到环上缘，峰值力 25.60–32.43 N，载荷均未离地。**2.5 m** 时杆已后倾约 30°，但竖直投影仍然缩短，钩尖从圆心上方约 46–49 mm 直接掠过，五次均未接触。两组的质心过平面时都比参考略低，钩尖抬高与杆及弯钩摆动相符。

HT-PVA 在 **1.5 m** 的五次首穿均发生于首次接触之后，两次首穿略超 5 mm 有效半径（5.11 和 5.15 mm），仍然持续挂接并完成起吊。**2.5 m** 的五次均先在圆域内首穿，再接触并完成起吊。

[逐次数据](comparison.csv) · [原始仿真](raw/) · [参考轨迹](reference/) · [复现脚本](../../run_closed_ring_cruise_trials.py)

~~~bash
PYTHONPATH=.. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /home/sx/hook_env/bin/python \
  tests/run_closed_ring_cruise_trials.py --repeat-distances 1.5 2.5 \
  --output tests/results/g3_closed_ring_cruise_intermediate_repeat_reproduced
~~~
