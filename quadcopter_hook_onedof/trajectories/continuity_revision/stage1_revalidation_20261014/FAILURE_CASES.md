# 所有失败案例的逐试验分析

每例只列已观察到的失败条件，不能将单个条件当作已经识别的唯一因果。完整实际首次接触前/后状态见对应 JSON；完整物理时序见 NPZ。主对照与两个独立诊断以 method 分列。

## v1_r00_legacy

- 方法 `legacy`，目标速度 1 m/s，repeat=0，seed=20260714，结果 `transient_escape`。
- 首次实际接触 5.008000 s；相对规划时刻 0.008000 s。观察窗起点 5.008000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0450，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.057 s，最长保持 0.057 s。
- 碰撞前相对法向/切向速度 0.80653/-0.00586 m/s；alpha=-0.02669 rad，alpha_dot=-3.28954 rad/s。
- 接触后摆角峰值 0.54802 rad，在 t−t_c=0.3490 s；位置 RMS=0.11910 m，饱和标记=True。
- [完整状态 JSON](trials/v1_r00_legacy.json) · [完整时序 NPZ](trials/v1_r00_legacy.npz) · [诊断 PNG](failure_figures/v1_r00_legacy.png) · [PDF](failure_figures/v1_r00_legacy.pdf)

## v1_r00_c5_continuous

- 方法 `c5_continuous`，目标速度 1 m/s，repeat=0，seed=20260714，结果 `transient_escape`。
- 首次实际接触 5.008000 s；相对规划时刻 0.008000 s。观察窗起点 5.008000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0385，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.057 s，最长保持 0.057 s。
- 碰撞前相对法向/切向速度 0.83775/-0.00562 m/s；alpha=0.00061 rad，alpha_dot=0.00014 rad/s。
- 接触后摆角峰值 0.80431 rad，在 t−t_c=1.1420 s；位置 RMS=0.12002 m，饱和标记=False。
- [完整状态 JSON](trials/v1_r00_c5_continuous.json) · [完整时序 NPZ](trials/v1_r00_c5_continuous.npz) · [诊断 PNG](failure_figures/v1_r00_c5_continuous.png) · [PDF](failure_figures/v1_r00_c5_continuous.pdf)

## v1_r01_legacy

- 方法 `legacy`，目标速度 1 m/s，repeat=1，seed=20260714，结果 `transient_escape`。
- 首次实际接触 5.002000 s；相对规划时刻 0.002000 s。观察窗起点 5.002000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0370，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.058 s，最长保持 0.058 s。
- 碰撞前相对法向/切向速度 0.74771/-0.00016 m/s；alpha=-0.02320 rad，alpha_dot=-1.89183 rad/s。
- 接触后摆角峰值 0.60323 rad，在 t−t_c=0.3570 s；位置 RMS=0.11935 m，饱和标记=True。
- [完整状态 JSON](trials/v1_r01_legacy.json) · [完整时序 NPZ](trials/v1_r01_legacy.npz) · [诊断 PNG](failure_figures/v1_r01_legacy.png) · [PDF](failure_figures/v1_r01_legacy.pdf)

## v1_r01_c5_continuous

- 方法 `c5_continuous`，目标速度 1 m/s，repeat=1，seed=20260714，结果 `transient_escape`。
- 首次实际接触 5.001000 s；相对规划时刻 0.001000 s。观察窗起点 5.001000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0355，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.059 s，最长保持 0.059 s。
- 碰撞前相对法向/切向速度 0.75701/0.00003 m/s；alpha=-0.01594 rad，alpha_dot=0.17081 rad/s。
- 接触后摆角峰值 0.79961 rad，在 t−t_c=1.1480 s；位置 RMS=0.12021 m，饱和标记=False。
- [完整状态 JSON](trials/v1_r01_c5_continuous.json) · [完整时序 NPZ](trials/v1_r01_c5_continuous.npz) · [诊断 PNG](failure_figures/v1_r01_c5_continuous.png) · [PDF](failure_figures/v1_r01_c5_continuous.pdf)

## v1_r02_legacy

- 方法 `legacy`，目标速度 1 m/s，repeat=2，seed=20260714，结果 `transient_escape`。
- 首次实际接触 5.000000 s；相对规划时刻 0.000000 s。观察窗起点 5.000000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0365，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.059 s，最长保持 0.059 s。
- 碰撞前相对法向/切向速度 0.80896/-0.00051 m/s；alpha=-0.02242 rad，alpha_dot=-1.57741 rad/s。
- 接触后摆角峰值 0.61907 rad，在 t−t_c=0.3600 s；位置 RMS=0.11935 m，饱和标记=True。
- [完整状态 JSON](trials/v1_r02_legacy.json) · [完整时序 NPZ](trials/v1_r02_legacy.npz) · [诊断 PNG](failure_figures/v1_r02_legacy.png) · [PDF](failure_figures/v1_r02_legacy.pdf)

## v1_r02_c5_continuous

- 方法 `c5_continuous`，目标速度 1 m/s，repeat=2，seed=20260714，结果 `transient_escape`。
- 首次实际接触 5.000000 s；相对规划时刻 0.000000 s。观察窗起点 5.000000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0375，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.061 s，最长保持 0.061 s。
- 碰撞前相对法向/切向速度 0.78610/-0.00035 m/s；alpha=-0.01910 rad，alpha_dot=0.07379 rad/s。
- 接触后摆角峰值 0.81454 rad，在 t−t_c=1.1490 s；位置 RMS=0.12017 m，饱和标记=False。
- [完整状态 JSON](trials/v1_r02_c5_continuous.json) · [完整时序 NPZ](trials/v1_r02_c5_continuous.npz) · [诊断 PNG](failure_figures/v1_r02_c5_continuous.png) · [PDF](failure_figures/v1_r02_c5_continuous.pdf)

## v1_r03_legacy

- 方法 `legacy`，目标速度 1 m/s，repeat=3，seed=20260714，结果 `transient_escape`。
- 首次实际接触 4.999000 s；相对规划时刻 -0.001000 s。观察窗起点 4.999000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0375，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.060 s，最长保持 0.060 s。
- 碰撞前相对法向/切向速度 0.77171/-0.00021 m/s；alpha=-0.02410 rad，alpha_dot=-1.32047 rad/s。
- 接触后摆角峰值 0.61433 rad，在 t−t_c=0.3610 s；位置 RMS=0.11934 m，饱和标记=True。
- [完整状态 JSON](trials/v1_r03_legacy.json) · [完整时序 NPZ](trials/v1_r03_legacy.npz) · [诊断 PNG](failure_figures/v1_r03_legacy.png) · [PDF](failure_figures/v1_r03_legacy.pdf)

## v1_r03_c5_continuous

- 方法 `c5_continuous`，目标速度 1 m/s，repeat=3，seed=20260714，结果 `transient_escape`。
- 首次实际接触 4.998000 s；相对规划时刻 -0.002000 s。观察窗起点 4.998000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0370，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.061 s，最长保持 0.061 s。
- 碰撞前相对法向/切向速度 0.76282/0.00005 m/s；alpha=-0.02371 rad，alpha_dot=0.12091 rad/s。
- 接触后摆角峰值 0.80816 rad，在 t−t_c=1.1510 s；位置 RMS=0.12019 m，饱和标记=False。
- [完整状态 JSON](trials/v1_r03_c5_continuous.json) · [完整时序 NPZ](trials/v1_r03_c5_continuous.npz) · [诊断 PNG](failure_figures/v1_r03_c5_continuous.png) · [PDF](failure_figures/v1_r03_c5_continuous.pdf)

## v1_r04_legacy

- 方法 `legacy`，目标速度 1 m/s，repeat=4，seed=20260714，结果 `transient_escape`。
- 首次实际接触 5.003000 s；相对规划时刻 0.003000 s。观察窗起点 5.003000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0400，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.059 s，最长保持 0.059 s。
- 碰撞前相对法向/切向速度 0.78890/-0.00145 m/s；alpha=-0.02350 rad，alpha_dot=-2.20469 rad/s。
- 接触后摆角峰值 0.59264 rad，在 t−t_c=0.3560 s；位置 RMS=0.11927 m，饱和标记=True。
- [完整状态 JSON](trials/v1_r04_legacy.json) · [完整时序 NPZ](trials/v1_r04_legacy.npz) · [诊断 PNG](failure_figures/v1_r04_legacy.png) · [PDF](failure_figures/v1_r04_legacy.pdf)

## v1_r04_c5_continuous

- 方法 `c5_continuous`，目标速度 1 m/s，repeat=4，seed=20260714，结果 `transient_escape`。
- 首次实际接触 5.002000 s；相对规划时刻 0.002000 s。观察窗起点 5.002000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0365，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.059 s，最长保持 0.059 s。
- 碰撞前相对法向/切向速度 0.81100/-0.00051 m/s；alpha=-0.01327 rad，alpha_dot=0.06145 rad/s。
- 接触后摆角峰值 0.81127 rad，在 t−t_c=1.1470 s；位置 RMS=0.12015 m，饱和标记=False。
- [完整状态 JSON](trials/v1_r04_c5_continuous.json) · [完整时序 NPZ](trials/v1_r04_c5_continuous.npz) · [诊断 PNG](failure_figures/v1_r04_c5_continuous.png) · [PDF](failure_figures/v1_r04_c5_continuous.pdf)

## v1_r05_legacy

- 方法 `legacy`，目标速度 1 m/s，repeat=5，seed=20260714，结果 `transient_escape`。
- 首次实际接触 5.009000 s；相对规划时刻 0.009000 s。观察窗起点 5.009000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0450，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.057 s，最长保持 0.057 s。
- 碰撞前相对法向/切向速度 0.81726/-0.00668 m/s；alpha=-0.02758 rad，alpha_dot=-3.51029 rad/s。
- 接触后摆角峰值 0.54191 rad，在 t−t_c=0.3470 s；位置 RMS=0.11919 m，饱和标记=True。
- [完整状态 JSON](trials/v1_r05_legacy.json) · [完整时序 NPZ](trials/v1_r05_legacy.npz) · [诊断 PNG](failure_figures/v1_r05_legacy.png) · [PDF](failure_figures/v1_r05_legacy.pdf)

## v1_r05_c5_continuous

- 方法 `c5_continuous`，目标速度 1 m/s，repeat=5，seed=20260714，结果 `transient_escape`。
- 首次实际接触 5.010000 s；相对规划时刻 0.010000 s。观察窗起点 5.010000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0450，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.058 s，最长保持 0.058 s。
- 碰撞前相对法向/切向速度 0.82323/-0.00721 m/s；alpha=0.00370 rad，alpha_dot=-0.01772 rad/s。
- 接触后摆角峰值 0.75927 rad，在 t−t_c=1.1410 s；位置 RMS=0.12001 m，饱和标记=False。
- [完整状态 JSON](trials/v1_r05_c5_continuous.json) · [完整时序 NPZ](trials/v1_r05_c5_continuous.npz) · [诊断 PNG](failure_figures/v1_r05_c5_continuous.png) · [PDF](failure_figures/v1_r05_c5_continuous.pdf)

## v1_r06_legacy

- 方法 `legacy`，目标速度 1 m/s，repeat=6，seed=20260714，结果 `transient_escape`。
- 首次实际接触 5.003000 s；相对规划时刻 0.003000 s。观察窗起点 5.003000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0395，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.059 s，最长保持 0.059 s。
- 碰撞前相对法向/切向速度 0.83387/-0.00165 m/s；alpha=-0.02243 rad，alpha_dot=-2.27086 rad/s。
- 接触后摆角峰值 0.60130 rad，在 t−t_c=0.3570 s；位置 RMS=0.11925 m，饱和标记=True。
- [完整状态 JSON](trials/v1_r06_legacy.json) · [完整时序 NPZ](trials/v1_r06_legacy.npz) · [诊断 PNG](failure_figures/v1_r06_legacy.png) · [PDF](failure_figures/v1_r06_legacy.pdf)

## v1_r06_c5_continuous

- 方法 `c5_continuous`，目标速度 1 m/s，repeat=6，seed=20260714，结果 `transient_escape`。
- 首次实际接触 5.004000 s；相对规划时刻 0.004000 s。观察窗起点 5.004000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0395，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.060 s，最长保持 0.060 s。
- 碰撞前相对法向/切向速度 0.82813/-0.00241 m/s；alpha=-0.00960 rad，alpha_dot=-0.00555 rad/s。
- 接触后摆角峰值 0.79450 rad，在 t−t_c=1.1460 s；位置 RMS=0.12006 m，饱和标记=False。
- [完整状态 JSON](trials/v1_r06_c5_continuous.json) · [完整时序 NPZ](trials/v1_r06_c5_continuous.npz) · [诊断 PNG](failure_figures/v1_r06_c5_continuous.png) · [PDF](failure_figures/v1_r06_c5_continuous.pdf)

## v1_r07_legacy

- 方法 `legacy`，目标速度 1 m/s，repeat=7，seed=20260714，结果 `transient_escape`。
- 首次实际接触 5.009000 s；相对规划时刻 0.009000 s。观察窗起点 5.009000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0445，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.057 s，最长保持 0.057 s。
- 碰撞前相对法向/切向速度 0.85312/-0.00664 m/s；alpha=-0.02677 rad，alpha_dot=-3.56419 rad/s。
- 接触后摆角峰值 0.55244 rad，在 t−t_c=0.3480 s；位置 RMS=0.11919 m，饱和标记=True。
- [完整状态 JSON](trials/v1_r07_legacy.json) · [完整时序 NPZ](trials/v1_r07_legacy.npz) · [诊断 PNG](failure_figures/v1_r07_legacy.png) · [PDF](failure_figures/v1_r07_legacy.pdf)

## v1_r07_c5_continuous

- 方法 `c5_continuous`，目标速度 1 m/s，repeat=7，seed=20260714，结果 `transient_escape`。
- 首次实际接触 5.010000 s；相对规划时刻 0.010000 s。观察窗起点 5.010000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0435，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.057 s，最长保持 0.057 s。
- 碰撞前相对法向/切向速度 0.85873/-0.00715 m/s；alpha=0.00450 rad，alpha_dot=-0.07145 rad/s。
- 接触后摆角峰值 0.76717 rad，在 t−t_c=1.1410 s；位置 RMS=0.12001 m，饱和标记=False。
- [完整状态 JSON](trials/v1_r07_c5_continuous.json) · [完整时序 NPZ](trials/v1_r07_c5_continuous.npz) · [诊断 PNG](failure_figures/v1_r07_c5_continuous.png) · [PDF](failure_figures/v1_r07_c5_continuous.pdf)

## v1_r08_legacy

- 方法 `legacy`，目标速度 1 m/s，repeat=8，seed=20260714，结果 `transient_escape`。
- 首次实际接触 5.009000 s；相对规划时刻 0.009000 s。观察窗起点 5.009000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0415，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.056 s，最长保持 0.056 s。
- 碰撞前相对法向/切向速度 0.87136/-0.00660 m/s；alpha=-0.02600 rad，alpha_dot=-3.58094 rad/s。
- 接触后摆角峰值 0.57050 rad，在 t−t_c=0.3490 s；位置 RMS=0.11915 m，饱和标记=True。
- [完整状态 JSON](trials/v1_r08_legacy.json) · [完整时序 NPZ](trials/v1_r08_legacy.npz) · [诊断 PNG](failure_figures/v1_r08_legacy.png) · [PDF](failure_figures/v1_r08_legacy.pdf)

## v1_r08_c5_continuous

- 方法 `c5_continuous`，目标速度 1 m/s，repeat=8，seed=20260714，结果 `transient_escape`。
- 首次实际接触 5.011000 s；相对规划时刻 0.011000 s。观察窗起点 5.011000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0465，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.057 s，最长保持 0.057 s。
- 碰撞前相对法向/切向速度 0.85780/-0.00789 m/s；alpha=0.00632 rad，alpha_dot=-0.08739 rad/s。
- 接触后摆角峰值 0.74875 rad，在 t−t_c=1.1400 s；位置 RMS=0.11988 m，饱和标记=False。
- [完整状态 JSON](trials/v1_r08_c5_continuous.json) · [完整时序 NPZ](trials/v1_r08_c5_continuous.npz) · [诊断 PNG](failure_figures/v1_r08_c5_continuous.png) · [PDF](failure_figures/v1_r08_c5_continuous.pdf)

## v1_r09_legacy

- 方法 `legacy`，目标速度 1 m/s，repeat=9，seed=20260714，结果 `transient_escape`。
- 首次实际接触 4.998000 s；相对规划时刻 -0.002000 s。观察窗起点 4.998000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0340，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.058 s，最长保持 0.058 s。
- 碰撞前相对法向/切向速度 0.76074/0.00021 m/s；alpha=-0.02329 rad，alpha_dot=-1.04165 rad/s。
- 接触后摆角峰值 0.62004 rad，在 t−t_c=0.3610 s；位置 RMS=0.11946 m，饱和标记=True。
- [完整状态 JSON](trials/v1_r09_legacy.json) · [完整时序 NPZ](trials/v1_r09_legacy.npz) · [诊断 PNG](failure_figures/v1_r09_legacy.png) · [PDF](failure_figures/v1_r09_legacy.pdf)

## v1_r09_c5_continuous

- 方法 `c5_continuous`，目标速度 1 m/s，repeat=9，seed=20260714，结果 `transient_escape`。
- 首次实际接触 4.998000 s；相对规划时刻 -0.002000 s。观察窗起点 4.998000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0360，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.060 s，最长保持 0.060 s。
- 碰撞前相对法向/切向速度 0.73218/0.00055 m/s；alpha=-0.02351 rad，alpha_dot=0.19905 rad/s。
- 接触后摆角峰值 0.80512 rad，在 t−t_c=1.1510 s；位置 RMS=0.12025 m，饱和标记=False。
- [完整状态 JSON](trials/v1_r09_c5_continuous.json) · [完整时序 NPZ](trials/v1_r09_c5_continuous.npz) · [诊断 PNG](failure_figures/v1_r09_c5_continuous.png) · [PDF](failure_figures/v1_r09_c5_continuous.pdf)

## v1_r10_legacy

- 方法 `legacy`，目标速度 1 m/s，repeat=10，seed=20260714，结果 `transient_escape`。
- 首次实际接触 5.009000 s；相对规划时刻 0.009000 s。观察窗起点 5.009000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0460，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.057 s，最长保持 0.057 s。
- 碰撞前相对法向/切向速度 0.81996/-0.00668 m/s；alpha=-0.02777 rad，alpha_dot=-3.52338 rad/s。
- 接触后摆角峰值 0.54064 rad，在 t−t_c=0.3480 s；位置 RMS=0.11907 m，饱和标记=True。
- [完整状态 JSON](trials/v1_r10_legacy.json) · [完整时序 NPZ](trials/v1_r10_legacy.npz) · [诊断 PNG](failure_figures/v1_r10_legacy.png) · [PDF](failure_figures/v1_r10_legacy.pdf)

## v1_r10_c5_continuous

- 方法 `c5_continuous`，目标速度 1 m/s，repeat=10，seed=20260714，结果 `transient_escape`。
- 首次实际接触 5.010000 s；相对规划时刻 0.010000 s。观察窗起点 5.010000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0440，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.057 s，最长保持 0.057 s。
- 碰撞前相对法向/切向速度 0.83389/-0.00719 m/s；alpha=0.00402 rad，alpha_dot=-0.03110 rad/s。
- 接触后摆角峰值 0.76978 rad，在 t−t_c=1.1410 s；位置 RMS=0.11990 m，饱和标记=False。
- [完整状态 JSON](trials/v1_r10_c5_continuous.json) · [完整时序 NPZ](trials/v1_r10_c5_continuous.npz) · [诊断 PNG](failure_figures/v1_r10_c5_continuous.png) · [PDF](failure_figures/v1_r10_c5_continuous.pdf)

## v1_r11_legacy

- 方法 `legacy`，目标速度 1 m/s，repeat=11，seed=20260714，结果 `transient_escape`。
- 首次实际接触 5.010000 s；相对规划时刻 0.010000 s。观察窗起点 5.010000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0440，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.056 s，最长保持 0.056 s。
- 碰撞前相对法向/切向速度 0.81174/-0.00752 m/s；alpha=-0.02859 rad，alpha_dot=-3.69248 rad/s。
- 接触后摆角峰值 0.55350 rad，在 t−t_c=0.3470 s；位置 RMS=0.11914 m，饱和标记=True。
- [完整状态 JSON](trials/v1_r11_legacy.json) · [完整时序 NPZ](trials/v1_r11_legacy.npz) · [诊断 PNG](failure_figures/v1_r11_legacy.png) · [PDF](failure_figures/v1_r11_legacy.pdf)

## v1_r11_c5_continuous

- 方法 `c5_continuous`，目标速度 1 m/s，repeat=11，seed=20260714，结果 `transient_escape`。
- 首次实际接触 5.010000 s；相对规划时刻 0.010000 s。观察窗起点 5.010000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0395，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.056 s，最长保持 0.056 s。
- 碰撞前相对法向/切向速度 0.82915/-0.00721 m/s；alpha=0.00495 rad，alpha_dot=0.00788 rad/s。
- 接触后摆角峰值 0.79154 rad，在 t−t_c=1.1400 s；位置 RMS=0.12002 m，饱和标记=False。
- [完整状态 JSON](trials/v1_r11_c5_continuous.json) · [完整时序 NPZ](trials/v1_r11_c5_continuous.npz) · [诊断 PNG](failure_figures/v1_r11_c5_continuous.png) · [PDF](failure_figures/v1_r11_c5_continuous.pdf)

## v1_r12_legacy

- 方法 `legacy`，目标速度 1 m/s，repeat=12，seed=20260714，结果 `transient_escape`。
- 首次实际接触 5.000000 s；相对规划时刻 0.000000 s。观察窗起点 5.000000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0365，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.059 s，最长保持 0.059 s。
- 碰撞前相对法向/切向速度 0.73054/0.00018 m/s；alpha=-0.02381 rad，alpha_dot=-1.44140 rad/s。
- 接触后摆角峰值 0.62225 rad，在 t−t_c=0.3610 s；位置 RMS=0.11937 m，饱和标记=True。
- [完整状态 JSON](trials/v1_r12_legacy.json) · [完整时序 NPZ](trials/v1_r12_legacy.npz) · [诊断 PNG](failure_figures/v1_r12_legacy.png) · [PDF](failure_figures/v1_r12_legacy.pdf)

## v1_r12_c5_continuous

- 方法 `c5_continuous`，目标速度 1 m/s，repeat=12，seed=20260714，结果 `transient_escape`。
- 首次实际接触 4.999000 s；相对规划时刻 -0.001000 s。观察窗起点 4.999000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0360，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.060 s，最长保持 0.060 s。
- 碰撞前相对法向/切向速度 0.73359/0.00048 m/s；alpha=-0.02084 rad，alpha_dot=0.21070 rad/s。
- 接触后摆角峰值 0.81640 rad，在 t−t_c=1.1500 s；位置 RMS=0.12021 m，饱和标记=False。
- [完整状态 JSON](trials/v1_r12_c5_continuous.json) · [完整时序 NPZ](trials/v1_r12_c5_continuous.npz) · [诊断 PNG](failure_figures/v1_r12_c5_continuous.png) · [PDF](failure_figures/v1_r12_c5_continuous.pdf)

## v1_r13_legacy

- 方法 `legacy`，目标速度 1 m/s，repeat=13，seed=20260714，结果 `transient_escape`。
- 首次实际接触 5.007000 s；相对规划时刻 0.007000 s。观察窗起点 5.007000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0390，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.056 s，最长保持 0.056 s。
- 碰撞前相对法向/切向速度 0.81885/-0.00499 m/s；alpha=-0.02422 rad，alpha_dot=-3.06071 rad/s。
- 接触后摆角峰值 0.59222 rad，在 t−t_c=0.3520 s；位置 RMS=0.11923 m，饱和标记=True。
- [完整状态 JSON](trials/v1_r13_legacy.json) · [完整时序 NPZ](trials/v1_r13_legacy.npz) · [诊断 PNG](failure_figures/v1_r13_legacy.png) · [PDF](failure_figures/v1_r13_legacy.pdf)

## v1_r13_c5_continuous

- 方法 `c5_continuous`，目标速度 1 m/s，repeat=13，seed=20260714，结果 `transient_escape`。
- 首次实际接触 5.008000 s；相对规划时刻 0.008000 s。观察窗起点 5.008000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0380，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.057 s，最长保持 0.057 s。
- 碰撞前相对法向/切向速度 0.82720/-0.00561 m/s；alpha=0.00056 rad，alpha_dot=0.02206 rad/s。
- 接触后摆角峰值 0.79544 rad，在 t−t_c=1.1420 s；位置 RMS=0.12005 m，饱和标记=False。
- [完整状态 JSON](trials/v1_r13_c5_continuous.json) · [完整时序 NPZ](trials/v1_r13_c5_continuous.npz) · [诊断 PNG](failure_figures/v1_r13_c5_continuous.png) · [PDF](failure_figures/v1_r13_c5_continuous.pdf)

## v1_r14_legacy

- 方法 `legacy`，目标速度 1 m/s，repeat=14，seed=20260714，结果 `transient_escape`。
- 首次实际接触 5.012000 s；相对规划时刻 0.012000 s。观察窗起点 5.012000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0440，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.055 s，最长保持 0.055 s。
- 碰撞前相对法向/切向速度 0.86920/-0.00890 m/s；alpha=-0.03102 rad，alpha_dot=-4.20691 rad/s。
- 接触后摆角峰值 0.54095 rad，在 t−t_c=0.3440 s；位置 RMS=0.11910 m，饱和标记=True。
- [完整状态 JSON](trials/v1_r14_legacy.json) · [完整时序 NPZ](trials/v1_r14_legacy.npz) · [诊断 PNG](failure_figures/v1_r14_legacy.png) · [PDF](failure_figures/v1_r14_legacy.pdf)

## v1_r14_c5_continuous

- 方法 `c5_continuous`，目标速度 1 m/s，repeat=14，seed=20260714，结果 `transient_escape`。
- 首次实际接触 5.015000 s；相对规划时刻 0.015000 s。观察窗起点 5.015000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0610，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.057 s，最长保持 0.065 s。
- 碰撞前相对法向/切向速度 0.83195/-0.01069 m/s；alpha=0.01382 rad，alpha_dot=-0.10663 rad/s。
- 接触后摆角峰值 0.70493 rad，在 t−t_c=1.1400 s；位置 RMS=0.11967 m，饱和标记=False。
- [完整状态 JSON](trials/v1_r14_c5_continuous.json) · [完整时序 NPZ](trials/v1_r14_c5_continuous.npz) · [诊断 PNG](failure_figures/v1_r14_c5_continuous.png) · [PDF](failure_figures/v1_r14_c5_continuous.pdf)

## v1_r15_legacy

- 方法 `legacy`，目标速度 1 m/s，repeat=15，seed=20260714，结果 `transient_escape`。
- 首次实际接触 5.002000 s；相对规划时刻 0.002000 s。观察窗起点 5.002000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0360，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.058 s，最长保持 0.058 s。
- 碰撞前相对法向/切向速度 0.76774/-0.00026 m/s；alpha=-0.02230 rad，alpha_dot=-1.90946 rad/s。
- 接触后摆角峰值 0.60137 rad，在 t−t_c=0.3560 s；位置 RMS=0.11932 m，饱和标记=True。
- [完整状态 JSON](trials/v1_r15_legacy.json) · [完整时序 NPZ](trials/v1_r15_legacy.npz) · [诊断 PNG](failure_figures/v1_r15_legacy.png) · [PDF](failure_figures/v1_r15_legacy.pdf)

## v1_r15_c5_continuous

- 方法 `c5_continuous`，目标速度 1 m/s，repeat=15，seed=20260714，结果 `transient_escape`。
- 首次实际接触 5.001000 s；相对规划时刻 0.001000 s。观察窗起点 5.001000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0355，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.059 s，最长保持 0.059 s。
- 碰撞前相对法向/切向速度 0.77303/-0.00009 m/s；alpha=-0.01536 rad，alpha_dot=0.15110 rad/s。
- 接触后摆角峰值 0.81930 rad，在 t−t_c=1.1480 s；位置 RMS=0.12016 m，饱和标记=False。
- [完整状态 JSON](trials/v1_r15_c5_continuous.json) · [完整时序 NPZ](trials/v1_r15_c5_continuous.npz) · [诊断 PNG](failure_figures/v1_r15_c5_continuous.png) · [PDF](failure_figures/v1_r15_c5_continuous.pdf)

## v1.25_r00_legacy

- 方法 `legacy`，目标速度 1.25 m/s，repeat=0，seed=20260714，结果 `transient_escape`。
- 首次实际接触 4.204000 s；相对规划时刻 0.004000 s。观察窗起点 4.204000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0520，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.056 s，最长保持 0.056 s。
- 碰撞前相对法向/切向速度 1.06565/-0.00263 m/s；alpha=-0.01342 rad，alpha_dot=-2.48716 rad/s。
- 接触后摆角峰值 0.57484 rad，在 t−t_c=0.3360 s；位置 RMS=0.12241 m，饱和标记=True。
- [完整状态 JSON](trials/v1.25_r00_legacy.json) · [完整时序 NPZ](trials/v1.25_r00_legacy.npz) · [诊断 PNG](failure_figures/v1.25_r00_legacy.png) · [PDF](failure_figures/v1.25_r00_legacy.pdf)

## v1.25_r00_c5_continuous

- 方法 `c5_continuous`，目标速度 1.25 m/s，repeat=0，seed=20260714，结果 `transient_escape`。
- 首次实际接触 4.203000 s；相对规划时刻 0.003000 s。观察窗起点 4.203000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0485，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.057 s，最长保持 0.057 s。
- 碰撞前相对法向/切向速度 1.04453/-0.00187 m/s；alpha=-0.00028 rad，alpha_dot=0.02168 rad/s。
- 接触后摆角峰值 0.87887 rad，在 t−t_c=1.0930 s；位置 RMS=0.12340 m，饱和标记=False。
- [完整状态 JSON](trials/v1.25_r00_c5_continuous.json) · [完整时序 NPZ](trials/v1.25_r00_c5_continuous.npz) · [诊断 PNG](failure_figures/v1.25_r00_c5_continuous.png) · [PDF](failure_figures/v1.25_r00_c5_continuous.pdf)

## v1.25_r01_legacy

- 方法 `legacy`，目标速度 1.25 m/s，repeat=1，seed=20260714，结果 `transient_escape`。
- 首次实际接触 4.194000 s；相对规划时刻 -0.006000 s。观察窗起点 4.194000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0355，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.059 s，最长保持 0.059 s。
- 碰撞前相对法向/切向速度 0.98719/-0.00028 m/s；alpha=-0.02622 rad，alpha_dot=-0.25678 rad/s。
- 接触后摆角峰值 0.72556 rad，在 t−t_c=0.3540 s；位置 RMS=0.12290 m，饱和标记=True。
- [完整状态 JSON](trials/v1.25_r01_legacy.json) · [完整时序 NPZ](trials/v1.25_r01_legacy.npz) · [诊断 PNG](failure_figures/v1.25_r01_legacy.png) · [PDF](failure_figures/v1.25_r01_legacy.pdf)

## v1.25_r01_c5_continuous

- 方法 `c5_continuous`，目标速度 1.25 m/s，repeat=1，seed=20260714，结果 `transient_escape`。
- 首次实际接触 4.192000 s；相对规划时刻 -0.008000 s。观察窗起点 4.192000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0350，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.060 s，最长保持 0.060 s。
- 碰撞前相对法向/切向速度 0.97062/0.00050 m/s；alpha=-0.03094 rad，alpha_dot=0.18342 rad/s。
- 接触后摆角峰值 0.98254 rad，在 t−t_c=1.1050 s；位置 RMS=0.12383 m，饱和标记=False。
- [完整状态 JSON](trials/v1.25_r01_c5_continuous.json) · [完整时序 NPZ](trials/v1.25_r01_c5_continuous.npz) · [诊断 PNG](failure_figures/v1.25_r01_c5_continuous.png) · [PDF](failure_figures/v1.25_r01_c5_continuous.pdf)

## v1.25_r02_legacy

- 方法 `legacy`，目标速度 1.25 m/s，repeat=2，seed=20260714，结果 `transient_escape`。
- 首次实际接触 4.197000 s；相对规划时刻 -0.003000 s。观察窗起点 4.197000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0405，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.058 s，最长保持 0.058 s。
- 碰撞前相对法向/切向速度 1.02213/-0.00106 m/s；alpha=-0.02127 rad，alpha_dot=-0.98882 rad/s。
- 接触后摆角峰值 0.67179 rad，在 t−t_c=0.3480 s；位置 RMS=0.12278 m，饱和标记=True。
- [完整状态 JSON](trials/v1.25_r02_legacy.json) · [完整时序 NPZ](trials/v1.25_r02_legacy.npz) · [诊断 PNG](failure_figures/v1.25_r02_legacy.png) · [PDF](failure_figures/v1.25_r02_legacy.pdf)

## v1.25_r02_c5_continuous

- 方法 `c5_continuous`，目标速度 1.25 m/s，repeat=2，seed=20260714，结果 `transient_escape`。
- 首次实际接触 4.195000 s；相对规划时刻 -0.005000 s。观察窗起点 4.195000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0360，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.059 s，最长保持 0.059 s。
- 碰撞前相对法向/切向速度 0.99815/-0.00061 m/s；alpha=-0.02395 rad，alpha_dot=0.07413 rad/s。
- 接触后摆角峰值 0.97323 rad，在 t−t_c=1.1010 s；位置 RMS=0.12382 m，饱和标记=False。
- [完整状态 JSON](trials/v1.25_r02_c5_continuous.json) · [完整时序 NPZ](trials/v1.25_r02_c5_continuous.npz) · [诊断 PNG](failure_figures/v1.25_r02_c5_continuous.png) · [PDF](failure_figures/v1.25_r02_c5_continuous.pdf)

## v1.25_r03_legacy

- 方法 `legacy`，目标速度 1.25 m/s，repeat=3，seed=20260714，结果 `transient_escape`。
- 首次实际接触 4.202000 s；相对规划时刻 0.002000 s。观察窗起点 4.202000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0640，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.058 s，最长保持 0.070 s。
- 碰撞前相对法向/切向速度 1.01655/-0.00101 m/s；alpha=-0.01655 rad，alpha_dot=-2.05105 rad/s。
- 接触后摆角峰值 0.51111 rad，在 t−t_c=0.3360 s；位置 RMS=0.12226 m，饱和标记=True。
- [完整状态 JSON](trials/v1.25_r03_legacy.json) · [完整时序 NPZ](trials/v1.25_r03_legacy.npz) · [诊断 PNG](failure_figures/v1.25_r03_legacy.png) · [PDF](failure_figures/v1.25_r03_legacy.pdf)

## v1.25_r03_c5_continuous

- 方法 `c5_continuous`，目标速度 1.25 m/s，repeat=3，seed=20260714，结果 `transient_escape`。
- 首次实际接触 4.200000 s；相对规划时刻 -0.000000 s。观察窗起点 4.200000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0460，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.058 s，最长保持 0.058 s。
- 碰撞前相对法向/切向速度 1.02263/-0.00096 m/s；alpha=-0.00951 rad，alpha_dot=0.04300 rad/s。
- 接触后摆角峰值 0.89747 rad，在 t−t_c=1.0960 s；位置 RMS=0.12348 m，饱和标记=False。
- [完整状态 JSON](trials/v1.25_r03_c5_continuous.json) · [完整时序 NPZ](trials/v1.25_r03_c5_continuous.npz) · [诊断 PNG](failure_figures/v1.25_r03_c5_continuous.png) · [PDF](failure_figures/v1.25_r03_c5_continuous.pdf)

## v1.25_r04_legacy

- 方法 `legacy`，目标速度 1.25 m/s，repeat=4，seed=20260714，结果 `transient_escape`。
- 首次实际接触 4.205000 s；相对规划时刻 0.005000 s。观察窗起点 4.205000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0590，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.056 s，最长保持 0.062 s。
- 碰撞前相对法向/切向速度 1.02938/-0.00346 m/s；alpha=-0.01435 rad，alpha_dot=-2.65605 rad/s。
- 接触后摆角峰值 0.53145 rad，在 t−t_c=0.3330 s；位置 RMS=0.12230 m，饱和标记=True。
- [完整状态 JSON](trials/v1.25_r04_legacy.json) · [完整时序 NPZ](trials/v1.25_r04_legacy.npz) · [诊断 PNG](failure_figures/v1.25_r04_legacy.png) · [PDF](failure_figures/v1.25_r04_legacy.pdf)

## v1.25_r04_c5_continuous

- 方法 `c5_continuous`，目标速度 1.25 m/s，repeat=4，seed=20260714，结果 `transient_escape`。
- 首次实际接触 4.204000 s；相对规划时刻 0.004000 s。观察窗起点 4.204000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0540，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.057 s，最长保持 0.057 s。
- 碰撞前相对法向/切向速度 1.01017/-0.00268 m/s；alpha=0.00150 rad，alpha_dot=0.05668 rad/s。
- 接触后摆角峰值 0.85006 rad，在 t−t_c=1.0930 s；位置 RMS=0.12332 m，饱和标记=False。
- [完整状态 JSON](trials/v1.25_r04_c5_continuous.json) · [完整时序 NPZ](trials/v1.25_r04_c5_continuous.npz) · [诊断 PNG](failure_figures/v1.25_r04_c5_continuous.png) · [PDF](failure_figures/v1.25_r04_c5_continuous.pdf)

## v1.25_r05_legacy

- 方法 `legacy`，目标速度 1.25 m/s，repeat=5，seed=20260714，结果 `transient_escape`。
- 首次实际接触 4.195000 s；相对规划时刻 -0.005000 s。观察窗起点 4.195000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0365，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.059 s，最长保持 0.059 s。
- 碰撞前相对法向/切向速度 1.04167/-0.00117 m/s；alpha=-0.02405 rad，alpha_dot=-0.58470 rad/s。
- 接触后摆角峰值 0.70806 rad，在 t−t_c=0.3520 s；位置 RMS=0.12291 m，饱和标记=True。
- [完整状态 JSON](trials/v1.25_r05_legacy.json) · [完整时序 NPZ](trials/v1.25_r05_legacy.npz) · [诊断 PNG](failure_figures/v1.25_r05_legacy.png) · [PDF](failure_figures/v1.25_r05_legacy.pdf)

## v1.25_r05_c5_continuous

- 方法 `c5_continuous`，目标速度 1.25 m/s，repeat=5，seed=20260714，结果 `transient_escape`。
- 首次实际接触 4.194000 s；相对规划时刻 -0.006000 s。观察窗起点 4.194000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0400，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.060 s，最长保持 0.060 s。
- 碰撞前相对法向/切向速度 0.97504/-0.00058 m/s；alpha=-0.02797 rad，alpha_dot=0.06845 rad/s。
- 接触后摆角峰值 0.95453 rad，在 t−t_c=1.1020 s；位置 RMS=0.12378 m，饱和标记=False。
- [完整状态 JSON](trials/v1.25_r05_c5_continuous.json) · [完整时序 NPZ](trials/v1.25_r05_c5_continuous.npz) · [诊断 PNG](failure_figures/v1.25_r05_c5_continuous.png) · [PDF](failure_figures/v1.25_r05_c5_continuous.pdf)

## v1.25_r06_legacy

- 方法 `legacy`，目标速度 1.25 m/s，repeat=6，seed=20260714，结果 `transient_escape`。
- 首次实际接触 4.205000 s；相对规划时刻 0.005000 s。观察窗起点 4.205000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0770，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.056 s，最长保持 0.098 s。
- 碰撞前相对法向/切向速度 1.05115/-0.00347 m/s；alpha=-0.01484 rad，alpha_dot=-2.72488 rad/s。
- 接触后摆角峰值 0.43542 rad，在 t−t_c=0.3260 s；位置 RMS=0.12197 m，饱和标记=True。
- [完整状态 JSON](trials/v1.25_r06_legacy.json) · [完整时序 NPZ](trials/v1.25_r06_legacy.npz) · [诊断 PNG](failure_figures/v1.25_r06_legacy.png) · [PDF](failure_figures/v1.25_r06_legacy.pdf)

## v1.25_r06_c5_continuous

- 方法 `c5_continuous`，目标速度 1.25 m/s，repeat=6，seed=20260714，结果 `transient_escape`。
- 首次实际接触 4.204000 s；相对规划时刻 0.004000 s。观察窗起点 4.204000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0725，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.058 s，最长保持 0.087 s。
- 碰撞前相对法向/切向速度 1.02272/-0.00271 m/s；alpha=0.00057 rad，alpha_dot=-0.01041 rad/s。
- 接触后摆角峰值 0.78329 rad，在 t−t_c=1.0950 s；位置 RMS=0.12304 m，饱和标记=False。
- [完整状态 JSON](trials/v1.25_r06_c5_continuous.json) · [完整时序 NPZ](trials/v1.25_r06_c5_continuous.npz) · [诊断 PNG](failure_figures/v1.25_r06_c5_continuous.png) · [PDF](failure_figures/v1.25_r06_c5_continuous.pdf)

## v1.25_r07_legacy

- 方法 `legacy`，目标速度 1.25 m/s，repeat=7，seed=20260714，结果 `transient_escape`。
- 首次实际接触 4.198000 s；相对规划时刻 -0.002000 s。观察窗起点 4.198000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0435，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.058 s，最长保持 0.058 s。
- 碰撞前相对法向/切向速度 1.03620/-0.00115 m/s；alpha=-0.01956 rad，alpha_dot=-1.21991 rad/s。
- 接触后摆角峰值 0.64219 rad，在 t−t_c=0.3450 s；位置 RMS=0.12274 m，饱和标记=True。
- [完整状态 JSON](trials/v1.25_r07_legacy.json) · [完整时序 NPZ](trials/v1.25_r07_legacy.npz) · [诊断 PNG](failure_figures/v1.25_r07_legacy.png) · [PDF](failure_figures/v1.25_r07_legacy.pdf)

## v1.25_r07_c5_continuous

- 方法 `c5_continuous`，目标速度 1.25 m/s，repeat=7，seed=20260714，结果 `transient_escape`。
- 首次实际接触 4.196000 s；相对规划时刻 -0.004000 s。观察窗起点 4.196000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0360，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.059 s，最长保持 0.059 s。
- 碰撞前相对法向/切向速度 1.02627/-0.00080 m/s；alpha=-0.02013 rad，alpha_dot=0.05265 rad/s。
- 接触后摆角峰值 0.96636 rad，在 t−t_c=1.1000 s；位置 RMS=0.12381 m，饱和标记=False。
- [完整状态 JSON](trials/v1.25_r07_c5_continuous.json) · [完整时序 NPZ](trials/v1.25_r07_c5_continuous.npz) · [诊断 PNG](failure_figures/v1.25_r07_c5_continuous.png) · [PDF](failure_figures/v1.25_r07_c5_continuous.pdf)

## v1.25_r08_legacy

- 方法 `legacy`，目标速度 1.25 m/s，repeat=8，seed=20260714，结果 `transient_escape`。
- 首次实际接触 4.202000 s；相对规划时刻 0.002000 s。观察窗起点 4.202000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0680，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.058 s，最长保持 0.078 s。
- 碰撞前相对法向/切向速度 1.03185/-0.00108 m/s；alpha=-0.01650 rad，alpha_dot=-2.08321 rad/s。
- 接触后摆角峰值 0.49050 rad，在 t−t_c=0.3350 s；位置 RMS=0.12219 m，饱和标记=True。
- [完整状态 JSON](trials/v1.25_r08_legacy.json) · [完整时序 NPZ](trials/v1.25_r08_legacy.npz) · [诊断 PNG](failure_figures/v1.25_r08_legacy.png) · [PDF](failure_figures/v1.25_r08_legacy.pdf)

## v1.25_r08_c5_continuous

- 方法 `c5_continuous`，目标速度 1.25 m/s，repeat=8，seed=20260714，结果 `transient_escape`。
- 首次实际接触 4.200000 s；相对规划时刻 -0.000000 s。观察窗起点 4.200000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0470，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.059 s，最长保持 0.059 s。
- 碰撞前相对法向/切向速度 1.03918/-0.00106 m/s；alpha=-0.00940 rad，alpha_dot=0.01070 rad/s。
- 接触后摆角峰值 0.89205 rad，在 t−t_c=1.0960 s；位置 RMS=0.12348 m，饱和标记=False。
- [完整状态 JSON](trials/v1.25_r08_c5_continuous.json) · [完整时序 NPZ](trials/v1.25_r08_c5_continuous.npz) · [诊断 PNG](failure_figures/v1.25_r08_c5_continuous.png) · [PDF](failure_figures/v1.25_r08_c5_continuous.pdf)

## v1.25_r09_legacy

- 方法 `legacy`，目标速度 1.25 m/s，repeat=9，seed=20260714，结果 `transient_escape`。
- 首次实际接触 4.205000 s；相对规划时刻 0.005000 s。观察窗起点 4.205000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0525，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.056 s，最长保持 0.056 s。
- 碰撞前相对法向/切向速度 1.04753/-0.00344 m/s；alpha=-0.01339 rad，alpha_dot=-2.66059 rad/s。
- 接触后摆角峰值 0.57063 rad，在 t−t_c=0.3350 s；位置 RMS=0.12250 m，饱和标记=True。
- [完整状态 JSON](trials/v1.25_r09_legacy.json) · [完整时序 NPZ](trials/v1.25_r09_legacy.npz) · [诊断 PNG](failure_figures/v1.25_r09_legacy.png) · [PDF](failure_figures/v1.25_r09_legacy.pdf)

## v1.25_r09_c5_continuous

- 方法 `c5_continuous`，目标速度 1.25 m/s，repeat=9，seed=20260714，结果 `transient_escape`。
- 首次实际接触 4.204000 s；相对规划时刻 0.004000 s。观察窗起点 4.204000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0480，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.057 s，最长保持 0.057 s。
- 碰撞前相对法向/切向速度 1.03784/-0.00270 m/s；alpha=0.00317 rad，alpha_dot=0.05446 rad/s。
- 接触后摆角峰值 0.88515 rad，在 t−t_c=1.0920 s；位置 RMS=0.12350 m，饱和标记=False。
- [完整状态 JSON](trials/v1.25_r09_c5_continuous.json) · [完整时序 NPZ](trials/v1.25_r09_c5_continuous.npz) · [诊断 PNG](failure_figures/v1.25_r09_c5_continuous.png) · [PDF](failure_figures/v1.25_r09_c5_continuous.pdf)

## v1.25_r10_legacy

- 方法 `legacy`，目标速度 1.25 m/s，repeat=10，seed=20260714，结果 `transient_escape`。
- 首次实际接触 4.200000 s；相对规划时刻 -0.000000 s。观察窗起点 4.200000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0540，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.058 s，最长保持 0.058 s。
- 碰撞前相对法向/切向速度 1.00304/-0.00098 m/s；alpha=-0.01818 rad，alpha_dot=-1.60527 rad/s。
- 接触后摆角峰值 0.56926 rad，在 t−t_c=0.3400 s；位置 RMS=0.12251 m，饱和标记=True。
- [完整状态 JSON](trials/v1.25_r10_legacy.json) · [完整时序 NPZ](trials/v1.25_r10_legacy.npz) · [诊断 PNG](failure_figures/v1.25_r10_legacy.png) · [PDF](failure_figures/v1.25_r10_legacy.pdf)

## v1.25_r10_c5_continuous

- 方法 `c5_continuous`，目标速度 1.25 m/s，repeat=10，seed=20260714，结果 `transient_escape`。
- 首次实际接触 4.198000 s；相对规划时刻 -0.002000 s。观察窗起点 4.198000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0385，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.059 s，最长保持 0.059 s。
- 碰撞前相对法向/切向速度 1.02155/-0.00075 m/s；alpha=-0.01416 rad，alpha_dot=0.07914 rad/s。
- 接触后摆角峰值 0.96514 rad，在 t−t_c=1.0990 s；位置 RMS=0.12370 m，饱和标记=False。
- [完整状态 JSON](trials/v1.25_r10_c5_continuous.json) · [完整时序 NPZ](trials/v1.25_r10_c5_continuous.npz) · [诊断 PNG](failure_figures/v1.25_r10_c5_continuous.png) · [PDF](failure_figures/v1.25_r10_c5_continuous.pdf)

## v1.25_r11_legacy

- 方法 `legacy`，目标速度 1.25 m/s，repeat=11，seed=20260714，结果 `transient_escape`。
- 首次实际接触 4.207000 s；相对规划时刻 0.007000 s。观察窗起点 4.207000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.1074，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.055 s，最长保持 0.160 s。
- 碰撞前相对法向/切向速度 1.02673/-0.00507 m/s；alpha=-0.01532 rad，alpha_dot=-3.09654 rad/s。
- 接触后摆角峰值 0.29779 rad，在 t−t_c=0.3070 s；位置 RMS=0.12102 m，饱和标记=True。
- [完整状态 JSON](trials/v1.25_r11_legacy.json) · [完整时序 NPZ](trials/v1.25_r11_legacy.npz) · [诊断 PNG](failure_figures/v1.25_r11_legacy.png) · [PDF](failure_figures/v1.25_r11_legacy.pdf)

## v1.25_r11_c5_continuous

- 方法 `c5_continuous`，目标速度 1.25 m/s，repeat=11，seed=20260714，结果 `transient_escape`。
- 首次实际接触 4.206000 s；相对规划时刻 0.006000 s。观察窗起点 4.206000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0600，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.056 s，最长保持 0.064 s。
- 碰撞前相对法向/切向速度 1.02027/-0.00432 m/s；alpha=0.00714 rad，alpha_dot=0.02689 rad/s。
- 接触后摆角峰值 0.82334 rad，在 t−t_c=1.0920 s；位置 RMS=0.12317 m，饱和标记=False。
- [完整状态 JSON](trials/v1.25_r11_c5_continuous.json) · [完整时序 NPZ](trials/v1.25_r11_c5_continuous.npz) · [诊断 PNG](failure_figures/v1.25_r11_c5_continuous.png) · [PDF](failure_figures/v1.25_r11_c5_continuous.pdf)

## v1.25_r12_legacy

- 方法 `legacy`，目标速度 1.25 m/s，repeat=12，seed=20260714，结果 `transient_escape`。
- 首次实际接触 4.208000 s；相对规划时刻 0.008000 s。观察窗起点 4.208000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0990，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.055 s，最长保持 0.143 s。
- 碰撞前相对法向/切向速度 1.07994/-0.00565 m/s；alpha=-0.01480 rad，alpha_dot=-3.38412 rad/s。
- 接触后摆角峰值 0.29536 rad，在 t−t_c=0.2700 s；位置 RMS=0.12129 m，饱和标记=True。
- [完整状态 JSON](trials/v1.25_r12_legacy.json) · [完整时序 NPZ](trials/v1.25_r12_legacy.npz) · [诊断 PNG](failure_figures/v1.25_r12_legacy.png) · [PDF](failure_figures/v1.25_r12_legacy.pdf)

## v1.25_r12_c5_continuous

- 方法 `c5_continuous`，目标速度 1.25 m/s，repeat=12，seed=20260714，结果 `transient_escape`。
- 首次实际接触 4.208000 s；相对规划时刻 0.008000 s。观察窗起点 4.208000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.1209，末端占比 0.0000；脱离 3 次，复接 2 次，首次保持 0.056 s，最长保持 0.105 s。
- 碰撞前相对法向/切向速度 1.03641/-0.00576 m/s；alpha=0.01197 rad，alpha_dot=-0.05231 rad/s。
- 接触后摆角峰值 0.93371 rad，在 t−t_c=1.1420 s；位置 RMS=0.12156 m，饱和标记=False。
- [完整状态 JSON](trials/v1.25_r12_c5_continuous.json) · [完整时序 NPZ](trials/v1.25_r12_c5_continuous.npz) · [诊断 PNG](failure_figures/v1.25_r12_c5_continuous.png) · [PDF](failure_figures/v1.25_r12_c5_continuous.pdf)

## v1.25_r13_legacy

- 方法 `legacy`，目标速度 1.25 m/s，repeat=13，seed=20260714，结果 `transient_escape`。
- 首次实际接触 4.200000 s；相对规划时刻 -0.000000 s。观察窗起点 4.200000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0445，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.058 s，最长保持 0.058 s。
- 碰撞前相对法向/切向速度 1.04252/-0.00098 m/s；alpha=-0.01609 rad，alpha_dot=-1.60901 rad/s。
- 接触后摆角峰值 0.63800 rad，在 t−t_c=0.3430 s；位置 RMS=0.12260 m，饱和标记=True。
- [完整状态 JSON](trials/v1.25_r13_legacy.json) · [完整时序 NPZ](trials/v1.25_r13_legacy.npz) · [诊断 PNG](failure_figures/v1.25_r13_legacy.png) · [PDF](failure_figures/v1.25_r13_legacy.pdf)

## v1.25_r13_c5_continuous

- 方法 `c5_continuous`，目标速度 1.25 m/s，repeat=13，seed=20260714，结果 `transient_escape`。
- 首次实际接触 4.199000 s；相对规划时刻 -0.001000 s。观察窗起点 4.199000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0450，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.059 s，最长保持 0.059 s。
- 碰撞前相对法向/切向速度 0.99893/-0.00080 m/s；alpha=-0.01284 rad，alpha_dot=0.07490 rad/s。
- 接触后摆角峰值 0.90499 rad，在 t−t_c=1.0970 s；位置 RMS=0.12352 m，饱和标记=False。
- [完整状态 JSON](trials/v1.25_r13_c5_continuous.json) · [完整时序 NPZ](trials/v1.25_r13_c5_continuous.npz) · [诊断 PNG](failure_figures/v1.25_r13_c5_continuous.png) · [PDF](failure_figures/v1.25_r13_c5_continuous.pdf)

## v1.25_r14_legacy

- 方法 `legacy`，目标速度 1.25 m/s，repeat=14，seed=20260714，结果 `transient_escape`。
- 首次实际接触 4.193000 s；相对规划时刻 -0.007000 s。观察窗起点 4.193000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0370，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.059 s，最长保持 0.059 s。
- 碰撞前相对法向/切向速度 0.95503/-0.00045 m/s；alpha=-0.03099 rad，alpha_dot=-0.08097 rad/s。
- 接触后摆角峰值 0.70664 rad，在 t−t_c=0.3540 s；位置 RMS=0.12291 m，饱和标记=True。
- [完整状态 JSON](trials/v1.25_r14_legacy.json) · [完整时序 NPZ](trials/v1.25_r14_legacy.npz) · [诊断 PNG](failure_figures/v1.25_r14_legacy.png) · [PDF](failure_figures/v1.25_r14_legacy.pdf)

## v1.25_r14_c5_continuous

- 方法 `c5_continuous`，目标速度 1.25 m/s，repeat=14，seed=20260714，结果 `transient_escape`。
- 首次实际接触 4.190000 s；相对规划时刻 -0.010000 s。观察窗起点 4.190000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0345，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.060 s，最长保持 0.060 s。
- 碰撞前相对法向/切向速度 0.96996/0.00045 m/s；alpha=-0.03728 rad，alpha_dot=0.15101 rad/s。
- 接触后摆角峰值 0.96742 rad，在 t−t_c=1.1060 s；位置 RMS=0.12388 m，饱和标记=False。
- [完整状态 JSON](trials/v1.25_r14_c5_continuous.json) · [完整时序 NPZ](trials/v1.25_r14_c5_continuous.npz) · [诊断 PNG](failure_figures/v1.25_r14_c5_continuous.png) · [PDF](failure_figures/v1.25_r14_c5_continuous.pdf)

## v1.5_r00_c5_late_lift_ablation

- 方法 `c5_late_lift_ablation`，目标速度 1.5 m/s，repeat=0，seed=20260714，结果 `transient_escape`。
- 首次实际接触 3.668000 s；相对规划时刻 -0.002000 s。观察窗起点 3.668000 s，时长 2.0 s。
- 观察到的失败条件：Contact not retained in terminal 0.5s window。
- 几何接触占比 0.8781，末端占比 0.0000；脱离 3 次，复接 2 次，首次保持 0.055 s，最长保持 1.658 s。
- 碰撞前相对法向/切向速度 1.29285/-0.00153 m/s；alpha=-0.00055 rad，alpha_dot=0.01194 rad/s。
- 接触后摆角峰值 0.93626 rad，在 t−t_c=1.4740 s；位置 RMS=0.12010 m，饱和标记=False。
- [完整状态 JSON](trials/v1.5_r00_c5_late_lift_ablation.json) · [完整时序 NPZ](trials/v1.5_r00_c5_late_lift_ablation.npz) · [诊断 PNG](failure_figures/v1.5_r00_c5_late_lift_ablation.png) · [PDF](failure_figures/v1.5_r00_c5_late_lift_ablation.pdf)

## v1.5_r01_c5_late_lift_ablation

- 方法 `c5_late_lift_ablation`，目标速度 1.5 m/s，repeat=1，seed=20260714，结果 `transient_escape`。
- 首次实际接触 3.670000 s；相对规划时刻 -0.000000 s。观察窗起点 3.670000 s，时长 2.0 s。
- 观察到的失败条件：Contact not retained in terminal 0.5s window。
- 几何接触占比 0.8776，末端占比 0.0000；脱离 3 次，复接 2 次，首次保持 0.054 s，最长保持 1.665 s。
- 碰撞前相对法向/切向速度 1.32519/-0.00150 m/s；alpha=0.00608 rad，alpha_dot=-0.06736 rad/s。
- 接触后摆角峰值 0.93361 rad，在 t−t_c=1.4680 s；位置 RMS=0.12013 m，饱和标记=False。
- [完整状态 JSON](trials/v1.5_r01_c5_late_lift_ablation.json) · [完整时序 NPZ](trials/v1.5_r01_c5_late_lift_ablation.npz) · [诊断 PNG](failure_figures/v1.5_r01_c5_late_lift_ablation.png) · [PDF](failure_figures/v1.5_r01_c5_late_lift_ablation.pdf)

## v1.5_r02_c5_late_lift_ablation

- 方法 `c5_late_lift_ablation`，目标速度 1.5 m/s，repeat=2，seed=20260714，结果 `transient_escape`。
- 首次实际接触 3.673000 s；相对规划时刻 0.003000 s。观察窗起点 3.673000 s，时长 2.0 s。
- 观察到的失败条件：Contact not retained in terminal 0.5s window。
- 几何接触占比 0.8781，末端占比 0.0000；脱离 3 次，复接 2 次，首次保持 0.052 s，最长保持 1.684 s。
- 碰撞前相对法向/切向速度 1.30220/-0.00202 m/s；alpha=0.01457 rad，alpha_dot=-0.10814 rad/s。
- 接触后摆角峰值 0.92176 rad，在 t−t_c=1.4640 s；位置 RMS=0.12005 m，饱和标记=False。
- [完整状态 JSON](trials/v1.5_r02_c5_late_lift_ablation.json) · [完整时序 NPZ](trials/v1.5_r02_c5_late_lift_ablation.npz) · [诊断 PNG](failure_figures/v1.5_r02_c5_late_lift_ablation.png) · [PDF](failure_figures/v1.5_r02_c5_late_lift_ablation.pdf)

## v1.5_r03_c5_late_lift_ablation

- 方法 `c5_late_lift_ablation`，目标速度 1.5 m/s，repeat=3，seed=20260714，结果 `transient_escape`。
- 首次实际接触 3.671000 s；相对规划时刻 0.001000 s。观察窗起点 3.671000 s，时长 2.0 s。
- 观察到的失败条件：Contact not retained in terminal 0.5s window。
- 几何接触占比 0.8766，末端占比 0.0000；脱离 3 次，复接 2 次，首次保持 0.053 s，最长保持 1.659 s。
- 碰撞前相对法向/切向速度 1.34011/-0.00140 m/s；alpha=0.01044 rad，alpha_dot=-0.06503 rad/s。
- 接触后摆角峰值 0.93609 rad，在 t−t_c=1.4690 s；位置 RMS=0.12017 m，饱和标记=False。
- [完整状态 JSON](trials/v1.5_r03_c5_late_lift_ablation.json) · [完整时序 NPZ](trials/v1.5_r03_c5_late_lift_ablation.npz) · [诊断 PNG](failure_figures/v1.5_r03_c5_late_lift_ablation.png) · [PDF](failure_figures/v1.5_r03_c5_late_lift_ablation.pdf)

## v1.5_r04_legacy

- 方法 `legacy`，目标速度 1.5 m/s，repeat=4，seed=20260714，结果 `transient_escape`。
- 首次实际接触 3.665000 s；相对规划时刻 -0.005000 s。观察窗起点 3.665000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0680，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.058 s，最长保持 0.078 s。
- 碰撞前相对法向/切向速度 1.17205/-0.00121 m/s；alpha=0.01302 rad，alpha_dot=2.92082 rad/s。
- 接触后摆角峰值 0.44831 rad，在 t−t_c=0.3170 s；位置 RMS=0.12512 m，饱和标记=True。
- [完整状态 JSON](trials/v1.5_r04_legacy.json) · [完整时序 NPZ](trials/v1.5_r04_legacy.npz) · [诊断 PNG](failure_figures/v1.5_r04_legacy.png) · [PDF](failure_figures/v1.5_r04_legacy.pdf)

## v1.5_r04_c5_continuous

- 方法 `c5_continuous`，目标速度 1.5 m/s，repeat=4，seed=20260714，结果 `transient_escape`。
- 首次实际接触 3.663000 s；相对规划时刻 -0.007000 s。观察窗起点 3.663000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0510，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.057 s，最长保持 0.057 s。
- 碰撞前相对法向/切向速度 1.19816/-0.00025 m/s；alpha=-0.01712 rad，alpha_dot=0.23205 rad/s。
- 接触后摆角峰值 0.95037 rad，在 t−t_c=1.0510 s；位置 RMS=0.12596 m，饱和标记=False。
- [完整状态 JSON](trials/v1.5_r04_c5_continuous.json) · [完整时序 NPZ](trials/v1.5_r04_c5_continuous.npz) · [诊断 PNG](failure_figures/v1.5_r04_c5_continuous.png) · [PDF](failure_figures/v1.5_r04_c5_continuous.pdf)

## v1.5_r04_c5_late_lift_ablation

- 方法 `c5_late_lift_ablation`，目标速度 1.5 m/s，repeat=4，seed=20260714，结果 `transient_escape`。
- 首次实际接触 3.663000 s；相对规划时刻 -0.007000 s。观察窗起点 3.663000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0510，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.057 s，最长保持 0.057 s。
- 碰撞前相对法向/切向速度 1.19816/-0.00025 m/s；alpha=-0.01712 rad，alpha_dot=0.23205 rad/s。
- 接触后摆角峰值 0.96436 rad，在 t−t_c=1.9880 s；位置 RMS=0.13806 m，饱和标记=False。
- [完整状态 JSON](trials/v1.5_r04_c5_late_lift_ablation.json) · [完整时序 NPZ](trials/v1.5_r04_c5_late_lift_ablation.npz) · [诊断 PNG](failure_figures/v1.5_r04_c5_late_lift_ablation.png) · [PDF](failure_figures/v1.5_r04_c5_late_lift_ablation.pdf)

## v1.5_r05_c5_late_lift_ablation

- 方法 `c5_late_lift_ablation`，目标速度 1.5 m/s，repeat=5，seed=20260714，结果 `transient_escape`。
- 首次实际接触 3.666000 s；相对规划时刻 -0.004000 s。观察窗起点 3.666000 s，时长 2.0 s。
- 观察到的失败条件：Contact not retained in terminal 0.5s window。
- 几何接触占比 0.8791，末端占比 0.0000；脱离 3 次，复接 2 次，首次保持 0.056 s，最长保持 1.655 s。
- 碰撞前相对法向/切向速度 1.26790/-0.00141 m/s；alpha=-0.00763 rad，alpha_dot=0.05433 rad/s。
- 接触后摆角峰值 0.93898 rad，在 t−t_c=1.4780 s；位置 RMS=0.12016 m，饱和标记=False。
- [完整状态 JSON](trials/v1.5_r05_c5_late_lift_ablation.json) · [完整时序 NPZ](trials/v1.5_r05_c5_late_lift_ablation.npz) · [诊断 PNG](failure_figures/v1.5_r05_c5_late_lift_ablation.png) · [PDF](failure_figures/v1.5_r05_c5_late_lift_ablation.pdf)

## v1.5_r06_c5_late_lift_ablation

- 方法 `c5_late_lift_ablation`，目标速度 1.5 m/s，repeat=6，seed=20260714，结果 `transient_escape`。
- 首次实际接触 3.669000 s；相对规划时刻 -0.001000 s。观察窗起点 3.669000 s，时长 2.0 s。
- 观察到的失败条件：Contact not retained in terminal 0.5s window。
- 几何接触占比 0.8776，末端占比 0.0000；脱离 3 次，复接 2 次，首次保持 0.054 s，最长保持 1.661 s。
- 碰撞前相对法向/切向速度 1.33547/-0.00158 m/s；alpha=0.00327 rad，alpha_dot=-0.06455 rad/s。
- 接触后摆角峰值 0.93673 rad，在 t−t_c=1.4700 s；位置 RMS=0.12011 m，饱和标记=False。
- [完整状态 JSON](trials/v1.5_r06_c5_late_lift_ablation.json) · [完整时序 NPZ](trials/v1.5_r06_c5_late_lift_ablation.npz) · [诊断 PNG](failure_figures/v1.5_r06_c5_late_lift_ablation.png) · [PDF](failure_figures/v1.5_r06_c5_late_lift_ablation.pdf)

## v1.5_r07_c5_late_lift_ablation

- 方法 `c5_late_lift_ablation`，目标速度 1.5 m/s，repeat=7，seed=20260714，结果 `transient_escape`。
- 首次实际接触 3.668000 s；相对规划时刻 -0.002000 s。观察窗起点 3.668000 s，时长 2.0 s。
- 观察到的失败条件：Contact not retained in terminal 0.5s window。
- 几何接触占比 0.8781，末端占比 0.0000；脱离 3 次，复接 2 次，首次保持 0.054 s，最长保持 1.668 s。
- 碰撞前相对法向/切向速度 1.27542/-0.00154 m/s；alpha=-0.00157 rad，alpha_dot=0.00621 rad/s。
- 接触后摆角峰值 0.93045 rad，在 t−t_c=1.4710 s；位置 RMS=0.12011 m，饱和标记=False。
- [完整状态 JSON](trials/v1.5_r07_c5_late_lift_ablation.json) · [完整时序 NPZ](trials/v1.5_r07_c5_late_lift_ablation.npz) · [诊断 PNG](failure_figures/v1.5_r07_c5_late_lift_ablation.png) · [PDF](failure_figures/v1.5_r07_c5_late_lift_ablation.pdf)

## v1.5_r08_c5_late_lift_ablation

- 方法 `c5_late_lift_ablation`，目标速度 1.5 m/s，repeat=8，seed=20260714，结果 `transient_escape`。
- 首次实际接触 3.672000 s；相对规划时刻 0.002000 s。观察窗起点 3.672000 s，时长 2.0 s。
- 观察到的失败条件：Contact not retained in terminal 0.5s window。
- 几何接触占比 0.8781，末端占比 0.0000；脱离 3 次，复接 2 次，首次保持 0.052 s，最长保持 1.681 s。
- 碰撞前相对法向/切向速度 1.34346/-0.00124 m/s；alpha=0.01192 rad，alpha_dot=-0.15437 rad/s。
- 接触后摆角峰值 0.92290 rad，在 t−t_c=1.4660 s；位置 RMS=0.12012 m，饱和标记=False。
- [完整状态 JSON](trials/v1.5_r08_c5_late_lift_ablation.json) · [完整时序 NPZ](trials/v1.5_r08_c5_late_lift_ablation.npz) · [诊断 PNG](failure_figures/v1.5_r08_c5_late_lift_ablation.png) · [PDF](failure_figures/v1.5_r08_c5_late_lift_ablation.pdf)

## v1.5_r09_c5_late_lift_ablation

- 方法 `c5_late_lift_ablation`，目标速度 1.5 m/s，repeat=9，seed=20260714，结果 `transient_escape`。
- 首次实际接触 3.671000 s；相对规划时刻 0.001000 s。观察窗起点 3.671000 s，时长 2.0 s。
- 观察到的失败条件：Contact not retained in terminal 0.5s window。
- 几何接触占比 0.8776，末端占比 0.0000；脱离 3 次，复接 2 次，首次保持 0.053 s，最长保持 1.667 s。
- 碰撞前相对法向/切向速度 1.36336/-0.00135 m/s；alpha=0.01002 rad，alpha_dot=-0.13028 rad/s。
- 接触后摆角峰值 0.93190 rad，在 t−t_c=1.4670 s；位置 RMS=0.12012 m，饱和标记=False。
- [完整状态 JSON](trials/v1.5_r09_c5_late_lift_ablation.json) · [完整时序 NPZ](trials/v1.5_r09_c5_late_lift_ablation.npz) · [诊断 PNG](failure_figures/v1.5_r09_c5_late_lift_ablation.png) · [PDF](failure_figures/v1.5_r09_c5_late_lift_ablation.pdf)

## v1.5_r10_c5_late_lift_ablation

- 方法 `c5_late_lift_ablation`，目标速度 1.5 m/s，repeat=10，seed=20260714，结果 `transient_escape`。
- 首次实际接触 3.668000 s；相对规划时刻 -0.002000 s。观察窗起点 3.668000 s，时长 2.0 s。
- 观察到的失败条件：Contact not retained in terminal 0.5s window。
- 几何接触占比 0.8781，末端占比 0.0000；脱离 3 次，复接 2 次，首次保持 0.055 s，最长保持 1.660 s。
- 碰撞前相对法向/切向速度 1.27062/-0.00148 m/s；alpha=-0.00107 rad，alpha_dot=0.03886 rad/s。
- 接触后摆角峰值 0.93603 rad，在 t−t_c=1.4720 s；位置 RMS=0.12013 m，饱和标记=False。
- [完整状态 JSON](trials/v1.5_r10_c5_late_lift_ablation.json) · [完整时序 NPZ](trials/v1.5_r10_c5_late_lift_ablation.npz) · [诊断 PNG](failure_figures/v1.5_r10_c5_late_lift_ablation.png) · [PDF](failure_figures/v1.5_r10_c5_late_lift_ablation.pdf)

## v1.5_r11_legacy

- 方法 `legacy`，目标速度 1.5 m/s，repeat=11，seed=20260714，结果 `transient_escape`。
- 首次实际接触 3.661000 s；相对规划时刻 -0.009000 s。观察窗起点 3.661000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0520，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.059 s，最长保持 0.059 s。
- 碰撞前相对法向/切向速度 1.15767/-0.00055 m/s；alpha=-0.01029 rad，alpha_dot=2.10923 rad/s。
- 接触后摆角峰值 0.54110 rad，在 t−t_c=0.3290 s；位置 RMS=0.12541 m，饱和标记=True。
- [完整状态 JSON](trials/v1.5_r11_legacy.json) · [完整时序 NPZ](trials/v1.5_r11_legacy.npz) · [诊断 PNG](failure_figures/v1.5_r11_legacy.png) · [PDF](failure_figures/v1.5_r11_legacy.pdf)

## v1.5_r11_c5_continuous

- 方法 `c5_continuous`，目标速度 1.5 m/s，repeat=11，seed=20260714，结果 `transient_escape`。
- 首次实际接触 3.659000 s；相对规划时刻 -0.011000 s。观察窗起点 3.659000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0810，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.058 s，最长保持 0.104 s。
- 碰撞前相对法向/切向速度 1.13218/0.00072 m/s；alpha=-0.03333 rad，alpha_dot=0.24545 rad/s。
- 接触后摆角峰值 0.78336 rad，在 t−t_c=1.0530 s；位置 RMS=0.12551 m，饱和标记=False。
- [完整状态 JSON](trials/v1.5_r11_c5_continuous.json) · [完整时序 NPZ](trials/v1.5_r11_c5_continuous.npz) · [诊断 PNG](failure_figures/v1.5_r11_c5_continuous.png) · [PDF](failure_figures/v1.5_r11_c5_continuous.pdf)

## v1.5_r11_c5_late_lift_ablation

- 方法 `c5_late_lift_ablation`，目标速度 1.5 m/s，repeat=11，seed=20260714，结果 `transient_escape`。
- 首次实际接触 3.659000 s；相对规划时刻 -0.011000 s。观察窗起点 3.659000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0810，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.058 s，最长保持 0.104 s。
- 碰撞前相对法向/切向速度 1.13218/0.00072 m/s；alpha=-0.03333 rad，alpha_dot=0.24545 rad/s。
- 接触后摆角峰值 0.95724 rad，在 t−t_c=2.0000 s；位置 RMS=0.13769 m，饱和标记=False。
- [完整状态 JSON](trials/v1.5_r11_c5_late_lift_ablation.json) · [完整时序 NPZ](trials/v1.5_r11_c5_late_lift_ablation.npz) · [诊断 PNG](failure_figures/v1.5_r11_c5_late_lift_ablation.png) · [PDF](failure_figures/v1.5_r11_c5_late_lift_ablation.pdf)

## v1.5_r12_legacy

- 方法 `legacy`，目标速度 1.5 m/s，repeat=12，seed=20260714，结果 `transient_escape`。
- 首次实际接触 3.663000 s；相对规划时刻 -0.007000 s。观察窗起点 3.663000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0615，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.059 s，最长保持 0.064 s。
- 碰撞前相对法向/切向速度 1.24940/-0.00152 m/s；alpha=0.00212 rad，alpha_dot=2.37808 rad/s。
- 接触后摆角峰值 0.48702 rad，在 t−t_c=0.3230 s；位置 RMS=0.12521 m，饱和标记=True。
- [完整状态 JSON](trials/v1.5_r12_legacy.json) · [完整时序 NPZ](trials/v1.5_r12_legacy.npz) · [诊断 PNG](failure_figures/v1.5_r12_legacy.png) · [PDF](failure_figures/v1.5_r12_legacy.pdf)

## v1.5_r12_c5_late_lift_ablation

- 方法 `c5_late_lift_ablation`，目标速度 1.5 m/s，repeat=12，seed=20260714，结果 `transient_escape`。
- 首次实际接触 3.662000 s；相对规划时刻 -0.008000 s。观察窗起点 3.662000 s，时长 2.0 s。
- 观察到的失败条件：Contact not retained in terminal 0.5s window。
- 几何接触占比 0.8806，末端占比 0.0000；脱离 3 次，复接 2 次，首次保持 0.057 s，最长保持 1.663 s。
- 碰撞前相对法向/切向速度 1.21980/-0.00103 m/s；alpha=-0.02245 rad，alpha_dot=0.09722 rad/s。
- 接触后摆角峰值 0.93519 rad，在 t−t_c=1.4780 s；位置 RMS=0.12012 m，饱和标记=False。
- [完整状态 JSON](trials/v1.5_r12_c5_late_lift_ablation.json) · [完整时序 NPZ](trials/v1.5_r12_c5_late_lift_ablation.npz) · [诊断 PNG](failure_figures/v1.5_r12_c5_late_lift_ablation.png) · [PDF](failure_figures/v1.5_r12_c5_late_lift_ablation.pdf)

## v1.5_r13_c5_late_lift_ablation

- 方法 `c5_late_lift_ablation`，目标速度 1.5 m/s，repeat=13，seed=20260714，结果 `transient_escape`。
- 首次实际接触 3.674000 s；相对规划时刻 0.004000 s。观察窗起点 3.674000 s，时长 2.0 s。
- 观察到的失败条件：Contact not retained in terminal 0.5s window。
- 几何接触占比 0.8781，末端占比 0.0000；脱离 3 次，复接 2 次，首次保持 0.051 s，最长保持 1.686 s。
- 碰撞前相对法向/切向速度 1.28324/-0.00274 m/s；alpha=0.01745 rad，alpha_dot=-0.10135 rad/s。
- 接触后摆角峰值 0.92070 rad，在 t−t_c=1.4630 s；位置 RMS=0.11999 m，饱和标记=False。
- [完整状态 JSON](trials/v1.5_r13_c5_late_lift_ablation.json) · [完整时序 NPZ](trials/v1.5_r13_c5_late_lift_ablation.npz) · [诊断 PNG](failure_figures/v1.5_r13_c5_late_lift_ablation.png) · [PDF](failure_figures/v1.5_r13_c5_late_lift_ablation.pdf)

## v1.5_r14_c5_late_lift_ablation

- 方法 `c5_late_lift_ablation`，目标速度 1.5 m/s，repeat=14，seed=20260714，结果 `transient_escape`。
- 首次实际接触 3.669000 s；相对规划时刻 -0.001000 s。观察窗起点 3.669000 s，时长 2.0 s。
- 观察到的失败条件：Contact not retained in terminal 0.5s window。
- 几何接触占比 0.8791，末端占比 0.0000；脱离 3 次，复接 2 次，首次保持 0.054 s，最长保持 1.676 s。
- 碰撞前相对法向/切向速度 1.28528/-0.00157 m/s；alpha=0.00145 rad，alpha_dot=-0.03387 rad/s。
- 接触后摆角峰值 0.92559 rad，在 t−t_c=1.4690 s；位置 RMS=0.12006 m，饱和标记=False。
- [完整状态 JSON](trials/v1.5_r14_c5_late_lift_ablation.json) · [完整时序 NPZ](trials/v1.5_r14_c5_late_lift_ablation.npz) · [诊断 PNG](failure_figures/v1.5_r14_c5_late_lift_ablation.png) · [PDF](failure_figures/v1.5_r14_c5_late_lift_ablation.pdf)

## v1.5_r15_c5_late_lift_ablation

- 方法 `c5_late_lift_ablation`，目标速度 1.5 m/s，repeat=15，seed=20260714，结果 `transient_escape`。
- 首次实际接触 3.678000 s；相对规划时刻 0.008000 s。观察窗起点 3.678000 s，时长 2.0 s。
- 观察到的失败条件：Contact not retained in terminal 0.5s window。
- 几何接触占比 0.8746，末端占比 0.0000；脱离 3 次，复接 2 次，首次保持 0.048 s，最长保持 1.677 s。
- 碰撞前相对法向/切向速度 1.34026/-0.00495 m/s；alpha=0.03284 rad，alpha_dot=-0.17631 rad/s。
- 接触后摆角峰值 0.92442 rad，在 t−t_c=1.4590 s；位置 RMS=0.12000 m，饱和标记=False。
- [完整状态 JSON](trials/v1.5_r15_c5_late_lift_ablation.json) · [完整时序 NPZ](trials/v1.5_r15_c5_late_lift_ablation.npz) · [诊断 PNG](failure_figures/v1.5_r15_c5_late_lift_ablation.png) · [PDF](failure_figures/v1.5_r15_c5_late_lift_ablation.pdf)

## v1.75_r00_c5_continuous

- 方法 `c5_continuous`，目标速度 1.75 m/s，repeat=0，seed=20260714，结果 `transient_escape`。
- 首次实际接触 3.290000 s；相对规划时刻 -0.000000 s。观察窗起点 3.290000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0525，末端占比 0.0000；脱离 3 次，复接 2 次，首次保持 0.049 s，最长保持 0.049 s。
- 碰撞前相对法向/切向速度 1.56301/-0.00162 m/s；alpha=0.02112 rad，alpha_dot=0.08216 rad/s。
- 接触后摆角峰值 0.56055 rad，在 t−t_c=0.9540 s；位置 RMS=0.12714 m，饱和标记=False。
- [完整状态 JSON](trials/v1.75_r00_c5_continuous.json) · [完整时序 NPZ](trials/v1.75_r00_c5_continuous.npz) · [诊断 PNG](failure_figures/v1.75_r00_c5_continuous.png) · [PDF](failure_figures/v1.75_r00_c5_continuous.pdf)

## v1.75_r01_legacy

- 方法 `legacy`，目标速度 1.75 m/s，repeat=1，seed=20260714，结果 `transient_escape`。
- 首次实际接触 3.291000 s；相对规划时刻 0.001000 s。观察窗起点 3.291000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0535，末端占比 0.0000；脱离 3 次，复接 2 次，首次保持 0.050 s，最长保持 0.050 s。
- 碰撞前相对法向/切向速度 1.48358/-0.00229 m/s；alpha=0.07283 rad，alpha_dot=3.98718 rad/s。
- 接触后摆角峰值 0.35436 rad，在 t−t_c=0.1510 s；位置 RMS=0.12675 m，饱和标记=True。
- [完整状态 JSON](trials/v1.75_r01_legacy.json) · [完整时序 NPZ](trials/v1.75_r01_legacy.npz) · [诊断 PNG](failure_figures/v1.75_r01_legacy.png) · [PDF](failure_figures/v1.75_r01_legacy.pdf)

## v1.75_r01_c5_continuous

- 方法 `c5_continuous`，目标速度 1.75 m/s，repeat=1，seed=20260714，结果 `transient_escape`。
- 首次实际接触 3.298000 s；相对规划时刻 0.008000 s。观察窗起点 3.298000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0490，末端占比 0.0000；脱离 3 次，复接 2 次，首次保持 0.044 s，最长保持 0.044 s。
- 碰撞前相对法向/切向速度 1.47559/-0.00684 m/s；alpha=0.05340 rad，alpha_dot=0.13731 rad/s。
- 接触后摆角峰值 0.57287 rad，在 t−t_c=0.9470 s；位置 RMS=0.12713 m，饱和标记=False。
- [完整状态 JSON](trials/v1.75_r01_c5_continuous.json) · [完整时序 NPZ](trials/v1.75_r01_c5_continuous.npz) · [诊断 PNG](failure_figures/v1.75_r01_c5_continuous.png) · [PDF](failure_figures/v1.75_r01_c5_continuous.pdf)

## v1.75_r02_c5_continuous

- 方法 `c5_continuous`，目标速度 1.75 m/s，repeat=2，seed=20260714，结果 `transient_escape`。
- 首次实际接触 3.299000 s；相对规划时刻 0.009000 s。观察窗起点 3.299000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0580，末端占比 0.0000；脱离 3 次，复接 2 次，首次保持 0.042 s，最长保持 0.053 s。
- 碰撞前相对法向/切向速度 1.44617/-0.00846 m/s；alpha=0.05822 rad，alpha_dot=0.20973 rad/s。
- 接触后摆角峰值 0.53466 rad，在 t−t_c=0.9350 s；位置 RMS=0.12676 m，饱和标记=False。
- [完整状态 JSON](trials/v1.75_r02_c5_continuous.json) · [完整时序 NPZ](trials/v1.75_r02_c5_continuous.npz) · [诊断 PNG](failure_figures/v1.75_r02_c5_continuous.png) · [PDF](failure_figures/v1.75_r02_c5_continuous.pdf)

## v1.75_r03_c5_continuous

- 方法 `c5_continuous`，目标速度 1.75 m/s，repeat=3，seed=20260714，结果 `transient_escape`。
- 首次实际接触 3.284000 s；相对规划时刻 -0.006000 s。观察窗起点 3.284000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0555，末端占比 0.0000；脱离 3 次，复接 2 次，首次保持 0.052 s，最长保持 0.052 s。
- 碰撞前相对法向/切向速度 1.59463/-0.00213 m/s；alpha=-0.00386 rad，alpha_dot=0.01084 rad/s。
- 接触后摆角峰值 0.55113 rad，在 t−t_c=0.9600 s；位置 RMS=0.12723 m，饱和标记=False。
- [完整状态 JSON](trials/v1.75_r03_c5_continuous.json) · [完整时序 NPZ](trials/v1.75_r03_c5_continuous.npz) · [诊断 PNG](failure_figures/v1.75_r03_c5_continuous.png) · [PDF](failure_figures/v1.75_r03_c5_continuous.pdf)

## v1.75_r06_legacy

- 方法 `legacy`，目标速度 1.75 m/s，repeat=6，seed=20260714，结果 `transient_escape`。
- 首次实际接触 3.284000 s；相对规划时刻 -0.006000 s。观察窗起点 3.284000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0560，末端占比 0.0000；脱离 3 次，复接 2 次，首次保持 0.054 s，最长保持 0.054 s。
- 碰撞前相对法向/切向速度 1.52122/-0.00241 m/s；alpha=0.02200 rad，alpha_dot=2.49611 rad/s。
- 接触后摆角峰值 0.34998 rad，在 t−t_c=0.1560 s；位置 RMS=0.12678 m，饱和标记=True。
- [完整状态 JSON](trials/v1.75_r06_legacy.json) · [完整时序 NPZ](trials/v1.75_r06_legacy.npz) · [诊断 PNG](failure_figures/v1.75_r06_legacy.png) · [PDF](failure_figures/v1.75_r06_legacy.pdf)

## v1.75_r07_legacy

- 方法 `legacy`，目标速度 1.75 m/s，repeat=7，seed=20260714，结果 `transient_escape`。
- 首次实际接触 3.288000 s；相对规划时刻 -0.002000 s。观察窗起点 3.288000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0550，末端占比 0.0000；脱离 3 次，复接 2 次，首次保持 0.052 s，最长保持 0.052 s。
- 碰撞前相对法向/切向速度 1.49505/-0.00229 m/s；alpha=0.04932 rad，alpha_dot=3.34244 rad/s。
- 接触后摆角峰值 0.35272 rad，在 t−t_c=0.1520 s；位置 RMS=0.12684 m，饱和标记=True。
- [完整状态 JSON](trials/v1.75_r07_legacy.json) · [完整时序 NPZ](trials/v1.75_r07_legacy.npz) · [诊断 PNG](failure_figures/v1.75_r07_legacy.png) · [PDF](failure_figures/v1.75_r07_legacy.pdf)

## v1.75_r07_c5_continuous

- 方法 `c5_continuous`，目标速度 1.75 m/s，repeat=7，seed=20260714，结果 `transient_escape`。
- 首次实际接触 3.295000 s；相对规划时刻 0.005000 s。观察窗起点 3.295000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0515，末端占比 0.0000；脱离 3 次，复接 2 次，首次保持 0.046 s，最长保持 0.046 s。
- 碰撞前相对法向/切向速度 1.50572/-0.00422 m/s；alpha=0.04098 rad，alpha_dot=0.12220 rad/s。
- 接触后摆角峰值 0.56269 rad，在 t−t_c=0.9480 s；位置 RMS=0.12716 m，饱和标记=False。
- [完整状态 JSON](trials/v1.75_r07_c5_continuous.json) · [完整时序 NPZ](trials/v1.75_r07_c5_continuous.npz) · [诊断 PNG](failure_figures/v1.75_r07_c5_continuous.png) · [PDF](failure_figures/v1.75_r07_c5_continuous.pdf)

## v1.75_r08_legacy

- 方法 `legacy`，目标速度 1.75 m/s，repeat=8，seed=20260714，结果 `transient_escape`。
- 首次实际接触 3.282000 s；相对规划时刻 -0.008000 s。观察窗起点 3.282000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0710，末端占比 0.0000；脱离 3 次，复接 2 次，首次保持 0.055 s，最长保持 0.067 s。
- 碰撞前相对法向/切向速度 1.57434/-0.00275 m/s；alpha=0.01009 rad，alpha_dot=2.00199 rad/s。
- 接触后摆角峰值 0.35256 rad，在 t−t_c=0.1630 s；位置 RMS=0.12642 m，饱和标记=True。
- [完整状态 JSON](trials/v1.75_r08_legacy.json) · [完整时序 NPZ](trials/v1.75_r08_legacy.npz) · [诊断 PNG](failure_figures/v1.75_r08_legacy.png) · [PDF](failure_figures/v1.75_r08_legacy.pdf)

## v1.75_r09_legacy

- 方法 `legacy`，目标速度 1.75 m/s，repeat=9，seed=20260714，结果 `transient_escape`。
- 首次实际接触 3.277000 s；相对规划时刻 -0.013000 s。观察窗起点 3.277000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0630，末端占比 0.0000；脱离 3 次，复接 2 次，首次保持 0.058 s，最长保持 0.058 s。
- 碰撞前相对法向/切向速度 1.52010/-0.00418 m/s；alpha=-0.02032 rad，alpha_dot=0.94789 rad/s。
- 接触后摆角峰值 0.34763 rad，在 t−t_c=0.1640 s；位置 RMS=0.12674 m，饱和标记=True。
- [完整状态 JSON](trials/v1.75_r09_legacy.json) · [完整时序 NPZ](trials/v1.75_r09_legacy.npz) · [诊断 PNG](failure_figures/v1.75_r09_legacy.png) · [PDF](failure_figures/v1.75_r09_legacy.pdf)

## v1.75_r10_legacy

- 方法 `legacy`，目标速度 1.75 m/s，repeat=10，seed=20260714，结果 `transient_escape`。
- 首次实际接触 3.283000 s；相对规划时刻 -0.007000 s。观察窗起点 3.283000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0575，末端占比 0.0000；脱离 3 次，复接 2 次，首次保持 0.055 s，最长保持 0.055 s。
- 碰撞前相对法向/切向速度 1.52224/-0.00257 m/s；alpha=0.01513 rad，alpha_dot=2.26695 rad/s。
- 接触后摆角峰值 0.35055 rad，在 t−t_c=0.1570 s；位置 RMS=0.12680 m，饱和标记=True。
- [完整状态 JSON](trials/v1.75_r10_legacy.json) · [完整时序 NPZ](trials/v1.75_r10_legacy.npz) · [诊断 PNG](failure_figures/v1.75_r10_legacy.png) · [PDF](failure_figures/v1.75_r10_legacy.pdf)

## v1.75_r10_c5_continuous

- 方法 `c5_continuous`，目标速度 1.75 m/s，repeat=10，seed=20260714，结果 `transient_escape`。
- 首次实际接触 3.290000 s；相对规划时刻 -0.000000 s。观察窗起点 3.290000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0535，末端占比 0.0000；脱离 3 次，复接 2 次，首次保持 0.049 s，最长保持 0.049 s。
- 碰撞前相对法向/切向速度 1.55326/-0.00166 m/s；alpha=0.02084 rad，alpha_dot=0.09094 rad/s。
- 接触后摆角峰值 0.55841 rad，在 t−t_c=0.9530 s；位置 RMS=0.12713 m，饱和标记=False。
- [完整状态 JSON](trials/v1.75_r10_c5_continuous.json) · [完整时序 NPZ](trials/v1.75_r10_c5_continuous.npz) · [诊断 PNG](failure_figures/v1.75_r10_c5_continuous.png) · [PDF](failure_figures/v1.75_r10_c5_continuous.pdf)

## v1.75_r13_c5_continuous

- 方法 `c5_continuous`，目标速度 1.75 m/s，repeat=13，seed=20260714，结果 `transient_escape`。
- 首次实际接触 3.294000 s；相对规划时刻 0.004000 s。观察窗起点 3.294000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0585，末端占比 0.0000；脱离 3 次，复接 2 次，首次保持 0.046 s，最长保持 0.048 s。
- 碰撞前相对法向/切向速度 1.51697/-0.00362 m/s；alpha=0.03807 rad，alpha_dot=0.16081 rad/s。
- 接触后摆角峰值 0.54020 rad，在 t−t_c=0.9420 s；位置 RMS=0.12678 m，饱和标记=False。
- [完整状态 JSON](trials/v1.75_r13_c5_continuous.json) · [完整时序 NPZ](trials/v1.75_r13_c5_continuous.npz) · [诊断 PNG](failure_figures/v1.75_r13_c5_continuous.png) · [PDF](failure_figures/v1.75_r13_c5_continuous.pdf)

## v1.75_r14_c5_continuous

- 方法 `c5_continuous`，目标速度 1.75 m/s，repeat=14，seed=20260714，结果 `transient_escape`。
- 首次实际接触 3.297000 s；相对规划时刻 0.007000 s。观察窗起点 3.297000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0575，末端占比 0.0000；脱离 3 次，复接 2 次，首次保持 0.044 s，最长保持 0.048 s。
- 碰撞前相对法向/切向速度 1.49407/-0.00621 m/s；alpha=0.05040 rad，alpha_dot=0.16242 rad/s。
- 接触后摆角峰值 0.54173 rad，在 t−t_c=0.9390 s；位置 RMS=0.12685 m，饱和标记=False。
- [完整状态 JSON](trials/v1.75_r14_c5_continuous.json) · [完整时序 NPZ](trials/v1.75_r14_c5_continuous.npz) · [诊断 PNG](failure_figures/v1.75_r14_c5_continuous.png) · [PDF](failure_figures/v1.75_r14_c5_continuous.pdf)

## v1.75_r15_legacy

- 方法 `legacy`，目标速度 1.75 m/s，repeat=15，seed=20260714，结果 `transient_escape`。
- 首次实际接触 3.286000 s；相对规划时刻 -0.004000 s。观察窗起点 3.286000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0635，末端占比 0.0000；脱离 3 次，复接 2 次，首次保持 0.053 s，最长保持 0.054 s。
- 碰撞前相对法向/切向速度 1.48824/-0.00239 m/s；alpha=0.03527 rad，alpha_dot=2.96446 rad/s。
- 接触后摆角峰值 0.35427 rad，在 t−t_c=0.1610 s；位置 RMS=0.12654 m，饱和标记=True。
- [完整状态 JSON](trials/v1.75_r15_legacy.json) · [完整时序 NPZ](trials/v1.75_r15_legacy.npz) · [诊断 PNG](failure_figures/v1.75_r15_legacy.png) · [PDF](failure_figures/v1.75_r15_legacy.pdf)

## v1.75_r15_c5_continuous

- 方法 `c5_continuous`，目标速度 1.75 m/s，repeat=15，seed=20260714，结果 `transient_escape`。
- 首次实际接触 3.293000 s；相对规划时刻 0.003000 s。观察窗起点 3.293000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0655，末端占比 0.0000；脱离 3 次，复接 2 次，首次保持 0.047 s，最长保持 0.062 s。
- 碰撞前相对法向/切向速度 1.51658/-0.00279 m/s；alpha=0.03364 rad，alpha_dot=0.16339 rad/s。
- 接触后摆角峰值 0.51782 rad，在 t−t_c=0.9350 s；位置 RMS=0.12665 m，饱和标记=False。
- [完整状态 JSON](trials/v1.75_r15_c5_continuous.json) · [完整时序 NPZ](trials/v1.75_r15_c5_continuous.npz) · [诊断 PNG](failure_figures/v1.75_r15_c5_continuous.png) · [PDF](failure_figures/v1.75_r15_c5_continuous.pdf)

## v1.5_r04_c5_lift_shape_diagnostic

- 方法 `c5_lift_shape_diagnostic`，目标速度 1.5 m/s，repeat=4，seed=20260714，结果 `transient_escape`。
- 首次实际接触 3.663000 s；相对规划时刻 -0.007000 s。观察窗起点 3.663000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0510，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.057 s，最长保持 0.057 s。
- 碰撞前相对法向/切向速度 1.19816/-0.00025 m/s；alpha=-0.01712 rad，alpha_dot=0.23205 rad/s。
- 接触后摆角峰值 0.72532 rad，在 t−t_c=0.9870 s；位置 RMS=0.12610 m，饱和标记=False。
- [完整状态 JSON](trials/v1.5_r04_c5_lift_shape_diagnostic.json) · [完整时序 NPZ](trials/v1.5_r04_c5_lift_shape_diagnostic.npz) · [诊断 PNG](failure_figures/v1.5_r04_c5_lift_shape_diagnostic.png) · [PDF](failure_figures/v1.5_r04_c5_lift_shape_diagnostic.pdf)

## v1.5_r11_c5_lift_shape_diagnostic

- 方法 `c5_lift_shape_diagnostic`，目标速度 1.5 m/s，repeat=11，seed=20260714，结果 `transient_escape`。
- 首次实际接触 3.659000 s；相对规划时刻 -0.011000 s。观察窗起点 3.659000 s，时长 2.0 s。
- 观察到的失败条件：Exited Phase2 lock region by end of first-contact+0.6s; Geometric contact fraction below 0.8 over actual first-contact+2s; Contact not retained in terminal 0.5s window。
- 几何接触占比 0.0810，末端占比 0.0000；脱离 2 次，复接 1 次，首次保持 0.058 s，最长保持 0.104 s。
- 碰撞前相对法向/切向速度 1.13218/0.00072 m/s；alpha=-0.03333 rad，alpha_dot=0.24545 rad/s。
- 接触后摆角峰值 0.57295 rad，在 t−t_c=0.9730 s；位置 RMS=0.12566 m，饱和标记=False。
- [完整状态 JSON](trials/v1.5_r11_c5_lift_shape_diagnostic.json) · [完整时序 NPZ](trials/v1.5_r11_c5_lift_shape_diagnostic.npz) · [诊断 PNG](failure_figures/v1.5_r11_c5_lift_shape_diagnostic.png) · [PDF](failure_figures/v1.5_r11_c5_lift_shape_diagnostic.pdf)
