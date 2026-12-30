# 最小闭合圆环｜论文抓取对照

使用上一步闭合圆环，内径 **20 mm**，扣除机载钩尖半径后的有效半径为 **5 mm**。固定 1.00 m 接近距离、1.33 s 动态接近时间和 1.50 m/s 名义终速。终速分别施加在动态 CoM 和 HT-PVA 的规划对象上。CoM 悬停沿用已修正的低速策略，在环前完成对准再插入。三种方法共享冻结控制器、模型力学参数、0.5 ms 步长和原任务成功判据。名义预检中三种方法均成功。

正式对照使用上次论文实验冻结的 50 组初始状态，每组在准确目标和带噪目标两种条件下各执行三种方法，共 300 条记录。每条带噪轨迹在规划前给目标的 \(y,z\) 各加一个独立的 \(U[-3,3]\) mm 估计偏差，单次运行内保持该偏差，三种方法使用完全相同的样本。新噪声种子为 20261208。环的真实初始位姿不变，接触后按实际载荷位姿计算真实目标平面。带噪和准确目标对照使用同一环，相减可以区分本次新增噪声的影响。 [冻结协议](protocol.json) · [配对样本](paired_samples.csv) · [名义预检](nominal.csv)

## 成功率与失败位置

| 方法 | 准确目标 | 带噪目标 | 变化 |
| --- | ---: | ---: | ---: |
| CoM 悬停 | 44/50（88%） | 31/50（62%） | −26 个百分点 |
| CoM 不悬停 | 50/50（100%） | 42/50（84%） | −16 个百分点 |
| HT-PVA 不悬停 | 50/50（100%） | 50/50（100%） | 0 个百分点 |

带噪时，HT-PVA 与动态 CoM 共有 **42 组同时成功、8 组仅 HT-PVA 成功**，没有仅 CoM 成功或双失败。动态 CoM 的 8 个失败样本在准确目标下都成功。观测到的 50/50 适用于这批样本，精确二项 95% 区间约为 92.9%–100%。本轮达到“动态 CoM 成功率下降、HT-PVA 在本批保持”的结果，悬停组出现更多失败，三项目标没有同时实现。 [成功统计与区间](success_summary.csv) · [配对对照](paired_comparison.csv)

- **CoM 不悬停**的 8 次失败全部发生在向下的目标偏差（约 −2.94 至 −1.92 mm）。5 次首次穿越在有效圆域外，另 3 次没有可辨识的向前过平面。8 次都有钩间接触，均未达到起吊高度。
- **CoM 悬停**在两种条件下有同样的 6 组对准超时。加噪后另有 13 组接触后未达到起吊高度，首次穿越均在圆域外，且这 13 组的竖向估计偏差都是正值（约 +1.13 至 +2.98 mm）。这与该环的悬停试飞路线本身采用向上 4.5 mm 的几何入孔偏置相符，向上估计误差进一步压缩了上边缘的裕量。该关联来自此批数据。
- **HT-PVA** 带噪组有 47/50 首穿在有效圆域内，50/50 最终成功。带噪动态 CoM 则有 28/50 首穿在内、42/50 成功。几何入孔和持续挂接起吊分别统计。 [逐次试验](trials.csv)

带噪成功试验中，悬停、动态 CoM、HT-PVA 的平均总时间分别为 **9.801、2.271、2.385 s**，峰值接触力均值为 **0.86、6.54、11.05 N**。HT-PVA 的成功次数较高，但平均峰值接触力也较大。原始日志没有 MuJoCo 数值警告。

## 论文表与复现

- 带噪主表 [成功率 CSV](noisy/table_I_grasping_success_rate.csv) · [任务时间 CSV](noisy/table_II_task_completion_time.csv) · [抓取性能 CSV](noisy/table_III_grasping_performance.csv)
- 带噪三线表 [成功率 TeX](noisy/table_I_grasping_success_rate.tex) · [任务时间 TeX](noisy/table_II_task_completion_time.tex) · [抓取性能 TeX](noisy/table_III_grasping_performance.tex)
- [准确目标对照表](clean/) · [原始仿真与实际执行参考](raw/) · [悬停路线预检](preflight/) · [圆环 XML](../g3_closed_ring_quickcheck_20261208/G3_payload_ring.xml) · [复现脚本](../../run_closed_ring_paper_trials.py)

在项目目录运行以下命令到新目录。

~~~bash
out=tests/results/g3_closed_ring_paper_reproduced
export PYTHONPATH=.. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
/home/sx/hook_env/bin/python tests/run_closed_ring_paper_trials.py prepare --output "$out"
/home/sx/hook_env/bin/python tests/run_closed_ring_paper_trials.py nominal --output "$out"
/home/sx/hook_env/bin/python tests/run_closed_ring_paper_trials.py run --output "$out" --workers 14
~~~
