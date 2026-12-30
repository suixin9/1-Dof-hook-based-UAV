# 钩尖与机体质心规划轨迹试版

数据来源：`tests/data/simu_phase1_hook_tip_flatness.pickle` 中同一次 Phase-1 规划比较的 `hook_tip_flatness` 与 `baseline_com` 参考。蓝线是规划钩尖位置，橙线是这条钩尖规划映射得到的无人机质心参考，灰色虚线是只规划无人机质心的基线参考；三者均为**规划轨迹**，不是实测/闭环跟踪位置。画到共同的计划接触事件 `t_c=3.67 s`，接触区用等比例 X–Z 坐标放大。红色星形为规划使用的载荷挂钩参考点。细灰色竖虚线连接同一计划时刻的钩尖和映射质心。

此试版使用已有 Phase-1 论文实验数据，不对应后来的 35 g / 1.5 m/s 视频工况；不能把两组实验的轨迹当成同一运行。左图为了充分显示整个接近过程，X、Z 绘图比例不同；右图 X–Z 比例相同，适合判断接触区几何距离。

`hook_tip_mapped_com_vs_com_only.pdf` 是矢量图，PNG 为 300 dpi 预览，`planned_trajectories_precontact.csv` 保存图中参考数据。

复现：

```bash
cd /home/sx/quadrotor-hook-1DoF
/home/sx/hook_env/bin/python -m quadcopter_hook_onedof.tests.plot_tip_and_com_trajectory_preview
```
