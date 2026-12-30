# 1-Dof hook-based UAV

## 仿真与动态抓取研究

**HookTrans 下一篇论文研究：** [Phase 0 被动挂钩运输动力学与规划需求分析（完整实验、图表和下一阶段决策）](quadcopter_hook_onedof/tests/results/hooktrans_phase0_20261230/README.md)。

项目实现四旋翼单自由度挂钩的轨迹规划、动力学控制、接触仿真及动态抓取实验。源项目为 [AIMotionLab-SZTAKI/quadrotor-hook-1DoF](https://github.com/AIMotionLab-SZTAKI/quadrotor-hook-1DoF)。

- [轨迹规划](quadcopter_hook_onedof/planning/)、[控制器](quadcopter_hook_onedof/ctrl/)、[仿真模型](quadcopter_hook_onedof/assets/)
- [分析工具](quadcopter_hook_onedof/analysis/)、[SITL 验证](quadcopter_hook_onedof/sitl/)、[测试和实验脚本](quadcopter_hook_onedof/tests/)
- [轨迹导出与验证](quadcopter_hook_onedof/trajectories/README.md)、[论文图表和数据](quadcopter_hook_onedof/paper_raw_figures/README.md)
- [最终抓取实验](quadcopter_hook_onedof/tests/results/paper_final_grasping_20261208/README.md)、[钩口尺寸验证](quadcopter_hook_onedof/tests/results/hook_aperture_validation_20261208/README.md)、[扰动抓取](quadcopter_hook_onedof/tests/results/g3_disturbed_grasping_20261208/README.md)、[接触边界](quadcopter_hook_onedof/tests/results/g3_contact_boundaries_20261208/README.md)
- [全部实验结果](quadcopter_hook_onedof/tests/results/)、[开题报告素材](opening_report_materials/)

GitHub 包含源代码、实验报告、汇总及图表数据。原始批量仿真文件（NPZ）、部分大型 Pickle、PX4/ROS 运行日志、逐帧渲染以及构建产物保存在本地工作站。涉及这些数据的复现脚本需要使用本地原始数据或重新运行相应实验。详细排除范围见 [.gitignore](.gitignore)。

## Payload grasping and transportation by a quadrotor with a hook-based manipulator

Offline Hook-tip reference export (CSV, contact metadata and plots):
[usage and validation](quadcopter_hook_onedof/trajectories/README.md).

### Installation
To install this repository, first open a terminal and run the following commands:
```
$ git clone https://github.com/suixin9/1-Dof-hook-based-UAV.git
$ cd 1-Dof-hook-based-UAV/
```
Now create a virtual environment:
```
$ python3 -m venv venv
```
Activate it:
```
$ source venv/bin/activate
```
Install the necessary packages
```
$ pip install -e .
```
To run the trajectory optimizations, a valid Mosek licence is needed.
To test the installation run a script, e.g.
```
$ cd quadcopter_hook_onedof/tests/
$ python3 test_transportation.py
```

## 钩杆设计核对版 v1

本版用于外形核对和接头试配，尚未验证实际承重能力。

- [下载全部设计文件 ZIP](designs/hook-v1/hook_files.zip)
- [外形预览](designs/hook-v1/preview.png)
- [PDF 核对图](designs/hook-v1/review_drawing.pdf)
- [STEP 模型](designs/hook-v1/hook_review.step)
- [整件打印 STL](designs/hook-v1/hook_review.stl)
- [接头试打印 STL](designs/hook-v1/connector_test.stl)
- [尺寸及设计假设](designs/hook-v1/说明.txt)
- [CadQuery 建模源码](designs/hook-v1/build.py)

点击文件后，使用 GitHub 文件页右上方的 **Download raw file** 下载按钮。也可在仓库首页点击 **Code → Download ZIP** 下载整个仓库。

![模型预览](designs/hook-v1/preview.png)

单位为 mm。单耳接口参考用户提供的厂家图；直杆直径10、长度400；半圆钩外宽67、钩子区域高110；整件总高551.5。接头与杆一体成型，无M10×1.25内螺纹。顶端圆角、打印补偿及生产公差未最终确认。

建议先打印接头试配件，再确定材料、打印方向、打印设备尺寸及是否分段。PDF 为设计核对图，不是最终承重生产图。

## 32CB 双耳支架（平板底座）

去除底座十字凸起、安装孔和中间销轴。

- [全部文件 ZIP](designs/32cb-flat-v1/32cb_flat_files.zip)
- [尺寸说明](designs/32cb-flat-v1/README.md)
- [STEP](designs/32cb-flat-v1/32cb_flat.step) / [STL](designs/32cb-flat-v1/32cb_flat.stl)

![32CB 支架预览](designs/32cb-flat-v1/preview.png)

图片未标明的底板厚度、另一边长度和圆角为暂定，详见尺寸说明。

## 电池底座与双耳支架一体件 v3（最新版，板厚2 mm）

电池板由1 mm向上加厚至2 mm，其余保持v2设计：中央三个细槽填实、无叠加加强底座、双耳直接连接底面。双耳、销孔、其他孔槽的位置和尺寸不变。

- [下载最新版全部文件](designs/battery-clevis-v3/battery_clevis_v3_files.zip)
- [尺寸与验证说明](designs/battery-clevis-v3/README.md)
- [STEP](designs/battery-clevis-v3/battery_with_clevis.step) / [STL](designs/battery-clevis-v3/battery_with_clevis.stl)

![最新一体件预览](designs/battery-clevis-v3/preview.png)

尚未完成承重验证。

历史版本：[v2：板厚1 mm](designs/battery-clevis-v2/README.md)；[v1：有4 mm加强板](designs/battery-clevis-v1/README.md)。
