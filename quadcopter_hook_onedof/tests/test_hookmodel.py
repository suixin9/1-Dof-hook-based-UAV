import mujoco
import glfw
import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation
import sys

# 添加项目路径
current_dir = Path(__file__).parent.parent
sys.path.insert(0, str(current_dir.parent))

# 导入控制器
from quadcopter_hook_onedof.ctrl.RobustGeomControl import RobustGeomControl

# 获取模型文件的绝对路径
model_path = current_dir / "assets" / "hook_scenario.xml"

print(f"加载模型: {model_path}")
print(f"模型文件是否存在: {model_path.exists()}")

try:
    # 加载模型
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    
    print("✓ 模型加载成功！")
    print(f"模型自由度: {model.nq}")
    print()
    
    # 初始化 GLFW
    if not glfw.init():
        raise RuntimeError("Failed to initialize GLFW")
    
    print("初始化 OpenGL 窗口...")
    
    # 创建窗口
    glfw.window_hint(glfw.SAMPLES, 4)
    window = glfw.create_window(1200, 900, "MuJoCo Hook Scenario", None, None)
    
    if not window:
        glfw.terminate()
        raise RuntimeError("Failed to create GLFW window")
    
    glfw.make_context_current(window)
    glfw.swap_interval(1)
    
    # 初始化可视化数据结构
    cam = mujoco.MjvCamera()
    cam.azimuth, cam.elevation = 120, -25
    cam.lookat = np.array([0., 0., 0.8])
    cam.distance = 2.5
    
    opt = mujoco.MjvOption()
    scn = mujoco.MjvScene(model, maxgeom=100)
    con = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_100)
    
    print("✓ OpenGL 窗口已打开")
    print("初始化控制器...")
    
    # 先运行一步以初始化传感器
    mujoco.mj_step(model, data)
    
    # 初始化控制器
    controller = RobustGeomControl(model, data, drone_type='large_quad')
    
    # 设置初始位置和姿态
    initial_height = 1.5
    initial_pos = np.array([0.0, 0.0, initial_height])
    initial_quat = np.array([0, 0, 0, 1])  # 不旋转的四元数 (x,y,z,w)
    
    # 设置初始状态
    data.qpos[0:3] = initial_pos
    data.qpos[3:7] = initial_quat
    data.qpos[7] = 0  # 钩子角度
    data.qpos[8:11] = [0, 0, 0.64]  # 载荷初始位置
    data.qpos[11:15] = np.array([0, 0, 0, 1])  # 载荷四元数
    
    # 清空速度
    data.qvel[:] = 0
    
    print(f"初始位置: {initial_pos}")
    print("按 ESC 或关闭窗口退出")
    print()
    
    # 仿真参数
    simtime = 0.0
    sim_duration = 30.0  # 运行30秒
    graphics_step = 0.02  # 每 0.02 秒渲染一帧
    print_interval = 1.0  # 每秒打印一次
    last_print_time = 0.0
    last_render_time = 0.0
    
    # 目标悬停位置
    target_pos = initial_pos.copy()
    target_rpy = np.array([0, 0, 0])  # 不转动
    
    # 主循环
    while not glfw.window_should_close(window):
        # 获取当前状态
        pos = data.qpos[0:3]
        quat = data.xquat[1, :]  # 无人机的四元数
        vel = data.qvel[0:3]
        ang_vel = data.sensordata[0:3]  # 角速度来自传感器
        
        # 使用控制器计算控制输入（位置控制）
        data.ctrl = controller.compute_pos_control(pos, quat, vel, ang_vel, 
                                                    target_pos, target_rpy=target_rpy)
        
        # 执行仿真步
        mujoco.mj_step(model, data)
        simtime = data.time
        
        # 根据时间差渲染（更可靠）
        if simtime - last_render_time >= graphics_step:
            # 更新场景
            mujoco.mjv_updateScene(model, data, opt, pert=None, cam=cam, 
                                  catmask=mujoco.mjtCatBit.mjCAT_ALL, scn=scn)
            
            # 获取窗口大小并创建视口
            viewport = mujoco.MjrRect(0, 0, 0, 0)
            viewport.width, viewport.height = glfw.get_framebuffer_size(window)
            
            # 渲染
            mujoco.mjr_render(viewport, scn, con)
            
            # 交换缓冲区并处理事件
            glfw.swap_buffers(window)
            glfw.poll_events()
            
            last_render_time = simtime
        
        # 每秒打印一次进度
        if simtime - last_print_time >= print_interval:
            drone_pos = data.qpos[:3]
            load_pos = data.qpos[8:11]
            print(f"时间: {simtime:6.2f}s | 无人机: [{drone_pos[0]:7.3f}, {drone_pos[1]:7.3f}, {drone_pos[2]:7.3f}] | 载荷: [{load_pos[0]:7.3f}, {load_pos[1]:7.3f}, {load_pos[2]:7.3f}]")
            last_print_time = simtime
        
        # 停止条件
        if simtime > sim_duration or glfw.window_should_close(window):
            break
    
    glfw.terminate()
    print()
    print("✓ 仿真和可视化完成！")
            
except FileNotFoundError as e:
    print(f"✗ 错误: 找不到模型文件")
    print(f"  期望路径: {model_path}")
except ImportError as e:
    print(f"✗ 导入错误: {e}")
    print("  确保你在项目虚拟环境中运行此脚本")
except RuntimeError as e:
    print(f"✗ 运行时错误: {e}")
except Exception as e:
    print(f"✗ 出错: {e}")
    print(f"  错误类型: {type(e).__name__}")
    import traceback
    traceback.print_exc()
finally:
    try:
        glfw.terminate()
    except:
        pass