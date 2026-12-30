import os
import pickle
import time

import mujoco
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation

from quadcopter_hook_onedof.ctrl.RobustGeomControl import RobustGeomControl as BaselineController
from quadcopter_hook_onedof.ctrl.RobustGeomControl_new import RobustGeomControl as ForceCompController
from quadcopter_hook_onedof.assets.logger import Logger
from quadcopter_hook_onedof.planning.fast_hook_trajectory import construct_fast_hook_trajectory


PLOT_T_START = 0.0
PLOT_T_END = 11.0
RUN_ANIMATION = False#simulation
ANIMATION_USE_FORCE_COMP = True 
ALPHA_METRIC_START = 3.7
ALPHA_SETTLING_THRESHOLD = 0.05
ALPHA_SETTLING_HOLD_S = 1.0
# Parameter-scan grid is kept here for quick recovery, but disabled in main().
# K_THETA_LIST = [1.0, 1.5, 2.0, 2.5]
# K_THETAD_LIST = [0.4, 0.6, 0.8, 1.0]


def _first_order_lowpass(signal, cutoff_hz, fs):
    if cutoff_hz <= 0:
        return signal.copy()
    dt = 1.0 / fs
    tau = 1.0 / (2.0 * np.pi * cutoff_hz)
    alpha = dt / (tau + dt)
    y = np.zeros_like(signal)
    y[0] = signal[0]
    for k in range(1, len(signal)):
        y[k] = y[k - 1] + alpha * (signal[k] - y[k - 1])
    return y


def _compute_constraint_force_world_at_site(model, data, site_id):
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jacp, jacr, site_id)
    f_world, *_ = np.linalg.lstsq(jacp.T, data.qfrc_constraint, rcond=None)
    return f_world


def _setup_scenario(model):
    init_pos_load = np.array([0.0, 0.0, 0.64])
    init_yaw_load = 0.0
    target_pos_load = np.array([9.0, 0.0, 0.66])
    load_mass = 0.1
    model.body_mass[4] = load_mass

    pos_ref, vel_ref, yaw_ref, ctrl_type, _ = construct_fast_hook_trajectory(
        init_pos_load=init_pos_load,
        load_yaw=init_yaw_load,
        load_mass=load_mass,
        target_speed=1.5,
        cruise_speed=2.0,
        dt=0.01,
        approach_distance=2.0,
        hook_height_margin=-0.03,
        hook_y_offset=-0.03,
        lift_height=1.0,
        cruise_extra_s=5.69,
        travel_axis="x",
    )
    acc_ref = np.gradient(vel_ref, 0.01, axis=0)
    return pos_ref, vel_ref, acc_ref, yaw_ref, ctrl_type, init_pos_load, init_yaw_load, target_pos_load


def _run_single_experiment(use_force_comp=False, k_theta=None, k_thetad=None):
    model = mujoco.MjModel.from_xml_path("../assets/hook_scenario.xml")
    data = mujoco.MjData(model)

    pos_ref, vel_ref, acc_ref, yaw_ref, ctrl_type, init_pos_load, init_yaw_load, target_pos_load = _setup_scenario(model)

    mujoco.mj_step(model, data)
    if use_force_comp:
        controller = ForceCompController(model, data, drone_type='large_quad', force_lpf_cutoff_hz=8.0, force_clip_n=np.inf)
        if k_theta is not None:
            controller.k_theta = float(k_theta)
        if k_thetad is not None:
            controller.k_thetad = float(k_thetad)
    else:
        controller = BaselineController(model, data, drone_type='large_quad')
    mass = controller.mass

    simulation_step = 0.001
    control_step = 0.01
    fs_ctrl = int(1 / control_step)

    q0 = np.roll(Rotation.from_euler('xyz', [0, 0, yaw_ref[0]]).as_quat(), 1)
    data.qpos[0:8] = np.hstack((pos_ref[0, :], q0, 0))
    data.qpos[8:] = np.hstack((init_pos_load[0:2], 0,
                               np.roll(Rotation.from_euler('xyz', [0, 0, init_yaw_load]).as_quat(), 1)))
    episode_length = (pos_ref.shape[0] - 1) * control_step

    hook_tip_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "hook0_tip")

    t_hist, err_hist, alpha_hist, vel_hist, thrust_hist, active_mass_hist = [], [], [], [], [], []
    constraint_hist, momentum_hist = [], []
    force_used_hist, force_comp_hist, swing_comp_hist, comp_scale_hist = [], [], [], []

    gravity = np.array([0.0, 0.0, -9.81])
    prev_p = None
    prev_u_world = np.zeros(3)
    dp_lpf = np.zeros(3)
    dp_cutoff = 30.0

    for i in range(int(episode_length / control_step)):
        simtime = data.time
        pos = data.qpos[0:3].copy()
        quat = data.xquat[1, :].copy()
        vel = data.qvel[0:3].copy()
        ang_vel = data.sensordata[0:3].copy()
        alpha = float(data.qpos[7])
        dalpha = float(data.qvel[6])

        if i < pos_ref.shape[0]:
            target_pos = pos_ref[i, :]
            target_vel = vel_ref[i, :]
            target_acc = acc_ref[i, :]
            target_rpy = np.array([0, 0, yaw_ref[i]])
        else:
            target_pos = pos_ref[-1, :]
            target_vel = vel_ref[-1, :]
            target_acc = np.zeros(3)
            target_rpy = np.array([0, 0, yaw_ref[-1]])

        ctrl_idx = min(i, len(ctrl_type) - 1)
        ctrl_mode = ctrl_type[ctrl_idx]
        payload_mass = float(ctrl_mode[-5:]) if 'geom_load' in ctrl_mode else 0.0
        phase = "transport" if payload_mass > 0.0 else "free_flight"
        active_mass = mass + payload_mass
        controller.mass = active_mass

        # Momentum observer at control-rate.
        p_now = mass * vel
        if prev_p is None:
            dp = np.zeros(3)
        else:
            dp = (p_now - prev_p) * fs_ctrl
        prev_p = p_now.copy()

        tau = 1.0 / (2.0 * np.pi * dp_cutoff)
        alpha_lpf = control_step / (tau + control_step)
        dp_lpf = dp_lpf + alpha_lpf * (dp - dp_lpf)
        momentum_force_est = dp_lpf - prev_u_world

        if use_force_comp:
            ctrl = controller.compute_pos_control(
                pos, quat, vel, ang_vel, target_pos,
                target_rpy=target_rpy,
                target_vel=target_vel,
                target_acc=target_acc,
                estimated_external_force=momentum_force_est,
                theta=alpha,
                theta_dot=dalpha,
                phase=phase,
            )
        else:
            ctrl = controller.compute_pos_control(pos, quat, vel, ang_vel, target_pos,
                                                  target_vel=target_vel,
                                                  target_acc=target_acc,
                                                  target_rpy=target_rpy)

        data.ctrl = ctrl

        rot = Rotation.from_quat(np.roll(quat, -1)).as_matrix()
        z_body = rot[:, 2]
        prev_u_world = z_body * float(ctrl[0]) + mass * gravity

        for _ in range(int(control_step / simulation_step)):
            mujoco.mj_step(model, data, 1)

        constraint_force_w = _compute_constraint_force_world_at_site(model, data, hook_tip_site_id)

        t_hist.append(simtime)
        err_hist.append(pos - target_pos)
        alpha_hist.append(alpha)
        vel_hist.append(vel)
        thrust_hist.append(float(ctrl[0]))
        active_mass_hist.append(active_mass)
        constraint_hist.append(constraint_force_w)
        momentum_hist.append(momentum_force_est)
        force_used_hist.append(getattr(controller, "last_force_used", np.zeros(3)).copy())
        force_comp_hist.append(getattr(controller, "last_force_comp", np.zeros(3)).copy())
        swing_comp_hist.append(getattr(controller, "last_swing_comp", np.zeros(3)).copy())
        comp_scale_hist.append(float(getattr(controller, "last_comp_scale", 0.0)))

        if np.linalg.norm(data.qpos[8:11] - target_pos_load) < 0.08 and simtime > 1.0 and i > 20:
            pass

    out = {
        "t": np.asarray(t_hist),
        "err": np.asarray(err_hist),
        "alpha": np.asarray(alpha_hist),
        "vel": np.asarray(vel_hist),
        "thrust": np.asarray(thrust_hist),
        "active_mass": np.asarray(active_mass_hist),
        "constraint_force": np.asarray(constraint_hist),
        "momentum_force": np.asarray(momentum_hist),
        "force_used": np.asarray(force_used_hist),
        "force_comp": np.asarray(force_comp_hist),
        "swing_comp": np.asarray(swing_comp_hist),
        "comp_scale": np.asarray(comp_scale_hist),
        "k_theta": float(getattr(controller, "k_theta", np.nan)),
        "k_thetad": float(getattr(controller, "k_thetad", np.nan)),
    }
    return out


def _run_animation(use_force_comp=True):
    import glfw
    from quadcopter_hook_onedof.assets.util import sync

    model = mujoco.MjModel.from_xml_path("../assets/hook_scenario.xml")
    data = mujoco.MjData(model)
    pos_ref, vel_ref, acc_ref, yaw_ref, ctrl_type, init_pos_load, init_yaw_load, _ = _setup_scenario(model)

    if not glfw.init():
        print("Could not initialize GLFW; skipping animation.")
        return

    title = "Transportation New - with contact-force compensation" if use_force_comp else "Transportation New - baseline"
    window = glfw.create_window(1600, 900, title, None, None)
    if not window:
        glfw.terminate()
        print("Could not create GLFW window; skipping animation.")
        return

    glfw.make_context_current(window)
    cam = mujoco.MjvCamera()
    cam.azimuth, cam.elevation = -135, -18
    cam.lookat, cam.distance = [2.0, 0.0, 0.65], 5.5
    opt = mujoco.MjvOption()
    scn = mujoco.MjvScene(model, maxgeom=100)
    con = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_100)

    mujoco.mj_step(model, data)
    if use_force_comp:
        controller = ForceCompController(model, data, drone_type='large_quad', force_lpf_cutoff_hz=8.0, force_clip_n=np.inf)
    else:
        controller = BaselineController(model, data, drone_type='large_quad')
    mass = controller.mass

    simulation_step = 0.001
    control_step = 0.01
    graphics_step = 0.02
    fs_ctrl = int(1 / control_step)
    gravity = np.array([0.0, 0.0, -9.81])
    prev_p = None
    prev_u_world = np.zeros(3)
    dp_lpf = np.zeros(3)
    dp_cutoff = 30.0

    q0 = np.roll(Rotation.from_euler('xyz', [0, 0, yaw_ref[0]]).as_quat(), 1)
    data.qpos[0:8] = np.hstack((pos_ref[0, :], q0, 0))
    data.qpos[8:] = np.hstack((init_pos_load[0:2], 0,
                               np.roll(Rotation.from_euler('xyz', [0, 0, init_yaw_load]).as_quat(), 1)))
    episode_length = (pos_ref.shape[0] - 1) * control_step
    start = time.time()

    for i in range(int(episode_length / control_step)):
        simtime = data.time
        pos = data.qpos[0:3].copy()
        quat = data.xquat[1, :].copy()
        vel = data.qvel[0:3].copy()
        ang_vel = data.sensordata[0:3].copy()
        alpha = float(data.qpos[7])
        dalpha = float(data.qvel[6])

        target_pos = pos_ref[i, :] if i < pos_ref.shape[0] else pos_ref[-1, :]
        target_vel = vel_ref[i, :] if i < vel_ref.shape[0] else vel_ref[-1, :]
        target_acc = acc_ref[i, :] if i < acc_ref.shape[0] else np.zeros(3)
        target_rpy = np.array([0, 0, yaw_ref[i if i < yaw_ref.shape[0] else -1]])

        ctrl_idx = min(i, len(ctrl_type) - 1)
        ctrl_mode = ctrl_type[ctrl_idx]
        payload_mass = float(ctrl_mode[-5:]) if 'geom_load' in ctrl_mode else 0.0
        phase = "transport" if payload_mass > 0.0 else "free_flight"
        active_mass = mass + payload_mass
        controller.mass = active_mass

        p_now = mass * vel
        if prev_p is None:
            dp = np.zeros(3)
        else:
            dp = (p_now - prev_p) * fs_ctrl
        prev_p = p_now.copy()

        tau = 1.0 / (2.0 * np.pi * dp_cutoff)
        alpha_lpf = control_step / (tau + control_step)
        dp_lpf = dp_lpf + alpha_lpf * (dp - dp_lpf)
        momentum_force_est = dp_lpf - prev_u_world

        if use_force_comp:
            ctrl = controller.compute_pos_control(
                pos, quat, vel, ang_vel, target_pos,
                target_rpy=target_rpy,
                target_vel=target_vel,
                target_acc=target_acc,
                estimated_external_force=momentum_force_est,
                theta=alpha,
                theta_dot=dalpha,
                phase=phase,
            )
        else:
            ctrl = controller.compute_pos_control(
                pos, quat, vel, ang_vel, target_pos,
                target_vel=target_vel,
                target_acc=target_acc,
                target_rpy=target_rpy,
            )
        data.ctrl = ctrl

        rot = Rotation.from_quat(np.roll(quat, -1)).as_matrix()
        prev_u_world = rot[:, 2] * float(ctrl[0]) + mass * gravity

        for _ in range(int(control_step / simulation_step)):
            mujoco.mj_step(model, data, 1)

        if i % int(graphics_step / control_step) == 0:
            viewport = mujoco.MjrRect(0, 0, 0, 0)
            viewport.width, viewport.height = glfw.get_framebuffer_size(window)
            mujoco.mjv_updateScene(model, data, opt, pert=None, cam=cam,
                                   catmask=mujoco.mjtCatBit.mjCAT_ALL, scn=scn)
            mujoco.mjr_render(viewport, scn, con)
            glfw.swap_buffers(window)
            glfw.poll_events()
            sync(i, start, control_step)
            if glfw.window_should_close(window):
                break

    glfw.terminate()


def _stable_time(t, err_norm, start_t=PLOT_T_START, tol=0.08, hold_s=1.0):
    idx = np.where(t >= start_t)[0]
    if idx.size == 0:
        return np.nan
    dt = np.median(np.diff(t)) if t.size > 1 else 0.01
    hold_n = max(1, int(hold_s / dt))
    flags = err_norm < tol
    for i in idx:
        j = i + hold_n
        if j <= len(flags) and np.all(flags[i:j]):
            return float(t[i])
    return np.nan


def _plot_compare(base, new):
    mask_b = (base["t"] >= PLOT_T_START) & (base["t"] <= PLOT_T_END)
    mask_n = (new["t"] >= PLOT_T_START) & (new["t"] <= PLOT_T_END)

    tb, tn = base["t"][mask_b], new["t"][mask_n]
    base_style = dict(color="tab:blue", linestyle="--", linewidth=2.0, label="without contact-force compensation")
    comp_style = dict(color="tab:orange", linewidth=1.5, alpha=0.9, label="with contact-force compensation")

    err_norm_b = np.linalg.norm(base["err"][mask_b], axis=1)
    err_norm_n = np.linalg.norm(new["err"][mask_n], axis=1)
    fig0, ax0 = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    ax0[0].plot(tn, err_norm_n, **comp_style)
    ax0[0].plot(tb, err_norm_b, **base_style)
    ax0[0].set_ylabel("||e_pos|| (m)")
    ax0[0].set_title("Stability Comparison with Trajectory Acceleration Feedforward")
    ax0[0].grid(True)
    ax0[0].legend()
    ax0[1].plot(tn, np.abs(new["alpha"][mask_n]), **comp_style)
    ax0[1].plot(tb, np.abs(base["alpha"][mask_b]), **base_style)
    ax0[1].set_ylabel("|alpha| (rad)")
    ax0[1].grid(True)
    ax0[2].plot(tn, new["comp_scale"][mask_n], color="tab:orange", label="compensation scale")
    ax0[2].plot(tn, np.linalg.norm(new["force_used"][mask_n], axis=1),
                color="tab:green", label="|force used|")
    ax0[2].set_ylabel("Scale / force norm (N)")
    ax0[2].set_xlabel("Time (s)")
    ax0[2].grid(True)
    ax0[2].legend()
    plt.tight_layout()

    fig1, ax1 = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    labels = ["x", "y", "z"]
    for k in range(3):
        ax1[k].plot(tn, new["err"][mask_n, k], **comp_style)
        ax1[k].plot(tb, base["err"][mask_b, k], **base_style)
        ax1[k].set_ylabel(f"e_{labels[k]} (m)")
        ax1[k].grid(True)
    ax1[0].set_title("Position Error Comparison")
    ax1[-1].set_xlabel("Time (s)")
    ax1[0].legend()
    plt.tight_layout()

    fig2, ax2 = plt.subplots(1, 1, figsize=(10, 3.5))
    ax2.plot(tn, new["alpha"][mask_n], **comp_style)
    ax2.plot(tb, base["alpha"][mask_b], **base_style)
    ax2.set_title("Alpha Comparison")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("alpha (rad)")
    ax2.grid(True)
    ax2.legend()
    plt.tight_layout()

    fig3, ax3 = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    for k in range(3):
        ax3[k].plot(tn, new["vel"][mask_n, k], **comp_style)
        ax3[k].plot(tb, base["vel"][mask_b, k], **base_style)
        ax3[k].set_ylabel(f"v{labels[k]} (m/s)")
        ax3[k].grid(True)
    ax3[0].set_title("Velocity Comparison")
    ax3[-1].set_xlabel("Time (s)")
    ax3[0].legend()
    plt.tight_layout()

    fig4, ax4 = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    ax4[0].plot(tn, new["constraint_force"][mask_n, 0], label="constraint_truth_fx")
    ax4[0].plot(tn, new["momentum_force"][mask_n, 0], label="momentum_est_fx")
    ax4[0].plot(tn, new["force_comp"][mask_n, 0], label="force_comp_ax")
    ax4[0].plot(tn, new["swing_comp"][mask_n, 0], label="swing_comp_ax")
    ax4[0].set_ylabel("Fx (N)")
    ax4[0].grid(True)
    ax4[0].legend()
    ax4[1].plot(tn, new["constraint_force"][mask_n, 2], label="constraint_truth_fz")
    ax4[1].plot(tn, new["momentum_force"][mask_n, 2], label="momentum_est_fz")
    ax4[1].plot(tn, new["force_comp"][mask_n, 2], label="force_comp_az")
    ax4[1].set_ylabel("Fz (N)")
    ax4[1].set_xlabel("Time (s)")
    ax4[1].grid(True)
    ax4[1].legend()
    ax4[0].set_title("Contact Force and Compensation Terms")
    plt.tight_layout()

    fig5, ax5 = plt.subplots(1, 1, figsize=(10, 3.5))
    ax5.plot(tn, new["thrust"][mask_n], **comp_style)
    ax5.plot(tb, base["thrust"][mask_b], **base_style)
    ax5.set_title("Thrust Input Comparison")
    ax5.set_xlabel("Time (s)")
    ax5.set_ylabel("Thrust (N)")
    ax5.grid(True)
    ax5.legend()
    plt.tight_layout()


def _compute_metrics(data):
    mask = (data["t"] >= PLOT_T_START) & (data["t"] <= PLOT_T_END)
    err = data["err"][mask]
    err_norm = np.linalg.norm(err, axis=1)
    rmse_xyz = np.sqrt(np.mean(err ** 2, axis=0))
    alpha = data["alpha"][mask]
    max_alpha = float(np.max(np.abs(alpha))) if np.any(mask) else np.nan
    rms_alpha = float(np.sqrt(np.mean(alpha ** 2))) if np.any(mask) else np.nan
    settle_t = _stable_time(data["t"], np.linalg.norm(data["err"], axis=1), start_t=PLOT_T_START, tol=0.08, hold_s=1.0)
    alpha_metrics = Logger.compute_alpha_metrics(
        data["t"],
        data["alpha"],
        start_t=ALPHA_METRIC_START,
        threshold=ALPHA_SETTLING_THRESHOLD,
        hold_s=ALPHA_SETTLING_HOLD_S,
    )
    return {
        "rmse_x": float(rmse_xyz[0]),
        "rmse_y": float(rmse_xyz[1]),
        "rmse_z": float(rmse_xyz[2]),
        "rmse_norm": float(np.sqrt(np.mean(err_norm ** 2))) if err_norm.size > 0 else np.nan,
        "max_err_norm": float(np.max(err_norm)) if err_norm.size > 0 else np.nan,
        "final_err_norm": float(err_norm[-1]) if err_norm.size > 0 else np.nan,
        "max_alpha": max_alpha,
        "rms_alpha": rms_alpha,
        "alpha_peak": alpha_metrics["alpha_peak"],
        "alpha_rms": alpha_metrics["alpha_rms"],
        "alpha_settling_time": alpha_metrics["alpha_settling_time"],
        "settling_time": settle_t,
    }


def _run_swing_gain_scan():
    rows = []
    print("\n=== A_swing gain scan ===")
    for k_theta in K_THETA_LIST:
        for k_thetad in K_THETAD_LIST:
            print(f"running k_theta={k_theta:.2f}, k_thetad={k_thetad:.2f} ...", flush=True)
            data = _run_single_experiment(use_force_comp=True, k_theta=k_theta, k_thetad=k_thetad)
            metrics = _compute_metrics(data)
            row = {
                "k_theta": float(k_theta),
                "k_thetad": float(k_thetad),
                **metrics,
            }
            rows.append(row)
            print(
                "  alpha_peak={alpha_peak:.4f}, alpha_rms={alpha_rms:.4f}, "
                "alpha_settling_time={alpha_settling_time:.3f}, rmse_norm={rmse_norm:.4f}".format(**row),
                flush=True,
            )
    return rows


def _plot_gain_scan(rows):
    k_theta_vals = np.asarray(K_THETA_LIST, dtype=float)
    k_thetad_vals = np.asarray(K_THETAD_LIST, dtype=float)
    metrics = ["alpha_peak", "alpha_rms", "alpha_settling_time", "rmse_norm"]
    titles = ["alpha_peak (rad)", "alpha_rms (rad)", "alpha_settling_time (s)", "rmse_norm (m)"]

    grids = {name: np.full((len(k_theta_vals), len(k_thetad_vals)), np.nan) for name in metrics}
    for row in rows:
        i = int(np.where(np.isclose(k_theta_vals, row["k_theta"]))[0][0])
        j = int(np.where(np.isclose(k_thetad_vals, row["k_thetad"]))[0][0])
        for name in metrics:
            grids[name][i, j] = row[name]

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    for ax, name, title in zip(axes.ravel(), metrics, titles):
        values = grids[name]
        display = values.copy()
        if np.all(~np.isfinite(display)):
            display = np.zeros_like(display)
        image = ax.imshow(display, origin="lower", aspect="auto", cmap="viridis")
        ax.set_title(title)
        ax.set_xlabel("k_thetad")
        ax.set_ylabel("k_theta")
        ax.set_xticks(np.arange(len(k_thetad_vals)), [f"{v:.2f}" for v in k_thetad_vals])
        ax.set_yticks(np.arange(len(k_theta_vals)), [f"{v:.2f}" for v in k_theta_vals])
        for i in range(len(k_theta_vals)):
            for j in range(len(k_thetad_vals)):
                value = values[i, j]
                text = "nan" if not np.isfinite(value) else f"{value:.3f}"
                ax.text(j, i, text, ha="center", va="center", color="white", fontsize=8)
        fig.colorbar(image, ax=ax, shrink=0.85)
    fig.suptitle("A_swing Gain Scan")


def _print_scan_summary(rows):
    finite_rows = [r for r in rows if np.isfinite(r["alpha_peak"]) and np.isfinite(r["alpha_rms"])]
    if not finite_rows:
        print("No finite alpha metrics in gain scan.")
        return

    by_peak = sorted(finite_rows, key=lambda r: (r["alpha_peak"], r["alpha_rms"]))
    by_rms = sorted(finite_rows, key=lambda r: (r["alpha_rms"], r["alpha_peak"]))
    print("\n=== Best A_swing gains by alpha_peak ===")
    for row in by_peak[:5]:
        print(
            "k_theta={k_theta:.2f}, k_thetad={k_thetad:.2f}: "
            "alpha_peak={alpha_peak:.4f}, alpha_rms={alpha_rms:.4f}, "
            "settling={alpha_settling_time:.3f}, rmse_norm={rmse_norm:.4f}".format(**row)
        )
    print("\n=== Best A_swing gains by alpha_rms ===")
    for row in by_rms[:5]:
        print(
            "k_theta={k_theta:.2f}, k_thetad={k_thetad:.2f}: "
            "alpha_peak={alpha_peak:.4f}, alpha_rms={alpha_rms:.4f}, "
            "settling={alpha_settling_time:.3f}, rmse_norm={rmse_norm:.4f}".format(**row)
        )


def main():
    if RUN_ANIMATION:
        _run_animation(use_force_comp=ANIMATION_USE_FORCE_COMP)

    baseline = _run_single_experiment(use_force_comp=False)
    with_comp = _run_single_experiment(use_force_comp=True)
    # scan_rows = _run_swing_gain_scan()

    metrics = {
        "baseline": _compute_metrics(baseline),
        "with_force_comp": _compute_metrics(with_comp),
    }

    print("\n=== Metrics ===")
    for k, v in metrics.items():
        print(f"[{k}] {v}")
    print("\n=== Improvement (positive means force compensation is better) ===")
    for key in ("rmse_norm", "max_err_norm", "final_err_norm", "alpha_rms", "alpha_peak", "alpha_settling_time"):
        b = metrics["baseline"][key]
        n = metrics["with_force_comp"][key]
        print(f"{key}: {b - n:.4f}")
    # _print_scan_summary(scan_rows)

    _plot_compare(baseline, with_comp)
    # _plot_gain_scan(scan_rows)

    out = {
        "baseline": baseline,
        "with_force_comp": with_comp,
        # "swing_gain_scan": scan_rows,
        "metrics": metrics,
        "uses_target_acc_feedforward": True,
        "alpha_metric_start": ALPHA_METRIC_START,
        "alpha_settling_threshold": ALPHA_SETTLING_THRESHOLD,
        "alpha_settling_hold_s": ALPHA_SETTLING_HOLD_S,
    }
    output_dir = os.path.join(os.path.dirname(__file__), "data")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "simu_test_transportation_new_compare.pickle")
    with open(output_path, "wb") as f:
        pickle.dump(out, f)
    print(f"Saved comparison data to: {output_path}")
    plt.show(block=True)


if __name__ == "__main__":
    main()
