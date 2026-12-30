import pickle
import os
import mujoco
import glfw
import numpy as np
import matplotlib.pyplot as plt
from quadcopter_hook_onedof.ctrl.RobustGeomControl import RobustGeomControl
# from quadcopter_hook_onedof.ctrl.LqrControl import LqrControl
import time
from quadcopter_hook_onedof.assets.util import sync
from scipy.spatial.transform import Rotation
from scipy.signal import butter, filtfilt
from quadcopter_hook_onedof.assets.logger import Logger
from quadcopter_hook_onedof.planning.fast_hook_trajectory import construct_fast_hook_trajectory
# from quadcopter_hook_onedof.planning.traj_opt_min_time import construct, plot_3d_trajectory


USE_FAST_HOOK_TRAJECTORY = True


def _compute_hook_payload_contact_force_world(model, data, hook_body_name="hook0", payload_body_names=("hook1", "load1")):
    """Return summed 3D contact force in world frame between hook and payload-side bodies."""
    hook_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, hook_body_name)
    payload_body_ids = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        for body_name in payload_body_names
    }

    force_world_sum = np.zeros(3)
    contact_force = np.zeros(6)
    for i in range(data.ncon):
        contact = data.contact[i]
        geom1_body = model.geom_bodyid[contact.geom1]
        geom2_body = model.geom_bodyid[contact.geom2]
        is_hook_payload_pair = (
            (geom1_body == hook_body_id and geom2_body in payload_body_ids)
            or (geom2_body == hook_body_id and geom1_body in payload_body_ids)
        )
        if is_hook_payload_pair:
            mujoco.mj_contactForce(model, data, i, contact_force)
            # Transform contact-frame force to world frame.
            # MuJoCo contact frame: x-axis is contact normal.
            R_cw = contact.frame.reshape(3, 3)
            f_world = R_cw @ contact_force[:3]
            force_world_sum += f_world
    return force_world_sum


def _compute_constraint_force_world_at_site(model, data, site_id):
    """Map generalized constraint force qfrc_constraint to equivalent 3D world force at a site."""
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jacp, jacr, site_id)
    # Solve Jp^T f ~= tau_constraint in least-squares sense.
    f_world, *_ = np.linalg.lstsq(jacp.T, data.qfrc_constraint, rcond=None)
    return f_world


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


def _estimate_force_momentum_observer(mass, vel_world, u_world, fs, lpf_cutoff_hz=30.0):
    vel_f = np.column_stack([
        _first_order_lowpass(vel_world[:, i], lpf_cutoff_hz, fs) for i in range(3)
    ])
    p = mass * vel_f
    dpdt = np.gradient(p, axis=0) * fs
    dpdt_f = np.column_stack([
        _first_order_lowpass(dpdt[:, i], lpf_cutoff_hz, fs) for i in range(3)
    ])
    f_ext = dpdt_f - u_world
    return np.linalg.norm(f_ext, axis=1), f_ext


def _estimate_force_dob_hpf(mass, vel_world, u_world, fs, q_cutoff_hz=20.0, hp_cutoff_hz=10.0):
    vel_f = np.column_stack([
        _first_order_lowpass(vel_world[:, i], q_cutoff_hz, fs) for i in range(3)
    ])
    acc = np.gradient(vel_f, axis=0) * fs
    d_raw = mass * acc - u_world
    d_lpf = np.column_stack([
        _first_order_lowpass(d_raw[:, i], q_cutoff_hz, fs) for i in range(3)
    ])

    nyq = 0.5 * fs
    wn = hp_cutoff_hz / nyq
    b, a = butter(2, wn, btype="highpass")
    d_hpf = np.column_stack([filtfilt(b, a, d_lpf[:, i]) for i in range(3)])
    return np.linalg.norm(d_lpf, axis=1), np.linalg.norm(d_hpf, axis=1), d_lpf, d_hpf


def _remove_precontact_bias(force_vec, labels, analysis_mask):
    bias_mask = (labels == 0) & analysis_mask
    if not np.any(bias_mask):
        return force_vec, np.zeros(3)
    bias = np.median(force_vec[bias_mask], axis=0)
    return force_vec - bias, bias


def _apply_contact_gate(force_vec, labels, fs, ramp_s=0.25):
    gate = (labels > 0).astype(float)
    contact_idx = np.flatnonzero(gate > 0)
    if contact_idx.size == 0:
        return np.zeros_like(force_vec), gate

    first_contact = contact_idx[0]
    ramp_n = max(1, int(ramp_s * fs))
    ramp_end = min(first_contact + ramp_n, gate.shape[0])
    gate[:first_contact] = 0.0
    gate[first_contact:ramp_end] = np.linspace(0.0, 1.0, ramp_end - first_contact, endpoint=False)
    gate[ramp_end:] = 1.0
    return force_vec * gate[:, None], gate


def _zero_phase_lowpass(signal, cutoff_hz, fs, order=2):
    if cutoff_hz <= 0:
        return signal.copy()
    nyq = 0.5 * fs
    wn = min(cutoff_hz / nyq, 0.99)
    b, a = butter(order, wn, btype="lowpass")
    padlen = 3 * max(len(a), len(b))
    if len(signal) <= padlen:
        return _first_order_lowpass(signal, cutoff_hz, fs)
    return filtfilt(b, a, signal)


def _project_force_to_hook_line(force_vec, hook_payload_dir_world, labels):
    dirs = np.asarray(hook_payload_dir_world)
    norms = np.linalg.norm(dirs, axis=1)
    unit_dirs = np.zeros_like(dirs)
    valid = norms > 1e-6
    unit_dirs[valid] = dirs[valid] / norms[valid, None]

    projected = np.sum(force_vec * unit_dirs, axis=1)[:, None] * unit_dirs
    use_projection = (labels > 0) & valid
    return np.where(use_projection[:, None], projected, force_vec)


def _postprocess_force_estimate(force_vec, labels, hook_payload_dir_world, fs,
                                cutoff_hz=8.0, gate_ramp_s=0.45):
    force_vec = _project_force_to_hook_line(force_vec, hook_payload_dir_world, labels)
    force_vec = np.column_stack([
        _zero_phase_lowpass(force_vec[:, i], cutoff_hz, fs) for i in range(3)
    ])
    force_vec, gate = _apply_contact_gate(force_vec, labels, fs, ramp_s=gate_ramp_s)
    return force_vec, gate


def _estimate_force_ekf(mass, vel_world, u_world, fs, q_v=1e-2, q_f=5e-1, r_v=5e-3):
    dt = 1.0 / fs
    x = np.zeros(6)  # [vx vy vz fx fy fz]
    x[0:3] = vel_world[0]
    P = np.eye(6) * 0.1
    Q = np.diag([q_v, q_v, q_v, q_f, q_f, q_f])
    R = np.eye(3) * r_v
    H = np.hstack([np.eye(3), np.zeros((3, 3))])
    I = np.eye(6)
    f_ext_hist = np.zeros((vel_world.shape[0], 3))

    for k in range(vel_world.shape[0]):
        A = np.eye(6)
        A[0:3, 3:6] = np.eye(3) * dt / mass
        b = np.zeros(6)
        b[0:3] = dt * (u_world[k] / mass)

        x = A @ x + b
        P = A @ P @ A.T + Q

        z = vel_world[k]
        y = z - H @ x
        S = H @ P @ H.T + R
        K = P @ H.T @ np.linalg.inv(S)
        x = x + K @ y
        P = (I - K @ H) @ P
        f_ext_hist[k] = x[3:6]

    return np.linalg.norm(f_ext_hist, axis=1), f_ext_hist



def _calc_metrics(est, truth):
    err = est - truth
    return {
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "max_err": float(np.max(np.abs(err))),
        "err": err,
    }


def _compute_stage_labels(distance, enter_contact_threshold=0.175, exit_contact_threshold=0.18):
    """
    Stage rule aligned with user request:
    0: approach, before first distance < enter threshold
    1: contact, after first trigger and distance < exit threshold
    2: hanging, after contact when distance rises to/about exit threshold
    """
    labels = np.zeros(distance.shape[0], dtype=np.int32)
    has_triggered_contact = False
    for k, d in enumerate(distance):
        if not has_triggered_contact:
            if d < enter_contact_threshold:
                has_triggered_contact = True
                labels[k] = 1
            else:
                labels[k] = 0
        else:
            labels[k] = 1 if d < exit_contact_threshold else 2
    return labels


def _plot_distance_and_stage(t, distance, labels, threshold):
    fig, axs = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axs[0].plot(t, distance, label="Hook-Payload Distance", color="tab:blue")
    axs[0].axhline(threshold, color="tab:red", linestyle="--", label=f"Threshold={threshold:.3f}m")
    axs[0].set_ylabel("Distance (m)")
    axs[0].set_title("Hook-Payload Distance")
    axs[0].grid(True)
    axs[0].legend()

    axs[1].step(t, labels, where="post", color="tab:orange")
    axs[1].set_yticks([0, 1, 2])
    axs[1].set_yticklabels(["0-Approach", "1-Contact", "2-Hanging"])
    axs[1].set_xlabel("Time (s)")
    axs[1].set_ylabel("Stage")
    axs[1].set_title("Stage Label")
    axs[1].grid(True)
    plt.tight_layout()


def _plot_groundtruth_force_comparison(t, truth_x, truth_z):
    fig1, ax1 = plt.subplots(1, 1, figsize=(10, 3.5))
    ax1.plot(t, truth_x, label="Truth Fx (filtered)", linewidth=2, color="tab:blue")
    ax1.set_title("Ground Truth: Fx")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Force (N)")
    ax1.grid(True)
    ax1.legend()
    plt.tight_layout()

    fig2, ax2 = plt.subplots(1, 1, figsize=(10, 3.5))
    ax2.plot(t, truth_z, label="Truth Fz (filtered)", linewidth=2, color="tab:green")
    ax2.set_title("Ground Truth: Fz")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Force (N)")
    ax2.grid(True)
    ax2.legend()
    plt.tight_layout()

    fig3, ax3 = plt.subplots(1, 1, figsize=(10, 4))
    ax3.plot(t, truth_x, label="Truth Fx (filtered)", linewidth=2)
    ax3.plot(t, truth_z, label="Truth Fz (filtered)", linewidth=2, alpha=0.9)
    ax3.set_title("Ground-Truth Fx/Fz Comparison")
    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("Force (N)")
    ax3.grid(True)
    ax3.legend()
    plt.tight_layout()


def _plot_force_comparison(truth_x, truth_z, mo_x, mo_z, dob_x, dob_z, ekf_x, ekf_z, t, zoom_start=8.0, zoom_end=15.0):
    metrics = {
        "truthx_mo": _calc_metrics(mo_x, truth_x),
        "truthx_dob_hpf": _calc_metrics(dob_x, truth_x),
        "truthx_ekf": _calc_metrics(ekf_x, truth_x),
        "truthz_mo": _calc_metrics(mo_z, truth_z),
        "truthz_dob_hpf": _calc_metrics(dob_z, truth_z),
        "truthz_ekf": _calc_metrics(ekf_z, truth_z),
    }

    pairs = [
        ("Truth Fx - Momentum", truth_x, mo_x, "truthx_mo"),
        ("Truth Fx - DOB+HPF", truth_x, dob_x, "truthx_dob_hpf"),
        ("Truth Fx - EKF", truth_x, ekf_x, "truthx_ekf"),
        ("Truth Fz - Momentum", truth_z, mo_z, "truthz_mo"),
        ("Truth Fz - DOB+HPF", truth_z, dob_z, "truthz_dob_hpf"),
        ("Truth Fz - EKF", truth_z, ekf_z, "truthz_ekf"),
    ]

    fig_est, axs_est = plt.subplots(3, 2, figsize=(12, 10), sharex=True)
    for ax, (title, truth_i, est_i, mkey) in zip(axs_est.flatten(), pairs):
        ax.plot(t, truth_i, label="Truth", linewidth=2)
        ax.plot(t, est_i, label="Estimate", alpha=0.9)
        ax.set_title(title)
        ax.set_ylabel("Force (N)")
        ax.grid(True)
        ax.legend()
        mm = metrics[mkey]
        ax.text(0.02, 0.95, f"RMSE={mm['rmse']:.3f}\nMax={mm['max_err']:.3f}", transform=ax.transAxes, va="top")
    for ax in axs_est[2, :]:
        ax.set_xlabel("Time (s)")
    plt.tight_layout()

    fig_err, axs_err = plt.subplots(3, 2, figsize=(12, 10), sharex=True)
    for ax, (title, _, _, mkey) in zip(axs_err.flatten(), pairs):
        ax.plot(t, metrics[mkey]["err"], label="Error", color="tab:red")
        ax.set_title(f"{title} Error")
        ax.set_ylabel("Error (N)")
        ax.grid(True)
        ax.legend()
    for ax in axs_err[2, :]:
        ax.set_xlabel("Time (s)")
    plt.tight_layout()

    mask = (t >= zoom_start) & (t <= zoom_end)
    fig_zoom, ax_zoom = plt.subplots(1, 1, figsize=(10, 4.5))
    ax_zoom.plot(t[mask], truth_x[mask], label="Truth Fx", linewidth=2)
    ax_zoom.plot(t[mask], truth_z[mask], label="Truth Fz", linewidth=2, alpha=0.9)
    ax_zoom.plot(t[mask], mo_x[mask], label="Momentum(x)", alpha=0.8)
    ax_zoom.plot(t[mask], dob_x[mask], label="DOB+HPF(x)", alpha=0.8)
    ax_zoom.plot(t[mask], ekf_x[mask], label="EKF(x)", alpha=0.8)
    ax_zoom.plot(t[mask], mo_z[mask], label="Momentum(z)", alpha=0.8)
    ax_zoom.plot(t[mask], dob_z[mask], label="DOB+HPF(z)", alpha=0.8)
    ax_zoom.plot(t[mask], ekf_z[mask], label="EKF(z)", alpha=0.8)
    ax_zoom.set_title(f"Zoomed Contact Window [{zoom_start:.2f}s, {zoom_end:.2f}s]")
    ax_zoom.set_xlabel("Time (s)")
    ax_zoom.set_ylabel("Force (N)")
    ax_zoom.set_xlim(zoom_start, zoom_end)
    ax_zoom.grid(True)
    ax_zoom.legend()
    plt.tight_layout()

    return metrics


def main():
    # Reading model data
    model = mujoco.MjModel.from_xml_path("../assets/hook_scenario.xml")
    data = mujoco.MjData(model)
    use_fast_hook_demo = USE_FAST_HOOK_TRAJECTORY

    load_mass = 0.1
    model.body_mass[4] = load_mass

    if use_fast_hook_demo:
        # Fast hook-up stability demo:
        # vertical takeoff -> 1.5 m/s hook pass -> accelerate to 2 m/s, then end while cruising.
        init_pos_load = np.array([0.0, 0.0, 0.64])
        init_yaw_load = 0.0
        init_yaw_drone = init_yaw_load
        target_pos_load = np.array([9.0, 0.0, 0.66])
        target_yaw_load = init_yaw_load
        pos_ref, vel_ref, yaw_ref, ctrl_type, T = construct_fast_hook_trajectory(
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
            final_hold_s=2.0,
            cruise_extra_s=5.69,
            travel_axis="x",
        )

        # Original optimized-trajectory call kept for recovery:
        # pos_ref, vel_ref, yaw_ref, ctrl_type, T = construct(
        #     init_pos=init_pos_drone_rel, load_target=target_pos_load_rel,
        #     load_mass=load_mass, plot_result=False, save_splines=False,
        #     save_path=None, init_pos_abs=init_pos_load,
        #     load_init_yaw=init_yaw_load, load_target_yaw=target_yaw_load)
    else:
        from quadcopter_hook_onedof.planning.traj_opt_min_time import construct

        scenario_data = [[np.array([-0.9, 1.1, 1.1]), np.deg2rad(0), np.array([0.7, 1.1, 0.64]), np.deg2rad(-55),
                         np.array([1.0, -1.1, 0.66]), np.deg2rad(0), 0.05],
                         [np.array([-0.9, 1.1, 1.1]), np.deg2rad(0), np.array([0., 0., 0.64]), np.deg2rad(-35),
                         np.array([1.0, -1.1, 0.66]), np.deg2rad(-90), 0.05],
                         [np.array([-0.9, 1.1, 1.1]), np.deg2rad(0), np.array([0.8, -1.0, 0.64]), np.deg2rad(30),
                         np.array([0.3, 1.1, 0.66]), np.deg2rad(0), 0.075],
                         [np.array([-0.9, 1.1, 1.1]), np.deg2rad(0), np.array([0.9, 0.8, 0.64]), np.deg2rad(-120),
                         np.array([-0.9, -1.1, 0.66]), np.deg2rad(185), 0.075]]

        scen_num = 3
        # Input: payload initial position, yaw + drone initial position, yaw + payload final position
        init_pos_drone = scenario_data[scen_num][0]  # Drone position after takeoff
        init_yaw_drone = scenario_data[scen_num][1]  # Drone yaw at takeoff
        init_pos_load = scenario_data[scen_num][2]  # Load initial position, only z coordinate is offset
        init_yaw_load = scenario_data[scen_num][3]  # Load initial orientation
        target_pos_load = scenario_data[scen_num][4]  # Load target position
        target_yaw_load = scenario_data[scen_num][5]  # Load target yaw

        while init_yaw_load - init_yaw_drone > np.pi:
            init_yaw_load -= 2*np.pi
        while init_yaw_load - init_yaw_drone < -np.pi:
            init_yaw_load += 2 * np.pi
        while target_yaw_load - init_yaw_load > np.pi:
            target_yaw_load -= 2*np.pi
        while target_yaw_load - init_yaw_load < -np.pi:
            target_yaw_load += 2*np.pi

        # Convert to relative vectors
        R_yaw = np.array([[np.cos(init_yaw_load), -np.sin(init_yaw_load), 0],
                          [np.sin(init_yaw_load), np.cos(init_yaw_load), 0], [0, 0, 1]])
        init_pos_drone_rel = (np.linalg.inv(R_yaw) @ (init_pos_drone - init_pos_load)).tolist() + [init_yaw_drone]
        target_pos_load_rel = np.linalg.inv(R_yaw) @ (target_pos_load - init_pos_load)

        pos_ref, vel_ref, yaw_ref, ctrl_type, T = construct(init_pos=init_pos_drone_rel, load_target=target_pos_load_rel,
                                                            load_mass=load_mass, plot_result=False, save_splines=False,
                                                            save_path=None, init_pos_abs=init_pos_load,
                                                            load_init_yaw=init_yaw_load, load_target_yaw=target_yaw_load)

    # Initialize the library
    if not glfw.init():
        return

    # Create a windowed mode window and its OpenGL context
    window = glfw.create_window(1920, 1080, "Payload transportation in MuJoCo", None, None)
    if not window:
        glfw.terminate()
        return

    # Make the window's context current
    glfw.make_context_current(window)

    # initialize visualization data structures
    cam = mujoco.MjvCamera()
    if use_fast_hook_demo:
        cam.azimuth, cam.elevation = -135, -18
        cam.lookat, cam.distance = [2.0, 0.0, 0.65], 5.5
    else:
        cam.azimuth, cam.elevation = 120, -30
        cam.lookat, cam.distance = [1., -3, 1.7], 2.3

    opt = mujoco.MjvOption()
    scn = mujoco.MjvScene(model, maxgeom=100)
    con = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_100)

    ## To obtain inertia matrix
    mujoco.mj_step(model, data)
    ### Controller
    controller = RobustGeomControl(model, data, drone_type='large_quad')
    # controller.delta_r = 0
    mass = controller.mass
    controller_lqr = None
    if not use_fast_hook_demo:
        from quadcopter_hook_onedof.ctrl.LqrControl import LqrControl
        controller_lqr = LqrControl(model)

    L = 0.4
    simtime = 0.0
    simulation_step = 0.001
    control_step = 0.01
    graphics_step = 0.02
    num_imag = 0
    sensor_sample_hz = int(1 / simulation_step)  # 1000 Hz with 0.001 s step
    gravity = np.array([0.0, 0.0, -9.81])
    dob_q_cutoff_hz = 10.0
    dob_hp_cutoff_hz = 10.0
    mo_dp_cutoff_hz = 15.0
    force_est_post_cutoff_hz = 8.0
    contact_gate_ramp_s = 0.45
    # User-defined stage thresholds.
    distance_threshold = 0.175
    distance_hanging_threshold = 0.18
    analysis_start_time_s = 0.0 if use_fast_hook_demo else 7.0
    analysis_end_time_s = 11.0 if use_fast_hook_demo else 22.0
    constraint_truth_cutoff_hz = 15.0  # 10~20 Hz suggested
    constraint_force_clip_n = 2.5

    q0 = np.roll(Rotation.from_euler('xyz', [0, 0, yaw_ref[0]]).as_quat(), 1)
    data.qpos[0:8] = np.hstack((pos_ref[0, :], q0, 0))
    data.qpos[8:] = np.hstack((init_pos_load[0:2], 0,
                               np.roll(Rotation.from_euler('xyz', [0, 0, init_yaw_load]).as_quat(), 1)))
    pre_roll_s = 0.0 if use_fast_hook_demo else 1.0
    pre_roll_steps = int(pre_roll_s / control_step)
    episode_length = (pos_ref.shape[0] - 1) * control_step + pre_roll_s

    logger = Logger(episode_length, control_step)
    constraint_force_truth_world = []
    constraint_force_truth_norm = []  # legacy visualization
    constraint_force_truth_x = []
    constraint_force_truth_z = []
    force_timestamps = []
    vel_hist = []
    quat_hist = []
    thrust_hist = []
    hook_payload_distance = []
    hook_payload_direction_world = []
    start = time.time()
    hook_tip_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "hook0_tip")
    hook0_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hook0")
    hook1_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hook1")
    use_hook_bodies = (hook0_body_id >= 0) and (hook1_body_id >= 0)

    for i in range(int(episode_length / control_step)):
        # Get time and states
        simtime = data.time
        pos = data.qpos[0:3]
        quat = data.xquat[1, :]
        vel = data.qvel[0:3]
        ang_vel = data.sensordata[0:3]
        alpha = data.qpos[7]
        # Legacy optimized trajectory held the vehicle still for 1 second before tracking:
        # if simtime < 1:
        if i < pre_roll_steps:
            target_pos = pos_ref[0, :]
            target_vel = np.zeros(3)
            target_rpy = np.array([0, 0, yaw_ref[0]])
            data.ctrl = controller.compute_pos_control(pos, quat, vel, ang_vel, target_pos, target_rpy=target_rpy)
        else:

            i_ = i - pre_roll_steps

            if i_ < pos_ref.shape[0]:
                target_pos = pos_ref[i_, :]
                target_vel = vel_ref[i_, :]
                target_rpy = np.array([0, 0, yaw_ref[i_]])
                if 'lqr' in ctrl_type[i_] and controller_lqr is not None:
                    controller.mass = mass + float(ctrl_type[i_][-5:])
                    controller_lqr.mass = mass + float(ctrl_type[i_][-5:])
                    dalpha = data.qvel[6]
                    data.ctrl = controller_lqr.compute_control(pos,
                                                               quat,
                                                               vel,
                                                               ang_vel,
                                                               alpha,
                                                               dalpha,
                                                               target_pos,
                                                               target_rpy=target_rpy)
                elif 'geom_load' in ctrl_type[i_] or 'lqr' in ctrl_type[i_]:
                    controller.mass = mass + float(ctrl_type[i_][-5:])
                    data.ctrl = controller.compute_pos_control(pos, quat, vel, ang_vel, target_pos,
                                                               target_vel=target_vel, target_rpy=target_rpy)
                else:
                    controller.mass = mass
                    data.ctrl = controller.compute_pos_control(pos, quat, vel, ang_vel, target_pos,
                                                               target_vel=target_vel, target_rpy=target_rpy)
            else:
                target_pos = pos_ref[-1, :]
                target_vel = np.zeros(3)
                target_rpy = np.array([0, 0, yaw_ref[-1]])
                data.ctrl = controller.compute_pos_control(pos, quat, vel, ang_vel, target_pos,
                                                               target_vel=target_vel, target_rpy=target_rpy)
        for _ in range(int(control_step / simulation_step)):
            mujoco.mj_step(model, data, 1)
            constraint_force_w = _compute_constraint_force_world_at_site(model, data, hook_tip_site_id)
            constraint_force_w = np.clip(constraint_force_w, -constraint_force_clip_n, constraint_force_clip_n)
            constraint_force_truth_world.append(constraint_force_w)
            constraint_force_truth_norm.append(np.linalg.norm(constraint_force_w))
            constraint_force_truth_x.append(constraint_force_w[0])
            constraint_force_truth_z.append(constraint_force_w[2])
            force_timestamps.append(data.time)
            vel_hist.append(data.qvel[0:3].copy())
            quat_hist.append(data.xquat[1, :].copy())
            thrust_hist.append(float(data.ctrl[0]))
            # Align with old hybrid-system distance definition:
            # prefer hook body positions in world frame.
            if use_hook_bodies:
                hook_pos_i = data.xpos[hook0_body_id].copy()
                load_pos_i = data.xpos[hook1_body_id].copy()
            else:
                pos_i = data.qpos[0:3]
                quat_i = data.xquat[1, :]
                alpha_i = data.qpos[7]
                hook_pos_i = pos_i + Rotation.from_quat(np.roll(quat_i, -1)).as_matrix() @ np.array(
                    [-np.sin(alpha_i), 0.0, np.cos(alpha_i)]
                ) * L
                load_pos_i = data.qpos[8:11]
            hook_to_payload_i = load_pos_i - hook_pos_i
            hook_payload_distance.append(np.linalg.norm(hook_to_payload_i))
            hook_payload_direction_world.append(hook_to_payload_i)

        load_pos_3d = pos + Rotation.from_quat(quat).as_matrix() @ np.array([-np.sin(alpha), 0, np.cos(alpha)]) * L
        state = np.hstack([pos, Rotation.from_quat(np.roll(quat, -1)).as_euler('xyz'), target_pos, pos, alpha])

        logger.log(timestamp=simtime, state=state, control=data.ctrl)

        if i % (graphics_step / control_step) == 0:
            viewport = mujoco.MjrRect(0, 0, 0, 0)
            viewport.width, viewport.height = glfw.get_framebuffer_size(window)
            mujoco.mjv_updateScene(model, data, opt, pert=None, cam=cam, catmask=mujoco.mjtCatBit.mjCAT_ALL, scn=scn)
            mujoco.mjr_render(viewport, scn, con)

            glfw.swap_buffers(window)
            glfw.poll_events()

            # rgb = np.zeros((viewport.height, viewport.width, 3), dtype=np.uint8)
            # depth = np.zeros((viewport.height, viewport.width, 1))
            # mujoco.mjr_readPixels(rgb, depth, viewport=viewport, con=con)
            # rgb = np.flipud(rgb)
            # plt.imsave('../videos/transport_3_cubes/vid_'+str(num_imag)+'.png', rgb)
            # num_imag = num_imag + 1
            # sync with wall-clock time
            sync(i, start, control_step)

            if glfw.window_should_close(window):
                break

    glfw.terminate()
    # logger.plot_sequential()
    # logger.plot3D()

    simu = dict()
    log_start = pre_roll_steps
    simu['t'] = logger.timestamps[0, log_start:]
    simu['x'] = logger.states[0, 0, log_start:]
    simu['y'] = logger.states[0, 1, log_start:]
    simu['z'] = logger.states[0, 2, log_start:]
    simu['xr'] = logger.states[0, 6, log_start:]
    simu['yr'] = logger.states[0, 7, log_start:]
    simu['zr'] = logger.states[0, 8, log_start:]
    simu['roll'] = logger.states[0, 3, log_start:]
    simu['pitch'] = logger.states[0, 4, log_start:]
    simu['yaw'] = logger.states[0, 5, log_start:]
    simu['Mx'] = logger.controls[0, 1, log_start:]
    simu['My'] = logger.controls[0, 2, log_start:]
    simu['Mz'] = logger.controls[0, 3, log_start:]
    simu['F'] = logger.controls[0, 0, log_start:]
    simu['alpha'] = logger.states[0, 12, log_start:]
    simu['force_sensor_hz'] = sensor_sample_hz
    simu['constraint_force_truth_world'] = np.asarray(constraint_force_truth_world)
    simu['constraint_force_truth_norm'] = np.asarray(constraint_force_truth_norm)
    simu['constraint_force_truth_x'] = np.asarray(constraint_force_truth_x)
    simu['constraint_force_truth_z'] = np.asarray(constraint_force_truth_z)
    simu['constraint_force_truth_x_filtered'] = _first_order_lowpass(
        simu['constraint_force_truth_x'],
        cutoff_hz=constraint_truth_cutoff_hz,
        fs=sensor_sample_hz,
    )
    simu['constraint_force_truth_z_filtered'] = _first_order_lowpass(
        simu['constraint_force_truth_z'],
        cutoff_hz=constraint_truth_cutoff_hz,
        fs=sensor_sample_hz,
    )
    simu['constraint_truth_cutoff_hz'] = constraint_truth_cutoff_hz
    simu['constraint_force_clip_n'] = constraint_force_clip_n
    simu['force_t'] = np.asarray(force_timestamps)
    # Backward-compatible aliases now point to filtered constraint z truth.
    simu['tension_truth'] = simu['constraint_force_truth_z_filtered']
    simu['tension_t'] = simu['force_t']
    simu['vel_world'] = np.asarray(vel_hist)
    simu['quat_wxyz'] = np.asarray(quat_hist)
    simu['thrust'] = np.asarray(thrust_hist)
    simu['gravity'] = gravity
    simu['mass'] = mass
    simu['hook_payload_distance'] = np.asarray(hook_payload_distance)
    simu['hook_payload_direction_world'] = np.asarray(hook_payload_direction_world)
    simu['distance_threshold'] = distance_threshold

    vel_world = simu['vel_world']
    quat_wxyz = simu['quat_wxyz']
    thrust = simu['thrust']
    t_force = simu['force_t']
    truth = simu['constraint_force_truth_z_filtered']
    analysis_mask = (t_force >= analysis_start_time_s) & (t_force <= analysis_end_time_s)

    rot_mats = Rotation.from_quat(np.roll(quat_wxyz, -1, axis=1)).as_matrix()
    z_body_in_world = rot_mats[:, :, 2]
    u_world = z_body_in_world * thrust[:, None] + mass * gravity[None, :]

    stage_labels = _compute_stage_labels(
        distance=simu['hook_payload_distance'],
        enter_contact_threshold=distance_threshold,
        exit_contact_threshold=distance_hanging_threshold,
    )
    simu['stage_label'] = stage_labels
    simu['stage_label_map'] = {0: "approach", 1: "contact", 2: "hanging"}
    simu['distance_hanging_threshold'] = distance_hanging_threshold
    simu['analysis_start_time_s'] = analysis_start_time_s
    simu['analysis_end_time_s'] = analysis_end_time_s
    simu['analysis_mask'] = analysis_mask

    mo_est, mo_vec = _estimate_force_momentum_observer(
        mass=mass,
        vel_world=vel_world,
        u_world=u_world,
        fs=sensor_sample_hz,
        lpf_cutoff_hz=mo_dp_cutoff_hz,
    )
    dob_raw_est, dob_hpf_est, dob_raw_vec, dob_hpf_vec = _estimate_force_dob_hpf(
        mass=mass,
        vel_world=vel_world,
        u_world=u_world,
        fs=sensor_sample_hz,
        q_cutoff_hz=dob_q_cutoff_hz,
        hp_cutoff_hz=dob_hp_cutoff_hz,
    )
    ekf_est, ekf_vec = _estimate_force_ekf(
        mass=mass,
        vel_world=vel_world,
        u_world=u_world,
        fs=sensor_sample_hz,
    )
    mo_vec, mo_bias = _remove_precontact_bias(mo_vec, stage_labels, analysis_mask)
    dob_raw_vec, dob_raw_bias = _remove_precontact_bias(dob_raw_vec, stage_labels, analysis_mask)
    dob_hpf_vec, dob_hpf_bias = _remove_precontact_bias(dob_hpf_vec, stage_labels, analysis_mask)
    ekf_vec, ekf_bias = _remove_precontact_bias(ekf_vec, stage_labels, analysis_mask)
    mo_vec, contact_force_gate = _postprocess_force_estimate(
        mo_vec,
        stage_labels,
        simu['hook_payload_direction_world'],
        sensor_sample_hz,
        cutoff_hz=force_est_post_cutoff_hz,
        gate_ramp_s=contact_gate_ramp_s,
    )
    dob_raw_vec, _ = _postprocess_force_estimate(
        dob_raw_vec,
        stage_labels,
        simu['hook_payload_direction_world'],
        sensor_sample_hz,
        cutoff_hz=force_est_post_cutoff_hz,
        gate_ramp_s=contact_gate_ramp_s,
    )
    dob_hpf_vec, _ = _postprocess_force_estimate(
        dob_hpf_vec,
        stage_labels,
        simu['hook_payload_direction_world'],
        sensor_sample_hz,
        cutoff_hz=force_est_post_cutoff_hz,
        gate_ramp_s=contact_gate_ramp_s,
    )
    ekf_vec, _ = _postprocess_force_estimate(
        ekf_vec,
        stage_labels,
        simu['hook_payload_direction_world'],
        sensor_sample_hz,
        cutoff_hz=force_est_post_cutoff_hz,
        gate_ramp_s=contact_gate_ramp_s,
    )
    mo_est = np.linalg.norm(mo_vec, axis=1)
    dob_raw_est = np.linalg.norm(dob_raw_vec, axis=1)
    dob_hpf_est = np.linalg.norm(dob_hpf_vec, axis=1)
    ekf_est = np.linalg.norm(ekf_vec, axis=1)
    stage_for_switch = np.where(analysis_mask, stage_labels, 0)
    dob_final_est = np.where(stage_for_switch == 1, dob_hpf_est, dob_raw_est)
    dob_final_vec = np.where(stage_for_switch[:, None] == 1, dob_hpf_vec, dob_raw_vec)
    # Use z-axis force only for control-oriented analysis.
    mo_z = mo_vec[:, 2]
    mo_x = mo_vec[:, 0]
    dob_raw_z = dob_raw_vec[:, 2]
    dob_raw_x = dob_raw_vec[:, 0]
    dob_hpf_z = dob_hpf_vec[:, 2]
    dob_hpf_x = dob_hpf_vec[:, 0]
    dob_final_z = dob_final_vec[:, 2]
    dob_final_x = dob_final_vec[:, 0]
    ekf_z = ekf_vec[:, 2]
    ekf_x = ekf_vec[:, 0]

    simu['force_est_momentum'] = mo_z
    simu['force_est_momentum_vec'] = mo_vec
    simu['force_est_momentum_x'] = mo_x
    simu['force_est_momentum_z'] = mo_z
    simu['force_est_dob_raw'] = dob_raw_z
    simu['force_est_dob_raw_vec'] = dob_raw_vec
    simu['force_est_dob_raw_x'] = dob_raw_x
    simu['force_est_dob_raw_z'] = dob_raw_z
    simu['force_est_dob_hpf'] = dob_hpf_z
    simu['force_est_dob_hpf_vec'] = dob_hpf_vec
    simu['force_est_dob_hpf_x'] = dob_hpf_x
    simu['force_est_dob_hpf_z'] = dob_hpf_z
    simu['force_est_dob_final'] = dob_final_z
    simu['force_est_dob_final_vec'] = dob_final_vec
    simu['force_est_dob_final_x'] = dob_final_x
    simu['force_est_dob_final_z'] = dob_final_z
    # Requested concise keys.
    simu['dob_raw'] = dob_raw_z
    simu['dob_hpf'] = dob_hpf_z
    simu['final_estimation'] = dob_final_z
    simu['force_est_ekf'] = ekf_z
    simu['force_est_ekf_vec'] = ekf_vec
    simu['force_est_ekf_x'] = ekf_x
    simu['force_est_ekf_z'] = ekf_z
    simu['mo_dp_lpf_cutoff_hz'] = mo_dp_cutoff_hz
    simu['dob_q_cutoff_hz'] = dob_q_cutoff_hz
    simu['dob_hp_cutoff_hz'] = dob_hp_cutoff_hz
    simu['force_est_post_cutoff_hz'] = force_est_post_cutoff_hz
    simu['contact_gate_ramp_s'] = contact_gate_ramp_s
    simu['force_est_bias_momentum_vec'] = mo_bias
    simu['force_est_bias_dob_raw_vec'] = dob_raw_bias
    simu['force_est_bias_dob_hpf_vec'] = dob_hpf_bias
    simu['force_est_bias_ekf_vec'] = ekf_bias
    simu['contact_force_gate'] = contact_force_gate

    _plot_distance_and_stage(
        t=t_force[analysis_mask],
        distance=simu['hook_payload_distance'][analysis_mask],
        labels=stage_labels[analysis_mask],
        threshold=distance_threshold,
    )
    _plot_groundtruth_force_comparison(
        t=t_force[analysis_mask],
        truth_x=simu['constraint_force_truth_x_filtered'][analysis_mask],
        truth_z=simu['constraint_force_truth_z_filtered'][analysis_mask],
    )

    metrics = _plot_force_comparison(
        t=t_force[analysis_mask],
        truth_x=simu['constraint_force_truth_x_filtered'][analysis_mask],
        truth_z=truth[analysis_mask],
        mo_x=mo_x[analysis_mask],
        mo_z=mo_z[analysis_mask],
        dob_x=dob_final_x[analysis_mask],
        dob_z=dob_final_z[analysis_mask],
        ekf_x=ekf_x[analysis_mask],
        ekf_z=ekf_z[analysis_mask],
        zoom_start=analysis_start_time_s,
        zoom_end=analysis_end_time_s,
    )
    simu['metrics'] = metrics
    plt.show()

    output_dir = os.path.join(os.path.dirname(__file__), "data")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "simu_test_with_tension_sensor.pickle")
    with open(output_path, 'wb') as file:
        pickle.dump(simu, file)
    print(f"Tension sensor data saved to: {output_path}")


if __name__ == '__main__':
    main()
