import os
import pickle

import mujoco
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation

from quadcopter_hook_onedof.ctrl.RobustGeomControl import RobustGeomControl as BaselineController
from quadcopter_hook_onedof.ctrl.RobustGeomControl_new import RobustGeomControl as ForceCompController
from quadcopter_hook_onedof.planning.fast_hook_trajectory import (
    DRONE_HOOK_TIP_OFFSET_BODY,
    PAYLOAD_HOOK_POINT_OFFSET_BODY,
    _hermite_segment,
    _rot_z,
    construct_fast_hook_trajectory,
)


PLOT_T_START = 0.0
PLOT_T_END = 11.0
DT = 0.01
LOAD_MASS = 0.1
BASELINE_HOOK_SPEED = 1.5
CRUISE_SPEED = 2.0
BASELINE_APPROACH_DISTANCE = 2.0
BASELINE_APPROACH_TIME = 2.0 * BASELINE_APPROACH_DISTANCE / BASELINE_HOOK_SPEED
HOOK_HEIGHT_MARGIN = -0.03
HOOK_Y_OFFSET = -0.03
LIFT_HEIGHT = 1.0
CRUISE_EXTRA_S = 5.69
FIRST_PEAK_WINDOW_S = 2.0
IMPACT_WINDOW_S = 0.25
SPLUS_DELAY_LIST_S = np.array([0.05, 0.10, 0.15, 0.25])
SPLUS_ACC_AVG_WINDOW_S = 0.05
EFFECTIVE_HOOK_LENGTH_M = 0.4
S_WINDOW_SPECS = (
    ("0520", 0.05, 0.20),
    ("0525", 0.05, 0.25),
    ("1030", 0.10, 0.30),
)
RUN_ANIMATION = False
ANIMATION_VARIANT_INDEX = 3
ANIMATION_SLOW_AROUND_HOOK = True
ANIMATION_SLOW_FACTOR = 0.35
RUN_BASE_COMPARISON = False
RUN_PREIMPACT_SCAN = True
RUN_BRANCH_MODE_COMPARISON = False
BRANCH_POST_AX_LIST = np.array([0.75, 0.95, 1.15])
BRANCH_X_OFFSET_LIST = np.array([-0.025, -0.040, -0.050])
SWING_RATE_WEIGHT_S = np.sqrt(0.4 / 9.81)
VN_SCAN = np.array([0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10])
VT_SCAN = np.array([0.00, 0.05, 0.10, 0.15, 0.20])
ACCEL_OFFSET_SCAN = True
ACCEL_OFFSET_TOTAL_SPEED = 1.5
ACCEL_OFFSET_VT = 0.30
ACCEL_POST_AX_SCAN = np.array([0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0])
ACCEL_X_OFFSET_SCAN = np.array([-0.055, -0.050, -0.045, -0.040, -0.035, -0.030, -0.025])
ACCEL_Y_OFFSET_CANDIDATES = np.array([-0.03])
ACCEL_Z_OFFSET_CANDIDATES = np.array([0.025])
PHASE_TIMING_SCAN = False
PHASE_TIMING_TOTAL_SPEED = 1.5
PHASE_TIMING_VT = 0.30
PHASE_SHIFT_SCAN = np.array([-0.08, -0.06, -0.04, -0.02, 0.0, 0.02, 0.04, 0.06, 0.08])
CONTACT_DELAY_SCAN = False
CONTACT_DELAY_TOTAL_SPEED = 1.5
CONTACT_DELAY_VT = 0.30
CONTACT_DELAY_X_OFFSET_SCAN = np.array([
    -0.105, -0.100, -0.095, -0.090, -0.085, -0.080, -0.075,
    -0.060, -0.055, -0.050, -0.045, -0.040,
])
FIXED_SPEED_SCAN = False
FIXED_TOTAL_CAPTURE_SPEED = 1.5
FIXED_SPEED_VT_SCAN = np.array([0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60])
FIXED_HIGH_SPEED_VN = 1.05
FIXED_HIGH_SPEED_VT = 0.05
SCAN_X_OFFSET = -0.05
SCAN_Y_OFFSET = -0.03
SCAN_Z_OFFSET_CANDIDATES = np.array([0.025])
CONTACT_FORCE_THRESHOLD_N = 0.2
CONTACT_SUCCESS_RATIO = 0.8
HOOK_TIP_FEEDBACK_WINDOW_S = 0.8
HOOK_TIP_POS_GAIN = 0.5
HOOK_TIP_VEL_GAIN = 0.2
HOOK_TIP_POS_CLIP_M = 0.05
HOOK_TIP_VEL_CLIP_MPS = 0.2


def _asset_path(name):
    return os.path.join(os.path.dirname(__file__), "..", "assets", name)


def _compute_constraint_force_world_at_site(model, data, site_id):
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jacp, jacr, site_id)
    f_world, *_ = np.linalg.lstsq(jacp.T, data.qfrc_constraint, rcond=None)
    return f_world


def _site_velocity_world(model, data, site_id):
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jacp, jacr, site_id)
    return jacp @ data.qvel


def _clip_vector_norm(vec, max_norm):
    norm = np.linalg.norm(vec)
    if norm <= max_norm or norm < 1e-12:
        return vec
    return vec * (max_norm / norm)


def _hook_tip_reference_correction(model,
                                   data,
                                   hook_tip_site_id,
                                   pos,
                                   vel,
                                   target_pos,
                                   target_vel,
                                   target_yaw,
                                   pos_gain=HOOK_TIP_POS_GAIN,
                                   vel_gain=HOOK_TIP_VEL_GAIN,
                                   pos_clip_m=HOOK_TIP_POS_CLIP_M,
                                   vel_clip_mps=HOOK_TIP_VEL_CLIP_MPS):
    """
    Convert a nominal hook-tip reference into the drone CoM reference.

    The nominal trajectory is generated as if the hook were at its zero-angle
    geometry. With measured alpha and alpha_dot available from MuJoCo, the real
    hook-tip position and velocity relative to the drone CoM can be subtracted
    out, so the controller tracks the CoM position/velocity that would place the
    actual hook tip on the nominal hook-tip path.
    """
    R_ref = _rot_z(target_yaw)
    nominal_hook_tip_ref = target_pos + R_ref @ DRONE_HOOK_TIP_OFFSET_BODY
    nominal_hook_tip_vel_ref = target_vel.copy()

    current_hook_tip = data.site_xpos[hook_tip_site_id].copy()
    current_hook_tip_vel = _site_velocity_world(model, data, hook_tip_site_id)
    hook_tip_offset_world = current_hook_tip - pos
    hook_tip_relative_vel_world = current_hook_tip_vel - vel

    full_pos_ref = nominal_hook_tip_ref - hook_tip_offset_world
    full_vel_ref = nominal_hook_tip_vel_ref - hook_tip_relative_vel_world
    pos_correction = _clip_vector_norm(full_pos_ref - target_pos, pos_clip_m)
    vel_correction = _clip_vector_norm(full_vel_ref - target_vel, vel_clip_mps)
    corrected_pos = target_pos + pos_gain * pos_correction
    corrected_vel = target_vel + vel_gain * vel_correction
    return corrected_pos, corrected_vel


def _hook_geometry(init_pos_load,
                   load_yaw,
                   travel_axis="x",
                   y_offset=HOOK_Y_OFFSET,
                   travel_yaw=None,
                   drone_yaw=None):
    load_root = np.array([init_pos_load[0], init_pos_load[1], 0.0], dtype=float)
    R_load = _rot_z(load_yaw)
    R_travel = _rot_z(load_yaw if travel_yaw is None else travel_yaw)
    R_drone = _rot_z(load_yaw if drone_yaw is None else drone_yaw)
    axis_idx = 0 if travel_axis == "x" else 1
    travel_dir = R_travel[:, axis_idx]
    travel_dir[2] = 0.0
    travel_dir = travel_dir / np.linalg.norm(travel_dir)

    payload_hook_point = load_root + R_load @ PAYLOAD_HOOK_POINT_OFFSET_BODY
    aligned_drone_pos = payload_hook_point - R_drone @ DRONE_HOOK_TIP_OFFSET_BODY
    hook_pass_pos = aligned_drone_pos + np.array([0.0, 0.0, HOOK_HEIGHT_MARGIN])
    hook_station = np.dot(hook_pass_pos - load_root, travel_dir)
    hook_pass_pos = hook_pass_pos - hook_station * travel_dir
    hook_pass_pos = hook_pass_pos + np.array([0.0, float(y_offset), 0.0])
    return load_root, R_load, travel_dir, hook_pass_pos


def _capture_frame(init_pos_load,
                   load_yaw,
                   x_offset=0.0,
                   y_offset=HOOK_Y_OFFSET,
                   z_offset=0.0,
                   travel_yaw=None,
                   drone_yaw=None,
                   travel_axis="x"):
    load_root, R_load, travel_dir, hook_pass_pos = _hook_geometry(
        init_pos_load,
        load_yaw,
        travel_axis=travel_axis,
        y_offset=y_offset,
        travel_yaw=travel_yaw,
        drone_yaw=drone_yaw,
    )
    hook_pass_pos = hook_pass_pos + float(x_offset) * travel_dir
    hook_pass_pos = hook_pass_pos + np.array([0.0, 0.0, float(z_offset)])

    R_drone = _rot_z(load_yaw if drone_yaw is None else drone_yaw)
    payload_hook_point = load_root + R_load @ PAYLOAD_HOOK_POINT_OFFSET_BODY
    drone_hook_tip = hook_pass_pos + R_drone @ DRONE_HOOK_TIP_OFFSET_BODY
    q_vec = payload_hook_point - drone_hook_tip
    q_vec[1] = 0.0
    q_norm = np.linalg.norm(q_vec)
    if q_norm < 1e-9:
        q_vec = travel_dir.copy()
        q_norm = np.linalg.norm(q_vec)
    q_dir = q_vec / q_norm
    t_dir = np.array([q_dir[2], 0.0, -q_dir[0]])
    t_norm = np.linalg.norm(t_dir)
    if t_norm < 1e-9:
        t_dir = np.array([0.0, 0.0, 1.0])
    else:
        t_dir = t_dir / t_norm
    return q_dir, t_dir, hook_pass_pos, payload_hook_point, drone_hook_tip


def _solve_lift_dz_for_opposite_eq_angle(dx, duration, hook_v, cruise_v, travel_dir):
    """
    Choose lift dz so the path angle is opposite to the load's quasi-static
    equilibrium angle at the start of the post-hook lift segment.

    In the travel-z plane, this enforces:
        dz / dx = a_parallel / (g + a_z)
    where a_parallel and a_z are the Hermite segment acceleration at t=0.
    """
    dx = float(dx)
    duration = float(duration)
    hook_v = np.asarray(hook_v, dtype=float)
    cruise_v = np.asarray(cruise_v, dtype=float)
    travel_dir = np.asarray(travel_dir, dtype=float)
    travel_dir = travel_dir / max(np.linalg.norm(travel_dir), 1e-9)

    v0_parallel = float(np.dot(hook_v, travel_dir))
    v1_parallel = float(np.dot(cruise_v, travel_dir))
    v0_z = float(hook_v[2])
    v1_z = float(cruise_v[2])

    a_parallel = (6.0 * dx - 4.0 * duration * v0_parallel - 2.0 * duration * v1_parallel) / (duration ** 2)
    # dz / dx = a_parallel / (g + (6 dz - 4T v0z - 2T v1z) / T^2)
    qa = 6.0 / (duration ** 2)
    qb = 9.81 - (4.0 * duration * v0_z + 2.0 * duration * v1_z) / (duration ** 2)
    qc = -dx * a_parallel
    roots = np.roots([qa, qb, qc])
    real_roots = [float(np.real(root)) for root in roots if abs(np.imag(root)) < 1e-8 and np.real(root) > 0.0]
    if not real_roots:
        return None, a_parallel
    return min(real_roots), a_parallel


def _solve_lift_duration_for_post_ax(dx, hook_v, cruise_v, travel_dir, target_ax):
    """
    Pick the post-hook Hermite lift duration from a desired initial horizontal
    acceleration along the travel direction.

    For a cubic Hermite segment with displacement dx and endpoint velocities
    v0, v1 along the travel direction:
        a0 = (6 dx - 4 T v0 - 2 T v1) / T^2
    so target_ax*T^2 + (4 v0 + 2 v1)*T - 6 dx = 0.
    """
    dx = float(dx)
    target_ax = float(target_ax)
    travel_dir = np.asarray(travel_dir, dtype=float)
    travel_dir = travel_dir / max(np.linalg.norm(travel_dir), 1e-9)
    v0_parallel = float(np.dot(np.asarray(hook_v, dtype=float), travel_dir))
    v1_parallel = float(np.dot(np.asarray(cruise_v, dtype=float), travel_dir))
    linear_coeff = 4.0 * v0_parallel + 2.0 * v1_parallel

    if abs(target_ax) < 1e-9:
        duration = 6.0 * dx / max(linear_coeff, 1e-9)
    else:
        roots = np.roots([target_ax, linear_coeff, -6.0 * dx])
        positive_roots = [
            float(np.real(root))
            for root in roots
            if abs(np.imag(root)) < 1e-8 and np.real(root) > 0.0
        ]
        duration = min(positive_roots) if positive_roots else 2.0 * dx / max(v0_parallel + v1_parallel, 1e-9)
    return float(np.clip(duration, 0.25, 4.0))


def construct_preimpact_state_trajectory(init_pos_load,
                                         load_yaw,
                                         load_mass,
                                         hook_speed=BASELINE_HOOK_SPEED,
                                         x_offset=0.0,
                                         y_offset=HOOK_Y_OFFSET,
                                         z_offset=0.0,
                                         hook_velocity=None,
                                         travel_yaw=None,
                                         drone_yaw=None,
                                         cruise_speed=CRUISE_SPEED,
                                         coast_s=0.0,
                                         keep_baseline_hook_time=True,
                                         phase_shift_s=0.0,
                                         match_lift_eq_angle=False,
                                         post_ax_target=None,
                                         dt=DT,
                                         travel_axis="x"):
    """
    Build a MuJoCo reference that only changes the pre-impact state.

    The baseline reaches the hook while still coming out of a Hermite approach
    segment. A positive coast_s makes the last part before hook-up constant
    velocity, so target acceleration and commanded pitch are milder at capture.
    """
    load_root, _, travel_dir, hook_pass_pos = _hook_geometry(
        init_pos_load,
        load_yaw,
        travel_axis=travel_axis,
        y_offset=y_offset,
        travel_yaw=travel_yaw,
        drone_yaw=drone_yaw,
    )
    hook_pass_pos = hook_pass_pos + float(x_offset) * travel_dir
    hook_pass_pos = hook_pass_pos + np.array([0.0, 0.0, float(z_offset)])
    hook_v = hook_speed * travel_dir if hook_velocity is None else np.asarray(hook_velocity, dtype=float)
    hook_speed_for_timing = max(float(np.linalg.norm(hook_v[0:2])), 1e-6)

    if keep_baseline_hook_time:
        approach_duration_total = max(0.25, BASELINE_APPROACH_TIME + float(phase_shift_s))
        coast_s = min(float(coast_s), max(0.0, approach_duration_total - 0.2))
        accel_duration = approach_duration_total - coast_s
        accel_distance = 0.5 * hook_speed_for_timing * accel_duration
        coast_distance = hook_speed_for_timing * coast_s
        approach_distance = accel_distance + coast_distance
    else:
        approach_distance = BASELINE_APPROACH_DISTANCE
        coast_distance = hook_speed_for_timing * coast_s
        accel_distance = max(0.05, approach_distance - coast_distance)
        accel_duration = 2.0 * accel_distance / hook_speed_for_timing
        coast_s = coast_distance / hook_speed_for_timing
        approach_duration_total = accel_duration + coast_s

    start_pos = hook_pass_pos - approach_distance * travel_dir
    start_pos[2] = 0.5
    approach_start = np.array([start_pos[0], start_pos[1], hook_pass_pos[2]])
    cruise_v = cruise_speed * travel_dir
    zero_v = np.zeros(3)

    segments = [
        ("takeoff", 1.0, start_pos, approach_start, zero_v, zero_v, "geom"),
    ]
    if coast_s > 1e-6:
        coast_start = hook_pass_pos - coast_distance * travel_dir
        segments.append(("preimpact_accel", accel_duration, approach_start, coast_start, zero_v, hook_v, "geom"))
        segments.append(("preimpact_coast", coast_s, coast_start, hook_pass_pos, hook_v, hook_v, "geom"))
    else:
        segments.append(("approach", approach_duration_total, approach_start, hook_pass_pos, zero_v, hook_v, "geom"))

    lift_dx = 2.0
    if post_ax_target is None:
        lift_duration = 2.0 * lift_dx / (hook_speed_for_timing + cruise_speed)
    else:
        lift_duration = _solve_lift_duration_for_post_ax(
            lift_dx,
            hook_v,
            cruise_v,
            travel_dir,
            post_ax_target,
        )
    lift_pos = hook_pass_pos + lift_dx * travel_dir
    if match_lift_eq_angle:
        lift_dz, _ = _solve_lift_dz_for_opposite_eq_angle(
            lift_dx,
            lift_duration,
            hook_v,
            cruise_v,
            travel_dir,
        )
        lift_pos[2] = hook_pass_pos[2] + (lift_dz if lift_dz is not None else LIFT_HEIGHT - hook_pass_pos[2])
    else:
        lift_pos[2] = LIFT_HEIGHT
    cruise_pos = hook_pass_pos + (3.0 + cruise_speed * CRUISE_EXTRA_S) * travel_dir
    cruise_pos[2] = LIFT_HEIGHT
    cruise_duration = np.linalg.norm(cruise_pos[0:2] - lift_pos[0:2]) / cruise_speed
    segments.extend([
        ("lift_accel_transport", lift_duration, hook_pass_pos, lift_pos, hook_v, cruise_v, "geom_load"),
        ("fast_transport", cruise_duration, lift_pos, cruise_pos, cruise_v, cruise_v, "geom_load"),
    ])

    positions = []
    velocities = []
    ctrl_type = []
    durations = []
    load_mode = "geom_load" + "{:.3f}".format(load_mass)
    for idx, (_, duration, p0, p1, v0, v1, mode) in enumerate(segments):
        include_endpoint = idx == len(segments) - 1
        pos_i, vel_i = _hermite_segment(
            np.asarray(p0, dtype=float),
            np.asarray(p1, dtype=float),
            np.asarray(v0, dtype=float),
            np.asarray(v1, dtype=float),
            duration,
            dt,
            include_endpoint=include_endpoint,
        )
        positions.append(pos_i)
        velocities.append(vel_i)
        ctrl_type.extend([load_mode if mode == "geom_load" else "geom"] * len(pos_i))
        durations.append(duration)

    pos_ref = np.vstack(positions)
    vel_ref = np.vstack(velocities)
    yaw_ref = (load_yaw if drone_yaw is None else drone_yaw) * np.ones(pos_ref.shape[0])
    return pos_ref, vel_ref, yaw_ref, ctrl_type, durations


def setup_reference(model, variant):
    init_pos_load = np.array([0.0, 0.0, 0.64])
    init_yaw_load = 0.0
    target_pos_load = np.array([9.0, 0.0, 0.66])
    model.body_mass[4] = LOAD_MASS

    if variant.get("kind") == "baseline":
        pos_ref, vel_ref, yaw_ref, ctrl_type, durations = construct_fast_hook_trajectory(
            init_pos_load=init_pos_load,
            load_yaw=init_yaw_load,
            load_mass=LOAD_MASS,
            target_speed=BASELINE_HOOK_SPEED,
            cruise_speed=CRUISE_SPEED,
            dt=DT,
            approach_distance=BASELINE_APPROACH_DISTANCE,
            hook_height_margin=HOOK_HEIGHT_MARGIN,
            hook_y_offset=HOOK_Y_OFFSET,
            lift_height=LIFT_HEIGHT,
            cruise_extra_s=CRUISE_EXTRA_S,
            travel_axis="x",
        )
    else:
        pos_ref, vel_ref, yaw_ref, ctrl_type, durations = construct_preimpact_state_trajectory(
            init_pos_load=init_pos_load,
            load_yaw=init_yaw_load,
            load_mass=LOAD_MASS,
            hook_speed=variant.get("hook_speed", BASELINE_HOOK_SPEED),
            x_offset=variant.get("x_offset", 0.0),
            y_offset=variant.get("y_offset", HOOK_Y_OFFSET),
            z_offset=variant.get("z_offset", 0.0),
            hook_velocity=variant.get("hook_velocity", None),
            cruise_speed=CRUISE_SPEED,
            coast_s=variant.get("coast_s", 0.0),
            keep_baseline_hook_time=variant.get("keep_baseline_hook_time", True),
            phase_shift_s=variant.get("phase_shift_s", 0.0),
            match_lift_eq_angle=variant.get("match_lift_eq_angle", False),
            post_ax_target=variant.get("post_ax_target", None),
            dt=DT,
            travel_axis="x",
        )

    acc_ref = np.gradient(vel_ref, DT, axis=0)
    return pos_ref, vel_ref, acc_ref, yaw_ref, ctrl_type, durations, init_pos_load, init_yaw_load, target_pos_load


def build_preimpact_variants():
    init_pos_load = np.array([0.0, 0.0, 0.64])
    init_yaw_load = 0.0
    q_dir, t_dir, *_ = _capture_frame(
        init_pos_load,
        init_yaw_load,
        x_offset=SCAN_X_OFFSET,
        y_offset=SCAN_Y_OFFSET,
        z_offset=float(SCAN_Z_OFFSET_CANDIDATES[0]),
        travel_axis="x",
    )
    fixed_high_speed_hook_v = FIXED_HIGH_SPEED_VN * q_dir + FIXED_HIGH_SPEED_VT * t_dir
    return [
        {
            "label": "1 baseline raw trajectory",
            "kind": "baseline",
            "use_force_comp": False,
        },
        {
            "label": "2 fixed high-speed preimpact",
            "kind": "preimpact",
            "hook_speed": float(np.linalg.norm(fixed_high_speed_hook_v)),
            "hook_velocity": fixed_high_speed_hook_v,
            "x_offset": SCAN_X_OFFSET,
            "y_offset": SCAN_Y_OFFSET,
            "z_offset": float(SCAN_Z_OFFSET_CANDIDATES[0]),
            "coast_s": 0.0,
            "keep_baseline_hook_time": True,
            "use_force_comp": False,
            "use_hook_tip_feedback": True,
        },
        {
            "label": "3 fixed high-speed opposite eq lift",
            "kind": "preimpact",
            "hook_speed": float(np.linalg.norm(fixed_high_speed_hook_v)),
            "hook_velocity": fixed_high_speed_hook_v,
            "x_offset": SCAN_X_OFFSET,
            "y_offset": SCAN_Y_OFFSET,
            "z_offset": float(SCAN_Z_OFFSET_CANDIDATES[0]),
            "coast_s": 0.0,
            "keep_baseline_hook_time": True,
            "use_force_comp": False,
            "use_hook_tip_feedback": True,
            "match_lift_eq_angle": True,
        },
    ]


def run_transportation_variant(variant):
    model = mujoco.MjModel.from_xml_path(_asset_path("hook_scenario.xml"))
    data = mujoco.MjData(model)
    pos_ref, vel_ref, acc_ref, yaw_ref, ctrl_type, durations, init_pos_load, init_yaw_load, target_pos_load = setup_reference(model, variant)

    mujoco.mj_step(model, data)
    if variant.get("use_force_comp", False):
        controller = ForceCompController(model, data, drone_type="large_quad", force_lpf_cutoff_hz=8.0, force_clip_n=np.inf)
        controller.force_ff_gain_xy = float(variant.get("force_ff_gain_xy", 0.60))
        controller.force_ff_gain_z = float(variant.get("force_ff_gain_z", 0.0))
        controller.k_theta = float(variant.get("k_theta", 2.20))
        controller.k_thetad = float(variant.get("k_thetad", 0.25))
    else:
        controller = BaselineController(model, data, drone_type="large_quad")
    mass = controller.mass

    simulation_step = 0.001
    control_step = DT
    fs_ctrl = int(1 / control_step)
    gravity = np.array([0.0, 0.0, -9.81])
    prev_p = None
    prev_u_world = np.zeros(3)
    dp_lpf = np.zeros(3)
    dp_cutoff = 30.0

    q0 = np.roll(Rotation.from_euler("xyz", [0, 0, yaw_ref[0]]).as_quat(), 1)
    data.qpos[0:8] = np.hstack((pos_ref[0, :], q0, 0))
    data.qpos[8:] = np.hstack((init_pos_load[0:2], 0,
                               np.roll(Rotation.from_euler("xyz", [0, 0, init_yaw_load]).as_quat(), 1)))
    mujoco.mj_forward(model, data)
    episode_length = (pos_ref.shape[0] - 1) * control_step
    hook_tip_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "hook0_tip")
    payload_hook_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "payload_hook_point")
    hook_idx = next((idx for idx, mode in enumerate(ctrl_type) if "geom_load" in mode), len(ctrl_type) - 1)
    hook_tip_feedback_start_idx = max(0, hook_idx - int(HOOK_TIP_FEEDBACK_WINDOW_S / control_step))

    t_hist, err_hist, alpha_hist, dalpha_hist, vel_hist, thrust_hist, active_mass_hist = [], [], [], [], [], [], []
    constraint_hist, momentum_hist = [], []
    force_used_hist, force_comp_hist, swing_comp_hist, comp_scale_hist = [], [], [], []
    target_pos_hist, target_vel_hist, target_acc_hist = [], [], []
    hook_tip_offset_hist = []
    hook_tip_pos_hist, payload_hook_pos_hist, hook_load_rel_hist, hook_load_dist_hist = [], [], [], []

    for i in range(int(episode_length / control_step)):
        simtime = data.time
        pos = data.qpos[0:3].copy()
        quat = data.xquat[1, :].copy()
        vel = data.qvel[0:3].copy()
        ang_vel = data.sensordata[0:3].copy()
        alpha = float(data.qpos[7])
        dalpha = float(data.qvel[6])

        idx = min(i, pos_ref.shape[0] - 1)
        target_pos = pos_ref[idx, :]
        target_vel = vel_ref[idx, :]
        target_acc = acc_ref[idx, :]
        target_rpy = np.array([0, 0, yaw_ref[idx]])

        ctrl_mode = ctrl_type[min(i, len(ctrl_type) - 1)]
        payload_mass = float(ctrl_mode[-5:]) if "geom_load" in ctrl_mode else 0.0
        phase = "transport" if payload_mass > 0.0 else "free_flight"
        use_hook_tip_feedback_now = (
            variant.get("use_hook_tip_feedback", False)
            and phase == "free_flight"
            and hook_tip_feedback_start_idx <= i < hook_idx
        )
        if use_hook_tip_feedback_now:
            target_pos, target_vel = _hook_tip_reference_correction(
                model,
                data,
                hook_tip_site_id,
                pos,
                vel,
                target_pos,
                target_vel,
                yaw_ref[idx],
            )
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

        if variant.get("use_force_comp", False):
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

        constraint_force_w = _compute_constraint_force_world_at_site(model, data, hook_tip_site_id)
        t_hist.append(simtime)
        err_hist.append(pos - target_pos)
        alpha_hist.append(alpha)
        dalpha_hist.append(dalpha)
        vel_hist.append(vel)
        thrust_hist.append(float(ctrl[0]))
        active_mass_hist.append(active_mass)
        constraint_hist.append(constraint_force_w)
        momentum_hist.append(momentum_force_est)
        force_used_hist.append(getattr(controller, "last_force_used", np.zeros(3)).copy())
        force_comp_hist.append(getattr(controller, "last_force_comp", np.zeros(3)).copy())
        swing_comp_hist.append(getattr(controller, "last_swing_comp", np.zeros(3)).copy())
        comp_scale_hist.append(float(getattr(controller, "last_comp_scale", 0.0)))
        target_pos_hist.append(target_pos)
        target_vel_hist.append(target_vel)
        target_acc_hist.append(target_acc)
        hook_tip_pos = data.site_xpos[hook_tip_site_id].copy()
        payload_hook_pos = data.site_xpos[payload_hook_site_id].copy()
        hook_tip_offset_hist.append(hook_tip_pos - pos)
        hook_tip_pos_hist.append(hook_tip_pos)
        payload_hook_pos_hist.append(payload_hook_pos)
        hook_load_rel_hist.append(hook_tip_pos - payload_hook_pos)
        hook_load_dist_hist.append(float(np.linalg.norm(hook_tip_pos - payload_hook_pos)))

    out = {
        "label": variant["label"],
        "variant": dict(variant),
        "t": np.asarray(t_hist),
        "err": np.asarray(err_hist),
        "alpha": np.asarray(alpha_hist),
        "dalpha": np.asarray(dalpha_hist),
        "vel": np.asarray(vel_hist),
        "thrust": np.asarray(thrust_hist),
        "active_mass": np.asarray(active_mass_hist),
        "constraint_force": np.asarray(constraint_hist),
        "momentum_force": np.asarray(momentum_hist),
        "force_used": np.asarray(force_used_hist),
        "force_comp": np.asarray(force_comp_hist),
        "swing_comp": np.asarray(swing_comp_hist),
        "comp_scale": np.asarray(comp_scale_hist),
        "target_pos": np.asarray(target_pos_hist),
        "target_vel": np.asarray(target_vel_hist),
        "target_acc": np.asarray(target_acc_hist),
        "hook_tip_offset": np.asarray(hook_tip_offset_hist),
        "hook_tip_pos": np.asarray(hook_tip_pos_hist),
        "payload_hook_pos": np.asarray(payload_hook_pos_hist),
        "hook_load_rel": np.asarray(hook_load_rel_hist),
        "hook_load_dist": np.asarray(hook_load_dist_hist),
        "hook_idx": int(hook_idx),
        "hook_time": float(hook_idx * control_step),
        "durations": durations,
    }
    out["metrics"] = compute_metrics(out)
    return out


def run_animation_variant(variant):
    import time

    import glfw

    from quadcopter_hook_onedof.assets.util import sync

    model = mujoco.MjModel.from_xml_path(_asset_path("hook_scenario.xml"))
    data = mujoco.MjData(model)
    pos_ref, vel_ref, acc_ref, yaw_ref, ctrl_type, durations, init_pos_load, init_yaw_load, _ = setup_reference(model, variant)

    if not glfw.init():
        print("Could not initialize GLFW; skipping animation.")
        return

    title = "Pre-impact state shaping - " + variant["label"]
    window = glfw.create_window(1600, 900, title, None, None)
    if not window:
        glfw.terminate()
        print("Could not create GLFW window; skipping animation.")
        return

    glfw.make_context_current(window)
    glfw.swap_interval(1)

    _, _, travel_dir, hook_pass_pos = _hook_geometry(
        init_pos_load,
        init_yaw_load,
        travel_axis="x",
        y_offset=variant.get("y_offset", HOOK_Y_OFFSET),
    )
    hook_pass_pos = hook_pass_pos + float(variant.get("x_offset", 0.0)) * travel_dir
    hook_pass_pos = hook_pass_pos + np.array([0.0, 0.0, float(variant.get("z_offset", 0.0))])

    cam = mujoco.MjvCamera()
    cam.azimuth, cam.elevation = 0, -10
    cam.lookat = [float(hook_pass_pos[0] - 0.03), float(hook_pass_pos[1]), float(hook_pass_pos[2] - 0.01)]
    cam.distance = 1.45
    opt = mujoco.MjvOption()
    try:
        opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
        opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = True
    except Exception:
        pass
    scn = mujoco.MjvScene(model, maxgeom=1000)
    con = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_100)

    mujoco.mj_step(model, data)
    if variant.get("use_force_comp", False):
        controller = ForceCompController(model, data, drone_type="large_quad", force_lpf_cutoff_hz=8.0, force_clip_n=np.inf)
        controller.force_ff_gain_xy = float(variant.get("force_ff_gain_xy", 0.60))
        controller.force_ff_gain_z = float(variant.get("force_ff_gain_z", 0.0))
        controller.k_theta = float(variant.get("k_theta", 2.20))
        controller.k_thetad = float(variant.get("k_thetad", 0.25))
    else:
        controller = BaselineController(model, data, drone_type="large_quad")
    mass = controller.mass

    simulation_step = 0.001
    control_step = DT
    graphics_step = 0.02
    fs_ctrl = int(1 / control_step)
    gravity = np.array([0.0, 0.0, -9.81])
    prev_p = None
    prev_u_world = np.zeros(3)
    dp_lpf = np.zeros(3)
    dp_cutoff = 30.0

    q0 = np.roll(Rotation.from_euler("xyz", [0, 0, yaw_ref[0]]).as_quat(), 1)
    data.qpos[0:8] = np.hstack((pos_ref[0, :], q0, 0))
    data.qpos[8:] = np.hstack((init_pos_load[0:2], 0,
                               np.roll(Rotation.from_euler("xyz", [0, 0, init_yaw_load]).as_quat(), 1)))
    mujoco.mj_forward(model, data)

    episode_length = (pos_ref.shape[0] - 1) * control_step
    hook_tip_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "hook0_tip")
    hook_idx = next((idx for idx, mode in enumerate(ctrl_type) if "geom_load" in mode), len(ctrl_type) - 1)
    hook_tip_feedback_start_idx = max(0, hook_idx - int(HOOK_TIP_FEEDBACK_WINDOW_S / control_step))
    hook_time = hook_idx * control_step
    print(f"Animating {variant['label']}; hook/contact command time = {hook_time:.3f}s")
    print("Close the GLFW window to stop playback.")

    start = time.time()
    for i in range(int(episode_length / control_step)):
        simtime = data.time
        pos = data.qpos[0:3].copy()
        quat = data.xquat[1, :].copy()
        vel = data.qvel[0:3].copy()
        ang_vel = data.sensordata[0:3].copy()
        alpha = float(data.qpos[7])
        dalpha = float(data.qvel[6])

        idx = min(i, pos_ref.shape[0] - 1)
        target_pos = pos_ref[idx, :]
        target_vel = vel_ref[idx, :]
        target_acc = acc_ref[idx, :]
        target_rpy = np.array([0, 0, yaw_ref[idx]])

        ctrl_mode = ctrl_type[min(i, len(ctrl_type) - 1)]
        payload_mass = float(ctrl_mode[-5:]) if "geom_load" in ctrl_mode else 0.0
        phase = "transport" if payload_mass > 0.0 else "free_flight"
        use_hook_tip_feedback_now = (
            variant.get("use_hook_tip_feedback", False)
            and phase == "free_flight"
            and hook_tip_feedback_start_idx <= i < hook_idx
        )
        if use_hook_tip_feedback_now:
            target_pos, target_vel = _hook_tip_reference_correction(
                model,
                data,
                hook_tip_site_id,
                pos,
                vel,
                target_pos,
                target_vel,
                yaw_ref[idx],
            )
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

        if variant.get("use_force_comp", False):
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

            if ANIMATION_SLOW_AROUND_HOOK and hook_time - 0.45 <= simtime <= hook_time + 1.10:
                time.sleep(graphics_step / max(ANIMATION_SLOW_FACTOR, 1e-6))
            else:
                sync(i, start, control_step)

            if glfw.window_should_close(window):
                break

    glfw.terminate()


def _window_mask(data, start, duration):
    return (data["t"] >= start) & (data["t"] <= start + duration)


def _metric_delay_label(delay_s):
    return f"{delay_s:.2f}".replace(".", "p")


def _mean_vector_in_window(t, values, start, duration, fallback_idx):
    mask = (t >= start) & (t <= start + duration)
    if np.any(mask):
        return np.mean(values[mask], axis=0)
    return values[min(max(fallback_idx, 0), len(values) - 1)]


def _splus_value(alpha, dalpha, ax, az, sign):
    denom = 9.81 + az
    alpha_eq = float(np.arctan2(sign * ax, denom)) if abs(denom) > 1e-9 else np.nan
    s_plus = (alpha - alpha_eq) ** 2 + (SWING_RATE_WEIGHT_S * dalpha) ** 2
    return float(s_plus), alpha_eq


def _swindow_value(t, alpha, dalpha, acc, start, end, sign=1.0):
    mask = (t >= start) & (t <= end)
    if np.count_nonzero(mask) < 2:
        return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan
    tw = t[mask]
    ax = acc[mask, 0]
    az = acc[mask, 2]
    denom = 9.81 + az
    alpha_eq = np.arctan2(sign * ax, denom)
    omega_sq = np.maximum(denom / EFFECTIVE_HOOK_LENGTH_M, 1e-9)
    integrand = (alpha[mask] - alpha_eq) ** 2 + (dalpha[mask] ** 2) / omega_sq
    duration = max(float(tw[-1] - tw[0]), 1e-9)
    ax_mean = float(np.mean(ax))
    az_mean = float(np.mean(az))
    eta = float(ax_mean / (9.81 + az_mean)) if abs(9.81 + az_mean) > 1e-9 else np.nan
    return (
        float(np.trapz(integrand, tw) / duration),
        float(np.mean(alpha_eq)),
        float(np.mean(np.sqrt(omega_sq))),
        ax_mean,
        az_mean,
        eta,
    )


def compute_metrics(data):
    full_mask = (data["t"] >= PLOT_T_START) & (data["t"] <= PLOT_T_END)
    first_mask = _window_mask(data, data["hook_time"], FIRST_PEAK_WINDOW_S)
    err_norm = np.linalg.norm(data["err"], axis=1)
    force_norm_all = np.linalg.norm(data["constraint_force"], axis=1)
    metrics = {}
    for prefix, mask in (("plot", full_mask), ("first", first_mask)):
        if np.any(mask):
            force_norm = np.linalg.norm(data["constraint_force"][mask], axis=1)
            metrics[f"{prefix}_epos_peak"] = float(np.max(err_norm[mask]))
            metrics[f"{prefix}_epos_rms"] = float(np.sqrt(np.mean(err_norm[mask] ** 2)))
            metrics[f"{prefix}_alpha_peak"] = float(np.max(np.abs(data["alpha"][mask])))
            metrics[f"{prefix}_alpha_rms"] = float(np.sqrt(np.mean(data["alpha"][mask] ** 2)))
            metrics[f"{prefix}_force_peak"] = float(np.max(force_norm))
            metrics[f"{prefix}_contact_ratio"] = float(np.mean(force_norm > CONTACT_FORCE_THRESHOLD_N))
        else:
            metrics[f"{prefix}_epos_peak"] = np.nan
            metrics[f"{prefix}_epos_rms"] = np.nan
            metrics[f"{prefix}_alpha_peak"] = np.nan
            metrics[f"{prefix}_alpha_rms"] = np.nan
            metrics[f"{prefix}_force_peak"] = np.nan
            metrics[f"{prefix}_contact_ratio"] = np.nan
    hook_idx = min(max(int(data["hook_idx"]), 0), len(data["t"]) - 1)
    metrics["hook_actual_vx"] = float(data["vel"][hook_idx, 0])
    metrics["hook_actual_vz"] = float(data["vel"][hook_idx, 2])
    metrics["hook_target_vx"] = float(data["target_vel"][hook_idx, 0])
    metrics["hook_target_vz"] = float(data["target_vel"][hook_idx, 2])
    metrics["hook_epos"] = float(np.linalg.norm(data["err"][hook_idx]))
    if len(data["t"]) >= 2:
        actual_acc_all = np.gradient(data["vel"], data["t"], axis=0)
        if "hook_tip_pos" in data:
            hook_tip_vel_all = np.gradient(data["hook_tip_pos"], data["t"], axis=0)
            hook_tip_acc_all = np.gradient(hook_tip_vel_all, data["t"], axis=0)
        else:
            hook_tip_acc_all = actual_acc_all
    else:
        actual_acc_all = np.zeros_like(data["vel"])
        hook_tip_acc_all = np.zeros_like(data["vel"])

    post_acc_mask = _window_mask(data, data["hook_time"], IMPACT_WINDOW_S)
    if np.any(post_acc_mask):
        post_acc = data["target_acc"][post_acc_mask]
        actual_post_acc = actual_acc_all[post_acc_mask]
        metrics["post_ax_mean"] = float(np.mean(post_acc[:, 0]))
        metrics["post_az_mean"] = float(np.mean(post_acc[:, 2]))
        metrics["post_actual_ax_mean"] = float(np.mean(actual_post_acc[:, 0]))
        metrics["post_actual_az_mean"] = float(np.mean(actual_post_acc[:, 2]))
        metrics["post_ax_peak"] = float(np.max(np.abs(post_acc[:, 0])))
        metrics["post_az_peak"] = float(np.max(np.abs(post_acc[:, 2])))
        metrics["post_actual_ax_peak"] = float(np.max(np.abs(actual_post_acc[:, 0])))
        metrics["post_actual_az_peak"] = float(np.max(np.abs(actual_post_acc[:, 2])))
        denom = 9.81 + metrics["post_az_mean"]
        metrics["post_eq_ratio"] = float(metrics["post_ax_mean"] / denom) if abs(denom) > 1e-9 else np.nan
        metrics["post_eq_angle_rad"] = float(np.arctan2(metrics["post_ax_mean"], denom))
        actual_denom = 9.81 + metrics["post_actual_az_mean"]
        metrics["post_actual_eq_ratio"] = (
            float(metrics["post_actual_ax_mean"] / actual_denom) if abs(actual_denom) > 1e-9 else np.nan
        )
        metrics["post_actual_eq_angle_rad"] = float(np.arctan2(metrics["post_actual_ax_mean"], actual_denom))
    else:
        metrics["post_ax_mean"] = np.nan
        metrics["post_az_mean"] = np.nan
        metrics["post_actual_ax_mean"] = np.nan
        metrics["post_actual_az_mean"] = np.nan
        metrics["post_ax_peak"] = np.nan
        metrics["post_az_peak"] = np.nan
        metrics["post_actual_ax_peak"] = np.nan
        metrics["post_actual_az_peak"] = np.nan
        metrics["post_eq_ratio"] = np.nan
        metrics["post_eq_angle_rad"] = np.nan
        metrics["post_actual_eq_ratio"] = np.nan
        metrics["post_actual_eq_angle_rad"] = np.nan

    post_hook_contact = np.where((data["t"] >= data["hook_time"]) & (force_norm_all > CONTACT_FORCE_THRESHOLD_N))[0]
    if len(post_hook_contact) > 0:
        contact_idx = int(post_hook_contact[0])
        contact_time = float(data["t"][contact_idx])
        impact_mask = (data["t"] >= contact_time) & (data["t"] <= contact_time + IMPACT_WINDOW_S)
        if np.count_nonzero(impact_mask) >= 2:
            impact_t = data["t"][impact_mask]
            impact_force = data["constraint_force"][impact_mask]
            impulse_vec = np.trapz(impact_force, impact_t, axis=0)
            if "hook_tip_offset" in data:
                impact_rc = data["hook_tip_offset"][impact_mask]
                torque_series = np.cross(impact_rc, impact_force)
                torque_impulse_integral_vec = np.trapz(torque_series, impact_t, axis=0)
            else:
                torque_impulse_integral_vec = np.zeros(3)
        else:
            impulse_vec = np.zeros(3)
            torque_impulse_integral_vec = np.zeros(3)
        rc = data["hook_tip_offset"][contact_idx] if "hook_tip_offset" in data else np.zeros(3)
        torque_impulse_vec = np.cross(rc, impulse_vec)
        pre_contact_idx = max(0, contact_idx - 1)
        impact_end_time = contact_time + IMPACT_WINDOW_S
        impact_end_idx = int(np.searchsorted(data["t"], impact_end_time, side="right") - 1)
        impact_end_idx = min(max(impact_end_idx, contact_idx), len(data["t"]) - 1)
        dalpha_impact = data["dalpha"][impact_mask] if "dalpha" in data and np.any(impact_mask) else np.array([0.0])
        alpha_after = float(data["alpha"][impact_end_idx]) if "alpha" in data else np.nan
        dalpha_after = float(data["dalpha"][impact_end_idx]) if "dalpha" in data else np.nan
        alpha_eq = float(metrics.get("post_eq_angle_rad", 0.0))
        s_plus = (alpha_after - alpha_eq) ** 2 + (SWING_RATE_WEIGHT_S * dalpha_after) ** 2
        for delay_s in SPLUS_DELAY_LIST_S:
            delay_label = _metric_delay_label(delay_s)
            state_time = contact_time + float(delay_s)
            state_idx = int(np.searchsorted(data["t"], state_time, side="right") - 1)
            state_idx = min(max(state_idx, contact_idx), len(data["t"]) - 1)
            alpha_state = float(data["alpha"][state_idx]) if "alpha" in data else np.nan
            dalpha_state = float(data["dalpha"][state_idx]) if "dalpha" in data else np.nan
            target_acc_mean = _mean_vector_in_window(
                data["t"], data["target_acc"], state_time, SPLUS_ACC_AVG_WINDOW_S, state_idx
            )
            actual_acc_mean = _mean_vector_in_window(
                data["t"], actual_acc_all, state_time, SPLUS_ACC_AVG_WINDOW_S, state_idx
            )
            metrics[f"alpha_after_{delay_label}"] = alpha_state
            metrics[f"dalpha_after_{delay_label}"] = dalpha_state
            metrics[f"target_ax_mean_{delay_label}"] = float(target_acc_mean[0])
            metrics[f"target_az_mean_{delay_label}"] = float(target_acc_mean[2])
            metrics[f"actual_ax_mean_{delay_label}"] = float(actual_acc_mean[0])
            metrics[f"actual_az_mean_{delay_label}"] = float(actual_acc_mean[2])
            for source, acc_mean in (("target", target_acc_mean), ("actual", actual_acc_mean)):
                for sign_name, sign in (("pos", 1.0), ("neg", -1.0)):
                    s_val, eq_angle = _splus_value(
                        alpha_state, dalpha_state, float(acc_mean[0]), float(acc_mean[2]), sign
                    )
                    metrics[f"s_plus_{source}_{sign_name}_{delay_label}"] = s_val
                    metrics[f"alpha_eq_{source}_{sign_name}_{delay_label}"] = eq_angle
        for win_label, t1, t2 in S_WINDOW_SPECS:
            start = contact_time + float(t1)
            end = contact_time + float(t2)
            for source, acc_series in (
                ("target", data["target_acc"]),
                ("actual", actual_acc_all),
                ("hook", hook_tip_acc_all),
            ):
                s_win, alpha_eq_mean, omega_mean, ax_mean, az_mean, eta = _swindow_value(
                    data["t"], data["alpha"], data["dalpha"], acc_series, start, end, sign=1.0
                )
                metrics[f"s_window_{source}_{win_label}"] = s_win
                metrics[f"alpha_eq_window_{source}_{win_label}"] = alpha_eq_mean
                metrics[f"omega_window_{source}_{win_label}"] = omega_mean
                metrics[f"{source}_ax_window_{win_label}"] = ax_mean
                metrics[f"{source}_az_window_{win_label}"] = az_mean
                metrics[f"{source}_eta_window_{win_label}"] = eta
        metrics["contact_time_actual"] = contact_time
        metrics["contact_delay_from_hook"] = float(contact_time - data["hook_time"])
        metrics["impact_impulse_norm"] = float(np.linalg.norm(impulse_vec))
        metrics["impact_impulse_x"] = float(impulse_vec[0])
        metrics["impact_impulse_y"] = float(impulse_vec[1])
        metrics["impact_impulse_z"] = float(impulse_vec[2])
        metrics["impact_torque_impulse_norm"] = float(np.linalg.norm(torque_impulse_vec))
        metrics["impact_torque_impulse_y"] = float(torque_impulse_vec[1])
        metrics["impact_torque_impulse_integral_norm"] = float(np.linalg.norm(torque_impulse_integral_vec))
        metrics["impact_torque_impulse_integral_y"] = float(torque_impulse_integral_vec[1])
        metrics["impact_rc_norm"] = float(np.linalg.norm(rc))
        metrics["alpha_at_contact"] = float(data["alpha"][contact_idx])
        metrics["dalpha_before_contact"] = float(data["dalpha"][pre_contact_idx]) if "dalpha" in data else np.nan
        metrics["dalpha_at_contact"] = float(data["dalpha"][contact_idx]) if "dalpha" in data else np.nan
        metrics["alpha_after_impact"] = alpha_after
        metrics["dalpha_after_impact"] = dalpha_after
        metrics["s_plus"] = float(s_plus)
        metrics["dalpha_impact_peak"] = float(np.max(np.abs(dalpha_impact)))
    else:
        metrics["contact_time_actual"] = np.nan
        metrics["contact_delay_from_hook"] = np.nan
        metrics["impact_impulse_norm"] = 0.0
        metrics["impact_impulse_x"] = 0.0
        metrics["impact_impulse_y"] = 0.0
        metrics["impact_impulse_z"] = 0.0
        metrics["impact_torque_impulse_norm"] = 0.0
        metrics["impact_torque_impulse_y"] = 0.0
        metrics["impact_torque_impulse_integral_norm"] = 0.0
        metrics["impact_torque_impulse_integral_y"] = 0.0
        metrics["impact_rc_norm"] = np.nan
        metrics["alpha_at_contact"] = np.nan
        metrics["dalpha_before_contact"] = np.nan
        metrics["dalpha_at_contact"] = np.nan
        metrics["alpha_after_impact"] = np.nan
        metrics["dalpha_after_impact"] = np.nan
        metrics["s_plus"] = np.nan
        metrics["dalpha_impact_peak"] = np.nan
        for delay_s in SPLUS_DELAY_LIST_S:
            delay_label = _metric_delay_label(delay_s)
            metrics[f"alpha_after_{delay_label}"] = np.nan
            metrics[f"dalpha_after_{delay_label}"] = np.nan
            metrics[f"target_ax_mean_{delay_label}"] = np.nan
            metrics[f"target_az_mean_{delay_label}"] = np.nan
            metrics[f"actual_ax_mean_{delay_label}"] = np.nan
            metrics[f"actual_az_mean_{delay_label}"] = np.nan
            for source in ("target", "actual"):
                for sign_name in ("pos", "neg"):
                    metrics[f"s_plus_{source}_{sign_name}_{delay_label}"] = np.nan
                    metrics[f"alpha_eq_{source}_{sign_name}_{delay_label}"] = np.nan
        for win_label, _, _ in S_WINDOW_SPECS:
            for source in ("target", "actual", "hook"):
                metrics[f"s_window_{source}_{win_label}"] = np.nan
                metrics[f"alpha_eq_window_{source}_{win_label}"] = np.nan
                metrics[f"omega_window_{source}_{win_label}"] = np.nan
                metrics[f"{source}_ax_window_{win_label}"] = np.nan
                metrics[f"{source}_az_window_{win_label}"] = np.nan
                metrics[f"{source}_eta_window_{win_label}"] = np.nan
    return metrics


def print_metrics(results):
    print("\n=== Pre-impact state shaping transportation metrics ===")
    for data in results:
        m = data["metrics"]
        print(
            f"{data['label']}: hook_time={data['hook_time']:.3f}s, "
            f"first_epos_peak={m['first_epos_peak']:.4f} m, "
            f"first_alpha_peak={m['first_alpha_peak']:.4f} rad, "
            f"first_epos_rms={m['first_epos_rms']:.4f} m, "
            f"first_alpha_rms={m['first_alpha_rms']:.4f} rad, "
            f"first_force_peak={m['first_force_peak']:.4f} N, "
            f"contact_ratio={m['first_contact_ratio']:.3f}"
        )


def plot_response_comparison(results):
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    for data in results:
        mask = (data["t"] >= PLOT_T_START) & (data["t"] <= PLOT_T_END)
        t = data["t"][mask]
        err_norm = np.linalg.norm(data["err"][mask], axis=1)
        alpha_abs = np.abs(data["alpha"][mask])
        axes[0].plot(t, err_norm, label=data["label"])
        axes[1].plot(t, alpha_abs, label=data["label"])

    for ax in axes:
        for data in results:
            ax.axvline(data["hook_time"], color="k", linestyle=":", linewidth=0.8, alpha=0.35)
        ax.grid(True)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("||e_pos|| (m)")
    axes[0].set_title("Pre-impact State Shaping Response Comparison")
    axes[1].set_ylabel("|alpha| (rad)")
    axes[1].set_xlabel("Time (s)")
    fig.tight_layout()

    output_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(output_dir, exist_ok=True)
    fig_path = os.path.join(output_dir, "preimpact_state_response_comparison.png")
    fig.savefig(fig_path, dpi=160)
    print(f"Saved response comparison plot to: {fig_path}")


def plot_preimpact_acceleration(results):
    fig, axes = plt.subplots(len(results), 1, figsize=(12, 2.4 * len(results)), sharex=True)
    if len(results) == 1:
        axes = [axes]
    for ax, data in zip(axes, results):
        mask = (data["t"] >= PLOT_T_START) & (data["t"] <= PLOT_T_END)
        ax.plot(data["t"][mask], data["target_acc"][mask, 0], label="target ax")
        ax.plot(data["t"][mask], data["target_acc"][mask, 2], label="target az")
        ax.axvline(data["hook_time"], color="k", linestyle=":", linewidth=0.8)
        ax.set_title(data["label"])
        ax.set_ylabel("acc (m/s^2)")
        ax.grid(True)
        ax.legend(fontsize=8)
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("Pre-impact Target Acceleration")
    fig.tight_layout()

    output_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(output_dir, exist_ok=True)
    fig_path = os.path.join(output_dir, "preimpact_state_target_acceleration.png")
    fig.savefig(fig_path, dpi=160)
    print(f"Saved target acceleration plot to: {fig_path}")


def _scan_cost(row):
    contact_penalty = max(0.0, CONTACT_SUCCESS_RATIO - row["first_contact_ratio"]) * 2.0
    return (
        row["first_alpha_peak"]
        + 0.7 * row["first_alpha_rms"]
        + 0.03 * row["first_force_peak"]
        + contact_penalty
    )


def _select_capture_attempt(rows):
    successful = [row for row in rows if row["first_contact_ratio"] >= CONTACT_SUCCESS_RATIO]
    if successful:
        return min(successful, key=_scan_cost), True
    return max(rows, key=lambda row: row["first_contact_ratio"]), False


def run_preimpact_scan():
    rows = []
    init_pos_load = np.array([0.0, 0.0, 0.64])
    init_yaw_load = 0.0
    q_dir, t_dir, *_ = _capture_frame(
        init_pos_load,
        init_yaw_load,
        x_offset=SCAN_X_OFFSET,
        y_offset=SCAN_Y_OFFSET,
        z_offset=SCAN_Z_OFFSET_CANDIDATES[0],
        travel_axis="x",
    )
    if ACCEL_OFFSET_SCAN:
        vn = float(np.sqrt(max(ACCEL_OFFSET_TOTAL_SPEED ** 2 - ACCEL_OFFSET_VT ** 2, 0.0)))
        scan_items = [
            (float(x_offset), vn, float(ACCEL_OFFSET_VT), 0.0, float(post_ax_target))
            for post_ax_target in ACCEL_POST_AX_SCAN
            for x_offset in ACCEL_X_OFFSET_SCAN
        ]
        scan_title = (
            f"post-hook acceleration/offset scan, |v|={ACCEL_OFFSET_TOTAL_SPEED:.2f} m/s, "
            f"vt={ACCEL_OFFSET_VT:.2f} m/s"
        )
    elif PHASE_TIMING_SCAN:
        vn = float(np.sqrt(max(PHASE_TIMING_TOTAL_SPEED ** 2 - PHASE_TIMING_VT ** 2, 0.0)))
        scan_items = [(SCAN_X_OFFSET, vn, float(PHASE_TIMING_VT), float(phase_shift), None) for phase_shift in PHASE_SHIFT_SCAN]
        scan_title = (
            f"phase-timing scan, |v|={PHASE_TIMING_TOTAL_SPEED:.2f} m/s, "
            f"vt={PHASE_TIMING_VT:.2f} m/s"
        )
    elif CONTACT_DELAY_SCAN:
        vn = float(np.sqrt(max(CONTACT_DELAY_TOTAL_SPEED ** 2 - CONTACT_DELAY_VT ** 2, 0.0)))
        scan_items = [(float(x_offset), vn, float(CONTACT_DELAY_VT), 0.0, None) for x_offset in CONTACT_DELAY_X_OFFSET_SCAN]
        scan_title = (
            f"contact-delay scan, |v|={CONTACT_DELAY_TOTAL_SPEED:.2f} m/s, "
            f"vt={CONTACT_DELAY_VT:.2f} m/s"
        )
    elif FIXED_SPEED_SCAN:
        scan_pairs = [
            (float(np.sqrt(max(FIXED_TOTAL_CAPTURE_SPEED ** 2 - vt ** 2, 0.0))), float(vt))
            for vt in FIXED_SPEED_VT_SCAN
            if abs(vt) <= FIXED_TOTAL_CAPTURE_SPEED
        ]
        scan_items = [(SCAN_X_OFFSET, vn, vt, 0.0, None) for vn, vt in scan_pairs]
        scan_title = f"fixed total capture speed = {FIXED_TOTAL_CAPTURE_SPEED:.2f} m/s"
    else:
        scan_pairs = [(float(vn), float(vt)) for vn in VN_SCAN for vt in VT_SCAN]
        scan_items = [(SCAN_X_OFFSET, vn, vt, 0.0, None) for vn, vt in scan_pairs]
        scan_title = "2D v_n/v_t grid"

    print(f"\n=== Running pre-impact scan: {scan_title} ===")
    print(
        f"base x_offset={SCAN_X_OFFSET:+.3f}, "
        f"fixed y_offset={SCAN_Y_OFFSET:+.3f}, "
        f"z-offset candidates={SCAN_Z_OFFSET_CANDIDATES}, "
        "Aforce=0, Aswing=0, no final controller"
    )
    if ACCEL_OFFSET_SCAN:
        print(
            "success-first alignment candidates for accel-offset scan: "
            f"y={ACCEL_Y_OFFSET_CANDIDATES}, z={ACCEL_Z_OFFSET_CANDIDATES}"
        )
    print(f"base q_dir={q_dir}, base t_dir={t_dir}")
    for x_offset, vn, vt, phase_shift, post_ax_target in scan_items:
        attempts = []
        y_candidates = ACCEL_Y_OFFSET_CANDIDATES if ACCEL_OFFSET_SCAN else np.array([SCAN_Y_OFFSET])
        z_candidates = ACCEL_Z_OFFSET_CANDIDATES if ACCEL_OFFSET_SCAN else SCAN_Z_OFFSET_CANDIDATES
        for y_offset in y_candidates:
            for z_offset in z_candidates:
                q_dir_i, t_dir_i, *_ = _capture_frame(
                    init_pos_load,
                    init_yaw_load,
                    x_offset=float(x_offset),
                    y_offset=float(y_offset),
                    z_offset=float(z_offset),
                    travel_axis="x",
                )
                hook_velocity = float(vn) * q_dir_i + float(vt) * t_dir_i
                post_ax_label = "none" if post_ax_target is None else f"{post_ax_target:.2f}"
                variant = {
                    "label": (
                        f"scan phase={phase_shift:+.3f}, x={x_offset:+.3f}, speed={np.linalg.norm(hook_velocity):.2f}, "
                        f"vn={vn:.2f}, vt={vt:+.2f}, y={y_offset:+.3f}, z={z_offset:+.3f}, post_ax={post_ax_label}"
                    ),
                    "kind": "preimpact",
                    "hook_speed": float(np.linalg.norm(hook_velocity)),
                    "hook_velocity": hook_velocity,
                    "x_offset": float(x_offset),
                    "y_offset": float(y_offset),
                    "z_offset": float(z_offset),
                    "coast_s": 0.0,
                    "keep_baseline_hook_time": True,
                    "phase_shift_s": float(phase_shift),
                    "post_ax_target": post_ax_target,
                    "use_force_comp": False,
                    "use_hook_tip_feedback": True,
                }
                print(f"running {variant['label']} ...", flush=True)
                data = run_transportation_variant(variant)
                hook_idx = min(max(int(data["hook_idx"]), 0), len(data["vel"]) - 1)
                hook_vel_actual = data["vel"][hook_idx]
                row = {
                    "vn": float(vn),
                    "vt": float(vt),
                    "x_offset": float(x_offset),
                    "phase_shift_s": float(phase_shift),
                    "post_ax_target": np.nan if post_ax_target is None else float(post_ax_target),
                    "y_offset": float(y_offset),
                    "z_offset": float(z_offset),
                    "hook_speed": float(np.linalg.norm(hook_velocity)),
                    "hook_vn_actual": float(np.dot(hook_vel_actual, q_dir_i)),
                    "hook_vt_actual": float(np.dot(hook_vel_actual, t_dir_i)),
                    "label": variant["label"],
                    **data["metrics"],
                }
                row["scan_cost"] = _scan_cost(row)
                attempts.append(row)
                print(
                    "  phase_shift={phase_shift_s:+.3f}, x_offset={x_offset:+.3f}, "
                    "y_offset={y_offset:+.3f}, z_offset={z_offset:+.3f}, "
                    "post_ax_target={post_ax_target:.3f}, "
                    "alpha_peak={first_alpha_peak:.4f}, "
                    "alpha_rms={first_alpha_rms:.4f}, "
                    "F_peak={first_force_peak:.4f}, contact_ratio={first_contact_ratio:.3f}, "
                    "contact_delay={contact_delay_from_hook:.4f}, "
                    "post_eq_ratio={post_eq_ratio:.4f}, "
                    "dalpha_after={dalpha_after_impact:.4f}, "
                    "actual(vn,vt)=({hook_vn_actual:.3f},{hook_vt_actual:.3f})".format(**row),
                    flush=True,
                )
        selected, success = _select_capture_attempt(attempts)
        selected = dict(selected)
        selected["selected_success"] = float(success)
        selected["attempts"] = attempts
        rows.append(selected)
        print(
            "  -> selected phase_shift={phase_shift_s:+.3f}, x_offset={x_offset:+.3f}, "
            "y_offset={y_offset:+.3f}, z_offset={z_offset:+.3f}, "
            "success={selected_success:.0f}, "
            "contact_ratio={first_contact_ratio:.3f}, "
            "contact_delay={contact_delay_from_hook:.4f}, "
            "dalpha_after={dalpha_after_impact:.4f}, cost={scan_cost:.4f}".format(**selected),
            flush=True,
        )
    return rows


def _grid_from_scan(rows, metric):
    grid = np.full((len(VN_SCAN), len(VT_SCAN)), np.nan)
    for row in rows:
        i = int(np.where(np.isclose(VN_SCAN, row["vn"]))[0][0])
        j = int(np.where(np.isclose(VT_SCAN, row["vt"]))[0][0])
        grid[i, j] = row[metric]
    return grid


def plot_splus_fairness(grouped, output_dir):
    configs = [
        ("target_pos", "target acc, + sign"),
        ("target_neg", "target acc, - sign"),
        ("actual_pos", "actual acc, + sign"),
        ("actual_neg", "actual acc, - sign"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True, sharey=True)
    print("\n=== S+ fairness check: best x_offset by definition ===")
    for ax, (config, title) in zip(axes.ravel(), configs):
        print(f"\n{title}")
        for delay_s in SPLUS_DELAY_LIST_S:
            delay_label = _metric_delay_label(delay_s)
            key = f"s_plus_{config}_{delay_label}"
            post_ax_values = []
            best_x_values = []
            for post_ax_target in sorted(grouped):
                group = grouped[post_ax_target]
                successful = [row for row in group if row["first_contact_ratio"] >= CONTACT_SUCCESS_RATIO]
                finite = [row for row in successful if np.isfinite(row.get(key, np.nan))]
                if not finite:
                    continue
                best = min(finite, key=lambda row: (row[key], row["first_alpha_peak"], row["first_force_peak"]))
                post_ax_values.append(post_ax_target)
                best_x_values.append(best["x_offset"])
            if not post_ax_values:
                continue
            ax.plot(post_ax_values, best_x_values, marker="o", label=f"dt={delay_s:.2f}s")
            x_text = ", ".join(f"{x:+.3f}" for x in best_x_values)
            print(f"  dt={delay_s:.2f}s: best x = [{x_text}]")
        ax.set_title(title)
        ax.set_xlabel(r"target $a_{x,post}$ (m/s$^2$)")
        ax.set_ylabel(r"best $x_{offset}$ (m)")
        ax.grid(True)
        ax.legend(fontsize=8)
    fig.suptitle("S+ Fairness Check: sign, acceleration source, and state delay")
    fig.tight_layout()
    fig_path = os.path.join(output_dir, "preimpact_splus_fairness.png")
    fig.savefig(fig_path, dpi=160)
    print(f"Saved S+ fairness plot to: {fig_path}")


def _best_successful_row(group, metric):
    successful = [row for row in group if row["first_contact_ratio"] >= CONTACT_SUCCESS_RATIO]
    finite = [row for row in successful if np.isfinite(row.get(metric, np.nan))]
    if finite:
        return min(finite, key=lambda row: (row[metric], row["first_alpha_peak"], row["first_force_peak"]))
    return None


def _row_at_offset(group, x_offset):
    matches = [row for row in group if np.isclose(row["x_offset"], x_offset)]
    if not matches:
        return None
    return matches[0]


def plot_swindow_offset_analysis(grouped, output_dir):
    main_key = "s_window_hook_0525"
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True)
    specs = [
        ("first_alpha_peak", r"$\alpha_{peak}$ (rad)"),
        ("first_alpha_rms", r"$\alpha_{rms}$ (rad)"),
        (main_key, r"$S_{win}$ hook actual [0.05,0.25]"),
        ("first_force_peak", r"$F_{peak}$ (N)"),
    ]
    print("\n=== Windowed swing energy scan ===")
    best_alpha_rows = []
    best_window_rows = {label: [] for label, _, _ in S_WINDOW_SPECS}
    for post_ax_target in sorted(grouped):
        group = sorted(grouped[post_ax_target], key=lambda row: row["x_offset"])
        x_offsets = np.array([row["x_offset"] for row in group])
        for ax, (metric, ylabel) in zip(axes.ravel(), specs):
            y = np.array([row[metric] for row in group])
            ax.plot(x_offsets, y, marker="o", label=f"target ax={post_ax_target:.2f}")
            ax.set_ylabel(ylabel)
            ax.grid(True)
        best_alpha = _best_successful_row(group, "first_alpha_peak")
        if best_alpha is not None:
            best_alpha_rows.append(best_alpha)
        summary_parts = []
        for win_label, _, _ in S_WINDOW_SPECS:
            key = f"s_window_hook_{win_label}"
            best_win = _best_successful_row(group, key)
            if best_win is not None:
                best_window_rows[win_label].append(best_win)
                summary_parts.append(f"{win_label}: x={best_win['x_offset']:+.3f}, S={best_win[key]:.5f}")
        print(f"post_ax_target={post_ax_target:.2f}: " + "; ".join(summary_parts))
    for ax in axes.ravel():
        ax.set_xlabel("x_offset (m)")
        ax.legend(fontsize=7)
    fig.suptitle("Windowed Post-impact Swing Energy vs Reference Offset")
    fig.tight_layout()
    fig_path = os.path.join(output_dir, "preimpact_swindow_offset_scan.png")
    fig.savefig(fig_path, dpi=160)
    print(f"Saved S_window offset scan plot to: {fig_path}")

    fig2, axes2 = plt.subplots(2, 2, figsize=(14, 8), sharex=True)
    post_ax_values = sorted(grouped)
    if best_alpha_rows:
        axes2[0, 0].plot(
            [row["post_ax_target"] for row in best_alpha_rows],
            [row["x_offset"] for row in best_alpha_rows],
            marker="o",
            label="alpha_peak best",
        )
    for win_label, _, _ in S_WINDOW_SPECS:
        rows = best_window_rows[win_label]
        if rows:
            axes2[0, 0].plot(
                [row["post_ax_target"] for row in rows],
                [row["x_offset"] for row in rows],
                marker="s",
                label=f"Swin {win_label} best",
            )
    axes2[0, 0].set_ylabel("selected x_offset (m)")
    axes2[0, 0].set_title("Best offset by metric")
    axes2[0, 0].grid(True)
    axes2[0, 0].legend(fontsize=8)

    strategies = [
        ("alpha_peak best", lambda group: _best_successful_row(group, "first_alpha_peak")),
        ("fixed x=-0.030", lambda group: _row_at_offset(group, -0.030)),
        ("fixed x=-0.050", lambda group: _row_at_offset(group, -0.050)),
        ("Swin hook[0.05,0.25] best", lambda group: _best_successful_row(group, main_key)),
    ]
    strategy_rows = {}
    print("\n=== Strategy comparison using S_window hook actual [0.05,0.25] ===")
    for name, selector in strategies:
        rows = []
        for post_ax_target in post_ax_values:
            row = selector(grouped[post_ax_target])
            if row is not None and row["first_contact_ratio"] >= CONTACT_SUCCESS_RATIO:
                rows.append(row)
        strategy_rows[name] = rows
        if rows:
            print(
                f"{name}: mean alpha_peak={np.mean([r['first_alpha_peak'] for r in rows]):.4f}, "
                f"mean alpha_rms={np.mean([r['first_alpha_rms'] for r in rows]):.4f}, "
                f"mean S_win={np.mean([r[main_key] for r in rows]):.5f}, "
                f"mean F_peak={np.mean([r['first_force_peak'] for r in rows]):.4f}, "
                f"mean contact_ratio={np.mean([r['first_contact_ratio'] for r in rows]):.3f}"
            )

    metric_specs = [
        ("first_alpha_peak", r"$\alpha_{peak}$ (rad)", axes2[0, 1]),
        ("first_alpha_rms", r"$\alpha_{rms}$ (rad)", axes2[1, 0]),
        (main_key, r"$S_{win}$", axes2[1, 1]),
    ]
    for metric, ylabel, ax in metric_specs:
        for name, rows in strategy_rows.items():
            if not rows:
                continue
            ax.plot(
                [row["post_ax_target"] for row in rows],
                [row[metric] for row in rows],
                marker="o",
                label=name,
            )
        ax.set_ylabel(ylabel)
        ax.grid(True)
        ax.legend(fontsize=7)
    for ax in axes2.ravel():
        ax.set_xlabel(r"target $a_{x,post}$ (m/s$^2$)")
    fig2.suptitle("Offset-selection Strategy Comparison")
    fig2.tight_layout()
    fig2_path = os.path.join(output_dir, "preimpact_swindow_strategy_compare.png")
    fig2.savefig(fig2_path, dpi=160)
    print(f"Saved S_window strategy comparison plot to: {fig2_path}")


def plot_hook_actual_accel_check(grouped, output_dir):
    main_key = "s_window_hook_0525"
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    print("\n=== Hook actual acceleration check, S_window [0.05,0.25] ===")

    all_rows = [row for group in grouped.values() for row in group if row["first_contact_ratio"] >= CONTACT_SUCCESS_RATIO]
    if not all_rows:
        print("No successful rows available for hook acceleration check.")
        return

    x_offsets = sorted({float(row["x_offset"]) for row in all_rows})
    for x_offset in x_offsets:
        rows = sorted([row for row in all_rows if np.isclose(row["x_offset"], x_offset)],
                      key=lambda row: row["post_ax_target"])
        axes[0, 0].plot(
            [row["post_ax_target"] for row in rows],
            [row["hook_ax_window_0525"] for row in rows],
            marker="o",
            label=f"x={x_offset:+.3f}",
        )
        axes[0, 1].plot(
            [row["post_ax_target"] for row in rows],
            [row["hook_az_window_0525"] for row in rows],
            marker="o",
            label=f"x={x_offset:+.3f}",
        )
        axes[1, 0].plot(
            [row["post_ax_target"] for row in rows],
            [row["hook_eta_window_0525"] for row in rows],
            marker="o",
            label=f"x={x_offset:+.3f}",
        )

    best_rows = []
    for post_ax_target in sorted(grouped):
        group = grouped[post_ax_target]
        best = _best_successful_row(group, main_key)
        if best is not None:
            best_rows.append(best)
            print(
                f"target_ax={post_ax_target:.2f}: best x={best['x_offset']:+.3f}, "
                f"Swin={best[main_key]:.5f}, "
                f"hook_ax_win={best['hook_ax_window_0525']:.4f}, "
                f"hook_az_win={best['hook_az_window_0525']:.4f}, "
                f"eta_h={best['hook_eta_window_0525']:.5f}, "
                f"alpha_peak={best['first_alpha_peak']:.4f}"
            )

    if best_rows:
        eta = np.array([row["hook_eta_window_0525"] for row in best_rows])
        best_x = np.array([row["x_offset"] for row in best_rows])
        target_ax = np.array([row["post_ax_target"] for row in best_rows])
        sc = axes[1, 1].scatter(eta, best_x, c=target_ax, cmap="viridis", s=70)
        for row in best_rows:
            axes[1, 1].annotate(
                f"{row['post_ax_target']:.2f}",
                (row["hook_eta_window_0525"], row["x_offset"]),
                textcoords="offset points",
                xytext=(5, 5),
                fontsize=8,
            )
        valid = np.isfinite(eta) & np.isfinite(best_x)
        if np.count_nonzero(valid) >= 2:
            coeff = np.polyfit(eta[valid], best_x[valid], 1)
            fit_eta = np.linspace(float(np.min(eta[valid])), float(np.max(eta[valid])), 100)
            axes[1, 1].plot(fit_eta, coeff[0] * fit_eta + coeff[1], "k--",
                            label=f"fit corr={_corrcoef_safe(eta[valid], best_x[valid]):.3f}")
            print(
                "Hook-actual formula fit: "
                f"x_offset* = {coeff[1]:+.5f} + ({coeff[0]:+.5f}) * eta_h, "
                f"corr={_corrcoef_safe(eta[valid], best_x[valid]):.3f}"
            )
        fig.colorbar(sc, ax=axes[1, 1], label=r"target $a_{x,post}$")
        axes[1, 1].legend(fontsize=8)

    axes[0, 0].set_ylabel(r"$a_{h,x}^{win}$ (m/s$^2$)")
    axes[0, 0].set_title("Hook actual ax vs target ax")
    axes[0, 1].set_ylabel(r"$a_{h,z}^{win}$ (m/s$^2$)")
    axes[0, 1].set_title("Hook actual az vs target ax")
    axes[1, 0].set_ylabel(r"$\eta_h=a_{h,x}^{win}/(g+a_{h,z}^{win})$")
    axes[1, 0].set_title("Hook equivalent-gravity ratio")
    axes[1, 1].set_xlabel(r"$\eta_h$")
    axes[1, 1].set_ylabel(r"best $x_{offset}^*$ (m)")
    axes[1, 1].set_title(r"Best offset vs hook actual $\eta_h$")
    for ax in axes.ravel():
        ax.grid(True)
        ax.set_xlabel(r"target $a_{x,post}$ (m/s$^2$)" if ax is not axes[1, 1] else ax.get_xlabel())
    for ax in axes[:2].ravel().tolist() + [axes[1, 0]]:
        ax.legend(fontsize=7)
    fig.suptitle("Actual Hook Acceleration Check for Equivalent-Gravity Offset Formula")
    fig.tight_layout()
    fig_path = os.path.join(output_dir, "preimpact_hook_actual_accel_check.png")
    fig.savefig(fig_path, dpi=160)
    print(f"Saved hook actual acceleration check plot to: {fig_path}")


def plot_accel_offset_scan(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault(float(row["post_ax_target"]), []).append(row)

    fig, axes = plt.subplots(2, 3, figsize=(15, 9), sharex=True)
    specs = [
        ("first_alpha_peak", r"$\alpha_{peak}$ (rad)"),
        ("s_plus", r"$S^+$"),
        ("first_alpha_rms", r"$\alpha_{rms}$ (rad)"),
        ("first_force_peak", r"$F_{peak}$ (N)"),
        ("first_contact_ratio", "contact_ratio"),
        ("contact_delay_from_hook", r"$t_c-t_{hook}$ (s)"),
    ]
    best_alpha_rows = []
    best_splus_rows = []
    print("\n=== Acceleration/offset scan best x_offset by alpha_peak and S+ ===")
    for post_ax_target in sorted(grouped):
        group = sorted(grouped[post_ax_target], key=lambda row: row["x_offset"])
        x_offsets = np.array([row["x_offset"] for row in group])
        for ax, (metric, ylabel) in zip(axes.ravel(), specs):
            y = np.array([row[metric] for row in group])
            ax.plot(x_offsets, y, marker="o", label=f"target ax={post_ax_target:.1f}")
            ax.set_ylabel(ylabel)
            ax.grid(True)

        successful = [row for row in group if row["first_contact_ratio"] >= CONTACT_SUCCESS_RATIO]
        if successful:
            best_alpha = min(successful, key=lambda row: (row["first_alpha_peak"], row["first_alpha_rms"], row["first_force_peak"]))
            best_splus = min(successful, key=lambda row: (row["s_plus"], row["first_alpha_peak"], row["first_force_peak"]))
            success_text = "success"
            best_alpha_rows.append(best_alpha)
            best_splus_rows.append(best_splus)
        else:
            best_alpha = max(group, key=lambda row: row["first_contact_ratio"])
            best_splus = best_alpha
            success_text = "fallback"
        print(
            f"post_ax_target={post_ax_target:.2f} ({success_text}): "
            f"best_alpha x={best_alpha['x_offset']:+.3f}, alpha_peak={best_alpha['first_alpha_peak']:.4f}, "
            f"S+={best_alpha['s_plus']:.5f}; "
            f"best_S+ x={best_splus['x_offset']:+.3f}, S+={best_splus['s_plus']:.5f}, "
            f"alpha_peak={best_splus['first_alpha_peak']:.4f}, "
            f"F_peak={best_splus['first_force_peak']:.4f}, contact_ratio={best_splus['first_contact_ratio']:.3f}, "
            f"ratio={best_splus['post_eq_ratio']:.4f}"
        )

    for ax in axes.ravel():
        ax.set_xlabel("x_offset (m)")
        ax.legend(fontsize=8)
    fig.suptitle(
        f"Post-hook Acceleration vs Reference Offset Scan: |v|={ACCEL_OFFSET_TOTAL_SPEED:.2f} m/s, "
        f"vt={ACCEL_OFFSET_VT:.2f} m/s"
    )
    fig.tight_layout()

    output_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(output_dir, exist_ok=True)
    fig_path = os.path.join(output_dir, "preimpact_accel_offset_scan.png")
    fig.savefig(fig_path, dpi=160)
    print(f"Saved acceleration/offset scan plot to: {fig_path}")

    best_alpha_rows = sorted(best_alpha_rows, key=lambda row: row["post_ax_target"])
    best_splus_rows = sorted(best_splus_rows, key=lambda row: row["post_ax_target"])
    if not best_splus_rows:
        print("No acceleration group reached the contact success threshold; skipping formula fit.")
        return
    eq_ratio_alpha = np.array([row["post_eq_ratio"] for row in best_alpha_rows])
    best_x_alpha = np.array([row["x_offset"] for row in best_alpha_rows])
    best_alpha = np.array([row["first_alpha_peak"] for row in best_alpha_rows])
    eq_ratio_s = np.array([row["post_eq_ratio"] for row in best_splus_rows])
    best_x_s = np.array([row["x_offset"] for row in best_splus_rows])
    best_s = np.array([row["s_plus"] for row in best_splus_rows])
    best_s_alpha_peak = np.array([row["first_alpha_peak"] for row in best_splus_rows])
    post_ax_target = np.array([row["post_ax_target"] for row in best_splus_rows])
    valid_fit_alpha = np.isfinite(eq_ratio_alpha) & np.isfinite(best_x_alpha)
    valid_fit_s = np.isfinite(eq_ratio_s) & np.isfinite(best_x_s)

    fig2, axes2 = plt.subplots(1, 3, figsize=(16, 4.8))
    sc = axes2[0].scatter(eq_ratio_alpha, best_x_alpha, c=post_ax_target, cmap="viridis", s=70, label="alpha_peak best")
    axes2[0].scatter(eq_ratio_s, best_x_s, c=post_ax_target, cmap="viridis", s=70, marker="s", label="S+ best")
    for ratio_i, x_i, ax_i in zip(eq_ratio_s, best_x_s, post_ax_target):
        axes2[0].annotate(f"{ax_i:.2f}", (ratio_i, x_i), textcoords="offset points", xytext=(5, 5), fontsize=8)
    if np.count_nonzero(valid_fit_alpha) >= 2:
        coeff_alpha = np.polyfit(eq_ratio_alpha[valid_fit_alpha], best_x_alpha[valid_fit_alpha], 1)
        fit_x = np.linspace(np.min(eq_ratio_alpha[valid_fit_alpha]), np.max(eq_ratio_alpha[valid_fit_alpha]), 100)
        fit_y = coeff_alpha[0] * fit_x + coeff_alpha[1]
        corr_alpha = _corrcoef_safe(eq_ratio_alpha[valid_fit_alpha], best_x_alpha[valid_fit_alpha])
        axes2[0].plot(fit_x, fit_y, "k--", alpha=0.45,
                     label=f"alpha fit corr={corr_alpha:.3f}")
        print(
            "Alpha-peak fit: "
            f"x_offset* = {coeff_alpha[1]:+.5f} + ({coeff_alpha[0]:+.5f}) * a_x/(g+a_z), "
            f"corr={corr_alpha:.3f}"
        )
    if np.count_nonzero(valid_fit_s) >= 2:
        coeff = np.polyfit(eq_ratio_s[valid_fit_s], best_x_s[valid_fit_s], 1)
        fit_x = np.linspace(np.min(eq_ratio_s[valid_fit_s]), np.max(eq_ratio_s[valid_fit_s]), 100)
        fit_y = coeff[0] * fit_x + coeff[1]
        corr = _corrcoef_safe(eq_ratio_s[valid_fit_s], best_x_s[valid_fit_s])
        axes2[0].plot(fit_x, fit_y, "r--", label=f"S+ fit corr={corr:.3f}")
        print(
            "S+ fit for formula 1: "
            f"x_offset* = {coeff[1]:+.5f} + ({coeff[0]:+.5f}) * a_x/(g+a_z), "
            f"corr={corr:.3f}"
        )
        print(
            "Formula-1 interpretation: "
            f"x_bias={coeff[1]:+.5f} m, k_L_times_L={-coeff[0]:+.5f} m"
        )
    axes2[0].legend(fontsize=8)
    axes2[0].set_xlabel(r"$a_{x,post}/(g+a_{z,post})$")
    axes2[0].set_ylabel(r"best $x_{offset}^*$ (m)")
    axes2[0].set_title("Best offset vs equivalent-gravity tilt")
    axes2[0].grid(True)
    fig2.colorbar(sc, ax=axes2[0], label=r"target $a_{x,post}$ (m/s$^2$)")

    axes2[1].plot(post_ax_target, best_alpha, marker="o")
    for ax_i, alpha_i, x_i in zip(post_ax_target, best_alpha, best_x_alpha):
        axes2[1].annotate(f"x={x_i:+.2f}", (ax_i, alpha_i), textcoords="offset points", xytext=(5, 5), fontsize=8)
    axes2[1].set_xlabel(r"target $a_{x,post}$ (m/s$^2$)")
    axes2[1].set_ylabel(r"best $\alpha_{peak}$ (rad)")
    axes2[1].set_title("Best alpha-peak selection")
    axes2[1].grid(True)
    axes2[2].plot(post_ax_target, best_s, marker="s", label="S+")
    axes2[2].plot(post_ax_target, best_s_alpha_peak, marker="o", label="alpha_peak at S+ best")
    for ax_i, s_i, x_i in zip(post_ax_target, best_s, best_x_s):
        axes2[2].annotate(f"x={x_i:+.2f}", (ax_i, s_i), textcoords="offset points", xytext=(5, 5), fontsize=8)
    axes2[2].set_xlabel(r"target $a_{x,post}$ (m/s$^2$)")
    axes2[2].set_ylabel(r"$S^+$ / $\alpha_{peak}$")
    axes2[2].set_title("Best S+ selection")
    axes2[2].grid(True)
    axes2[2].legend(fontsize=8)
    fig2.suptitle("Reference-offset formula check")
    fig2.tight_layout()
    fit_path = os.path.join(output_dir, "preimpact_accel_offset_fit.png")
    fig2.savefig(fit_path, dpi=160)
    print(f"Saved acceleration/offset fit plot to: {fit_path}")
    plot_splus_fairness(grouped, output_dir)
    plot_swindow_offset_analysis(grouped, output_dir)
    plot_hook_actual_accel_check(grouped, output_dir)


def plot_preimpact_scan(rows):
    if ACCEL_OFFSET_SCAN:
        plot_accel_offset_scan(rows)
        return

    if PHASE_TIMING_SCAN:
        plot_phase_timing_scan(rows)
        return

    if CONTACT_DELAY_SCAN:
        plot_contact_delay_scan(rows)
        return

    if FIXED_SPEED_SCAN:
        rows_sorted = sorted(rows, key=lambda row: row["vt"])
        vt = np.array([row["vt"] for row in rows_sorted])
        vn = np.array([row["vn"] for row in rows_sorted])
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
        specs = [
            ("first_alpha_peak", "alpha_peak (rad)"),
            ("first_alpha_rms", "alpha_rms (rad)"),
            ("first_force_peak", "F_peak (N)"),
            ("first_contact_ratio", "contact_ratio"),
        ]
        for ax, (metric, title) in zip(axes.ravel(), specs):
            y = np.array([row[metric] for row in rows_sorted])
            ax.plot(vt, y, marker="o")
            for x_i, y_i, vn_i in zip(vt, y, vn):
                ax.annotate(f"vn={vn_i:.2f}", (x_i, y_i), textcoords="offset points", xytext=(0, 6),
                            ha="center", fontsize=7)
            ax.set_title(title)
            ax.set_xlabel("v_t^- target (m/s)")
            ax.grid(True)
        axes[0, 0].set_ylabel("rad")
        axes[0, 1].set_ylabel("rad")
        axes[1, 0].set_ylabel("N")
        axes[1, 1].set_ylabel("ratio")
        fig.suptitle(f"Fixed-Speed Pre-impact Scan: |v|={FIXED_TOTAL_CAPTURE_SPEED:.2f} m/s")
        fig.tight_layout()

        output_dir = os.path.join(os.path.dirname(__file__), "results")
        os.makedirs(output_dir, exist_ok=True)
        fig_path = os.path.join(output_dir, "preimpact_fixed_speed_scan.png")
        fig.savefig(fig_path, dpi=160)
        print(f"Saved fixed-speed pre-impact scan plot to: {fig_path}")
        plot_impulse_correlation(rows_sorted)
        plot_impact_mechanism_correlation(rows_sorted)
        plot_alpha_dot_driver_correlation(rows_sorted)
        return

    specs = [
        ("first_alpha_peak", "alpha_peak (rad)"),
        ("first_alpha_rms", "alpha_rms (rad)"),
        ("first_force_peak", "F_peak (N)"),
        ("first_contact_ratio", "contact_ratio"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True)
    for ax, (metric, title) in zip(axes.ravel(), specs):
        values = _grid_from_scan(rows, metric)
        image = ax.imshow(values, origin="lower", aspect="auto", cmap="viridis")
        ax.set_title(title)
        ax.set_xlabel("v_t^- target (m/s)")
        ax.set_ylabel("v_n^- target (m/s)")
        ax.set_xticks(np.arange(len(VT_SCAN)), [f"{v:+.2f}" for v in VT_SCAN])
        ax.set_yticks(np.arange(len(VN_SCAN)), [f"{v:.2f}" for v in VN_SCAN])
        for i in range(len(VN_SCAN)):
            for j in range(len(VT_SCAN)):
                value = values[i, j]
                text = "nan" if not np.isfinite(value) else f"{value:.3f}"
                ax.text(j, i, text, ha="center", va="center", color="white", fontsize=6)
        fig.colorbar(image, ax=ax, shrink=0.82)
    fig.suptitle("Pre-impact State Scan: normal and tangential capture velocity")
    fig.tight_layout()

    output_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(output_dir, exist_ok=True)
    fig_path = os.path.join(output_dir, "preimpact_state_scan_heatmap.png")
    fig.savefig(fig_path, dpi=160)
    print(f"Saved pre-impact scan heatmap to: {fig_path}")


def plot_phase_timing_scan(rows):
    rows_sorted = sorted(rows, key=lambda row: row["phase_shift_s"])
    phase_shift = np.array([row["phase_shift_s"] for row in rows_sorted])
    contact_delay = np.array([row["contact_delay_from_hook"] for row in rows_sorted])
    dalpha_after = np.array([row["dalpha_after_impact"] for row in rows_sorted])
    dalpha_after_abs = np.abs(dalpha_after)
    alpha_peak = np.array([row["first_alpha_peak"] for row in rows_sorted])
    alpha_rms = np.array([row["first_alpha_rms"] for row in rows_sorted])
    force_peak = np.array([row["first_force_peak"] for row in rows_sorted])
    contact_ratio = np.array([row["first_contact_ratio"] for row in rows_sorted])

    fig, axes = plt.subplots(4, 2, figsize=(13, 12), sharex=True)
    plots = [
        (contact_delay, r"$t_c-t_{hook}$ (s)"),
        (contact_ratio, "contact_ratio"),
        (dalpha_after, r"$\dot{\alpha}(t_c+\Delta t)$ (rad/s)"),
        (dalpha_after_abs, r"$|\dot{\alpha}(t_c+\Delta t)|$ (rad/s)"),
        (alpha_peak, r"$\alpha_{peak}$ (rad)"),
        (alpha_rms, r"$\alpha_{rms}$ (rad)"),
        (force_peak, r"$F_{peak}$ (N)"),
        (np.array([row["scan_cost"] for row in rows_sorted]), "scan_cost"),
    ]
    for ax, (y, ylabel) in zip(axes.ravel(), plots):
        ax.plot(phase_shift, y, marker="o")
        for x_i, y_i in zip(phase_shift, y):
            text = "nan" if not np.isfinite(y_i) else f"{y_i:.3f}"
            ax.annotate(text, (x_i, y_i), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7)
        ax.set_ylabel(ylabel)
        ax.grid(True)
    axes[-1, 0].set_xlabel(r"$\Delta t_{phase}$ (s)")
    axes[-1, 1].set_xlabel(r"$\Delta t_{phase}$ (s)")
    fig.suptitle(
        f"Phase-Timing Scan: |v|={PHASE_TIMING_TOTAL_SPEED:.2f} m/s, "
        f"vt={PHASE_TIMING_VT:.2f} m/s"
    )
    fig.tight_layout()

    output_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(output_dir, exist_ok=True)
    fig_path = os.path.join(output_dir, "preimpact_phase_timing_scan.png")
    fig.savefig(fig_path, dpi=160)
    print(f"Saved phase-timing scan plot to: {fig_path}")

    valid = [row for row in rows_sorted if row["first_contact_ratio"] >= CONTACT_SUCCESS_RATIO]
    if valid:
        phase_valid = np.array([row["phase_shift_s"] for row in valid])
        delay = np.array([row["contact_delay_from_hook"] for row in valid])
        dalpha = np.array([row["dalpha_after_impact"] for row in valid])
        dalpha_abs = np.abs(dalpha)
        alpha = np.array([row["first_alpha_peak"] for row in valid])
        fig2, axes2 = plt.subplots(2, 2, figsize=(11, 8))
        chain = [
            (phase_valid, delay, r"$\Delta t_{phase}$ (s)", r"$t_c-t_{hook}$ (s)"),
            (delay, dalpha, r"$t_c-t_{hook}$ (s)", r"$\dot{\alpha}(t_c+\Delta t)$ (rad/s)"),
            (dalpha_abs, alpha, r"$|\dot{\alpha}(t_c+\Delta t)|$ (rad/s)", r"$\alpha_{peak}$ (rad)"),
            (delay, alpha, r"$t_c-t_{hook}$ (s)", r"$\alpha_{peak}$ (rad)"),
        ]
        print("Phase-timing scan correlations over successful cases:")
        for ax, (x, y, xlabel, ylabel) in zip(axes2.ravel(), chain):
            corr = _corrcoef_safe(x, y)
            sc = ax.scatter(x, y, c=phase_valid, cmap="coolwarm", s=52)
            for x_i, y_i, ph_i in zip(x, y, phase_valid):
                ax.annotate(f"{ph_i:+.2f}", (x_i, y_i), textcoords="offset points", xytext=(4, 4), fontsize=7)
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            ax.set_title(f"corr={corr:.3f}" if np.isfinite(corr) else "corr=nan")
            ax.grid(True)
            print(f"  corr({xlabel}, {ylabel})={corr:.3f}")
        fig2.colorbar(sc, ax=axes2.ravel(), shrink=0.8, label=r"$\Delta t_{phase}$ (s)")
        fig2.suptitle("Phase Timing Mechanism")
        fig2.tight_layout()
        fig2_path = os.path.join(output_dir, "preimpact_phase_timing_mechanism.png")
        fig2.savefig(fig2_path, dpi=160)
        print(f"Saved phase-timing mechanism plot to: {fig2_path}")
    else:
        print("No successful-contact cases for phase-timing mechanism plot.")


def plot_contact_delay_scan(rows):
    rows_sorted = sorted(rows, key=lambda row: row["x_offset"])
    x_offset = np.array([row["x_offset"] for row in rows_sorted])
    contact_delay = np.array([row["contact_delay_from_hook"] for row in rows_sorted])
    dalpha_after = np.array([row["dalpha_after_impact"] for row in rows_sorted])
    alpha_peak = np.array([row["first_alpha_peak"] for row in rows_sorted])
    alpha_rms = np.array([row["first_alpha_rms"] for row in rows_sorted])
    force_peak = np.array([row["first_force_peak"] for row in rows_sorted])
    contact_ratio = np.array([row["first_contact_ratio"] for row in rows_sorted])

    fig, axes = plt.subplots(3, 2, figsize=(13, 10), sharex=True)
    plots = [
        (contact_delay, r"$t_c-t_{hook}$ (s)"),
        (dalpha_after, r"$\dot{\alpha}(t_c+\Delta t)$ (rad/s)"),
        (alpha_peak, r"$\alpha_{peak}$ (rad)"),
        (alpha_rms, r"$\alpha_{rms}$ (rad)"),
        (force_peak, r"$F_{peak}$ (N)"),
        (contact_ratio, "contact_ratio"),
    ]
    for ax, (y, ylabel) in zip(axes.ravel(), plots):
        ax.plot(x_offset, y, marker="o")
        for x_i, y_i in zip(x_offset, y):
            text = "nan" if not np.isfinite(y_i) else f"{y_i:.3f}"
            ax.annotate(text, (x_i, y_i), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7)
        ax.set_ylabel(ylabel)
        ax.grid(True)
    axes[-1, 0].set_xlabel("x_offset (m)")
    axes[-1, 1].set_xlabel("x_offset (m)")
    fig.suptitle(
        f"Contact-Delay Scan: |v|={CONTACT_DELAY_TOTAL_SPEED:.2f} m/s, "
        f"vt={CONTACT_DELAY_VT:.2f} m/s"
    )
    fig.tight_layout()

    output_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(output_dir, exist_ok=True)
    fig_path = os.path.join(output_dir, "preimpact_contact_delay_scan.png")
    fig.savefig(fig_path, dpi=160)
    print(f"Saved contact-delay scan plot to: {fig_path}")

    valid = [row for row in rows_sorted if row["first_contact_ratio"] >= CONTACT_SUCCESS_RATIO]
    if valid:
        delay = np.array([row["contact_delay_from_hook"] for row in valid])
        dalpha = np.array([row["dalpha_after_impact"] for row in valid])
        alpha = np.array([row["first_alpha_peak"] for row in valid])
        force = np.array([row["first_force_peak"] for row in valid])
        x_valid = np.array([row["x_offset"] for row in valid])
        fig2, axes2 = plt.subplots(2, 2, figsize=(11, 8))
        chain = [
            (delay, dalpha, r"$t_c-t_{hook}$ (s)", r"$\dot{\alpha}(t_c+\Delta t)$ (rad/s)"),
            (delay, alpha, r"$t_c-t_{hook}$ (s)", r"$\alpha_{peak}$ (rad)"),
            (dalpha, alpha, r"$\dot{\alpha}(t_c+\Delta t)$ (rad/s)", r"$\alpha_{peak}$ (rad)"),
            (delay, force, r"$t_c-t_{hook}$ (s)", r"$F_{peak}$ (N)"),
        ]
        print("Contact-delay scan correlations over successful cases:")
        for ax, (x, y, xlabel, ylabel) in zip(axes2.ravel(), chain):
            corr = _corrcoef_safe(x, y)
            sc = ax.scatter(x, y, c=x_valid, cmap="coolwarm", s=52)
            for x_i, y_i, xo_i in zip(x, y, x_valid):
                ax.annotate(f"{xo_i:+.3f}", (x_i, y_i), textcoords="offset points", xytext=(4, 4), fontsize=7)
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            ax.set_title(f"corr={corr:.3f}" if np.isfinite(corr) else "corr=nan")
            ax.grid(True)
            print(f"  corr({xlabel}, {ylabel})={corr:.3f}")
        fig2.colorbar(sc, ax=axes2.ravel(), shrink=0.8, label="x_offset (m)")
        fig2.suptitle("Contact Delay Mechanism")
        fig2.tight_layout()
        fig2_path = os.path.join(output_dir, "preimpact_contact_delay_mechanism.png")
        fig2.savefig(fig2_path, dpi=160)
        print(f"Saved contact-delay mechanism plot to: {fig2_path}")
    else:
        print("No successful-contact cases for contact-delay mechanism plot.")


def _corrcoef_safe(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    if np.count_nonzero(mask) < 3:
        return np.nan
    x = x[mask]
    y = y[mask]
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def plot_impulse_correlation(rows):
    valid = [row for row in rows if row["first_contact_ratio"] >= CONTACT_SUCCESS_RATIO]
    if not valid:
        print("No successful-contact cases for impulse correlation plot.")
        return

    impulse = np.array([row["impact_impulse_norm"] for row in valid])
    torque_impulse = np.array([row["impact_torque_impulse_norm"] for row in valid])
    alpha_peak = np.array([row["first_alpha_peak"] for row in valid])
    epos_peak = np.array([row["first_epos_peak"] for row in valid])
    vt = np.array([row["vt"] for row in valid])

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    plots = [
        (impulse, epos_peak, r"$||\Lambda||$ (N s)", r"$e_{pos,peak}$ (m)",
         _corrcoef_safe(impulse, epos_peak)),
        (impulse, alpha_peak, r"$||\Lambda||$ (N s)", r"$\alpha_{peak}$ (rad)",
         _corrcoef_safe(impulse, alpha_peak)),
        (torque_impulse, alpha_peak, r"$||r_c \times \Lambda||$ (N m s)", r"$\alpha_{peak}$ (rad)",
         _corrcoef_safe(torque_impulse, alpha_peak)),
    ]
    for ax, (x, y, xlabel, ylabel, corr) in zip(axes, plots):
        sc = ax.scatter(x, y, c=vt, cmap="viridis", s=48)
        for x_i, y_i, vt_i in zip(x, y, vt):
            ax.annotate(f"{vt_i:.2f}", (x_i, y_i), textcoords="offset points", xytext=(4, 4), fontsize=7)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(f"corr={corr:.3f}" if np.isfinite(corr) else "corr=nan")
        ax.grid(True)
    fig.colorbar(sc, ax=axes, shrink=0.8, label=r"$v_t^-$ target (m/s)")
    fig.suptitle(f"Impact Impulse Correlations, window={IMPACT_WINDOW_S:.2f}s")
    fig.tight_layout()

    output_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(output_dir, exist_ok=True)
    fig_path = os.path.join(output_dir, "preimpact_impulse_correlation.png")
    fig.savefig(fig_path, dpi=160)
    print(f"Saved impulse correlation plot to: {fig_path}")
    print(
        "Impulse correlations over successful cases: "
        f"corr(||Lambda||, epos_peak)={_corrcoef_safe(impulse, epos_peak):.3f}, "
        f"corr(||Lambda||, alpha_peak)={_corrcoef_safe(impulse, alpha_peak):.3f}, "
        f"corr(||r x Lambda||, alpha_peak)={_corrcoef_safe(torque_impulse, alpha_peak):.3f}"
    )


def plot_impact_mechanism_correlation(rows):
    valid = [row for row in rows if row["first_contact_ratio"] >= CONTACT_SUCCESS_RATIO]
    if not valid:
        print("No successful-contact cases for impact mechanism plot.")
        return

    alpha_peak = np.array([row["first_alpha_peak"] for row in valid])
    vt = np.array([row["vt"] for row in valid])
    entries = [
        ("impact_impulse_x", r"$\Lambda_x$ (N s)"),
        ("impact_impulse_z", r"$\Lambda_z$ (N s)"),
        ("impact_torque_impulse_y", r"$(r_c(t_c) \times \Lambda)_y$ (N m s)"),
        ("impact_torque_impulse_integral_y", r"$\int(r_c(t)\times F)_y dt$ (N m s)"),
        ("dalpha_impact_peak", r"$|\dot{\alpha}|_{impact,peak}$ (rad/s)"),
        ("dalpha_after_impact", r"$\dot{\alpha}(t_c+\Delta t)$ (rad/s)"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes_flat = axes.ravel()
    for ax, (key, xlabel) in zip(axes_flat, entries):
        x = np.array([row[key] for row in valid])
        corr = _corrcoef_safe(x, alpha_peak)
        sc = ax.scatter(x, alpha_peak, c=vt, cmap="viridis", s=48)
        for x_i, y_i, vt_i in zip(x, alpha_peak, vt):
            ax.annotate(f"{vt_i:.2f}", (x_i, y_i), textcoords="offset points", xytext=(4, 4), fontsize=7)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(r"$\alpha_{peak}$ (rad)")
        ax.set_title(f"corr={corr:.3f}" if np.isfinite(corr) else "corr=nan")
        ax.grid(True)
    fig.colorbar(sc, ax=axes_flat, shrink=0.8, label=r"$v_t^-$ target (m/s)")
    fig.suptitle(f"Impact Mechanism Correlations, window={IMPACT_WINDOW_S:.2f}s")
    fig.tight_layout()

    output_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(output_dir, exist_ok=True)
    fig_path = os.path.join(output_dir, "preimpact_impact_mechanism_correlation.png")
    fig.savefig(fig_path, dpi=160)
    print(f"Saved impact mechanism correlation plot to: {fig_path}")
    print("Impact mechanism correlations over successful cases:")
    for key, _ in entries:
        x = np.array([row[key] for row in valid])
        print(f"  corr({key}, alpha_peak)={_corrcoef_safe(x, alpha_peak):.3f}")

    torque_integral_y = np.array([row["impact_torque_impulse_integral_y"] for row in valid])
    dalpha_after = np.array([row["dalpha_after_impact"] for row in valid])
    fig2, axes2 = plt.subplots(1, 2, figsize=(11, 4.5))
    chain_plots = [
        (torque_integral_y, dalpha_after,
         r"$\int(r_c(t)\times F)_y dt$ (N m s)",
         r"$\dot{\alpha}(t_c+\Delta t)$ (rad/s)"),
        (dalpha_after, alpha_peak,
         r"$\dot{\alpha}(t_c+\Delta t)$ (rad/s)",
         r"$\alpha_{peak}$ (rad)"),
    ]
    for ax, (x, y, xlabel, ylabel) in zip(axes2, chain_plots):
        corr = _corrcoef_safe(x, y)
        sc2 = ax.scatter(x, y, c=vt, cmap="viridis", s=48)
        for x_i, y_i, vt_i in zip(x, y, vt):
            ax.annotate(f"{vt_i:.2f}", (x_i, y_i), textcoords="offset points", xytext=(4, 4), fontsize=7)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(f"corr={corr:.3f}" if np.isfinite(corr) else "corr=nan")
        ax.grid(True)
    fig2.colorbar(sc2, ax=axes2, shrink=0.8, label=r"$v_t^-$ target (m/s)")
    fig2.suptitle("Impact Momentum Chain")
    fig2.tight_layout()
    chain_path = os.path.join(output_dir, "preimpact_impact_momentum_chain.png")
    fig2.savefig(chain_path, dpi=160)
    print(f"Saved impact momentum-chain plot to: {chain_path}")
    print(
        "Impact momentum chain correlations: "
        f"corr(int_tau_y, dalpha_after)={_corrcoef_safe(torque_integral_y, dalpha_after):.3f}, "
        f"corr(dalpha_after, alpha_peak)={_corrcoef_safe(dalpha_after, alpha_peak):.3f}"
    )


def plot_alpha_dot_driver_correlation(rows):
    valid = [row for row in rows if row["first_contact_ratio"] >= CONTACT_SUCCESS_RATIO]
    if not valid:
        print("No successful-contact cases for alpha-dot driver plot.")
        return

    dalpha_after = np.array([row["dalpha_after_impact"] for row in valid])
    vt = np.array([row["vt"] for row in valid])
    entries = [
        ("vt", r"$v_t^-$ target (m/s)"),
        ("vn", r"$v_n^-$ target (m/s)"),
        ("hook_vt_actual", r"$v_t^-$ actual (m/s)"),
        ("hook_vn_actual", r"$v_n^-$ actual (m/s)"),
        ("contact_delay_from_hook", r"$t_c-t_{hook}$ (s)"),
        ("first_force_peak", r"$F_{peak}$ (N)"),
        ("impact_impulse_x", r"$\Lambda_x$ (N s)"),
        ("impact_impulse_z", r"$\Lambda_z$ (N s)"),
        ("impact_impulse_norm", r"$||\Lambda||$ (N s)"),
    ]

    fig, axes = plt.subplots(3, 3, figsize=(15, 11))
    axes_flat = axes.ravel()
    print("Alpha-dot driver correlations over successful cases:")
    for ax, (key, xlabel) in zip(axes_flat, entries):
        x = np.array([row[key] for row in valid])
        corr = _corrcoef_safe(x, dalpha_after)
        sc = ax.scatter(x, dalpha_after, c=vt, cmap="viridis", s=42)
        for x_i, y_i, vt_i in zip(x, dalpha_after, vt):
            ax.annotate(f"{vt_i:.2f}", (x_i, y_i), textcoords="offset points", xytext=(4, 4), fontsize=7)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(r"$\dot{\alpha}(t_c+\Delta t)$ (rad/s)")
        ax.set_title(f"corr={corr:.3f}" if np.isfinite(corr) else "corr=nan")
        ax.grid(True)
        print(f"  corr({key}, dalpha_after)={corr:.3f}")
    fig.colorbar(sc, ax=axes_flat, shrink=0.8, label=r"$v_t^-$ target (m/s)")
    fig.suptitle(f"Drivers of Residual Swing Rate, window={IMPACT_WINDOW_S:.2f}s")
    fig.tight_layout()

    output_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(output_dir, exist_ok=True)
    fig_path = os.path.join(output_dir, "preimpact_alpha_dot_driver_correlation.png")
    fig.savefig(fig_path, dpi=160)
    print(f"Saved alpha-dot driver correlation plot to: {fig_path}")


def print_preimpact_scan_summary(rows):
    finite = [
        row for row in rows
        if np.isfinite(row["first_alpha_peak"])
        and np.isfinite(row["first_epos_rms"])
        and np.isfinite(row["first_contact_ratio"])
    ]
    if not finite:
        print("No finite scan results.")
        return
    for row in finite:
        row["scan_cost"] = _scan_cost(row)
    contact_valid = [row for row in finite if row["first_contact_ratio"] >= CONTACT_SUCCESS_RATIO]
    pool = contact_valid if contact_valid else finite
    best_cost = sorted(pool, key=lambda row: row["scan_cost"])
    best_alpha = sorted(pool, key=lambda row: (row["first_alpha_peak"], row["first_force_peak"], -row["first_contact_ratio"]))

    print("\n=== Best scan cases by combined cost ===")
    if not contact_valid:
        print(f"No case reached contact_ratio >= {CONTACT_SUCCESS_RATIO:.2f}; showing penalized best cases instead.")
    for row in best_cost[:6]:
        print(
            f"vn={row['vn']:.2f}, vt={row['vt']:+.2f}, "
            f"phase_shift={row.get('phase_shift_s', 0.0):+.3f}, "
            f"post_ax_target={row.get('post_ax_target', np.nan):.3f}, "
            f"x_offset={row['x_offset']:+.3f}, y_offset={row['y_offset']:+.3f}, z_offset={row['z_offset']:+.3f}: "
            f"cost={row['scan_cost']:.4f}, alpha_peak={row['first_alpha_peak']:.4f}, "
            f"alpha_rms={row['first_alpha_rms']:.4f}, "
            f"F_peak={row['first_force_peak']:.4f}, contact_ratio={row['first_contact_ratio']:.3f}, "
            f"actual(vn,vt)=({row['hook_vn_actual']:.3f},{row['hook_vt_actual']:.3f})"
        )

    print("\n=== Best scan cases by alpha_peak ===")
    for row in best_alpha[:6]:
        print(
            f"vn={row['vn']:.2f}, vt={row['vt']:+.2f}, "
            f"phase_shift={row.get('phase_shift_s', 0.0):+.3f}, "
            f"post_ax_target={row.get('post_ax_target', np.nan):.3f}, "
            f"x_offset={row['x_offset']:+.3f}, y_offset={row['y_offset']:+.3f}, z_offset={row['z_offset']:+.3f}: "
            f"alpha_peak={row['first_alpha_peak']:.4f}, alpha_rms={row['first_alpha_rms']:.4f}, "
            f"F_peak={row['first_force_peak']:.4f}, "
            f"contact_ratio={row['first_contact_ratio']:.3f}"
        )

    best = best_cost[0]
    print(
        "\nRecommended fixed pre-impact state from this scan: "
        f"vn={best['vn']:.2f}, vt={best['vt']:+.2f}, "
        f"phase_shift={best.get('phase_shift_s', 0.0):+.3f}, "
        f"post_ax_target={best.get('post_ax_target', np.nan):.3f}, "
        f"x_offset={best['x_offset']:+.3f}, "
        f"y_offset={best['y_offset']:+.3f}, z_offset={best['z_offset']:+.3f}"
    )


def _make_preimpact_variant(label, post_ax_target, x_offset):
    init_pos_load = np.array([0.0, 0.0, 0.64])
    init_yaw_load = 0.0
    q_dir, t_dir, *_ = _capture_frame(
        init_pos_load,
        init_yaw_load,
        x_offset=float(x_offset),
        y_offset=SCAN_Y_OFFSET,
        z_offset=float(SCAN_Z_OFFSET_CANDIDATES[0]),
        travel_axis="x",
    )
    vn = float(np.sqrt(max(ACCEL_OFFSET_TOTAL_SPEED ** 2 - ACCEL_OFFSET_VT ** 2, 0.0)))
    hook_velocity = vn * q_dir + float(ACCEL_OFFSET_VT) * t_dir
    return {
        "label": label,
        "kind": "preimpact",
        "hook_speed": float(np.linalg.norm(hook_velocity)),
        "hook_velocity": hook_velocity,
        "x_offset": float(x_offset),
        "y_offset": SCAN_Y_OFFSET,
        "z_offset": float(SCAN_Z_OFFSET_CANDIDATES[0]),
        "coast_s": 0.0,
        "keep_baseline_hook_time": True,
        "phase_shift_s": 0.0,
        "post_ax_target": float(post_ax_target),
        "use_force_comp": False,
        "use_hook_tip_feedback": True,
    }


def build_branch_mode_variants():
    variants = []
    for post_ax in BRANCH_POST_AX_LIST:
        for x_offset in BRANCH_X_OFFSET_LIST:
            variants.append(
                _make_preimpact_variant(
                    f"ax={post_ax:.2f}, x={x_offset:+.3f}",
                    post_ax,
                    x_offset,
                )
            )
    return variants


def print_branch_mode_summary(results):
    print("\n=== Branch contact-mode comparison summary ===")
    for data in results:
        m = data["metrics"]
        v = data["variant"]
        print(
            f"ax={v['post_ax_target']:.2f}, x={v['x_offset']:+.3f}: "
            f"alpha_peak={m['first_alpha_peak']:.4f}, alpha_rms={m['first_alpha_rms']:.4f}, "
            f"S+={m['s_plus']:.5f}, alpha+={m['alpha_after_impact']:.4f}, "
            f"dalpha+={m['dalpha_after_impact']:.4f}, F_peak={m['first_force_peak']:.4f}, "
            f"contact_ratio={m['first_contact_ratio']:.3f}, delay={m['contact_delay_from_hook']:.4f}"
        )

    print("\nBest offset by metric for each post_ax:")
    for post_ax in BRANCH_POST_AX_LIST:
        group = [data for data in results if np.isclose(data["variant"]["post_ax_target"], post_ax)]
        successful = [data for data in group if data["metrics"]["first_contact_ratio"] >= CONTACT_SUCCESS_RATIO]
        pool = successful if successful else group
        best_alpha = min(pool, key=lambda data: data["metrics"]["first_alpha_peak"])
        best_s = min(pool, key=lambda data: data["metrics"]["s_plus"])
        print(
            f"ax={post_ax:.2f}: "
            f"best alpha_peak x={best_alpha['variant']['x_offset']:+.3f} "
            f"({best_alpha['metrics']['first_alpha_peak']:.4f}), "
            f"best S+ x={best_s['variant']['x_offset']:+.3f} "
            f"({best_s['metrics']['s_plus']:.5f})"
        )


def plot_branch_mode_time_series(results):
    output_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(output_dir, exist_ok=True)
    for post_ax in BRANCH_POST_AX_LIST:
        group = sorted(
            [data for data in results if np.isclose(data["variant"]["post_ax_target"], post_ax)],
            key=lambda data: data["variant"]["x_offset"],
        )
        if not group:
            continue
        hook_time = group[0]["hook_time"]
        t0 = hook_time - 0.45
        t1 = hook_time + 1.25
        fig, axes = plt.subplots(5, 1, figsize=(13, 12), sharex=True)
        for data in group:
            label = f"x={data['variant']['x_offset']:+.3f}"
            mask = (data["t"] >= t0) & (data["t"] <= t1)
            t = data["t"][mask]
            force_norm = np.linalg.norm(data["constraint_force"][mask], axis=1)
            axes[0].plot(t, data["alpha"][mask], label=label)
            axes[1].plot(t, data["dalpha"][mask], label=label)
            axes[2].plot(t, force_norm, label=label)
            axes[3].plot(t, data["hook_load_dist"][mask], label=label)
            axes[4].plot(t, data["hook_load_rel"][mask, 0], label=f"{label} rel_x")
            axes[4].plot(t, data["hook_load_rel"][mask, 2], linestyle="--", label=f"{label} rel_z")
            axes[2].axhline(CONTACT_FORCE_THRESHOLD_N, color="k", linestyle=":", linewidth=0.8, alpha=0.6)
            if np.isfinite(data["metrics"]["contact_time_actual"]):
                for ax in axes:
                    ax.axvline(data["metrics"]["contact_time_actual"], color=axes[0].lines[-1].get_color(),
                               linestyle=":", linewidth=0.8, alpha=0.45)

        axes[0].set_ylabel("alpha (rad)")
        axes[1].set_ylabel("alpha_dot (rad/s)")
        axes[2].set_ylabel("|F_contact| (N)")
        axes[3].set_ylabel("hook-load dist (m)")
        axes[4].set_ylabel("rel pos (m)")
        axes[4].set_xlabel("Time (s)")
        for ax in axes:
            ax.axvline(hook_time, color="k", linestyle="--", linewidth=0.8, alpha=0.45)
            ax.grid(True)
            ax.legend(fontsize=8, ncol=3)
        fig.suptitle(f"Contact-mode time series, post_ax={post_ax:.2f} m/s^2")
        fig.tight_layout()
        fig_path = os.path.join(output_dir, f"preimpact_branch_timeseries_ax_{post_ax:.2f}.png")
        fig.savefig(fig_path, dpi=160)
        print(f"Saved branch time-series plot to: {fig_path}")


def plot_branch_mode_metrics(results):
    output_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(output_dir, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    specs = [
        ("first_alpha_peak", r"$\alpha_{peak}$ (rad)"),
        ("s_plus", r"$S^+$"),
        ("first_force_peak", r"$F_{peak}$ (N)"),
        ("contact_delay_from_hook", r"$t_c-t_{hook}$ (s)"),
        ("alpha_after_impact", r"$\alpha(t_c+\Delta t)$ (rad)"),
        ("dalpha_after_impact", r"$\dot{\alpha}(t_c+\Delta t)$ (rad/s)"),
    ]
    for post_ax in BRANCH_POST_AX_LIST:
        group = sorted(
            [data for data in results if np.isclose(data["variant"]["post_ax_target"], post_ax)],
            key=lambda data: data["variant"]["x_offset"],
        )
        x_offsets = np.array([data["variant"]["x_offset"] for data in group])
        for ax, (metric, ylabel) in zip(axes.ravel(), specs):
            y = np.array([data["metrics"][metric] for data in group])
            ax.plot(x_offsets, y, marker="o", label=f"ax={post_ax:.2f}")
            ax.set_ylabel(ylabel)
            ax.grid(True)
    for ax in axes.ravel():
        ax.set_xlabel("x_offset (m)")
        ax.legend(fontsize=8)
    fig.suptitle("Branch mode metric curves")
    fig.tight_layout()
    fig_path = os.path.join(output_dir, "preimpact_branch_metric_curves.png")
    fig.savefig(fig_path, dpi=160)
    print(f"Saved branch metric plot to: {fig_path}")

    s_vals = np.array([data["metrics"]["s_plus"] for data in results])
    alpha_vals = np.array([data["metrics"]["first_alpha_peak"] for data in results])
    corr = _corrcoef_safe(s_vals, alpha_vals)
    fig2, ax2 = plt.subplots(figsize=(6, 5))
    colors = np.array([data["variant"]["post_ax_target"] for data in results])
    sc = ax2.scatter(s_vals, alpha_vals, c=colors, cmap="viridis", s=60)
    for data, sx, ay in zip(results, s_vals, alpha_vals):
        ax2.annotate(f"{data['variant']['x_offset']:+.3f}", (sx, ay),
                     textcoords="offset points", xytext=(4, 4), fontsize=7)
    ax2.set_xlabel(r"$S^+$")
    ax2.set_ylabel(r"$\alpha_{peak}$ (rad)")
    ax2.set_title(f"S+ vs alpha_peak, corr={corr:.3f}")
    ax2.grid(True)
    fig2.colorbar(sc, ax=ax2, label=r"post $a_x$ target (m/s$^2$)")
    fig2.tight_layout()
    fig2_path = os.path.join(output_dir, "preimpact_branch_splus_vs_alpha.png")
    fig2.savefig(fig2_path, dpi=160)
    print(f"Saved S+ correlation plot to: {fig2_path}")


def run_branch_mode_comparison():
    variants = build_branch_mode_variants()
    results = []
    print("\n=== Running branch contact-mode comparison ===")
    print(
        f"post_ax={BRANCH_POST_AX_LIST}, x_offset={BRANCH_X_OFFSET_LIST}, "
        f"fixed y={SCAN_Y_OFFSET:+.3f}, z={float(SCAN_Z_OFFSET_CANDIDATES[0]):+.3f}, "
        f"S+ rate weight={SWING_RATE_WEIGHT_S:.4f}s"
    )
    for variant in variants:
        print(f"running {variant['label']} ...", flush=True)
        results.append(run_transportation_variant(variant))
    print_branch_mode_summary(results)
    plot_branch_mode_metrics(results)
    plot_branch_mode_time_series(results)
    return results


def main():
    variants = build_preimpact_variants()

    if RUN_ANIMATION:
        run_animation_variant(variants[ANIMATION_VARIANT_INDEX])
        if not RUN_BASE_COMPARISON and not RUN_PREIMPACT_SCAN:
            return

    results = []
    if RUN_BASE_COMPARISON:
        print("\n=== Running MuJoCo pre-impact state shaping experiments ===")
        for variant in variants:
            print(f"running {variant['label']} ...", flush=True)
            results.append(run_transportation_variant(variant))

        print_metrics(results)
        plot_response_comparison(results)
        plot_preimpact_acceleration(results)

    scan_rows = []
    if RUN_PREIMPACT_SCAN:
        scan_rows = run_preimpact_scan()
        print_preimpact_scan_summary(scan_rows)
        plot_preimpact_scan(scan_rows)

    branch_results = []
    if RUN_BRANCH_MODE_COMPARISON:
        branch_results = run_branch_mode_comparison()

    output_dir = os.path.join(os.path.dirname(__file__), "data")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "simu_test_preimpact_state_transportation.pickle")
    with open(output_path, "wb") as f:
        pickle.dump(
            {
                "results": results,
                "variants": variants,
                "scan_rows": scan_rows,
                "branch_results": branch_results,
            },
            f,
        )
    print(f"Saved data to: {output_path}")
    plt.close("all")


if __name__ == "__main__":
    main()
