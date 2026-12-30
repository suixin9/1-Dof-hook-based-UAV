import numpy as np


DRONE_HOOK_TIP_OFFSET_BODY = np.array([0.0, -0.031, -0.509])
PAYLOAD_HOOK_POINT_OFFSET_BODY = np.array([-0.011, 0.0, 0.159])


def _rot_z(yaw):
    c = np.cos(yaw)
    s = np.sin(yaw)
    return np.array([[c, -s, 0.0],
                     [s, c, 0.0],
                     [0.0, 0.0, 1.0]])


def _hermite_segment(p0, p1, v0, v1, duration, dt, include_endpoint=False):
    end = duration + 0.5 * dt if include_endpoint else duration
    t = np.arange(0.0, end, dt)
    s = t / duration
    s2 = s * s
    s3 = s2 * s

    h00 = 2.0 * s3 - 3.0 * s2 + 1.0
    h10 = s3 - 2.0 * s2 + s
    h01 = -2.0 * s3 + 3.0 * s2
    h11 = s3 - s2

    p = (h00[:, None] * p0
         + h10[:, None] * duration * v0
         + h01[:, None] * p1
         + h11[:, None] * duration * v1)

    dh00 = (6.0 * s2 - 6.0 * s) / duration
    dh10 = 3.0 * s2 - 4.0 * s + 1.0
    dh01 = (-6.0 * s2 + 6.0 * s) / duration
    dh11 = 3.0 * s2 - 2.0 * s

    v = (dh00[:, None] * p0
         + dh10[:, None] * v0
         + dh01[:, None] * p1
         + dh11[:, None] * v1)
    return p, v


def construct_fast_hook_trajectory(init_pos_load,
                                   load_yaw,
                                   load_mass,
                                   target_speed=1.5,
                                   cruise_speed=2.0,
                                   dt=0.01,
                                   approach_distance=2.0,
                                   hook_height_margin=-0.03,
                                   hook_y_offset=0.0,
                                   lift_height=1.0,
                                   final_hold_s=2.0,
                                   cruise_extra_s=5.0,
                                   travel_axis="x"):
    """
    Build a simple open-loop reference for fast hook-up experiments.

    The path is intentionally straight: take off vertically, accelerate toward the
    payload hook, pass the hook at target_speed, lift, then keep transporting.
    """
    load_root = np.array([init_pos_load[0], init_pos_load[1], 0.0], dtype=float)
    R = _rot_z(load_yaw)
    axis_idx = 0 if travel_axis == "x" else 1
    travel_dir = R[:, axis_idx]
    travel_dir[2] = 0.0
    travel_dir = travel_dir / np.linalg.norm(travel_dir)

    payload_hook_point = load_root + R @ PAYLOAD_HOOK_POINT_OFFSET_BODY
    aligned_drone_pos = payload_hook_point - R @ DRONE_HOOK_TIP_OFFSET_BODY
    hook_pass_pos = aligned_drone_pos + np.array([0.0, 0.0, hook_height_margin])
    hook_station = np.dot(hook_pass_pos - load_root, travel_dir)
    hook_pass_pos = hook_pass_pos - hook_station * travel_dir
    hook_pass_pos = hook_pass_pos + np.array([0.0, hook_y_offset, 0.0])

    start_pos = hook_pass_pos - approach_distance * travel_dir
    start_pos[2] = 0.5

    lift_pos = hook_pass_pos + 2.0 * travel_dir
    lift_pos[2] = lift_height
    cruise_pos = hook_pass_pos + (3.0 + cruise_speed * cruise_extra_s) * travel_dir
    cruise_pos[2] = lift_height
    hook_v = target_speed * travel_dir
    cruise_v = cruise_speed * travel_dir
    zero_v = np.zeros(3)
    approach_duration = 2.0 * approach_distance / target_speed
    lift_duration = 2.0 * np.linalg.norm(lift_pos[0:2] - hook_pass_pos[0:2]) / (target_speed + cruise_speed)
    cruise_duration = np.linalg.norm(cruise_pos[0:2] - lift_pos[0:2]) / cruise_speed

    segments = [
        ("takeoff", 1.0, start_pos, np.array([start_pos[0], start_pos[1], hook_pass_pos[2]]), zero_v, zero_v, "geom"),
        ("approach", approach_duration, np.array([start_pos[0], start_pos[1], hook_pass_pos[2]]), hook_pass_pos,
         zero_v, hook_v, "geom"),
        ("lift_accel_transport", lift_duration, hook_pass_pos, lift_pos, hook_v, cruise_v, "geom_load"),
        ("fast_transport", cruise_duration, lift_pos, cruise_pos, cruise_v, cruise_v, "geom_load"),
    ]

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
    yaw_ref = load_yaw * np.ones(pos_ref.shape[0])
    return pos_ref, vel_ref, yaw_ref, ctrl_type, durations
