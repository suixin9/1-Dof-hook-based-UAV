import numpy as np

from quadcopter_hook_onedof.planning.fast_hook_trajectory import (
    DRONE_HOOK_TIP_OFFSET_BODY,
    PAYLOAD_HOOK_POINT_OFFSET_BODY,
    _rot_z,
)


def _quintic_segment(p0, p1, v0, v1, a0, a1, duration, dt, include_endpoint=False):
    end = duration + 0.5 * dt if include_endpoint else duration
    t = np.arange(0.0, end, dt)
    if t.size == 0:
        t = np.array([0.0])

    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    v0 = np.asarray(v0, dtype=float)
    v1 = np.asarray(v1, dtype=float)
    a0 = np.asarray(a0, dtype=float)
    a1 = np.asarray(a1, dtype=float)
    T = float(duration)

    c0 = p0
    c1 = v0
    c2 = 0.5 * a0
    A = np.array([
        [T ** 3, T ** 4, T ** 5],
        [3.0 * T ** 2, 4.0 * T ** 3, 5.0 * T ** 4],
        [6.0 * T, 12.0 * T ** 2, 20.0 * T ** 3],
    ])
    b = np.vstack((
        p1 - (c0 + c1 * T + c2 * T ** 2),
        v1 - (c1 + 2.0 * c2 * T),
        a1 - (2.0 * c2),
    ))
    c3, c4, c5 = np.linalg.solve(A, b).reshape(3, 3)

    tt = t[:, None]
    pos = c0 + c1 * tt + c2 * tt ** 2 + c3 * tt ** 3 + c4 * tt ** 4 + c5 * tt ** 5
    vel = c1 + 2.0 * c2 * tt + 3.0 * c3 * tt ** 2 + 4.0 * c4 * tt ** 3 + 5.0 * c5 * tt ** 4
    acc = 2.0 * c2 + 6.0 * c3 * tt + 12.0 * c4 * tt ** 2 + 20.0 * c5 * tt ** 3
    return pos, vel, acc


def _cubic_segment(p0, p1, v0, v1, duration, dt, include_endpoint=False):
    end = duration + 0.5 * dt if include_endpoint else duration
    t = np.arange(0.0, end, dt)
    if t.size == 0:
        t = np.array([0.0])

    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    v0 = np.asarray(v0, dtype=float)
    v1 = np.asarray(v1, dtype=float)
    T = float(duration)

    s = (t / T)[:, None]
    h00 = 2.0 * s ** 3 - 3.0 * s ** 2 + 1.0
    h10 = s ** 3 - 2.0 * s ** 2 + s
    h01 = -2.0 * s ** 3 + 3.0 * s ** 2
    h11 = s ** 3 - s ** 2
    pos = h00 * p0 + h10 * T * v0 + h01 * p1 + h11 * T * v1

    dh00 = (6.0 * s ** 2 - 6.0 * s) / T
    dh10 = 3.0 * s ** 2 - 4.0 * s + 1.0
    dh01 = (-6.0 * s ** 2 + 6.0 * s) / T
    dh11 = 3.0 * s ** 2 - 2.0 * s
    vel = dh00 * p0 + dh10 * v0 + dh01 * p1 + dh11 * v1

    edge_order = 2 if len(pos) > 2 else 1
    acc = np.gradient(vel, dt, axis=0, edge_order=edge_order)
    return pos, vel, acc


def cable_equivalent_quad_reference(hook_pos,
                                    hook_vel,
                                    hook_acc,
                                    length,
                                    gravity=9.81,
                                    dt=0.01,
                                    lateral_offset_world=None):
    """
    Recover a quadrotor CoM reference from a cable-equivalent hook-tip output.

    The virtual cable direction follows Sreenath-style suspended-load flatness:
        p = -(xH_ddot + g e3) / ||xH_ddot + g e3||,
        xQ = xH - L p.
    """
    hook_pos = np.asarray(hook_pos, dtype=float)
    hook_vel = np.asarray(hook_vel, dtype=float)
    hook_acc = np.asarray(hook_acc, dtype=float)
    apparent_acc = hook_acc + np.array([0.0, 0.0, gravity])
    norm = np.linalg.norm(apparent_acc, axis=1)
    norm = np.maximum(norm, 1e-9)
    p = -apparent_acc / norm[:, None]
    if lateral_offset_world is None:
        lateral_offset_world = np.zeros(3)
    lateral_offset_world = np.asarray(lateral_offset_world, dtype=float)
    quad_pos = hook_pos - lateral_offset_world - float(length) * p

    edge_order = 2 if len(quad_pos) > 2 else 1
    quad_vel = np.gradient(quad_pos, dt, axis=0, edge_order=edge_order)
    quad_acc = np.gradient(quad_vel, dt, axis=0, edge_order=edge_order)
    return quad_pos, quad_vel, quad_acc, p


def cable_equivalent_tension(hook_acc, load_mass=1.0, gravity=9.81):
    """Return taut-cable tension and specific tension from hook-tip acceleration."""
    hook_acc = np.asarray(hook_acc, dtype=float)
    apparent_acc = hook_acc + np.array([0.0, 0.0, gravity])
    specific_tension = np.linalg.norm(apparent_acc, axis=1)
    tension = float(load_mass) * specific_tension
    return tension, specific_tension


def capture_tip_from_nominal_geometry(init_pos_load,
                                      load_yaw,
                                      x_offset=-0.04,
                                      y_offset=-0.03,
                                      z_offset=0.0,
                                      hook_height_margin=-0.03,
                                      travel_axis="x"):
    load_root = np.array([init_pos_load[0], init_pos_load[1], 0.0], dtype=float)
    R = _rot_z(load_yaw)
    axis_idx = 0 if travel_axis == "x" else 1
    travel_dir = R[:, axis_idx].copy()
    travel_dir[2] = 0.0
    travel_dir = travel_dir / max(np.linalg.norm(travel_dir), 1e-9)

    payload_hook_point = load_root + R @ PAYLOAD_HOOK_POINT_OFFSET_BODY
    aligned_drone_pos = payload_hook_point - R @ DRONE_HOOK_TIP_OFFSET_BODY
    hook_pass_pos = aligned_drone_pos + np.array([0.0, 0.0, hook_height_margin])
    hook_station = np.dot(hook_pass_pos - load_root, travel_dir)
    hook_pass_pos = hook_pass_pos - hook_station * travel_dir
    hook_pass_pos = hook_pass_pos + np.array([0.0, float(y_offset), float(z_offset)])
    hook_pass_pos = hook_pass_pos + float(x_offset) * travel_dir
    hook_tip_pos = hook_pass_pos + R @ DRONE_HOOK_TIP_OFFSET_BODY
    return hook_tip_pos, payload_hook_point, travel_dir


def construct_cable_equivalent_hook_tip_reference(init_pos_load,
                                                  load_yaw,
                                                  load_mass,
                                                  target_speed=1.5,
                                                  cruise_speed=2.0,
                                                  dt=0.01,
                                                  approach_distance=2.0,
                                                  capture_x_offset=-0.04,
                                                  capture_y_offset=-0.03,
                                                  capture_z_offset=0.0,
                                                  hook_height_margin=-0.03,
                                                  capture_velocity=None,
                                                  capture_acceleration=None,
                                                  capture_hold_duration=0.0,
                                                  capture_hold_velocity=None,
                                                  capture_hold_position_offset=None,
                                                  lift_height=1.0,
                                                  cruise_extra_s=5.69,
                                                  effective_length=None,
                                                  terminal_mode="position_velocity_acceleration",
                                                  travel_axis="x"):
    """
    Build a phase-1 cable-equivalent hook-tip reference.

    The trajectory is planned in hook-tip task space, then mapped to a quadrotor
    CoM reference with the cable-equivalent flatness relation. The XML model is
    unchanged; this only changes the reference sent to the existing controller.
    """
    if effective_length is None:
        effective_length = float(-DRONE_HOOK_TIP_OFFSET_BODY[2])
    lateral_offset_world = _rot_z(load_yaw) @ np.array([
        DRONE_HOOK_TIP_OFFSET_BODY[0],
        DRONE_HOOK_TIP_OFFSET_BODY[1],
        0.0,
    ])

    capture_tip, payload_hook_point, travel_dir = capture_tip_from_nominal_geometry(
        init_pos_load=init_pos_load,
        load_yaw=load_yaw,
        x_offset=capture_x_offset,
        y_offset=capture_y_offset,
        z_offset=capture_z_offset,
        hook_height_margin=hook_height_margin,
        travel_axis=travel_axis,
    )

    zero = np.zeros(3)
    if terminal_mode not in ("position", "position_velocity", "position_velocity_acceleration"):
        raise ValueError(f"Unsupported terminal_mode: {terminal_mode}")
    capture_v_cmd = target_speed * travel_dir if capture_velocity is None else np.asarray(capture_velocity, dtype=float)
    capture_a = zero if capture_acceleration is None else np.asarray(capture_acceleration, dtype=float)
    capture_v = zero if terminal_mode == "position" else capture_v_cmd
    hold_duration = float(capture_hold_duration)
    if hold_duration < 0.0:
        raise ValueError("capture_hold_duration must be nonnegative")
    hold_v = capture_v.copy() if capture_hold_velocity is None else np.asarray(capture_hold_velocity, dtype=float)
    if capture_hold_position_offset is None:
        hold_offset = 0.5 * hold_duration * (capture_v + hold_v)
    else:
        hold_offset = np.asarray(capture_hold_position_offset, dtype=float)
    hold_tip = capture_tip + hold_offset
    cruise_v = cruise_speed * travel_dir

    start_tip = capture_tip - approach_distance * travel_dir
    start_tip[2] = 0.5 - effective_length
    approach_start_tip = np.array([start_tip[0], start_tip[1], capture_tip[2]])

    lift_dx = 2.0
    hook_speed_for_timing = max(float(np.linalg.norm(capture_v_cmd[0:2])), 1e-6)
    approach_duration = 2.0 * approach_distance / hook_speed_for_timing
    lift_duration = 2.0 * lift_dx / (hook_speed_for_timing + cruise_speed)
    post_capture_tip = hold_tip if hold_duration > 0.0 else capture_tip
    post_capture_v = hold_v if hold_duration > 0.0 else capture_v
    post_capture_a = zero if hold_duration > 0.0 else capture_a
    lift_tip = post_capture_tip + lift_dx * travel_dir
    lift_tip[2] = lift_height - effective_length
    cruise_tip = post_capture_tip + (3.0 + cruise_speed * cruise_extra_s) * travel_dir
    cruise_tip[2] = lift_height - effective_length
    cruise_duration = np.linalg.norm(cruise_tip[0:2] - lift_tip[0:2]) / cruise_speed

    segments = [
        ("hook_tip_takeoff", 1.0, start_tip, approach_start_tip, zero, zero, zero, zero, "geom"),
        ("hook_tip_approach", approach_duration, approach_start_tip, capture_tip, zero, capture_v, zero, capture_a, "geom"),
    ]
    if hold_duration > 0.0:
        segments.append((
            "hook_tip_lock_hold",
            hold_duration,
            capture_tip,
            hold_tip,
            capture_v,
            hold_v,
            capture_a,
            zero,
            "geom_load",
        ))
    segments.extend([
        ("hook_tip_lift", lift_duration, post_capture_tip, lift_tip, post_capture_v, cruise_v, post_capture_a, zero, "geom_load"),
        ("hook_tip_cruise", cruise_duration, lift_tip, cruise_tip, cruise_v, cruise_v, zero, zero, "geom_load"),
    ])

    hook_pos = []
    hook_vel = []
    hook_acc = []
    ctrl_type = []
    durations = []
    load_mode = "geom_load" + "{:.3f}".format(load_mass)
    for idx, (_, duration, p0, p1, v0, v1, a0, a1, mode) in enumerate(segments):
        include_endpoint = idx == len(segments) - 1
        if terminal_mode == "position_velocity":
            pos_i, vel_i, acc_i = _cubic_segment(
                p0, p1, v0, v1, duration, dt, include_endpoint=include_endpoint
            )
        else:
            pos_i, vel_i, acc_i = _quintic_segment(
                p0, p1, v0, v1, a0, a1, duration, dt, include_endpoint=include_endpoint
            )
        hook_pos.append(pos_i)
        hook_vel.append(vel_i)
        hook_acc.append(acc_i)
        ctrl_type.extend([load_mode if mode == "geom_load" else "geom"] * len(pos_i))
        durations.append(float(duration))

    hook_pos = np.vstack(hook_pos)
    hook_vel = np.vstack(hook_vel)
    hook_acc = np.vstack(hook_acc)
    quad_pos, quad_vel, quad_acc, cable_dir = cable_equivalent_quad_reference(
        hook_pos,
        hook_vel,
        hook_acc,
        length=effective_length,
        dt=dt,
        lateral_offset_world=lateral_offset_world,
    )
    tension_ref, specific_tension_ref = cable_equivalent_tension(
        hook_acc,
        load_mass=load_mass,
    )
    yaw_ref = load_yaw * np.ones(quad_pos.shape[0])
    debug = {
        "hook_pos_ref": hook_pos,
        "hook_vel_ref": hook_vel,
        "hook_acc_ref": hook_acc,
        "cable_dir_ref": cable_dir,
        "tension_ref": tension_ref,
        "specific_tension_ref": specific_tension_ref,
        "capture_tip_ref": capture_tip,
        "capture_velocity_ref": capture_v,
        "capture_acceleration_ref": capture_a,
        "capture_hold_duration": hold_duration,
        "capture_hold_velocity_ref": hold_v,
        "capture_hold_position_offset": hold_offset,
        "capture_hold_tip_ref": hold_tip,
        "payload_hook_point_ref": payload_hook_point,
        "effective_length": float(effective_length),
        "lateral_offset_world": lateral_offset_world,
        "terminal_mode": terminal_mode,
    }
    return quad_pos, quad_vel, quad_acc, yaw_ref, ctrl_type, durations, debug
