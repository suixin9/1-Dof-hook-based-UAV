import copy

import numpy as np


def _septic_segment(p0, p1, v0, v1, a0, a1, j0, j1,
                    duration, dt, include_endpoint=False):
    """Sample a seventh-order segment with position through jerk boundaries."""
    duration = float(duration)
    if duration <= 0.0:
        raise ValueError("duration must be positive")
    end = duration + 0.5 * float(dt) if include_endpoint else duration
    time = np.arange(0.0, end, float(dt))
    if time.size == 0:
        time = np.array([0.0])

    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    v0 = np.asarray(v0, dtype=float)
    v1 = np.asarray(v1, dtype=float)
    a0 = np.asarray(a0, dtype=float)
    a1 = np.asarray(a1, dtype=float)
    j0 = np.asarray(j0, dtype=float)
    j1 = np.asarray(j1, dtype=float)
    c0 = p0
    c1 = v0
    c2 = 0.5 * a0
    c3 = j0 / 6.0
    T = duration
    matrix = np.array([
        [T ** 4, T ** 5, T ** 6, T ** 7],
        [4 * T ** 3, 5 * T ** 4, 6 * T ** 5, 7 * T ** 6],
        [12 * T ** 2, 20 * T ** 3, 30 * T ** 4, 42 * T ** 5],
        [24 * T, 60 * T ** 2, 120 * T ** 3, 210 * T ** 4],
    ])
    known_position = c0 + c1 * T + c2 * T ** 2 + c3 * T ** 3
    known_velocity = c1 + 2 * c2 * T + 3 * c3 * T ** 2
    known_acceleration = 2 * c2 + 6 * c3 * T
    known_jerk = 6 * c3
    rhs = np.vstack((
        p1 - known_position,
        v1 - known_velocity,
        a1 - known_acceleration,
        j1 - known_jerk,
    ))
    c4, c5, c6, c7 = np.linalg.solve(matrix, rhs).reshape(4, 3)

    t = time[:, None]
    position = (
        c0 + c1 * t + c2 * t ** 2 + c3 * t ** 3
        + c4 * t ** 4 + c5 * t ** 5 + c6 * t ** 6 + c7 * t ** 7
    )
    velocity = (
        c1 + 2 * c2 * t + 3 * c3 * t ** 2 + 4 * c4 * t ** 3
        + 5 * c5 * t ** 4 + 6 * c6 * t ** 5 + 7 * c7 * t ** 6
    )
    acceleration = (
        2 * c2 + 6 * c3 * t + 12 * c4 * t ** 2 + 20 * c5 * t ** 3
        + 30 * c6 * t ** 4 + 42 * c7 * t ** 5
    )
    jerk = (
        6 * c3 + 24 * c4 * t + 60 * c5 * t ** 2
        + 120 * c6 * t ** 3 + 210 * c7 * t ** 4
    )
    return position, velocity, acceleration, jerk


def apply_common_post_capture_policy(reference, dt=0.01,
                                     preserve_capture_window_s=0.70,
                                     lift_total_duration_s=3.00,
                                     lift_distance_m=2.0,
                                     lift_height_m=1.0,
                                     cruise_speed_mps=2.0,
                                     cruise_duration_s=6.19):
    """Replace lift completion after a preserved capture-evolution interval.

    The original reference is retained through the fixed capture window. A C3
    segment then reaches a common lift target and joins constant-speed cruise.
    This keeps the already-frozen retention-label interval unchanged while
    removing the later lift-to-cruise acceleration spike.
    """
    result = copy.deepcopy(reference)
    position = np.asarray(reference["pos_ref"], dtype=float)
    velocity = np.asarray(reference["vel_ref"], dtype=float)
    acceleration = np.asarray(reference["acc_ref"], dtype=float)
    yaw = np.asarray(reference["yaw_ref"], dtype=float)
    ctrl_type = list(reference["ctrl_type"])
    if not (
        len(position) == len(velocity) == len(acceleration)
        == len(yaw) == len(ctrl_type)
    ):
        raise ValueError("Reference arrays must have equal lengths")

    event_index = next(
        (index for index, mode in enumerate(ctrl_type) if "geom_load" in mode),
        None,
    )
    if event_index is None:
        raise ValueError("Reference has no loaded post-contact mode")
    preserve_steps = int(round(float(preserve_capture_window_s) / float(dt)))
    splice_index = event_index + preserve_steps
    if splice_index >= len(position):
        raise ValueError("Reference is too short for the preserved capture window")
    remaining_duration = (
        float(lift_total_duration_s) - float(preserve_capture_window_s)
    )
    if remaining_duration <= 0.0:
        raise ValueError("Lift duration must exceed the preserved window")

    horizontal_velocity = velocity[event_index].copy()
    horizontal_velocity[2] = 0.0
    speed = np.linalg.norm(horizontal_velocity)
    if speed < 1e-9:
        horizontal_velocity = velocity[-1].copy()
        horizontal_velocity[2] = 0.0
        speed = np.linalg.norm(horizontal_velocity)
    if speed < 1e-9:
        raise ValueError("Cannot infer the post-contact travel direction")
    travel_direction = horizontal_velocity / speed

    start_position = position[splice_index]
    start_velocity = velocity[splice_index]
    start_acceleration = acceleration[splice_index]
    edge_order = 2 if len(acceleration) > 2 else 1
    old_jerk = np.gradient(
        acceleration, float(dt), axis=0, edge_order=edge_order
    )
    start_jerk = old_jerk[splice_index]
    event_position = position[event_index]
    lift_position = event_position + float(lift_distance_m) * travel_direction
    lift_position[2] = float(lift_height_m)
    cruise_velocity = float(cruise_speed_mps) * travel_direction
    zero = np.zeros(3)

    post_position, post_velocity, post_acceleration, _ = _septic_segment(
        start_position,
        lift_position,
        start_velocity,
        cruise_velocity,
        start_acceleration,
        zero,
        start_jerk,
        zero,
        remaining_duration,
        dt,
        include_endpoint=False,
    )
    cruise_time = np.arange(
        0.0, float(cruise_duration_s) + 0.5 * float(dt), float(dt)
    )
    cruise_position = (
        lift_position[None, :] + cruise_time[:, None] * cruise_velocity[None, :]
    )
    cruise_velocity_ref = np.repeat(
        cruise_velocity[None, :], len(cruise_time), axis=0
    )
    cruise_acceleration = np.zeros_like(cruise_position)

    prefix = slice(0, splice_index)
    result["pos_ref"] = np.vstack((
        position[prefix], post_position, cruise_position
    ))
    result["vel_ref"] = np.vstack((
        velocity[prefix], post_velocity, cruise_velocity_ref
    ))
    result["acc_ref"] = np.vstack((
        acceleration[prefix], post_acceleration, cruise_acceleration
    ))
    loaded_mode = ctrl_type[event_index]
    result["ctrl_type"] = (
        ctrl_type[:splice_index]
        + [loaded_mode] * (len(post_position) + len(cruise_position))
    )
    result["yaw_ref"] = np.hstack((
        yaw[:splice_index],
        np.full(len(post_position) + len(cruise_position), yaw[splice_index]),
    ))
    result["durations"] = [
        float(event_index * dt),
        float(preserve_capture_window_s),
        float(remaining_duration),
        float(cruise_duration_s),
    ]

    variant = dict(result.get("variant", {}))
    variant.update({
        "post_capture_policy": "preserve_then_c3_lift_completion",
        "post_capture_preserve_s": float(preserve_capture_window_s),
        "post_capture_lift_total_s": float(lift_total_duration_s),
        "post_capture_lift_distance_m": float(lift_distance_m),
        "post_capture_lift_height_m": float(lift_height_m),
        "post_capture_cruise_speed_mps": float(cruise_speed_mps),
    })
    result["variant"] = variant
    result["common_post_policy"] = {
        "event_index": int(event_index),
        "splice_index": int(splice_index),
        "preserve_capture_window_s": float(preserve_capture_window_s),
        "lift_total_duration_s": float(lift_total_duration_s),
        "lift_distance_m": float(lift_distance_m),
        "lift_height_m": float(lift_height_m),
        "cruise_speed_mps": float(cruise_speed_mps),
        "cruise_duration_s": float(cruise_duration_s),
    }

    debug = result.get("flatness_debug")
    if debug is not None:
        debug = dict(debug)
        for key, source in (
            ("hook_pos_ref", result["pos_ref"]),
            ("hook_vel_ref", result["vel_ref"]),
            ("hook_acc_ref", result["acc_ref"]),
        ):
            old = np.asarray(debug.get(key, source), dtype=float)
            offset = old[min(splice_index, len(old) - 1)] - source[
                min(splice_index, len(source) - 1)
            ]
            values = source + offset
            values[:splice_index] = old[:splice_index]
            debug[key] = values
        hook_acceleration = np.asarray(debug["hook_acc_ref"])
        apparent = hook_acceleration + np.array([0.0, 0.0, 9.81])
        debug["specific_tension_ref"] = np.linalg.norm(apparent, axis=1)
        load_mass = float(
            loaded_mode[-5:] if "geom_load" in loaded_mode else 0.0
        )
        debug["tension_ref"] = load_mass * debug["specific_tension_ref"]
        result["flatness_debug"] = debug
        result["hook_pos_ref"] = debug["hook_pos_ref"]
        result["hook_vel_ref"] = debug["hook_vel_ref"]
        result["hook_acc_ref"] = debug["hook_acc_ref"]
    elif "hook_pos_ref" in reference:
        old_hook_position = np.asarray(reference["hook_pos_ref"], dtype=float)
        if len(old_hook_position) != len(position):
            raise ValueError("hook_pos_ref and pos_ref must have equal lengths")
        hook_offset = old_hook_position[splice_index] - position[splice_index]
        hook_position = np.asarray(result["pos_ref"], dtype=float) + hook_offset
        hook_position[:splice_index] = old_hook_position[:splice_index]
        result["hook_pos_ref"] = hook_position
    return result


def apply_monotone_post_capture_policy(
        reference, dt=0.01, settle_after_event_s=0.30,
        transition_duration_s=1.20, lift_height_m=1.0,
        cruise_speed_mps=2.0, end_time_s=None):
    """Join capture to cruise without a fixed-distance or reverse-motion leg.

    The splice is placed after a short physical contact-settling interval.  A
    C2 quintic then increases the horizontal speed monotonically to cruise and
    completes the lift.  Its terminal X position is derived from the average
    of the splice and cruise speeds, so the vehicle is allowed to travel as far
    as the requested velocity transition requires; no arbitrary 2 m endpoint
    is imposed.
    """
    from quadcopter_hook_onedof.planning.hook_tip_flatness import (
        _quintic_segment,
    )

    result = copy.deepcopy(reference)
    position = np.asarray(reference["pos_ref"], dtype=float)
    velocity = np.asarray(reference["vel_ref"], dtype=float)
    acceleration = np.asarray(reference["acc_ref"], dtype=float)
    yaw = np.asarray(reference["yaw_ref"], dtype=float)
    ctrl_type = list(reference["ctrl_type"])
    event_index = next(
        (index for index, mode in enumerate(ctrl_type) if "geom_load" in mode),
        None,
    )
    if event_index is None:
        raise ValueError("Reference has no loaded post-contact mode")
    splice_index = event_index + int(round(settle_after_event_s / dt))
    if splice_index >= len(position):
        raise ValueError("Reference is too short for the requested splice")

    start_position = position[splice_index].copy()
    start_velocity = velocity[splice_index].copy()
    start_acceleration = acceleration[splice_index].copy()
    horizontal_velocity = start_velocity.copy()
    horizontal_velocity[2] = 0.0
    start_speed = float(np.linalg.norm(horizontal_velocity))
    if start_speed <= 1e-9:
        raise ValueError("Cannot infer horizontal travel direction")
    travel_direction = horizontal_velocity / start_speed
    duration = float(transition_duration_s)
    end_position = start_position.copy()
    end_position += (
        0.5 * (start_speed + float(cruise_speed_mps)) * duration
        * travel_direction
    )
    end_position[2] = float(lift_height_m)
    end_velocity = float(cruise_speed_mps) * travel_direction
    end_acceleration = np.zeros(3)
    segment_position, segment_velocity, segment_acceleration = _quintic_segment(
        start_position,
        end_position,
        start_velocity,
        end_velocity,
        start_acceleration,
        end_acceleration,
        duration,
        dt,
        include_endpoint=True,
    )
    if np.any(segment_velocity[:, 0] < -1e-9):
        raise ValueError("Generated post-capture segment reverses X motion")

    segment_end_index = splice_index + len(segment_position) - 1
    if end_time_s is None:
        target_count = len(position)
    else:
        target_count = int(round(float(end_time_s) / float(dt))) + 1
    if target_count <= segment_end_index:
        raise ValueError("End time does not leave room for the transition")
    cruise_count = target_count - (splice_index + len(segment_position))
    if cruise_count < 0:
        cruise_count = 0
    cruise_offsets = (
        np.arange(1, cruise_count + 1, dtype=float)[:, None] * float(dt)
    )
    cruise_position = (
        segment_position[-1][None, :]
        + cruise_offsets * end_velocity[None, :]
    )
    cruise_velocity = np.repeat(
        end_velocity[None, :], cruise_count, axis=0
    )
    cruise_acceleration = np.zeros_like(cruise_position)
    prefix = slice(0, splice_index)
    result["pos_ref"] = np.vstack((
        position[prefix], segment_position, cruise_position
    ))
    result["vel_ref"] = np.vstack((
        velocity[prefix], segment_velocity, cruise_velocity
    ))
    result["acc_ref"] = np.vstack((
        acceleration[prefix], segment_acceleration, cruise_acceleration
    ))
    loaded_mode = ctrl_type[event_index]
    post_count = len(segment_position) + cruise_count
    result["ctrl_type"] = ctrl_type[:splice_index] + [loaded_mode] * post_count
    result["yaw_ref"] = np.hstack((
        yaw[:splice_index], np.full(post_count, yaw[splice_index])
    ))
    result["monotone_post_capture_policy"] = {
        "event_time_s": float(event_index * dt),
        "splice_time_s": float(splice_index * dt),
        "transition_end_time_s": float(segment_end_index * dt),
        "settle_after_event_s": float(settle_after_event_s),
        "transition_duration_s": duration,
        "start_speed_mps": start_speed,
        "cruise_speed_mps": float(cruise_speed_mps),
        "transition_forward_distance_m": float(
            np.dot(end_position - start_position, travel_direction)
        ),
        "lift_height_m": float(lift_height_m),
        "fixed_terminal_distance": False,
        "reverse_motion_allowed": False,
    }
    return result
