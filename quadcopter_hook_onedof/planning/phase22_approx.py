"""Algebraic planar hook-tip reconstruction with the measured bend geometry."""
import numpy as np
from scipy.integrate import trapezoid

from quadcopter_hook_onedof.planning.phase1_geometry import VERTICAL
from quadcopter_hook_onedof.planning.phase1_trajectory import frame


def row_dot(a, b):
    return np.sum(a * b, axis=-1)


def bend_kinematics(tip_offset, beta, rate, angular_acc):
    """World-frame bend D and its time derivatives for planar motion."""
    dx, _, dz = tip_offset
    l, tangent = frame(beta)
    bend = dx * tangent - dz * l
    bend_beta = -dx * l - dz * tangent
    return bend, bend_beta * rate[:, None], bend_beta * angular_acc[:, None] - bend * rate[:, None] ** 2


def direction_from_acceleration(acceleration, gravity):
    apparent = acceleration + gravity * VERTICAL
    magnitude = np.linalg.norm(apparent, axis=1)
    if np.any(magnitude <= 1e-7):
        raise ValueError("Rod direction is undefined at near-zero apparent acceleration")
    return -apparent / magnitude[:, None], magnitude


def angle_between(a, b):
    return np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), row_dot(a, b))


def acceleration_diagnostics(acceleration_e, acceleration_h, actual_direction, gravity):
    """Compare the two taut estimates with each other and the geometric rod."""
    direction_e, apparent_e = direction_from_acceleration(acceleration_e, gravity)
    direction_h, _ = direction_from_acceleration(acceleration_h, gravity)
    difference = acceleration_h - acceleration_e
    magnitude = np.linalg.norm(difference, axis=1)
    return {
        "acc_difference": difference, "acc_difference_norm": magnitude,
        "relative_acc_difference": magnitude / apparent_e,
        "direction_e": direction_e, "direction_h": direction_h,
        "angle_e_h": angle_between(direction_e, direction_h),
        "angle_e_rod": angle_between(direction_e, actual_direction),
        "angle_h_rod": angle_between(direction_h, actual_direction),
    }


def reconstruct_approx(geometry, time, tip_derivatives, gravity, mass):
    """Reconstruct with a_E ≈ a_H in the direction estimate only.

    tip_derivatives holds position through snap, sampled on time. The full
    geometry is used for the CoM derivatives and the residual at the rod end.
    """
    samples = np.asarray(tip_derivatives, dtype=float)
    time = np.asarray(time, dtype=float)
    if (time.ndim != 1 or len(time) < 2 or np.any(np.diff(time) <= 0) or
            samples.shape != (5, len(time), 3) or
            not np.all(np.isfinite(time)) or not np.all(np.isfinite(samples))):
        raise ValueError("Provide an increasing time grid and finite tip derivatives through snap")
    if not (np.allclose(geometry.axis, [0, 1, 0]) and
            abs(geometry.tip_offset[1]) < 1e-10 and
            np.allclose(geometry.pivot_offset, 0) and
            np.allclose(samples[0, :, 1], samples[0, 0, 1], atol=1e-10, rtol=0) and
            np.allclose(samples[1:, :, 1], 0, atol=1e-10, rtol=0)):
        raise ValueError("Approx requires the planar, +y through-CoM hinge of the revised scene")
    if not np.isfinite(gravity + mass) or min(gravity, mass, geometry.length, geometry.hanging_mass) <= 0:
        raise ValueError("Positive gravity, masses and rod length are required")

    tip, velocity, acceleration, jerk, snap = samples
    l, magnitude = direction_from_acceleration(acceleration, gravity)
    apparent = acceleration + gravity * VERTICAL
    x, z = apparent[:, 0], apparent[:, 2]
    beta = np.unwrap(np.arctan2(l[:, 0], -l[:, 2]))
    rate = (x * jerk[:, 2] - z * jerk[:, 0]) / magnitude ** 2
    angular_acc = (
        (x * snap[:, 2] - z * snap[:, 0]) - 2 * row_dot(apparent, jerk) * rate
    ) / magnitude ** 2
    _, tangent = frame(beta)
    l_dot = tangent * rate[:, None]
    l_ddot = tangent * angular_acc[:, None] - l * rate[:, None] ** 2
    bend, bend_vel, bend_acc = bend_kinematics(geometry.tip_offset, beta, rate, angular_acc)
    end_pos, end_vel, end_acc = tip - bend, velocity - bend_vel, acceleration - bend_acc
    com_pos = end_pos - geometry.length * l
    com_vel = end_vel - geometry.length * l_dot
    com_acc = end_acc - geometry.length * l_ddot
    dynamics_e = end_acc + gravity * VERTICAL
    tension = -geometry.hanging_mass * row_dot(l, dynamics_e)
    residual = geometry.hanging_mass * dynamics_e + tension[:, None] * l
    thrust_acceleration = com_acc + gravity * VERTICAL
    pitch = np.arctan2(thrust_acceleration[:, 0], thrust_acceleration[:, 2])
    return {
        "time": time, "tip_pos": tip, "tip_vel": velocity, "tip_acc": acceleration,
        "tip_jerk": jerk, "tip_snap": snap,
        "end_pos": end_pos, "end_vel": end_vel, "end_acc": end_acc,
        "com_pos": com_pos, "com_vel": com_vel, "com_acc": com_acc,
        "beta": beta, "beta_rate": rate, "beta_acc": angular_acc,
        "pitch": pitch, "alpha": -beta - pitch,
        "tension": tension, "tension_approx": geometry.hanging_mass * magnitude,
        "thrust": mass * np.linalg.norm(thrust_acceleration, axis=1),
        "dynamic_residual": np.linalg.norm(residual, axis=1),
        "dynamic_residual_vector": residual,
        "kinematic_residual": np.linalg.norm(com_pos + geometry.length * l + bend - tip, axis=1),
        "score": float(trapezoid(row_dot(com_acc, com_acc), time)),
    }
