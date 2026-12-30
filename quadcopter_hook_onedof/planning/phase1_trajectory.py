"""Planar Phase 1 references for the measured rounded hook tip."""
from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp, trapezoid
from scipy.interpolate import CubicSpline

from quadcopter_hook_onedof.planning.hook_tip_flatness import _quintic_segment
from quadcopter_hook_onedof.planning.phase1_geometry import VERTICAL


@dataclass(frozen=True)
class InitialState:
    quad: tuple
    tip: tuple
    beta: float
    beta_rate: float


def frame(beta):
    """Positive beta moves the lower rod end in +x (opposite MuJoCo +y hinge)."""
    sin, cos = np.sin(beta), np.cos(beta)
    zero = np.zeros_like(sin)
    direction = np.stack((sin, zero, -cos), axis=-1)
    tangent = np.stack((cos, zero, sin), axis=-1)
    return direction, tangent


def reference_grid(duration, dt):
    count = round(duration / dt)
    if count < 1 or not np.isclose(count * dt, duration, atol=1e-12, rtol=0):
        raise ValueError("The segment duration must be a positive multiple of the control period")
    return np.arange(count + 1) * dt


def reconstruct(geometry, initial, time, tip, gravity, mass):
    """Integrate the taut-end transverse equation with the measured bend offset."""
    if not (np.allclose(geometry.axis, [0, 1, 0]) and
            abs(geometry.tip_offset[1]) < 1e-10 and
            np.allclose(geometry.pivot_offset, 0)):
        raise ValueError("The planar inverse requires a +y through-CoM hinge and a planar tip")
    dx, _, dz = geometry.tip_offset
    position_h, velocity_h, acceleration_h = tip
    if np.max(np.abs(np.r_[position_h[:, 1] - position_h[0, 1],
                           velocity_h[:, 1], acceleration_h[:, 1]])) > 1e-10:
        raise ValueError("The reference must remain in a single x-z flight plane")
    apparent = acceleration_h + gravity * VERTICAL
    # The acceleration of a quintic is cubic, so the spline recovers it between samples.
    acceleration_at = CubicSpline(time, apparent)

    def angular_acceleration(beta, rate, apparent_acceleration):
        _, tangent = frame(beta)
        transverse = np.sum(tangent * apparent_acceleration, axis=-1)
        return -(transverse + dx * rate ** 2) / dz

    if abs(dz) <= 1e-8 * geometry.length:
        raise ValueError("Degenerate bend: the inverse ODE loses its second-order coefficient")

    def ode(t, state):
        beta, rate = state
        return [rate, angular_acceleration(beta, rate, acceleration_at(t))]

    solution = solve_ivp(ode, (time[0], time[-1]), [initial.beta, initial.beta_rate],
                         t_eval=time, rtol=1e-10, atol=1e-12, max_step=0.005)
    if not solution.success:
        raise ValueError(f"Taut-end integration failed: {solution.message}")
    beta, rate = solution.y
    beta_acc = angular_acceleration(beta, rate, apparent)
    direction, tangent = frame(beta)

    # x_H - x_J = L*l + D, with D = dx*t - dz*l.
    arm = (geometry.length - dz) * direction + dx * tangent
    arm_prime = (geometry.length - dz) * tangent - dx * direction
    arm_velocity = arm_prime * rate[:, None]
    arm_acceleration = arm_prime * beta_acc[:, None] - arm * rate[:, None] ** 2
    quad = (position_h - arm, velocity_h - arm_velocity, acceleration_h - arm_acceleration)
    bend = dx * tangent - dz * direction
    bend_prime = -dx * direction - dz * tangent
    bend_acceleration = bend_prime * beta_acc[:, None] - bend * rate[:, None] ** 2
    apparent_e = apparent - bend_acceleration
    tension = -geometry.hanging_mass * np.sum(direction * apparent_e, axis=1)
    thrust_direction = quad[2] + gravity * VERTICAL
    pitch = np.arctan2(thrust_direction[:, 0], thrust_direction[:, 2])
    return {
        "time": time, "tip_pos": position_h, "tip_vel": velocity_h, "tip_acc": acceleration_h,
        "com_pos": quad[0], "com_vel": quad[1], "com_acc": quad[2],
        "beta": beta, "beta_rate": rate, "beta_acc": beta_acc,
        "pitch": pitch, "alpha": -beta - pitch,
        "tension": tension, "thrust": mass * np.linalg.norm(thrust_direction, axis=1),
        "end_pos": position_h - bend, "end_acc": apparent_e - gravity * VERTICAL,
        "kinematic_residual": np.linalg.norm(quad[0] + arm - position_h, axis=1),
        "dynamic_residual": np.linalg.norm(
            geometry.hanging_mass * apparent_e + tension[:, None] * direction, axis=1
        ),
        "score": float(trapezoid(np.sum(quad[2] ** 2, axis=1), time)),
    }


def plan_center_or_region(geometry, initial, target, approach_time, dt, speed,
                          gravity, mass, thrust_limit):
    """Generate, screen and rank center/lower/upper candidates using references alone."""
    time = reference_grid(approach_time, dt)
    terminal_velocity = np.array([speed, 0.0, 0.0])
    endpoints = target.candidates(initial.tip[0], np.array([1.0, 0.0, 0.0]))
    plans = {}
    rejected = {}
    for name, endpoint in zip(("center", "lower", "upper"), endpoints):
        tip = _quintic_segment(initial.tip[0], endpoint, initial.tip[1], terminal_velocity,
                               initial.tip[2], np.zeros(3), approach_time, dt, True)
        try:
            plan = reconstruct(geometry, initial, time, tip, gravity, mass)
        except ValueError as error:
            rejected[name] = str(error)
            continue
        reasons = []
        if np.min(plan["tension"]) <= 0:
            reasons.append("nonpositive axial tension")
        if np.max(plan["thrust"]) > thrust_limit:
            reasons.append("thrust outside actuator limit")
        if np.max(np.abs(plan["beta"])) >= np.pi / 2 or np.max(np.abs(plan["pitch"])) >= np.pi / 2:
            reasons.append("rod or thrust leaves the nominal half-plane")
        if np.min(plan["com_vel"][:, 0]) <= 0:
            reasons.append("nonpositive forward CoM speed")
        if reasons:
            rejected[name] = ", ".join(reasons)
        plans[name] = plan

    if "center" in rejected:
        raise ValueError(f"HT-Center is infeasible: {rejected['center']}")
    chosen = min((name for name in plans if name not in rejected),
                 key=lambda name: plans[name]["score"])
    return plans, chosen, rejected


def plan_com(geometry, initial, target, approach_time, dt, speed):
    reference_grid(approach_time, dt)
    neutral_tip = geometry.pivot_offset - geometry.length * VERTICAL + geometry.tip_offset
    position, velocity, acceleration = _quintic_segment(
        initial.quad[0], target.center - neutral_tip, initial.quad[1],
        np.array([speed, 0, 0]), initial.quad[2], np.zeros(3), approach_time, dt, True
    )
    return {"com_pos": position, "com_vel": velocity, "com_acc": acceleration}


def append_lift(plan, dt, duration, distance, height):
    """Append the common CoM lift maneuver with matching position, velocity and acceleration."""
    reference_grid(duration, dt)
    position, velocity, acceleration = (plan["com_" + key] for key in ("pos", "vel", "acc"))
    p0, v0, a0 = position[-1], velocity[-1], acceleration[-1]
    lift = _quintic_segment(p0, p0 + [distance, 0, height], v0, np.zeros(3), a0,
                            np.zeros(3), duration, dt, True)
    full = dict(plan)
    for key, before, after in zip(("pos", "vel", "acc"), (position, velocity, acceleration), lift):
        full["com_" + key] = np.vstack((before, after[1:]))
    return full
