"""
Minimal planar post-hook flatness prototype for a quadrotor with a 1DoF
hook/load link.

This script is intentionally independent from the MuJoCo transportation
experiments. It is a small sandbox for checking whether a planar two-force
hook/rod model can be used for differential-flatness trajectory generation
and feedback tracking control.

Flatness argument for the post-hook planar model
------------------------------------------------
Use z-up coordinates and e3 = [0, 1]. Let the load position be the candidate
flat output:

    y = [xL, zL].

The massless taut hook/rod direction is

    q = [sin(phi), -cos(phi)],

where phi = 0 means the rod points vertically downward from the quadrotor to
the load. The load dynamics are

    mL * (yddot + g * e3) = -T * q.

Therefore, when ||yddot + g * e3|| > eps,

    q = -(yddot + g * e3) / ||yddot + g * e3||,
    T = mL * ||yddot + g * e3||.

The geometry gives

    xQ = y - L * q,

so the quadrotor position is determined by y and its derivatives. The planar
quadrotor translational dynamics are

    mQ * (xddot_Q + g * e3) = f * b3 + T * q,

so

    f * b3 = A_Q = mQ * (xddot_Q + g * e3) - T * q.

When ||A_Q|| > eps, the thrust direction and magnitude are recovered as

    b3 = A_Q / ||A_Q||,
    f = ||A_Q||,
    theta = atan2(-b3_x, b3_z),

where b3 = [-sin(theta), cos(theta)]. Higher derivatives of theta are obtained
from higher derivatives of y, and the pitch torque is

    tau = J * thetaddot.

The rod angle is recovered from q:

    phi = atan2(q_x, -q_z),

and the hook-relative angle used for analysis is

    alpha = wrap_to_pi(phi - theta).

Thus all post-hook states and inputs are locally represented by y and a finite
number of derivatives, under the local non-singularity conditions:

    ||yddot + g * e3|| > eps,
    ||A_Q|| > eps.
"""

from dataclasses import dataclass
import os

import matplotlib.pyplot as plt
import numpy as np


@dataclass
class PlanarHookParams:
    # Matched to the current MuJoCo hook_scenario/test_transportation_new setup.
    mQ: float = 0.605
    mL: float = 0.100
    L: float = 0.400
    J: float = 1.45e-3
    g: float = 9.81
    eps: float = 1e-7

    # Feedback gains.
    Kp_pos: np.ndarray = None
    Kd_pos: np.ndarray = None
    Kp_att: float = 30.0
    Kd_att: float = 8.0
    f_min: float = 0.1
    f_max_scale: float = 2.5
    tau_max: float = 0.2

    def __post_init__(self):
        if self.Kp_pos is None:
            self.Kp_pos = np.diag([4.0, 8.0])
        if self.Kd_pos is None:
            self.Kd_pos = np.diag([3.0, 4.0])

    @property
    def e3(self):
        return np.array([0.0, 1.0])

    @property
    def f_max(self):
        return self.f_max_scale * (self.mQ + self.mL) * self.g


def wrap_to_pi(angle):
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def q_from_phi(phi):
    return np.array([np.sin(phi), -np.cos(phi)])


def qperp_from_phi(phi):
    return np.array([np.cos(phi), np.sin(phi)])


def b3_from_theta(theta):
    return np.array([-np.sin(theta), np.cos(theta)])


def minimum_jerk_scalar(t_grid, t_final):
    sigma = np.clip(t_grid / t_final, 0.0, 1.0)
    return 10.0 * sigma**3 - 15.0 * sigma**4 + 6.0 * sigma**5


def minimum_jerk_with_derivatives(t_grid, t_final):
    sigma = np.clip(t_grid / t_final, 0.0, 1.0)
    s = 10.0 * sigma**3 - 15.0 * sigma**4 + 6.0 * sigma**5
    sd = (30.0 * sigma**2 - 60.0 * sigma**3 + 30.0 * sigma**4) / t_final
    sdd = (60.0 * sigma - 180.0 * sigma**2 + 120.0 * sigma**3) / (t_final**2)
    return s, sd, sdd


def planar_hook_dynamics(t, state, control, params):
    xL, zL, phi, theta, vxL, vzL, phidot, thetadot = state
    f, tau = control
    f = np.clip(f, 0.0, params.f_max)
    tau = np.clip(tau, -params.tau_max, params.tau_max)

    q = q_from_phi(phi)
    load_acc_along_q = (
        -f * np.cos(theta - phi) - params.mQ * params.L * phidot**2
    ) / (params.mQ + params.mL)
    xddot_L_vec = load_acc_along_q * q - params.g * params.e3
    phiddot = f / (params.mQ * params.L) * np.sin(theta - phi)
    thetaddot = tau / params.J

    return np.array([
        vxL,
        vzL,
        phidot,
        thetadot,
        xddot_L_vec[0],
        xddot_L_vec[1],
        phiddot,
        thetaddot,
    ])


def _gradient(signal, dt):
    return np.gradient(signal, dt, axis=0, edge_order=2)


def cubic_hermite_with_derivatives(t_grid, duration, p0, p1, v0, v1):
    duration = max(float(duration), 1e-9)
    sigma = np.clip(t_grid / duration, 0.0, 1.0)
    h00 = 2.0 * sigma**3 - 3.0 * sigma**2 + 1.0
    h10 = sigma**3 - 2.0 * sigma**2 + sigma
    h01 = -2.0 * sigma**3 + 3.0 * sigma**2
    h11 = sigma**3 - sigma**2

    dh00 = (6.0 * sigma**2 - 6.0 * sigma) / duration
    dh10 = (3.0 * sigma**2 - 4.0 * sigma + 1.0) / duration
    dh01 = (-6.0 * sigma**2 + 6.0 * sigma) / duration
    dh11 = (3.0 * sigma**2 - 2.0 * sigma) / duration

    ddh00 = (12.0 * sigma - 6.0) / duration**2
    ddh10 = (6.0 * sigma - 4.0) / duration**2
    ddh01 = (-12.0 * sigma + 6.0) / duration**2
    ddh11 = (6.0 * sigma - 2.0) / duration**2

    y = h00[:, None] * p0 + h10[:, None] * duration * v0 + h01[:, None] * p1 + h11[:, None] * duration * v1
    yd = dh00[:, None] * p0 + dh10[:, None] * duration * v0 + dh01[:, None] * p1 + dh11[:, None] * duration * v1
    ydd = ddh00[:, None] * p0 + ddh10[:, None] * duration * v0 + ddh01[:, None] * p1 + ddh11[:, None] * duration * v1
    return y, yd, ydd


def quintic_boundary_with_derivatives(t_grid, duration, p0, p1, v0, v1, a0=None, a1=None):
    duration = max(float(duration), 1e-9)
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    v0 = np.asarray(v0, dtype=float)
    v1 = np.asarray(v1, dtype=float)
    if a0 is None:
        a0 = np.zeros_like(p0)
    if a1 is None:
        a1 = np.zeros_like(p0)
    a0 = np.asarray(a0, dtype=float)
    a1 = np.asarray(a1, dtype=float)

    coeffs = []
    mat = np.array([
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 2.0, 0.0, 0.0, 0.0],
        [1.0, duration, duration**2, duration**3, duration**4, duration**5],
        [0.0, 1.0, 2.0 * duration, 3.0 * duration**2, 4.0 * duration**3, 5.0 * duration**4],
        [0.0, 0.0, 2.0, 6.0 * duration, 12.0 * duration**2, 20.0 * duration**3],
    ])
    for axis in range(p0.size):
        rhs = np.array([p0[axis], v0[axis], a0[axis], p1[axis], v1[axis], a1[axis]])
        coeffs.append(np.linalg.solve(mat, rhs))
    coeffs = np.asarray(coeffs)

    tt = np.clip(t_grid, 0.0, duration)
    powers = np.vstack([tt**i for i in range(6)])
    dpowers = np.vstack([
        np.zeros_like(tt),
        np.ones_like(tt),
        2.0 * tt,
        3.0 * tt**2,
        4.0 * tt**3,
        5.0 * tt**4,
    ])
    ddpowers = np.vstack([
        np.zeros_like(tt),
        np.zeros_like(tt),
        2.0 * np.ones_like(tt),
        6.0 * tt,
        12.0 * tt**2,
        20.0 * tt**3,
    ])
    y = (coeffs @ powers).T
    yd = (coeffs @ dpowers).T
    ydd = (coeffs @ ddpowers).T
    return y, yd, ydd


def generate_flatness_reference(t_grid, params, x_offset_ref=0.0,
                                start_pos=None, end_pos=None, move_start=0.0,
                                move_duration=None):
    dt = float(t_grid[1] - t_grid[0])
    t_final = float(t_grid[-1])
    if start_pos is None:
        start_pos = np.array([0.0, 0.8])
    else:
        start_pos = np.asarray(start_pos, dtype=float)
    if end_pos is None:
        end_pos = np.array([1.0, 0.8])
    else:
        end_pos = np.asarray(end_pos, dtype=float)
    if move_duration is None:
        move_duration = t_final - move_start

    tau = np.maximum(t_grid - move_start, 0.0)
    s, sd, sdd = minimum_jerk_with_derivatives(tau, move_duration)
    delta = end_pos - start_pos

    yL = start_pos + s[:, None] * delta
    vL = sd[:, None] * delta
    aL_raw = sdd[:, None] * delta

    a_load_plus_g = aL_raw + params.g * params.e3
    a_norm = np.linalg.norm(a_load_plus_g, axis=1)
    if np.any(a_norm < params.eps):
        raise ValueError("Flatness singularity: ||yddot + g e3|| is too small.")

    q = -a_load_plus_g / a_norm[:, None]
    T = params.mL * a_norm
    phi = np.unwrap(np.arctan2(q[:, 0], -q[:, 1]))
    phidot = _gradient(phi, dt)

    xQ_raw = yL - params.L * q
    vQ_raw = _gradient(xQ_raw, dt)
    aQ_raw = _gradient(vQ_raw, dt)

    A_Q = params.mQ * (aQ_raw + params.g * params.e3) - T[:, None] * q
    A_norm = np.linalg.norm(A_Q, axis=1)
    if np.any(A_norm < params.eps):
        raise ValueError("Flatness singularity: ||A_Q|| is too small.")

    b3 = A_Q / A_norm[:, None]
    theta = np.unwrap(np.arctan2(-b3[:, 0], b3[:, 1]))
    thetadot = _gradient(theta, dt)
    thetaddot = _gradient(thetadot, dt)

    xQ = xQ_raw + np.array([x_offset_ref, 0.0])
    vQ = _gradient(xQ, dt)
    aQ = _gradient(vQ, dt)

    alpha = wrap_to_pi(phi - theta)
    return {
        "t": t_grid.copy(),
        "yL": yL,
        "vL": vL,
        "aL": aL_raw,
        "q": q,
        "T": T,
        "phi": phi,
        "phidot": phidot,
        "xQ": xQ,
        "xQ_raw": xQ_raw,
        "vQ": vQ,
        "aQ": aQ,
        "theta": theta,
        "thetadot": thetadot,
        "thetaddot": thetaddot,
        "f_ff": A_norm,
        "tau_ff": params.J * thetaddot,
        "alpha": alpha,
        "x_offset_ref": float(x_offset_ref),
    }


def interp_ref(ref, t):
    t_grid = ref["t"]
    out = {}
    for key in ("yL", "vL", "aL", "q", "xQ", "vQ", "aQ"):
        value = ref[key]
        out[key] = np.array([np.interp(t, t_grid, value[:, i]) for i in range(value.shape[1])])
    for key in ("T", "phi", "phidot", "theta", "thetadot", "thetaddot", "f_ff", "tau_ff", "alpha"):
        out[key] = float(np.interp(t, t_grid, ref[key]))
    return out


def feedback_control(t, state, ref, params):
    xL, zL, phi, theta, vxL, vzL, phidot, thetadot = state
    r = interp_ref(ref, t)

    q_actual = q_from_phi(phi)
    qperp_actual = qperp_from_phi(phi)
    xL_actual = np.array([xL, zL])
    vL_actual = np.array([vxL, vzL])
    xQ_actual = xL_actual - params.L * q_actual
    vQ_actual = vL_actual - params.L * phidot * qperp_actual

    eQ = xQ_actual - r["xQ"]
    vQ_err = vQ_actual - r["vQ"]
    A = params.mQ * (
        r["aQ"] - params.Kp_pos @ eQ - params.Kd_pos @ vQ_err + params.g * params.e3
    ) - r["T"] * r["q"]

    theta_c = np.arctan2(-A[0], A[1])
    b3_actual = b3_from_theta(theta)
    f = float(np.dot(A, b3_actual))
    f = float(np.clip(f, params.f_min, params.f_max))

    e_theta = wrap_to_pi(theta - theta_c)
    e_omega = thetadot - r["thetadot"]
    tau = params.J * (r["thetaddot"] - params.Kp_att * e_theta - params.Kd_att * e_omega)
    tau = float(np.clip(tau, -params.tau_max, params.tau_max))

    aux = {
        "xQ_actual": xQ_actual,
        "vQ_actual": vQ_actual,
        "theta_c": theta_c,
        "eQ": eQ,
    }
    return np.array([f, tau]), aux


def rk4_step(t, state, dt, ref, params):
    def f_dyn(t_local, x_local):
        control, _ = feedback_control(t_local, x_local, ref, params)
        return planar_hook_dynamics(t_local, x_local, control, params)

    k1 = f_dyn(t, state)
    k2 = f_dyn(t + 0.5 * dt, state + 0.5 * dt * k1)
    k3 = f_dyn(t + 0.5 * dt, state + 0.5 * dt * k2)
    k4 = f_dyn(t + dt, state + dt * k3)
    return state + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def free_quad_control(t, state, ref, params):
    x, z, theta, vx, vz, thetadot = state
    x_ref = np.array([np.interp(t, ref["t"], ref["xQ"][:, i]) for i in range(2)])
    v_ref = np.array([np.interp(t, ref["t"], ref["vQ"][:, i]) for i in range(2)])
    a_ref = np.array([np.interp(t, ref["t"], ref["aQ"][:, i]) for i in range(2)])
    theta_ff = float(np.interp(t, ref["t"], ref["theta"]))
    thetadot_ff = float(np.interp(t, ref["t"], ref["thetadot"]))
    thetaddot_ff = float(np.interp(t, ref["t"], ref["thetaddot"]))

    pos = np.array([x, z])
    vel = np.array([vx, vz])
    A = params.mQ * (a_ref - params.Kp_pos @ (pos - x_ref) - params.Kd_pos @ (vel - v_ref) + params.g * params.e3)
    theta_c = np.arctan2(-A[0], A[1])
    f = float(np.dot(A, b3_from_theta(theta)))
    f = float(np.clip(f, params.f_min, params.f_max))
    e_theta = wrap_to_pi(theta - theta_c)
    e_omega = thetadot - thetadot_ff
    tau = params.J * (thetaddot_ff - params.Kp_att * e_theta - params.Kd_att * e_omega)
    tau = float(np.clip(tau, -params.tau_max, params.tau_max))
    return np.array([f, tau]), {"theta_c": theta_c, "theta_ff": theta_ff}


def free_quad_dynamics(t, state, control, params):
    x, z, theta, vx, vz, thetadot = state
    f, tau = control
    acc = f / params.mQ * b3_from_theta(theta) - params.g * params.e3
    return np.array([vx, vz, thetadot, acc[0], acc[1], tau / params.J])


def rk4_step_free_quad(t, state, dt, ref, params):
    def f_dyn(t_local, x_local):
        control, _ = free_quad_control(t_local, x_local, ref, params)
        return free_quad_dynamics(t_local, x_local, control, params)

    k1 = f_dyn(t, state)
    k2 = f_dyn(t + 0.5 * dt, state + 0.5 * dt * k1)
    k3 = f_dyn(t + 0.5 * dt, state + 0.5 * dt * k2)
    k4 = f_dyn(t + dt, state + dt * k3)
    return state + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def generate_free_quad_reference(t_grid, x0, x1, v0, v1, params):
    dt = float(t_grid[1] - t_grid[0])
    duration = float(t_grid[-1])
    xQ, vQ, aQ = quintic_boundary_with_derivatives(
        t_grid, duration,
        np.asarray(x0, dtype=float), np.asarray(x1, dtype=float),
        np.asarray(v0, dtype=float), np.asarray(v1, dtype=float),
        a0=np.zeros(2),
        a1=np.zeros(2),
    )
    A = aQ + params.g * params.e3
    theta = np.unwrap(np.arctan2(-A[:, 0], A[:, 1]))
    thetadot = _gradient(theta, dt)
    thetaddot = _gradient(thetadot, dt)
    return {
        "t": t_grid.copy(),
        "xQ": xQ,
        "vQ": vQ,
        "aQ": aQ,
        "theta": theta,
        "thetadot": thetadot,
        "thetaddot": thetaddot,
    }


def simulate_hybrid_capture_case(label, v_capture, post_hold_s, params,
                                 dt=0.002, t_capture=2.0, post_time=6.0):
    load_capture_pos = np.array([0.0, 0.8])
    quad_capture_pos = load_capture_pos - params.L * np.array([0.0, -1.0])
    pre_t = np.arange(0.0, t_capture + 0.5 * dt, dt)
    pre_ref = generate_free_quad_reference(
        pre_t,
        x0=np.array([-1.0, quad_capture_pos[1]]),
        x1=quad_capture_pos,
        v0=np.array([0.0, 0.0]),
        v1=np.array([v_capture, 0.0]),
        params=params,
    )

    quad_state = np.array([
        pre_ref["xQ"][0, 0],
        pre_ref["xQ"][0, 1],
        pre_ref["theta"][0],
        pre_ref["vQ"][0, 0],
        pre_ref["vQ"][0, 1],
        pre_ref["thetadot"][0],
    ])
    pre_states = np.zeros((pre_t.size, 6))
    pre_controls = np.zeros((pre_t.size, 2))
    for k, t in enumerate(pre_t):
        control, _ = free_quad_control(t, quad_state, pre_ref, params)
        pre_states[k] = quad_state
        pre_controls[k] = control
        if k < pre_t.size - 1:
            quad_state = rk4_step_free_quad(t, quad_state, dt, pre_ref, params)

    xQ_cap = pre_states[-1, 0:2]
    vQ_cap = pre_states[-1, 3:5]
    theta_cap = pre_states[-1, 2]
    thetadot_cap = pre_states[-1, 5]

    q_cap = np.array([0.0, -1.0])
    phi_cap = 0.0
    qperp_cap = np.array([1.0, 0.0])
    vL_cap = np.array([0.0, 0.0])
    phidot_cap = float(np.dot((vL_cap - vQ_cap) / params.L, qperp_cap))

    post_t = np.arange(0.0, post_time + 0.5 * dt, dt)
    post_ref = generate_flatness_reference(
        post_t,
        params,
        x_offset_ref=0.0,
        start_pos=load_capture_pos,
        end_pos=load_capture_pos + np.array([1.0, 0.0]),
        move_start=post_hold_s,
        move_duration=max(post_time - post_hold_s, dt),
    )
    post_state = np.array([
        load_capture_pos[0],
        load_capture_pos[1],
        phi_cap,
        theta_cap,
        vL_cap[0],
        vL_cap[1],
        phidot_cap,
        thetadot_cap,
    ])

    post_states = np.zeros((post_t.size, 8))
    post_controls = np.zeros((post_t.size, 2))
    post_xQ_actual = np.zeros((post_t.size, 2))
    for k, t in enumerate(post_t):
        control, aux = feedback_control(t, post_state, post_ref, params)
        post_states[k] = post_state
        post_controls[k] = control
        post_xQ_actual[k] = aux["xQ_actual"]
        if k < post_t.size - 1:
            post_state = rk4_step(t, post_state, dt, post_ref, params)

    global_t = np.concatenate((pre_t, t_capture + post_t[1:]))
    xL_global = np.vstack((
        np.repeat(load_capture_pos[None, :], pre_t.size, axis=0),
        post_states[1:, 0:2],
    ))
    xQ_global = np.vstack((pre_states[:, 0:2], post_xQ_actual[1:]))
    theta_global = np.concatenate((pre_states[:, 2], post_states[1:, 3]))
    phi_global = np.concatenate((np.full(pre_t.size, np.nan), post_states[1:, 2]))
    alpha_global = np.concatenate((np.full(pre_t.size, np.nan), wrap_to_pi(post_states[1:, 2] - post_states[1:, 3])))
    force_global = np.concatenate((pre_controls[:, 0], post_controls[1:, 0]))
    tau_global = np.concatenate((pre_controls[:, 1], post_controls[1:, 1]))

    post_result = {
        "label": label,
        "t": post_t,
        "ref": post_ref,
        "states": post_states,
        "controls": post_controls,
        "xQ_actual": post_xQ_actual,
        "theta_c": np.zeros(post_t.size),
        "x_offset_ref": 0.0,
        "initial_phi_error_deg": 0.0,
    }
    metrics = compute_metrics(post_result, params)
    metrics["capture_speed"] = float(v_capture)
    metrics["capture_phidot"] = float(phidot_cap)
    metrics["capture_quad_pos_err"] = float(np.linalg.norm(xQ_cap - quad_capture_pos))

    return {
        "label": label,
        "t": global_t,
        "xL": xL_global,
        "xQ": xQ_global,
        "phi": phi_global,
        "theta": theta_global,
        "alpha": alpha_global,
        "force": force_global,
        "tau": tau_global,
        "t_capture": float(t_capture),
        "post_hold_s": float(post_hold_s),
        "pre_ref": pre_ref,
        "post_ref": post_ref,
        "post_states": post_states,
        "post_controls": post_controls,
        "metrics": metrics,
    }


def simulate_case(label, x_offset_ref, initial_phi_error_deg, params, dt=0.002, t_final=6.0):
    t_grid = np.arange(0.0, t_final + 0.5 * dt, dt)
    ref = generate_flatness_reference(t_grid, params, x_offset_ref=x_offset_ref)

    phi0 = ref["phi"][0] + np.deg2rad(initial_phi_error_deg)
    theta0 = ref["theta"][0]
    state = np.array([
        ref["yL"][0, 0],
        ref["yL"][0, 1],
        phi0,
        theta0,
        ref["vL"][0, 0],
        ref["vL"][0, 1],
        ref["phidot"][0],
        ref["thetadot"][0],
    ])

    states = np.zeros((t_grid.size, state.size))
    controls = np.zeros((t_grid.size, 2))
    xQ_actual = np.zeros((t_grid.size, 2))
    theta_c = np.zeros(t_grid.size)
    states[0] = state

    for k, t in enumerate(t_grid):
        control, aux = feedback_control(t, state, ref, params)
        controls[k] = control
        xQ_actual[k] = aux["xQ_actual"]
        theta_c[k] = aux["theta_c"]
        states[k] = state
        if k < t_grid.size - 1:
            state = rk4_step(t, state, dt, ref, params)

    result = {
        "label": label,
        "t": t_grid,
        "ref": ref,
        "states": states,
        "controls": controls,
        "xQ_actual": xQ_actual,
        "theta_c": theta_c,
        "x_offset_ref": float(x_offset_ref),
        "initial_phi_error_deg": float(initial_phi_error_deg),
    }
    result["metrics"] = compute_metrics(result, params)
    return result


def compute_metrics(result, params):
    states = result["states"]
    ref = result["ref"]
    xL = states[:, 0:2]
    phi = states[:, 2]
    theta = states[:, 3]
    alpha = wrap_to_pi(phi - theta)
    load_err = xL - ref["yL"]
    quad_err = result["xQ_actual"] - ref["xQ"]

    return {
        "load_rmse": float(np.sqrt(np.mean(np.sum(load_err**2, axis=1)))),
        "quad_rmse": float(np.sqrt(np.mean(np.sum(quad_err**2, axis=1)))),
        "alpha_peak": float(np.max(np.abs(alpha))),
        "alpha_rms": float(np.sqrt(np.mean(alpha**2))),
        "force_peak": float(np.max(result["controls"][:, 0])),
        "tau_peak": float(np.max(np.abs(result["controls"][:, 1]))),
        "final_load_err": float(np.linalg.norm(load_err[-1])),
        "final_quad_err": float(np.linalg.norm(quad_err[-1])),
    }


def plot_results(results, params):
    fig, axes = plt.subplots(5, 1, figsize=(11, 14), sharex=False)

    ax = axes[0]
    for result in results:
        t = result["t"]
        ax.plot(t, result["states"][:, 0], label=f"{result['label']} xL")
        ax.plot(t, result["ref"]["yL"][:, 0], "--", alpha=0.7, label=f"{result['label']} xL ref")
    ax.set_ylabel("load x (m)")
    ax.set_title("Planar Hook Flatness Prototype")
    ax.grid(True)
    ax.legend(fontsize=8, ncol=2)

    ax = axes[1]
    for result in results:
        t = result["t"]
        ax.plot(t, result["states"][:, 1], label=f"{result['label']} zL")
        ax.plot(t, result["ref"]["yL"][:, 1], "--", alpha=0.7, label=f"{result['label']} zL ref")
    ax.set_ylabel("load z (m)")
    ax.grid(True)
    ax.legend(fontsize=8, ncol=2)

    ax = axes[2]
    for result in results:
        t = result["t"]
        ax.plot(t, result["xQ_actual"][:, 0], label=f"{result['label']} xQ")
        ax.plot(t, result["ref"]["xQ"][:, 0], "--", alpha=0.7, label=f"{result['label']} xQ ref")
    ax.set_ylabel("quad x (m)")
    ax.grid(True)
    ax.legend(fontsize=8, ncol=2)

    ax = axes[3]
    for result in results:
        t = result["t"]
        phi = result["states"][:, 2]
        theta = result["states"][:, 3]
        alpha = wrap_to_pi(phi - theta)
        ax.plot(t, alpha, label=f"{result['label']} alpha")
    ax.set_ylabel("alpha (rad)")
    ax.grid(True)
    ax.legend(fontsize=8)

    ax = axes[4]
    for result in results:
        t = result["t"]
        ax.plot(t, result["controls"][:, 0], label=f"{result['label']} f")
    ax.set_ylabel("f (N)")
    ax.set_xlabel("time (s)")
    ax.grid(True)
    ax.legend(fontsize=8)

    fig.tight_layout()

    fig2, ax2 = plt.subplots(1, 1, figsize=(7, 5))
    for result in results:
        ax2.plot(result["states"][:, 0], result["states"][:, 1], label=f"{result['label']} load")
        ax2.plot(result["xQ_actual"][:, 0], result["xQ_actual"][:, 1], "--", label=f"{result['label']} quad")
    ax2.set_xlabel("x (m)")
    ax2.set_ylabel("z (m)")
    ax2.set_title("x-z Trajectory")
    ax2.axis("equal")
    ax2.grid(True)
    ax2.legend(fontsize=8)
    fig2.tight_layout()

    output_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(output_dir, exist_ok=True)
    fig_path = os.path.join(output_dir, "planar_hook_flatness_results.png")
    traj_path = os.path.join(output_dir, "planar_hook_flatness_xz.png")
    fig.savefig(fig_path, dpi=160)
    fig2.savefig(traj_path, dpi=160)
    print(f"Saved plot to: {fig_path}")
    print(f"Saved x-z plot to: {traj_path}")


def plot_hybrid_results(results):
    fig, axes = plt.subplots(5, 1, figsize=(11, 13), sharex=True)
    for result in results:
        t = result["t"]
        axes[0].plot(t, result["xQ"][:, 0], label=f"{result['label']} quad x")
        axes[0].plot(t, result["xL"][:, 0], "--", label=f"{result['label']} load x")
        axes[1].plot(t, result["xQ"][:, 1], label=f"{result['label']} quad z")
        axes[1].plot(t, result["xL"][:, 1], "--", label=f"{result['label']} load z")
        axes[2].plot(t, result["alpha"], label=result["label"])
        axes[3].plot(t, result["force"], label=result["label"])
        axes[4].plot(t, result["tau"], label=result["label"])

    for ax in axes:
        for result in results:
            ax.axvline(result["t_capture"], color="k", linestyle=":", linewidth=1.0)
        ax.grid(True)
        ax.legend(fontsize=8)
    axes[0].set_title("Hybrid Capture: Free Flight to Post-Hook Flatness Control")
    axes[0].set_ylabel("x (m)")
    axes[1].set_ylabel("z (m)")
    axes[2].set_ylabel("alpha (rad)")
    axes[3].set_ylabel("f (N)")
    axes[4].set_ylabel("tau (N m)")
    axes[4].set_xlabel("time (s)")
    fig.tight_layout()

    fig2, ax2 = plt.subplots(1, 1, figsize=(7, 5))
    for result in results:
        ax2.plot(result["xQ"][:, 0], result["xQ"][:, 1], label=f"{result['label']} quad")
        ax2.plot(result["xL"][:, 0], result["xL"][:, 1], "--", label=f"{result['label']} load")
        cap_idx = np.searchsorted(result["t"], result["t_capture"])
        ax2.scatter(result["xQ"][cap_idx, 0], result["xQ"][cap_idx, 1], s=25, marker="x")
    ax2.set_title("Hybrid Capture x-z Trajectory")
    ax2.set_xlabel("x (m)")
    ax2.set_ylabel("z (m)")
    ax2.axis("equal")
    ax2.grid(True)
    ax2.legend(fontsize=8)
    fig2.tight_layout()

    output_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(output_dir, exist_ok=True)
    fig_path = os.path.join(output_dir, "planar_hook_hybrid_capture_results.png")
    traj_path = os.path.join(output_dir, "planar_hook_hybrid_capture_xz.png")
    fig.savefig(fig_path, dpi=160)
    fig2.savefig(traj_path, dpi=160)
    print(f"Saved hybrid plot to: {fig_path}")
    print(f"Saved hybrid x-z plot to: {traj_path}")


def print_metrics(results):
    print("\n=== Planar hook flatness prototype metrics ===")
    for result in results:
        metrics = result["metrics"]
        print(
            f"{result['label']}: "
            f"x_offset={result['x_offset_ref']:+.3f} m, "
            f"phi0_err={result['initial_phi_error_deg']:+.1f} deg, "
            f"load_rmse={metrics['load_rmse']:.5f} m, "
            f"quad_rmse={metrics['quad_rmse']:.5f} m, "
            f"alpha_peak={metrics['alpha_peak']:.5f} rad, "
            f"alpha_rms={metrics['alpha_rms']:.5f} rad, "
            f"force_peak={metrics['force_peak']:.3f} N, "
            f"tau_peak={metrics['tau_peak']:.4f} N m"
        )


def print_hybrid_metrics(results):
    print("\n=== Hybrid free-flight to post-hook flatness metrics ===")
    for result in results:
        metrics = result["metrics"]
        print(
            f"{result['label']}: "
            f"capture_speed={metrics['capture_speed']:.3f} m/s, "
            f"capture_phidot={metrics['capture_phidot']:.3f} rad/s, "
            f"capture_quad_pos_err={metrics['capture_quad_pos_err']:.4f} m, "
            f"post_load_rmse={metrics['load_rmse']:.5f} m, "
            f"post_quad_rmse={metrics['quad_rmse']:.5f} m, "
            f"post_alpha_peak={metrics['alpha_peak']:.5f} rad, "
            f"post_alpha_rms={metrics['alpha_rms']:.5f} rad, "
            f"force_peak={metrics['force_peak']:.3f} N, "
            f"tau_peak={metrics['tau_peak']:.4f} N m"
        )


def main():
    params = PlanarHookParams()
    results = [
        simulate_case("A no offset", 0.0, 0.0, params),
        simulate_case("B x offset -3.5cm", -0.035, 0.0, params),
        simulate_case("C offset + phi disturbance", -0.035, 5.0, params),
    ]
    print_metrics(results)
    plot_results(results, params)

    hybrid_results = [
        simulate_hybrid_capture_case("H1 capture nearly stopped", 0.0, 0.5, params),
        simulate_hybrid_capture_case("H2 capture at 0.8m/s", 0.8, 0.5, params),
        simulate_hybrid_capture_case("H3 capture at 1.5m/s", 1.5, 0.5, params),
    ]
    print_hybrid_metrics(hybrid_results)
    plot_hybrid_results(hybrid_results)


if __name__ == "__main__":
    main()
