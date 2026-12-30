"""C5 hook-tip reference planning with analytic cable-equivalent derivatives.

The legacy planner is untouched. Polynomials are built from task-space boundary
conditions, never from smoothed CSV samples. No actual contact state is reset.
"""

from dataclasses import dataclass
import inspect
from math import comb, factorial

import numpy as np

from quadcopter_hook_onedof.planning import hook_tip_flatness as legacy
from quadcopter_hook_onedof.planning.fast_hook_trajectory import (
    DRONE_HOOK_TIP_OFFSET_BODY, _rot_z,
)


@dataclass
class HermiteSegment:
    """Endpoint Hermite polynomial in stable Bernstein form, degree 2*k+1."""

    name: str
    duration: float
    start: np.ndarray
    end: np.ndarray
    mode: str = "geom"

    def __post_init__(self):
        self.start = np.asarray(self.start, dtype=float)
        self.end = np.asarray(self.end, dtype=float)
        if self.start.shape != self.end.shape or self.start.ndim != 2 or self.start.shape[1] != 3:
            raise ValueError("Endpoint derivatives must have matching (order+1, 3) shapes")
        if self.duration <= 0 or not np.isfinite(self.duration) or not np.all(np.isfinite([self.start, self.end])):
            raise ValueError("Polynomial duration and endpoint derivatives must be finite")
        k = len(self.start) - 1
        self.degree = 2 * k + 1
        controls = np.zeros((self.degree + 1, 3))
        for j in range(k + 1):
            for d in range(j + 1):
                falling = factorial(self.degree) / factorial(self.degree - d)
                scale = comb(j, d) * self.duration ** d / falling
                controls[j] += scale * self.start[d]
                controls[self.degree - j] += (-1) ** d * scale * self.end[d]
        self.controls = controls

    def evaluate(self, time, order=5):
        time = np.atleast_1d(np.asarray(time, dtype=float))
        if not np.all(np.isfinite(time)) or np.any(time < -1e-10) or np.any(time > self.duration + 1e-10):
            raise ValueError("Polynomial evaluation must stay inside its time interval")
        u = np.clip(time / self.duration, 0, 1)
        values, controls = [], self.controls.copy()
        for d in range(order + 1):
            degree = len(controls) - 1
            if degree >= 0:
                basis = np.column_stack([comb(degree, j) * u ** j * (1 - u) ** (degree - j)
                                         for j in range(degree + 1)])
                value = basis @ controls
                if d < len(self.start):
                    value[u == 0] = self.start[d]
                    value[u == 1] = self.end[d]
                controls = degree * np.diff(controls, axis=0) / self.duration
            else:
                value = np.zeros((len(u), 3))
            values.append(value)
        return np.asarray(values)


def reconstruct_analytic(hook_derivatives, length, lateral_offset_world=None, gravity=9.81):
    """Return Q derivatives 0..3 and virtual cable derivatives 0..3.

For w=H''+g e3=r*n, repeatedly differentiate w=r*n. H derivatives
through order 5 give analytic Q position, velocity, acceleration and jerk.
"""
    h = np.asarray(hook_derivatives, dtype=float)
    if h.ndim != 3 or h.shape[0] < 6 or h.shape[2] != 3 or not np.all(np.isfinite(h)):
        raise ValueError("Finite hook derivatives through order five are required")
    if length <= 0 or gravity <= 0 or not np.isfinite(length + gravity):
        raise ValueError("Length and gravity must be finite and positive")
    lateral = np.zeros(3) if lateral_offset_world is None else np.asarray(lateral_offset_world, dtype=float)
    w = h[2:6].copy()
    w[0] += [0, 0, gravity]
    r = np.linalg.norm(w[0], axis=1)
    if np.any(r <= 1e-7):
        raise ValueError("Virtual cable reconstruction is singular")
    dot = lambda x, y: np.sum(x * y, axis=1)
    r1 = dot(w[0], w[1]) / r
    r2 = (dot(w[1], w[1]) + dot(w[0], w[2]) - r1 ** 2) / r
    r3 = (3 * dot(w[1], w[2]) + dot(w[0], w[3]) - 3 * r1 * r2) / r
    radii = [r, r1, r2, r3]
    n = []
    for d in range(4):
        value = w[d].copy()
        for j in range(1, d + 1):
            value -= comb(d, j) * radii[j][:, None] * n[d - j]
        n.append(value / r[:, None])
    n = np.asarray(n)
    quad = h[:4] + float(length) * n
    quad[0] -= lateral
    return quad, -n, r


def planner_parameters(parameters):
    bound = inspect.signature(legacy.construct_cable_equivalent_hook_tip_reference).bind(**parameters)
    bound.apply_defaults()
    p = dict(bound.arguments)
    for name, value in p.items():
        if value is not None and not isinstance(value, str):
            if not np.all(np.isfinite(np.asarray(value, dtype=float))):
                raise ValueError(f"{name} must be finite")
    for name in ("dt", "target_speed", "cruise_speed", "approach_distance", "load_mass"):
        if p[name] <= 0:
            raise ValueError(f"{name} must be positive")
    for name in ("init_pos_load", "capture_velocity", "capture_acceleration", "capture_hold_velocity", "capture_hold_position_offset"):
        if p[name] is not None and np.shape(p[name]) != (3,):
            raise ValueError(f"{name} must have three entries")
    if p["capture_hold_duration"] < 0 or p["cruise_extra_s"] < 0:
        raise ValueError("Hold and extra cruise durations must be nonnegative")
    if p["travel_axis"] not in ("x", "y"):
        raise ValueError("travel_axis must be x or y")
    if p["effective_length"] is None:
        p["effective_length"] = float(-DRONE_HOOK_TIP_OFFSET_BODY[2])
    if p["effective_length"] <= 0:
        raise ValueError("effective_length must be positive")
    return p


def make_segments(parameters, branch="success", derivative_order=5):
    """Keep the legacy capture geometry/p/v/a and waypoint construction."""
    p = planner_parameters(parameters)
    tip, payload, direction = legacy.capture_tip_from_nominal_geometry(
        p["init_pos_load"], p["load_yaw"], p["capture_x_offset"], p["capture_y_offset"],
        p["capture_z_offset"], p["hook_height_margin"], p["travel_axis"])
    capture_v = p["target_speed"] * direction if p["capture_velocity"] is None else np.asarray(p["capture_velocity"], dtype=float)
    speed = float(np.linalg.norm(capture_v[:2]))
    if speed <= 1e-6:
        raise ValueError("Capture velocity must have a nonzero horizontal component")
    if p["terminal_mode"] == "position":
        capture_v = np.zeros(3)
    capture_a = np.zeros(3) if p["capture_acceleration"] is None else np.asarray(p["capture_acceleration"], dtype=float)

    def endpoint(pos, vel=None, acc=None):
        values = np.zeros((derivative_order + 1, 3))
        values[0] = pos
        if derivative_order >= 1:
            values[1] = np.zeros(3) if vel is None else vel
        if derivative_order >= 2:
            values[2] = np.zeros(3) if acc is None else acc
        return values

    start = tip - p["approach_distance"] * direction
    start[2] = 0.5 - p["effective_length"]
    approach_start = np.array([start[0], start[1], tip[2]])
    capture = endpoint(tip, capture_v, capture_a)
    segments = [HermiteSegment("hook_tip_takeoff", 1.0, endpoint(start), endpoint(approach_start)),
                HermiteSegment("hook_tip_approach", 2 * p["approach_distance"] / speed,
                               endpoint(approach_start), capture)]
    loaded_mode = "geom_load" + f"{p['load_mass']:.3f}"
    if branch == "failure":
        if p["capture_hold_duration"] > 0:
            raise ValueError("Failure branch cannot inherit a loaded capture-hold phase")
        # A planning alternative only. This does not decide whether capture happened.
        stop = tip + 2.0 * direction
        segments.extend([HermiteSegment("hook_tip_abort_decelerate", 4.0 / speed, capture, endpoint(stop)),
                         HermiteSegment("hook_tip_abort_hold", 2.0, endpoint(stop), endpoint(stop))])
    elif branch == "success":
        post = capture
        if p["capture_hold_duration"] > 0:
            hold_v = capture_v if p["capture_hold_velocity"] is None else np.asarray(p["capture_hold_velocity"], dtype=float)
            offset = 0.5 * p["capture_hold_duration"] * (capture_v + hold_v) if p["capture_hold_position_offset"] is None else np.asarray(p["capture_hold_position_offset"], dtype=float)
            post = endpoint(tip + offset, hold_v)
            segments.append(HermiteSegment("hook_tip_lock_hold", p["capture_hold_duration"], capture, post, loaded_mode))
        lift = post[0] + 2 * direction
        lift[2] = p["lift_height"] - p["effective_length"]
        cruise = post[0] + (3 + p["cruise_speed"] * p["cruise_extra_s"]) * direction
        cruise[2] = lift[2]
        cruise_v = p["cruise_speed"] * direction
        lift_state = endpoint(lift, cruise_v)
        segments.extend([HermiteSegment("hook_tip_lift", 4 / (speed + p["cruise_speed"]), post, lift_state, loaded_mode),
                         HermiteSegment("hook_tip_cruise", float(np.linalg.norm(cruise[:2] - lift[:2]) / p["cruise_speed"]),
                                        lift_state, endpoint(cruise, cruise_v), loaded_mode)])
    else:
        raise ValueError("post_capture_branch must be success or failure")
    lateral = _rot_z(p["load_yaw"]) @ np.array([*DRONE_HOOK_TIP_OFFSET_BODY[:2], 0.0])
    return segments, p, {"capture_tip_ref": tip, "capture_velocity_ref": capture_v,
                         "capture_acceleration_ref": capture_a, "payload_hook_point_ref": payload,
                         "effective_length": p["effective_length"], "lateral_offset_world": lateral,
                         "terminal_mode": p["terminal_mode"], "post_capture_branch": branch}


def sample_segments(segments, dt, timing_mode):
    raw = [float(s.duration) for s in segments]
    if timing_mode == "grid_aligned":
        steps = np.ceil(np.asarray(raw) / dt - 1e-10).astype(int)
        if np.any(steps < 1):
            raise ValueError("Each phase requires at least one timestep")
        for s, count in zip(segments, steps):
            s.duration = float(count * dt)
            s.__post_init__()
        knots = np.r_[0, np.cumsum(steps)] * dt
        times = np.arange(int(np.sum(steps)) + 1) * dt
    elif timing_mode == "exact_boundaries":
        knots = np.r_[0, np.cumsum(raw)]
        grid = np.arange(int(np.floor(knots[-1] / dt)) + 1) * dt
        grid = grid[np.min(np.abs(grid[:, None] - knots), axis=1) > 1e-10]
        times = np.sort(np.r_[grid, knots])
    else:
        raise ValueError("timing_mode must be grid_aligned or exact_boundaries")
    phase = np.minimum(np.searchsorted(knots[1:], times, side="right"), len(segments) - 1)
    h = np.empty((6, len(times), 3))
    for i, s in enumerate(segments):
        selected = phase == i
        h[:, selected] = s.evaluate(times[selected] - knots[i], order=5)
    return times, phase, knots, h, raw


def construct_continuous_hook_tip_reference(parameters, timing_mode="grid_aligned", post_capture_branch="success"):
    """Same seven-value return layout as legacy; timestamps are in debug."""
    p = planner_parameters(parameters)
    if p["terminal_mode"] != "position_velocity_acceleration":
        raise ValueError("C5 variant requires position_velocity_acceleration; ablation modes stay in legacy")
    segments, p, debug = make_segments(p, post_capture_branch)
    times, phase, knots, h, raw = sample_segments(segments, p["dt"], timing_mode)
    quad, cable, specific = reconstruct_analytic(h, p["effective_length"], debug["lateral_offset_world"])
    # Analytic two-sided evaluation, separate from sampled finite differences.
    boundaries = []
    for i in range(1, len(segments)):
        sides = []
        for segment, time in ((segments[i - 1], segments[i - 1].duration), (segments[i], 0.0)):
            hs = segment.evaluate([time])
            qs, cs, _ = reconstruct_analytic(hs, p["effective_length"], debug["lateral_offset_world"])
            sides.append({"hook_derivatives_0_to_5": hs[:, 0].tolist(),
                          "cable_derivatives_0_to_3": cs[:, 0].tolist(),
                          "quad_derivatives_0_to_3": qs[:, 0].tolist()})
        boundaries.append({"t_s": float(knots[i]), "from_phase": segments[i - 1].name, "to_phase": segments[i].name,
                           "left": sides[0], "right": sides[1],
                           "jump_norm_hook_0_to_5": np.linalg.norm(np.asarray(sides[1]["hook_derivatives_0_to_5"]) - sides[0]["hook_derivatives_0_to_5"], axis=1).tolist(),
                           "jump_norm_quad_0_to_3": np.linalg.norm(np.asarray(sides[1]["quad_derivatives_0_to_3"]) - sides[0]["quad_derivatives_0_to_3"], axis=1).tolist()})
    capture_index = int(np.flatnonzero(times == knots[2])[0])
    debug.update({"variant": "c5_continuous", "t_ref": times, "phase_id_ref": phase,
                  "phase_names": [s.name for s in segments], "phase_knots_s": knots,
                  "legacy_nominal_durations_s": raw, "timing_mode": timing_mode,
                  "hook_derivatives_ref": h, "hook_pos_ref": h[0], "hook_vel_ref": h[1], "hook_acc_ref": h[2],
                  "hook_jerk_ref": h[3], "hook_snap_ref": h[4], "hook_crackle_ref": h[5],
                  "quad_jerk_ref": quad[3], "cable_dir_ref": cable[0], "cable_derivatives_ref": cable,
                  "tension_ref": p["load_mass"] * specific, "specific_tension_ref": specific,
                  "capture_index": capture_index, "capture_time_s": float(knots[2]),
                  "boundary_states": boundaries,
                  "contact_model": "Nominal planning only; no physical impact/reset model or measured state overwrite"})
    modes = [segments[i].mode for i in phase]
    yaw = np.full(len(times), p["load_yaw"])
    return quad[0], quad[1], quad[2], yaw, modes, [s.duration for s in segments], debug


def construct_hook_tip_reference(config):
    """Configuration switch; a missing variant selects the untouched legacy API."""
    variant = config.get("variant", "legacy")
    if variant == "legacy":
        return legacy.construct_cable_equivalent_hook_tip_reference(**config["planner"])
    if variant == "c5_continuous":
        return construct_continuous_hook_tip_reference(config["planner"], **config.get("continuity", {}))
    raise ValueError(f"Unsupported hook-tip planner variant: {variant}")
