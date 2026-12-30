"""Run the fixed Phase 2.2 acceleration, reconstruction and grasping protocol."""
import argparse
import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline

from quadcopter_hook_onedof.ctrl.RobustGeomControl import RobustGeomControl
from quadcopter_hook_onedof.planning.hook_tip_continuous import HermiteSegment
from quadcopter_hook_onedof.planning.phase1_geometry import (
    ASSETS, REVISED_SCENE, HookGeometry, TargetDisk, VERTICAL, load_scene, object_id, tip_velocity,
)
from quadcopter_hook_onedof.planning.phase1_trajectory import (
    InitialState, append_lift, frame, reconstruct, reference_grid,
)
from quadcopter_hook_onedof.planning.phase22_approx import (
    acceleration_diagnostics, bend_kinematics, reconstruct_approx, row_dot,
)
from quadcopter_hook_onedof.tests.run_phase1_revision import (
    CONTACT_RATIO, CONTROL_DT, LIFT_DX, LIFT_DZ, LIFT_TIME, SPEED, set_state,
)
from quadcopter_hook_onedof.tests.run_phase21_contact import PHASE1, Recorder, pair_model, read_npz


PHASE21 = PHASE1.with_name("phase21_contact_20261206")
STEP = 0.0005
FINE_STEP = 0.00025
DISTANCE = 2.0
TAU = 0.005


def site_acceleration(model, data, site):
    result = np.zeros(6)
    mujoco.mj_objectAcceleration(model, data, mujoco.mjtObj.mjOBJ_SITE, site, result, 0)
    return result[3:] + model.opt.gravity


def site_state(model, data, site):
    return np.stack((data.site_xpos[site], tip_velocity(model, data, site),
                     site_acceleration(model, data, site)))


def setup_initial(model, target, geometry, long_approach):
    data = mujoco.MjData(model)
    gravity = -model.opt.gravity[2]
    hook = object_id(model, "body", "hook0")
    drone = object_id(model, "body", "drone")
    j, h = (object_id(model, "site", key) for key in ("hook_joint_center", "hook0_tip"))
    hinge = object_id(model, "joint", "hook_hinge")
    alpha_index = model.jnt_qposadr[hinge]
    if long_approach:
        mujoco.mj_forward(model, data)
        lever = data.xipos[hook] - data.site_xpos[j]
        data.qpos[alpha_index] = np.arctan2(lever[0], -lever[2])
        data.ctrl[0] = model.body_subtreemass[drone] * gravity
        mujoco.mj_forward(model, data)
        data.qpos[:3] += target.center - [DISTANCE, 0, 0] - data.site_xpos[h]
        mujoco.mj_forward(model, data)
    else:
        set_state(model, data, target, geometry)
    mujoco.mj_rnePostConstraint(model, data)
    initial = InitialState(tuple(site_state(model, data, j)), tuple(site_state(model, data, h)),
                           -float(data.qpos[alpha_index]), 0.0)
    return initial, {"qpos": data.qpos.copy(), "qvel": data.qvel.copy(), "control": data.ctrl.copy()}


def tip_quintic(time, initial_tip, terminal_tip):
    segment = HermiteSegment("tip", time[-1], np.asarray(initial_tip), np.asarray(terminal_tip))
    return segment.evaluate(time, order=4)


def decorate_reference(plan, derivatives, geometry, gravity):
    count = len(plan["beta"])
    rate, angular_acc = plan["beta_rate"], plan["beta_acc"]
    bend, bend_velocity, bend_acc = bend_kinematics(geometry.tip_offset, plan["beta"], rate, angular_acc)
    l, _ = frame(plan["beta"])
    plan["tip_jerk"], plan["tip_snap"] = derivatives[3:5, :count]
    plan["end_vel"] = plan["tip_vel"][:count] - bend_velocity
    np.testing.assert_allclose(plan["tip_pos"][:count] - plan["end_pos"], bend, atol=1e-11)
    np.testing.assert_allclose(plan["tip_acc"][:count] - plan["end_acc"], bend_acc, atol=1e-9)
    if np.min(np.linalg.norm(plan["end_acc"] + gravity * VERTICAL, axis=1)) > 1e-7:
        plan.update(acceleration_diagnostics(plan["end_acc"], plan["tip_acc"][:count], l, gravity))
    return plan


def failed_ode_trace(geometry, initial, time, tip, gravity, mass):
    """Retain the partial solve after the unchanged Phase 1 entry point raises."""
    dx, _, dz = geometry.tip_offset
    apparent = CubicSpline(time, tip[2] + gravity * VERTICAL)

    def angular_acceleration(t, beta, rate):
        _, tangent = frame(beta)
        return -(row_dot(tangent, apparent(t)) + dx * rate ** 2) / dz

    def rhs(t, state):
        return (state[1], angular_acceleration(t, *state))

    solution = solve_ivp(rhs, (time[0], time[-1]), (initial.beta, initial.beta_rate),
                         dense_output=True, rtol=1e-10, atol=1e-12, max_step=0.005)
    if solution.success:
        raise RuntimeError("The diagnostic integration did not reproduce the Phase 1 failure")
    last = solution.t[-1]
    grid = time[time <= last]
    beta, rate = solution.sol(grid)
    angular_acc = angular_acceleration(grid, beta, rate)
    bend, bend_vel, bend_acc = bend_kinematics(geometry.tip_offset, beta, rate, angular_acc)
    l, tangent = frame(beta)
    end_pos, end_vel, end_acc = tip[:3, :len(grid)] - np.stack((bend, bend_vel, bend_acc))
    com_acc = end_acc - geometry.length * (tangent * angular_acc[:, None] - l * rate[:, None] ** 2)
    thrust_acc = com_acc + gravity * VERTICAL
    apparent_e = end_acc + gravity * VERTICAL
    tension = -geometry.hanging_mass * row_dot(l, apparent_e)
    return {
        "time": grid, "requested_time": time, "requested_tip_derivatives": tip,
        "tip_pos": tip[0, :len(grid)], "tip_vel": tip[1, :len(grid)], "tip_acc": tip[2, :len(grid)],
        "end_pos": end_pos, "end_acc": end_acc,
        "com_pos": end_pos - geometry.length * l,
        "com_vel": end_vel - geometry.length * tangent * rate[:, None],
        "com_acc": com_acc, "pitch": np.arctan2(thrust_acc[:, 0], thrust_acc[:, 2]),
        "beta": beta, "beta_rate": rate, "beta_acc": angular_acc, "tension": tension,
        "thrust": mass * np.linalg.norm(thrust_acc, axis=1),
        "dynamic_residual": np.linalg.norm(
            geometry.hanging_mass * apparent_e + tension[:, None] * l, axis=1),
        "solver_stop_time": last, "solver_time": solution.t, "solver_state": solution.y,
        "failure": solution.message,
    }


def measured_hook(model, data, site_ids, model_ids, geometry, beta_only=False):
    j, e, h, p = site_ids
    rod, payload = model_ids
    mujoco.mj_rnePostConstraint(model, data)
    direction = (data.site_xpos[e] - data.site_xpos[j]) / geometry.length
    beta = np.arctan2(direction[0], -direction[2])
    axial_force = data.cfrc_int[rod, 3:] @ -direction
    relative_tip = data.xmat[payload].reshape(3, 3).T @ (data.site_xpos[h] - data.site_xpos[p])
    result = {"beta": beta, "tension": axial_force, "disk_relative_tip": relative_tip,
              "target_center": data.site_xpos[p].copy()}
    if beta_only:
        return result
    joint, end, tip = (site_state(model, data, s) for s in (j, e, h))
    first, second = (end[1:] - joint[1:]) / geometry.length
    x, z = direction[[0, 2]]
    dx, dz = first[[0, 2]]
    ddx, ddz = second[[0, 2]]
    r2 = x * x + z * z
    beta_rate = (x * dz - z * dx) / r2
    beta_acc = ((x * ddz - z * ddx) - 2 * (x * dx + z * dz) * beta_rate) / r2
    result.update({
        "end_pos": end[0], "end_vel": end[1], "end_acc": end[2],
        "tip_vel": tip[1], "tip_acc": tip[2], "com_acc": joint[2],
        "beta_rate": beta_rate, "beta_acc": beta_acc, "rod_direction": direction,
    })
    return result


def validate_site_state(model, data, geometry, end_geometry, drone, measurement):
    """Independently check the world acceleration and gravity convention."""
    hinge = object_id(model, "joint", "hook_hinge")
    dof = model.jnt_dofadr[hinge]
    qpos = model.jnt_qposadr[hinge]
    rotation = data.xmat[drone].reshape(3, 3)
    for prefix, reference in (("end", end_geometry), ("tip", geometry)):
        _, velocity, acceleration = reference.tip_state(
            data.xipos[drone], rotation, data.qvel[:3], data.qacc[:3], data.qvel[3:6],
            data.qacc[3:6], data.qpos[qpos], data.qvel[dof], data.qacc[dof],
        )
        np.testing.assert_allclose(measurement[f"{prefix}_vel"], velocity, atol=1e-11, rtol=0)
        np.testing.assert_allclose(measurement[f"{prefix}_acc"], acceleration, atol=1e-9, rtol=0)


def rollout(model, geometry, initial_sim, plan, contact_enabled, expected_tau=None):
    data = mujoco.MjData(model)
    data.qpos[:], data.qvel[:], data.ctrl[:] = (initial_sim[key] for key in ("qpos", "qvel", "control"))
    controller = RobustGeomControl(model, data, drone_type="large_quad")
    drone = object_id(model, "body", "drone")
    sites = [object_id(model, "site", key)
             for key in ("hook_joint_center", "rod_end", "hook0_tip", "capture_center")]
    bodies = [object_id(model, "body", key) for key in ("rod", "hook1")]
    dt = float(model.opt.timestep)
    task_end = (len(plan["com_pos"]) - 1) * CONTROL_DT
    approach_end = float(plan["time"][-1])
    steps_per_control = round(CONTROL_DT / dt)
    assert np.isclose(steps_per_control * dt, CONTROL_DT)
    recorder = Recorder(model, (approach_end - 0.15, approach_end + 0.40), measure_axes=False)
    measurements = {}
    end_geometry = replace(geometry, tip_offset=np.zeros(3))
    nsteps = round(task_end / dt)
    for step in range(nsteps + 1):
        time = step * dt
        if step % steps_per_control == 0:
            i = step // steps_per_control
            mujoco.mj_forward(model, data)
            data.ctrl[:] = controller.compute_pos_control(
                data.xipos[drone], data.xquat[drone], data.qvel[:3], data.sensordata[:3],
                plan["com_pos"][i], target_vel=plan["com_vel"][i], target_acc=plan["com_acc"][i],
            )
        mujoco.mj_forward(model, data)
        if abs(data.time - time) > 1e-11:
            raise RuntimeError("Physics clock and recorded sample are inconsistent")
        recorder.capture(data, time, step)
        measurement = measured_hook(model, data, sites, bodies, geometry, beta_only=contact_enabled)
        if not contact_enabled and step % (10 * steps_per_control) == 0:
            validate_site_state(model, data, geometry, end_geometry, drone, measurement)
        Recorder.append(measurements, **measurement)
        if step < nsteps:
            mujoco.mj_step(model, data)
    raw = recorder.arrays()
    raw.update({key: np.asarray(values) for key, values in measurements.items()})
    raw["warnings"] = np.asarray([warning.number for warning in data.warning])
    assert np.isfinite(raw["qpos"]).all()
    if not contact_enabled:
        assert np.isnan(raw["contact_distance"]).all()
        gravity = -model.opt.gravity[2]
        raw.update(acceleration_diagnostics(raw["end_acc"], raw["tip_acc"], raw["rod_direction"], gravity))
        _, _, bend_acc = bend_kinematics(geometry.tip_offset, raw["beta"], raw["beta_rate"], raw["beta_acc"])
        raw["identity_residual"] = raw["acc_difference"] - bend_acc
        np.testing.assert_allclose(raw["identity_residual"], 0, atol=1e-9, rtol=0)
    else:
        resolved = {}
        for i, params in recorder.parameters.items():
            names = [str(raw["geom_names"][j]) for j in i]
            is_hook_pair = names[0].startswith("drone_hook_") and names[1].startswith("payload_hook_")
            if is_hook_pair:
                for key in ("solimp", "friction", "condim", "margin", "gap", "includemargin"):
                    np.testing.assert_array_equal(params[key], expected_tau[key])
                np.testing.assert_array_equal(params["solref"], [TAU, expected_tau["solref"][1]])
            resolved[" / ".join(names)] = params
        raw["contact_params_json"] = json.dumps(resolved)
    return raw


def rms(x):
    return float(np.sqrt(np.mean(x ** 2)))


def acceleration_metrics(raw):
    difference = raw["acc_difference_norm"]
    relative = raw["relative_acc_difference"]
    stat = {"difference_rms_mps2": rms(difference), "difference_peak_mps2": float(max(difference)),
            "relative_rms_pct": 100 * rms(relative), "relative_peak_pct": 100 * float(max(relative))}
    for key in ("angle_e_h", "angle_e_rod", "angle_h_rod"):
        angle = np.rad2deg(raw[key])
        stat[f"{key}_rms_deg"], stat[f"{key}_peak_deg"] = rms(angle), float(max(angle))
    if "identity_residual" in raw:
        stat["identity_peak_mps2"] = float(np.max(np.linalg.norm(raw["identity_residual"], axis=1)))
    return stat


def limits(plan, max_thrust, complete_expected):
    if len(plan["time"]) != complete_expected:
        return ["ODE integrator stopped before the terminal boundary"]
    diagnoses = []
    if np.max(plan["thrust"]) > max_thrust:
        diagnoses.append("Thrust exceeds the actuator limit")
    if min(plan["tension"]) <= 0:
        diagnoses.append("Nonpositive axial tension")
    if max(abs(plan["beta"])) >= np.pi / 2 or max(abs(plan["pitch"])) >= np.pi / 2:
        diagnoses.append("Rod or thrust leaves the nominal half-plane")
    return diagnoses


def tracking_metrics(raw, plan, target, collisions):
    time, ref_time = raw["time"], plan["time"]
    terminal = ref_time[-1]
    first = np.flatnonzero(raw["hook_contact"])
    terminal_mask = time <= terminal + 1e-12
    tracking = terminal_mask & (time < time[first[0]] if collisions and len(first) else True)

    def interp(values):
        return np.column_stack([np.interp(time[tracking], ref_time, c) for c in values.T])

    tip_error = np.linalg.norm(raw["tip"][tracking] - interp(plan["tip_pos"]), axis=1)
    com_error = np.linalg.norm(raw["com"][tracking] - interp(plan["com_pos"][:len(ref_time)]), axis=1)
    beta_error = raw["beta"][tracking] - np.interp(time[tracking], ref_time, plan["beta"])
    terminal_index = np.argmin(abs(time - terminal))
    normal, y, z = raw["disk_relative_tip"][terminal_index]
    radial = np.hypot(y, z)
    result = {
        "tip_rms_mm": 1000 * rms(tip_error), "tip_peak_mm": 1000 * max(tip_error),
        "com_rms_mm": 1000 * rms(com_error), "com_peak_mm": 1000 * max(com_error),
        "beta_rms_deg": rms(np.rad2deg(beta_error)),
        "beta_peak_deg": float(max(abs(np.rad2deg(beta_error)))),
        "min_axial_tension_mN": 1000 * min(raw["tension"][tracking]),
        "terminal_normal_mm": 1000 * normal, "terminal_radial_mm": 1000 * radial,
        "terminal_y_mm": 1000 * y, "terminal_z_mm": 1000 * z,
        "terminal_in_disk_slab": bool(radial <= target.radius and abs(normal) <= target.normal_tolerance),
        "vx_at_tp_mps": float(raw["com_vel"][terminal_index, 0]), "numeric_warnings": int(sum(raw["warnings"])),
    }
    if collisions:
        hold = (time >= terminal) & (time < terminal + 2.0)
        final = time >= time[-1] - 0.5 - 1e-12
        resulted = raw["hook_contact"]
        distance = raw["contact_distance"]
        clearance = raw["load_ground_clearance"]
        lift = np.flatnonzero(clearance > 0.001)
        result.update({
            "success": bool(np.mean(resulted[hold]) >= CONTACT_RATIO and
                            np.mean(resulted[final]) > CONTACT_RATIO and all(clearance[final] > 0.001)),
            "first_contact_s": float(time[first[0]]) if len(first) else None,
            "vx_at_first_contact_mps": float(raw["com_vel"][first[0], 0]) if len(first) else None,
            "first_lift_s": float(time[lift[0]]) if len(lift) else None,
            "end_load_bottom_m": float(clearance[-1]),
            "peak_contact_force_N": float(np.max(np.linalg.norm(raw["contact_force"], axis=1))),
            "max_penetration_mm": -1000 * float(np.nanmin(distance)) if np.isfinite(distance).any() else 0.0,
            "normal_jumps": len(raw["single_contact_normal_jumps"]),
        })
    return result


def reference_metrics(plan, initial):
    fields = ("pos", "vel", "acc")
    peak = {f"peak_com_{key}": float(np.max(np.linalg.norm(plan[f"com_{key}"], axis=1))) for key in fields[1:]}
    delta = {f"initial_delta_{key}": float(np.linalg.norm(plan[f"com_{key}"][0] - initial.quad[i]))
             for i, key in enumerate(fields)}
    return {
        **peak, **delta,
        "initial_delta_vx_mps": float(plan["com_vel"][0, 0] - initial.quad[1][0]),
        "initial_delta_ax_mps2": float(plan["com_acc"][0, 0] - initial.quad[2][0]),
        "initial_delta_beta_deg": float(np.rad2deg(plan["beta"][0] - initial.beta)),
        "initial_delta_beta_rate_rad_s": float(plan["beta_rate"][0] - initial.beta_rate),
        "initial_jerk_x": float(plan["tip_jerk"][0, 0]), "initial_snap_x": float(plan["tip_snap"][0, 0]),
        "peak_rod_angle_deg": float(np.rad2deg(np.max(abs(plan["beta"])))),
        "min_ref_tension_mN": 1000 * float(min(plan["tension"])),
        "peak_thrust_N": float(max(plan["thrust"])),
        "residual_rms_mN": 1000 * rms(plan["dynamic_residual"]),
        "residual_peak_mN": 1000 * float(max(plan["dynamic_residual"])),
        "last_reference_sample_s": float(plan["time"][-1]),
    }


def save_csv(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def run(output, phase1, phase21):
    output.mkdir(parents=True, exist_ok=False)
    contact_protocol = json.loads((phase21 / "protocol.json").read_text())
    assert contact_protocol["mujoco"] == mujoco.__version__ == "2.1.5"
    assert contact_protocol["selected_tau_ms"] == 1000 * TAU
    assert contact_protocol["control_dt_s"] == CONTROL_DT
    baseline = contact_protocol["baseline_observed_parameters"]
    original = load_scene()
    gravity = -original.opt.gravity[2]
    mass = original.body_mass[object_id(original, "body", "drone")]
    max_thrust = original.actuator_ctrlrange[0, 1]
    geometry = HookGeometry.measure(original)
    d = mujoco.MjData(original)
    mujoco.mj_forward(original, d)
    target = TargetDisk.measure(original, d)
    short, short_sim = setup_initial(original, target, geometry, long_approach=False)
    long, long_sim = setup_initial(original, target, geometry, long_approach=True)
    reference_rows, accuracy_rows, tracking_rows = [], [], []
    grid = None
    tested = []

    def save(key, data):
        np.savez_compressed(output / f"{key}.npz", **data)

    def reference(key, plan, derivatives, initial, analytic=True):
        if analytic:
            decorate_reference(plan, derivatives, geometry, gravity)
        reasons = limits(plan, max_thrust, derivatives.shape[1])
        stats = {"case": key, "feasible": not reasons, "issue": " | ".join(reasons)}
        if analytic:
            stats.update(reference_metrics(plan, initial))
            accuracy_rows.append({"case": key, "source": "reference", **acceleration_metrics(plan)})
        else:
            stats.update({"last_reference_sample_s": float(plan["time"][-1]),
                          "solver_stop_time_s": float(plan["solver_stop_time"]), "solver_message": str(plan["failure"]),
                          "peak_com_acc": float(np.max(np.linalg.norm(plan["com_acc"], axis=1))),
                          "peak_rod_angle_deg": float(np.rad2deg(max(abs(plan["beta"])))),
                          "peak_thrust_N": float(max(plan["thrust"]))})
        reference_rows.append(stats)
        save(f"reference_{key}", plan)
        print(stats, flush=True)
        return not reasons

    def simulate(key, plan, sim, step=STEP, collisions=False):
        if collisions:
            model = pair_model(step, original, baseline, tau=TAU)
            plan = append_lift(plan, CONTROL_DT, LIFT_TIME, LIFT_DX, LIFT_DZ)
            save(f"command_{key}", plan)
        else:
            model = load_scene(collisions=False, timestep=step)
        raw = rollout(model, geometry, sim, plan, collisions, expected_tau=baseline)
        summary = {"case": key, "contact": collisions, "dt_ms": 1000 * step,
                   **tracking_metrics(raw, plan, target, collisions)}
        tracking_rows.append(summary)
        if not collisions:
            accuracy_rows.append({"case": key, "source": "rigid_tracking", **acceleration_metrics(raw)})
        save(f"simulation_{key}", raw)
        print(summary, flush=True)
        return summary

    for case, method in (("center", "HT-Center"), ("region", "HT-Region")):
        old = read_npz(phase1 / f"reference_{method}.npz")
        archive = read_npz(phase1 / ("B_HT-Center_1ms.npz" if case == "center" else "C_HT-Region_0.5ms.npz"))
        np.testing.assert_array_equal(archive["qpos"][0], short_sim["qpos"])
        np.testing.assert_array_equal(archive["qvel"][0], short_sim["qvel"])
        grid = old["time"]
        n = len(grid)
        h = np.stack([old[f"tip_{key}"] for key in ("pos", "vel", "acc")])
        derivatives = tip_quintic(grid, h[:, 0], h[:, -1])
        np.testing.assert_allclose(derivatives[:3], h, atol=1e-11, rtol=0)
        ode = {key: values[:n].copy() if key.startswith("com_") else values.copy()
               for key, values in old.items()}
        approx = reconstruct_approx(geometry, grid, derivatives, gravity, mass)
        for name, plan in (("ODE", ode), ("Approx", approx)):
            key = f"short_{case}_{name}"
            feasible = reference(key, plan, derivatives, short)
            stats = simulate(key, plan, short_sim)
            if name == "Approx":
                tested.append(feasible and stats["numeric_warnings"] == 0 and
                              stats["tip_rms_mm"] < 1000 * target.radius and stats["min_axial_tension_mN"] > 0)
    gate = all(tested)
    chosen, overall, fine = None, None, None
    if gate:
        duration = round((2 * DISTANCE / SPEED) / CONTROL_DT) * CONTROL_DT
        grid = reference_grid(duration, CONTROL_DT)
        endpoints = target.candidates(long.tip[0], np.array([1.0, 0.0, 0.0]))
        approximations = {}
        for candidate, point in zip(("center", "lower", "upper"), endpoints):
            tip = tip_quintic(grid, long.tip, np.stack((point, [SPEED, 0, 0], np.zeros(3))))
            try:
                ode = reconstruct(geometry, long, grid, tip[:3], gravity, mass)
            except ValueError:
                ode = failed_ode_trace(geometry, long, grid, tip, gravity, mass)
            if reference(f"long_{candidate}_ODE", ode, tip, long, analytic="failure" not in ode):
                simulate(f"long_{candidate}_ODE", ode, long_sim)
            approx = reconstruct_approx(geometry, grid, tip, gravity, mass)
            if reference(f"long_{candidate}_Approx", approx, tip, long):
                approximations[candidate] = approx
                simulate(f"long_{candidate}_Approx", approx, long_sim)
        overall = min(approximations, key=lambda k: approximations[k]["score"], default=None)
        # The centered method is the control. Test the best distinct, feasible offset as well.
        chosen = min((k for k in approximations if k != "center"),
                     key=lambda k: approximations[k]["score"], default=None)
        successes = []
        for candidate in ("center", chosen):
            if candidate is not None and candidate in approximations:
                key = f"dynamic_{candidate}_0.5ms"
                if simulate(key, approximations[candidate], long_sim, collisions=True)["success"]:
                    successes.append(candidate)
        if successes:
            fine = chosen if chosen in successes else successes[0]
            simulate(f"dynamic_{fine}_0.25ms", approximations[fine], long_sim, FINE_STEP, collisions=True)

    save_csv(output / "reconstruction.csv", reference_rows)
    save_csv(output / "acceleration_validation.csv", accuracy_rows)
    save_csv(output / "tracking.csv", tracking_rows)
    save("initial_short", short_sim)
    save("initial_long", long_sim)
    source_files = [REVISED_SCENE, phase21 / "protocol.json",
                    phase1 / "reference_HT-Center.npz", phase1 / "reference_HT-Region.npz",
                    ASSETS.parent / "ctrl/GeomControl.py", ASSETS.parent / "ctrl/RobustGeomControl.py"]
    payload_mass = original.body_subtreemass[object_id(original, "body", "load1")]
    protocol = {
        "mujoco": mujoco.__version__, "control_dt_s": CONTROL_DT, "dynamic_solref": [TAU, baseline["solref"][1]],
        "short_tp_s": 0.4, "long_tp_s": float(grid[-1]) if gate else None,
        "long_initial_beta_deg": float(np.rad2deg(long.beta)), "long_distance_m": DISTANCE,
        "payload_mass_kg": float(payload_mass), "target_center": target.center.tolist(),
        "target_radius": target.radius, "target_normal_tolerance": target.normal_tolerance,
        "short_gate_passed": gate, "candidate_minimum_including_center": overall,
        "selected_distinct_region_candidate": chosen, "timestep_recheck": fine,
        "frozen_source_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in source_files},
    }
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase1", type=Path, default=PHASE1)
    parser.add_argument("--phase21", type=Path, default=PHASE21)
    args = parser.parse_args()
    run(args.output, args.phase1, args.phase21)


if __name__ == "__main__":
    main()
