"""Compare COM, quintic HT-PVA and septic HT-PVAJS using the frozen Phase 2.2 pickup."""
import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from quadcopter_hook_onedof.planning.hook_tip_continuous import HermiteSegment
from quadcopter_hook_onedof.planning.phase1_geometry import (
    ASSETS, REVISED_SCENE, HookGeometry, TargetDisk, load_scene, object_id, tip_velocity,
)
from quadcopter_hook_onedof.planning.phase1_trajectory import append_lift, reference_grid
from quadcopter_hook_onedof.planning.phase22_approx import reconstruct_approx
from quadcopter_hook_onedof.planning.phase23_boundary import (
    com_higher_derivatives, polynomial_derivatives, rest_to_terminal_tip,
)
from quadcopter_hook_onedof.tests.run_phase1_revision import (
    CONTACT_RATIO, CONTROL_DT, LIFT_DX, LIFT_DZ, LIFT_TIME, SPEED,
)
from quadcopter_hook_onedof.tests.run_phase21_contact import PHASE1, pair_model, read_npz
from quadcopter_hook_onedof.tests.run_phase22_approx import (
    DISTANCE, FINE_STEP, PHASE21, STEP, TAU, measured_hook, rms, rollout, save_csv, setup_initial,
)


PHASE22 = PHASE1.with_name("phase22_approx_20261206")
TP = 2.67
METHODS = ("COM", "HT-PVA", "HT-PVAJS")


def norm(values):
    return np.linalg.norm(values, axis=-1)


def reference_plans(model, initial, geometry, target, *,
                    duration=TP, terminal_ax=0.0, methods=METHODS):
    """Return identical 10 ms command grids and denser analytic diagnostics."""
    t = reference_grid(duration, CONTROL_DT)
    td = reference_grid(duration, STEP)
    gravity = -model.opt.gravity[2]
    mass = model.body_mass[object_id(model, "body", "drone")]
    terminal_velocity = np.array([SPEED, 0.0, 0.0])
    final_tip = np.stack((target.center, terminal_velocity, [terminal_ax, 0.0, 0.0]))
    # Use the actual natural-hang offset for the COM static alignment.
    rest_arm = initial.tip[0] - initial.quad[0]
    final_com = final_tip.copy()
    final_com[0] -= rest_arm
    com_segment = HermiteSegment("COM", duration, np.asarray(initial.quad), final_com)
    ht_segment = HermiteSegment("HT-PVA", duration, np.asarray(initial.tip), final_tip)
    septic = rest_to_terminal_tip(duration, initial.tip[0], final_tip)
    assert septic.c.shape == (8, 1, 3)

    def evaluate(nodes):
        plans = {}
        if "COM" in methods:
            com = com_segment.evaluate(nodes, order=4)
            com_plan = {f"com_{key}": values
                        for key, values in zip(("pos", "vel", "acc", "jerk", "snap"), com)}
            look = com[2] - model.opt.gravity
            com_plan.update(time=nodes, thrust=mass * norm(look),
                            pitch=np.arctan2(look[:, 0], look[:, 2]))
            plans["COM"] = com_plan
        for method, evaluate_tip in (("HT-PVA", ht_segment.evaluate),
                                     ("HT-PVAJS", septic)):
            if method not in methods:
                continue
            if method == "HT-PVA":
                derivatives = evaluate_tip(nodes, order=6)
            else:
                derivatives = polynomial_derivatives(evaluate_tip, nodes)
            reconstructed = reconstruct_approx(geometry, nodes, derivatives[:5], gravity, mass)
            q = com_higher_derivatives(geometry, derivatives, gravity)
            for i, key in enumerate(("pos", "vel", "acc")):
                np.testing.assert_allclose(q[i], reconstructed[f"com_{key}"], atol=1e-11, rtol=0)
            reconstructed.update(com_jerk=q[3], com_snap=q[4], tip_all_derivatives=derivatives)
            plans[method] = reconstructed
        return plans

    commands, dense = evaluate(t), evaluate(td)
    if "HT-PVAJS" in methods:
        p = dense["HT-PVAJS"]
        np.testing.assert_allclose(p["tip_all_derivatives"][:5, 0],
                                   np.vstack((initial.tip[0], np.zeros((4, 3)))), atol=1e-12, rtol=0)
        np.testing.assert_allclose(p["tip_all_derivatives"][:3, -1], final_tip, atol=1e-11, rtol=0)
        for key in ("com_vel", "com_acc", "beta_rate", "beta_acc"):
            np.testing.assert_allclose(p[key][0], 0, atol=1e-12, rtol=0)
    return commands, dense, rest_arm


def reference_metrics(plan, initial, actual_hook, method, thrust_limit):
    maximum_thrust = float(max(plan["thrust"]))
    row = {
        "method": method, "initial_com_error_mm": 1000 * float(norm(plan["com_pos"][0] - initial.quad[0])),
        "initial_com_dx_mm": 1000 * (plan["com_pos"][0, 0] - initial.quad[0][0]),
        "initial_com_dz_mm": 1000 * (plan["com_pos"][0, 2] - initial.quad[0][2]),
        "initial_com_vx_mps": plan["com_vel"][0, 0],
        "initial_com_speed_error_mps": float(norm(plan["com_vel"][0] - initial.quad[1])),
        "initial_com_acc_error_mps2": float(norm(plan["com_acc"][0] - initial.quad[2])),
        "initial_com_ax_mps2": plan["com_acc"][0, 0],
        "initial_com_az_mps2": plan["com_acc"][0, 2],
        "peak_com_speed_mps": float(max(norm(plan["com_vel"]))),
        "peak_com_acc_mps2": float(max(norm(plan["com_acc"]))),
        "peak_com_jerk_mps3": float(max(norm(plan["com_jerk"]))),
        "peak_com_snap_mps4": float(max(norm(plan["com_snap"]))),
        "peak_thrust_N": maximum_thrust,
        "peak_pitch_deg": float(max(abs(np.rad2deg(plan["pitch"])))),
        "terminal_com_vx_mps": plan["com_vel"][-1, 0],
        "feasible": bool(maximum_thrust <= thrust_limit and max(abs(plan["pitch"])) < np.pi / 2),
    }
    if "beta" in plan:
        row.update(
            initial_beta_deg=float(np.rad2deg(plan["beta"][0])),
            initial_beta_error_deg=float(np.rad2deg(plan["beta"][0] - initial.beta)),
            initial_beta_rate_rad_s=plan["beta_rate"][0],
            initial_beta_acc_rad_s2=plan["beta_acc"][0],
            initial_beta_rate_error_rad_s=plan["beta_rate"][0] - actual_hook["beta_rate"],
            initial_beta_acc_error_rad_s2=plan["beta_acc"][0] - actual_hook["beta_acc"],
            peak_rod_angle_deg=float(max(abs(np.rad2deg(plan["beta"])))),
            peak_rod_rate_rad_s=float(max(abs(plan["beta_rate"]))),
            terminal_rod_rate_rad_s=plan["beta_rate"][-1],
            terminal_rod_acc_rad_s2=plan["beta_acc"][-1],
            peak_tip_acc_mps2=float(max(norm(plan["tip_acc"]))),
            peak_tip_jerk_mps3=float(max(norm(plan["tip_jerk"]))),
            peak_tip_snap_mps4=float(max(norm(plan["tip_snap"]))),
            min_ref_tension_mN=1000 * float(min(plan["tension"])),
            max_taut_residual_mN=1000 * float(max(plan["dynamic_residual"])),
        )
        row["feasible"] &= bool(min(plan["tension"]) > 0 and max(abs(plan["beta"])) < np.pi / 2)
    return row


def plane_crossing(raw):
    """Interpolate the first forward zero of the measured signed plane distance."""
    d = raw["disk_relative_tip"][:, 0]
    before = np.flatnonzero((d[:-1] < 0) & (d[1:] >= 0))
    if not len(before):
        return None
    i = int(before[0])
    weight = -d[i] / (d[i + 1] - d[i])

    def interpolate(key):
        values = raw[key]
        return (1 - weight) * values[i] + weight * values[i + 1]

    return {
        "time": float(interpolate("time")), "left_time": float(raw["time"][i]),
        "right_time": float(raw["time"][i + 1]), "fraction": float(weight),
        "position": interpolate("tip"), "velocity": interpolate("tip_vel"),
        "disk_relative": interpolate("disk_relative_tip"),
        "target_center": interpolate("target_center"),
    }


def sample_error(raw, reference, time_mask, observed, expected):
    time = raw["time"][time_mask]
    predicted = np.column_stack([np.interp(time, reference["time"], c)
                                for c in reference[expected][:len(reference["time"])].T])
    return 1000 * norm(raw[observed][time_mask] - predicted)


def tracking_metrics(raw, reference, method, dt):
    t = raw["time"]
    use = t <= TP + 1e-12
    at = int(np.argmin(abs(t - TP)))
    normal, y, z = raw["disk_relative_tip"][at] * 1000
    q_error = sample_error(raw, reference, use, "com", "com_pos")
    row = {
        "method": method, "step_ms": 1000 * dt, "com_rms_mm": rms(q_error),
        "com_peak_mm": float(max(q_error)), "min_axial_mN": 1000 * float(min(raw["tension"][use])),
        "max_axial_mN": 1000 * float(max(raw["tension"][use])),
        "max_actual_rod_deg": float(max(abs(np.rad2deg(raw["beta"][use])))),
        "terminal_tip_world_x_m": raw["tip"][at, 0], "terminal_tip_world_z_m": raw["tip"][at, 2],
        "terminal_normal_mm": normal, "terminal_disk_y_mm": y, "terminal_disk_z_mm": z,
        "terminal_radial_mm": float(np.hypot(y, z)), "warnings": int(sum(raw["warnings"])),
    }
    if "tip_pos" in reference:
        h_error = sample_error(raw, reference, use, "tip", "tip_pos")
        beta_delta = np.rad2deg(raw["beta"][use] - np.interp(
            t[use], reference["time"], reference["beta"]))
        row.update(tip_rms_mm=rms(h_error), tip_peak_mm=float(max(h_error)),
                   beta_rms_deg=rms(beta_delta), beta_peak_deg=float(max(abs(beta_delta))))
    cross = plane_crossing(raw)
    if cross is not None:
        y_c, z_c = 1000 * cross["disk_relative"][1:]
        px, py, pz = cross["position"]
        vx, vy, vz = cross["velocity"]
        row.update(
            crossing_s=cross["time"], crossing_minus_tp_ms=1000 * (cross["time"] - TP),
            crossing_left_s=cross["left_time"], crossing_right_s=cross["right_time"],
            crossing_fraction=cross["fraction"], crossing_y_mm=y_c, crossing_z_mm=z_c,
            crossing_radial_mm=float(np.hypot(y_c, z_c)), crossing_world_x_m=px,
            crossing_world_y_m=py, crossing_world_z_m=pz, crossing_tip_vx_mps=vx,
            crossing_tip_vy_mps=vy, crossing_tip_vz_mps=vz, crossing_tip_speed_mps=float(norm(cross["velocity"])),
        )
    return row


def grasp_metrics(model, raw, method):
    time = raw["time"]
    contact = raw["hook_contact"]
    clearance = raw["load_ground_clearance"]
    after = (time >= TP - 1e-12) & (time < TP + 2 - 1e-12)
    final = time >= time[-1] - 0.5 - 1e-12
    first = np.flatnonzero(contact)
    lift = np.flatnonzero(clearance > 0.001)
    gap = raw["contact_distance"]
    result = {
        "method": method, "step_ms": 1000 * model.opt.timestep,
        "success": bool(np.mean(contact[after]) >= CONTACT_RATIO and
                        np.mean(contact[final]) > CONTACT_RATIO and min(clearance[final]) > 0.001),
        "hook_contact_ratio_2s": float(np.mean(contact[after])),
        "hook_contact_ratio_final": float(np.mean(contact[final])),
        "first_lift_s": float(time[lift[0]]) if len(lift) else None,
        "end_load_com_z_m": float(raw["load_com"][-1, 2]),
        "end_load_bottom_m": float(clearance[-1]), "max_load_bottom_m": float(max(clearance)),
        "peak_contact_force_N": float(max(norm(raw["contact_force"]))),
        "max_penetration_mm": 1000 * max(0, -float(np.nanmin(gap))) if np.isfinite(gap).any() else 0,
        "warnings": int(sum(raw["warnings"])),
    }
    if len(first):
        i = first[0]
        data = mujoco.MjData(model)
        data.qpos[:], data.qvel[:] = raw["qpos"][i], raw["qvel"][i]
        mujoco.mj_forward(model, data)
        vx = tip_velocity(model, data, object_id(model, "site", "hook0_tip"))[0]
        result.update(first_hook_contact_s=float(time[i]), contact_com_vx_mps=float(raw["com_vel"][i, 0]),
                      contact_tip_vx_mps=float(vx),
                      peak_post_alpha_deg=float(max(abs(np.rad2deg(raw["alpha"][i:])))))
    return result


def run(output, phase22, phase21):
    output.mkdir(parents=True, exist_ok=False)
    previous = json.loads((phase22 / "protocol.json").read_text())
    contacts = json.loads((phase21 / "protocol.json").read_text())
    assert mujoco.__version__ == previous["mujoco"] == contacts["mujoco"] == "2.1.5"
    assert previous["control_dt_s"] == contacts["control_dt_s"] == CONTROL_DT
    assert previous["long_tp_s"] == TP and previous["long_distance_m"] == DISTANCE
    assert previous["dynamic_solref"] == [TAU, 1] and contacts["selected_tau_ms"] == TAU * 1000
    original = load_scene()
    data = mujoco.MjData(original)
    mujoco.mj_forward(original, data)
    geometry = HookGeometry.measure(original)
    target = TargetDisk.measure(original, data)
    np.testing.assert_array_equal(target.center, previous["target_center"])
    assert target.radius == previous["target_radius"]
    baseline = contacts["baseline_observed_parameters"]
    initial, initial_sim = setup_initial(original, target, geometry, long_approach=True)
    archived_initial = read_npz(phase22 / "initial_long.npz")
    for key in initial_sim:
        np.testing.assert_array_equal(initial_sim[key], archived_initial[key])
    data.qpos[:], data.qvel[:], data.ctrl[:] = (initial_sim[key] for key in ("qpos", "qvel", "control"))
    mujoco.mj_forward(original, data)
    site_ids = [object_id(original, "site", name)
                for name in ("hook_joint_center", "rod_end", "hook0_tip", "capture_center")]
    body_ids = [object_id(original, "body", name) for name in ("rod", "hook1")]
    actual_hook = measured_hook(original, data, site_ids, body_ids, geometry)
    commands, dense, rest_arm = reference_plans(original, initial, geometry, target)
    archived = read_npz(phase22 / "reference_long_center_Approx.npz")
    for key in ("time", "tip_pos", "tip_vel", "tip_acc", "com_pos", "com_vel", "com_acc", "beta"):
        np.testing.assert_array_equal(commands["HT-PVA"][key], archived[key])

    def save(name, values):
        np.savez_compressed(output / f"{name}.npz", **values)

    rows_ref, rows_tracking, rows_grasp = [], [], []
    full = {}
    for method in METHODS:
        plan = commands[method]
        full[method] = append_lift(plan, CONTROL_DT, LIFT_TIME, LIFT_DX, LIFT_DZ)
        stats = reference_metrics(dense[method], initial, actual_hook, method, original.actuator_ctrlrange[0, 1])
        rows_ref.append(stats)
        save(f"reference_{method}", dense[method])
        save(f"command_{method}", full[method])
        model = load_scene(collisions=False, timestep=STEP)
        raw = rollout(model, geometry, initial_sim, full[method], False)
        row = tracking_metrics(raw, plan, method, STEP)
        rows_tracking.append(row)
        save(f"tracking_{method}", raw)
        print(stats, row, flush=True)

    added = rows_tracking[-1]
    gate = bool(rows_ref[-1]["feasible"] and added["warnings"] == 0 and
                added["min_axial_mN"] > 0 and added["crossing_s"] is not None)

    def pickup(method, dt):
        model = pair_model(dt, original, baseline, tau=TAU)
        raw = rollout(model, geometry, initial_sim, full[method], True, expected_tau=baseline)
        row = grasp_metrics(model, raw, method)
        rows_grasp.append(row)
        save(f"grasp_{method}_{1000 * dt:g}ms", raw)
        print(row, flush=True)
        return row

    if gate:
        for method in METHODS:
            pickup(method, STEP)
        if rows_grasp[-1]["success"]:
            pickup("HT-PVAJS", FINE_STEP)
    save("initial", {**initial_sim, "quad_pva": np.asarray(initial.quad),
                     "tip_pva": np.asarray(initial.tip), **actual_hook})
    save_csv(output / "reference_summary.csv", rows_ref)
    save_csv(output / "tracking_summary.csv", rows_tracking)
    if rows_grasp:
        save_csv(output / "grasp_summary.csv", rows_grasp)
    paths = {"scene": REVISED_SCENE, "phase22_protocol": phase22 / "protocol.json",
             "phase21_protocol": phase21 / "protocol.json", "phase22_initial": phase22 / "initial_long.npz",
             "phase22_center_reference": phase22 / "reference_long_center_Approx.npz",
             "base_controller": ASSETS.parent / "ctrl/GeomControl.py",
             "robust_controller": ASSETS.parent / "ctrl/RobustGeomControl.py",
             "approx_reconstruction": ASSETS.parent / "planning/phase22_approx.py"}
    protocol = {
        "mujoco": mujoco.__version__, "tp_s": TP, "approach_distance_m": DISTANCE,
        "control_dt_s": CONTROL_DT, "solref": [TAU, 1],
        "target_center": target.center.tolist(), "target_normal": target.normal.tolist(),
        "target_basis": target.basis.tolist(), "target_radius": target.radius,
        "target_normal_tolerance": target.normal_tolerance, "initial_beta_rad": initial.beta,
        "static_com_alignment_arm": rest_arm.tolist(), "nominal_terminal_speed_mps": SPEED,
        "tracking_gate_passed": gate, "fine_recheck_ran": len(rows_grasp) > len(METHODS),
        "frozen_sha256": {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in paths.items()},
    }
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase22", type=Path, default=PHASE22)
    parser.add_argument("--phase21", type=Path, default=PHASE21)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.output, args.phase22, args.phase21)


if __name__ == "__main__":
    main()
