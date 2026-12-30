"""Deterministic Phase 2.4 approach-distance and terminal-acceleration comparison."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from quadcopter_hook_onedof.planning.hook_tip_continuous import HermiteSegment
from quadcopter_hook_onedof.planning.phase1_geometry import (
    ASSETS, REVISED_SCENE, HookGeometry, TargetDisk, load_scene, object_id,
)
from quadcopter_hook_onedof.planning.phase1_trajectory import append_lift, reference_grid
from quadcopter_hook_onedof.tests.run_phase1_revision import (
    CONTACT_RATIO, CONTROL_DT, LIFT_DX, LIFT_DZ, LIFT_TIME, SPEED,
)
from quadcopter_hook_onedof.tests.run_phase21_contact import PHASE1, pair_model, read_npz
from quadcopter_hook_onedof.tests.run_phase22_approx import (
    FINE_STEP, PHASE21, STEP, TAU, rms, rollout, save_csv, setup_initial,
)
from quadcopter_hook_onedof.tests.run_phase23_boundary import (
    METHODS, norm, plane_crossing, reference_plans, sample_error,
)


PHASE23 = PHASE1.with_name("phase23_boundary_20261206")
DISTANCES = (2.0, 1.5, 1.0, 0.75)
TERMINAL_ACCELERATIONS = (0.0, 1.0, 2.0)
TRANSITION = 0.15
NEAR_PLANE = 0.05
ALLOW_NEGATIVE_ROUNDOFF = 1e-8


def case_id(distance, terminal_ax, method):
    return f"d{distance:.2f}_a{terminal_ax:g}_{method}"


def moved_initial(model, target, nominal, nominal_sim, distance):
    """Translate the carrier along +x, preserving trim and the grounded payload."""
    shift = (DISTANCES[0] - distance) * np.array([1.0, 0.0, 0.0])
    initial = replace(nominal, quad=(nominal.quad[0] + shift, *nominal.quad[1:]),
                      tip=(nominal.tip[0] + shift, *nominal.tip[1:]))
    state = {name: values.copy() for name, values in nominal_sim.items()}
    free = model.jnt_qposadr[object_id(model, "joint", "drone_free")]
    state["qpos"][free:free + 3] += shift
    data = mujoco.MjData(model)
    data.qpos[:] = state["qpos"]
    data.qvel[:] = state["qvel"]
    data.ctrl[:] = state["control"]
    mujoco.mj_forward(model, data)
    h = object_id(model, "site", "hook0_tip")
    p = object_id(model, "site", "capture_center")
    measured = target.normal @ (data.site_xpos[p] - data.site_xpos[h])
    np.testing.assert_allclose(measured, distance, atol=1e-13, rtol=0)
    np.testing.assert_allclose(data.site_xpos[h], initial.tip[0], atol=1e-13, rtol=0)
    np.testing.assert_array_equal(data.site_xpos[p], target.center)
    return initial, state


def thrust_and_pitch_torque(model, pva_jerk_snap):
    """Nominal planar feedforward requirements from the reference derivatives."""
    model_id = object_id(model, "body", "drone")
    acceleration, jerk, snap = pva_jerk_snap[2:]
    force_direction = acceleration - model.opt.gravity
    x, z = force_direction[:, 0], force_direction[:, 2]
    squared = np.sum(force_direction ** 2, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = (z * jerk[:, 0] - x * jerk[:, 2]) / squared
        rate_dot = (z * snap[:, 0] - x * snap[:, 2] -
                    2 * np.sum(force_direction * jerk, axis=1) * rate) / squared
    pitch = np.arctan2(x, z)
    thrust = model.body_mass[model_id] * np.sqrt(squared)
    # Nominal inertia torque. The simulator still uses the existing full controller.
    torque = np.abs(model.body_inertia[model_id, 1] * rate_dot)
    return thrust, pitch, torque


def reference_screen(model, plan, sampled, full, metadata):
    keys = ("pos", "vel", "acc", "jerk", "snap")
    approach = np.stack([plan[f"com_{k}"] for k in keys])
    initial = np.stack([sampled[f"com_{k}"][-1] for k in keys[:3]])
    final = np.stack((initial[0] + [LIFT_DX, 0, LIFT_DZ], np.zeros(3), np.zeros(3)))
    lift = HermiteSegment("lift", LIFT_TIME, initial, final)
    continuation = lift.evaluate(reference_grid(LIFT_TIME, STEP), order=4)
    np.testing.assert_allclose(continuation[:3, 0], approach[:3, -1], atol=1e-11, rtol=0)
    lift_sampled = lift.evaluate(reference_grid(LIFT_TIME, CONTROL_DT), order=2)
    for i, key in enumerate(keys[:3]):
        np.testing.assert_allclose(lift_sampled[i, 1:], full[f"com_{key}"][len(sampled["time"]):],
                                   atol=1e-11, rtol=0)
    thrust, pitch, torque = thrust_and_pitch_torque(model, approach)
    lift_thrust, lift_pitch, lift_torque = thrust_and_pitch_torque(model, continuation)
    plan.update(nominal_pitch_torque=torque, lift_time=plan["time"][-1] + reference_grid(LIFT_TIME, STEP),
                lift_com_derivatives=continuation, lift_nominal_thrust=lift_thrust,
                lift_nominal_pitch_torque=lift_torque, lift_nominal_pitch=lift_pitch)
    all_thrust, all_pitch, all_torque = [np.r_[a, b] for a, b in
                                         ((thrust, lift_thrust), (pitch, lift_pitch), (torque, lift_torque))]
    reasons = []
    if not np.isfinite(np.r_[all_thrust, all_pitch, all_torque]).all():
        reasons.append("nonfinite nominal reference demand")
    if max(all_thrust) > model.actuator_ctrlrange[0, 1]:
        reasons.append("nominal thrust exceeds 20 N")
    if max(all_torque) > model.actuator_ctrlrange[2, 1]:
        reasons.append("nominal pitch torque exceeds 0.3 Nm")
    if max(abs(all_pitch)) >= np.pi / 2:
        reasons.append("thrust direction leaves the upper half-plane")
    if min(approach[1, :, 0]) < -ALLOW_NEGATIVE_ROUNDOFF:
        reasons.append("approach CoM reference reverses")
    if "beta" in plan:
        if max(abs(plan["beta"])) >= np.pi / 2:
            reasons.append("reference rod leaves the lower half-plane")
        if min(plan["tension"]) <= 0:
            reasons.append("nonpositive reconstructed axial tension")
        if min(plan["tip_vel"][:, 0]) < -ALLOW_NEGATIVE_ROUNDOFF:
            reasons.append("approach tip reference reverses")
    hinge = object_id(model, "joint", "hook_hinge")
    if "alpha" in plan and model.jnt_limited[hinge]:
        lo, hi = model.jnt_range[hinge]
        if min(plan["alpha"]) < lo or max(plan["alpha"]) > hi:
            reasons.append("reference exceeds the compiled hinge range")
    row = {
        **metadata, "feasible": not reasons, "reason": " | ".join(reasons),
        "ref_min_vx_mps": float(min(approach[1, :, 0])),
        "lift_ref_min_vx_mps": float(min(continuation[1, :, 0])),
        "terminal_ref_com_vx_mps": float(approach[1, -1, 0]),
        "terminal_ref_com_ax_mps2": float(approach[2, -1, 0]),
        "peak_ref_forward_acc_mps2": float(max(approach[2, :, 0])),
        "peak_ref_acc_mps2": float(max(norm(approach[2]))),
        "peak_ref_jerk_mps3": float(max(norm(approach[3]))),
        "peak_ref_snap_mps4": float(max(norm(approach[4]))),
        "peak_approach_thrust_N": float(max(thrust)),
        "peak_lift_thrust_N": float(max(lift_thrust)),
        "peak_approach_pitch_deg": float(max(abs(np.rad2deg(pitch)))),
        "peak_lift_pitch_deg": float(max(abs(np.rad2deg(lift_pitch)))),
        "peak_approach_pitch_torque_Nm": float(max(torque)),
        "peak_lift_pitch_torque_Nm": float(max(lift_torque)),
        "lift_join_jerk_jump_mps3": float(norm(continuation[3, 0] - approach[3, -1])),
    }
    if "beta" in plan:
        row.update(
            peak_ref_rod_deg=float(max(abs(np.rad2deg(plan["beta"])))),
            peak_ref_hinge_deg=float(max(abs(np.rad2deg(plan["alpha"])))),
            min_ref_axial_mN=float(1000 * min(plan["tension"])),
            terminal_ref_rod_rate_rad_s=float(plan["beta_rate"][-1]),
        )
    return row


def truncate(raw, end):
    count = len(raw["time"])
    keep = np.searchsorted(raw["time"], end + 1e-12, side="right")
    return {key: (value[:keep] if value.ndim and len(value) == count and
                  key not in ("geom_names", "hook_geom_ids", "payload_geom_ids", "warnings") else value)
            for key, value in raw.items()}


def tracking_metrics(raw, plan, full, metadata):
    t = raw["time"]
    tp = metadata["tp_s"]
    approach = t <= tp + 1e-12
    near = abs(raw["disk_relative_tip"][:, 0]) <= NEAR_PLANE
    actual_ax = raw["com_acc"][:, 0]
    at = int(np.argmin(abs(t - tp)))
    q_error = sample_error(raw, plan, approach, "com", "com_pos")
    row = {
        **metadata, "tracking_ran": True, "warnings": int(sum(raw["warnings"])),
        "com_rms_mm": rms(q_error), "com_peak_mm": float(max(q_error)),
        "peak_actual_forward_acc_mps2": float(max(actual_ax[approach])),
        "peak_abs_actual_ax_mps2": float(max(abs(actual_ax[approach]))),
        "peak_actual_rod_deg": float(max(abs(np.rad2deg(raw["beta"][approach])))),
        "peak_actual_hinge_deg": float(max(abs(np.rad2deg(raw["alpha"][approach])))),
        "min_actual_axial_mN": float(1000 * min(raw["tension"][approach])),
        "peak_actual_axial_mN": float(1000 * max(raw["tension"][approach])),
        "terminal_normal_mm": float(raw["disk_relative_tip"][at, 0] * 1000),
        "terminal_height_mm": float(raw["disk_relative_tip"][at, 2] * 1000),
        "terminal_actual_com_ax_mps2": float(actual_ax[at]),
        "actual_peak_command_pitch_torque_Nm": float(max(abs(raw["control"][approach, 2]))),
        "crossing_window_end_s": float(t[-1]),
    }
    if np.any(near):
        row["near_plane_peak_abs_actual_ax_mps2"] = float(max(abs(actual_ax[near])))
        row["near_plane_peak_abs_actual_rod_deg"] = float(max(abs(np.rad2deg(raw["beta"][near]))))
    if "tip_pos" in plan:
        h_error = sample_error(raw, plan, approach, "tip", "tip_pos")
        row.update(tip_rms_mm=rms(h_error), tip_peak_mm=float(max(h_error)))
    for key, signal, scale in (
        ("acc_gap", "acc_difference_norm", 1),
        ("relative_acc_gap_pct", "relative_acc_difference", 100),
        ("inferred_direction_gap_deg", "angle_e_h", 180 / np.pi),
        ("direction_e_to_actual_deg", "angle_e_rod", 180 / np.pi),
        ("direction_h_to_actual_deg", "angle_h_rod", 180 / np.pi),
    ):
        data = scale * raw[signal][approach]
        row[f"{key}_rms"] = rms(data)
        row[f"{key}_peak"] = float(max(data))
    crossing = plane_crossing(raw)
    row["crossed"] = crossing is not None
    if crossing is None:
        return row
    i = int(np.searchsorted(t, crossing["left_time"]))
    w = crossing["fraction"]

    def sample(key):
        a = raw[key]
        return (1 - w) * a[i] + w * a[i + 1]

    y, z = 1000 * crossing["disk_relative"][1:]
    tc = crossing["time"]
    row.update(
        crossing_s=tc, crossing_minus_tp_ms=1000 * (tc - tp),
        crossing_left_s=crossing["left_time"], crossing_right_s=crossing["right_time"],
        crossing_fraction=w, crossing_height_mm=z, crossing_lateral_mm=y,
        crossing_radial_mm=float(np.hypot(y, z)), crossing_tip_vx_mps=crossing["velocity"][0],
        crossing_actual_com_vx_mps=sample("com_vel")[0],
        crossing_actual_com_ax_mps2=sample("com_acc")[0],
        crossing_ref_com_ax_mps2=float(np.interp(tc, CONTROL_DT * np.arange(len(full["com_acc"])),
                                               full["com_acc"][:, 0])),
        crossing_rod_deg=float(np.rad2deg(sample("beta"))), crossing_rod_rate_rad_s=sample("beta_rate"),
        crossing_axial_mN=1000 * sample("tension"),
        crossing_acc_gap_mps2=float(norm(sample("tip_acc") - sample("end_acc"))),
        crossing_relative_acc_gap_pct=100 * float(sample("relative_acc_difference")),
        crossing_inferred_gap_deg=float(np.rad2deg(sample("angle_e_h"))),
    )
    return row


def add_tip_velocity(model, raw):
    """Evaluate the position Jacobian at each saved state with no new integration."""
    data = mujoco.MjData(model)
    site = object_id(model, "site", "hook0_tip")
    jacobian = np.zeros((3, model.nv))
    velocity = np.empty_like(raw["tip"])
    for i, (qpos, qvel) in enumerate(zip(raw["qpos"], raw["qvel"])):
        data.qpos[:] = qpos
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_jacSite(model, data, jacobian, None, site)
        velocity[i] = jacobian @ qvel
    raw["tip_vel"] = velocity


def dynamic_metrics(raw, metadata, dt):
    t = raw["time"]
    tp = metadata["tp_s"]
    contact = raw["hook_contact"]
    lift = raw["load_ground_clearance"] > 0.001
    gap = raw["contact_distance"]
    phase = (t >= tp - 1e-12) & (t < tp + 2 - 1e-12)
    final = t >= t[-1] - 0.5 - 1e-12
    contact_ratio = float(np.mean(contact[phase]))
    final_ratio = float(np.mean(contact[final]))
    success = bool(contact_ratio >= CONTACT_RATIO and final_ratio > CONTACT_RATIO and np.all(lift[final]))
    first = np.flatnonzero(contact)
    rise = np.flatnonzero(lift)
    row = {
        **metadata, "step_ms": dt * 1000, "success": success,
        "hook_contact_ratio_2s": contact_ratio, "hook_contact_ratio_final": final_ratio,
        "first_lift_s": float(t[rise[0]]) if len(rise) else None,
        "planned_task_end_s": float(t[-1]),
        "final_payload_com_m": float(raw["load_com"][-1, 2]),
        "final_payload_bottom_m": float(raw["load_ground_clearance"][-1]),
        "max_payload_bottom_m": float(max(raw["load_ground_clearance"])),
        "peak_contact_force_N": float(max(norm(raw["contact_force"]))),
        "max_penetration_mm": 1000 * max(0, -float(np.nanmin(gap))) if np.isfinite(gap).any() else 0,
        "warnings": int(sum(raw["warnings"])),
    }
    if len(first):
        i = first[0]
        row.update(first_hook_contact_s=float(t[i]), actual_com_vx_at_pickup_mps=float(raw["com_vel"][i, 0]),
                   actual_tip_vx_at_pickup_mps=float(raw["tip_vel"][i, 0]),
                   peak_post_hinge_deg=float(max(abs(np.rad2deg(raw["alpha"][i:])))))
    if success:
        carry = np.logical_and.accumulate(lift[::-1])[::-1]
        elapsed = round(0.5 / dt)
        totals = np.r_[0, np.cumsum(contact.astype(int))]
        window_ratio = (totals[elapsed + 1:] - totals[:-elapsed - 1]) / (elapsed + 1)
        starts = np.flatnonzero(carry[:-elapsed] & (window_ratio > CONTACT_RATIO))
        if len(starts):
            row["confirmed_lift_s"] = float(t[starts[0] + elapsed])
    return row


def run(output, phase23, phase21):
    previous = json.loads((phase23 / "protocol.json").read_text())
    contacts = json.loads((phase21 / "protocol.json").read_text())
    assert mujoco.__version__ == previous["mujoco"] == contacts["mujoco"] == "2.1.5"
    assert previous["solref"] == [TAU, 1] and previous["control_dt_s"] == CONTROL_DT
    baseline = contacts["baseline_observed_parameters"]
    model = load_scene()
    state = mujoco.MjData(model)
    mujoco.mj_forward(model, state)
    target = TargetDisk.measure(model, state)
    np.testing.assert_array_equal(target.center, previous["target_center"])
    assert target.radius == previous["target_radius"]
    geometry = HookGeometry.measure(model)
    nominal, nominal_sim = setup_initial(model, target, geometry, long_approach=True)
    archived_initial = read_npz(phase23 / "initial.npz")
    for field in nominal_sim:
        np.testing.assert_array_equal(nominal_sim[field], archived_initial[field])
    output.mkdir(parents=True, exist_ok=False)
    for subdirectory in ("reference", "command", "tracking", "dynamic", "initial"):
        (output / subdirectory).mkdir()
    no_collision_model = load_scene(collisions=False, timestep=STEP)
    reference_rows, tracking_rows, dynamic_rows = {}, {}, []
    available, initial_sim, source_rows = {}, {}, {}

    def save(directory, name, raw):
        np.savez_compressed(output / directory / f"{name}.npz", **raw)

    def no_contact(distance, acceleration, methods):
        if distance not in initial_sim:
            initial_sim[distance] = moved_initial(model, target, nominal, nominal_sim, distance)
            save("initial", f"d{distance:.2f}", initial_sim[distance][1])
        initial, sim = initial_sim[distance]
        tp = round((2 * distance / SPEED) / CONTROL_DT) * CONTROL_DT
        commands, dense, _ = reference_plans(
            model, initial, geometry, target, duration=tp, terminal_ax=acceleration, methods=methods
        )
        for method in methods:
            key = case_id(distance, acceleration, method)
            sampled, plan = commands[method], dense[method]
            full = append_lift(sampled, CONTROL_DT, LIFT_TIME, LIFT_DX, LIFT_DZ)
            meta = {"case": key, "method": method, "distance_m": distance,
                    "terminal_ax_mps2": acceleration, "tp_s": tp}
            screening = reference_screen(model, plan, sampled, full, meta)
            reference_rows[key] = screening
            save("reference", key, plan)
            save("command", key, full)
            if not screening["feasible"]:
                tracking_rows[key] = {**meta, "tracking_ran": False, "reason": screening["reason"]}
                print(f"{key}: not flown ({screening['reason']})", flush=True)
                continue
            last = tp + TRANSITION
            if distance == 2.0:
                old = read_npz(phase23 / f"command_{method}.npz")
                for field in ("time", "com_pos", "com_vel", "com_acc"):
                    np.testing.assert_array_equal(full[field], old[field])
                path = phase23 / f"tracking_{method}.npz"
                raw = truncate(read_npz(path), last)
                source_rows[f"tracking/{key}"] = path.name
            else:
                count = round(last / CONTROL_DT) + 1
                clipped = {**full, **{f"com_{f}": full[f"com_{f}"][:count] for f in ("pos", "vel", "acc")}}
                raw = rollout(no_collision_model, geometry, sim, clipped, False)
            row = tracking_metrics(raw, sampled, full, meta)
            tracking_rows[key] = row
            available[key] = (full, meta, sim)
            save("tracking", key, raw)
            display = {k: row[k] for k in ("peak_actual_forward_acc_mps2", "peak_actual_rod_deg", "crossed")}
            if row["crossed"]:
                display["crossing_radial_mm"] = row["crossing_radial_mm"]
            print(f"{key}: {display}", flush=True)

    for distance in DISTANCES:
        no_contact(distance, 0.0, METHODS)
    shortest_gate = all(
        tracking_rows.get(case_id(0.75, 0, method), {}).get("crossed", False) and
        tracking_rows[case_id(0.75, 0, method)]["crossing_radial_mm"] <= 1000 * target.radius and
        tracking_rows[case_id(0.75, 0, method)]["warnings"] == 0 and
        tracking_rows[case_id(0.75, 0, method)]["min_actual_axial_mN"] > 0 for method in METHODS
    )
    if shortest_gate:
        no_contact(0.50, 0.0, METHODS)

    quintic = tracking_rows[case_id(1, 0, "HT-PVA")]
    septic = tracking_rows[case_id(1, 0, "HT-PVAJS")]
    septic_in_b = (quintic.get("crossed", False) and septic.get("crossed", False) and
                   septic["crossing_radial_mm"] < quintic["crossing_radial_mm"] and
                   septic["warnings"] == 0 and septic["min_actual_axial_mN"] > 0)
    b_methods = METHODS if septic_in_b else METHODS[:2]
    for acceleration in TERMINAL_ACCELERATIONS[1:]:
        no_contact(1.0, acceleration, b_methods)
    b_acceleration = next(
        (a for a in (2.0, 1.0) if any(case_id(1, a, method) in available for method in METHODS[:2])),
        None,
    )

    def pickup(key, dt):
        plan, meta, initial = available[key]
        if meta["distance_m"] == 2.0 and dt == STEP:
            path = phase23 / f"grasp_{meta['method']}_0.5ms.npz"
            raw = read_npz(path)
            source_rows[f"dynamic/{key}_0.5ms"] = path.name
        else:
            new_model = pair_model(dt, model, baseline, tau=TAU)
            raw = rollout(new_model, geometry, initial, plan, True, expected_tau=baseline)
        add_tip_velocity(model, raw)
        row = dynamic_metrics(raw, meta, dt)
        dynamic_rows.append(row)
        save("dynamic", f"{key}_{dt * 1000:g}ms", raw)
        print(f"{key} @ {dt * 1000:g} ms: success={row['success']}, "
              f"penetration={row['max_penetration_mm']:.3f} mm", flush=True)
        return row

    dynamic_groups = [(d, 0.0, METHODS) for d in (2.0, 1.0, 0.75)]
    if b_acceleration is not None:
        dynamic_groups.append((1.0, b_acceleration, b_methods))
    dynamic_baseline = {}
    for distance, acceleration, methods in dynamic_groups:
        for method in methods:
            key = case_id(distance, acceleration, method)
            if key in available:
                dynamic_baseline[key] = pickup(key, STEP)
            else:
                dynamic_rows.append({**{k: reference_rows[key][k] for k in
                                      ("case", "method", "distance_m", "terminal_ax_mps2", "tp_s")},
                                     "step_ms": 1000 * STEP, "reason": reference_rows[key]["reason"]})

    # Prefer the shortest prescribed group with both primary methods available.
    matched_groups = [(d, a) for d, a in ((0.75, 0.0), (1.0, b_acceleration), (1.0, 0.0), (2.0, 0.0))
                      if a is not None and all(case_id(d, a, m) in dynamic_baseline for m in METHODS[:2])]
    # A contrasting success/failure is the strongest numerical check if present.
    def contrasting(group):
        d, a = group
        return (dynamic_baseline[case_id(d, a, "COM")]["success"] !=
                dynamic_baseline[case_id(d, a, "HT-PVA")]["success"])

    primary = next((g for g in matched_groups if contrasting(g)), matched_groups[0])
    matched_rechecks = [case_id(*primary, method) for method in METHODS[:2]]
    for key in matched_rechecks:
        pickup(key, FINE_STEP)
    failure_recheck = next(
        (key for key, row in dynamic_baseline.items() if not row["success"] and key not in matched_rechecks),
        None,
    )
    if failure_recheck is not None:
        pickup(failure_recheck, FINE_STEP)

    save_csv(output / "reference_summary.csv", list(reference_rows.values()))
    save_csv(output / "tracking_summary.csv", list(tracking_rows.values()))
    save_csv(output / "dynamic_summary.csv", dynamic_rows)
    hashes = {"scene": REVISED_SCENE, "phase23_protocol": phase23 / "protocol.json",
              "phase23_initial": phase23 / "initial.npz", "phase21_protocol": phase21 / "protocol.json",
              "base_controller": ASSETS.parent / "ctrl/GeomControl.py",
              "robust_controller": ASSETS.parent / "ctrl/RobustGeomControl.py",
              "approx_reconstruction": ASSETS.parent / "planning/phase22_approx.py"}
    protocol = {
        "mujoco": mujoco.__version__, "solref": [TAU, 1], "control_dt_s": CONTROL_DT,
        "payload_mass_kg": float(model.body_subtreemass[object_id(model, "body", "load1")]),
        "target_center": target.center.tolist(), "target_radius": target.radius,
        "terminal_vx_mps": SPEED, "transition_s": TRANSITION, "near_plane_half_width_m": NEAR_PLANE,
        "a_distances": [*DISTANCES, 0.5] if shortest_gate else list(DISTANCES),
        "extra_distance_gate_passed": shortest_gate, "b_methods": b_methods,
        "b_dynamic_terminal_ax_mps2": b_acceleration,
        "figure_dynamic_group": list(matched_groups[0]), "fine_recheck_group": list(primary),
        "fine_recheck_extra_failure": failure_recheck,
        "phase23_reused_files": source_rows,
        "frozen_sha256": {k: hashlib.sha256(v.read_bytes()).hexdigest() for k, v in hashes.items()},
    }
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--phase23", default=PHASE23, type=Path)
    parser.add_argument("--phase21", default=PHASE21, type=Path)
    args = parser.parse_args()
    run(args.output, args.phase23, args.phase21)


if __name__ == "__main__":
    main()
