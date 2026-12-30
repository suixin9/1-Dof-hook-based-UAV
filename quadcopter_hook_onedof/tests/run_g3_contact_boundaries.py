"""Replay G3 contacts and test fixed-duration terminal-acceleration references."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import mujoco
import numpy as np

from analyze_ht_pva_stability import reference_coefficients
from export_paper_final_grasping import read_rows, write_rows
from run_g3_disturbed_grasping import OUTPUT as DISTURBED, metrics
from run_hook_aperture_validation import (
    DYNAMIC, OUTPUT as APERTURE, TP, compile_tree, contacts, experiment_setup, open_version, save,
    tracking_metrics, reference_screen,
)
from run_paper_final_grasping import sha256, simulate
from quadcopter_hook_onedof.planning.phase1_geometry import object_id
from quadcopter_hook_onedof.planning.phase1_trajectory import append_lift
from quadcopter_hook_onedof.tests.run_phase1_revision import CONTROL_DT, LIFT_DX, LIFT_DZ, LIFT_TIME
from quadcopter_hook_onedof.tests.run_phase21_contact import read_npz
from quadcopter_hook_onedof.tests.run_phase22_approx import STEP, rollout
from quadcopter_hook_onedof.tests.run_phase23_boundary import reference_plans


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUTPUT = HERE / "results/g3_contact_boundaries_20261208"
AUDIT = HERE / "results/ht_pva_stability_20261207/model_audit.json"
ACCEL = (-2., -1., 0., 1., 2.)
EPSILON = .27400455
WINDOW = .020
BEARING_WINDOW = .100


def frozen_selection():
    trials = read_rows(DISTURBED / "trials.csv")
    outcomes = read_rows(DISTURBED / "paired_outcomes.csv")
    selection = [{"case": f"nominal_{m}", "kind": "nominal", "method": m, "trial": 0,
                  "path": APERTURE / "raw" / f"G3_{m}_00_dynamic.npz"} for m in DYNAMIC]
    selected = [x for x in outcomes if x["outcome_0p5ms"] == "com_only"]
    assert len(selected) == 5
    for x in selected:
        subset = [r for r in trials if all(r[k] == x[k] for k in ("experiment", "level", "trial"))]
        assert len(subset) == 2
        for r in subset:
            selection.append({"case": f"{r['experiment']}{r['level']}_{int(r['trial']):02d}_{r['method_key']}",
                              "kind": "discordant", "method": r["method_key"], "trial": int(r["trial"]),
                              "path": DISTURBED / r["source_npz"]})
    outside = sorted((r for r in trials if r["experiment"] == "A" and r["level"] == "3"
                      and r["method_key"] == "com" and r["success"] == "True"
                      and r["geometry_entry"] == "False"), key=lambda r: int(r["trial"]))
    for r in outside[:3]:
        selection.append({"case": f"A3_outside_{int(r['trial']):02d}_com", "kind": "outside_success",
                          "method": "com", "trial": int(r["trial"]), "path": DISTURBED / r["source_npz"]})
    assert len(selection) == 15
    return [{**r, "path": str(r["path"].relative_to(ROOT)), "sha256": sha256(r["path"])} for r in selection]


def prepare(output):
    output.mkdir(parents=True, exist_ok=False)
    for name in ("raw", "reference", "contact_logs"):
        (output / name).mkdir()
    selection = frozen_selection()
    write_rows(output / "archived_selection.csv", selection)
    bearing = read_npz(APERTURE / "G3_bearing_pose.npz")
    source = read_npz(APERTURE / "raw" / "G3_static.npz")
    final = source["contact_time"] >= source["time"][-1] - .5 - 1e-12
    contributes = final & (source["force_on_payload_world"][:, 2] > .002)
    support = sorted({tuple(map(int, pair)) for pair in source["geom_pair"][contributes]})
    protocol = {
        "model": "G3", "g3_sha256": sha256(APERTURE / "models/G3.xml"), "approach_distance_m": 1.,
        "nominal_terminal_speed_mps": 1.5, "nominal_approach_time_s": TP,
        "dt_s": STEP, "control_dt_s": CONTROL_DT, "solref": [.005, 1.],
        "nominal_terminal_ax_mps2": ACCEL, "terminal_ay_mps2": 0., "terminal_az_mps2": 0.,
        "selected_archive_sha256": sha256(output / "archived_selection.csv"),
        "A3_selection_rule": "First three ascending frozen trial numbers with successful CoM and "
                             "first forward crossing outside the effective disk; use no force or trajectory metrics.",
        "velocity_sign": "payload-facing unit normal dotted with carrier minus payload material-point velocity; "
                         "positive means closing",
        "impact_window_s": WINDOW, "bearing_window_s": BEARING_WINDOW,
        "bearing_tip_depth_m": float(bearing["insertion_depth_m"]),
        "bearing_geom_pairs_from_fixture": support,
        "bearing_rule": "On 80% of a 100 ms window, depth reaches verified G3 static depth, a static supporting "
                        "pair is geometrically touching, hook contact exists, and carrier vertical contact "
                        "force is positive; box stays >1 mm above floor and mean vertical force >= half weight.",
        "stability_reference_epsilon_per_s": EPSILON,
        "success_rule_source": "paper_final_grasping_20261208/protocol.json",
        "reversal_screen": "Frozen actuator and approach checks. Lift reversal >5 mm is flagged as unsuitable "
                           "for use, but the executable reference is tested for the requested nominal diagnosis.",
    }
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")


def set_kinematics(model, data, qpos, qvel):
    data.qpos[:] = qpos
    data.qvel[:] = qvel
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)


def material_velocities(model, data, point, bodies):
    jacobian = np.zeros((3, model.nv))
    velocities = []
    for body in bodies:
        mujoco.mj_jac(model, data, jacobian, None, point, body)
        velocities.append(jacobian @ data.qvel)
    return np.asarray(velocities)


def projected(values, normal):
    relative = values[0] - values[1]
    along = float(relative @ normal)
    tangent = relative - along * normal
    return along, float(np.linalg.norm(tangent)), tangent


def point_rows(model, data, before, raw, event_ids, payload, case):
    rows = []
    for event in event_ids:
        step = int(raw["contact_step"][event])
        pair = raw["geom_pair"][event]
        bodies = model.geom_bodyid[pair]
        set_kinematics(model, data, raw["qpos"][step], raw["qvel"][step])
        point = raw["position_world"][event]
        normal = raw["normal_on_payload_world"][event]
        frame = data.xmat[payload].reshape(3, 3)
        point_local = frame.T @ (point - raw["target_center"][step])
        normal_local = frame.T @ normal
        velocity = material_velocities(model, data, point, bodies)
        close, tangent, tangential_vector = projected(velocity, normal)
        # Move the material contact points back to the previous saved pose.
        local = [data.xmat[b].reshape(3, 3).T @ (point - data.xpos[b]) for b in bodies]
        last = max(0, step - 1)
        set_kinematics(model, before, raw["qpos"][last], raw["qvel"][last])
        preceding = []
        for b, r in zip(bodies, local):
            previous_point = before.xpos[b] + before.xmat[b].reshape(3, 3) @ r
            jac = np.zeros((3, model.nv))
            mujoco.mj_jac(model, before, jac, None, previous_point, int(b))
            preceding.append(jac @ before.qvel)
        pre_close, pre_tangent, _ = projected(preceding, normal)
        force = raw["force_on_payload_world"][event]
        row = {
            "case": case, "step": step, "time_s": raw["time"][step],
            "contact_pair": "/".join(raw["geom_names"][pair]),
            "normal_force_N": raw["contact_force_local"][event, 0],
            "force_norm_N": np.linalg.norm(force),
            "force_on_payload_x_N": force[0], "force_on_payload_y_N": force[1], "force_on_payload_z_N": force[2],
            "signed_distance_mm": 1000 * raw["distance"][event],
            "closing_speed_mps": close, "tangential_speed_mps": tangent,
            "previous_step_closing_speed_mps": pre_close, "previous_step_tangential_speed_mps": pre_tangent,
        }
        for prefix, vector in (
                ("point_world_m", point), ("point_payload_mm", 1000 * point_local),
                ("normal_world", normal), ("normal_payload", normal_local),
                ("carrier_point_velocity_world_mps", velocity[0]),
                ("payload_point_velocity_world_mps", velocity[1]),
                ("tangential_velocity_world_mps", tangential_vector)):
            row.update({f"{prefix}_{axis}": val for axis, val in zip("xyz", vector)})
        rows.append(row)
    return rows


def rod_rates(model, data, raw, samples, ids):
    rates = []
    j, e = ids
    jp = np.zeros((3, model.nv))
    ep = np.zeros_like(jp)
    for i in samples:
        set_kinematics(model, data, raw["qpos"][i], raw["qvel"][i])
        mujoco.mj_jacSite(model, data, jp, None, j)
        mujoco.mj_jacSite(model, data, ep, None, e)
        arm = data.site_xpos[e] - data.site_xpos[j]
        vel = (ep - jp) @ data.qvel
        rates.append((vel[0] * -arm[2] + arm[0] * vel[2]) / (arm[0]**2 + arm[2]**2))
    return np.array(rates)


def bearing_trace(model, data, raw, first, protocol):
    t, f = raw["time"], raw["contact_force"]
    active = raw["hook_contact"]
    positive = raw["contact_force_local"][:, 0] > 0.
    pair_set = set(map(tuple, protocol["bearing_geom_pairs_from_fixture"]))
    support = np.array([tuple(pair) in pair_set for pair in raw["geom_pair"]]) & positive
    bearing = np.zeros(len(t), dtype=bool)
    bearing[raw["contact_step"][support]] = True
    # Archived nominal data records per-pair forces around capture only.
    # When needed, obtain touching pairs from saved poses without advancing physics.
    # Keep a separate availability flag to avoid treating a replay as measured pair force.
    logged = np.zeros(len(t), dtype=bool)
    logged[raw["contact_step"]] = True
    replayed = np.flatnonzero(active & ~logged)
    for i in replayed:
        set_kinematics(model, data, raw["qpos"][i], raw["qvel"][i])
        mujoco.mj_collision(model, data)
        for contact in data.contact:
            a, b = int(contact.geom1), int(contact.geom2)
            if contact.dist <= 1e-12 and ((a, b) in pair_set or (b, a) in pair_set):
                bearing[i] = True
                break
    depth = raw["disk_relative_tip"][:, 0]
    lifted = raw["load_ground_clearance"] > .001
    eligible = bearing & active & (depth >= protocol["bearing_tip_depth_m"]) & (f[:, 2] > 0.)
    n = round(BEARING_WINDOW / STEP)
    weight = model.body_subtreemass[object_id(model, "body", "load1")] * -model.opt.gravity[2]
    def window_sum(x):
        total = np.r_[0., np.cumsum(x)]
        return total[n:] - total[:-n]
    windows = np.flatnonzero((window_sum(eligible) >= .8 * n - 1e-8) &
                             (window_sum(lifted) >= n - 1e-8) &
                             (window_sum(f[:, 2]) >= .5 * weight * n))
    start = int(windows[0]) if len(windows) else None
    return start, {"geometric_or_load_bearing_pair_present": bearing,
                   "bearing_pair_force_log_available": logged,
                   "bearing_pair_replay_used": active & ~logged,
                   "bearing_eligible_sample": eligible,
                   "initial_contact_index": first}


def finite_difference_point(model, data, raw, event):
    step = int(raw["contact_step"][event])
    bodies = model.geom_bodyid[raw["geom_pair"][event]]
    point = raw["position_world"][event]
    set_kinematics(model, data, raw["qpos"][step], raw["qvel"][step])
    expected = material_velocities(model, data, point, bodies)
    local = [data.xmat[b].reshape(3, 3).T @ (point - data.xpos[b]) for b in bodies]
    trial = []
    h = 1e-6
    for step_size in (-h, h):
        qpos = raw["qpos"][step].copy()
        mujoco.mj_integratePos(model, qpos, raw["qvel"][step], step_size)
        set_kinematics(model, data, qpos, raw["qvel"][step])
        trial.append([data.xpos[b] + data.xmat[b].reshape(3, 3) @ p for b, p in zip(bodies, local)])
    delta = (np.asarray(trial[1]) - trial[0]) / (2 * h)
    error = np.max(abs(delta - expected))
    if error > 1e-7:
        raise ValueError(f"Contact-point Jacobian does not reproduce material-point motion: {error:g}")
    return error


def normal_effective_mass(model, data, raw, event):
    """Unconstrained configuration-space mass in the contact normal direction."""
    step = int(raw["contact_step"][event])
    bodies = model.geom_bodyid[raw["geom_pair"][event]]
    point = raw["position_world"][event]
    normal = raw["normal_on_payload_world"][event]
    set_kinematics(model, data, raw["qpos"][step], raw["qvel"][step])
    mujoco.mj_crb(model, data)
    mass = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, mass, data.qM)
    left = np.zeros((3, model.nv))
    right = np.zeros_like(left)
    mujoco.mj_jac(model, data, left, None, point, int(bodies[0]))
    mujoco.mj_jac(model, data, right, None, point, int(bodies[1]))
    j = normal @ (left - right)
    return 1. / (j @ np.linalg.solve(mass, j))


def describe(snapshot, prefix):
    fields = ("contact_pair", "normal_force_N", "point_payload_mm_x", "point_payload_mm_y",
              "point_payload_mm_z", "normal_payload_x", "normal_payload_y", "normal_payload_z",
              "closing_speed_mps", "tangential_speed_mps", "previous_step_closing_speed_mps",
              "previous_step_tangential_speed_mps")
    return {f"{prefix}_{key}": snapshot.get(key) for key in fields}


def diagnose(model, target, raw, label, protocol, where):
    summary = metrics(raw, {"experiment": "contact_replay", "level": "fixed", "trial": label["trial"]},
                      label["method"], label["path"], target, None, STEP)
    row = {**label, **summary}
    time, force = raw["time"], raw["contact_force"]
    ranges = np.flatnonzero(raw["hook_contact"])
    if not len(ranges):
        save(where / f"{label['case']}_trajectory.npz", {
            "time": time, "tip_relative_target": raw["disk_relative_tip"],
            "world_contact_force": force, "hook_contact": raw["hook_contact"]})
        return row, [], []
    first = int(ranges[0])
    peak = int(np.argmax(np.linalg.norm(force, axis=1)))
    previous = max(0, first - 1)
    event_steps = raw["contact_step"]
    pair = raw["geom_pair"]
    acted = raw["contact_force_local"][:, 0] > 0.
    hook = np.isin(pair[:, 0], raw["hook_geom_ids"]) & np.isin(pair[:, 1], raw["payload_geom_ids"])
    frame_count = round(WINDOW / STEP)
    first_points = np.flatnonzero((event_steps == first) & acted & hook)
    peak_points = np.flatnonzero((event_steps == peak) & acted)
    if not len(first_points) or not len(peak_points):
        raise ValueError(f"Selected archive needs per-pair force for the first event and force peak: {label['case']}")
    strongest_first = first_points[np.argmax(raw["contact_force_local"][first_points, 0])]
    strongest_peak = peak_points[np.argmax(np.linalg.norm(raw["force_on_payload_world"][peak_points], axis=1))]
    impact = (event_steps >= first) & (event_steps < first + frame_count) & acted
    ids = np.union1d(np.flatnonzero(impact), peak_points)
    data, before = mujoco.MjData(model), mujoco.MjData(model)
    payload = object_id(model, "body", "hook1")
    points = point_rows(model, data, before, raw, ids, payload, label["case"])
    by_id = dict(zip(ids, points))
    first_snapshot = by_id[strongest_first]
    peak_snapshot = by_id[strongest_peak]
    for i, p in by_id.items():
        p.update(at_first_contact=event_steps[i] == first, at_net_force_peak=event_steps[i] == peak,
                 in_first_20ms=bool(impact[i]))
    fd_error = finite_difference_point(model, data, raw, strongest_first)
    first_mass = normal_effective_mass(model, data, raw, strongest_first)
    actual_impulse = np.sum(force[first:first + frame_count], axis=0) * STEP
    scalar_impulse = np.linalg.norm(force[first:first + frame_count], axis=1).sum() * STEP
    impacts = raw["force_on_payload_world"][impact]
    np.testing.assert_allclose(impacts.sum(axis=0) * STEP, actual_impulse, atol=1e-10, rtol=0)
    normal = raw["normal_on_payload_world"][strongest_first]
    pair_impulses = []
    for key in sorted(set(map(tuple, pair[impact]))):
        mask = impact & np.all(pair == key, axis=1)
        f = raw["force_on_payload_world"][mask].sum(axis=0) * STEP
        fn = STEP * raw["contact_force_local"][mask, 0].sum()
        pair_impulses.append({"case": label["case"], "pair": "/".join(raw["geom_names"][list(key)]),
                              "normal_impulse_sum_Ns": fn, "impulse_world_x_Ns": f[0],
                              "impulse_world_y_Ns": f[1], "impulse_world_z_Ns": f[2]})
    support, phases = bearing_trace(model, data, raw, first, protocol)
    j, e = (object_id(model, "site", name) for name in ("hook_joint_center", "rod_end"))
    rate_pre, rate_first, rate_peak = rod_rates(model, data, raw, [previous, first, peak], (j, e))
    relative = raw["disk_relative_tip"]
    peak_beta = raw["beta"][peak]
    zref = raw["ref_com_pos"][:, 2]
    tref = raw["ref_time"]
    row.update(
        first_step=first, first_simultaneous_pairs=" | ".join(sorted({by_id[k]["contact_pair"] for k in first_points})),
        peak_simultaneous_pairs=" | ".join(sorted({by_id[k]["contact_pair"] for k in peak_points})),
        precontact_beta_deg=np.degrees(raw["beta"][previous]), precontact_beta_rate_rad_s=rate_pre,
        beta_at_first_deg=np.degrees(raw["beta"][first]), beta_rate_at_first_rad_s=rate_first,
        beta_at_peak_deg=np.degrees(peak_beta), beta_rate_at_peak_rad_s=rate_peak,
        first_contact_minus_reference_lift_ms=1000 * (time[first] - TP),
        reference_rise_at_first_contact_mm=1000 * (np.interp(time[first], tref, zref) - np.interp(TP, tref, zref)),
        crossing_minus_first_contact_ms=(1000 * (row["real_crossing_time_s"] - time[first])
                                        if row["real_crossing_time_s"] is not None else None),
        first_normal_unconstrained_effective_mass_kg=first_mass,
        first_normal_momentum_proxy_Ns=first_mass * first_snapshot["closing_speed_mps"],
        first_window_peak_force_N=np.linalg.norm(force[first:first + frame_count], axis=1).max(),
        impact_scalar_impulse_Ns=scalar_impulse,
        impact_impulse_x_Ns=actual_impulse[0], impact_impulse_y_Ns=actual_impulse[1],
        impact_impulse_z_Ns=actual_impulse[2], impact_impulse_along_first_normal_Ns=actual_impulse @ normal,
        impact_sum_normal_load_Ns=STEP * raw["contact_force_local"][impact, 0].sum(),
        tip_depth_at_first_mm=1000 * relative[first, 0],
        tip_depth_at_peak_mm=1000 * relative[peak, 0],
        tip_depth_after_20ms_mm=1000 * relative[min(first + frame_count, len(time)-1), 0],
        highest_tip_depth_mm=1000 * relative[first:, 0].max(),
        tip_height_at_first_mm=1000 * relative[first, 2],
        tip_height_after_20ms_mm=1000 * relative[min(first + frame_count, len(time)-1), 2],
        bearing_window_start_s=time[support] if support is not None else None,
        first_to_bearing_window_ms=1000 * (time[support] - time[first]) if support is not None else None,
        bearing_window_tip_depth_mm=1000 * relative[support, 0] if support is not None else None,
        bearing_window_tip_height_mm=1000 * relative[support, 2] if support is not None else None,
        material_velocity_jacobian_fd_max_error_mps=fd_error,
        **describe(first_snapshot, "first"), **describe(peak_snapshot, "peak"))
    save(where / f"{label['case']}_trajectory.npz", {
        "time": time, "tip_relative_target": relative, "tip_world_m": raw["tip"],
        "target_center_world_m": raw["target_center"], "carrier_hook_rel_pose_m": raw["hook_relative_position"],
        "carrier_hook_rel_rotation": raw["hook_relative_rotation"], "load_com_world_m": raw["load_com"],
        "load_bottom_clearance_m": raw["load_ground_clearance"], "world_contact_force_N": force,
        "contact_distance_m": raw["contact_distance"], "hook_contact": raw["hook_contact"],
        "beta_rad": raw["beta"], "alpha_rad": raw["alpha"],
        "bearing_window_start_index": -1 if support is None else support,
        **phases})
    return row, points, pair_impulses


def union_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    write_rows(path, [{k: row.get(k) for k in fields} for row in rows])


def load_settings(output):
    protocol = json.loads((output / "protocol.json").read_text())
    if sha256(APERTURE / "models/G3.xml") != protocol["g3_sha256"] or mujoco.__version__ != "2.1.5":
        raise ValueError("Model/environment differs from frozen G3 settings")
    return protocol


def archives(output):
    protocol = load_settings(output)
    model, _, target, *_ = experiment_setup(open_version(APERTURE, "G3"))
    selection = output / "archived_selection.csv"
    if protocol["selected_archive_sha256"] != sha256(selection):
        raise ValueError("Frozen archive selection changed")
    stats, points, impulse = [], [], []
    for label in read_rows(selection):
        source = ROOT / label["path"]
        if sha256(source) != label["sha256"]:
            raise ValueError(f"The source archive changed: {source}")
        raw = read_npz(source)
        result, events, pair_impulse = diagnose(model, target, raw, label, protocol, output / "contact_logs")
        stats.append(result)
        points.extend(events)
        impulse.extend(pair_impulse)
    union_csv(output / "archived_contact_summary.csv", stats)
    union_csv(output / "archived_contact_points.csv", points)
    union_csv(output / "archived_impact_impulses_by_pair.csv", impulse)


def reference_diagnostics(model, dense, entry, audit):
    # Use voltage-independent command limits and the original screening; the
    # Lyapunov margin remains a planar reference diagnostic for HT only.
    continuation = dense["lift_com_derivatives"]
    dx = continuation[0, :, 0]
    reverse = (np.maximum.accumulate(dx) - dx).max()
    row = {**entry, "lift_backward_excursion_mm": 1000 * reverse,
           "lift_has_reverse_over_5mm": bool(reverse > .005),
           "lift_reverse_earliest_s": (dense["lift_time"][np.flatnonzero(continuation[1, :, 0] < -1e-8)[0]]
                                       if np.any(continuation[1, :, 0] < -1e-8) else None),
           "minimum_lift_reference_vx_mps": continuation[1, :, 0].min()}
    row["trajectory_suitable_for_use"] = row["feasible"] and not row["lift_has_reverse_over_5mm"]
    if "beta" not in dense:
        return row
    coeff = reference_coefficients(dense, audit)
    kp, kpd = coeff["k_p_kinematic_per_s2"], coeff["k_p_dot_per_s3"]
    delta = np.linalg.norm(dense["tip_acc"] - dense["end_acc"], axis=1)
    apparent = np.linalg.norm(dense["end_acc"] + [0., 0., -model.opt.gravity[2]], axis=1)
    state = {"reference_k_p_min_s2": kp.min(),
             "reference_k_p_formula_max_abs_error": abs(kp - coeff["k_p_tension_per_s2"]).max(),
             "reference_lyapunov_min_margin_s3": (EPSILON * kp - .5 * kpd).min(),
             "reference_epsilon_lower_per_s": max(0., np.max(kpd / (2 * kp))) if kp.min() > 0. else None,
             "reference_epsilon_upper_per_s": audit["k_d_per_s"],
             "reference_acc_approx_rms_mps2": np.sqrt(np.mean(delta**2)),
             "reference_acc_approx_peak_mps2": delta.max(),
             "reference_acc_approx_relative_rms_pct": 100 * np.sqrt(np.mean((delta / apparent)**2)),
             "reference_acc_approx_relative_peak_pct": 100 * np.max(delta / apparent),
             "reference_terminal_beta_deg": np.degrees(dense["beta"][-1]),
             "reference_terminal_beta_rate_rad_s": dense["beta_rate"][-1]}
    return {**row, **state}


def create_case(output, method, ax):
    protocol = load_settings(output)
    root = open_version(APERTURE, "G3")
    model, geometry, target, initial, nominal, archived_full, _, _ = experiment_setup(root)
    name = f"{method}_ax{ax:+g}"
    key = DYNAMIC[method]
    commands, dense, _ = reference_plans(model, initial, geometry, target, duration=TP,
                                         terminal_ax=ax, methods=(key,))
    approach, sampled = dense[key], commands[key]
    full = append_lift(sampled, CONTROL_DT, LIFT_TIME, LIFT_DX, LIFT_DZ)
    if ax == 0.:
        for field in ("com_pos", "com_vel", "com_acc"):
            np.testing.assert_array_equal(full[field], archived_full[method][field])
    meta = {"case": name, "method": method, "terminal_ax_mps2": ax}
    screen = reference_screen(model, approach, sampled, full, meta)
    screen = reference_diagnostics(model, approach, screen, json.loads(AUDIT.read_text()))
    save(output / "reference" / f"{name}_approach.npz", approach)
    save(output / "reference" / f"{name}_commands.npz", full)
    if not screen["feasible"]:
        return screen, {**meta, "ran": False, "reason": screen["reason"]}, {
            **meta, "ran": False, "reason": screen["reason"]}, [], []
    if ax == 0.:
        track_source = APERTURE / "raw" / f"G3_{method}_00_tracking.npz"
        dynamic_source = APERTURE / "raw" / f"G3_{method}_00_dynamic.npz"
        tracked = read_npz(track_source)
        raw = read_npz(dynamic_source)
    else:
        model_nc = compile_tree(root, mode="no_contact")
        count = round((TP + .15) / CONTROL_DT) + 1
        tracking_plan = {**full, **{f"com_{k}": full[f"com_{k}"][:count] for k in ("pos", "vel", "acc")}}
        tracked = rollout(model_nc, geometry, nominal, tracking_plan, False)
        raw = simulate(model, geometry, nominal, full, None, contacts(), None, record_all_contacts=True)
        track_source = output / "raw" / f"{name}_tracking.npz"
        dynamic_source = output / "raw" / f"{name}_dynamic.npz"
        save(track_source, tracked)
        save(dynamic_source, raw)
    tracking = tracking_metrics(tracked, approach, full, {**meta, "ran": True, "tp_s": TP,
                                                         "path": str(track_source.relative_to(ROOT))})
    payload = {"case": name, "kind": "terminal_acceleration", "method": method, "trial": 0,
               "path": str(dynamic_source.relative_to(ROOT)), "terminal_ax_mps2": ax, "ran": True}
    contact, points, impulse = diagnose(model, target, raw, payload, protocol, output / "contact_logs")
    # Preserve the entire range of actually commanded loads from the execution.
    contact.update(max_abs_command_pitch_torque_Nm=np.max(abs(raw["control"][:, 2])),
                   max_command_thrust_N=np.max(raw["control"][:, 0]),
                   trajectory_suitable_for_use=screen["trajectory_suitable_for_use"])
    return screen, tracking, contact, points, impulse


def sweep(output, workers):
    references, tracking, dynamic, points, impulses = [], [], [], [], []
    settings = [(method, ax) for method in DYNAMIC for ax in ACCEL]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(create_case, output, m, a) for m, a in settings]
        for (method, ax), job in zip(settings, jobs):
            ref, track, grasp, event, impulse = job.result()
            references.append(ref)
            tracking.append(track)
            dynamic.append(grasp)
            points.extend(event)
            impulses.extend(impulse)
            print(method, ax, "feasible", ref["feasible"], "success", grasp.get("success"), flush=True)
    union_csv(output / "terminal_reference_checks.csv", references)
    union_csv(output / "terminal_tracking.csv", tracking)
    union_csv(output / "terminal_dynamic.csv", dynamic)
    union_csv(output / "terminal_contact_points.csv", points)
    union_csv(output / "terminal_impact_impulses_by_pair.csv", impulses)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "archives", "sweep"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.output)
    elif args.action == "archives":
        archives(args.output)
    else:
        sweep(args.output, args.workers)
