"""Diagnose the frozen G3 impacts and screen local HT-PVA acceleration changes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.interpolate import BPoly
from scipy.spatial.transform import Rotation
from numpy.polynomial import Polynomial

from export_paper_final_grasping import read_rows, write_rows
from run_antal_hover_paper_trials import (
    DISTANCE, LIFT_DX, LIFT_DZ, LIFT_START, LIFT_TIME, OUTPUT as SOURCE, PLANE_TIME, ROOT, RING, SPEED,
    biased_approach, initialize,
)
from run_g3_contact_boundaries import normal_effective_mass, point_rows, rod_rates, set_kinematics
from run_g3_disturbed_grasping import add_lateral, metrics
from run_hook_aperture_validation import contacts, save, union_rows
from run_paper_final_grasping import CONTROL_DT, sha256, simulate
from quadcopter_hook_onedof.planning.hook_tip_continuous import HermiteSegment
from quadcopter_hook_onedof.planning.phase1_geometry import object_id
from quadcopter_hook_onedof.planning.phase1_trajectory import append_lift, reference_grid
from quadcopter_hook_onedof.planning.phase22_approx import reconstruct_approx
from quadcopter_hook_onedof.planning.phase23_boundary import com_higher_derivatives
from quadcopter_hook_onedof.tests.run_phase21_contact import read_npz
from quadcopter_hook_onedof.tests.run_phase22_approx import FINE_STEP, STEP
from quadcopter_hook_onedof.tests.run_phase23_boundary import plane_crossing
from quadcopter_hook_onedof.tests.run_phase24_maneuver import thrust_and_pitch_torque


OUTPUT = ROOT / "tests/results/ht_pva_closed_ring_contact_optimization_20261208"
ACCELERATIONS = (-2., -1., 0., 1., 2.)
PATCH_START, PATCH_END = .55, 3.50
PAIRED_IDS = (1, 2, 3, 4, 5)
WINDOW = .020
SECONDARY_NOMINAL = ((.75, "original"), (1.25, "original"), (1., "earlier_lift"))
FORWARD_RETARD_KNOT = PLANE_TIME + .38
FORWARD_RETARD_END = 3.65
WORKER = {}


def settings(output):
    protocol = json.loads((SOURCE / "protocol.json").read_text())
    assert sha256(RING) == protocol["ring_sha256"] and mujoco.__version__ == protocol["mujoco_version"]
    freeze = SOURCE.with_name("g3_closed_ring_paper_release_20261208") / "formal_default.json"
    frozen = json.loads(freeze.read_text())
    for key, digest in frozen["source_tables_sha256"].items():
        assert sha256(SOURCE / key) == digest
    for key, digest in frozen["pinned_files_sha256"].items():
        assert sha256(ROOT / key) == digest
    output.mkdir(parents=True, exist_ok=False)
    for name in ("raw", "references", "archive_analysis", "contact_windows"):
        (output / name).mkdir()
    samples = {int(row["trial"]): row for row in read_rows(SOURCE / "paired_samples.csv")}
    write_rows(output / "paired_samples.csv", [samples[key] for key in PAIRED_IDS])
    protocol = {"source": str(SOURCE.relative_to(ROOT)), "source_trials_sha256": sha256(SOURCE / "trials.csv"),
                "default_manifest_sha256": sha256(freeze), "ring_sha256": sha256(RING),
                "distance_m": DISTANCE, "target_plane_speed_mps": SPEED, "nominal_target_plane_time_s": PLANE_TIME,
                "lift_start_s": LIFT_START, "lift_duration_s": LIFT_TIME,
                "primary_physics_step_s": STEP, "fine_physics_step_s": FINE_STEP, "control_step_s": CONTROL_DT,
                "impact_window_s": WINDOW, "paired_ids": PAIRED_IDS, "target_ax_mps2": ACCELERATIONS,
                "longitudinal_patch_s": [PATCH_START, PATCH_END],
                "patch_description": "Piecewise degree-nine interpolation of position through snap. Zero correction "
                                     "at both outer boundaries and zero position, velocity, jerk and snap correction "
                                     "at the nominal plane. Carry the Approx CoM correction into early lift.",
                "comparison_order": "Keep every successful baseline case successful. Require >=90% of paired baseline "
                                    "actual forward speed at both first impact and first crossing in each case, "
                                    "and <=105% of paired mean task time. Among improving cases rank by equal-weight "
                                    "mean of relative peak force and peak joint angle, with mean 20 ms impulse as tie-breaker."}
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")


def hooks_in_window(model, raw, label, traces):
    active = np.flatnonzero(raw["contact_force_local"][:, 0] > 0.) if "contact_time" in raw else np.array([], int)
    if not len(active):
        return {"contact_events": 0}
    t = raw["time"]
    dt = t[1] - t[0]
    event_steps = raw["contact_step"][active]
    start = int(event_steps[0])
    count = round(WINDOW / dt)
    event_range = (event_steps >= start - count) & (event_steps < start + count)
    first_events = active[event_steps == start]
    first = first_events[np.argmax(raw["contact_force_local"][first_events, 0])]
    event_ids = active[event_range]
    data, before = mujoco.MjData(model), mujoco.MjData(model)
    payload = object_id(model, "body", "hook1")
    points = point_rows(model, data, before, raw, event_ids, payload, label)
    first_point = points[int(np.flatnonzero(event_ids == first)[0])]
    i = np.arange(max(0, start - count), min(len(t), start + count))
    sites = [object_id(model, "site", key) for key in ("hook_joint_center", "rod_end")]
    rates = rod_rates(model, data, raw, i, sites)
    rotation = Rotation.from_quat(np.roll(raw["qpos"][i, 3:7], -1, axis=1)).as_matrix()
    pitch = np.rad2deg(np.arctan2(-rotation[:, 2, 0], rotation[:, 0, 0]))
    first_i = int(np.flatnonzero(i == start)[0])
    magnitudes = np.linalg.norm(raw["contact_force"], axis=1)
    peak = int(np.argmax(magnitudes))
    peak_joint = int(np.argmax(abs(raw["alpha"])))
    onset = slice(start, start + count)
    integrated = dt * raw["contact_force"][onset].sum(axis=0)
    impact_events = event_ids[raw["contact_step"][event_ids] >= start]
    pair_count = [len({tuple(pair) for pair in raw["geom_pair"][impact_events[raw["contact_step"][impact_events] == k]]})
                  for k in range(start, start + count)]
    into = raw["disk_relative_tip"][start]
    mass = normal_effective_mass(model, data, raw, first)
    summary = {"contact_events": len(event_ids), "first_active_contact_s": t[start],
               "first_active_contact_pair": first_point["contact_pair"],
               "first_contact_tangent_speed_mps": first_point["tangential_speed_mps"],
               "first_contact_normal_closing_mps": first_point["closing_speed_mps"],
               "previous_step_normal_closing_mps": first_point["previous_step_closing_speed_mps"],
               "first_contact_beta_deg": np.rad2deg(raw["beta"][start]),
               "first_contact_beta_rate_rad_s": rates[first_i], "first_contact_pitch_deg": pitch[first_i],
               "before_contact_beta_deg": np.rad2deg(raw["beta"][max(0, start-1)]),
               "before_contact_beta_rate_rad_s": rates[max(0, first_i-1)],
               "before_contact_pitch_deg": pitch[max(0, first_i-1)],
               "first_normal_effective_mass_kg": mass,
               "peak_force_full_N": magnitudes[peak], "peak_force_latency_ms": 1000 * (t[peak] - t[start]),
               "peak_force_first20ms_N": np.max(magnitudes[onset]),
               "peak_joint_full_deg": np.rad2deg(abs(raw["alpha"][peak_joint])), "peak_joint_time_s": t[peak_joint],
               "peak_joint_precontact_deg": np.rad2deg(np.max(abs(raw["alpha"][:start]))),
               "impulse_resultant_Ns": np.linalg.norm(integrated), "impulse_force_norm_integral_Ns": dt * magnitudes[onset].sum(),
               "impulse_summed_normal_Ns": dt * raw["contact_force_local"][impact_events, 0].sum(),
               "impact_distinct_pairs": len({tuple(pair) for pair in raw["geom_pair"][impact_events]}),
               "impact_max_simultaneous_pairs": max(pair_count),
               "first_tip_depth_mm": 1000 * into[0], "first_tip_radial_mm": 1000 * np.linalg.norm(into[1:]),
               "first_point_minus_tip_x_mm": 1000 * (raw["position_world"][first, 0] - raw["tip"][start, 0]),
               "first_point_minus_tip_z_mm": 1000 * (raw["position_world"][first, 2] - raw["tip"][start, 2]),
               **{f"impulse_{axis}_Ns": integrated[k] for k, axis in enumerate("xyz")},
               **{f"first_normal_{axis}": first_point[f"normal_world_{axis}"] for axis in "xyz"},
               **{f"first_point_payload_{axis}_mm": first_point[f"point_payload_mm_{axis}"] for axis in "xyz"}}
    for point in points:
        point["time_from_first_ms"] = 1000 * (point["time_s"] - t[start])
    write_rows(traces / f"{label}_events.csv", points)
    motion = [{"time_s": t[k], "time_from_first_ms": 1000 * (t[k] - t[start]),
               "beta_deg": np.rad2deg(raw["beta"][k]), "beta_rate_rad_s": rate,
               "alpha_deg": np.rad2deg(raw["alpha"][k]), "pitch_deg": theta,
               "tip_vx_mps": raw["tip_vel"][k, 0], "tip_vz_mps": raw["tip_vel"][k, 2],
               "com_vx_mps": raw["com_vel"][k, 0], "force_norm_N": magnitudes[k],
               "unique_active_pairs": pair_count[k-start] if 0 <= k-start < count else 0,
               **{f"force_{axis}_N": raw["contact_force"][k, j] for j, axis in enumerate("xyz")}}
              for k, rate, theta in zip(i, rates, pitch)]
    write_rows(traces / f"{label}_motion.csv", motion)
    return summary


def geometry_audit(model, initial, output):
    data = mujoco.MjData(model)
    data.qpos[:] = initial["qpos"]
    mujoco.mj_kinematics(model, data)
    geom = object_id(model, "geom", "drone_hook_4")
    site = object_id(model, "site", "hook0_tip")
    center, axis = data.geom_xpos[geom], data.geom_xmat[geom].reshape(3, 3)[:, 2]
    radius, half_length = model.geom_size[geom, :2]
    endpoints = center + np.array([-1., 1.])[:, None] * axis * half_length
    from_tip = endpoints - data.site_xpos[site]
    support = object_id(model, "geom", "payload_hook_0")
    payload_axis = data.geom_xmat[support].reshape(3, 3)[:, 2]
    tip = object_id(model, "site", "capture_center")
    support_endpoints = data.geom_xpos[support] + np.array([-1., 1.])[:, None] * payload_axis * model.geom_size[support, 1]
    audit = {"capsule_radius_mm": 1000 * radius, "capsule_axis_length_mm": 2000 * half_length,
             "drone_hook_4_endpoints_minus_tip_world_mm_at_trim": (1000 * from_tip).tolist(),
             "payload_hook_0_is_ring_support": True,
             "payload_support_endpoints_minus_target_center_mm": (1000 * (support_endpoints - data.site_xpos[tip])).tolist()}
    (output / "geometry.json").write_text(json.dumps(audit, indent=2) + "\n")


def diagnose_archive(output, model, initial):
    geometry_audit(model, initial, output / "archive_analysis")
    rows = []
    originals = [r for r in read_rows(SOURCE / "trials.csv") if r["method_key"] == "ht"]
    assert len(originals) == 100
    for row in originals:
        raw = read_npz(SOURCE / row["source_npz"])
        label = f"{row['condition']}_{int(row['trial']):02d}"
        result = hooks_in_window(model, raw, label, output / "archive_analysis")
        rows.append({"trial": row["trial"], "condition": row["condition"], "source_npz": row["source_npz"],
                     "true_crossing_radial_mm": row["real_crossing_radial_mm"], "task_success": row["success"],
                     "reported_peak_phase": row["peak_contact_force_phase"],
                     "planned_lift_start_s": row["planned_lift_start_s"], **result})
    union_rows(output / "archive_analysis/first_contact_summary.csv", rows)


def local_patch(times, ax):
    correction = np.zeros((7, len(times), 3))
    inside = (times >= PATCH_START) & (times < PATCH_END)
    poly = BPoly.from_derivatives([PATCH_START, PLANE_TIME, PATCH_END],
                                  [np.zeros(5), [0., 0., ax, 0., 0.], np.zeros(5)], extrapolate=False)
    for order in range(7):
        correction[order, inside, 0] = poly(times[inside], nu=order)
    return correction


def reconstructed(model, geometry, baseline, time, patch):
    tip = baseline["tip_all_derivatives"].copy()
    tip[:, :, 1] = 0.
    tip += patch
    gravity = -model.opt.gravity[2]
    mass = model.body_mass[object_id(model, "body", "drone")]
    plan = reconstruct_approx(geometry, time, tip[:5], gravity, mass)
    derivative = com_higher_derivatives(geometry, tip, gravity)
    for key, expect in zip(("pos", "vel", "acc"), derivative[:3]):
        np.testing.assert_allclose(plan[f"com_{key}"], expect, atol=1e-11, rtol=0)
    plan.update(com_jerk=derivative[3], com_snap=derivative[4], tip_all_derivatives=tip)
    lateral = np.zeros_like(tip)
    lateral[:, :, 1] = baseline["tip_all_derivatives"][:, :, 1]
    return add_lateral(plan, lateral)


def soften_lift(time, lift, end):
    """Reduce forward travel briefly after contact and raise sooner at the same lift deadline."""
    extra = np.zeros((5, len(time), 3))
    start = PLANE_TIME + .05
    horizontal = BPoly.from_derivatives([start, FORWARD_RETARD_KNOT, FORWARD_RETARD_END],
                                         [[0., 0., 0.], [-.032, -.15, 0.], [0., 0., 0.]])
    section = (time >= start) & (time < FORWARD_RETARD_END)
    for order in range(5):
        extra[order, section, 0] = horizontal(time[section], nu=order)
    # The original vertical lift is rest to rest. A monotone time warp preserves endpoint PVA.
    fraction = Polynomial([0., 1.6, -.6])
    shape = 10 * fraction**3 - 15 * fraction**4 + 6 * fraction**5
    progress = (time[end:] - LIFT_START) / LIFT_TIME
    steady = lift.evaluate(time[end:] - LIFT_START, order=4)[:, :, 2]
    for order in range(5):
        extra[order, end:, 2] = LIFT_DZ * shape.deriv(order)(progress) / LIFT_TIME**order - steady[order]
    extra[0, end:, 2] += steady[0, 0]
    return extra


def reference(model, geometry, target, initial, offset, ax, profile):
    time = reference_grid(LIFT_START + LIFT_TIME, STEP)
    end = round(LIFT_START / STEP)
    stride = round(CONTROL_DT / STEP)
    base = biased_approach(model, geometry, initial, time, "ht", offset)
    patch = local_patch(time, ax)
    plan = reconstructed(model, geometry, base, time, patch) if ax else base
    keys = ("pos", "vel", "acc", "jerk", "snap")
    com = np.stack([plan[f"com_{k}"] for k in keys])
    base_com = np.stack([base[f"com_{k}"] for k in keys])
    pva = base_com[:3, end]
    goal = pva[0] + [LIFT_DX, 0., LIFT_DZ]
    lift = HermiteSegment("frozen lift", LIFT_TIME, pva, np.stack((goal, np.zeros(3), np.zeros(3))))
    lift_pvaj = lift.evaluate(time[end:] - LIFT_START, order=4)
    full_com = com.copy()
    full_com[:, end:] = lift_pvaj + (com - base_com)[:, end:]
    expected_join = com[:3, end]
    if profile == "earlier_lift":
        correction = soften_lift(time, lift, end)
        full_com += correction
        # The horizontal correction is only active once the hook has reached the ring vicinity.
        expected_join = expected_join + correction[:3, end]
    np.testing.assert_allclose(full_com[:3, end], expected_join, rtol=0, atol=1e-10)
    np.testing.assert_allclose(full_com[:3, -1], [goal, np.zeros(3), np.zeros(3)], rtol=0, atol=1e-10)
    plane = round(PLANE_TIME / STEP)
    tip = plan["tip_all_derivatives"]
    np.testing.assert_allclose(tip[:3, plane], [target.center + offset, [SPEED, 0, 0], [ax, 0, 0]], rtol=0, atol=1e-10)
    demand, pitch, pitch_torque = thrust_and_pitch_torque(model, full_com)
    maximum = float(np.max(demand))
    torque = float(np.max(pitch_torque))
    min_tension = float(np.min(plan["tension"][:end+1]))
    min_approach_vx = float(np.min(full_com[1, :end+1, 0]))
    min_lift_vx = float(np.min(full_com[1, end:, 0]))
    min_tip_vx = float(np.min(tip[1, :end+1, 0]))
    feasible = (np.isfinite(full_com).all() and maximum < model.actuator_ctrlrange[0, 1]
                and torque < model.actuator_ctrlrange[2, 1] and min_tension > 0.
                and min_approach_vx > -1e-6 and min_tip_vx > -1e-6 and min_lift_vx > -.01)
    command = {f"com_{k}": full_com[i, ::stride].copy() for i, k in enumerate(keys[:3])}
    command["time"] = time[:end+1:stride]
    if ax == 0.:
        frozen = {f"com_{k}": base_com[i, :end+1:stride] for i, k in enumerate(keys[:3])}
        exact = append_lift({**frozen, "time": command["time"]}, CONTROL_DT, LIFT_TIME, LIFT_DX, LIFT_DZ)
        for k in keys[:3]:
            np.testing.assert_allclose(exact[f"com_{k}"], command[f"com_{k}"], rtol=0, atol=1e-10)
        command = exact
    archive = {"time": time, "com_derivatives": full_com, "approach_tip_derivatives": tip[:, :end+1],
               "tip_patch": patch, "planned_lift_start_s": LIFT_START, "thrust_n": demand,
               "nominal_pitch_rad": pitch, "nominal_pitch_torque_Nm": pitch_torque,
               "approach_beta_rad": plan["beta"][:end+1], "approach_axial_tension_n": plan["tension"][:end+1]}
    screen = {"reference_feasible": bool(feasible), "reference_peak_thrust_N": maximum,
              "reference_peak_pitch_torque_Nm": torque, "reference_min_tension_N": min_tension,
              "reference_min_approach_com_vx_mps": min_approach_vx, "reference_min_lift_com_vx_mps": min_lift_vx,
              "reference_min_approach_tip_vx_mps": min_tip_vx}
    return command, archive, screen


def worker_setup(output):
    WORKER.update(output=output, scene=initialize(DISTANCE), contact=contacts())


def actual_metrics(raw, row):
    crossing = plane_crossing(raw)
    row["actual_crossing_speed_mps"] = np.linalg.norm(crossing["velocity"]) if crossing else None
    if "first_active_contact_s" in row:
        before = raw["time"] < float(row["first_active_contact_s"])
        row["actual_min_precontact_tension_N"] = float(np.min(raw["tension"][before])) if np.any(before) else None
    row["peak_applied_thrust_N"] = float(np.max(raw["control"][:, 0]))
    row["peak_applied_pitch_torque_Nm"] = float(np.max(abs(raw["control"][:, 2])))


def job(args):
    ax, sample, dt, profile = args
    model, geometry, target, initial, nominal = WORKER["scene"]
    output = WORKER["output"]
    trial = int(sample["trial"]) if sample else 0
    offset = np.r_[0., [float(sample[f"estimate_d{k}_mm"]) / 1000 for k in "yz"]] if sample else np.zeros(3)
    stem = f"ax{ax:+g}_t{trial:02d}_{dt*1000:g}ms"
    if profile != "original":
        stem += f"_{profile}"
    plan, archive, screen = reference(model, geometry, target, initial, offset, ax, profile)
    save(output / "references" / f"{stem}.npz", {**archive, "estimated_target_center_m": target.center + offset})
    common = {"trial": trial, "ax_mps2": ax, "physics_step_ms": dt*1000, "label": stem, "lift_profile": profile,
              "estimate_dy_mm": 1000*offset[1], "estimate_dz_mm": 1000*offset[2], **screen}
    if not screen["reference_feasible"]:
        return {**common, "success": None, "primary_failure": "reference screen failed"}
    model.opt.timestep = dt
    try:
        raw = simulate(model, geometry, nominal, plan, None, WORKER["contact"], sample, record_all_contacts=True)
    finally:
        model.opt.timestep = STEP
    save(output / "raw" / f"{stem}.npz", {**raw, "estimated_target_center_m": target.center + offset})
    row = metrics(raw, common, "ht", f"raw/{stem}.npz", target, None, dt)
    row.update(hooks_in_window(model, raw, stem, output / "contact_windows"))
    actual_metrics(raw, row)
    if "first_active_contact_s" in row:
        i = round(row["first_active_contact_s"] / STEP)
        row["applied_tip_reference_ax_at_first_contact_mps2"] = archive["approach_tip_derivatives"][2, i, 0] \
            if i < archive["approach_tip_derivatives"].shape[1] else None
        row["reference_patch_ax_at_first_contact_mps2"] = archive["tip_patch"][2, i, 0]
    return row


def sweep(output, workers):
    worker_setup(output)
    model, _, _, _, nominal = WORKER["scene"]
    diagnose_archive(output, model, nominal)
    samples = read_rows(output / "paired_samples.csv")
    with ProcessPoolExecutor(max_workers=workers, initializer=worker_setup, initargs=(output,)) as executor:
        nominal_rows = list(executor.map(job, [(ax, None, STEP, "original") for ax in ACCELERATIONS]))
        union_rows(output / "nominal.csv", nominal_rows)
        for row in nominal_rows:
            print(row["label"], row["success"], row.get("peak_contact_force_N"), row.get("peak_joint_deg"), flush=True)
        paired = list(executor.map(job, [(ax, sample, STEP, "original") for ax in ACCELERATIONS for sample in samples]))
        union_rows(output / "paired.csv", paired)


def supplemental(output, workers):
    settings = {"nominal_conditions": SECONDARY_NOMINAL,
                "earlier_lift_vertical_normalized_time": "s + 0.6*s*(1-s)",
                "longitudinal_correction_start_s": PLANE_TIME + .05,
                "longitudinal_correction_knot_s": FORWARD_RETARD_KNOT,
                "longitudinal_correction_knot_pva": [-.032, -.15, 0.],
                "longitudinal_correction_end_s": FORWARD_RETARD_END,
                "paired_rule": "At most one additional candidate. Select among improved nominal successes that "
                               "also reduce mean-normalized peak force and joint angle vs +1 original in nominal."}
    (output / "supplemental_protocol.json").write_text(json.dumps(settings, indent=2) + "\n")
    with ProcessPoolExecutor(max_workers=workers, initializer=worker_setup, initargs=(output,)) as executor:
        nominal_rows = list(executor.map(job, [(ax, None, STEP, mode) for ax, mode in SECONDARY_NOMINAL]))
    union_rows(output / "supplemental_nominal.csv", nominal_rows)
    for row in nominal_rows:
        print(row["label"], row["success"], row.get("peak_contact_force_N"), row.get("peak_joint_deg"), flush=True)


FORCE = "peak_contact_force_N"
JOINT = "peak_joint_deg"
IMPULSE = "impulse_resultant_Ns"


def speed_guard(row, baseline):
    return all(row[k] and baseline[k] and float(row[k]) >= .9 * float(baseline[k])
               for k in ("first_contact_tip_vx_mps", "crossing_tip_vx_mps"))


def improvements(row, baseline):
    return all(row[k] and baseline[k] and float(row[k]) < float(baseline[k]) for k in (FORCE, JOINT))


def qualify(cohort, baseline):
    return (len(cohort) == len(baseline)
            and all(a["success"] == "True" and speed_guard(a, b) for a, b in zip(cohort, baseline))
            and np.mean([float(a["total_s"]) for a in cohort]) <= 1.05 * np.mean([float(b["total_s"]) for b in baseline]))


def aggregate_trials(cohort, baseline):
    ax = float(cohort[0]["ax_mps2"])
    profile = cohort[0].get("lift_profile") or "original"
    result = {"ax_mps2": ax, "lift_profile": profile, "n": len(cohort),
              "success_n": sum(r["success"] == "True" for r in cohort),
              "speed_time_and_success_guard_pass": bool(qualify(cohort, baseline))}
    fields = ("total_s", "crossing_tip_vx_mps", "first_contact_tip_vx_mps", "real_crossing_radial_mm", FORCE,
              IMPULSE, JOINT, "first_contact_beta_deg", "first_contact_beta_rate_rad_s", "first_contact_normal_closing_mps",
              "max_penetration_full_rollout_mm")
    for k in fields:
        vals = [float(r[k]) for r in cohort if r.get(k)]
        result[f"{k}_mean"] = float(np.mean(vals)) if vals else None
        result[f"{k}_max"] = max(vals) if vals else None
        result[f"{k}_n"] = len(vals)
    relative = {k: np.mean([float(r[k]) / float(b[k]) for r, b in zip(cohort, baseline)])
                if all(r.get(k) and b.get(k) for r, b in zip(cohort, baseline)) else np.nan
                for k in (FORCE, JOINT, IMPULSE)}
    result.update(mean_relative_peak_force=relative[FORCE], mean_relative_peak_joint=relative[JOINT],
                  additional_candidate_score=(relative[FORCE] + relative[JOINT]) / 2.)
    return result


def finalize(output, workers):
    samples = read_rows(output / "paired_samples.csv")
    paired = read_rows(output / "paired.csv")
    base = [r for r in paired if float(r["ax_mps2"]) == 0.]
    no_noise = read_rows(output / "nominal.csv")
    nominal_plus = next(r for r in no_noise if float(r["ax_mps2"]) == 1.)
    nominal_zero = next(r for r in no_noise if float(r["ax_mps2"]) == 0.)
    extra = [r for r in read_rows(output / "supplemental_nominal.csv")
             if r["success"] == "True" and speed_guard(r, nominal_zero) and improvements(r, nominal_plus)]
    groups = [[r for r in paired if float(r["ax_mps2"]) == ax] for ax in ACCELERATIONS]
    with ProcessPoolExecutor(max_workers=workers, initializer=worker_setup, initargs=(output,)) as executor:
        if extra:
            shortlist = min(extra, key=lambda r: float(r[FORCE]) / float(nominal_plus[FORCE]) +
                                                   float(r[JOINT]) / float(nominal_plus[JOINT]))
            ax, profile = float(shortlist["ax_mps2"]), shortlist["lift_profile"]
            path = output / "supplemental_paired.csv"
            if not path.exists():
                rows = list(executor.map(job, [(ax, sample, STEP, profile) for sample in samples]))
                union_rows(path, rows)
            extra_trials = read_rows(path)
            assert all(float(r["ax_mps2"]) == ax and r["lift_profile"] == profile for r in extra_trials)
            groups.append(extra_trials)
        aggregates = [aggregate_trials(group, base) for group in groups]
        union_rows(output / "paired_summary.csv", aggregates)
        candidates = [r for r in aggregates if r["speed_time_and_success_guard_pass"] and
                      r["mean_relative_peak_force"] < 1. and r["mean_relative_peak_joint"] < 1.]
        if not candidates:
            print("No tested profile meets the success, speed, time and improvement criteria", flush=True)
            return
        best = min(candidates, key=lambda r: (r["additional_candidate_score"], r[f"{IMPULSE}_mean"]))
        (output / "selected_candidate.json").write_text(json.dumps(best, indent=2) + "\n")
        controls = [(0., "original"), (best["ax_mps2"], best["lift_profile"])]
        refined = list(executor.map(job, [(ax, s, FINE_STEP, mode) for ax, mode in controls for s in [None, *samples]]))
        union_rows(output / "fine_step.csv", refined)
        print("Selected:", best["ax_mps2"], best["lift_profile"], "fine:", [r["success"] for r in refined], flush=True)


def audit(output):
    model, _, _, _, nominal = initialize(DISTANCE)
    diagnose_archive(output, model, nominal)
    baseline = {int(r["trial"]): SOURCE / r["source_npz"] for r in read_rows(SOURCE / "trials.csv")
                if r["method_key"] == "ht" and r["condition"] == "noisy"}
    baseline[0] = SOURCE / "raw/nominal_00_ht.npz"
    compared = []
    for name in ("nominal.csv", "paired.csv", "supplemental_nominal.csv", "supplemental_paired.csv", "fine_step.csv"):
        path = output / name
        if not path.exists():
            continue
        rows = read_rows(path)
        for row in rows:
            if not row.get("source_npz"):
                continue
            raw = read_npz(output / row["source_npz"])
            row["lift_profile"] = row.get("lift_profile") or "original"
            row.update(hooks_in_window(model, raw, row["label"], output / "contact_windows"))
            actual_metrics(raw, row)
            if float(row["ax_mps2"]) == 0. and float(row["physics_step_ms"]) == STEP * 1000:
                source = baseline[int(row["trial"])]
                with np.load(source) as old:
                    differences = {k: float(np.max(abs(old[k] - raw[k]))) for k in ("qpos", "qvel", "control")}
                    np.testing.assert_array_equal(raw["time"], old["time"])
                for diff in differences.values():
                    assert diff < 1e-10, row["label"]
                compared.append({"trial": row["trial"], "original_source": str(source.relative_to(ROOT)), **differences})
        union_rows(path, rows)
    write_rows(output / "baseline_reproduction.csv", compared)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--stage", choices=("sweep", "supplemental", "finalize", "audit"), default="sweep")
    args = parser.parse_args()
    if args.stage == "sweep":
        settings(args.output)
        sweep(args.output, args.workers)
    elif args.stage == "supplemental":
        supplemental(args.output, args.workers)
    elif args.stage == "finalize":
        finalize(args.output, args.workers)
    else:
        audit(args.output)


if __name__ == "__main__":
    main()
