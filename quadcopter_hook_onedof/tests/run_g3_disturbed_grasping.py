"""Paired frozen G3 stress tests with target-estimate and mid-approach errors."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.integrate import trapezoid
from scipy.spatial.transform import Rotation

from export_paper_final_grasping import clip, confirmed_crossing, read_rows, trial_metrics, write_rows
from run_hook_aperture_validation import (
    DYNAMIC, OUTPUT as APERTURE, PREVIOUS, TP, contacts, experiment_setup, open_version, save,
)
from run_paper_final_grasping import METHODS, sha256, simulate
from quadcopter_hook_onedof.planning.hook_tip_continuous import HermiteSegment
from quadcopter_hook_onedof.planning.phase1_geometry import object_id
from quadcopter_hook_onedof.planning.phase1_trajectory import append_lift
from quadcopter_hook_onedof.tests.run_phase1_revision import CONTROL_DT, LIFT_DX, LIFT_DZ, LIFT_TIME
from quadcopter_hook_onedof.tests.run_phase21_contact import read_npz
from quadcopter_hook_onedof.tests.run_phase22_approx import FINE_STEP, STEP, TAU
from quadcopter_hook_onedof.tests.run_phase23_boundary import plane_crossing, reference_plans
from quadcopter_hook_onedof.tests.run_phase24_maneuver import reference_screen


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "results/g3_disturbed_grasping_20261208"
SEED = 20261208
LEVELS = [
    ("A", "0", 0., 10), ("A", "1", 3., 20), ("A", "2", 5., 20), ("A", "3", 8., 20),
    ("B", "moderate", .05, 10), ("B", "strong", .10, 10),
]
START = round(.70 * TP, 12)
END = round(START + .20, 12)
IMPACT_WINDOW = .020


def frozen_sources():
    root = HERE.parent
    paths = {
        "g3_model": APERTURE / "models/G3.xml", "nominal_state": APERTURE / "reference/G3_initial.npz",
        "nominal_com_reference": APERTURE / "reference/G3_com_command.npz",
        "nominal_ht_reference": APERTURE / "reference/G3_ht_command.npz",
        "initial_samples": PREVIOUS / "paired_samples.csv", "success_protocol": PREVIOUS / "protocol.json",
        "base_controller": root / "ctrl/GeomControl.py", "robust_controller": root / "ctrl/RobustGeomControl.py",
        "reference_planning": HERE / "run_phase23_boundary.py",
        "approx_reconstruction": root / "planning/phase22_approx.py",
        "reference_lift": root / "planning/phase1_trajectory.py",
        "level_zero_metrics": APERTURE / "paired_dynamic.csv",
    }
    paths.update({f"level_zero_{method}_{i:02d}": APERTURE / "raw" / f"G3_{method}_{i:02d}_dynamic.npz"
                  for method in DYNAMIC for i in range(1, 11)})
    return {key: {"path": str(path.relative_to(root)), "sha256": sha256(path)} for key, path in paths.items()}


def prepare(output):
    output.mkdir(parents=True, exist_ok=False)
    (output / "raw").mkdir()
    (output / "references").mkdir()
    rows = read_rows(PREVIOUS / "paired_samples.csv")[:20]
    assert [int(row["trial"]) for row in rows] == list(range(1, 21))
    write_rows(output / "initial_samples.csv", rows)
    streams = np.random.SeedSequence(SEED).spawn(2)
    a = np.random.default_rng(streams[0]).uniform(-1., 1., (20, 2))
    b = np.random.default_rng(streams[1]).uniform(-1., 1., (10, 2))
    disturbances = []
    for experiment, level, magnitude, n in LEVELS:
        for i in range(n):
            u, v = (a[i] if experiment == "A" and level != "0" else b[i] if experiment == "B" else (0., 0.))
            dy, dz = (magnitude * u, magnitude * v) if experiment == "A" else (0., 0.)
            fx, fz = (magnitude * u, magnitude * v) if experiment == "B" else (0., 0.)
            disturbances.append({"experiment": experiment, "level": level, "trial": i + 1,
                                 "unit_component_1": u, "unit_component_2": v,
                                 "estimate_dy_mm": dy, "estimate_dz_mm": dz, "fx_N": fx, "fz_N": fz,
                                 "child_seed": rows[i]["child_seed"]})
    disturbance_path = output / "disturbance_samples.csv"
    write_rows(disturbance_path, disturbances)
    model, _, target, _, _, _, _, _ = experiment_setup(open_version(APERTURE, "G3"))
    drone = object_id(model, "body", "drone")
    protocol = {
        "geometry": "G3", "radius_mm": target.radius * 1000, "true_target_center_m": target.center.tolist(),
        "distance_m": 1., "terminal_velocity_mps": 1.5, "terminal_acceleration_mps2": 0.,
        "approach_time_s": TP, "physics_step_s": STEP, "recheck_step_s": FINE_STEP,
        "controller_period_s": CONTROL_DT, "solref": [TAU, 1], "mujoco": mujoco.__version__,
        "methods": {method: METHODS[method] for method in DYNAMIC},
        "initial_states": "First 20 frozen initial states; use prefixes of 10 where needed",
        "seed": SEED, "random_protocol": "SeedSequence.spawn(2), default_rng, independent uniform standardized "
        "components, same standardized samples across the levels of each experiment",
        "levels": [{"experiment": x, "level": level, "amplitude": magnitude, "pairs": n}
                   for x, level, magnitude, n in LEVELS],
        "target_estimate": "Only the terminal planning target is biased. x-z planners are unchanged; both methods use "
        "the same zero-end-velocity/acceleration y quintic, composed with the planar solution. "
        "Lift is rebuilt from the biased terminal reference PVA. True target/body states are frozen.",
        "force_pulse_start_s": START, "force_pulse_end_s": END, "force_pulse_duration_s": .2,
        "force_pulse_application": "World x and z at aircraft body COM, zero body torque, half-open time interval",
        "drone_body_mass_kg": model.body_mass[drone], "airborne_subtree_mass_kg": model.body_subtreemass[drone],
        "airborne_hover_thrust_N": -model.opt.gravity[2] * model.body_subtreemass[drone],
        "thrust_actuator_upper_N": model.actuator_ctrlrange[0, 1],
        "first_contact_peak_window_s": IMPACT_WINDOW,
        "tracking_flag": "Precontact-or-approach CoM RMSE > 2 times the maximum "
                         "for that method in the frozen level-zero cohort; diagnostic only",
        "penetration_flags_mm": [1., 5.],
        "sample_hashes": {"initial_samples.csv": sha256(output / "initial_samples.csv"),
                          "disturbance_samples.csv": sha256(disturbance_path)},
        "sources": frozen_sources(),
    }
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")


def add_lateral(plan, lateral):
    """Compose the shared lateral PVA without passing a nonplanar input to Approx."""
    result = dict(plan)
    derivative_order = {"pos": 0, "vel": 1, "acc": 2, "jerk": 3, "snap": 4}
    for prefix in ("com", "tip", "end"):
        for suffix, i in derivative_order.items():
            key = f"{prefix}_{suffix}"
            if key in plan:
                result[key] = plan[key].copy()
                result[key][:, 1] += lateral[i, :, 1]
    if "tip_all_derivatives" in plan:
        result["tip_all_derivatives"] = plan["tip_all_derivatives"] + lateral
    return result


def estimated_references(setup, delta):
    model, geometry, truth, initial, _, _, _, _ = setup
    estimate = truth.center + [0., delta[0], delta[1]]
    planar = replace(truth, center=truth.center + [0., 0., delta[1]])
    sampled, dense, _ = reference_plans(model, initial, geometry, planar, duration=TP,
                                        terminal_ax=0., methods=tuple(DYNAMIC.values()))
    start, end = np.zeros((3, 3)), np.zeros((3, 3))
    end[0, 1] = delta[0]
    lateral = HermiteSegment("common lateral target estimate", TP, start, end)
    commands, diagnostics, screens = {}, {}, {}
    for method, key in DYNAMIC.items():
        sampled_plan = add_lateral(sampled[key], lateral.evaluate(sampled[key]["time"], order=6))
        dense_plan = add_lateral(dense[key], lateral.evaluate(dense[key]["time"], order=6))
        full = append_lift(sampled_plan, CONTROL_DT, LIFT_TIME, LIFT_DX, LIFT_DZ)
        screens[method] = reference_screen(model, dense_plan, sampled_plan, full, {"method_key": method})
        tip_target = (sampled_plan["tip_pos"][-1] if method == "ht" else
                      sampled_plan["com_pos"][-1] + initial.tip[0] - initial.quad[0])
        np.testing.assert_allclose(tip_target, estimate, atol=1e-12, rtol=0)
        np.testing.assert_allclose(full["com_pos"][len(sampled_plan["time"])-1:, 1],
                                   full["com_pos"][len(sampled_plan["time"])-1, 1], atol=1e-12, rtol=0)
        commands[method], diagnostics[method] = full, dense_plan
    return estimate, commands, diagnostics, screens


def peak_tracking(raw, stop):
    t, pos = clip(raw["time"], raw["com"], stop)
    ref = np.column_stack([np.interp(t, raw["ref_time"], line) for line in raw["ref_com_pos"].T])
    delta2 = np.sum((pos - ref)**2, axis=1)
    return 1000 * np.sqrt(trapezoid(delta2, t) / t[-1]) if len(t) > 1 else None


def first_contact_details(raw, first):
    if first is None:
        return None, None
    i = np.argmin(abs(raw["time"] - first))
    hits = (raw["contact_step"] == i) if "contact_step" in raw else np.zeros(0, dtype=bool)
    if np.any(hits):
        pair = raw["geom_pair"][hits]
        indexes = np.flatnonzero(hits)[np.isin(pair[:, 0], raw["hook_geom_ids"]) &
                                       np.isin(pair[:, 1], raw["payload_geom_ids"])]
    else:
        indexes = np.empty(0, dtype=int)
    if not len(indexes):
        return i, None
    # Strongest simultaneously active hook-to-hook contact at the first event.
    winner = indexes[np.argmax(raw["contact_force_local"][indexes, 0])]
    return i, winner


def metrics(raw, row, method, source, truth, limit, dt, feasible=True):
    result = trial_metrics(raw, int(row["trial"]), method, source)
    crossing = plane_crossing(raw)
    radius = 1000 * truth.radius
    radial = 1000 * np.linalg.norm(crossing["disk_relative"][1:]) if crossing else None
    inside = radial <= radius if crossing else None
    first = result["first_hook_contact_s"]
    before = (crossing["time"] <= first if first is not None else True) if crossing else None
    i, hit = first_contact_details(raw, first)
    force = np.linalg.norm(raw["contact_force"], axis=1)
    peak = int(np.argmax(force))
    peak_time = float(raw["time"][peak]) if force[peak] > 0. else None
    # An aborted lift may transiently leave the ground. Record this independently
    # of the success-qualified task completion time.
    lift = confirmed_crossing(raw["time"], raw["load_ground_clearance"], .001)
    if lift is None:
        rise = np.flatnonzero(raw["load_ground_clearance"] >= .001)
        lift = float(raw["time"][rise[0]]) if len(rise) else None
    if peak_time is None:
        peak_phase = "no_contact_force"
    elif first is None or peak_time < first - 1e-12:
        peak_phase = "other_carrier_payload_contact"
    elif peak_time - first <= IMPACT_WINDOW + 1e-12:
        peak_phase = "first_impact"
    elif lift is None or peak_time < lift:
        peak_phase = "subsequent_engagement"
    else:
        peak_phase = "lifting"
    rmse = peak_tracking(raw, min(TP, first if first is not None else TP, raw["time"][-1]))
    penetration = result["max_penetration_full_rollout_mm"]
    point = None
    pair = ""
    if hit is not None:
        # Payload body orientation also applies to its fixed child hook.
        rotation = Rotation.from_quat(np.roll(raw["qpos"][i, 11:15], -1))
        point = rotation.inv().apply(raw["position_world"][hit] - raw["target_center"][i])
        pair = "/".join(raw["geom_names"][raw["geom_pair"][hit]])
    outside_contact = bool(point is not None and point[0] < 0. and
                           np.linalg.norm(point[1:]) > truth.opening_radius and
                           (crossing is None or not before))
    # Contact location is geometric evidence, not a collision-mode classifier.
    flags = []
    if crossing is None:
        flags.append("no forward crossing")
    elif not inside:
        flags.append("first crossing outside effective disk")
    if outside_contact:
        flags.append("first contact upstream outside aperture projection")
    if inside and before and not result["success"] and result["contact_fraction_final"] <= .8 and first is not None:
        flags.append("post-entry loss or intermittent hook contact")
    if rmse is not None and limit is not None and rmse > limit:
        flags.append("elevated precontact CoM tracking error")
    if penetration > 1.0:
        flags.append("penetration > 1 mm")
    if penetration > 5.0:
        flags.append("penetration > 5 mm")
    if result["warning_count"]:
        flags.append("MuJoCo numerical warning")
    if not result["success"]:
        if first is None:
            mechanism = "no hook-to-hook contact"
        elif crossing is None or not inside:
            mechanism = ("outside opening or not captured before impact" if not before else
                         "upstream/outside passage followed by hook contact")
        elif result["contact_fraction_final"] <= .8:
            mechanism = "hook contact lost or intermittent after measured crossing"
        elif result["contact_fraction_after_planned_lift"] < .8:
            mechanism = "early hook contact duty below success threshold"
        else:
            mechanism = result["primary_failure"]
    else:
        mechanism = ""
    return {**row, **result, "step_ms": 1000 * dt, "reference_feasible": bool(feasible),
            "real_crossing_time_s": crossing["time"] if crossing else None,
            "real_crossing_y_mm": 1000 * crossing["disk_relative"][1] if crossing else None,
            "real_crossing_z_mm": 1000 * crossing["disk_relative"][2] if crossing else None,
            "real_crossing_radial_mm": radial, "geometric_margin_mm": radius - radial if radial is not None else None,
            "geometry_entry": inside, "crossing_at_or_before_first_contact": before,
            "first_contact_pair": pair, "first_contact_local_x_mm": 1000 * point[0] if point is not None else None,
            "first_contact_local_y_mm": 1000 * point[1] if point is not None else None,
            "first_contact_local_z_mm": 1000 * point[2] if point is not None else None,
            "first_contact_joint_deg": np.degrees(raw["alpha"][i]) if i is not None else None,
            "first_contact_rod_deg": np.degrees(raw["beta"][i]) if i is not None else None,
            "first_contact_relative_hook_rotation_deg": np.degrees(
                Rotation.from_matrix(raw["hook_relative_rotation"][i].reshape(3, 3)).magnitude()) if i is not None else None,
            "first_contact_tip_vy_mps": raw["tip_vel"][i, 1] if i is not None else None,
            "first_contact_tip_vz_mps": raw["tip_vel"][i, 2] if i is not None else None,
            "first_contact_payload_force_N": force[i] if i is not None else None,
            "peak_contact_force_full_N": force[peak], "peak_contact_force_time_s": peak_time,
            "peak_contact_force_phase": peak_phase, "peak_abs_joint_full_deg": np.max(abs(np.degrees(raw["alpha"]))),
            "lift_onset_for_force_phase_s": lift, "precontact_com_rmse_mm": rmse,
            "precontact_tracking_flag_threshold_mm": limit, "outside_contact_evidence": outside_contact,
            "failure_mechanism": mechanism, "diagnostic_flags": " | ".join(flags)}


def force_audit(model, nominal):
    """Check wrench units and point of application through the local model."""
    data = mujoco.MjData(model)
    data.qpos[:] = nominal["qpos"]
    data.qvel[:] = nominal["qvel"]
    data.ctrl[:] = nominal["control"]
    drone = object_id(model, "body", "drone")
    mujoco.mj_forward(model, data)
    base = data.qacc[:6].copy()
    fields = {}
    probes = {"x": [.10, 0., 0.], "z": [0., 0., .10]}
    for axis, force in probes.items():
        data.xfrc_applied[drone, :3] = force
        mujoco.mj_forward(model, data)
        fields[axis] = {"force_world_N": force, "torque_world_Nm": data.xfrc_applied[drone, 3:].tolist(),
                        "free_joint_acceleration_change": (data.qacc[:6] - base).tolist()}
    return fields


def level_zero(output, disturbances, truth, nominal_refs):
    pending = []
    maxi = {k: 0. for k in DYNAMIC}
    for row in disturbances:
        if row["experiment"] != "A" or row["level"] != "0":
            continue
        for method in DYNAMIC:
            name = f"G3_{method}_{int(row['trial']):02d}_dynamic.npz"
            path = APERTURE / "raw" / name
            raw = read_npz(path)
            first = np.flatnonzero(raw["hook_contact"])
            stop = min(TP, raw["time"][first[0]] if len(first) else TP)
            maxi[method] = max(maxi[method], peak_tracking(raw, stop))
            pending.append((row, method, path))
    threshold = {method: 2 * value for method, value in maxi.items()}
    result = []
    for row, method, path in pending:
        raw = read_npz(path)
        measured = metrics(raw, row, method, str(path.relative_to(HERE.parent)), truth,
                           threshold[method], STEP)
        result.append({**measured, "record_source": "reused G3 archive",
                       "reference_source": nominal_refs[method]})
    audited_path = output / "tracking_diagnostic_thresholds.json"
    audited_path.write_text(json.dumps(threshold, indent=2) + "\n")
    return result, threshold


_WORKER = {}


def initialize(output):
    protocol = json.loads((output / "protocol.json").read_text())
    if protocol["mujoco"] != mujoco.__version__ or mujoco.__version__ != "2.1.5":
        raise ValueError("Use frozen MuJoCo 2.1.5")
    for name, digest in protocol["sample_hashes"].items():
        if sha256(output / name) != digest:
            raise ValueError(f"Frozen samples changed: {name}")
    model, geometry, truth, initial, nominal, full, dense, screen = experiment_setup(open_version(APERTURE, "G3"))
    for method in DYNAMIC:
        old = read_npz(APERTURE / "reference" / f"G3_{method}_command.npz")
        for field in ("time", "com_pos", "com_vel", "com_acc"):
            np.testing.assert_array_equal(old[field], full[method][field])
    old = read_npz(APERTURE / "reference/G3_initial.npz")
    for key in old:
        np.testing.assert_array_equal(old[key], nominal[key])
    np.testing.assert_allclose(truth.center, protocol["true_target_center_m"], atol=1e-13, rtol=0)
    np.testing.assert_allclose(model.pair_solref, np.tile([TAU, 1.], (40, 1)), atol=0, rtol=0)
    _WORKER.update(output=output, setup=(model, geometry, truth, initial, nominal, full, dense, screen),
                   inputs={int(r["trial"]): r for r in read_rows(output / "initial_samples.csv")},
                   threshold=json.loads((output / "tracking_diagnostic_thresholds.json").read_text()),
                   contact=contacts())


def worker(job):
    row, dt = job
    w = _WORKER
    output = w["output"]
    model, geometry, truth, _, nominal, full, _, screen = w["setup"]
    model.opt.timestep = dt
    name = f"{row['experiment']}{row['level']}_{int(row['trial']):02d}"
    nominal_path = {m: str((APERTURE / "reference" / f"G3_{m}_command.npz").relative_to(HERE.parent))
                    for m in DYNAMIC}
    feasibility = {method: screen[method]["feasible"] for method in DYNAMIC}
    estimated = truth.center
    if row["experiment"] == "A":
        biased = 0.001 * np.array([float(row["estimate_dy_mm"]), float(row["estimate_dz_mm"])])
        nominal_path = {method: f"references/{name}_{method}.npz" for method in DYNAMIC}
        if dt == STEP:
            estimated, full, diagnostics, screens = estimated_references(w["setup"], biased)
            for method in DYNAMIC:
                feasibility[method] = screens[method]["feasible"]
                save(output / nominal_path[method], {**full[method], "estimated_target_center_m": estimated,
                     "true_target_center_m": truth.center, "reference_feasible": feasibility[method],
                     "reference_screen_json": json.dumps(screens[method]),
                     "dense_approach_time_s": diagnostics[method]["time"],
                     **{f"dense_com_{axis}": diagnostics[method][f"com_{axis}"] for axis in ("pos", "vel", "acc")}})
        else:
            full = {m: read_npz(output / nominal_path[m]) for m in DYNAMIC}
            estimated = full["com"]["estimated_target_center_m"]
            feasibility = {m: full[m]["reference_feasible"].item() for m in DYNAMIC}
        pulse = None
    else:
        pulse = (START, END, [float(row["fx_N"]), 0., float(row["fz_N"])])
    outcome = []
    for method in DYNAMIC:
        file = f"{name}_{method}_{1000 * dt:g}ms.npz"
        raw = simulate(model, geometry, nominal, full[method], None, w["contact"],
                       w["inputs"][int(row["trial"])], force_pulse=pulse, record_all_contacts=True)
        raw.update(estimated_target_center_m=estimated, true_initial_target_center_m=truth.center,
                   reference_source=nominal_path[method], disturbance_json=json.dumps(row), step_s=dt)
        save(output / "raw" / file, raw)
        outcome.append({**metrics(raw, row, method, f"raw/{file}", truth, w["threshold"][method],
                                  dt, feasibility[method]), "record_source": "simulated",
                        "reference_source": nominal_path[method]})
    return outcome


def pair_outcomes(rows):
    pairs = {}
    for row in rows:
        key = (row["experiment"], str(row["level"]), int(row["trial"]))
        found = pairs.setdefault(key, {})
        if row["method_key"] in found:
            raise ValueError(f"Duplicate {key}")
        found[row["method_key"]] = row
    result = {}
    for key, values in pairs.items():
        if set(values) != set(DYNAMIC):
            raise ValueError(f"Incomplete pair {key}")
        c, h = [values[m]["success"] for m in DYNAMIC]
        result[key] = "both_success" if c and h else "com_only" if c else "ht_only" if h else "both_fail"
    return result


def summarize(output, outcomes, refined):
    paired = pair_outcomes(outcomes)
    verified = pair_outcomes(refined)
    write_rows(output / "paired_outcomes.csv", [
        {"experiment": key[0], "level": key[1], "trial": key[2], "outcome_0p5ms": label,
         "outcome_0p25ms": verified.get(key)}
        for key, label in paired.items()])
    level_results, pair_count = [], []
    for e, level, _, n in LEVELS:
        counts = Counter(v for k, v in paired.items() if k[:2] == (e, level))
        assert sum(counts.values()) == n
        pair_count.append({"experiment": e, "level": level, "pair_count": n, **{
            key: counts[key] for key in ("both_success", "com_only", "ht_only", "both_fail")}})
        for method in DYNAMIC:
            rows = [r for r in outcomes if r["experiment"] == e and str(r["level"]) == level
                    and r["method_key"] == method]
            assert len(rows) == n
            crossed = sum(r["geometry_entry"] is not None for r in rows)
            ins = sum(r["geometry_entry"] is not None and r["geometry_entry"] for r in rows)
            count = sum(r["success"] for r in rows)
            summary = {"experiment": e, "level": level, "method_key": method, "method": METHODS[method],
                       "n": n, "success_n": count, "success_rate_pct": 100 * count / n,
                       "crossing_valid_n": crossed, "geometry_entry_n": ins,
                       "geometry_entry_pct_all": 100 * ins / n,
                       "geometry_entry_pct_given_crossing": 100 * ins / crossed if crossed else None,
                       "disk_entry_no_later_than_first_contact_n": sum(bool(r["geometry_entry"]) and
                                                                      bool(r["crossing_at_or_before_first_contact"])
                                                                      for r in rows)}
            for key in ("real_crossing_radial_mm", "geometric_margin_mm", "first_contact_tip_speed_mps",
                        "peak_contact_force_full_N", "peak_abs_joint_full_deg",
                        "max_penetration_full_rollout_mm", "total_s"):
                values = [r[key] for r in rows if r[key] is not None]
                summary[f"{key}_mean"] = float(np.mean(values)) if values else None
                summary[f"{key}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
                summary[f"{key}_n"] = len(values)
            phases = Counter(r["peak_contact_force_phase"] for r in rows)
            for name in ("first_impact", "subsequent_engagement", "lifting", "no_contact_force",
                         "other_carrier_payload_contact"):
                summary[f"peak_phase_{name}_n"] = phases[name]
            level_results.append(summary)
    write_rows(output / "statistics.csv", level_results)
    write_rows(output / "paired_summary.csv", pair_count)
    write_rows(output / "trials.csv", outcomes)
    if refined:
        write_rows(output / "recheck_trials.csv", refined)
    else:
        (output / "recheck_trials.csv").write_text(",".join(outcomes[0]) + "\n")
    comparison = []
    for key, fine in verified.items():
        for method in DYNAMIC:
            old = next(r for r in outcomes if (r["experiment"], str(r["level"]), int(r["trial"])) == key
                       and r["method_key"] == method)
            new = next(r for r in refined if (r["experiment"], str(r["level"]), int(r["trial"])) == key
                       and r["method_key"] == method)
            r = {"experiment": key[0], "level": key[1], "trial": key[2], "method_key": method,
                 "outcome_0p5ms": paired[key], "outcome_0p25ms": fine}
            for metric in ("success", "geometry_entry", "real_crossing_radial_mm", "first_hook_contact_s",
                           "first_contact_tip_speed_mps", "peak_contact_force_full_N",
                           "max_penetration_full_rollout_mm", "peak_abs_joint_full_deg", "total_s",
                           "failure_mechanism", "source_npz"):
                r[f"{metric}_0p5ms"], r[f"{metric}_0p25ms"] = old[metric], new[metric]
            comparison.append(r)
    if comparison:
        write_rows(output / "recheck_comparison.csv", comparison)
    else:
        (output / "recheck_comparison.csv").write_text("experiment,level,trial,method_key,outcome_0p5ms,outcome_0p25ms\n")
    return pair_count


def run(output, workers):
    protocol = json.loads((output / "protocol.json").read_text())
    if protocol["sources"] != frozen_sources():
        raise ValueError("Frozen source changed since preparation")
    setup = experiment_setup(open_version(APERTURE, "G3"))
    (output / "force_application_audit.json").write_text(json.dumps(force_audit(setup[0], setup[4]), indent=2) + "\n")
    samples = read_rows(output / "disturbance_samples.csv")
    nominal_refs = {m: protocol["sources"][f"nominal_{m}_reference"]["path"] for m in DYNAMIC}
    outcomes, _ = level_zero(output, samples, setup[2], nominal_refs)
    lookup = {(row["experiment"], row["level"], int(row["trial"])): row for row in samples}
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize, initargs=(output,)) as pool:
        jobs = [(row, STEP) for row in samples if row["level"] != "0"]
        for i, result in enumerate(pool.map(worker, jobs), 1):
            outcomes.extend(result)
            print(f"primary pair {i}/{len(jobs)}", flush=True)
        discordance = [key for key, label in pair_outcomes(outcomes).items() if label in ("com_only", "ht_only")]
        refined = []
        for i, result in enumerate(pool.map(worker, [(lookup[key], FINE_STEP) for key in discordance]), 1):
            refined.extend(result)
            print(f"recheck pair {i}/{len(discordance)}", flush=True)
    print(json.dumps(summarize(output, outcomes, refined), indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.output)
    else:
        run(args.output, args.workers)
