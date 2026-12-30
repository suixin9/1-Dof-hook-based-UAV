"""C0: true target X/Z position-error screening with the frozen A3-Extended task.

Run from the repository parent:
    /home/sx/hook_env/bin/python -m quadcopter_hook_onedof.tests.validate_target_position_c0 --pilot
    /home/sx/hook_env/bin/python -m quadcopter_hook_onedof.tests.validate_target_position_c0
"""

import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from quadcopter_hook_onedof.ctrl.RobustGeomControl import RobustGeomControl
from quadcopter_hook_onedof.tests import validate_local_contact_phase as b0
from quadcopter_hook_onedof.tests.analyze_contact_load_b2 import _force_metrics
from quadcopter_hook_onedof.tests.audit_hook_geometry import (
    _body, _contacts, _fresh, _site, _record, _plot_snapshot,
)
from quadcopter_hook_onedof.tests.run_experiment1_contact_controllability import perturbations
from quadcopter_hook_onedof.tests.test_hook_capture_phase2 import _escape_margin_from_payload_frame
from quadcopter_hook_onedof.tests.test_hook_tip_flatness_phase1 import DT
from quadcopter_hook_onedof.tests.test_preimpact_state_transportation import (
    CONTACT_SUCCESS_RATIO, FIRST_PEAK_WINDOW_S,
)
from quadcopter_hook_onedof.tests.validate_dynamic_inner_entry import (
    OUT as A3_OUT, _reference, _repair_reference, _sample, _longest_true_span,
)


OUT = Path(__file__).parent / "results" / "target_position_uncertainty_c0_20261112"
SHORT_END_S = 4.8
STEP_S = .0005
SEEDS = (2, 3, 4)  # None of these were used in the B4 fitting exercise.
OFFSETS_MM = ((0, 0), (-20, 0), (-10, 0), (10, 0), (20, 0),
              (0, -20), (0, -10), (0, 10), (0, 20))
PILOT = ((2, 0, 0), (2, 0, -20), (2, 0, 20))
FULL_REPRESENTATIVE = ((2, 0, 0), (2, 20, 0), (2, 0, -20),
                       (2, 0, -10), (2, 0, 10), (2, 0, 20))
FULL_END_S = 13.39


def _offset_tag(value):
    """Filename-safe signed millimetre tag; preserves existing integer names."""
    return f"{float(value):+g}"


def _write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _point_velocity(model, data, point, body):
    jac = np.zeros((3, model.nv)); rot = np.zeros_like(jac)
    mujoco.mj_jac(model, data, jac, rot, point, body)
    return jac @ data.qvel


def _initial_setup():
    OUT.mkdir(parents=True, exist_ok=True)
    source = A3_OUT / "consistent_mass_harder.xml"
    target = OUT / "consistent_mass_harder.xml"
    shutil.copy2(source, target)
    if hashlib.sha256(target.read_bytes()).digest() != hashlib.sha256(source.read_bytes()).digest():
        raise RuntimeError("Frozen model copy mismatch")
    for dz in (-20, -10, 0, 10, 20):
        support = OUT/f"support_z{dz:+d}mm.xml"
        if dz == 0:
            shutil.copy2(target, support)
        else:
            tree = ET.parse(target)
            plane = tree.getroot().find("./worldbody/geom[@type='plane']")
            if plane is None:
                raise RuntimeError("Missing target support plane")
            plane.set("pos", f"0 0 {dz/1000.:.6f}")
            tree.write(support, encoding="unicode", xml_declaration=True)
        check = mujoco.MjModel.from_xml_path(str(support))
        plane_id = next(i for i in range(check.ngeom)
                        if check.geom_type[i] == mujoco.mjtGeom.mjGEOM_PLANE)
        data = mujoco.MjData(check)
        mujoco.mj_forward(check, data)
        if abs(float(data.geom_xpos[plane_id, 2])-dz/1000.) > 1e-12:
            raise RuntimeError(f"Compiled support height mismatch: {dz} mm")
    reference, _ = _repair_reference(_reference())
    with np.load(A3_OUT / "reference_repaired.npz") as saved:
        for key in ("pos_ref", "vel_ref", "acc_ref", "yaw_ref"):
            if not np.array_equal(reference[key], saved[key]):
                raise RuntimeError(f"Frozen A3 reference mismatch: {key}")
    return target, reference


def _run_short(seed_index, dx_mm, dz_mm, model_path, reference, end_s=SHORT_END_S):
    full = end_s > SHORT_END_S+1e-9
    name = (f"seed{seed_index}_x{_offset_tag(dx_mm)}mm_z{_offset_tag(dz_mm)}mm" +
            ("_full" if full else ""))
    _, random_seed, disturbance = perturbations()[seed_index]
    model = mujoco.MjModel.from_xml_path(str(model_path))
    model.opt.timestep = STEP_S
    floor = next(i for i in range(model.ngeom)
                 if model.geom_type[i] == mujoco.mjtGeom.mjGEOM_PLANE)
    if int(model.geom_bodyid[floor]) != 0 or abs(float(model.geom_pos[floor, 2])-
                                                dz_mm/1000.) > 1e-12:
        raise RuntimeError("Compiled support plane differs from target offset")
    data = mujoco.MjData(model)
    mujoco.mj_step(model, data)
    controller = RobustGeomControl(model, data, drone_type="large_quad")
    base_mass = controller.mass
    pos, vel, acc = (reference[k] for k in ("pos_ref", "vel_ref", "acc_ref"))
    yaw, modes = reference["yaw_ref"], reference["ctrl_type"]
    drone_quat = np.roll(Rotation.from_euler(
        "xyz", [0, disturbance["theta"], yaw[0]]).as_quat(), 1)
    data.qpos[:8] = np.hstack((pos[0] + disturbance["drone_pos"],
                              drone_quat, disturbance["alpha"]))
    data.qpos[8:] = np.hstack((reference["init_pos_load"][:2] +
                              np.asarray([dx_mm/1000., 0.]), dz_mm/1000.,
                              np.roll(Rotation.from_euler("xyz", [0, 0,
                                  reference["init_yaw_load"]]).as_quat(), 1)))
    data.qvel[:] = 0.
    data.qvel[:3] = disturbance["drone_vel"]
    data.time = 0.
    mujoco.mj_forward(model, data)
    initial_load_qpos = data.qpos[8:15].copy()
    stride = int(round(DT/STEP_S))
    n_steps = int(round(end_s/STEP_S))
    controls = []; trace = []; force_rows = []
    first = None; first_detection_s = None; load_at_3p9 = None
    min_control_thrust = np.inf; max_control_fraction = 0.
    max_hook_penetration = 0.
    physics_time = []; detected_history = []; margin_history = []
    for step in range(n_steps):
        index = min(step//stride, len(pos)-1)
        mode = modes[index]
        if step % stride == 0:
            controller.mass = base_mass+(float(mode[-5:]) if "geom_load" in mode else 0.)
            data.ctrl[:] = controller.compute_pos_control(
                data.qpos[:3].copy(), data.xquat[1].copy(), data.qvel[:3].copy(),
                data.sensordata[:3].copy(), pos[index], target_vel=vel[index],
                target_acc=acc[index], target_rpy=np.array([0., 0., yaw[index]]))
            fraction = np.abs(data.ctrl)/np.max(np.abs(model.actuator_ctrlrange), axis=1)
            max_control_fraction = max(max_control_fraction, float(np.max(fraction)))
            min_control_thrust = min(min_control_thrust, float(data.ctrl[0]))
            if np.any(fraction > 1+1e-10):
                raise RuntimeError(f"Control limit exceeded: {name}")
            if step >= int(round(3.8/STEP_S)):
                controls.append({"time_s": float(data.time), "mode": mode,
                                 "ref_position_xyz_m": json.dumps(pos[index].tolist()),
                                 "ref_velocity_xyz_mps": json.dumps(vel[index].tolist()),
                                 "ref_acceleration_xyz_mps2": json.dumps(acc[index].tolist()),
                                 "thrust_n": float(data.ctrl[0]),
                                 "roll_nm": float(data.ctrl[1]),
                                 "pitch_nm": float(data.ctrl[2]),
                                 "yaw_nm": float(data.ctrl[3]),
                                 "fraction_of_xml_limit": float(np.max(fraction))})
        pre_qpos = data.qpos.copy(); pre_qvel = data.qvel.copy()
        pre_t = float(data.time); pre_control = data.ctrl.copy()
        if load_at_3p9 is None and pre_t >= 3.9-STEP_S/2:
            load_at_3p9 = {"qpos_xyz_m": pre_qpos[8:11].tolist(),
                           "qvel_xyz_mps": pre_qvel[7:10].tolist()}
        mujoco.mj_step(model, data)
        contacts = _contacts(model, data)
        hook = [c for c in contacts if c["kind"] == "hook_hook"]
        detected = any(
            (int(model.geom_bodyid[c.geom1]) == _body(model, "hook0") and
             int(model.geom_bodyid[c.geom2]) in (_body(model, "hook1"), _body(model, "load1"))) or
            (int(model.geom_bodyid[c.geom2]) == _body(model, "hook0") and
             int(model.geom_bodyid[c.geom1]) in (_body(model, "hook1"), _body(model, "load1")))
            for c in data.contact[:data.ncon])
        if first_detection_s is None and detected:
            first_detection_s = float(data.time)
        if full:
            target_body = _body(model, "hook1")
            target_rotation = data.xmat[target_body].reshape(3, 3)
            tip_delta = target_rotation.T@(
                data.site_xpos[_site(model, "hook0_tip")]-
                data.site_xpos[_site(model, "payload_hook_point")])
            physics_time.append(float(data.time))
            detected_history.append(detected)
            margin_history.append(_escape_margin_from_payload_frame(tip_delta))
        if first is None and hook:
            fresh = _fresh(model, pre_qpos, pre_qvel, pre_t, pre_control)
            exact = [c for c in _contacts(model, fresh) if c["kind"] == "hook_hook"]
            if exact:
                contact = max(exact, key=lambda c: c["normal_force_n"])
                point = np.asarray(contact["point_m"])
                normal = np.asarray(contact["normal_geom1_to_geom2_world"])
                if int(model.geom_bodyid[contact["geom1_id"]]) != _body(model, "hook0"):
                    normal = -normal
                relative = _point_velocity(model, fresh, point, _body(model, "hook1")) - \
                           _point_velocity(model, fresh, point, _body(model, "hook0"))
                nvel = float(normal@relative)
                target_body = _body(model, "hook1")
                target_rotation = fresh.xmat[target_body].reshape(3, 3)
                first = {"first_physical_contact_s": pre_t,
                         "first_contact_pair": f"{contact['hook_geom_id']}/{contact['payload_geom_id']}",
                         "first_contact_point_world_m": point.tolist(),
                         "first_contact_point_target_hook_m": (
                             target_rotation.T@(point-fresh.xpos[target_body])).tolist(),
                         "first_contact_normal_world": normal.tolist(),
                         "first_contact_normal_target_hook": (target_rotation.T@normal).tolist(),
                         "first_contact_normal_closing_speed_mps": -nvel,
                         "first_contact_tangential_speed_mps": float(np.linalg.norm(relative-nvel*normal)),
                         "first_contact_hinge_angle_rad": float(pre_qpos[7]),
                         "first_contact_hinge_rate_rad_s": float(pre_qvel[6]),
                         "first_contact_normal_force_n": float(contact["normal_force_n"]),
                         "first_contact_penetration_mm": max(0., -float(contact["distance_m"])*1000),
                         "first_contact_tracking_position_error_m": float(np.linalg.norm(pre_qpos[:3]-pos[index])),
                         "first_contact_tracking_velocity_error_mps": float(np.linalg.norm(pre_qvel[:3]-vel[index])),
                         "first_contact_preimpact_qpos": pre_qpos.tolist(),
                         "first_contact_preimpact_qvel": pre_qvel.tolist(),
                         "first_contact_control": pre_control.tolist()}
        force = _force_metrics(contacts) if pre_t >= 4.0-1e-9 else None
        if force is not None:
            max_hook_penetration = max(max_hook_penetration, force["max_contact_penetration_mm"])
            if pre_t < 4.8-1e-9:
                force_rows.append({"time_s": pre_t, **force})
        current_t = float(data.time)
        sample_stride = int(round((.005 if current_t > 4.8+1e-9 else .001)/STEP_S))
        if (step+1) % sample_stride == 0 and pre_t >= 4.0-1e-9:
            fresh = _fresh(model, data.qpos.copy(), data.qvel.copy(),
                           float(data.time), data.ctrl.copy())
            row = _sample(model, fresh, float(data.time), mode)
            row.update({"tracking_position_error_m": float(np.linalg.norm(data.qpos[:3]-pos[index])),
                        "tracking_velocity_error_mps": float(np.linalg.norm(data.qvel[:3]-vel[index])),
                        "load_x_m": float(data.qpos[8]),
                        "load_y_m": float(data.qpos[9])})
            trace.append(row)
    _write_csv(OUT/f"{name}_controls.csv", controls)
    _write_csv(OUT/f"{name}_trace.csv", trace)
    _write_csv(OUT/f"{name}_physics_force.csv", force_rows)
    inner = [r for r in trace if r["inner_region"]]
    entry = float(inner[0]["time_s"]) if inner else np.nan
    first_t = float(first["first_physical_contact_s"]) if first else np.nan
    after_first = [r for r in trace if np.isfinite(first_t) and r["time_s"] >= first_t]
    last = [r for r in trace if r["time_s"] >= end_s-.1-1e-8]
    inner_span = _longest_true_span(trace)
    short_held = bool(inner_span >= .1 and np.mean([r["inner_region"] for r in last]) >= .8)
    f50 = [r for r in force_rows if np.isfinite(first_t) and
           first_t-1e-9 <= r["time_s"] < first_t+.05-1e-9]
    fentry = [r for r in force_rows if np.isfinite(entry) and
              entry-.01-1e-9 <= r["time_s"] < entry+.03-1e-9]
    physical_force_rows = [r for r in force_rows if r["hook_hook_contact_count"] > 0]
    summary = {"trial": name, "seed_index": seed_index, "random_seed": random_seed,
               "target_dx_mm": dx_mm, "target_dz_mm": dz_mm,
               "support_plane_dz_mm": dz_mm, "physics_timestep_s": STEP_S,
               "end_time_s": end_s,
               "initial_disturbance": _jsonable(disturbance),
               "initial_load_qpos_xyz_m": initial_load_qpos[:3].tolist(),
               "load_at_3p9": load_at_3p9,
               "first_detected_contact_s": first_detection_s,
               **(first or {}),
               "first_inner_region_s": entry,
               "contact_to_inner_entry_ms": (entry-first_t)*1000 if np.isfinite(entry) and
                   np.isfinite(first_t) else np.nan,
               "ever_inner_region": bool(inner),
               "longest_inner_span_s": inner_span,
               "last_0p1s_inner_ratio": float(np.mean([r["inner_region"] for r in last])),
               "short_window_inner_held": short_held,
               "last_physical_hook_contact_before_4p8_s": (
                   physical_force_rows[-1]["time_s"] if physical_force_rows else np.nan),
               "physical_hook_contact_duration_4to4p8_ms": len(physical_force_rows)*STEP_S*1000,
               "final_0p1s_physical_hook_contact_ratio": float(np.mean([
                   r["hook_contact_count"] > 0 for r in last])),
               "short_window_status": "no_physical_contact" if first is None else
                   "no_inner_by_4p8" if not inner else "inner_not_held_at_4p8" if not short_held else
                   "inner_held_at_4p8",
               "first50_resultant_peak_n": max((r["resultant_force_n"] for r in f50), default=np.nan),
               "first50_resultant_integral_ns": (sum(r["resultant_force_n"] for r in f50)*STEP_S
                                                 if f50 else np.nan),
               "entry_window_resultant_peak_n": max((r["resultant_force_n"] for r in fentry), default=np.nan),
               "entry_window_resultant_integral_ns": (sum(r["resultant_force_n"] for r in fentry)*STEP_S
                                                      if fentry else np.nan),
               "max_physics_contact_penetration_mm": max_hook_penetration,
               "max_sampled_capsule_penetration_mm": max((r["max_capsule_penetration_mm"]
                                                          for r in trace), default=np.nan),
               "max_weighted_slip_mps": max((r["weighted_tangential_slip_mps"]
                                            for r in after_first if np.isfinite(
                                                r["weighted_tangential_slip_mps"])), default=np.nan),
               "contact_pairs_seen": sorted({pair for r in trace for pair in
                                             str(r["hook_contact_pairs"]).split(";") if pair}),
               "max_control_fraction_of_limit": max_control_fraction,
               "min_control_thrust_n": min_control_thrust,
               "final_load_xyz_m": data.qpos[8:11].tolist(),
               "final_inside_depth_mm": trace[-1]["inside_depth_mm"] if trace else np.nan,
               "final_inner_force_n": trace[-1]["inner_force_sum_n"] if trace else np.nan}
    if full:
        times = np.asarray(physics_time)
        detected = np.asarray(detected_history, dtype=bool)
        margins = np.asarray(margin_history)
        first_window = (times >= 4.2) & (times <= 4.2+FIRST_PEAK_WINDOW_S)
        end_window = times >= times[-1]-.5
        first_ratio = float(np.mean(detected[first_window]))
        end_ratio = float(np.mean(detected[end_window]))
        lock_ever = bool(np.any(margins[(times >= first_detection_s) &
                                         (times <= first_detection_s+.6)] > 0)) if first_detection_s is not None else False
        phase2 = ("S" if first_detection_s is not None and
                  first_ratio >= CONTACT_SUCCESS_RATIO and end_ratio > .8 else
                  "E" if lock_ever else "N")
        last_half = [r for r in trace if r["time_s"] >= end_s-.5-1e-8]
        inner_ratio = float(np.mean([r["inner_region"] for r in last_half]))
        contact_ratio = float(np.mean([r["hook_contact_count"] > 0 for r in last_half]))
        max_capsule = max(r["max_capsule_penetration_mm"] for r in trace)
        a3 = bool(inner_span >= .2 and inner_ratio > .8 and contact_ratio > .8 and
                  trace[-1]["load_z_m"] > .2 and max_capsule < 8)
        late = [r for r in trace if r["time_s"] >= 8.2-1e-8]
        summary.update({"phase2_event_label": phase2,
                        "phase2_first_2s_detection_ratio": first_ratio,
                        "phase2_final_0p5s_detection_ratio": end_ratio,
                        "phase2_lock_ever_entered": lock_ever,
                        "a3_full_horizon_label": a3,
                        "a3_final_0p5s_inner_ratio": inner_ratio,
                        "a3_final_0p5s_physical_contact_ratio": contact_ratio,
                        "late_inner_ratio": float(np.mean([r["inner_region"] for r in late])),
                        "late_max_sampled_capsule_penetration_mm": max(
                            r["max_capsule_penetration_mm"] for r in late),
                        "late_max_weighted_slip_mps": max((r["weighted_tangential_slip_mps"]
                            for r in late if np.isfinite(r["weighted_tangential_slip_mps"])),
                            default=np.nan),
                        "final_load_z_m": float(data.qpos[10]),
                        "full_end_status": "inner_held_at_13p39" if a3 else "not_inner_held_at_13p39",
                        "short_window_status": "not_applicable_full"})
    with (OUT/f"{name}_summary.json").open("w") as handle:
        json.dump(summary, handle, indent=2)
    return summary


def _all_short_cases():
    return [(seed, dx, dz) for seed in SEEDS for dx, dz in OFFSETS_MM]


def _summaries():
    rows = []
    for seed, dx, dz in _all_short_cases():
        path = OUT/f"seed{seed}_x{dx:+d}mm_z{dz:+d}mm_summary.json"
        if path.exists():
            rows.append(json.loads(path.read_text()))
    return rows


def _analyze(rows):
    with (b0.OUT/"first_contact_states.csv").open() as handle:
        b0_rows = list(csv.DictReader(handle))
    prior = next(r for r in b0_rows if int(r["seed_index"]) == 2 and
                 float(r["requested_time_offset_ms"]) == 0 and
                 float(r["physics_timestep_s"]) == STEP_S)
    nominal = next(r for r in rows if r["seed_index"] == 2 and
                   r["target_dx_mm"] == 0 and r["target_dz_mm"] == 0)
    baseline_errors = {
        "first_contact_time_s": abs(nominal["first_physical_contact_s"]-
                                    float(prior["actual_first_physical_contact_s"])),
        "preimpact_qpos_max": float(np.max(np.abs(np.asarray(
            nominal["first_contact_preimpact_qpos"])-np.asarray(json.loads(prior["preimpact_qpos"]))))),
        "preimpact_qvel_max": float(np.max(np.abs(np.asarray(
            nominal["first_contact_preimpact_qvel"])-np.asarray(json.loads(prior["preimpact_qvel"]))))),
        "normal_velocity_mps": abs(nominal["first_contact_normal_closing_speed_mps"]+
                                   float(prior["normal_relative_velocity_mps"]))}
    if max(baseline_errors.values()) > 1e-12:
        raise RuntimeError(f"Nominal Seed 2 differs from frozen B0 baseline: {baseline_errors}")
    (OUT/"nominal_baseline_equivalence.json").write_text(json.dumps(
        {"compared_with": "B0 Seed 2, 0 ms, 0.5 ms physics step", "errors": baseline_errors},
        indent=2))
    flat = []
    for r in rows:
        flat.append({k: json.dumps(v) if isinstance(v, (list, dict)) else v
                     for k, v in r.items()})
    _write_csv(OUT/"short_trial_summary.csv", flat)
    paired = []
    realized = []
    for seed in SEEDS:
        base = next(r for r in rows if r["seed_index"] == seed and
                    r["target_dx_mm"] == 0 and r["target_dz_mm"] == 0)
        for row in [r for r in rows if r["seed_index"] == seed]:
            actual_offset = (np.asarray(row["load_at_3p9"]["qpos_xyz_m"])-
                             np.asarray(base["load_at_3p9"]["qpos_xyz_m"]))*1000
            prescribed_offset = np.asarray([row["target_dx_mm"], 0., row["target_dz_mm"]])
            realized.append({"trial": row["trial"], "seed_index": seed,
                             "prescribed_dx_mm": row["target_dx_mm"],
                             "prescribed_dz_mm": row["target_dz_mm"],
                             "actual_dx_at_3p9_mm": float(actual_offset[0]),
                             "actual_dy_at_3p9_mm": float(actual_offset[1]),
                             "actual_dz_at_3p9_mm": float(actual_offset[2]),
                             "max_abs_realization_error_mm": float(np.max(np.abs(
                                 actual_offset-prescribed_offset)))})
            comparison = {"trial": row["trial"], "seed_index": seed,
                          "target_dx_mm": row["target_dx_mm"],
                          "target_dz_mm": row["target_dz_mm"],
                          "status": row["short_window_status"],
                          "nominal_status": base["short_window_status"]}
            for key in ("first_physical_contact_s", "first_contact_normal_closing_speed_mps",
                        "first_contact_tangential_speed_mps", "first_contact_hinge_angle_rad",
                        "first_contact_hinge_rate_rad_s", "contact_to_inner_entry_ms",
                        "first50_resultant_peak_n", "first50_resultant_integral_ns",
                        "entry_window_resultant_peak_n", "entry_window_resultant_integral_ns",
                        "max_physics_contact_penetration_mm", "max_weighted_slip_mps"):
                a = row.get(key, np.nan); b = base.get(key, np.nan)
                comparison[f"delta_{key}"] = a-b if a is not None and b is not None else np.nan
            point = row.get("first_contact_point_target_hook_m")
            base_point = base.get("first_contact_point_target_hook_m")
            comparison["target_local_first_point_shift_mm"] = (
                float(np.linalg.norm(np.asarray(point)-np.asarray(base_point))*1000)
                if point is not None and base_point is not None else np.nan)
            paired.append(comparison)
    _write_csv(OUT/"paired_vs_nominal.csv", paired)
    conditions = []
    for dx, dz in OFFSETS_MM:
        group = [r for r in rows if r["target_dx_mm"] == dx and r["target_dz_mm"] == dz]
        def bounds(key):
            values = [r.get(key, np.nan) for r in group]
            values = [float(v) for v in values if v is not None and np.isfinite(v)]
            return (min(values), max(values)) if values else (np.nan, np.nan)
        conditions.append({"target_dx_mm": dx, "target_dz_mm": dz,
                           "trial_count": len(group),
                           "short_inner_held_count": sum(r["short_window_inner_held"] for r in group),
                           "no_inner_by_4p8_count": sum(not r["ever_inner_region"] for r in group),
                           "first_contact_pairs": ";".join(sorted({r.get("first_contact_pair", "")
                                                                     for r in group})),
                           "first_contact_time_min_s": bounds("first_physical_contact_s")[0],
                           "first_contact_time_max_s": bounds("first_physical_contact_s")[1],
                           "normal_closing_speed_min_mps": bounds(
                               "first_contact_normal_closing_speed_mps")[0],
                           "normal_closing_speed_max_mps": bounds(
                               "first_contact_normal_closing_speed_mps")[1],
                           "contact_to_inner_entry_min_ms": bounds("contact_to_inner_entry_ms")[0],
                           "contact_to_inner_entry_max_ms": bounds("contact_to_inner_entry_ms")[1],
                           "entry_window_integral_min_ns": bounds(
                               "entry_window_resultant_integral_ns")[0],
                           "entry_window_integral_max_ns": bounds(
                               "entry_window_resultant_integral_ns")[1],
                           "last_physical_contact_min_s": bounds(
                               "last_physical_hook_contact_before_4p8_s")[0],
                           "last_physical_contact_max_s": bounds(
                               "last_physical_hook_contact_before_4p8_s")[1]})
    _write_csv(OUT/"condition_summary.csv", conditions)
    _write_csv(OUT/"target_offset_realization.csv", realized)
    if max(r["max_abs_realization_error_mm"] for r in realized) > .001:
        raise RuntimeError("Physical target offset not realized at 3.9 s")
    for seed, dx, dz in ((2, 0, 0), (2, 20, 0), (2, 0, -20),
                         (2, 0, -10), (2, 0, 10), (2, 0, 20)):
        summary = next(r for r in rows if r["seed_index"] == seed and
                       r["target_dx_mm"] == dx and r["target_dz_mm"] == dz)
        if "first_contact_preimpact_qpos" not in summary:
            continue
        model = mujoco.MjModel.from_xml_path(str(OUT/f"support_z{dz:+d}mm.xml"))
        model.opt.timestep = STEP_S
        snapshot = _record(model, np.asarray(summary["first_contact_preimpact_qpos"]),
                           np.asarray(summary["first_contact_preimpact_qvel"]),
                           summary["first_physical_contact_s"],
                           np.asarray(summary["first_contact_control"]),
                           f"C0 seed{seed} target X{dx:+d} Z{dz:+d} mm")
        _plot_snapshot(snapshot, OUT/f"seed{seed}_x{dx:+d}mm_z{dz:+d}mm_first_contact_3d.png")
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    metrics = (("first_physical_contact_s", "first contact time (s)"),
               ("first_contact_normal_closing_speed_mps", "normal closing speed (m/s)"),
               ("contact_to_inner_entry_ms", "contact to inner entry (ms)"),
               ("first50_resultant_integral_ns", "J50 resultant (N·s)"),
               ("entry_window_resultant_integral_ns", "Jentry resultant (N·s)"),
               ("max_physics_contact_penetration_mm", "max penetration (mm)"))
    colors = {2: "tab:blue", 3: "tab:orange", 4: "tab:green"}
    for ax, (key, label) in zip(axes.ravel(), metrics):
        for seed in SEEDS:
            subset = [r for r in rows if r["seed_index"] == seed]
            for axis, marker in (("X", "o"), ("Z", "s")):
                group = sorted((r for r in subset if (r["target_dz_mm"] == 0 if axis == "X"
                                                     else r["target_dx_mm"] == 0)),
                               key=lambda r: r["target_dx_mm"] if axis == "X" else r["target_dz_mm"])
                x = [r["target_dx_mm"] if axis == "X" else r["target_dz_mm"] for r in group]
                y = [r.get(key, np.nan) for r in group]
                ax.plot(x, y, marker=marker, color=colors[seed],
                        linestyle="-" if axis == "X" else "--",
                        label=f"Seed {seed}, {axis}")
        ax.set_xlabel("true target offset (mm)")
        ax.set_ylabel(label)
        ax.grid(alpha=.3)
    axes[0, 0].legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(OUT/"target_offset_sensitivity.png", dpi=180); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, axis in zip(axes, ("X", "Z")):
        for seed in SEEDS:
            group = [r for r in rows if r["seed_index"] == seed and
                     (r["target_dz_mm"] == 0 if axis == "X" else r["target_dx_mm"] == 0)]
            offset = [r["target_dx_mm"] if axis == "X" else r["target_dz_mm"] for r in group]
            entry = [r["first_inner_region_s"] for r in group]
            ax.scatter(offset, entry, color=colors[seed], label=f"Seed {seed}")
            for x, y, r in zip(offset, entry, group):
                if not np.isfinite(y):
                    ax.annotate("no entry", (x, 4.77), fontsize=7)
        ax.set_title(f"True target {axis} offset")
        ax.set_xlabel("offset (mm)")
        ax.set_ylabel("first inner entry (s)")
        ax.grid(alpha=.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT/"inner_entry_by_target_offset.png", dpi=180); plt.close(fig)
    return paired


def _full_representatives(model_path, reference):
    recompute = sys.argv[1:] == ["--recompute-full"]
    rows = []
    for seed, dx, dz in FULL_REPRESENTATIVE:
        base_name = f"seed{seed}_x{dx:+d}mm_z{dz:+d}mm"
        path = OUT/f"{base_name}_full_summary.json"
        if path.exists() and not recompute:
            print("reuse full", base_name, flush=True)
            row = json.loads(path.read_text())
        else:
            print("C0 full", base_name, flush=True)
            row = _run_short(seed, dx, dz, OUT/f"support_z{dz:+d}mm.xml",
                             reference, end_s=FULL_END_S)
        short = json.loads((OUT/f"{base_name}_summary.json").read_text())
        for key, tolerance in (("first_physical_contact_s", 1e-9),
                               ("first_contact_normal_closing_speed_mps", 1e-6),
                               ("first_inner_region_s", .0011)):
            a = row.get(key, np.nan); b = short.get(key, np.nan)
            if np.isfinite(a) != np.isfinite(b) or (
                    np.isfinite(a) and abs(a-b) > tolerance):
                raise RuntimeError(f"Short/full prehistory mismatch: {base_name} {key}: {a} vs {b}")
        if row.get("first_contact_pair") != short.get("first_contact_pair"):
            raise RuntimeError(f"Short/full first geom mismatch: {base_name}")
        rows.append(row)
    _write_csv(OUT/"representative_full_summary.csv", [
        {key: json.dumps(value) if isinstance(value, (dict, list)) else value
         for key, value in r.items()} for r in rows])
    colors = {"nominal": "black", "X+20": "tab:blue", "Z-20": "tab:purple",
              "Z-10": "tab:green", "Z+10": "tab:orange", "Z+20": "tab:red"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for r in rows:
        dx, dz = r["target_dx_mm"], r["target_dz_mm"]
        label = "nominal" if dx == dz == 0 else f"X{dx:+d}" if dx else f"Z{dz:+d}"
        with (OUT/f"{r['trial']}_trace.csv").open() as handle:
            trace = list(csv.DictReader(handle))
        times = [float(x["time_s"]) for x in trace]
        axes[0].plot(times, [float(x["inside_depth_mm"]) if int(x["hook_contact_count"]) > 0
                             else np.nan for x in trace],
                     label=label, color=colors[label], lw=1)
        axes[1].plot(times, [float(x["load_z_m"]) for x in trace],
                     label=label, color=colors[label], lw=1)
    axes[0].axhline(15, color="gray", ls="--", lw=.8)
    axes[0].set_xlim(4.1, 4.8)
    axes[0].set_ylim(-15, 70)
    axes[0].set_ylabel("inside depth while physically contacting (mm)")
    axes[1].set_ylabel("load Z (m)")
    for ax in axes:
        ax.set_xlabel("time (s)")
    for ax in axes:
        ax.grid(alpha=.3)
        ax.axvline(4.2, color="gray", ls=":", lw=.8)
    axes[1].axvline(8.2, color="gray", ls=":", lw=.8)
    axes[0].legend(ncol=3, fontsize=8)
    fig.tight_layout(); fig.savefig(OUT/"representative_full_horizon.png", dpi=180); plt.close(fig)
    protocol_path = OUT/"protocol.json"
    if protocol_path.exists():
        protocol = json.loads(protocol_path.read_text())
        protocol["full_horizon_trials"] = len(rows)
        protocol["full_representative_cases"] = [r["trial"] for r in rows]
        protocol_path.write_text(json.dumps(protocol, indent=2))
    return rows


def main():
    model_path, reference = _initial_setup()
    if sys.argv[1:] in (["--full-representative"], ["--recompute-full"]):
        if len(_summaries()) != 27:
            raise RuntimeError("Complete 27 short C0 trials before full representatives")
        _full_representatives(model_path, reference)
        return
    if sys.argv[1:] == ["--analyze-only"]:
        rows = _summaries()
        if len(rows) != 27:
            raise RuntimeError(f"Expected 27 saved short trials, got {len(rows)}")
        _analyze(rows)
        return
    pilot_mode = sys.argv[1:] == ["--pilot"]
    recompute_mode = sys.argv[1:] == ["--recompute-short"]
    cases = PILOT if pilot_mode else _all_short_cases()
    for seed, dx, dz in cases:
        name = f"seed{seed}_x{dx:+d}mm_z{dz:+d}mm"
        path = OUT/f"{name}_summary.json"
        if path.exists() and not recompute_mode:
            print("reuse", name, flush=True)
            result = json.loads(path.read_text())
        else:
            print("C0 short", name, flush=True)
            result = _run_short(seed, dx, dz, OUT/f"support_z{dz:+d}mm.xml", reference)
        if result["load_at_3p9"] is None:
            raise RuntimeError("Missing 3.9 s target state")
        actual_z = result["load_at_3p9"]["qpos_xyz_m"][2]
        # The load's free-body origin settles near the box half-height (0.05 m)
        # above its support plane, rather than at its initial qpos Z of zero.
        if abs(actual_z-(.05+dz/1000.)) > .001:
            raise RuntimeError(f"Target Z bias did not persist to 3.9 s: {name}: {actual_z}")
    rows = _summaries()
    if pilot_mode:
        with (OUT/"pilot_check.json").open("w") as handle:
            json.dump({"cases": [r["trial"] for r in rows],
                       "load_z_at_3p9_m": {r["trial"]: r["load_at_3p9"]["qpos_xyz_m"][2]
                                             for r in rows}}, handle, indent=2)
        return
    if len(rows) != 27:
        raise RuntimeError(f"Expected 27 short trials, got {len(rows)}")
    _analyze(rows)
    with (OUT/"protocol.json").open("w") as handle:
        json.dump({"frozen_model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
                   "seeds": SEEDS, "true_target_offsets_mm": OFFSETS_MM,
                   "nominal_reference_kept_identical": True,
                   "support_plane_tracks_target_z": True,
                   "physical_timestep_s": STEP_S, "short_end_s": SHORT_END_S,
                   "short_trials": len(rows), "full_horizon_trials": len(list(OUT.glob("*_full_summary.json"))),
                   "first_inner_region_rule": "A3 inside_depth>=15mm, inner_force>=0.2N, capsule_penetration<=3mm",
                   "short_held_diagnostic": "longest inner region >=0.1s and final 0.1s inner ratio >=0.8; not a full-horizon capture label"},
                  handle, indent=2)


if __name__ == "__main__":
    main()
