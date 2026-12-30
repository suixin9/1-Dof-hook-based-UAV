"""B4: local X position/velocity command map to first physical contact state.

Run from repository parent with
    /home/sx/hook_env/bin/python -m quadcopter_hook_onedof.tests.validate_joint_contact_state_b4
"""

import copy
import csv
import hashlib
import itertools
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from quadcopter_hook_onedof.ctrl.RobustGeomControl import RobustGeomControl
from quadcopter_hook_onedof.tests import validate_contact_speed_b3 as b3
from quadcopter_hook_onedof.tests import validate_local_contact_phase as b0
from quadcopter_hook_onedof.tests.audit_hook_geometry import _body, _contacts, _fresh
from quadcopter_hook_onedof.tests.run_experiment1_contact_controllability import perturbations
from quadcopter_hook_onedof.tests.test_hook_tip_flatness_phase1 import DT
from quadcopter_hook_onedof.tests.validate_dynamic_inner_entry import (
    OUT as A3_OUT, _reference, _repair_reference,
)


OUT = Path(__file__).parent / "results" / "joint_contact_state_b4_20261110"
EVENT_S = 4.2
DX_MM = (-5, 0, 5)
DV_MPS = (-.03, 0., .03)
SEEDS = (0, 1)
PHYSICS_DT = .0005
OUTPUTS = (
    ("contact_time_ms", 1., "ms"),
    ("point_x_mm", 1., "mm"), ("point_y_mm", 1., "mm"),
    ("point_z_mm", 1., "mm"),
    ("normal_closing_speed_mps", .01, "m/s"),
    ("tangential_speed_mps", .01, "m/s"),
    ("hinge_angle_deg", 1., "deg"),
    ("hinge_rate_deg_s", 10., "deg/s"),
    ("normal_x", .0174533, "unitless"),
    ("normal_y", .0174533, "unitless"),
    ("normal_z", .0174533, "unitless"),
    ("drone_x_mm", 1., "mm"),
    ("drone_y_mm", 1., "mm"),
    ("drone_z_mm", 1., "mm"),
    ("drone_vx_mps", .01, "m/s"),
    ("drone_vy_mps", .01, "m/s"),
    ("drone_vz_mps", .01, "m/s"),
    ("drone_pitch_deg", 1., "deg"),
    ("drone_omega_x_deg_s", 10., "deg/s"),
    ("drone_omega_y_deg_s", 10., "deg/s"),
    ("drone_omega_z_deg_s", 10., "deg/s"),
)


def _csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _speed_delta(t, dv):
    if t <= b3.LEFT_S or t >= b3.RIGHT_S:
        return np.zeros(3)
    left_duration = EVENT_S - b3.LEFT_S
    right_duration = b3.RIGHT_S - EVENT_S
    if t <= EVENT_S:
        c = b3._quintic(0, 0, 0, 0, dv, 0, left_duration)
        return np.asarray(b3._evaluate(c, (t-b3.LEFT_S)/left_duration, left_duration))
    c = b3._quintic(0, dv, 0, 0, 0, 0, right_duration)
    return np.asarray(b3._evaluate(c, (t-EVENT_S)/right_duration, right_duration))


def _delta(t, dx_m, dv):
    return dx_m*np.asarray(b0._pulse_at(t)) + _speed_delta(t, dv)


def _reference_for(base, dx_mm, dv):
    ref = copy.deepcopy(base)
    times = np.arange(len(base["pos_ref"]))*DT
    delta = np.asarray([_delta(t, dx_mm/1000., dv) for t in times])
    for key, i in (("pos_ref", 0), ("vel_ref", 1), ("acc_ref", 2)):
        value = np.asarray(base[key]).copy()
        value[:, 0] += delta[:, i]
        ref[key] = value
    event = int(round(EVENT_S/DT))
    assert abs(ref["pos_ref"][event, 0]-base["pos_ref"][event, 0]-dx_mm/1000.) < 1e-12
    assert abs(ref["vel_ref"][event, 0]-base["vel_ref"][event, 0]-dv) < 1e-12
    assert abs(ref["acc_ref"][event, 0]-base["acc_ref"][event, 0]) < 1e-12
    assert all(np.array_equal(ref[k][:, 1:], base[k][:, 1:])
               for k in ("pos_ref", "vel_ref", "acc_ref"))
    assert np.array_equal(ref["yaw_ref"], base["yaw_ref"])
    assert list(ref["ctrl_type"]) == list(base["ctrl_type"])
    knots = sorted(set((b0.START_S, b0.RISE_END_S, b3.LEFT_S, EVENT_S,
                        b0.FALL_START_S, b0.END_S)))
    gaps = [np.abs(_delta(k+1e-9, dx_mm/1000., dv)-
                   _delta(k-1e-9, dx_mm/1000., dv)) for k in knots]
    local = (times >= b0.START_S) & (times <= b0.END_S)
    info = {"delta_x_mm": dx_mm, "delta_vx_mps": dv,
            "event_x_ref_m": float(ref["pos_ref"][event, 0]),
            "event_vx_ref_mps": float(ref["vel_ref"][event, 0]),
            "event_ax_ref_mps2": float(ref["acc_ref"][event, 0]),
            "position_pulse_s": [b0.START_S, b0.RISE_END_S,
                                 b0.FALL_START_S, b0.END_S],
            "velocity_pulse_s": [b3.LEFT_S, EVENT_S, b3.RIGHT_S],
            "max_abs_reference_position_delta_mm": float(np.max(np.abs(delta[:, 0]))*1000),
            "max_abs_reference_velocity_delta_mps": float(np.max(np.abs(delta[:, 1]))),
            "max_abs_reference_acceleration_delta_mps2": float(np.max(np.abs(delta[:, 2]))),
            "max_abs_local_x_reference_velocity_mps": float(np.max(np.abs(ref["vel_ref"][local, 0]))),
            "max_abs_local_x_reference_acceleration_mps2": float(np.max(np.abs(ref["acc_ref"][local, 0]))),
            "max_one_sided_position_gap_m": float(max(g[0] for g in gaps)),
            "max_one_sided_velocity_gap_mps": float(max(g[1] for g in gaps)),
            "max_one_sided_acceleration_gap_mps2": float(max(g[2] for g in gaps)),
            "YZ_yaw_modes_identical": True}
    if info["max_one_sided_acceleration_gap_mps2"] > 1e-5:
        raise RuntimeError(f"Added P/V/A delta is discontinuous: {dx_mm}, {dv}")
    return ref, info


def _reference_audit(base, refs):
    knots = sorted(set((b0.START_S, b0.RISE_END_S, b3.LEFT_S, EVENT_S,
                        b0.FALL_START_S, b0.END_S)))
    rows = []
    for (dx, dv), ref in refs.items():
        for knot in knots:
            index = int(round(knot/DT))
            left = np.arange(index-6, index)
            right = np.arange(index, index+6)
            record = {"delta_x_mm": dx, "delta_vx_mps": dv, "knot_s": knot}
            for key, label in (("pos_ref", "position_m"),
                               ("vel_ref", "velocity_mps"),
                               ("acc_ref", "acceleration_mps2")):
                for source, values in (("full", ref[key][:, 0]),
                                       ("A3_base", base[key][:, 0])):
                    lc = np.polynomial.polynomial.polyfit((left-index)*DT,
                                                          values[left], 3)
                    rc = np.polynomial.polynomial.polyfit((right-index)*DT,
                                                          values[right], 3)
                    record[f"{source}_{label}_six_point_fit_gap"] = float(abs(rc[0]-lc[0]))
            rows.append(record)
    _csv(OUT/"reference_full_fit_checks.csv", rows)
    times = np.arange(len(base["pos_ref"]))*DT
    window = (times >= 3.55) & (times <= 4.6)
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    chosen = ((-5, 0.), (0, -.03), (0, 0.), (0, .03), (5, 0.))
    for dx, dv in chosen:
        ref = refs[(dx, dv)]
        for ax, key in zip(axes, ("pos_ref", "vel_ref", "acc_ref")):
            ax.plot(times[window], ref[key][window, 0],
                    label=f"Δx={dx:+g} mm, Δv={dv:+.2f} m/s", lw=1)
    for ax, label in zip(axes, ("X reference position (m)",
                                "X reference velocity (m/s)",
                                "X reference acceleration (m/s²)")):
        ax.set_ylabel(label)
        ax.axvline(EVENT_S, color="gray", linestyle="--", lw=.8)
        ax.grid(alpha=.3)
    axes[0].legend(fontsize=7, ncol=2)
    axes[-1].set_xlabel("time (s)")
    fig.tight_layout(); fig.savefig(OUT/"reference_pva.png", dpi=180); plt.close(fig)


def _velocity_parts(model, data, point, normal):
    hook = _body(model, "hook0")
    payload = _body(model, "hook1")
    hj = np.zeros((3, model.nv)); hr = np.zeros_like(hj)
    pj = np.zeros_like(hj); pr = np.zeros_like(hj)
    mujoco.mj_jac(model, data, hj, hr, point, hook)
    mujoco.mj_jac(model, data, pj, pr, point, payload)
    jac = pj-hj
    total = jac@data.qvel
    slices = (("drone_translation", slice(0, 3)),
              ("drone_rotation", slice(3, 6)),
              ("passive_hinge", slice(6, 7)),
              ("payload_translation", slice(7, 10)),
              ("payload_rotation", slice(10, 13)))
    parts = {}
    for label, index in slices:
        vector = jac[:, index]@data.qvel[index]
        parts[label+"_xyz_mps"] = vector.tolist()
        parts[label+"_normal_mps"] = float(normal@vector)
    if np.linalg.norm(sum((np.asarray(parts[label+"_xyz_mps"])
                           for label, _ in slices), np.zeros(3))-total) > 1e-9:
        raise RuntimeError("Contact velocity decomposition failed")
    return total, parts


def _run(name, model_path, reference, perturbation, trial_seed, seed, dx_mm, dv):
    model = mujoco.MjModel.from_xml_path(str(model_path))
    model.opt.timestep = PHYSICS_DT
    data = mujoco.MjData(model)
    mujoco.mj_step(model, data)
    controller = RobustGeomControl(model, data, drone_type="large_quad")
    base_mass = controller.mass
    pos, vel, acc = (reference[k] for k in ("pos_ref", "vel_ref", "acc_ref"))
    yaw, modes = reference["yaw_ref"], reference["ctrl_type"]
    quat = np.roll(Rotation.from_euler("xyz", [0, perturbation["theta"], yaw[0]]).as_quat(), 1)
    data.qpos[:8] = np.hstack((pos[0]+perturbation["drone_pos"], quat, perturbation["alpha"]))
    data.qpos[8:] = np.hstack((reference["init_pos_load"][:2], 0.,
                              np.roll(Rotation.from_euler("xyz", [0, 0,
                                      reference["init_yaw_load"]]).as_quat(), 1)))
    data.qvel[:] = 0.
    data.qvel[:3] = perturbation["drone_vel"]
    data.time = 0.
    mujoco.mj_forward(model, data)
    stride = int(round(DT/PHYSICS_DT))
    controls = []
    max_fraction = 0.
    for step in range(int(round(4.65/PHYSICS_DT))):
        index = min(step//stride, len(pos)-1)
        if step % stride == 0:
            mode = modes[index]
            controller.mass = base_mass+(float(mode[-5:]) if "geom_load" in mode else 0.)
            data.ctrl[:] = controller.compute_pos_control(
                data.qpos[:3].copy(), data.xquat[1].copy(), data.qvel[:3].copy(),
                data.sensordata[:3].copy(), pos[index], target_vel=vel[index],
                target_acc=acc[index], target_rpy=np.array([0., 0., yaw[index]]))
            fractions = np.abs(data.ctrl)/np.max(np.abs(model.actuator_ctrlrange), axis=1)
            max_fraction = max(max_fraction, float(np.max(fractions)))
            controls.append({"trial": name, "time_s": float(data.time),
                             "mode": mode,
                             "reference_position_xyz_m": pos[index].tolist(),
                             "reference_velocity_xyz_mps": vel[index].tolist(),
                             "reference_acceleration_xyz_mps2": acc[index].tolist(),
                             "reference_yaw_rad": float(yaw[index]),
                             "control_thrust_n": float(data.ctrl[0]),
                             "control_roll_nm": float(data.ctrl[1]),
                             "control_pitch_nm": float(data.ctrl[2]),
                             "control_yaw_nm": float(data.ctrl[3]),
                             "control_fraction_of_limit": float(np.max(fractions)),
                             "tracking_position_error_m": float(np.linalg.norm(data.qpos[:3]-pos[index])),
                             "tracking_velocity_error_mps": float(np.linalg.norm(data.qvel[:3]-vel[index]))})
            if np.any(fractions > 1+1e-10):
                raise RuntimeError(f"Control command exceeded actuator range: {name}")
        pre_qpos = data.qpos.copy(); pre_qvel = data.qvel.copy()
        pre_ctrl = data.ctrl.copy(); pre_t = float(data.time)
        mujoco.mj_step(model, data)
        if not any(c["kind"] == "hook_hook" for c in _contacts(model, data)):
            continue
        fresh = _fresh(model, pre_qpos, pre_qvel, pre_t, pre_ctrl)
        exact = [c for c in _contacts(model, fresh) if c["kind"] == "hook_hook"]
        if not exact:
            continue
        contact = max(exact, key=lambda c: c["normal_force_n"])
        point = np.asarray(contact["point_m"])
        normal = np.asarray(contact["normal_geom1_to_geom2_world"])
        if int(model.geom_bodyid[contact["geom1_id"]]) != _body(model, "hook0"):
            normal = -normal
        relative, parts = _velocity_parts(model, fresh, point, normal)
        normal_speed = float(normal@relative)
        tangent = float(np.linalg.norm(relative-normal_speed*normal))
        body_velocity = np.zeros(6)
        mujoco.mj_objectVelocity(model, fresh, mujoco.mjtObj.mjOBJ_BODY,
                                 _body(model, "drone"), body_velocity, 0)
        _csv(OUT/f"{name}_controls.csv", controls)
        record = {"trial": name, "seed_index": seed, "random_seed": trial_seed,
                  "delta_x_mm": dx_mm, "delta_vx_mps": dv,
                  "physics_timestep_s": PHYSICS_DT,
                  "planned_event_s": EVENT_S,
                  "first_physical_contact_s": pre_t,
                  "contact_minus_event_ms": (pre_t-EVENT_S)*1000,
                  "contact_after_mass_switch": bool(pre_t>EVENT_S),
                  "contact_pair": f"{contact['hook_geom_id']}/{contact['payload_geom_id']}",
                  "contact_geom1_id": contact["geom1_id"],
                  "contact_geom2_id": contact["geom2_id"],
                  "contact_point_world_m": point.tolist(),
                  "contact_normal_hook_to_payload_world": normal.tolist(),
                  "contact_normal_force_n": contact["normal_force_n"],
                  "contact_penetration_mm": max(0., -contact["distance_m"]*1000),
                  "normal_relative_velocity_mps": normal_speed,
                  "normal_closing_speed_mps": -normal_speed,
                  "tangential_relative_speed_mps": tangent,
                  "relative_contact_velocity_world_mps": relative.tolist(),
                  "hinge_angle_rad": float(pre_qpos[7]),
                  "hinge_rate_rad_s": float(pre_qvel[6]),
                  "drone_position_world_m": pre_qpos[:3].tolist(),
                  "drone_velocity_world_mps": pre_qvel[:3].tolist(),
                  "drone_quaternion_wxyz": pre_qpos[3:7].tolist(),
                  "drone_angular_velocity_world_rad_s": body_velocity[:3].tolist(),
                  "drone_angular_velocity_qvel_rad_s": pre_qvel[3:6].tolist(),
                  "tracking_position_error_m": float(np.linalg.norm(pre_qpos[:3]-pos[index])),
                  "tracking_velocity_error_mps": float(np.linalg.norm(pre_qvel[:3]-vel[index])),
                  "control_at_contact": pre_ctrl.tolist(),
                  "reference_position_at_contact_control_m": pos[index].tolist(),
                  "reference_velocity_at_contact_control_mps": vel[index].tolist(),
                  "reference_acceleration_at_contact_control_mps2": acc[index].tolist(),
                  "reference_control_sample_s": index*DT,
                  "max_control_fraction_before_contact": max_fraction,
                  "min_control_thrust_before_contact_n": min(r["control_thrust_n"] for r in controls),
                  "max_control_thrust_before_contact_n": max(r["control_thrust_n"] for r in controls),
                  "control_update_count": len(controls),
                  "preimpact_qpos": pre_qpos.tolist(),
                  "preimpact_qvel": pre_qvel.tolist(),
                  "initial_perturbation": _jsonable(perturbation),
                  **parts}
        return record
    raise RuntimeError(f"No effective hook contact before 4.65 s: {name}")


def _flat(row):
    result = dict(row)
    for key, value in result.items():
        if isinstance(value, (dict, list, np.ndarray)):
            result[key] = json.dumps(_jsonable(value))
    return result


def _features(row):
    point = np.asarray(row["contact_point_world_m"])*1000
    normal = np.asarray(row["contact_normal_hook_to_payload_world"])
    drone_position = np.asarray(row["drone_position_world_m"])*1000
    drone_velocity = np.asarray(row["drone_velocity_world_mps"])
    quaternion = np.asarray(row["drone_quaternion_wxyz"])
    pitch = Rotation.from_quat(np.roll(quaternion, -1)).as_euler("xyz", degrees=True)[1]
    omega = np.rad2deg(row["drone_angular_velocity_world_rad_s"])
    return np.asarray([row["first_physical_contact_s"]*1000,
                       *point, row["normal_closing_speed_mps"],
                       row["tangential_relative_speed_mps"],
                       np.rad2deg(row["hinge_angle_rad"]),
                       np.rad2deg(row["hinge_rate_rad_s"]),
                       *normal, *drone_position, *drone_velocity,
                       pitch, *omega], dtype=float)


def _norm_rotation(a, b):
    n1 = np.asarray(a["contact_normal_hook_to_payload_world"])
    n2 = np.asarray(b["contact_normal_hook_to_payload_world"])
    return float(np.rad2deg(np.arccos(np.clip(n1@n2, -1., 1.))))


def _gate(rows):
    failures = []
    by_seed = {s: [r for r in rows if r["seed_index"] == s] for s in SEEDS}
    for seed, group in by_seed.items():
        pairs = {r["contact_pair"] for r in group}
        if len(pairs) != 1:
            failures.append({"seed_index": seed, "reason": "first contact geom switched",
                             "pairs": sorted(pairs)})
        lookup = {(r["delta_x_mm"], r["delta_vx_mps"]): r for r in group}
        for x in DX_MM:
            for v in DV_MPS:
                for next_x, next_v in ((x+5, v), (x, round(v+.03, 10))):
                    if (next_x, next_v) not in lookup:
                        continue
                    a, b = lookup[(x, v)], lookup[(next_x, next_v)]
                    location = float(np.linalg.norm(np.asarray(a["contact_point_world_m"])-
                                                    np.asarray(b["contact_point_world_m"]))*1000)
                    normal = _norm_rotation(a, b)
                    if location > 10 or normal > 20:
                        failures.append({"seed_index": seed, "from": [x, v],
                                         "to": [next_x, next_v],
                                         "reason": "unexplained large contact geometry jump",
                                         "point_shift_mm": location,
                                         "normal_rotation_deg": normal})
    return {"passed": not failures, "failures": failures,
            "criterion": "same first hook geom pair within each seed; adjacent grid geometry shifts <=10 mm and normal rotations <=20 deg"}


def _analyze(rows):
    names = [a for a, _, _ in OUTPUTS]
    scales = np.asarray([s for _, s, _ in OUTPUTS])
    sensitivity = []
    predictions = []
    conditions = []
    matches = []
    for seed in SEEDS:
        group = [r for r in rows if r["seed_index"] == seed]
        lookup = {(r["delta_x_mm"], r["delta_vx_mps"]): r for r in group}
        center = _features(lookup[(0, 0.)])
        dx = (_features(lookup[(5, 0.)])-_features(lookup[(-5, 0.)]))/2
        dv = (_features(lookup[(0, .03)])-_features(lookup[(0, -.03)]))/2
        jac = np.column_stack((dx, dv))
        normalized = jac/scales[:, None]
        singular = np.linalg.svd(normalized, compute_uv=False)
        rank = int(np.sum(singular > singular[0]*.01))
        condition = float(singular[0]/singular[-1]) if singular[-1] > 0 else float("inf")
        conditions.append({"seed_index": seed, "normalized_output_scales": json.dumps(
            {name: scale for name, scale in zip(names, scales)}),
            "input_scales": "5 mm position, 0.03 m/s velocity",
            "singular_values": json.dumps(singular.tolist()),
            "effective_rank_1pct_threshold": rank,
            "condition_number": condition,
            "normal_speed_angle_submatrix_condition": float(np.linalg.cond(
                normalized[[4, 6], :]))})
        for i, (name, scale, unit) in enumerate(OUTPUTS):
            sensitivity.append({"seed_index": seed, "output": name,
                                "unit": unit, "normalization_scale": scale,
                                "delta_per_plus5mm": dx[i],
                                "delta_per_plus0p03mps": dv[i],
                                "derivative_per_mm": dx[i]/5,
                                "derivative_per_mps": dv[i]/.03,
                                "normalized_delta_per_plus5mm": dx[i]/scale,
                                "normalized_delta_per_plus0p03mps": dv[i]/scale})
        for row in group:
            ux = row["delta_x_mm"]/5
            uv = row["delta_vx_mps"]/.03
            actual = _features(row)
            predicted = center+jac@np.asarray([ux, uv])
            for i, name in enumerate(names):
                predictions.append({"seed_index": seed, "delta_x_mm": row["delta_x_mm"],
                                    "delta_vx_mps": row["delta_vx_mps"],
                                    "validation_corner": bool(ux and uv),
                                    "output": name, "unit": OUTPUTS[i][2],
                                    "actual": actual[i], "linear_prediction": predicted[i],
                                    "prediction_error": actual[i]-predicted[i],
                                    "absolute_normalized_error": abs(actual[i]-predicted[i])/scales[i]})
        for a, b in itertools.combinations(group, 2):
            point = float(np.linalg.norm(np.asarray(a["contact_point_world_m"])-
                                         np.asarray(b["contact_point_world_m"]))*1000)
            angle = float(abs(np.rad2deg(a["hinge_angle_rad"]-b["hinge_angle_rad"])))
            speed = abs(a["normal_closing_speed_mps"]-b["normal_closing_speed_mps"])
            normal = _norm_rotation(a, b)
            matches.append({"seed_index": seed, "trial_a": a["trial"],
                            "trial_b": b["trial"],
                            "point_shift_mm": point, "normal_rotation_deg": normal,
                            "hinge_angle_difference_deg": angle,
                            "hinge_rate_difference_deg_s": float(abs(np.rad2deg(
                                a["hinge_rate_rad_s"]-b["hinge_rate_rad_s"]))),
                            "first_contact_time_difference_ms": float(abs(
                                a["first_physical_contact_s"]-
                                b["first_physical_contact_s"])*1000),
                            "normal_closing_speed_difference_mps": speed,
                            "geometry_angle_matched": bool(point <= 1 and normal <= .1 and angle <= 1),
                            "near_independent_speed_pair": bool(point <= 1 and normal <= .1 and
                                                                angle <= 1 and speed >= .01),
                            "strict_state_matched_speed_pair": bool(point <= 1 and normal <= .1 and
                                angle <= 1 and speed >= .01 and
                                abs(a["first_physical_contact_s"]-b["first_physical_contact_s"])*1000 <= 2 and
                                abs(np.rad2deg(a["hinge_rate_rad_s"]-b["hinge_rate_rad_s"])) <= 5)})
    return sensitivity, predictions, conditions, matches


def _plots(rows, sensitivity, predictions):
    names = [a for a, _, _ in OUTPUTS]
    fig, axes = plt.subplots(1, len(SEEDS), figsize=(12, 11), sharey=True)
    for ax, seed in zip(axes, SEEDS):
        group = [r for r in sensitivity if r["seed_index"] == seed]
        matrix = np.asarray([[next(r for r in group if r["output"] == name)[k]
                              for k in ("normalized_delta_per_plus5mm", "normalized_delta_per_plus0p03mps")]
                             for name in names])
        limit = max(1., float(np.max(np.abs(matrix))))
        ax.imshow(matrix, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
        ax.set_xticks((0, 1), ("+5 mm X position", "+0.03 m/s X speed"), rotation=20, ha="right")
        ax.set_yticks(range(len(names)), names)
        ax.set_title(f"Seed {seed}: output-scale units")
        for i in range(len(names)):
            for j in range(2):
                ax.text(j, i, f"{matrix[i,j]:+.2f}", ha="center", va="center", fontsize=8)
    fig.tight_layout(); fig.savefig(OUT/"normalized_sensitivity_heatmap.png", dpi=180); plt.close(fig)
    fig, axes = plt.subplots(1, len(SEEDS), figsize=(11, 4), sharey=True)
    for ax, seed in zip(axes, SEEDS):
        group = [r for r in rows if r["seed_index"] == seed]
        for x, color in zip(DX_MM, ("tab:blue", "tab:gray", "tab:orange")):
            subset = sorted((r for r in group if r["delta_x_mm"] == x),
                            key=lambda r: r["delta_vx_mps"])
            ax.plot([np.rad2deg(r["hinge_angle_rad"]) for r in subset],
                    [r["normal_closing_speed_mps"] for r in subset],
                    marker="o", color=color, label=f"Δx={x:+g} mm")
            for r in subset:
                ax.annotate(f"{r['delta_vx_mps']:+.2f}",
                            (np.rad2deg(r["hinge_angle_rad"]), r["normal_closing_speed_mps"]),
                            xytext=(3, 3), textcoords="offset points", fontsize=7)
        ax.set_title(f"Seed {seed}")
        ax.set_xlabel("first-contact hinge angle (deg)")
        ax.grid(alpha=.3)
    axes[0].set_ylabel("actual normal closing speed (m/s)")
    axes[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT/"normal_speed_vs_hinge_angle.png", dpi=180); plt.close(fig)
    selected = ("contact_time_ms", "point_x_mm", "normal_closing_speed_mps",
                "hinge_angle_deg", "hinge_rate_deg_s", "tangential_speed_mps")
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for ax, name in zip(axes.ravel(), selected):
        group = [r for r in predictions if r["validation_corner"] and r["output"] == name]
        for seed, marker in zip(SEEDS, ("o", "s")):
            subset = [r for r in group if r["seed_index"] == seed]
            ax.scatter([r["actual"] for r in subset], [r["linear_prediction"] for r in subset],
                       marker=marker, label=f"Seed {seed}")
        values = [r["actual"] for r in group]+[r["linear_prediction"] for r in group]
        low, high = min(values), max(values)
        margin = max((high-low)*.07, 1e-8)
        ax.plot([low-margin, high+margin], [low-margin, high+margin], "k--", lw=.8)
        ax.set_xlabel(f"simulation: {name}")
        ax.set_ylabel("local linear prediction")
        ax.grid(alpha=.3)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT/"linear_prediction_vs_simulation.png", dpi=180); plt.close(fig)


def _prediction_error_summary(predictions):
    rows = []
    for seed in SEEDS:
        for name, scale, unit in OUTPUTS:
            corners = [r for r in predictions if r["seed_index"] == seed and
                       r["output"] == name and r["validation_corner"]]
            error = np.asarray([r["prediction_error"] for r in corners])
            rows.append({"seed_index": seed, "output": name, "unit": unit,
                         "heldout_corner_count": len(corners),
                         "max_abs_error": float(np.max(np.abs(error))),
                         "rmse": float(np.sqrt(np.mean(error**2))),
                         "max_abs_error_in_output_scale": float(np.max(np.abs(error))/scale)})
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    model_path = OUT/"consistent_mass_harder.xml"
    shutil.copy2(A3_OUT/"consistent_mass_harder.xml", model_path)
    if hashlib.sha256(model_path.read_bytes()).digest() != hashlib.sha256(
            (b0.OUT/"consistent_mass_harder.xml").read_bytes()).digest():
        raise RuntimeError("Frozen A3/B0 models disagree")
    base, _ = _repair_reference(_reference())
    with np.load(A3_OUT/"reference_repaired.npz") as saved:
        for key in ("pos_ref", "vel_ref", "acc_ref", "yaw_ref"):
            if not np.array_equal(base[key], saved[key]):
                raise RuntimeError(f"Frozen A3 reference mismatch: {key}")
    refs = {}
    info = []
    for dx, dv in itertools.product(DX_MM, DV_MPS):
        ref, item = _reference_for(base, dx, dv)
        refs[(dx, dv)] = ref
        info.append(item)
        np.savez_compressed(OUT/f"reference_x{dx:+d}mm_v{dv:+.2f}.npz",
                            pos_ref=ref["pos_ref"], vel_ref=ref["vel_ref"],
                            acc_ref=ref["acc_ref"], yaw_ref=ref["yaw_ref"],
                            ctrl_type=np.asarray(ref["ctrl_type"]))
    _csv(OUT/"reference_checks.csv", info)
    _reference_audit(base, refs)
    rows = []
    for seed in SEEDS:
        _, trial_seed, disturbance = perturbations()[seed]
        for dx, dv in itertools.product(DX_MM, DV_MPS):
            name = f"x{dx:+d}mm_v{dv:+.2f}_seed{seed}"
            print("first contact", name, flush=True)
            row = _run(name, model_path, refs[(dx, dv)], disturbance, trial_seed,
                       seed, dx, dv)
            rows.append(row)
            _csv(OUT/"first_contact_states.csv", [_flat(r) for r in rows])
            with (OUT/f"{name}_first_contact.json").open("w") as handle:
                json.dump(row, handle, indent=2)
    with (b0.OUT/"first_contact_states.csv").open() as handle:
        prior = list(csv.DictReader(handle))
    equivalence = []
    for seed in SEEDS:
        current = next(r for r in rows if r["seed_index"] == seed and
                       r["delta_x_mm"] == 0 and r["delta_vx_mps"] == 0.)
        previous = next(r for r in prior if int(r["seed_index"]) == seed and
                        float(r["requested_time_offset_ms"]) == 0. and
                        float(r["physics_timestep_s"]) == PHYSICS_DT)
        item = {"seed_index": seed,
                "contact_time_error_s": abs(current["first_physical_contact_s"]-
                                            float(previous["actual_first_physical_contact_s"])),
                "qpos_max_abs_error": float(np.max(np.abs(np.asarray(current["preimpact_qpos"])-
                                           np.asarray(json.loads(previous["preimpact_qpos"]))))),
                "qvel_max_abs_error": float(np.max(np.abs(np.asarray(current["preimpact_qvel"])-
                                           np.asarray(json.loads(previous["preimpact_qvel"]))))),
                "normal_speed_error_mps": abs(current["normal_relative_velocity_mps"]-
                                                float(previous["normal_relative_velocity_mps"]))}
        if max(item[k] for k in item if k != "seed_index") > 1e-12:
            raise RuntimeError(f"B0 zero-command baseline mismatch: seed {seed}")
        equivalence.append(item)
    with (OUT/"baseline_equivalence.json").open("w") as handle:
        json.dump(equivalence, handle, indent=2)
    gate = _gate(rows)
    with (OUT/"geometry_gate.json").open("w") as handle:
        json.dump(gate, handle, indent=2)
    protocol = {"frozen_model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
                "planned_event_s": EVENT_S, "fixed_target": True,
                "height_correction_m": .010, "physical_timestep_s": PHYSICS_DT,
                "seeds": SEEDS, "position_grid_mm": DX_MM, "velocity_grid_mps": DV_MPS,
                "reference_position_pulse_s": [b0.START_S, b0.RISE_END_S,
                                                b0.FALL_START_S, b0.END_S],
                "reference_velocity_pulse_s": [b3.LEFT_S, EVENT_S, b3.RIGHT_S],
                "trial_count": len(rows), "full_horizon_runs": 0,
                "geometry_gate": gate}
    with (OUT/"protocol.json").open("w") as handle:
        json.dump(protocol, handle, indent=2)
    if not gate["passed"]:
        print("Geometry gate failed: no local linear fit", flush=True)
        return
    sensitivity, predictions, conditions, matches = _analyze(rows)
    _csv(OUT/"finite_difference_sensitivity.csv", sensitivity)
    _csv(OUT/"local_linear_predictions.csv", predictions)
    _csv(OUT/"linear_prediction_error_summary.csv", _prediction_error_summary(predictions))
    _csv(OUT/"sensitivity_condition.csv", conditions)
    _csv(OUT/"state_matched_pairs.csv", matches)
    _plots(rows, sensitivity, predictions)


if __name__ == "__main__":
    main()
