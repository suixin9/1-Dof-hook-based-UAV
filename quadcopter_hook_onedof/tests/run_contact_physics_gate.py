"""Experiment 2A: contact geometry and 1 ms / 0.5 ms physics gate.

Run from the repository parent:
    /home/sx/hook_env/bin/python -m quadcopter_hook_onedof.tests.run_contact_physics_gate
"""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from quadcopter_hook_onedof.ctrl.RobustGeomControl import RobustGeomControl
from quadcopter_hook_onedof.planning.post_capture_policy import apply_common_post_capture_policy
from quadcopter_hook_onedof.planning.retention_multispeed import SpeedPreservingCommand
from quadcopter_hook_onedof.tests.run_experiment1_contact_controllability import perturbations
from quadcopter_hook_onedof.tests.test_hook_capture_boundary_phase2 import _nominal_contact_basis
from quadcopter_hook_onedof.tests.test_hook_capture_phase2 import (
    _asset_path, _escape_margin_from_payload_frame, _snapshot,
)
from quadcopter_hook_onedof.tests.test_hook_tip_flatness_phase1 import DT
from quadcopter_hook_onedof.tests.test_phase3_multispeed_training import build_multispeed_reference
from quadcopter_hook_onedof.tests.test_preimpact_state_transportation import (
    CONTACT_SUCCESS_RATIO, FIRST_PEAK_WINDOW_S, LOAD_MASS,
)


OUT = Path(__file__).parent / "results" / "contact_physics_gate_20261110"
HEIGHT_MM = (0, 5, 10)
TIMESTEPS_S = (0.001, 0.0005)
FORCE_EPS_N = 1e-6


def _body_id(model, name):
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)


def _site_id(model, name):
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name)


def _geom_label(model, geom_id):
    return mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or f"geom#{geom_id}"


def _pair_contacts(model, data):
    hook = _body_id(model, "hook0")
    payload_hook = _body_id(model, "hook1")
    payload_load = _body_id(model, "load1")
    candidates = []
    for index in range(data.ncon):
        contact = data.contact[index]
        g1, g2 = int(contact.geom1), int(contact.geom2)
        b1, b2 = int(model.geom_bodyid[g1]), int(model.geom_bodyid[g2])
        if not ((b1 == hook and b2 in (payload_hook, payload_load)) or
                (b2 == hook and b1 in (payload_hook, payload_load))):
            continue
        hook_geom = g1 if b1 == hook else g2
        payload_geom = g2 if b1 == hook else g1
        raw_normal = np.asarray(contact.frame).reshape(3, 3)[0].copy()
        center_vector = data.geom_xpos[payload_geom] - data.geom_xpos[hook_geom]
        oriented_normal = raw_normal if raw_normal @ center_vector >= 0 else -raw_normal
        contact_force = np.zeros(6)
        mujoco.mj_contactForce(model, data, index, contact_force)
        candidates.append({
            "index": index, "hook_geom": hook_geom, "payload_geom": payload_geom,
            "kind": "hook_hook" if int(model.geom_bodyid[payload_geom]) == payload_hook else "hook_load",
            "distance_m": float(contact.dist),
            "point_world": np.asarray(contact.pos).copy(),
            "normal_world": oriented_normal,
            "raw_frame_normal_world": raw_normal,
            "normal_force_n": float(contact_force[0]),
            "force_contact_frame": contact_force.copy(),
        })
    return sorted(candidates, key=lambda c: (c["kind"] != "hook_hook", c["distance_m"]))


def _material_point_velocity(model, post_data, state, body_id, point_world_post):
    local = post_data.xmat[body_id].reshape(3, 3).T @ (
        point_world_post - post_data.xpos[body_id]
    )
    data = mujoco.MjData(model)
    data.qpos[:] = state["qpos"]
    data.qvel[:] = state["qvel"]
    data.time = state["time"]
    mujoco.mj_forward(model, data)
    point = data.xpos[body_id] + data.xmat[body_id].reshape(3, 3) @ local
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    mujoco.mj_jac(model, data, jacp, jacr, point, body_id)
    return jacp @ data.qvel, point


def _snapshot_at_state(model, state, hook_site, payload_site):
    data = mujoco.MjData(model)
    data.qpos[:] = state["qpos"]
    data.qvel[:] = state["qvel"]
    data.time = state["time"]
    mujoco.mj_forward(model, data)
    return _snapshot(model, data, hook_site, payload_site)


def _capsule_geometry(model, data, body_id, payload_rotation, payload_origin):
    capsules = []
    for geom_id in range(model.ngeom):
        if int(model.geom_bodyid[geom_id]) != body_id or model.geom_type[geom_id] != mujoco.mjtGeom.mjGEOM_CAPSULE:
            continue
        center = data.geom_xpos[geom_id]
        axis = data.geom_xmat[geom_id].reshape(3, 3)[:, 2]
        half = float(model.geom_size[geom_id, 1])
        endpoints = np.stack((center - half * axis, center + half * axis))
        points_L = (payload_rotation.T @ (endpoints - payload_origin).T).T
        capsules.append({"geom": _geom_label(model, geom_id), "radius_m": float(model.geom_size[geom_id, 0]),
                         "endpoints_payload_frame_m": points_L.tolist()})
    return capsules


def _first_contact_detail(model, post_data, candidate, pre_state, older_state,
                          pre_snapshot, pre_control, payload_site_id):
    point = candidate["point_world"]
    hook_body = _body_id(model, "hook0")
    load_body = int(model.geom_bodyid[candidate["payload_geom"]])
    vh, point_h = _material_point_velocity(model, post_data, pre_state, hook_body, point)
    vl, point_l = _material_point_velocity(model, post_data, pre_state, load_body, point)
    if older_state is not None:
        vh_old, _ = _material_point_velocity(model, post_data, older_state, hook_body, point)
        vl_old, _ = _material_point_velocity(model, post_data, older_state, load_body, point)
        dt = pre_state["time"] - older_state["time"]
        arel = ((vh - vl) - (vh_old - vl_old)) / dt
    else:
        arel = np.full(3, np.nan)
    normal = candidate["normal_world"]
    tangent = pre_snapshot["R_payload_hook"][:, 0].copy()
    tangent -= normal @ tangent * normal
    tangent /= max(np.linalg.norm(tangent), 1e-12)
    rel_v = vh - vl
    payload_origin = post_data.site_xpos[payload_site_id].copy()
    R_L = post_data.xmat[_body_id(model, "hook1")].reshape(3, 3).copy()
    point_L = R_L.T @ (point - payload_origin)
    tip_L = R_L.T @ (post_data.site_xpos[_site_id(model, "hook0_tip")] - payload_origin)
    return {
        # mj_step leaves contact/force/kinematics at the state before integration.
        "first_contact_time_s": float(pre_state["time"]),
        "legacy_post_step_reported_time_s": float(post_data.time),
        "pre_time_s": float(pre_state["time"]),
        "kind": candidate["kind"],
        "hook_geom": _geom_label(model, candidate["hook_geom"]),
        "payload_geom": _geom_label(model, candidate["payload_geom"]),
        "hook_geom_id": candidate["hook_geom"],
        "payload_geom_id": candidate["payload_geom"],
        "distance_m": candidate["distance_m"],
        "point_world_m": point.tolist(), "point_payload_frame_m": point_L.tolist(),
        "normal_world": normal.tolist(),
        "normal_payload_frame": (R_L.T @ normal).tolist(),
        "normal_force_n": candidate["normal_force_n"],
        "force_contact_frame": candidate["force_contact_frame"].tolist(),
        "pre_contact_point_velocity_hook_world_mps": vh.tolist(),
        "pre_contact_point_velocity_payload_world_mps": vl.tolist(),
        "pre_contact_point_relative_velocity_world_mps": rel_v.tolist(),
        "pre_contact_point_normal_velocity_mps": float(normal @ rel_v),
        "pre_contact_point_tangent_velocity_mps": float(tangent @ rel_v),
        "pre_contact_point_relative_acceleration_world_mps2": arel.tolist(),
        "pre_contact_point_normal_acceleration_mps2": float(normal @ arel),
        "pre_contact_point_tangent_acceleration_mps2": float(tangent @ arel),
        "pre_hook_tip_payload_frame_m": pre_snapshot["hook_tip_payload_frame"].tolist(),
        "pre_hook_tip_relative_velocity_world_mps": pre_snapshot["rel_vel"].tolist(),
        "pre_alpha_rad": pre_snapshot["alpha"], "pre_dalpha_rad_s": pre_snapshot["dalpha"],
        "control_input": pre_control.tolist(),
        "contact_point_minus_tip_m": float(np.linalg.norm(point_L - tip_L)),
        "hook_tip_site_payload_frame_m": tip_L.tolist(),
        "hook_capsules": _capsule_geometry(model, post_data, hook_body, R_L, payload_origin),
        "payload_capsules": _capsule_geometry(model, post_data, _body_id(model, "hook1"), R_L, payload_origin),
    }


def simulate(reference, perturbation, timestep_s, keep_trace=False, reset_clock=False):
    model = mujoco.MjModel.from_xml_path(_asset_path("hook_scenario.xml"))
    model.opt.timestep = timestep_s
    model.body_mass[_body_id(model, "load1")] = LOAD_MASS
    data = mujoco.MjData(model)
    mujoco.mj_step(model, data)
    controller = RobustGeomControl(model, data, drone_type="large_quad")
    base_mass = controller.mass
    pos_ref, vel_ref, acc_ref = (reference[k] for k in ("pos_ref", "vel_ref", "acc_ref"))
    yaw_ref, ctrl_type = reference["yaw_ref"], reference["ctrl_type"]
    q0 = np.roll(Rotation.from_euler("xyz", [0, perturbation["theta"], yaw_ref[0]]).as_quat(), 1)
    data.qpos[0:8] = np.hstack((pos_ref[0] + perturbation["drone_pos"], q0, perturbation["alpha"]))
    data.qpos[8:] = np.hstack((reference["init_pos_load"][0:2], 0.0,
        np.roll(Rotation.from_euler("xyz", [0, 0, reference["init_yaw_load"]]).as_quat(), 1)))
    data.qvel[:] = 0
    data.qvel[0:3] = perturbation["drone_vel"]
    if reset_clock:
        data.time = 0.0
    mujoco.mj_forward(model, data)
    hook_site = _site_id(model, "hook0_tip")
    payload_site = _site_id(model, "payload_hook_point")
    switch_idx = next(i for i, mode in enumerate(ctrl_type) if "geom_load" in mode)
    switch_time = switch_idx * DT
    hook_time = float(reference.get("analysis_hook_time", reference.get("desired_contact_time", switch_time)))
    steps_per_control = int(round(DT / timestep_s))
    assert abs(steps_per_control * timestep_s - DT) < 1e-12
    n_steps = int(round((len(pos_ref)-1)*DT / timestep_s))
    times, detected, physical, margins = [], [], [], []
    trace = []
    control_commands = []
    first_detected = first_physical = None
    older_state = None
    detection_before_force = False
    for step in range(n_steps):
        if step % steps_per_control == 0:
            idx = min(step//steps_per_control, len(pos_ref)-1)
            mode = ctrl_type[idx]
            controller.mass = base_mass + (float(mode[-5:]) if "geom_load" in mode else 0.0)
            data.ctrl[:] = controller.compute_pos_control(
                data.qpos[0:3].copy(), data.xquat[1].copy(), data.qvel[0:3].copy(),
                data.sensordata[:3].copy(), pos_ref[idx], target_vel=vel_ref[idx],
                target_acc=acc_ref[idx], target_rpy=np.array([0.0,0.0,yaw_ref[idx]]),
            )
            control_commands.append(data.ctrl.copy())
        pre_state = {"qpos": data.qpos.copy(), "qvel": data.qvel.copy(), "time": float(data.time)}
        pre_control = data.ctrl.copy()
        mujoco.mj_step(model, data)
        candidates = _pair_contacts(model, data)
        top = candidates[0] if candidates else None
        force_candidates = [c for c in candidates if c["normal_force_n"] > FORCE_EPS_N]
        force_top = force_candidates[0] if force_candidates else None
        # The contact array and derived geometry belong to pre_state, not the
        # advanced qpos/time now stored in data by mj_step.
        times.append(float(pre_state["time"]))
        detected.append(bool(top))
        physical.append(bool(force_top))
        R_L = data.xmat[_body_id(model, "hook1")].reshape(3,3)
        point_L = R_L.T @ (data.site_xpos[hook_site] - data.site_xpos[payload_site])
        margins.append(_escape_margin_from_payload_frame(point_L))
        if keep_trace and step % steps_per_control == 0:
            trace.append({
                "time_s":float(pre_state["time"]),
                "contact_detected":bool(top),
                "positive_force":bool(force_top),
                "lock_margin_m":float(margins[-1]),
                "alpha_rad":float(pre_state["qpos"][7]),
                "dalpha_rad_s":float(pre_state["qvel"][6]),
                "position_error_m":float(np.linalg.norm(pre_state["qpos"][:3]-pos_ref[idx])),
                **{f"control_{j}":float(pre_control[j]) for j in range(4)},
            })
        if first_detected is None and top is not None:
            first_detected = {"time_s": float(pre_state["time"]),
                              "legacy_post_step_reported_time_s": float(data.time),
                              "kind": top["kind"],
                              "hook_geom": _geom_label(model,top["hook_geom"]),
                              "payload_geom": _geom_label(model,top["payload_geom"]),
                              "distance_m": top["distance_m"], "normal_force_n": top["normal_force_n"]}
        if first_physical is None and force_top is not None:
            detection_before_force = bool(first_detected and
                                          first_detected["time_s"] < float(pre_state["time"])-1e-10)
            contact_snapshot = _snapshot_at_state(model, pre_state, hook_site, payload_site)
            first_physical = _first_contact_detail(model, data, force_top, pre_state,
                                                    older_state, contact_snapshot, pre_control,
                                                    payload_site)
        older_state = pre_state
    times = np.asarray(times)
    detected = np.asarray(detected)
    physical = np.asarray(physical)
    margins = np.asarray(margins)
    window = (times >= hook_time) & (times <= hook_time + FIRST_PEAK_WINDOW_S)
    ratio = float(np.mean(detected[window])) if np.any(window) else 0.0
    force_ratio = float(np.mean(physical[window])) if np.any(window) else 0.0
    held_end = bool(np.mean(detected[times >= times[-1]-0.5]) > 0.8)
    force_held_end = bool(np.mean(physical[times >= times[-1]-0.5]) > 0.8)
    end_half_ratio = float(np.mean(detected[times >= times[-1]-0.5]))
    last_contact_time = float(times[np.flatnonzero(detected)[-1]]) if np.any(detected) else np.nan
    after_capture_window = (times >= hook_time+FIRST_PEAK_WINDOW_S) & (times < times[-1]-0.5)
    later_ratio = float(np.mean(detected[after_capture_window])) if np.any(after_capture_window) else np.nan
    outcome = "S" if first_detected and ratio >= CONTACT_SUCCESS_RATIO and held_end else (
        "E" if first_detected and np.any(margins[(times >= first_detected["time_s"]) &
                                                   (times <= first_detected["time_s"]+0.6)] > 0) else "N")
    force_outcome = "S" if first_physical and force_ratio >= CONTACT_SUCCESS_RATIO and force_held_end else "not_S"
    controls = np.asarray(control_commands)
    limits = model.actuator_ctrlrange
    near_limit = np.any((controls <= limits[:,0]+1e-6) |
                        (controls >= limits[:,1]-1e-6),axis=1)
    return {
        "physics_timestep_s": timestep_s,
        "planned_event_s": switch_time, "analysis_hook_time_s": hook_time,
        "first_detected": first_detected, "first_physical": first_physical,
        "detection_before_force": detection_before_force,
        "contact_ratio_detection": ratio, "contact_ratio_force": force_ratio,
        "held_end_detection": held_end, "held_end_force": force_held_end,
        "final_half_second_contact_ratio": end_half_ratio,
        "last_contact_time_s": last_contact_time,
        "later_contact_ratio": later_ratio,
        "control_min": np.min(controls,axis=0).tolist(),
        "control_max": np.max(controls,axis=0).tolist(),
        "control_limit_fraction":float(np.mean(near_limit)),
        "event_outcome": outcome, "force_sustained": force_outcome == "S",
        "trace": trace,
    }


def _write_csv(rows, path):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def _geometry_inventory():
    model=mujoco.MjModel.from_xml_path(_asset_path("hook_scenario.xml"))
    rows=[]
    for geom_id in range(model.ngeom):
        body=mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_BODY,int(model.geom_bodyid[geom_id]))
        if body not in ("drone","rod","hook0","load1","hook1"):
            continue
        rows.append({
            "geom":_geom_label(model,geom_id), "geom_id":geom_id, "body":body,
            "type":mujoco.mjtGeom(model.geom_type[geom_id]).name,
            "size_m":model.geom_size[geom_id].tolist(),
            "local_position_m":model.geom_pos[geom_id].tolist(),
            "local_quaternion_wxyz":model.geom_quat[geom_id].tolist(),
            "collision_enabled":bool(model.geom_contype[geom_id] and model.geom_conaffinity[geom_id]),
            "friction":model.geom_friction[geom_id].tolist(),
            "solref":model.geom_solref[geom_id].tolist(),
            "solimp":model.geom_solimp[geom_id].tolist(),
            "margin_m":float(model.geom_margin[geom_id]),
            "gap_m":float(model.geom_gap[geom_id]),
            "condim":int(model.geom_condim[geom_id]),
        })
    with (OUT/"geometry_inventory.json").open("w") as stream:
        json.dump({"physics_timestep_xml_s":float(model.opt.timestep),
                   "gravity_mps2":model.opt.gravity.tolist(),
                   "integrator":mujoco.mjtIntegrator(model.opt.integrator).name,
                   "solver":mujoco.mjtSolver(model.opt.solver).name,
                   "solver_iterations":int(model.opt.iterations),
                   "solver_tolerance":float(model.opt.tolerance),
                   "load_mass_xml_kg":float(model.body_mass[_body_id(model,"load1")]),
                   "load_inertia_xml_kg_m2":model.body_inertia[_body_id(model,"load1")].tolist(),
                   "load_mass_runtime_override_kg":LOAD_MASS,
                   "load_inertia_scaled_at_runtime":False,
                   "hook_mesh_asset_loaded_but_unused":True,
                   "geoms":rows},stream,indent=2)


def _reference_boundary_checks(references):
    rows=[]
    for height_mm,reference in references.items():
        position=np.asarray(reference["pos_ref"])
        velocity=np.asarray(reference["vel_ref"])
        acceleration=np.asarray(reference["acc_ref"])
        event=next(i for i,mode in enumerate(reference["ctrl_type"]) if "geom_load" in mode)
        splice=int(reference["common_post_policy"]["splice_index"])
        lift_end=event+int(round(reference["common_post_policy"]["lift_total_duration_s"]/DT))
        for name,index in (("planned_contact",event),("post_policy_splice",splice),
                           ("lift_completion",lift_end)):
            for count in (6,8):
                def fit(indices):
                    time=(indices-index)*DT
                    coeff=np.polynomial.polynomial.polyfit(time,position[indices],3)
                    return coeff[0],coeff[1],2*coeff[2]
                left=fit(np.arange(index-count,index))
                right=fit(np.arange(index,index+count))
                rows.append({
                    "height_mm":height_mm,"boundary":name,"time_s":index*DT,
                    "fit_samples_per_side":count,
                    "position_limit_gap_m":float(np.linalg.norm(right[0]-left[0])),
                    "velocity_limit_gap_mps":float(np.linalg.norm(right[1]-left[1])),
                    "acceleration_limit_gap_mps2":float(np.linalg.norm(right[2]-left[2])),
                    "sample_velocity_step_mps":float(np.linalg.norm(velocity[index]-velocity[index-1])),
                    "sample_acceleration_step_mps2":float(np.linalg.norm(acceleration[index]-acceleration[index-1])),
                    "precontact_reference_acc_peak_mps2":float(np.max(np.linalg.norm(acceleration[:event+1],axis=1))),
                })
    _write_csv(rows,OUT/"reference_boundary_checks.csv")


def _flatten(repeat, seed, perturbation, height_mm, result):
    detail = result["first_physical"] or {}
    det = result["first_detected"] or {}
    return {
        "repeat": repeat, "seed": seed, "height_mm": height_mm,
        "capture_speed_command_mps":1.25,
        "capture_acceleration_command_x_mps2":0.0,
        "physics_timestep_s": result["physics_timestep_s"],
        "drone_pos_x_m": perturbation["drone_pos"][0],
        "drone_pos_y_m": perturbation["drone_pos"][1],
        "drone_pos_z_m": perturbation["drone_pos"][2],
        "drone_vel_x_mps": perturbation["drone_vel"][0],
        "drone_vel_y_mps": perturbation["drone_vel"][1],
        "drone_vel_z_mps": perturbation["drone_vel"][2],
        "theta_rad": perturbation["theta"], "alpha_initial_rad": perturbation["alpha"],
        "planned_event_s": result["planned_event_s"],
        "first_detected_s": det.get("time_s", np.nan),
        "first_detected_force_n": det.get("normal_force_n", np.nan),
        "first_physical_s": detail.get("first_contact_time_s", np.nan),
        "detection_before_force": result["detection_before_force"],
        "kind": detail.get("kind", ""), "hook_geom": detail.get("hook_geom", ""),
        "payload_geom": detail.get("payload_geom", ""),
        "distance_m": detail.get("distance_m", np.nan),
        "normal_force_n": detail.get("normal_force_n", np.nan),
        "contact_point_L_x_m": detail.get("point_payload_frame_m", [np.nan]*3)[0],
        "contact_point_L_y_m": detail.get("point_payload_frame_m", [np.nan]*3)[1],
        "contact_point_L_z_m": detail.get("point_payload_frame_m", [np.nan]*3)[2],
        "normal_L_x": detail.get("normal_payload_frame", [np.nan]*3)[0],
        "normal_L_y": detail.get("normal_payload_frame", [np.nan]*3)[1],
        "normal_L_z": detail.get("normal_payload_frame", [np.nan]*3)[2],
        "vnormal_contact_point_mps": detail.get("pre_contact_point_normal_velocity_mps", np.nan),
        "vtangent_contact_point_mps": detail.get("pre_contact_point_tangent_velocity_mps", np.nan),
        "anormal_contact_point_mps2": detail.get("pre_contact_point_normal_acceleration_mps2", np.nan),
        "atangent_contact_point_mps2": detail.get("pre_contact_point_tangent_acceleration_mps2", np.nan),
        "alpha_pre_rad": detail.get("pre_alpha_rad", np.nan),
        "dalpha_pre_rad_s": detail.get("pre_dalpha_rad_s", np.nan),
        "contact_point_minus_tip_m": detail.get("contact_point_minus_tip_m", np.nan),
        "control_thrust_n": detail.get("control_input", [np.nan]*4)[0],
        "control_roll_nm": detail.get("control_input", [np.nan]*4)[1],
        "control_pitch_nm": detail.get("control_input", [np.nan]*4)[2],
        "control_yaw_nm": detail.get("control_input", [np.nan]*4)[3],
        "contact_ratio_detection": result["contact_ratio_detection"],
        "contact_ratio_force": result["contact_ratio_force"],
        "held_end_detection": result["held_end_detection"],
        "held_end_force": result["held_end_force"],
        "final_half_second_contact_ratio": result["final_half_second_contact_ratio"],
        "last_contact_time_s": result["last_contact_time_s"],
        "later_contact_ratio": result["later_contact_ratio"],
        "control_limit_fraction": result["control_limit_fraction"],
        "control_max_thrust_n": result["control_max"][0],
        "event_outcome": result["event_outcome"],
        "failure_reason": ("" if result["event_outcome"]=="S" else
                           "early_escape" if result["last_contact_time_s"]<5.0 else
                           "late_escape"),
        "force_sustained": result["force_sustained"],
    }


def _geometry_plot(detail, outcome, path):
    fig, axes = plt.subplots(1,2,figsize=(11,5.5),sharey=True)
    point=np.asarray(detail["point_payload_frame_m"])
    tip=np.asarray(detail["hook_tip_site_payload_frame_m"])
    normal=np.asarray(detail["normal_payload_frame"])
    for ax, horizontal, title in zip(axes,(0,1),("x-z projection","y-z projection")):
        for key,color,pair_geom in (("hook_capsules","tab:blue",detail["hook_geom"]),
                                    ("payload_capsules","tab:orange",detail["payload_geom"])):
            for item in detail[key]:
                endpoints=np.asarray(item["endpoints_payload_frame_m"])[:,[horizontal,2]]
                radius=float(item["radius_m"])
                direction=endpoints[1]-endpoints[0]
                scale=max(float(np.linalg.norm(direction)),1e-12)
                offset=radius*np.array([-direction[1],direction[0]])/scale
                verts=np.array((endpoints[0]+offset,endpoints[1]+offset,
                                endpoints[1]-offset,endpoints[0]-offset))
                active=item["geom"]==pair_geom
                ax.add_patch(Polygon(verts,closed=True,facecolor=color,
                                     edgecolor=color,alpha=0.58 if active else 0.14,
                                     lw=1.2 if active else 0.4))
                for center in endpoints:
                    ax.add_patch(Circle(center,radius,facecolor=color,edgecolor=color,
                                        alpha=0.58 if active else 0.14,
                                        lw=1.2 if active else 0.4))
        ax.scatter(point[horizontal],point[2],c="red",s=70,zorder=5,
                   label="first force contact")
        ax.scatter(tip[horizontal],tip[2],marker="x",c="tab:blue",s=60,
                   zorder=5,label="hook tip site")
        ax.arrow(point[horizontal],point[2],0.018*normal[horizontal],0.018*normal[2],
                 color="red",head_width=0.002,length_includes_head=True)
        ax.set(xlabel=f"payload-frame {'x' if horizontal==0 else 'y'} (m)",
               title=title,xlim=(-0.09,0.09),ylim=(-0.13,0.04))
        ax.set_aspect("equal");ax.grid(True,alpha=0.4)
    axes[0].set_ylabel("payload-frame z (m)")
    axes[1].legend(loc="upper right",fontsize=8)
    fig.suptitle(f"{outcome}: active capsules {detail['hook_geom']} / {detail['payload_geom']}")
    fig.tight_layout(); fig.savefig(path,dpi=180); plt.close(fig)


def _gate_trace_plot():
    fig,axes=plt.subplots(3,1,figsize=(9,7),sharex=True)
    for timestep,label,color in ((0.001,"1.0 ms","tab:blue"),
                                  (0.0005,"0.5 ms","tab:orange")):
        path=OUT/f"trace_seed0_z10_dt{int(round(1e6*timestep))}us.csv"
        with path.open(newline="") as stream:
            rows=list(csv.DictReader(stream))
        time=np.array([float(r["time_s"]) for r in rows])
        lock=np.array([float(r["lock_margin_m"])*1000 for r in rows])
        contact=np.array([r["contact_detected"]=="True" for r in rows])
        thrust=np.array([float(r["control_0"]) for r in rows])
        axes[0].plot(time,lock,color=color,label=label)
        axes[1].step(time,contact.astype(int),where="post",color=color,label=label)
        axes[2].plot(time,thrust,color=color,label=label)
    for ax in axes:
        ax.axvline(7.2,color="gray",ls="--",lw=1,label="planned lift completion")
        ax.grid(True,alpha=0.35)
    axes[0].set_ylabel("lock margin (mm)")
    axes[1].set_ylabel("contact detected")
    axes[2].set_ylabel("thrust command (N)")
    axes[2].set_xlabel("simulation time (s)")
    axes[2].set_xlim(6.9,7.7)
    axes[0].legend(loc="lower left",fontsize=8)
    fig.suptitle("Seed 0, +10 mm: step-size divergence after lift completion")
    fig.tight_layout();fig.savefig(OUT/"step_size_divergence.png",dpi=180);plt.close(fig)


def _contact_state_distribution_plot():
    with (OUT/"gate_trials.csv").open(newline="") as stream:
        rows=list(csv.DictReader(stream))
    fig,axes=plt.subplots(1,2,figsize=(11,4.8))
    lookup={(int(r["repeat"]),int(r["height_mm"]),float(r["physics_timestep_s"])):r
            for r in rows}
    for repeat in range(5):
        for height in HEIGHT_MM:
            a=lookup[(repeat,height,0.001)]
            b=lookup[(repeat,height,0.0005)]
            for ax,xkey,ykey,xscale in (
                (axes[0],"contact_point_L_z_m","vnormal_contact_point_mps",1000),
                (axes[1],"alpha_pre_rad","dalpha_pre_rad_s",180/np.pi),
            ):
                ax.plot([float(a[xkey])*xscale,float(b[xkey])*xscale],
                        [float(a[ykey]),float(b[ykey])],c="0.75",lw=0.7,zorder=1)
    seen=set()
    for row in rows:
        outcome=row["event_outcome"]
        timestep=float(row["physics_timestep_s"])
        key=(outcome,timestep)
        label=f"{outcome}, {timestep*1000:g} ms" if key not in seen else None
        seen.add(key)
        color="tab:green" if outcome=="S" else "tab:red"
        marker="o" if timestep==0.001 else "^"
        axes[0].scatter(float(row["contact_point_L_z_m"])*1000,
                        float(row["vnormal_contact_point_mps"]),
                        c=color,marker=marker,s=60,edgecolors="black",linewidths=0.4,
                        label=label,zorder=3)
        axes[1].scatter(float(row["alpha_pre_rad"])*180/np.pi,
                        float(row["dalpha_pre_rad_s"]),
                        c=color,marker=marker,s=60,edgecolors="black",linewidths=0.4,
                        zorder=3)
    axes[0].set(xlabel="first contact point z in payload frame (mm)",
                ylabel="precontact normal relative speed (m/s)")
    axes[1].set(xlabel="precontact hook joint angle (deg)",
                ylabel="precontact hook joint rate (rad/s)")
    for ax in axes:ax.grid(True,alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("Paired first-contact states: outcome changes with physics step size")
    fig.tight_layout();fig.savefig(OUT/"contact_state_distribution.png",dpi=180);plt.close(fig)


def _clock_alignment_check(reference, perturbation):
    rows=[]
    for timestep in (0.001,0.0005,0.00025):
        for reset_clock in (False,True):
            result=simulate(reference,perturbation,timestep,reset_clock=reset_clock)
            rows.append({
                "physics_timestep_s":timestep,"reset_initial_clock_to_zero":reset_clock,
                "event_outcome":result["event_outcome"],
                "first_physical_s":result["first_physical"]["first_contact_time_s"],
                "last_contact_s":result["last_contact_time_s"],
                "final_half_second_contact_ratio":result["final_half_second_contact_ratio"],
            })
    _write_csv(rows,OUT/"clock_alignment_check.csv")


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    _geometry_inventory()
    normal,tangent,_,_=_nominal_contact_basis()
    references={}
    for z in HEIGHT_MM:
        cmd=SpeedPreservingCommand(1.25,z/1000,0.0,0.0)
        references[z]=apply_common_post_capture_policy(build_multispeed_reference(cmd,normal,tangent),dt=DT)
    _reference_boundary_checks(references)
    rows=[]; details=[]
    seeds=perturbations()[:5]
    for repeat,seed,perturbation in seeds:
        for z in HEIGHT_MM:
            for timestep in TIMESTEPS_S:
                print(f"A gate seed={repeat} z={z:+}mm dt={timestep*1000:.1f}ms",flush=True)
                result=simulate(references[z],perturbation,timestep,
                                keep_trace=(repeat==0 and z==10))
                if result["trace"]:
                    name=f"trace_seed0_z10_dt{int(round(1e6*timestep))}us.csv"
                    _write_csv(result["trace"],OUT/name)
                rows.append(_flatten(repeat,seed,perturbation,z,result))
                details.append({"repeat":repeat,"seed":seed,"height_mm":z,**result})
                _write_csv(rows,OUT/"gate_trials.csv")
                with (OUT/"gate_details.json").open("w") as stream:
                    json.dump(details,stream,indent=2)
    for outcome in ("S","E"):
        match=next((d for d in details if d["event_outcome"]==outcome and
                    d["physics_timestep_s"]==0.001 and d["first_physical"]),None)
        if match:
            _geometry_plot(match["first_physical"],outcome,OUT/f"contact_geometry_{outcome}.png")
    _gate_trace_plot()
    _contact_state_distribution_plot()
    _clock_alignment_check(references[10],seeds[0][2])


if __name__=="__main__":
    main()
