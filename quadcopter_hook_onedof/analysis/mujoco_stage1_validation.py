"""High-rate paired C5 revalidation; unchanged plant and controller.

All new outputs live in a separate directory. Success classification is offline.
The physical MjData is initialized once and never reset at contact. A separate
diagnostic MjData computes synchronized site kinematics without changing the
simulation's solver, warm start, sensors or controller inputs.
"""

import argparse
import copy
import json
from pathlib import Path
import time

import numpy as np

from quadcopter_hook_onedof.analysis.compare_hook_tip_continuity import DEFAULT_CONFIG
from quadcopter_hook_onedof.analysis.trajectory_feasibility import digest, json_safe
from quadcopter_hook_onedof.planning.hook_tip_continuous import construct_hook_tip_reference


PACKAGE = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PACKAGE / "trajectories" / "continuity_revision" / "stage1_revalidation_20261014"
METHODS = ("legacy", "c5_continuous")


def write_json(path, value):
    Path(path).write_text(json.dumps(json_safe(value), indent=2, allow_nan=False) + "\n", encoding="utf-8")


def boolean_episodes(t, mask, dt):
    mask = np.asarray(mask, dtype=bool)
    starts = np.flatnonzero(mask & ~np.r_[False, mask[:-1]])
    ends = np.flatnonzero(mask & ~np.r_[mask[1:], False])
    return [{"start_s": float(t[a]), "end_s": float(t[b]), "samples": int(b - a + 1),
             "duration_s": float((b - a + 1) * dt)} for a, b in zip(starts, ends)]


def capture_classification(t, present, margin, first_time, planned_time, dt):
    """Phase-2 geometric contact/lock checks, anchored to actual first contact.

Not contact-force duty ratio. The compatible definition permits brief breaks
and recontacts; uninterrupted contact and geometric engagement are reported too.
"""
    from quadcopter_hook_onedof.tests.test_hook_capture_phase2 import (
        CAPTURE_EVOLUTION_WINDOW_S, CONTACT_SUCCESS_RATIO, FIRST_PEAK_WINDOW_S, _classify_outcome,
    )
    anchor = planned_time if first_time is None else first_time
    observe = (t >= anchor - 1e-9) & (t <= anchor + FIRST_PEAK_WINDOW_S + 1e-9)
    early = (t >= anchor - 1e-9) & (t <= anchor + CAPTURE_EVOLUTION_WINDOW_S + 1e-9)
    tail = t >= t[-1] - 0.5 - 1e-9
    ratio = float(np.mean(present[observe])) if np.any(observe) else 0.0
    held = bool(np.mean(present[tail]) > 0.8)
    ever = bool(np.any(margin[early] > 0))
    lock_end = bool(np.any(early) and margin[early][-1] > 0)
    compatible = _classify_outcome(None if first_time is None else {}, ratio, held)
    sustained = compatible == "sustained_capture" and ever and lock_end
    outcome = "no_contact" if first_time is None else "sustained_capture" if sustained else "transient_escape"
    after = t >= anchor - 1e-9
    episodes = boolean_episodes(t[after], present[after], dt)
    lock_episodes = boolean_episodes(t[after], margin[after] > 0, dt)
    early_episodes = boolean_episodes(t[early], margin[early] > 0, dt)
    breaks = int(np.count_nonzero(present[after][:-1] & ~present[after][1:]))
    return {"outcome": outcome, "phase2_contact_outcome": compatible,
        "observation_start_s": float(anchor), "observation_duration_s": FIRST_PEAK_WINDOW_S,
        "geometry_window_duration_s": CAPTURE_EVOLUTION_WINDOW_S,
        "geometric_contact_fraction": ratio, "required_geometric_contact_fraction": CONTACT_SUCCESS_RATIO,
        "lock_ever_entered_early": ever, "lock_held_at_early_window_end": lock_end,
        "terminal_contact_window_s": 0.5, "terminal_contact_fraction": float(np.mean(present[tail])),
        "held_at_end": held, "contact_break_count_after_first": breaks,
        "contact_reentry_count_after_first": max(0, len(episodes) - 1),
        "continuous_contact_entire_observation": bool(first_time is not None and np.all(present[observe])),
        "first_contact_episode_s": episodes[0]["duration_s"] if episodes else 0.0,
        "longest_contact_episode_s": max((e["duration_s"] for e in episodes), default=0.0),
        "longest_geometric_lock_episode_s": max((e["duration_s"] for e in lock_episodes), default=0.0),
        "contact_episodes": episodes, "lock_episodes": lock_episodes,
        "early_lock_episodes": early_episodes, "allows_breaks_and_recontacts": True}


def build_reference(config, speed, method):
    local = copy.deepcopy(config)
    local["planner"]["target_speed"] = speed
    local["variant"] = "c5_continuous" if method == "c5_late_lift_ablation" else method
    p, v, a, yaw, modes, durations, debug = construct_hook_tip_reference(local)
    ref = {"label": f"{method}, {speed:g}m/s", "variant": {"kind": method, "speed": speed},
           "pos_ref": p, "vel_ref": v, "acc_ref": a, "yaw_ref": yaw, "ctrl_type": modes,
           "durations": durations, "flatness_debug": debug, "hook_pos_ref": debug["hook_pos_ref"],
           "hook_vel_ref": debug["hook_vel_ref"], "hook_acc_ref": debug["hook_acc_ref"],
           "init_pos_load": np.asarray(local["planner"]["init_pos_load"]), "init_yaw_load": local["planner"]["load_yaw"]}
    if method == "c5_late_lift_ablation":
        from quadcopter_hook_onedof.planning.post_capture_policy import apply_common_post_capture_policy
        # Existing diagnostic policy: preserves 0.70s after planned capture, then
        # uses an existing C3 CoM lift completion. Main planner remains untouched.
        ref = apply_common_post_capture_policy(ref, dt=local["planner"]["dt"])
        ref["variant"]["kind"] = method
    return ref


def rollout(reference, perturbation):
    import mujoco
    from scipy.spatial.transform import Rotation
    from quadcopter_hook_onedof.ctrl.RobustGeomControl import RobustGeomControl
    from quadcopter_hook_onedof.tests.test_hook_tip_flatness_phase1 import DT, LOAD_MASS, _asset_path
    from quadcopter_hook_onedof.tests.test_hook_capture_phase2 import _contact_info, _escape_margin_from_payload_frame, _relative_velocity_components

    model = mujoco.MjModel.from_xml_path(_asset_path("hook_scenario.xml"))
    model.body_mass[4] = LOAD_MASS  # Existing experiment initialization, unchanged.
    data = mujoco.MjData(model)
    probe = mujoco.MjData(model)  # Diagnostic kinematics only, never integrated.
    mujoco.mj_step(model, data)
    controller = RobustGeomControl(model, data, drone_type="large_quad")
    base_mass = controller.mass
    p, v, a, yaw = [reference[key] for key in ("pos_ref", "vel_ref", "acc_ref", "yaw_ref")]
    q0 = np.roll(Rotation.from_euler("xyz", [0, perturbation.get("theta", 0), yaw[0]]).as_quat(), 1)
    data.qpos[:8] = np.hstack((p[0] + perturbation.get("drone_pos", np.zeros(3)), q0, perturbation.get("alpha", 0)))
    data.qpos[8:] = np.hstack((reference["init_pos_load"][:2], 0,
                             np.roll(Rotation.from_euler("xyz", [0, 0, reference["init_yaw_load"]]).as_quat(), 1)))
    data.qvel[:] = 0
    data.qvel[:3] = perturbation.get("drone_vel", np.zeros(3))
    mujoco.mj_forward(model, data)
    ids = {name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name) for name in ("hook0_tip", "payload_hook_point")}
    bodies = {name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) for name in ("drone", "hook0", "hook1", "load1")}
    jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    dt = float(model.opt.timestep)
    steps_per_ctrl = int(round(DT / dt))
    count = (len(p) - 1) * steps_per_ctrl
    capture_row = next(i for i, mode in enumerate(reference["ctrl_type"]) if "geom_load" in mode)
    planned_time = capture_row * DT

    def snapshot():
        probe.qpos[:] = data.qpos
        probe.qvel[:] = data.qvel
        mujoco.mj_kinematics(model, probe)
        mujoco.mj_comPos(model, probe)
        mujoco.mj_comVel(model, probe)
        positions, velocities = {}, {}
        for name, site in ids.items():
            positions[name] = probe.site_xpos[site].copy()
            mujoco.mj_jacSite(model, probe, jacp, jacr, site)
            velocities[name] = jacp @ data.qvel
        rot = probe.xmat[bodies["hook1"]].reshape(3, 3).copy()
        rel_pos = rot.T @ (positions["hook0_tip"] - positions["payload_hook_point"])
        return {"time": float(data.time), "hook_tip_pos": positions["hook0_tip"], "hook_tip_vel": velocities["hook0_tip"],
            "payload_hook_pos": positions["payload_hook_point"], "payload_hook_vel": velocities["payload_hook_point"],
            "rel_vel": velocities["hook0_tip"] - velocities["payload_hook_point"], "hook_tip_payload_frame": rel_pos,
            "R_payload_hook": rot, "alpha": float(data.qpos[7]), "dalpha": float(data.qvel[6]),
            "quad_pos": data.qpos[:3].copy(), "quad_vel": data.qvel[:3].copy(), "quad_quat_wxyz": data.qpos[3:7].copy(),
            "quad_body_omega": data.qvel[3:6].copy()}

    shapes = {"t": (), "state_t": (), "reference_t": (), "qpos": (model.nq,), "qvel": (model.nv,),
              "quad_pos": (3,), "quad_vel": (3,), "quad_quat_wxyz": (4,), "alpha": (), "dalpha": (),
              "hook_tip_pos_before": (3,), "hook_tip_vel_before": (3,), "payload_hook_pos_before": (3,), "payload_hook_vel_before": (3,),
              "relative_position_payload_before": (3,), "relative_velocity_world_before": (3,),
              "reference_position": (3,), "reference_velocity": (3,), "reference_acceleration": (3,),
              "controller_command": (4,), "actuator_force": (4,), "unclipped_thrust": (), "controller_mass": (),
              "contact_present": (), "hook_hook_contact": (), "hook_load_contact": (), "lock_margin": (),
              "contact_force_world_on_hook": (3,), "contact_force_magnitudes_sum": (), "contact_pair_count": (),
              "saturation": (4,), "thrust_software_saturation": ()}
    trace = {name: np.empty((count,) + shape) for name, shape in shapes.items()}
    first = None
    raw_thrust, command, active_mass = 0.0, np.zeros(4), base_mass
    started = time.monotonic()
    for step in range(count):
        idx = step // steps_per_ctrl
        if step % steps_per_ctrl == 0:
            cur_pos = data.qpos[:3].copy()
            cur_vel = data.qvel[:3].copy()
            cur_quat = data.xquat[1].copy()  # Same cached input as original harness.
            mode = reference["ctrl_type"][idx]
            active_mass = base_mass + (float(mode[-5:]) if "geom_load" in mode else 0)
            controller.mass = active_mass
            command = controller.compute_pos_control(cur_pos, cur_quat, cur_vel, data.sensordata[:3].copy(),
                p[idx], target_vel=v[idx], target_acc=a[idx], target_rpy=np.array([0, 0, yaw[idx]]))
            data.ctrl = command
            # Read-only reconstruction of this controller's pre-clipping thrust.
            A = (-controller.k_r * (cur_pos - p[idx]) - controller.k_v * (cur_vel - v[idx])
                 - controller.k_i * controller.int_pos_e + active_mass * controller.gravity * np.array([0, 0, 1])
                 + active_mass * a[idx] + controller._mu_r(cur_pos - p[idx], cur_vel - v[idx]))
            rotation = Rotation.from_quat(np.roll(cur_quat, -1)).as_matrix()
            raw_thrust = float(A @ rotation[:, 2])
            if not np.isclose(np.clip(raw_thrust, 0, model.actuator_ctrlrange[0, 1]), command[0], atol=1e-10):
                raise RuntimeError("Diagnostic thrust does not match the unchanged controller")
        pre = snapshot()
        mujoco.mj_step(model, data, 1)  # Exactly the original integration path.
        contact = _contact_info(model, data, ids["payload_hook_point"])
        forces, contacts = np.zeros(3), []
        sum_magnitudes = 0.0
        for k in range(data.ncon):
            hit = data.contact[k]
            b1, b2 = int(model.geom_bodyid[hit.geom1]), int(model.geom_bodyid[hit.geom2])
            if not ((b1 == bodies["hook0"] and b2 in (bodies["hook1"], bodies["load1"])) or
                    (b2 == bodies["hook0"] and b1 in (bodies["hook1"], bodies["load1"]))):
                continue
            wrench = np.zeros(6)
            mujoco.mj_contactForce(model, data, k, wrench)
            world = hit.frame.reshape(3, 3).T @ wrench[:3]
            world *= -1 if b1 == bodies["hook0"] else 1
            forces += world
            sum_magnitudes += float(np.linalg.norm(world))
            if first is None:
                contacts.append({"geom_ids": [int(hit.geom1), int(hit.geom2)], "point_world": hit.pos.copy(),
                                 "force_world_on_hook": world.copy(), "wrench_contact_frame": wrench.copy(), "distance_m": float(hit.dist)})
        if first is None and contact is not None:
            post = snapshot()
            vn, vt, vt_mag, tangent = _relative_velocity_components(pre, contact["normal_world"])
            first = {"detected_time_s": float(data.time), "solver_geometry_time_s": pre["time"],
                     "timestamp_resolution_s": dt, "pre": pre, "post": post, "contact": contact,
                     "relative_velocity_normal_mps": vn, "relative_velocity_tangent_mps": vt,
                     "relative_velocity_tangent_magnitude_mps": vt_mag, "tangent_world": tangent,
                     "reference_time_s": idx * DT, "reference_position": p[idx], "reference_velocity": v[idx],
                     "reference_acceleration": a[idx], "controller_command": command.copy(),
                     "actuator_force": data.actuator_force.copy(), "contact_force_world_on_hook": forces.copy(),
                     "contact_pairs": contacts, "first_step_impulse_world_ns": forces * dt}
        bounded = np.clip(command, model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
        saturation = np.abs(command - bounded) > 1e-9
        software_sat = not np.isclose(raw_thrust, command[0], atol=1e-9)
        saturation[0] |= software_sat
        values = {"t": data.time, "state_t": pre["time"], "reference_t": idx * DT,
            "qpos": data.qpos, "qvel": data.qvel, "quad_pos": data.qpos[:3], "quad_vel": data.qvel[:3], "quad_quat_wxyz": data.qpos[3:7],
            "alpha": data.qpos[7], "dalpha": data.qvel[6], "hook_tip_pos_before": pre["hook_tip_pos"],
            "hook_tip_vel_before": pre["hook_tip_vel"], "payload_hook_pos_before": pre["payload_hook_pos"],
            "payload_hook_vel_before": pre["payload_hook_vel"], "relative_position_payload_before": pre["hook_tip_payload_frame"],
            "relative_velocity_world_before": pre["rel_vel"], "reference_position": p[idx], "reference_velocity": v[idx],
            "reference_acceleration": a[idx], "controller_command": command, "actuator_force": data.actuator_force,
            "unclipped_thrust": raw_thrust, "controller_mass": active_mass, "contact_present": contact is not None,
            "hook_hook_contact": contact is not None and contact["kind"] == "hook_hook",
            "hook_load_contact": contact is not None and contact["kind"] == "hook_load",
            "lock_margin": _escape_margin_from_payload_frame(pre["hook_tip_payload_frame"]),
            "contact_force_world_on_hook": forces, "contact_force_magnitudes_sum": sum_magnitudes,
            "contact_pair_count": len(contacts) if first is None else sum(1 for k in range(data.ncon)
                if bodies["hook0"] in (int(model.geom_bodyid[data.contact[k].geom1]), int(model.geom_bodyid[data.contact[k].geom2]))
                and (bodies["hook1"] in (int(model.geom_bodyid[data.contact[k].geom1]), int(model.geom_bodyid[data.contact[k].geom2]))
                     or bodies["load1"] in (int(model.geom_bodyid[data.contact[k].geom1]), int(model.geom_bodyid[data.contact[k].geom2])))),
            "saturation": saturation, "thrust_software_saturation": software_sat}
        for key, value in values.items():
            trace[key][step] = value
    if not all(np.all(np.isfinite(trace[key])) for key in trace):
        raise RuntimeError("Nonfinite simulation trace")
    first_time = first["detected_time_s"] if first is not None else None
    outcome = capture_classification(trace["t"], trace["contact_present"].astype(bool), trace["lock_margin"], first_time, planned_time, dt)
    metrics = summarize_trace(trace, first_time, planned_time, dt)
    return {"first_contact": first, "capture": outcome, "metrics": metrics, "planned_contact_time_s": planned_time,
            "scheduled_mass_switch_time_s": planned_time + 0.001, "solver_dt_s": dt,
            "actuator_ctrlrange": model.actuator_ctrlrange.tolist(), "wall_seconds": time.monotonic() - started}, trace


def summarize_trace(trace, first_time, planned_time, dt):
    t = trace["t"]
    pos_error = trace["quad_pos"] - trace["reference_position"]
    # Reference/feedback comparison at control input is also saved in full trace;
    # this metric uses end-of-substep state vs zero-order-held reference.
    vel_error = trace["quad_vel"] - trace["reference_velocity"]
    anchor = planned_time if first_time is None else first_time
    result = {"position_rmse_xyz_m": np.sqrt(np.mean(pos_error ** 2, axis=0)).tolist(),
        "position_rms_norm_m": float(np.sqrt(np.mean(np.sum(pos_error ** 2, axis=1)))),
        "max_position_error_m": float(np.linalg.norm(pos_error, axis=1).max()),
        "velocity_rmse_xyz_mps": np.sqrt(np.mean(vel_error ** 2, axis=0)).tolist(),
        "max_velocity_error_mps": float(np.linalg.norm(vel_error, axis=1).max()),
        "thrust_peak_n": float(trace["controller_command"][:, 0].max()),
        "unclipped_thrust_peak_n": float(trace["unclipped_thrust"].max()),
        "saturation_fraction_per_actuator": np.mean(trace["saturation"], axis=0).tolist(),
        "saturation_seconds_per_actuator": (np.sum(trace["saturation"], axis=0) * dt).tolist(),
        "saturation_any": bool(np.any(trace["saturation"])),
        "first_contact_delay_s": None if first_time is None else first_time - planned_time}
    for name, lower, upper in (("immediate", 0, 0.05), ("early_lift", 0.05, 0.6), ("late_lift", 0.6, 2), ("post_contact", 0, 2)):
        mask = (t >= anchor + lower - 1e-9) & (t <= anchor + upper + 1e-9)
        if not np.any(mask):
            continue
        indices = np.flatnonzero(mask)
        peak = indices[np.argmax(np.abs(trace["alpha"][mask]))]
        force = trace["contact_force_world_on_hook"][mask]
        result[name] = {"start_s": float(anchor + lower), "duration_s": upper - lower,
            "alpha_peak_rad": float(abs(trace["alpha"][peak])), "alpha_signed_peak_rad": float(trace["alpha"][peak]),
            "alpha_peak_time_after_contact_s": float(t[peak] - anchor), "dalpha_peak_radps": float(np.max(np.abs(trace["dalpha"][mask]))),
            "contact_force_peak_n": float(np.linalg.norm(force, axis=1).max()),
            "contact_force_magnitudes_peak_n": float(trace["contact_force_magnitudes_sum"][mask].max()),
            "contact_impulse_vector_ns": (np.sum(force, axis=0) * dt).tolist(),
            "contact_impulse_vector_norm_ns": float(np.linalg.norm(np.sum(force, axis=0) * dt)),
            "contact_impulse_magnitude_integral_ns": float(np.sum(np.linalg.norm(force, axis=1)) * dt),
            "reference_velocity_abs_peak_xyz_mps": np.max(np.abs(trace["reference_velocity"][mask]), axis=0).tolist(),
            "reference_acceleration_abs_peak_xyz_mps2": np.max(np.abs(trace["reference_acceleration"][mask]), axis=0).tolist(),
            "actual_velocity_abs_peak_xyz_mps": np.max(np.abs(trace["quad_vel"][mask]), axis=0).tolist(),
            "position_rms_norm_m": float(np.sqrt(np.mean(np.sum(pos_error[mask] ** 2, axis=1)))),
            "thrust_peak_n": float(np.max(trace["controller_command"][mask, 0])),
            "saturation_fraction_per_actuator": np.mean(trace["saturation"][mask], axis=0).tolist()}
    return result


def run(config, speeds, repeats, seed, output, ablation=False, resume=False):
    from quadcopter_hook_onedof.tests.test_hook_tip_flatness_phase1 import _make_initial_perturbation
    from quadcopter_hook_onedof.tests.test_hook_capture_phase2 import LOCK_REGION_XZ_MIN, LOCK_REGION_XZ_MAX
    if config["planner"]["dt"] != 0.01 or config["planner"]["load_mass"] != 0.1:
        raise ValueError("Existing simulation requires dt=.01, model load mass=.1")
    if config["continuity"] != {"timing_mode": "grid_aligned", "post_capture_branch": "success"}:
        raise ValueError("Main experiment must use existing grid-aligned success reference")
    if config["planner"].get("capture_velocity") is not None:
        raise ValueError("Use existing target_speed planning, not an explicit capture velocity")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    source_paths = [PACKAGE / p for p in ("assets/hook_scenario.xml", "ctrl/GeomControl.py", "ctrl/RobustGeomControl.py",
        "planning/hook_tip_flatness.py", "planning/hook_tip_continuous.py", "planning/post_capture_policy.py",
        "tests/test_hook_capture_phase2.py", "tests/test_hook_tip_flatness_phase1.py")]
    source = {str(p.relative_to(PACKAGE)): digest(p) for p in source_paths}
    rng = np.random.default_rng(seed)
    pairs = []
    for speed in speeds:
        for repeat in range(repeats + 1):
            state = copy.deepcopy(rng.bit_generator.state)
            perturbation = {} if repeat == 0 else _make_initial_perturbation(rng)
            pairs.append({"pair_id": f"v{speed:g}_r{repeat:02d}", "speed": speed, "repeat": repeat,
                "random_seed": seed, "rng_state_before": state, "perturbation": perturbation})
    manifest = json_safe({"schema_version": 1, "config": config, "speeds": speeds, "repeats": repeats, "seed": seed,
        "ablation": ablation, "pairs": pairs, "source_sha256": source,
        "policy": "Unchanged scheduled controller-mass switch at reference geom_load boundary; not online capture detection or real-vehicle policy",
        "classifier": {"primary": "Phase2 geometric contact fraction >=.8 over actual first-contact+2s, final .5s geometric contact fraction >.8, lock region entered and held at end of first-contact+.6s",
            "lock_region_min_xz_m": LOCK_REGION_XZ_MIN, "lock_region_max_xz_m": LOCK_REGION_XZ_MAX,
            "allows_short_breaks_and_recontact": True, "force_fraction_used_for_success": False},
        "time_convention": "contact detected at integration end; geometry/force solve applies at preceding state_t. Record before/after bracket at 1ms resolution",
        "state_integrity": "physical data.qpos/qvel set only at initialization; separate non-integrated probe computes site kinematics"})
    if manifest_path.exists():
        if not resume or json.loads(manifest_path.read_text()) != manifest:
            raise ValueError("Existing output requires --resume and identical manifest")
    else:
        write_json(manifest_path, manifest)
    (output / "trials").mkdir(exist_ok=True)
    refs = {(speed, method): build_reference(config, speed, method) for speed in speeds for method in METHODS}
    if ablation and 1.5 in speeds:
        refs[(1.5, "c5_late_lift_ablation")] = build_reference(config, 1.5, "c5_late_lift_ablation")
    for (speed, method), ref in refs.items():
        file = output / f"reference_{method}_v{speed:g}.npz"
        if not file.exists():
            np.savez_compressed(str(file), t=np.arange(len(ref["pos_ref"])) * .01,
                position=ref["pos_ref"], velocity=ref["vel_ref"], acceleration=ref["acc_ref"], hook_position=ref["hook_pos_ref"])
    results = []
    for pair in pairs:
        methods = list(METHODS) + (["c5_late_lift_ablation"] if ablation and pair["speed"] == 1.5 else [])
        for method in methods:
            trial_id = pair["pair_id"] + "_" + method
            path = output / "trials" / (trial_id + ".json")
            trace_path = path.with_suffix(".npz")
            if resume and path.exists() and trace_path.exists():
                result = json.loads(path.read_text())
                if result["trace_sha256"] != digest(trace_path):
                    raise ValueError("Trace checksum mismatch on resume")
            else:
                result, trace = rollout(refs[(pair["speed"], method)], pair["perturbation"])
                np.savez_compressed(str(trace_path), **trace)
                result.update({"trial_id": trial_id, "pair_id": pair["pair_id"], "method": method,
                    "target_speed_mps": pair["speed"], "repeat": pair["repeat"], "random_seed": seed,
                    "perturbation": pair["perturbation"], "trace_file": str(trace_path.resolve()), "trace_sha256": digest(trace_path)})
                write_json(path, result)
            results.append(result)
            print(f"{len(results)}: {trial_id} -> {result['capture']['outcome']}; "
                  f"alpha={result['metrics']['post_contact']['alpha_peak_rad']:.4f}rad; {result['wall_seconds']:.2f}s", flush=True)
    write_json(output / "all_trials.json", results)
    if not all(digest(PACKAGE / key) == sha for key, sha in source.items()):
        raise RuntimeError("An original model/controller/planner source changed during execution")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--speeds", nargs="+", type=float, default=[1, 1.25, 1.5, 1.75])
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--seed", type=int, default=20260714)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--ablation", action="store_true", help="Separate 1.5m/s late-lift diagnostic using existing policy")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run(json.loads(args.config.read_text()), args.speeds, args.repeats, args.seed, args.output_dir, args.ablation, args.resume)


if __name__ == "__main__":
    main()
