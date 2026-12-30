import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from quadcopter_hook_onedof.ctrl.RobustGeomControl import RobustGeomControl
from quadcopter_hook_onedof.planning.fast_hook_trajectory import (
    DRONE_HOOK_TIP_OFFSET_BODY,
    construct_fast_hook_trajectory,
    _rot_z,
)
from quadcopter_hook_onedof.planning.hook_tip_flatness import (
    construct_cable_equivalent_hook_tip_reference,
)
from quadcopter_hook_onedof.tests.test_preimpact_state_transportation import (
    BASELINE_APPROACH_DISTANCE,
    BASELINE_HOOK_SPEED,
    CONTACT_FORCE_THRESHOLD_N,
    CONTACT_SUCCESS_RATIO,
    CRUISE_EXTRA_S,
    CRUISE_SPEED,
    DT,
    FIRST_PEAK_WINDOW_S,
    HOOK_HEIGHT_MARGIN,
    HOOK_Y_OFFSET,
    LIFT_HEIGHT,
    LOAD_MASS,
    PLOT_T_END,
    PLOT_T_START,
    _asset_path,
    _compute_constraint_force_world_at_site,
    compute_metrics,
    construct_preimpact_state_trajectory,
)


PHASE1_FIXED_X_OFFSET = -0.04
PHASE1_CAPTURE_Z_OFFSET = 0.0
ROBUSTNESS_RUNS = 15
ROBUSTNESS_SEED = 20260714
SPEED_SWEEP = (1.0, 1.25, 1.5, 1.75)
PHASE1_RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
PHASE1_DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


def _hook_tip_reference_from_com(pos_ref, yaw_ref):
    return np.asarray([
        pos + _rot_z(yaw) @ DRONE_HOOK_TIP_OFFSET_BODY
        for pos, yaw in zip(pos_ref, yaw_ref)
    ])


def _build_phase1_references(target_speed=BASELINE_HOOK_SPEED,
                             flat_terminal_mode="position_velocity_acceleration"):
    init_pos_load = np.array([0.0, 0.0, 0.64])
    init_yaw_load = 0.0
    target_pos_load = np.array([9.0, 0.0, 0.66])

    baseline_pos, baseline_vel, baseline_yaw, baseline_ctrl, baseline_durations = construct_fast_hook_trajectory(
        init_pos_load=init_pos_load,
        load_yaw=init_yaw_load,
        load_mass=LOAD_MASS,
        target_speed=target_speed,
        cruise_speed=CRUISE_SPEED,
        dt=DT,
        approach_distance=BASELINE_APPROACH_DISTANCE,
        hook_height_margin=HOOK_HEIGHT_MARGIN,
        hook_y_offset=HOOK_Y_OFFSET,
        lift_height=LIFT_HEIGHT,
        final_hold_s=2.0,
        cruise_extra_s=CRUISE_EXTRA_S,
        travel_axis="x",
    )
    baseline_acc = np.gradient(baseline_vel, DT, axis=0)

    fixed_pos, fixed_vel, fixed_yaw, fixed_ctrl, fixed_durations = construct_preimpact_state_trajectory(
        init_pos_load=init_pos_load,
        load_yaw=init_yaw_load,
        load_mass=LOAD_MASS,
        hook_speed=target_speed,
        x_offset=PHASE1_FIXED_X_OFFSET,
        y_offset=HOOK_Y_OFFSET,
        z_offset=PHASE1_CAPTURE_Z_OFFSET,
        cruise_speed=CRUISE_SPEED,
        keep_baseline_hook_time=True,
        dt=DT,
        travel_axis="x",
    )
    fixed_acc = np.gradient(fixed_vel, DT, axis=0)

    flat_pos, flat_vel, flat_acc, flat_yaw, flat_ctrl, flat_durations, flat_debug = (
        construct_cable_equivalent_hook_tip_reference(
            init_pos_load=init_pos_load,
            load_yaw=init_yaw_load,
            load_mass=LOAD_MASS,
            target_speed=target_speed,
            cruise_speed=CRUISE_SPEED,
            dt=DT,
            approach_distance=BASELINE_APPROACH_DISTANCE,
            capture_x_offset=PHASE1_FIXED_X_OFFSET,
            capture_y_offset=HOOK_Y_OFFSET,
            capture_z_offset=PHASE1_CAPTURE_Z_OFFSET,
            hook_height_margin=HOOK_HEIGHT_MARGIN,
            capture_acceleration=np.zeros(3),
            lift_height=LIFT_HEIGHT,
            cruise_extra_s=CRUISE_EXTRA_S,
            terminal_mode=flat_terminal_mode,
            travel_axis="x",
        )
    )

    return [
        {
            "label": "1 baseline COM trajectory",
            "variant": {"kind": "baseline_com", "speed": float(target_speed)},
            "pos_ref": baseline_pos,
            "vel_ref": baseline_vel,
            "acc_ref": baseline_acc,
            "yaw_ref": baseline_yaw,
            "ctrl_type": baseline_ctrl,
            "durations": baseline_durations,
            "hook_pos_ref": _hook_tip_reference_from_com(baseline_pos, baseline_yaw),
            "init_pos_load": init_pos_load,
            "init_yaw_load": init_yaw_load,
            "target_pos_load": target_pos_load,
        },
        {
            "label": "2 fixed x_offset = -0.04",
            "variant": {
                "kind": "fixed_x_offset",
                "x_offset": PHASE1_FIXED_X_OFFSET,
                "z_offset": PHASE1_CAPTURE_Z_OFFSET,
                "speed": float(target_speed),
            },
            "pos_ref": fixed_pos,
            "vel_ref": fixed_vel,
            "acc_ref": fixed_acc,
            "yaw_ref": fixed_yaw,
            "ctrl_type": fixed_ctrl,
            "durations": fixed_durations,
            "hook_pos_ref": _hook_tip_reference_from_com(fixed_pos, fixed_yaw),
            "init_pos_load": init_pos_load,
            "init_yaw_load": init_yaw_load,
            "target_pos_load": target_pos_load,
        },
        {
            "label": "3 hook-tip flatness trajectory",
            "variant": {
                "kind": "hook_tip_flatness",
                "capture_x_offset_for_state": PHASE1_FIXED_X_OFFSET,
                "capture_z_offset_for_state": PHASE1_CAPTURE_Z_OFFSET,
                "effective_length": flat_debug["effective_length"],
                "speed": float(target_speed),
                "terminal_mode": flat_terminal_mode,
            },
            "pos_ref": flat_pos,
            "vel_ref": flat_vel,
            "acc_ref": flat_acc,
            "yaw_ref": flat_yaw,
            "ctrl_type": flat_ctrl,
            "durations": flat_durations,
            "hook_pos_ref": flat_debug["hook_pos_ref"],
            "hook_vel_ref": flat_debug["hook_vel_ref"],
            "hook_acc_ref": flat_debug["hook_acc_ref"],
            "flatness_debug": flat_debug,
            "init_pos_load": init_pos_load,
            "init_yaw_load": init_yaw_load,
            "target_pos_load": target_pos_load,
        },
    ]


def _build_hook_tip_ablation_references(target_speed=BASELINE_HOOK_SPEED):
    labels = [
        ("1 position only", "position"),
        ("2 position + velocity", "position_velocity"),
        ("3 position + velocity + acceleration", "position_velocity_acceleration"),
    ]
    references = []
    for label, terminal_mode in labels:
        reference = _build_phase1_references(
            target_speed=target_speed,
            flat_terminal_mode=terminal_mode,
        )[2]
        reference["label"] = label
        reference["variant"]["kind"] = "hook_tip_ablation"
        reference["variant"]["terminal_mode"] = terminal_mode
        references.append(reference)
    return references


def _name(model, obj_type, obj_id, fallback):
    return mujoco.mj_id2name(model, obj_type, int(obj_id)) or fallback


def _first_hook_payload_contact(model, data, payload_hook_site_id, load_yaw):
    hook_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hook0")
    payload_bodies = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hook1"),
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "load1"),
    }
    payload_bodies = {body for body in payload_bodies if body >= 0}
    if hook_body < 0 or not payload_bodies:
        return None

    R_load = _rot_z(load_yaw)
    for contact_idx in range(data.ncon):
        contact = data.contact[contact_idx]
        geom1 = int(contact.geom1)
        geom2 = int(contact.geom2)
        body1 = int(model.geom_bodyid[geom1])
        body2 = int(model.geom_bodyid[geom2])
        is_pair = (
            (body1 == hook_body and body2 in payload_bodies)
            or (body2 == hook_body and body1 in payload_bodies)
        )
        if not is_pair:
            continue

        point = np.asarray(contact.pos, dtype=float).copy()
        normal = np.asarray(contact.frame, dtype=float).reshape(3, 3)[0].copy()
        payload_hook_pos = data.site_xpos[payload_hook_site_id].copy()
        return {
            "time": float(data.time),
            "point_world": point,
            "point_payload_frame": R_load.T @ (point - payload_hook_pos),
            "normal_world": normal,
            "distance": float(contact.dist),
            "geom1": _name(model, mujoco.mjtObj.mjOBJ_GEOM, geom1, f"geom{geom1}"),
            "geom2": _name(model, mujoco.mjtObj.mjOBJ_GEOM, geom2, f"geom{geom2}"),
            "body1": _name(model, mujoco.mjtObj.mjOBJ_BODY, body1, f"body{body1}"),
            "body2": _name(model, mujoco.mjtObj.mjOBJ_BODY, body2, f"body{body2}"),
        }
    return None


def _augment_phase1_metrics(out):
    metrics = out["metrics"]
    hook_err = out["hook_tip_pos"] - out["hook_pos_ref"]
    hook_err_norm = np.linalg.norm(hook_err, axis=1)
    hook_idx = min(max(out["hook_idx"], 0), len(hook_err_norm) - 1)
    pre_mask = out["t"] <= out["hook_time"]
    first_mask = (out["t"] >= out["hook_time"]) & (out["t"] <= out["hook_time"] + FIRST_PEAK_WINDOW_S)

    metrics["hook_tip_at_hook_error"] = float(hook_err_norm[hook_idx])
    metrics["hook_tip_pre_rms"] = float(np.sqrt(np.mean(hook_err_norm[pre_mask] ** 2))) if np.any(pre_mask) else np.nan
    metrics["hook_tip_first_rms"] = float(np.sqrt(np.mean(hook_err_norm[first_mask] ** 2))) if np.any(first_mask) else np.nan
    metrics["hook_load_min_dist_first"] = (
        float(np.min(out["hook_load_dist"][first_mask])) if np.any(first_mask) else np.nan
    )

    contact = out.get("first_contact")
    if contact is None:
        metrics["first_contact_time_raw"] = np.nan
        metrics["contact_delay_raw"] = np.nan
        metrics["first_contact_point_px"] = np.nan
        metrics["first_contact_point_py"] = np.nan
        metrics["first_contact_point_pz"] = np.nan
        metrics["first_contact_normal_x"] = np.nan
        metrics["first_contact_normal_y"] = np.nan
        metrics["first_contact_normal_z"] = np.nan
        return

    point_payload = contact["point_payload_frame"]
    normal = contact["normal_world"]
    metrics["first_contact_time_raw"] = float(contact["time"])
    metrics["contact_delay_raw"] = float(contact["time"] - out["hook_time"])
    metrics["first_contact_point_px"] = float(point_payload[0])
    metrics["first_contact_point_py"] = float(point_payload[1])
    metrics["first_contact_point_pz"] = float(point_payload[2])
    metrics["first_contact_normal_x"] = float(normal[0])
    metrics["first_contact_normal_y"] = float(normal[1])
    metrics["first_contact_normal_z"] = float(normal[2])


def _run_reference(reference, perturbation=None, record_contact_force=False):
    model = mujoco.MjModel.from_xml_path(_asset_path("hook_scenario.xml"))
    data = mujoco.MjData(model)
    model.body_mass[4] = LOAD_MASS

    pos_ref = reference["pos_ref"]
    vel_ref = reference["vel_ref"]
    acc_ref = reference["acc_ref"]
    yaw_ref = reference["yaw_ref"]
    ctrl_type = reference["ctrl_type"]
    hook_pos_ref = reference["hook_pos_ref"]
    init_pos_load = reference["init_pos_load"]
    init_yaw_load = reference["init_yaw_load"]

    mujoco.mj_step(model, data)
    controller = RobustGeomControl(model, data, drone_type="large_quad")
    base_mass = controller.mass

    if perturbation is None:
        perturbation = {}
    pos_pert = np.asarray(perturbation.get("drone_pos", np.zeros(3)), dtype=float)
    vel_pert = np.asarray(perturbation.get("drone_vel", np.zeros(3)), dtype=float)
    theta_pert = float(perturbation.get("theta", 0.0))
    alpha_pert = float(perturbation.get("alpha", 0.0))

    q0 = np.roll(Rotation.from_euler("xyz", [0.0, theta_pert, yaw_ref[0]]).as_quat(), 1)
    data.qpos[0:8] = np.hstack((pos_ref[0, :] + pos_pert, q0, alpha_pert))
    data.qpos[8:] = np.hstack((
        init_pos_load[0:2],
        0.0,
        np.roll(Rotation.from_euler("xyz", [0.0, 0.0, init_yaw_load]).as_quat(), 1),
    ))
    data.qvel[:] = 0.0
    data.qvel[0:3] = vel_pert
    mujoco.mj_forward(model, data)

    hook_tip_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "hook0_tip")
    payload_hook_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "payload_hook_point")
    hook_idx = next((idx for idx, mode in enumerate(ctrl_type) if "geom_load" in mode), len(ctrl_type) - 1)
    hook_time = hook_idx * DT

    t_hist = []
    err_hist = []
    alpha_hist = []
    dalpha_hist = []
    vel_hist = []
    thrust_hist = []
    active_mass_hist = []
    constraint_hist = []
    target_pos_hist = []
    target_vel_hist = []
    target_acc_hist = []
    hook_tip_offset_hist = []
    hook_tip_pos_hist = []
    hook_tip_ref_hist = []
    payload_hook_pos_hist = []
    hook_load_rel_hist = []
    hook_load_dist_hist = []
    first_contact = None
    contact_force_t_hist = []
    contact_force_norm_hist = []
    if record_contact_force:
        hook_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hook0")
        payload_body_ids = {
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            for name in ("hook1", "load1")
        }

    simulation_step = 0.001
    steps_per_ctrl = int(DT / simulation_step)

    for i in range(int((pos_ref.shape[0] - 1) * DT / DT)):
        idx = min(i, pos_ref.shape[0] - 1)
        simtime = data.time
        pos = data.qpos[0:3].copy()
        quat = data.xquat[1, :].copy()
        vel = data.qvel[0:3].copy()
        ang_vel = data.sensordata[0:3].copy()
        alpha = float(data.qpos[7])
        dalpha = float(data.qvel[6])

        target_pos = pos_ref[idx, :]
        target_vel = vel_ref[idx, :]
        target_acc = acc_ref[idx, :]
        target_rpy = np.array([0.0, 0.0, yaw_ref[idx]])

        ctrl_mode = ctrl_type[min(idx, len(ctrl_type) - 1)]
        payload_mass = float(ctrl_mode[-5:]) if "geom_load" in ctrl_mode else 0.0
        active_mass = base_mass + payload_mass
        controller.mass = active_mass
        ctrl = controller.compute_pos_control(
            pos,
            quat,
            vel,
            ang_vel,
            target_pos,
            target_vel=target_vel,
            target_acc=target_acc,
            target_rpy=target_rpy,
        )
        data.ctrl = ctrl

        for _ in range(steps_per_ctrl):
            mujoco.mj_step(model, data, 1)
            if first_contact is None:
                first_contact = _first_hook_payload_contact(model, data, payload_hook_site_id, init_yaw_load)
            if record_contact_force:
                resultant = np.zeros(3)
                for contact_idx in range(data.ncon):
                    contact = data.contact[contact_idx]
                    b1 = int(model.geom_bodyid[contact.geom1])
                    b2 = int(model.geom_bodyid[contact.geom2])
                    if not ((b1 == hook_body_id and b2 in payload_body_ids) or
                            (b2 == hook_body_id and b1 in payload_body_ids)):
                        continue
                    local_force = np.zeros(6)
                    mujoco.mj_contactForce(model, data, contact_idx, local_force)
                    if local_force[0] <= 0:
                        continue
                    world_force = np.asarray(contact.frame).reshape(3, 3).T @ local_force[:3]
                    resultant += -world_force if b1 == hook_body_id else world_force
                contact_force_t_hist.append(float(data.time))
                contact_force_norm_hist.append(float(np.linalg.norm(resultant)))

        constraint_force_w = _compute_constraint_force_world_at_site(model, data, hook_tip_site_id)
        hook_tip_pos = data.site_xpos[hook_tip_site_id].copy()
        payload_hook_pos = data.site_xpos[payload_hook_site_id].copy()

        t_hist.append(simtime)
        err_hist.append(pos - target_pos)
        alpha_hist.append(alpha)
        dalpha_hist.append(dalpha)
        vel_hist.append(vel)
        thrust_hist.append(float(ctrl[0]))
        active_mass_hist.append(active_mass)
        constraint_hist.append(constraint_force_w)
        target_pos_hist.append(target_pos)
        target_vel_hist.append(target_vel)
        target_acc_hist.append(target_acc)
        hook_tip_offset_hist.append(hook_tip_pos - pos)
        hook_tip_pos_hist.append(hook_tip_pos)
        hook_tip_ref_hist.append(hook_pos_ref[idx, :])
        payload_hook_pos_hist.append(payload_hook_pos)
        hook_load_rel_hist.append(hook_tip_pos - payload_hook_pos)
        hook_load_dist_hist.append(float(np.linalg.norm(hook_tip_pos - payload_hook_pos)))

    zeros = np.zeros((len(t_hist), 3))
    out = {
        "label": reference["label"],
        "variant": dict(reference["variant"]),
        "t": np.asarray(t_hist),
        "err": np.asarray(err_hist),
        "alpha": np.asarray(alpha_hist),
        "dalpha": np.asarray(dalpha_hist),
        "vel": np.asarray(vel_hist),
        "thrust": np.asarray(thrust_hist),
        "active_mass": np.asarray(active_mass_hist),
        "constraint_force": np.asarray(constraint_hist),
        "hook_contact_time": np.asarray(contact_force_t_hist),
        "hook_contact_force_norm": np.asarray(contact_force_norm_hist),
        "momentum_force": zeros.copy(),
        "force_used": zeros.copy(),
        "force_comp": zeros.copy(),
        "swing_comp": zeros.copy(),
        "comp_scale": np.zeros(len(t_hist)),
        "target_pos": np.asarray(target_pos_hist),
        "target_vel": np.asarray(target_vel_hist),
        "target_acc": np.asarray(target_acc_hist),
        "hook_tip_offset": np.asarray(hook_tip_offset_hist),
        "hook_tip_pos": np.asarray(hook_tip_pos_hist),
        "hook_pos_ref": np.asarray(hook_tip_ref_hist),
        "payload_hook_pos": np.asarray(payload_hook_pos_hist),
        "hook_load_rel": np.asarray(hook_load_rel_hist),
        "hook_load_dist": np.asarray(hook_load_dist_hist),
        "hook_idx": int(hook_idx),
        "hook_time": float(hook_time),
        "durations": reference["durations"],
        "first_contact": first_contact,
        "perturbation": {
            "drone_pos": pos_pert,
            "drone_vel": vel_pert,
            "theta": theta_pert,
            "alpha": alpha_pert,
        },
    }
    out["metrics"] = compute_metrics(out)
    _augment_phase1_metrics(out)
    return out


def _metric_value(metrics, *names):
    for name in names:
        value = metrics.get(name, np.nan)
        if np.isfinite(value):
            return value
    return np.nan


def _make_initial_perturbation(rng):
    return {
        "drone_pos": rng.uniform(-0.01, 0.01, size=3),
        "drone_vel": rng.uniform(-0.03, 0.03, size=3),
        "theta": rng.uniform(-np.deg2rad(2.0), np.deg2rad(2.0)),
        "alpha": rng.uniform(-np.deg2rad(3.0), np.deg2rad(3.0)),
    }


def _method_name(label):
    return label.split(" ", 1)[1] if " " in label else label


def _result_row(data, **extra):
    m = data["metrics"]
    contact_delay = _metric_value(m, "contact_delay_raw")
    row = {
        "label": data["label"],
        "method": _method_name(data["label"]),
        "kind": data["variant"].get("kind", ""),
        "speed": float(data["variant"].get("speed", np.nan)),
        "terminal_mode": data["variant"].get("terminal_mode", ""),
        "success": bool(
            np.isfinite(m.get("first_contact_time_raw", np.nan))
            and m.get("first_contact_ratio", 0.0) >= CONTACT_SUCCESS_RATIO
        ),
        "contact_delay_raw": float(contact_delay),
        "abs_contact_delay": float(abs(contact_delay)) if np.isfinite(contact_delay) else np.nan,
        "contact_ratio": float(m.get("first_contact_ratio", np.nan)),
        "alpha_peak": float(m.get("first_alpha_peak", np.nan)),
        "alpha_rms": float(m.get("first_alpha_rms", np.nan)),
        "force_peak": float(m.get("first_force_peak", np.nan)),
        "s_win": float(_metric_value(m, "s_window_actual_0525", "s_window_target_0525", "s_plus")),
        "hook_tip_error": float(m.get("hook_tip_at_hook_error", np.nan)),
        "hook_tip_pre_rms": float(m.get("hook_tip_pre_rms", np.nan)),
    }
    row.update(extra)
    return row


def _mean_std(rows, key):
    vals = np.array([row[key] for row in rows], dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return np.nan, np.nan
    return float(np.mean(vals)), float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0


def _group_rows(rows, key):
    groups = {}
    for row in rows:
        groups.setdefault(row[key], []).append(row)
    return groups


def _summarize_rows(rows, group_key="method"):
    summary = []
    for group, group_rows in _group_rows(rows, group_key).items():
        item = {
            group_key: group,
            "n": len(group_rows),
            "success_rate": float(np.mean([row["success"] for row in group_rows])),
        }
        for key in ("abs_contact_delay", "alpha_peak", "s_win", "force_peak", "hook_tip_error"):
            mean, std = _mean_std(group_rows, key)
            item[f"{key}_mean"] = mean
            item[f"{key}_std"] = std
        summary.append(item)
    return summary


def _print_stat_summary(title, summary, group_key="method"):
    print(f"\n=== {title} ===")
    for item in summary:
        print(
            f"{item[group_key]}: n={item['n']}, "
            f"success={item['success_rate']:.3f}, "
            f"|delay|={item['abs_contact_delay_mean']:.4f}±{item['abs_contact_delay_std']:.4f}s, "
            f"alpha_peak={item['alpha_peak_mean']:.4f}±{item['alpha_peak_std']:.4f}rad, "
            f"S_win={item['s_win_mean']:.5f}±{item['s_win_std']:.5f}, "
            f"F_peak={item['force_peak_mean']:.3f}±{item['force_peak_std']:.3f}N"
        )


def _plot_summary_bars(summary, title, path, group_key="method"):
    labels = [item[group_key] for item in summary]
    metric_specs = [
        ("success_rate", None, "success rate"),
        ("abs_contact_delay_mean", "abs_contact_delay_std", "|contact delay| (s)"),
        ("alpha_peak_mean", "alpha_peak_std", "alpha peak (rad)"),
        ("s_win_mean", "s_win_std", "S_win actual"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    x = np.arange(len(labels))
    for ax, (mean_key, std_key, ylabel) in zip(axes.ravel(), metric_specs):
        vals = np.array([item[mean_key] for item in summary], dtype=float)
        errs = None if std_key is None else np.array([item[std_key] for item in summary], dtype=float)
        ax.bar(x, vals, yerr=errs, capsize=4 if errs is not None else 0)
        ax.set_xticks(x, labels, rotation=20, ha="right")
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", alpha=0.4)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    print(f"Saved plot to: {path}")


def run_robustness_experiment(num_runs=ROBUSTNESS_RUNS, seed=ROBUSTNESS_SEED):
    print("\n=== Running robustness experiment ===")
    references = _build_phase1_references()
    rng = np.random.default_rng(seed)
    rows = []
    compact_results = []
    for run_idx in range(num_runs):
        perturbation = _make_initial_perturbation(rng)
        for reference in references:
            print(f"robust run {run_idx + 1:02d}/{num_runs}: {reference['label']}", flush=True)
            data = _run_reference(reference, perturbation=perturbation)
            rows.append(_result_row(data, run_idx=run_idx))
            compact_results.append({
                "row": rows[-1],
                "perturbation": data["perturbation"],
                "first_contact": data.get("first_contact"),
            })

    summary = _summarize_rows(rows)
    _print_stat_summary("Robustness with initial perturbations", summary)
    os.makedirs(PHASE1_RESULTS_DIR, exist_ok=True)
    path = os.path.join(PHASE1_RESULTS_DIR, "phase1_robustness_metrics.png")
    _plot_summary_bars(summary, "Phase 1 robustness under small initial perturbations", path)
    return {"rows": rows, "summary": summary, "compact_results": compact_results}


def run_speed_experiment(speeds=SPEED_SWEEP):
    print("\n=== Running multi-speed experiment ===")
    rows = []
    for speed in speeds:
        references = _build_phase1_references(target_speed=float(speed))
        for reference in references:
            print(f"speed {speed:.2f} m/s: {reference['label']}", flush=True)
            data = _run_reference(reference)
            rows.append(_result_row(data, speed=float(speed)))

    print("\n=== Multi-speed single-run metrics ===")
    for row in rows:
        print(
            f"v={row['speed']:.2f}, {row['method']}: "
            f"success={int(row['success'])}, "
            f"delay={row['contact_delay_raw']:+.4f}s, "
            f"alpha_peak={row['alpha_peak']:.4f}, "
            f"S_win={row['s_win']:.5f}, "
            f"F_peak={row['force_peak']:.3f}"
        )
    plot_speed_experiment(rows)
    return {"rows": rows}


def plot_speed_experiment(rows):
    os.makedirs(PHASE1_RESULTS_DIR, exist_ok=True)
    methods = list(_group_rows(rows, "method").keys())
    metric_specs = [
        ("abs_contact_delay", "|contact delay| (s)"),
        ("alpha_peak", "alpha peak (rad)"),
        ("s_win", "S_win actual"),
        ("force_peak", "force peak (N)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    for ax, (key, ylabel) in zip(axes.ravel(), metric_specs):
        for method in methods:
            method_rows = sorted([row for row in rows if row["method"] == method], key=lambda row: row["speed"])
            ax.plot(
                [row["speed"] for row in method_rows],
                [row[key] for row in method_rows],
                marker="o",
                label=method,
            )
        ax.set_ylabel(ylabel)
        ax.grid(True)
    for ax in axes[-1, :]:
        ax.set_xlabel("capture speed (m/s)")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Phase 1 multi-speed comparison")
    fig.tight_layout()
    path = os.path.join(PHASE1_RESULTS_DIR, "phase1_speed_sweep_metrics.png")
    fig.savefig(path, dpi=160)
    print(f"Saved speed-sweep plot to: {path}")


def run_ablation_experiment():
    print("\n=== Running hook-tip terminal constraint ablation ===")
    references = _build_hook_tip_ablation_references()
    rows = []
    results = []
    for reference in references:
        print(f"ablation: {reference['label']}", flush=True)
        data = _run_reference(reference)
        results.append(data)
        rows.append(_result_row(data))

    print("\n=== Hook-tip ablation metrics ===")
    for row in rows:
        print(
            f"{row['method']}: "
            f"success={int(row['success'])}, "
            f"delay={row['contact_delay_raw']:+.4f}s, "
            f"alpha_peak={row['alpha_peak']:.4f}, "
            f"S_win={row['s_win']:.5f}, "
            f"F_peak={row['force_peak']:.3f}, "
            f"hook_err={row['hook_tip_error']:.4f}m"
        )

    summary = _summarize_rows(rows)
    os.makedirs(PHASE1_RESULTS_DIR, exist_ok=True)
    path = os.path.join(PHASE1_RESULTS_DIR, "phase1_ablation_metrics.png")
    _plot_summary_bars(summary, "Phase 1 hook-tip terminal constraint ablation", path)
    return {"rows": rows, "results": results}


def print_phase1_summary(results):
    print("\n=== Phase 1: cable-equivalent hook-tip planner comparison ===")
    for data in results:
        m = data["metrics"]
        s_win = _metric_value(m, "s_window_actual_0525", "s_window_target_0525", "s_plus")
        print(
            f"{data['label']}: "
            f"hook_time={data['hook_time']:.3f}s, "
            f"raw_delay={m['contact_delay_raw']:+.4f}s, "
            f"post_delay={m['contact_delay_from_hook']:+.4f}s, "
            f"contact_ratio={m['first_contact_ratio']:.3f}, "
            f"hook_tip_err@hook={m['hook_tip_at_hook_error']:.4f}m, "
            f"min_hook_dist={m['hook_load_min_dist_first']:.4f}m, "
            f"alpha_peak={m['first_alpha_peak']:.4f}rad, "
            f"alpha_rms={m['first_alpha_rms']:.4f}rad, "
            f"F_peak={m['first_force_peak']:.3f}N, "
            f"S_win={s_win:.5f}"
        )
        contact = data.get("first_contact")
        if contact is not None:
            point = contact["point_payload_frame"]
            normal = contact["normal_world"]
            print(
                f"  first_contact: t={contact['time']:.4f}s, "
                f"payload-frame point=[{point[0]:+.4f}, {point[1]:+.4f}, {point[2]:+.4f}], "
                f"normal=[{normal[0]:+.3f}, {normal[1]:+.3f}, {normal[2]:+.3f}], "
                f"pair={contact['body1']}:{contact['geom1']} <-> {contact['body2']}:{contact['geom2']}"
            )
        else:
            print("  first_contact: none")


def plot_phase1_results(results):
    os.makedirs(PHASE1_RESULTS_DIR, exist_ok=True)

    fig, axes = plt.subplots(4, 1, figsize=(13, 10), sharex=True)
    for data in results:
        mask = (data["t"] >= PLOT_T_START) & (data["t"] <= PLOT_T_END)
        t = data["t"][mask]
        force_norm = np.linalg.norm(data["constraint_force"][mask], axis=1)
        hook_err = np.linalg.norm((data["hook_tip_pos"] - data["hook_pos_ref"])[mask], axis=1)
        axes[0].plot(t, data["hook_load_dist"][mask], label=data["label"])
        axes[1].plot(t, force_norm, label=data["label"])
        axes[2].plot(t, np.abs(data["alpha"][mask]), label=data["label"])
        axes[3].plot(t, hook_err, label=data["label"])
        for ax in axes:
            ax.axvline(data["hook_time"], color="k", linestyle=":", linewidth=0.7, alpha=0.25)
        contact = data.get("first_contact")
        if contact is not None:
            for ax in axes:
                ax.axvline(contact["time"], color="tab:red", linestyle="--", linewidth=0.8, alpha=0.25)

    axes[0].set_ylabel("hook distance (m)")
    axes[1].set_ylabel("contact force (N)")
    axes[2].set_ylabel("|alpha| (rad)")
    axes[3].set_ylabel("hook-tip error (m)")
    axes[3].set_xlabel("time (s)")
    axes[1].axhline(CONTACT_FORCE_THRESHOLD_N, color="k", linestyle="--", linewidth=0.8, alpha=0.5)
    for ax in axes:
        ax.grid(True)
        ax.legend(fontsize=8)
    fig.suptitle("Phase 1 hook-tip flatness experiment")
    fig.tight_layout()
    path = os.path.join(PHASE1_RESULTS_DIR, "phase1_hook_tip_flatness_timeseries.png")
    fig.savefig(path, dpi=160)
    print(f"Saved phase-1 time-series plot to: {path}")

    labels = [data["label"].split(" ", 1)[1] for data in results]
    metric_specs = [
        ("contact_delay_raw", "raw contact delay (s)"),
        ("first_contact_ratio", "contact ratio"),
        ("hook_tip_at_hook_error", "hook-tip error at hook (m)"),
        ("first_alpha_peak", "alpha peak (rad)"),
        ("first_force_peak", "force peak (N)"),
        ("s_window_actual_0525", "S_win actual 0.05-0.25"),
    ]
    fig2, axes2 = plt.subplots(2, 3, figsize=(13, 6))
    for ax, (key, title) in zip(axes2.ravel(), metric_specs):
        vals = [_metric_value(data["metrics"], key) for data in results]
        ax.bar(np.arange(len(results)), vals)
        ax.set_xticks(np.arange(len(results)), labels, rotation=20, ha="right")
        ax.set_title(title)
        ax.grid(True, axis="y", alpha=0.4)
    fig2.tight_layout()
    path2 = os.path.join(PHASE1_RESULTS_DIR, "phase1_hook_tip_flatness_metrics.png")
    fig2.savefig(path2, dpi=160)
    print(f"Saved phase-1 metrics plot to: {path2}")


def main():
    references = _build_phase1_references()
    results = []
    for reference in references:
        print(f"running {reference['label']} ...", flush=True)
        results.append(_run_reference(reference))

    print_phase1_summary(results)
    plot_phase1_results(results)

    robustness = run_robustness_experiment()
    speed_sweep = run_speed_experiment()
    ablation = run_ablation_experiment()

    os.makedirs(PHASE1_DATA_DIR, exist_ok=True)
    output_path = os.path.join(PHASE1_DATA_DIR, "simu_phase1_hook_tip_flatness.pickle")
    with open(output_path, "wb") as f:
        pickle.dump({"references": references, "results": results}, f)
    print(f"Saved phase-1 data to: {output_path}")

    supplement_output_path = os.path.join(PHASE1_DATA_DIR, "simu_phase1_hook_tip_supplements.pickle")
    with open(supplement_output_path, "wb") as f:
        pickle.dump(
            {
                "robustness": robustness,
                "speed_sweep": speed_sweep,
                "ablation": ablation,
            },
            f,
        )
    print(f"Saved phase-1 supplement data to: {supplement_output_path}")
    plt.close("all")


if __name__ == "__main__":
    main()
