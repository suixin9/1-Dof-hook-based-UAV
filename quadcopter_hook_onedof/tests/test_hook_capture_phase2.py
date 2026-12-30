import csv
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from quadcopter_hook_onedof.planning.fast_hook_trajectory import _rot_z
from quadcopter_hook_onedof.tests.test_hook_tip_flatness_phase1 import (
    DT,
    FIRST_PEAK_WINDOW_S,
    LOAD_MASS,
    ROBUSTNESS_SEED,
    CONTACT_SUCCESS_RATIO,
    _asset_path,
    _build_hook_tip_ablation_references,
    _build_phase1_references,
    _make_initial_perturbation,
    _result_row,
    _run_reference,
)
from quadcopter_hook_onedof.ctrl.RobustGeomControl import RobustGeomControl


PHASE2_RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
PHASE2_DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
PHASE2_OUTCOME_MARKERS = {
    "sustained_capture": "o",
    "transient_escape": "^",
    "no_contact": "x",
}
PHASE2_OUTCOME_LABELS = {
    "sustained_capture": "sustained capture",
    "transient_escape": "transient / escape",
    "no_contact": "no contact",
}
# Payload hook mouth endpoint z (0.08061) relative to payload_hook_point z (0.109).
LOCK_RIM_Z_REL = 0.08061 - 0.109
# Simplified 2-D lock region for the drone hook tip in the payload-hook frame.
# x > 5 mm means the tip has crossed the payload-hook capsule thickness; the
# remaining bounds cover the throat around the observed hanging equilibrium.
LOCK_REGION_XZ_MIN = np.array([0.005, -0.055])
LOCK_REGION_XZ_MAX = np.array([0.045, -0.005])
CAPTURE_EVOLUTION_WINDOW_S = 0.6
ESCAPE_MARGIN_SATURATION = 0.03
# Fixed incoming section used to measure the realized pre-contact state.  The
# nominal contact branch reaches n^T Delta p at about 30 mm, so 10 mm leaves a
# clear free-flight margin before the first possible contact in the Phase-2 grid.
PRECONTACT_SECTION_NORMAL_COORDINATE_M = 0.010


def _method_name(label):
    return label.split(" ", 1)[1] if " " in label else label


def _site_velocity_world(model, data, site_id):
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jacp, jacr, site_id)
    return jacp @ data.qvel


def _name(model, obj_type, obj_id, fallback):
    return mujoco.mj_id2name(model, obj_type, int(obj_id)) or fallback


def _contact_info(model, data, payload_hook_site_id):
    hook_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hook0")
    payload_bodies = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hook1"),
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "load1"),
    }
    payload_bodies = {body for body in payload_bodies if body >= 0}
    if hook_body < 0 or not payload_bodies:
        return None

    candidates = []
    payload_hook_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hook1")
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
        hook_geom = geom1 if body1 == hook_body else geom2
        payload_geom = geom2 if body1 == hook_body else geom1
        hook_to_payload = data.geom_xpos[payload_geom] - data.geom_xpos[hook_geom]
        if np.dot(normal, hook_to_payload) < 0.0:
            normal = -normal
        payload_hook_pos = data.site_xpos[payload_hook_site_id].copy()
        candidates.append({
            "time": float(data.time),
            "point_world": point,
            "normal_world": normal,
            "distance": float(contact.dist),
            "payload_hook_pos_world": payload_hook_pos,
            "geom1": _name(model, mujoco.mjtObj.mjOBJ_GEOM, geom1, f"geom{geom1}"),
            "geom2": _name(model, mujoco.mjtObj.mjOBJ_GEOM, geom2, f"geom{geom2}"),
            "body1": _name(model, mujoco.mjtObj.mjOBJ_BODY, body1, f"body{body1}"),
            "body2": _name(model, mujoco.mjtObj.mjOBJ_BODY, body2, f"body{body2}"),
            "kind": "hook_hook" if payload_hook_body in (body1, body2) else "hook_load",
        })
    if not candidates:
        return None
    return min(
        candidates,
        key=lambda item: (item["kind"] != "hook_hook", item["distance"]),
    )


def _snapshot(model, data, hook_tip_site_id, payload_hook_site_id):
    drone_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "drone")
    payload_hook_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hook1")
    hook_tip_pos = data.site_xpos[hook_tip_site_id].copy()
    payload_hook_pos = data.site_xpos[payload_hook_site_id].copy()
    hook_tip_vel = _site_velocity_world(model, data, hook_tip_site_id)
    payload_hook_vel = _site_velocity_world(model, data, payload_hook_site_id)
    R_payload_hook = data.xmat[payload_hook_body_id].reshape(3, 3).copy()
    R_drone = data.xmat[drone_body_id].reshape(3, 3).copy()
    return {
        "time": float(data.time),
        "hook_tip_pos": hook_tip_pos,
        "payload_hook_pos": payload_hook_pos,
        "hook_tip_vel": hook_tip_vel,
        "payload_hook_vel": payload_hook_vel,
        "rel_vel": hook_tip_vel - payload_hook_vel,
        "hook_tip_payload_frame": R_payload_hook.T @ (hook_tip_pos - payload_hook_pos),
        "R_payload_hook": R_payload_hook,
        "alpha": float(data.qpos[7]),
        "dalpha": float(data.qvel[6]),
        "R_drone": R_drone,
        "omega": data.sensordata[0:3].copy(),
    }


def _tangent_from_normal(normal_world, R_payload_hook):
    y_axis = R_payload_hook[:, 1]
    tangent = np.cross(y_axis, normal_world)
    norm = np.linalg.norm(tangent)
    if norm < 1e-9:
        tangent = np.cross(np.array([0.0, 1.0, 0.0]), normal_world)
        norm = np.linalg.norm(tangent)
    if norm < 1e-9:
        return np.array([1.0, 0.0, 0.0])
    return tangent / norm


def _relative_velocity_components(snapshot, normal_world):
    normal = np.asarray(normal_world, dtype=float)
    n_norm = np.linalg.norm(normal)
    if n_norm < 1e-9:
        normal = np.array([1.0, 0.0, 0.0])
    else:
        normal = normal / n_norm
    tangent = _tangent_from_normal(normal, snapshot["R_payload_hook"])
    rel_vel = snapshot["rel_vel"]
    vn = float(np.dot(normal, rel_vel))
    vt = float(np.dot(tangent, rel_vel))
    vt_mag = float(np.linalg.norm(rel_vel - vn * normal))
    return vn, vt, vt_mag, tangent


def _orthonormal_entry_basis(entry_basis_payload):
    if entry_basis_payload is None:
        return None
    normal_L = np.asarray(entry_basis_payload[0], dtype=float)
    tangent_L = np.asarray(entry_basis_payload[1], dtype=float)
    normal_L /= max(np.linalg.norm(normal_L), 1e-9)
    tangent_L = tangent_L - np.dot(tangent_L, normal_L) * normal_L
    tangent_L /= max(np.linalg.norm(tangent_L), 1e-9)
    return normal_L, tangent_L


def _entry_velocity_components(snapshot, entry_basis_payload):
    basis = _orthonormal_entry_basis(entry_basis_payload)
    if basis is None:
        return np.nan, np.nan, np.full(3, np.nan), np.full(3, np.nan)
    normal_L, tangent_L = basis
    normal_world = snapshot["R_payload_hook"] @ normal_L
    tangent_world = snapshot["R_payload_hook"] @ tangent_L
    rel_vel = snapshot["rel_vel"]
    return (
        float(np.dot(normal_world, rel_vel)),
        float(np.dot(tangent_world, rel_vel)),
        normal_world,
        tangent_world,
    )


def _project_to_rotation(matrix):
    """Return the closest proper rotation matrix to a linearly interpolated matrix."""
    u, _, vt = np.linalg.svd(np.asarray(matrix, dtype=float))
    rotation = u @ vt
    if np.linalg.det(rotation) < 0.0:
        u[:, -1] *= -1.0
        rotation = u @ vt
    return rotation


def _pitch_from_rotation(rotation):
    rotation = np.asarray(rotation, dtype=float)
    return float(np.arctan2(-rotation[2, 0], np.hypot(rotation[0, 0], rotation[1, 0])))


def _sample_reference_at_time(values, time_s, dt):
    values = np.asarray(values, dtype=float)
    if len(values) == 1:
        return values[0].copy()
    sample = float(np.clip(time_s / dt, 0.0, len(values) - 1.0))
    lower = int(np.floor(sample))
    upper = min(lower + 1, len(values) - 1)
    fraction = sample - lower
    return values[lower] + fraction * (values[upper] - values[lower])


def _interpolate_precontact_section(previous_snapshot,
                                    current_snapshot,
                                    entry_basis_payload,
                                    section_coordinate=PRECONTACT_SECTION_NORMAL_COORDINATE_M):
    """Interpolate the first incoming crossing of the fixed section Sigma."""
    basis = _orthonormal_entry_basis(entry_basis_payload)
    if basis is None:
        return None
    normal_L, tangent_L = basis

    p0_L = np.asarray(previous_snapshot["hook_tip_payload_frame"], dtype=float)
    p1_L = np.asarray(current_snapshot["hook_tip_payload_frame"], dtype=float)
    s0 = float(np.dot(normal_L, p0_L))
    s1 = float(np.dot(normal_L, p1_L))
    section_coordinate = float(section_coordinate)
    if not (s0 < section_coordinate <= s1):
        return None

    denominator = s1 - s0
    if denominator <= 1e-12:
        return None
    fraction = float(np.clip((section_coordinate - s0) / denominator, 0.0, 1.0))

    def lerp(key):
        value0 = np.asarray(previous_snapshot[key], dtype=float)
        value1 = np.asarray(current_snapshot[key], dtype=float)
        return value0 + fraction * (value1 - value0)

    p_L = p0_L + fraction * (p1_L - p0_L)
    v0_L = previous_snapshot["R_payload_hook"].T @ previous_snapshot["rel_vel"]
    v1_L = current_snapshot["R_payload_hook"].T @ current_snapshot["rel_vel"]
    vrel_L = v0_L + fraction * (v1_L - v0_L)
    delta_time = float(current_snapshot["time"] - previous_snapshot["time"])
    if delta_time > 1e-12:
        relative_acceleration_world = (
            current_snapshot["rel_vel"] - previous_snapshot["rel_vel"]
        ) / delta_time
    else:
        relative_acceleration_world = np.full(3, np.nan)
    R_payload_hook = _project_to_rotation(lerp("R_payload_hook"))
    R_drone = _project_to_rotation(lerp("R_drone"))
    normal_world = R_payload_hook @ normal_L
    tangent_world = R_payload_hook @ tangent_L
    relative_acceleration_L = R_payload_hook.T @ relative_acceleration_world
    omega = lerp("omega")
    alpha = float(
        previous_snapshot["alpha"]
        + fraction * (current_snapshot["alpha"] - previous_snapshot["alpha"])
    )
    dalpha = float(
        previous_snapshot["dalpha"]
        + fraction * (current_snapshot["dalpha"] - previous_snapshot["dalpha"])
    )
    rod_axis_body = np.array([-np.sin(alpha), 0.0, -np.cos(alpha)])
    rod_axis_world = R_drone @ rod_axis_body
    rod_omega_world = R_drone @ (omega + np.array([0.0, dalpha, 0.0]))
    rod_axis_velocity_world = np.cross(rod_omega_world, rod_axis_world)
    rod_xz_norm_sq = float(rod_axis_world[0] ** 2 + rod_axis_world[2] ** 2)
    rod_beta = float(np.arctan2(-rod_axis_world[0], -rod_axis_world[2]))
    rod_dbeta = float(
        (rod_axis_world[2] * rod_axis_velocity_world[0]
         - rod_axis_world[0] * rod_axis_velocity_world[2])
        / max(rod_xz_norm_sq, 1e-12)
    )
    delta_position_world = lerp("hook_tip_pos") - lerp("payload_hook_pos")
    crossing_time = (
        float(previous_snapshot["time"])
        + fraction * (float(current_snapshot["time"]) - float(previous_snapshot["time"]))
    )

    return {
        "time": crossing_time,
        "interpolation_fraction": fraction,
        "section_coordinate": section_coordinate,
        "normal_coordinate": float(np.dot(normal_L, p_L)),
        "delta_p_z": float(delta_position_world[2]),
        "vn": float(np.dot(normal_L, vrel_L)),
        "vt": float(np.dot(tangent_L, vrel_L)),
        "hook_tip_payload_frame": p_L,
        "rel_vel_payload_frame": vrel_L,
        "relative_acceleration_world": relative_acceleration_world,
        "relative_acceleration_payload_frame": relative_acceleration_L,
        "an": float(np.dot(normal_world, relative_acceleration_world)),
        "at": float(np.dot(tangent_world, relative_acceleration_world)),
        "R_payload_hook": R_payload_hook,
        "R_drone": R_drone,
        "theta": _pitch_from_rotation(R_drone),
        "omega": omega,
        "alpha": alpha,
        "dalpha": dalpha,
        "rod_axis_world": rod_axis_world,
        "rod_beta": rod_beta,
        "rod_dbeta": rod_dbeta,
    }


def _interpolate_event_state(previous_snapshot, current_snapshot, fraction,
                             entry_basis_payload):
    """Interpolate a compact dynamic state at a detected trajectory event."""
    basis = _orthonormal_entry_basis(entry_basis_payload)
    if basis is None:
        return None
    normal_L, tangent_L = basis
    fraction = float(np.clip(fraction, 0.0, 1.0))

    def lerp(key):
        value0 = np.asarray(previous_snapshot[key], dtype=float)
        value1 = np.asarray(current_snapshot[key], dtype=float)
        return value0 + fraction * (value1 - value0)

    p0_L = np.asarray(previous_snapshot["hook_tip_payload_frame"], dtype=float)
    p1_L = np.asarray(current_snapshot["hook_tip_payload_frame"], dtype=float)
    p_L = p0_L + fraction * (p1_L - p0_L)
    v0_L = previous_snapshot["R_payload_hook"].T @ previous_snapshot["rel_vel"]
    v1_L = current_snapshot["R_payload_hook"].T @ current_snapshot["rel_vel"]
    vrel_L = v0_L + fraction * (v1_L - v0_L)
    delta_time = float(current_snapshot["time"] - previous_snapshot["time"])
    if delta_time > 1e-12:
        relative_acceleration_world = (
            current_snapshot["rel_vel"] - previous_snapshot["rel_vel"]
        ) / delta_time
    else:
        relative_acceleration_world = np.full(3, np.nan)
    R_payload_hook = _project_to_rotation(lerp("R_payload_hook"))
    R_drone = _project_to_rotation(lerp("R_drone"))
    normal_world = R_payload_hook @ normal_L
    tangent_world = R_payload_hook @ tangent_L
    relative_acceleration_L = R_payload_hook.T @ relative_acceleration_world
    omega = lerp("omega")
    alpha = float(
        previous_snapshot["alpha"]
        + fraction * (current_snapshot["alpha"] - previous_snapshot["alpha"])
    )
    dalpha = float(
        previous_snapshot["dalpha"]
        + fraction * (current_snapshot["dalpha"] - previous_snapshot["dalpha"])
    )
    rod_axis_body = np.array([-np.sin(alpha), 0.0, -np.cos(alpha)])
    rod_axis_world = R_drone @ rod_axis_body
    rod_omega_world = R_drone @ (omega + np.array([0.0, dalpha, 0.0]))
    rod_axis_velocity_world = np.cross(rod_omega_world, rod_axis_world)
    rod_xz_norm_sq = float(rod_axis_world[0] ** 2 + rod_axis_world[2] ** 2)
    rod_beta = float(np.arctan2(-rod_axis_world[0], -rod_axis_world[2]))
    rod_dbeta = float(
        (rod_axis_world[2] * rod_axis_velocity_world[0]
         - rod_axis_world[0] * rod_axis_velocity_world[2])
        / max(rod_xz_norm_sq, 1e-12)
    )
    hook_tip_pos = lerp("hook_tip_pos")
    payload_hook_pos = lerp("payload_hook_pos")
    return {
        "time": float(
            previous_snapshot["time"]
            + fraction * (current_snapshot["time"] - previous_snapshot["time"])
        ),
        "interpolation_fraction": fraction,
        "delta_p_z": float((hook_tip_pos - payload_hook_pos)[2]),
        "vn": float(np.dot(normal_L, vrel_L)),
        "vt": float(np.dot(tangent_L, vrel_L)),
        "hook_tip_payload_frame": p_L,
        "rel_vel_payload_frame": vrel_L,
        "relative_acceleration_world": relative_acceleration_world,
        "relative_acceleration_payload_frame": relative_acceleration_L,
        "an": float(np.dot(normal_world, relative_acceleration_world)),
        "at": float(np.dot(tangent_world, relative_acceleration_world)),
        "R_payload_hook": R_payload_hook,
        "R_drone": R_drone,
        "payload_hook_pos": payload_hook_pos,
        "theta": _pitch_from_rotation(R_drone),
        "omega": omega,
        "alpha": alpha,
        "dalpha": dalpha,
        "rod_axis_world": rod_axis_world,
        "rod_beta": rod_beta,
        "rod_dbeta": rod_dbeta,
    }


def _section_feature_values(prefix, snapshot, section_coordinate,
                            first_contact_time):
    reached = snapshot is not None
    nan3 = np.full(3, np.nan)
    position = snapshot["hook_tip_payload_frame"] if reached else nan3
    velocity = snapshot["rel_vel_payload_frame"] if reached else nan3
    acceleration = (
        snapshot["relative_acceleration_payload_frame"] if reached else nan3
    )
    time = float(snapshot["time"]) if reached else np.nan
    return {
        f"{prefix}_reached": reached,
        f"{prefix}_before_contact": bool(
            reached
            and (not np.isfinite(first_contact_time) or time < first_contact_time)
        ),
        f"{prefix}_section_coordinate": float(section_coordinate),
        f"{prefix}_normal_coordinate": (
            float(snapshot["normal_coordinate"]) if reached else np.nan
        ),
        f"{prefix}_crossing_residual": (
            float(snapshot["normal_coordinate"] - section_coordinate)
            if reached else np.nan
        ),
        f"{prefix}_interpolation_fraction": (
            float(snapshot["interpolation_fraction"]) if reached else np.nan
        ),
        f"{prefix}_time": time,
        f"{prefix}_time_to_contact": (
            float(first_contact_time - time)
            if reached and np.isfinite(first_contact_time) else np.nan
        ),
        f"{prefix}_dp_z": float(snapshot["delta_p_z"]) if reached else np.nan,
        f"{prefix}_vn": float(snapshot["vn"]) if reached else np.nan,
        f"{prefix}_vt": float(snapshot["vt"]) if reached else np.nan,
        f"{prefix}_an": float(snapshot["an"]) if reached else np.nan,
        f"{prefix}_at": float(snapshot["at"]) if reached else np.nan,
        f"{prefix}_alpha": float(snapshot["alpha"]) if reached else np.nan,
        f"{prefix}_dalpha": float(snapshot["dalpha"]) if reached else np.nan,
        f"{prefix}_theta": float(snapshot["theta"]) if reached else np.nan,
        f"{prefix}_beta": float(snapshot["rod_beta"]) if reached else np.nan,
        f"{prefix}_dbeta": float(snapshot["rod_dbeta"]) if reached else np.nan,
        f"{prefix}_pL_x": float(position[0]),
        f"{prefix}_pL_y": float(position[1]),
        f"{prefix}_pL_z": float(position[2]),
        f"{prefix}_vL_x": float(velocity[0]),
        f"{prefix}_vL_y": float(velocity[1]),
        f"{prefix}_vL_z": float(velocity[2]),
        f"{prefix}_aL_x": float(acceleration[0]),
        f"{prefix}_aL_y": float(acceleration[1]),
        f"{prefix}_aL_z": float(acceleration[2]),
    }


def _entry_feature_values(snapshot, contact, contact_active, contact_source,
                          first_contact_time, margin_before, margin_after):
    reached = snapshot is not None
    nan3 = np.full(3, np.nan)
    position = snapshot["hook_tip_payload_frame"] if reached else nan3
    velocity = snapshot["rel_vel_payload_frame"] if reached else nan3
    acceleration = (
        snapshot["relative_acceleration_payload_frame"] if reached else nan3
    )
    entry_time = float(snapshot["time"]) if reached else np.nan
    lock_margin = (
        _escape_margin_from_payload_frame(position) if reached else np.nan
    )
    legacy_lock_depth = (
        _lock_depth_from_payload_frame(position) if reached else np.nan
    )

    if reached and contact is not None:
        contact_point_world = np.asarray(contact["point_world"], dtype=float)
        contact_normal_world = np.asarray(contact["normal_world"], dtype=float)
        contact_point_L = snapshot["R_payload_hook"].T @ (
            contact_point_world - snapshot["payload_hook_pos"]
        )
        contact_normal_L = snapshot["R_payload_hook"].T @ contact_normal_world
    else:
        contact_point_world = nan3
        contact_normal_world = nan3
        contact_point_L = nan3
        contact_normal_L = nan3

    return {
        "entry_reached": reached,
        "t_entry": entry_time,
        "entry_after_first_contact": bool(
            reached
            and np.isfinite(first_contact_time)
            and entry_time >= first_contact_time
        ),
        "entry_time_from_first_contact": (
            float(entry_time - first_contact_time)
            if reached and np.isfinite(first_contact_time) else np.nan
        ),
        "entry_interpolation_fraction": (
            float(snapshot["interpolation_fraction"]) if reached else np.nan
        ),
        "entry_margin_before": float(margin_before),
        "entry_margin_after": float(margin_after),
        "entry_lock_margin": float(lock_margin),
        "entry_legacy_lock_depth": float(legacy_lock_depth),
        "entry_dp_z": float(snapshot["delta_p_z"]) if reached else np.nan,
        "entry_vn": float(snapshot["vn"]) if reached else np.nan,
        "entry_vt": float(snapshot["vt"]) if reached else np.nan,
        "entry_an": float(snapshot["an"]) if reached else np.nan,
        "entry_at": float(snapshot["at"]) if reached else np.nan,
        "entry_alpha": float(snapshot["alpha"]) if reached else np.nan,
        "entry_dalpha": float(snapshot["dalpha"]) if reached else np.nan,
        "entry_theta": float(snapshot["theta"]) if reached else np.nan,
        "entry_beta": float(snapshot["rod_beta"]) if reached else np.nan,
        "entry_dbeta": float(snapshot["rod_dbeta"]) if reached else np.nan,
        "entry_pL_x": float(position[0]),
        "entry_pL_y": float(position[1]),
        "entry_pL_z": float(position[2]),
        "entry_vL_x": float(velocity[0]),
        "entry_vL_y": float(velocity[1]),
        "entry_vL_z": float(velocity[2]),
        "entry_aL_x": float(acceleration[0]),
        "entry_aL_y": float(acceleration[1]),
        "entry_aL_z": float(acceleration[2]),
        "entry_contact_available": bool(contact is not None),
        "entry_contact_active": bool(contact_active),
        "entry_contact_source": contact_source,
        "entry_contact_time": (
            float(contact["time"]) if contact is not None else np.nan
        ),
        "entry_contact_time_offset": (
            float(contact["time"] - entry_time)
            if reached and contact is not None else np.nan
        ),
        "entry_contact_kind": contact["kind"] if contact is not None else "",
        "entry_contact_distance": (
            float(contact["distance"]) if contact is not None else np.nan
        ),
        "entry_contact_point_world_x": float(contact_point_world[0]),
        "entry_contact_point_world_y": float(contact_point_world[1]),
        "entry_contact_point_world_z": float(contact_point_world[2]),
        "entry_contact_point_L_x": float(contact_point_L[0]),
        "entry_contact_point_L_y": float(contact_point_L[1]),
        "entry_contact_point_L_z": float(contact_point_L[2]),
        "entry_contact_normal_world_x": float(contact_normal_world[0]),
        "entry_contact_normal_world_y": float(contact_normal_world[1]),
        "entry_contact_normal_world_z": float(contact_normal_world[2]),
        "entry_contact_normal_L_x": float(contact_normal_L[0]),
        "entry_contact_normal_L_y": float(contact_normal_L[1]),
        "entry_contact_normal_L_z": float(contact_normal_L[2]),
    }


def _nominal_gap_normal(snapshot):
    gap = snapshot["payload_hook_pos"] - snapshot["hook_tip_pos"]
    norm = np.linalg.norm(gap)
    if norm < 1e-9:
        return np.array([1.0, 0.0, 0.0])
    return gap / norm


def _classify_outcome(first_contact, contact_ratio_after_hook, held_at_end):
    if first_contact is None:
        return "no_contact"
    if contact_ratio_after_hook >= CONTACT_SUCCESS_RATIO and held_at_end:
        return "sustained_capture"
    return "transient_escape"


def _contact_segments(t, contact_present, start_idx):
    segments = []
    in_segment = False
    seg_start = None
    for idx in range(start_idx, len(t)):
        if contact_present[idx] and not in_segment:
            in_segment = True
            seg_start = t[idx]
        elif not contact_present[idx] and in_segment:
            in_segment = False
            segments.append((seg_start, t[idx - 1]))
    if in_segment:
        segments.append((seg_start, t[-1]))
    return segments


def _lock_depth_from_payload_frame(hook_tip_payload_frame, rim_z_rel=LOCK_RIM_Z_REL):
    """Legacy one-axis depth retained only for backward-compatible output."""
    hook_tip_payload_frame = np.asarray(hook_tip_payload_frame, dtype=float)
    return float(rim_z_rel - hook_tip_payload_frame[2])


def _signed_distance_to_box(point, lower, upper):
    point = np.asarray(point, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    outside = np.maximum(np.maximum(lower - point, point - upper), 0.0)
    if np.any(outside > 0.0):
        return -float(np.linalg.norm(outside))
    return float(np.min(np.minimum(point - lower, upper - point)))


def _escape_margin_from_payload_frame(hook_tip_payload_frame):
    """Signed local lock margin, saturated once the tip is clearly escaped."""
    point_xz = np.asarray(hook_tip_payload_frame, dtype=float)[[0, 2]]
    margin = _signed_distance_to_box(point_xz, LOCK_REGION_XZ_MIN, LOCK_REGION_XZ_MAX)
    return float(np.clip(margin, -ESCAPE_MARGIN_SATURATION, ESCAPE_MARGIN_SATURATION))


def _count_true_to_false_transitions(mask):
    mask = np.asarray(mask, dtype=bool)
    if mask.size < 2:
        return 0
    return int(np.count_nonzero(mask[:-1] & ~mask[1:]))


def run_reference_phase2(reference, perturbation=None, case_id="",
                         entry_basis_payload=None, section_coordinates=None):
    model = mujoco.MjModel.from_xml_path(_asset_path("hook_scenario.xml"))
    data = mujoco.MjData(model)
    model.body_mass[4] = LOAD_MASS

    pos_ref = reference["pos_ref"]
    vel_ref = reference["vel_ref"]
    acc_ref = reference["acc_ref"]
    yaw_ref = reference["yaw_ref"]
    ctrl_type = reference["ctrl_type"]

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
        reference["init_pos_load"][0:2],
        0.0,
        np.roll(Rotation.from_euler("xyz", [0.0, 0.0, reference["init_yaw_load"]]).as_quat(), 1),
    ))
    data.qvel[:] = 0.0
    data.qvel[0:3] = vel_pert
    mujoco.mj_forward(model, data)

    hook_tip_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "hook0_tip")
    payload_hook_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "payload_hook_point")
    payload_hook_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hook1")
    hook_idx = next((idx for idx, mode in enumerate(ctrl_type) if "geom_load" in mode), len(ctrl_type) - 1)
    trajectory_event_time = float(hook_idx * DT)
    desired_contact_time = float(reference.get("desired_contact_time", trajectory_event_time))
    timing_basis = reference.get("contact_timing_basis", "trajectory_event")
    # Keep the analysis anchor independent of the reported physical-contact target.
    # Phase 2C uses this to redefine timing without changing capture/force metrics.
    hook_time = float(reference.get("analysis_hook_time", desired_contact_time))

    sim_dt = float(model.opt.timestep)
    ctrl_steps = max(1, int(round(DT / sim_dt)))
    total_steps = int((pos_ref.shape[0] - 1) * DT / sim_dt)
    if section_coordinates is None:
        section_coordinates = (PRECONTACT_SECTION_NORMAL_COORDINATE_M,)
    section_coordinates = tuple(sorted({float(value) for value in section_coordinates}))
    if not any(np.isclose(
        value, PRECONTACT_SECTION_NORMAL_COORDINATE_M, atol=1e-12
    ) for value in section_coordinates):
        section_coordinates = (
            PRECONTACT_SECTION_NORMAL_COORDINATE_M,
        ) + section_coordinates

    high_t = []
    contact_present = []
    min_contact_dist = []
    hook_dist = []
    hook_tip_payload_frame_hist = []
    lock_depth_hist = []
    escape_margin_hist = []
    hook_hook_contact_present = []
    hook_load_contact_present = []
    alpha_hist = []
    dalpha_hist = []
    state_hist = []
    contact_info_hist = []
    first_contact = None
    first_hook_contact = None
    first_pre_snapshot = None
    first_post_snapshot = None
    section_snapshots = {value: None for value in section_coordinates}
    nominal_hook_snapshot = None
    prev_snapshot = _snapshot(model, data, hook_tip_site_id, payload_hook_site_id)
    state_hist.append(prev_snapshot)

    for step in range(total_steps):
        if step % ctrl_steps == 0:
            idx = min(step // ctrl_steps, pos_ref.shape[0] - 1)
            pos = data.qpos[0:3].copy()
            quat = data.xquat[1, :].copy()
            vel = data.qvel[0:3].copy()
            ang_vel = data.sensordata[0:3].copy()
            target_pos = pos_ref[idx, :]
            target_vel = vel_ref[idx, :]
            target_acc = acc_ref[idx, :]
            target_rpy = np.array([0.0, 0.0, yaw_ref[idx]])
            ctrl_mode = ctrl_type[min(idx, len(ctrl_type) - 1)]
            payload_mass = float(ctrl_mode[-5:]) if "geom_load" in ctrl_mode else 0.0
            controller.mass = base_mass + payload_mass
            data.ctrl = controller.compute_pos_control(
                pos,
                quat,
                vel,
                ang_vel,
                target_pos,
                target_vel=target_vel,
                target_acc=target_acc,
                target_rpy=target_rpy,
            )

        pre_snapshot = _snapshot(model, data, hook_tip_site_id, payload_hook_site_id)
        if first_contact is None:
            for section_coordinate in section_coordinates:
                if section_snapshots[section_coordinate] is None:
                    section_snapshots[section_coordinate] = _interpolate_precontact_section(
                        prev_snapshot,
                        pre_snapshot,
                        entry_basis_payload,
                        section_coordinate=section_coordinate,
                    )
        if nominal_hook_snapshot is None and pre_snapshot["time"] >= hook_time:
            nominal_hook_snapshot = pre_snapshot
        mujoco.mj_step(model, data, 1)
        contact = _contact_info(model, data, payload_hook_site_id)
        is_contact = contact is not None
        current_snapshot = _snapshot(
            model, data, hook_tip_site_id, payload_hook_site_id
        )
        state_hist.append(current_snapshot)
        contact_info_hist.append(contact)
        high_t.append(float(data.time))
        contact_present.append(is_contact)
        hook_hook_contact_present.append(bool(is_contact and contact["kind"] == "hook_hook"))
        hook_load_contact_present.append(bool(is_contact and contact["kind"] == "hook_load"))
        min_contact_dist.append(contact["distance"] if is_contact else np.nan)
        hook_dist.append(float(np.linalg.norm(data.site_xpos[hook_tip_site_id] - data.site_xpos[payload_hook_site_id])))
        R_payload_hook_now = data.xmat[payload_hook_body_id].reshape(3, 3)
        hook_tip_payload_frame_now = R_payload_hook_now.T @ (
            data.site_xpos[hook_tip_site_id] - data.site_xpos[payload_hook_site_id]
        )
        hook_tip_payload_frame_hist.append(hook_tip_payload_frame_now.copy())
        lock_depth_hist.append(_lock_depth_from_payload_frame(hook_tip_payload_frame_now))
        escape_margin_hist.append(_escape_margin_from_payload_frame(hook_tip_payload_frame_now))
        alpha_hist.append(float(data.qpos[7]))
        dalpha_hist.append(float(data.qvel[6]))
        if first_contact is None and is_contact:
            first_contact = contact
            first_pre_snapshot = pre_snapshot
            first_post_snapshot = _snapshot(model, data, hook_tip_site_id, payload_hook_site_id)
        if first_hook_contact is None and is_contact and contact["kind"] == "hook_hook":
            first_hook_contact = contact
        prev_snapshot = pre_snapshot

    base_result = _run_reference(reference, perturbation=perturbation)
    row = _result_row(base_result)
    high_t = np.asarray(high_t)
    contact_present = np.asarray(contact_present, dtype=bool)
    min_contact_dist = np.asarray(min_contact_dist, dtype=float)
    hook_dist = np.asarray(hook_dist, dtype=float)
    hook_tip_payload_frame_hist = np.asarray(hook_tip_payload_frame_hist, dtype=float)
    lock_depth_hist = np.asarray(lock_depth_hist, dtype=float)
    escape_margin_hist = np.asarray(escape_margin_hist, dtype=float)
    hook_hook_contact_present = np.asarray(hook_hook_contact_present, dtype=bool)
    hook_load_contact_present = np.asarray(hook_load_contact_present, dtype=bool)
    alpha_hist = np.asarray(alpha_hist, dtype=float)
    dalpha_hist = np.asarray(dalpha_hist, dtype=float)
    sigma_key = next(
        value for value in section_coordinates
        if np.isclose(value, PRECONTACT_SECTION_NORMAL_COORDINATE_M, atol=1e-12)
    )
    sigma_snapshot = section_snapshots[sigma_key]

    first_idx = int(np.argmax(contact_present)) if np.any(contact_present) else -1
    post_hook_mask = (high_t >= hook_time) & (high_t <= hook_time + FIRST_PEAK_WINDOW_S)
    contact_ratio_after_hook = float(np.mean(contact_present[post_hook_mask])) if np.any(post_hook_mask) else 0.0
    if first_idx >= 0:
        segments = _contact_segments(high_t, contact_present, first_idx)
        first_hold_duration = max(0.0, float(segments[0][1] - segments[0][0])) if segments else 0.0
        contact_break_count = max(0, len(segments) - 1)
    else:
        segments = []
        first_hold_duration = 0.0
        contact_break_count = 0
    end_mask = high_t >= max(high_t[-1] - 0.5, high_t[0]) if len(high_t) else np.array([], dtype=bool)
    held_at_end = bool(np.any(end_mask) and np.mean(contact_present[end_mask]) > 0.8)
    max_penetration_depth = float(np.nanmax(np.maximum(0.0, -min_contact_dist))) if np.any(np.isfinite(min_contact_dist)) else 0.0
    min_hook_distance_after_first = (
        float(np.nanmin(hook_dist[first_idx:])) if first_idx >= 0 else float(np.nanmin(hook_dist))
    )
    lock_start_idx = first_idx if first_idx >= 0 else int(np.argmin(np.abs(high_t - hook_time)))
    lock_after = lock_depth_hist[lock_start_idx:] if len(lock_depth_hist) else np.array([], dtype=float)
    if lock_after.size:
        lock_depth_max_after_first = float(np.nanmax(lock_after))
        lock_depth_min_after_first = float(np.nanmin(lock_after))
        lock_depth_end = float(lock_after[-1])
        lock_depth_loss_after_peak = float(lock_depth_max_after_first - lock_depth_end)
        lock_depth_ever_positive = bool(np.nanmax(lock_after) > 0.0)
        lock_depth_held_positive_end = bool(lock_depth_end > 0.0)
    else:
        lock_depth_max_after_first = np.nan
        lock_depth_min_after_first = np.nan
        lock_depth_end = np.nan
        lock_depth_loss_after_peak = np.nan
        lock_depth_ever_positive = False
        lock_depth_held_positive_end = False
    outcome = _classify_outcome(first_contact, contact_ratio_after_hook, held_at_end)

    capture_start_time = first_contact["time"] if first_contact is not None else hook_time
    capture_window_mask = (
        (high_t >= capture_start_time)
        & (high_t <= capture_start_time + CAPTURE_EVOLUTION_WINDOW_S)
    )
    escape_window = escape_margin_hist[capture_window_mask]
    capture_window_t = high_t[capture_window_mask]
    entry_snapshot = None
    entry_contact = None
    entry_contact_active = False
    entry_contact_source = "none"
    entry_margin_before = np.nan
    entry_margin_after = np.nan
    if escape_window.size:
        inside_lock = escape_window > 0.0
        escape_margin_max = float(np.max(escape_window))
        escape_margin_end = float(escape_window[-1])
        lock_ever_entered = bool(np.any(inside_lock))
        lock_held_at_window_end = bool(inside_lock[-1])
        lock_entry_idx = int(np.argmax(inside_lock)) if lock_ever_entered else -1
        time_to_lock = (
            float(capture_window_t[lock_entry_idx] - capture_start_time)
            if lock_ever_entered else np.nan
        )
        escape_count = _count_true_to_false_transitions(inside_lock)
        if lock_ever_entered:
            capture_indices = np.flatnonzero(capture_window_mask)
            entry_high_index = int(capture_indices[lock_entry_idx])
            all_margins = np.concatenate(([
                _escape_margin_from_payload_frame(
                    state_hist[0]["hook_tip_payload_frame"]
                )
            ], escape_margin_hist))
            entry_state_index = entry_high_index + 1
            prior_outside = np.flatnonzero(
                all_margins[:entry_state_index + 1] <= 0.0
            )
            if prior_outside.size:
                lower_index = int(prior_outside[-1])
                upper_index = min(lower_index + 1, entry_state_index)
            else:
                lower_index = max(0, entry_state_index - 1)
                upper_index = entry_state_index
            entry_margin_before = float(all_margins[lower_index])
            entry_margin_after = float(all_margins[upper_index])
            denominator = entry_margin_after - entry_margin_before
            if denominator > 1e-12:
                entry_fraction = float(np.clip(
                    -entry_margin_before / denominator, 0.0, 1.0
                ))
            else:
                entry_fraction = 1.0
            entry_snapshot = _interpolate_event_state(
                state_hist[lower_index],
                state_hist[upper_index],
                entry_fraction,
                entry_basis_payload,
            )
            contact_index = min(
                max(upper_index - 1, 0), len(contact_info_hist) - 1
            )
            if contact_info_hist:
                entry_contact = contact_info_hist[contact_index]
                entry_contact_active = entry_contact is not None
                if entry_contact_active:
                    entry_contact_source = "active_at_entry_sample"
                else:
                    entry_time = float(entry_snapshot["time"])
                    preceding_contacts = [
                        item for item in contact_info_hist
                        if item is not None and item["time"] <= entry_time
                    ]
                    if preceding_contacts:
                        entry_contact = max(
                            preceding_contacts, key=lambda item: item["time"]
                        )
                        entry_contact_source = "latest_preceding"
                    else:
                        following_contacts = [
                            item for item in contact_info_hist if item is not None
                        ]
                        if following_contacts:
                            entry_contact = min(
                                following_contacts,
                                key=lambda item: abs(item["time"] - entry_time),
                            )
                            entry_contact_source = "nearest_following"
    else:
        escape_margin_max = np.nan
        escape_margin_end = np.nan
        lock_ever_entered = False
        lock_held_at_window_end = False
        time_to_lock = np.nan
        escape_count = 0

    if first_contact is None:
        capture_mode = "no_contact"
    elif outcome == "sustained_capture" and lock_held_at_window_end:
        capture_mode = "sustained_locked"
    elif lock_ever_entered:
        capture_mode = "entered_then_escape"
    elif outcome == "sustained_capture":
        capture_mode = "sustained_outside_lock_region"
    else:
        capture_mode = "graze_no_lock"

    state_snapshot = first_pre_snapshot if first_pre_snapshot is not None else nominal_hook_snapshot
    if state_snapshot is None:
        state_snapshot = prev_snapshot
    if first_contact is not None:
        normal_world = first_contact["normal_world"]
        contact_point_world = first_contact["point_world"]
        contact_point_payload = state_snapshot["R_payload_hook"].T @ (
            contact_point_world - state_snapshot["payload_hook_pos"]
        )
        normal_source = "contact"
    else:
        normal_world = _nominal_gap_normal(state_snapshot)
        contact_point_world = np.full(3, np.nan)
        contact_point_payload = np.full(3, np.nan)
        normal_source = "nominal_gap"

    vn, vt, vt_mag, tangent_world = _relative_velocity_components(state_snapshot, normal_world)
    vn_entry, vt_entry, entry_normal_world, entry_tangent_world = _entry_velocity_components(
        state_snapshot,
        entry_basis_payload,
    )
    s_win = float(row["s_win"]) if np.isfinite(row["s_win"]) else np.nan
    rel_vel_payload = state_snapshot["R_payload_hook"].T @ state_snapshot["rel_vel"]
    sigma_reached = sigma_snapshot is not None
    sigma_nan3 = np.full(3, np.nan)
    sigma_position_L = (
        sigma_snapshot["hook_tip_payload_frame"] if sigma_reached else sigma_nan3
    )
    sigma_velocity_L = (
        sigma_snapshot["rel_vel_payload_frame"] if sigma_reached else sigma_nan3
    )
    sigma_acceleration_L = (
        sigma_snapshot["relative_acceleration_payload_frame"] if sigma_reached else sigma_nan3
    )
    sigma_time = float(sigma_snapshot["time"]) if sigma_reached else np.nan
    first_contact_time = first_contact["time"] if first_contact is not None else np.nan
    if sigma_reached:
        hook_acceleration_ref = reference.get("hook_acc_ref", acc_ref)
        sigma_reference_acceleration = _sample_reference_at_time(
            hook_acceleration_ref, sigma_time, DT
        )
        sigma_reference_acceleration_L = (
            sigma_snapshot["R_payload_hook"].T @ sigma_reference_acceleration
        )
        basis = _orthonormal_entry_basis(entry_basis_payload)
        sigma_reference_an = float(np.dot(basis[0], sigma_reference_acceleration_L))
        sigma_reference_at = float(np.dot(basis[1], sigma_reference_acceleration_L))
    else:
        sigma_reference_acceleration_L = sigma_nan3
        sigma_reference_an = np.nan
        sigma_reference_at = np.nan

    features = {
        "case_id": case_id,
        "label": reference["label"],
        "method": _method_name(reference["label"]),
        "kind": reference["variant"].get("kind", ""),
        "speed": float(reference["variant"].get("speed", np.nan)),
        "terminal_mode": reference["variant"].get("terminal_mode", ""),
        "outcome": outcome,
        "capture_mode": capture_mode,
        "success_phase1": bool(row["success"]),
        "hook_time": hook_time,
        "trajectory_event_time": trajectory_event_time,
        "desired_contact_time": desired_contact_time,
        "contact_timing_basis": timing_basis,
        "first_contact_time": first_contact["time"] if first_contact is not None else np.nan,
        "contact_delay": (
            first_contact["time"] - desired_contact_time
        ) if first_contact is not None else np.nan,
        "contact_phase_from_trajectory_event": (
            first_contact["time"] - trajectory_event_time
        ) if first_contact is not None else np.nan,
        "contact_ratio_after_hook": contact_ratio_after_hook,
        "first_hold_duration": first_hold_duration,
        "contact_break_count": contact_break_count,
        "held_at_end": held_at_end,
        "first_contact_kind": first_contact["kind"] if first_contact is not None else "",
        "first_hook_contact_time": first_hook_contact["time"] if first_hook_contact is not None else np.nan,
        "max_penetration_depth": max_penetration_depth,
        "min_hook_distance_after_first": min_hook_distance_after_first,
        "lock_rim_z_rel": LOCK_RIM_Z_REL,
        "lock_depth_pre": _lock_depth_from_payload_frame(state_snapshot["hook_tip_payload_frame"]),
        "lock_depth_max_after_first": lock_depth_max_after_first,
        "lock_depth_min_after_first": lock_depth_min_after_first,
        "lock_depth_end": lock_depth_end,
        "lock_depth_loss_after_peak": lock_depth_loss_after_peak,
        "lock_depth_ever_positive": lock_depth_ever_positive,
        "lock_depth_held_positive_end": lock_depth_held_positive_end,
        "lock_region_x_min": float(LOCK_REGION_XZ_MIN[0]),
        "lock_region_x_max": float(LOCK_REGION_XZ_MAX[0]),
        "lock_region_z_min": float(LOCK_REGION_XZ_MIN[1]),
        "lock_region_z_max": float(LOCK_REGION_XZ_MAX[1]),
        "capture_evolution_window": CAPTURE_EVOLUTION_WINDOW_S,
        "escape_margin_pre": _escape_margin_from_payload_frame(state_snapshot["hook_tip_payload_frame"]),
        "escape_margin_max": escape_margin_max,
        "escape_margin_end": escape_margin_end,
        "lock_ever_entered": lock_ever_entered,
        "lock_held_at_window_end": lock_held_at_window_end,
        "time_to_lock": time_to_lock,
        "escape_count": escape_count,
        "s_win": s_win,
        "alpha_peak": float(row["alpha_peak"]),
        "force_peak": float(row["force_peak"]),
        "L_pH_x": float(state_snapshot["hook_tip_payload_frame"][0]),
        "L_pH_y": float(state_snapshot["hook_tip_payload_frame"][1]),
        "L_pH_z": float(state_snapshot["hook_tip_payload_frame"][2]),
        "L_vrel_x": float(rel_vel_payload[0]),
        "L_vrel_y": float(rel_vel_payload[1]),
        "L_vrel_z": float(rel_vel_payload[2]),
        "vn": vn,
        "vt": vt,
        "vt_mag": vt_mag,
        "vn_contact_basis": vn,
        "vt_contact_basis": vt,
        "vn_entry": vn_entry,
        "vt_entry": vt_entry,
        "entry_normal_x": float(entry_normal_world[0]),
        "entry_normal_y": float(entry_normal_world[1]),
        "entry_normal_z": float(entry_normal_world[2]),
        "entry_tangent_x": float(entry_tangent_world[0]),
        "entry_tangent_y": float(entry_tangent_world[1]),
        "entry_tangent_z": float(entry_tangent_world[2]),
        "contact_point_L_x": float(contact_point_payload[0]),
        "contact_point_L_y": float(contact_point_payload[1]),
        "contact_point_L_z": float(contact_point_payload[2]),
        "normal_x": float(normal_world[0]),
        "normal_y": float(normal_world[1]),
        "normal_z": float(normal_world[2]),
        "normal_source": normal_source,
        "alpha_pre": float(state_snapshot["alpha"]),
        "dalpha_pre": float(state_snapshot["dalpha"]),
        "omega_x": float(state_snapshot["omega"][0]),
        "omega_y": float(state_snapshot["omega"][1]),
        "omega_z": float(state_snapshot["omega"][2]),
        "sigma_reached": sigma_reached,
        "sigma_before_contact": bool(
            sigma_reached and (not np.isfinite(first_contact_time) or sigma_time < first_contact_time)
        ),
        "sigma_section_coordinate": PRECONTACT_SECTION_NORMAL_COORDINATE_M,
        "sigma_normal_coordinate": (
            float(sigma_snapshot["normal_coordinate"]) if sigma_reached else np.nan
        ),
        "sigma_crossing_residual": (
            float(sigma_snapshot["normal_coordinate"] - PRECONTACT_SECTION_NORMAL_COORDINATE_M)
            if sigma_reached else np.nan
        ),
        "sigma_interpolation_fraction": (
            float(sigma_snapshot["interpolation_fraction"]) if sigma_reached else np.nan
        ),
        "t_sigma": sigma_time,
        "sigma_time_to_contact": (
            float(first_contact_time - sigma_time)
            if sigma_reached and np.isfinite(first_contact_time) else np.nan
        ),
        "xi_sigma_dp_z": (
            float(sigma_snapshot["delta_p_z"]) if sigma_reached else np.nan
        ),
        "xi_sigma_vn": float(sigma_snapshot["vn"]) if sigma_reached else np.nan,
        "xi_sigma_vt": float(sigma_snapshot["vt"]) if sigma_reached else np.nan,
        "sigma_L_pH_x": float(sigma_position_L[0]),
        "sigma_L_pH_y": float(sigma_position_L[1]),
        "sigma_L_pH_z": float(sigma_position_L[2]),
        "sigma_L_vrel_x": float(sigma_velocity_L[0]),
        "sigma_L_vrel_y": float(sigma_velocity_L[1]),
        "sigma_L_vrel_z": float(sigma_velocity_L[2]),
        "sigma_L_arel_x": float(sigma_acceleration_L[0]),
        "sigma_L_arel_y": float(sigma_acceleration_L[1]),
        "sigma_L_arel_z": float(sigma_acceleration_L[2]),
        "sigma_an": float(sigma_snapshot["an"]) if sigma_reached else np.nan,
        "sigma_at": float(sigma_snapshot["at"]) if sigma_reached else np.nan,
        "sigma_reference_an": sigma_reference_an,
        "sigma_reference_at": sigma_reference_at,
        "sigma_L_reference_acc_x": float(sigma_reference_acceleration_L[0]),
        "sigma_L_reference_acc_y": float(sigma_reference_acceleration_L[1]),
        "sigma_L_reference_acc_z": float(sigma_reference_acceleration_L[2]),
        "sigma_alpha": float(sigma_snapshot["alpha"]) if sigma_reached else np.nan,
        "sigma_dalpha": float(sigma_snapshot["dalpha"]) if sigma_reached else np.nan,
        "sigma_theta": float(sigma_snapshot["theta"]) if sigma_reached else np.nan,
        "sigma_beta": float(sigma_snapshot["rod_beta"]) if sigma_reached else np.nan,
        "sigma_dbeta": float(sigma_snapshot["rod_dbeta"]) if sigma_reached else np.nan,
        "sigma_rod_axis_x": float(sigma_snapshot["rod_axis_world"][0]) if sigma_reached else np.nan,
        "sigma_rod_axis_y": float(sigma_snapshot["rod_axis_world"][1]) if sigma_reached else np.nan,
        "sigma_rod_axis_z": float(sigma_snapshot["rod_axis_world"][2]) if sigma_reached else np.nan,
        "sigma_omega_x": float(sigma_snapshot["omega"][0]) if sigma_reached else np.nan,
        "sigma_omega_y": float(sigma_snapshot["omega"][1]) if sigma_reached else np.nan,
        "sigma_omega_z": float(sigma_snapshot["omega"][2]) if sigma_reached else np.nan,
        "R_drone": state_snapshot["R_drone"],
        "contact_pair": (
            f"{first_contact['body1']}:{first_contact['geom1']} <-> "
            f"{first_contact['body2']}:{first_contact['geom2']}"
        ) if first_contact is not None else "",
    }
    event_outcome = (
        "S" if outcome == "sustained_capture"
        else "E" if lock_ever_entered
        else "N"
    )
    features.update({
        "event_outcome": event_outcome,
        "sustained_without_engagement": bool(
            outcome == "sustained_capture" and not lock_ever_entered
        ),
        "entry_matches_lock_label": bool(
            (entry_snapshot is not None) == lock_ever_entered
        ),
    })
    for section_coordinate, section_snapshot in section_snapshots.items():
        prefix = f"sigma{int(round(1000.0 * section_coordinate))}"
        features.update(_section_feature_values(
            prefix,
            section_snapshot,
            section_coordinate,
            first_contact_time,
        ))
    features.update(_entry_feature_values(
        entry_snapshot,
        entry_contact,
        entry_contact_active,
        entry_contact_source,
        first_contact_time,
        entry_margin_before,
        entry_margin_after,
    ))
    return {
        "features": features,
        "base_result": base_result,
        "first_pre_snapshot": first_pre_snapshot,
        "first_post_snapshot": first_post_snapshot,
        "sigma_snapshot": sigma_snapshot,
        "section_snapshots": section_snapshots,
        "entry_snapshot": entry_snapshot,
        "high_rate": {
            "t": high_t,
            "contact_present": contact_present,
            "min_contact_dist": min_contact_dist,
            "hook_dist": hook_dist,
            "hook_tip_payload_frame": hook_tip_payload_frame_hist,
            "lock_depth": lock_depth_hist,
            "escape_margin": escape_margin_hist,
            "hook_hook_contact_present": hook_hook_contact_present,
            "hook_load_contact_present": hook_load_contact_present,
            "alpha": alpha_hist,
            "dalpha": dalpha_hist,
        },
        "segments": segments,
    }


def _robustness_cases_from_existing():
    rng = np.random.default_rng(ROBUSTNESS_SEED)
    perturbations = [_make_initial_perturbation(rng) for _ in range(15)]
    references = _build_phase1_references()
    cases = []
    for run_idx, perturbation in enumerate(perturbations):
        for ref_idx, reference in enumerate(references):
            cases.append((f"robust_r{run_idx:02d}_{ref_idx}", reference, perturbation))
    return cases


def _speed_cases_from_existing():
    cases = []
    for speed in (1.0, 1.25, 1.5, 1.75):
        for ref_idx, reference in enumerate(_build_phase1_references(target_speed=float(speed))):
            cases.append((f"speed_{speed:.2f}_{ref_idx}", reference, None))
    return cases


def _ablation_cases_from_existing():
    return [(f"ablation_{idx}", reference, None) for idx, reference in enumerate(_build_hook_tip_ablation_references())]


def build_phase2_cases():
    return _robustness_cases_from_existing() + _speed_cases_from_existing() + _ablation_cases_from_existing()


def _write_feature_csv(rows, path):
    scalar_rows = []
    for row in rows:
        scalar_rows.append({k: v for k, v in row.items() if np.isscalar(v) or isinstance(v, str)})
    keys = sorted({key for row in scalar_rows for key in row.keys()})
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(scalar_rows)


def _representative_rows(rows):
    reps = {}
    sustained = [row for row in rows if row["outcome"] == "sustained_capture"]
    transient = [row for row in rows if row["outcome"] == "transient_escape"]
    no_contact = [row for row in rows if row["outcome"] == "no_contact"]
    if sustained:
        reps["sustained_capture"] = min(sustained, key=lambda row: abs(row["contact_delay"]) + 0.2 * row["s_win"])
    if transient:
        reps["transient_escape"] = min(transient, key=lambda row: row["contact_ratio_after_hook"])
    if no_contact:
        reps["no_contact"] = min(no_contact, key=lambda row: row["min_hook_distance_after_first"])
    return reps


def print_phase2_summary(rows, phase_name="Phase 2A"):
    def finite_mean(values):
        values = np.asarray(values, dtype=float)
        finite = values[np.isfinite(values)]
        return float(np.mean(finite)) if len(finite) else np.nan

    print(f"\n=== {phase_name} outcome summary ===")
    for outcome in ("sustained_capture", "transient_escape", "no_contact"):
        group = [row for row in rows if row["outcome"] == outcome]
        if not group:
            continue
        print(
            f"{PHASE2_OUTCOME_LABELS[outcome]}: n={len(group)}, "
            f"|delay| mean={finite_mean(np.abs([row['contact_delay'] for row in group])):.4f}s, "
            f"S_win mean={finite_mean([row['s_win'] for row in group]):.5f}, "
            f"hold mean={finite_mean([row['first_hold_duration'] for row in group]):.4f}s, "
            f"breaks mean={finite_mean([row['contact_break_count'] for row in group]):.2f}"
        )

    reps = _representative_rows(rows)
    print(f"\n=== Representative {phase_name} cases ===")
    for outcome, row in reps.items():
        print(
            f"{PHASE2_OUTCOME_LABELS[outcome]} -> {row['case_id']} / {row['method']} "
            f"v={row['speed']:.2f}, delay={row['contact_delay']:+.4f}s, "
            f"LpH=({row['L_pH_x']:+.4f},{row['L_pH_z']:+.4f}), "
            f"vn={row['vn']:+.4f}, vt={row['vt']:+.4f}, "
            f"hold={row['first_hold_duration']:.4f}s, breaks={row['contact_break_count']}, "
            f"held_end={row['held_at_end']}, S_win={row['s_win']:.5f}"
        )


def plot_capture_maps(rows):
    os.makedirs(PHASE2_RESULTS_DIR, exist_ok=True)
    cmap = "viridis"
    norm_values = np.array([row["s_win"] for row in rows], dtype=float)
    finite = np.isfinite(norm_values)
    vmin = float(np.nanmin(norm_values[finite])) if np.any(finite) else 0.0
    vmax = float(np.nanmax(norm_values[finite])) if np.any(finite) else 1.0

    fig, ax = plt.subplots(figsize=(8, 6))
    for outcome, marker in PHASE2_OUTCOME_MARKERS.items():
        group = [row for row in rows if row["outcome"] == outcome]
        if not group:
            continue
        sc = ax.scatter(
            [row["L_pH_x"] for row in group],
            [row["L_pH_z"] for row in group],
            c=[row["s_win"] for row in group],
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            marker=marker,
            s=58,
            label=PHASE2_OUTCOME_LABELS[outcome],
            edgecolors="k" if marker != "x" else "none",
            linewidths=0.45,
        )
    ax.set_xlabel(r"$^L p_{H,x}(t_c^-)$ (m)")
    ax.set_ylabel(r"$^L p_{H,z}(t_c^-)$ (m)")
    ax.set_title("Phase 2B geometric capture map")
    ax.grid(True)
    ax.legend(fontsize=8)
    fig.colorbar(sc, ax=ax, label=r"$S_{win}$")
    fig.tight_layout()
    path = os.path.join(PHASE2_RESULTS_DIR, "phase2_geometric_capture_map.png")
    fig.savefig(path, dpi=170)
    print(f"Saved geometric capture map to: {path}")

    fig2, ax2 = plt.subplots(figsize=(8, 6))
    rows_with_velocity = [row for row in rows if np.isfinite(row["vn"]) and np.isfinite(row["vt"])]
    norm_values = np.array([row["s_win"] for row in rows_with_velocity], dtype=float)
    finite = np.isfinite(norm_values)
    vmin = float(np.nanmin(norm_values[finite])) if np.any(finite) else 0.0
    vmax = float(np.nanmax(norm_values[finite])) if np.any(finite) else 1.0
    for outcome, marker in PHASE2_OUTCOME_MARKERS.items():
        group = [row for row in rows_with_velocity if row["outcome"] == outcome]
        if not group:
            continue
        sc2 = ax2.scatter(
            [row["vn"] for row in group],
            [row["vt"] for row in group],
            c=[row["s_win"] for row in group],
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            marker=marker,
            s=58,
            label=PHASE2_OUTCOME_LABELS[outcome],
            edgecolors="k" if marker != "x" else "none",
            linewidths=0.45,
        )
    ax2.axvline(0.0, color="k", linewidth=0.8, alpha=0.35)
    ax2.axhline(0.0, color="k", linewidth=0.8, alpha=0.35)
    ax2.set_xlabel(r"$v_n=n_c^\top v_{rel}$ (m/s)")
    ax2.set_ylabel(r"$v_t=t_c^\top v_{rel}$ (m/s)")
    ax2.set_title("Phase 2B velocity capture map")
    ax2.grid(True)
    ax2.legend(fontsize=8)
    fig2.colorbar(sc2, ax=ax2, label=r"$S_{win}$")
    fig2.tight_layout()
    path2 = os.path.join(PHASE2_RESULTS_DIR, "phase2_velocity_capture_map.png")
    fig2.savefig(path2, dpi=170)
    print(f"Saved velocity capture map to: {path2}")


def main():
    cases = build_phase2_cases()
    records = []
    for idx, (case_id, reference, perturbation) in enumerate(cases, start=1):
        print(f"phase2 {idx:02d}/{len(cases)}: {case_id} {reference['label']}", flush=True)
        records.append(run_reference_phase2(reference, perturbation=perturbation, case_id=case_id))

    rows = [record["features"] for record in records]
    print_phase2_summary(rows)
    plot_capture_maps(rows)

    os.makedirs(PHASE2_DATA_DIR, exist_ok=True)
    pickle_path = os.path.join(PHASE2_DATA_DIR, "simu_phase2_capture_state_analysis.pickle")
    with open(pickle_path, "wb") as f:
        pickle.dump({"records": records, "rows": rows}, f)
    print(f"Saved phase-2 analysis data to: {pickle_path}")

    csv_path = os.path.join(PHASE2_DATA_DIR, "phase2_capture_state_rows.csv")
    _write_feature_csv(rows, csv_path)
    print(f"Saved phase-2 feature table to: {csv_path}")
    plt.close("all")


if __name__ == "__main__":
    main()
