"""Run the deterministic A/B/C protocol on the Phase 1 scene."""
import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from quadcopter_hook_onedof.ctrl.RobustGeomControl import RobustGeomControl
from quadcopter_hook_onedof.planning.phase1_geometry import (
    LEGACY_SCENE, HookGeometry, TargetDisk, VERTICAL, capsules, load_scene,
    object_id, tip_velocity,
)
from quadcopter_hook_onedof.planning.phase1_trajectory import (
    InitialState, append_lift, plan_center_or_region, plan_com,
)


CONTROL_DT = 0.01
SPEED = 1.50
APPROACH_TIME = 0.40
LIFT_TIME = 3.0
LIFT_DX = 2.0
LIFT_DZ = 1.0
CONTACT_RATIO = 0.8
TASK_TIME = APPROACH_TIME + LIFT_TIME


def set_state(model, data, target, geometry):
    # A speed-matched 0.60 m approach, with the tip initially 1/3 radius above the aperture.
    data.qpos[:3] = (target.center - SPEED * APPROACH_TIME * np.array([1, 0, 0])
                    + (target.radius / 3 + geometry.length) * VERTICAL - geometry.tip_offset)
    data.qvel[0] = SPEED
    drone = object_id(model, "body", "drone")
    data.ctrl[0] = -model.body_subtreemass[drone] * model.opt.gravity[2]
    mujoco.mj_forward(model, data)


def site_acceleration(model, data, site):
    acceleration = np.zeros(6)
    mujoco.mj_rnePostConstraint(model, data)
    mujoco.mj_objectAcceleration(model, data, mujoco.mjtObj.mjOBJ_SITE,
                                 site, acceleration, 0)
    return acceleration[3:] + model.opt.gravity


def validate_kinematics(model, geometry):
    data = mujoco.MjData(model)
    h = object_id(model, "site", "hook0_tip")
    drone = object_id(model, "body", "drone")
    states = []
    for roll, pitch, yaw in ((0, 0, 0), (-17, 8, 61), (11, -25, -97), (32, 21, 145)):
        rotation = Rotation.from_euler("xyz", [roll, pitch, yaw], degrees=True)
        for alpha_deg in (-40, -15, 0, 15, 40):
            alpha = np.deg2rad(alpha_deg)
            data.qpos[:8] = np.r_[[0.6, -0.3, 1.55], np.roll(rotation.as_quat(), 1), alpha]
            data.qvel[:7] = np.r_[[1.1, -0.3, 0.2], [0.4, -0.6, 0.7], 0.85 - alpha]
            data.ctrl[:] = [5.9, 0.02, -0.01, 0.03]
            mujoco.mj_forward(model, data)
            true_tip = np.stack((data.site_xpos[h], tip_velocity(model, data, h),
                                 site_acceleration(model, data, h)))
            analytic = geometry.tip_state(
                data.xipos[drone], rotation.as_matrix(), data.qvel[:3], data.qacc[:3],
                data.qvel[3:6], data.qacc[3:6], alpha, data.qvel[6], data.qacc[6]
            )
            states.append((np.r_[roll, pitch, yaw, alpha_deg], true_tip, np.stack(analytic)))
    pose_deg, truth, analytic = map(np.stack, zip(*states))
    for index, atol in enumerate((1e-12, 1e-12, 1e-10)):
        np.testing.assert_allclose(analytic[:, index], truth[:, index], atol=atol, rtol=0)
    return {"pose_deg": pose_deg, "truth": truth, "analytic": analytic}


def segment_distance(a, b, c, d):
    """Exact closest distance between two capsule centerline segments."""
    u, v, w = b - a, d - c, a - c
    uu, vv, uv = u @ u, v @ v, u @ v
    uw, vw = u @ w, v @ w
    parameters = [
        (0, np.clip(vw / vv, 0, 1)),
        (1, np.clip((vw + uv) / vv, 0, 1)),
        (np.clip(-uw / uu, 0, 1), 0),
        (np.clip((uv - uw) / uu, 0, 1), 1),
    ]
    determinant = uu * vv - uv ** 2
    if determinant > 1e-12 * uu * vv:
        s = (uv * vw - vv * uw) / determinant
        t = (uu * vw - uv * uw) / determinant
        if 0 <= s <= 1 and 0 <= t <= 1:
            parameters.append((s, t))
    return min(np.linalg.norm(w + s * u - t * v) for s, t in parameters)


def hook_gap(model, data, hook, payload):
    a, b, r = capsules(model, data, hook)
    c, d, s = capsules(model, data, payload)
    return min(segment_distance(a[i], b[i], c[j], d[j]) - r[i] - s[j]
               for i in range(len(r)) for j in range(len(s)))


def verify_geometry(model, target, geometry):
    data = mujoco.MjData(model)
    old = mujoco.MjModel.from_xml_path(str(LEGACY_SCENE))
    old_data = mujoco.MjData(old)
    mujoco.mj_forward(old, old_data)
    mujoco.mj_forward(model, data)
    hook, payload = (object_id(model, "body", name) for name in ("hook0", "hook1"))
    disk = object_id(model, "site", "capture_center")
    np.testing.assert_allclose(data.site_xpos[disk], target.center, atol=1e-12, rtol=0)
    np.testing.assert_allclose(data.site_xmat[disk].reshape(3, 3)[:, 2], target.normal, atol=1e-12)
    np.testing.assert_allclose(model.site_size[disk, 0], target.radius, atol=1e-12)
    np.testing.assert_allclose(old.body_mass, model.body_mass, atol=1e-14, rtol=0)
    np.testing.assert_allclose(old.body_inertia, model.body_inertia, atol=1e-14, rtol=0)
    np.testing.assert_allclose(old.jnt_axis, model.jnt_axis, atol=1e-14, rtol=0)
    np.testing.assert_array_equal(old.geom_contype, model.geom_contype)
    np.testing.assert_array_equal(old.geom_conaffinity, model.geom_conaffinity)
    for body, turn in ((hook, np.pi / 2), (payload, 1.57)):
        world_turn = Rotation.from_euler("z", turn)
        displacement = old_data.xipos[body] - old_data.xpos[body]
        np.testing.assert_allclose(data.xipos[body] - data.xpos[body],
                                   world_turn.apply(displacement), atol=3e-8, rtol=0)
        old_inertia_axes = old_data.ximat[body].reshape(3, 3)
        new_inertia_axes = data.ximat[body].reshape(3, 3)
        principal = np.diag(model.body_inertia[body])
        old_tensor = old_inertia_axes @ principal @ old_inertia_axes.T
        turn_matrix = world_turn.as_matrix()
        np.testing.assert_allclose(new_inertia_axes @ principal @ new_inertia_axes.T,
                                   turn_matrix @ old_tensor @ turn_matrix.T, atol=1e-12, rtol=0)

    # A level tip transits the disk, then the carrier is translated up to the
    # first supporting contact. This is a geometry check, separate from flight.
    before = target.center + geometry.length * VERTICAL - geometry.tip_offset
    path = np.linspace(-2 * geometry.tip_offset[0], geometry.tip_offset[0], 121)
    gaps = []
    for offset in path:
        data.qpos[:3] = before + [offset, 0, 0]
        mujoco.mj_forward(model, data)
        gaps.append(hook_gap(model, data, hook, payload))
        if data.ncon and any({model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2]} ==
                             {hook, payload} for c in data.contact):
            raise AssertionError("Interference on the level aperture traversal")
    assert min(gaps) > 0

    lift = np.linspace(0, 2 * target.opening_radius, 161)
    lift_gaps = []
    first_pose = None
    first_normals = []
    for offset in lift:
        data.qpos[2] = before[2] + offset
        mujoco.mj_forward(model, data)
        lift_gaps.append(hook_gap(model, data, hook, payload))
        if first_pose is None:
            for contact in data.contact:
                bodies = tuple(model.geom_bodyid[[contact.geom1, contact.geom2]])
                if set(bodies) == {hook, payload}:
                    sign = 1 if bodies[0] == hook else -1
                    first_normals.append(sign * contact.frame[:3].copy())
            if first_normals:
                first_pose = data.qpos.copy()
                first_gap = lift_gaps[-1]
                first_lift = offset
    if first_pose is None or max(direction[2] for direction in first_normals) <= 0:
        raise AssertionError("No upward support contact found")
    return {
        "passage_offset": path, "passage_gap": np.array(gaps), "lift_offset": lift,
        "lift_gap": np.array(lift_gaps), "engagement_qpos": first_pose,
        "engagement_lift": first_lift, "engagement_gap": first_gap,
        "engagement_normals_on_payload": np.stack(first_normals),
    }


def contact_load(model, data, carrier, payloads):
    """Resultant of contact forces acting on the payload, expressed in world axes."""
    world_force = np.zeros(3)
    has_hook_contact = False
    minimum_dist = np.inf
    closest_pair = (-1, -1)
    for index, contact in enumerate(data.contact):
        first, second = model.geom_bodyid[[contact.geom1, contact.geom2]]
        if first in carrier and second in payloads:
            sign = 1
        elif second in carrier and first in payloads:
            sign = -1
        else:
            continue
        local_force = np.zeros(6)
        mujoco.mj_contactForce(model, data, index, local_force)
        if local_force[0] <= 0:
            continue
        world_force += sign * contact.frame.reshape(3, 3).T @ local_force[:3]
        if contact.dist < minimum_dist:
            minimum_dist = contact.dist
            closest_pair = (contact.geom1, contact.geom2)
        carrier_body, payload_body = (first, second) if sign > 0 else (second, first)
        has_hook_contact |= carrier_body == carrier[-1] and payload_body == payloads[-1]
    if not np.isfinite(minimum_dist):
        minimum_dist = np.nan
    return world_force, minimum_dist, has_hook_contact, closest_pair


def rollout(plan, disk, geometry, collisions, timestep):
    model = load_scene(collisions, timestep)
    data = mujoco.MjData(model)
    set_state(model, data, disk, geometry)
    controller = RobustGeomControl(model, data, drone_type="large_quad")
    drone, rod, hook, load, payload = (
        object_id(model, "body", name) for name in ("drone", "rod", "hook0", "load1", "hook1")
    )
    j, e, h, p = (object_id(model, "site", name) for name in
                  ("hook_joint_center", "rod_end", "hook0_tip", "capture_center"))
    load_box = next(i for i in range(model.ngeom) if model.geom_bodyid[i] == load)
    alpha_q = model.jnt_qposadr[object_id(model, "joint", "hook_hinge")]
    nsteps = round(TASK_TIME / timestep)
    steps_per_control = round(CONTROL_DT / timestep)
    assert np.isclose(steps_per_control * timestep, CONTROL_DT)
    out = {}
    for step in range(nsteps + 1):
        if step % steps_per_control == 0:
            ref = step // steps_per_control
            mujoco.mj_forward(model, data)
            data.ctrl[:] = controller.compute_pos_control(
                data.xipos[drone], data.xquat[drone], data.qvel[:3], data.sensordata[:3],
                plan["com_pos"][ref], target_vel=plan["com_vel"][ref],
                target_acc=plan["com_acc"][ref],
            )
        mujoco.mj_forward(model, data)
        mujoco.mj_rnePostConstraint(model, data)
        downward = (data.site_xpos[e] - data.site_xpos[j]) / geometry.length
        box_axes = data.geom_xmat[load_box].reshape(3, 3)
        height = data.geom_xpos[load_box, 2] - abs(box_axes[2]) @ model.geom_size[load_box]
        force, gap, hook_contact, pair = contact_load(model, data, (rod, hook), (load, payload))
        sample = {
            "time": step * timestep, "com": data.xipos[drone], "com_vel": data.qvel[:3],
            "com_acc": data.qacc[:3], "tip": data.site_xpos[h],
            "tip_vel": tip_velocity(model, data, h), "disk": data.site_xpos[p],
            "beta": np.arctan2(downward[0], -downward[2]), "alpha": data.qpos[alpha_q],
            "tension": data.cfrc_int[rod, 3:] @ -downward, "thrust": data.ctrl[0],
            "pitch": np.arctan2(data.xmat[drone, 2], data.xmat[drone, 8]),
            "load_com": data.xipos[load], "load_ground_clearance": height,
            "contact_force": force, "contact_distance": gap, "hook_contact": hook_contact,
            "closest_contact_geom_ids": pair,
            "qpos": data.qpos, "qvel": data.qvel, "control": data.ctrl,
        }
        for key, value in sample.items():
            out.setdefault(key, []).append(np.copy(value))
        if step < nsteps:
            mujoco.mj_step(model, data)
    out = {key: np.asarray(values) for key, values in out.items()}
    if not collisions:
        assert np.isnan(out["contact_distance"]).all()
    assert np.isfinite(out["qpos"]).all()
    return out


def summarize(method, simulation, plan, collisions, timestep):
    t = simulation["time"]
    gap = simulation["contact_distance"]
    contact = simulation["hook_contact"]
    indices = np.flatnonzero(np.isfinite(gap))
    first = indices[0] if indices.size else None
    first_hh = np.flatnonzero(contact)
    deepest = None if first is None else int(np.nanargmin(gap))
    pre = (t <= APPROACH_TIME) if first is None else (t < t[first]) & (t <= APPROACH_TIME)
    ref_t = CONTROL_DT * np.arange(len(plan["com_pos"]))
    pre_t = t[pre]

    def rms(key, actual):
        reference = np.column_stack([np.interp(pre_t, ref_t[:len(plan[key])], col)
                                     for col in plan[key].T])
        return float(np.sqrt(np.mean(np.sum((simulation[actual][pre] - reference) ** 2, axis=1))))

    lift_window = t >= TASK_TIME - 0.5
    capture_window = (t >= APPROACH_TIME) & (t < APPROACH_TIME + 2.0)
    clearance = simulation["load_ground_clearance"]
    # Preserve the existing 80% contact demand and establish actual lift for the
    # whole final 0.5 s. The 1 mm floor tolerance exceeds nominal ground settlement.
    success = bool(np.mean(contact[capture_window]) >= CONTACT_RATIO and
                   np.mean(contact[lift_window]) > CONTACT_RATIO and
                   np.all(clearance[lift_window] > 0.001))
    force = np.linalg.norm(simulation["contact_force"], axis=1)
    post = t > APPROACH_TIME if first is None else t >= t[first]
    return {
        "test": "C" if collisions else "B", "method": method,
        "step_ms": timestep * 1000, "success": success if collisions else None,
        "task_time_s": TASK_TIME, "tp_s": APPROACH_TIME,
        "first_contact_s": None if first is None else float(t[first]),
        "first_hook_hook_contact_s": None if not first_hh.size else float(t[first_hh[0]]),
        "contact_vx_mps": None if first is None else float(simulation["com_vel"][first, 0]),
        "vx_at_tp_mps": float(np.interp(APPROACH_TIME, t, simulation["com_vel"][:, 0])),
        "com_rms_mm": 1000 * rms("com_pos", "com"),
        "tip_rms_mm": 1000 * rms("tip_pos", "tip") if "tip_pos" in plan else None,
        "min_pre_axial_N": float(np.min(simulation["tension"][pre])),
        "max_load_bottom_m": float(max(clearance)),
        "end_load_bottom_m": float(clearance[-1]),
        "min_final_load_bottom_m": float(min(clearance[lift_window])),
        "hook_contact_ratio_2s": float(np.mean(contact[capture_window])),
        "hook_contact_ratio_end": float(np.mean(contact[lift_window])),
        "peak_force_N": float(max(force)),
        "min_contact_distance_mm": None if deepest is None else 1000 * float(gap[deepest]),
        "min_contact_distance_time_s": None if deepest is None else float(t[deepest]),
        "first_lift_above_1mm_s": next((float(t[i]) for i in np.flatnonzero(clearance > 0.001)), None),
        "peak_post_alpha_deg": float(np.rad2deg(max(abs(simulation["alpha"][post])))),
    }


def save_npz(path, data):
    np.savez_compressed(path, **data)


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    # Protect all earlier runs, including successive runs of this protocol.
    sentinel = output / "kinematics.npz"
    with sentinel.open("xb") as stream:
        model = load_scene()
        state = mujoco.MjData(model)
        mujoco.mj_forward(model, state)
        geometry = HookGeometry.measure(model)
        disk = TargetDisk.measure(model, state)
        geometry_check = verify_geometry(model, disk, geometry)
        validation = validate_kinematics(model, geometry)
        np.savez_compressed(stream, **validation)
    save_npz(output / "geometry.npz", geometry_check)

    set_state(model, state, disk, geometry)
    tip = object_id(model, "site", "hook0_tip")
    initial = InitialState(
        (state.qpos[:3].copy(), state.qvel[:3].copy(), state.qacc[:3].copy()),
        (state.site_xpos[tip].copy(), tip_velocity(model, state, tip),
         site_acceleration(model, state, tip)), 0.0, 0.0
    )
    plans, choice, rejected = plan_center_or_region(
        geometry, initial, disk, APPROACH_TIME, CONTROL_DT, SPEED,
        -model.opt.gravity[2], model.body_mass[object_id(model, "body", "drone")],
        model.actuator_ctrlrange[0, 1]
    )
    com = plan_com(geometry, initial, disk, APPROACH_TIME, CONTROL_DT, SPEED)
    for name, plan in plans.items():
        save_npz(output / f"candidate_{name}.npz", plan)
    methods = {"COM": com, "HT-Center": plans["center"], "HT-Region": plans[choice]}
    methods = {name: append_lift(plan, CONTROL_DT, LIFT_TIME, LIFT_DX, LIFT_DZ)
               for name, plan in methods.items()}
    for name, plan in methods.items():
        save_npz(output / f"reference_{name}.npz", plan)

    rows = []
    for collisions, names in ((False, ("COM", "HT-Center")), (True, tuple(methods))):
        for name in names:
            simulation = rollout(methods[name], disk, geometry, collisions, 0.001)
            row = summarize(name, simulation, methods[name], collisions, 0.001)
            save_npz(output / f"{row['test']}_{name}_1ms.npz", simulation)
            rows.append(row)

    successful = next((row for row in reversed(rows) if row["success"]), None)
    if successful:
        name = successful["method"]
        simulation = rollout(methods[name], disk, geometry, True, 0.0005)
        rows.append(summarize(name, simulation, methods[name], True, 0.0005))
        save_npz(output / f"C_{name}_0.5ms.npz", simulation)

    with (output / "summary.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata = {
        "geometry": asdict(geometry), "disk": asdict(disk),
        "selected_candidate": choice, "rejected_candidates": rejected,
        "approach_time_s": APPROACH_TIME, "initial_speed_mps": SPEED,
        "control_period_s": CONTROL_DT, "mujoco_version": mujoco.__version__,
        "payload_mass_kg": float(sum(model.body_mass[
            [object_id(model, "body", name) for name in ("load1", "hook1")]])),
        "timestep_recheck": successful["method"] if successful else None,
    }
    with (output / "protocol.json").open("x") as stream:
        json.dump(metadata, stream, indent=2, default=lambda array: array.tolist())
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    for row in run(output):
        print(row)


if __name__ == "__main__":
    main()
