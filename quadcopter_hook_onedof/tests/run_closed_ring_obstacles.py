"""Run and render one continuous obstacle-flight, HT-PVA capture and lift."""

import argparse
import csv
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image
from scipy.interpolate import BPoly
from scipy.spatial.transform import Rotation

from export_paper_final_grasping import trial_metrics
from run_antal_hover_paper_trials import DISTANCE, LIFT_START, PLANE_TIME, ROOT, biased_approach
from run_closed_ring_cruise_trials import RING, initialize
from run_final_ht_pva_paper_trials import AX, NOMINAL, OUTPUT as PAPER, PROFILE
from run_ht_pva_contact_optimization import local_patch, reconstructed, reference
from run_paper_final_grasping import CONTROL_DT, Recorder, STEP, apply_initial, measured_hook, sha256
from render_antal_paper_side import frame_indices
from quadcopter_hook_onedof.ctrl.RobustGeomControl import RobustGeomControl
from quadcopter_hook_onedof.paper_raw_figures.render_animations import (
    FPS, HEIGHT, WIDTH, Replay, encoder, local_geometry_corners,
)
from quadcopter_hook_onedof.planning.hook_tip_continuous import HermiteSegment
from quadcopter_hook_onedof.planning.phase1_geometry import object_id
from quadcopter_hook_onedof.planning.phase1_trajectory import reference_grid


SCENE = ROOT / "assets/g3_closed_ring_obstacles.xml"
OUTPUT = ROOT / "tests/results/g3_closed_ring_obstacles_20261213"
OPEN_HOOK_SCENE = ROOT / "assets/g3_open_hook_turn.xml"
OPEN_HOOK_MODEL = ROOT / "tests/results/hook_aperture_validation_20261208/models/G3.xml"
OPEN_HOOK_OUTPUT = ROOT / "tests/results/g3_open_hook_turn_20261214"
ARCHIVE = PAPER / "references" / f"{NOMINAL}.npz"
OBSTACLES = ("obstacle_1", "obstacle_2")
CAMERA = "obstacle_side"
DRONE_GEOM_GROUP, PAYLOAD_GEOM_GROUP = 2, 3
MOVING_BODY_RGB = (.235, .245, .265)
NODES = (
    (0., (-2.35, 1.45), (0., 0.), (0., 0.)),
    (1.45, (-1.66, 1.40), (.57, -.27), (-.17, -.39)),
    (2.40, (-1.24, .78), (.36, -.75), (0., 0.)),
    (3.50, (-.85, .08), (.41, -.34), (.15, .55)),
    (4.05, (-.635, 0.), (.57, 0.), (.10, 0.)),
)
YAW_NODES = ((0., 0., 0.), (1.45, -25., -27.), (2.40, -58., 0.),
             (3.50, -14., 32.), (4.05, 0., 0.))
JOIN_TIME, PAPER_JOIN = 4.80, .75
PAPER_LIFT_BLEND, PAPER_END = 2.15, 4.35
LIFT_TRAVEL, LIFT_RISE = .82, .42


def build_reference(model, geometry, target, initial, z):
    _, paper, screen = reference(model, geometry, target, initial, np.zeros(3), AX, PROFILE)
    if not screen["reference_feasible"]:
        raise ValueError("The formal HT-PVA reference failed its original feasibility checks")
    with np.load(ARCHIVE) as archived:
        np.testing.assert_array_equal(paper["com_derivatives"], archived["com_derivatives"])
        np.testing.assert_array_equal(paper["approach_tip_derivatives"], archived["approach_tip_derivatives"])
    com = paper["com_derivatives"]
    at_join, at_blend = (round(t / STEP) for t in (PAPER_JOIN, PAPER_LIFT_BLEND))
    offset = JOIN_TIME - PAPER_JOIN
    lift_plan = offset + LIFT_START
    blend_time = offset + PAPER_LIFT_BLEND
    end_time = offset + PAPER_END
    times = reference_grid(end_time, STEP)
    states = np.zeros((5, len(times), 3))

    knot_times = [node[0] for node in NODES] + [JOIN_TIME]
    knots = np.zeros((len(knot_times), 5, 3))
    for k, (_, xy, velocity_xy, acc_xy) in enumerate(NODES):
        knots[k, 0] = (*xy, z)
        knots[k, 1:3, :2] = (velocity_xy, acc_xy)
    knots[-1] = com[:, at_join]
    segments = [
        HermiteSegment("obstacle flight", t1 - t0, start, end)
        for t0, t1, start, end in zip(knot_times, knot_times[1:], knots, knots[1:])
    ]
    for t0, t1, segment in zip(knot_times, knot_times[1:], segments):
        left, right = round(t0 / STEP), round(t1 / STEP)
        states[:, left:right] = segment.evaluate(times[left:right] - t0, order=4)
    join, blend = (round(t / STEP) for t in (JOIN_TIME, blend_time))
    states[:, join:blend] = com[:, at_join:at_blend]
    goal = np.zeros((4, 3))
    goal[0] = com[0, at_blend] + [LIFT_TRAVEL, 0., LIFT_RISE]
    lift = HermiteSegment("compact lift", end_time - blend_time, com[:4, at_blend], goal)
    states[:, blend:] = lift.evaluate(times[blend:] - blend_time, order=4)

    yaw_times = [node[0] for node in YAW_NODES]
    yaw_poly = BPoly.from_derivatives(yaw_times, [[*np.deg2rad(node[1:]), 0.] for node in YAW_NODES])
    yaw = np.zeros((2, len(times)))
    rotate = times < yaw_times[-1]
    for order in range(2):
        yaw[order, rotate] = yaw_poly(times[rotate], nu=order)
    np.testing.assert_allclose(states[:, join:, 1], target.center[1], atol=1e-11, rtol=0)
    np.testing.assert_allclose(target.normal, [1., 0., 0.], atol=1e-11, rtol=0)

    baseline = biased_approach(model, geometry, initial, paper["time"], "ht", np.zeros(3))
    before_lift = reconstructed(model, geometry, baseline, paper["time"], local_patch(paper["time"], AX))
    edge = round(LIFT_START / STEP)
    left_lift = np.stack([before_lift[f"com_{term}"][edge] for term in ("pos", "vel", "acc", "jerk", "snap")])
    joins = [
        (t, a.evaluate([a.duration], 4)[:, 0], b.evaluate([0.], 4)[:, 0], 4)
        for t, a, b in zip(knot_times[1:], segments, segments[1:])
    ]
    joins += [
        (JOIN_TIME, segments[-1].evaluate([segments[-1].duration], 4)[:, 0], com[:, at_join], 4),
        (lift_plan, left_lift, com[:, edge], 2),
        (blend_time, com[:, at_blend], lift.evaluate([0.], 4)[:, 0], 3),
    ]
    joins_summary = []
    for t, left, right, order in joins:
        np.testing.assert_allclose(left[:order + 1], right[:order + 1], atol=1e-10, rtol=0)
        joins_summary.append({"time_s": t, "continuous_through_derivative": order,
                              "xyz_derivative_difference_norm": np.linalg.norm(left - right, axis=1).tolist()})
    nominal_thrust = model.body_mass[object_id(model, "body", "drone")] * np.linalg.norm(
        states[2] - model.opt.gravity, axis=1)
    if nominal_thrust.max() >= model.actuator_ctrlrange[0, 1]:
        raise ValueError("The combined reference exceeds the thrust limit")
    if np.min(np.linalg.norm(states[1, 1:join, :2], axis=1)) <= 0.:
        raise ValueError("The obstacle approach contains an unexpected stop")
    return {"time": times, "com_derivatives": states, "yaw_rad_radps": yaw,
            "lift_plan_s": lift_plan, "plane_plan_s": offset + PLANE_TIME,
            "ht_pva_start_s": JOIN_TIME, "lift_blend_s": blend_time,
            "reference_peak_thrust_N": float(nominal_thrust.max()), "joins": joins_summary}


def simulate(model, geometry, nominal, plan):
    data = mujoco.MjData(model)
    apply_initial(model, data, nominal, None)
    controller = RobustGeomControl(model, data, drone_type="large_quad")
    drone = object_id(model, "body", "drone")
    sites = [object_id(model, "site", name)
             for name in ("hook_joint_center", "rod_end", "hook0_tip", "capture_center")]
    bodies = [object_id(model, "body", name) for name in ("rod", "hook1")]
    hinge = model.jnt_dofadr[object_id(model, "joint", "hook_hinge")]
    obstacle_ids = {object_id(model, "geom", name) for name in OBSTACLES}
    recorder = Recorder(model, (-np.inf, np.inf), measure_axes=False)
    poses = {}
    obstacles = []
    velocity = np.empty(6)
    stride = round(CONTROL_DT / STEP)
    for k, t in enumerate(plan["time"]):
        if k % stride == 0:
            mujoco.mj_forward(model, data)
            pos, vel, acc = plan["com_derivatives"][:3, k]
            yaw, yaw_rate = plan["yaw_rad_radps"][:, k]
            data.ctrl[:] = controller.compute_pos_control(
                data.xipos[drone], data.xquat[drone], data.qvel[:3], data.sensordata[:3],
                pos, target_vel=vel, target_acc=acc,
                target_rpy=np.array([0., 0., yaw]), target_rpy_rates=np.array([0., 0., yaw_rate]),
            )
        mujoco.mj_forward(model, data)
        if abs(data.time - t) > 1e-10 or not np.all(np.isfinite(data.qpos)):
            raise RuntimeError(f"Invalid MuJoCo state at {t:.6f} s")
        for c in data.contact[:data.ncon]:
            if obstacle_ids.intersection((c.geom1, c.geom2)):
                obstacles.append((t, int(c.geom1), int(c.geom2), float(c.dist)))
        recorder.capture(data, t, k)
        measure = measured_hook(model, data, sites, bodies, geometry, beta_only=True)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_SITE, sites[2], velocity, 0)
        Recorder.append(poses, **measure, tip_vel=velocity[3:], hinge_rate=data.qvel[hinge],
                        actuator_force=data.actuator_force)
        if k < len(plan["time"]) - 1:
            mujoco.mj_step(model, data)
    raw = recorder.arrays()
    raw.update({key: np.asarray(value) for key, value in poses.items()})
    raw.update(completed_rollout=True, alignment_timeout=False, hover_departure_s=np.nan,
               warnings=np.asarray([warning.number for warning in data.warning]),
               planned_lift_start_s=plan["lift_plan_s"], obstacle_contacts=np.asarray(obstacles).reshape(-1, 4),
               ref_time=plan["time"][::stride],
               ref_com_pos=plan["com_derivatives"][0, ::stride])
    return raw


def run(scene=SCENE, payload_model=RING):
    base, geometry, target, initial, nominal = initialize(DISTANCE)
    if payload_model != RING:
        base = mujoco.MjModel.from_xml_path(str(payload_model))
    model = mujoco.MjModel.from_xml_path(str(scene))
    np.testing.assert_allclose(model.opt.timestep, STEP, rtol=0, atol=1e-15)
    for field in ("body_mass", "body_inertia", "body_ipos", "dof_damping", "actuator_ctrlrange",
                  "pair_solref", "pair_solimp", "pair_friction"):
        np.testing.assert_array_equal(getattr(model, field), getattr(base, field))
    np.testing.assert_array_equal(model.opt.gravity, base.opt.gravity)
    plan = build_reference(model, geometry, target, initial, nominal["qpos"][2])
    nominal["qpos"][:3] = plan["com_derivatives"][0, 0]
    raw = simulate(model, geometry, nominal, plan)
    metrics = trial_metrics(raw, 0, "ht", "rollout.npz")
    return model, plan, raw, metrics


def geometry_audit(model, poses):
    """Check horizontal clearance and side-camera framing at every recorded pose."""
    data = mujoco.MjData(model)
    groups = {"drone": ("drone",), "rod": ("rod",), "hook": ("hook0",), "load": ("load1", "hook1")}
    body_groups = {key: [object_id(model, "body", name) for name in names]
                   for key, names in groups.items()}
    ids = np.flatnonzero(model.geom_bodyid != 0)
    corners = local_geometry_corners(model)
    local = np.stack([corners[i] for i in ids])
    obs_ids = [object_id(model, "geom", name) for name in OBSTACLES]
    group_masks = [np.isin(model.geom_bodyid[ids], bodies) for bodies in body_groups.values()]
    audited_ids = np.r_[ids, obs_ids]
    obstacle_corners = np.stack([corners[i] for i in obs_ids])
    all_corners = np.concatenate((local, obstacle_corners), axis=0)
    distances = np.empty((len(poses), len(group_masks), len(obs_ids)))
    cam = object_id(model, "camera", CAMERA)
    eye = model.cam_pos[cam]
    view = Rotation.from_quat(np.roll(model.cam_quat[cam], -1)).as_matrix()
    view[:, 2] *= -1.
    half_fov = np.tan(np.deg2rad(model.cam_fovy[cam]) / 2.) * np.array([WIDTH / HEIGHT, 1.])
    frame_lo, frame_hi = np.full(2, np.inf), np.full(2, -np.inf)
    for i, pose in enumerate(poses):
        data.qpos[:] = pose
        mujoco.mj_kinematics(model, data)
        matrix = data.geom_xmat[audited_ids].reshape(-1, 3, 3)
        center = data.geom_xpos[audited_ids, None]
        points = all_corners @ matrix.transpose(0, 2, 1) + center
        lo, hi = points.min(axis=1), points.max(axis=1)
        projection = (points - eye) @ view
        if np.any(projection[..., 2] <= 0.):
            raise RuntimeError("Part of the scene is behind the side camera")
        normalized = projection[..., :2] / (projection[..., 2:3] * half_fov)
        frame_lo = np.minimum(frame_lo, normalized.min(axis=(0, 1)))
        frame_hi = np.maximum(frame_hi, normalized.max(axis=(0, 1)))
        # The XY projection of each solid lies inside its conservative world AABB.
        xy = data.geom_xpos[obs_ids, :2]
        gap = np.maximum(np.maximum(lo[:len(ids), None, :2] - xy, xy - hi[:len(ids), None, :2]), 0.)
        clearance = np.linalg.norm(gap, axis=2) - model.geom_size[obs_ids, 0]
        for g, mask in enumerate(group_masks):
            distances[i, g] = clearance[mask].min(axis=0)
    minima = {group: dict(zip(OBSTACLES, distances[:, i].min(axis=0).tolist()))
              for i, group in enumerate(body_groups)}
    return minima, np.stack((frame_lo, frame_hi))


def validate(model, plan, raw, result):
    if not result["success"] or result["warning_count"]:
        raise RuntimeError(f"Original capture/lift criteria failed: {result['failure_flags'] or 'MuJoCo warning'}")
    if len(raw["obstacle_contacts"]):
        raise RuntimeError(f"Obstacle contact detected at {raw['obstacle_contacts'][0, 0]:.4f} s")
    clearance, frame_bounds = geometry_audit(model, raw["qpos"])
    if min(min(v.values()) for v in clearance.values()) <= 0.:
        raise RuntimeError("The cylinder-to-geometry horizontal clearance bound is not positive")
    if np.any(np.abs(frame_bounds) >= .98):
        raise RuntimeError(f"The entire flight does not fit in the side camera. Normalized bounds: {frame_bounds}")
    ctrl_min, ctrl_max = model.actuator_ctrlrange.T
    commands, applied = raw["control"], raw["actuator_force"]
    if np.any(commands <= ctrl_min + 1e-9) or np.any(commands >= ctrl_max - 1e-9):
        raise RuntimeError("Controller command reached an actuator limit")
    np.testing.assert_allclose(commands, applied, atol=1e-11, rtol=0.)
    precontact = raw["time"] < result["first_hook_contact_s"]
    htpva = precontact & (raw["time"] >= JOIN_TIME)
    minimum_tension = float(raw["tension"][precontact].min())
    if minimum_tension <= 0.:
        raise RuntimeError("The measured rod axial force became non-tensile before first contact")
    final = raw["time"] >= raw["time"][-1] - .5 - 1e-12
    load_velocity = raw["qvel"][-1, raw["load_velocity_address"]:][:3]

    # Compare successive recorded states against MuJoCo's position integration at both phase joins.
    transition = []
    diff = np.empty(model.nv)
    for name, t in (("ht_pva_join", JOIN_TIME), ("first_hook_contact", result["first_hook_contact_s"]),
                    ("planned_lift_start", plan["lift_plan_s"])):
        k = round(t / STEP)
        mujoco.mj_differentiatePos(model, diff, STEP, raw["qpos"][k-1], raw["qpos"][k])
        np.testing.assert_allclose(diff, raw["qvel"][k], rtol=0, atol=1e-8)
        rot = Rotation.from_quat(np.roll(raw["qpos"][k, 3:7], -1))
        transition.append({"event": name, "time_s": t, "attitude_xyz_deg": rot.as_euler("xyz", degrees=True).tolist(),
                           "rod_angle_deg": float(np.degrees(raw["beta"][k])),
                           "hinge_rate_rad_s": float(raw["hinge_rate"][k]),
                           "body_step_rotation_deg": float(np.degrees(np.linalg.norm(diff[3:6]) * STEP))})
    validation = {
        "obstacle_contact_count": len(raw["obstacle_contacts"]),
        "obstacle_horizontal_clearance_lower_bound_m": clearance,
        "actuator_control_ranges": model.actuator_ctrlrange.tolist(),
        "applied_thrust_min_N": float(applied[:, 0].min()), "applied_thrust_max_N": float(applied[:, 0].max()),
        "applied_absolute_body_torque_max_Nm": np.abs(applied[:, 1:]).max(axis=0).tolist(),
        "precontact_min_axial_force_N": minimum_tension,
        "ht_pva_precontact_min_axial_force_N": float(raw["tension"][htpva].min()),
        "reference_joins": plan["joins"], "actual_phase_transitions": transition,
        "reference_peak_thrust_N": plan["reference_peak_thrust_N"],
        "actual_max_airborne_lateral_deviation_to_capture_m": float(np.abs(raw["com"][htpva, 1]).max()),
        "final_half_second_payload_clearance_range_m": [float(raw["load_ground_clearance"][final].min()),
                                                        float(raw["load_ground_clearance"][final].max())],
        "final_payload_speed_mps": float(np.linalg.norm(load_velocity)),
    }
    return validation, frame_bounds


def event_frames(model, raw, result, drone_screen_x, payload_screen_x):
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    xy = [data.geom_xpos[object_id(model, "geom", name), :2].copy() for name in OBSTACLES]
    t, com = raw["time"], raw["com"]

    def nearest_cylinder(center, start, stop):
        indices = np.flatnonzero((t >= start) & (t <= stop))
        return indices[np.linalg.norm(com[indices, :2] - center, axis=1).argmin()]

    def midway_on_screen(start, stop):
        midpoint = (drone_screen_x[start] + drone_screen_x[stop]) / 2.
        return start + 1 + np.abs(drone_screen_x[start + 1:stop] - midpoint).argmin()

    yaw = Rotation.from_quat(np.roll(raw["qpos"][:, 3:7], -1, axis=1)).as_euler("xyz")[:, 2]
    cylinder_1_pass = nearest_cylinder(xy[0], 0., 2.)
    aligned = round(JOIN_TIME / STEP)
    turn = np.abs(yaw[:aligned]).argmax()
    cylinder_2_closest = nearest_cylinder(xy[1], 2., 4.05)
    radius = np.linalg.norm(com[:, :2] - xy[1], axis=1)
    cylinder_2_exit = cylinder_2_closest + np.flatnonzero(
        radius[cylinder_2_closest:] >= radius[cylinder_2_closest] + .25)[0]
    first = round(result["first_hook_contact_s"] / STEP)
    signed_distance = raw["tip"][:first, 0] - raw["target_center"][:first, 0]
    approach = np.flatnonzero((t[:first] >= JOIN_TIME) & (signed_distance >= -.36))[0]
    lift_100mm = np.searchsorted(t, result["total_s"])
    lift_leftmost = lift_100mm + np.argmin(payload_screen_x[lift_100mm:])
    engagement = midway_on_screen(first, lift_100mm)
    if np.any(np.diff(payload_screen_x[[first, engagement, lift_100mm, lift_leftmost]]) >= 0.):
        raise RuntimeError("The payload keyframes must progress to the left in the side view")
    events = [
        ("start", 0),
        ("bypass_cylinder_1", cylinder_1_pass),
        ("between_cylinders", midway_on_screen(cylinder_1_pass, turn)),
        ("turn", turn),
        ("bypass_cylinder_2", cylinder_2_exit),
        ("heading_alignment", midway_on_screen(cylinder_2_exit, aligned)),
        ("aligned_entry", aligned),
        ("approach_acceleration", midway_on_screen(aligned, approach)),
        ("dynamic_approach", approach),
        ("first_hook_contact", first),
        ("hook_engaged", engagement),
        ("load_lift_100mm", lift_100mm),
        ("lift_before_swing_back", lift_leftmost),
    ]
    if np.any(np.diff([k for _, k in events]) <= 0):
        raise RuntimeError("Selected keyframes must be distinct and in chronological order")
    return events


def write_trajectory(output, raw, first_contact):
    t = raw["time"]
    xyz = np.column_stack((raw["com"], raw["tip"], raw["load_com"]))
    with (output / "actual_trajectory.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["simulation_sample", "simulation_time_s", "phase",
                         *[f"{body}_{axis}_m" for body in ("drone_com", "hook_tip", "payload_com") for axis in "xyz"]])
        for i, (time, positions) in enumerate(zip(t, xyz)):
            phase = ("obstacle_flight" if time < JOIN_TIME else
                     "dynamic_approach" if time < first_contact else "capture_and_lift")
            writer.writerow([i, f"{time:.4f}", phase, *positions])


def side_camera(replay, model):
    render_model = replay.model
    floor = object_id(render_model, "geom", "obstacle_visual_floor")
    render_model.geom_group[render_model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE] = 1
    render_model.geom_group[floor] = 0
    replay.options.geomgroup[1] = 0
    texture = object_id(render_model, "texture", "obstacle_floor_tiles")
    first = render_model.tex_adr[texture]
    last = first + 3 * render_model.tex_height[texture] * render_model.tex_width[texture]
    render_model.tex_rgb[first:last] = model.tex_rgb[first:last]
    mujoco.mjr_uploadTexture(render_model, replay.context_mjr, texture)
    render_model.vis.headlight.ambient[:] = .38
    obstacle_ids = [object_id(render_model, "geom", name) for name in OBSTACLES]
    render_model.geom_rgba[obstacle_ids, :3] = [.68, .69, .71]
    moving = render_model.geom_bodyid != 0
    payload_bodies = [object_id(render_model, "body", name) for name in ("load1", "hook1")]
    render_model.geom_group[moving] = DRONE_GEOM_GROUP
    render_model.geom_group[np.isin(render_model.geom_bodyid, payload_bodies)] = PAYLOAD_GEOM_GROUP
    render_model.geom_rgba[moving, :3] = MOVING_BODY_RGB
    replay.options.geomgroup[[DRONE_GEOM_GROUP, PAYLOAD_GEOM_GROUP]] = 1
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
    camera.fixedcamid = object_id(render_model, "camera", CAMERA)
    return camera


def cylinder_occlusion(eye, track, center, size):
    """Return which camera-to-track segments intersect the finite vertical cylinder."""
    rays = track - eye
    offset = eye[:2] - center[:2]
    a = np.sum(rays[:, :2]**2, axis=1)
    b = rays[:, :2] @ offset
    c = offset @ offset - size[0]**2
    discriminant = b**2 - a * c
    root = np.sqrt(np.maximum(discriminant, 0.))
    side_enter, side_exit = (-b - root) / a, (-b + root) / a
    top_enter = (center[2] + size[1] - eye[2]) / rays[:, 2]
    bottom_exit = (center[2] - size[1] - eye[2]) / rays[:, 2]
    return (discriminant >= 0.) & (np.maximum(0., np.maximum(side_enter, top_enter)) <
                                  np.minimum(1., np.minimum(side_exit, bottom_exit)))


def composite_keyframe_stack(replay, camera, poses, show_payload, crop, *, opacity=1.):
    """Render the original frames and overlay their moving foreground on one scene."""
    if not len(poses) or len(poses) != len(show_payload):
        raise ValueError("Supply one payload visibility flag per keyframe")
    if not 0. < opacity <= 1.:
        raise ValueError("Keyframe opacity must be within (0, 1]")
    left, top, right, bottom = crop
    pixels = np.s_[top:bottom, left:right]
    visible = replay.options.geomgroup
    groups = [DRONE_GEOM_GROUP, PAYLOAD_GEOM_GROUP]
    original_visibility = visible[groups].copy()
    frames = []
    try:
        visible[groups] = 0
        background = replay.raster(poses[0], camera)[pixels].copy()
        composite = background.copy()
        visible[groups] = 1
        for pose, include_payload in zip(poses, show_payload):
            frame = replay.raster(pose, camera)[pixels].copy()
            frames.append(frame)
            if include_payload:
                layer = frame
            else:
                visible[PAYLOAD_GEOM_GROUP] = 0
                layer = replay.raster(pose, camera)[pixels]
                visible[PAYLOAD_GEOM_GROUP] = 1
            foreground = np.any(layer != background, axis=2)
            if opacity == 1.:
                composite[foreground] = layer[foreground]
            else:
                composite[foreground] = np.rint(
                    (1. - opacity) * composite[foreground] + opacity * layer[foreground]
                ).astype(np.uint8)
        return frames, composite
    finally:
        visible[groups] = original_visibility


def write_keyframes(output, replay, camera, model, raw, result, playback, samples, eye, basis, half_fov, crop):
    def screen_x(points):
        view = (points - eye) @ basis
        return (1. + view[:, 0] / (view[:, 2] * half_fov[0])) * (WIDTH / 2)

    folder = output / "keyframes"
    folder.mkdir()
    drone_x = screen_x(raw["com"])
    payload_x = screen_x(raw["load_com"])
    events = event_frames(model, raw, result, drone_x, payload_x)
    indices = np.array([index for _, index in events])
    # Draw the initial payload once, then show its motion after engagement.
    show_payload = raw["time"][indices] > result["first_hook_contact_s"]
    show_payload[0] = True
    frames, composite = composite_keyframe_stack(replay, camera, raw["qpos"][indices], show_payload, crop)
    with (output / "keyframes.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("file", "event", "simulation_sample", "simulation_time_s", "nearest_video_frame",
                         "video_frame_time_s", "video_frame_source_sample", "video_frame_source_time_s",
                         "drone_screen_x_px", "payload_screen_x_px"))
        for n, ((name, index), frame) in enumerate(zip(events, frames), 1):
            time = raw["time"][index]
            filename = f"{n:02d}_{name}.png"
            Image.fromarray(frame).save(folder / filename, compress_level=0)
            if n == 1:
                Image.fromarray(frame).save(output / "scene_side.png", compress_level=0)

            nearest = int(np.abs(raw["time"][samples] - time).argmin())
            writer.writerow((f"keyframes/{filename}", name, index, f"{time:.4f}", nearest,
                             playback[nearest], samples[nearest], f"{raw['time'][samples[nearest]]:.4f}",
                             f"{drone_x[index]:.2f}", f"{payload_x[index]:.2f}"))
    Image.fromarray(composite).save(output / "keyframes_overlay.png")


def render(output, ffmpeg, model, raw, result, frame_bounds, scene=SCENE):
    replay = Replay(scene)
    try:
        render_model = replay.model
        camera = side_camera(replay, model)
        replay.set_pose(raw["qpos"][0])
        basis, half_fov = replay.projection(camera)
        eye = render_model.cam_pos[camera.fixedcamid].copy()
        obstacle_ids = [object_id(render_model, "geom", name) for name in OBSTACLES]
        centers = replay.data.geom_xpos[obstacle_ids]
        pillar_projection = (centers - eye) @ basis
        pillar_screen = pillar_projection[:, :2] / (pillar_projection[:, 2:3] * half_fov)
        if pillar_screen[1, 1] >= pillar_screen[0, 1]:
            raise RuntimeError("The second cylinder must be lower in the side view")
        occlusion = {
            name: {label: int(cylinder_occlusion(eye, raw[key], center, render_model.geom_size[geom]).sum())
                   for label, key in (("drone_com", "com"), ("hook_tip", "tip"), ("payload_com", "load_com"))}
            for name, center, geom in zip(OBSTACLES, centers, obstacle_ids)
        }
        # Use one crop for the whole rollout. Leave breathing room above the highest
        # mesh and below the closest underside without retaining empty grid rows.
        y_top = (1. - frame_bounds[1, 1]) * HEIGHT / 2
        y_bottom = (1. - frame_bounds[0, 1]) * HEIGHT / 2
        top = max(0, 2 * int(np.floor((y_top - 42.) / 2)))
        bottom = min(HEIGHT, 2 * int(np.ceil((y_bottom + 42.) / 2)))
        crop = (0, top, WIDTH, bottom)
        pillar_pixels = (pillar_screen * [1., -1.] + 1.) * [WIDTH / 2, HEIGHT / 2] - [0, top]
        camera_settings = {
            "name": CAMERA, "camera_position_world_m": eye.tolist(),
            "world_camera_right_up_forward": basis.T.tolist(),
            "camera_downward_angle_deg": float(np.degrees(np.arcsin(-basis[2, 2]))),
            "vertical_field_of_view_deg": float(render_model.cam_fovy[camera.fixedcamid]),
            "resolution_px": [WIDTH, bottom - top], "video_fps": FPS,
            "source_resolution_px": [WIDTH, HEIGHT], "crop_left_top_right_bottom_px": list(crop),
            "moving_body_rgb": MOVING_BODY_RGB,
            "subject_bounds_on_source_frame_ndc": frame_bounds.tolist(),
            "cylinder_centers_screen_px": pillar_pixels.tolist(),
            "occluded_trajectory_samples": occlusion,
        }
        (output / "camera.json").write_text(json.dumps(camera_settings, indent=2) + "\n")

        playback, samples = frame_indices(raw["time"])
        write_keyframes(output, replay, camera, model, raw, result, playback, samples, eye, basis, half_fov, crop)
        with (output / "video_frame_times.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("video_frame", "video_time_s", "simulation_sample", "simulation_time_s"))
            writer.writerows((i, t, sample, raw["time"][sample])
                             for i, (t, sample) in enumerate(zip(playback, samples)))
        replay.movie(output / "obstacle_capture_side.mp4", raw["qpos"][samples], camera, ffmpeg, crop=crop)
    finally:
        replay.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--open-hook", action="store_true", help="Restore the original open G3 payload hook")
    parser.add_argument("--ffmpeg", type=Path)
    options = parser.parse_args()
    ffmpeg = encoder(options.ffmpeg)
    scene, payload_model = (OPEN_HOOK_SCENE, OPEN_HOOK_MODEL) if options.open_hook else (SCENE, RING)
    model, plan, raw, result = run(scene, payload_model)
    validation, frame_bounds = validate(model, plan, raw, result)
    output = (options.output or (OPEN_HOOK_OUTPUT if options.open_hook else OUTPUT)).resolve()
    output.mkdir(parents=True, exist_ok=False)
    summary = {"success": result, "validation": validation, "mujoco_version": mujoco.__version__,
               "physics_step_s": STEP, "control_period_s": CONTROL_DT, "nominal_pva_join_time_s": JOIN_TIME,
               "nominal_plane_time_s": plan["plane_plan_s"], "planned_lift_start_s": plan["lift_plan_s"],
               "compact_lift_join_s": plan["lift_blend_s"], "manual_waypoints": NODES,
               "yaw_waypoints_time_angle_rate_deg": YAW_NODES, "archived_reference_join_time_s": PAPER_JOIN,
               "paper_target_velocity_mps": 1., "paper_target_acceleration_mps2": AX,
               "scene_path": str(scene.relative_to(ROOT)),
               "payload_model_path": str(payload_model.relative_to(ROOT)),
               "paper_keyframe_transparency": .20 if options.open_hook else .30,
               "inputs_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in (scene, payload_model, ARCHIVE)}}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    np.savez_compressed(output / "rollout.npz", **raw)
    np.savez_compressed(output / "reference.npz",
                        **{key: plan[key] for key in ("time", "com_derivatives", "yaw_rad_radps")})
    write_trajectory(output, raw, result["first_hook_contact_s"])
    render(output, ffmpeg, model, raw, result, frame_bounds, scene)
    print(f"Successful trial and fixed side-view video saved to {output}")


if __name__ == "__main__":
    main()
