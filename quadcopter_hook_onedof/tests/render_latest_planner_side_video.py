"""Render the smooth 35 g HT-Offset task from a payload-relative side view.

The camera position is constrained to the payload's +Y axis at 1.5 m.  Its
height is the midpoint between the vehicle and payload, and it looks at their
midpoint.  This keeps the requested physical camera placement while retaining
both bodies during approach, contact, lift, and transport.

Rendering requires the MuJoCo environment.  Encoding is intentionally run by
the system Python because that environment provides OpenCV in this workspace.
"""

import argparse
import json
import math
import os
import subprocess
import tempfile
import xml.etree.ElementTree as ET


HERE = os.path.abspath(os.path.dirname(__file__))
RESULT_DIR = os.path.join(HERE, "results", "smooth35g_side_video_20261116")
DEFAULT_VIDEO = os.path.join(
    HERE, "videos", "latest_ht_offset_smooth35g_side_view_20261116.mp4"
)
PAYLOAD_TOTAL_MASS_KG = 0.035
PAYLOAD_HOOK_MASS_KG = 0.0008
PAYLOAD_BOX_MASS_KG = PAYLOAD_TOTAL_MASS_KG - PAYLOAD_HOOK_MASS_KG
HINGE_DAMPING_NMS_PER_RAD = 0.001
PHYSICS_TIMESTEP_S = 0.0005
FULL_TASK_END_TIME_S = 13.39


def _encode_png_sequence(frames_dir, video_path, fps):
    import cv2

    frame_paths = sorted(
        os.path.join(frames_dir, name)
        for name in os.listdir(frames_dir)
        if name.endswith(".png")
    )
    if not frame_paths:
        raise RuntimeError(f"No PNG frames found in {frames_dir}")
    first = cv2.imread(frame_paths[0], cv2.IMREAD_COLOR)
    if first is None:
        raise RuntimeError(f"Cannot read first frame: {frame_paths[0]}")
    height, width = first.shape[:2]
    os.makedirs(os.path.dirname(os.path.abspath(video_path)), exist_ok=True)
    writer = cv2.VideoWriter(
        video_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(fps),
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open MP4 writer for {video_path}")
    try:
        for frame_path in frame_paths:
            frame = cv2.imread(frame_path, cv2.IMREAD_COLOR)
            if frame is None or frame.shape[:2] != (height, width):
                raise RuntimeError(f"Invalid frame: {frame_path}")
            writer.write(frame)
    finally:
        writer.release()
    return len(frame_paths), width, height


def _positive_hook_contact(model, data, mujoco):
    hook_body = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, "hook0"
    )
    payload_bodies = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hook1"),
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "load1"),
    }
    for index in range(data.ncon):
        contact = data.contact[index]
        body1 = int(model.geom_bodyid[contact.geom1])
        body2 = int(model.geom_bodyid[contact.geom2])
        if not (
            (body1 == hook_body and body2 in payload_bodies)
            or (body2 == hook_body and body1 in payload_bodies)
        ):
            continue
        wrench = __import__("numpy").zeros(6)
        mujoco.mj_contactForce(model, data, index, wrench)
        if wrench[0] > 0.0:
            return {
                "time_s": float(data.time),
                "geom1": int(contact.geom1),
                "geom2": int(contact.geom2),
                "normal_force_n": float(wrench[0]),
                "position_world_m": [float(value) for value in contact.pos],
                "normal_world": [float(value) for value in contact.frame[:3]],
            }
    return None


def _make_model_copy(source_path, result_dir=RESULT_DIR):
    """Create an independent A3-style model with measured payload settings."""
    os.makedirs(result_dir, exist_ok=True)
    tree = ET.parse(source_path)
    root = tree.getroot()
    source_dir = os.path.dirname(os.path.abspath(source_path))
    for mesh in root.findall("./asset/mesh"):
        mesh.set("file", os.path.abspath(os.path.join(source_dir, mesh.get("file"))))
    root.find("option").set("timestep", str(PHYSICS_TIMESTEP_S))
    rod_joint = root.find(".//body[@name='rod']/joint")
    rod_joint.set("damping", str(HINGE_DAMPING_NMS_PER_RAD))
    load_box = root.find("./worldbody/body[@name='load1']/geom[@type='box']")
    load_box.set("mass", str(PAYLOAD_BOX_MASS_KG))
    for name in ("hook0", "hook1"):
        hook_body = root.find(f".//body[@name='{name}']")
        for geom in hook_body.findall("geom"):
            if geom.get("type") == "capsule":
                geom.set("solref", "0.01 1")
    output_path = os.path.join(result_dir, "smooth35g_harder_damped.xml")
    tree.write(output_path, encoding="unicode", xml_declaration=True)
    return output_path


def _make_reference(approach_speed=1.25):
    import numpy as np

    from quadcopter_hook_onedof.planning.post_capture_policy import (
        apply_monotone_post_capture_policy,
    )
    from quadcopter_hook_onedof.planning.retention_multispeed import (
        SpeedPreservingCommand,
    )
    from quadcopter_hook_onedof.tests.test_hook_tip_flatness_phase1 import DT
    from quadcopter_hook_onedof.tests.test_phase3_multispeed_training import (
        build_multispeed_reference,
    )
    from quadcopter_hook_onedof.tests.validate_dynamic_inner_entry import (
        _repair_reference,
    )

    command = SpeedPreservingCommand(
        approach_speed=float(approach_speed),
        dp_z=0.010,
        pitch_deg=0.0,
        yaw_deg=0.0,
    )
    # For zero pitch/yaw the commanded capture velocity is exactly +X.  The
    # basis below affects only diagnostic decomposition fields, not the path.
    reference = build_multispeed_reference(
        command,
        normal_world=np.array([1.0, 0.0, 0.0]),
        tangent_world=np.array([0.0, 0.0, 1.0]),
        load_mass=PAYLOAD_TOTAL_MASS_KG,
    )
    # A3's already-validated local bridge removes the 4.20 s CoM acceleration
    # spike without changing the event time.  The new post-capture policy then
    # chooses distance from the requested speed transition instead of imposing
    # the old fixed 2 m endpoint.
    event_index = next(
        index for index, mode in enumerate(reference["ctrl_type"])
        if "geom_load" in mode
    )
    reference, repair_info = _repair_reference(
        reference, event_time_s=event_index * DT
    )
    reference = apply_monotone_post_capture_policy(
        reference,
        dt=DT,
        settle_after_event_s=0.30,
        transition_duration_s=1.20,
        lift_height_m=1.0,
        cruise_speed_mps=2.0,
        end_time_s=FULL_TASK_END_TIME_S,
    )
    reference["label"] = "HT-Offset smooth 35 g"
    reference["reference_repair"] = repair_info
    return reference, command


def _render(args):
    from PIL import Image
    import mujoco
    import numpy as np
    from scipy.spatial.transform import Rotation

    from quadcopter_hook_onedof.ctrl.RobustGeomControl import RobustGeomControl
    from quadcopter_hook_onedof.tests.test_hook_tip_flatness_phase1 import (
        DT,
        _asset_path,
    )

    result_dir = os.path.abspath(args.result_dir)
    os.makedirs(result_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.video_path)), exist_ok=True)
    reference, command = _make_reference(args.approach_speed)
    model_path = _make_model_copy(
        _asset_path("hook_scenario.xml"), result_dir=result_dir
    )
    model = mujoco.MjModel.from_xml_path(model_path)
    data = mujoco.MjData(model)
    # MuJoCo 2.1 defaults to a 640x480 offscreen framebuffer.  The framebuffer
    # must be enlarged before MjrContext is created; otherwise reading a 720p
    # viewport returns undefined pixels outside that default allocation.
    model.vis.global_.offwidth = int(args.width)
    model.vis.global_.offheight = int(args.height)

    pos_ref = reference["pos_ref"]
    vel_ref = reference["vel_ref"]
    acc_ref = reference["acc_ref"]
    yaw_ref = reference["yaw_ref"]
    ctrl_type = reference["ctrl_type"]
    planned_event_index = next(
        index for index, mode in enumerate(ctrl_type) if "geom_load" in mode
    )
    planned_event_time = float(planned_event_index * DT)
    monotone_policy = reference["monotone_post_capture_policy"]
    splice_time = float(monotone_policy["splice_time_s"])
    transition_end_time = float(monotone_policy["transition_end_time_s"])

    mujoco.mj_step(model, data)
    controller = RobustGeomControl(model, data, drone_type="large_quad")
    base_mass = controller.mass
    q0 = np.roll(
        Rotation.from_euler("xyz", [0.0, 0.0, yaw_ref[0]]).as_quat(), 1
    )
    data.qpos[0:8] = np.hstack((pos_ref[0], q0, 0.0))
    data.qpos[8:] = np.hstack((
        reference["init_pos_load"][0:2],
        0.0,
        np.roll(
            Rotation.from_euler(
                "xyz", [0.0, 0.0, reference["init_yaw_load"]]
            ).as_quat(),
            1,
        ),
    ))
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    drone_body = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, "drone"
    )
    load_body = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, "load1"
    )
    rod_body = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, "rod"
    )
    sim_dt = float(model.opt.timestep)
    ctrl_steps = max(1, int(round(DT / sim_dt)))
    total_steps = int((len(pos_ref) - 1) * DT / sim_dt)

    gl_context = mujoco.GLContext(args.width, args.height)
    gl_context.make_current()
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    option = mujoco.MjvOption()
    mujoco.mjv_defaultOption(option)
    # Keep the presentation video geometrically clean.  MuJoCo's default
    # contact markers are large relative to the 5 mm hook capsules and obscure
    # the exact hook-on-hook motion at this camera distance.  Contact timing and
    # force are still measured and written to the metadata file.
    option.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = False
    option.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = False
    scene = mujoco.MjvScene(model, maxgeom=10000)
    context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
    viewport = mujoco.MjrRect(0, 0, args.width, args.height)
    rgb = np.empty((args.height, args.width, 3), dtype=np.uint8)
    depth = np.empty((args.height, args.width), dtype=np.float32)

    review_targets = {
        "approach": planned_event_time - 0.40,
        "planned_contact": planned_event_time,
        "inner_entry": planned_event_time + 0.17,
        "lift_complete": transition_end_time,
        "transport": 10.00,
    }
    review_saved = set()
    camera_samples = {}
    first_contact = None
    first_contact_image_saved = False
    frame_count = 0
    next_frame_time = float(data.time)
    frame_period = 1.0 / float(args.fps)
    postcontact_hinge_angle_deg = []
    postcontact_suspension_angle_deg = []
    postcontact_time_s = []
    max_control_fraction = 0.0
    saturated_control_updates = 0

    def phase_label(time_s):
        if time_s < planned_event_time:
            return "approach"
        if time_s < splice_time:
            return "capture evolution"
        if time_s < transition_end_time:
            return "lift + acceleration"
        return "transport"

    def update_camera():
        drone = data.xpos[drone_body].copy()
        load = data.xpos[load_body].copy()
        lookat = 0.5 * (drone + load)
        # Requested placement: payload origin +Y 1.5 m, with camera Z midway
        # between vehicle and payload.  Elevation is zero because camera Z and
        # look-at Z coincide.
        camera_position = np.array([
            load[0],
            load[1] + 1.5,
            lookat[2],
        ])
        delta = camera_position - lookat
        horizontal_distance = float(np.linalg.norm(delta[:2]))
        camera.lookat[:] = lookat
        camera.distance = horizontal_distance
        camera.azimuth = math.degrees(math.atan2(-delta[1], -delta[0]))
        camera.elevation = 0.0
        return drone, load, lookat, camera_position

    def render_rgb():
        drone, load, lookat, camera_position = update_camera()
        mujoco.mjv_updateScene(
            model,
            data,
            option,
            None,
            camera,
            mujoco.mjtCatBit.mjCAT_ALL,
            scene,
        )
        mujoco.mjr_render(viewport, scene, context)
        mujoco.mjr_overlay(
            mujoco.mjtFont.mjFONT_NORMAL,
            mujoco.mjtGridPos.mjGRID_TOPLEFT,
            viewport,
            (
                f"HT-Offset smooth | v={command.approach_speed:.2f} m/s | "
                "payload=35 g | damping=0.001"
            ),
            f"t={data.time:5.2f} s | {phase_label(float(data.time))}",
            context,
        )
        mujoco.mjr_readPixels(rgb, depth, viewport, context)
        image = np.flipud(rgb).copy()
        camera_state = {
            "time_s": float(data.time),
            "drone_position_world_m": drone.tolist(),
            "load_position_world_m": load.tolist(),
            "lookat_world_m": lookat.tolist(),
            "camera_position_world_m": camera_position.tolist(),
            "camera_payload_offset_world_m": (camera_position - load).tolist(),
            "azimuth_deg": float(camera.azimuth),
            "elevation_deg": float(camera.elevation),
            "distance_m": float(camera.distance),
        }
        return image, camera_state

    with tempfile.TemporaryDirectory(prefix="ht_offset_video_frames_") as frames_dir:
        try:
            for step in range(total_steps):
                if step % ctrl_steps == 0:
                    index = min(step // ctrl_steps, len(pos_ref) - 1)
                    pos = data.qpos[0:3].copy()
                    quat = data.xquat[drone_body].copy()
                    vel = data.qvel[0:3].copy()
                    angular_velocity = data.sensordata[0:3].copy()
                    ctrl_mode = ctrl_type[min(index, len(ctrl_type) - 1)]
                    payload_mass = (
                        float(ctrl_mode[-5:]) if "geom_load" in ctrl_mode else 0.0
                    )
                    controller.mass = base_mass + payload_mass
                    data.ctrl = controller.compute_pos_control(
                        pos,
                        quat,
                        vel,
                        angular_velocity,
                        pos_ref[index],
                        target_vel=vel_ref[index],
                        target_acc=acc_ref[index],
                        target_rpy=np.array([0.0, 0.0, yaw_ref[index]]),
                    )
                    control_fractions = np.array([
                        data.ctrl[0] / model.actuator_ctrlrange[0, 1],
                        abs(data.ctrl[1]) / model.actuator_ctrlrange[1, 1],
                        abs(data.ctrl[2]) / model.actuator_ctrlrange[2, 1],
                        abs(data.ctrl[3]) / model.actuator_ctrlrange[3, 1],
                    ])
                    max_control_fraction = max(
                        max_control_fraction, float(np.max(control_fractions))
                    )
                    saturated_control_updates += int(
                        np.any(control_fractions >= 1.0 - 1e-9)
                    )

                mujoco.mj_step(model, data, 1)
                if data.time >= planned_event_time:
                    relative = data.xpos[load_body] - data.xpos[drone_body]
                    postcontact_time_s.append(float(data.time))
                    postcontact_suspension_angle_deg.append(math.degrees(math.atan2(
                        float(np.linalg.norm(relative[:2])),
                        max(1e-12, float(-relative[2])),
                    )))
                    postcontact_hinge_angle_deg.append(math.degrees(float(data.qpos[7])))
                if first_contact is None:
                    first_contact = _positive_hook_contact(model, data, mujoco)
                    if first_contact is not None:
                        image, camera_state = render_rgb()
                        Image.fromarray(image).save(
                            os.path.join(result_dir, "review_first_physical_contact.png")
                        )
                        camera_samples["first_physical_contact"] = camera_state
                        first_contact_image_saved = True

                while data.time + 1e-12 >= next_frame_time:
                    image, camera_state = render_rgb()
                    Image.fromarray(image).save(
                        os.path.join(frames_dir, f"{frame_count:06d}.png")
                    )
                    for name, target_time in review_targets.items():
                        if name not in review_saved and data.time >= target_time:
                            Image.fromarray(image).save(
                                os.path.join(result_dir, f"review_{name}.png")
                            )
                            review_saved.add(name)
                            camera_samples[name] = camera_state
                    frame_count += 1
                    next_frame_time += frame_period

            encoder = [
                "/usr/bin/python3",
                os.path.abspath(__file__),
                "--encode-only",
                "--frames-dir",
                frames_dir,
                "--video-path",
                os.path.abspath(args.video_path),
                "--fps",
                str(args.fps),
            ]
            subprocess.run(encoder, check=True)
        finally:
            context.free()
            gl_context.free()

    post_slice = slice(planned_event_index, None)
    reference_jerk = np.gradient(acc_ref, DT, axis=0, edge_order=2)
    rod_joint = int(model.body_jntadr[rod_body])
    rod_dof = int(model.jnt_dofadr[rod_joint])
    hook1_body = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, "hook1"
    )
    postcontact_time_s = np.asarray(postcontact_time_s)
    postcontact_hinge_angle_deg = np.asarray(postcontact_hinge_angle_deg)
    postcontact_suspension_angle_deg = np.asarray(
        postcontact_suspension_angle_deg
    )
    max_hinge_index = int(np.argmax(np.abs(postcontact_hinge_angle_deg)))
    max_line_index = int(np.argmax(postcontact_suspension_angle_deg))
    cruise_mask = postcontact_time_s >= transition_end_time
    metadata = {
        "video_path": os.path.abspath(args.video_path),
        "planner": (
            "HT-Offset with A3 local PVA repair and native monotone "
            "post-capture flatness trajectory"
        ),
        "model_path": os.path.abspath(model_path),
        "approach_speed_mps": float(command.approach_speed),
        "hook_tip_height_offset_m": float(command.dp_z),
        "payload": {
            "box_mass_kg": float(model.body_mass[load_body]),
            "hook_mass_kg": float(model.body_mass[hook1_body]),
            "total_rigid_assembly_mass_kg": float(
                model.body_mass[load_body] + model.body_mass[hook1_body]
            ),
            "box_inertia_kg_m2": model.body_inertia[load_body].tolist(),
        },
        "passive_hinge_damping_nms_per_rad": float(
            model.dof_damping[rod_dof]
        ),
        "physics_timestep_s": float(model.opt.timestep),
        "planned_contact_event_s": planned_event_time,
        "actual_first_positive_hook_contact": first_contact,
        "first_contact_image_saved": first_contact_image_saved,
        "duration_s": float((len(pos_ref) - 1) * DT),
        "fps": int(args.fps),
        "frame_count": int(frame_count),
        "resolution": [int(args.width), int(args.height)],
        "reference_checks": {
            "post_event_min_vx_mps": float(np.min(vel_ref[post_slice, 0])),
            "post_event_max_vx_mps": float(np.max(vel_ref[post_slice, 0])),
            "post_event_min_ax_mps2": float(np.min(acc_ref[post_slice, 0])),
            "post_event_max_ax_mps2": float(np.max(acc_ref[post_slice, 0])),
            "post_event_max_abs_jerk_x_mps3": float(np.max(np.abs(
                reference_jerk[post_slice, 0]
            ))),
            "contains_reverse_x_motion": bool(np.any(
                vel_ref[post_slice, 0] < -1e-9
            )),
            "a3_local_repair": reference["reference_repair"],
            "monotone_policy": reference["monotone_post_capture_policy"],
        },
        "closed_loop_checks": {
            "max_abs_passive_hinge_angle_deg_post_event": float(np.max(
                np.abs(postcontact_hinge_angle_deg)
            )),
            "max_abs_passive_hinge_angle_time_s": float(
                postcontact_time_s[max_hinge_index]
            ),
            "max_suspension_line_angle_deg_post_event": float(np.max(
                postcontact_suspension_angle_deg
            )),
            "max_suspension_line_angle_time_s": float(
                postcontact_time_s[max_line_index]
            ),
            "max_abs_passive_hinge_angle_deg_during_cruise": float(np.max(
                np.abs(postcontact_hinge_angle_deg[cruise_mask])
            )),
            "max_suspension_line_angle_deg_during_cruise": float(np.max(
                postcontact_suspension_angle_deg[cruise_mask]
            )),
            "final_passive_hinge_angle_deg": float(
                postcontact_hinge_angle_deg[-1]
            ),
            "max_control_limit_fraction": float(max_control_fraction),
            "saturated_control_updates": int(saturated_control_updates),
            "final_drone_position_world_m": data.xpos[drone_body].tolist(),
            "final_load_position_world_m": data.xpos[load_body].tolist(),
        },
        "camera_rule": {
            "position": "load center + [0, 1.5 m, z_mid-load_z]",
            "z_mid": "0.5 * (drone_z + load_z)",
            "lookat": "0.5 * (drone position + load position)",
        },
        "camera_samples": camera_samples,
    }
    metadata_path = os.path.join(result_dir, "video_metadata.json")
    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, ensure_ascii=False)
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--encode-only", action="store_true")
    parser.add_argument("--frames-dir")
    parser.add_argument("--video-path", default=DEFAULT_VIDEO)
    parser.add_argument("--result-dir", default=RESULT_DIR)
    parser.add_argument("--approach-speed", type=float, default=1.25)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    return parser.parse_args()


def main():
    args = _parse_args()
    if args.encode_only:
        if not args.frames_dir:
            raise SystemExit("--frames-dir is required with --encode-only")
        count, width, height = _encode_png_sequence(
            args.frames_dir, args.video_path, args.fps
        )
        print(
            f"Encoded {count} frames at {width}x{height}, {args.fps} fps: "
            f"{args.video_path}"
        )
        return
    _render(args)


if __name__ == "__main__":
    main()
