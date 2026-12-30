"""Render three fixed-camera contact snapshots for the smooth 35 g task."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from quadcopter_hook_onedof.ctrl.RobustGeomControl import RobustGeomControl
from quadcopter_hook_onedof.tests.render_latest_planner_side_video import (
    _make_model_copy,
    _make_reference,
    _positive_hook_contact,
)
from quadcopter_hook_onedof.tests.test_hook_tip_flatness_phase1 import (
    DT,
    _asset_path,
)


OUT = Path(__file__).parent / "results" / "fixed_contact_snapshots_20261116"
WIDTH = 2560
HEIGHT = 1440
CAMERA_Y_OFFSET_M = 2.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--approach-speed", type=float, default=1.25)
    parser.add_argument("--result-dir", default=str(OUT))
    args = parser.parse_args()
    out = Path(args.result_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    reference, _ = _make_reference(args.approach_speed)
    model_path = _make_model_copy(
        _asset_path("hook_scenario.xml"), result_dir=str(out)
    )
    model = mujoco.MjModel.from_xml_path(model_path)
    model.vis.global_.offwidth = WIDTH
    model.vis.global_.offheight = HEIGHT
    data = mujoco.MjData(model)

    position = np.asarray(reference["pos_ref"])
    velocity = np.asarray(reference["vel_ref"])
    acceleration = np.asarray(reference["acc_ref"])
    yaw = np.asarray(reference["yaw_ref"])
    control_mode = list(reference["ctrl_type"])

    mujoco.mj_step(model, data)
    controller = RobustGeomControl(model, data, drone_type="large_quad")
    base_mass = controller.mass
    initial_quaternion = np.roll(
        Rotation.from_euler("xyz", [0.0, 0.0, yaw[0]]).as_quat(), 1
    )
    data.qpos[0:8] = np.hstack((position[0], initial_quaternion, 0.0))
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
    initial_load = data.xpos[load_body].copy()
    planned_event_index = next(
        index for index, mode in enumerate(control_mode) if "geom_load" in mode
    )
    planned_event_time = planned_event_index * DT
    before_contact_time = planned_event_time - 0.10
    after_contact_time = planned_event_time + 0.30
    # The camera never moves.  Its fixed height is chosen from the planned
    # contact configuration, midway between payload and vehicle, rather than
    # from the much earlier take-off configuration.
    fixed_z = 0.5 * (
        float(position[planned_event_index, 2]) + float(initial_load[2])
    )
    fixed_lookat = np.array([initial_load[0], initial_load[1], fixed_z])
    fixed_camera_position = np.array([
        initial_load[0],
        initial_load[1] + CAMERA_Y_OFFSET_M,
        fixed_z,
    ])

    gl_context = mujoco.GLContext(WIDTH, HEIGHT)
    gl_context.make_current()
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = fixed_lookat
    camera.distance = CAMERA_Y_OFFSET_M
    camera.azimuth = -90.0
    camera.elevation = 0.0
    option = mujoco.MjvOption()
    mujoco.mjv_defaultOption(option)
    option.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = False
    option.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = False
    scene = mujoco.MjvScene(model, maxgeom=10000)
    context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
    viewport = mujoco.MjrRect(0, 0, WIDTH, HEIGHT)
    rgb = np.empty((HEIGHT, WIDTH, 3), dtype=np.uint8)
    depth = np.empty((HEIGHT, WIDTH), dtype=np.float32)

    saved = {}
    first_contact = None
    sim_dt = float(model.opt.timestep)
    control_steps = max(1, int(round(DT / sim_dt)))
    total_steps = int(round((after_contact_time + 0.02) / sim_dt))

    def render(name, event=None):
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
        mujoco.mjr_readPixels(rgb, depth, viewport, context)
        image = np.flipud(rgb).copy()
        path = out / f"{name}.png"
        Image.fromarray(image).save(path)
        saved[name] = {
            "path": str(path.resolve()),
            "time_s": float(data.time),
            "drone_position_world_m": data.xpos[drone_body].tolist(),
            "load_position_world_m": data.xpos[load_body].tolist(),
            "contact": event,
        }

    try:
        for step in range(total_steps):
            if step % control_steps == 0:
                index = min(step // control_steps, len(position) - 1)
                mode = control_mode[index]
                payload_mass = float(mode[-5:]) if "geom_load" in mode else 0.0
                controller.mass = base_mass + payload_mass
                data.ctrl = controller.compute_pos_control(
                    data.qpos[0:3].copy(),
                    data.xquat[drone_body].copy(),
                    data.qvel[0:3].copy(),
                    data.sensordata[0:3].copy(),
                    position[index],
                    target_vel=velocity[index],
                    target_acc=acceleration[index],
                    target_rpy=np.array([0.0, 0.0, yaw[index]]),
                )
            mujoco.mj_step(model, data, 1)

            if "before_contact" not in saved and data.time >= before_contact_time:
                render("01_before_contact")
                saved["before_contact"] = saved.pop("01_before_contact")
            if first_contact is None:
                first_contact = _positive_hook_contact(model, data, mujoco)
                if first_contact is not None:
                    render("02_first_physical_contact", first_contact)
                    saved["first_physical_contact"] = saved.pop(
                        "02_first_physical_contact"
                    )
            if "after_contact" not in saved and data.time >= after_contact_time:
                render("03_after_contact")
                saved["after_contact"] = saved.pop("03_after_contact")
    finally:
        context.free()
        gl_context.free()

    ordered_paths = [
        Path(saved[key]["path"])
        for key in ("before_contact", "first_physical_contact", "after_contact")
    ]
    images = [Image.open(path).convert("RGB") for path in ordered_paths]
    preview_width = 1280
    preview_height = int(round(HEIGHT * preview_width / WIDTH))
    images = [image.resize((preview_width, preview_height)) for image in images]
    comparison = Image.new("RGB", (preview_width, 3 * preview_height), "white")
    for index, image in enumerate(images):
        comparison.paste(image, (0, index * preview_height))
    comparison_path = out / "contact_sequence_comparison.png"
    comparison.save(comparison_path)

    metadata = {
        "camera_is_fixed": True,
        "camera_position_world_m": fixed_camera_position.tolist(),
        "camera_lookat_world_m": fixed_lookat.tolist(),
        "camera_payload_initial_offset_m": (
            fixed_camera_position - initial_load
        ).tolist(),
        "resolution": [WIDTH, HEIGHT],
        "snapshots": saved,
        "comparison_path": str(comparison_path.resolve()),
    }
    with (out / "snapshot_metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, ensure_ascii=False)
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
