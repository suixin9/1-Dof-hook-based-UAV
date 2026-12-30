"""Render the archived obstacle-flight keyframes as a single-column paper figure."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import mujoco
import numpy as np

from run_closed_ring_obstacles import (
    HEIGHT, OBSTACLES, OUTPUT, ROOT, SCENE, WIDTH, Replay, composite_keyframe_stack, object_id, side_camera,
)


CROP_WIDTH, CROP_HEIGHT = 1560, 1000
WIDTH_MM = 88.
EYE = np.array([4.40, 2.65, 1.58])
# Fixed calibration from the accepted closed-ring paper figure, in MuJoCo wxyz order.
CAMERA_QUAT = (0.3830814256784358, 0.29346470845557276, 0.5326354296038219, 0.6952888502787993)
CAMERA_FOVY_DEG = 36.179432986636094


def angular_positions(points, basis):
    view = (points - EYE) @ basis
    if np.any(view[..., 2] <= 0.):
        raise ValueError("The paper camera must face the full trajectory")
    return view[..., :2] / view[..., 2:3]


def use_reference_palette(replay):
    """Use the same lit gray checkerboard as the archived side-view stroboscopic figure."""
    model = replay.model
    floor = model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE
    checkerboard = model.geom_matid == object_id(model, "material", "grid")
    model.geom_group[floor] = 1
    model.geom_group[floor & checkerboard] = 0
    model.vis.headlight.ambient[:] = .26
    model.geom_rgba[model.geom_bodyid != 0, :3] = .12


def render_scene(archive):
    summary = json.loads((archive / "summary.json").read_text())
    scene_path = ROOT / summary.get("scene_path", SCENE.relative_to(ROOT))
    opacity = 1. - summary.get("paper_keyframe_transparency", .30)
    with (archive / "keyframes.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    indices = np.array([int(row["simulation_sample"]) for row in rows])
    first_contact = next(int(row["simulation_sample"]) for row in rows if row["event"] == "first_hook_contact")
    cut = slice(indices[0], indices[-1] + 1)
    with np.load(archive / "rollout.npz") as raw:
        poses = raw["qpos"][indices]
        trajectory = np.vstack((raw["com"][cut], raw["tip"][cut]))
        lift_payload = raw["load_com"][indices[-2:]]
        end_time = float(raw["time"][indices[-1]])

    left, top = (WIDTH - CROP_WIDTH) // 2, (HEIGHT - CROP_HEIGHT) // 2
    crop = (left, top, left + CROP_WIDTH, top + CROP_HEIGHT)
    model = mujoco.MjModel.from_xml_path(str(scene_path))
    replay = Replay(scene_path)
    try:
        camera = side_camera(replay, model)
        use_reference_palette(replay)
        geometry = replay.swept_points(poses).reshape(-1, 3)
        framing_points = np.vstack((geometry, trajectory))
        replay.model.cam_pos[camera.fixedcamid] = EYE
        replay.model.cam_quat[camera.fixedcamid] = CAMERA_QUAT
        replay.model.cam_fovy[camera.fixedcamid] = CAMERA_FOVY_DEG
        replay.set_pose(poses[0])
        basis, half_fov = replay.projection(camera)

        def project(points):
            normalized = angular_positions(points, basis) / half_fov
            return (1. + normalized * [1., -1.]) * [WIDTH / 2, HEIGHT / 2] - [left, top]

        pixels = project(framing_points)
        if np.any(pixels < 0) or np.any(pixels > [CROP_WIDTH, CROP_HEIGHT]):
            raise ValueError("The single-column frame cuts through the original flight envelope")
        if project(lift_payload)[-1, 0] >= project(lift_payload)[-2, 0]:
            raise ValueError("The last keyframe must show the payload to the left of the preceding one")
        show_payload = indices > first_contact
        show_payload[0] = True
        hidden_group = 1
        for name in OBSTACLES:
            replay.model.geom_group[object_id(replay.model, "geom", name)] = hidden_group
        replay.options.geomgroup[hidden_group] = 0
        _, scene = composite_keyframe_stack(replay, camera, poses, show_payload, crop, opacity=opacity)
    finally:
        replay.close()
    pitch = float(np.degrees(np.arcsin(-basis[2, 2])))
    return scene, pitch, end_time


def export(output, scene):
    width_in = WIDTH_MM / 25.4
    figure = plt.figure(figsize=(width_in, width_in * CROP_HEIGHT / CROP_WIDTH), facecolor="white")
    axes = figure.add_axes([0., 0., 1., 1.])
    axes.imshow(scene, interpolation="none")
    axes.set_axis_off()
    figure.savefig(output.with_suffix(".pdf"), dpi=600)
    figure.savefig(output.with_suffix(".png"), dpi=600)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=OUTPUT)
    options = parser.parse_args()
    scene, pitch, end_time = render_scene(options.archive)
    export(options.archive / "keyframes_single_column", scene)
    print(f"Paper side view: {pitch:.2f} degrees down, final lift frame at {end_time:.4f} s")


if __name__ == "__main__":
    main()
