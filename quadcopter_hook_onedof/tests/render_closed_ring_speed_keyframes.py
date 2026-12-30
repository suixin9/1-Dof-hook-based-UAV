"""Compare nominal 1 m HT-PVA trials at matched first-contact hook-tip speeds."""

import argparse
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation

from export_paper_final_grasping import trial_metrics, write_rows
from run_closed_ring_cruise_trials import (
    AFTER_PLANE, CONTROL_DT, LIFT_DX, LIFT_DZ, LIFT_TIME, RAMP, RING, ROOT, STEP,
    append_lift, initialize, reference_grid, reference_screen, straight_motion,
)
from run_g3_disturbed_grasping import first_contact_details
from run_hook_aperture_validation import contacts
from run_paper_final_grasping import simulate
from quadcopter_hook_onedof.paper_raw_figures.render_animations import Replay, local_geometry_corners
from quadcopter_hook_onedof.planning.phase1_geometry import object_id
from quadcopter_hook_onedof.planning.phase22_approx import reconstruct_approx
from quadcopter_hook_onedof.planning.phase23_boundary import com_higher_derivatives


OUTPUT = ROOT / "tests/results/g3_closed_ring_speed_keyframes_20261213"
OUTPUT_123 = ROOT / "tests/results/g3_closed_ring_speed_keyframes_123_20261215"
RAMP_SECONDS = .95
CASES = ((1., 1.050, "#1873ad"), (1.5, 1.499, "#087f68"), (2., 1.839, "#c05b20"))
CASES_123 = ((1., 1.050, "#1873ad"), (2., 1.839, "#087f68"), (3., 2.6087, "#c05b20"))
FONT_DIR = Path("/usr/share/fonts/opentype/noto")


def approach(geometry, origin, times, speed, gravity, mass):
    # Rescale the same degree-seven Bernstein velocity ramp for all three trials.
    scale = RAMP / RAMP_SECONDS
    tip = straight_motion(times * scale, speed / scale)
    tip *= (scale ** np.arange(len(tip)))[:, None, None]
    tip[0] += origin
    plan = reconstruct_approx(geometry, times, tip[:5], gravity, mass)
    com = com_higher_derivatives(geometry, tip, gravity)
    for order, term in enumerate(("pos", "vel", "acc")):
        np.testing.assert_allclose(plan[f"com_{term}"], com[order], atol=1e-11, rtol=0)
    plan.update(com_jerk=com[3], com_snap=com[4])
    return plan


def run_cases(cases=CASES):
    model, geometry, target, initial, nominal = initialize(1.)
    drone = object_id(model, "body", "drone")
    mass, gravity = model.body_mass[drone], -model.opt.gravity[2]
    baseline = contacts()
    rows, poses = [], []
    for desired, reference, _ in cases:
        scale = RAMP / RAMP_SECONDS

        def remaining_distance(time):
            return 1. - straight_motion(np.array([time * scale]), reference / scale)[0, 0, 0]

        # At higher ramp speeds the target plane can be reached before cruise.
        plane = brentq(remaining_distance, 0., RAMP_SECONDS + 1. / reference)
        lift = CONTROL_DT * np.ceil((plane + AFTER_PLANE) / CONTROL_DT - 1e-10)
        sampled, dense = (
            approach(geometry, initial.tip[0], reference_grid(lift, dt), reference, gravity, mass)
            for dt in (CONTROL_DT, STEP)
        )
        np.testing.assert_allclose(approach(geometry, initial.tip[0], np.array([0., plane]),
                                           reference, gravity, mass)["tip_pos"][-1],
                                   target.center, atol=1e-11, rtol=0)
        commands = append_lift(sampled, CONTROL_DT, LIFT_TIME, LIFT_DX, LIFT_DZ)
        screen = reference_screen(model, dense, sampled, commands, {})
        if not screen["feasible"]:
            raise ValueError(screen["reason"])
        raw = simulate(model, geometry, nominal, commands, None, baseline, None, record_all_contacts=True)
        metrics = trial_metrics(raw, 0, "ht", "")
        if not metrics["success"] or metrics["warning_count"]:
            raise RuntimeError(f"{desired:g} m/s: {metrics['failure_flags'] or 'MuJoCo warning'}")
        np.testing.assert_allclose(metrics["first_contact_tip_vx_mps"], desired, atol=.001, rtol=0)
        index, hit = first_contact_details(raw, metrics["first_hook_contact_s"])
        if hit is None or raw["contact_force_local"][hit, 0] <= 0.:
            raise ValueError("The selected keyframe must contain a positive hook contact force")
        event_force = raw["contact_force_local"][hit, 0]
        pose = raw["qpos"][index]
        roll, pitch, yaw = Rotation.from_quat(np.roll(pose[3:7], -1)).as_euler("xyz", degrees=True)
        distance = target.normal @ (raw["target_center"][0] - raw["tip"][0])
        np.testing.assert_allclose(distance, 1., atol=1e-12, rtol=0)
        rows.append({
            "approach_distance_m": distance, "target_tip_vx_mps": desired, "reference_tip_vx_mps": reference,
            "reference_target_plane_s": plane, "reference_lift_start_s": lift,
            "first_contact_time_s": metrics["first_hook_contact_s"], "first_contact_sample": index,
            "first_contact_tip_vx_mps": metrics["first_contact_tip_vx_mps"],
            "first_contact_com_vx_mps": metrics["first_contact_com_vx_mps"],
            "body_pitch_deg_nose_down_positive": pitch, "body_roll_deg": roll, "body_yaw_deg": yaw,
            "rod_beta_deg": np.degrees(raw["beta"][index]), "contact_normal_force_N": event_force,
            "reference_peak_pitch_torque_Nm": screen["peak_approach_pitch_torque_Nm"],
            "actual_peak_pitch_torque_Nm": np.max(np.abs(raw["control"][:, 2])),
            "sustained_lift_1mm_s": metrics["approach_grasp_s"], "sustained_lift_100mm_s": metrics["total_s"],
            "success": metrics["success"],
        })
        poses.append(pose.copy())
    return rows, np.stack(poses)


def snapshot(replay, pose, camera):
    """Recover silhouette coverage from matched white- and black-background renders."""
    white = replay.raster(pose, camera).astype(np.float32)
    replay.scene.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = 0
    mujoco.mjr_render(replay.rect, replay.scene, replay.context_mjr)
    mujoco.mjr_readPixels(replay.pixels, None, replay.rect, replay.context_mjr)
    black = replay.pixels[::-1].astype(np.float32)
    alpha = np.clip(1. - np.mean(white - black, axis=2, keepdims=True) / 255., 0., 1.)
    color = np.divide(black, alpha, out=np.zeros_like(black), where=alpha > 0.)
    pixels = np.concatenate((np.clip(color, 0, 255), alpha * 255), axis=2)
    return Image.fromarray(np.rint(pixels).astype(np.uint8))


def overlay(layers):
    result = Image.new("RGBA", layers[0].size)
    for layer in layers:
        translucent = layer.copy()
        translucent.putalpha(layer.getchannel("A").point(lambda value: round(.5 * value)))
        result.alpha_composite(translucent)
    return result.crop(result.getbbox())


def frames(output, poses, cases=CASES):
    replay = Replay(RING)
    model = replay.model
    drone = object_id(model, "body", "drone")
    rotorcraft = np.isin(model.geom_bodyid, [drone, object_id(model, "body", "rod"),
                                            object_id(model, "body", "hook0")])
    mesh = object_id(model, "geom", "drone")
    try:
        world_camera = replay.fixed_camera(replay.swept_points(poses), 90., 0.)
        aligned = poses.copy()
        aligned[:, :3] = [0., 0., 1.]
        corners = local_geometry_corners(model)[mesh]
        body_points = []
        for pose in aligned:
            replay.set_pose(pose)
            body_points.append(replay.data.geom_xpos[mesh] + corners @ replay.data.geom_xmat[mesh].reshape(3, 3).T)
        body_camera = replay.fixed_camera(np.stack(body_points), 90., 0.)
        model.geom_group[model.geom_bodyid == 0] = 1
        model.geom_group[mesh] = 2
        replay.options.geomgroup[1] = 0
        model.geom_rgba[~rotorcraft, :3] = [.23, .27, .32]
        scene_layers, body_layers = [], []
        for (speed, _, color), pose, centered in zip(cases, poses, aligned):
            model.geom_rgba[rotorcraft, :3] = [int(color[i:i+2], 16) / 255. for i in (1, 3, 5)]
            replay.options.geomgroup[0] = 1
            layer = snapshot(replay, pose, world_camera)
            layer.save(output / f"contact_{speed:.1f}mps.png")
            scene_layers.append(layer)
            replay.options.geomgroup[0] = 0
            body_layers.append(snapshot(replay, centered, body_camera))
        return overlay(scene_layers), overlay(body_layers)
    finally:
        replay.close()


def figure(output, scene, detail, rows, font_dir, cases=CASES):
    regular = font_dir / "NotoSansCJK-Regular.ttc"
    bold = font_dir / "NotoSansCJK-Bold.ttc"
    image = Image.new("RGB", (1540, 830), "#f3f6fa")
    draw = ImageDraw.Draw(image)

    def label(xy, value, size, *, fill="#17283b", strong=False, anchor="lt"):
        font = ImageFont.truetype(str(bold if strong else regular), size, index=2)
        draw.text(xy, value, font=font, fill=fill, anchor=anchor)

    label((46, 28), "1 m 直线接近｜三种速度的挂接姿态", 42, strong=True)
    label((48, 91), "以钩与环首次受力接触取帧 · 每帧 50% 不透明度 · 三档均完成起吊", 24, fill="#405466")
    for x, (speed, _, color), row in zip((48, 544, 1038), cases, rows):
        draw.rounded_rectangle((x, 137, x + 452, 202), radius=12, fill="white")
        draw.rounded_rectangle((x + 15, 154, x + 24, 185), radius=4, fill=color)
        label((x + 39, 154), f"{speed:.1f} m/s", 30, fill=color, strong=True)
        pitch = row["body_pitch_deg_nose_down_positive"]
        label((x + 429, 157), f"{'低头' if pitch > 0 else '抬头'} {abs(pitch):.1f}°", 26, anchor="rt")

    for x in (48, 804):
        draw.rounded_rectangle((x, 224, x + 688, 770), radius=14, fill="white", outline="#dbe4ee", width=2)
    label((76, 248), "固定侧视叠图", 27, strong=True)
    label((832, 248), "质心对齐后放大机身", 27, strong=True)
    label((76, 289), "保留无人机与载荷的实际相对位置", 21, fill="#405466")
    label((832, 289), "同一方向观察三帧俯仰", 21, fill="#405466")
    scene.thumbnail((615, 407), Image.Resampling.LANCZOS)
    detail.thumbnail((602, 305), Image.Resampling.LANCZOS)
    image.paste(scene, (392 - scene.width // 2, 524 - scene.height // 2), scene)
    image.paste(detail, (1148 - detail.width // 2, 477 - detail.height // 2), detail)

    # Add a level line and forward body axes at the measured pitch angles.
    cx, cy = 1148, 689
    for x in range(946, 1348, 15):
        draw.line((x, cy, x + 8, cy), fill="#a7b6c5", width=2)
    for (_, _, color), row in zip(cases, rows):
        theta = np.deg2rad(row["body_pitch_deg_nose_down_positive"])
        dx, dy = 176 * np.cos(theta), 176 * np.sin(theta)
        draw.line((cx - dx, cy - dy, cx + dx, cy + dy), fill=color, width=3)
    draw.ellipse((cx - 4, cy - 4, cx + 4, cy + 4), fill="#17283b")
    label((968, 735), "虚线为水平 · 实线为机身纵轴", 20, fill="#405466")
    label((649, 720), "前进 →", 22, fill="#405466", anchor="rt")
    label((48, 792), "速度为首触时钩尖的实际前向速度（按 0.001 m/s 校准）", 21, fill="#405466")
    image.save(output / "contact_overlay_50pct.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--speed-set", choices=("1-1.5-2", "1-2-3"), default="1-1.5-2")
    parser.add_argument("--font-dir", type=Path, default=FONT_DIR)
    args = parser.parse_args()
    cases, default_output = (CASES_123, OUTPUT_123) if args.speed_set == "1-2-3" else (CASES, OUTPUT)
    output = args.output or default_output
    rows, poses = run_cases(cases)
    output.mkdir(parents=True, exist_ok=True)
    write_rows(output / "first_contact.csv", rows)
    np.savez_compressed(output / "first_contact_poses.npz", qpos=poses,
                        target_speeds_mps=[case[0] for case in cases])
    scene, detail = frames(output, poses, cases)
    figure(output, scene, detail, rows, args.font_dir, cases)


if __name__ == "__main__":
    main()
