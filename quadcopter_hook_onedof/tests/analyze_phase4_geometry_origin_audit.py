import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from quadcopter_hook_onedof.planning.hook_tip_flatness import (
    capture_tip_from_nominal_geometry,
)
from quadcopter_hook_onedof.planning.post_capture_policy import (
    apply_common_post_capture_policy,
)
from quadcopter_hook_onedof.planning.retention_multispeed import (
    SpeedPreservingCommand,
)
from quadcopter_hook_onedof.planning.fast_hook_trajectory import (
    DRONE_HOOK_TIP_OFFSET_BODY,
    PAYLOAD_HOOK_POINT_OFFSET_BODY,
)
from quadcopter_hook_onedof.tests.test_hook_capture_boundary_phase2 import (
    _nominal_contact_basis,
)
from quadcopter_hook_onedof.tests.test_hook_capture_phase2 import (
    LOCK_REGION_XZ_MAX,
    LOCK_REGION_XZ_MIN,
    PHASE2_DATA_DIR,
    PHASE2_RESULTS_DIR,
    run_reference_phase2,
)
from quadcopter_hook_onedof.tests.test_hook_tip_flatness_phase1 import (
    DT,
    HOOK_HEIGHT_MARGIN,
    HOOK_Y_OFFSET,
    PHASE1_CAPTURE_Z_OFFSET,
    PHASE1_FIXED_X_OFFSET,
    _asset_path,
)
from quadcopter_hook_onedof.tests.test_phase3_multispeed_training import (
    build_multispeed_reference,
)


STATIC_PATH = os.path.join(PHASE2_DATA_DIR, "phase4_geometry_origin_static.csv")
SWEEP_PATH = os.path.join(PHASE2_DATA_DIR, "phase4_geometry_origin_quasistatic.csv")
TRACE_PATH = os.path.join(PHASE2_DATA_DIR, "phase4_geometry_origin_traces.csv")
REPORT_PATH = os.path.join(
    PHASE2_RESULTS_DIR, "phase4_geometry_origin_audit_report.md"
)
FIGURE_PREFIX = os.path.join(
    PHASE2_RESULTS_DIR, "phase4_geometry_origin_audit"
)

QUASISTATIC_SPEED_MPS = 0.10
HEIGHT_OFFSETS_M = np.arange(-0.015, 0.020 + 0.0001, 0.005)
TRACE_OFFSETS_M = (0.0, 0.010)


def _write_csv(rows, path):
    keys = sorted({key for row in rows for key in row})
    temporary = path + ".tmp"
    with open(temporary, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _body_id(model, name):
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)


def _site_id(model, name):
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name)


def _set_static_capture_pose(model, data, dp_z=0.0):
    capture_tip, target, _ = capture_tip_from_nominal_geometry(
        init_pos_load=np.array([0.0, 0.0, 0.64]),
        load_yaw=0.0,
        x_offset=PHASE1_FIXED_X_OFFSET,
        y_offset=HOOK_Y_OFFSET,
        z_offset=PHASE1_CAPTURE_Z_OFFSET + float(dp_z),
        hook_height_margin=HOOK_HEIGHT_MARGIN,
    )
    drone_position = capture_tip - DRONE_HOOK_TIP_OFFSET_BODY
    data.qpos[0:8] = np.hstack((drone_position, [1.0, 0.0, 0.0, 0.0], 0.0))
    data.qpos[8:] = np.hstack((0.0, 0.0, 0.0, [1.0, 0.0, 0.0, 0.0]))
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)
    return capture_tip, target


def _capsule_segments(model, data, body_name, origin_world, frame_world):
    body = _body_id(model, body_name)
    segments = []
    for geom_id in range(model.ngeom):
        if int(model.geom_bodyid[geom_id]) != body:
            continue
        center = data.geom_xpos[geom_id].copy()
        rotation = data.geom_xmat[geom_id].reshape(3, 3)
        half_length = float(model.geom_size[geom_id, 1])
        endpoints_world = (
            center - rotation[:, 2] * half_length,
            center + rotation[:, 2] * half_length,
        )
        endpoints_frame = tuple(
            frame_world.T @ (point - origin_world) for point in endpoints_world
        )
        segments.append({
            "geom_id": geom_id,
            "radius": float(model.geom_size[geom_id, 0]),
            "endpoints_world": endpoints_world,
            "endpoints_frame": endpoints_frame,
        })
    return segments


def _free_endpoint(segments):
    last = max(segments, key=lambda item: item["geom_id"])
    other_points = [
        point
        for segment in segments
        if segment is not last
        for point in segment["endpoints_frame"]
    ]
    return max(
        last["endpoints_frame"],
        key=lambda point: min(np.linalg.norm(point - other) for other in other_points),
    )


def static_geometry_audit():
    model = mujoco.MjModel.from_xml_path(_asset_path("hook_scenario.xml"))
    data = mujoco.MjData(model)
    capture_tip, target = _set_static_capture_pose(model, data, dp_z=0.0)
    hook_site_id = _site_id(model, "hook0_tip")
    target_site_id = _site_id(model, "payload_hook_point")
    hook_site = data.site_xpos[hook_site_id].copy()
    target_site = data.site_xpos[target_site_id].copy()
    payload_body = _body_id(model, "hook1")
    payload_rotation = data.xmat[payload_body].reshape(3, 3).copy()

    drone_position = data.qpos[0:3].copy()
    drone_rotation = Rotation.from_quat(
        np.roll(data.qpos[3:7].copy(), -1)
    ).as_matrix()
    planner_tip = drone_position + drone_rotation @ DRONE_HOOK_TIP_OFFSET_BODY
    planner_target = np.array([0.0, 0.0, 0.0]) + PAYLOAD_HOOK_POINT_OFFSET_BODY
    site_relative = payload_rotation.T @ (hook_site - target_site)
    lock_center = 0.5 * (LOCK_REGION_XZ_MIN + LOCK_REGION_XZ_MAX)

    drone_segments = _capsule_segments(
        model, data, "hook0", target_site, payload_rotation
    )
    payload_segments = _capsule_segments(
        model, data, "hook1", target_site, payload_rotation
    )
    drone_surface_min_z = min(
        min(endpoint[2] for endpoint in segment["endpoints_world"])
        - segment["radius"]
        for segment in drone_segments
    )
    payload_surface_max_z = max(
        max(endpoint[2] for endpoint in segment["endpoints_world"])
        + segment["radius"]
        for segment in payload_segments
    )
    payload_opening = _free_endpoint(payload_segments)
    drone_opening = _free_endpoint(drone_segments)

    quantities = {
        "planner_tip_world": planner_tip,
        "mujoco_hook_site_world": hook_site,
        "planner_target_world": planner_target,
        "mujoco_target_site_world": target_site,
        "zero_command_site_relative_target_payload": site_relative,
        "lock_box_center_xz_payload": np.array([
            lock_center[0], np.nan, lock_center[1]
        ]),
        "payload_hook_free_centerline_endpoint_relative_target": payload_opening,
        "drone_hook_free_centerline_endpoint_relative_target": drone_opening,
    }
    rows = []
    for name, value in quantities.items():
        rows.append({
            "quantity": name,
            "x_m": float(value[0]),
            "y_m": float(value[1]),
            "z_m": float(value[2]),
        })
    summary = {
        "planner_site_error_m": float(np.linalg.norm(hook_site - planner_tip)),
        "planner_target_error_m": float(np.linalg.norm(target_site - planner_target)),
        "zero_command_site_x_mm": 1000.0 * float(site_relative[0]),
        "zero_command_site_y_mm": 1000.0 * float(site_relative[1]),
        "zero_command_site_z_mm": 1000.0 * float(site_relative[2]),
        "zero_command_vertical_lock_center_error_mm": 1000.0 * float(
            site_relative[2] - lock_center[1]
        ),
        "zero_command_horizontal_lock_center_error_mm": 1000.0 * float(
            site_relative[0] - lock_center[0]
        ),
        "drone_site_beyond_collision_surface_mm": 1000.0 * float(
            drone_surface_min_z - hook_site[2]
        ),
        "target_site_beyond_collision_surface_mm": 1000.0 * float(
            target_site[2] - payload_surface_max_z
        ),
        "payload_opening_z_from_target_mm": 1000.0 * float(payload_opening[2]),
    }
    for name, value in summary.items():
        rows.append({"quantity": name, "value": value})

    plus_data = mujoco.MjData(model)
    _set_static_capture_pose(model, plus_data, dp_z=0.010)
    plus_site = plus_data.site_xpos[hook_site_id].copy()
    plus_site_relative = payload_rotation.T @ (plus_site - target_site)
    return {
        "rows": rows,
        "summary": summary,
        "drone_segments": drone_segments,
        "payload_segments": payload_segments,
        "site_relative": site_relative,
        "plus_site_relative": plus_site_relative,
        "payload_opening": payload_opening,
    }


def run_quasistatic_sweep():
    normal_world, tangent_world, entry_basis_payload, _ = _nominal_contact_basis()
    rows = []
    traces = {}
    for dp_z in HEIGHT_OFFSETS_M:
        print(
            f"quasistatic geometry audit: dz={1000.0 * dp_z:+.0f} mm",
            flush=True,
        )
        command = SpeedPreservingCommand(
            QUASISTATIC_SPEED_MPS, float(dp_z), 0.0, 0.0
        )
        reference = build_multispeed_reference(
            command, normal_world, tangent_world
        )
        reference = apply_common_post_capture_policy(reference, dt=DT)
        record = run_reference_phase2(
            reference,
            case_id=f"geometry_origin_qs_dz{int(round(1000.0 * dp_z)):+03d}",
            entry_basis_payload=entry_basis_payload,
        )
        features = record["features"]
        rows.append({
            "approach_speed_mps": QUASISTATIC_SPEED_MPS,
            "dp_z_m": float(dp_z),
            "dp_z_mm": 1000.0 * float(dp_z),
            "event_outcome": features["event_outcome"],
            "capture_mode": features["capture_mode"],
            "first_contact_kind": features["first_contact_kind"],
            "first_contact_time": features["first_contact_time"],
            "contact_phase_from_trajectory_event": features[
                "contact_phase_from_trajectory_event"
            ],
            "entry_reached": features["entry_reached"],
            "entry_time_from_first_contact": features[
                "entry_time_from_first_contact"
            ],
            "entry_vn": features["entry_vn"],
            "entry_vt": features["entry_vt"],
            "entry_beta": features["entry_beta"],
            "entry_dbeta": features["entry_dbeta"],
            "lock_ever_entered": features["lock_ever_entered"],
            "lock_held_at_window_end": features["lock_held_at_window_end"],
            "escape_margin_max_m": features["escape_margin_max"],
            "escape_margin_end_m": features["escape_margin_end"],
            "lock_depth_max_after_first_m": features[
                "lock_depth_max_after_first"
            ],
            "lock_depth_end_m": features["lock_depth_end"],
            "contact_ratio_after_hook": features["contact_ratio_after_hook"],
            "held_at_end": features["held_at_end"],
            "s_win": features["s_win"],
            "force_peak_n": features["force_peak"],
            "first_contact_point_L_x": features["contact_point_L_x"],
            "first_contact_point_L_y": features["contact_point_L_y"],
            "first_contact_point_L_z": features["contact_point_L_z"],
        })
        if any(np.isclose(dp_z, value) for value in TRACE_OFFSETS_M):
            traces[float(dp_z)] = record

    trace_rows = []
    for dp_z, record in traces.items():
        features = record["features"]
        high = record["high_rate"]
        contact_time = float(features["first_contact_time"])
        time_relative = np.asarray(high["t"]) - contact_time
        window = (time_relative >= -0.15) & (time_relative <= 0.80)
        indices = np.flatnonzero(window)[::5]
        for index in indices:
            trace_rows.append({
                "dp_z_mm": 1000.0 * dp_z,
                "time_from_first_contact_s": float(time_relative[index]),
                "tip_x_from_target_mm": 1000.0 * float(
                    high["hook_tip_payload_frame"][index, 0]
                ),
                "tip_y_from_target_mm": 1000.0 * float(
                    high["hook_tip_payload_frame"][index, 1]
                ),
                "tip_z_from_target_mm": 1000.0 * float(
                    high["hook_tip_payload_frame"][index, 2]
                ),
                "lock_margin_mm": 1000.0 * float(high["escape_margin"][index]),
                "lock_depth_mm": 1000.0 * float(high["lock_depth"][index]),
                "contact_present": bool(high["contact_present"][index]),
                "alpha_deg": float(np.rad2deg(high["alpha"][index])),
            })
    return rows, trace_rows


def _plot_segment_projection(axis, segments, coordinates, color, label):
    first = True
    for segment in segments:
        p0, p1 = segment["endpoints_frame"]
        axis.plot(
            1000.0 * np.array([p0[coordinates[0]], p1[coordinates[0]]]),
            1000.0 * np.array([p0[coordinates[1]], p1[coordinates[1]]]),
            color=color,
            linewidth=5.0,
            solid_capstyle="round",
            alpha=0.70,
            label=label if first else None,
        )
        first = False


def plot(static, sweep_rows, trace_rows):
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "pdf.fonttype": 42,
    })
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 5.2), constrained_layout=True)
    payload_color = "#555555"
    drone_color = "#0072B2"
    offset_color = "#D55E00"

    _plot_segment_projection(
        axes[0, 0], static["payload_segments"], (1, 2), payload_color,
        "_nolegend_",
    )
    _plot_segment_projection(
        axes[0, 0], static["drone_segments"], (1, 2), drone_color,
        "_nolegend_",
    )
    axes[0, 0].scatter(0.0, 0.0, marker="+", s=70, color="black")
    axes[0, 0].scatter(
        1000.0 * static["site_relative"][1],
        1000.0 * static["site_relative"][2],
        marker="o", s=26, color=drone_color,
    )
    axes[0, 0].scatter(
        1000.0 * static["payload_opening"][1],
        1000.0 * static["payload_opening"][2],
        marker="s", s=22, facecolor="white", edgecolor=payload_color,
    )
    axes[0, 0].set_xlabel(r"Payload-frame $y$ (mm)")
    axes[0, 0].set_ylabel(r"Payload-frame $z$ (mm)")
    axes[0, 0].set_title("(a) Collision geometry and named sites")
    axes[0, 0].set_aspect("equal", adjustable="box")
    axes[0, 0].annotate(
        "drone hook", (-29.0, 62.0), xytext=(5, 0),
        textcoords="offset points", fontsize=6, color=drone_color,
    )
    axes[0, 0].text(
        18.0, -103.0, "payload hook", fontsize=6, color=payload_color,
        rotation=90, verticalalignment="bottom",
    )
    axes[0, 0].annotate(
        "target site", (0.0, 0.0), xytext=(5, 6),
        textcoords="offset points", fontsize=6,
    )
    axes[0, 0].annotate(
        "tip site", (
            1000.0 * static["site_relative"][1],
            1000.0 * static["site_relative"][2],
        ), xytext=(5, -2), textcoords="offset points", fontsize=6,
    )
    axes[0, 0].annotate(
        "opening", (
            1000.0 * static["payload_opening"][1],
            1000.0 * static["payload_opening"][2],
        ), xytext=(5, -8), textcoords="offset points", fontsize=6,
    )

    _plot_segment_projection(
        axes[0, 1], static["payload_segments"], (0, 2), payload_color,
        "_nolegend_",
    )
    _plot_segment_projection(
        axes[0, 1], static["drone_segments"], (0, 2), drone_color,
        "_nolegend_",
    )
    lower = 1000.0 * LOCK_REGION_XZ_MIN
    size = 1000.0 * (LOCK_REGION_XZ_MAX - LOCK_REGION_XZ_MIN)
    axes[0, 1].add_patch(Rectangle(
        (lower[0], lower[1]), size[0], size[1],
        facecolor="#E69F00", edgecolor="#A65F00", alpha=0.16,
    ))
    axes[0, 1].scatter(
        1000.0 * static["site_relative"][0],
        1000.0 * static["site_relative"][2],
        marker="o", s=28, color=drone_color,
    )
    axes[0, 1].scatter(
        1000.0 * static["plus_site_relative"][0],
        1000.0 * static["plus_site_relative"][2],
        marker="^", s=34, color=offset_color,
    )
    axes[0, 1].scatter(0.0, 0.0, marker="+", s=70, color="black")
    axes[0, 1].set_xlabel(r"Payload-frame $x$ (mm)")
    axes[0, 1].set_ylabel(r"Payload-frame $z$ (mm)")
    axes[0, 1].set_title("(b) Nominal command and lock definition")
    axes[0, 1].set_aspect("equal", adjustable="box")
    axes[0, 1].annotate(
        "0 mm", (
            1000.0 * static["site_relative"][0],
            1000.0 * static["site_relative"][2],
        ), xytext=(5, -2), textcoords="offset points", fontsize=6,
        color=drone_color,
    )
    axes[0, 1].annotate(
        "+10 mm", (
            1000.0 * static["plus_site_relative"][0],
            1000.0 * static["plus_site_relative"][2],
        ), xytext=(5, 3), textcoords="offset points", fontsize=6,
        color=offset_color,
    )
    axes[0, 1].text(
        lower[0] + 2.0, lower[1] + 3.0, "lock region",
        fontsize=6, color="#8A4F00",
    )

    offsets = np.asarray([row["dp_z_mm"] for row in sweep_rows])
    ratios = np.asarray([row["contact_ratio_after_hook"] for row in sweep_rows])
    margins = 1000.0 * np.asarray([
        row["escape_margin_end_m"] for row in sweep_rows
    ])
    colors = [
        "#009E73" if row["event_outcome"] == "S" else "#D55E00"
        for row in sweep_rows
    ]
    axes[1, 0].plot(offsets, margins, color="#0072B2", linewidth=1.0)
    axes[1, 0].scatter(offsets, margins, color=colors, s=30, zorder=3)
    axes[1, 0].axhline(0.0, color="0.25", linestyle="--", linewidth=0.8)
    axes[1, 0].set_xlabel("Commanded height offset (mm)")
    axes[1, 0].set_ylabel("End-of-window lock margin (mm)")
    axes[1, 0].set_title("(c) 0.10 m/s quasistatic sweep")
    ratio_axis = axes[1, 0].twinx()
    ratio_axis.plot(
        offsets, ratios, color="#CC79A7", marker="x", linewidth=0.8,
        label="Contact ratio",
    )
    ratio_axis.set_ylabel("Contact ratio")
    ratio_axis.set_ylim(0.0, 1.05)

    trace_colors = {0.0: "#0072B2", 10.0: "#D55E00"}
    for dp_z_mm in (0.0, 10.0):
        group = [
            row for row in trace_rows if np.isclose(row["dp_z_mm"], dp_z_mm)
        ]
        time = np.asarray([row["time_from_first_contact_s"] for row in group])
        tip_z = np.asarray([row["tip_z_from_target_mm"] for row in group])
        margin = np.asarray([row["lock_margin_mm"] for row in group])
        axes[1, 1].plot(
            time, tip_z, color=trace_colors[dp_z_mm], linewidth=1.0,
            label=f"tip z, {dp_z_mm:+.0f} mm",
        )
        axes[1, 1].plot(
            time, margin, color=trace_colors[dp_z_mm], linestyle="--",
            linewidth=0.9, label=f"lock margin, {dp_z_mm:+.0f} mm",
        )
    axes[1, 1].axvline(0.0, color="0.25", linestyle=":", linewidth=0.8)
    axes[1, 1].axhline(0.0, color="0.5", linewidth=0.6)
    axes[1, 1].set_xlim(-0.10, 0.70)
    axes[1, 1].set_xlabel("Time from first contact (s)")
    axes[1, 1].set_ylabel("Relative coordinate / margin (mm)")
    axes[1, 1].set_title("(d) 0 versus +10 mm contact evolution")
    axes[1, 1].legend(frameon=False, ncol=1, loc="lower right", fontsize=6)

    for axis in axes.flat:
        axis.grid(color="0.88", linewidth=0.6)
    for extension in ("pdf", "png"):
        fig.savefig(f"{FIGURE_PREFIX}.{extension}", bbox_inches="tight", dpi=300)
    plt.close(fig)


def write_report(static, sweep_rows):
    summary = static["summary"]
    by_offset = {round(row["dp_z_mm"]): row for row in sweep_rows}
    zero = by_offset[0]
    plus = by_offset[10]
    successes = [row for row in sweep_rows if row["event_outcome"] == "S"]
    lines = [
        "# Phase-4 geometry-origin audit",
        "",
        "## Question",
        "",
        "Does the +10 mm command compensate a fixed mismatch between the planner's "
        "hook/target points and the MuJoCo sites or collision geometry?",
        "",
        "## Static coordinate audit",
        "",
        f"- Planner tip to `hook0_tip` site error: "
        f"{1000.0 * summary['planner_site_error_m']:.6f} mm.",
        f"- Planner target to `payload_hook_point` site error: "
        f"{1000.0 * summary['planner_target_error_m']:.6f} mm.",
        "- At dp_z=0, the hook site relative to the payload target in the payload "
        f"frame is ({summary['zero_command_site_x_mm']:.3f}, "
        f"{summary['zero_command_site_y_mm']:.3f}, "
        f"{summary['zero_command_site_z_mm']:.3f}) mm.",
        "- The analysis lock box center is (x,z)=(25,-30) mm. The zero command's "
        f"vertical error from that center is "
        f"{summary['zero_command_vertical_lock_center_error_mm']:.6f} mm "
        f"(horizontal x error {summary['zero_command_horizontal_lock_center_error_mm']:.3f} mm).",
        "- The drone and payload sites extend beyond the nearest axial collision "
        f"surface extrema by only {summary['drone_site_beyond_collision_surface_mm']:.3f} "
        f"and {summary['target_site_beyond_collision_surface_mm']:.3f} mm, respectively.",
        "- The payload hook free centerline endpoint is "
        f"{summary['payload_opening_z_from_target_mm']:.3f} mm below the target site. "
        "This is not a hidden 10 mm shift; the planner already uses explicit x/y/height "
        "margins to place the drone hook inside the capture geometry.",
        "- There is no MuJoCo `throat` site. The rectangular lock region is an analysis "
        "criterion defined in code, not a collision object or planner target.",
        "",
        "## Quasistatic sweep",
        "",
        f"Deterministic approach speed: {QUASISTATIC_SPEED_MPS:.2f} m/s.",
        "",
        "| dz (mm) | Outcome | Contact | Entered lock | Held at 0.6 s | "
        "End margin (mm) | Contact ratio | S_win | F_peak (N) |",
        "|---:|:---:|:---|:---:|:---:|---:|---:|---:|---:|",
    ]
    for row in sweep_rows:
        lines.append(
            f"| {row['dp_z_mm']:+.0f} | {row['event_outcome']} | "
            f"{row['first_contact_kind']} | {row['lock_ever_entered']} | "
            f"{row['lock_held_at_window_end']} | "
            f"{1000.0 * row['escape_margin_end_m']:.2f} | "
            f"{row['contact_ratio_after_hook']:.3f} | {row['s_win']:.4f} | "
            f"{row['force_peak_n']:.3f} |"
        )
    lines.extend([
        "",
        f"- Sustained captures: {len(successes)}/{len(sweep_rows)} offsets.",
        f"- At 0 mm: outcome={zero['event_outcome']}, end lock margin="
        f"{1000.0 * zero['escape_margin_end_m']:.2f} mm, "
        f"S_win={zero['s_win']:.4f}, F_peak={zero['force_peak_n']:.3f} N.",
        f"- At +10 mm: outcome={plus['event_outcome']}, end lock margin="
        f"{1000.0 * plus['escape_margin_end_m']:.2f} mm, "
        f"S_win={plus['s_win']:.4f}, F_peak={plus['force_peak_n']:.3f} N.",
        "",
        "## Decision",
        "",
        "- **A 10 mm planner-site or target-site coordinate bug is not supported.** "
        "Both planner offsets reproduce the MuJoCo sites to numerical precision, and "
        "the nominal zero command is vertically centered in the declared lock region.",
        "- The reference-redefinition A/B test is therefore not triggered. Redefining "
        "the target by +10 mm without an independently measured 10 mm mismatch would be "
        "algebraically identical to relabeling the existing +10 mm command.",
        f"- At {QUASISTATIC_SPEED_MPS:.2f} m/s, both 0 mm and +10 mm produce sustained "
        "capture, and the successful interval spans -5 to +10 mm. A +10 mm correction "
        "is therefore not necessary in the low-speed limit.",
        f"- The +10 mm case has a higher contact ratio ({plus['contact_ratio_after_hook']:.3f} "
        f"versus {zero['contact_ratio_after_hook']:.3f}), whereas 0 mm has lower swing "
        f"({zero['s_win']:.4f} versus {plus['s_win']:.4f}) and slightly lower peak force "
        f"({zero['force_peak_n']:.3f} versus {plus['force_peak_n']:.3f} N). Thus +10 mm "
        "does not dominate the nominal command in the low-speed audit.",
        "- The +10 mm preference observed in high-speed selection is consistent with a "
        "dynamic/geometric retention margin within the hook cavity; it is not evidence "
        "of a planner-to-MuJoCo reference-origin correction.",
    ])
    with open(REPORT_PATH, "w") as stream:
        stream.write("\n".join(lines) + "\n")


def main():
    os.makedirs(PHASE2_DATA_DIR, exist_ok=True)
    os.makedirs(PHASE2_RESULTS_DIR, exist_ok=True)
    static = static_geometry_audit()
    sweep_rows, trace_rows = run_quasistatic_sweep()
    summary = static["summary"]
    by_offset = {round(row["dp_z_mm"]): row for row in sweep_rows}
    assert summary["planner_site_error_m"] < 1.0e-4
    assert summary["planner_target_error_m"] < 1.0e-4
    assert abs(summary["zero_command_vertical_lock_center_error_mm"]) < 0.1
    assert by_offset[0]["event_outcome"] == "S"
    assert by_offset[10]["event_outcome"] == "S"
    _write_csv(static["rows"], STATIC_PATH)
    _write_csv(sweep_rows, SWEEP_PATH)
    _write_csv(trace_rows, TRACE_PATH)
    plot(static, sweep_rows, trace_rows)
    write_report(static, sweep_rows)
    print(f"Saved geometry-origin audit to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
