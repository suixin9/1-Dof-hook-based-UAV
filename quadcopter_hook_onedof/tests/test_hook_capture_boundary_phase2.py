import argparse
import csv
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from quadcopter_hook_onedof.planning.hook_tip_flatness import (
    construct_cable_equivalent_hook_tip_reference,
)
from quadcopter_hook_onedof.tests.test_hook_capture_phase2 import (
    CAPTURE_EVOLUTION_WINDOW_S,
    LOCK_REGION_XZ_MAX,
    LOCK_REGION_XZ_MIN,
    PHASE2_DATA_DIR,
    PHASE2_OUTCOME_LABELS,
    PHASE2_RESULTS_DIR,
    PRECONTACT_SECTION_NORMAL_COORDINATE_M,
    _count_true_to_false_transitions,
    _entry_velocity_components,
    _escape_margin_from_payload_frame,
    print_phase2_summary,
    run_reference_phase2,
)
from quadcopter_hook_onedof.tests.test_hook_tip_flatness_phase1 import (
    BASELINE_APPROACH_DISTANCE,
    BASELINE_HOOK_SPEED,
    CRUISE_EXTRA_S,
    CRUISE_SPEED,
    DT,
    HOOK_HEIGHT_MARGIN,
    HOOK_Y_OFFSET,
    LIFT_HEIGHT,
    LOAD_MASS,
    PHASE1_CAPTURE_Z_OFFSET,
    PHASE1_FIXED_X_OFFSET,
    ROBUSTNESS_SEED,
    _build_phase1_references,
    _make_initial_perturbation,
)


BOUNDARY_DP_Z_GRID = np.linspace(-0.008, 0.008, 5)
BOUNDARY_VN_GRID = np.linspace(0.6, 1.6, 6)
BOUNDARY_VT_GRID = np.linspace(-0.3, 0.3, 5)

# Focused second-round design: a local window around the coarse successful band,
# with repeated common perturbations at every command point.
LOCAL_DP_Z_GRID = np.array([-0.010, 0.0, 0.010])
LOCAL_VN_GRID = np.array([0.5, 0.7, 0.9, 1.1])
LOCAL_VT_GRID = np.array([0.05, 0.10, 0.15, 0.20, 0.25])
LOCAL_REPEAT_COUNT = 5
ROBUST_NOMINAL_DP_Z = 0.0
ROBUST_NOMINAL_VN = 0.7
ROBUST_NOMINAL_VT = 0.15

# Contact normals from individual capsules are not a stable cross-sample basis.
# This payload-frame basis is the nominal entry branch used by the original
# coarse sweep; it rotates with the payload but does not jump between capsules.
ENTRY_NORMAL_PAYLOAD = np.array([0.10962058, 0.82971961, -0.54731043])
ENTRY_TANGENT_PAYLOAD = np.array([-0.98052603, 0.0, -0.19638915])

CAPTURE_MODE_LABELS = {
    "sustained_locked": "sustained locked",
    "entered_then_escape": "entered then escaped",
    "graze_no_lock": "contact without lock entry",
    "sustained_outside_lock_region": "sustained outside model",
    "no_contact": "no contact",
}
CAPTURE_MODE_STYLES = {
    "sustained_locked": ("o", "tab:green"),
    "entered_then_escape": ("^", "tab:orange"),
    "graze_no_lock": ("x", "tab:red"),
    "sustained_outside_lock_region": ("s", "tab:purple"),
    "no_contact": ("x", "black"),
}

XI_SIGMA_PREFIX = "phase2_xi_sigma_coarse"
XI_SIGMA_LOCAL_PREFIX = "phase2_xi_sigma_local_repeat"


def _method_name(label):
    return label.split(" ", 1)[1] if " " in label else label


def _write_feature_csv(rows, path):
    scalar_rows = []
    for row in rows:
        scalar_rows.append({k: v for k, v in row.items() if np.isscalar(v) or isinstance(v, str)})
    keys = sorted({key for row in scalar_rows for key in row.keys()})
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(scalar_rows)


def _nominal_contact_basis():
    reference = _build_phase1_references(target_speed=BASELINE_HOOK_SPEED)[2]
    record = run_reference_phase2(reference, case_id="boundary_basis_nominal")
    snapshot = record["first_pre_snapshot"]
    if snapshot is None:
        raise RuntimeError("Nominal hook-tip reference did not contact; cannot build entry basis.")
    normal_payload = ENTRY_NORMAL_PAYLOAD / np.linalg.norm(ENTRY_NORMAL_PAYLOAD)
    tangent_payload = ENTRY_TANGENT_PAYLOAD - np.dot(ENTRY_TANGENT_PAYLOAD, normal_payload) * normal_payload
    tangent_payload /= np.linalg.norm(tangent_payload)
    entry_basis_payload = (normal_payload, tangent_payload)
    normal_world = snapshot["R_payload_hook"] @ normal_payload
    tangent_world = snapshot["R_payload_hook"] @ tangent_payload
    return normal_world, tangent_world, entry_basis_payload, record


def _build_boundary_reference(dp_z, vn_cmd, vt_cmd, normal_world, tangent_world):
    init_pos_load = np.array([0.0, 0.0, 0.64])
    init_yaw_load = 0.0
    target_pos_load = np.array([9.0, 0.0, 0.66])
    capture_velocity = float(vn_cmd) * normal_world + float(vt_cmd) * tangent_world

    pos, vel, acc, yaw, ctrl_type, durations, debug = construct_cable_equivalent_hook_tip_reference(
        init_pos_load=init_pos_load,
        load_yaw=init_yaw_load,
        load_mass=LOAD_MASS,
        target_speed=BASELINE_HOOK_SPEED,
        cruise_speed=CRUISE_SPEED,
        dt=DT,
        approach_distance=BASELINE_APPROACH_DISTANCE,
        capture_x_offset=PHASE1_FIXED_X_OFFSET,
        capture_y_offset=HOOK_Y_OFFSET,
        capture_z_offset=PHASE1_CAPTURE_Z_OFFSET + float(dp_z),
        hook_height_margin=HOOK_HEIGHT_MARGIN,
        capture_velocity=capture_velocity,
        capture_acceleration=np.zeros(3),
        lift_height=LIFT_HEIGHT,
        cruise_extra_s=CRUISE_EXTRA_S,
        terminal_mode="position_velocity_acceleration",
        travel_axis="x",
    )
    return {
        "label": "boundary dpz={:+.1f}mm vn={:.2f} vt={:+.2f}".format(
            1000.0 * float(dp_z), float(vn_cmd), float(vt_cmd)
        ),
        "variant": {
            "kind": "capture_boundary",
            "speed": float(np.linalg.norm(capture_velocity)),
            "dp_z_cmd": float(dp_z),
            "vn_cmd": float(vn_cmd),
            "vt_cmd": float(vt_cmd),
            "capture_z_offset": PHASE1_CAPTURE_Z_OFFSET + float(dp_z),
            "terminal_mode": "position_velocity_acceleration",
        },
        "pos_ref": pos,
        "vel_ref": vel,
        "acc_ref": acc,
        "yaw_ref": yaw,
        "ctrl_type": ctrl_type,
        "durations": durations,
        "hook_pos_ref": debug["hook_pos_ref"],
        "hook_vel_ref": debug["hook_vel_ref"],
        "hook_acc_ref": debug["hook_acc_ref"],
        "flatness_debug": debug,
        "init_pos_load": init_pos_load,
        "init_yaw_load": init_yaw_load,
        "target_pos_load": target_pos_load,
    }


def build_boundary_cases(normal_world, tangent_world,
                         dp_z_grid=BOUNDARY_DP_Z_GRID,
                         vn_grid=BOUNDARY_VN_GRID,
                         vt_grid=BOUNDARY_VT_GRID):
    cases = []
    for dp_z in dp_z_grid:
        for vn_cmd in vn_grid:
            for vt_cmd in vt_grid:
                case_id = "boundary_dz{:+05.1f}_vn{:.2f}_vt{:+.2f}".format(
                    1000.0 * float(dp_z), float(vn_cmd), float(vt_cmd)
                )
                reference = _build_boundary_reference(dp_z, vn_cmd, vt_cmd, normal_world, tangent_world)
                cases.append((case_id, reference))
    return cases


def _success_value(row):
    return 1.0 if row["outcome"] == "sustained_capture" else 0.0


def _grid_mean(rows, x_key, y_key, x_values, y_values, value_fn):
    grid = np.full((len(y_values), len(x_values)), np.nan)
    for iy, y in enumerate(y_values):
        for ix, x in enumerate(x_values):
            cell = [
                row for row in rows
                if np.isclose(row[x_key], x) and np.isclose(row[y_key], y)
            ]
            if cell:
                grid[iy, ix] = float(np.mean([value_fn(row) for row in cell]))
    return grid


def _grid_edges(values):
    values = np.asarray(values, dtype=float)
    if len(values) == 1:
        return np.array([values[0] - 0.5, values[0] + 0.5])
    mid = 0.5 * (values[:-1] + values[1:])
    return np.hstack((values[0] - (mid[0] - values[0]), mid, values[-1] + (values[-1] - mid[-1])))


def _add_probability_contours(ax, x_values, y_values, grid):
    finite = grid[np.isfinite(grid)]
    if finite.size == 0:
        return
    levels = [level for level in (0.5, 0.8) if np.min(finite) < level < np.max(finite)]
    if not levels:
        return
    contours = ax.contour(x_values, y_values, grid, levels=levels, colors="k", linewidths=0.8)
    ax.clabel(contours, inline=True, fontsize=7, fmt="%.1f")


def plot_success_heatmaps(rows, dp_z_grid, vn_grid, vt_grid, prefix, repeated):
    os.makedirs(PHASE2_RESULTS_DIR, exist_ok=True)
    x_mm = 1000.0 * np.asarray(dp_z_grid)
    x_edges_mm = 1000.0 * _grid_edges(dp_z_grid)
    vn_edges = _grid_edges(vn_grid)
    vt_edges = _grid_edges(vt_grid)
    value_label = "capture probability" if repeated else "empirical capture indicator"

    fig, axes = plt.subplots(
        1, len(vt_grid), figsize=(3.45 * len(vt_grid), 4.2), sharey=True, constrained_layout=True
    )
    axes = np.atleast_1d(axes)
    for ax, vt_cmd in zip(axes, vt_grid):
        slice_rows = [row for row in rows if np.isclose(row["vt_cmd"], vt_cmd)]
        grid = _grid_mean(slice_rows, "dp_z_cmd", "vn_cmd", dp_z_grid, vn_grid, _success_value)
        im = ax.imshow(
            grid,
            origin="lower",
            aspect="auto",
            cmap="RdYlGn",
            vmin=0.0,
            vmax=1.0,
            extent=[x_edges_mm[0], x_edges_mm[-1], vn_edges[0], vn_edges[-1]],
        )
        if repeated:
            _add_probability_contours(ax, x_mm, vn_grid, grid)
            for iy, y in enumerate(vn_grid):
                for ix, x in enumerate(x_mm):
                    if np.isfinite(grid[iy, ix]):
                        ax.text(x, y, f"{grid[iy, ix]:.1f}", ha="center", va="center", fontsize=7)
        if np.isclose(vt_cmd, ROBUST_NOMINAL_VT):
            ax.scatter(
                [1000.0 * ROBUST_NOMINAL_DP_Z],
                [ROBUST_NOMINAL_VN],
                marker="*", s=85, c="dodgerblue", edgecolors="k", linewidths=0.5,
            )
        ax.set_title(r"$v_t^d={:+.2f}$ m/s".format(float(vt_cmd)))
        ax.set_xlabel(r"$\Delta p_z^d$ (mm)")
    axes[0].set_ylabel(r"$v_n^d$ (m/s)")
    fig.colorbar(im, ax=axes.ravel().tolist(), label=value_label)
    fig.suptitle("Focused capture map" if repeated else "Coarse command-space capture map", y=1.06)
    fig.savefig(
        os.path.join(PHASE2_RESULTS_DIR, f"{prefix}_pz_vn_success_slices.png"),
        dpi=170,
        bbox_inches="tight",
    )

    grid_v = _grid_mean(rows, "vn_cmd", "vt_cmd", vn_grid, vt_grid, _success_value)
    fig2, ax2 = plt.subplots(figsize=(7.2, 4.8))
    im2 = ax2.imshow(
        grid_v,
        origin="lower",
        aspect="auto",
        cmap="RdYlGn",
        vmin=0.0,
        vmax=1.0,
        extent=[vn_edges[0], vn_edges[-1], vt_edges[0], vt_edges[-1]],
    )
    if repeated:
        _add_probability_contours(ax2, vn_grid, vt_grid, grid_v)
    ax2.scatter(
        [ROBUST_NOMINAL_VN], [ROBUST_NOMINAL_VT],
        marker="*", s=90, c="dodgerblue", edgecolors="k", linewidths=0.5,
    )
    ax2.set_xlabel(r"$v_n^d$ (m/s)")
    ax2.set_ylabel(r"$v_t^d$ (m/s)")
    ax2.set_title("Velocity capture probability" if repeated else "Velocity empirical capture fraction")
    fig2.colorbar(im2, ax=ax2, label=value_label + " over $p_z$ slices")
    fig2.tight_layout()
    fig2.savefig(
        os.path.join(PHASE2_RESULTS_DIR, f"{prefix}_vn_vt_success.png"),
        dpi=170,
        bbox_inches="tight",
    )


def _annotate_record(record, entry_basis_payload):
    features = record["features"]
    snapshot = record.get("first_pre_snapshot")
    if snapshot is None:
        snapshot = record.get("first_post_snapshot")
    if snapshot is not None:
        vn_entry, vt_entry, normal_world, tangent_world = _entry_velocity_components(
            snapshot, entry_basis_payload
        )
        features.update({
            "vn_entry": vn_entry,
            "vt_entry": vt_entry,
            "entry_normal_x": float(normal_world[0]),
            "entry_normal_y": float(normal_world[1]),
            "entry_normal_z": float(normal_world[2]),
            "entry_tangent_x": float(tangent_world[0]),
            "entry_tangent_y": float(tangent_world[1]),
            "entry_tangent_z": float(tangent_world[2]),
        })

    high = record["high_rate"]
    margins = np.asarray([
        _escape_margin_from_payload_frame(point)
        for point in high["hook_tip_payload_frame"]
    ])
    high["escape_margin"] = margins
    first_contact_time = float(features.get("first_contact_time", np.nan))
    capture_start = first_contact_time if np.isfinite(first_contact_time) else float(features["hook_time"])
    mask = (high["t"] >= capture_start) & (
        high["t"] <= capture_start + CAPTURE_EVOLUTION_WINDOW_S
    )
    margin_window = margins[mask]
    time_window = high["t"][mask]
    if margin_window.size:
        inside = margin_window > 0.0
        ever = bool(np.any(inside))
        end = bool(inside[-1])
        entry_idx = int(np.argmax(inside)) if ever else -1
        time_to_lock = float(time_window[entry_idx] - capture_start) if ever else np.nan
        margin_max = float(np.max(margin_window))
        margin_end = float(margin_window[-1])
        escape_count = _count_true_to_false_transitions(inside)
    else:
        ever = False
        end = False
        time_to_lock = np.nan
        margin_max = np.nan
        margin_end = np.nan
        escape_count = 0

    if not np.isfinite(first_contact_time):
        capture_mode = "no_contact"
    elif features["outcome"] == "sustained_capture" and end:
        capture_mode = "sustained_locked"
    elif ever:
        capture_mode = "entered_then_escape"
    elif features["outcome"] == "sustained_capture":
        capture_mode = "sustained_outside_lock_region"
    else:
        capture_mode = "graze_no_lock"
    pair = features.get("contact_pair", "")
    first_kind = "hook_hook" if "hook1:" in pair else ("hook_load" if "load1:" in pair else "")
    features.update({
        "capture_mode": capture_mode,
        "first_contact_kind": first_kind,
        "lock_region_x_min": float(LOCK_REGION_XZ_MIN[0]),
        "lock_region_x_max": float(LOCK_REGION_XZ_MAX[0]),
        "lock_region_z_min": float(LOCK_REGION_XZ_MIN[1]),
        "lock_region_z_max": float(LOCK_REGION_XZ_MAX[1]),
        "capture_evolution_window": CAPTURE_EVOLUTION_WINDOW_S,
        "escape_margin_pre": _escape_margin_from_payload_frame(snapshot["hook_tip_payload_frame"]),
        "escape_margin_max": margin_max,
        "escape_margin_end": margin_end,
        "lock_ever_entered": ever,
        "lock_held_at_window_end": end,
        "time_to_lock": time_to_lock,
        "escape_count": escape_count,
    })
    return record


def plot_actual_state_maps(rows, prefix):
    panels = [
        ("vn_entry", "vt_entry", r"$v_n^-$ (m/s)", r"$v_t^-$ (m/s)"),
        ("L_pH_z", "vn_entry", r"$^L p_{H,z}^-$ (m)", r"$v_n^-$ (m/s)"),
        ("vt_entry", "dalpha_pre", r"$v_t^-$ (m/s)", r"$\dot\alpha^-$ (rad/s)"),
        ("vt_entry", "alpha_pre", r"$v_t^-$ (m/s)", r"$\alpha^-$ (rad)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.0))
    present_modes = []
    for ax, (x_key, y_key, x_label, y_label) in zip(axes.ravel(), panels):
        for mode, (marker, color) in CAPTURE_MODE_STYLES.items():
            group = [
                row for row in rows
                if row.get("capture_mode") == mode
                and np.isfinite(row.get(x_key, np.nan))
                and np.isfinite(row.get(y_key, np.nan))
            ]
            if not group:
                continue
            if mode not in present_modes:
                present_modes.append(mode)
            ax.scatter(
                [row[x_key] for row in group],
                [row[y_key] for row in group],
                marker=marker,
                c=color,
                s=38,
                alpha=0.78,
                linewidths=0.5,
                edgecolors="k" if marker not in ("x", "+") else None,
                label=CAPTURE_MODE_LABELS[mode],
            )
        ax.axhline(0.0, color="k", linewidth=0.6, alpha=0.25)
        ax.axvline(0.0, color="k", linewidth=0.6, alpha=0.25)
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        ax.grid(True, alpha=0.3)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle("Measured pre-contact dynamic capture states", y=0.995)
    if handles:
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.965),
            ncol=min(4, len(handles)),
            fontsize=8,
        )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.91])
    fig.savefig(os.path.join(PHASE2_RESULTS_DIR, f"{prefix}_actual_state_maps.png"), dpi=170)


def plot_command_tracking(rows, prefix):
    panels = [
        ("dp_z_cmd", "L_pH_z", r"$\Delta p_z^d$ (m)", r"$^L p_{H,z}^-$ (m)"),
        ("vn_cmd", "vn_entry", r"$v_n^d$ (m/s)", r"$v_n^-$ (m/s)"),
        ("vt_cmd", "vt_entry", r"$v_t^d$ (m/s)", r"$v_t^-$ (m/s)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.8))
    for ax, (x_key, y_key, x_label, y_label) in zip(axes, panels):
        for mode, (marker, color) in CAPTURE_MODE_STYLES.items():
            group = [row for row in rows if row.get("capture_mode") == mode]
            if not group:
                continue
            ax.scatter(
                [row[x_key] for row in group], [row[y_key] for row in group],
                marker=marker, c=color, s=28, alpha=0.7,
            )
        x = np.asarray([row[x_key] for row in rows], dtype=float)
        y = np.asarray([row[y_key] for row in rows], dtype=float)
        finite = np.isfinite(x) & np.isfinite(y)
        corr = np.corrcoef(x[finite], y[finite])[0, 1] if np.count_nonzero(finite) > 1 else np.nan
        ax.set_title(r"$\rho={:.2f}$".format(corr))
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        ax.grid(True, alpha=0.3)
    fig.suptitle("Command-to-contact-state transport")
    fig.tight_layout()
    fig.savefig(os.path.join(PHASE2_RESULTS_DIR, f"{prefix}_command_tracking.png"), dpi=170)


def plot_xi_sigma_scatter(rows, prefix=XI_SIGMA_PREFIX):
    """Plot pairwise projections of the realized state at section Sigma."""
    os.makedirs(PHASE2_RESULTS_DIR, exist_ok=True)
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8,
        "axes.labelsize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.linewidth": 0.7,
    })
    outcome_styles = {
        "sustained_capture": ("o", "#0072B2"),
        "transient_escape": ("^", "#D55E00"),
        "no_contact": ("x", "#555555"),
    }
    panels = (
        ("xi_sigma_vn", "xi_sigma_vt", r"$v_{n,\Sigma}$ (m/s)", r"$v_{t,\Sigma}$ (m/s)"),
        ("xi_sigma_dp_z", "xi_sigma_vn", r"$\Delta p_{z,\Sigma}$ (mm)", r"$v_{n,\Sigma}$ (m/s)"),
        ("xi_sigma_dp_z", "xi_sigma_vt", r"$\Delta p_{z,\Sigma}$ (mm)", r"$v_{t,\Sigma}$ (m/s)"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.35), constrained_layout=True)
    for panel_idx, (ax, (x_key, y_key, x_label, y_label)) in enumerate(zip(axes, panels)):
        for outcome in ("transient_escape", "sustained_capture", "no_contact"):
            marker, color = outcome_styles[outcome]
            group = [
                row for row in rows
                if row.get("outcome") == outcome
                and bool(row.get("sigma_reached", False))
                and np.isfinite(row.get(x_key, np.nan))
                and np.isfinite(row.get(y_key, np.nan))
            ]
            if not group:
                continue
            x = np.asarray([row[x_key] for row in group], dtype=float)
            y = np.asarray([row[y_key] for row in group], dtype=float)
            if x_key == "xi_sigma_dp_z":
                x = 1000.0 * x
            if y_key == "xi_sigma_dp_z":
                y = 1000.0 * y
            ax.scatter(
                x,
                y,
                marker=marker,
                c=color,
                s=20,
                alpha=0.72,
                linewidths=0.45,
                edgecolors="black" if marker not in ("x", "+") else None,
                label=PHASE2_OUTCOME_LABELS[outcome] if panel_idx == 0 else None,
                rasterized=True,
            )
        ax.grid(True, color="#D9D9D9", linewidth=0.45)
        ax.set_axisbelow(True)
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        ax.text(0.02, 0.97, f"({chr(ord('a') + panel_idx)})", transform=ax.transAxes, va="top")
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=len(handles), frameon=False,
                   bbox_to_anchor=(0.5, 1.05))
    png_path = os.path.join(PHASE2_RESULTS_DIR, f"{prefix}_actual_state_scatter.png")
    pdf_path = os.path.join(PHASE2_RESULTS_DIR, f"{prefix}_actual_state_scatter.pdf")
    fig.savefig(png_path, dpi=400, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    print(f"Saved realized-state scatter to: {png_path}")
    return png_path


def print_xi_sigma_summary(rows):
    reached = [row for row in rows if bool(row.get("sigma_reached", False))]
    print("\n=== Realized pre-contact section state xi_Sigma ===")
    print(
        "section n^T Delta p={:.1f} mm, reached={}/{}, before_contact={}/{}".format(
            1000.0 * PRECONTACT_SECTION_NORMAL_COORDINATE_M,
            len(reached),
            len(rows),
            sum(bool(row.get("sigma_before_contact", False)) for row in reached),
            len(reached),
        )
    )
    for key, label, scale in (
        ("xi_sigma_dp_z", "Delta p_z", 1000.0),
        ("xi_sigma_vn", "v_n", 1.0),
        ("xi_sigma_vt", "v_t", 1.0),
    ):
        values = np.asarray([row.get(key, np.nan) for row in reached], dtype=float) * scale
        values = values[np.isfinite(values)]
        unit = "mm" if key == "xi_sigma_dp_z" else "m/s"
        if values.size:
            print(
                f"{label}: [{np.min(values):+.4f}, {np.max(values):+.4f}] {unit}, "
                f"mean={np.mean(values):+.4f} {unit}"
            )
    residuals = np.asarray([row.get("sigma_crossing_residual", np.nan) for row in reached])
    residuals = residuals[np.isfinite(residuals)]
    if residuals.size:
        print(f"max section interpolation residual={np.max(np.abs(residuals)):.3e} m")


def _representative_records(records):
    reps = {}
    for mode in CAPTURE_MODE_LABELS:
        group = [record for record in records if record["features"].get("capture_mode") == mode]
        if not group:
            continue
        if mode == "sustained_locked":
            reps[mode] = max(group, key=lambda rec: rec["features"]["escape_margin_end"])
        elif mode == "entered_then_escape":
            reps[mode] = max(group, key=lambda rec: rec["features"]["escape_margin_max"])
        else:
            reps[mode] = min(group, key=lambda rec: rec["features"].get("escape_margin_max", np.inf))
    return reps


def plot_escape_margin_timeseries(records, prefix):
    reps = _representative_records(records)
    modes = [mode for mode in ("sustained_locked", "entered_then_escape", "graze_no_lock", "no_contact") if mode in reps]
    if not modes:
        return
    colors = {mode: CAPTURE_MODE_STYLES[mode][1] for mode in CAPTURE_MODE_STYLES}
    fig, axes = plt.subplots(4, 1, figsize=(9, 8), sharex=True)
    for mode in modes:
        record = reps[mode]
        row = record["features"]
        high = record["high_rate"]
        t_rel = high["t"] - row["first_contact_time"]
        label = CAPTURE_MODE_LABELS[mode]
        color = colors[mode]
        axes[0].plot(t_rel, 1000.0 * high["escape_margin"], label=label, color=color)
        axes[1].plot(t_rel, high["contact_present"].astype(float), color=color)
        axes[2].plot(t_rel, high["alpha"], color=color)
        base = record["base_result"]
        force_mag = np.linalg.norm(base["constraint_force"], axis=1)
        axes[3].plot(base["t"] - row["first_contact_time"], force_mag, color=color)

    axes[0].axhline(0.0, color="k", linewidth=0.8, alpha=0.45)
    axes[0].set_ylabel(r"$d_{escape}$ (mm)")
    axes[1].set_ylabel("contact")
    axes[2].set_ylabel(r"$\alpha$ (rad)")
    axes[3].set_ylabel(r"$F_c$ (N)")
    axes[3].set_xlabel(r"$t-t_c$ (s)")
    for ax in axes:
        ax.grid(True, alpha=0.35)
        ax.set_xlim(-0.1, CAPTURE_EVOLUTION_WINDOW_S + 0.1)
    axes[0].legend(fontsize=8)
    fig.suptitle("Capture evolution with signed escape margin")
    fig.tight_layout()
    fig.savefig(os.path.join(PHASE2_RESULTS_DIR, f"{prefix}_escape_margin_timeseries.png"), dpi=170)


def print_boundary_summary(rows):
    print_phase2_summary(rows)
    print("\n=== Dynamic capture modes ===")
    for mode, label in CAPTURE_MODE_LABELS.items():
        group = [row for row in rows if row.get("capture_mode") == mode]
        if not group:
            continue
        print(
            "{}: n={}, margin_max={:+.2f} mm, margin_end={:+.2f} mm, "
            "vn_entry={:+.3f}, vt_entry={:+.3f}".format(
                label,
                len(group),
                1000.0 * float(np.nanmean([row["escape_margin_max"] for row in group])),
                1000.0 * float(np.nanmean([row["escape_margin_end"] for row in group])),
                float(np.nanmean([row.get("vn_entry", np.nan) for row in group])),
                float(np.nanmean([row.get("vt_entry", np.nan) for row in group])),
            )
        )

    print("\n=== Command-to-contact correlation ===")
    for cmd_key, actual_key in (("dp_z_cmd", "L_pH_z"), ("vn_cmd", "vn_entry"), ("vt_cmd", "vt_entry")):
        x = np.asarray([row[cmd_key] for row in rows], dtype=float)
        y = np.asarray([row[actual_key] for row in rows], dtype=float)
        finite = np.isfinite(x) & np.isfinite(y)
        corr = np.corrcoef(x[finite], y[finite])[0, 1]
        print(f"corr({cmd_key}, {actual_key}) = {corr:+.3f}")

    nominal_rows = [
        row for row in rows
        if np.isclose(row["dp_z_cmd"], ROBUST_NOMINAL_DP_Z)
        and np.isclose(row["vn_cmd"], ROBUST_NOMINAL_VN)
        and np.isclose(row["vt_cmd"], ROBUST_NOMINAL_VT)
    ]
    if nominal_rows:
        success = [row for row in nominal_rows if row["outcome"] == "sustained_capture"]
        print("\n=== Recommended robust nominal command ===")
        print(
            "dp_z={:+.1f} mm, vn={:.2f}, vt={:+.2f}: success={}/{}, "
            "S_win={:.5f}, F_peak={:.3f} N".format(
                1000.0 * ROBUST_NOMINAL_DP_Z,
                ROBUST_NOMINAL_VN,
                ROBUST_NOMINAL_VT,
                len(success),
                len(nominal_rows),
                float(np.nanmean([row["s_win"] for row in success])),
                float(np.nanmean([row["force_peak"] for row in success])),
            )
        )


def _save_compact_analysis(rows, entry_basis_payload, path, metadata=None):
    payload = {
        "entry_normal_payload": np.asarray(entry_basis_payload[0]),
        "entry_tangent_payload": np.asarray(entry_basis_payload[1]),
        "lock_region_xz_min": LOCK_REGION_XZ_MIN,
        "lock_region_xz_max": LOCK_REGION_XZ_MAX,
        "capture_evolution_window": CAPTURE_EVOLUTION_WINDOW_S,
        "rows": rows,
    }
    if metadata:
        payload.update(metadata)
    with open(path, "wb") as f:
        pickle.dump(payload, f)


def reprocess_existing_boundary_data():
    source = os.path.join(PHASE2_DATA_DIR, "simu_phase2_capture_boundary_sampling.pickle")
    if not os.path.exists(source):
        raise FileNotFoundError(f"Existing boundary dataset not found: {source}")
    with open(source, "rb") as f:
        data = pickle.load(f)

    normal_payload = ENTRY_NORMAL_PAYLOAD / np.linalg.norm(ENTRY_NORMAL_PAYLOAD)
    tangent_payload = ENTRY_TANGENT_PAYLOAD - np.dot(ENTRY_TANGENT_PAYLOAD, normal_payload) * normal_payload
    tangent_payload /= np.linalg.norm(tangent_payload)
    entry_basis_payload = (normal_payload, tangent_payload)
    records = [_annotate_record(record, entry_basis_payload) for record in data["records"]]
    rows = [record["features"] for record in records]

    print_boundary_summary(rows)
    plot_success_heatmaps(
        rows, BOUNDARY_DP_Z_GRID, BOUNDARY_VN_GRID, BOUNDARY_VT_GRID,
        prefix="phase2_boundary", repeated=False,
    )
    plot_actual_state_maps(rows, "phase2_boundary")
    plot_command_tracking(rows, "phase2_boundary")
    plot_escape_margin_timeseries(records, "phase2_boundary")

    os.makedirs(PHASE2_DATA_DIR, exist_ok=True)
    csv_path = os.path.join(PHASE2_DATA_DIR, "phase2_capture_boundary_rows_v2.csv")
    pickle_path = os.path.join(PHASE2_DATA_DIR, "simu_phase2_capture_boundary_analysis_v2.pickle")
    _write_feature_csv(rows, csv_path)
    _save_compact_analysis(rows, entry_basis_payload, pickle_path, {"source": source})
    print(f"Saved corrected feature table to: {csv_path}")
    print(f"Saved compact corrected analysis to: {pickle_path}")


def run_coarse_boundary_sampling():
    normal_world, tangent_world, entry_basis_payload, basis_record = _nominal_contact_basis()
    cases = build_boundary_cases(normal_world, tangent_world)
    records = []
    for idx, (case_id, reference) in enumerate(cases, start=1):
        print(f"boundary {idx:03d}/{len(cases)}: {case_id}", flush=True)
        record = run_reference_phase2(
            reference, case_id=case_id, entry_basis_payload=entry_basis_payload
        )
        record["features"].update(reference["variant"])
        record["features"]["method"] = _method_name(reference["label"])
        records.append(record)

    rows = [record["features"] for record in records]
    print_boundary_summary(rows)
    plot_success_heatmaps(
        rows, BOUNDARY_DP_Z_GRID, BOUNDARY_VN_GRID, BOUNDARY_VT_GRID,
        prefix="phase2_boundary", repeated=False,
    )
    plot_actual_state_maps(rows, "phase2_boundary")
    plot_command_tracking(rows, "phase2_boundary")
    plot_escape_margin_timeseries(records, "phase2_boundary")

    os.makedirs(PHASE2_DATA_DIR, exist_ok=True)
    pickle_path = os.path.join(PHASE2_DATA_DIR, "simu_phase2_capture_boundary_sampling.pickle")
    with open(pickle_path, "wb") as f:
        pickle.dump({
            "basis_record": basis_record,
            "normal_world": normal_world,
            "tangent_world": tangent_world,
            "entry_basis_payload": entry_basis_payload,
            "records": records,
            "rows": rows,
        }, f)
    _write_feature_csv(rows, os.path.join(PHASE2_DATA_DIR, "phase2_capture_boundary_rows.csv"))


def run_sigma_coarse_sampling():
    """Run the existing coarse command grid and save realized xi_Sigma only to new outputs."""
    normal_world, tangent_world, entry_basis_payload, _ = _nominal_contact_basis()
    cases = build_boundary_cases(normal_world, tangent_world)
    records = []
    for idx, (case_id, reference) in enumerate(cases, start=1):
        print(f"xi_sigma {idx:03d}/{len(cases)}: {case_id}", flush=True)
        record = run_reference_phase2(
            reference,
            case_id=f"xi_sigma_{case_id}",
            entry_basis_payload=entry_basis_payload,
        )
        record["features"].update(reference["variant"])
        record["features"]["method"] = _method_name(reference["label"])
        records.append(record)

    rows = [record["features"] for record in records]
    print_phase2_summary(rows)
    print_xi_sigma_summary(rows)
    plot_xi_sigma_scatter(rows)

    os.makedirs(PHASE2_DATA_DIR, exist_ok=True)
    csv_path = os.path.join(PHASE2_DATA_DIR, f"{XI_SIGMA_PREFIX}_rows.csv")
    pickle_path = os.path.join(PHASE2_DATA_DIR, f"simu_{XI_SIGMA_PREFIX}.pickle")
    _write_feature_csv(rows, csv_path)
    with open(pickle_path, "wb") as f:
        pickle.dump({
            "section_normal_coordinate": PRECONTACT_SECTION_NORMAL_COORDINATE_M,
            "entry_normal_payload": np.asarray(entry_basis_payload[0]),
            "entry_tangent_payload": np.asarray(entry_basis_payload[1]),
            "command_grid": {
                "dp_z": BOUNDARY_DP_Z_GRID,
                "vn": BOUNDARY_VN_GRID,
                "vt": BOUNDARY_VT_GRID,
            },
            "rows": rows,
        }, f)
    print(f"Saved xi_Sigma rows to: {csv_path}")
    print(f"Saved xi_Sigma dataset to: {pickle_path}")
    return rows


def run_sigma_local_repeat_sampling(repeats=10, seed=ROBUSTNESS_SEED + 7):
    """Repeat the focused command grid while logging the extended state at Sigma."""
    normal_world, tangent_world, entry_basis_payload, _ = _nominal_contact_basis()
    cases = build_boundary_cases(
        normal_world,
        tangent_world,
        dp_z_grid=LOCAL_DP_Z_GRID,
        vn_grid=LOCAL_VN_GRID,
        vt_grid=LOCAL_VT_GRID,
    )
    rng = np.random.default_rng(seed)
    perturbations = [_make_initial_perturbation(rng) for _ in range(repeats)]
    rows = []
    total = len(cases) * repeats
    run_idx = 0
    for case_id, reference in cases:
        for repeat_idx, perturbation in enumerate(perturbations):
            run_idx += 1
            print(f"xi_sigma_local {run_idx:04d}/{total}: {case_id} r{repeat_idx:02d}", flush=True)
            record = run_reference_phase2(
                reference,
                perturbation=perturbation,
                case_id=f"xi_sigma_local_{case_id}_r{repeat_idx:02d}",
                entry_basis_payload=entry_basis_payload,
            )
            row = record["features"]
            row.update(reference["variant"])
            row.update({
                "repeat_idx": repeat_idx,
                "perturb_drone_x": float(perturbation["drone_pos"][0]),
                "perturb_drone_y": float(perturbation["drone_pos"][1]),
                "perturb_drone_z": float(perturbation["drone_pos"][2]),
                "perturb_vel_x": float(perturbation["drone_vel"][0]),
                "perturb_vel_y": float(perturbation["drone_vel"][1]),
                "perturb_vel_z": float(perturbation["drone_vel"][2]),
                "perturb_theta": float(perturbation["theta"]),
                "perturb_alpha": float(perturbation["alpha"]),
            })
            rows.append(row)

    print_phase2_summary(rows)
    print_xi_sigma_summary(rows)
    plot_xi_sigma_scatter(rows, prefix=XI_SIGMA_LOCAL_PREFIX)

    os.makedirs(PHASE2_DATA_DIR, exist_ok=True)
    csv_path = os.path.join(PHASE2_DATA_DIR, f"{XI_SIGMA_LOCAL_PREFIX}_rows.csv")
    pickle_path = os.path.join(PHASE2_DATA_DIR, f"simu_{XI_SIGMA_LOCAL_PREFIX}.pickle")
    _write_feature_csv(rows, csv_path)
    with open(pickle_path, "wb") as f:
        pickle.dump({
            "section_normal_coordinate": PRECONTACT_SECTION_NORMAL_COORDINATE_M,
            "entry_normal_payload": np.asarray(entry_basis_payload[0]),
            "entry_tangent_payload": np.asarray(entry_basis_payload[1]),
            "command_grid": {
                "dp_z": LOCAL_DP_Z_GRID,
                "vn": LOCAL_VN_GRID,
                "vt": LOCAL_VT_GRID,
            },
            "repeats": repeats,
            "seed": seed,
            "rows": rows,
        }, f)
    print(f"Saved local xi_Sigma rows to: {csv_path}")
    print(f"Saved local xi_Sigma dataset to: {pickle_path}")
    return rows


def run_local_repeat_sampling(repeats=LOCAL_REPEAT_COUNT, seed=ROBUSTNESS_SEED + 2):
    normal_world, tangent_world, entry_basis_payload, _ = _nominal_contact_basis()
    cases = build_boundary_cases(
        normal_world,
        tangent_world,
        dp_z_grid=LOCAL_DP_Z_GRID,
        vn_grid=LOCAL_VN_GRID,
        vt_grid=LOCAL_VT_GRID,
    )
    rng = np.random.default_rng(seed)
    perturbations = [_make_initial_perturbation(rng) for _ in range(repeats)]
    rows = []
    total = len(cases) * repeats
    run_idx = 0
    for case_id, reference in cases:
        for repeat_idx, perturbation in enumerate(perturbations):
            run_idx += 1
            repeat_case_id = f"local_{case_id}_r{repeat_idx:02d}"
            print(f"local repeat {run_idx:03d}/{total}: {repeat_case_id}", flush=True)
            record = run_reference_phase2(
                reference,
                perturbation=perturbation,
                case_id=repeat_case_id,
                entry_basis_payload=entry_basis_payload,
            )
            row = record["features"]
            row.update(reference["variant"])
            row.update({
                "repeat_idx": repeat_idx,
                "perturb_drone_x": float(perturbation["drone_pos"][0]),
                "perturb_drone_y": float(perturbation["drone_pos"][1]),
                "perturb_drone_z": float(perturbation["drone_pos"][2]),
                "perturb_vel_x": float(perturbation["drone_vel"][0]),
                "perturb_vel_y": float(perturbation["drone_vel"][1]),
                "perturb_vel_z": float(perturbation["drone_vel"][2]),
                "perturb_theta": float(perturbation["theta"]),
                "perturb_alpha": float(perturbation["alpha"]),
            })
            rows.append(row)

    print_boundary_summary(rows)
    plot_success_heatmaps(
        rows, LOCAL_DP_Z_GRID, LOCAL_VN_GRID, LOCAL_VT_GRID,
        prefix="phase2_local_repeat", repeated=True,
    )
    plot_actual_state_maps(rows, "phase2_local_repeat")
    plot_command_tracking(rows, "phase2_local_repeat")

    os.makedirs(PHASE2_DATA_DIR, exist_ok=True)
    csv_path = os.path.join(PHASE2_DATA_DIR, "phase2_capture_local_repeat_rows.csv")
    pickle_path = os.path.join(PHASE2_DATA_DIR, "simu_phase2_capture_local_repeat.pickle")
    _write_feature_csv(rows, csv_path)
    _save_compact_analysis(rows, entry_basis_payload, pickle_path, {
        "dp_z_grid": LOCAL_DP_Z_GRID,
        "vn_grid": LOCAL_VN_GRID,
        "vt_grid": LOCAL_VT_GRID,
        "repeats": repeats,
        "seed": seed,
        "robust_nominal": {
            "dp_z": ROBUST_NOMINAL_DP_Z,
            "vn": ROBUST_NOMINAL_VN,
            "vt": ROBUST_NOMINAL_VT,
        },
    })
    print(f"Saved local-repeat feature table to: {csv_path}")
    print(f"Saved local-repeat compact data to: {pickle_path}")


def replot_local_repeat_data():
    source = os.path.join(PHASE2_DATA_DIR, "simu_phase2_capture_local_repeat.pickle")
    if not os.path.exists(source):
        raise FileNotFoundError(f"Local-repeat dataset not found: {source}")
    with open(source, "rb") as f:
        data = pickle.load(f)
    rows = data["rows"]
    print_boundary_summary(rows)
    plot_success_heatmaps(
        rows, LOCAL_DP_Z_GRID, LOCAL_VN_GRID, LOCAL_VT_GRID,
        prefix="phase2_local_repeat", repeated=True,
    )
    plot_actual_state_maps(rows, "phase2_local_repeat")
    plot_command_tracking(rows, "phase2_local_repeat")


def main():
    default_mode = (
        "reprocess" if os.path.exists(
            os.path.join(PHASE2_DATA_DIR, "simu_phase2_capture_boundary_sampling.pickle")
        ) else "coarse"
    )
    parser = argparse.ArgumentParser(description="Phase-2 dynamic capture-basin experiments")
    parser.add_argument(
        "--mode",
        choices=(
            "reprocess", "coarse", "sigma-coarse", "sigma-local-repeat",
            "local-repeat", "local-replot",
        ),
        default=default_mode,
    )
    parser.add_argument("--repeats", type=int, default=LOCAL_REPEAT_COUNT)
    parser.add_argument("--seed", type=int, default=ROBUSTNESS_SEED + 2)
    args = parser.parse_args()

    if args.mode == "reprocess":
        reprocess_existing_boundary_data()
    elif args.mode == "coarse":
        run_coarse_boundary_sampling()
    elif args.mode == "sigma-coarse":
        run_sigma_coarse_sampling()
    elif args.mode == "sigma-local-repeat":
        run_sigma_local_repeat_sampling(repeats=args.repeats, seed=args.seed)
    elif args.mode == "local-repeat":
        run_local_repeat_sampling(repeats=args.repeats, seed=args.seed)
    else:
        replot_local_repeat_data()
    plt.close("all")


if __name__ == "__main__":
    main()
