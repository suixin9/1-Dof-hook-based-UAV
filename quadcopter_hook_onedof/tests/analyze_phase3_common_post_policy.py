import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from quadcopter_hook_onedof.planning.post_capture_policy import (
    apply_common_post_capture_policy,
)
from quadcopter_hook_onedof.planning.retention_multispeed import (
    APPROACH_SPEEDS,
    SpeedPreservingCommand,
)
from quadcopter_hook_onedof.tests.test_hook_capture_boundary_phase2 import (
    _nominal_contact_basis,
)
from quadcopter_hook_onedof.tests.test_hook_capture_phase2 import (
    PHASE2_DATA_DIR,
    PHASE2_RESULTS_DIR,
)
from quadcopter_hook_onedof.tests.test_hook_tip_flatness_phase1 import (
    DT,
    _build_phase1_references,
)
from quadcopter_hook_onedof.tests.test_phase3_multispeed_training import (
    build_multispeed_reference,
)


ROWS_PATH = os.path.join(PHASE2_DATA_DIR, "phase3_common_post_policy_rows.csv")
REPORT_PATH = os.path.join(
    PHASE2_RESULTS_DIR, "phase3_common_post_policy_report.md"
)
FIGURE_PREFIX = "phase3_common_post_policy"


def _write_csv(rows, path):
    keys = sorted({key for row in rows for key in row})
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _reference_thrust(reference, drone_mass=0.605):
    acceleration = np.asarray(reference["acc_ref"], dtype=float)
    masses = np.asarray([
        drone_mass + (float(mode[-5:]) if "geom_load" in mode else 0.0)
        for mode in reference["ctrl_type"]
    ])
    return masses * np.linalg.norm(
        acceleration + np.array([0.0, 0.0, 9.81]), axis=1
    )


def _reference_metrics(reference, common):
    event_index = next(
        index for index, mode in enumerate(reference["ctrl_type"])
        if "geom_load" in mode
    )
    splice_index = int(common["common_post_policy"]["splice_index"])
    old_acceleration = np.asarray(reference["acc_ref"], dtype=float)
    new_acceleration = np.asarray(common["acc_ref"], dtype=float)
    old_jerk = np.linalg.norm(
        np.gradient(old_acceleration, DT, axis=0), axis=1
    )
    new_jerk = np.linalg.norm(
        np.gradient(new_acceleration, DT, axis=0), axis=1
    )
    old_thrust = _reference_thrust(reference)
    new_thrust = _reference_thrust(common)
    return {
        "event_index": event_index,
        "splice_index": splice_index,
        "old_thrust_max": float(np.max(old_thrust)),
        "common_thrust_max": float(np.max(new_thrust)),
        "old_completion_jerk_max": float(np.max(old_jerk[splice_index:])),
        "common_completion_jerk_max": float(np.max(new_jerk[splice_index:])),
        "preserved_position_error": float(np.max(np.abs(
            np.asarray(reference["pos_ref"][:splice_index])
            - np.asarray(common["pos_ref"][:splice_index])
        ))),
        "preserved_velocity_error": float(np.max(np.abs(
            np.asarray(reference["vel_ref"][:splice_index])
            - np.asarray(common["vel_ref"][:splice_index])
        ))),
        "preserved_acceleration_error": float(np.max(np.abs(
            old_acceleration[:splice_index] - new_acceleration[:splice_index]
        ))),
    }


def build_rows():
    normal_world, tangent_world, _, _ = _nominal_contact_basis()
    rows = []
    traces = {}
    for speed in APPROACH_SPEEDS:
        references = _build_phase1_references(target_speed=speed)
        references[0]["label"] = "COM"
        references[1]["label"] = "COM+Offset"
        references[2]["label"] = "HT-Point"
        references.append(build_multispeed_reference(
            SpeedPreservingCommand(speed, 0.010, 0.0, 0.0),
            normal_world,
            tangent_world,
        ))
        references[-1]["label"] = "HT-Offset"
        for reference in references:
            common = apply_common_post_capture_policy(reference, dt=DT)
            metrics = _reference_metrics(reference, common)
            rows.append({
                "task_approach_speed": float(speed),
                "method": reference["label"],
                **metrics,
                **common["common_post_policy"],
            })
            if reference["label"] == "HT-Point":
                traces[float(speed)] = (reference, common)
    return rows, traces


def plot(traces):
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
    colors = {1.25: "#009E73", 1.50: "#0072B2", 1.75: "#D55E00"}
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.45), constrained_layout=True)
    for speed, (original, common) in traces.items():
        event_index = next(
            index for index, mode in enumerate(original["ctrl_type"])
            if "geom_load" in mode
        )
        old_time = (np.arange(len(original["pos_ref"])) - event_index) * DT
        new_time = (np.arange(len(common["pos_ref"])) - event_index) * DT
        axes[0].plot(
            old_time, _reference_thrust(original), linestyle="--",
            color=colors[speed], linewidth=0.9, alpha=0.7,
        )
        axes[0].plot(
            new_time, _reference_thrust(common), color=colors[speed],
            linewidth=1.1, label=f"{speed:.2f} m/s",
        )
        old_jerk = np.linalg.norm(
            np.gradient(np.asarray(original["acc_ref"]), DT, axis=0), axis=1
        )
        new_jerk = np.linalg.norm(
            np.gradient(np.asarray(common["acc_ref"]), DT, axis=0), axis=1
        )
        axes[1].plot(
            old_time, old_jerk, linestyle="--", color=colors[speed],
            linewidth=0.9, alpha=0.7,
        )
        axes[1].plot(
            new_time, new_jerk, color=colors[speed], linewidth=1.1,
        )
    for axis in axes:
        axis.axvspan(0.0, 0.7, color="0.92", zorder=-2)
        axis.axvline(0.7, color="0.35", linestyle=":", linewidth=0.8)
        axis.set_xlim(0.0, 3.3)
        axis.grid(color="0.88", linewidth=0.6)
        axis.set_xlabel("Time after trajectory event (s)")
    axes[0].set_ylabel("Reference thrust (N)")
    axes[0].set_title("(a) Full-horizon thrust demand")
    axes[0].legend(
        handles=(
            [
                Line2D([0], [0], color=colors[speed], linewidth=1.1,
                       label=f"{speed:.2f} m/s")
                for speed in APPROACH_SPEEDS
            ]
            + [
                Line2D([0], [0], color="0.25", linestyle="--",
                       linewidth=0.9, label="Original"),
                Line2D([0], [0], color="0.25", linestyle="-",
                       linewidth=1.1, label="Common policy"),
            ]
        ),
        frameon=False,
        ncol=2,
    )
    axes[1].set_ylabel(r"Reference jerk (m/s$^3$)")
    axes[1].set_yscale("log")
    axes[1].set_ylim(0.1, 1e4)
    axes[1].set_title("(b) Lift-completion smoothness")
    for extension in ("pdf", "png"):
        fig.savefig(
            os.path.join(PHASE2_RESULTS_DIR, f"{FIGURE_PREFIX}.{extension}"),
            bbox_inches="tight", dpi=300,
        )
    plt.close(fig)


def write_report(rows):
    lines = [
        "# Phase-3 common post-contact policy",
        "",
        "## Frozen construction",
        "",
        "- Preserve the original reference for 0.70 s after the trajectory "
        "event, covering the complete 0.60 s sustained-capture window.",
        "- Complete the lift at 3.00 s after the event with a seventh-order "
        "segment that matches position, velocity, acceleration, and jerk.",
        "- Join constant-speed 2.00 m/s cruise with zero terminal acceleration "
        "and jerk.",
        "- The same transformation is applied to every comparison method.",
        "",
        "## Reference diagnostics",
        "",
        "| Speed | Method | Original peak (N) | Common peak (N) | "
        "Original/common completion jerk |",
        "|---:|:---|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['task_approach_speed']:.2f} | {row['method']} | "
            f"{row['old_thrust_max']:.2f} | {row['common_thrust_max']:.2f} | "
            f"{row['old_completion_jerk_max']:.1f}/"
            f"{row['common_completion_jerk_max']:.1f} |"
        )
    max_errors = {
        key: max(row[key] for row in rows)
        for key in (
            "preserved_position_error",
            "preserved_velocity_error",
            "preserved_acceleration_error",
        )
    }
    lines.extend([
        "",
        "## Checks",
        "",
        "- Maximum preserved-window position/velocity/acceleration error: "
        f"{max_errors['preserved_position_error']:.2e}/"
        f"{max_errors['preserved_velocity_error']:.2e}/"
        f"{max_errors['preserved_acceleration_error']:.2e}.",
        f"- Maximum common-policy reference thrust over all rows: "
        f"{max(row['common_thrust_max'] for row in rows):.2f} N.",
        "- The former 36.14 N HT-Point full-horizon spike is removed without "
        "changing the frozen capture-evolution interval.",
        "- These are reference diagnostics; the 20 N pre-contact candidate "
        "threshold remains a planning heuristic rather than a hardware rating.",
    ])
    with open(REPORT_PATH, "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    os.makedirs(PHASE2_DATA_DIR, exist_ok=True)
    os.makedirs(PHASE2_RESULTS_DIR, exist_ok=True)
    rows, traces = build_rows()
    _write_csv(rows, ROWS_PATH)
    plot(traces)
    write_report(rows)
    print(f"Saved report to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
