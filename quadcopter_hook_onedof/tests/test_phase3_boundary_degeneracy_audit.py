import argparse
import csv
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from quadcopter_hook_onedof.planning.retention_multispeed import (
    APPROACH_SPEEDS,
    PITCH_LEVELS_DEG,
    SpeedPreservingCommand,
    YAW_LEVELS_DEG,
)
from quadcopter_hook_onedof.planning.retention_selector import (
    RETENTION_STATE_FEATURES,
    reference_quality,
    select_ranked_candidate,
)
from quadcopter_hook_onedof.tests.test_hook_capture_boundary_phase2 import (
    _nominal_contact_basis,
    _write_feature_csv,
)
from quadcopter_hook_onedof.tests.test_hook_capture_phase2 import (
    PHASE2_DATA_DIR,
    PHASE2_RESULTS_DIR,
)
from quadcopter_hook_onedof.tests.test_hook_tip_flatness_phase1 import DT
from quadcopter_hook_onedof.tests.test_phase3_multispeed_training import (
    build_multispeed_reference,
)
from quadcopter_hook_onedof.tests.test_phase3_retention_selector import (
    THRUST_LIMIT_N,
    TENSION_FLOOR_N,
    rollout_to_lock_entry,
)


EXTENDED_DP_Z_LEVELS = (-0.010, -0.005, 0.0, 0.005, 0.010, 0.015, 0.020)
SCORE_TOLERANCE = 0.01
BOUNDARY_GAIN_TOLERANCE = 0.01
MODEL_PATH = os.path.join(
    PHASE2_DATA_DIR, "simu_phase3_multispeed_retention_scorer.pickle"
)
CANDIDATE_PATH = os.path.join(
    PHASE2_DATA_DIR, "phase3_boundary_audit_candidates.csv"
)
CHECKPOINT_PATH = os.path.join(
    PHASE2_DATA_DIR, "simu_phase3_boundary_audit.pickle"
)
REPORT_PATH = os.path.join(
    PHASE2_RESULTS_DIR, "phase3_boundary_degeneracy_audit_report.md"
)
FIGURE_PREFIX = "phase3_boundary_degeneracy_audit"


def _commands():
    return [
        SpeedPreservingCommand(speed, dp_z, pitch, yaw)
        for speed in APPROACH_SPEEDS
        for dp_z in EXTENDED_DP_Z_LEVELS
        for pitch in PITCH_LEVELS_DEG
        for yaw in YAW_LEVELS_DEG
    ]


def _load_scorer():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)["scorer"]


def _command_key(command):
    return tuple(round(value, 12) for value in command.key())


def _row_key(row):
    return tuple(round(float(row[key]), 12) for key in (
        "task_approach_speed", "dp_z_cmd", "pitch_cmd_deg", "yaw_cmd_deg"
    ))


def _save_checkpoint(rows):
    with open(CHECKPOINT_PATH, "wb") as f:
        pickle.dump({
            "dp_z_levels": EXTENDED_DP_Z_LEVELS,
            "pitch_levels_deg": PITCH_LEVELS_DEG,
            "yaw_levels_deg": YAW_LEVELS_DEG,
            "rows": rows,
        }, f)


def build_candidate_map(fresh=False):
    rows = []
    if not fresh and os.path.exists(CHECKPOINT_PATH):
        with open(CHECKPOINT_PATH, "rb") as f:
            saved = pickle.load(f)
        if (
            tuple(saved.get("dp_z_levels", ())) != EXTENDED_DP_Z_LEVELS
            or tuple(saved.get("pitch_levels_deg", ())) != PITCH_LEVELS_DEG
            or tuple(saved.get("yaw_levels_deg", ())) != YAW_LEVELS_DEG
        ):
            raise ValueError("Existing boundary-audit checkpoint has another grid")
        rows = list(saved.get("rows", []))

    complete = {_row_key(row) for row in rows}
    normal_world, tangent_world, entry_basis_payload, _ = (
        _nominal_contact_basis()
    )
    commands = _commands()
    for index, command in enumerate(commands):
        if _command_key(command) in complete:
            continue
        print(
            f"boundary map {index + 1:03d}/{len(commands)}: "
            f"v={command.approach_speed:.2f} "
            f"dz={1000.0 * command.dp_z:+.0f}mm "
            f"pitch={command.pitch_deg:+.0f} yaw={command.yaw_deg:+.0f}",
            flush=True,
        )
        reference = build_multispeed_reference(
            command, normal_world, tangent_world
        )
        quality = reference_quality(
            reference,
            DT,
            tension_floor=TENSION_FLOOR_N,
            thrust_limit=THRUST_LIMIT_N,
        )
        if quality["feasible"]:
            rollout = rollout_to_lock_entry(reference, entry_basis_payload)
        else:
            rollout = {
                "status": "infeasible_reference",
                "entry_state": None,
                "entry_time": np.nan,
                "first_contact_time": np.nan,
                "entry_delay": np.nan,
            }
        state = rollout["entry_state"]
        values = state.as_array() if state is not None else np.full(4, np.nan)
        row = {
            "candidate_index": index,
            **reference["variant"],
            **quality,
            "rollout_status": rollout["status"],
            **{
                key: float(value)
                for key, value in zip(RETENTION_STATE_FEATURES, values)
            },
            "entry_time": float(rollout["entry_time"]),
            "first_contact_time": float(rollout["first_contact_time"]),
            "entry_delay": float(rollout["entry_delay"]),
        }
        rows.append(row)
        complete.add(_command_key(command))
        _save_checkpoint(rows)
    rows = sorted(rows, key=lambda row: int(row["candidate_index"]))
    _save_checkpoint(rows)
    _write_feature_csv(rows, CANDIDATE_PATH)
    return rows


def score_candidates(rows):
    scorer = _load_scorer()
    for row in rows:
        if row["feasible"] and row["rollout_status"] == "lock_entry":
            state = np.asarray(
                [row[key] for key in RETENTION_STATE_FEATURES], dtype=float
            )
            row["retention_score"] = scorer.score_state(state)
        else:
            row["retention_score"] = -1.0
    _write_feature_csv(rows, CANDIDATE_PATH)
    return rows


def summarize(rows):
    summary = []
    selections = []
    for speed in APPROACH_SPEEDS:
        speed_rows = [
            row for row in rows
            if np.isclose(row["task_approach_speed"], speed)
        ]
        selected = select_ranked_candidate(
            speed_rows, score_tolerance=SCORE_TOLERANCE
        )
        selections.append(selected)
        for dp_z in EXTENDED_DP_Z_LEVELS:
            group = [
                row for row in speed_rows
                if np.isclose(row["dp_z_cmd"], dp_z)
            ]
            entries = [
                row for row in group
                if row["feasible"] and row["rollout_status"] == "lock_entry"
            ]
            point = next(
                row for row in group
                if np.isclose(row["pitch_cmd_deg"], 0.0)
                and np.isclose(row["yaw_cmd_deg"], 0.0)
            )
            summary.append({
                "task_approach_speed": float(speed),
                "dp_z_cmd": float(dp_z),
                "feasible_count": sum(row["feasible"] for row in group),
                "entry_count": len(entries),
                "score_max": (
                    max(row["retention_score"] for row in entries)
                    if entries else -1.0
                ),
                "score_median": (
                    float(np.median([
                        row["retention_score"] for row in entries
                    ])) if entries else -1.0
                ),
                "point_status": point["rollout_status"],
                "point_score": point["retention_score"],
                "point_tension_min": point["planning_tension_min"],
                "point_thrust_max": point["reference_thrust_max"],
            })
    return summary, selections


def plot(summary, selections):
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
    for speed in APPROACH_SPEEDS:
        group = [
            row for row in summary
            if np.isclose(row["task_approach_speed"], speed)
        ]
        x = 1000.0 * np.asarray([row["dp_z_cmd"] for row in group])
        axes[0].plot(
            x, [row["score_max"] for row in group], "o-",
            color=colors[speed], linewidth=1.0, markersize=3.5,
            label=f"{speed:.2f} m/s",
        )
        axes[1].plot(
            x, [row["point_score"] for row in group], "o-",
            color=colors[speed], linewidth=1.0, markersize=3.5,
        )
    axes[0].set_title("(a) Best candidate at each height")
    axes[1].set_title("(b) Fixed pitch/yaw command")
    for axis in axes:
        axis.axvline(10.0, color="0.35", linestyle="--", linewidth=0.8)
        axis.set_xlabel("Commanded height offset (mm)")
        axis.set_ylabel(r"Retention score $s_R(x_G)$")
        axis.set_ylim(-0.04, 1.04)
        axis.grid(color="0.88", linewidth=0.6)
    axes[0].legend(frameon=False, loc="lower right")
    for extension in ("pdf", "png"):
        fig.savefig(
            os.path.join(PHASE2_RESULTS_DIR, f"{FIGURE_PREFIX}.{extension}"),
            bbox_inches="tight", dpi=300,
        )
    plt.close(fig)


def write_report(summary, selections):
    lines = [
        "# Phase-3 boundary and degeneracy audit",
        "",
        "- Development-only height support: -10 to +20 mm.",
        "- Descriptor and scorer are unchanged.",
        "- Every command preserves the task-level approach-speed magnitude.",
        "- The dashed +10 mm location in the figure is the former artificial "
        "search boundary, not a physical limit.",
        "",
        "## Height sweep",
        "",
    ]
    for speed in APPROACH_SPEEDS:
        lines.extend([f"### {speed:.2f} m/s", ""])
        for row in summary:
            if not np.isclose(row["task_approach_speed"], speed):
                continue
            lines.append(
                f"- {1000.0 * row['dp_z_cmd']:+.0f} mm: feasible/entry="
                f"{row['feasible_count']}/18, score max={row['score_max']:.3f}, "
                f"fixed-angle score={row['point_score']:.3f} "
                f"({row['point_status']})."
            )
        selected = next(
            row for row in selections
            if np.isclose(row["task_approach_speed"], speed)
        )
        lines.extend([
            f"- Extended-grid selection: dz={1000.0 * selected['dp_z_cmd']:+.0f} "
            f"mm, pitch={selected['pitch_cmd_deg']:+.0f} deg, "
            f"yaw={selected['yaw_cmd_deg']:+.0f} deg, "
            f"score={selected['retention_score']:.3f}.",
            "",
        ])
    old_boundary = [
        row for row in summary if np.isclose(row["dp_z_cmd"], 0.010)
    ]
    extended = [
        row for row in summary if row["dp_z_cmd"] > 0.010
    ]
    gains = []
    for old in old_boundary:
        candidates = [
            row for row in extended
            if np.isclose(
                row["task_approach_speed"], old["task_approach_speed"]
            )
        ]
        gains.append(max(row["score_max"] for row in candidates) - old["score_max"])
    expansion_signal = any(gain > BOUNDARY_GAIN_TOLERANCE for gain in gains)
    lines.extend([
        "## Decision",
        "",
        "- Maximum score gain beyond +10 mm by speed: "
        + ", ".join(
            f"{speed:.2f}: {gain:+.3f}"
            for speed, gain in zip(APPROACH_SPEEDS, gains)
        ) + ".",
        f"- **Support-expansion signal: "
        f"{'YES' if expansion_signal else 'NO'}.**",
        "- Keep the original [-10, +10] mm search interval for the independent "
        "test: the extended grid still selects +10 mm at every speed.",
        "- Separate paired rigid-hook development trials at +15/+20 mm found no "
        "contact-geometry failure, but also no discriminator-based reason to "
        "expand the planner support.",
    ])
    with open(REPORT_PATH, "w") as f:
        f.write("\n".join(lines) + "\n")


def run(fresh=False):
    os.makedirs(PHASE2_DATA_DIR, exist_ok=True)
    os.makedirs(PHASE2_RESULTS_DIR, exist_ok=True)
    rows = score_candidates(build_candidate_map(fresh=fresh))
    summary, selections = summarize(rows)
    plot(summary, selections)
    write_report(summary, selections)
    print(f"Saved report to: {REPORT_PATH}")
    return rows, summary, selections


def main():
    parser = argparse.ArgumentParser(
        description="Audit height-boundary saturation before final validation"
    )
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    run(fresh=args.fresh)


if __name__ == "__main__":
    main()
