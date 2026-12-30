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
from quadcopter_hook_onedof.planning.retention_multispeed import (
    APPROACH_SPEEDS,
    DP_Z_LEVELS,
    PITCH_LEVELS_DEG,
    SpeedPreservingCommand,
    TRAIN_NOMINALS_PER_SPEED,
    TRAIN_REPEATS,
    TRAINING_PERTURBATION_SEED,
    YAW_LEVELS_DEG,
    generate_speed_preserving_candidates,
)
from quadcopter_hook_onedof.planning.retention_selector import reference_quality
from quadcopter_hook_onedof.tests.test_hook_capture_boundary_phase2 import (
    _nominal_contact_basis,
    _write_feature_csv,
)
from quadcopter_hook_onedof.tests.test_hook_capture_phase2 import (
    PHASE2_DATA_DIR,
    PHASE2_RESULTS_DIR,
    run_reference_phase2,
)
from quadcopter_hook_onedof.tests.test_hook_tip_flatness_phase1 import (
    BASELINE_APPROACH_DISTANCE,
    CRUISE_EXTRA_S,
    CRUISE_SPEED,
    DT,
    HOOK_HEIGHT_MARGIN,
    HOOK_Y_OFFSET,
    LIFT_HEIGHT,
    LOAD_MASS,
    PHASE1_CAPTURE_Z_OFFSET,
    PHASE1_FIXED_X_OFFSET,
    _make_initial_perturbation,
)
from quadcopter_hook_onedof.tests.test_phase3_retention_selector import (
    THRUST_LIMIT_N,
    TENSION_FLOOR_N,
    rollout_to_lock_entry,
)


CANDIDATE_MAP_PATH = os.path.join(
    PHASE2_DATA_DIR, "phase3_multispeed_candidate_map.csv"
)
DESIGN_PATH = os.path.join(
    PHASE2_DATA_DIR, "phase3_multispeed_training_design.csv"
)
TRAINING_ROWS_PATH = os.path.join(
    PHASE2_DATA_DIR, "phase3_multispeed_training_rows.csv"
)
CHECKPOINT_PATH = os.path.join(
    PHASE2_DATA_DIR, "simu_phase3_multispeed_training.pickle"
)
REPORT_PATH = os.path.join(
    PHASE2_RESULTS_DIR, "phase3_multispeed_training_report.md"
)
FIGURE_PREFIX = "phase3_multispeed_training_support"


def build_multispeed_reference(
        command, normal_world, tangent_world, load_mass=LOAD_MASS):
    init_pos_load = np.array([0.0, 0.0, 0.64])
    init_yaw_load = 0.0
    target_pos_load = np.array([9.0, 0.0, 0.66])
    capture_velocity = command.capture_velocity()
    binormal_world = np.cross(normal_world, tangent_world)
    binormal_world /= np.linalg.norm(binormal_world)

    pos, vel, acc, yaw, ctrl_type, durations, debug = (
        construct_cable_equivalent_hook_tip_reference(
            init_pos_load=init_pos_load,
            load_yaw=init_yaw_load,
            load_mass=float(load_mass),
            target_speed=command.approach_speed,
            cruise_speed=CRUISE_SPEED,
            dt=DT,
            approach_distance=BASELINE_APPROACH_DISTANCE,
            capture_x_offset=PHASE1_FIXED_X_OFFSET,
            capture_y_offset=HOOK_Y_OFFSET,
            capture_z_offset=PHASE1_CAPTURE_Z_OFFSET + command.dp_z,
            hook_height_margin=HOOK_HEIGHT_MARGIN,
            capture_velocity=capture_velocity,
            capture_acceleration=np.zeros(3),
            lift_height=LIFT_HEIGHT,
            cruise_extra_s=CRUISE_EXTRA_S,
            terminal_mode="position_velocity_acceleration",
            travel_axis="x",
        )
    )
    components = np.array([
        np.dot(capture_velocity, normal_world),
        np.dot(capture_velocity, tangent_world),
        np.dot(capture_velocity, binormal_world),
    ])
    return {
        "label": (
            f"multispeed v={command.approach_speed:.2f} "
            f"dz={1000.0 * command.dp_z:+.1f}mm "
            f"pitch={command.pitch_deg:+.1f} yaw={command.yaw_deg:+.1f}"
        ),
        "variant": {
            "kind": "multispeed_speed_preserving",
            "task_approach_speed": float(command.approach_speed),
            "speed": float(command.approach_speed),
            "capture_speed_cmd": float(np.linalg.norm(capture_velocity)),
            "dp_z_cmd": float(command.dp_z),
            "pitch_cmd_deg": float(command.pitch_deg),
            "yaw_cmd_deg": float(command.yaw_deg),
            "vn_cmd": float(components[0]),
            "vt_cmd": float(components[1]),
            "vb_cmd": float(components[2]),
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


def _candidate_map_row(index, command, reference, quality, rollout):
    state = rollout["entry_state"]
    values = state.as_array() if state is not None else np.full(4, np.nan)
    variant = reference["variant"]
    return {
        "candidate_index": index,
        **variant,
        **quality,
        "rollout_status": rollout["status"],
        "entry_vn": float(values[0]),
        "entry_vt": float(values[1]),
        "entry_beta": float(values[2]),
        "entry_dbeta": float(values[3]),
        "entry_time": float(rollout["entry_time"]),
        "first_contact_time": float(rollout["first_contact_time"]),
        "entry_delay": float(rollout["entry_delay"]),
    }


def _read_candidate_map(path=CANDIDATE_MAP_PATH):
    with open(path, newline="") as f:
        raw = list(csv.DictReader(f))
    rows = []
    string_keys = (
        "kind", "label", "terminal_mode", "rollout_status",
        "feasibility_interval",
    )
    bool_keys = ("feasible", "finite")
    int_keys = ("candidate_index",)
    for row in raw:
        converted = {}
        for key, value in row.items():
            if key in string_keys:
                converted[key] = value
            elif key in bool_keys:
                converted[key] = value == "True"
            elif key in int_keys:
                converted[key] = int(value)
            else:
                converted[key] = float(value)
        rows.append(converted)
    return rows


def _read_design(path=DESIGN_PATH):
    with open(path, newline="") as f:
        raw = list(csv.DictReader(f))
    rows = []
    for row in raw:
        converted = {
            key: int(value) if key in (
                "candidate_index", "speed_nominal_id", "training_nominal_id"
            ) else float(value)
            for key, value in row.items()
        }
        rows.append(converted)
    return rows


def build_candidate_map(normal_world, tangent_world, entry_basis_payload):
    rows = []
    candidates = generate_speed_preserving_candidates()
    for index, command in enumerate(candidates):
        print(
            f"candidate map {index + 1:03d}/{len(candidates)}: "
            f"v={command.approach_speed:.2f} "
            f"dz={1000.0 * command.dp_z:+.1f}mm "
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
        rows.append(_candidate_map_row(
            index, command, reference, quality, rollout
        ))
    _write_feature_csv(rows, CANDIDATE_MAP_PATH)
    return rows


def _farthest_xg_selection(rows, count):
    matrix = np.asarray([
        [row[key] for key in
         ("entry_vn", "entry_vt", "entry_beta", "entry_dbeta")]
        for row in rows
    ])
    scale = np.std(matrix, axis=0)
    scale[scale < 1e-9] = 1.0
    normalized = (matrix - np.mean(matrix, axis=0)) / scale
    point_index = next((
        index for index, row in enumerate(rows)
        if np.isclose(row["dp_z_cmd"], 0.0)
        and np.isclose(row["pitch_cmd_deg"], 0.0)
        and np.isclose(row["yaw_cmd_deg"], 0.0)
    ), None)
    selected = [
        int(point_index) if point_index is not None
        else int(np.argmax(np.linalg.norm(normalized, axis=1)))
    ]
    min_distance = np.linalg.norm(
        normalized - normalized[selected[0]], axis=1
    )
    min_distance[selected] = -np.inf
    while len(selected) < min(count, len(rows)):
        next_index = int(np.argmax(min_distance))
        selected.append(next_index)
        distance = np.linalg.norm(
            normalized - normalized[next_index], axis=1
        )
        min_distance = np.minimum(min_distance, distance)
        min_distance[selected] = -np.inf
    return [rows[index] for index in selected]


def select_training_design(candidate_rows):
    design = []
    for speed in APPROACH_SPEEDS:
        eligible = [
            row for row in candidate_rows
            if np.isclose(row["task_approach_speed"], speed)
            and row["feasible"]
            and row["rollout_status"] == "lock_entry"
        ]
        if len(eligible) < TRAIN_NOMINALS_PER_SPEED:
            raise RuntimeError(
                f"Only {len(eligible)} lock-entry candidates at {speed:.2f} m/s"
            )
        chosen = _farthest_xg_selection(eligible, TRAIN_NOMINALS_PER_SPEED)
        for speed_index, row in enumerate(chosen):
            design.append({
                "training_nominal_id": len(design),
                "speed_nominal_id": speed_index,
                **{key: row[key] for key in (
                    "candidate_index",
                    "task_approach_speed",
                    "capture_speed_cmd",
                    "dp_z_cmd",
                    "pitch_cmd_deg",
                    "yaw_cmd_deg",
                    "vn_cmd",
                    "vt_cmd",
                    "vb_cmd",
                    "entry_vn",
                    "entry_vt",
                    "entry_beta",
                    "entry_dbeta",
                )},
            })
    _write_feature_csv(design, DESIGN_PATH)
    return design


def _command_from_row(row):
    return SpeedPreservingCommand(
        approach_speed=float(row["task_approach_speed"]),
        dp_z=float(row["dp_z_cmd"]),
        pitch_deg=float(row["pitch_cmd_deg"]),
        yaw_deg=float(row["yaw_cmd_deg"]),
    )


def _perturbations(repeats, seed):
    rng = np.random.default_rng(seed)
    return [_make_initial_perturbation(rng) for _ in range(repeats)]


def _design_signature(design):
    return tuple(
        (
            int(row["training_nominal_id"]),
            int(row["candidate_index"]),
            round(float(row["task_approach_speed"]), 12),
            round(float(row["dp_z_cmd"]), 12),
            round(float(row["pitch_cmd_deg"]), 12),
            round(float(row["yaw_cmd_deg"]), 12),
        )
        for row in design
    )


def _reuse_checkpoint_for_design(design):
    if not os.path.exists(CHECKPOINT_PATH):
        return 0
    with open(CHECKPOINT_PATH, "rb") as f:
        saved = pickle.load(f)
    if (
        saved.get("perturbation_seed") != TRAINING_PERTURBATION_SEED
        or saved.get("repeats") != TRAIN_REPEATS
    ):
        raise ValueError("Existing multispeed checkpoint has another protocol")

    old_design = {
        int(row["training_nominal_id"]): row
        for row in saved.get("design", [])
    }
    new_design = {
        int(row["candidate_index"]): row
        for row in design
    }
    reused = []
    for row in saved.get("training_rows", []):
        old_nominal = int(row["training_nominal_id"])
        candidate_index = int(old_design[old_nominal]["candidate_index"])
        if candidate_index not in new_design:
            continue
        target = new_design[candidate_index]
        item = dict(row)
        item["training_nominal_id"] = int(target["training_nominal_id"])
        item["speed_nominal_id"] = int(target["speed_nominal_id"])
        item["case_id"] = (
            f"phase3ms_n{int(target['training_nominal_id']):03d}_"
            f"r{int(row['repeat_idx']):02d}"
        )
        reused.append(item)
    unique = {
        (int(row["training_nominal_id"]), int(row["repeat_idx"]))
        for row in reused
    }
    if len(unique) != len(reused):
        raise RuntimeError("Duplicate rows while refreshing the training design")
    _save_checkpoint(reused, design)
    return len(reused)


def run_training_trials(design, normal_world, tangent_world,
                        entry_basis_payload, resume=True):
    rows = []
    if resume and os.path.exists(CHECKPOINT_PATH):
        with open(CHECKPOINT_PATH, "rb") as f:
            saved = pickle.load(f)
        if (
            saved.get("perturbation_seed") != TRAINING_PERTURBATION_SEED
            or saved.get("repeats") != TRAIN_REPEATS
            or _design_signature(saved.get("design", []))
            != _design_signature(design)
        ):
            raise ValueError("Existing multispeed checkpoint has another protocol")
        rows = list(saved.get("training_rows", []))
    complete = {
        (int(row["training_nominal_id"]), int(row["repeat_idx"]))
        for row in rows
    }
    perturbations = _perturbations(TRAIN_REPEATS, TRAINING_PERTURBATION_SEED)
    total = len(design) * TRAIN_REPEATS
    for design_row in design:
        nominal_id = int(design_row["training_nominal_id"])
        reference = build_multispeed_reference(
            _command_from_row(design_row), normal_world, tangent_world
        )
        changed = False
        for repeat_idx, perturbation in enumerate(perturbations):
            if (nominal_id, repeat_idx) in complete:
                continue
            progress = nominal_id * TRAIN_REPEATS + repeat_idx + 1
            print(
                f"multispeed training {progress:04d}/{total}: "
                f"n{nominal_id:03d} r{repeat_idx:02d} "
                f"v={design_row['task_approach_speed']:.2f}",
                flush=True,
            )
            record = run_reference_phase2(
                reference,
                perturbation=perturbation,
                case_id=f"phase3ms_n{nominal_id:03d}_r{repeat_idx:02d}",
                entry_basis_payload=entry_basis_payload,
            )
            row = record["features"]
            row.update(reference["variant"])
            row.update({
                "phase": "phase3_multispeed_retention_training",
                "training_nominal_id": nominal_id,
                "speed_nominal_id": int(design_row["speed_nominal_id"]),
                "repeat_idx": repeat_idx,
                "perturbation_seed": TRAINING_PERTURBATION_SEED,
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
            complete.add((nominal_id, repeat_idx))
            changed = True
        if changed:
            _save_checkpoint(rows, design)
    _save_checkpoint(rows, design)
    _write_feature_csv(rows, TRAINING_ROWS_PATH)
    return rows


def _save_checkpoint(rows, design):
    rows = sorted(
        rows,
        key=lambda row: (
            int(row["training_nominal_id"]), int(row["repeat_idx"])
        ),
    )
    with open(CHECKPOINT_PATH, "wb") as f:
        pickle.dump({
            "phase": "Phase 3 multispeed retention support expansion",
            "approach_speeds": APPROACH_SPEEDS,
            "dp_z_levels": DP_Z_LEVELS,
            "pitch_levels_deg": PITCH_LEVELS_DEG,
            "yaw_levels_deg": YAW_LEVELS_DEG,
            "nominals_per_speed": TRAIN_NOMINALS_PER_SPEED,
            "repeats": TRAIN_REPEATS,
            "perturbation_seed": TRAINING_PERTURBATION_SEED,
            "design": design,
            "training_rows": rows,
        }, f)


def plot_support(candidate_rows, design):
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
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.45), constrained_layout=True)
    colors = {1.25: "#009E73", 1.50: "#0072B2", 1.75: "#D55E00"}
    selected_ids = {int(row["candidate_index"]) for row in design}
    for speed in APPROACH_SPEEDS:
        group = [
            row for row in candidate_rows
            if np.isclose(row["task_approach_speed"], speed)
            and row["rollout_status"] == "lock_entry"
        ]
        selected = [
            row for row in group if int(row["candidate_index"]) in selected_ids
        ]
        axes[0].scatter(
            [row["entry_beta"] for row in group],
            [row["entry_dbeta"] for row in group],
            s=9, alpha=0.28, color=colors[speed], linewidths=0,
        )
        axes[0].scatter(
            [row["entry_beta"] for row in selected],
            [row["entry_dbeta"] for row in selected],
            s=22, facecolors="none", edgecolors=colors[speed], linewidths=0.8,
            label=f"{speed:.2f} m/s",
        )
        axes[1].scatter(
            [row["entry_vn"] for row in group],
            [row["entry_vt"] for row in group],
            s=9, alpha=0.28, color=colors[speed], linewidths=0,
        )
        axes[1].scatter(
            [row["entry_vn"] for row in selected],
            [row["entry_vt"] for row in selected],
            s=22, facecolors="none", edgecolors=colors[speed], linewidths=0.8,
        )
        axes[2].scatter(
            [row["pitch_cmd_deg"] for row in group],
            [row["capture_speed_cmd"] for row in group],
            s=10, color=colors[speed], alpha=0.55,
        )
    axes[0].set_xlabel(r"$\beta_G$ (rad)")
    axes[0].set_ylabel(r"$\dot\beta_G$ (rad/s)")
    axes[0].set_title("(a) Angular entry states")
    axes[0].legend(frameon=False)
    axes[1].set_xlabel(r"$v_{n,G}$ (m/s)")
    axes[1].set_ylabel(r"$v_{t,G}$ (m/s)")
    axes[1].set_title("(b) Velocity entry states")
    axes[2].set_xlabel("Commanded pitch (deg)")
    axes[2].set_ylabel(r"$\|v_{\rm capture}^d\|$ (m/s)")
    axes[2].set_title("(c) Speed-preserving grid")
    for ax in axes:
        ax.grid(color="0.88", linewidth=0.6)
    for extension in ("pdf", "png"):
        fig.savefig(
            os.path.join(PHASE2_RESULTS_DIR, f"{FIGURE_PREFIX}.{extension}"),
            bbox_inches="tight", dpi=300,
        )
    plt.close(fig)


def write_report(candidate_rows, design, training_rows=None):
    point_rows = [
        row for row in candidate_rows
        if np.isclose(row["dp_z_cmd"], 0.0)
        and np.isclose(row["pitch_cmd_deg"], 0.0)
        and np.isclose(row["yaw_cmd_deg"], 0.0)
    ]
    lines = [
        "# Phase-3 multispeed retention training support",
        "",
        "## Frozen protocol",
        "",
        f"- Task approach speeds: {', '.join(f'{v:.2f}' for v in APPROACH_SPEEDS)} m/s.",
        f"- Candidate grid per speed: {len(DP_Z_LEVELS)} height x "
        f"{len(PITCH_LEVELS_DEG)} pitch x {len(YAW_LEVELS_DEG)} yaw.",
        "- Every candidate preserves the task-level capture-speed magnitude exactly.",
        f"- Pre-contact feasibility: tension >= {TENSION_FLOOR_N:.2f} N and "
        f"reference thrust <= {THRUST_LIMIT_N:.1f} N.",
        f"- Training design: {TRAIN_NOMINALS_PER_SPEED} nominal conditions per "
        f"speed, selected only by nominal x_G diversity; {TRAIN_REPEATS} paired "
        "perturbations per condition.",
        f"- Training perturbation seed: {TRAINING_PERTURBATION_SEED}.",
        "",
        "## Feasibility scope",
        "",
        "- The pre-contact interval contains only samples before the first "
        "`geom_load` mode; the first loaded sample is excluded.",
        "- The 20 N threshold is a candidate-planning heuristic, not a claimed "
        "whole-task actuator limit. Full-horizon reference peaks are retained "
        "only as diagnostics.",
    ]
    for row in point_rows:
        lines.append(
            f"- HT-Point at {row['task_approach_speed']:.2f} m/s: pre-contact/"
            f"full-horizon reference thrust = {row['reference_thrust_max']:.2f}/"
            f"{row['reference_thrust_max_full']:.2f} N."
        )
    lines.extend([
        "",
        "## Candidate-map coverage",
        "",
    ])
    for speed in APPROACH_SPEEDS:
        group = [
            row for row in candidate_rows
            if np.isclose(row["task_approach_speed"], speed)
        ]
        entries = [row for row in group if row["rollout_status"] == "lock_entry"]
        selected = [
            row for row in design
            if np.isclose(row["task_approach_speed"], speed)
        ]
        lines.append(
            f"- {speed:.2f} m/s: {sum(row['feasible'] for row in group)}/"
            f"{len(group)} feasible, {len(entries)} lock entries, "
            f"{len(selected)} selected training conditions."
        )
    if training_rows is not None:
        lines.extend(["", "## Rigid-hook training outcomes", ""])
        for speed in APPROACH_SPEEDS:
            group = [
                row for row in training_rows
                if np.isclose(row["task_approach_speed"], speed)
            ]
            counts = {
                outcome: sum(row["event_outcome"] == outcome for row in group)
                for outcome in ("N", "E", "S")
            }
            lines.append(
                f"- {speed:.2f} m/s: N/E/S = "
                f"{counts['N']}/{counts['E']}/{counts['S']} "
                f"over {len(group)} trials."
            )
    os.makedirs(PHASE2_RESULTS_DIR, exist_ok=True)
    with open(REPORT_PATH, "w") as f:
        f.write("\n".join(lines) + "\n")


def run(map_only=False, fresh=False, reuse_map=False, refresh_design=False):
    os.makedirs(PHASE2_DATA_DIR, exist_ok=True)
    os.makedirs(PHASE2_RESULTS_DIR, exist_ok=True)
    normal_world, tangent_world, entry_basis_payload, _ = _nominal_contact_basis()
    if reuse_map:
        candidate_rows = _read_candidate_map()
        design = (
            select_training_design(candidate_rows)
            if refresh_design else _read_design()
        )
    else:
        if refresh_design:
            raise ValueError("--refresh-design requires --reuse-map")
        candidate_rows = build_candidate_map(
            normal_world, tangent_world, entry_basis_payload
        )
        design = select_training_design(candidate_rows)
    plot_support(candidate_rows, design)
    if map_only:
        write_report(candidate_rows, design)
        return candidate_rows, design, []
    if fresh and os.path.exists(CHECKPOINT_PATH):
        os.remove(CHECKPOINT_PATH)
    if refresh_design and not fresh:
        reused = _reuse_checkpoint_for_design(design)
        print(f"Reused {reused} rows under the refreshed design", flush=True)
    training_rows = run_training_trials(
        design,
        normal_world,
        tangent_world,
        entry_basis_payload,
        resume=not fresh,
    )
    write_report(candidate_rows, design, training_rows)
    return candidate_rows, design, training_rows


def main():
    parser = argparse.ArgumentParser(
        description="Build the speed-preserving multispeed retention training set"
    )
    parser.add_argument("--map-only", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument(
        "--reuse-map", action="store_true",
        help="Reuse the frozen candidate map and training design",
    )
    parser.add_argument(
        "--refresh-design", action="store_true",
        help="Reselect by x_G diversity and reuse matching checkpoint rows",
    )
    args = parser.parse_args()
    run(
        map_only=args.map_only,
        fresh=args.fresh,
        reuse_map=args.reuse_map,
        refresh_design=args.refresh_design,
    )


if __name__ == "__main__":
    main()
