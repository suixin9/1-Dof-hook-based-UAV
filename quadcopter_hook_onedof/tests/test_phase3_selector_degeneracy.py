import argparse
import csv
import os
import pickle
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from quadcopter_hook_onedof.planning.post_capture_policy import (
    apply_common_post_capture_policy,
)
from quadcopter_hook_onedof.planning.retention_multispeed import (
    APPROACH_SPEEDS,
    SpeedPreservingCommand,
    TRAIN_REPEATS,
    TRAINING_PERTURBATION_SEED,
)
from quadcopter_hook_onedof.planning.retention_selector import (
    RETENTION_STATE_FEATURES,
    select_ranked_candidate,
)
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
    DT,
    _make_initial_perturbation,
)
from quadcopter_hook_onedof.tests.test_phase3_multispeed_training import (
    _read_candidate_map,
    build_multispeed_reference,
)
from quadcopter_hook_onedof.tests.test_phase3_retention_selector import (
    rollout_to_lock_entry,
)


MODEL_PATH = os.path.join(
    PHASE2_DATA_DIR, "simu_phase3_multispeed_retention_scorer.pickle"
)
ROLLOUT_ROWS_PATH = os.path.join(
    PHASE2_DATA_DIR, "phase3_selector_degeneracy_rollouts.csv"
)
SELECTIONS_PATH = os.path.join(
    PHASE2_DATA_DIR, "phase3_selector_degeneracy_selections.csv"
)
OUTCOME_ROWS_PATH = os.path.join(
    PHASE2_DATA_DIR, "phase3_selector_degeneracy_outcomes.csv"
)
CHECKPOINT_PATH = os.path.join(
    PHASE2_DATA_DIR, "simu_phase3_selector_degeneracy.pickle"
)
REPORT_PATH = os.path.join(
    PHASE2_RESULTS_DIR, "phase3_selector_degeneracy_report.md"
)
FIGURE_PREFIX = "phase3_selector_degeneracy"
SCORE_TOLERANCE = 0.01
FIXED_OFFSETS_M = (0.0, 0.010, 0.015, 0.020)
METHOD_ORDER = (
    "HT-Point",
    "HT-Offset",
    "HT-Offset-15",
    "HT-Offset-20",
    "HT-Retention",
)


def _load_scorer():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)["scorer"]


def _perturbations():
    rng = np.random.default_rng(TRAINING_PERTURBATION_SEED)
    return [_make_initial_perturbation(rng) for _ in range(TRAIN_REPEATS)]


def _command_from_row(row):
    return SpeedPreservingCommand(
        approach_speed=float(row["task_approach_speed"]),
        dp_z=float(row["dp_z_cmd"]),
        pitch_deg=float(row["pitch_cmd_deg"]),
        yaw_deg=float(row["yaw_cmd_deg"]),
    )


def _command_key(command):
    return tuple(round(value, 12) for value in command.key())


def _rollout_key(row):
    return (
        round(float(row["task_approach_speed"]), 12),
        int(row["repeat_idx"]),
        int(row["candidate_index"]),
    )


def _load_checkpoint(fresh):
    if fresh or not os.path.exists(CHECKPOINT_PATH):
        return {"rollout_rows": [], "outcome_rows": []}
    with open(CHECKPOINT_PATH, "rb") as f:
        saved = pickle.load(f)
    if (
        saved.get("perturbation_seed") != TRAINING_PERTURBATION_SEED
        or saved.get("repeats") != TRAIN_REPEATS
    ):
        raise ValueError("Existing degeneracy checkpoint has another protocol")
    return {
        "rollout_rows": list(saved.get("rollout_rows", [])),
        "outcome_rows": list(saved.get("outcome_rows", [])),
    }


def _save_checkpoint(rollout_rows, outcome_rows):
    with open(CHECKPOINT_PATH, "wb") as f:
        pickle.dump({
            "phase": "Phase 3 selector degeneracy development audit",
            "perturbation_seed": TRAINING_PERTURBATION_SEED,
            "repeats": TRAIN_REPEATS,
            "score_tolerance": SCORE_TOLERANCE,
            "common_post_policy": True,
            "rollout_rows": rollout_rows,
            "outcome_rows": outcome_rows,
        }, f)


def run_perturbed_rollouts(saved, normal_world, tangent_world,
                           entry_basis_payload):
    scorer = _load_scorer()
    candidate_map = _read_candidate_map()
    perturbations = _perturbations()
    rows = list(saved["rollout_rows"])
    complete = {_rollout_key(row) for row in rows}
    for speed in APPROACH_SPEEDS:
        candidates = [
            row for row in candidate_map
            if np.isclose(row["task_approach_speed"], speed)
        ]
        for repeat_idx, perturbation in enumerate(perturbations):
            print(
                f"selector rollout v={speed:.2f} repeat={repeat_idx + 1}/"
                f"{TRAIN_REPEATS}", flush=True,
            )
            for candidate in candidates:
                key = (round(float(speed), 12), repeat_idx,
                       int(candidate["candidate_index"]))
                if key in complete:
                    continue
                row = {
                    "task_approach_speed": float(speed),
                    "repeat_idx": repeat_idx,
                    "candidate_index": int(candidate["candidate_index"]),
                    "dp_z_cmd": float(candidate["dp_z_cmd"]),
                    "pitch_cmd_deg": float(candidate["pitch_cmd_deg"]),
                    "yaw_cmd_deg": float(candidate["yaw_cmd_deg"]),
                    "capture_speed_cmd": float(candidate["capture_speed_cmd"]),
                    "feasible": bool(candidate["feasible"]),
                    "hook_jerk_cost": float(candidate["hook_jerk_cost"]),
                }
                if candidate["feasible"]:
                    reference = build_multispeed_reference(
                        _command_from_row(candidate), normal_world, tangent_world
                    )
                    rollout = rollout_to_lock_entry(
                        reference,
                        entry_basis_payload,
                        perturbation=perturbation,
                    )
                else:
                    rollout = {"status": "infeasible_reference", "entry_state": None}
                state = rollout["entry_state"]
                values = (
                    state.as_array() if state is not None else np.full(4, np.nan)
                )
                row.update({
                    "rollout_status": rollout["status"],
                    **{
                        feature: float(value)
                        for feature, value in zip(RETENTION_STATE_FEATURES, values)
                    },
                    "retention_score": (
                        scorer.score_state(values) if state is not None else -1.0
                    ),
                })
                rows.append(row)
                complete.add(key)
            _save_checkpoint(rows, saved["outcome_rows"])
    rows = sorted(rows, key=_rollout_key)
    _write_feature_csv(rows, ROLLOUT_ROWS_PATH)
    return rows


def select_commands(rows):
    selections = []
    for speed in APPROACH_SPEEDS:
        for repeat_idx in range(TRAIN_REPEATS):
            group = [
                row for row in rows
                if np.isclose(row["task_approach_speed"], speed)
                and int(row["repeat_idx"]) == repeat_idx
            ]
            selected = select_ranked_candidate(
                group, score_tolerance=SCORE_TOLERANCE
            )
            if selected is None:
                raise RuntimeError(
                    f"No selection at {speed:.2f} m/s repeat {repeat_idx}"
                )
            selections.append({
                key: selected[key] for key in (
                    "task_approach_speed",
                    "repeat_idx",
                    "candidate_index",
                    "dp_z_cmd",
                    "pitch_cmd_deg",
                    "yaw_cmd_deg",
                    "capture_speed_cmd",
                    "retention_score",
                    *RETENTION_STATE_FEATURES,
                )
            })
    _write_feature_csv(selections, SELECTIONS_PATH)
    return selections


def _method_commands(speed, selected):
    commands = {
        "HT-Point": SpeedPreservingCommand(speed, 0.0, 0.0, 0.0),
        "HT-Offset": SpeedPreservingCommand(speed, 0.010, 0.0, 0.0),
        "HT-Offset-15": SpeedPreservingCommand(speed, 0.015, 0.0, 0.0),
        "HT-Offset-20": SpeedPreservingCommand(speed, 0.020, 0.0, 0.0),
        "HT-Retention": _command_from_row(selected),
    }
    return commands


def run_outcomes(saved, selections, normal_world, tangent_world,
                 entry_basis_payload):
    perturbations = _perturbations()
    rows = list(saved["outcome_rows"])
    complete = {
        (round(float(row["task_approach_speed"]), 12),
         int(row["repeat_idx"]), row["method"])
        for row in rows
    }
    for selected in selections:
        speed = float(selected["task_approach_speed"])
        repeat_idx = int(selected["repeat_idx"])
        commands = _method_commands(speed, selected)
        cache = {}
        for method in METHOD_ORDER:
            key = (round(speed, 12), repeat_idx, method)
            if key in complete:
                continue
            command = commands[method]
            command_key = _command_key(command)
            if command_key not in cache:
                print(
                    f"degeneracy outcome v={speed:.2f} "
                    f"repeat={repeat_idx + 1}/{TRAIN_REPEATS} "
                    f"dz={1000.0 * command.dp_z:+.0f}mm "
                    f"pitch={command.pitch_deg:+.0f} yaw={command.yaw_deg:+.0f}",
                    flush=True,
                )
                reference = build_multispeed_reference(
                    command, normal_world, tangent_world
                )
                reference = apply_common_post_capture_policy(reference, dt=DT)
                cache[command_key] = run_reference_phase2(
                    reference,
                    perturbation=perturbations[repeat_idx],
                    case_id=(
                        f"phase3deg_v{int(round(100 * speed)):03d}_"
                        f"r{repeat_idx:02d}_dz{int(round(1000 * command.dp_z)):+03d}"
                    ),
                    entry_basis_payload=entry_basis_payload,
                )["features"]
            item = dict(cache[command_key])
            item.update({
                "method": method,
                "task_approach_speed": speed,
                "repeat_idx": repeat_idx,
                "dp_z_cmd": command.dp_z,
                "pitch_cmd_deg": command.pitch_deg,
                "yaw_cmd_deg": command.yaw_deg,
                "capture_speed_cmd": float(np.linalg.norm(
                    command.capture_velocity()
                )),
                "development_seed": TRAINING_PERTURBATION_SEED,
                "post_capture_policy": "preserve_then_c3_lift_completion",
            })
            rows.append(item)
            complete.add(key)
        _save_checkpoint(saved["rollout_rows"], rows)
    rows = sorted(rows, key=lambda row: (
        float(row["task_approach_speed"]),
        int(row["repeat_idx"]),
        METHOD_ORDER.index(row["method"]),
    ))
    _write_feature_csv(rows, OUTCOME_ROWS_PATH)
    return rows


def _outcome_counts(rows):
    return Counter(row["event_outcome"] for row in rows)


def write_report(selections, outcomes):
    lines = [
        "# Phase-3 selector degeneracy audit",
        "",
        "- Development perturbations: the eight paired training perturbations.",
        "- Per-trial HT-Retention selection uses the frozen candidate grid, "
        "rigid-hook entry rollout, and frozen multispeed scorer.",
        "- Outcome comparisons use the common post-contact completion policy.",
        "- HT-Offset fixes dz=+10 mm, pitch=0 deg, yaw=0 deg at the same task "
        "speed.",
        "",
        "## Selection distribution",
        "",
    ]
    for speed in APPROACH_SPEEDS:
        group = [
            row for row in selections
            if np.isclose(row["task_approach_speed"], speed)
        ]
        command_counts = Counter(
            (
                round(1000.0 * float(row["dp_z_cmd"])),
                round(float(row["pitch_cmd_deg"])),
                round(float(row["yaw_cmd_deg"])),
            )
            for row in group
        )
        fixed_count = command_counts.get((10, 0, 0), 0)
        lines.append(
            f"- {speed:.2f} m/s: fixed +10 mm command selected "
            f"{fixed_count}/{len(group)}; unique commands={len(command_counts)}; "
            f"commands={dict(command_counts)}."
        )
    lines.extend(["", "## Rigid-hook development outcomes", ""])
    for speed in APPROACH_SPEEDS:
        lines.append(f"### {speed:.2f} m/s")
        lines.append("")
        for method in METHOD_ORDER:
            group = [
                row for row in outcomes
                if np.isclose(row["task_approach_speed"], speed)
                and row["method"] == method
            ]
            counts = _outcome_counts(group)
            penetration = np.asarray([
                float(row["max_penetration_depth"]) for row in group
            ])
            hook_contact = sum(
                row["first_contact_kind"] == "hook_hook" for row in group
            )
            lines.append(
                f"- {method}: N/E/S={counts.get('N', 0)}/"
                f"{counts.get('E', 0)}/{counts.get('S', 0)}, "
                f"hook-hook first contact={hook_contact}/{len(group)}, "
                f"max penetration median/max={1000.0 * np.median(penetration):.2f}/"
                f"{1000.0 * np.max(penetration):.2f} mm."
            )
        lines.append("")
    offset_rows = [row for row in outcomes if row["method"] == "HT-Offset"]
    retention_rows = [
        row for row in outcomes if row["method"] == "HT-Retention"
    ]
    offset_by_key = {
        (float(row["task_approach_speed"]), int(row["repeat_idx"])): row
        for row in offset_rows
    }
    retention_by_key = {
        (float(row["task_approach_speed"]), int(row["repeat_idx"])): row
        for row in retention_rows
    }
    offset_to_retention = Counter()
    for key, offset in offset_by_key.items():
        retention = retention_by_key[key]
        offset_success = offset["event_outcome"] == "S"
        retention_success = retention["event_outcome"] == "S"
        offset_to_retention[(offset_success, retention_success)] += 1
    fixed_selections = sum(
        np.isclose(row["dp_z_cmd"], 0.010)
        and np.isclose(row["pitch_cmd_deg"], 0.0)
        and np.isclose(row["yaw_cmd_deg"], 0.0)
        for row in selections
    )
    lines.extend([
        "## Degeneracy decision",
        "",
        f"- HT-Retention equals the fixed HT-Offset command in "
        f"{fixed_selections}/{len(selections)} paired development cases.",
        f"- Paired sustained outcomes (HT-Offset, HT-Retention): "
        f"00={offset_to_retention[(False, False)]}, "
        f"01={offset_to_retention[(False, True)]}, "
        f"10={offset_to_retention[(True, False)]}, "
        f"11={offset_to_retention[(True, True)]}.",
        "- **Decision: HT-Offset is mandatory in the final main comparison.**",
        "- The present development evidence does not support claiming that "
        "online retention-aware selection outperforms the fixed +10 mm rule. "
        "That question is deferred to the untouched independent dataset.",
        "- Recommended final main methods: COM+Offset, HT-Point, HT-Offset, and "
        "HT-Retention; raw COM remains a supplementary reference.",
        "- This is a development audit, not independent final evidence. Its role "
        "is to decide whether HT-Offset must be retained as a strong baseline.",
    ])
    with open(REPORT_PATH, "w") as f:
        f.write("\n".join(lines) + "\n")


def plot(selections, outcomes):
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
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.45), constrained_layout=True)
    colors = {1.25: "#009E73", 1.50: "#0072B2", 1.75: "#D55E00"}
    for speed in APPROACH_SPEEDS:
        group = [
            row for row in selections
            if np.isclose(row["task_approach_speed"], speed)
        ]
        axes[0].scatter(
            [1000.0 * row["dp_z_cmd"] for row in group],
            [row["pitch_cmd_deg"] for row in group],
            marker="o", s=28, alpha=0.75, color=colors[speed],
            label=f"{speed:.2f} m/s",
        )
    x = np.arange(len(METHOD_ORDER))
    sustained = [
        sum(row["event_outcome"] == "S" for row in outcomes
            if row["method"] == method) / (len(APPROACH_SPEEDS) * TRAIN_REPEATS)
        for method in METHOD_ORDER
    ]
    axes[1].bar(x, sustained, color=["#777777", "#0072B2", "#56B4E9", "#CC79A7", "#D55E00"])
    axes[1].set_xticks(x, ["Point", "+10", "+15", "+20", "Score"])
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_ylabel("Sustained-capture rate")
    axes[1].set_title("(b) Development outcomes")
    axes[0].axvline(10.0, color="0.35", linestyle="--", linewidth=0.8)
    axes[0].set_xlabel("Selected height offset (mm)")
    axes[0].set_ylabel("Selected pitch (deg)")
    axes[0].set_title("(a) Per-perturbation selections")
    axes[0].legend(frameon=False)
    for axis in axes:
        axis.grid(color="0.88", linewidth=0.6, axis="y")
    for extension in ("pdf", "png"):
        fig.savefig(
            os.path.join(PHASE2_RESULTS_DIR, f"{FIGURE_PREFIX}.{extension}"),
            bbox_inches="tight", dpi=300,
        )
    plt.close(fig)


def run(fresh=False, selection_only=False):
    os.makedirs(PHASE2_DATA_DIR, exist_ok=True)
    os.makedirs(PHASE2_RESULTS_DIR, exist_ok=True)
    saved = _load_checkpoint(fresh)
    normal_world, tangent_world, entry_basis_payload, _ = (
        _nominal_contact_basis()
    )
    rollout_rows = run_perturbed_rollouts(
        saved, normal_world, tangent_world, entry_basis_payload
    )
    selections = select_commands(rollout_rows)
    if selection_only:
        return rollout_rows, selections, []
    saved["rollout_rows"] = rollout_rows
    outcomes = run_outcomes(
        saved, selections, normal_world, tangent_world, entry_basis_payload
    )
    _save_checkpoint(rollout_rows, outcomes)
    write_report(selections, outcomes)
    plot(selections, outcomes)
    print(f"Saved report to: {REPORT_PATH}")
    return rollout_rows, selections, outcomes


def main():
    parser = argparse.ArgumentParser(
        description="Audit whether retention selection degenerates to +10 mm"
    )
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--selection-only", action="store_true")
    args = parser.parse_args()
    run(fresh=args.fresh, selection_only=args.selection_only)


if __name__ == "__main__":
    main()
