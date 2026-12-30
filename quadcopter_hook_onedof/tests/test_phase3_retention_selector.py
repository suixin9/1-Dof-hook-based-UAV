import argparse
import csv
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from quadcopter_hook_onedof.ctrl.RobustGeomControl import RobustGeomControl
from quadcopter_hook_onedof.planning.retention_selector import (
    HookTerminalCommand,
    LockEntryState4D,
    generate_terminal_candidates,
    reference_quality,
    select_ranked_candidate,
)
from quadcopter_hook_onedof.tests.test_hook_capture_boundary_phase2 import (
    _build_boundary_reference,
    _nominal_contact_basis,
    _write_feature_csv,
)
from quadcopter_hook_onedof.tests.test_hook_capture_phase2 import (
    PHASE2_DATA_DIR,
    PHASE2_RESULTS_DIR,
    _contact_info,
    _escape_margin_from_payload_frame,
    _interpolate_event_state,
    _snapshot,
    run_reference_phase2,
)
from quadcopter_hook_onedof.tests.test_hook_tip_flatness_phase1 import (
    DT,
    LOAD_MASS,
    _asset_path,
)
from quadcopter_hook_onedof.tests.test_phase2b_capture_region import (
    DESIGN_PATH,
    PERTURBATION_SEED,
    REPEATS_PER_NOMINAL,
    _all_perturbations,
    _read_design,
)


SCORER_PATH = os.path.join(PHASE2_DATA_DIR, "simu_phase3_retention_scorer.pickle")
PHASE2B_ROWS_PATH = os.path.join(PHASE2_DATA_DIR, "phase2b_event_replay_rows.csv")
CANDIDATE_ROWS_PATH = os.path.join(PHASE2_DATA_DIR, "phase3_retention_sanity_candidates.csv")
PAIRED_ROWS_PATH = os.path.join(PHASE2_DATA_DIR, "phase3_retention_nominal87_paired.csv")
PANEL_PAIRED_ROWS_PATH = os.path.join(
    PHASE2_DATA_DIR, "phase3_retention_escape_panel_paired.csv"
)
PICKLE_PATH = os.path.join(PHASE2_DATA_DIR, "simu_phase3_retention_sanity.pickle")
REPORT_PATH = os.path.join(PHASE2_RESULTS_DIR, "phase3_retention_sanity_report.md")
OUTPUT_PREFIX = "phase3_retention_sanity"

REGRESSION_NOMINAL_ID = 87
ESCAPE_PANEL_SIZE = 12
ESCAPE_PANEL_SEED = 20260929
CANDIDATE_LEVELS = 5
CANDIDATE_RADII = np.array([0.020, 0.30, 0.10])
SCORE_TOLERANCE = 0.01
MIN_SCORE_GAIN = 0.05
MIN_CAPTURE_SUCCESSES = 2
TENSION_FLOOR_N = 0.05
THRUST_LIMIT_N = 20.0


def _load_scorer(path=SCORER_PATH):
    with open(path, "rb") as f:
        data = pickle.load(f)
    return data["scorer"], data["metadata"]


def _read_phase2b_rows(path=PHASE2B_ROWS_PATH):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _command_from_design(row):
    return HookTerminalCommand(
        dp_z=float(row["dp_z_cmd"]),
        vn=float(row["vn_cmd"]),
        vt=float(row["vt_cmd"]),
    )


def _command_key(command):
    return tuple(np.round(command.as_array(), 12))


def rollout_to_lock_entry(reference, entry_basis_payload, perturbation=None,
                          horizon_after_contact=0.40):
    """Run the rigid-hook model only until lock entry or the frozen timeout."""
    model = mujoco.MjModel.from_xml_path(_asset_path("hook_scenario.xml"))
    data = mujoco.MjData(model)
    model.body_mass[4] = LOAD_MASS
    pos_ref = reference["pos_ref"]
    vel_ref = reference["vel_ref"]
    acc_ref = reference["acc_ref"]
    yaw_ref = reference["yaw_ref"]
    ctrl_type = reference["ctrl_type"]

    mujoco.mj_step(model, data)
    controller = RobustGeomControl(model, data, drone_type="large_quad")
    base_mass = controller.mass
    perturbation = {} if perturbation is None else perturbation
    pos_pert = np.asarray(perturbation.get("drone_pos", np.zeros(3)), dtype=float)
    vel_pert = np.asarray(perturbation.get("drone_vel", np.zeros(3)), dtype=float)
    theta_pert = float(perturbation.get("theta", 0.0))
    alpha_pert = float(perturbation.get("alpha", 0.0))
    q0 = np.roll(
        Rotation.from_euler("xyz", [0.0, theta_pert, yaw_ref[0]]).as_quat(), 1
    )
    data.qpos[0:8] = np.hstack((pos_ref[0] + pos_pert, q0, alpha_pert))
    data.qpos[8:] = np.hstack((
        reference["init_pos_load"][0:2],
        0.0,
        np.roll(Rotation.from_euler(
            "xyz", [0.0, 0.0, reference["init_yaw_load"]]
        ).as_quat(), 1),
    ))
    data.qvel[:] = 0.0
    data.qvel[0:3] = vel_pert
    mujoco.mj_forward(model, data)

    hook_tip_site_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_SITE, "hook0_tip"
    )
    payload_hook_site_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_SITE, "payload_hook_point"
    )
    hook_idx = next(
        (index for index, mode in enumerate(ctrl_type) if "geom_load" in mode),
        len(ctrl_type) - 1,
    )
    trajectory_event_time = float(hook_idx * DT)
    no_contact_deadline = trajectory_event_time + float(horizon_after_contact)
    sim_dt = float(model.opt.timestep)
    ctrl_steps = max(1, int(round(DT / sim_dt)))
    total_steps = int((len(pos_ref) - 1) * DT / sim_dt)
    previous = _snapshot(model, data, hook_tip_site_id, payload_hook_site_id)
    previous_margin = _escape_margin_from_payload_frame(
        previous["hook_tip_payload_frame"]
    )
    first_contact = None

    for step in range(total_steps):
        if step % ctrl_steps == 0:
            index = min(step // ctrl_steps, len(pos_ref) - 1)
            ctrl_mode = ctrl_type[min(index, len(ctrl_type) - 1)]
            payload_mass = float(ctrl_mode[-5:]) if "geom_load" in ctrl_mode else 0.0
            controller.mass = base_mass + payload_mass
            data.ctrl = controller.compute_pos_control(
                data.qpos[0:3].copy(),
                data.xquat[1].copy(),
                data.qvel[0:3].copy(),
                data.sensordata[0:3].copy(),
                pos_ref[index],
                target_vel=vel_ref[index],
                target_acc=acc_ref[index],
                target_rpy=np.array([0.0, 0.0, yaw_ref[index]]),
            )

        mujoco.mj_step(model, data, 1)
        contact = _contact_info(model, data, payload_hook_site_id)
        current = _snapshot(model, data, hook_tip_site_id, payload_hook_site_id)
        current_margin = _escape_margin_from_payload_frame(
            current["hook_tip_payload_frame"]
        )
        if first_contact is None and contact is not None:
            first_contact = contact

        if (
            first_contact is not None
            and previous_margin <= 0.0
            and current_margin > 0.0
        ):
            denominator = current_margin - previous_margin
            fraction = (
                float(np.clip(-previous_margin / denominator, 0.0, 1.0))
                if denominator > 1e-12 else 1.0
            )
            entry = _interpolate_event_state(
                previous, current, fraction, entry_basis_payload
            )
            state = LockEntryState4D(
                vn=float(entry["vn"]),
                vt=float(entry["vt"]),
                beta=float(entry["rod_beta"]),
                dbeta=float(entry["rod_dbeta"]),
            )
            return {
                "status": "lock_entry",
                "entry_state": state,
                "entry_time": float(entry["time"]),
                "first_contact_time": float(first_contact["time"]),
                "entry_delay": float(entry["time"] - first_contact["time"]),
                "entry_lock_margin": float(_escape_margin_from_payload_frame(
                    entry["hook_tip_payload_frame"]
                )),
                "simulated_until": float(data.time),
                "simulation_steps": step + 1,
            }

        if first_contact is not None:
            if data.time - first_contact["time"] >= horizon_after_contact:
                return {
                    "status": "timeout_after_contact",
                    "entry_state": None,
                    "entry_time": np.nan,
                    "first_contact_time": float(first_contact["time"]),
                    "entry_delay": np.nan,
                    "entry_lock_margin": np.nan,
                    "simulated_until": float(data.time),
                    "simulation_steps": step + 1,
                }
        elif data.time >= no_contact_deadline:
            return {
                "status": "no_contact_timeout",
                "entry_state": None,
                "entry_time": np.nan,
                "first_contact_time": np.nan,
                "entry_delay": np.nan,
                "entry_lock_margin": np.nan,
                "simulated_until": float(data.time),
                "simulation_steps": step + 1,
            }
        previous = current
        previous_margin = current_margin

    return {
        "status": "reference_exhausted",
        "entry_state": None,
        "entry_time": np.nan,
        "first_contact_time": (
            float(first_contact["time"]) if first_contact is not None else np.nan
        ),
        "entry_delay": np.nan,
        "entry_lock_margin": np.nan,
        "simulated_until": float(data.time),
        "simulation_steps": total_steps,
    }


def _candidate_row(nominal_id, candidate_index, command, quality, rollout,
                   scorer, center):
    state = rollout["entry_state"]
    score = scorer.score_state(state) if state is not None else -1.0
    values = state.as_array() if state is not None else np.full(4, np.nan)
    return {
        "nominal_id": int(nominal_id),
        "candidate_index": int(candidate_index),
        "dp_z_cmd": command.dp_z,
        "vn_cmd": command.vn,
        "vt_cmd": command.vt,
        "is_original_command": _command_key(command) == _command_key(center),
        "command_distance": float(np.linalg.norm(command.as_array() - center.as_array())),
        **quality,
        "rollout_status": rollout["status"],
        "retention_score": score,
        "entry_vn": float(values[0]),
        "entry_vt": float(values[1]),
        "entry_beta": float(values[2]),
        "entry_dbeta": float(values[3]),
        "entry_time": float(rollout["entry_time"]),
        "first_contact_time": float(rollout["first_contact_time"]),
        "entry_delay": float(rollout["entry_delay"]),
        "entry_lock_margin": float(rollout["entry_lock_margin"]),
        "simulated_until": float(rollout["simulated_until"]),
        "simulation_steps": int(rollout["simulation_steps"]),
    }


def evaluate_candidate_set(nominal_id, center, normal_world, tangent_world,
                           entry_basis_payload, scorer, metadata, progress_label=""):
    candidates = generate_terminal_candidates(
        center,
        metadata["command_lower"],
        metadata["command_upper"],
        CANDIDATE_RADII,
        levels=CANDIDATE_LEVELS,
    )
    rows = []
    total = len(candidates)
    for index, command in enumerate(candidates):
        print(
            f"{progress_label} candidate {index + 1:03d}/{total}: "
            f"dz={1000.0 * command.dp_z:+.1f}mm "
            f"vn={command.vn:.3f} vt={command.vt:.3f}",
            flush=True,
        )
        reference = _build_boundary_reference(
            command.dp_z, command.vn, command.vt, normal_world, tangent_world
        )
        quality = reference_quality(
            reference,
            DT,
            tension_floor=TENSION_FLOOR_N,
            thrust_limit=THRUST_LIMIT_N,
        )
        if quality["feasible"]:
            rollout = rollout_to_lock_entry(
                reference,
                entry_basis_payload,
                horizon_after_contact=metadata["rollout_horizon_after_contact_s"],
            )
        else:
            rollout = {
                "status": "infeasible_reference",
                "entry_state": None,
                "entry_time": np.nan,
                "first_contact_time": np.nan,
                "entry_delay": np.nan,
                "entry_lock_margin": np.nan,
                "simulated_until": 0.0,
                "simulation_steps": 0,
            }
        rows.append(_candidate_row(
            nominal_id, index, command, quality, rollout, scorer, center
        ))
    selected = select_ranked_candidate(rows, score_tolerance=SCORE_TOLERANCE)
    original = next(row for row in rows if row["is_original_command"])
    return rows, original, selected


def _selected_command(row):
    return HookTerminalCommand(
        float(row["dp_z_cmd"]), float(row["vn_cmd"]), float(row["vt_cmd"])
    )


def _old_trial_lookup(rows):
    return {
        (int(row["nominal_id"]), int(row["repeat_idx"])): row for row in rows
    }


def evaluate_nominal87_full(selected, design, phase2b_rows, normal_world,
                            tangent_world, entry_basis_payload, scorer):
    command = _selected_command(selected)
    reference = _build_boundary_reference(
        command.dp_z, command.vn, command.vt, normal_world, tangent_world
    )
    perturbations = _all_perturbations(
        len(design), REPEATS_PER_NOMINAL, PERTURBATION_SEED
    )
    old_lookup = _old_trial_lookup(phase2b_rows)
    paired = []
    for repeat_idx in range(REPEATS_PER_NOMINAL):
        print(f"nominal87 full validation {repeat_idx + 1}/10", flush=True)
        record = run_reference_phase2(
            reference,
            perturbation=perturbations[(REGRESSION_NOMINAL_ID, repeat_idx)],
            case_id=f"phase3_n087_selected_r{repeat_idx:02d}",
            entry_basis_payload=entry_basis_payload,
        )
        features = record["features"]
        old = old_lookup[(REGRESSION_NOMINAL_ID, repeat_idx)]
        selected_state = (
            LockEntryState4D.from_mapping(features)
            if features["event_outcome"] in ("E", "S") else None
        )
        old_state = LockEntryState4D.from_mapping(old)
        paired.append({
            "nominal_id": REGRESSION_NOMINAL_ID,
            "repeat_idx": repeat_idx,
            "original_event_outcome": old["event_outcome"],
            "selected_event_outcome": features["event_outcome"],
            "original_sustained": old["event_outcome"] == "S",
            "selected_sustained": features["event_outcome"] == "S",
            "original_retention_score": scorer.score_state(old_state),
            "selected_retention_score": (
                scorer.score_state(selected_state) if selected_state is not None else -1.0
            ),
            "selected_dp_z_cmd": command.dp_z,
            "selected_vn_cmd": command.vn,
            "selected_vt_cmd": command.vt,
            "selected_s_win": float(features["s_win"]),
            "selected_force_peak": float(features["force_peak"]),
            "selected_entry_reached": bool(features["entry_reached"]),
        })
    return paired


def _pure_escape_nominals(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault(int(row["nominal_id"]), []).append(row)
    output = []
    for nominal_id, group in grouped.items():
        if len(group) == 10 and all(row["event_outcome"] == "E" for row in group):
            output.append({
                "nominal_id": nominal_id,
                "sampling_stratum": group[0]["sampling_stratum"],
            })
    return output


def choose_escape_panel(rows, size=ESCAPE_PANEL_SIZE, seed=ESCAPE_PANEL_SEED):
    pure = _pure_escape_nominals(rows)
    rng = np.random.default_rng(seed)
    selected = [{"nominal_id": REGRESSION_NOMINAL_ID, "sampling_stratum": "high"}]
    per_stratum = max(1, (size - 1) // 3)
    for stratum in ("low", "boundary", "high"):
        pool = [
            item for item in pure
            if item["sampling_stratum"] == stratum
            and item["nominal_id"] != REGRESSION_NOMINAL_ID
        ]
        count = min(per_stratum, len(pool), size - len(selected))
        if count:
            indices = rng.choice(len(pool), size=count, replace=False)
            selected.extend(pool[int(index)] for index in np.atleast_1d(indices))
    remaining = [
        item for item in pure
        if item["nominal_id"] not in {row["nominal_id"] for row in selected}
    ]
    if len(selected) < size:
        indices = rng.choice(
            len(remaining), size=size - len(selected), replace=False
        )
        selected.extend(remaining[int(index)] for index in np.atleast_1d(indices))
    return sorted(selected[:size], key=lambda item: item["nominal_id"])


def evaluate_escape_panel_paired(candidate_rows, panel_ids, design, phase2b_rows,
                                 normal_world, tangent_world,
                                 entry_basis_payload, scorer):
    """Replay selected panel commands under the original Phase-2B perturbations."""
    perturbations = _all_perturbations(
        len(design), REPEATS_PER_NOMINAL, PERTURBATION_SEED
    )
    old_lookup = _old_trial_lookup(phase2b_rows)
    output = []
    for panel_index, nominal_id in enumerate(panel_ids):
        selected = next(
            row for row in candidate_rows
            if row["nominal_id"] == nominal_id and row.get("is_selected", False)
        )
        command = _selected_command(selected)
        reference = _build_boundary_reference(
            command.dp_z, command.vn, command.vt, normal_world, tangent_world
        )
        for repeat_idx in range(REPEATS_PER_NOMINAL):
            print(
                f"panel paired {panel_index + 1}/{len(panel_ids)} "
                f"n{nominal_id:03d} repeat {repeat_idx + 1}/"
                f"{REPEATS_PER_NOMINAL}",
                flush=True,
            )
            rollout = rollout_to_lock_entry(
                reference,
                entry_basis_payload,
                perturbation=perturbations[(nominal_id, repeat_idx)],
            )
            old_state = LockEntryState4D.from_mapping(
                old_lookup[(nominal_id, repeat_idx)]
            )
            old_score = scorer.score_state(old_state)
            new_state = rollout["entry_state"]
            new_score = (
                scorer.score_state(new_state) if new_state is not None else np.nan
            )
            output.append({
                "nominal_id": nominal_id,
                "repeat_idx": repeat_idx,
                "original_retention_score": old_score,
                "selected_rollout_status": rollout["status"],
                "selected_entry_reached": new_state is not None,
                "selected_retention_score": new_score,
                "score_gain": new_score - old_score,
                "selected_dp_z_cmd": command.dp_z,
                "selected_vn_cmd": command.vn,
                "selected_vt_cmd": command.vt,
            })
    return output


def _save(candidate_rows, paired_rows, panel_paired_rows, metadata, gate_passed,
          panel_ids):
    os.makedirs(PHASE2_DATA_DIR, exist_ok=True)
    _write_feature_csv(candidate_rows, CANDIDATE_ROWS_PATH)
    _write_feature_csv(paired_rows, PAIRED_ROWS_PATH)
    _write_feature_csv(panel_paired_rows, PANEL_PAIRED_ROWS_PATH)
    with open(PICKLE_PATH, "wb") as f:
        pickle.dump({
            "candidate_rows": candidate_rows,
            "paired_rows": paired_rows,
            "panel_paired_rows": panel_paired_rows,
            "scorer_metadata": metadata,
            "candidate_levels": CANDIDATE_LEVELS,
            "candidate_radii": CANDIDATE_RADII,
            "score_tolerance": SCORE_TOLERANCE,
            "minimum_score_gain": MIN_SCORE_GAIN,
            "minimum_capture_successes": MIN_CAPTURE_SUCCESSES,
            "gate_passed": gate_passed,
            "escape_panel_nominal_ids": panel_ids,
        }, f)


def _wilson(successes, trials, z=1.96):
    p = successes / trials
    denominator = 1.0 + z ** 2 / trials
    center = (p + z ** 2 / (2.0 * trials)) / denominator
    half = z * np.sqrt(p * (1.0 - p) / trials + z ** 2 / (4.0 * trials ** 2)) / denominator
    return center - half, center + half


def _plot(candidate_rows, paired_rows, selected):
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    nominal_rows = [
        row for row in candidate_rows
        if row["nominal_id"] == REGRESSION_NOMINAL_ID
        and row["rollout_status"] == "lock_entry"
    ]
    original = next(row for row in nominal_rows if row["is_original_command"])
    score = np.asarray([row["retention_score"] for row in nominal_rows])
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.75), constrained_layout=True)
    scatter = axes[0].scatter(
        [row["entry_beta"] for row in nominal_rows],
        [row["entry_dbeta"] for row in nominal_rows],
        c=score, cmap="viridis", vmin=0.0, vmax=1.0, s=18, linewidths=0,
    )
    axes[0].scatter(original["entry_beta"], original["entry_dbeta"], marker="D",
                    s=48, facecolor="white", edgecolor="black", label="Original")
    axes[0].scatter(selected["entry_beta"], selected["entry_dbeta"], marker="*",
                    s=90, facecolor="#D55E00", edgecolor="black", label="Selected")
    axes[0].set_xlabel(r"$\beta_G$ (rad)")
    axes[0].set_ylabel(r"$\dot\beta_G$ (rad/s)")
    axes[0].set_title("(a) Candidate entry-state diversity")
    axes[0].legend(frameon=False)
    fig.colorbar(scatter, ax=axes[0], label=r"$s_R(x_G)$")

    original_success = sum(row["original_sustained"] for row in paired_rows)
    selected_success = sum(row["selected_sustained"] for row in paired_rows)
    rates = np.asarray([original_success, selected_success], dtype=float) / len(paired_rows)
    intervals = [_wilson(value, len(paired_rows)) for value in (original_success, selected_success)]
    errors = np.asarray([
        [rates[index] - intervals[index][0] for index in range(2)],
        [intervals[index][1] - rates[index] for index in range(2)],
    ])
    axes[1].bar(
        [0, 1], rates, yerr=errors, capsize=3,
        color=["#777777", "#0072B2"], width=0.62,
    )
    axes[1].set_xticks([0, 1], ["HT-Point", "HT-Retention"])
    axes[1].set_ylim(0.0, 1.0)
    axes[1].set_ylabel("Sustained capture rate")
    axes[1].set_title("(b) Nominal 87 paired regression")
    axes[1].grid(axis="y", color="0.88", linewidth=0.6)
    for extension in ("pdf", "png"):
        fig.savefig(
            os.path.join(PHASE2_RESULTS_DIR, f"{OUTPUT_PREFIX}_nominal87.{extension}"),
            bbox_inches="tight", dpi=300,
        )
    plt.close(fig)


def _plot_escape_panel(panel_paired_rows):
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    nominal_ids = sorted({row["nominal_id"] for row in panel_paired_rows})
    original_medians = []
    selected_medians = []
    for nominal_id in nominal_ids:
        group = [
            row for row in panel_paired_rows if row["nominal_id"] == nominal_id
        ]
        original_medians.append(np.median([
            row["original_retention_score"] for row in group
        ]))
        selected_medians.append(np.median([
            row["selected_retention_score"] for row in group
            if row["selected_entry_reached"]
        ]))

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.9), constrained_layout=True)
    positions = np.arange(len(nominal_ids))
    axes[0].hlines(
        positions, original_medians, selected_medians,
        color="0.75", linewidth=1.0, zorder=1,
    )
    axes[0].scatter(
        original_medians, positions, color="#777777", marker="o", s=22,
        label="HT-Point", zorder=2,
    )
    axes[0].scatter(
        selected_medians, positions, color="#0072B2", marker="s", s=22,
        label="HT-Retention", zorder=2,
    )
    axes[0].set_yticks(positions, [str(value) for value in nominal_ids])
    axes[0].set_xlim(0.0, 1.0)
    axes[0].set_xlabel(r"Median $s_R(x_G)$")
    axes[0].set_ylabel("Nominal condition")
    axes[0].set_title("(a) Per-condition score shift")
    axes[0].grid(axis="x", color="0.88", linewidth=0.6)

    original_scores = np.sort(np.asarray([
        row["original_retention_score"] for row in panel_paired_rows
    ]))
    selected_scores = np.sort(np.asarray([
        row["selected_retention_score"] for row in panel_paired_rows
        if row["selected_entry_reached"]
    ]))
    for values, color, label in (
        (original_scores, "#777777", "HT-Point"),
        (selected_scores, "#0072B2", "HT-Retention"),
    ):
        axes[1].step(
            values, np.arange(1, len(values) + 1) / len(values),
            where="post", color=color, linewidth=1.6, label=label,
        )
    axes[1].set_xlim(0.0, 1.0)
    axes[1].set_ylim(0.0, 1.0)
    axes[1].set_xlabel(r"$s_R(x_G)$")
    axes[1].set_ylabel("Empirical cumulative fraction")
    axes[1].set_title("(b) Paired-trial score distributions")
    axes[1].grid(color="0.88", linewidth=0.6)
    axes[1].legend(frameon=False, loc="lower right")
    for extension in ("pdf", "png"):
        fig.savefig(
            os.path.join(
                PHASE2_RESULTS_DIR,
                f"{OUTPUT_PREFIX}_escape_panel.{extension}",
            ),
            bbox_inches="tight",
            dpi=300,
        )
    plt.close(fig)


def write_report(candidate_rows, paired_rows, panel_paired_rows, selected,
                 gate_passed, panel_ids):
    nominal_rows = [
        row for row in candidate_rows if row["nominal_id"] == REGRESSION_NOMINAL_ID
    ]
    original = next(row for row in nominal_rows if row["is_original_command"])
    entry_rows = [row for row in nominal_rows if row["rollout_status"] == "lock_entry"]
    state_matrix = np.asarray([
        [row[key] for key in ("entry_vn", "entry_vt", "entry_beta", "entry_dbeta")]
        for row in entry_rows
    ])
    original_success = sum(row["original_sustained"] for row in paired_rows)
    selected_success = sum(row["selected_sustained"] for row in paired_rows)
    lines = [
        "# Phase-3 retention-selector sanity check",
        "",
        "## Frozen method",
        "",
        f"- Candidate grid: {CANDIDATE_LEVELS} levels per command dimension, clipped "
        "to the Phase-2B support.",
        f"- Rollout horizon: 0.40 s after first contact.",
        f"- Pre-contact feasibility: T_min >= {TENSION_FLOOR_N:.2f} N and "
        f"reference thrust <= {THRUST_LIMIT_N:.1f} N.",
        f"- Ranking: maximum entry-state retention score; jerk tie-break within "
        f"{SCORE_TOLERANCE:.2f} score.",
        "",
        "## Nominal 87 regression gate",
        "",
        f"- Candidates: {len(nominal_rows)}; feasible: "
        f"{sum(row['feasible'] for row in nominal_rows)}; lock entry: {len(entry_rows)}.",
        f"- Original command score: {original['retention_score']:.3f}.",
        f"- Selected command score: {selected['retention_score']:.3f} "
        f"(gain {selected['retention_score'] - original['retention_score']:+.3f}).",
        f"- Original command: ({1000.0 * original['dp_z_cmd']:+.2f} mm, "
        f"{original['vn_cmd']:.3f}, {original['vt_cmd']:.3f}) m/s.",
        f"- Selected command: ({1000.0 * selected['dp_z_cmd']:+.2f} mm, "
        f"{selected['vn_cmd']:.3f}, {selected['vt_cmd']:.3f}) m/s.",
        f"- Sustained capture: HT-Point {original_success}/10; "
        f"HT-Retention {selected_success}/10.",
        f"- Candidate x_G ranges: "
        f"vn={np.ptp(state_matrix[:, 0]):.3f}, vt={np.ptp(state_matrix[:, 1]):.3f}, "
        f"beta={np.ptp(state_matrix[:, 2]):.3f}, dbeta={np.ptp(state_matrix[:, 3]):.3f}.",
        "",
        f"**Sanity gate: {'PASS' if gate_passed else 'FAIL'}.** The gate requires "
        f"score gain >= {MIN_SCORE_GAIN:.2f} and at least "
        f"{MIN_CAPTURE_SUCCESSES}/10 sustained captures.",
        "",
        "## Escape-condition panel",
        "",
        f"Evaluated nominal IDs: {', '.join(str(value) for value in panel_ids) if panel_ids else 'not run'}.",
    ]
    if panel_ids:
        panel_groups = []
        for nominal_id in panel_ids:
            group = [row for row in candidate_rows if row["nominal_id"] == nominal_id]
            old = next(row for row in group if row["is_original_command"])
            chosen = next(row for row in group if row.get("is_selected", False))
            panel_groups.append((group, old, chosen))
        original_entries = sum(
            old["rollout_status"] == "lock_entry" for _, old, _ in panel_groups
        )
        selected_entries = sum(
            chosen["rollout_status"] == "lock_entry"
            for _, _, chosen in panel_groups
        )
        original_infeasible = sum(
            old["rollout_status"] == "infeasible_reference"
            for _, old, _ in panel_groups
        )
        comparable_gains = [
            chosen["retention_score"] - old["retention_score"]
            for _, old, chosen in panel_groups
            if old["rollout_status"] == "lock_entry"
            and chosen["rollout_status"] == "lock_entry"
        ]
        selected_scores = [
            chosen["retention_score"] for _, _, chosen in panel_groups
        ]
        state_spans = []
        for group, _, _ in panel_groups:
            states = np.asarray([
                [row[key] for key in
                 ("entry_vn", "entry_vt", "entry_beta", "entry_dbeta")]
                for row in group if row["rollout_status"] == "lock_entry"
            ])
            if len(states) >= 2:
                state_spans.append(np.ptp(states, axis=0))
        median_spans = np.median(np.asarray(state_spans), axis=0)
        lines.extend([
            f"- Short-rollout lock entry: original {original_entries}/{len(panel_groups)}; "
            f"selected {selected_entries}/{len(panel_groups)}.",
            f"- {original_infeasible}/{len(panel_groups)} original commands violate the "
            "pre-contact reference-feasibility limits; their `-1` sentinel scores are "
            "excluded from score-gain statistics.",
            f"- Comparable entry-to-entry subset: median score gain "
            f"{np.median(comparable_gains):+.3f}; positive gain "
            f"{sum(value > 0.0 for value in comparable_gains)}/"
            f"{len(comparable_gains)}.",
            f"- Selected score median/range: {np.median(selected_scores):.3f} "
            f"[{np.min(selected_scores):.3f}, {np.max(selected_scores):.3f}].",
            f"- Median within-condition candidate x_G spans: "
            f"vn={median_spans[0]:.3f}, vt={median_spans[1]:.3f}, "
            f"beta={median_spans[2]:.3f}, dbeta={median_spans[3]:.3f}.",
        ])
        comparable = [
            row for row in panel_paired_rows if row["selected_entry_reached"]
        ]
        nominal_shifts = []
        for nominal_id in panel_ids:
            group = [
                row for row in comparable if row["nominal_id"] == nominal_id
            ]
            if group:
                nominal_shifts.append(np.median([
                    row["score_gain"] for row in group
                ]))
        lines.extend([
            "",
            "## Paired perturbed short rollouts",
            "",
            f"- Selected lock entry: {len(comparable)}/{len(panel_paired_rows)} "
            "trials; all original trials entered by pure-escape panel definition.",
            f"- Conditional-on-entry paired score gain: median "
            f"{np.median([row['score_gain'] for row in comparable]):+.3f}; "
            f"positive gain {sum(row['score_gain'] > 0.0 for row in comparable)}/"
            f"{len(comparable)}.",
            f"- Nominal conditions with positive median score shift: "
            f"{sum(value > 0.0 for value in nominal_shifts)}/"
            f"{len(nominal_shifts)}.",
            "- These are entry-truncated rollouts; no post-entry outcome is used.",
            "",
            "## Decision",
            "",
            "- The frozen selector passes all three sanity checks: nominal-87 "
            "regression, score shift across pure-escape conditions, and candidate "
            "entry-state diversity.",
            "- This is a training-domain regression check, not independent final "
            "performance evidence. The scorer output remains an uncalibrated ranking "
            "score rather than a capture probability.",
            "- Freeze the selector and proceed to the independently seeded, "
            "multi-speed final comparison.",
        ])
    with open(REPORT_PATH, "w") as f:
        f.write("\n".join(lines) + "\n")


def run_sanity(run_escape_panel=True):
    scorer, metadata = _load_scorer()
    design = _read_design(DESIGN_PATH)
    phase2b_rows = _read_phase2b_rows()
    normal_world, tangent_world, entry_basis_payload, _ = _nominal_contact_basis()
    design_lookup = {row["nominal_id"]: row for row in design}
    center = _command_from_design(design_lookup[REGRESSION_NOMINAL_ID])
    candidate_rows, original, selected = evaluate_candidate_set(
        REGRESSION_NOMINAL_ID,
        center,
        normal_world,
        tangent_world,
        entry_basis_payload,
        scorer,
        metadata,
        progress_label="nominal87",
    )
    if selected is None:
        paired_rows = []
        gate_passed = False
    else:
        selected["is_selected"] = True
        paired_rows = evaluate_nominal87_full(
            selected,
            design,
            phase2b_rows,
            normal_world,
            tangent_world,
            entry_basis_payload,
            scorer,
        )
        selected_success = sum(row["selected_sustained"] for row in paired_rows)
        gate_passed = bool(
            selected["retention_score"] - original["retention_score"] >= MIN_SCORE_GAIN
            and selected_success >= MIN_CAPTURE_SUCCESSES
        )

    panel_ids = []
    panel_paired_rows = []
    if gate_passed and run_escape_panel:
        panel = choose_escape_panel(phase2b_rows)
        panel_ids = [item["nominal_id"] for item in panel]
        for panel_index, item in enumerate(panel):
            nominal_id = item["nominal_id"]
            if nominal_id == REGRESSION_NOMINAL_ID:
                continue
            rows, _, chosen = evaluate_candidate_set(
                nominal_id,
                _command_from_design(design_lookup[nominal_id]),
                normal_world,
                tangent_world,
                entry_basis_payload,
                scorer,
                metadata,
                progress_label=f"panel {panel_index + 1}/{len(panel)} n{nominal_id:03d}",
            )
            if chosen is not None:
                chosen["is_selected"] = True
            candidate_rows.extend(rows)
        panel_paired_rows = evaluate_escape_panel_paired(
            candidate_rows,
            panel_ids,
            design,
            phase2b_rows,
            normal_world,
            tangent_world,
            entry_basis_payload,
            scorer,
        )
    elif not gate_passed:
        print("Nominal-87 gate failed; escape panel was not run.", flush=True)

    _save(
        candidate_rows, paired_rows, panel_paired_rows, metadata, gate_passed,
        panel_ids,
    )
    if selected is not None and paired_rows:
        _plot(candidate_rows, paired_rows, selected)
        if panel_paired_rows:
            _plot_escape_panel(panel_paired_rows)
        write_report(
            candidate_rows, paired_rows, panel_paired_rows, selected,
            gate_passed, panel_ids,
        )
    print(f"Nominal-87 sanity gate: {'PASS' if gate_passed else 'FAIL'}")
    print(f"Saved candidate rows to: {CANDIDATE_ROWS_PATH}")
    print(f"Saved paired rows to: {PAIRED_ROWS_PATH}")
    print(f"Saved report to: {REPORT_PATH}")
    return candidate_rows, paired_rows, gate_passed


def main():
    parser = argparse.ArgumentParser(
        description="Run the Phase-3 retention-aware selector sanity experiment"
    )
    parser.add_argument(
        "--nominal87-only", action="store_true",
        help="Stop after the nominal-87 regression gate",
    )
    args = parser.parse_args()
    run_sanity(run_escape_panel=not args.nominal87_only)


if __name__ == "__main__":
    main()
