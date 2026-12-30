import argparse
import copy
import hashlib
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from quadcopter_hook_onedof.planning.post_capture_policy import (
    apply_common_post_capture_policy,
)
from quadcopter_hook_onedof.planning.retention_multispeed import (
    SpeedPreservingCommand,
)
from quadcopter_hook_onedof.tests.analyze_phase4b_speed_offset_map import (
    _case_row,
    _read_csv,
    _trace_rows,
    _write_csv,
)
from quadcopter_hook_onedof.tests.test_hook_capture_boundary_phase2 import (
    _nominal_contact_basis,
)
from quadcopter_hook_onedof.tests.test_hook_capture_phase2 import (
    PHASE2_DATA_DIR,
    PHASE2_RESULTS_DIR,
    run_reference_phase2,
)
from quadcopter_hook_onedof.tests.test_hook_tip_flatness_phase1 import DT
from quadcopter_hook_onedof.tests.test_phase3_multispeed_training import (
    build_multispeed_reference,
)


SOURCE_ROWS_PATH = os.path.join(
    PHASE2_DATA_DIR, "phase4b_boundary_robustness_rows.csv"
)
ANALYSIS_ROWS_PATH = os.path.join(
    PHASE2_DATA_DIR, "phase4c_existing_contact_phase_rows.csv"
)
CONTROLLED_ROWS_PATH = os.path.join(
    PHASE2_DATA_DIR, "phase4c_controlled_phase_sweep_rows.csv"
)
CONTROLLED_TRACES_PATH = os.path.join(
    PHASE2_DATA_DIR, "phase4c_controlled_phase_sweep_traces.csv"
)
MODEL_PATH = os.path.join(
    PHASE2_RESULTS_DIR, "phase4c_phase_model_comparison.csv"
)
REPORT_PATH = os.path.join(
    PHASE2_RESULTS_DIR, "phase4c_contact_phase_report.md"
)
FIGURE_PREFIX = os.path.join(
    PHASE2_RESULTS_DIR, "phase4c_contact_phase"
)

PROTOCOL_ID = "phase4c-contact-phase-intervention-v1"
APPROACH_SPEED_MPS = 1.25
HEIGHT_OFFSET_M = 0.0
INITIAL_AMPLITUDES_DEG = (1.0, 3.0)
PHASE_SAMPLES = 12
PENDULUM_LENGTH_M = 0.4
OMEGA_N_RAD_S = float(np.sqrt(9.81 / PENDULUM_LENGTH_M))
NATURAL_PERIOD_S = float(2.0 * np.pi / OMEGA_N_RAD_S)
PHASE_BIN_COUNT = 12


def _protocol_sha256():
    payload = {
        "protocol_id": PROTOCOL_ID,
        "approach_speed_mps": APPROACH_SPEED_MPS,
        "height_offset_m": HEIGHT_OFFSET_M,
        "initial_amplitudes_deg": INITIAL_AMPLITUDES_DEG,
        "phase_samples": PHASE_SAMPLES,
        "pendulum_length_m": PENDULUM_LENGTH_M,
        "omega_n_rad_s": OMEGA_N_RAD_S,
        "natural_period_s": NATURAL_PERIOD_S,
        "intervention": "prepend hover wait; same post-wait trajectory",
        "post_capture_policy": "common_post_capture_policy",
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


PROTOCOL_SHA256 = _protocol_sha256()


def _phase_values(beta, dbeta):
    beta = np.asarray(beta, dtype=float)
    dbeta = np.asarray(dbeta, dtype=float)
    phase = np.arctan2(-dbeta / OMEGA_N_RAD_S, beta)
    amplitude = np.sqrt(beta ** 2 + (dbeta / OMEGA_N_RAD_S) ** 2)
    return phase, amplitude


def build_existing_analysis_rows():
    source = _read_csv(SOURCE_ROWS_PATH)
    if not source:
        raise RuntimeError("Phase 4B boundary rows are required for Phase 4C.")
    result = []
    for row in source:
        phase, amplitude = _phase_values(
            row["contact_beta_rad"], row["contact_dbeta_rad_s"]
        )
        result.append({
            "case_id": row["case_id"],
            "approach_speed_mps": row["approach_speed_mps"],
            "dp_z_mm": row["dp_z_mm"],
            "repeat_index": int(row["repeat_index"]),
            "event_outcome": row["event_outcome"],
            "success": row["event_outcome"] == "S",
            "contact_beta_rad": row["contact_beta_rad"],
            "contact_dbeta_rad_s": row["contact_dbeta_rad_s"],
            "contact_phase_rad": float(phase),
            "contact_phase_deg": float(np.rad2deg(phase)),
            "contact_amplitude_rad": float(amplitude),
            "contact_amplitude_deg": float(np.rad2deg(amplitude)),
            "dbeta_positive": row["contact_dbeta_rad_s"] >= 0.0,
            "contact_vn_fixed_basis_mps": row["contact_vn_fixed_basis_mps"],
            "contact_vt_fixed_basis_mps": row["contact_vt_fixed_basis_mps"],
            "d_lock_positive_integral_m_s": row[
                "d_lock_positive_integral_m_s"
            ],
            "contact_duty_ratio_window": row["contact_duty_ratio_window"],
        })
    _write_csv(result, ANALYSIS_ROWS_PATH)
    return result


def _feature_matrix(rows, feature_names):
    columns = []
    for name in feature_names:
        if name == "dbeta_sign":
            columns.append(np.asarray([
                1.0 if row["contact_dbeta_rad_s"] >= 0.0 else -1.0
                for row in rows
            ]))
        elif name == "sin_phase":
            columns.append(np.sin([row["contact_phase_rad"] for row in rows]))
        elif name == "cos_phase":
            columns.append(np.cos([row["contact_phase_rad"] for row in rows]))
        else:
            columns.append(np.asarray([row[name] for row in rows], dtype=float))
    return np.column_stack(columns)


def _fit_logistic(train_x, train_y, regularization=1.0):
    mean = np.mean(train_x, axis=0)
    scale = np.std(train_x, axis=0)
    scale[scale < 1e-12] = 1.0
    standardized = (train_x - mean) / scale
    design = np.column_stack((np.ones(len(standardized)), standardized))
    weights = np.zeros(design.shape[1])
    penalty = np.eye(design.shape[1]) * float(regularization)
    penalty[0, 0] = 0.0
    for _ in range(100):
        linear = np.clip(design @ weights, -35.0, 35.0)
        probability = 1.0 / (1.0 + np.exp(-linear))
        curvature = np.maximum(probability * (1.0 - probability), 1e-7)
        gradient = design.T @ (probability - train_y) + penalty @ weights
        hessian = (design.T * curvature) @ design + penalty
        step = np.linalg.solve(hessian, gradient)
        weights -= step
        if np.linalg.norm(step) < 1e-9:
            break
    return mean, scale, weights


def _predict_logistic(model, values):
    mean, scale, weights = model
    standardized = (values - mean) / scale
    design = np.column_stack((np.ones(len(standardized)), standardized))
    linear = np.clip(design @ weights, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-linear))


def _auc(labels, scores):
    labels = np.asarray(labels, dtype=int)
    positive = scores[labels == 1]
    negative = scores[labels == 0]
    if not len(positive) or not len(negative):
        return np.nan
    comparisons = positive[:, None] - negative[None, :]
    return float(np.mean(comparisons > 0.0) + 0.5 * np.mean(comparisons == 0.0))


def _balanced_accuracy(labels, predictions):
    labels = np.asarray(labels, dtype=bool)
    predictions = np.asarray(predictions, dtype=bool)
    sensitivity = np.mean(predictions[labels]) if np.any(labels) else np.nan
    specificity = np.mean(~predictions[~labels]) if np.any(~labels) else np.nan
    return float(0.5 * (sensitivity + specificity))


def evaluate_existing_models(rows):
    specifications = {
        "M1 sign(dbeta)": ("dbeta_sign",),
        "M2 beta+dbeta": ("contact_beta_rad", "contact_dbeta_rad_s"),
        "M3 circular phase": ("sin_phase", "cos_phase"),
        "M4 phase+amplitude": (
            "sin_phase", "cos_phase", "contact_amplitude_rad"
        ),
        "C0 speed+offset": ("approach_speed_mps", "dp_z_mm"),
        "C1 covariates+sign": (
            "approach_speed_mps", "dp_z_mm", "dbeta_sign"
        ),
        "C2 covariates+phase+amplitude": (
            "approach_speed_mps", "dp_z_mm", "sin_phase", "cos_phase",
            "contact_amplitude_rad",
        ),
    }
    labels = np.asarray([row["success"] for row in rows], dtype=int)
    groups = np.asarray([
        f"{row['approach_speed_mps']:.2f}:{row['dp_z_mm']:+.0f}"
        for row in rows
    ])
    unique_groups = sorted(set(groups))
    fold_groups = [set(unique_groups[index::5]) for index in range(5)]
    results = []
    for name, features in specifications.items():
        matrix = _feature_matrix(rows, features)
        probability = np.full(len(rows), np.nan)
        for held_out in fold_groups:
            test_index = np.flatnonzero([group in held_out for group in groups])
            train_index = np.flatnonzero([group not in held_out for group in groups])
            model = _fit_logistic(matrix[train_index], labels[train_index])
            probability[test_index] = _predict_logistic(model, matrix[test_index])
        clipped = np.clip(probability, 1e-9, 1.0 - 1e-9)
        result = {
            "model": name,
            "features": ", ".join(features),
            "grouped_folds": 5,
            "auc": _auc(labels, probability),
            "balanced_accuracy": _balanced_accuracy(labels, probability >= 0.5),
            "brier": float(np.mean((probability - labels) ** 2)),
            "log_loss": float(-np.mean(
                labels * np.log(clipped) + (1 - labels) * np.log(1.0 - clipped)
            )),
        }
        results.append(result)
    _write_csv(results, MODEL_PATH)
    return results


def _prepend_hover_wait(reference, wait_s):
    result = copy.deepcopy(reference)
    wait_steps = int(round(float(wait_s) / DT))
    realized_wait = wait_steps * DT
    if wait_steps == 0:
        result["phase_wait_s"] = 0.0
        return result

    def prefix_rows(values, first_value=None):
        values = np.asarray(values)
        value = values[0] if first_value is None else np.asarray(first_value)
        prefix = np.repeat(value[None, ...], wait_steps, axis=0)
        return np.concatenate((prefix, values), axis=0)

    result["pos_ref"] = prefix_rows(reference["pos_ref"])
    result["vel_ref"] = prefix_rows(
        reference["vel_ref"], np.zeros(3)
    )
    result["acc_ref"] = prefix_rows(
        reference["acc_ref"], np.zeros(3)
    )
    result["yaw_ref"] = np.hstack((
        np.full(wait_steps, float(reference["yaw_ref"][0])),
        np.asarray(reference["yaw_ref"]),
    ))
    result["ctrl_type"] = (
        [reference["ctrl_type"][0]] * wait_steps + list(reference["ctrl_type"])
    )
    for key, zero_prefix in (
        ("hook_pos_ref", None),
        ("hook_vel_ref", np.zeros(3)),
        ("hook_acc_ref", np.zeros(3)),
    ):
        if key in reference:
            result[key] = prefix_rows(reference[key], zero_prefix)
    if "durations" in result and result["durations"]:
        result["durations"] = list(result["durations"])
        result["durations"][0] += realized_wait
    if "common_post_policy" in result:
        result["common_post_policy"] = dict(result["common_post_policy"])
        for key in ("event_index", "splice_index"):
            result["common_post_policy"][key] += wait_steps
    variant = dict(result.get("variant", {}))
    variant["phase_wait_s"] = realized_wait
    result["variant"] = variant
    result["phase_wait_s"] = realized_wait
    result["label"] = f"{reference['label']} wait={realized_wait:.3f}s"
    return result


def run_controlled_sweep(force=False):
    rows = [] if force else _read_csv(CONTROLLED_ROWS_PATH)
    traces = [] if force else _read_csv(CONTROLLED_TRACES_PATH)
    if rows and any(row.get("phase_protocol_sha256") != PROTOCOL_SHA256 for row in rows):
        raise RuntimeError("Existing Phase 4C rows use another protocol; rerun with --force.")
    completed = {
        (round(row["initial_amplitude_deg"], 6), int(row["phase_index"]))
        for row in rows
    }
    normal_world, tangent_world, entry_basis_payload, _ = _nominal_contact_basis()
    command = SpeedPreservingCommand(
        APPROACH_SPEED_MPS, HEIGHT_OFFSET_M, 0.0, 0.0
    )
    base_reference = build_multispeed_reference(
        command, normal_world, tangent_world
    )
    base_reference = apply_common_post_capture_policy(base_reference, dt=DT)
    total = len(INITIAL_AMPLITUDES_DEG) * PHASE_SAMPLES
    for amplitude_deg in INITIAL_AMPLITUDES_DEG:
        for phase_index in range(PHASE_SAMPLES):
            key = (round(amplitude_deg, 6), phase_index)
            if key in completed:
                continue
            requested_wait = NATURAL_PERIOD_S * phase_index / PHASE_SAMPLES
            reference = _prepend_hover_wait(base_reference, requested_wait)
            realized_wait = float(reference["phase_wait_s"])
            print(
                f"Phase 4C [{len(completed) + 1:02d}/{total:02d}] "
                f"A0={amplitude_deg:.1f} deg, wait={realized_wait:.3f} s",
                flush=True,
            )
            record = run_reference_phase2(
                reference,
                perturbation={"alpha": float(np.deg2rad(amplitude_deg))},
                case_id=f"phase4c_A{amplitude_deg:.0f}_p{phase_index:02d}",
                entry_basis_payload=entry_basis_payload,
            )
            row = _case_row(
                record, APPROACH_SPEED_MPS, HEIGHT_OFFSET_M,
                entry_basis_payload,
            )
            phase, amplitude = _phase_values(
                row["contact_beta_rad"], row["contact_dbeta_rad_s"]
            )
            row.update({
                "protocol_id": PROTOCOL_ID,
                "phase_protocol_sha256": PROTOCOL_SHA256,
                "initial_amplitude_deg": float(amplitude_deg),
                "initial_alpha_rad": float(np.deg2rad(amplitude_deg)),
                "phase_index": phase_index,
                "nominal_wait_phase_deg": 360.0 * phase_index / PHASE_SAMPLES,
                "requested_wait_s": float(requested_wait),
                "realized_wait_s": realized_wait,
                "omega_n_rad_s": OMEGA_N_RAD_S,
                "contact_phase_rad": float(phase),
                "contact_phase_deg": float(np.rad2deg(phase)),
                "contact_amplitude_rad": float(amplitude),
                "contact_amplitude_deg": float(np.rad2deg(amplitude)),
            })
            rows.append(row)
            case_traces = _trace_rows(
                record, APPROACH_SPEED_MPS, HEIGHT_OFFSET_M
            )
            for trace in case_traces:
                trace.update({
                    "protocol_id": PROTOCOL_ID,
                    "phase_protocol_sha256": PROTOCOL_SHA256,
                    "initial_amplitude_deg": float(amplitude_deg),
                    "phase_index": phase_index,
                    "realized_wait_s": realized_wait,
                    "contact_phase_deg": float(np.rad2deg(phase)),
                    "contact_amplitude_deg": float(np.rad2deg(amplitude)),
                })
            traces.extend(case_traces)
            completed.add(key)
            _write_csv(rows, CONTROLLED_ROWS_PATH)
            _write_csv(traces, CONTROLLED_TRACES_PATH)
    rows.sort(key=lambda row: (row["initial_amplitude_deg"], row["phase_index"]))
    traces.sort(key=lambda row: (
        row["initial_amplitude_deg"], row["phase_index"],
        row["time_from_first_contact_s"],
    ))
    _write_csv(rows, CONTROLLED_ROWS_PATH)
    _write_csv(traces, CONTROLLED_TRACES_PATH)
    return rows, traces


def _phase_bins(rows):
    edges = np.linspace(-np.pi, np.pi, PHASE_BIN_COUNT + 1)
    phase = np.asarray([row["contact_phase_rad"] for row in rows])
    labels = np.asarray([row["success"] for row in rows], dtype=float)
    indices = np.clip(np.digitize(phase, edges) - 1, 0, PHASE_BIN_COUNT - 1)
    result = []
    for index in range(PHASE_BIN_COUNT):
        selected = labels[indices == index]
        result.append({
            "center_deg": float(np.rad2deg(0.5 * (edges[index] + edges[index + 1]))),
            "count": int(selected.size),
            "capture_rate": float(np.mean(selected)) if selected.size else np.nan,
        })
    return result


def plot(existing_rows, controlled_rows):
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "legend.fontsize": 6,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "pdf.fonttype": 42,
    })
    fig = plt.figure(figsize=(7.1, 5.3), constrained_layout=True)
    grid = fig.add_gridspec(2, 2)
    axes = [
        fig.add_subplot(grid[0, 0]),
        fig.add_subplot(grid[0, 1]),
        fig.add_subplot(grid[1, 0], projection="polar"),
        fig.add_subplot(grid[1, 1]),
    ]
    bins = _phase_bins(existing_rows)
    valid = [row for row in bins if row["count"]]
    axes[0].plot(
        [row["center_deg"] for row in valid],
        [row["capture_rate"] for row in valid],
        color="#0072B2", marker="o", linewidth=1.0,
    )
    for row in valid:
        axes[0].text(
            row["center_deg"], row["capture_rate"] + 0.04,
            f"n={row['count']}", ha="center", fontsize=5,
        )
    axes[0].set_xlim(-180.0, 180.0)
    axes[0].set_ylim(-0.03, 1.12)
    axes[0].set_xlabel(r"Contact phase $\phi_c$ (deg)")
    axes[0].set_ylabel("Capture rate")
    axes[0].set_title("(a) Existing trials: descriptive phase bins")

    for outcome, marker, color in (
        ("S", "o", "#009E73"), ("E", "X", "#D55E00"), ("N", "s", "#777777")
    ):
        selected = [row for row in existing_rows if row["event_outcome"] == outcome]
        if selected:
            axes[1].scatter(
                np.rad2deg([row["contact_beta_rad"] for row in selected]),
                np.rad2deg([row["contact_dbeta_rad_s"] for row in selected]),
                marker=marker, color=color, s=24, edgecolor="black",
                linewidth=0.3, alpha=0.75, label=outcome,
            )
    axes[1].axhline(0.0, color="0.5", linewidth=0.6)
    axes[1].set_xlabel(r"$\beta_c$ (deg)")
    axes[1].set_ylabel(r"$\dot{\beta}_c$ (deg s$^{-1}$)")
    axes[1].set_title("(b) Existing first-contact states")
    axes[1].legend(frameon=False, title="Outcome", title_fontsize=6)

    amplitude_markers = {1.0: "o", 3.0: "s"}
    for row in controlled_rows:
        axes[2].scatter(
            row["contact_phase_rad"], row["contact_amplitude_deg"],
            marker=amplitude_markers[row["initial_amplitude_deg"]], s=34,
            color="#009E73" if row["event_outcome"] == "S" else "#D55E00",
            edgecolor="black", linewidth=0.35,
        )
    axes[2].set_theta_zero_location("E")
    axes[2].set_theta_direction(-1)
    axes[2].set_title("(c) Controlled wait-phase intervention", pad=12)
    axes[2].set_ylabel("Realized amplitude (deg)", labelpad=18)

    for amplitude_deg, marker in amplitude_markers.items():
        selected = [
            row for row in controlled_rows
            if np.isclose(row["initial_amplitude_deg"], amplitude_deg)
        ]
        axes[3].scatter(
            [row["contact_phase_deg"] for row in selected],
            1000.0 * np.asarray([
                row["d_lock_positive_integral_m_s"] for row in selected
            ]),
            c=["#009E73" if row["event_outcome"] == "S" else "#D55E00" for row in selected],
            marker=marker, s=30, edgecolor="black", linewidth=0.35,
            label=f"initial {amplitude_deg:.0f} deg",
        )
    axes[3].set_xlim(-180.0, 180.0)
    axes[3].set_xlabel(r"Realized contact phase $\phi_c$ (deg)")
    axes[3].set_ylabel(r"Positive lock integral (mm s)")
    axes[3].set_title("(d) Phase to post-contact lock residence")
    axes[3].legend(frameon=False)

    for axis in (axes[0], axes[1], axes[3]):
        axis.grid(color="0.88", linewidth=0.5)
    for extension in ("pdf", "png"):
        fig.savefig(f"{FIGURE_PREFIX}.{extension}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _condition_sign_rows(rows):
    groups = {}
    for row in rows:
        key = (row["approach_speed_mps"], row["dp_z_mm"])
        groups.setdefault(key, []).append(row)
    result = []
    for (speed, offset), group in sorted(groups.items()):
        positive = [row for row in group if row["dbeta_positive"]]
        negative = [row for row in group if not row["dbeta_positive"]]
        result.append({
            "speed": speed,
            "offset": offset,
            "positive_n": len(positive),
            "positive_s": sum(row["success"] for row in positive),
            "negative_n": len(negative),
            "negative_s": sum(row["success"] for row in negative),
            "total_s": sum(row["success"] for row in group),
        })
    return result


def write_report(existing_rows, controlled_rows, model_rows):
    sign_rows = _condition_sign_rows(existing_rows)
    lines = [
        "# Phase-4C passive-hook contact-phase study",
        "",
        "## Question",
        "",
        "Does sustained capture depend on the passive-hook oscillation phase at first contact, "
        "after avoiding the speed/offset confounding in the Phase-4B map?",
        "",
        "## Phase definition",
        "",
        f"- Effective pendulum length: {PENDULUM_LENGTH_M:.3f} m.",
        f"- omega_n=sqrt(g/L)={OMEGA_N_RAD_S:.4f} rad/s; T_n={NATURAL_PERIOD_S:.4f} s.",
        "- phi_c=atan2(-dbeta_c/omega_n, beta_c).",
        "- A_c=sqrt(beta_c^2+(dbeta_c/omega_n)^2).",
        "",
        "## Zero-cost stratified sign check",
        "",
        "| Speed | dz (mm) | Total S/10 | dbeta>0 S/n | dbeta<0 S/n |",
        "|---:|---:|---:|---:|---:|",
    ]
    for row in sign_rows:
        lines.append(
            f"| {row['speed']:.2f} | {row['offset']:+.0f} | {row['total_s']}/10 | "
            f"{row['positive_s']}/{row['positive_n']} | "
            f"{row['negative_s']}/{row['negative_n']} |"
        )
    lines.extend([
        "",
        "## Grouped-CV model comparison on existing 150 trials",
        "",
        "Groups are speed-offset conditions; all repeats from one condition remain in the same fold.",
        "",
        "| Model | AUC | Balanced accuracy | Brier | Log loss |",
        "|:---|---:|---:|---:|---:|",
    ])
    for row in model_rows:
        lines.append(
            f"| {row['model']} | {row['auc']:.3f} | "
            f"{row['balanced_accuracy']:.3f} | {row['brier']:.3f} | "
            f"{row['log_loss']:.3f} |"
        )
    lines.extend([
        "",
        "## Controlled phase sweep",
        "",
        f"- Fixed trajectory: v={APPROACH_SPEED_MPS:.2f} m/s, dz=0 mm, pitch=yaw=0.",
        "- Intervention: prepend an integer-step hover wait before the identical approach "
        "trajectory; initial hook displacement is fixed within each amplitude sweep and "
        "initial hook rate is zero.",
        f"- Waits span one nominal period in {PHASE_SAMPLES} equal phase increments.",
        f"- Protocol SHA-256: `{PROTOCOL_SHA256}`.",
        "",
        "| Initial A (deg) | Wait phase (deg) | Wait (s) | Realized phi_c (deg) | "
        "Realized A_c (deg) | dbeta_c (deg/s) | Outcome | I_lock (mm s) |",
        "|---:|---:|---:|---:|---:|---:|:---:|---:|",
    ])
    for row in controlled_rows:
        lines.append(
            f"| {row['initial_amplitude_deg']:.0f} | "
            f"{row['nominal_wait_phase_deg']:.0f} | {row['realized_wait_s']:.3f} | "
            f"{row['contact_phase_deg']:.2f} | {row['contact_amplitude_deg']:.2f} | "
            f"{np.rad2deg(row['contact_dbeta_rad_s']):.2f} | "
            f"{row['event_outcome']} | "
            f"{1000.0 * row['d_lock_positive_integral_m_s']:.3f} |"
        )
    lines.extend([
        "",
        "## Diagnosis",
        "",
    ])
    for amplitude_deg in INITIAL_AMPLITUDES_DEG:
        group = [
            row for row in controlled_rows
            if np.isclose(row["initial_amplitude_deg"], amplitude_deg)
        ]
        outcomes = "".join(row["event_outcome"] for row in group)
        transitions = sum(
            group[index]["event_outcome"] != group[(index + 1) % len(group)]["event_outcome"]
            for index in range(len(group))
        )
        amplitudes = np.asarray([row["contact_amplitude_deg"] for row in group])
        lines.append(
            f"- Initial {amplitude_deg:.0f} deg sweep: circular outcome sequence "
            f"`{outcomes}`, {transitions} S/E transitions; realized A_c range "
            f"{np.min(amplitudes):.2f}-{np.max(amplitudes):.2f} deg."
        )
    mixed = any(
        len({row["event_outcome"] for row in controlled_rows
             if np.isclose(row["initial_amplitude_deg"], amplitude_deg)}) > 1
        for amplitude_deg in INITIAL_AMPLITUDES_DEG
    )
    if mixed:
        lines.append(
            "- At least one fixed-initial-amplitude sweep contains both sustained and escaped "
            "outcomes under the same post-wait approach trajectory. This nominal intervention "
            "signal triggered the paired boundary repeat in "
            "`phase4c_phase_repeat_report.md`."
        )
    else:
        lines.append(
            "- Neither fixed-initial-amplitude sweep changes outcome. This intervention does not "
            "support a causal contact-phase effect under the tested amplitudes."
        )
    lines.extend([
        "- The grouped-CV scores on the existing 150 trials are weak, so no universal phase-only "
        "capture law is supported across different speeds and offsets.",
        "- The sign of dbeta_c is assessed separately from the full circular phase. A sign-only "
        "rule is rejected if either sign contains both outcomes within a fixed condition or if "
        "the controlled sweep changes outcome without a sign change.",
        "- Because hover waiting can slightly change the realized contact amplitude, phase claims "
        "must be conditioned on the reported A_c ranges rather than the commanded initial angle alone.",
    ])
    with open(REPORT_PATH, "w") as stream:
        stream.write("\n".join(lines) + "\n")


def validate(existing_rows, controlled_rows, traces):
    assert len(existing_rows) == 150
    assert len(controlled_rows) == len(INITIAL_AMPLITUDES_DEG) * PHASE_SAMPLES
    keys = {
        (row["initial_amplitude_deg"], int(row["phase_index"]))
        for row in controlled_rows
    }
    assert len(keys) == len(controlled_rows)
    assert all(row["phase_protocol_sha256"] == PROTOCOL_SHA256 for row in controlled_rows)
    assert all(row["event_outcome"] in {"N", "E", "S"} for row in controlled_rows)
    assert traces


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    existing_rows = build_existing_analysis_rows()
    model_rows = evaluate_existing_models(existing_rows)
    if args.plot_only:
        controlled_rows = _read_csv(CONTROLLED_ROWS_PATH)
        traces = _read_csv(CONTROLLED_TRACES_PATH)
    else:
        controlled_rows, traces = run_controlled_sweep(force=args.force)
    validate(existing_rows, controlled_rows, traces)
    plot(existing_rows, controlled_rows)
    write_report(existing_rows, controlled_rows, model_rows)
    print(f"Saved Phase 4C report to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
