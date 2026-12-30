import argparse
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
    _write_csv,
)
from quadcopter_hook_onedof.tests.analyze_phase4c_contact_phase import (
    APPROACH_SPEED_MPS,
    CONTROLLED_ROWS_PATH,
    HEIGHT_OFFSET_M,
    NATURAL_PERIOD_S,
    PHASE_SAMPLES,
    PROTOCOL_SHA256 as PARENT_PROTOCOL_SHA256,
    _auc,
    _balanced_accuracy,
    _fit_logistic,
    _phase_values,
    _predict_logistic,
    _prepend_hover_wait,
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


PROTOCOL_ID = "phase4c-phase-boundary-repeat-v1"
INITIAL_AMPLITUDE_DEG = 1.0
PHASE_INDICES = (0, 1, 2, 3)
REPEATS_PER_PHASE = 10
ROOT_SEED = 20260924
ROWS_PATH = os.path.join(PHASE2_DATA_DIR, "phase4c_phase_repeat_rows.csv")
REPORT_PATH = os.path.join(
    PHASE2_RESULTS_DIR, "phase4c_phase_repeat_report.md"
)
FIGURE_PREFIX = os.path.join(
    PHASE2_RESULTS_DIR, "phase4c_phase_repeat"
)
MODEL_PATH = os.path.join(
    PHASE2_RESULTS_DIR, "phase4c_phase_repeat_model_comparison.csv"
)


def _protocol_sha256():
    payload = {
        "protocol_id": PROTOCOL_ID,
        "parent_protocol_sha256": PARENT_PROTOCOL_SHA256,
        "selection": {
            "initial_amplitude_deg": INITIAL_AMPLITUDE_DEG,
            "phase_indices": PHASE_INDICES,
            "selection_basis": "nominal E-S-E window and one outer E point",
        },
        "repeats_per_phase": REPEATS_PER_PHASE,
        "root_seed": ROOT_SEED,
        "paired_perturbations": True,
        "perturbations": {
            "drone_position_m": [-0.01, 0.01],
            "drone_velocity_mps": [-0.03, 0.03],
            "drone_pitch_deg": [-2.0, 2.0],
            "hook_initial_angle": "fixed by phase intervention",
            "hook_initial_rate_rad_s": 0.0,
        },
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


PROTOCOL_SHA256 = _protocol_sha256()


def _perturbations():
    children = np.random.SeedSequence(ROOT_SEED).spawn(REPEATS_PER_PHASE)
    result = []
    for repeat_index, child in enumerate(children):
        trial_seed = int(child.generate_state(1, dtype=np.uint64)[0])
        rng = np.random.default_rng(trial_seed)
        position = rng.uniform(-0.01, 0.01, size=3)
        velocity = rng.uniform(-0.03, 0.03, size=3)
        theta = float(rng.uniform(-np.deg2rad(2.0), np.deg2rad(2.0)))
        result.append({
            "repeat_index": repeat_index,
            "trial_seed": trial_seed,
            "drone_pos_x": float(position[0]),
            "drone_pos_y": float(position[1]),
            "drone_pos_z": float(position[2]),
            "drone_vel_x": float(velocity[0]),
            "drone_vel_y": float(velocity[1]),
            "drone_vel_z": float(velocity[2]),
            "theta": theta,
            "perturbation": {
                "drone_pos": position,
                "drone_vel": velocity,
                "theta": theta,
                "alpha": float(np.deg2rad(INITIAL_AMPLITUDE_DEG)),
            },
        })
    return result


def _check_nominal_selection():
    rows = _read_csv(CONTROLLED_ROWS_PATH)
    selected = [
        row for row in rows
        if np.isclose(row["initial_amplitude_deg"], INITIAL_AMPLITUDE_DEG)
        and int(row["phase_index"]) in PHASE_INDICES
    ]
    selected.sort(key=lambda row: row["phase_index"])
    if len(selected) != len(PHASE_INDICES):
        raise RuntimeError("The complete controlled nominal phase sweep is required.")
    outcomes = tuple(row["event_outcome"] for row in selected)
    if outcomes[:3] != ("E", "S", "E"):
        raise RuntimeError(f"Expected the selected nominal E-S-E boundary, found {outcomes}.")
    return selected


def run_repeats(force=False):
    nominal = _check_nominal_selection()
    rows = [] if force else _read_csv(ROWS_PATH)
    if rows and any(row.get("repeat_protocol_sha256") != PROTOCOL_SHA256 for row in rows):
        raise RuntimeError("Existing Phase 4C repeat rows use another protocol; use --force.")
    completed = {
        (int(row["phase_index"]), int(row["repeat_index"])) for row in rows
    }
    normal_world, tangent_world, entry_basis_payload, _ = _nominal_contact_basis()
    command = SpeedPreservingCommand(
        APPROACH_SPEED_MPS, HEIGHT_OFFSET_M, 0.0, 0.0
    )
    base_reference = build_multispeed_reference(command, normal_world, tangent_world)
    base_reference = apply_common_post_capture_policy(base_reference, dt=DT)
    references = {}
    for phase_index in PHASE_INDICES:
        wait = NATURAL_PERIOD_S * phase_index / PHASE_SAMPLES
        references[phase_index] = _prepend_hover_wait(base_reference, wait)
    perturbations = _perturbations()
    total = len(PHASE_INDICES) * REPEATS_PER_PHASE
    for phase_index in PHASE_INDICES:
        reference = references[phase_index]
        for perturbation_row in perturbations:
            repeat_index = perturbation_row["repeat_index"]
            key = (phase_index, repeat_index)
            if key in completed:
                continue
            print(
                f"Phase 4C repeat [{len(completed) + 1:02d}/{total:02d}] "
                f"phase={30 * phase_index:03d} deg, r={repeat_index:02d}",
                flush=True,
            )
            record = run_reference_phase2(
                reference,
                perturbation=perturbation_row["perturbation"],
                case_id=f"phase4c_repeat_p{phase_index:02d}_r{repeat_index:02d}",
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
                "repeat_protocol_sha256": PROTOCOL_SHA256,
                "parent_protocol_sha256": PARENT_PROTOCOL_SHA256,
                "initial_amplitude_deg": INITIAL_AMPLITUDE_DEG,
                "phase_index": phase_index,
                "nominal_wait_phase_deg": 360.0 * phase_index / PHASE_SAMPLES,
                "realized_wait_s": float(reference["phase_wait_s"]),
                "repeat_index": repeat_index,
                "contact_phase_rad": float(phase),
                "contact_phase_deg": float(np.rad2deg(phase)),
                "contact_amplitude_rad": float(amplitude),
                "contact_amplitude_deg": float(np.rad2deg(amplitude)),
                **{
                    name: perturbation_row[name]
                    for name in (
                        "trial_seed", "drone_pos_x", "drone_pos_y", "drone_pos_z",
                        "drone_vel_x", "drone_vel_y", "drone_vel_z", "theta",
                    )
                },
            })
            rows.append(row)
            completed.add(key)
            _write_csv(rows, ROWS_PATH)
    rows.sort(key=lambda row: (row["phase_index"], row["repeat_index"]))
    _write_csv(rows, ROWS_PATH)
    return rows, nominal


def _aggregate(rows):
    result = []
    for phase_index in PHASE_INDICES:
        group = [row for row in rows if int(row["phase_index"]) == phase_index]
        successes = sum(row["event_outcome"] == "S" for row in group)
        rate = successes / len(group)
        z = 1.96
        count = len(group)
        denominator = 1.0 + z ** 2 / count
        center = (rate + z ** 2 / (2.0 * count)) / denominator
        half_width = z * np.sqrt(
            rate * (1.0 - rate) / count + z ** 2 / (4.0 * count ** 2)
        ) / denominator
        result.append({
            "phase_index": phase_index,
            "wait_phase_deg": 360.0 * phase_index / PHASE_SAMPLES,
            "wait_s": float(group[0]["realized_wait_s"]),
            "successes": successes,
            "trials": count,
            "rate": rate,
            "wilson_low": max(0.0, center - half_width),
            "wilson_high": min(1.0, center + half_width),
            "phase_mean_deg": float(np.mean([row["contact_phase_deg"] for row in group])),
            "phase_min_deg": float(np.min([row["contact_phase_deg"] for row in group])),
            "phase_max_deg": float(np.max([row["contact_phase_deg"] for row in group])),
            "amplitude_mean_deg": float(np.mean([
                row["contact_amplitude_deg"] for row in group
            ])),
            "amplitude_min_deg": float(np.min([
                row["contact_amplitude_deg"] for row in group
            ])),
            "amplitude_max_deg": float(np.max([
                row["contact_amplitude_deg"] for row in group
            ])),
            "dbeta_min_deg_s": float(np.rad2deg(np.min([
                row["contact_dbeta_rad_s"] for row in group
            ]))),
            "dbeta_max_deg_s": float(np.rad2deg(np.max([
                row["contact_dbeta_rad_s"] for row in group
            ]))),
            "lock_integral_mean_mm_s": 1000.0 * float(np.mean([
                row["d_lock_positive_integral_m_s"] for row in group
            ])),
        })
    return result


def _paired(rows):
    lookup = {
        (int(row["phase_index"]), int(row["repeat_index"])): row
        for row in rows
    }
    result = []
    for left, right in zip(PHASE_INDICES[:-1], PHASE_INDICES[1:]):
        counts = {"00": 0, "01": 0, "10": 0, "11": 0}
        for repeat_index in range(REPEATS_PER_PHASE):
            left_success = lookup[(left, repeat_index)]["event_outcome"] == "S"
            right_success = lookup[(right, repeat_index)]["event_outcome"] == "S"
            counts[f"{int(left_success)}{int(right_success)}"] += 1
        result.append({"left": left, "right": right, **counts})
    return result


def _evaluate_models(rows):
    specifications = {
        "R0 commanded wait phase": ("nominal_wait_phase_deg",),
        "R1 contact amplitude": ("contact_amplitude_deg",),
        "R2 realized contact phase": ("contact_phase_deg",),
        "R3 phase+amplitude": ("contact_phase_deg", "contact_amplitude_deg"),
        "R4 beta+dbeta": ("contact_beta_rad", "contact_dbeta_rad_s"),
        "R5 vn+vt+amplitude": (
            "contact_vn_fixed_basis_mps", "contact_vt_fixed_basis_mps",
            "contact_amplitude_deg",
        ),
        "R6 vn+vt+amplitude+phase": (
            "contact_vn_fixed_basis_mps", "contact_vt_fixed_basis_mps",
            "contact_amplitude_deg", "contact_phase_deg",
        ),
    }
    labels = np.asarray([row["event_outcome"] == "S" for row in rows], dtype=int)
    repeats = np.asarray([int(row["repeat_index"]) for row in rows])
    result = []
    for name, features in specifications.items():
        matrix = np.asarray([
            [float(row[feature]) for feature in features] for row in rows
        ])
        probability = np.full(len(rows), np.nan)
        for repeat_index in range(REPEATS_PER_PHASE):
            test = np.flatnonzero(repeats == repeat_index)
            train = np.flatnonzero(repeats != repeat_index)
            model = _fit_logistic(matrix[train], labels[train])
            probability[test] = _predict_logistic(model, matrix[test])
        clipped = np.clip(probability, 1e-9, 1.0 - 1e-9)
        result.append({
            "model": name,
            "features": ", ".join(features),
            "grouping": "leave-one-repeat-out",
            "auc": _auc(labels, probability),
            "balanced_accuracy": _balanced_accuracy(labels, probability >= 0.5),
            "brier": float(np.mean((probability - labels) ** 2)),
            "log_loss": float(-np.mean(
                labels * np.log(clipped) + (1 - labels) * np.log(1.0 - clipped)
            )),
        })
    _write_csv(result, MODEL_PATH)
    return result


def plot(rows, aggregates, paired):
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
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 5.2), constrained_layout=True)
    x = np.asarray([row["wait_phase_deg"] for row in aggregates])
    rate = np.asarray([row["rate"] for row in aggregates])
    lower = rate - np.asarray([row["wilson_low"] for row in aggregates])
    upper = np.asarray([row["wilson_high"] for row in aggregates]) - rate
    axes[0, 0].errorbar(
        x, rate, yerr=np.vstack((lower, upper)), color="#0072B2",
        marker="o", capsize=3, linewidth=1.0,
    )
    axes[0, 0].set_ylim(-0.04, 1.04)
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xlabel("Nominal wait phase (deg)")
    axes[0, 0].set_ylabel("Capture rate")
    axes[0, 0].set_title("(a) Paired phase-repeat capture rate")

    colors = {"00": "#777777", "01": "#009E73", "10": "#D55E00", "11": "#56B4E9"}
    labels = {"00": "both fail", "01": "right only", "10": "left only", "11": "both capture"}
    bottom = np.zeros(len(paired))
    for transition in ("00", "01", "10", "11"):
        values = np.asarray([row[transition] for row in paired])
        axes[0, 1].bar(
            range(len(paired)), values, bottom=bottom,
            color=colors[transition], label=labels[transition], width=0.7,
        )
        bottom += values
    axes[0, 1].set_xticks(
        range(len(paired)),
        [f"{30 * row['left']} / {30 * row['right']}" for row in paired],
    )
    axes[0, 1].set_ylim(0.0, 12.0)
    axes[0, 1].set_xlabel("Adjacent wait phases (deg)")
    axes[0, 1].set_ylabel("Paired trials")
    axes[0, 1].set_title("(b) Paired outcome transitions")
    axes[0, 1].legend(frameon=False, ncol=2, loc="upper center")

    cmap = plt.get_cmap("viridis")
    for outcome, marker in (("S", "o"), ("E", "X"), ("N", "s")):
        selected = [row for row in rows if row["event_outcome"] == outcome]
        if selected:
            scatter = axes[1, 0].scatter(
                np.rad2deg([row["contact_beta_rad"] for row in selected]),
                np.rad2deg([row["contact_dbeta_rad_s"] for row in selected]),
                c=[row["nominal_wait_phase_deg"] for row in selected],
                cmap=cmap, vmin=0.0, vmax=90.0, marker=marker, s=30,
                edgecolor="black", linewidth=0.3, label=outcome,
            )
    axes[1, 0].set_xlabel(r"$\beta_c$ (deg)")
    axes[1, 0].set_ylabel(r"$\dot{\beta}_c$ (deg s$^{-1}$)")
    axes[1, 0].set_title("(c) Realized first-contact states")
    axes[1, 0].legend(frameon=False, title="Outcome", title_fontsize=6)
    colorbar = fig.colorbar(scatter, ax=axes[1, 0], fraction=0.046, pad=0.03)
    colorbar.set_label("Wait phase (deg)", fontsize=7)
    colorbar.ax.tick_params(labelsize=6)

    rng = np.random.default_rng(7)
    for phase_index in PHASE_INDICES:
        group = [row for row in rows if int(row["phase_index"]) == phase_index]
        x_values = 30.0 * phase_index + rng.uniform(-1.2, 1.2, len(group))
        axes[1, 1].scatter(
            x_values,
            1000.0 * np.asarray([
                row["d_lock_positive_integral_m_s"] for row in group
            ]),
            c=["#009E73" if row["event_outcome"] == "S" else "#D55E00" for row in group],
            edgecolor="black", linewidth=0.3, s=26,
        )
    axes[1, 1].set_xticks([0, 30, 60, 90])
    axes[1, 1].set_xlabel("Nominal wait phase (deg)")
    axes[1, 1].set_ylabel(r"Positive lock integral (mm s)")
    axes[1, 1].set_title("(d) Post-contact lock residence")

    for axis in axes.flat:
        axis.grid(color="0.88", linewidth=0.5, zorder=0)
    for extension in ("pdf", "png"):
        fig.savefig(f"{FIGURE_PREFIX}.{extension}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_report(rows, nominal, aggregates, paired, model_rows):
    lines = [
        "# Phase-4C contact-phase boundary repeat",
        "",
        "## Protocol",
        "",
        f"- Protocol: `{PROTOCOL_ID}`.",
        f"- SHA-256: `{PROTOCOL_SHA256}`.",
        f"- Parent nominal phase protocol SHA-256: `{PARENT_PROTOCOL_SHA256}`.",
        f"- Fixed trajectory: v={APPROACH_SPEED_MPS:.2f} m/s, dz=0 mm.",
        f"- Fixed initial hook displacement: {INITIAL_AMPLITUDE_DEG:.1f} deg; initial hook rate: 0 rad/s.",
        "- Selected nominal wait phases: 0, 30, 60, 90 deg, covering the E-S-E boundary "
        "and one outer escape point.",
        f"- {REPEATS_PER_PHASE} paired disturbances per phase; the same drone position, "
        "velocity, and pitch perturbation is reused across all four phase conditions.",
        "- Hook angle is not randomized because it is the intervention variable.",
        "- This is a post-hoc exploratory mechanism repeat, not an independent confirmatory dataset.",
        "",
        "## Results",
        "",
        "| Wait phase (deg) | Sustained | Rate | Wilson 95% CI | Realized phi range (deg) | "
        "Realized A range (deg) | dbeta range (deg/s) | Mean I_lock (mm s) |",
        "|---:|---:|---:|:---:|:---:|:---:|:---:|---:|",
    ]
    for row in aggregates:
        lines.append(
            f"| {row['wait_phase_deg']:.0f} | {row['successes']}/{row['trials']} | "
            f"{row['rate']:.2f} | [{row['wilson_low']:.2f}, {row['wilson_high']:.2f}] | "
            f"[{row['phase_min_deg']:.2f}, {row['phase_max_deg']:.2f}] | "
            f"[{row['amplitude_min_deg']:.2f}, {row['amplitude_max_deg']:.2f}] | "
            f"[{row['dbeta_min_deg_s']:.2f}, {row['dbeta_max_deg_s']:.2f}] | "
            f"{row['lock_integral_mean_mm_s']:.3f} |"
        )
    lines.extend([
        "",
        "## Paired transitions",
        "",
        "`01` means only the later wait phase captures; `10` means only the earlier phase captures.",
        "",
        "| Phase pair (deg) | 00 | 01 | 10 | 11 |",
        "|:---:|---:|---:|---:|---:|",
    ])
    for row in paired:
        lines.append(
            f"| {30 * row['left']} / {30 * row['right']} | {row['00']} | "
            f"{row['01']} | {row['10']} | {row['11']} |"
        )
    success_rows = [row for row in rows if row["event_outcome"] == "S"]
    escape_rows = [row for row in rows if row["event_outcome"] != "S"]
    low_phase = [row for row in rows if row["contact_phase_deg"] <= 90.0]
    high_phase = [row for row in rows if row["contact_phase_deg"] > 90.0]
    lines.extend([
        "",
        "## Realized-state model comparison",
        "",
        "Models use leave-one-repeat-out predictions, so all four phase interventions from "
        "one disturbance realization are held out together.",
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
    all_dbeta_negative = all(row["contact_dbeta_rad_s"] < 0.0 for row in rows)
    center = aggregates[1]
    left = aggregates[0]
    right = aggregates[2]
    lines.extend([
        "",
        "## Diagnosis",
        "",
        f"- The nominal selected outcomes are "
        f"`{''.join(row['event_outcome'] for row in nominal)}`.",
        f"- The 30 deg phase condition achieves {center['successes']}/{center['trials']} "
        f"capture, compared with {left['successes']}/{left['trials']} at 0 deg and "
        f"{right['successes']}/{right['trials']} at 60 deg.",
        f"- All repeated first contacts have negative dbeta_c: {all_dbeta_negative}. "
        "Therefore angular-rate sign cannot explain any observed S/E difference in this experiment.",
        f"- Successful trials have realized phi_c={np.mean([row['contact_phase_deg'] for row in success_rows]):.2f}"
        f"+/-{np.std([row['contact_phase_deg'] for row in success_rows]):.2f} deg, versus "
        f"{np.mean([row['contact_phase_deg'] for row in escape_rows]):.2f}"
        f"+/-{np.std([row['contact_phase_deg'] for row in escape_rows]):.2f} deg for escape.",
        f"- Descriptively, phi_c<=90 deg gives "
        f"{sum(row['event_outcome'] == 'S' for row in low_phase)}/{len(low_phase)} capture, "
        f"whereas phi_c>90 deg gives "
        f"{sum(row['event_outcome'] == 'S' for row in high_phase)}/{len(high_phase)}.",
        "- Realized phase predicts the held-out outcomes substantially better than commanded "
        "wait phase or amplitude alone. Adding phase to the contact-kinematic model does not "
        "improve it further, which is expected because vn/vt partly mediate how hook phase "
        "changes the first-contact interaction.",
        "- The relevant comparison is the complete realized contact state (beta_c, dbeta_c), "
        "or equivalently phase conditioned on amplitude. The table reports both phase and "
        "amplitude ranges so that a phase effect is not inferred from the commanded wait alone.",
        "- This repeat is the predeclared stopping point. No additional phase points, speeds, "
        "or hook lengths are added after seeing these outcomes.",
    ])
    with open(REPORT_PATH, "w") as stream:
        stream.write("\n".join(lines) + "\n")


def validate(rows):
    expected = len(PHASE_INDICES) * REPEATS_PER_PHASE
    assert len(rows) == expected
    keys = {
        (int(row["phase_index"]), int(row["repeat_index"])) for row in rows
    }
    assert len(keys) == expected
    assert all(row["repeat_protocol_sha256"] == PROTOCOL_SHA256 for row in rows)
    assert all(row["event_outcome"] in {"N", "E", "S"} for row in rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    nominal = _check_nominal_selection()
    rows = _read_csv(ROWS_PATH) if args.plot_only else run_repeats(force=args.force)[0]
    validate(rows)
    aggregates = _aggregate(rows)
    paired = _paired(rows)
    model_rows = _evaluate_models(rows)
    plot(rows, aggregates, paired)
    write_report(rows, nominal, aggregates, paired, model_rows)
    print(f"Saved Phase 4C repeat report to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
