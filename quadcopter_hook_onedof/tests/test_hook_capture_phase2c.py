import argparse
import csv
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from quadcopter_hook_onedof.planning.capture_window import (
    CaptureCommand,
    PHASE2C_CAPTURE_WINDOW,
    capture_velocity_from_command,
)
from quadcopter_hook_onedof.planning.hook_tip_flatness import (
    construct_cable_equivalent_hook_tip_reference,
)
from quadcopter_hook_onedof.tests.test_hook_capture_boundary_phase2 import (
    _nominal_contact_basis,
)
from quadcopter_hook_onedof.tests.test_hook_capture_phase2 import (
    PHASE2_DATA_DIR,
    PHASE2_RESULTS_DIR,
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
    ROBUSTNESS_RUNS,
    ROBUSTNESS_SEED,
    _build_phase1_references,
    _make_initial_perturbation,
)


PHASE2C_HOLD_DURATION = 0.0
PHASE2C_HOLD_COMMAND = PHASE2C_CAPTURE_WINDOW.center()
PHASE2C_TUNING_RUNS = 5

METHOD_ORDER = (
    "baseline_com",
    "fixed_x_offset",
    "hook_tip_flatness",
    "capture_window_hook_tip",
)
METHOD_LABELS = {
    "baseline_com": "COM baseline",
    "fixed_x_offset": "fixed x-offset",
    "hook_tip_flatness": "single-point hook-tip",
    "capture_window_hook_tip": "capture-window hook-tip",
}
METHOD_COLORS = {
    "baseline_com": "tab:blue",
    "fixed_x_offset": "tab:orange",
    "hook_tip_flatness": "tab:red",
    "capture_window_hook_tip": "tab:green",
}

CAPTURE_WINDOW_METHOD = "capture_window_hook_tip"


def _write_feature_csv(rows, path):
    scalar_rows = [
        {key: value for key, value in row.items() if np.isscalar(value) or isinstance(value, str)}
        for row in rows
    ]
    keys = sorted({key for row in scalar_rows for key in row})
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(scalar_rows)


def _build_capture_window_reference(normal_world,
                                    tangent_world,
                                    command=None,
                                    hold_duration=PHASE2C_HOLD_DURATION,
                                    hold_command=None,
                                    label="4 capture-window hook-tip"):
    command = PHASE2C_CAPTURE_WINDOW.center() if command is None else PHASE2C_CAPTURE_WINDOW.clip(command)
    hold_command = PHASE2C_HOLD_COMMAND if hold_command is None else hold_command
    capture_velocity = capture_velocity_from_command(command, normal_world, tangent_world)
    hold_velocity = capture_velocity_from_command(hold_command, normal_world, tangent_world)

    init_pos_load = np.array([0.0, 0.0, 0.64])
    init_yaw_load = 0.0
    target_pos_load = np.array([9.0, 0.0, 0.66])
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
        capture_z_offset=PHASE1_CAPTURE_Z_OFFSET + command.dp_z,
        hook_height_margin=HOOK_HEIGHT_MARGIN,
        capture_velocity=capture_velocity,
        capture_acceleration=np.zeros(3),
        capture_hold_duration=hold_duration,
        capture_hold_velocity=hold_velocity,
        lift_height=LIFT_HEIGHT,
        cruise_extra_s=CRUISE_EXTRA_S,
        terminal_mode="position_velocity_acceleration",
        travel_axis="x",
    )
    reference_effort = float(np.sum(np.linalg.norm(acc, axis=1) ** 2) * DT)
    return {
        "label": label,
        "variant": {
            "kind": "capture_window_hook_tip",
            "speed": float(np.linalg.norm(capture_velocity)),
            "terminal_mode": "capture_window_center",
            "dp_z_cmd": command.dp_z,
            "vn_cmd": command.vn,
            "vt_cmd": command.vt,
            "window_margin_normalized": PHASE2C_CAPTURE_WINDOW.normalized_margin(command),
            "hold_duration": float(hold_duration),
            "hold_vn_cmd": hold_command.vn,
            "hold_vt_cmd": hold_command.vt,
            "reference_effort": reference_effort,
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


def _build_phase2c_methods(normal_world, tangent_world):
    references = _build_phase1_references(target_speed=BASELINE_HOOK_SPEED)
    references[0]["label"] = "1 COM baseline"
    references[1]["label"] = "2 fixed x-offset"
    references[2]["label"] = "3 single-point hook-tip"
    references.append(_build_capture_window_reference(normal_world, tangent_world))
    return references


def _calibrate_nominal_contact_events(references, entry_basis_payload):
    calibration = {}
    print("\n=== Calibrating nominal physical contact events ===")
    for reference in references:
        reference.pop("desired_contact_time", None)
        reference.pop("analysis_hook_time", None)
        reference.pop("contact_timing_basis", None)
        record = run_reference_phase2(
            reference,
            case_id=f"calibration_{reference['variant']['kind']}",
            entry_basis_payload=entry_basis_payload,
        )
        features = record["features"]
        nominal_contact_time = float(features["first_contact_time"])
        trajectory_event_time = float(features["trajectory_event_time"])
        if not np.isfinite(nominal_contact_time):
            raise RuntimeError(f"Nominal method did not contact: {reference['label']}")
        method = reference["variant"]["kind"]
        phase_lag = nominal_contact_time - trajectory_event_time
        predicted_insertion_duration = phase_lag if method == CAPTURE_WINDOW_METHOD else 0.0
        desired_contact_time = trajectory_event_time + predicted_insertion_duration

        reference["desired_contact_time"] = desired_contact_time
        reference["analysis_hook_time"] = nominal_contact_time
        reference["contact_timing_basis"] = (
            "planned_window_entry_plus_nominal_guided_insertion"
            if method == CAPTURE_WINDOW_METHOD else "planned_hook_event"
        )
        reference["variant"]["nominal_contact_time"] = nominal_contact_time
        reference["variant"]["nominal_contact_phase_lag"] = phase_lag
        reference["variant"]["t_hook_event_desired"] = trajectory_event_time
        reference["variant"]["t_window_entry_desired"] = (
            trajectory_event_time if method == CAPTURE_WINDOW_METHOD else np.nan
        )
        reference["variant"]["predicted_insertion_duration"] = predicted_insertion_duration
        reference["variant"]["t_contact_desired"] = desired_contact_time
        calibration[method] = {
            "t_hook_event_desired": trajectory_event_time,
            "t_window_entry_desired": (
                trajectory_event_time if method == CAPTURE_WINDOW_METHOD else np.nan
            ),
            "predicted_insertion_duration": predicted_insertion_duration,
            "desired_physical_contact_time": desired_contact_time,
            "nominal_contact_time_measured": nominal_contact_time,
            "nominal_contact_phase_lag": phase_lag,
        }
        print(
            "{}: hook event={:.4f}s, desired physical contact={:.4f}s, "
            "nominal measured contact={:.4f}s, phase={:+.4f}s".format(
                reference["label"], trajectory_event_time, desired_contact_time,
                nominal_contact_time, phase_lag
            )
        )
    return calibration


def _annotate_method_features(record, reference, repeat_idx):
    features = record["features"]
    actual_contact_time = float(features["first_contact_time"])
    desired_contact_time = float(reference["variant"]["t_contact_desired"])
    nominal_contact_time = float(reference["variant"]["nominal_contact_time"])
    features.update({
        "method_key": reference["variant"]["kind"],
        "method_label": METHOD_LABELS.get(reference["variant"]["kind"], reference["label"]),
        "repeat_idx": int(repeat_idx),
        "t_hook_event_desired": float(reference["variant"]["t_hook_event_desired"]),
        "t_window_entry_desired": float(reference["variant"]["t_window_entry_desired"]),
        "predicted_insertion_duration": float(
            reference["variant"]["predicted_insertion_duration"]
        ),
        "t_contact_desired": desired_contact_time,
        "t_contact_actual": actual_contact_time,
        "signed_physical_contact_timing_error": actual_contact_time - desired_contact_time,
        "abs_physical_contact_timing_error": abs(actual_contact_time - desired_contact_time),
        "repeatability_residual": actual_contact_time - nominal_contact_time,
    })
    for key, value in reference["variant"].items():
        if np.isscalar(value) or isinstance(value, str):
            features[key] = value
    return features


def _finite_values(rows, key):
    values = np.asarray([row.get(key, np.nan) for row in rows], dtype=float)
    return values[np.isfinite(values)]


def summarize_methods(rows):
    summary = []
    print("\n=== Phase 2C four-method robustness comparison ===")
    for method in METHOD_ORDER:
        group = [row for row in rows if row["method_key"] == method]
        if not group:
            continue
        sustained_rate = float(np.mean([row["outcome"] == "sustained_capture" for row in group]))
        entered_escape_rate = float(np.mean([row["capture_mode"] == "entered_then_escape" for row in group]))
        graze_rate = float(np.mean([row["capture_mode"] == "graze_no_lock" for row in group]))
        item = {
            "method_key": method,
            "method_label": METHOD_LABELS[method],
            "n": len(group),
            "sustained_rate": sustained_rate,
            "entered_escape_rate": entered_escape_rate,
            "graze_rate": graze_rate,
            "nominal_contact_phase_lag": float(np.mean(_finite_values(group, "nominal_contact_phase_lag"))),
        }
        for key in (
            "abs_physical_contact_timing_error",
            "signed_physical_contact_timing_error",
            "repeatability_residual",
            "s_win",
            "force_peak",
        ):
            values = _finite_values(group, key)
            item[f"{key}_mean"] = float(np.mean(values)) if values.size else np.nan
            item[f"{key}_std"] = float(np.std(values)) if values.size else np.nan
        summary.append(item)
        print(
            "{}: sustained={:.1%}, entered-escape={:.1%}, graze={:.1%}, "
            "nominal phase={:+.4f}s, physical |timing error|={:.4f}+/-{:.4f}s, "
            "repeatability={:+.4f}+/-{:.4f}s, "
            "S_win={:.4f}+/-{:.4f}, F_peak={:.3f}+/-{:.3f}N".format(
                METHOD_LABELS[method],
                sustained_rate,
                entered_escape_rate,
                graze_rate,
                item["nominal_contact_phase_lag"],
                item["abs_physical_contact_timing_error_mean"],
                item["abs_physical_contact_timing_error_std"],
                item["repeatability_residual_mean"],
                item["repeatability_residual_std"],
                item["s_win_mean"],
                item["s_win_std"],
                item["force_peak_mean"],
                item["force_peak_std"],
            )
        )
    return summary


def plot_method_comparison(summary):
    os.makedirs(PHASE2_RESULTS_DIR, exist_ok=True)
    methods = [item["method_key"] for item in summary]
    labels = [METHOD_LABELS[method] for method in methods]
    colors = [METHOD_COLORS[method] for method in methods]
    x = np.arange(len(methods))

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.5))
    width = 0.36
    axes[0, 0].bar(
        x - width / 2,
        [item["sustained_rate"] for item in summary],
        width,
        label="sustained",
        color=colors,
    )
    axes[0, 0].bar(
        x + width / 2,
        [item["entered_escape_rate"] for item in summary],
        width,
        label="entered then escaped",
        color=colors,
        alpha=0.42,
        hatch="//",
    )
    axes[0, 0].set_ylim(0.0, 1.05)
    axes[0, 0].set_ylabel("rate")
    axes[0, 0].legend(fontsize=8)

    panels = [
        (
            axes[0, 1],
            "abs_physical_contact_timing_error",
            r"$|t_{contact}-t_{contact,desired}|$ (s)",
        ),
        (axes[1, 0], "s_win", r"$S_{win}$"),
        (axes[1, 1], "force_peak", r"$F_{peak}$ (N)"),
    ]
    for ax, key, ylabel in panels:
        ax.bar(
            x,
            [item[f"{key}_mean"] for item in summary],
            yerr=[item[f"{key}_std"] for item in summary],
            capsize=3,
            color=colors,
        )
        ax.set_ylabel(ylabel)
    axes[0, 1].set_title("Physical-contact timing error")

    for ax in axes.ravel():
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=14, ha="right")
        ax.grid(True, axis="y", alpha=0.3)
    fig.suptitle("Phase 2C robustness: point target versus capture window")
    fig.tight_layout()
    fig.savefig(
        os.path.join(PHASE2_RESULTS_DIR, "phase2c_four_method_robustness.png"),
        dpi=170,
    )


def plot_timing_decomposition(summary, calibration):
    methods = [item["method_key"] for item in summary]
    labels = [METHOD_LABELS[method] for method in methods]
    colors = [METHOD_COLORS[method] for method in methods]
    x = np.arange(len(methods))
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))

    axes[0].bar(
        x,
        [item["signed_physical_contact_timing_error_mean"] for item in summary],
        yerr=[item["signed_physical_contact_timing_error_std"] for item in summary],
        capsize=3,
        color=colors,
    )
    axes[0].axhline(0.0, color="black", linewidth=0.8)
    axes[0].set_ylabel(r"$t_{contact}-t_{contact,desired}$ (s)")
    axes[0].set_title("Signed physical-contact timing error")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=14, ha="right")

    window_item = next(item for item in summary if item["method_key"] == CAPTURE_WINDOW_METHOD)
    insertion_duration = calibration[CAPTURE_WINDOW_METHOD]["predicted_insertion_duration"]
    axes[1].bar(
        [0, 1],
        [insertion_duration, window_item["abs_physical_contact_timing_error_mean"]],
        yerr=[0.0, window_item["abs_physical_contact_timing_error_std"]],
        capsize=3,
        color=["tab:gray", METHOD_COLORS[CAPTURE_WINDOW_METHOD]],
    )
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels(["nominal guided\ninsertion duration", "physical timing\nerror"])
    axes[1].set_ylabel("time (s)")
    axes[1].set_title("Capture-window timing decomposition")

    for ax in axes:
        ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(
        os.path.join(PHASE2_RESULTS_DIR, "phase2c_timing_decomposition.png"),
        dpi=170,
    )


def _save_results(rows, summary, calibration):
    os.makedirs(PHASE2_DATA_DIR, exist_ok=True)
    csv_path = os.path.join(PHASE2_DATA_DIR, "phase2c_four_method_rows.csv")
    pickle_path = os.path.join(PHASE2_DATA_DIR, "simu_phase2c_four_method.pickle")
    _write_feature_csv(rows, csv_path)
    with open(pickle_path, "wb") as f:
        pickle.dump({
            "capture_window": PHASE2C_CAPTURE_WINDOW,
            "hold_duration": PHASE2C_HOLD_DURATION,
            "hold_command": PHASE2C_HOLD_COMMAND,
            "rows": rows,
            "summary": summary,
            "contact_time_calibration": calibration,
        }, f)
    print(f"Saved Phase 2C rows to: {csv_path}")
    print(f"Saved Phase 2C compact data to: {pickle_path}")


def run_four_method_comparison(num_runs=ROBUSTNESS_RUNS, seed=ROBUSTNESS_SEED):
    normal_world, tangent_world, entry_basis_payload, _ = _nominal_contact_basis()
    references = _build_phase2c_methods(normal_world, tangent_world)
    calibration = _calibrate_nominal_contact_events(references, entry_basis_payload)
    rng = np.random.default_rng(seed)
    perturbations = [_make_initial_perturbation(rng) for _ in range(num_runs)]
    rows = []
    total = len(references) * len(perturbations)
    run_idx = 0
    for repeat_idx, perturbation in enumerate(perturbations):
        for reference in references:
            run_idx += 1
            case_id = f"phase2c_{reference['variant']['kind']}_r{repeat_idx:02d}"
            print(f"phase2c {run_idx:03d}/{total}: {case_id}", flush=True)
            record = run_reference_phase2(
                reference,
                perturbation=perturbation,
                case_id=case_id,
                entry_basis_payload=entry_basis_payload,
            )
            rows.append(_annotate_method_features(record, reference, repeat_idx))

    summary = summarize_methods(rows)
    plot_method_comparison(summary)
    plot_timing_decomposition(summary, calibration)
    _save_results(rows, summary, calibration)
    return rows, summary


def run_hold_tuning(num_runs=PHASE2C_TUNING_RUNS, seed=ROBUSTNESS_SEED):
    normal_world, tangent_world, entry_basis_payload, _ = _nominal_contact_basis()
    center = PHASE2C_CAPTURE_WINDOW.center()
    candidates = [
        ("no hold", 0.0, PHASE2C_HOLD_COMMAND),
        ("entry hold 0.1s", 0.1, center),
        ("entry hold 0.2s", 0.2, center),
        ("entry hold 0.3s", 0.3, center),
        ("tapered hold 0.2s", 0.2, CaptureCommand(dp_z=0.0, vn=0.6, vt=0.15)),
        ("tangential hold 0.4s", 0.4, CaptureCommand(dp_z=0.0, vn=0.0, vt=0.10)),
    ]
    rng = np.random.default_rng(seed)
    perturbations = [_make_initial_perturbation(rng) for _ in range(num_runs)]
    rows = []
    total = len(candidates) * num_runs
    run_idx = 0
    for candidate_idx, (label, duration, hold_command) in enumerate(candidates):
        reference = _build_capture_window_reference(
            normal_world,
            tangent_world,
            command=center,
            hold_duration=duration,
            hold_command=hold_command,
            label=label,
        )
        for repeat_idx, perturbation in enumerate(perturbations):
            run_idx += 1
            print(f"hold tuning {run_idx:02d}/{total}: {label} r{repeat_idx:02d}", flush=True)
            record = run_reference_phase2(
                reference,
                perturbation=perturbation,
                case_id=f"hold_{candidate_idx}_r{repeat_idx:02d}",
                entry_basis_payload=entry_basis_payload,
            )
            row = _annotate_method_features(record, reference, repeat_idx)
            row["hold_candidate"] = label
            rows.append(row)

    print("\n=== Phase 2C hold tuning ===")
    for label, _, _ in candidates:
        group = [row for row in rows if row["hold_candidate"] == label]
        print(
            "{}: sustained={}/{}, entered-escape={}, S_win={:.4f}, F_peak={:.3f}N".format(
                label,
                sum(row["outcome"] == "sustained_capture" for row in group),
                len(group),
                sum(row["capture_mode"] == "entered_then_escape" for row in group),
                float(np.nanmean([row["s_win"] for row in group])),
                float(np.nanmean([row["force_peak"] for row in group])),
            )
        )
    os.makedirs(PHASE2_DATA_DIR, exist_ok=True)
    csv_path = os.path.join(PHASE2_DATA_DIR, "phase2c_hold_tuning_rows.csv")
    pickle_path = os.path.join(PHASE2_DATA_DIR, "simu_phase2c_hold_tuning.pickle")
    _write_feature_csv(rows, csv_path)
    with open(pickle_path, "wb") as f:
        pickle.dump({"candidates": candidates, "rows": rows, "seed": seed}, f)
    print(f"Saved hold-tuning rows to: {csv_path}")
    return rows


def replot_existing():
    path = os.path.join(PHASE2_DATA_DIR, "simu_phase2c_four_method.pickle")
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    with open(path, "rb") as f:
        data = pickle.load(f)
    summary = summarize_methods(data["rows"])
    plot_method_comparison(summary)
    plot_timing_decomposition(summary, data["contact_time_calibration"])


def main():
    parser = argparse.ArgumentParser(description="Phase 2C capture-window planner experiments")
    parser.add_argument("--mode", choices=("tune", "compare", "replot"), default="compare")
    parser.add_argument("--runs", type=int, default=ROBUSTNESS_RUNS)
    parser.add_argument("--seed", type=int, default=ROBUSTNESS_SEED)
    args = parser.parse_args()

    if args.mode == "tune":
        run_hold_tuning(num_runs=args.runs, seed=args.seed)
    elif args.mode == "compare":
        run_four_method_comparison(num_runs=args.runs, seed=args.seed)
    else:
        replot_existing()
    plt.close("all")


if __name__ == "__main__":
    main()
