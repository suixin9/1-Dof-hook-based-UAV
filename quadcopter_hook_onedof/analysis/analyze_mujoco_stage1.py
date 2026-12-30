"""Trial-level statistics and publication-format figures for Stage-1 revalidation."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from quadcopter_hook_onedof.analysis.mujoco_stage1_validation import DEFAULT_OUTPUT, METHODS, write_json


COLORS = {"legacy": "#0072B2", "c5_continuous": "#D55E00", "c5_late_lift_ablation": "#009E73"}
LABELS = {"legacy": "Original", "c5_continuous": "C5", "c5_late_lift_ablation": "Late-lift diagnostic"}
COLORS["c5_lift_shape_diagnostic"] = "#CC79A7"
LABELS["c5_lift_shape_diagnostic"] = "Same-schedule lift diagnostic"


def wilson(successes, trials, z=1.959963984540054):
    if not trials:
        return [None, None]
    rate = successes / trials
    denominator = 1 + z * z / trials
    center = (rate + z * z / (2 * trials)) / denominator
    half = z * np.sqrt(rate * (1 - rate) / trials + z * z / (4 * trials * trials)) / denominator
    return [max(0.0, float(center - half)), min(1.0, float(center + half))]


def flatten_trial(trial):
    c, m, first = trial["capture"], trial["metrics"], trial["first_contact"]
    row = {k: trial[k] for k in ("trial_id", "pair_id", "method", "target_speed_mps", "repeat", "random_seed", "trace_file")}
    row.update(outcome=c["outcome"], phase2_contact_outcome=c["phase2_contact_outcome"],
        planned_contact_time_s=trial["planned_contact_time_s"], first_contact_time_s=None if first is None else first["detected_time_s"],
        first_contact_solver_geometry_time_s=None if first is None else first["solver_geometry_time_s"],
        first_contact_delay_s=m["first_contact_delay_s"], observation_start_s=c["observation_start_s"],
        observation_duration_s=c["observation_duration_s"], geometric_contact_fraction=c["geometric_contact_fraction"],
        lock_ever_entered_early=c["lock_ever_entered_early"], lock_held_at_early_end=c["lock_held_at_early_window_end"],
        terminal_contact_fraction=c["terminal_contact_fraction"], contact_breaks=c["contact_break_count_after_first"],
        contact_reentries=c["contact_reentry_count_after_first"], continuous_contact=c["continuous_contact_entire_observation"],
        first_contact_episode_s=c["first_contact_episode_s"], longest_contact_episode_s=c["longest_contact_episode_s"],
        longest_lock_episode_s=c["longest_geometric_lock_episode_s"], position_rms_norm_m=m["position_rms_norm_m"],
        max_position_error_m=m["max_position_error_m"], max_velocity_error_mps=m["max_velocity_error_mps"],
        thrust_peak_n=m["thrust_peak_n"], saturation_any=m["saturation_any"])
    for j, axis in enumerate("xyz"):
        row[f"position_rmse_{axis}_m"] = m["position_rmse_xyz_m"][j]
        row[f"velocity_rmse_{axis}_mps"] = m["velocity_rmse_xyz_mps"][j]
    for j, axis in enumerate(("thrust", "roll", "pitch", "yaw")):
        row[f"saturation_{axis}_fraction"] = m["saturation_fraction_per_actuator"][j]
        row[f"saturation_{axis}_seconds"] = m["saturation_seconds_per_actuator"][j]
    for window in ("immediate", "early_lift", "late_lift", "post_contact"):
        for key in ("alpha_peak_rad", "alpha_signed_peak_rad", "alpha_peak_time_after_contact_s", "dalpha_peak_radps",
                    "contact_force_peak_n", "contact_impulse_vector_norm_ns", "contact_impulse_magnitude_integral_ns", "position_rms_norm_m", "thrust_peak_n"):
            row[window + "_" + key] = m[window][key]
        for vector in ("reference_velocity_abs_peak_xyz_mps", "reference_acceleration_abs_peak_xyz_mps2", "actual_velocity_abs_peak_xyz_mps"):
            for j, axis in enumerate("xyz"):
                row[window + "_" + vector.replace("xyz", axis)] = m[window][vector][j]
    for key in ("alpha", "dalpha"):
        row["pre_" + key] = None if first is None else first["pre"][key]
        row["post_first_step_" + key] = None if first is None else first["post"][key]
    row["first_step_dalpha_change_radps"] = None if first is None else first["post"]["dalpha"] - first["pre"]["dalpha"]
    for key in ("relative_velocity_normal_mps", "relative_velocity_tangent_mps", "relative_velocity_tangent_magnitude_mps"):
        row[key] = None if first is None else first[key]
    for key in ("hook_tip_pos", "hook_tip_vel", "payload_hook_pos", "payload_hook_vel", "quad_pos", "quad_vel", "hook_tip_payload_frame", "rel_vel"):
        for j, axis in enumerate("xyz"):
            row["pre_" + key + "_" + axis] = None if first is None else first["pre"][key][j]
    if first is not None:
        w, x, y, z = first["pre"]["quad_quat_wxyz"]
        row["pre_quad_pitch_rad"] = float(np.arcsin(np.clip(2 * (w * y - z * x), -1, 1)))
        row["first_step_impulse_norm_ns"] = float(np.linalg.norm(first["first_step_impulse_world_ns"]))
    else:
        row["pre_quad_pitch_rad"] = None
        row["first_step_impulse_norm_ns"] = None
    for key, value in trial["perturbation"].items():
        if isinstance(value, (list, np.ndarray)):
            for j, axis in enumerate("xyz"):
                row["perturbation_" + key + "_" + axis] = value[j]
        else:
            row["perturbation_" + key] = value
    return row


def csv_table(path, rows):
    columns = sorted(set().union(*(row.keys() for row in rows))) if rows else ["trial_id"]
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def paired_outcomes(rows, method_a="legacy", method_b="c5_continuous"):
    by_pair = {}
    for row in rows:
        by_pair.setdefault(row["pair_id"], {})[row["method"]] = row
    counts = {"both_success": 0, "original_success_c5_failure": 0, "original_failure_c5_success": 0, "both_failure": 0}
    paired = []
    for pair, values in by_pair.items():
        if not all(m in values for m in (method_a, method_b)):
            continue
        a, b = values[method_a], values[method_b]
        sa, sb = a["outcome"] == "sustained_capture", b["outcome"] == "sustained_capture"
        key = "both_success" if sa and sb else "original_success_c5_failure" if sa else "original_failure_c5_success" if sb else "both_failure"
        counts[key] += 1
        record = {"pair_id": pair, "speed_mps": a["target_speed_mps"], "repeat": a["repeat"], "method_a": method_a, "method_b": method_b,
                  "outcome_a": a["outcome"], "outcome_b": b["outcome"], "transition": key}
        for metric in ("first_contact_delay_s", "relative_velocity_normal_mps", "relative_velocity_tangent_mps", "pre_alpha", "pre_dalpha", "pre_quad_pitch_rad",
                       "first_step_dalpha_change_radps", "immediate_contact_impulse_vector_norm_ns", "post_contact_contact_force_peak_n",
                       "immediate_alpha_peak_rad", "early_lift_alpha_peak_rad", "late_lift_alpha_peak_rad", "post_contact_alpha_peak_rad",
                       "post_contact_alpha_peak_time_after_contact_s", "position_rms_norm_m", "thrust_peak_n", "saturation_pitch_fraction"):
            record[metric + "_delta_b_minus_a"] = None if a[metric] is None or b[metric] is None else b[metric] - a[metric]
        paired.append(record)
    return counts, paired


def summarize(rows, speeds):
    groups, comparisons, distributions = [], [], []
    for speed in speeds:
        for method in sorted(set(r["method"] for r in rows)):
            selected = [r for r in rows if r["target_speed_mps"] == speed and r["method"] == method]
            if not selected:
                continue
            random = [r for r in selected if r["repeat"] > 0]
            counts = {key: sum(r["outcome"] == key for r in selected) for key in ("sustained_capture", "transient_escape", "no_contact")}
            success_random = sum(r["outcome"] == "sustained_capture" for r in random)
            groups.append({"speed_mps": speed, "method": method, "trials": len(selected), **counts,
                "rate_all_trials": counts["sustained_capture"] / len(selected), "wilson95_all_descriptive": wilson(counts["sustained_capture"], len(selected)),
                "nominal_outcome": next((r["outcome"] for r in selected if r["repeat"] == 0), None),
                "perturbed_trials": len(random), "perturbed_sustained": success_random,
                "rate_perturbations": success_random / len(random) if random else None, "wilson95_perturbations": wilson(success_random, len(random)),
                "strict_uninterrupted_contact_trials": sum(r["continuous_contact"] for r in selected),
                "recapture_among_sustained": sum(r["outcome"] == "sustained_capture" and r["contact_breaks"] > 0 for r in selected),
                "saturation_any_trials": sum(r["saturation_any"] for r in selected)})
            for metric in ("first_contact_delay_s", "relative_velocity_normal_mps", "relative_velocity_tangent_mps", "pre_alpha", "pre_dalpha", "pre_quad_pitch_rad",
                           "first_step_dalpha_change_radps", "first_step_impulse_norm_ns", "immediate_contact_impulse_vector_norm_ns",
                           "post_contact_contact_force_peak_n", "immediate_alpha_peak_rad", "early_lift_alpha_peak_rad", "late_lift_alpha_peak_rad",
                           "post_contact_alpha_peak_rad", "post_contact_alpha_peak_time_after_contact_s", "position_rms_norm_m", "thrust_peak_n", "saturation_pitch_fraction"):
                values = np.array([r[metric] for r in selected if r[metric] is not None], dtype=float)
                if not len(values):
                    continue
                distributions.append({"speed_mps": speed, "method": method, "metric": metric, "n": len(values),
                    "mean": float(values.mean()), "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                    "min": float(values.min()), "q25": float(np.percentile(values, 25)), "median": float(np.median(values)),
                    "q75": float(np.percentile(values, 75)), "max": float(values.max())})
        selected = [r for r in rows if r["target_speed_mps"] == speed]
        counts, pairs = paired_outcomes(selected)
        comparisons.append({"speed_mps": speed, **counts, "pairs": len(pairs),
            "success_rate_delta_c5_minus_original": (counts["original_failure_c5_success"] - counts["original_success_c5_failure"]) / len(pairs)})
    return groups, comparisons, distributions


def failure_rows(rows):
    failures = []
    for row in rows:
        if row["outcome"] == "sustained_capture":
            continue
        reasons = []
        if row["outcome"] == "no_contact":
            reasons.append("No geometric hook/payload contact in complete rollout")
        if not row["lock_ever_entered_early"]:
            reasons.append("Hook tip did not enter existing Phase2 lock region in first 0.6s")
        elif not row["lock_held_at_early_end"]:
            reasons.append("Exited Phase2 lock region by end of first-contact+0.6s")
        if row["geometric_contact_fraction"] < 0.8:
            reasons.append("Geometric contact fraction below 0.8 over actual first-contact+2s")
        if row["terminal_contact_fraction"] <= 0.8:
            reasons.append("Contact not retained in terminal 0.5s window")
        failures.append(dict(row, observed_failure_conditions="; ".join(reasons),
                             causal_interpretation="Observed failures; causality must be assessed with paired state/impulse/lift/control evidence"))
    return failures


def figures(rows, trials, manifest, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    output = Path(output)
    files = []
    speeds = manifest["speeds"]
    cache = {}
    trial_map = {t["trial_id"]: t for t in trials}

    def trace(trial_id):
        if trial_id not in cache:
            with np.load(trial_map[trial_id]["trace_file"]) as data:
                # Cache selected curve arrays only, not all raw qpos/qvel.
                cache[trial_id] = {k: data[k] for k in ("t", "state_t", "quad_pos", "quad_vel", "alpha", "dalpha", "controller_command", "actuator_force",
                    "reference_position", "reference_velocity", "reference_acceleration", "contact_present", "lock_margin", "contact_force_world_on_hook")}
        return cache[trial_id]

    def save(fig, name):
        fig.tight_layout()
        for extension in ("png", "pdf"):
            file = output / f"{name}.{extension}"
            fig.savefig(str(file), dpi=220, bbox_inches="tight")
            files.append(file.name)
        plt.close(fig)

    def scatter_groups(ax, metric, label, main_only=True):
        rng = np.random.default_rng(7)
        for s, speed in enumerate(speeds):
            for i, method in enumerate(METHODS):
                group = [r for r in rows if r["target_speed_mps"] == speed and r["method"] == method and r[metric] is not None]
                x = s + (i - .5) * .25
                values = [r[metric] for r in group]
                if not values:
                    continue
                ax.scatter(x + rng.uniform(-.035, .035, len(values)), values, s=14, alpha=.65, color=COLORS[method], label=LABELS[method] if s == 0 else None)
                ax.plot([x - .05, x + .05], [np.median(values)] * 2, color=COLORS[method], lw=2)
                nominal = next((r[metric] for r in group if r["repeat"] == 0), None)
                if nominal is not None:
                    ax.scatter([x], [nominal], marker="*", s=75, edgecolor="black", linewidth=.4, color=COLORS[method])
        ax.set(xticks=np.arange(len(speeds)), xticklabels=[str(s) for s in speeds], xlabel="Target Hook-tip speed (m/s)", ylabel=label)
        ax.grid(axis="y", alpha=.2)
        ax.legend(fontsize=8)

    rates, changes, _ = summarize(rows, speeds)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for method in METHODS:
        group = [r for r in rates if r["method"] == method]
        x = np.arange(len(group)) + (-.04 if method == "legacy" else .04)
        y = np.array([r["rate_perturbations"] for r in group])
        lo = np.array([r["wilson95_perturbations"][0] for r in group]); hi = np.array([r["wilson95_perturbations"][1] for r in group])
        axes[0].errorbar(x, y, yerr=[y - lo, hi - y], marker="o", capsize=3, color=COLORS[method], label=LABELS[method])
    axes[0].set(xticks=np.arange(len(speeds)), xticklabels=speeds, ylim=(-.03, 1.03), xlabel="Target speed (m/s)", ylabel="Sustained capture rate (15 perturbations)")
    axes[0].legend(); axes[0].grid(alpha=.2)
    for i, (key, label, color) in enumerate((("original_success_c5_failure", "Original S -> C5 failure", "#D55E00"), ("original_failure_c5_success", "Original failure -> C5 S", "#009E73"))):
        axes[1].bar(np.arange(len(speeds)) + (i - .5) * .3, [r[key] for r in changes], width=.28, color=color, label=label)
    axes[1].set(xticks=np.arange(len(speeds)), xticklabels=speeds, xlabel="Target speed (m/s)", ylabel="Paired changes (16 pairs incl. nominal)")
    axes[1].legend(); axes[1].grid(axis="y", alpha=.2)
    save(fig, "01_capture_rates_and_pairs")
    for name, panels in (
        ("02_precontact_distributions", [("first_contact_delay_s", "Actual - planned contact time (s)"), ("relative_velocity_normal_mps", "Pre-impact relative normal speed (m/s)"),
            ("relative_velocity_tangent_mps", "Pre-impact relative tangent speed (m/s)"), ("pre_alpha", "Pre-impact alpha (rad)"), ("pre_dalpha", "Pre-impact alpha rate (rad/s)"), ("pre_quad_pitch_rad", "Pre-impact drone pitch (rad)")]),
        ("03_impulse_and_swing", [("first_step_impulse_norm_ns", "First solver-step contact impulse (N s)"), ("immediate_contact_impulse_vector_norm_ns", "First 50ms net contact impulse (N s)"),
            ("post_contact_contact_force_peak_n", "First 2s contact force peak (N)"), ("immediate_alpha_peak_rad", "0-50ms alpha peak (rad)"), ("early_lift_alpha_peak_rad", "50-600ms alpha peak (rad)"), ("late_lift_alpha_peak_rad", "600ms-2s alpha peak (rad)")]),
        ("04_tracking_and_control", [("position_rms_norm_m", "Full position RMS norm (m)"), ("position_rmse_z_m", "Z position RMSE (m)"), ("thrust_peak_n", "Peak simulated thrust command (N)"),
            ("saturation_thrust_fraction", "Thrust saturation fraction"), ("saturation_pitch_fraction", "Pitch torque saturation fraction"), ("post_contact_alpha_peak_time_after_contact_s", "Alpha peak time after actual contact (s)")])):
        fig, axes = plt.subplots(2, 3, figsize=(13, 7))
        for ax, (metric, label) in zip(axes.flat, panels):
            scatter_groups(ax, metric, label)
        save(fig, name)

    for name, nominal in (("05_nominal_swing", True), ("06_perturbed_swing", False)):
        fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True)
        grid = np.arange(-.2, 2.0001, .002)
        for ax, speed in zip(axes.flat, speeds):
            for method in METHODS:
                group = [r for r in rows if r["target_speed_mps"] == speed and r["method"] == method and (r["repeat"] == 0 if nominal else r["repeat"] > 0) and r["first_contact_time_s"] is not None]
                curves = []
                for row in group:
                    d = trace(row["trial_id"]); relative = d["t"] - row["first_contact_time_s"]
                    curve = np.interp(grid, relative, d["alpha"])
                    curves.append(curve)
                    if not nominal:
                        ax.plot(grid, curve, color=COLORS[method], lw=.6, alpha=.12)
                if curves:
                    curves = np.asarray(curves)
                    ax.plot(grid, np.median(curves, axis=0), color=COLORS[method], label=LABELS[method])
                    if not nominal:
                        ax.fill_between(grid, np.percentile(curves, 25, axis=0), np.percentile(curves, 75, axis=0), color=COLORS[method], alpha=.18)
            ax.axvline(0, color="black", linestyle=":"); ax.axvline(.6, color="0.6", linestyle=":")
            ax.set(title=f"Target speed {speed:g}m/s", xlabel="Time since actual first contact (s)", ylabel="Hook alpha (rad)")
            ax.grid(alpha=.2); ax.legend(fontsize=8)
        save(fig, name)

    fig, axes = plt.subplots(len(speeds), 3, figsize=(13, 10))
    for s, speed in enumerate(speeds):
        for method in METHODS:
            reference = np.load(output / f"reference_{method}_v{speed:g}.npz")
            row = next(r for r in rows if r["target_speed_mps"] == speed and r["method"] == method and r["repeat"] == 0)
            relative = reference["t"] - row["planned_contact_time_s"]
            mask = (relative >= -.3) & (relative <= 1.8)
            for j, key in enumerate(("position", "velocity", "acceleration")):
                axes[s, j].plot(relative[mask], reference[key][mask, 0], color=COLORS[method], label=LABELS[method]+" X")
                axes[s, j].plot(relative[mask], reference[key][mask, 2], color=COLORS[method], linestyle="--", label=LABELS[method]+" Z")
                axes[s, j].set(ylabel=["Position (m)", "Velocity (m/s)", "Acceleration (m/s^2)"][j], title=f"{speed:g}m/s")
                axes[s, j].axvline(0, color="0.3", linestyle=":"); axes[s, j].grid(alpha=.2)
        for j in range(3):
            axes[s, j].set_xlabel("Time since planned reference event (s)")
            if s == 0:
                axes[s, j].legend(fontsize=7)
    save(fig, "07_reference_comparison")

    fig, axes = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
    for method in sorted(set(r["method"] for r in rows)):
        selected = next((r for r in rows if r["target_speed_mps"] == 1.5 and r["repeat"] == 0 and r["method"] == method), None)
        if selected is None:
            continue
        d = trace(selected["trial_id"]); time = d["t"] - selected["first_contact_time_s"]
        mask = (time >= -.2) & (time <= 2)
        axes[0].plot(time[mask], d["alpha"][mask], color=COLORS[method], label=LABELS[method])
        axes[1].plot(time[mask], d["reference_acceleration"][mask, 0], color=COLORS[method], label=LABELS[method]+" X")
        axes[1].plot(time[mask], d["reference_acceleration"][mask, 2], color=COLORS[method], linestyle="--", label=LABELS[method]+" Z")
        axes[2].plot(time[mask], d["controller_command"][mask, 0], color=COLORS[method], label=LABELS[method])
        axes[3].plot(time[mask], d["actuator_force"][mask, 2], color=COLORS[method], label=LABELS[method])
    for ax, label in zip(axes, ("Hook alpha (rad)", "Reference acceleration (m/s^2)", "Simulated thrust (N)", "Applied pitch torque (N m)")):
        ax.set_ylabel(label); ax.axvline(0, color="black", linestyle=":"); ax.axvline(.7, color="green", linestyle=":")
        ax.grid(alpha=.2); ax.legend(fontsize=8, ncol=3)
    axes[-1].set_xlabel("Time since actual first contact (s); diagnostic splice near +0.7s")
    save(fig, "08_nominal_lift_ablation_and_controls")

    failure_dir = output / "failure_figures"
    failure_dir.mkdir(exist_ok=True)
    for row in failure_rows(rows):
        d = trace(row["trial_id"])
        anchor = row["first_contact_time_s"] if row["first_contact_time_s"] is not None else row["planned_contact_time_s"]
        relative = d["t"] - anchor
        fig, axes = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
        axes[0].plot(relative, d["alpha"], color=COLORS[row["method"]], label="Hook alpha")
        axes[0].set_ylabel("Alpha (rad)"); axes[0].set_title(row["trial_id"] + ": " + row["outcome"])
        axes[1].plot(relative, d["lock_margin"] * 1000, color="black", label="Phase2 lock margin")
        axes[1].plot(relative, d["contact_present"] * 10, color=COLORS[row["method"]], alpha=.5, label="Geometric contact (10=yes)")
        axes[1].set(ylabel="Lock margin (mm) / contact", xlabel="Time since actual contact (planned fallback if no contact), s")
        for ax in axes:
            ax.axvline(0, color="0.4", linestyle=":"); ax.axvline(.6, color="0.4", linestyle=":")
            ax.grid(alpha=.2); ax.legend(fontsize=8)
        fig.tight_layout()
        for extension in ("png", "pdf"):
            path = failure_dir / (row["trial_id"] + "." + extension)
            fig.savefig(str(path), dpi=160, bbox_inches="tight")
            files.append(str(path.relative_to(output)))
        plt.close(fig)
    return files


def analyze(directory):
    output = Path(directory)
    manifest = json.loads((output / "manifest.json").read_text())
    trials = json.loads((output / "all_trials.json").read_text())
    if (output / "lift_shape_diagnostic_trials.json").exists():
        trials.extend(json.loads((output / "lift_shape_diagnostic_trials.json").read_text()))
    main = [t for t in trials if t["method"] in METHODS]
    expected = len(manifest["speeds"]) * (manifest["repeats"] + 1) * 2
    if len(main) != expected or len(set(t["trial_id"] for t in trials)) != len(trials):
        raise ValueError("Main trials are incomplete or duplicated")
    rows = [flatten_trial(t) for t in trials]
    rates, pairs, distributions = summarize(rows, manifest["speeds"])
    _, paired_rows = paired_outcomes(rows)
    failures = failure_rows(rows)
    csv_table(output / "trial_results.csv", rows)
    csv_table(output / "capture_rates.csv", rates)
    csv_table(output / "paired_success_changes.csv", pairs)
    csv_table(output / "paired_metric_deltas.csv", paired_rows)
    csv_table(output / "metric_distributions.csv", distributions)
    csv_table(output / "failure_cases.csv", failures)
    ablation_counts, ablation_pairs = paired_outcomes(rows, "c5_continuous", "c5_late_lift_ablation")
    csv_table(output / "ablation_paired_deltas.csv", ablation_pairs)
    shape_counts, shape_pairs = paired_outcomes(rows, "c5_continuous", "c5_lift_shape_diagnostic")
    csv_table(output / "lift_shape_paired_deltas.csv", shape_pairs)
    # Verify physical common history, not merely common planning commands.
    ablation_prefix = []
    by_id = {t["trial_id"]: t for t in trials}
    for pair in manifest["pairs"]:
      for method, delay in (("c5_late_lift_ablation", .7), ("c5_lift_shape_diagnostic", .1)):
        aid = pair["pair_id"] + "_" + method
        bid = pair["pair_id"] + "_c5_continuous"
        if aid not in by_id:
            continue
        a, b = by_id[aid], by_id[bid]
        with np.load(a["trace_file"]) as da, np.load(b["trace_file"]) as db:
            splice = b["planned_contact_time_s"] + delay + .001
            mask_a, mask_b = da["t"] <= splice + 1e-9, db["t"] <= splice + 1e-9
            ablation_prefix.append({"pair_id": pair["pair_id"], "method": method, "splice_absolute_s": splice,
                "qpos_exactly_equal_until_splice": bool(np.array_equal(da["qpos"][mask_a], db["qpos"][mask_b])),
                "qvel_exactly_equal_until_splice": bool(np.array_equal(da["qvel"][mask_a], db["qvel"][mask_b])),
                "first_contact_before_state_equal": a["first_contact"]["pre"] == b["first_contact"]["pre"]})
    summary = {"main_rollouts": len(main), "diagnostic_rollouts": len(trials) - len(main),
        "success_rates": rates, "paired_success_changes": pairs, "distributions": distributions,
        "failures": failures, "ablation_counts": ablation_counts, "lift_shape_diagnostic_counts": shape_counts,
        "ablation_methods": ["c5_continuous", "c5_late_lift_ablation"],
        "lift_shape_diagnostic_methods": ["c5_continuous", "c5_lift_shape_diagnostic"],
        "ablation_common_physical_history": ablation_prefix,
        "statistical_scope": "16 total trials per main speed/method include one fixed nominal. Formal robustness Wilson intervals use the 15 independently drawn perturbations; all-16 intervals are descriptive only. Paired contrasts use shared perturbations.",
        "success_scope": "Offline geometric-contact plus Phase2 early lock and terminal holding criteria, permits short breaks and recontacts. Force duty is not used. Exact uninterrupted contact is a separate observable, not asserted by sustained_capture."}
    summary["figure_files"] = figures(rows, trials, manifest, output)
    write_json(output / "analysis_summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    summary = analyze(args.input_dir)
    print("Main rollouts:", summary["main_rollouts"], "diagnostics:", summary["diagnostic_rollouts"])
    for row in summary["success_rates"]:
        print(row["speed_mps"], row["method"], row["sustained_capture"], "/", row["trials"])


if __name__ == "__main__":
    main()
