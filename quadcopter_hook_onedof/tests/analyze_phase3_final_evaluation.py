import csv
import math
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest, wilcoxon

from quadcopter_hook_onedof.tests.phase3_final_protocol import (
    APPROACH_SPEEDS,
    METHOD_ORDER,
    OUTCOME_ROWS_PATH,
    RESULTS_DIR,
    SELECTION_ROWS_PATH,
    TRIALS_PER_SPEED,
    load_and_verify_manifest,
    write_csv_atomic,
)


REPORT_PATH = RESULTS_DIR / "phase3_final_evaluation_report.md"
RATE_TABLE_PATH = RESULTS_DIR / "phase3_final_capture_rates.csv"
PAIRED_TABLE_PATH = RESULTS_DIR / "phase3_final_paired_transitions.csv"
QUALITY_TABLE_PATH = RESULTS_DIR / "phase3_final_success_quality.csv"
SELECTION_TABLE_PATH = RESULTS_DIR / "phase3_final_selection_counts.csv"
FIGURE_PREFIX = RESULTS_DIR / "phase3_final_evaluation"
SELECTION_FIGURE_PREFIX = RESULTS_DIR / "phase3_final_selection_histogram"

PAIR_ORDER = (
    ("COM+Offset", "HT-Point"),
    ("HT-Point", "HT-Offset"),
    ("HT-Offset", "HT-Retention"),
)


def _read_csv(path):
    with open(path, newline="") as stream:
        return list(csv.DictReader(stream))


def _as_float(row, key):
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError):
        return np.nan


def _wilson(successes, trials, z=1.959963984540054):
    if trials <= 0:
        return np.nan, np.nan
    p = successes / trials
    denominator = 1.0 + z * z / trials
    center = (p + z * z / (2.0 * trials)) / denominator
    radius = z * math.sqrt(
        p * (1.0 - p) / trials + z * z / (4.0 * trials * trials)
    ) / denominator
    return max(0.0, center - radius), min(1.0, center + radius)


def _stratum_rows(rows, speed, method):
    return [
        row for row in rows
        if row["method"] == method
        and (
            speed == "pooled"
            or np.isclose(_as_float(row, "task_approach_speed"), speed)
        )
    ]


def _capture_rates(rows):
    table = []
    for speed in (*APPROACH_SPEEDS, "pooled"):
        for method in METHOD_ORDER:
            group = _stratum_rows(rows, speed, method)
            successes = sum(row["event_outcome"] == "S" for row in group)
            low, high = _wilson(successes, len(group))
            counts = Counter(row["event_outcome"] for row in group)
            table.append({
                "speed": speed,
                "method": method,
                "trials": len(group),
                "no_engagement_N": counts.get("N", 0),
                "engage_escape_E": counts.get("E", 0),
                "sustained_S": successes,
                "sustained_rate": successes / len(group),
                "wilson_low": low,
                "wilson_high": high,
            })
    return table


def _paired_transitions(rows):
    table = []
    for speed in (*APPROACH_SPEEDS, "pooled"):
        for method_a, method_b in PAIR_ORDER:
            group_a = _stratum_rows(rows, speed, method_a)
            group_b = _stratum_rows(rows, speed, method_b)
            by_key_a = {
                (_as_float(row, "task_approach_speed"), int(row["repeat_index"])): row
                for row in group_a
            }
            by_key_b = {
                (_as_float(row, "task_approach_speed"), int(row["repeat_index"])): row
                for row in group_b
            }
            if set(by_key_a) != set(by_key_b):
                raise RuntimeError(
                    f"Unpaired rows for {method_a} and {method_b} at {speed}"
                )
            counts = Counter()
            for key in sorted(by_key_a):
                success_a = by_key_a[key]["event_outcome"] == "S"
                success_b = by_key_b[key]["event_outcome"] == "S"
                counts[(success_a, success_b)] += 1
            n01 = counts[(False, True)]
            n10 = counts[(True, False)]
            discordant = n01 + n10
            p_value = (
                float(binomtest(n01, discordant, p=0.5).pvalue)
                if discordant else 1.0
            )
            table.append({
                "speed": speed,
                "method_a": method_a,
                "method_b": method_b,
                "pairs": len(by_key_a),
                "n00_a_fail_b_fail": counts[(False, False)],
                "n01_a_fail_b_success": n01,
                "n10_a_success_b_fail": n10,
                "n11_a_success_b_success": counts[(True, True)],
                "success_rate_difference_b_minus_a": (n01 - n10) / len(by_key_a),
                "mcnemar_exact_p": p_value,
            })
    return table


def _summary(values):
    values = np.asarray(list(values), dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return 0, np.nan, np.nan, np.nan
    return (
        len(values),
        float(np.median(values)),
        float(np.quantile(values, 0.25)),
        float(np.quantile(values, 0.75)),
    )


def _success_quality(rows):
    table = []
    for speed in (*APPROACH_SPEEDS, "pooled"):
        for method in METHOD_ORDER:
            group = [
                row for row in _stratum_rows(rows, speed, method)
                if row["event_outcome"] == "S"
            ]
            s_count, s_median, s_q25, s_q75 = _summary(
                _as_float(row, "s_win") for row in group
            )
            f_count, f_median, f_q25, f_q75 = _summary(
                _as_float(row, "force_peak") for row in group
            )
            table.append({
                "record_type": "method_summary",
                "speed": speed,
                "method": method,
                "successful_trials": len(group),
                "s_win_finite": s_count,
                "s_win_median": s_median,
                "s_win_q25": s_q25,
                "s_win_q75": s_q75,
                "force_peak_finite": f_count,
                "force_peak_median_n": f_median,
                "force_peak_q25_n": f_q25,
                "force_peak_q75_n": f_q75,
            })

    offset = {
        (_as_float(row, "task_approach_speed"), int(row["repeat_index"])): row
        for row in rows if row["method"] == "HT-Offset"
    }
    retention = {
        (_as_float(row, "task_approach_speed"), int(row["repeat_index"])): row
        for row in rows if row["method"] == "HT-Retention"
    }
    for metric in ("s_win", "force_peak"):
        differences = []
        for key in sorted(offset):
            row_a = offset[key]
            row_b = retention[key]
            if row_a["event_outcome"] != "S" or row_b["event_outcome"] != "S":
                continue
            value_a = _as_float(row_a, metric)
            value_b = _as_float(row_b, metric)
            if np.isfinite(value_a) and np.isfinite(value_b):
                differences.append(value_b - value_a)
        differences = np.asarray(differences)
        nonzero = differences[np.abs(differences) > 1e-12]
        if not len(differences) or np.allclose(differences, 0.0, atol=1e-14):
            p_value = 1.0
        else:
            p_value = float(wilcoxon(differences).pvalue)
        count, median, q25, q75 = _summary(differences)
        table.append({
            "record_type": "paired_HT-Retention_minus_HT-Offset",
            "speed": "pooled",
            "method": metric,
            "successful_trials": count,
            "s_win_finite": np.nan,
            "s_win_median": median if metric == "s_win" else np.nan,
            "s_win_q25": q25 if metric == "s_win" else np.nan,
            "s_win_q75": q75 if metric == "s_win" else np.nan,
            "force_peak_finite": np.nan,
            "force_peak_median_n": median if metric == "force_peak" else np.nan,
            "force_peak_q25_n": q25 if metric == "force_peak" else np.nan,
            "force_peak_q75_n": q75 if metric == "force_peak" else np.nan,
            "wilcoxon_p": p_value,
            "nonzero_pairs": len(nonzero),
            "improved_pairs": int(np.count_nonzero(nonzero < 0.0)),
            "worsened_pairs": int(np.count_nonzero(nonzero > 0.0)),
            "nonzero_median_difference": (
                float(np.median(nonzero)) if len(nonzero) else 0.0
            ),
            "mean_difference_all_pairs": (
                float(np.mean(differences)) if len(differences) else np.nan
            ),
        })
    return table


def _selection_counts(selections):
    table = []
    for speed in (*APPROACH_SPEEDS, "pooled"):
        group = [
            row for row in selections
            if speed == "pooled"
            or np.isclose(_as_float(row, "task_approach_speed"), speed)
        ]
        counts = Counter(
            (
                round(1000.0 * _as_float(row, "dp_z_cmd")),
                round(_as_float(row, "pitch_cmd_deg")),
                round(_as_float(row, "yaw_cmd_deg")),
            )
            for row in group
        )
        for command, count in sorted(counts.items()):
            table.append({
                "speed": speed,
                "dp_z_mm": command[0],
                "pitch_deg": command[1],
                "yaw_deg": command[2],
                "count": count,
                "fraction": count / len(group),
            })
    return table


def _validate(rows, selections, protocol_hash):
    expected_outcomes = len(APPROACH_SPEEDS) * len(METHOD_ORDER) * TRIALS_PER_SPEED
    expected_selections = len(APPROACH_SPEEDS) * TRIALS_PER_SPEED
    if len(rows) != expected_outcomes:
        raise RuntimeError(f"Expected {expected_outcomes} outcomes, got {len(rows)}")
    if len(selections) != expected_selections:
        raise RuntimeError(
            f"Expected {expected_selections} selections, got {len(selections)}"
        )
    keys = [
        (
            _as_float(row, "task_approach_speed"),
            int(row["repeat_index"]),
            row["method"],
        )
        for row in rows
    ]
    if len(keys) != len(set(keys)):
        raise RuntimeError("Duplicate final outcome rows")
    for row in rows:
        if row["protocol_sha256"] != protocol_hash:
            raise RuntimeError("Outcome row protocol hash mismatch")
    for speed in APPROACH_SPEEDS:
        for repeat_index in range(TRIALS_PER_SPEED):
            methods = {
                row["method"] for row in rows
                if np.isclose(_as_float(row, "task_approach_speed"), speed)
                and int(row["repeat_index"]) == repeat_index
            }
            if methods != set(METHOD_ORDER):
                raise RuntimeError(
                    f"Incomplete pairing at {speed:.2f}, trial {repeat_index}"
                )


def _configure_plot_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def _plot_main(rows, rates, paired):
    _configure_plot_style()
    colors = {
        "COM+Offset": "#777777",
        "HT-Point": "#0072B2",
        "HT-Offset": "#009E73",
        "HT-Retention": "#D55E00",
    }
    labels = {
        "COM+Offset": "COM+Offset",
        "HT-Point": "HT-Point",
        "HT-Offset": "HT-Offset",
        "HT-Retention": "HT-Retention",
    }
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 5.0), constrained_layout=True)
    speed_labels = [f"{speed:.2f}" for speed in APPROACH_SPEEDS] + ["Pooled"]
    x = np.arange(len(speed_labels))
    width = 0.18
    for method_index, method in enumerate(METHOD_ORDER):
        group = [row for row in rates if row["method"] == method]
        y = np.asarray([row["sustained_rate"] for row in group])
        low = np.asarray([row["wilson_low"] for row in group])
        high = np.asarray([row["wilson_high"] for row in group])
        position = x + (method_index - 1.5) * width
        axes[0, 0].bar(
            position, y, width=width, color=colors[method], label=labels[method]
        )
        axes[0, 0].errorbar(
            position, y, yerr=np.vstack((y - low, high - y)), fmt="none",
            ecolor="0.15", elinewidth=0.7, capsize=1.8, capthick=0.7,
        )
    axes[0, 0].set_xticks(x, speed_labels)
    axes[0, 0].set_ylim(0.0, 1.08)
    axes[0, 0].set_xlabel("Approach speed (m/s)")
    axes[0, 0].set_ylabel("Sustained-capture rate")
    axes[0, 0].set_title("(a) Independent capture reliability")
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    axes[0, 0].legend_.remove() if axes[0, 0].legend_ is not None else None
    fig.legend(
        handles, legend_labels, frameon=False, ncol=4,
        loc="upper center", bbox_to_anchor=(0.5, 1.025),
    )

    transition = next(
        row for row in paired
        if row["speed"] == "pooled"
        and row["method_a"] == "HT-Offset"
        and row["method_b"] == "HT-Retention"
    )
    matrix = np.array([
        [transition["n00_a_fail_b_fail"], transition["n01_a_fail_b_success"]],
        [transition["n10_a_success_b_fail"], transition["n11_a_success_b_success"]],
    ])
    axes[0, 1].imshow(matrix, cmap="Greys", vmin=0, vmax=max(1, matrix.max()))
    threshold = 0.55 * max(1, matrix.max())
    for row_index in range(2):
        for column_index in range(2):
            axes[0, 1].text(
                column_index, row_index, str(matrix[row_index, column_index]),
                ha="center", va="center",
                color="white" if matrix[row_index, column_index] > threshold else "black",
                fontsize=10,
            )
    axes[0, 1].set_xticks([0, 1], ["Fail", "Success"])
    axes[0, 1].set_yticks([0, 1], ["Fail", "Success"])
    axes[0, 1].set_xlabel("HT-Retention")
    axes[0, 1].set_ylabel("HT-Offset")
    axes[0, 1].set_title("(b) Pooled paired transitions")

    for axis, metric, title, ylabel in (
        (axes[1, 0], "s_win", "(c) Successful-trial swing", r"$S_{\rm win}$"),
        (axes[1, 1], "force_peak", "(d) Successful-trial force", r"$F_{\rm peak}$ (N)"),
    ):
        values = [
            [
                _as_float(row, metric) for row in rows
                if row["method"] == method
                and row["event_outcome"] == "S"
                and np.isfinite(_as_float(row, metric))
            ]
            for method in METHOD_ORDER
        ]
        boxes = axis.boxplot(
            values, labels=["COM+Off.", "HT-Point", "HT-Off.", "HT-Ret."],
            patch_artist=True, showfliers=False, widths=0.62,
            medianprops={"color": "black", "linewidth": 1.0},
        )
        for patch, method in zip(boxes["boxes"], METHOD_ORDER):
            patch.set_facecolor(colors[method])
            patch.set_alpha(0.78)
        axis.set_ylabel(ylabel)
        axis.set_title(title)
        axis.tick_params(axis="x", rotation=18)
    for axis in axes.flat:
        axis.grid(color="0.88", linewidth=0.6, axis="y")
    for extension in ("pdf", "png"):
        fig.savefig(
            f"{FIGURE_PREFIX}.{extension}", bbox_inches="tight", dpi=300
        )
    plt.close(fig)


def _plot_selections(selections):
    _configure_plot_style()
    dimensions = (
        ("dp_z_cmd", 1000.0, "Selected height offset (mm)"),
        ("pitch_cmd_deg", 1.0, "Selected pitch (deg)"),
        ("yaw_cmd_deg", 1.0, "Selected yaw (deg)"),
    )
    colors = ("#009E73", "#0072B2", "#D55E00")
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.35), constrained_layout=True)
    for panel, (key, scale, xlabel) in enumerate(dimensions):
        all_values = sorted({
            round(scale * _as_float(row, key), 8) for row in selections
        })
        x = np.arange(len(all_values))
        width = 0.24
        for speed_index, speed in enumerate(APPROACH_SPEEDS):
            group = [
                row for row in selections
                if np.isclose(_as_float(row, "task_approach_speed"), speed)
            ]
            counts = Counter(
                round(scale * _as_float(row, key), 8) for row in group
            )
            axes[panel].bar(
                x + (speed_index - 1) * width,
                [counts[value] for value in all_values],
                width=width,
                color=colors[speed_index],
                label=f"{speed:.2f} m/s",
            )
        axes[panel].set_xticks(x, [f"{value:g}" for value in all_values])
        axes[panel].set_xlabel(xlabel)
        axes[panel].set_ylabel("Selections")
        axes[panel].set_title(f"({chr(97 + panel)})")
        axes[panel].grid(color="0.88", linewidth=0.6, axis="y")
    axes[0].legend(frameon=False)
    for extension in ("pdf", "png"):
        fig.savefig(
            f"{SELECTION_FIGURE_PREFIX}.{extension}",
            bbox_inches="tight", dpi=300,
        )
    plt.close(fig)


def _route_decision(paired, quality):
    transition = next(
        row for row in paired
        if row["speed"] == "pooled"
        and row["method_a"] == "HT-Offset"
        and row["method_b"] == "HT-Retention"
    )
    if (
        transition["n01_a_fail_b_success"] > transition["n10_a_success_b_fail"]
        and transition["mcnemar_exact_p"] < 0.05
    ):
        return "A"
    paired_quality = [
        row for row in quality
        if row["record_type"] == "paired_HT-Retention_minus_HT-Offset"
    ]
    improved = any(
        (
            _as_float(row, "s_win_median") < 0.0
            or _as_float(row, "force_peak_median_n") < 0.0
        )
        and _as_float(row, "wilcoxon_p") < 0.05
        for row in paired_quality
    )
    return "B" if improved else "C"


def _format_speed(speed):
    return "Pooled" if speed == "pooled" else f"{float(speed):.2f}"


def _write_report(manifest, rates, paired, quality, selection_counts, route):
    lines = [
        "# Phase-3 independent final evaluation",
        "",
        "## Protocol integrity",
        "",
        f"- Protocol: `{manifest['protocol_id']}`.",
        f"- SHA-256: `{manifest['protocol_sha256']}`.",
        "- Frozen scorer, candidate support, rollout, controller, common post-contact "
        "policy, capture criterion, and all 120 perturbations passed hash verification.",
        "- Protocol v1 was archived before any outcome was saved because a derived "
        "COM hook-reference logging array was not extended with the common completion. "
        "The logging-only defect was fixed and v2 used an entirely new seed list.",
        "- Design: 3 speeds x 4 paired methods x 40 unseen perturbations = 480 outcomes.",
        "",
        "## Sustained capture",
        "",
        "| Speed (m/s) | Method | N/E/S | Rate | 95% Wilson CI |",
        "|---:|:---|---:|---:|:---|",
    ]
    for row in rates:
        lines.append(
            f"| {_format_speed(row['speed'])} | {row['method']} | "
            f"{row['no_engagement_N']}/{row['engage_escape_E']}/"
            f"{row['sustained_S']} | {row['sustained_rate']:.3f} | "
            f"[{row['wilson_low']:.3f}, {row['wilson_high']:.3f}] |"
        )
    focus = [
        row for row in paired
        if row["method_a"] == "HT-Offset"
        and row["method_b"] == "HT-Retention"
    ]
    lines.extend([
        "",
        "## Paired HT-Offset vs. HT-Retention",
        "",
        "| Speed (m/s) | 00 | 01 | 10 | 11 | Difference | Exact p |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in focus:
        lines.append(
            f"| {_format_speed(row['speed'])} | "
            f"{row['n00_a_fail_b_fail']} | {row['n01_a_fail_b_success']} | "
            f"{row['n10_a_success_b_fail']} | {row['n11_a_success_b_success']} | "
            f"{row['success_rate_difference_b_minus_a']:+.3f} | "
            f"{row['mcnemar_exact_p']:.4f} |"
        )
    lines.extend([
        "",
        "Here 01 denotes an HT-Offset failure corrected by HT-Retention; 10 denotes "
        "the reverse. The exact p-value is the two-sided exact McNemar/binomial test.",
        "",
        "## Successful-trial quality",
        "",
        "| Method | Successful | S_win median [IQR] | F_peak median [IQR] (N) |",
        "|:---|---:|:---|:---|",
    ])
    pooled_quality = [
        row for row in quality
        if row["record_type"] == "method_summary" and row["speed"] == "pooled"
    ]
    for row in pooled_quality:
        lines.append(
            f"| {row['method']} | {row['successful_trials']} | "
            f"{row['s_win_median']:.3f} "
            f"[{row['s_win_q25']:.3f}, {row['s_win_q75']:.3f}] | "
            f"{row['force_peak_median_n']:.3f} "
            f"[{row['force_peak_q25_n']:.3f}, {row['force_peak_q75_n']:.3f}] |"
        )
    paired_quality = [
        row for row in quality
        if row["record_type"] == "paired_HT-Retention_minus_HT-Offset"
    ]
    lines.extend(["", "Paired HT-Retention minus HT-Offset differences:", ""])
    for row in paired_quality:
        metric = row["method"]
        median = (
            row["s_win_median"] if metric == "s_win"
            else row["force_peak_median_n"]
        )
        lines.append(
            f"- {metric}: common-success n={row['successful_trials']}, median "
            f"difference={median:+.4f}, nonzero pairs="
            f"{row['nonzero_pairs']} (improved/worsened="
            f"{row['improved_pairs']}/{row['worsened_pairs']}), nonzero median="
            f"{row['nonzero_median_difference']:+.4f}, mean over all pairs="
            f"{row['mean_difference_all_pairs']:+.4f}, Wilcoxon "
            f"p={row['wilcoxon_p']:.4f}. Negative differences are lower/better."
        )
    lines.extend(["", "## HT-Retention selections", ""])
    for speed in (*APPROACH_SPEEDS, "pooled"):
        group = [row for row in selection_counts if row["speed"] == speed]
        commands = ", ".join(
            f"({row['dp_z_mm']:+.0f} mm, {row['pitch_deg']:+.0f} deg, "
            f"{row['yaw_deg']:+.0f} deg): {row['count']}"
            for row in group
        )
        lines.append(f"- {_format_speed(speed)}: {commands}.")
    route_text = {
        "A": (
            "Case A. HT-Retention produces a statistically directional improvement "
            "in paired sustained capture over HT-Offset."
        ),
        "B": (
            "Case B. Capture reliability is comparable, while HT-Retention produces "
            "a significant reduction in at least one successful-trial quality metric."
        ),
        "C": (
            "Case C. The independent data do not establish added value of online "
            "selection over the fixed +10 mm correction. The defensible paper claim is "
            "hook-tip planning plus engagement-retention analysis and an independently "
            "validated robust geometric correction; the scorer remains diagnostic. "
            "The few adaptive deviations reduce swing but introduce a mixed force "
            "response, so they do not support a general transition-quality claim."
        ),
    }
    lines.extend([
        "",
        "## Frozen decision",
        "",
        f"**{route_text[route]}**",
        "",
        "This decision was generated from the predeclared endpoints without changing "
        "the scorer, candidate grid, rollout horizon, offset, controller, or seeds.",
    ])
    with open(REPORT_PATH, "w") as stream:
        stream.write("\n".join(lines) + "\n")


def analyze_and_write():
    manifest = load_and_verify_manifest()
    rows = _read_csv(OUTCOME_ROWS_PATH)
    selections = _read_csv(SELECTION_ROWS_PATH)
    _validate(rows, selections, manifest["protocol_sha256"])
    rates = _capture_rates(rows)
    paired = _paired_transitions(rows)
    quality = _success_quality(rows)
    selection_counts = _selection_counts(selections)
    route = _route_decision(paired, quality)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    write_csv_atomic(rates, RATE_TABLE_PATH)
    write_csv_atomic(paired, PAIRED_TABLE_PATH)
    write_csv_atomic(quality, QUALITY_TABLE_PATH)
    write_csv_atomic(selection_counts, SELECTION_TABLE_PATH)
    _plot_main(rows, rates, paired)
    _plot_selections(selections)
    _write_report(
        manifest, rates, paired, quality, selection_counts, route
    )
    print(f"Final analysis complete: route {route}; report={REPORT_PATH}")
    return {
        "rates": rates,
        "paired": paired,
        "quality": quality,
        "selection_counts": selection_counts,
        "route": route,
    }


def main():
    analyze_and_write()


if __name__ == "__main__":
    main()
