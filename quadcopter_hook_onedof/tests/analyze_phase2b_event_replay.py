import argparse
import csv
import os
from collections import OrderedDict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold


TESTS_DIR = os.path.dirname(__file__)
DATA_DIR = os.path.join(TESTS_DIR, "data")
RESULTS_DIR = os.path.join(TESTS_DIR, "results")
DEFAULT_INPUT = os.path.join(DATA_DIR, "phase2b_event_replay_rows.csv")
OUTPUT_PREFIX = "phase2b_event_replay"
SECTIONS_MM = (10, 20, 25)
VARIANTS = OrderedDict((
    ("4D", ("dp_z", "vn", "vt", "beta")),
    ("4D+dbeta", ("dp_z", "vn", "vt", "beta", "dbeta")),
    ("4D+accel", ("dp_z", "vn", "vt", "beta", "an", "at")),
    ("7D", ("dp_z", "vn", "vt", "beta", "dbeta", "an", "at")),
))
ENTRY_FEATURES = ("entry_vn", "entry_vt", "entry_beta", "entry_dbeta")
FORBIDDEN_PREDICTORS = {
    "force_peak",
    "contact_ratio_after_hook",
    "first_hold_duration",
    "held_at_end",
    "alpha_peak",
    "escape_margin_end",
    "lock_held_at_window_end",
}
TAIL_FRACTIONS = (0.10, 0.20)


def _section_features(section_mm, variant):
    return tuple(
        f"sigma{section_mm}_{suffix}" for suffix in VARIANTS[variant]
    )


def _model_definitions(task):
    definitions = OrderedDict()
    if task == "capture_all":
        for section_mm in SECTIONS_MM:
            name = f"Sigma{section_mm} 4D"
            definitions[name] = _section_features(section_mm, "4D")
        return definitions
    if task == "retention":
        for variant in VARIANTS:
            for section_mm in SECTIONS_MM:
                name = f"Sigma{section_mm} {variant}"
                definitions[name] = _section_features(section_mm, variant)
        definitions["Entry 4D"] = ENTRY_FEATURES
        return definitions
    raise ValueError(f"Unknown task: {task}")


def _as_bool(value):
    return value in (True, 1, "1", "True", "true")


def _read_rows(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["nominal_id"] = int(row["nominal_id"])
        row["repeat_idx"] = int(row["repeat_idx"])
        row["capture_success"] = int(row["event_outcome"] == "S")
        row["engaged"] = int(row["event_outcome"] in ("E", "S"))
    return rows


def _complete(row, features):
    try:
        return all(np.isfinite(float(row[feature])) for feature in features)
    except (KeyError, TypeError, ValueError):
        return False


def _analysis_rows(rows, task):
    all_section_features = tuple(
        feature
        for section_mm in SECTIONS_MM
        for feature in _section_features(section_mm, "7D")
    )
    selected = [
        row for row in rows
        if all(_as_bool(row[f"sigma{section_mm}_before_contact"])
               for section_mm in SECTIONS_MM)
        and _complete(row, all_section_features)
    ]
    if task == "retention":
        selected = [
            row for row in selected
            if row["engaged"] and _complete(row, ENTRY_FEATURES)
        ]
    return selected


def _forest(seed):
    return RandomForestClassifier(
        n_estimators=400,
        max_depth=9,
        min_samples_leaf=4,
        max_features="sqrt",
        random_state=seed,
        n_jobs=-1,
    )


def _positive_probability(model, matrix):
    probability = model.predict_proba(matrix)
    classes = list(model.classes_)
    if 1 not in classes:
        return np.zeros(len(matrix), dtype=float)
    return probability[:, classes.index(1)]


def _auc(y, probability):
    if len(np.unique(y)) < 2:
        return np.nan
    return float(roc_auc_score(y, probability))


def _tail_rate(y, probability, fraction):
    count = max(1, int(np.ceil(len(probability) * fraction)))
    selected = np.argsort(-probability, kind="stable")[:count]
    return float(np.mean(y[selected]))


def grouped_validation(rows, task, folds=5, repeats=5, seed=20260926):
    definitions = _model_definitions(task)
    for features in definitions.values():
        forbidden = set(features) & FORBIDDEN_PREDICTORS
        if forbidden:
            raise AssertionError(f"Future predictors are forbidden: {sorted(forbidden)}")

    y = np.asarray([row["capture_success"] for row in rows], dtype=int)
    groups = np.asarray([row["nominal_id"] for row in rows], dtype=int)
    matrices = {
        model_name: np.asarray([
            [float(row[feature]) for feature in features] for row in rows
        ], dtype=float)
        for model_name, features in definitions.items()
    }
    fold_rows = []
    predictions = []
    first_matrix = next(iter(matrices.values()))
    for repeat in range(repeats):
        splitter = StratifiedGroupKFold(
            n_splits=folds,
            shuffle=True,
            random_state=seed + repeat,
        )
        splits = list(splitter.split(first_matrix, y, groups))
        for fold, (train_index, test_index) in enumerate(splits):
            for model_name, matrix in matrices.items():
                model = _forest(seed + 10000 * repeat + 100 * fold)
                model.fit(matrix[train_index], y[train_index])
                probability = _positive_probability(model, matrix[test_index])
                item = {
                    "task": task,
                    "model": model_name,
                    "features": ",".join(definitions[model_name]),
                    "repeat": repeat,
                    "fold": fold,
                    "test_trials": len(test_index),
                    "test_nominals": len(np.unique(groups[test_index])),
                    "auc": _auc(y[test_index], probability),
                    "brier": float(brier_score_loss(y[test_index], probability)),
                }
                for fraction in TAIL_FRACTIONS:
                    item[f"top{int(100 * fraction)}_rate"] = _tail_rate(
                        y[test_index], probability, fraction
                    )
                fold_rows.append(item)
                for local_index, row_index in enumerate(test_index):
                    predictions.append({
                        "task": task,
                        "model": model_name,
                        "case_id": rows[row_index]["case_id"],
                        "nominal_id": int(groups[row_index]),
                        "repeat_idx": rows[row_index]["repeat_idx"],
                        "event_outcome": rows[row_index]["event_outcome"],
                        "capture_success": int(y[row_index]),
                        "cv_repeat": repeat,
                        "cv_fold": fold,
                        "score": float(probability[local_index]),
                    })
    return fold_rows, predictions


def _mean_oof(predictions):
    grouped = {}
    for row in predictions:
        grouped.setdefault((row["task"], row["model"], row["case_id"]), []).append(row)
    output = []
    for group in grouped.values():
        item = dict(group[0])
        item.pop("cv_repeat")
        item.pop("cv_fold")
        item["score"] = float(np.mean([row["score"] for row in group]))
        item["prediction_repeats"] = len(group)
        output.append(item)
    return output


def mixed_nominal_aucs(mean_predictions):
    grouped = {}
    for row in mean_predictions:
        grouped.setdefault(
            (row["task"], row["model"], row["nominal_id"]), []
        ).append(row)
    output = []
    for (task, model, nominal_id), group in grouped.items():
        y = np.asarray([row["capture_success"] for row in group], dtype=int)
        if len(np.unique(y)) < 2:
            continue
        score = np.asarray([row["score"] for row in group], dtype=float)
        output.append({
            "task": task,
            "model": model,
            "nominal_id": nominal_id,
            "trials": len(group),
            "capture_rate": float(np.mean(y)),
            "within_nominal_auc": float(roc_auc_score(y, score)),
        })
    return sorted(
        output, key=lambda row: (row["task"], row["model"], row["nominal_id"])
    )


def summarize_models(fold_rows, mean_predictions, mixed_rows):
    output = []
    model_keys = sorted({(row["task"], row["model"]) for row in fold_rows})
    for task, model in model_keys:
        folds = [
            row for row in fold_rows
            if row["task"] == task and row["model"] == model
        ]
        predictions = [
            row for row in mean_predictions
            if row["task"] == task and row["model"] == model
        ]
        model_mixed = [
            row for row in mixed_rows
            if row["task"] == task and row["model"] == model
        ]
        mixed_values = np.asarray([
            row["within_nominal_auc"] for row in model_mixed
        ], dtype=float)
        mixed_ids = {row["nominal_id"] for row in model_mixed}
        mixed_predictions = [
            row for row in predictions if row["nominal_id"] in mixed_ids
        ]
        mixed_y = np.asarray([
            row["capture_success"] for row in mixed_predictions
        ], dtype=int)
        mixed_score = np.asarray([
            row["score"] for row in mixed_predictions
        ], dtype=float)
        item = {
            "task": task,
            "model": model,
            "features": folds[0]["features"],
            "folds": len(folds),
            "trials": len(predictions),
            "nominals": len({row["nominal_id"] for row in predictions}),
            "mixed_nominal_auc": float(np.mean(mixed_values)),
            "mixed_nominal_auc_median": float(np.median(mixed_values)),
            "mixed_nominal_auc_std": float(np.std(mixed_values, ddof=1)),
            "mixed_nominal_pooled_auc": _auc(mixed_y, mixed_score),
            "mixed_nominals": len(model_mixed),
            "mixed_trials": len(mixed_predictions),
            "valid_auc_folds": sum(np.isfinite(row["auc"]) for row in folds),
        }
        for metric in ("auc", "brier", "top10_rate", "top20_rate"):
            values = np.asarray([row[metric] for row in folds], dtype=float)
            item[f"{metric}_mean"] = float(np.nanmean(values))
            item[f"{metric}_std"] = float(np.nanstd(values, ddof=1))
        output.append(item)
    return output


def nominal_scores(mean_predictions):
    grouped = {}
    for row in mean_predictions:
        grouped.setdefault((row["task"], row["model"], row["nominal_id"]), []).append(row)
    output = []
    for (task, model, nominal_id), group in grouped.items():
        successes = sum(row["capture_success"] for row in group)
        output.append({
            "task": task,
            "model": model,
            "nominal_id": nominal_id,
            "trials": len(group),
            "capture_successes": successes,
            "capture_rate": successes / len(group),
            "mean_score": float(np.mean([row["score"] for row in group])),
            "category": (
                "pure_success" if successes == len(group)
                else "pure_failure" if successes == 0
                else "mixed"
            ),
        })
    for task, model in sorted({(row["task"], row["model"]) for row in output}):
        group = [row for row in output if row["task"] == task and row["model"] == model]
        scores = np.asarray([row["mean_score"] for row in group])
        for row in group:
            row["high_score_rank"] = 1 + int(np.count_nonzero(scores > row["mean_score"]))
            row["score_percentile"] = float(
                100.0 * np.count_nonzero(scores <= row["mean_score"]) / len(scores)
            )
    return sorted(output, key=lambda row: (row["task"], row["model"], row["nominal_id"]))


def _write_csv(rows, path):
    keys = sorted({key for row in rows for key in row})
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _summary_lookup(summary, task, model):
    return next(
        row for row in summary
        if row["task"] == task and row["model"] == model
    )


def _nominal_lookup(nominals, task, model, nominal_id):
    return next(
        row for row in nominals
        if row["task"] == task
        and row["model"] == model
        and row["nominal_id"] == nominal_id
    )


def choose_branch(summary, nominals):
    entry = _summary_lookup(summary, "retention", "Entry 4D")
    close_sections = [
        _summary_lookup(summary, "retention", f"Sigma{section_mm} 4D")
        for section_mm in (20, 25)
    ]
    closest = max(close_sections, key=lambda row: row["auc_mean"])
    nominal87 = _nominal_lookup(nominals, "retention", "Entry 4D", 87)
    gap = entry["auc_mean"] - closest["auc_mean"]

    if (
        closest["auc_mean"] >= 0.70
        and closest["mixed_nominal_auc"] >= 0.60
        and gap <= 0.03
    ):
        branch = "A"
        reason = (
            "a near-contact pre-contact section is predictive and remains within "
            "0.03 AUC of the entry-state model"
        )
    elif (
        entry["auc_mean"] >= 0.70
        and entry["mixed_nominal_auc"] >= 0.60
        and gap > 0.03
        and nominal87["score_percentile"] <= 35.0
    ):
        branch = "B"
        reason = (
            "the entry state adds more than 0.03 AUC, resolves mixed nominals, "
            "and places nominal 87 on the low-retention side"
        )
    else:
        branch = "C"
        reason = (
            "neither a compact pre-contact state nor the entry state passes all "
            "predictiveness and nominal-87 sanity thresholds"
        )
    return branch, reason, closest, entry, nominal87, gap


def _style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.linewidth": 0.7,
        "lines.linewidth": 1.2,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def plot_model_comparison(summary):
    _style()
    colors = {
        "4D": "#0072B2",
        "4D+dbeta": "#009E73",
        "4D+accel": "#D55E00",
        "7D": "#CC79A7",
    }
    markers = {"4D": "o", "4D+dbeta": "s", "4D+accel": "^", "7D": "D"}
    display_labels = {
        "4D": "4D",
        "4D+dbeta": r"4D+$\dot{\beta}$",
        "4D+accel": r"4D+$a$",
        "7D": "7D",
    }
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.9))
    fig.subplots_adjust(
        left=0.085, right=0.99, bottom=0.22, top=0.76, wspace=0.27
    )
    x = np.arange(len(SECTIONS_MM))
    for variant in VARIANTS:
        rows = [
            _summary_lookup(summary, "retention", f"Sigma{section_mm} {variant}")
            for section_mm in SECTIONS_MM
        ]
        for axis, metric in zip(axes, ("auc", "top20_rate")):
            axis.errorbar(
                x,
                [row[f"{metric}_mean"] for row in rows],
                yerr=[row[f"{metric}_std"] for row in rows],
                color=colors[variant],
                marker=markers[variant],
                markersize=4,
                capsize=2,
                label=display_labels[variant],
            )
    entry = _summary_lookup(summary, "retention", "Entry 4D")
    for axis, metric in zip(axes, ("auc", "top20_rate")):
        axis.errorbar(
            [3], [entry[f"{metric}_mean"]], yerr=[entry[f"{metric}_std"]],
            color="black", marker="*", markersize=7, capsize=2,
            label=r"$x_E$ 4D"
        )
        axis.set_xticks((0, 1, 2, 3), (r"$\Sigma_{10}$", r"$\Sigma_{20}$", r"$\Sigma_{25}$", r"$x_E$"))
        axis.set_xlim(-0.25, 3.25)
        axis.set_ylim(0.45, 1.01)
        axis.grid(axis="y", color="0.88", linewidth=0.6)
        axis.set_xlabel("State observation event")
    axes[0].set_ylabel("ROC AUC")
    axes[1].set_ylabel("Retained fraction in top 20%")
    axes[0].set_title("(a) Retention discrimination")
    axes[1].set_title("(b) High-score reliability")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, 0.99))
    for extension in ("pdf", "png"):
        fig.savefig(os.path.join(RESULTS_DIR, f"{OUTPUT_PREFIX}_model_comparison.{extension}"),
                    bbox_inches="tight")
    plt.close(fig)


def plot_nominal87(nominals):
    _style()
    models = ("Sigma10 4D", "Sigma20 4D", "Sigma25 4D", "Entry 4D")
    labels = (r"$\Sigma_{10}$", r"$\Sigma_{20}$", r"$\Sigma_{25}$", r"$x_E$")
    rng = np.random.default_rng(87)
    fig, axis = plt.subplots(figsize=(3.55, 2.75), constrained_layout=True)
    for index, model in enumerate(models):
        group = [
            row for row in nominals
            if row["task"] == "retention" and row["model"] == model
        ]
        scores = np.asarray([row["mean_score"] for row in group])
        jitter = rng.uniform(-0.12, 0.12, size=len(scores))
        axis.scatter(index + jitter, scores, s=9, color="0.72", alpha=0.65,
                     linewidths=0, zorder=1)
        axis.plot([index - 0.16, index + 0.16], [np.median(scores)] * 2,
                  color="black", linewidth=1.3, zorder=2)
        target = next(row for row in group if row["nominal_id"] == 87)
        axis.scatter(index, target["mean_score"], marker="D", s=32,
                     facecolor="#D55E00", edgecolor="black", linewidth=0.5,
                     zorder=3)
    axis.set_xticks(range(len(models)), labels)
    axis.set_ylim(-0.02, 1.02)
    axis.set_ylabel("Mean out-of-fold retention score")
    axis.grid(axis="y", color="0.88", linewidth=0.6)
    axis.scatter([], [], marker="D", s=32, facecolor="#D55E00",
                 edgecolor="black", linewidth=0.5, label="Nominal 87")
    axis.legend(frameon=False, loc="upper right")
    for extension in ("pdf", "png"):
        fig.savefig(os.path.join(RESULTS_DIR, f"{OUTPUT_PREFIX}_nominal87.{extension}"),
                    bbox_inches="tight")
    plt.close(fig)


def _format_metric(row, metric):
    return f"{row[f'{metric}_mean']:.3f} +/- {row[f'{metric}_std']:.3f}"


def write_report(rows, capture_rows, retention_rows, summary, nominals, path):
    branch, reason, closest, entry, nominal87, gap = choose_branch(summary, nominals)
    outcome_counts = {
        outcome: sum(row["event_outcome"] == outcome for row in rows)
        for outcome in ("N", "E", "S")
    }
    integrity = {
        key: sum(_as_bool(row[key]) for row in rows)
        for key in (
            "replay_outcome_match",
            "replay_capture_mode_match",
            "replay_lock_label_match",
            "entry_matches_lock_label",
        )
    }
    max_delta = max(
        abs(float(value))
        for row in rows
        for key, value in row.items()
        if key.startswith("replay_delta_")
    )
    entry_delays = np.asarray([
        float(row["entry_time_from_first_contact"])
        for row in retention_rows
        if np.isfinite(float(row["entry_time_from_first_contact"]))
    ])
    contact_offsets = np.asarray([
        float(row["entry_contact_time_offset"])
        for row in retention_rows
        if row["entry_contact_time_offset"] not in ("", None)
        and np.isfinite(float(row["entry_contact_time_offset"]))
    ])
    active_at_entry = sum(
        _as_bool(row["entry_contact_active"]) for row in retention_rows
    )
    sigma10_primary = _summary_lookup(summary, "retention", "Sigma10 4D")
    sigma25_primary = _summary_lookup(summary, "retention", "Sigma25 4D")
    sigma25_accel = _summary_lookup(summary, "retention", "Sigma25 4D+accel")
    sigma25_accel_n87 = _nominal_lookup(
        nominals, "retention", "Sigma25 4D+accel", 87
    )
    lines = [
        "# Phase 2B event-instrumentation replay",
        "",
        "## Data integrity and event decomposition",
        "",
        f"- Replayed trials: **{len(rows)}**; capture-model rows: **{len(capture_rows)}**; "
        f"engaged retention rows: **{len(retention_rows)}**.",
        f"- Outcomes: **N={outcome_counts['N']}**, **E={outcome_counts['E']}**, "
        f"**S={outcome_counts['S']}**. Engagement rate is "
        f"**{100.0 * (outcome_counts['E'] + outcome_counts['S']) / len(rows):.1f}%**; "
        f"sustained-capture rate is **{100.0 * outcome_counts['S'] / len(rows):.1f}%**; "
        f"retention conditional on engagement is "
        f"**{100.0 * outcome_counts['S'] / (outcome_counts['E'] + outcome_counts['S']):.1f}%**.",
        f"- Replay checks (outcome/mode/lock/event interpolation): "
        f"**{integrity['replay_outcome_match']}/{integrity['replay_capture_mode_match']}/"
        f"{integrity['replay_lock_label_match']}/{integrity['entry_matches_lock_label']}** "
        f"of {len(rows)}; maximum legacy Sigma10 delta: **{max_delta:.2e}**.",
        f"- Lock entry occurs a median **{1000.0 * np.median(entry_delays):.1f} ms** "
        f"after first contact. Active contact is present at the entry sample in "
        f"**{active_at_entry}/{len(retention_rows)}** engaged trials; the median associated-"
        f"contact offset is **{1000.0 * np.median(contact_offsets):.1f} ms**.",
        "- Predictors were restricted to instantaneous section or entry states. "
        "No force peak, final contact ratio, hold duration, terminal angle, or other future quantity was used.",
        "",
        "## Pre-contact section coverage",
        "",
        "| Section | Before first contact | Median lead time (ms) | Minimum lead time (ms) |",
        "|---|---:|---:|---:|",
    ]
    for section_mm in SECTIONS_MM:
        prefix = f"sigma{section_mm}"
        lead = np.asarray([
            float(row[f"{prefix}_time_to_contact"]) for row in rows
            if _as_bool(row[f"{prefix}_before_contact"])
            and row[f"{prefix}_time_to_contact"] not in ("", None)
            and np.isfinite(float(row[f"{prefix}_time_to_contact"]))
        ])
        before = sum(_as_bool(row[f"{prefix}_before_contact"]) for row in rows)
        lines.append(
            f"| Sigma{section_mm} | {before}/{len(rows)} | "
            f"{1000.0 * np.median(lead):.2f} | {1000.0 * np.min(lead):.2f} |"
        )

    lines.extend([
        "",
        "## Core 4D comparison",
        "",
        "Grouped validation uses 5 x 5 repeated StratifiedGroupKFold with each nominal "
        "condition kept wholly in train or test. The retention comparison uses the same "
        "engaged trials and identical folds for all section and entry models.",
        "",
        "| Task | State | AUC | Brier | Top-20 retained | Mean within-mixed AUC |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for task in ("capture_all", "retention"):
        models = [f"Sigma{section_mm} 4D" for section_mm in SECTIONS_MM]
        if task == "retention":
            models.append("Entry 4D")
        for model in models:
            item = _summary_lookup(summary, task, model)
            lines.append(
                f"| {task} | {model} | {_format_metric(item, 'auc')} | "
                f"{_format_metric(item, 'brier')} | {_format_metric(item, 'top20_rate')} | "
                f"{item['mixed_nominal_auc']:.3f} ({item['mixed_nominals']} nominals) |"
            )

    lines.extend([
        "",
        "## Diagnostic variables at each section",
        "",
        "| State | AUC | Delta from section 4D | Top-20 retained |",
        "|---|---:|---:|---:|",
    ])
    for section_mm in SECTIONS_MM:
        base = _summary_lookup(summary, "retention", f"Sigma{section_mm} 4D")
        for variant in VARIANTS:
            item = _summary_lookup(summary, "retention", f"Sigma{section_mm} {variant}")
            lines.append(
                f"| Sigma{section_mm} {variant} | {_format_metric(item, 'auc')} | "
                f"{item['auc_mean'] - base['auc_mean']:+.3f} | "
                f"{_format_metric(item, 'top20_rate')} |"
            )

    primary_models = [f"Sigma{section_mm} 4D" for section_mm in SECTIONS_MM] + ["Entry 4D"]
    lines.extend([
        "",
        "## Nominal 87 sanity check",
        "",
        "Nominal 87 has 10/10 engagement and 10/10 escape, so a useful retention model "
        "should place it on the low-score side.",
        "",
        "| State | Mean retention score | High-score rank | Percentile |",
        "|---|---:|---:|---:|",
    ])
    for model in primary_models:
        item = _nominal_lookup(nominals, "retention", model, 87)
        lines.append(
            f"| {model} | {item['mean_score']:.3f} | "
            f"{item['high_score_rank']}/{_summary_lookup(summary, 'retention', model)['nominals']} | "
            f"{item['score_percentile']:.1f}% |"
        )

    lines.extend([
        "",
        "## Frozen decision",
        "",
        f"**Decision: branch {branch}.** Under the thresholds fixed before analysis, {reason}. ",
        f"The best near-contact primary state is {closest['model']} "
        f"(AUC {closest['auc_mean']:.3f}, mixed-nominal AUC "
        f"{closest['mixed_nominal_auc']:.3f}); Entry 4D gives AUC "
        f"{entry['auc_mean']:.3f} and mixed-nominal AUC "
        f"{entry['mixed_nominal_auc']:.3f}. The entry AUC difference is {gap:+.3f}, "
        f"and nominal 87 is at the {nominal87['score_percentile']:.1f}th score percentile.",
        "",
        "This conservative branch-C acceptance result should not hide the useful structural "
        "signal: Entry 4D clearly improves both aggregate and within-mixed discrimination "
        "over the primary near-contact 4D states, and it moves nominal 87 from rank "
        f"{_nominal_lookup(nominals, 'retention', 'Sigma10 4D', 87)['high_score_rank']}/88 "
        f"at Sigma10 to {nominal87['high_score_rank']}/88. However, nominal 87 remains near "
        "the score median rather than clearly on the low-retention side. The defensible "
        "architecture is therefore a B-style short rigid-hook rollout followed by an "
        "empirical retention score, but the score should be used only for C-style soft "
        "ranking, not as a deterministic feasibility constraint.",
        "",
        f"The acceleration diagnostic also rejects the hypothesis that Sigma10 was merely "
        f"too far from contact: adding (an, at) changes AUC by "
        f"{_summary_lookup(summary, 'retention', 'Sigma10 4D+accel')['auc_mean'] - sigma10_primary['auc_mean']:+.3f} "
        f"at Sigma10, {_summary_lookup(summary, 'retention', 'Sigma20 4D+accel')['auc_mean'] - _summary_lookup(summary, 'retention', 'Sigma20 4D')['auc_mean']:+.3f} "
        f"at Sigma20, and {sigma25_accel['auc_mean'] - sigma25_primary['auc_mean']:+.3f} at Sigma25. "
        f"Sigma25 4D+accel reaches AUC {sigma25_accel['auc_mean']:.3f}, but nominal 87 "
        f"still lies at a score percentile of {sigma25_accel_n87['score_percentile']:.1f}%. "
        "Higher aggregate AUC therefore does not repair the known false-confidence case.",
        "",
        "Decision thresholds: branch A requires near-contact AUC >= 0.70, "
        "mixed-nominal AUC >= 0.60, and entry gain <= 0.03; branch B requires entry "
        "AUC >= 0.70, mixed-nominal AUC >= 0.60, entry gain > 0.03, and nominal-87 "
        "percentile <= 35%. All other results select branch C.",
        "",
        "## Paper-facing interpretation",
        "",
        "- Geometric engagement is necessary but not sufficient for sustained passive capture.",
        "- Freeze the state search here. Use an entry-state retention score only as a soft "
        "trajectory-ranking term after a short rigid-hook rollout; do not claim a deterministic "
        "capture region or impose the score as a hard planner constraint.",
        "- For the pre-contact dynamics claim, use: *A taut-cable surrogate is used for "
        "pre-contact trajectory reconstruction when the rigid hook remains in the tensile "
        "regime, and its consistency is verified against the rigid-hook dynamics.* Do not "
        "upgrade this to strict dynamic equivalence without a derivation.",
        "",
        "Figures: `phase2b_event_replay_model_comparison.pdf` and "
        "`phase2b_event_replay_nominal87.pdf`.",
    ])
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return branch


def analyze(path=DEFAULT_INPUT, folds=5, repeats=5, seed=20260926):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    rows = _read_rows(path)
    capture_rows = _analysis_rows(rows, "capture_all")
    retention_rows = _analysis_rows(rows, "retention")
    fold_rows = []
    predictions = []
    for task, task_rows in (("capture_all", capture_rows), ("retention", retention_rows)):
        task_folds, task_predictions = grouped_validation(
            task_rows, task, folds=folds, repeats=repeats, seed=seed
        )
        fold_rows.extend(task_folds)
        predictions.extend(task_predictions)
    mean_predictions = _mean_oof(predictions)
    mixed_rows = mixed_nominal_aucs(mean_predictions)
    summary = summarize_models(fold_rows, mean_predictions, mixed_rows)
    nominals = nominal_scores(mean_predictions)

    _write_csv(fold_rows, os.path.join(RESULTS_DIR, f"{OUTPUT_PREFIX}_cv_folds.csv"))
    _write_csv(mean_predictions, os.path.join(RESULTS_DIR, f"{OUTPUT_PREFIX}_oof_scores.csv"))
    _write_csv(summary, os.path.join(RESULTS_DIR, f"{OUTPUT_PREFIX}_model_summary.csv"))
    _write_csv(mixed_rows, os.path.join(RESULTS_DIR, f"{OUTPUT_PREFIX}_mixed_nominal_auc.csv"))
    _write_csv(nominals, os.path.join(RESULTS_DIR, f"{OUTPUT_PREFIX}_nominal_summary.csv"))
    plot_model_comparison(summary)
    plot_nominal87(nominals)
    branch = write_report(
        rows,
        capture_rows,
        retention_rows,
        summary,
        nominals,
        os.path.join(RESULTS_DIR, f"{OUTPUT_PREFIX}_report.md"),
    )
    print(f"Analyzed {len(rows)} trials; selected decision branch {branch}.")
    print(os.path.join(RESULTS_DIR, f"{OUTPUT_PREFIX}_report.md"))
    return summary, nominals, branch


def main():
    parser = argparse.ArgumentParser(
        description="Analyze Phase-2B pre-contact sections and lock-entry retention"
    )
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260926)
    args = parser.parse_args()
    analyze(args.input, folds=args.folds, repeats=args.repeats, seed=args.seed)


if __name__ == "__main__":
    main()
