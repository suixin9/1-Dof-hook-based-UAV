import argparse
import csv
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    balanced_accuracy_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import KFold, StratifiedGroupKFold

from quadcopter_hook_onedof.planning.capture_region import CAPTURE_STATE_FEATURES


TESTS_DIR = os.path.dirname(__file__)
DATA_DIR = os.path.join(TESTS_DIR, "data")
RESULTS_DIR = os.path.join(TESTS_DIR, "results")
DEFAULT_INPUT = os.path.join(DATA_DIR, "phase2b_capture_region_rows.csv")
OUTPUT_PREFIX = "phase2b_capture_probability"
MODEL_PATH = os.path.join(DATA_DIR, "simu_phase2b_capture_probability_model.pickle")
THRESHOLDS = (0.7, 0.8, 0.9)
MODEL_ORDER = (
    "raw_random_forest",
    "sigmoid_calibrated_forest",
    "isotonic_calibrated_forest",
)


def _read_rows(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    output = []
    for row in rows:
        if row.get("sigma_reached") not in ("True", "1", True):
            continue
        converted = dict(row)
        for key in CAPTURE_STATE_FEATURES:
            converted[key] = float(row[key])
        converted["nominal_id"] = int(row["nominal_id"])
        converted["repeat_idx"] = int(row["repeat_idx"])
        converted["capture_success"] = row["outcome"] == "sustained_capture"
        output.append(converted)
    return output


def _matrix(rows):
    return np.asarray([
        [row[key] for key in CAPTURE_STATE_FEATURES]
        for row in rows
    ], dtype=float)


def _labels(rows):
    return np.asarray([row["capture_success"] for row in rows], dtype=int)


def _groups(rows):
    return np.asarray([row["nominal_id"] for row in rows], dtype=int)


def _forest(seed):
    return RandomForestClassifier(
        n_estimators=400,
        max_depth=9,
        min_samples_leaf=4,
        max_features="sqrt",
        random_state=seed,
        n_jobs=-1,
    )


def _nominal_forest(seed):
    return RandomForestRegressor(
        n_estimators=500,
        max_depth=7,
        min_samples_leaf=2,
        max_features="sqrt",
        random_state=seed,
        n_jobs=-1,
    )


def _ece(y, probability, bins=10):
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = len(y)
    error = 0.0
    for index in range(bins):
        upper_inclusive = index == bins - 1
        mask = (probability >= edges[index]) & (
            probability <= edges[index + 1]
            if upper_inclusive else probability < edges[index + 1]
        )
        if np.any(mask):
            error += np.count_nonzero(mask) / total * abs(
                np.mean(probability[mask]) - np.mean(y[mask])
            )
    return float(error)


def _metrics(y, probability):
    return {
        "balanced_accuracy": float(balanced_accuracy_score(y, probability >= 0.5)),
        "auc": float(roc_auc_score(y, probability)),
        "brier": float(brier_score_loss(y, probability)),
        "log_loss": float(log_loss(y, probability, labels=[0, 1])),
        "ece_10": _ece(y, probability, bins=10),
    }


def grouped_probability_validation(rows, folds=5, repeats=5, seed=20260923):
    x = _matrix(rows)
    y = _labels(rows)
    groups = _groups(rows)
    fold_metrics = []
    predictions = []
    for repeat in range(repeats):
        outer = StratifiedGroupKFold(
            n_splits=folds,
            shuffle=True,
            random_state=seed + repeat,
        )
        for fold, (train_index, test_index) in enumerate(
            outer.split(x, y, groups)
        ):
            raw = _forest(seed + 1000 * repeat + fold)
            raw.fit(x[train_index], y[train_index])

            inner = StratifiedGroupKFold(
                n_splits=4,
                shuffle=True,
                random_state=seed + 1000 + 100 * repeat + fold,
            )
            inner_splits = list(inner.split(
                x[train_index], y[train_index], groups[train_index]
            ))
            calibrated = CalibratedClassifierCV(
                estimator=_forest(seed + 2000 + 1000 * repeat + fold),
                method="sigmoid",
                cv=inner_splits,
                ensemble=True,
                n_jobs=-1,
            )
            calibrated.fit(x[train_index], y[train_index])
            isotonic = CalibratedClassifierCV(
                estimator=_forest(seed + 3000 + 1000 * repeat + fold),
                method="isotonic",
                cv=inner_splits,
                ensemble=True,
                n_jobs=-1,
            )
            isotonic.fit(x[train_index], y[train_index])
            probabilities = {
                "raw_random_forest": raw.predict_proba(x[test_index])[:, 1],
                "sigmoid_calibrated_forest": calibrated.predict_proba(x[test_index])[:, 1],
                "isotonic_calibrated_forest": isotonic.predict_proba(x[test_index])[:, 1],
            }
            for model, probability in probabilities.items():
                item = {
                    "model": model,
                    "repeat": repeat,
                    "fold": fold,
                    "test_trials": len(test_index),
                    "test_nominals": len(np.unique(groups[test_index])),
                    "test_success_rate": float(np.mean(y[test_index])),
                }
                item.update(_metrics(y[test_index], probability))
                fold_metrics.append(item)
                for local_index, row_index in enumerate(test_index):
                    predictions.append({
                        "case_id": rows[row_index]["case_id"],
                        "nominal_id": rows[row_index]["nominal_id"],
                        "repeat_idx": rows[row_index]["repeat_idx"],
                        "sampling_stratum": rows[row_index]["sampling_stratum"],
                        "outcome": rows[row_index]["outcome"],
                        "capture_success": int(y[row_index]),
                        "model": model,
                        "cv_repeat": repeat,
                        "cv_fold": fold,
                        "probability": float(probability[local_index]),
                    })
    return fold_metrics, predictions


def _summarize_folds(fold_metrics):
    summary = []
    for model in MODEL_ORDER:
        group = [row for row in fold_metrics if row["model"] == model]
        item = {"model": model, "n_folds": len(group)}
        for metric in ("balanced_accuracy", "auc", "brier", "log_loss", "ece_10"):
            values = np.asarray([row[metric] for row in group], dtype=float)
            item[f"{metric}_mean"] = float(np.mean(values))
            item[f"{metric}_std"] = float(np.std(values, ddof=1))
        summary.append(item)
    return summary


def _mean_oof_predictions(predictions):
    grouped = {}
    for row in predictions:
        key = (row["case_id"], row["model"])
        grouped.setdefault(key, []).append(row)
    output = []
    for (_, _), group in grouped.items():
        item = dict(group[0])
        item.pop("cv_repeat", None)
        item.pop("cv_fold", None)
        item["probability"] = float(np.mean([row["probability"] for row in group]))
        item["prediction_repeats"] = len(group)
        output.append(item)
    return output


def _wilson_interval(successes, trials, z=1.96):
    if trials == 0:
        return np.nan, np.nan
    p = successes / trials
    denominator = 1.0 + z ** 2 / trials
    center = (p + z ** 2 / (2.0 * trials)) / denominator
    half_width = z * np.sqrt(
        p * (1.0 - p) / trials + z ** 2 / (4.0 * trials ** 2)
    ) / denominator
    return float(center - half_width), float(center + half_width)


def threshold_summary(mean_predictions):
    output = []
    for model in MODEL_ORDER:
        predictions = [row for row in mean_predictions if row["model"] == model]
        for threshold in THRESHOLDS:
            selected = [row for row in predictions if row["probability"] >= threshold]
            successes = sum(row["capture_success"] for row in selected)
            lower, upper = _wilson_interval(successes, len(selected))
            empirical_rate = successes / len(selected) if selected else np.nan
            output.append({
                "model": model,
                "rho": threshold,
                "selected_trials": len(selected),
                "coverage": len(selected) / len(predictions),
                "capture_successes": successes,
                "empirical_capture_rate": empirical_rate,
                "capture_rate_wilson_low": lower,
                "capture_rate_wilson_high": upper,
                "empirical_target_met": bool(
                    selected and empirical_rate >= threshold
                ),
                "wilson_target_met": bool(
                    selected and lower >= threshold
                ),
            })
    return output


def stratum_summary(rows):
    output = []
    for stratum in ("low", "boundary", "high"):
        group = [row for row in rows if row["sampling_stratum"] == stratum]
        successes = sum(row["capture_success"] for row in group)
        lower, upper = _wilson_interval(successes, len(group))
        output.append({
            "sampling_stratum": stratum,
            "trials": len(group),
            "nominals": len({row["nominal_id"] for row in group}),
            "capture_successes": successes,
            "empirical_capture_rate": successes / len(group),
            "capture_rate_wilson_low": lower,
            "capture_rate_wilson_high": upper,
        })
    return output


def aggregate_nominals(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault(row["nominal_id"], []).append(row)
    output = []
    for nominal_id, group in sorted(grouped.items()):
        successes = sum(row["capture_success"] for row in group)
        item = {
            "nominal_id": nominal_id,
            "sampling_stratum": group[0]["sampling_stratum"],
            "trials": len(group),
            "capture_successes": successes,
            "empirical_capture_rate": successes / len(group),
        }
        for feature in CAPTURE_STATE_FEATURES:
            values = np.asarray([row[feature] for row in group], dtype=float)
            item[feature] = float(np.mean(values))
            item[f"{feature}_std"] = float(np.std(values, ddof=1))
        output.append(item)
    return output


def nominal_probability_validation(nominals, folds=5, repeats=5, seed=20260923):
    x = np.asarray([
        [row[feature] for feature in CAPTURE_STATE_FEATURES]
        for row in nominals
    ], dtype=float)
    rates = np.asarray([row["empirical_capture_rate"] for row in nominals])
    fold_metrics = []
    predictions = []
    for repeat in range(repeats):
        splitter = KFold(
            n_splits=folds,
            shuffle=True,
            random_state=seed + repeat,
        )
        for fold, (train_index, test_index) in enumerate(splitter.split(x)):
            model = _nominal_forest(seed + 4000 + 1000 * repeat + fold)
            model.fit(x[train_index], rates[train_index])
            probability = np.clip(model.predict(x[test_index]), 0.0, 1.0)
            expanded_y = []
            expanded_probability = []
            for local_index, row_index in enumerate(test_index):
                row = nominals[row_index]
                expanded_y.extend(
                    [1] * row["capture_successes"]
                    + [0] * (row["trials"] - row["capture_successes"])
                )
                expanded_probability.extend([probability[local_index]] * row["trials"])
                predictions.append({
                    "nominal_id": row["nominal_id"],
                    "sampling_stratum": row["sampling_stratum"],
                    "trials": row["trials"],
                    "capture_successes": row["capture_successes"],
                    "empirical_capture_rate": row["empirical_capture_rate"],
                    "cv_repeat": repeat,
                    "cv_fold": fold,
                    "probability": float(probability[local_index]),
                })
            expanded_y = np.asarray(expanded_y, dtype=int)
            expanded_probability = np.asarray(expanded_probability, dtype=float)
            error = probability - rates[test_index]
            fold_metrics.append({
                "repeat": repeat,
                "fold": fold,
                "test_nominals": len(test_index),
                "test_trials": len(expanded_y),
                "rmse_nominal_rate": float(np.sqrt(np.mean(error ** 2))),
                "mae_nominal_rate": float(np.mean(np.abs(error))),
                "trial_brier": float(brier_score_loss(
                    expanded_y, expanded_probability
                )),
                "trial_auc": float(roc_auc_score(
                    expanded_y, expanded_probability
                )),
                "trial_ece_10": _ece(
                    expanded_y, expanded_probability, bins=10
                ),
            })
    return fold_metrics, predictions


def summarize_nominal_folds(fold_metrics):
    output = {"n_folds": len(fold_metrics)}
    for metric in (
        "rmse_nominal_rate",
        "mae_nominal_rate",
        "trial_brier",
        "trial_auc",
        "trial_ece_10",
    ):
        values = np.asarray([row[metric] for row in fold_metrics], dtype=float)
        output[f"{metric}_mean"] = float(np.mean(values))
        output[f"{metric}_std"] = float(np.std(values, ddof=1))
    return [output]


def mean_nominal_predictions(predictions):
    grouped = {}
    for row in predictions:
        grouped.setdefault(row["nominal_id"], []).append(row)
    output = []
    for nominal_id, group in sorted(grouped.items()):
        item = dict(group[0])
        item.pop("cv_repeat", None)
        item.pop("cv_fold", None)
        item["probability"] = float(np.mean([
            row["probability"] for row in group
        ]))
        item["prediction_repeats"] = len(group)
        output.append(item)
    return output


def nominal_threshold_summary(mean_predictions):
    output = []
    total_trials = sum(row["trials"] for row in mean_predictions)
    for threshold in THRESHOLDS:
        selected = [
            row for row in mean_predictions
            if row["probability"] >= threshold
        ]
        trials = sum(row["trials"] for row in selected)
        successes = sum(row["capture_successes"] for row in selected)
        lower, upper = _wilson_interval(successes, trials)
        empirical_rate = successes / trials if trials else np.nan
        output.append({
            "rho": threshold,
            "selected_nominals": len(selected),
            "selected_trials": trials,
            "coverage": trials / total_trials,
            "capture_successes": successes,
            "empirical_capture_rate": empirical_rate,
            "capture_rate_wilson_low": lower,
            "capture_rate_wilson_high": upper,
            "empirical_target_met": bool(
                selected and empirical_rate >= threshold
            ),
            "wilson_target_met": bool(
                selected and lower >= threshold
            ),
        })
    return output


def _reliability_points(y, probability, bins=10):
    edges = np.linspace(0.0, 1.0, bins + 1)
    predicted = []
    observed = []
    counts = []
    for index in range(bins):
        mask = (probability >= edges[index]) & (
            probability <= edges[index + 1]
            if index == bins - 1 else probability < edges[index + 1]
        )
        if np.any(mask):
            predicted.append(float(np.mean(probability[mask])))
            observed.append(float(np.mean(y[mask])))
            counts.append(int(np.count_nonzero(mask)))
    return np.asarray(predicted), np.asarray(observed), np.asarray(counts)


def plot_probability_diagnostics(mean_predictions, thresholds, strata):
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8,
        "axes.labelsize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.linewidth": 0.7,
    })
    fig, axes = plt.subplots(1, 4, figsize=(7.15, 2.05), constrained_layout=True)
    colors = {
        "raw_random_forest": "#D55E00",
        "sigmoid_calibrated_forest": "#0072B2",
        "isotonic_calibrated_forest": "#009E73",
    }
    labels = {
        "raw_random_forest": "raw RF",
        "sigmoid_calibrated_forest": "sigmoid RF",
        "isotonic_calibrated_forest": "isotonic RF",
    }
    for model in MODEL_ORDER:
        group = [row for row in mean_predictions if row["model"] == model]
        y = np.asarray([row["capture_success"] for row in group], dtype=int)
        probability = np.asarray([row["probability"] for row in group], dtype=float)
        predicted, observed, _ = _reliability_points(y, probability)
        axes[0].plot(predicted, observed, marker="o", markersize=3,
                     linewidth=0.9, color=colors[model], label=labels[model])
        false_positive, true_positive, _ = roc_curve(y, probability)
        axes[1].plot(false_positive, true_positive, linewidth=1.0,
                     color=colors[model], label=labels[model])
    axes[0].plot([0, 1], [0, 1], color="black", linestyle=":", linewidth=0.7)
    axes[0].set_xlabel("predicted probability")
    axes[0].set_ylabel("observed frequency")
    axes[0].legend(frameon=False)
    axes[1].plot([0, 1], [0, 1], color="black", linestyle=":", linewidth=0.7)
    axes[1].set_xlabel("false-positive rate")
    axes[1].set_ylabel("true-positive rate")

    for model in MODEL_ORDER:
        group = [row for row in thresholds if row["model"] == model]
        rho = np.asarray([row["rho"] for row in group])
        axes[2].plot(
            rho,
            [row["empirical_capture_rate"] for row in group],
            marker="o",
            markersize=3,
            linewidth=0.9,
            color=colors[model],
            label=labels[model],
        )
    axes[2].plot(THRESHOLDS, THRESHOLDS, color="black", linestyle=":",
                 linewidth=0.7, label="target")
    axes[2].set_xticks(THRESHOLDS)
    axes[2].set_ylim(0.0, 1.05)
    axes[2].set_xlabel(r"threshold $\rho$")
    axes[2].set_ylabel("observed capture rate")

    stratum_x = np.arange(len(strata))
    rates = np.asarray([row["empirical_capture_rate"] for row in strata])
    lower = np.asarray([row["capture_rate_wilson_low"] for row in strata])
    upper = np.asarray([row["capture_rate_wilson_high"] for row in strata])
    axes[3].errorbar(stratum_x, rates, yerr=np.vstack((rates - lower, upper - rates)),
                     fmt="none", ecolor="#777777", capsize=2, linewidth=0.8)
    axes[3].scatter(stratum_x, rates, c=("#D55E00", "#E69F00", "#0072B2"),
                    edgecolors="black", linewidths=0.35, s=24, zorder=3)
    axes[3].set_xticks(stratum_x)
    axes[3].set_xticklabels(("low", "boundary", "high"), rotation=20)
    axes[3].set_ylim(0.0, 1.05)
    axes[3].set_ylabel("capture rate")
    for index, ax in enumerate(axes):
        ax.grid(True, color="#D9D9D9", linewidth=0.4)
        ax.text(0.02, 0.97, f"({chr(ord('a') + index)})",
                transform=ax.transAxes, va="top")
    png_path = os.path.join(RESULTS_DIR, f"{OUTPUT_PREFIX}_diagnostics.png")
    pdf_path = os.path.join(RESULTS_DIR, f"{OUTPUT_PREFIX}_diagnostics.pdf")
    fig.savefig(png_path, dpi=400, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    return png_path


def plot_beta_slices(rows):
    beta = np.asarray([row["sigma_beta"] for row in rows])
    vn = np.asarray([row["xi_sigma_vn"] for row in rows])
    vt = np.asarray([row["xi_sigma_vt"] for row in rows])
    y = _labels(rows)
    edges = np.quantile(beta, [0.0, 0.25, 0.5, 0.75, 1.0])
    fig, axes = plt.subplots(1, 4, figsize=(7.15, 1.95), sharex=True, sharey=True,
                             constrained_layout=True)
    for index, ax in enumerate(axes):
        mask = (beta >= edges[index]) & (
            beta <= edges[index + 1] if index == 3 else beta < edges[index + 1]
        )
        for success, marker, color, label in (
            (False, "^", "#D55E00", "failure"),
            (True, "o", "#0072B2", "capture"),
        ):
            group = mask & (y == int(success))
            ax.scatter(vn[group], vt[group], marker=marker, c=color, s=11,
                       alpha=0.55, edgecolors="black", linewidths=0.25,
                       rasterized=True, label=label if index == 0 else None)
        right = r"\leq" if index == 3 else "<"
        ax.set_title(
            rf"${edges[index]:+.3f}\leq\beta_\Sigma {right}{edges[index + 1]:+.3f}$",
            fontsize=7,
        )
        ax.set_xlabel(r"$v_{n,\Sigma}$ (m/s)")
        ax.grid(True, color="#D9D9D9", linewidth=0.4)
        ax.text(0.02, 0.97, f"({chr(ord('a') + index)})",
                transform=ax.transAxes, va="top")
    axes[0].set_ylabel(r"$v_{t,\Sigma}$ (m/s)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 1.08))
    png_path = os.path.join(RESULTS_DIR, "phase2b_capture_region_beta_slices.png")
    pdf_path = os.path.join(RESULTS_DIR, "phase2b_capture_region_beta_slices.pdf")
    fig.savefig(png_path, dpi=400, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    return png_path


def plot_nominal_diagnostics(mean_predictions, thresholds):
    styles = {
        "low": ("^", "#D55E00"),
        "boundary": ("s", "#E69F00"),
        "high": ("o", "#0072B2"),
    }
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.15), constrained_layout=True)
    for stratum, (marker, color) in styles.items():
        group = [
            row for row in mean_predictions
            if row["sampling_stratum"] == stratum
        ]
        axes[0].scatter(
            [row["probability"] for row in group],
            [row["empirical_capture_rate"] for row in group],
            marker=marker,
            c=color,
            s=19,
            alpha=0.75,
            edgecolors="black",
            linewidths=0.3,
            label=stratum,
        )
    axes[0].plot([0, 1], [0, 1], color="black", linestyle=":", linewidth=0.7)
    axes[0].set_xlabel("OOF predicted probability")
    axes[0].set_ylabel("nominal capture rate")
    axes[0].legend(frameon=False)

    expanded_y = []
    expanded_probability = []
    for row in mean_predictions:
        expanded_y.extend(
            [1] * row["capture_successes"]
            + [0] * (row["trials"] - row["capture_successes"])
        )
        expanded_probability.extend([row["probability"]] * row["trials"])
    predicted, observed, counts = _reliability_points(
        np.asarray(expanded_y), np.asarray(expanded_probability)
    )
    axes[1].plot(predicted, observed, color="#0072B2", marker="o",
                 markersize=3, linewidth=0.9)
    for x_value, y_value, count in zip(predicted, observed, counts):
        axes[1].annotate(str(count), (x_value, y_value), xytext=(2, 2),
                         textcoords="offset points", fontsize=6, color="#555555")
    axes[1].plot([0, 1], [0, 1], color="black", linestyle=":", linewidth=0.7)
    axes[1].set_xlabel("predicted probability")
    axes[1].set_ylabel("observed frequency")

    rho = np.asarray([row["rho"] for row in thresholds])
    axes[2].plot(rho, [row["coverage"] for row in thresholds], marker="s",
                 color="#E69F00", label="coverage")
    axes[2].plot(rho, [row["empirical_capture_rate"] for row in thresholds],
                 marker="o", color="#0072B2", label="capture rate")
    axes[2].plot(rho, rho, color="black", linestyle=":", linewidth=0.7,
                 label="target")
    axes[2].set_xticks(rho)
    axes[2].set_ylim(0.0, 1.05)
    axes[2].set_xlabel(r"threshold $\rho$")
    axes[2].set_ylabel("fraction")
    axes[2].legend(frameon=False)
    for index, ax in enumerate(axes):
        ax.grid(True, color="#D9D9D9", linewidth=0.4)
        ax.text(0.02, 0.97, f"({chr(ord('a') + index)})",
                transform=ax.transAxes, va="top")
    axes[0].set_xlim(0.0, 1.0)
    axes[1].set_xlim(0.0, 1.0)
    axes[2].set_xlim(0.65, 0.95)
    png_path = os.path.join(
        RESULTS_DIR, f"{OUTPUT_PREFIX}_nominal_diagnostics.png"
    )
    pdf_path = os.path.join(
        RESULTS_DIR, f"{OUTPUT_PREFIX}_nominal_diagnostics.pdf"
    )
    fig.savefig(png_path, dpi=400, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    return png_path


def _write_rows(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fit_final_model(rows, validation_summary, seed=20260923):
    x = _matrix(rows)
    y = _labels(rows)
    groups = _groups(rows)
    selected = min(validation_summary, key=lambda row: row["brier_mean"])
    model_name = selected["model"]
    if model_name == "raw_random_forest":
        model = _forest(seed)
    else:
        splitter = StratifiedGroupKFold(
            n_splits=5, shuffle=True, random_state=seed
        )
        inner_splits = list(splitter.split(x, y, groups))
        method = "sigmoid" if model_name.startswith("sigmoid") else "isotonic"
        model = CalibratedClassifierCV(
            estimator=_forest(seed),
            method=method,
            cv=inner_splits,
            ensemble=True,
            n_jobs=-1,
        )
    model.fit(x, y)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump({
            "model": model,
            "model_name": model_name,
            "state_features": CAPTURE_STATE_FEATURES,
            "thresholds": THRESHOLDS,
            "training_data": DEFAULT_INPUT,
            "training_trials": len(rows),
            "training_nominals": len(np.unique(groups)),
            "seed": seed,
            "planner_ready": False,
            "deployment_status": "diagnostic_only",
            "probability_warning": (
                "Independent group-held-out validation did not establish a "
                "reliable high-probability region at rho=0.7, 0.8, or 0.9."
            ),
            "validation_summary": validation_summary,
        }, f)
    return MODEL_PATH


def _format_rate(value):
    return "--" if not np.isfinite(value) else f"{value:.3f}"


def write_report(rows, summary, thresholds, strata, nominal_summary,
                 nominal_thresholds):
    success_count = int(np.sum(_labels(rows)))
    nominal_groups = aggregate_nominals(rows)
    mixed = sum(
        0 < row["capture_successes"] < row["trials"]
        for row in nominal_groups
    )
    pure_failure = sum(row["capture_successes"] == 0 for row in nominal_groups)
    pure_success = sum(
        row["capture_successes"] == row["trials"]
        for row in nominal_groups
    )
    state_ranges = {
        feature: (
            min(row[feature] for row in rows),
            max(row[feature] for row in rows),
        )
        for feature in CAPTURE_STATE_FEATURES
    }
    report_path = os.path.join(
        RESULTS_DIR, "phase2b_capture_probability_report.md"
    )
    lines = [
        "# Phase 2B: Independent 4D Capture-Probability Study",
        "",
        "## Frozen descriptor",
        "",
        r"The main capture descriptor is $[\Delta p_{z,\Sigma}, v_{n,\Sigma}, v_{t,\Sigma}, \beta_\Sigma]^\top$. "
        r"The rod angular rate $\dot\beta_\Sigma$ remains a logged diagnostic and is not used by the model.",
        "",
        "## Dataset integrity",
        "",
        f"- {len(rows)} independent perturbation trials at {len(nominal_groups)} new nominal conditions (10 repeats each).",
        f"- {success_count} sustained captures and {len(rows) - success_count} failures.",
        f"- Nominal outcomes: {pure_failure} pure-failure, {mixed} mixed, and {pure_success} pure-success conditions.",
        "- Every retained trial reached the pre-contact section before contact.",
        "- Realized 4D ranges:",
    ]
    labels = {
        "xi_sigma_dp_z": r"$\Delta p_{z,\Sigma}$ (m)",
        "xi_sigma_vn": r"$v_{n,\Sigma}$ (m/s)",
        "xi_sigma_vt": r"$v_{t,\Sigma}$ (m/s)",
        "sigma_beta": r"$\beta_\Sigma$ (rad)",
    }
    for feature in CAPTURE_STATE_FEATURES:
        lower, upper = state_ranges[feature]
        lines.append(f"  - {labels[feature]}: [{lower:.6f}, {upper:.6f}]")
    lines.extend([
        "",
        "## Independent stratum transfer",
        "",
        "| Design stratum | Captures / trials | Capture rate | 95% Wilson CI |",
        "|---|---:|---:|---:|",
    ])
    for row in strata:
        lines.append(
            f"| {row['sampling_stratum']} | {row['capture_successes']} / {row['trials']} | "
            f"{row['empirical_capture_rate']:.3f} | "
            f"[{row['capture_rate_wilson_low']:.3f}, {row['capture_rate_wilson_high']:.3f}] |"
        )
    lines.extend([
        "",
        "The old selector transfers as a ranking signal, but its nominal probabilities do not transfer as calibrated probabilities.",
        "",
        "## Trial-level group-held-out validation",
        "",
        "Five-fold validation is repeated five times, with all repeats from a nominal condition kept in the same fold.",
        "",
        "| Model | ROC AUC | Brier | ECE | Balanced accuracy |",
        "|---|---:|---:|---:|---:|",
    ])
    for row in summary:
        lines.append(
            f"| {row['model']} | {row['auc_mean']:.3f} +/- {row['auc_std']:.3f} | "
            f"{row['brier_mean']:.3f} +/- {row['brier_std']:.3f} | "
            f"{row['ece_10_mean']:.3f} +/- {row['ece_10_std']:.3f} | "
            f"{row['balanced_accuracy_mean']:.3f} +/- {row['balanced_accuracy_std']:.3f} |"
        )
    lines.extend([
        "",
        "### Trial-level threshold check",
        "",
        "| Model | rho | Selected | Coverage | Capture rate | 95% Wilson CI | Conservative target met |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in thresholds:
        lines.append(
            f"| {row['model']} | {row['rho']:.1f} | {row['selected_trials']} | "
            f"{row['coverage']:.3f} | {_format_rate(row['empirical_capture_rate'])} | "
            f"[{_format_rate(row['capture_rate_wilson_low'])}, {_format_rate(row['capture_rate_wilson_high'])}] | "
            f"{row['wilson_target_met']} |"
        )
    nominal = nominal_summary[0]
    lines.extend([
        "",
        "## Nominal-condition probability check",
        "",
        "A second model regresses the observed capture fraction of each nominal condition from its mean realized 4D state. This directly checks whether ten-repeat success probabilities generalize to unseen nominal conditions.",
        "",
        f"- Nominal-rate RMSE: {nominal['rmse_nominal_rate_mean']:.3f} +/- {nominal['rmse_nominal_rate_std']:.3f}",
        f"- Trial-expanded ROC AUC: {nominal['trial_auc_mean']:.3f} +/- {nominal['trial_auc_std']:.3f}",
        f"- Trial-expanded Brier score: {nominal['trial_brier_mean']:.3f} +/- {nominal['trial_brier_std']:.3f}",
        "",
        "| rho | Selected nominals | Selected trials | Capture rate | 95% Wilson CI | Conservative target met |",
        "|---:|---:|---:|---:|---:|---:|",
    ])
    for row in nominal_thresholds:
        lines.append(
            f"| {row['rho']:.1f} | {row['selected_nominals']} | {row['selected_trials']} | "
            f"{_format_rate(row['empirical_capture_rate'])} | "
            f"[{_format_rate(row['capture_rate_wilson_low'])}, {_format_rate(row['capture_rate_wilson_high'])}] | "
            f"{row['wilson_target_met']} |"
        )
    lines.extend([
        "",
        "## Decision",
        "",
        "The 4D descriptor is retained as a compact, physically interpretable state because it provides useful discrimination on unseen nominal conditions. It must not be described as sufficient from this experiment.",
        "",
        "None of rho = 0.7, 0.8, or 0.9 yields an independently validated capture subset whose Wilson lower bound reaches the requested threshold. Calibration does not repair the high-probability tail. Therefore the saved estimator is marked `diagnostic_only` and `planner_ready=False`; a capture-region-constrained planner should not yet use it as a reliability constraint.",
        "",
        "The next experiment should target additional independent samples near the observed high-score tail and boundary, followed by a fully held-out confirmation set. The current result is compatible with sparse coverage, residual stochasticity, or omitted state dependence; it does not by itself identify which explanation dominates.",
        "",
    ])
    with open(report_path, "w") as f:
        f.write("\n".join(lines))
    return report_path


def run_analysis(input_path=DEFAULT_INPUT, folds=5, repeats=5, seed=20260923):
    rows = _read_rows(input_path)
    if not rows:
        raise RuntimeError(f"No realized Phase-2B states found in {input_path}")
    if len(np.unique(_labels(rows))) != 2:
        raise RuntimeError("Phase-2B data must contain both capture outcomes")
    fold_metrics, predictions = grouped_probability_validation(
        rows, folds=folds, repeats=repeats, seed=seed
    )
    summary = _summarize_folds(fold_metrics)
    mean_predictions = _mean_oof_predictions(predictions)
    thresholds = threshold_summary(mean_predictions)
    strata = stratum_summary(rows)
    nominals = aggregate_nominals(rows)
    nominal_fold_metrics, nominal_predictions = nominal_probability_validation(
        nominals, folds=folds, repeats=repeats, seed=seed
    )
    nominal_summary = summarize_nominal_folds(nominal_fold_metrics)
    mean_nominal = mean_nominal_predictions(nominal_predictions)
    nominal_thresholds = nominal_threshold_summary(mean_nominal)

    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    _write_rows(os.path.join(DATA_DIR, f"{OUTPUT_PREFIX}_cv_folds.csv"), fold_metrics)
    _write_rows(os.path.join(DATA_DIR, f"{OUTPUT_PREFIX}_oof_predictions.csv"), mean_predictions)
    _write_rows(os.path.join(DATA_DIR, f"{OUTPUT_PREFIX}_summary.csv"), summary)
    _write_rows(os.path.join(DATA_DIR, f"{OUTPUT_PREFIX}_thresholds.csv"), thresholds)
    _write_rows(os.path.join(DATA_DIR, f"{OUTPUT_PREFIX}_strata.csv"), strata)
    _write_rows(os.path.join(DATA_DIR, f"{OUTPUT_PREFIX}_nominal_rows.csv"), nominals)
    _write_rows(
        os.path.join(DATA_DIR, f"{OUTPUT_PREFIX}_nominal_cv_folds.csv"),
        nominal_fold_metrics,
    )
    _write_rows(
        os.path.join(DATA_DIR, f"{OUTPUT_PREFIX}_nominal_oof_predictions.csv"),
        mean_nominal,
    )
    _write_rows(
        os.path.join(DATA_DIR, f"{OUTPUT_PREFIX}_nominal_summary.csv"),
        nominal_summary,
    )
    _write_rows(
        os.path.join(DATA_DIR, f"{OUTPUT_PREFIX}_nominal_thresholds.csv"),
        nominal_thresholds,
    )
    plot_probability_diagnostics(mean_predictions, thresholds, strata)
    plot_beta_slices(rows)
    plot_nominal_diagnostics(mean_nominal, nominal_thresholds)
    fit_final_model(rows, summary, seed=seed)
    report_path = write_report(
        rows, summary, thresholds, strata, nominal_summary, nominal_thresholds
    )

    print(f"trials={len(rows)}, nominals={len(np.unique(_groups(rows)))}, successes={np.sum(_labels(rows))}")
    for item in summary:
        print(
            "{}: AUC={:.3f}+/-{:.3f}, Brier={:.3f}+/-{:.3f}, "
            "ECE={:.3f}+/-{:.3f}, BA={:.3f}+/-{:.3f}".format(
                item["model"], item["auc_mean"], item["auc_std"],
                item["brier_mean"], item["brier_std"],
                item["ece_10_mean"], item["ece_10_std"],
                item["balanced_accuracy_mean"], item["balanced_accuracy_std"],
            )
        )
    print("trial-level threshold study:")
    for item in thresholds:
        print(
            "{} rho={:.1f}: coverage={:.3f}, capture_rate={} ({}/{})".format(
                item["model"], item["rho"], item["coverage"],
                _format_rate(item["empirical_capture_rate"]),
                item["capture_successes"], item["selected_trials"],
            )
        )
    print("nominal-condition threshold study:")
    for item in nominal_thresholds:
        print(
            "rho={:.1f}: nominals={}, capture_rate={} ({}/{})".format(
                item["rho"], item["selected_nominals"],
                _format_rate(item["empirical_capture_rate"]),
                item["capture_successes"], item["selected_trials"],
            )
        )
    print(f"Saved diagnostic-only capture model to: {MODEL_PATH}")
    print(f"Saved analysis report to: {report_path}")
    return summary, thresholds, strata


def main():
    parser = argparse.ArgumentParser(description="Analyze independent 4D capture probabilities")
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--cv-repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260923)
    args = parser.parse_args()
    run_analysis(args.input, folds=args.folds, repeats=args.cv_repeats, seed=args.seed)
    plt.close("all")


if __name__ == "__main__":
    main()
