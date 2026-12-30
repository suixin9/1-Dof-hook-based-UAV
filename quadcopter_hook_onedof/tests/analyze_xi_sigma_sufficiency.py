import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedGroupKFold
    SKLEARN_AVAILABLE = True
except ImportError:
    RandomForestClassifier = None
    StratifiedGroupKFold = None
    SKLEARN_AVAILABLE = False


TESTS_DIR = os.path.dirname(__file__)
PHASE2_DATA_DIR = os.path.join(TESTS_DIR, "data")
PHASE2_RESULTS_DIR = os.path.join(TESTS_DIR, "results")
PHASE2_OUTCOME_LABELS = {
    "sustained_capture": "sustained capture",
    "transient_escape": "transient / escape",
    "no_contact": "no contact",
}


DEFAULT_INPUT = os.path.join(
    PHASE2_DATA_DIR, "phase2_xi_sigma_local_repeat_rows.csv"
)
OUTPUT_PREFIX = "phase2_xi_sigma_state_sufficiency"
MODEL_ORDER = ("logistic", "knn", "random_forest") if SKLEARN_AVAILABLE else ("logistic", "knn")

BASE_FEATURES = ("xi_sigma_dp_z", "xi_sigma_vn", "xi_sigma_vt")

FEATURE_GROUPS = (
    (
        "X0: 3D",
        BASE_FEATURES,
    ),
    (
        "X1: + hook state",
        (
            "xi_sigma_dp_z", "xi_sigma_vn", "xi_sigma_vt",
            "sigma_alpha", "sigma_dalpha",
        ),
    ),
    (
        "X2: + acceleration",
        (
            "xi_sigma_dp_z", "xi_sigma_vn", "xi_sigma_vt",
            "sigma_alpha", "sigma_dalpha", "sigma_an", "sigma_at",
        ),
    ),
    (
        "X3: + body state",
        (
            "xi_sigma_dp_z", "xi_sigma_vn", "xi_sigma_vt",
            "sigma_alpha", "sigma_dalpha", "sigma_an", "sigma_at",
            "sigma_theta", "sigma_omega_y",
        ),
    ),
)

EXTENSION_GROUPS = (
    ("3D state", BASE_FEATURES),
    (r"+ $\alpha$", BASE_FEATURES + ("sigma_alpha",)),
    (r"+ $\dot\alpha$", BASE_FEATURES + ("sigma_dalpha",)),
    ("+ hinge state", BASE_FEATURES + ("sigma_alpha", "sigma_dalpha")),
    ("+ body pitch/rate", BASE_FEATURES + ("sigma_theta", "sigma_omega_y")),
    (r"+ $\beta$", BASE_FEATURES + ("sigma_beta",)),
    (r"+ $\dot\beta$", BASE_FEATURES + ("sigma_dbeta",)),
    (r"+ rod $(\beta,\dot\beta)$", BASE_FEATURES + ("sigma_beta", "sigma_dbeta")),
    (r"+ actual $(a_n,a_t)$", BASE_FEATURES + ("sigma_an", "sigma_at")),
    (
        r"+ reference $(a_n,a_t)$",
        BASE_FEATURES + ("sigma_reference_an", "sigma_reference_at"),
    ),
    (
        "+ out-of-plane state",
        BASE_FEATURES + ("sigma_L_pH_y", "sigma_L_vrel_y"),
    ),
    (
        "+ rod state & acceleration",
        BASE_FEATURES + ("sigma_beta", "sigma_dbeta", "sigma_an", "sigma_at"),
    ),
)

ROD_COMPONENT_LABELS = (
    "3D state",
    r"+ $\beta$",
    r"+ $\dot\beta$",
    r"+ rod $(\beta,\dot\beta)$",
)


def _read_rows(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    rows = [row for row in rows if row.get("sigma_reached", "") in ("True", "1", True)]
    for row in rows:
        if not row.get("sigma_beta"):
            row["sigma_beta"] = _as_float(row, "sigma_alpha") + _as_float(row, "sigma_theta")
        if not row.get("sigma_dbeta"):
            row["sigma_dbeta"] = _as_float(row, "sigma_dalpha") + _as_float(row, "sigma_omega_y")
    return rows


def _as_float(row, key):
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError):
        return np.nan


def _matrix(rows, keys):
    return np.asarray([[_as_float(row, key) for key in keys] for row in rows], dtype=float)


def _labels(rows):
    return np.asarray([row["outcome"] == "sustained_capture" for row in rows], dtype=float)


def _group_ids(rows):
    return np.asarray([
        "{:+.6f}|{:+.6f}|{:+.6f}".format(
            _as_float(row, "dp_z_cmd"),
            _as_float(row, "vn_cmd"),
            _as_float(row, "vt_cmd"),
        )
        for row in rows
    ])


def _standardize(train, test):
    mean = np.mean(train, axis=0)
    scale = np.std(train, axis=0)
    scale[scale < 1e-9] = 1.0
    return (train - mean) / scale, (test - mean) / scale


def _fit_logistic(x, y, l2=0.2):
    n_features = x.shape[1]
    positives = max(float(np.sum(y)), 1.0)
    negatives = max(float(len(y) - np.sum(y)), 1.0)
    weights = np.where(y > 0.5, len(y) / (2.0 * positives), len(y) / (2.0 * negatives))

    def objective(parameters):
        intercept = parameters[0]
        coefficients = parameters[1:]
        logits = intercept + x @ coefficients
        loss = np.sum(weights * (np.logaddexp(0.0, logits) - y * logits)) / len(y)
        return loss + 0.5 * l2 * np.dot(coefficients, coefficients) / len(y)

    def gradient(parameters):
        intercept = parameters[0]
        coefficients = parameters[1:]
        logits = np.clip(intercept + x @ coefficients, -40.0, 40.0)
        probabilities = 1.0 / (1.0 + np.exp(-logits))
        residual = weights * (probabilities - y) / len(y)
        return np.hstack((np.sum(residual), x.T @ residual + l2 * coefficients / len(y)))

    result = minimize(
        objective,
        np.zeros(n_features + 1),
        jac=gradient,
        method="L-BFGS-B",
        options={"maxiter": 500},
    )
    if not result.success:
        raise RuntimeError(f"Logistic fit failed: {result.message}")
    return result.x


def _predict_logistic(parameters, x):
    logits = np.clip(parameters[0] + x @ parameters[1:], -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-logits))


def _predict_knn(train_x, train_y, test_x, neighbors=15):
    neighbors = min(int(neighbors), len(train_x))
    distances = np.sum((test_x[:, None, :] - train_x[None, :, :]) ** 2, axis=2)
    indices = np.argpartition(distances, neighbors - 1, axis=1)[:, :neighbors]
    local_distances = np.take_along_axis(distances, indices, axis=1)
    weights = 1.0 / np.maximum(np.sqrt(local_distances), 1e-6)
    return np.sum(weights * train_y[indices], axis=1) / np.sum(weights, axis=1)


def _balanced_accuracy(y, probability):
    prediction = probability >= 0.5
    positive = y > 0.5
    negative = ~positive
    sensitivity = np.mean(prediction[positive]) if np.any(positive) else np.nan
    specificity = np.mean(~prediction[negative]) if np.any(negative) else np.nan
    return float(np.nanmean([sensitivity, specificity]))


def _auc(y, probability):
    positive = probability[y > 0.5]
    negative = probability[y <= 0.5]
    if not len(positive) or not len(negative):
        return np.nan
    comparisons = positive[:, None] - negative[None, :]
    return float(np.mean(comparisons > 0.0) + 0.5 * np.mean(comparisons == 0.0))


def _group_folds(groups, labels, folds, repeats, seed):
    if SKLEARN_AVAILABLE:
        for repeat in range(repeats):
            splitter = StratifiedGroupKFold(
                n_splits=folds,
                shuffle=True,
                random_state=seed + repeat,
            )
            for fold_index, (train_indices, test_indices) in enumerate(
                splitter.split(np.zeros(len(labels)), labels.astype(int), groups)
            ):
                train_mask = np.zeros(len(labels), dtype=bool)
                test_mask = np.zeros(len(labels), dtype=bool)
                train_mask[train_indices] = True
                test_mask[test_indices] = True
                yield repeat, fold_index, train_mask, test_mask
        return

    unique_groups = np.unique(groups)
    rng = np.random.default_rng(seed)
    for repeat in range(repeats):
        shuffled = unique_groups.copy()
        rng.shuffle(shuffled)
        for fold_index, test_groups in enumerate(np.array_split(shuffled, folds)):
            test_mask = np.isin(groups, test_groups)
            yield repeat, fold_index, ~test_mask, test_mask


def grouped_feature_ablation(rows, folds=5, repeats=5, seed=20260721,
                             feature_groups=FEATURE_GROUPS, models=MODEL_ORDER):
    y_all = _labels(rows)
    groups = _group_ids(rows)
    results = []
    for group_label, keys in feature_groups:
        x_all = _matrix(rows, keys)
        if not np.isfinite(x_all).all():
            raise ValueError(f"Non-finite feature in {group_label}")
        for repeat, fold, train_mask, test_mask in _group_folds(
            groups, y_all, folds, repeats, seed
        ):
            train_x, test_x = _standardize(x_all[train_mask], x_all[test_mask])
            train_y = y_all[train_mask]
            test_y = y_all[test_mask]
            predictions = {}
            if "logistic" in models:
                logistic_parameters = _fit_logistic(train_x, train_y)
                predictions["logistic"] = _predict_logistic(logistic_parameters, test_x)
            if "knn" in models:
                predictions["knn"] = _predict_knn(train_x, train_y, test_x)
            if SKLEARN_AVAILABLE and "random_forest" in models:
                forest = RandomForestClassifier(
                    n_estimators=300,
                    max_depth=8,
                    min_samples_leaf=4,
                    max_features="sqrt",
                    class_weight="balanced_subsample",
                    random_state=seed + 100 * repeat + fold,
                    n_jobs=-1,
                )
                forest.fit(train_x, train_y.astype(int))
                predictions["random_forest"] = forest.predict_proba(test_x)[:, 1]
            for model, probability in predictions.items():
                results.append({
                    "feature_group": group_label,
                    "model": model,
                    "repeat": repeat,
                    "fold": fold,
                    "balanced_accuracy": _balanced_accuracy(test_y, probability),
                    "auc": _auc(test_y, probability),
                    "brier": float(np.mean((probability - test_y) ** 2)),
                    "test_success_rate": float(np.mean(test_y)),
                })
    return results


def local_consistency(rows, neighbors=10):
    y = _labels(rows)
    summaries = []
    for group_label, keys in FEATURE_GROUPS:
        x = _matrix(rows, keys)
        x, _ = _standardize(x, x)
        distances = np.sum((x[:, None, :] - x[None, :, :]) ** 2, axis=2)
        np.fill_diagonal(distances, np.inf)
        k = min(neighbors, len(x) - 1)
        indices = np.argpartition(distances, k - 1, axis=1)[:, :k]
        probability = np.mean(y[indices], axis=1)
        opposite_fraction = np.where(y > 0.5, 1.0 - probability, probability)
        summaries.append({
            "feature_group": group_label,
            "neighbors": k,
            "loo_balanced_accuracy": _balanced_accuracy(y, probability),
            "mean_opposite_neighbor_fraction": float(np.mean(opposite_fraction)),
            "success_neighbor_probability": float(np.mean(probability[y > 0.5])),
            "failure_neighbor_probability": float(np.mean(probability[y <= 0.5])),
        })
    return summaries


def _summarize_cv(results, feature_groups=FEATURE_GROUPS, models=MODEL_ORDER):
    summary = []
    for group_label, _ in feature_groups:
        for model in models:
            group = [row for row in results if row["feature_group"] == group_label and row["model"] == model]
            item = {"feature_group": group_label, "model": model, "n_folds": len(group)}
            for metric in ("balanced_accuracy", "auc", "brier"):
                values = np.asarray([row[metric] for row in group], dtype=float)
                item[f"{metric}_mean"] = float(np.nanmean(values))
                item[f"{metric}_std"] = float(np.nanstd(values, ddof=1))
            summary.append(item)
    return summary


def _paired_extension_deltas(results, baseline="3D state"):
    baseline_rows = {
        (row["repeat"], row["fold"]): row
        for row in results if row["feature_group"] == baseline
    }
    summaries = []
    for group_label, _ in EXTENSION_GROUPS[1:]:
        group_rows = [row for row in results if row["feature_group"] == group_label]
        item = {"feature_group": group_label, "baseline": baseline, "n_pairs": len(group_rows)}
        for metric in ("balanced_accuracy", "auc", "brier"):
            deltas = np.asarray([
                row[metric] - baseline_rows[(row["repeat"], row["fold"])][metric]
                for row in group_rows
            ])
            item[f"delta_{metric}_mean"] = float(np.nanmean(deltas))
            item[f"delta_{metric}_std"] = float(np.nanstd(deltas, ddof=1))
            item[f"delta_{metric}_positive_fraction"] = float(np.mean(deltas > 0.0))
        summaries.append(item)
    return summaries


def _paired_group_comparisons(results):
    comparisons = (
        (r"+ $\beta$", "3D state"),
        (r"+ $\dot\beta$", "3D state"),
        (r"+ rod $(\beta,\dot\beta)$", "3D state"),
        (r"+ $\beta$", r"+ rod $(\beta,\dot\beta)$"),
        (r"+ $\dot\beta$", r"+ rod $(\beta,\dot\beta)$"),
    )
    by_group = {}
    for row in results:
        by_group.setdefault(row["feature_group"], {})[
            (row["repeat"], row["fold"])
        ] = row
    summaries = []
    for model_a, model_b in comparisons:
        paired_keys = sorted(set(by_group[model_a]) & set(by_group[model_b]))
        item = {"model_a": model_a, "model_b": model_b, "n_pairs": len(paired_keys)}
        for metric in ("balanced_accuracy", "auc", "brier"):
            deltas = np.asarray([
                by_group[model_a][key][metric] - by_group[model_b][key][metric]
                for key in paired_keys
            ])
            item[f"delta_{metric}_mean"] = float(np.mean(deltas))
            item[f"delta_{metric}_std"] = float(np.std(deltas, ddof=1))
            model_a_wins = deltas < 0.0 if metric == "brier" else deltas > 0.0
            model_b_wins = deltas > 0.0 if metric == "brier" else deltas < 0.0
            item[f"model_a_wins_{metric}"] = int(np.sum(model_a_wins))
            item[f"model_b_wins_{metric}"] = int(np.sum(model_b_wins))
            item[f"ties_{metric}"] = int(np.sum(deltas == 0.0))
        summaries.append(item)
    return summaries


def _write_rows(path, rows):
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def plot_feature_ablation(summary, consistency):
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8,
        "axes.labelsize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.linewidth": 0.7,
    })
    labels = [label for label, _ in FEATURE_GROUPS]
    x = np.arange(len(labels))
    colors = {
        "logistic": "#0072B2",
        "knn": "#D55E00",
        "random_forest": "#009E73",
    }
    offsets = {
        "logistic": -0.14 if len(MODEL_ORDER) == 3 else -0.08,
        "knn": 0.0 if len(MODEL_ORDER) == 3 else 0.08,
        "random_forest": 0.14,
    }
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.45), constrained_layout=True)
    for ax, metric, ylabel in (
        (axes[0], "balanced_accuracy", "balanced accuracy"),
        (axes[1], "auc", "ROC AUC"),
    ):
        for model in MODEL_ORDER:
            offset = offsets[model]
            rows = [item for item in summary if item["model"] == model]
            ax.errorbar(
                x + offset,
                [item[f"{metric}_mean"] for item in rows],
                yerr=[item[f"{metric}_std"] for item in rows],
                marker="o",
                markersize=4,
                linewidth=1.0,
                capsize=2,
                color=colors[model],
                label=model.replace("_", " ") if ax is axes[0] else None,
            )
        ax.set_ylim(0.45, 1.02)
        ax.set_ylabel(ylabel)
        ax.grid(True, color="#D9D9D9", linewidth=0.45)
    axes[0].legend(frameon=False, loc="lower right")
    axes[2].plot(
        x,
        [item["mean_opposite_neighbor_fraction"] for item in consistency],
        marker="o",
        color="#009E73",
        linewidth=1.0,
    )
    axes[2].set_ylabel("opposite-label fraction\nin 10-NN")
    axes[2].set_ylim(0.0, 0.5)
    axes[2].grid(True, color="#D9D9D9", linewidth=0.45)
    for panel_index, ax in enumerate(axes):
        ax.set_xticks(x)
        ax.set_xticklabels([label.split(":", 1)[0] for label in labels])
        ax.text(0.02, 0.97, f"({chr(ord('a') + panel_index)})", transform=ax.transAxes, va="top")
    png_path = os.path.join(PHASE2_RESULTS_DIR, f"{OUTPUT_PREFIX}_feature_ablation.png")
    pdf_path = os.path.join(PHASE2_RESULTS_DIR, f"{OUTPUT_PREFIX}_feature_ablation.pdf")
    fig.savefig(png_path, dpi=400, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    return png_path


def plot_conditional_slices(rows):
    y = _labels(rows)
    vn = _matrix(rows, ("xi_sigma_vn",))[:, 0]
    vt = _matrix(rows, ("xi_sigma_vt",))[:, 0]
    fig, axes = plt.subplots(2, 3, figsize=(7.15, 4.45), sharex=True, sharey=True,
                             constrained_layout=True)
    colors = {False: "#D55E00", True: "#0072B2"}
    markers = {False: "^", True: "o"}
    for row_index, (key, symbol) in enumerate((("sigma_alpha", r"\alpha_\Sigma"),
                                               ("sigma_dalpha", r"\dot\alpha_\Sigma"))):
        values = _matrix(rows, (key,))[:, 0]
        edges = np.quantile(values, [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0])
        for column, ax in enumerate(axes[row_index]):
            upper_inclusive = column == 2
            mask = (values >= edges[column]) & (
                values <= edges[column + 1] if upper_inclusive else values < edges[column + 1]
            )
            for outcome in (False, True):
                group = mask & (y > 0.5 if outcome else y <= 0.5)
                ax.scatter(
                    vn[group], vt[group], marker=markers[outcome], c=colors[outcome],
                    s=14, alpha=0.62, linewidths=0.35,
                    edgecolors="black", label=(
                        PHASE2_OUTCOME_LABELS["sustained_capture"] if outcome
                        else PHASE2_OUTCOME_LABELS["transient_escape"]
                    ) if row_index == 0 and column == 0 else None,
                    rasterized=True,
                )
            ax.set_title(
                rf"${edges[column]:+.3f}\leq {symbol}"
                + (rf"\leq {edges[column + 1]:+.3f}$" if upper_inclusive
                   else rf"< {edges[column + 1]:+.3f}$"),
                fontsize=7,
            )
            ax.grid(True, color="#D9D9D9", linewidth=0.4)
            if row_index == 1:
                ax.set_xlabel(r"$v_{n,\Sigma}$ (m/s)")
            if column == 0:
                ax.set_ylabel(r"$v_{t,\Sigma}$ (m/s)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False,
                   bbox_to_anchor=(0.5, 1.035))
    png_path = os.path.join(PHASE2_RESULTS_DIR, f"{OUTPUT_PREFIX}_conditional_slices.png")
    pdf_path = os.path.join(PHASE2_RESULTS_DIR, f"{OUTPUT_PREFIX}_conditional_slices.pdf")
    fig.savefig(png_path, dpi=400, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    return png_path


def plot_state_extension_ablation(summary):
    labels = [label for label, _ in EXTENSION_GROUPS]
    y = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 4.15), sharey=True,
                             constrained_layout=True)
    highlight = r"+ rod $(\beta,\dot\beta)$"
    colors = ["#0072B2" if label == highlight else "#666666" for label in labels]
    for ax, metric, xlabel in (
        (axes[0], "balanced_accuracy", "balanced accuracy"),
        (axes[1], "auc", "ROC AUC"),
    ):
        means = np.asarray([item[f"{metric}_mean"] for item in summary])
        stds = np.asarray([item[f"{metric}_std"] for item in summary])
        ax.errorbar(
            means, y, xerr=stds, linestyle="none", marker="none",
            ecolor="#999999", elinewidth=0.8, capsize=2,
        )
        ax.scatter(means, y, c=colors, s=23, edgecolors="black", linewidths=0.35, zorder=3)
        ax.axvline(means[0], color="#0072B2", linestyle="--", linewidth=0.8)
        ax.axvline(0.5, color="black", linestyle=":", linewidth=0.7)
        ax.set_xlim(0.45, 0.9)
        ax.set_xlabel(xlabel)
        ax.grid(True, axis="x", color="#D9D9D9", linewidth=0.45)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels)
    axes[0].invert_yaxis()
    axes[0].text(0.02, 0.98, "(a)", transform=axes[0].transAxes, va="top")
    axes[1].text(0.02, 0.98, "(b)", transform=axes[1].transAxes, va="top")
    png_path = os.path.join(PHASE2_RESULTS_DIR, f"{OUTPUT_PREFIX}_state_extension_ablation.png")
    pdf_path = os.path.join(PHASE2_RESULTS_DIR, f"{OUTPUT_PREFIX}_state_extension_ablation.pdf")
    fig.savefig(png_path, dpi=400, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    return png_path


def plot_rod_component_ablation(summary):
    selected = {
        item["feature_group"]: item
        for item in summary if item["feature_group"] in ROD_COMPONENT_LABELS
    }
    rows = [selected[label] for label in ROD_COMPONENT_LABELS]
    x = np.arange(len(rows))
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.35), constrained_layout=True)
    colors = ["#666666", "#D55E00", "#009E73", "#0072B2"]
    for ax, metric, ylabel in (
        (axes[0], "balanced_accuracy", "balanced accuracy"),
        (axes[1], "auc", "ROC AUC"),
    ):
        means = np.asarray([item[f"{metric}_mean"] for item in rows])
        stds = np.asarray([item[f"{metric}_std"] for item in rows])
        ax.errorbar(
            x, means, yerr=stds, linestyle="none", marker="none",
            ecolor="#999999", elinewidth=0.9, capsize=2.5,
        )
        ax.scatter(x, means, c=colors, s=28, edgecolors="black", linewidths=0.4, zorder=3)
        ax.axhline(0.5, color="black", linestyle=":", linewidth=0.7)
        ax.set_ylim(0.45, 0.9)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(("3D", r"+$\beta$", r"+$\dot\beta$", r"+$\beta,\dot\beta$"))
        ax.grid(True, axis="y", color="#D9D9D9", linewidth=0.45)
    axes[0].text(0.02, 0.97, "(a)", transform=axes[0].transAxes, va="top")
    axes[1].text(0.02, 0.97, "(b)", transform=axes[1].transAxes, va="top")
    png_path = os.path.join(PHASE2_RESULTS_DIR, f"{OUTPUT_PREFIX}_rod_component_ablation.png")
    pdf_path = os.path.join(PHASE2_RESULTS_DIR, f"{OUTPUT_PREFIX}_rod_component_ablation.pdf")
    fig.savefig(png_path, dpi=400, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    return png_path


def run_analysis(input_path, folds=5, repeats=5, seed=20260721):
    rows = _read_rows(input_path)
    if not rows:
        raise RuntimeError(f"No Sigma-crossing rows found in {input_path}")
    cv_results = grouped_feature_ablation(rows, folds=folds, repeats=repeats, seed=seed)
    summary = _summarize_cv(cv_results)
    consistency = local_consistency(rows)
    extension_results = []
    extension_summary = []
    extension_deltas = []
    rod_component_comparisons = []
    if SKLEARN_AVAILABLE:
        extension_results = grouped_feature_ablation(
            rows, folds=folds, repeats=repeats, seed=seed,
            feature_groups=EXTENSION_GROUPS, models=("random_forest",),
        )
        extension_summary = _summarize_cv(
            extension_results, feature_groups=EXTENSION_GROUPS, models=("random_forest",),
        )
        extension_deltas = _paired_extension_deltas(extension_results)
        rod_component_comparisons = _paired_group_comparisons(extension_results)

    os.makedirs(PHASE2_DATA_DIR, exist_ok=True)
    os.makedirs(PHASE2_RESULTS_DIR, exist_ok=True)
    _write_rows(os.path.join(PHASE2_DATA_DIR, f"{OUTPUT_PREFIX}_cv_folds.csv"), cv_results)
    _write_rows(os.path.join(PHASE2_DATA_DIR, f"{OUTPUT_PREFIX}_summary.csv"), summary)
    _write_rows(os.path.join(PHASE2_DATA_DIR, f"{OUTPUT_PREFIX}_local_consistency.csv"), consistency)
    if SKLEARN_AVAILABLE:
        _write_rows(
            os.path.join(PHASE2_DATA_DIR, f"{OUTPUT_PREFIX}_state_extension_cv_folds.csv"),
            extension_results,
        )
        _write_rows(
            os.path.join(PHASE2_DATA_DIR, f"{OUTPUT_PREFIX}_state_extension_summary.csv"),
            extension_summary,
        )
        _write_rows(
            os.path.join(PHASE2_DATA_DIR, f"{OUTPUT_PREFIX}_state_extension_paired_deltas.csv"),
            extension_deltas,
        )
        _write_rows(
            os.path.join(PHASE2_DATA_DIR, f"{OUTPUT_PREFIX}_rod_component_paired_deltas.csv"),
            rod_component_comparisons,
        )
    plot_feature_ablation(summary, consistency)
    plot_conditional_slices(rows)
    if SKLEARN_AVAILABLE:
        plot_state_extension_ablation(extension_summary)
        plot_rod_component_ablation(extension_summary)

    print("\n=== Grouped feature ablation ===")
    print(f"trials={len(rows)}, groups={len(np.unique(_group_ids(rows)))}, success={int(np.sum(_labels(rows)))}")
    for item in summary:
        print(
            "{} / {}: balanced_acc={:.3f}+/-{:.3f}, AUC={:.3f}+/-{:.3f}, "
            "Brier={:.3f}+/-{:.3f}".format(
                item["feature_group"], item["model"],
                item["balanced_accuracy_mean"], item["balanced_accuracy_std"],
                item["auc_mean"], item["auc_std"],
                item["brier_mean"], item["brier_std"],
            )
        )
    print("\n=== Local label consistency ===")
    for item in consistency:
        print(
            "{}: 10NN balanced_acc={:.3f}, opposite-label fraction={:.3f}".format(
                item["feature_group"], item["loo_balanced_accuracy"],
                item["mean_opposite_neighbor_fraction"],
            )
        )
    if SKLEARN_AVAILABLE:
        print("\n=== Candidate state extensions (random forest) ===")
        for item in extension_summary:
            print(
                "{}: balanced_acc={:.3f}+/-{:.3f}, AUC={:.3f}+/-{:.3f}".format(
                    item["feature_group"], item["balanced_accuracy_mean"],
                    item["balanced_accuracy_std"], item["auc_mean"], item["auc_std"],
                )
            )
    else:
        print("\nscikit-learn unavailable: skipped random-forest state-extension ablation")
    return summary, consistency, extension_summary


def main():
    parser = argparse.ArgumentParser(description="Diagnose sufficiency of the realized state at Sigma")
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--cv-repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260721)
    args = parser.parse_args()
    run_analysis(args.input, folds=args.folds, repeats=args.cv_repeats, seed=args.seed)
    plt.close("all")


if __name__ == "__main__":
    main()
