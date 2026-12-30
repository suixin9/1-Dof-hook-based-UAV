import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from quadcopter_hook_onedof.planning.capture_region import CAPTURE_STATE_FEATURES


TESTS_DIR = os.path.dirname(__file__)
DATA_DIR = os.path.join(TESTS_DIR, "data")
RESULTS_DIR = os.path.join(TESTS_DIR, "results")
DEFAULT_INPUT = os.path.join(DATA_DIR, "phase2b_capture_region_rows.csv")
OUTPUT_PREFIX = "phase2b_high_score_failure_diagnostic"
TAIL_FRACTIONS = (0.10, 0.20)
MODEL_ORDER = ("4D", "4D+dbeta", "4D+accel", "4D+dbeta+accel")
FEATURE_SETS = {
    "4D": CAPTURE_STATE_FEATURES,
    "4D+dbeta": CAPTURE_STATE_FEATURES + ("sigma_dbeta",),
    "4D+accel": CAPTURE_STATE_FEATURES + ("sigma_an", "sigma_at"),
    "4D+dbeta+accel": CAPTURE_STATE_FEATURES
    + ("sigma_dbeta", "sigma_an", "sigma_at"),
}
EXTRA_DIAGNOSTICS = (
    "sigma_dbeta",
    "sigma_an",
    "sigma_at",
    "sigma_reference_an",
    "sigma_reference_at",
    "sigma_alpha",
    "sigma_dalpha",
    "sigma_theta",
    "sigma_omega_y",
    "t_sigma",
)
COMMAND_FEATURES = ("dp_z_cmd", "vn_cmd", "vt_cmd")
PERTURBATION_FEATURES = (
    "perturb_drone_x",
    "perturb_drone_y",
    "perturb_drone_z",
    "perturb_vel_x",
    "perturb_vel_y",
    "perturb_vel_z",
    "perturb_theta",
    "perturb_alpha",
)


def _read_rows(path):
    with open(path, newline="") as f:
        input_rows = list(csv.DictReader(f))
    numeric = set().union(*FEATURE_SETS.values())
    numeric.update(EXTRA_DIAGNOSTICS)
    numeric.update(COMMAND_FEATURES)
    numeric.update(PERTURBATION_FEATURES)
    output = []
    for row in input_rows:
        if row.get("sigma_reached") not in ("True", "1", True):
            continue
        converted = dict(row)
        for key in numeric:
            converted[key] = float(row[key])
        converted["nominal_id"] = int(row["nominal_id"])
        converted["repeat_idx"] = int(row["repeat_idx"])
        converted["capture_success"] = int(row["outcome"] == "sustained_capture")
        output.append(converted)
    return output


def _forest(seed):
    return RandomForestClassifier(
        n_estimators=400,
        max_depth=9,
        min_samples_leaf=4,
        max_features="sqrt",
        random_state=seed,
        n_jobs=-1,
    )


def _wilson_interval(successes, trials, z=1.96):
    if not trials:
        return np.nan, np.nan
    p = successes / trials
    denominator = 1.0 + z ** 2 / trials
    center = (p + z ** 2 / (2.0 * trials)) / denominator
    half_width = z * np.sqrt(
        p * (1.0 - p) / trials + z ** 2 / (4.0 * trials ** 2)
    ) / denominator
    return float(center - half_width), float(center + half_width)


def _top_indices(probability, fraction):
    count = max(1, int(np.ceil(len(probability) * fraction)))
    return np.argsort(-probability, kind="stable")[:count]


def _tail_metrics(y, probability, fraction):
    selected = _top_indices(probability, fraction)
    successes = int(np.sum(y[selected]))
    lower, upper = _wilson_interval(successes, len(selected))
    return {
        "fraction": fraction,
        "selected": len(selected),
        "successes": successes,
        "false_positives": len(selected) - successes,
        "capture_rate": successes / len(selected),
        "wilson_low": lower,
        "wilson_high": upper,
        "score_min": float(np.min(probability[selected])),
    }


def grouped_feature_validation(rows, folds=5, repeats=5, seed=20260924):
    y = np.asarray([row["capture_success"] for row in rows], dtype=int)
    groups = np.asarray([row["nominal_id"] for row in rows], dtype=int)
    matrices = {
        model: np.asarray([
            [row[feature] for feature in features]
            for row in rows
        ], dtype=float)
        for model, features in FEATURE_SETS.items()
    }
    fold_rows = []
    predictions = []
    for repeat in range(repeats):
        splitter = StratifiedGroupKFold(
            n_splits=folds,
            shuffle=True,
            random_state=seed + repeat,
        )
        splits = list(splitter.split(matrices["4D"], y, groups))
        for fold, (train_index, test_index) in enumerate(splits):
            for model_name in MODEL_ORDER:
                x = matrices[model_name]
                model = _forest(seed + 1000 * repeat + fold)
                model.fit(x[train_index], y[train_index])
                probability = model.predict_proba(x[test_index])[:, 1]
                item = {
                    "model": model_name,
                    "repeat": repeat,
                    "fold": fold,
                    "test_trials": len(test_index),
                    "test_nominals": len(np.unique(groups[test_index])),
                    "auc": float(roc_auc_score(y[test_index], probability)),
                    "brier": float(brier_score_loss(y[test_index], probability)),
                }
                for fraction in TAIL_FRACTIONS:
                    tail = _tail_metrics(y[test_index], probability, fraction)
                    suffix = f"top_{int(100 * fraction)}pct"
                    for key in (
                        "selected",
                        "successes",
                        "false_positives",
                        "capture_rate",
                        "wilson_low",
                        "wilson_high",
                        "score_min",
                    ):
                        item[f"{suffix}_{key}"] = tail[key]
                fold_rows.append(item)
                for local_index, row_index in enumerate(test_index):
                    predictions.append({
                        "case_id": rows[row_index]["case_id"],
                        "nominal_id": rows[row_index]["nominal_id"],
                        "repeat_idx": rows[row_index]["repeat_idx"],
                        "sampling_stratum": rows[row_index]["sampling_stratum"],
                        "capture_success": int(y[row_index]),
                        "model": model_name,
                        "cv_repeat": repeat,
                        "cv_fold": fold,
                        "score": float(probability[local_index]),
                    })
    return fold_rows, predictions


def summarize_folds(fold_rows):
    output = []
    metrics = (
        "auc",
        "brier",
        "top_10pct_capture_rate",
        "top_20pct_capture_rate",
        "top_10pct_false_positives",
        "top_20pct_false_positives",
    )
    for model in MODEL_ORDER:
        group = [row for row in fold_rows if row["model"] == model]
        item = {"model": model, "folds": len(group)}
        for metric in metrics:
            values = np.asarray([row[metric] for row in group], dtype=float)
            item[f"{metric}_mean"] = float(np.mean(values))
            item[f"{metric}_std"] = float(np.std(values, ddof=1))
        paired_metrics = (
            "auc",
            "brier",
            "top_10pct_capture_rate",
            "top_20pct_capture_rate",
        )
        if model == "4D":
            for metric in paired_metrics:
                item[f"{metric}_delta_vs_4D_mean"] = 0.0
                item[f"{metric}_delta_vs_4D_std"] = 0.0
                item[f"{metric}_wins_vs_4D"] = 0
                item[f"{metric}_ties_vs_4D"] = len(group)
        else:
            base_lookup = {
                (row["repeat"], row["fold"]): row
                for row in fold_rows if row["model"] == "4D"
            }
            for metric in paired_metrics:
                differences = np.asarray([
                    row[metric]
                    - base_lookup[(row["repeat"], row["fold"])][metric]
                    for row in group
                ])
                favorable = differences < 0.0 if metric == "brier" else differences > 0.0
                item[f"{metric}_delta_vs_4D_mean"] = float(np.mean(differences))
                item[f"{metric}_delta_vs_4D_std"] = float(
                    np.std(differences, ddof=1)
                )
                item[f"{metric}_wins_vs_4D"] = int(np.count_nonzero(favorable))
                item[f"{metric}_ties_vs_4D"] = int(np.count_nonzero(differences == 0.0))
        output.append(item)
    return output


def mean_oof_predictions(predictions):
    grouped = {}
    for row in predictions:
        grouped.setdefault((row["case_id"], row["model"]), []).append(row)
    output = []
    for group in grouped.values():
        item = dict(group[0])
        item.pop("cv_repeat")
        item.pop("cv_fold")
        item["score"] = float(np.mean([row["score"] for row in group]))
        item["prediction_repeats"] = len(group)
        output.append(item)
    return output


def aggregate_nominals(rows, mean_predictions):
    score_lookup = {
        (row["case_id"], row["model"]): row["score"]
        for row in mean_predictions
    }
    grouped = {}
    for row in rows:
        grouped.setdefault(row["nominal_id"], []).append(row)
    output = []
    mean_features = (
        CAPTURE_STATE_FEATURES
        + EXTRA_DIAGNOSTICS
        + COMMAND_FEATURES
        + PERTURBATION_FEATURES
    )
    for nominal_id, group in sorted(grouped.items()):
        successes = sum(row["capture_success"] for row in group)
        if successes == len(group):
            category = "pure_success"
        elif successes == 0:
            category = "pure_failure"
        else:
            category = "mixed"
        item = {
            "nominal_id": nominal_id,
            "sampling_stratum": group[0]["sampling_stratum"],
            "trials": len(group),
            "capture_successes": successes,
            "capture_rate": successes / len(group),
            "category": category,
        }
        for feature in mean_features:
            values = np.asarray([row[feature] for row in group], dtype=float)
            item[feature] = float(np.mean(values))
            item[f"{feature}_std"] = float(np.std(values, ddof=1))
        for model in MODEL_ORDER:
            item[f"score_{model}"] = float(np.mean([
                score_lookup[(row["case_id"], model)] for row in group
            ]))
        output.append(item)
    return output


def global_tail_summary(rows, mean_predictions, nominals):
    prediction_lookup = {
        model: [row for row in mean_predictions if row["model"] == model]
        for model in MODEL_ORDER
    }
    output = []
    for model in MODEL_ORDER:
        trial_group = prediction_lookup[model]
        y = np.asarray([row["capture_success"] for row in trial_group], dtype=int)
        scores = np.asarray([row["score"] for row in trial_group], dtype=float)
        for fraction in TAIL_FRACTIONS:
            tail = _tail_metrics(y, scores, fraction)
            output.append({"model": model, "ranking_unit": "trial", **tail})

        nominal_scores = np.asarray([
            row[f"score_{model}"] for row in nominals
        ], dtype=float)
        for fraction in TAIL_FRACTIONS:
            selected = _top_indices(nominal_scores, fraction)
            selected_nominals = [nominals[index] for index in selected]
            trials = sum(row["trials"] for row in selected_nominals)
            successes = sum(row["capture_successes"] for row in selected_nominals)
            lower, upper = _wilson_interval(successes, trials)
            output.append({
                "model": model,
                "ranking_unit": "nominal",
                "fraction": fraction,
                "selected": len(selected_nominals),
                "successes": successes,
                "false_positives": trials - successes,
                "capture_rate": successes / trials,
                "wilson_low": lower,
                "wilson_high": upper,
                "score_min": float(np.min(nominal_scores[selected])),
            })
    return output


def high_score_false_positive_nominals(mean_predictions, nominals):
    base = [row for row in mean_predictions if row["model"] == "4D"]
    base_scores = np.asarray([row["score"] for row in base])
    selected_10 = set(base[index]["case_id"] for index in _top_indices(base_scores, 0.10))
    selected_20 = set(base[index]["case_id"] for index in _top_indices(base_scores, 0.20))
    score_lookup = {
        (row["case_id"], row["model"]): row["score"]
        for row in mean_predictions
    }
    nominal_lookup = {row["nominal_id"]: row for row in nominals}
    grouped = {}
    for row in base:
        if row["capture_success"]:
            continue
        in_top_10 = row["case_id"] in selected_10
        in_top_20 = row["case_id"] in selected_20
        if not (in_top_10 or in_top_20):
            continue
        group = grouped.setdefault(row["nominal_id"], {
            "nominal_id": row["nominal_id"],
            "category": nominal_lookup[row["nominal_id"]]["category"],
            "capture_rate": nominal_lookup[row["nominal_id"]]["capture_rate"],
            "base_top_10_failures": 0,
            "base_top_20_failures": 0,
            "failure_case_ids": [],
        })
        group["base_top_10_failures"] += int(in_top_10)
        group["base_top_20_failures"] += int(in_top_20)
        group["failure_case_ids"].append(row["case_id"])
    output = []
    for nominal_id, item in grouped.items():
        failure_ids = item.pop("failure_case_ids")
        for model in MODEL_ORDER:
            values = [score_lookup[(case_id, model)] for case_id in failure_ids]
            item[f"mean_failure_score_{model}"] = float(np.mean(values))
        item["failure_case_ids"] = ";".join(failure_ids)
        output.append(item)
    return sorted(
        output,
        key=lambda row: (
            -row["base_top_10_failures"],
            -row["base_top_20_failures"],
            row["nominal_id"],
        ),
    )


def model_tail_false_positive_nominals(mean_predictions, nominals):
    nominal_lookup = {row["nominal_id"]: row for row in nominals}
    output = []
    for model in MODEL_ORDER:
        group = [row for row in mean_predictions if row["model"] == model]
        scores = np.asarray([row["score"] for row in group])
        for fraction in TAIL_FRACTIONS:
            counts = {}
            for index in _top_indices(scores, fraction):
                row = group[index]
                if row["capture_success"]:
                    continue
                counts[row["nominal_id"]] = counts.get(row["nominal_id"], 0) + 1
            for nominal_id, failures in sorted(
                counts.items(), key=lambda item: (-item[1], item[0])
            ):
                nominal = nominal_lookup[nominal_id]
                output.append({
                    "model": model,
                    "tail_fraction": fraction,
                    "nominal_id": nominal_id,
                    "category": nominal["category"],
                    "nominal_capture_rate": nominal["capture_rate"],
                    "selected_failures": failures,
                    "nominal_mean_score": nominal[f"score_{model}"],
                })
    return output


def mixed_nominal_auc_summary(mean_predictions, nominals):
    category_lookup = {row["nominal_id"]: row["category"] for row in nominals}
    grouped = {}
    for row in mean_predictions:
        if category_lookup[row["nominal_id"]] != "mixed":
            continue
        grouped.setdefault((row["nominal_id"], row["model"]), []).append(row)
    per_nominal = []
    for (nominal_id, model), group in grouped.items():
        y = np.asarray([row["capture_success"] for row in group], dtype=int)
        score = np.asarray([row["score"] for row in group], dtype=float)
        per_nominal.append({
            "nominal_id": nominal_id,
            "model": model,
            "capture_rate": float(np.mean(y)),
            "within_nominal_auc": float(roc_auc_score(y, score)),
        })
    summary = []
    for model in MODEL_ORDER:
        values = np.asarray([
            row["within_nominal_auc"]
            for row in per_nominal if row["model"] == model
        ])
        base_lookup = {
            row["nominal_id"]: row["within_nominal_auc"]
            for row in per_nominal if row["model"] == "4D"
        }
        differences = np.asarray([
            row["within_nominal_auc"] - base_lookup[row["nominal_id"]]
            for row in per_nominal if row["model"] == model
        ])
        summary.append({
            "model": model,
            "mixed_nominals": len(values),
            "within_nominal_auc_mean": float(np.mean(values)),
            "within_nominal_auc_median": float(np.median(values)),
            "within_nominal_auc_std": float(np.std(values, ddof=1)),
            "delta_vs_4D_mean": float(np.mean(differences)),
            "wins_vs_4D": int(np.count_nonzero(differences > 0.0)),
            "ties_vs_4D": int(np.count_nonzero(differences == 0.0)),
        })
    return per_nominal, summary


def nominal_87_diagnostic(rows, nominals, distances):
    nominal_index = {
        row["nominal_id"]: index for index, row in enumerate(nominals)
    }
    source_index = nominal_index[87]
    comparison_indices = [source_index]
    for category in ("pure_success", "mixed", "pure_failure"):
        candidates = [
            index for index, row in enumerate(nominals)
            if row["category"] == category and index != source_index
        ]
        comparison_indices.append(min(
            candidates, key=lambda index: distances[source_index, index]
        ))
    grouped_rows = {}
    for row in rows:
        grouped_rows.setdefault(row["nominal_id"], []).append(row)
    output = []
    for index in comparison_indices:
        nominal = nominals[index]
        group = grouped_rows[nominal["nominal_id"]]
        lock_entries = sum(row["lock_ever_entered"] == "True" for row in group)
        escaped_after_entry = sum(
            row["capture_mode"] == "entered_then_escape" for row in group
        )
        item = {
            "nominal_id": nominal["nominal_id"],
            "relationship_to_87": (
                "high_score_failure" if index == source_index
                else f"nearest_{nominal['category']}"
            ),
            "category": nominal["category"],
            "capture_rate": nominal["capture_rate"],
            "distance_from_87_4d_z": float(distances[source_index, index]),
            "lock_entry_rate": lock_entries / len(group),
            "entered_then_escape_rate": escaped_after_entry / len(group),
            "contact_ratio_mean": float(np.mean([
                float(row["contact_ratio_after_hook"]) for row in group
            ])),
            "first_hold_duration_mean": float(np.mean([
                float(row["first_hold_duration"]) for row in group
            ])),
            "force_peak_mean": float(np.mean([
                float(row["force_peak"]) for row in group
            ])),
        }
        for feature in (
            CAPTURE_STATE_FEATURES
            + ("sigma_dbeta", "sigma_an", "sigma_at", "t_sigma")
            + COMMAND_FEATURES
        ):
            item[feature] = nominal[feature]
        for model in MODEL_ORDER:
            item[f"score_{model}"] = nominal[f"score_{model}"]
        output.append(item)
    return output


def pure_success_neighbors(nominals):
    state = np.asarray([
        [row[feature] for feature in CAPTURE_STATE_FEATURES]
        for row in nominals
    ], dtype=float)
    scaled_state = StandardScaler().fit_transform(state)
    diagnostics = np.asarray([
        [row[feature] for feature in EXTRA_DIAGNOSTICS]
        for row in nominals
    ], dtype=float)
    diagnostic_scaler = StandardScaler().fit(diagnostics)
    scaled_diagnostics = diagnostic_scaler.transform(diagnostics)
    commands = np.asarray([
        [row[feature] for feature in COMMAND_FEATURES]
        for row in nominals
    ], dtype=float)
    scaled_commands = StandardScaler().fit_transform(commands)
    distances = np.sqrt(np.sum(
        (scaled_state[:, None, :] - scaled_state[None, :, :]) ** 2,
        axis=2,
    ))
    pure_indices = [
        index for index, row in enumerate(nominals)
        if row["category"] == "pure_success"
    ]
    output = []
    for source_index in pure_indices:
        for target_category in ("mixed", "pure_failure"):
            candidates = [
                index for index, row in enumerate(nominals)
                if row["category"] == target_category
            ]
            target_index = min(candidates, key=lambda index: distances[source_index, index])
            source = nominals[source_index]
            target = nominals[target_index]
            item = {
                "pure_success_nominal_id": source["nominal_id"],
                "pure_success_stratum": source["sampling_stratum"],
                "neighbor_category": target_category,
                "neighbor_nominal_id": target["nominal_id"],
                "neighbor_capture_rate": target["capture_rate"],
                "distance_4d_z": float(distances[source_index, target_index]),
                "distance_command_z": float(np.linalg.norm(
                    scaled_commands[source_index] - scaled_commands[target_index]
                )),
            }
            state_delta = np.abs(
                scaled_state[source_index] - scaled_state[target_index]
            )
            for feature, delta in zip(CAPTURE_STATE_FEATURES, state_delta):
                item[f"abs_delta_z_{feature}"] = float(delta)
                item[f"delta_{feature}"] = float(
                    source[feature] - target[feature]
                )
            diagnostic_delta = np.abs(
                scaled_diagnostics[source_index] - scaled_diagnostics[target_index]
            )
            for feature, delta in zip(EXTRA_DIAGNOSTICS, diagnostic_delta):
                item[f"abs_delta_z_{feature}"] = float(delta)
                item[f"delta_{feature}"] = float(
                    source[feature] - target[feature]
                )
            item["distance_accel_z"] = float(np.linalg.norm([
                item["abs_delta_z_sigma_an"],
                item["abs_delta_z_sigma_at"],
            ]))
            for model in MODEL_ORDER:
                item[f"pure_score_{model}"] = source[f"score_{model}"]
                item[f"neighbor_score_{model}"] = target[f"score_{model}"]
            output.append(item)
    return output, scaled_state, distances, pure_indices


def pure_success_concentration(nominals, distances, pure_indices,
                               permutations=10000, seed=20260925):
    rng = np.random.default_rng(seed)
    pure_set = set(pure_indices)
    neighbor_order = np.argsort(distances, axis=1)[:, 1:]

    def internal_fraction(indices, k):
        selected = set(indices)
        internal = sum(
            neighbor in selected
            for index in indices
            for neighbor in neighbor_order[index, :k]
        )
        return internal / (len(indices) * k)

    def nearest_internal_distance(indices):
        values = []
        for index in indices:
            peers = [peer for peer in indices if peer != index]
            values.append(min(distances[index, peer] for peer in peers))
        return float(np.mean(values))

    observed_distance = nearest_internal_distance(pure_indices)
    observed = {
        k: internal_fraction(pure_indices, k)
        for k in (1, 3, 5)
    }
    random_distance = np.empty(permutations)
    random_internal = {k: np.empty(permutations) for k in observed}
    all_indices = np.arange(len(nominals))
    for permutation in range(permutations):
        selected = rng.choice(all_indices, len(pure_indices), replace=False).tolist()
        random_distance[permutation] = nearest_internal_distance(selected)
        for k in observed:
            random_internal[k][permutation] = internal_fraction(selected, k)
    output = [{
        "metric": "mean_nearest_pure_success_distance_4d_z",
        "observed": observed_distance,
        "null_mean": float(np.mean(random_distance)),
        "null_std": float(np.std(random_distance, ddof=1)),
        "permutation_p": float(
            (1 + np.count_nonzero(random_distance <= observed_distance))
            / (permutations + 1)
        ),
    }]
    for k in observed:
        output.append({
            "metric": f"pure_success_fraction_among_{k}nn",
            "observed": observed[k],
            "null_mean": float(np.mean(random_internal[k])),
            "null_std": float(np.std(random_internal[k], ddof=1)),
            "permutation_p": float(
                (1 + np.count_nonzero(random_internal[k] >= observed[k]))
                / (permutations + 1)
            ),
        })
    nearest_categories = {"pure_success": 0, "mixed": 0, "pure_failure": 0}
    for index in pure_indices:
        nearest_categories[nominals[neighbor_order[index, 0]]["category"]] += 1
    for category, count in nearest_categories.items():
        output.append({
            "metric": f"nearest_neighbor_category_{category}",
            "observed": count,
            "null_mean": np.nan,
            "null_std": np.nan,
            "permutation_p": np.nan,
        })
    return output


def _write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_tail_diagnostic(summary, global_tails, false_positive_nominals):
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8,
        "axes.labelsize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.linewidth": 0.7,
    })
    colors = ("#0072B2", "#E69F00", "#009E73", "#D55E00")
    labels = ("4D", r"4D+$\dot\beta$", "4D+accel.", r"4D+$\dot\beta$+accel.")
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.25), constrained_layout=True)
    x = np.arange(len(MODEL_ORDER))
    width = 0.34
    for offset, fraction, hatch in ((-width / 2, 0.10, ""), (width / 2, 0.20, "//")):
        values = []
        errors = []
        for model in MODEL_ORDER:
            row = next(item for item in summary if item["model"] == model)
            key = f"top_{int(100 * fraction)}pct_capture_rate"
            values.append(row[f"{key}_mean"])
            errors.append(row[f"{key}_std"])
        axes[0].bar(
            x + offset, values, width, yerr=errors, capsize=2,
            color=colors, edgecolor="black", linewidth=0.4, hatch=hatch,
            label=f"top {int(100 * fraction)}%",
        )
    axes[0].axhline(302 / 900, color="#555555", linestyle=":", linewidth=0.8,
                    label="overall")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=25, ha="right")
    axes[0].set_ylim(0.0, 1.05)
    axes[0].set_ylabel("held-out capture rate")
    axes[0].legend(frameon=False, loc="lower left")

    trial_rows = [
        row for row in global_tails
        if row["ranking_unit"] == "trial"
    ]
    for model, label, color in zip(MODEL_ORDER, labels, colors):
        group = [row for row in trial_rows if row["model"] == model]
        axes[1].plot(
            [100 * row["fraction"] for row in group],
            [row["capture_rate"] for row in group],
            marker="o", markersize=3.5, linewidth=0.9,
            color=color, label=label,
        )
    axes[1].set_xticks((10, 20))
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_xlabel("global OOF score tail (%)")
    axes[1].set_ylabel("capture rate")

    top = false_positive_nominals[:10]
    nominal_labels = [str(row["nominal_id"]) for row in reversed(top)]
    top_10 = [row["base_top_10_failures"] for row in reversed(top)]
    top_20_only = [
        row["base_top_20_failures"] - row["base_top_10_failures"]
        for row in reversed(top)
    ]
    y = np.arange(len(top))
    axes[2].barh(y, top_10, color="#D55E00", label="top 10%")
    axes[2].barh(y, top_20_only, left=top_10, color="#E69F00",
                 label="additional top 20%")
    axes[2].set_yticks(y)
    axes[2].set_yticklabels(nominal_labels)
    axes[2].set_xlabel("failed trials selected by 4D")
    axes[2].set_ylabel("nominal ID")
    axes[2].legend(frameon=False)
    for index, ax in enumerate(axes):
        ax.grid(True, color="#D9D9D9", linewidth=0.4, axis="y")
        ax.text(0.02, 0.97, f"({chr(ord('a') + index)})",
                transform=ax.transAxes, va="top")
    png = os.path.join(RESULTS_DIR, f"{OUTPUT_PREFIX}_tail.png")
    pdf = os.path.join(RESULTS_DIR, f"{OUTPUT_PREFIX}_tail.pdf")
    fig.savefig(png, dpi=400, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    return png


def plot_pure_success_diagnostic(nominals, scaled_state, neighbor_rows):
    categories = {
        "pure_failure": ("^", "#D55E00", "pure failure"),
        "mixed": ("s", "#E69F00", "mixed"),
        "pure_success": ("o", "#0072B2", "pure success"),
    }
    embedding = PCA(n_components=2).fit_transform(scaled_state)
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.25), constrained_layout=True)
    for category, (marker, color, label) in categories.items():
        indices = [
            index for index, row in enumerate(nominals)
            if row["category"] == category
        ]
        axes[0].scatter(
            embedding[indices, 0], embedding[indices, 1], marker=marker,
            c=color, s=26 if category == "pure_success" else 18,
            edgecolors="black", linewidths=0.35, alpha=0.85, label=label,
        )
    index_87 = next(
        index for index, row in enumerate(nominals) if row["nominal_id"] == 87
    )
    axes[0].scatter(
        embedding[index_87, 0], embedding[index_87, 1], marker="x",
        c="black", s=55, linewidths=1.2, zorder=5,
    )
    axes[0].annotate(
        "87", embedding[index_87], xytext=(4, 3), textcoords="offset points",
        fontsize=7,
    )
    axes[0].set_xlabel("4D PCA coordinate 1")
    axes[0].set_ylabel("4D PCA coordinate 2")
    axes[0].legend(frameon=False)

    mixed_pairs = [row for row in neighbor_rows if row["neighbor_category"] == "mixed"]
    failure_pairs = [
        row for row in neighbor_rows if row["neighbor_category"] == "pure_failure"
    ]
    for group, marker, color, label in (
        (mixed_pairs, "s", "#E69F00", "nearest mixed"),
        (failure_pairs, "^", "#D55E00", "nearest pure failure"),
    ):
        axes[1].scatter(
            [row["distance_4d_z"] for row in group],
            [row["abs_delta_z_sigma_dbeta"] for row in group],
            marker=marker, c=color, s=22, edgecolors="black", linewidths=0.3,
            label=label,
        )
        axes[2].scatter(
            [row["distance_4d_z"] for row in group],
            [row["distance_accel_z"] for row in group],
            marker=marker, c=color, s=22, edgecolors="black", linewidths=0.3,
            label=label,
        )
    axes[1].set_xlabel("nearest contrast distance in 4D")
    axes[1].set_ylabel(r"$|\Delta\dot\beta_\Sigma|$ (standardized)")
    axes[1].legend(frameon=False)
    axes[2].set_xlabel("nearest contrast distance in 4D")
    axes[2].set_ylabel(r"$\|(\Delta a_n,\Delta a_t)\|$ (standardized)")
    for index, ax in enumerate(axes):
        ax.grid(True, color="#D9D9D9", linewidth=0.4)
        ax.text(0.02, 0.97, f"({chr(ord('a') + index)})",
                transform=ax.transAxes, va="top")
    png = os.path.join(RESULTS_DIR, f"{OUTPUT_PREFIX}_pure_success.png")
    pdf = os.path.join(RESULTS_DIR, f"{OUTPUT_PREFIX}_pure_success.pdf")
    fig.savefig(png, dpi=400, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    return png


def _format_mean_std(row, metric):
    return f"{row[metric + '_mean']:.3f} +/- {row[metric + '_std']:.3f}"


def write_report(rows, summary, global_tails, nominals, neighbor_rows,
                 concentration, false_positive_nominals,
                 model_false_positives, mixed_auc_summary, nominal_87_rows):
    report_path = os.path.join(RESULTS_DIR, f"{OUTPUT_PREFIX}_report.md")
    base = next(row for row in summary if row["model"] == "4D")
    accel = next(row for row in summary if row["model"] == "4D+accel")
    full = next(row for row in summary if row["model"] == "4D+dbeta+accel")
    pure = [row for row in nominals if row["category"] == "pure_success"]
    pure_scores = np.asarray([row["score_4D"] for row in pure])
    strata = {
        name: sum(row["sampling_stratum"] == name for row in pure)
        for name in ("low", "boundary", "high")
    }
    individual_low, individual_high = _wilson_interval(10, 10)
    lines = [
        "# Phase 2B zero-cost high-score failure diagnostic",
        "",
        "## Question",
        "",
        "Why do states assigned a high 4D capture score still fail, and do the 17 pure-success nominal conditions identify a stable favorable region? No new simulation was run for this analysis.",
        "",
        "## Group-held-out feature comparison",
        "",
        "All results use the same five-fold nominal-group-held-out splits repeated five times. The top-tail metrics are computed only inside each held-out fold.",
        "",
        "| Descriptor | ROC AUC | Brier | Top-10% capture rate | Top-20% capture rate |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in summary:
        lines.append(
            f"| {row['model']} | {_format_mean_std(row, 'auc')} | "
            f"{_format_mean_std(row, 'brier')} | "
            f"{_format_mean_std(row, 'top_10pct_capture_rate')} | "
            f"{_format_mean_std(row, 'top_20pct_capture_rate')} |"
        )
    lines.extend([
        "",
        "### Paired change relative to 4D",
        "",
        "| Descriptor | Delta AUC (wins/25) | Delta top-10% (wins/25) | Delta top-20% (wins/25) |",
        "|---|---:|---:|---:|",
    ])
    for row in summary[1:]:
        lines.append(
            f"| {row['model']} | {row['auc_delta_vs_4D_mean']:+.3f} "
            f"({row['auc_wins_vs_4D']}/25) | "
            f"{row['top_10pct_capture_rate_delta_vs_4D_mean']:+.3f} "
            f"({row['top_10pct_capture_rate_wins_vs_4D']}/25) | "
            f"{row['top_20pct_capture_rate_delta_vs_4D_mean']:+.3f} "
            f"({row['top_20pct_capture_rate_wins_vs_4D']}/25) |"
        )
    lines.extend([
        "",
        "### Global repeated-OOF ranking",
        "",
        "| Descriptor | Ranking unit | Tail | Selected | Capture rate | 95% Wilson CI |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for row in global_tails:
        lines.append(
            f"| {row['model']} | {row['ranking_unit']} | {100 * row['fraction']:.0f}% | "
            f"{row['selected']} | {row['capture_rate']:.3f} | "
            f"[{row['wilson_low']:.3f}, {row['wilson_high']:.3f}] |"
        )
    dominant = false_positive_nominals[0]
    model_87_failures = {
        row["model"]: row["selected_failures"]
        for row in model_false_positives
        if row["tail_fraction"] == 0.10 and row["nominal_id"] == 87
    }
    lines.extend([
        "",
        "## High-score false positives",
        "",
        f"The largest 4D false-positive concentration is nominal {dominant['nominal_id']} ({dominant['category']}, observed capture rate {dominant['capture_rate']:.1f}), contributing {dominant['base_top_10_failures']} failed top-10% trials and {dominant['base_top_20_failures']} failed top-20% trials.",
        "",
        "Nominal 87 remains in the global top 10% under every descriptor: "
        + ", ".join(
            f"{model} selects {model_87_failures.get(model, 0)}/10 failures"
            for model in MODEL_ORDER
        )
        + ".",
        "",
        "### Nominal 87 local comparison",
        "",
        "| Nominal | Relationship | Capture rate | 4D distance | 4D score | +accel score | Lock entry | Entered then escaped |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in nominal_87_rows:
        lines.append(
            f"| {row['nominal_id']} | {row['relationship_to_87']} | "
            f"{row['capture_rate']:.3f} | {row['distance_from_87_4d_z']:.3f} | "
            f"{row['score_4D']:.3f} | {row['score_4D+accel']:.3f} | "
            f"{row['lock_entry_rate']:.3f} | {row['entered_then_escape_rate']:.3f} |"
        )
    n87 = nominal_87_rows[0]
    lines.extend([
        "",
        f"Nominal 87 enters the geometric lock region in {n87['lock_entry_rate']:.0%} of trials but escapes after entry in {n87['entered_then_escape_rate']:.0%}. Its mean contact occupancy is {n87['contact_ratio_mean']:.3f}. This dominant false positive is a retention failure after successful entry, not a no-contact or simple geometric miss.",
        "",
        "## Within-nominal perturbation discrimination",
        "",
        "The following AUC is computed separately inside each of the 29 mixed nominal conditions and then averaged. It tests success-versus-failure ranking while the nominal command is fixed.",
        "",
        "| Descriptor | Mean AUC | Median AUC | Delta vs. 4D | Wins / ties / losses |",
        "|---|---:|---:|---:|---:|",
    ])
    for row in mixed_auc_summary:
        losses = row["mixed_nominals"] - row["wins_vs_4D"] - row["ties_vs_4D"]
        lines.append(
            f"| {row['model']} | {row['within_nominal_auc_mean']:.3f} | "
            f"{row['within_nominal_auc_median']:.3f} | "
            f"{row['delta_vs_4D_mean']:+.3f} | "
            f"{row['wins_vs_4D']} / {row['ties_vs_4D']} / {losses} |"
        )
    lines.extend([
        "",
        "## Pure-success nominal conditions",
        "",
        f"- Count: {len(pure)} ({strata['low']} low, {strata['boundary']} boundary, {strata['high']} high design strata).",
        f"- Their 4D OOF nominal scores range from {np.min(pure_scores):.3f} to {np.max(pure_scores):.3f}, with median {np.median(pure_scores):.3f}.",
        f"- Each condition has 10/10 observed captures, but its individual 95% Wilson interval is only [{individual_low:.3f}, {individual_high:.3f}].",
        "",
        "### 4D neighborhood concentration",
        "",
        "| Metric | Observed | Random-subset mean | Permutation p |",
        "|---|---:|---:|---:|",
    ])
    for row in concentration:
        if not np.isfinite(row["permutation_p"]):
            continue
        lines.append(
            f"| {row['metric']} | {row['observed']:.3f} | "
            f"{row['null_mean']:.3f} | {row['permutation_p']:.4f} |"
        )
    category_counts = {
        row["metric"].replace("nearest_neighbor_category_", ""): int(row["observed"])
        for row in concentration
        if row["metric"].startswith("nearest_neighbor_category_")
    }
    mixed_pairs = [row for row in neighbor_rows if row["neighbor_category"] == "mixed"]
    failure_pairs = [row for row in neighbor_rows if row["neighbor_category"] == "pure_failure"]
    lines.extend([
        "",
        f"Nearest 4D neighbors of the 17 pure-success conditions are: {category_counts['pure_success']} pure-success, {category_counts['mixed']} mixed, and {category_counts['pure_failure']} pure-failure.",
        "",
        "### Nearest contrasting conditions",
        "",
        f"- Median standardized 4D distance to nearest mixed condition: {np.median([row['distance_4d_z'] for row in mixed_pairs]):.3f}.",
        f"- Median standardized 4D distance to nearest pure-failure condition: {np.median([row['distance_4d_z'] for row in failure_pairs]):.3f}.",
        f"- Median standardized |Delta dbeta| for nearest mixed/pure-failure pairs: {np.median([row['abs_delta_z_sigma_dbeta'] for row in mixed_pairs]):.3f} / {np.median([row['abs_delta_z_sigma_dbeta'] for row in failure_pairs]):.3f}.",
        f"- Median standardized acceleration distance for nearest mixed/pure-failure pairs: {np.median([row['distance_accel_z'] for row in mixed_pairs]):.3f} / {np.median([row['distance_accel_z'] for row in failure_pairs]):.3f}.",
        "",
        "## Interpretation",
        "",
        f"Actual section acceleration is a reproducible missing-state signal in this dataset: 4D+accel raises mean held-out top-10% precision by {accel['top_10pct_capture_rate_delta_vs_4D_mean']:.3f} and top-20% precision by {accel['top_20pct_capture_rate_delta_vs_4D_mean']:.3f}. The top-20% gain occurs in {accel['top_20pct_capture_rate_wins_vs_4D']}/25 paired folds.",
        "",
        f"Adding rod angular rate on top of acceleration changes AUC by {full['auc_mean'] - accel['auc_mean']:+.3f}, top-10% precision by {full['top_10pct_capture_rate_mean'] - accel['top_10pct_capture_rate_mean']:+.3f}, and top-20% precision by {full['top_20pct_capture_rate_mean'] - accel['top_20pct_capture_rate_mean']:+.3f}. This does not support retaining dot beta after acceleration.",
        "",
        "Acceleration explains many, but not all, high-score failures. The dominant nominal 87 remains highly ranked even in the expanded models, while all ten trials enter and then leave the lock region. A high RF score therefore fails for two related reasons: 4D omits useful instantaneous dynamics, and sparse nonlinear sampling smooths over local retention-failure islands. This is local overlap and post-entry sensitivity, not merely a global calibration offset.",
        "",
        f"Even the strongest expanded descriptor has mean within-mixed-nominal AUC {mixed_auc_summary[-1]['within_nominal_auc_mean']:.3f}. Most of its benefit is therefore between nominal operating conditions; it still weakly predicts which perturbation succeeds within a fixed mixed condition.",
        "",
        "The current Phase 2B checkpoint stores section snapshots, commands, perturbations, and outcomes but not full pre-contact state histories. Consequently this analysis cannot rule out unrecorded path dependence or sensitivity accumulated between the section, first contact, and final retention.",
        "",
        "The actual acceleration is an unsmoothed finite-difference quantity at the section and spans a wide range in this dataset. Its predictive gain is group-held-out, but its numerical robustness and experimental observability must be checked before promoting the provisional 6D score to a final descriptor.",
        "",
        "## Decision",
        "",
        "Retain 4D as the compact geometric/configuration descriptor used for interpretation, but do not freeze it as the final reliability-model input. For the next acquisition study, use 4D+(a_n,a_t) as a provisional six-dimensional score because its top-tail gain transfers across held-out nominal groups. Keep dot beta diagnostic-only. The score is still not a probability and must not enter the planner as a reliability constraint. Targeted discovery must explicitly sample around nominal 87-like retention failures and the pure-success neighborhoods before a locked confirmation experiment.",
        "",
    ])
    with open(report_path, "w") as f:
        f.write("\n".join(lines))
    return report_path


def run_analysis(input_path=DEFAULT_INPUT, folds=5, repeats=5,
                 seed=20260924, permutations=10000):
    rows = _read_rows(input_path)
    fold_rows, predictions = grouped_feature_validation(
        rows, folds=folds, repeats=repeats, seed=seed
    )
    summary = summarize_folds(fold_rows)
    mean_predictions = mean_oof_predictions(predictions)
    nominals = aggregate_nominals(rows, mean_predictions)
    global_tails = global_tail_summary(rows, mean_predictions, nominals)
    false_positive_nominals = high_score_false_positive_nominals(
        mean_predictions, nominals
    )
    model_false_positives = model_tail_false_positive_nominals(
        mean_predictions, nominals
    )
    mixed_nominal_aucs, mixed_auc_summary = mixed_nominal_auc_summary(
        mean_predictions, nominals
    )
    neighbor_rows, scaled_state, distances, pure_indices = pure_success_neighbors(
        nominals
    )
    nominal_87_rows = nominal_87_diagnostic(rows, nominals, distances)
    concentration = pure_success_concentration(
        nominals, distances, pure_indices,
        permutations=permutations, seed=seed + 1,
    )

    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    outputs = {
        "folds": fold_rows,
        "summary": summary,
        "oof_predictions": mean_predictions,
        "global_tails": global_tails,
        "nominals": nominals,
        "false_positive_nominals": false_positive_nominals,
        "model_tail_false_positive_nominals": model_false_positives,
        "mixed_nominal_aucs": mixed_nominal_aucs,
        "mixed_nominal_auc_summary": mixed_auc_summary,
        "nominal_87": nominal_87_rows,
        "pure_success_neighbors": neighbor_rows,
        "pure_success_concentration": concentration,
    }
    for suffix, output_rows in outputs.items():
        _write_csv(
            os.path.join(DATA_DIR, f"{OUTPUT_PREFIX}_{suffix}.csv"),
            output_rows,
        )
    plot_tail_diagnostic(summary, global_tails, false_positive_nominals)
    plot_pure_success_diagnostic(nominals, scaled_state, neighbor_rows)
    report_path = write_report(
        rows, summary, global_tails, nominals, neighbor_rows,
        concentration, false_positive_nominals, model_false_positives,
        mixed_auc_summary, nominal_87_rows,
    )

    print(f"trials={len(rows)}, nominals={len(nominals)}, pure_success={len(pure_indices)}")
    for row in summary:
        print(
            "{}: AUC={:.3f}+/-{:.3f}, top10={:.3f}+/-{:.3f}, "
            "top20={:.3f}+/-{:.3f}".format(
                row["model"], row["auc_mean"], row["auc_std"],
                row["top_10pct_capture_rate_mean"],
                row["top_10pct_capture_rate_std"],
                row["top_20pct_capture_rate_mean"],
                row["top_20pct_capture_rate_std"],
            )
        )
    print(f"Saved report to: {report_path}")
    return summary, global_tails, concentration


def main():
    parser = argparse.ArgumentParser(
        description="Diagnose Phase-2B high-score failures without new simulation"
    )
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--cv-repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260924)
    parser.add_argument("--permutations", type=int, default=10000)
    args = parser.parse_args()
    run_analysis(
        input_path=args.input,
        folds=args.folds,
        repeats=args.cv_repeats,
        seed=args.seed,
        permutations=args.permutations,
    )
    plt.close("all")


if __name__ == "__main__":
    main()
