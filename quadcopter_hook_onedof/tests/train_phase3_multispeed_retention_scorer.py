import argparse
import csv
import os
import pickle

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from quadcopter_hook_onedof.planning.retention_selector import (
    PortableRetentionScorer,
    RETENTION_STATE_FEATURES,
)
from quadcopter_hook_onedof.planning.retention_multispeed import (
    APPROACH_SPEEDS,
    DP_Z_LEVELS,
    PITCH_LEVELS_DEG,
    YAW_LEVELS_DEG,
)
TESTS_DIR = os.path.dirname(__file__)
PHASE2_DATA_DIR = os.path.join(TESTS_DIR, "data")
PHASE2_RESULTS_DIR = os.path.join(TESTS_DIR, "results")
OLD_ROWS_PATH = os.path.join(PHASE2_DATA_DIR, "phase2b_event_replay_rows.csv")
TRAINING_ROWS_PATH = os.path.join(
    PHASE2_DATA_DIR, "phase3_multispeed_training_rows.csv"
)
SCORER_ROWS_PATH = os.path.join(
    PHASE2_DATA_DIR, "phase3_multispeed_scorer_rows.csv"
)
MODEL_PATH = os.path.join(
    PHASE2_DATA_DIR, "simu_phase3_multispeed_retention_scorer.pickle"
)
REPORT_PATH = os.path.join(
    PHASE2_RESULTS_DIR, "phase3_multispeed_retention_scorer_report.md"
)
MODEL_SEED = 20261009
ROLLOUT_MARGIN_S = 0.04
ROLLOUT_RESOLUTION_S = 0.01
FOREST_PARAMETERS = {
    "n_estimators": 400,
    "max_depth": 9,
    "min_samples_leaf": 4,
    "max_features": "sqrt",
}


def _read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _write_feature_csv(rows, path):
    keys = sorted({key for row in rows for key in row})
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _prepare_rows(old_path=OLD_ROWS_PATH, new_path=TRAINING_ROWS_PATH):
    rows = []
    for row in _read_csv(old_path):
        item = {
            "data_source": "phase2b_old",
            "group_id": f"old_{int(row['nominal_id']):03d}",
            "task_approach_speed": np.nan,
            "event_outcome": row["event_outcome"],
            "entry_time_from_first_contact": float(
                row["entry_time_from_first_contact"]
            ),
            "dp_z_cmd": float(row["dp_z_cmd"]),
            "pitch_cmd_deg": np.nan,
            "yaw_cmd_deg": np.nan,
        }
        item.update({key: float(row[key]) for key in RETENTION_STATE_FEATURES})
        rows.append(item)
    for row in _read_csv(new_path):
        item = {
            "data_source": "multispeed_new",
            "group_id": f"ms_{int(row['training_nominal_id']):03d}",
            "task_approach_speed": float(row["task_approach_speed"]),
            "event_outcome": row["event_outcome"],
            "entry_time_from_first_contact": float(
                row["entry_time_from_first_contact"]
            ),
            "dp_z_cmd": float(row["dp_z_cmd"]),
            "pitch_cmd_deg": float(row["pitch_cmd_deg"]),
            "yaw_cmd_deg": float(row["yaw_cmd_deg"]),
        }
        item.update({key: float(row[key]) for key in RETENTION_STATE_FEATURES})
        rows.append(item)
    for row in rows:
        row["engaged"] = row["event_outcome"] in ("E", "S")
        row["retained"] = row["event_outcome"] == "S"
    return rows


def _new_forest(seed, oob=False):
    return RandomForestClassifier(
        **FOREST_PARAMETERS,
        random_state=int(seed),
        n_jobs=-1,
        oob_score=bool(oob),
    )


def _matrix(engaged):
    matrix = np.asarray([
        [row[key] for key in RETENTION_STATE_FEATURES] for row in engaged
    ])
    target = np.asarray([row["retained"] for row in engaged], dtype=int)
    groups = np.asarray([row["group_id"] for row in engaged])
    if not np.isfinite(matrix).all():
        raise RuntimeError("Non-finite entry state in engaged training rows")
    return matrix, target, groups


def _grouped_validation(matrix, target, groups, seed):
    splitter = StratifiedGroupKFold(
        n_splits=5, shuffle=True, random_state=int(seed)
    )
    prediction = np.full(len(target), np.nan)
    fold_rows = []
    for fold, (train, test) in enumerate(
        splitter.split(matrix, target, groups), start=1
    ):
        model = _new_forest(seed + fold)
        model.fit(matrix[train], target[train])
        score = model.predict_proba(matrix[test])[:, 1]
        prediction[test] = score
        fold_rows.append({
            "fold": fold,
            "auc": (
                float(roc_auc_score(target[test], score))
                if len(np.unique(target[test])) == 2 else np.nan
            ),
            "brier": float(brier_score_loss(target[test], score)),
            "test_trials": len(test),
            "test_groups": len(np.unique(groups[test])),
        })
    mixed_auc = []
    for group in np.unique(groups):
        mask = groups == group
        if len(np.unique(target[mask])) == 2:
            mixed_auc.append(float(roc_auc_score(target[mask], prediction[mask])))
    return prediction, fold_rows, mixed_auc


def _leave_speed_out(rows, seed):
    diagnostics = []
    engaged = [row for row in rows if row["engaged"]]
    for index, speed in enumerate(APPROACH_SPEEDS):
        test_rows = [
            row for row in engaged
            if row["data_source"] == "multispeed_new"
            and np.isclose(row["task_approach_speed"], speed)
        ]
        train_rows = [
            row for row in engaged
            if not (
                row["data_source"] == "multispeed_new"
                and np.isclose(row["task_approach_speed"], speed)
            )
        ]
        train_x, train_y, _ = _matrix(train_rows)
        test_x, test_y, _ = _matrix(test_rows)
        model = _new_forest(seed + 100 + index)
        model.fit(train_x, train_y)
        score = model.predict_proba(test_x)[:, 1]
        diagnostics.append({
            "speed": float(speed),
            "trials": len(test_rows),
            "retained": int(np.sum(test_y)),
            "escaped": int(np.sum(test_y == 0)),
            "auc": (
                float(roc_auc_score(test_y, score))
                if len(np.unique(test_y)) == 2 else np.nan
            ),
            "brier": float(brier_score_loss(test_y, score)),
        })
    return diagnostics


def train_multispeed_scorer(old_path=OLD_ROWS_PATH,
                            new_path=TRAINING_ROWS_PATH,
                            output_path=MODEL_PATH,
                            seed=MODEL_SEED):
    rows = _prepare_rows(old_path, new_path)
    engaged = [row for row in rows if row["engaged"]]
    matrix, target, groups = _matrix(engaged)
    prediction, folds, mixed_auc = _grouped_validation(
        matrix, target, groups, seed
    )
    speed_diagnostics = _leave_speed_out(rows, seed)

    forest = _new_forest(seed, oob=True)
    forest.fit(matrix, target)
    oob_score = np.asarray(forest.oob_decision_function_[:, 1], dtype=float)
    delays = np.asarray([
        row["entry_time_from_first_contact"] for row in engaged
    ])
    delay_quantiles = {
        f"q{quantile}": float(np.percentile(delays, quantile))
        for quantile in (50, 90, 95, 99, 100)
    }
    rollout_horizon = float(
        np.ceil(
            (delay_quantiles["q95"] + ROLLOUT_MARGIN_S)
            / ROLLOUT_RESOLUTION_S
        ) * ROLLOUT_RESOLUTION_S
    )
    fold_auc = np.asarray([row["auc"] for row in folds], dtype=float)
    fold_brier = np.asarray([row["brier"] for row in folds], dtype=float)
    metadata = {
        "name": "phase3_multispeed_lock_entry_retention_score",
        "score_symbol": "s_R(x_G)",
        "score_is_calibrated_probability": False,
        "state_features": RETENTION_STATE_FEATURES,
        "model_seed": int(seed),
        "forest_parameters": dict(FOREST_PARAMETERS),
        "training_trials_total": len(rows),
        "training_trials_engaged": len(engaged),
        "escaped_trials": int(np.sum(target == 0)),
        "retained_trials": int(np.sum(target == 1)),
        "old_trials": sum(row["data_source"] == "phase2b_old" for row in rows),
        "new_trials": sum(row["data_source"] == "multispeed_new" for row in rows),
        "grouped_auc_mean": float(np.nanmean(fold_auc)),
        "grouped_auc_std": float(np.nanstd(fold_auc, ddof=1)),
        "grouped_brier_mean": float(np.mean(fold_brier)),
        "grouped_brier_std": float(np.std(fold_brier, ddof=1)),
        "within_mixed_auc_mean": float(np.mean(mixed_auc)),
        "within_mixed_auc_median": float(np.median(mixed_auc)),
        "mixed_nominal_count": len(mixed_auc),
        "oob_auc": float(roc_auc_score(target, oob_score)),
        "oob_brier": float(brier_score_loss(target, oob_score)),
        "feature_importances": dict(zip(
            RETENTION_STATE_FEATURES,
            (float(value) for value in forest.feature_importances_),
        )),
        "entry_delay_quantiles_s": delay_quantiles,
        "rollout_margin_s": ROLLOUT_MARGIN_S,
        "rollout_horizon_after_contact_s": rollout_horizon,
        "rollout_horizon_coverage": float(np.mean(delays <= rollout_horizon)),
        "candidate_protocol": {
            "approach_speeds": APPROACH_SPEEDS,
            "dp_z_levels": DP_Z_LEVELS,
            "pitch_levels_deg": PITCH_LEVELS_DEG,
            "yaw_levels_deg": YAW_LEVELS_DEG,
            "speed_preserving": True,
            "feasibility_interval": "pre_contact",
        },
        "fold_metrics": folds,
        "leave_one_speed_out": speed_diagnostics,
    }
    scorer = PortableRetentionScorer.from_sklearn(forest, metadata=metadata)
    sklearn_score = forest.predict_proba(matrix)[:, 1]
    portable_score = scorer.score_states(matrix)
    export_error = float(np.max(np.abs(sklearn_score - portable_score)))
    if export_error > 1e-12:
        raise RuntimeError(f"Portable export mismatch: {export_error:.3e}")
    metadata["portable_export_max_error"] = export_error
    scorer.metadata.update(metadata)

    _write_feature_csv(rows, SCORER_ROWS_PATH)
    with open(output_path, "wb") as f:
        pickle.dump({"scorer": scorer, "metadata": metadata}, f)
    return metadata


def write_report(metadata, path=REPORT_PATH):
    quantiles = metadata["entry_delay_quantiles_s"]
    lines = [
        "# Frozen multispeed retention scorer",
        "",
        "- Descriptor remains `x_G = [v_n,G, v_t,G, beta_G, dbeta_G]`.",
        "- Output remains an uncalibrated ranking score `s_R(x_G)`.",
        f"- Combined trials: {metadata['training_trials_total']} "
        f"({metadata['old_trials']} old + {metadata['new_trials']} multispeed).",
        f"- Engaged trials: {metadata['training_trials_engaged']} "
        f"({metadata['retained_trials']} retained, "
        f"{metadata['escaped_trials']} escaped).",
        f"- Grouped CV AUC: {metadata['grouped_auc_mean']:.3f} +/- "
        f"{metadata['grouped_auc_std']:.3f}.",
        f"- Grouped CV Brier: {metadata['grouped_brier_mean']:.3f} +/- "
        f"{metadata['grouped_brier_std']:.3f}.",
        f"- Mean within-mixed-nominal AUC: "
        f"{metadata['within_mixed_auc_mean']:.3f} over "
        f"{metadata['mixed_nominal_count']} groups.",
        f"- OOB AUC/Brier: {metadata['oob_auc']:.3f}/"
        f"{metadata['oob_brier']:.3f}.",
        f"- Portable-export maximum error: "
        f"{metadata['portable_export_max_error']:.2e}.",
        "",
        "## Leave-one-speed-out diagnostics",
        "",
    ]
    for row in metadata["leave_one_speed_out"]:
        lines.append(
            f"- {row['speed']:.2f} m/s: n={row['trials']}, "
            f"E/S={row['escaped']}/{row['retained']}, "
            f"AUC={row['auc']:.3f}, Brier={row['brier']:.3f}."
        )
    lines.extend([
        "",
        "## Frozen rollout",
        "",
        f"- Entry-delay Q90/Q95/Q99: {quantiles['q90']:.4f}/"
        f"{quantiles['q95']:.4f}/{quantiles['q99']:.4f} s.",
        f"- Frozen horizon after first contact: "
        f"{metadata['rollout_horizon_after_contact_s']:.2f} s.",
        f"- Historical coverage: "
        f"{100.0 * metadata['rollout_horizon_coverage']:.2f}%.",
        "",
        "## Feature importance (diagnostic only)",
        "",
    ])
    for feature in RETENTION_STATE_FEATURES:
        lines.append(
            f"- `{feature}`: {metadata['feature_importances'][feature]:.3f}"
        )
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Freeze the combined multispeed retention scorer"
    )
    parser.add_argument("--old", default=OLD_ROWS_PATH)
    parser.add_argument("--new", default=TRAINING_ROWS_PATH)
    parser.add_argument("--output", default=MODEL_PATH)
    parser.add_argument("--seed", type=int, default=MODEL_SEED)
    args = parser.parse_args()
    metadata = train_multispeed_scorer(
        args.old, args.new, args.output, args.seed
    )
    write_report(metadata)
    print(f"Saved scorer to: {args.output}")
    print(f"Saved report to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
