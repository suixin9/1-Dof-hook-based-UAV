import argparse
import csv
import os
import pickle

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score

from quadcopter_hook_onedof.planning.retention_selector import (
    PortableRetentionScorer,
    RETENTION_STATE_FEATURES,
)


TESTS_DIR = os.path.dirname(__file__)
DATA_DIR = os.path.join(TESTS_DIR, "data")
RESULTS_DIR = os.path.join(TESTS_DIR, "results")
DEFAULT_INPUT = os.path.join(DATA_DIR, "phase2b_event_replay_rows.csv")
MODEL_PATH = os.path.join(DATA_DIR, "simu_phase3_retention_scorer.pickle")
REPORT_PATH = os.path.join(RESULTS_DIR, "phase3_retention_scorer_report.md")
PHASE2B_SUMMARY_PATH = os.path.join(
    RESULTS_DIR, "phase2b_event_replay_model_summary.csv"
)
MODEL_SEED = 20260928
ROLLOUT_MARGIN_S = 0.04
ROLLOUT_RESOLUTION_S = 0.01


def _read_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _phase2b_grouped_metrics(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    row = next(
        item for item in rows
        if item["task"] == "retention" and item["model"] == "Entry 4D"
    )
    return {
        "grouped_auc_mean": float(row["auc_mean"]),
        "grouped_auc_std": float(row["auc_std"]),
        "grouped_brier_mean": float(row["brier_mean"]),
        "grouped_brier_std": float(row["brier_std"]),
        "within_mixed_auc_mean": float(row["mixed_nominal_auc"]),
        "within_mixed_auc_median": float(row["mixed_nominal_auc_median"]),
        "valid_auc_folds": int(row["valid_auc_folds"]),
    }


def train_retention_scorer(input_path=DEFAULT_INPUT, output_path=MODEL_PATH,
                           seed=MODEL_SEED):
    rows = _read_rows(input_path)
    engaged = [row for row in rows if row["event_outcome"] in ("E", "S")]
    matrix = np.asarray([
        [float(row[feature]) for feature in RETENTION_STATE_FEATURES]
        for row in engaged
    ], dtype=float)
    target = np.asarray([row["event_outcome"] == "S" for row in engaged], dtype=int)
    if len(engaged) != 857 or not np.isfinite(matrix).all():
        raise RuntimeError(
            f"Expected 857 finite engagement rows, got {len(engaged)}"
        )

    forest = RandomForestClassifier(
        n_estimators=400,
        max_depth=9,
        min_samples_leaf=4,
        max_features="sqrt",
        random_state=seed,
        n_jobs=-1,
        oob_score=True,
    )
    forest.fit(matrix, target)

    delays = np.asarray([
        float(row["entry_time_from_first_contact"]) for row in engaged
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
    command_features = ("dp_z_cmd", "vn_cmd", "vt_cmd")
    command_lower = np.asarray([
        min(float(row[feature]) for row in rows) for feature in command_features
    ])
    command_upper = np.asarray([
        max(float(row[feature]) for row in rows) for feature in command_features
    ])
    grouped_metrics = _phase2b_grouped_metrics(PHASE2B_SUMMARY_PATH)
    oob_score = np.asarray(forest.oob_decision_function_[:, 1], dtype=float)
    metadata = {
        "name": "phase3_lock_entry_retention_score",
        "score_symbol": "s_R(x_G)",
        "score_is_calibrated_probability": False,
        "state_features": RETENTION_STATE_FEATURES,
        "training_trials": len(engaged),
        "escaped_trials": int(np.sum(target == 0)),
        "retained_trials": int(np.sum(target == 1)),
        "model_seed": int(seed),
        "forest_parameters": {
            "n_estimators": 400,
            "max_depth": 9,
            "min_samples_leaf": 4,
            "max_features": "sqrt",
        },
        "feature_importances": dict(zip(
            RETENTION_STATE_FEATURES,
            (float(value) for value in forest.feature_importances_),
        )),
        "oob_auc": float(roc_auc_score(target, oob_score)),
        "oob_brier": float(brier_score_loss(target, oob_score)),
        "entry_delay_quantiles_s": delay_quantiles,
        "rollout_margin_s": ROLLOUT_MARGIN_S,
        "rollout_horizon_after_contact_s": rollout_horizon,
        "rollout_horizon_coverage": float(np.mean(delays <= rollout_horizon)),
        "command_features": command_features,
        "command_lower": command_lower,
        "command_upper": command_upper,
        **grouped_metrics,
    }
    scorer = PortableRetentionScorer.from_sklearn(forest, metadata=metadata)
    sklearn_score = forest.predict_proba(matrix)[:, 1]
    portable_score = scorer.score_states(matrix)
    max_export_error = float(np.max(np.abs(sklearn_score - portable_score)))
    if max_export_error > 1e-12:
        raise RuntimeError(
            f"Portable scorer export mismatch: {max_export_error:.3e}"
        )
    metadata["portable_export_max_error"] = max_export_error
    scorer.metadata.update(metadata)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "wb") as f:
        pickle.dump({"scorer": scorer, "metadata": metadata}, f)
    return scorer, metadata


def write_report(metadata, path=REPORT_PATH):
    quantiles = metadata["entry_delay_quantiles_s"]
    importance = metadata["feature_importances"]
    lines = [
        "# Frozen Phase-3 retention scorer",
        "",
        "- Descriptor: `x_G = [v_n,G, v_t,G, beta_G, dbeta_G]`.",
        f"- Training set: {metadata['training_trials']} engagement trials "
        f"({metadata['retained_trials']} retained, {metadata['escaped_trials']} escaped).",
        "- Model: 400-tree random forest exported to a pure-NumPy scorer.",
        "- Output: uncalibrated retention score `s_R(x_G)`, used only for ranking.",
        f"- Portable-export maximum score error: {metadata['portable_export_max_error']:.2e}.",
        "",
        "## Existing grouped validation",
        "",
        f"- AUC: {metadata['grouped_auc_mean']:.3f} +/- "
        f"{metadata['grouped_auc_std']:.3f}.",
        f"- Mean within-mixed-nominal AUC: "
        f"{metadata['within_mixed_auc_mean']:.3f}.",
        f"- OOB diagnostic AUC/Brier after final all-data fit: "
        f"{metadata['oob_auc']:.3f}/{metadata['oob_brier']:.3f}.",
        "",
        "## Frozen rollout horizon",
        "",
        f"- Entry-delay Q90/Q95/Q99: {quantiles['q90']:.4f}/"
        f"{quantiles['q95']:.4f}/{quantiles['q99']:.4f} s.",
        f"- Rule: `ceil((Q95 + {metadata['rollout_margin_s']:.2f}) / 0.01) * 0.01`.",
        f"- Frozen horizon after first contact: "
        f"**{metadata['rollout_horizon_after_contact_s']:.2f} s**.",
        f"- Historical entry coverage: "
        f"{100.0 * metadata['rollout_horizon_coverage']:.2f}%.",
        "",
        "## Frozen command support",
        "",
        f"- Delta p_z: [{1000.0 * metadata['command_lower'][0]:.2f}, "
        f"{1000.0 * metadata['command_upper'][0]:.2f}] mm.",
        f"- v_n: [{metadata['command_lower'][1]:.3f}, "
        f"{metadata['command_upper'][1]:.3f}] m/s.",
        f"- v_t: [{metadata['command_lower'][2]:.3f}, "
        f"{metadata['command_upper'][2]:.3f}] m/s.",
        "",
        "## Feature importance (diagnostic only)",
        "",
    ]
    for feature in RETENTION_STATE_FEATURES:
        lines.append(f"- `{feature}`: {importance[feature]:.3f}")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Freeze the Phase-3 retention scorer")
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--output", default=MODEL_PATH)
    parser.add_argument("--seed", type=int, default=MODEL_SEED)
    args = parser.parse_args()
    _, metadata = train_retention_scorer(args.input, args.output, args.seed)
    write_report(metadata)
    print(f"Saved portable retention scorer to: {args.output}")
    print(f"Saved scorer report to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
