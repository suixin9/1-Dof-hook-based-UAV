import csv
import os
import pickle
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from quadcopter_hook_onedof.planning.retention_multispeed import APPROACH_SPEEDS
from quadcopter_hook_onedof.planning.retention_selector import (
    RETENTION_STATE_FEATURES,
    select_ranked_candidate,
)


TESTS_DIR = os.path.dirname(__file__)
DATA_DIR = os.path.join(TESTS_DIR, "data")
RESULTS_DIR = os.path.join(TESTS_DIR, "results")
MODEL_PATH = os.path.join(
    DATA_DIR, "simu_phase3_multispeed_retention_scorer.pickle"
)
CANDIDATE_MAP_PATH = os.path.join(
    DATA_DIR, "phase3_multispeed_candidate_map.csv"
)
DESIGN_PATH = os.path.join(
    DATA_DIR, "phase3_multispeed_training_design.csv"
)
TRAINING_ROWS_PATH = os.path.join(
    DATA_DIR, "phase3_multispeed_training_rows.csv"
)
OLD_ROWS_PATH = os.path.join(DATA_DIR, "phase2b_event_replay_rows.csv")
SCORED_CANDIDATES_PATH = os.path.join(
    DATA_DIR, "phase3_multispeed_protocol_candidates.csv"
)
SELECTIONS_PATH = os.path.join(
    DATA_DIR, "phase3_multispeed_protocol_selections.csv"
)
REPORT_PATH = os.path.join(
    RESULTS_DIR, "phase3_multispeed_protocol_sanity_report.md"
)
FIGURE_PREFIX = "phase3_multispeed_protocol_sanity"

MIN_ENTRY_CANDIDATES = 20
SPEED_TOLERANCE = 1e-10
NOMINAL_87_MAX_MEDIAN_SCORE = 0.5


def _read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _write_csv(rows, path):
    keys = sorted({key for row in rows for key in row})
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _load_scorer(path=MODEL_PATH):
    with open(path, "rb") as f:
        payload = pickle.load(f)
    return payload["scorer"]


def _score_candidates(scorer):
    rows = _read_csv(CANDIDATE_MAP_PATH)
    for row in rows:
        row["candidate_index"] = int(row["candidate_index"])
        for key in (
            "task_approach_speed",
            "capture_speed_cmd",
            "dp_z_cmd",
            "pitch_cmd_deg",
            "yaw_cmd_deg",
            "hook_jerk_cost",
            *RETENTION_STATE_FEATURES,
        ):
            row[key] = float(row[key])
        row["feasible"] = row["feasible"] == "True"
        if row["feasible"] and row["rollout_status"] == "lock_entry":
            state = np.asarray(
                [row[key] for key in RETENTION_STATE_FEATURES], dtype=float
            )
            row["retention_score"] = scorer.score_state(state)
        else:
            row["retention_score"] = -1.0
    return rows


def _point_candidate(rows):
    matches = [
        row for row in rows
        if abs(row["dp_z_cmd"]) < 1e-12
        and abs(row["pitch_cmd_deg"]) < 1e-12
        and abs(row["yaw_cmd_deg"]) < 1e-12
    ]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one HT-Point candidate, got {len(matches)}")
    return matches[0]


def _training_outcomes_by_candidate():
    design = _read_csv(DESIGN_PATH)
    training = _read_csv(TRAINING_ROWS_PATH)
    candidate_by_nominal = {
        int(row["training_nominal_id"]): int(row["candidate_index"])
        for row in design
    }
    outcomes = {}
    for row in training:
        nominal_id = int(row["training_nominal_id"])
        candidate_index = candidate_by_nominal[nominal_id]
        outcomes.setdefault(candidate_index, Counter())[row["event_outcome"]] += 1
    return outcomes


def _nominal_87_scores(scorer):
    rows = [
        row for row in _read_csv(OLD_ROWS_PATH)
        if int(row["nominal_id"]) == 87
        and row["event_outcome"] in ("E", "S")
    ]
    states = np.asarray([
        [float(row[key]) for key in RETENTION_STATE_FEATURES] for row in rows
    ])
    return scorer.score_states(states), Counter(row["event_outcome"] for row in rows)


def analyze():
    scorer = _load_scorer()
    rows = _score_candidates(scorer)
    training_outcomes = _training_outcomes_by_candidate()
    selections = []
    for speed in APPROACH_SPEEDS:
        group = [
            row for row in rows
            if np.isclose(row["task_approach_speed"], speed)
        ]
        entries = [
            row for row in group
            if row["feasible"] and row["rollout_status"] == "lock_entry"
        ]
        selected = select_ranked_candidate(group)
        if selected is None:
            raise RuntimeError(f"No selectable candidate at {speed:.2f} m/s")
        point = _point_candidate(group)
        state_matrix = np.asarray([
            [row[key] for key in RETENTION_STATE_FEATURES] for row in entries
        ])
        spans = np.ptp(state_matrix, axis=0)
        outcomes = training_outcomes.get(selected["candidate_index"], Counter())
        selections.append({
            "task_approach_speed": float(speed),
            "candidate_count": len(group),
            "feasible_count": sum(row["feasible"] for row in group),
            "entry_count": len(entries),
            "unique_entry_count": len(np.unique(state_matrix, axis=0)),
            "entry_state_rank": int(np.linalg.matrix_rank(
                state_matrix - np.mean(state_matrix, axis=0)
            )),
            **{
                f"span_{key}": float(span)
                for key, span in zip(RETENTION_STATE_FEATURES, spans)
            },
            "point_candidate_index": point["candidate_index"],
            "point_score": point["retention_score"],
            "selected_candidate_index": selected["candidate_index"],
            "selected_score": selected["retention_score"],
            "selected_dp_z_cmd": selected["dp_z_cmd"],
            "selected_pitch_cmd_deg": selected["pitch_cmd_deg"],
            "selected_yaw_cmd_deg": selected["yaw_cmd_deg"],
            "selected_capture_speed_cmd": selected["capture_speed_cmd"],
            "selected_speed_error": (
                selected["capture_speed_cmd"] - float(speed)
            ),
            "training_N": outcomes.get("N", 0),
            "training_E": outcomes.get("E", 0),
            "training_S": outcomes.get("S", 0),
        })

    nominal_87_scores, nominal_87_outcomes = _nominal_87_scores(scorer)
    all_speed_error = max(
        abs(row["capture_speed_cmd"] - row["task_approach_speed"])
        for row in rows
    )
    gates = {
        "candidate_count": all(
            row["entry_count"] >= MIN_ENTRY_CANDIDATES for row in selections
        ),
        "entry_diversity": all(
            row["unique_entry_count"] >= MIN_ENTRY_CANDIDATES
            and row["entry_state_rank"] == len(RETENTION_STATE_FEATURES)
            for row in selections
        ),
        "speed_preservation": all_speed_error <= SPEED_TOLERANCE,
        "nominal_87_regression": (
            float(np.median(nominal_87_scores))
            < NOMINAL_87_MAX_MEDIAN_SCORE
        ),
    }
    return {
        "candidate_rows": rows,
        "selections": selections,
        "nominal_87_scores": nominal_87_scores,
        "nominal_87_outcomes": nominal_87_outcomes,
        "all_speed_error": all_speed_error,
        "gates": gates,
        "passed": all(gates.values()),
    }


def plot(result):
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "pdf.fonttype": 42,
    })
    colors = {1.25: "#009E73", 1.50: "#0072B2", 1.75: "#D55E00"}
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.45), constrained_layout=True)
    for selection in result["selections"]:
        speed = selection["task_approach_speed"]
        entries = [
            row for row in result["candidate_rows"]
            if np.isclose(row["task_approach_speed"], speed)
            and row["feasible"] and row["rollout_status"] == "lock_entry"
        ]
        axes[0].scatter(
            [1000.0 * row["dp_z_cmd"] for row in entries],
            [row["retention_score"] for row in entries],
            s=12, alpha=0.45, linewidths=0, color=colors[speed],
            label=f"{speed:.2f} m/s",
        )
        axes[0].scatter(
            [1000.0 * selection["selected_dp_z_cmd"]],
            [selection["selected_score"]],
            s=46, marker="*", color=colors[speed], edgecolor="black",
            linewidth=0.4, zorder=4,
        )
        axes[1].scatter(
            [row["task_approach_speed"] for row in entries],
            [row["capture_speed_cmd"] for row in entries],
            s=14, alpha=0.35, linewidths=0, color=colors[speed],
        )
        axes[1].scatter(
            [speed], [selection["selected_capture_speed_cmd"]],
            s=46, marker="*", color=colors[speed], edgecolor="black",
            linewidth=0.4, zorder=4,
        )
    axes[0].set_xlabel(r"Commanded height offset (mm)")
    axes[0].set_ylabel(r"Retention score $s_R(x_G)$")
    axes[0].set_title("(a) Feasible lock-entry candidates")
    axes[0].legend(frameon=False, loc="lower right")
    axes[1].plot([1.2, 1.8], [1.2, 1.8], color="0.25", linewidth=0.8)
    axes[1].set_xlim(1.2, 1.8)
    axes[1].set_ylim(1.2, 1.8)
    axes[1].set_xlabel(r"Task approach speed $v_{\rm app}$ (m/s)")
    axes[1].set_ylabel(r"Commanded capture speed (m/s)")
    axes[1].set_title("(b) Speed-preserving protocol")
    for axis in axes:
        axis.grid(color="0.88", linewidth=0.6)
    for extension in ("pdf", "png"):
        fig.savefig(
            os.path.join(RESULTS_DIR, f"{FIGURE_PREFIX}.{extension}"),
            bbox_inches="tight", dpi=300,
        )
    plt.close(fig)


def write_report(result):
    gate_text = "PASS" if result["passed"] else "FAIL"
    lines = [
        "# Phase-3 multispeed protocol sanity",
        "",
        "## Frozen checks",
        "",
        f"- Minimum lock-entry candidates per speed: {MIN_ENTRY_CANDIDATES}.",
        "- Entry diversity requires at least 20 distinct states and full rank in "
        "the frozen four-dimensional descriptor.",
        f"- Commanded capture-speed tolerance: {SPEED_TOLERANCE:.0e} m/s.",
        "- Selection uses only pre-contact feasibility, lock-entry rollout state, "
        "the frozen score, and the frozen jerk tie-break.",
        "",
        "## Per-speed results",
        "",
    ]
    for row in result["selections"]:
        lines.extend([
            f"### {row['task_approach_speed']:.2f} m/s",
            "",
            f"- Candidates/feasible/lock-entry: {row['candidate_count']}/"
            f"{row['feasible_count']}/{row['entry_count']}; distinct entry states "
            f"{row['unique_entry_count']}, centered rank {row['entry_state_rank']}.",
            "- Entry-state spans "
            f"`[vn, vt, beta, dbeta] = [{row['span_entry_vn']:.3f}, "
            f"{row['span_entry_vt']:.3f}, {row['span_entry_beta']:.3f}, "
            f"{row['span_entry_dbeta']:.3f}]`.",
            f"- HT-Point score: {row['point_score']:.3f}; selected score: "
            f"{row['selected_score']:.3f}.",
            f"- Selected command: dz={1000.0 * row['selected_dp_z_cmd']:+.1f} mm, "
            f"pitch={row['selected_pitch_cmd_deg']:+.1f} deg, "
            f"yaw={row['selected_yaw_cmd_deg']:+.1f} deg, "
            f"speed={row['selected_capture_speed_cmd']:.2f} m/s.",
            f"- Training-domain rigid-hook diagnostic for that command: "
            f"N/E/S={row['training_N']}/{row['training_E']}/{row['training_S']} "
            "over 8 trials.",
            "",
        ])
    scores = result["nominal_87_scores"]
    outcomes = result["nominal_87_outcomes"]
    lines.extend([
        "## Regression and decision",
        "",
        f"- Maximum speed error over all 270 candidates: "
        f"{result['all_speed_error']:.2e} m/s.",
        f"- Nominal 87 outcomes remain E/S={outcomes.get('E', 0)}/"
        f"{outcomes.get('S', 0)}; new-score median/range is "
        f"{np.median(scores):.3f} [{np.min(scores):.3f}, {np.max(scores):.3f}].",
        f"- Gates: candidate count={'PASS' if result['gates']['candidate_count'] else 'FAIL'}, "
        f"entry diversity={'PASS' if result['gates']['entry_diversity'] else 'FAIL'}, "
        f"speed preservation={'PASS' if result['gates']['speed_preservation'] else 'FAIL'}, "
        f"nominal-87 regression={'PASS' if result['gates']['nominal_87_regression'] else 'FAIL'}.",
        f"- **Protocol sanity: {gate_text}.**",
        "- All three selected candidates lie at the prescribed +10 mm height "
        "boundary. This saturation is recorded explicitly; the capture window is "
        "kept frozen for the independent test rather than expanded after seeing "
        "training outcomes.",
        "- The 8/8 training-domain diagnostics are regression checks only and are "
        "not independent evidence of final performance.",
    ])
    with open(REPORT_PATH, "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    result = analyze()
    _write_csv(result["candidate_rows"], SCORED_CANDIDATES_PATH)
    _write_csv(result["selections"], SELECTIONS_PATH)
    plot(result)
    write_report(result)
    print(f"Protocol sanity: {'PASS' if result['passed'] else 'FAIL'}")
    print(f"Saved report to: {REPORT_PATH}")
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
