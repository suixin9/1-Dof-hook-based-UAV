import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from sklearn.ensemble import RandomForestClassifier

from quadcopter_hook_onedof.planning.capture_region import CAPTURE_STATE_FEATURES


TESTS_DIR = os.path.dirname(__file__)
DATA_DIR = os.path.join(TESTS_DIR, "data")
RESULTS_DIR = os.path.join(TESTS_DIR, "results")
SELECTOR_DATA = os.path.join(DATA_DIR, "phase2_xi_sigma_local_repeat_rows.csv")
DESIGN_CSV = os.path.join(DATA_DIR, "phase2b_capture_region_design.csv")
DESIGN_PREFIX = "phase2b_capture_region_design"

COMMAND_FEATURES = ("dp_z_cmd", "vn_cmd", "vt_cmd")
DESIGN_SEED = 20260921
CANDIDATE_POOL_SIZE = 30000
NOMINALS_PER_STRATUM = 30
MIN_OLD_GRID_DISTANCE = 0.06
STRATA = (
    ("low", 0.00, 0.15, 0.05),
    ("boundary", 0.35, 0.65, 0.50),
    ("high", 0.75, 1.01, 0.90),
)


def _read_rows(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    output = []
    for row in rows:
        converted = dict(row)
        for key in COMMAND_FEATURES + CAPTURE_STATE_FEATURES:
            converted[key] = float(row[key])
        converted["capture_success"] = row["outcome"] == "sustained_capture"
        output.append(converted)
    return output


def _latin_hypercube(size, dimensions, rng):
    samples = np.empty((size, dimensions), dtype=float)
    for column in range(dimensions):
        samples[:, column] = (rng.permutation(size) + rng.random(size)) / size
    return samples


def _group_grid(rows):
    grids = [np.unique([row[key] for row in rows]) for key in COMMAND_FEATURES]
    grouped = {}
    for row in rows:
        key = tuple(row[name] for name in COMMAND_FEATURES)
        grouped.setdefault(key, []).append(row)
    expected = int(np.prod([len(values) for values in grids]))
    if len(grouped) != expected:
        raise ValueError("Selector data do not form a complete command grid")
    return grids, grouped


def _state_interpolators(grids, grouped):
    interpolators = []
    shape = tuple(len(values) for values in grids)
    for state_key in CAPTURE_STATE_FEATURES:
        values = np.empty(shape, dtype=float)
        for index in np.ndindex(shape):
            command = tuple(grids[axis][index[axis]] for axis in range(3))
            values[index] = np.mean([row[state_key] for row in grouped[command]])
        interpolators.append(
            RegularGridInterpolator(grids, values, bounds_error=True)
        )
    return interpolators


def _normalized_distance_to_points(candidates, points):
    distances = np.sum((candidates[:, None, :] - points[None, :, :]) ** 2, axis=2)
    return np.sqrt(np.min(distances, axis=1))


def _farthest_select(candidate_indices, embedding, old_distance, count):
    candidate_indices = np.asarray(candidate_indices, dtype=int)
    if len(candidate_indices) < count:
        raise ValueError(f"Only {len(candidate_indices)} candidates available for {count} selections")
    local_embedding = embedding[candidate_indices]
    selected_local = [int(np.argmax(old_distance[candidate_indices]))]
    min_distance = np.sqrt(np.sum(
        (local_embedding - local_embedding[selected_local[0]]) ** 2,
        axis=1,
    ))
    min_distance[selected_local[0]] = -np.inf
    while len(selected_local) < count:
        next_local = int(np.argmax(min_distance))
        selected_local.append(next_local)
        distance = np.sqrt(np.sum(
            (local_embedding - local_embedding[next_local]) ** 2,
            axis=1,
        ))
        min_distance = np.minimum(min_distance, distance)
        min_distance[selected_local] = -np.inf
    return candidate_indices[np.asarray(selected_local, dtype=int)]


def build_design(input_path=SELECTOR_DATA, seed=DESIGN_SEED):
    rows = _read_rows(input_path)
    grids, grouped = _group_grid(rows)
    interpolators = _state_interpolators(grids, grouped)

    x_state = np.asarray([
        [row[key] for key in CAPTURE_STATE_FEATURES]
        for row in rows
    ], dtype=float)
    y = np.asarray([row["capture_success"] for row in rows], dtype=int)
    selector = RandomForestClassifier(
        n_estimators=500,
        max_depth=8,
        min_samples_leaf=4,
        max_features="sqrt",
        class_weight="balanced_subsample",
        random_state=seed,
        n_jobs=-1,
    )
    selector.fit(x_state, y)

    rng = np.random.default_rng(seed)
    unit_candidates = _latin_hypercube(CANDIDATE_POOL_SIZE, 3, rng)
    bounds = np.asarray([[values[0], values[-1]] for values in grids], dtype=float)
    candidates = bounds[:, 0] + unit_candidates * (bounds[:, 1] - bounds[:, 0])
    predicted_state = np.column_stack([
        interpolator(candidates) for interpolator in interpolators
    ])
    selector_probability = selector.predict_proba(predicted_state)[:, 1]

    old_commands = np.asarray(list(grouped.keys()), dtype=float)
    old_unit = (old_commands - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0])
    old_distance = _normalized_distance_to_points(unit_candidates, old_unit)
    state_scale = np.std(predicted_state, axis=0)
    state_scale[state_scale < 1e-9] = 1.0
    state_embedding = (predicted_state - np.mean(predicted_state, axis=0)) / state_scale
    embedding = np.hstack((unit_candidates, 0.35 * state_embedding))

    selected = []
    for stratum, lower, upper, target in STRATA:
        eligible = np.flatnonzero(
            (selector_probability >= lower)
            & (selector_probability <= upper)
            & (old_distance >= MIN_OLD_GRID_DISTANCE)
        )
        chosen = _farthest_select(
            eligible, embedding, old_distance, NOMINALS_PER_STRATUM
        )
        for index in chosen:
            selected.append((stratum, target, int(index)))

    stratum_order = {name: index for index, (name, _, _, _) in enumerate(STRATA)}
    selected.sort(key=lambda item: (
        stratum_order[item[0]], selector_probability[item[2]], item[2]
    ))
    design = []
    for nominal_id, (stratum, target, index) in enumerate(selected):
        item = {
            "nominal_id": nominal_id,
            "sampling_stratum": stratum,
            "stratum_target_probability": target,
            "selector_probability": float(selector_probability[index]),
            "nearest_old_command_distance": float(old_distance[index]),
            "dp_z_cmd": float(candidates[index, 0]),
            "vn_cmd": float(candidates[index, 1]),
            "vt_cmd": float(candidates[index, 2]),
            "selector_xi_dp_z": float(predicted_state[index, 0]),
            "selector_xi_vn": float(predicted_state[index, 1]),
            "selector_xi_vt": float(predicted_state[index, 2]),
            "selector_xi_beta": float(predicted_state[index, 3]),
            "design_seed": seed,
            "selector_dataset": os.path.basename(input_path),
        }
        design.append(item)
    return design, old_commands


def _write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_design(design, old_commands):
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8,
        "axes.labelsize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.linewidth": 0.7,
    })
    styles = {
        "low": ("^", "#D55E00"),
        "boundary": ("s", "#E69F00"),
        "high": ("o", "#0072B2"),
    }
    panels = (
        ("vn_cmd", "vt_cmd", r"$v_n^d$ (m/s)", r"$v_t^d$ (m/s)"),
        ("dp_z_cmd", "vn_cmd", r"$\Delta p_z^d$ (mm)", r"$v_n^d$ (m/s)"),
        ("dp_z_cmd", "vt_cmd", r"$\Delta p_z^d$ (mm)", r"$v_t^d$ (m/s)"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.35), constrained_layout=True)
    old_by_key = {key: old_commands[:, index] for index, key in enumerate(COMMAND_FEATURES)}
    for panel_index, (ax, (x_key, y_key, xlabel, ylabel)) in enumerate(zip(axes, panels)):
        old_x = old_by_key[x_key]
        old_y = old_by_key[y_key]
        if x_key == "dp_z_cmd":
            old_x = 1000.0 * old_x
        if y_key == "dp_z_cmd":
            old_y = 1000.0 * old_y
        ax.scatter(old_x, old_y, marker="x", c="#999999", s=13, linewidths=0.6,
                   label="selector grid" if panel_index == 0 else None)
        for stratum in ("low", "boundary", "high"):
            marker, color = styles[stratum]
            group = [row for row in design if row["sampling_stratum"] == stratum]
            x = np.asarray([row[x_key] for row in group])
            y = np.asarray([row[y_key] for row in group])
            if x_key == "dp_z_cmd":
                x = 1000.0 * x
            if y_key == "dp_z_cmd":
                y = 1000.0 * y
            ax.scatter(x, y, marker=marker, c=color, s=20, edgecolors="black",
                       linewidths=0.35, label=stratum if panel_index == 0 else None)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(True, color="#D9D9D9", linewidth=0.45)
        ax.text(0.02, 0.97, f"({chr(ord('a') + panel_index)})",
                transform=ax.transAxes, va="top")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 1.06))
    png_path = os.path.join(RESULTS_DIR, f"{DESIGN_PREFIX}.png")
    pdf_path = os.path.join(RESULTS_DIR, f"{DESIGN_PREFIX}.pdf")
    fig.savefig(png_path, dpi=400, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    return png_path


def main():
    parser = argparse.ArgumentParser(description="Design independent Phase-2B capture sampling")
    parser.add_argument("--input", default=SELECTOR_DATA)
    parser.add_argument("--seed", type=int, default=DESIGN_SEED)
    args = parser.parse_args()
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    design, old_commands = build_design(args.input, args.seed)
    _write_csv(DESIGN_CSV, design)
    plot_design(design, old_commands)
    print(f"saved {len(design)} independent nominal conditions to {DESIGN_CSV}")
    for stratum, _, _, _ in STRATA:
        group = [row for row in design if row["sampling_stratum"] == stratum]
        probabilities = np.asarray([row["selector_probability"] for row in group])
        print(
            f"{stratum}: n={len(group)}, selector probability "
            f"[{probabilities.min():.3f}, {probabilities.max():.3f}], "
            f"mean={probabilities.mean():.3f}"
        )


if __name__ == "__main__":
    main()

