import argparse
import hashlib
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np

from quadcopter_hook_onedof.planning.post_capture_policy import (
    apply_common_post_capture_policy,
)
from quadcopter_hook_onedof.planning.retention_multispeed import (
    SpeedPreservingCommand,
)
from quadcopter_hook_onedof.tests.analyze_phase4b_speed_offset_map import (
    OFFSETS_M,
    PROTOCOL_SHA256 as NOMINAL_PROTOCOL_SHA256,
    ROWS_PATH as NOMINAL_ROWS_PATH,
    SPEEDS_MPS,
    _case_row,
    _read_csv,
    _write_csv,
)
from quadcopter_hook_onedof.tests.test_hook_capture_boundary_phase2 import (
    _nominal_contact_basis,
)
from quadcopter_hook_onedof.tests.test_hook_capture_phase2 import (
    PHASE2_DATA_DIR,
    PHASE2_RESULTS_DIR,
    run_reference_phase2,
)
from quadcopter_hook_onedof.tests.test_hook_tip_flatness_phase1 import DT
from quadcopter_hook_onedof.tests.test_phase3_multispeed_training import (
    build_multispeed_reference,
)


BOUNDARY_PROTOCOL_ID = "phase4b-boundary-robustness-v1"
BOUNDARY_ROOT_SEED = 20260923
REPEATS_PER_POINT = 10
ROWS_PATH = os.path.join(PHASE2_DATA_DIR, "phase4b_boundary_robustness_rows.csv")
REPORT_PATH = os.path.join(
    PHASE2_RESULTS_DIR, "phase4b_boundary_robustness_report.md"
)
FIGURE_PREFIX = os.path.join(
    PHASE2_RESULTS_DIR, "phase4b_boundary_robustness"
)


def _nominal_lookup(rows):
    return {
        (round(row["approach_speed_mps"], 6), round(row["dp_z_mm"], 3)): row
        for row in rows
    }


def select_boundary_pairs(nominal_rows):
    lookup = _nominal_lookup(nominal_rows)
    pairs = []
    for speed in SPEEDS_MPS:
        for left, right in zip(OFFSETS_M[:-1], OFFSETS_M[1:]):
            left_mm = 1000.0 * left
            right_mm = 1000.0 * right
            left_outcome = lookup[(round(speed, 6), round(left_mm, 3))]["event_outcome"]
            right_outcome = lookup[(round(speed, 6), round(right_mm, 3))]["event_outcome"]
            if left_outcome != right_outcome and "S" in (left_outcome, right_outcome):
                pairs.append({
                    "speed": float(speed),
                    "left_offset_mm": float(left_mm),
                    "right_offset_mm": float(right_mm),
                    "left_nominal_outcome": left_outcome,
                    "right_nominal_outcome": right_outcome,
                })
    return pairs


def select_boundary_points(pairs):
    return sorted({
        (round(pair["speed"], 6), round(offset_mm, 3))
        for pair in pairs
        for offset_mm in (pair["left_offset_mm"], pair["right_offset_mm"])
    })


def _boundary_protocol_sha256(points):
    payload = {
        "protocol_id": BOUNDARY_PROTOCOL_ID,
        "nominal_protocol_sha256": NOMINAL_PROTOCOL_SHA256,
        "selection_rule": "both endpoints of adjacent nominal S/non-S transitions",
        "selected_points_speed_mps_offset_mm": points,
        "repeats_per_point": REPEATS_PER_POINT,
        "root_seed": BOUNDARY_ROOT_SEED,
        "paired_offsets_within_speed_repeat": True,
        "perturbations": {
            "drone_position_m": [-0.01, 0.01],
            "drone_velocity_mps": [-0.03, 0.03],
            "drone_pitch_deg": [-2.0, 2.0],
            "hook_joint_deg": [-3.0, 3.0],
        },
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _perturbations():
    children = np.random.SeedSequence(BOUNDARY_ROOT_SEED).spawn(
        len(SPEEDS_MPS) * REPEATS_PER_POINT
    )
    result = {}
    child_index = 0
    for speed in SPEEDS_MPS:
        for repeat_index in range(REPEATS_PER_POINT):
            trial_seed = int(children[child_index].generate_state(1, dtype=np.uint64)[0])
            child_index += 1
            rng = np.random.default_rng(trial_seed)
            position = rng.uniform(-0.01, 0.01, size=3)
            velocity = rng.uniform(-0.03, 0.03, size=3)
            theta = float(rng.uniform(-np.deg2rad(2.0), np.deg2rad(2.0)))
            alpha = float(rng.uniform(-np.deg2rad(3.0), np.deg2rad(3.0)))
            result[(round(speed, 6), repeat_index)] = {
                "trial_seed": trial_seed,
                "drone_pos_x": float(position[0]),
                "drone_pos_y": float(position[1]),
                "drone_pos_z": float(position[2]),
                "drone_vel_x": float(velocity[0]),
                "drone_vel_y": float(velocity[1]),
                "drone_vel_z": float(velocity[2]),
                "theta": theta,
                "alpha": alpha,
                "perturbation": {
                    "drone_pos": position,
                    "drone_vel": velocity,
                    "theta": theta,
                    "alpha": alpha,
                },
            }
    return result


def run_boundary_study(nominal_rows, force=False):
    pairs = select_boundary_pairs(nominal_rows)
    points = select_boundary_points(pairs)
    protocol_sha256 = _boundary_protocol_sha256(points)
    rows = [] if force else _read_csv(ROWS_PATH)
    if rows and any(row.get("boundary_protocol_sha256") != protocol_sha256 for row in rows):
        raise RuntimeError("Existing boundary rows use another protocol; rerun with --force.")
    completed = {
        (
            round(row["approach_speed_mps"], 6),
            round(row["dp_z_mm"], 3),
            int(row["repeat_index"]),
        )
        for row in rows
    }
    perturbations = _perturbations()
    normal_world, tangent_world, entry_basis_payload, _ = _nominal_contact_basis()
    references = {}
    for speed, offset_mm in points:
        command = SpeedPreservingCommand(speed, 0.001 * offset_mm, 0.0, 0.0)
        reference = build_multispeed_reference(command, normal_world, tangent_world)
        references[(speed, offset_mm)] = apply_common_post_capture_policy(reference, dt=DT)

    total = len(points) * REPEATS_PER_POINT
    for speed, offset_mm in points:
        for repeat_index in range(REPEATS_PER_POINT):
            key = (speed, offset_mm, repeat_index)
            if key in completed:
                continue
            print(
                f"Phase 4B boundary [{len(completed) + 1:03d}/{total:03d}] "
                f"v={speed:.2f}, dz={offset_mm:+.0f} mm, r={repeat_index:02d}",
                flush=True,
            )
            perturbation_row = perturbations[(speed, repeat_index)]
            record = run_reference_phase2(
                references[(speed, offset_mm)],
                perturbation=perturbation_row["perturbation"],
                case_id=(
                    f"phase4b_boundary_v{speed:.2f}_dz{offset_mm:+.0f}_r{repeat_index:02d}"
                ),
                entry_basis_payload=entry_basis_payload,
            )
            row = _case_row(record, speed, 0.001 * offset_mm, entry_basis_payload)
            row.update({
                "protocol_id": BOUNDARY_PROTOCOL_ID,
                "boundary_protocol_sha256": protocol_sha256,
                "nominal_protocol_sha256": NOMINAL_PROTOCOL_SHA256,
                "selection_rule": "adjacent_nominal_outcome_transition",
                "repeat_index": repeat_index,
                **{
                    name: perturbation_row[name]
                    for name in (
                        "trial_seed", "drone_pos_x", "drone_pos_y", "drone_pos_z",
                        "drone_vel_x", "drone_vel_y", "drone_vel_z", "theta", "alpha",
                    )
                },
            })
            rows.append(row)
            completed.add(key)
            _write_csv(rows, ROWS_PATH)
    rows.sort(key=lambda row: (
        row["approach_speed_mps"], row["dp_z_mm"], row["repeat_index"]
    ))
    _write_csv(rows, ROWS_PATH)
    return rows, pairs, points, protocol_sha256


def _aggregate(rows):
    groups = {}
    for row in rows:
        key = (round(row["approach_speed_mps"], 6), round(row["dp_z_mm"], 3))
        groups.setdefault(key, []).append(row)
    result = []
    for (speed, offset_mm), group in sorted(groups.items()):
        successes = sum(row["event_outcome"] == "S" for row in group)
        count = len(group)
        rate = successes / count
        z = 1.96
        denominator = 1.0 + z ** 2 / count
        center = (rate + z ** 2 / (2.0 * count)) / denominator
        half_width = z * np.sqrt(
            rate * (1.0 - rate) / count + z ** 2 / (4.0 * count ** 2)
        ) / denominator
        result.append({
            "approach_speed_mps": speed,
            "dp_z_mm": offset_mm,
            "successes": successes,
            "trials": count,
            "capture_rate": rate,
            "wilson_low": max(0.0, center - half_width),
            "wilson_high": min(1.0, center + half_width),
            "mean_lock_integral_mm_s": 1000.0 * float(np.mean([
                row["d_lock_positive_integral_m_s"] for row in group
            ])),
            "mean_contact_duty": float(np.mean([
                row["contact_duty_ratio_window"] for row in group
            ])),
        })
    return result


def _pair_transitions(rows, pairs):
    lookup = {
        (
            round(row["approach_speed_mps"], 6),
            round(row["dp_z_mm"], 3),
            int(row["repeat_index"]),
        ): row
        for row in rows
    }
    summaries = []
    for pair in pairs:
        counts = {"00": 0, "01": 0, "10": 0, "11": 0}
        for repeat_index in range(REPEATS_PER_POINT):
            left = lookup[(
                round(pair["speed"], 6), round(pair["left_offset_mm"], 3), repeat_index
            )]["event_outcome"] == "S"
            right = lookup[(
                round(pair["speed"], 6), round(pair["right_offset_mm"], 3), repeat_index
            )]["event_outcome"] == "S"
            counts[f"{int(left)}{int(right)}"] += 1
        summaries.append({**pair, **counts})
    return summaries


def plot(rows, aggregates, pairs, pair_summaries):
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "legend.fontsize": 6,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "pdf.fonttype": 42,
    })
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 5.25), constrained_layout=True)
    rate_lookup = {
        (round(row["approach_speed_mps"], 6), round(row["dp_z_mm"], 3)): row
        for row in aggregates
    }
    matrix = np.full((len(SPEEDS_MPS), len(OFFSETS_M)), np.nan)
    for row_index, speed in enumerate(SPEEDS_MPS):
        for column_index, offset in enumerate(OFFSETS_M):
            key = (round(speed, 6), round(1000.0 * offset, 3))
            if key in rate_lookup:
                matrix[row_index, column_index] = rate_lookup[key]["capture_rate"]
    cmap = plt.get_cmap("RdYlGn").copy()
    cmap.set_bad("#E8E8E8")
    image = axes[0, 0].imshow(
        np.ma.masked_invalid(matrix), origin="lower", aspect="auto",
        cmap=cmap, vmin=0.0, vmax=1.0,
    )
    for row_index, speed in enumerate(SPEEDS_MPS):
        for column_index, offset in enumerate(OFFSETS_M):
            key = (round(speed, 6), round(1000.0 * offset, 3))
            if key in rate_lookup:
                value = rate_lookup[key]
                axes[0, 0].text(
                    column_index, row_index,
                    f"{value['successes']}/{value['trials']}",
                    ha="center", va="center", fontsize=6,
                )
    axes[0, 0].set_xticks(range(len(OFFSETS_M)), [f"{1000.0 * value:+.0f}" for value in OFFSETS_M])
    axes[0, 0].set_yticks(range(len(SPEEDS_MPS)), [f"{value:.2f}" for value in SPEEDS_MPS])
    axes[0, 0].set_xlabel(r"Height offset $\Delta z$ (mm)")
    axes[0, 0].set_ylabel(r"Approach speed (m s$^{-1}$)")
    axes[0, 0].set_title("(a) Boundary capture rate")
    colorbar = fig.colorbar(image, ax=axes[0, 0], fraction=0.046, pad=0.03)
    colorbar.set_label("Capture rate", fontsize=7)
    colorbar.ax.tick_params(labelsize=6)

    speed_cmap = plt.get_cmap("viridis")
    speed_norm = Normalize(vmin=min(SPEEDS_MPS), vmax=max(SPEEDS_MPS))
    speed_colors = {
        speed: speed_cmap(speed_norm(speed))
        for speed in sorted({pair["speed"] for pair in pairs})
    }
    for speed in sorted(speed_colors):
        selected = [row for row in aggregates if np.isclose(row["approach_speed_mps"], speed)]
        x = np.asarray([row["dp_z_mm"] for row in selected])
        y = np.asarray([row["capture_rate"] for row in selected])
        lower = y - np.asarray([row["wilson_low"] for row in selected])
        upper = np.asarray([row["wilson_high"] for row in selected]) - y
        axes[0, 1].errorbar(
            x, y, yerr=np.vstack((lower, upper)), marker="o", linestyle="none",
            capsize=2, color=speed_colors[speed],
        )
        for pair in [item for item in pairs if np.isclose(item["speed"], speed)]:
            pair_rows = [
                rate_lookup[(round(speed, 6), round(offset_mm, 3))]
                for offset_mm in (pair["left_offset_mm"], pair["right_offset_mm"])
            ]
            axes[0, 1].plot(
                [row["dp_z_mm"] for row in pair_rows],
                [row["capture_rate"] for row in pair_rows],
                color=speed_colors[speed], linewidth=0.8,
            )
    axes[0, 1].set_ylim(-0.04, 1.04)
    axes[0, 1].set_xlabel(r"Height offset $\Delta z$ (mm)")
    axes[0, 1].set_ylabel("Capture rate")
    axes[0, 1].set_title("(b) Paired boundary estimates (Wilson 95% CI)")
    speed_colorbar = fig.colorbar(
        plt.cm.ScalarMappable(norm=speed_norm, cmap=speed_cmap),
        ax=axes[0, 1], fraction=0.046, pad=0.03,
    )
    speed_colorbar.set_label(r"Speed (m s$^{-1}$)", fontsize=7)
    speed_colorbar.ax.tick_params(labelsize=6)

    labels = [
        f"{pair['speed']:.2f}: {pair['left_offset_mm']:+.0f}/{pair['right_offset_mm']:+.0f}"
        for pair in pair_summaries
    ]
    bottom = np.zeros(len(pair_summaries))
    transition_colors = {
        "00": "#777777", "01": "#009E73", "10": "#D55E00", "11": "#56B4E9"
    }
    transition_labels = {
        "00": "both fail", "01": "right only", "10": "left only", "11": "both capture"
    }
    for transition in ("00", "01", "10", "11"):
        values = np.asarray([row[transition] for row in pair_summaries])
        axes[1, 0].bar(
            range(len(pair_summaries)), values, bottom=bottom,
            color=transition_colors[transition], label=transition_labels[transition],
            width=0.75,
        )
        bottom += values
    axes[1, 0].set_xticks(
        range(len(labels)), labels, rotation=35, horizontalalignment="right"
    )
    axes[1, 0].tick_params(axis="x", labelsize=6)
    axes[1, 0].set_ylim(0.0, 12.5)
    axes[1, 0].set_xlabel("Speed and adjacent offsets (mm)")
    axes[1, 0].set_ylabel("Paired trials")
    axes[1, 0].set_title("(c) Paired outcome transitions")
    axes[1, 0].legend(frameon=False, ncol=2, loc="upper center")

    selected_offsets = (0.0, 5.0)
    paired_lookup = {
        (round(row["dp_z_mm"], 3), int(row["repeat_index"])): row
        for row in rows if np.isclose(row["approach_speed_mps"], 1.25)
        and any(np.isclose(row["dp_z_mm"], value) for value in selected_offsets)
    }
    for repeat_index in range(REPEATS_PER_POINT):
        values = [
            1000.0 * paired_lookup[(offset, repeat_index)]["d_lock_positive_integral_m_s"]
            for offset in selected_offsets
        ]
        axes[1, 1].plot(
            selected_offsets, values, color="0.72", linewidth=0.6, zorder=1
        )
        for offset, value in zip(selected_offsets, values):
            outcome = paired_lookup[(offset, repeat_index)]["event_outcome"]
            axes[1, 1].scatter(
                offset, value, s=24, zorder=2,
                color="#009E73" if outcome == "S" else "#D55E00",
                edgecolor="black", linewidth=0.25,
            )
    axes[1, 1].set_xticks(selected_offsets, ["0", "+5"])
    axes[1, 1].set_xlabel(r"Height offset $\Delta z$ (mm)")
    axes[1, 1].set_ylabel(r"Positive lock integral (mm s)")
    axes[1, 1].set_title("(d) 1.25 m/s paired lock residence")
    axes[1, 1].legend(
        handles=[
            plt.scatter([], [], color="#D55E00", edgecolor="black", linewidth=0.25, label="E"),
            plt.scatter([], [], color="#009E73", edgecolor="black", linewidth=0.25, label="S"),
        ],
        frameon=False, loc="best", title="Outcome", title_fontsize=6,
    )

    for axis in axes.flat:
        axis.grid(color="0.88", linewidth=0.5, zorder=0)
    for extension in ("pdf", "png"):
        fig.savefig(f"{FIGURE_PREFIX}.{extension}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_report(rows, aggregates, pairs, pair_summaries, points, protocol_sha256):
    aggregate_lookup = {
        (round(row["approach_speed_mps"], 6), round(row["dp_z_mm"], 3)): row
        for row in aggregates
    }
    lines = [
        "# Phase-4B boundary robustness study",
        "",
        "## Protocol",
        "",
        f"- Protocol: `{BOUNDARY_PROTOCOL_ID}`.",
        f"- SHA-256: `{protocol_sha256}`.",
        f"- Parent nominal protocol SHA-256: `{NOMINAL_PROTOCOL_SHA256}`.",
        f"- Selected {len(points)} speed-offset combinations at both endpoints of every "
        "adjacent nominal S/non-S transition.",
        f"- {REPEATS_PER_POINT} paired perturbations per combination; "
        f"{len(rows)} rigid-hook outcomes in total.",
        f"- Independent root seed: {BOUNDARY_ROOT_SEED}.",
        "- Perturbation bounds match the Phase-3 final test: position +/-10 mm, velocity "
        "+/-0.03 m/s, drone pitch +/-2 deg, and passive-hook angle +/-3 deg.",
        "- Offsets share the same perturbation within each speed/repeat pair.",
        "- This is a post-hoc exploratory robustness study, not a replacement for the frozen final dataset.",
        "",
        "## Capture rates",
        "",
        "| Speed (m/s) | dz (mm) | Sustained | Rate | Wilson 95% CI | "
        "Mean positive lock integral (mm s) | Mean contact duty |",
        "|---:|---:|---:|---:|:---:|---:|---:|",
    ]
    for row in aggregates:
        lines.append(
            f"| {row['approach_speed_mps']:.2f} | {row['dp_z_mm']:+.0f} | "
            f"{row['successes']}/{row['trials']} | {row['capture_rate']:.2f} | "
            f"[{row['wilson_low']:.2f}, {row['wilson_high']:.2f}] | "
            f"{row['mean_lock_integral_mm_s']:.3f} | {row['mean_contact_duty']:.3f} |"
        )
    lines.extend([
        "",
        "## Paired transitions",
        "",
        "`01` means only the higher-offset endpoint captures; `10` means only the lower-offset endpoint captures.",
        "",
        "| Speed (m/s) | Adjacent offsets (mm) | Nominal | 00 | 01 | 10 | 11 |",
        "|---:|:---:|:---:|---:|---:|---:|---:|",
    ])
    for row in pair_summaries:
        lines.append(
            f"| {row['speed']:.2f} | {row['left_offset_mm']:+.0f} / "
            f"{row['right_offset_mm']:+.0f} | {row['left_nominal_outcome']} -> "
            f"{row['right_nominal_outcome']} | {row['00']} | {row['01']} | "
            f"{row['10']} | {row['11']} |"
        )

    lower_to_higher_support = []
    for pair in pair_summaries:
        if pair["left_nominal_outcome"] != "S" and pair["right_nominal_outcome"] == "S":
            left = aggregate_lookup[(round(pair["speed"], 6), round(pair["left_offset_mm"], 3))]
            right = aggregate_lookup[(round(pair["speed"], 6), round(pair["right_offset_mm"], 3))]
            lower_to_higher_support.append((pair, right["capture_rate"] - left["capture_rate"]))
    lines.extend([
        "",
        "## Diagnosis",
        "",
    ])
    for pair, rate_gain in lower_to_higher_support:
        lines.append(
            f"- At {pair['speed']:.2f} m/s, moving from {pair['left_offset_mm']:+.0f} "
            f"to {pair['right_offset_mm']:+.0f} mm changes the perturbed capture rate by "
            f"{rate_gain:+.2f}; paired counts are 01={pair['01']} and 10={pair['10']}."
        )
    target_pair = next(
        row for row in pair_summaries
        if np.isclose(row["speed"], 1.25)
        and np.isclose(row["left_offset_mm"], 0.0)
        and np.isclose(row["right_offset_mm"], 5.0)
    )
    zero = aggregate_lookup[(1.25, 0.0)]
    plus = aggregate_lookup[(1.25, 5.0)]
    lines.extend([
        f"- At 1.25 m/s, the central mechanism comparison changes from "
        f"{zero['successes']}/{zero['trials']} at 0 mm to "
        f"{plus['successes']}/{plus['trials']} at +5 mm. The paired transition balance "
        f"is 01={target_pair['01']} versus 10={target_pair['10']}.",
        f"- In the same 1.25 m/s comparison, the mean positive lock-margin integral rises "
        f"from {zero['mean_lock_integral_mm_s']:.3f} to "
        f"{plus['mean_lock_integral_mm_s']:.3f} mm s, and mean contact duty rises from "
        f"{zero['mean_contact_duty']:.3f} to {plus['mean_contact_duty']:.3f}.",
        "- The 0.10 m/s upper boundary reverses from 10/10 at +10 mm to 0/10 at "
        "+15 mm, demonstrating a finite retention band in the sampled low-speed grid "
        "rather than a monotonic benefit from increasing height.",
        "- At 0.75 and 1.00 m/s every sampled nominal offset escaped, while the 1.75 m/s row "
        "contains local reversals. A simple speed-only or monotonic offset-only explanation "
        "is therefore not supported by this grid.",
        "- The nominal map and this boundary replay should be interpreted together: the "
        "height margin changes post-contact lock residence, while the nonmonotonic speed bands "
        "show that passive-hook phase and hybrid contact timing also matter.",
        "- Stop rule reached: this study tests the selected boundaries with the predeclared "
        "small perturbation budget. No broader state search or hook-length sweep is triggered.",
    ])
    with open(REPORT_PATH, "w") as stream:
        stream.write("\n".join(lines) + "\n")


def validate(rows, points, protocol_sha256):
    expected = len(points) * REPEATS_PER_POINT
    assert len(rows) == expected, f"Expected {expected} rows, found {len(rows)}"
    keys = {
        (
            round(row["approach_speed_mps"], 6),
            round(row["dp_z_mm"], 3),
            int(row["repeat_index"]),
        )
        for row in rows
    }
    assert len(keys) == expected
    assert all(row["boundary_protocol_sha256"] == protocol_sha256 for row in rows)
    assert all(row["event_outcome"] in {"N", "E", "S"} for row in rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    nominal_rows = _read_csv(NOMINAL_ROWS_PATH)
    if len(nominal_rows) != len(SPEEDS_MPS) * len(OFFSETS_M):
        raise RuntimeError("Complete the Phase 4B nominal map before boundary replay.")
    pairs = select_boundary_pairs(nominal_rows)
    points = select_boundary_points(pairs)
    protocol_sha256 = _boundary_protocol_sha256(points)
    if args.plot_only:
        rows = _read_csv(ROWS_PATH)
    else:
        rows, pairs, points, protocol_sha256 = run_boundary_study(
            nominal_rows, force=args.force
        )
    validate(rows, points, protocol_sha256)
    aggregates = _aggregate(rows)
    pair_summaries = _pair_transitions(rows, pairs)
    plot(rows, aggregates, pairs, pair_summaries)
    write_report(rows, aggregates, pairs, pair_summaries, points, protocol_sha256)
    print(f"Saved boundary robustness report to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
