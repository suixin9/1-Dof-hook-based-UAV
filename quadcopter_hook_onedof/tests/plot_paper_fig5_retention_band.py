"""Generate paper Fig. 5: representative evidence for a finite retention band."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
DEFAULT_OUTPUT_DIR = HERE / "results"
TRACE_ROWS_PATH = DATA_DIR / "phase4b_speed_offset_traces.csv"
BOUNDARY_ROWS_PATH = DATA_DIR / "phase4b_boundary_robustness_rows.csv"
OUTPUT_STEM = "fig5_speed_dependent_retention_band"

REPRESENTATIVE_PAIRS = (
    (0.50, 0.0, 5.0),
    (1.25, 0.0, 5.0),
    (1.75, 5.0, 10.0),
    (0.10, 10.0, 15.0),
)
CENTRAL_SPEED = 1.25
CENTRAL_OFFSETS_MM = (0.0, 5.0)

COLOR_BLUE = "#0072B2"
COLOR_GREEN = "#009E73"
COLOR_ORANGE = "#D55E00"
COLOR_TEXT = "#202020"
COLOR_GRID = "#D9D9D9"


def configure_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
        "mathtext.fontset": "stix",
        "font.size": 8.0,
        "axes.labelsize": 8.0,
        "axes.titlesize": 8.0,
        "axes.linewidth": 0.7,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "legend.fontsize": 6.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def value(row, name):
    return float(row[name])


def add_panel_label(fig, ax, label, y):
    bounds = ax.get_position()
    fig.text(
        0.5 * (bounds.x0 + bounds.x1), y, label, ha="center", va="top",
        fontsize=8.5, fontweight="bold", color=COLOR_TEXT,
    )


def aligned_panel_label_y(fig, axes, pad=0.012):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    return min(
        axis.get_tightbbox(renderer).transformed(fig.transFigure.inverted()).y0
        for axis in axes
    ) - pad


def wilson_interval(successes, trials, z=1.96):
    rate = successes / trials
    denominator = 1.0 + z * z / trials
    center = (rate + z * z / (2.0 * trials)) / denominator
    half_width = z * np.sqrt(
        rate * (1.0 - rate) / trials + z * z / (4.0 * trials * trials)
    ) / denominator
    return rate, max(0.0, center - half_width), min(1.0, center + half_width)


def condition_rows(rows, speed, offset):
    return sorted(
        [
            row for row in rows
            if np.isclose(value(row, "approach_speed_mps"), speed)
            and np.isclose(value(row, "dp_z_mm"), offset)
        ],
        key=lambda row: int(row["repeat_index"]),
    )


def validate(trace_rows, boundary_rows):
    if len(boundary_rows) != 150:
        raise RuntimeError(f"Expected 150 boundary rows, found {len(boundary_rows)}.")
    expected_successes = ((0, 10), (4, 10), (4, 10), (10, 0))
    for (speed, lower_offset, higher_offset), expected in zip(
        REPRESENTATIVE_PAIRS, expected_successes
    ):
        lower = condition_rows(boundary_rows, speed, lower_offset)
        higher = condition_rows(boundary_rows, speed, higher_offset)
        if len(lower) != 10 or len(higher) != 10:
            raise RuntimeError(
                f"Incomplete boundary pair at {speed:.2f} m/s: "
                f"{lower_offset:+.0f}/{higher_offset:+.0f} mm."
            )
        if [row["repeat_index"] for row in lower] != [
            row["repeat_index"] for row in higher
        ]:
            raise RuntimeError("Representative boundary rows are not paired.")
        observed = (
            sum(row["event_outcome"] == "S" for row in lower),
            sum(row["event_outcome"] == "S" for row in higher),
        )
        if observed != expected:
            raise RuntimeError(
                f"Unexpected capture counts at {speed:.2f} m/s: {observed}."
            )
    central_lower = condition_rows(
        boundary_rows, CENTRAL_SPEED, CENTRAL_OFFSETS_MM[0]
    )
    central_higher = condition_rows(
        boundary_rows, CENTRAL_SPEED, CENTRAL_OFFSETS_MM[1]
    )
    paired_integral_changes = [
        value(higher, "d_lock_positive_integral_m_s")
        - value(lower, "d_lock_positive_integral_m_s")
        for lower, higher in zip(central_lower, central_higher)
    ]
    if not all(change > 0.0 for change in paired_integral_changes):
        raise RuntimeError("The central paired lock-integral claim is not satisfied.")
    trace_conditions = {
        round(value(row, "dp_z_mm"), 3)
        for row in trace_rows
        if np.isclose(value(row, "approach_speed_mps"), CENTRAL_SPEED)
    }
    if not {0.0, 5.0, 10.0}.issubset(trace_conditions):
        raise RuntimeError("The 1.25 m/s lock-margin traces are incomplete.")


def boundary_statistics(rows):
    statistics = []
    for speed, lower_offset, higher_offset in REPRESENTATIVE_PAIRS:
        endpoints = []
        for offset in (lower_offset, higher_offset):
            selected = condition_rows(rows, speed, offset)
            successes = sum(row["event_outcome"] == "S" for row in selected)
            rate, low, high = wilson_interval(successes, len(selected))
            endpoints.append({
                "offset": offset,
                "successes": successes,
                "trials": len(selected),
                "rate": rate,
                "low": low,
                "high": high,
            })
        statistics.append({
            "speed": speed,
            "lower": endpoints[0],
            "higher": endpoints[1],
        })
    return statistics


def draw_boundary_comparisons(ax, rows):
    statistics = boundary_statistics(rows)
    y_positions = np.arange(len(statistics), dtype=float)
    for index, group in enumerate(statistics):
        lower = group["lower"]
        higher = group["higher"]
        connector_color = (
            COLOR_GREEN if higher["rate"] >= lower["rate"] else COLOR_ORANGE
        )
        ax.plot(
            [lower["rate"], higher["rate"]], [index, index],
            color=connector_color, linewidth=1.25, zorder=1,
        )
        for endpoint, marker_face, vertical_offset in (
            (lower, "white", -0.16),
            (higher, COLOR_BLUE, 0.16),
        ):
            rate = endpoint["rate"]
            ax.errorbar(
                rate, index,
                xerr=np.asarray([[rate - endpoint["low"]], [endpoint["high"] - rate]]),
                fmt="none", ecolor="#555555", elinewidth=0.75,
                capsize=2.0, capthick=0.75, zorder=2,
            )
            ax.scatter(
                rate, index, marker="o", s=27, facecolor=marker_face,
                edgecolor=COLOR_BLUE, linewidth=0.9, zorder=3,
            )
            ax.text(
                rate, index + vertical_offset,
                f"{endpoint['successes']}/{endpoint['trials']}",
                ha="center", va="center", fontsize=5.9, color=COLOR_TEXT,
            )

    labels = [
        f"{group['speed']:.2f} m s$^{{-1}}$\n"
        f"{group['lower']['offset']:+.0f}$\\to$"
        f"{group['higher']['offset']:+.0f} mm"
        for group in statistics
    ]
    ax.axhline(2.5, color="#BBBBBB", linewidth=0.6, linestyle=(0, (2, 2)))
    ax.text(
        0.98, 3.32, "finite-band reversal", fontsize=5.8,
        color=COLOR_ORANGE, ha="right", va="bottom",
    )
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.48, len(statistics) - 0.52)
    ax.invert_yaxis()
    ax.set_yticks(y_positions)
    ax.set_yticklabels(labels)
    ax.set_xticks(np.linspace(0.0, 1.0, 3))
    ax.set_xlabel("Sustained-capture rate")
    ax.set_title("Representative boundary comparisons", pad=4.0)
    ax.grid(axis="x", color=COLOR_GRID, linewidth=0.5, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def draw_lock_traces(ax, rows):
    styles = {
        0.0: (COLOR_ORANGE, "0 mm (escape)", "-"),
        5.0: (COLOR_BLUE, "+5 mm (sustained)", "--"),
        10.0: (COLOR_GREEN, "+10 mm (sustained)", "-"),
    }
    for offset in (0.0, 5.0, 10.0):
        selected = [
            row for row in rows
            if np.isclose(value(row, "approach_speed_mps"), CENTRAL_SPEED)
            and np.isclose(value(row, "dp_z_mm"), offset)
        ]
        selected.sort(key=lambda row: value(row, "time_from_first_contact_s"))
        color, label, linestyle = styles[offset]
        ax.plot(
            [value(row, "time_from_first_contact_s") for row in selected],
            [1000.0 * value(row, "d_lock_m") for row in selected],
            color=color, linestyle=linestyle, linewidth=1.15, label=label,
        )
    ax.axhline(0.0, color="#555555", linestyle=(0, (3, 2)), linewidth=0.75)
    ax.axvline(0.0, color="#777777", linestyle=":", linewidth=0.7)
    ax.text(0.010, 17.2, "first contact", fontsize=6.1, color="#666666",
            ha="left", va="top")
    ax.text(0.57, 0.8, r"$d_{\rm lock}=0$", fontsize=5.9, color="#666666",
            ha="right", va="bottom")
    ax.set_xlim(-0.05, 0.60)
    ax.set_ylim(-31.5, 18.5)
    ax.set_xlabel(r"Time from first contact $t-t_c$ (s)")
    ax.set_ylabel(r"Lock margin $d_{\rm lock}$ (mm)")
    ax.set_title(r"Lock-margin evolution at $1.25$ m s$^{-1}$", pad=4.0)
    ax.grid(axis="y", color=COLOR_GRID, linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.16))


def draw_paired_lock_integral(ax, rows):
    lower = condition_rows(rows, CENTRAL_SPEED, CENTRAL_OFFSETS_MM[0])
    higher = condition_rows(rows, CENTRAL_SPEED, CENTRAL_OFFSETS_MM[1])
    lower_values = np.asarray([
        1000.0 * value(row, "d_lock_positive_integral_m_s") for row in lower
    ])
    higher_values = np.asarray([
        1000.0 * value(row, "d_lock_positive_integral_m_s") for row in higher
    ])
    jitter = np.linspace(-0.028, 0.028, len(lower_values))
    for index, (left_value, right_value) in enumerate(zip(lower_values, higher_values)):
        x_pair = np.asarray([0.0, 1.0]) + jitter[index]
        ax.plot(x_pair, [left_value, right_value], color="#A5A5A5",
                linewidth=0.65, alpha=0.85, zorder=1)
        colors = [
            COLOR_GREEN if lower[index]["event_outcome"] == "S" else COLOR_ORANGE,
            COLOR_GREEN if higher[index]["event_outcome"] == "S" else COLOR_ORANGE,
        ]
        ax.scatter(x_pair, [left_value, right_value], s=15, color=colors,
                   edgecolor="white", linewidth=0.25, zorder=2)

    means = np.asarray([np.mean(lower_values), np.mean(higher_values)])
    ax.plot([0.0, 1.0], means, color=COLOR_BLUE, linewidth=1.3, zorder=3)
    ax.scatter([0.0, 1.0], means, marker="D", s=30, color=COLOR_BLUE,
               edgecolor="black", linewidth=0.4, zorder=4)
    for x_position, mean in enumerate(means):
        ax.text(
            x_position, mean + 0.34, f"mean {mean:.2f}",
            ha="center", va="bottom", fontsize=6.0, color=COLOR_BLUE,
        )
    ax.text(
        0.04, 0.96, "10 paired perturbations", transform=ax.transAxes,
        ha="left", va="top", fontsize=6.0, color="#555555",
    )
    ax.set_xlim(-0.22, 1.22)
    ax.set_ylim(0.0, 8.0)
    ax.set_xticks((0.0, 1.0))
    ax.set_xticklabels(("0 mm", "+5 mm"))
    ax.set_ylabel(r"Positive lock integral $I_{\rm lock}^{+}$ (mm s)")
    ax.set_title(r"Paired lock residence at $1.25$ m s$^{-1}$", pad=4.0)
    ax.grid(axis="y", color=COLOR_GRID, linewidth=0.5, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        handles=[
            Line2D([0], [0], marker="o", linestyle="none", color=COLOR_ORANGE,
                   label="Escape"),
            Line2D([0], [0], marker="o", linestyle="none", color=COLOR_GREEN,
                   label="Sustained"),
            Line2D([0], [0], marker="D", linestyle="-", color=COLOR_BLUE,
                   label="Mean"),
        ],
        frameon=False, loc="lower right", handlelength=1.5,
    )


def save_figure(fig, output_stem):
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.025)
    fig.savefig(
        output_stem.with_suffix(".png"), dpi=600, bbox_inches="tight",
        pad_inches=0.025,
    )


def make_composite(trace_rows, boundary_rows, output_dir):
    fig = plt.figure(figsize=(7.16, 2.62))
    grid = fig.add_gridspec(
        1, 3, width_ratios=(1.04, 1.30, 0.96), left=0.105, right=0.995,
        bottom=0.28, top=0.92, wspace=0.43,
    )
    axes = [fig.add_subplot(grid[0, index]) for index in range(3)]
    draw_boundary_comparisons(axes[0], boundary_rows)
    draw_lock_traces(axes[1], trace_rows)
    draw_paired_lock_integral(axes[2], boundary_rows)
    panel_label_y = aligned_panel_label_y(fig, axes)
    for axis, label in zip(axes, ("(a)", "(b)", "(c)")):
        add_panel_label(fig, axis, label, panel_label_y)
    save_figure(fig, output_dir / OUTPUT_STEM)
    plt.close(fig)


def make_individual_panels(trace_rows, boundary_rows, output_dir):
    specifications = (
        ("a", (3.45, 2.75), lambda ax: draw_boundary_comparisons(ax, boundary_rows)),
        ("b", (3.55, 2.75), lambda ax: draw_lock_traces(ax, trace_rows)),
        ("c", (3.15, 2.75), lambda ax: draw_paired_lock_integral(ax, boundary_rows)),
    )
    for suffix, size, draw in specifications:
        fig, ax = plt.subplots(figsize=size)
        fig.subplots_adjust(left=0.22, right=0.98, bottom=0.28, top=0.90)
        draw(ax)
        add_panel_label(fig, ax, f"({suffix})", aligned_panel_label_y(fig, [ax]))
        save_figure(fig, output_dir / f"{OUTPUT_STEM}_{suffix}")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--composite-only", action="store_true")
    args = parser.parse_args()

    configure_style()
    trace_rows = read_rows(TRACE_ROWS_PATH)
    boundary_rows = read_rows(BOUNDARY_ROWS_PATH)
    validate(trace_rows, boundary_rows)
    make_composite(trace_rows, boundary_rows, args.output_dir)
    if not args.composite_only:
        make_individual_panels(trace_rows, boundary_rows, args.output_dir)
    print(f"Saved redesigned paper Fig. 5 to {args.output_dir / OUTPUT_STEM}.pdf")


if __name__ == "__main__":
    main()
