"""Generate paper Fig. 7: independent multi-speed final evaluation."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np


HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
DEFAULT_OUTPUT_DIR = HERE / "results"
OUTCOMES_PATH = DATA_DIR / "phase3_final_outcomes.csv"
OUTPUT_STEM = "fig7_independent_multispeed_evaluation"

METHODS = ("COM+Offset", "HT-Point", "HT-Offset")
DISPLAY_NAMES = {
    "COM+Offset": "COM+Offset",
    "HT-Point": "HT-Point",
    "HT-Offset": "HT-Margin",
}
METHOD_COLORS = {
    "COM+Offset": "#777777",
    "HT-Point": "#0072B2",
    "HT-Offset": "#009E73",
}
METHOD_HATCHES = {
    "COM+Offset": "...",
    "HT-Point": "///",
    "HT-Offset": "\\\\\\",
}
SPEEDS = (1.25, 1.50, 1.75)
COLOR_TEXT = "#202020"
COLOR_GRID = "#D9D9D9"


def method_legend_handles():
    return [
        Patch(
            facecolor=METHOD_COLORS[method], edgecolor="black",
            hatch=METHOD_HATCHES[method], label=DISPLAY_NAMES[method],
        )
        for method in METHODS
    ]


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
        "legend.fontsize": 6.8,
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


def validate(rows):
    if len(rows) != 480:
        raise RuntimeError(f"Expected 480 independent outcomes, found {len(rows)}.")
    methods = {row["method"] for row in rows}
    if methods != {"COM+Offset", "HT-Point", "HT-Offset", "HT-Retention"}:
        raise RuntimeError(f"Unexpected final-evaluation methods: {methods}.")
    for speed in SPEEDS:
        for method in methods:
            selected = [
                row for row in rows
                if row["method"] == method
                and np.isclose(value(row, "task_approach_speed"), speed)
            ]
            if len(selected) != 40:
                raise RuntimeError(f"Expected 40 rows for {speed}/{method}.")
    expected_successes = {"COM+Offset": 18, "HT-Point": 73, "HT-Offset": 119}
    for method, expected in expected_successes.items():
        observed = sum(
            row["event_outcome"] == "S" for row in rows if row["method"] == method
        )
        if observed != expected:
            raise RuntimeError(f"Unexpected pooled success count for {method}: {observed}.")


def capture_statistics(rows):
    statistics = []
    groups = list(SPEEDS) + ["Pooled"]
    for method in METHODS:
        for group in groups:
            selected = [row for row in rows if row["method"] == method]
            if group != "Pooled":
                selected = [
                    row for row in selected
                    if np.isclose(value(row, "task_approach_speed"), group)
                ]
            successes = sum(row["event_outcome"] == "S" for row in selected)
            rate, low, high = wilson_interval(successes, len(selected))
            statistics.append({
                "method": method, "group": group, "successes": successes,
                "trials": len(selected), "rate": rate, "low": low, "high": high,
            })
    return statistics


def draw_capture_rates(ax, rows):
    statistics = capture_statistics(rows)
    groups = list(SPEEDS) + ["Pooled"]
    x = np.asarray([0.0, 1.0, 2.0, 3.35])
    width = 0.23
    for method_index, method in enumerate(METHODS):
        selected = [item for item in statistics if item["method"] == method]
        positions = x + (method_index - 1) * width
        rates = np.asarray([item["rate"] for item in selected])
        low = np.asarray([item["low"] for item in selected])
        high = np.asarray([item["high"] for item in selected])
        ax.bar(
            positions, rates, width=width, color=METHOD_COLORS[method],
            edgecolor="black", linewidth=0.55, hatch=METHOD_HATCHES[method],
            label=DISPLAY_NAMES[method], zorder=2,
        )
        ax.errorbar(
            positions, rates, yerr=np.vstack((rates - low, high - rates)),
            fmt="none", ecolor="black", elinewidth=0.7, capsize=1.8,
            capthick=0.7, zorder=3,
        )
        pooled = selected[-1]
        ax.text(
            positions[-1], min(1.075, pooled["high"] + 0.025),
            f"{100.0 * pooled['rate']:.1f}%", ha="center", va="bottom",
            fontsize=6.3, color=COLOR_TEXT,
        )
        if method == "COM+Offset":
            for position, item in zip(positions[:2], selected[:2]):
                ax.text(
                    position, item["high"] + 0.018, "0/40",
                    ha="center", va="bottom", fontsize=5.9, color="#555555",
                )
    ax.axvline(2.68, color="#BBBBBB", linestyle=(0, (2, 2)), linewidth=0.65)
    ax.set_xlim(-0.55, 3.90)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{speed:.2f}" for speed in SPEEDS] + ["Pooled"])
    ax.set_ylim(0.0, 1.13)
    ax.set_xlabel(r"Approach speed $v_{\rm app}$ (m s$^{-1}$)")
    ax.set_ylabel("Sustained-capture rate")
    ax.set_title("Independent multi-speed capture reliability", pad=4.0)
    ax.grid(axis="y", color=COLOR_GRID, linewidth=0.5, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def successful_values(rows, method, metric):
    return np.asarray([
        value(row, metric) for row in rows
        if row["method"] == method
        and row["event_outcome"] == "S"
        and np.isfinite(value(row, metric))
    ])


def draw_quality_boxplot(ax, rows, metric, ylabel, title, decimals):
    values = [successful_values(rows, method, metric) for method in METHODS]
    labels = [
        f"{DISPLAY_NAMES[method]}\n$n={len(data)}$"
        for method, data in zip(METHODS, values)
    ]
    boxes = ax.boxplot(
        values, labels=labels,
        patch_artist=True, showfliers=False, widths=0.58,
        medianprops={"color": "black", "linewidth": 1.0},
        whiskerprops={"linewidth": 0.75}, capprops={"linewidth": 0.75},
        boxprops={"linewidth": 0.75},
    )
    for patch, method in zip(boxes["boxes"], METHODS):
        patch.set_facecolor(METHOD_COLORS[method])
        patch.set_hatch(METHOD_HATCHES[method])
        patch.set_alpha(0.82)
    for position, data in enumerate(values, start=1):
        median = float(np.median(data))
        ax.text(
            position + 0.31, median, f"{median:.{decimals}f}",
            ha="left", va="center", fontsize=6.2, color=COLOR_TEXT,
        )
    ax.set_ylabel(ylabel)
    ax.set_title(title, pad=4.0)
    ax.tick_params(axis="x", rotation=13, labelsize=6.4)
    ax.grid(axis="y", color=COLOR_GRID, linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def save_figure(fig, output_stem):
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.025)
    fig.savefig(
        output_stem.with_suffix(".png"), dpi=600, bbox_inches="tight",
        pad_inches=0.025,
    )


def make_composite(rows, output_dir):
    fig = plt.figure(figsize=(7.16, 2.72))
    grid = fig.add_gridspec(
        1, 3, width_ratios=(1.30, 1.0, 1.0), left=0.075, right=0.995,
        bottom=0.27, top=0.82, wspace=0.38,
    )
    axes = [fig.add_subplot(grid[0, index]) for index in range(3)]
    draw_capture_rates(axes[0], rows)
    draw_quality_boxplot(
        axes[1], rows, "s_win", r"Swing metric $S_{\rm win}$",
        "Successful-trial swing", 3,
    )
    draw_quality_boxplot(
        axes[2], rows, "force_peak", r"Peak hook-tip constraint load $F_{\rm peak}$ (N)",
        "Successful-trial contact load", 3,
    )
    fig.legend(
        handles=method_legend_handles(), frameon=False, ncol=3,
        loc="upper center", bbox_to_anchor=(0.5, 0.985),
        bbox_transform=fig.transFigure, handlelength=1.5, columnspacing=1.2,
    )
    panel_label_y = aligned_panel_label_y(fig, axes)
    for axis, label in zip(axes, ("(a)", "(b)", "(c)")):
        add_panel_label(fig, axis, label, panel_label_y)
    save_figure(fig, output_dir / OUTPUT_STEM)
    plt.close(fig)


def make_individual_panels(rows, output_dir):
    specifications = (
        ("a", (3.65, 2.65), lambda ax: draw_capture_rates(ax, rows)),
        ("b", (3.05, 2.65), lambda ax: draw_quality_boxplot(
            ax, rows, "s_win", r"Swing metric $S_{\rm win}$",
            "Successful-trial swing", 3,
        )),
        ("c", (3.05, 2.65), lambda ax: draw_quality_boxplot(
            ax, rows, "force_peak", r"Peak hook-tip constraint load $F_{\rm peak}$ (N)",
            "Successful-trial contact load", 3,
        )),
    )
    for suffix, size, draw in specifications:
        fig, ax = plt.subplots(figsize=size)
        fig.subplots_adjust(left=0.19, right=0.98, bottom=0.29, top=0.80)
        draw(ax)
        if suffix == "a":
            fig.legend(
                handles=method_legend_handles(), frameon=False, ncol=3,
                loc="upper center", bbox_to_anchor=(0.5, 0.985),
                bbox_transform=fig.transFigure, handlelength=1.5,
            )
        add_panel_label(fig, ax, f"({suffix})", aligned_panel_label_y(fig, [ax]))
        save_figure(fig, output_dir / f"{OUTPUT_STEM}_{suffix}")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--composite-only", action="store_true")
    args = parser.parse_args()

    configure_style()
    rows = read_rows(OUTCOMES_PATH)
    validate(rows)
    make_composite(rows, args.output_dir)
    if not args.composite_only:
        make_individual_panels(rows, args.output_dir)
    print(f"Saved paper Fig. 7 to {args.output_dir / OUTPUT_STEM}.pdf")


if __name__ == "__main__":
    main()
