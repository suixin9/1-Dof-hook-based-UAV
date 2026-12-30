"""Generate the paper figure for the passive-hook contact-phase study.

This script only reads frozen Phase-4C CSV files. It does not rerun or modify
any simulation. Each panel has its own drawing function so that the composite
figure and individual panels can be revised independently.
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np


HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
DEFAULT_OUTPUT_DIR = HERE / "results"

CONTROLLED_SWEEP_PATH = DATA_DIR / "phase4c_controlled_phase_sweep_rows.csv"
PHASE_REPEAT_PATH = DATA_DIR / "phase4c_phase_repeat_rows.csv"
OUTPUT_STEM = "fig6_passive_hook_contact_phase"

COLOR_SUCCESS = "#009E73"
COLOR_ESCAPE = "#D55E00"
COLOR_BAR = "#7895A6"
COLOR_TEXT = "#202020"
COLOR_GRID = "#D9D9D9"
COLOR_LIGHT = "#F2F2F2"


def configure_style():
    """Apply a compact IEEE/T-RO-compatible Matplotlib style."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
        "mathtext.fontset": "stix",
        "font.size": 8.0,
        "axes.labelsize": 8.0,
        "axes.titlesize": 8.0,
        "axes.linewidth": 0.7,
        "axes.edgecolor": COLOR_TEXT,
        "axes.labelcolor": COLOR_TEXT,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "xtick.color": COLOR_TEXT,
        "ytick.color": COLOR_TEXT,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "legend.fontsize": 7.0,
        "lines.linewidth": 1.1,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def as_float(row, name):
    return float(row[name])


def is_success(row):
    return row["event_outcome"] == "S"


def wilson_interval(successes, trials, z=1.96):
    rate = successes / trials
    denominator = 1.0 + z * z / trials
    center = (rate + z * z / (2.0 * trials)) / denominator
    half_width = z * np.sqrt(
        rate * (1.0 - rate) / trials + z * z / (4.0 * trials * trials)
    ) / denominator
    return rate, max(0.0, center - half_width), min(1.0, center + half_width)


def add_panel_label(fig, ax, label, y=0.015):
    """Place a panel label below the complete subplot contents."""
    bounds = ax.get_position()
    fig.text(
        0.5 * (bounds.x0 + bounds.x1), y, label,
        ha="center", va="bottom", fontsize=8.5, fontweight="bold",
        color=COLOR_TEXT,
    )


def draw_phase_intervention(ax, rows):
    """Panel (a): realized contact phase versus lock-margin residence."""
    rows = [row for row in rows if row["event_outcome"] in {"S", "E"}]

    for outcome, marker, color, size, zorder in (
        ("E", "x", COLOR_ESCAPE, 28, 3),
        ("S", "o", COLOR_SUCCESS, 34, 4),
    ):
        selected = [row for row in rows if row["event_outcome"] == outcome]
        x = [as_float(row, "contact_phase_deg") for row in selected]
        y = [1000.0 * as_float(row, "d_lock_positive_integral_m_s") for row in selected]
        if marker == "o":
            ax.scatter(
                x, y, marker=marker, s=size, facecolor=color, edgecolor="black",
                linewidth=0.45, zorder=zorder,
            )
        else:
            ax.scatter(
                x, y, marker=marker, s=size, color=color, linewidth=1.1,
                zorder=zorder,
            )

    ax.axvline(90.0, color="#808080", linestyle=(0, (2.0, 2.0)), linewidth=0.8)
    ax.text(
        90.7, 6.63, "descriptive\nsplit", color="#666666", fontsize=6.2,
        ha="left", va="top", linespacing=0.95,
    )
    ax.set_xlim(74.0, 116.0)
    ax.set_ylim(0.0, 6.8)
    ax.set_xticks([75, 85, 95, 105, 115])
    ax.set_xlabel(r"Realized contact phase $\phi_c$ (deg)")
    ax.set_ylabel(r"$I_{\rm lock}^{+}$ (mm s)")
    ax.set_title("Controlled nominal phase sweep", pad=4.0)
    ax.grid(axis="y", color=COLOR_GRID, linewidth=0.5, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    handles = [
        Line2D(
            [0], [0], marker="o", linestyle="none", markersize=4.7,
            markerfacecolor=COLOR_SUCCESS, markeredgecolor="black",
            markeredgewidth=0.45, label="Sustained",
        ),
        Line2D(
            [0], [0], marker="x", linestyle="none", markersize=4.8,
            color=COLOR_ESCAPE, markeredgewidth=1.0, label="Escape",
        ),
    ]
    ax.legend(
        handles=handles, loc="upper right", frameon=False, handletextpad=0.35,
        borderpad=0.1, labelspacing=0.3,
    )


def phase_bin_statistics(rows):
    bins = [
        (r"$\phi_c\leq90^\circ$", lambda phase: phase <= 90.0),
        (r"$\phi_c>90^\circ$", lambda phase: phase > 90.0),
    ]
    result = []
    for label, predicate in bins:
        selected = [row for row in rows if predicate(as_float(row, "contact_phase_deg"))]
        successes = sum(is_success(row) for row in selected)
        rate, low, high = wilson_interval(successes, len(selected))
        result.append({
            "label": label,
            "successes": successes,
            "trials": len(selected),
            "rate": rate,
            "low": low,
            "high": high,
        })
    return result


def draw_local_capture_rate(ax, rows):
    """Panel (b): descriptive local phase-bin capture rates with Wilson CIs."""
    statistics = phase_bin_statistics(rows)
    x = np.arange(len(statistics), dtype=float)
    rates = np.asarray([item["rate"] for item in statistics])
    lower = rates - np.asarray([item["low"] for item in statistics])
    upper = np.asarray([item["high"] for item in statistics]) - rates

    bars = ax.bar(
        x, rates, width=0.46, color=[COLOR_BAR, COLOR_BAR], edgecolor="black",
        linewidth=0.7, zorder=2,
    )
    for bar, hatch in zip(bars, ("///", "...")):
        bar.set_hatch(hatch)
    ax.errorbar(
        x, rates, yerr=np.vstack((lower, upper)), fmt="none", ecolor="black",
        elinewidth=0.8, capsize=2.5, capthick=0.8, zorder=4,
    )
    for bar, item in zip(bars, statistics):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            min(0.91, item["high"] + 0.055),
            f"{item['successes']}/{item['trials']}",
            ha="center", va="bottom", fontsize=7.2, color=COLOR_TEXT,
        )

    ax.set_ylim(0.0, 1.0)
    ax.set_yticks(np.linspace(0.0, 1.0, 5))
    ax.set_xticks(x, [item["label"] for item in statistics])
    ax.set_ylabel("Sustained-capture rate")
    ax.set_title("Perturbed phase repeats", pad=4.0)
    ax.grid(axis="y", color=COLOR_GRID, linewidth=0.5, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.text(
        0.5, 0.98, "Local controlled condition only", transform=ax.transAxes,
        ha="center", va="top", fontsize=6.4, color="#555555", style="italic",
    )


def add_box(ax, xy, width, height, text, facecolor="white", edgecolor="#4A4A4A",
            fontsize=6.8, linewidth=0.7):
    patch = Rectangle(
        xy, width, height, transform=ax.transAxes, facecolor=facecolor,
        edgecolor=edgecolor, linewidth=linewidth, zorder=2,
    )
    ax.add_patch(patch)
    ax.text(
        xy[0] + width / 2.0, xy[1] + height / 2.0, text,
        transform=ax.transAxes, ha="center", va="center", fontsize=fontsize,
        color=COLOR_TEXT, linespacing=1.15, zorder=3,
    )
    return patch


def add_arrow(ax, start, end, color="#555555", connectionstyle="arc3"):
    arrow = FancyArrowPatch(
        start, end, transform=ax.transAxes, arrowstyle="-|>", mutation_scale=7,
        linewidth=0.75, color=color, connectionstyle=connectionstyle, zorder=1,
    )
    ax.add_patch(arrow)


def draw_mechanism_chain(ax):
    """Panel (c): experimentally supported mechanism summary."""
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    add_box(
        ax, (0.02, 0.80), 0.43, 0.13,
        "Approach condition\n" + r"$(v_{\rm app},\Delta z)$",
        facecolor="#EAF3F8",
    )
    add_box(
        ax, (0.55, 0.80), 0.43, 0.13,
        "Passive-hook state\n" + r"$(\beta_c,\dot{\beta}_c)$",
        facecolor="#F8F1DF",
    )
    add_box(
        ax, (0.21, 0.53), 0.58, 0.13,
        "First-contact relative motion\n" + r"$(v_{n,c},v_{t,c})$",
        facecolor=COLOR_LIGHT, fontsize=6.2,
    )
    add_box(
        ax, (0.23, 0.31), 0.54, 0.12,
        "Post-contact lock evolution\n" + r"$d_{\rm lock}(t)$",
        facecolor=COLOR_LIGHT, fontsize=6.2,
    )
    add_box(
        ax, (0.04, 0.08), 0.40, 0.10, "Sustained capture",
        facecolor="#E3F3ED", edgecolor=COLOR_SUCCESS, fontsize=6.5,
    )
    add_box(
        ax, (0.56, 0.08), 0.40, 0.10, "Escape",
        facecolor="#F9E8DF", edgecolor=COLOR_ESCAPE, fontsize=6.5,
    )

    add_arrow(ax, (0.235, 0.80), (0.39, 0.66))
    add_arrow(ax, (0.765, 0.80), (0.61, 0.66))
    add_arrow(ax, (0.50, 0.53), (0.50, 0.43))
    add_arrow(ax, (0.43, 0.31), (0.27, 0.18), color=COLOR_SUCCESS)
    add_arrow(ax, (0.57, 0.31), (0.73, 0.18), color=COLOR_ESCAPE)


def save_figure(fig, output_stem):
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        output_stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.025,
    )
    fig.savefig(
        output_stem.with_suffix(".png"), dpi=600, bbox_inches="tight",
        pad_inches=0.025,
    )


def make_composite(controlled_rows, repeat_rows, output_dir):
    fig = plt.figure(figsize=(7.16, 2.45))
    grid = fig.add_gridspec(
        1, 3, width_ratios=(1.42, 0.82, 1.28),
        left=0.075, right=0.995, bottom=0.25, top=0.98, wspace=0.42,
    )
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[0, 2])

    draw_phase_intervention(ax_a, controlled_rows)
    draw_local_capture_rate(ax_b, repeat_rows)
    draw_mechanism_chain(ax_c)
    for axis, label in ((ax_a, "(a)"), (ax_b, "(b)"), (ax_c, "(c)")):
        add_panel_label(fig, axis, label)
    save_figure(fig, output_dir / OUTPUT_STEM)
    plt.close(fig)


def make_individual_panels(controlled_rows, repeat_rows, output_dir):
    specifications = (
        ("a", (3.35, 2.45), lambda ax: draw_phase_intervention(ax, controlled_rows)),
        ("b", (2.45, 2.45), lambda ax: draw_local_capture_rate(ax, repeat_rows)),
        ("c", (3.25, 2.45), draw_mechanism_chain),
    )
    for suffix, size, draw in specifications:
        fig, ax = plt.subplots(figsize=size)
        fig.subplots_adjust(left=0.19, right=0.98, bottom=0.24, top=0.98)
        draw(ax)
        add_panel_label(fig, ax, f"({suffix})")
        save_figure(fig, output_dir / f"{OUTPUT_STEM}_{suffix}")
        plt.close(fig)


def validate(controlled_rows, repeat_rows):
    if len(controlled_rows) != 24:
        raise RuntimeError(f"Expected 24 controlled-sweep rows, found {len(controlled_rows)}.")
    if len(repeat_rows) != 40:
        raise RuntimeError(f"Expected 40 phase-repeat rows, found {len(repeat_rows)}.")
    if any(row["event_outcome"] not in {"S", "E"} for row in controlled_rows + repeat_rows):
        raise RuntimeError("Fig. 6 expects only sustained (S) and escape (E) outcomes.")
    statistics = phase_bin_statistics(repeat_rows)
    observed = [(item["successes"], item["trials"]) for item in statistics]
    if observed != [(12, 21), (1, 19)]:
        raise RuntimeError(f"Unexpected realized-phase bin counts: {observed}.")


def main():
    parser = argparse.ArgumentParser(
        description="Generate paper Fig. 6 and independently editable panel files."
    )
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
        help="Directory for PDF and 600-dpi PNG outputs.",
    )
    parser.add_argument(
        "--composite-only", action="store_true",
        help="Skip the three standalone panel exports.",
    )
    args = parser.parse_args()

    configure_style()
    controlled_rows = read_rows(CONTROLLED_SWEEP_PATH)
    repeat_rows = read_rows(PHASE_REPEAT_PATH)
    validate(controlled_rows, repeat_rows)

    make_composite(controlled_rows, repeat_rows, args.output_dir)
    if not args.composite_only:
        make_individual_panels(controlled_rows, repeat_rows, args.output_dir)

    print(f"Saved paper Fig. 6 to {args.output_dir / OUTPUT_STEM}.pdf")
    print(f"Saved 600-dpi preview to {args.output_dir / OUTPUT_STEM}.png")


if __name__ == "__main__":
    main()
