"""Generate paper Fig. 1: problem overview and planning framework."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np


HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = HERE / "results"
OUTPUT_STEM = "fig1_dynamic_capture_overview"

COLOR_BLUE = "#0072B2"
COLOR_GREEN = "#009E73"
COLOR_ORANGE = "#D55E00"
COLOR_GRAY = "#777777"
COLOR_TEXT = "#202020"


def configure_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
        "mathtext.fontset": "stix",
        "font.size": 8.0,
        "axes.titlesize": 8.0,
        "legend.fontsize": 6.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })


def add_panel_label(fig, ax, label, pad=0.018):
    bounds = ax.get_position()
    fig.text(
        0.5 * (bounds.x0 + bounds.x1), bounds.y0 - pad, label,
        ha="center", va="top",
        fontsize=8.5, fontweight="bold", color=COLOR_TEXT,
    )


def arrow(ax, start, end, color="#555555", width=0.8, scale=8,
          connectionstyle="arc3"):
    ax.add_patch(FancyArrowPatch(
        start, end, transform=ax.transAxes, arrowstyle="-|>", mutation_scale=scale,
        linewidth=width, color=color, connectionstyle=connectionstyle,
    ))


def draw_payload(ax, center, scale=1.0, color=COLOR_TEXT):
    x, y = center
    ax.add_patch(Rectangle(
        (x - 0.075 * scale, y - 0.035 * scale), 0.15 * scale, 0.07 * scale,
        transform=ax.transAxes, facecolor="#EEEEEE", edgecolor=color,
        linewidth=0.7,
    ))
    ax.plot(
        [x, x, x - 0.032 * scale, x - 0.032 * scale],
        [y + 0.035 * scale, y + 0.105 * scale, y + 0.105 * scale, y + 0.075 * scale],
        transform=ax.transAxes, color=color, linewidth=1.1,
    )


def draw_quad_hook(ax, center, tip, scale=1.0, color=COLOR_BLUE, alpha=1.0):
    x, y = center
    tip_x, tip_y = tip
    ax.plot(
        [x - 0.075 * scale, x + 0.075 * scale], [y, y],
        transform=ax.transAxes, color=color, linewidth=1.5, alpha=alpha,
    )
    for rotor_x in (x - 0.075 * scale, x + 0.075 * scale):
        ax.plot(
            [rotor_x - 0.025 * scale, rotor_x + 0.025 * scale],
            [y + 0.015 * scale, y + 0.015 * scale],
            transform=ax.transAxes, color=COLOR_TEXT, linewidth=0.65, alpha=alpha,
        )
    joint = np.array([x, y - 0.035 * scale])
    ax.scatter([joint[0]], [joint[1]], transform=ax.transAxes, s=10 * scale,
               facecolor="white", edgecolor=COLOR_TEXT, linewidth=0.6, alpha=alpha)
    ax.plot(
        [joint[0], tip_x], [joint[1], tip_y], transform=ax.transAxes,
        color=COLOR_GREEN, linewidth=1.6, alpha=alpha,
    )
    ax.scatter([tip_x], [tip_y], transform=ax.transAxes, s=13 * scale,
               facecolor=COLOR_GREEN, edgecolor="black", linewidth=0.35,
               alpha=alpha, zorder=3)


def draw_dynamic_process(ax):
    ax.set_axis_off()
    ax.set_title("Dynamic passive-hook capture", pad=4.0)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)

    draw_payload(ax, (0.27, 0.19), scale=0.9)
    draw_quad_hook(ax, (0.12, 0.74), (0.19, 0.37), scale=0.9)
    arrow(ax, (0.12, 0.60), (0.29, 0.60), COLOR_BLUE, width=1.0)
    ax.text(0.19, 0.64, r"$v_{\rm app}$", transform=ax.transAxes,
            ha="center", color=COLOR_BLUE)
    ax.text(0.13, 0.88, "Approach", transform=ax.transAxes,
            ha="center", fontsize=7.2)

    arrow(ax, (0.34, 0.51), (0.42, 0.51), COLOR_GRAY)
    draw_payload(ax, (0.55, 0.19), scale=0.9)
    draw_quad_hook(ax, (0.49, 0.68), (0.52, 0.30), scale=0.9)
    ax.add_patch(Rectangle(
        (0.495, 0.245), 0.095, 0.125, transform=ax.transAxes,
        facecolor="#DDF1E9", edgecolor=COLOR_GREEN, linewidth=0.7,
        linestyle=(0, (2, 2)),
    ))
    ax.text(0.51, 0.88, "Lock-region entry", transform=ax.transAxes,
            ha="center", fontsize=7.2)
    ax.text(0.545, 0.415, r"$d_{\rm lock}>0$", transform=ax.transAxes,
            ha="center", fontsize=6.6, color=COLOR_GREEN)
    ax.text(0.480, 0.295, "lock\nregion", transform=ax.transAxes,
            ha="right", va="center", fontsize=5.9, color=COLOR_GREEN,
            linespacing=0.95)

    arrow(ax, (0.55, 0.32), (0.72, 0.69), COLOR_GREEN)
    ax.text(0.84, 0.76, "Sustained capture", transform=ax.transAxes,
            ha="center", fontsize=6.8, color=COLOR_GREEN)
    ax.plot(
        [0.75, 0.94], [0.65, 0.65], transform=ax.transAxes,
        color=COLOR_GREEN, linewidth=1.8,
    )
    ax.text(0.84, 0.25, "Escape", transform=ax.transAxes,
            ha="center", fontsize=6.8, color=COLOR_ORANGE)
    ax.plot(
        [0.525, 0.560, 0.615, 0.705, 0.82, 0.94],
        [0.300, 0.315, 0.285, 0.245, 0.225, 0.20],
        transform=ax.transAxes,
        color=COLOR_ORANGE, linewidth=1.8,
    )
    arrow(ax, (0.82, 0.225), (0.94, 0.20), COLOR_ORANGE, width=1.0)
    ax.text(
        0.81, 0.49, "Lock-region entry\ndoes not ensure\nsustained capture",
        transform=ax.transAxes, ha="center", va="center", fontsize=5.9,
        color="#555555", linespacing=1.05,
    )


def draw_com_tip_difference(ax):
    ax.set_axis_off()
    ax.set_title("COM and hook-tip motion", pad=4.0)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)

    t = np.linspace(0.0, 1.0, 160)
    x = 0.08 + 0.84 * t
    com_z = 0.70 - 0.08 * np.sin(np.pi * t) + 0.035 * np.sin(2.0 * np.pi * t)
    beta = 0.22 * np.sin(2.4 * np.pi * t + 0.4)
    length = 0.34
    tip_x = x + length * np.sin(beta)
    tip_z = com_z - length * np.cos(beta)
    ax.plot(x, com_z, color=COLOR_GRAY, linewidth=1.3, label=r"COM $\mathbf{r}_Q(t)$")
    ax.plot(tip_x, tip_z, color=COLOR_BLUE, linewidth=1.5,
            label=r"Hook tip $\mathbf{p}_H(t)$")
    for index in (20, 78, 135):
        ax.plot(
            [x[index], tip_x[index]], [com_z[index], tip_z[index]],
            transform=ax.transAxes, color=COLOR_GREEN, linewidth=1.4,
        )
        ax.scatter([x[index]], [com_z[index]], transform=ax.transAxes, s=18,
                   color=COLOR_GRAY, zorder=3)
        ax.scatter([tip_x[index]], [tip_z[index]], transform=ax.transAxes, s=18,
                   color=COLOR_BLUE, zorder=3)
    ax.annotate(
        "passive joint", xy=(x[78], com_z[78]), xytext=(0.53, 0.18),
        xycoords=ax.transAxes, textcoords=ax.transAxes, fontsize=6.4,
        ha="center", arrowprops={"arrowstyle": "->", "lw": 0.65, "color": "#555555"},
    )
    ax.legend(frameon=False, loc="upper center", ncol=1)
    ax.text(
        0.50, 0.05,
        r"Planning $\mathbf{r}_Q(t)$ alone does not prescribe $\mathbf{p}_H(t)$",
        transform=ax.transAxes, ha="center", va="center", fontsize=6.5,
    )


def add_box(ax, xy, width, height, text, color, fontsize=6.7):
    ax.add_patch(Rectangle(
        xy, width, height, transform=ax.transAxes, facecolor=color,
        edgecolor="#4A4A4A", linewidth=0.75,
    ))
    ax.text(
        xy[0] + width / 2.0, xy[1] + height / 2.0, text,
        transform=ax.transAxes, ha="center", va="center", fontsize=fontsize,
        linespacing=1.12, color=COLOR_TEXT,
    )


def draw_framework(ax):
    ax.set_axis_off()
    ax.set_title("Hook-tip planning framework", pad=4.0)
    boxes = (
        ((0.12, 0.75), "Hook-tip trajectory with\nretention margin\n" +
         r"$\mathbf{p}_H^d(t;\Delta z_m)$", "#EAF3F8", 0.18),
        ((0.12, 0.50), "Pre-contact reconstruction\nusing a tensile surrogate\n" +
         r"$t<t_c$", "#E8F3ED", 0.18),
        ((0.12, 0.28), "Rigid-hook contact evolution\n" +
         r"$d_{\rm lock}(t),\ t\geq t_c$", "#F2F2F2"),
    )
    for item in boxes:
        xy, text, color, *height = item
        add_box(ax, xy, 0.76, height[0] if height else 0.14, text, color, fontsize=6.4)
    add_box(
        ax, (0.08, 0.05), 0.38, 0.12, "Sustained capture", "#E3F3ED",
        fontsize=6.2,
    )
    add_box(ax, (0.54, 0.05), 0.38, 0.12, "Escape", "#F9E8DF", fontsize=6.2)
    arrow(ax, (0.50, 0.75), (0.50, 0.68), COLOR_TEXT)
    arrow(ax, (0.50, 0.50), (0.50, 0.42), COLOR_TEXT)
    arrow(ax, (0.43, 0.28), (0.28, 0.17), COLOR_GREEN)
    arrow(ax, (0.57, 0.28), (0.72, 0.17), COLOR_ORANGE)


def save_figure(fig, output_stem):
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.025)
    fig.savefig(
        output_stem.with_suffix(".png"), dpi=600, bbox_inches="tight",
        pad_inches=0.025,
    )


def make_composite(output_dir):
    fig = plt.figure(figsize=(7.16, 2.28))
    grid = fig.add_gridspec(
        1, 3, width_ratios=(1.22, 1.05, 0.93), left=0.015, right=0.995,
        bottom=0.14, top=0.91, wspace=0.19,
    )
    axes = [fig.add_subplot(grid[0, index]) for index in range(3)]
    draw_dynamic_process(axes[0])
    draw_com_tip_difference(axes[1])
    draw_framework(axes[2])
    for axis, label in zip(axes, ("(a)", "(b)", "(c)")):
        add_panel_label(fig, axis, label)
    save_figure(fig, output_dir / OUTPUT_STEM)
    plt.close(fig)


def make_individual_panels(output_dir):
    specifications = (
        ("a", (3.6, 2.28), draw_dynamic_process),
        ("b", (3.25, 2.28), draw_com_tip_difference),
        ("c", (3.0, 2.28), draw_framework),
    )
    for suffix, size, draw in specifications:
        fig, ax = plt.subplots(figsize=size)
        fig.subplots_adjust(left=0.04, right=0.98, bottom=0.14, top=0.90)
        draw(ax)
        add_panel_label(fig, ax, f"({suffix})")
        save_figure(fig, output_dir / f"{OUTPUT_STEM}_{suffix}")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--composite-only", action="store_true")
    args = parser.parse_args()

    configure_style()
    make_composite(args.output_dir)
    if not args.composite_only:
        make_individual_panels(args.output_dir)
    print(f"Saved paper Fig. 1 to {args.output_dir / OUTPUT_STEM}.pdf")


if __name__ == "__main__":
    main()
