"""Generate paper Fig. 3: pre-contact tensile-branch validation."""

import argparse
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
DATA_PATH = HERE / "data" / "simu_phase1_tension_branch_validation.pickle"
DEFAULT_OUTPUT_DIR = HERE / "results"
OUTPUT_STEM = "fig3_precontact_tensile_branch_validation"

COLOR_PLAN = "#0072B2"
COLOR_RIGID = "#009E73"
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
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "legend.fontsize": 7.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })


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


def load_data():
    with DATA_PATH.open("rb") as stream:
        return pickle.load(stream)


def validate(data):
    metrics = data["metrics"]
    required_positive = (
        "planning_tension_min",
        "planning_specific_tension_min",
        "rigid_axial_force_min",
        "rigid_specific_force_min",
    )
    nonpositive = {key: metrics[key] for key in required_positive if metrics[key] <= 0.0}
    if nonpositive:
        raise RuntimeError(f"Tensile-branch validation failed: {nonpositive}.")
    if not metrics["rigid_free_end_time"] < metrics["first_payload_contact_time"]:
        raise RuntimeError("Rigid-hook validation interval must end before first contact.")


def planner_series(data):
    reference = data["reference"]
    metrics = data["metrics"]
    tension = np.asarray(reference["debug"]["tension_ref"], dtype=float)
    specific = np.asarray(reference["debug"]["specific_tension_ref"], dtype=float)
    dt = float(metrics["hook_time"]) / int(round(metrics["hook_time"] / 0.01))
    time = np.arange(len(tension), dtype=float) * dt
    mask = time <= metrics["hook_time"]
    return time[mask], tension[mask], specific[mask]


def rigid_free_series(data):
    simulation = data["simulation"]
    time = np.asarray(simulation["t"], dtype=float)
    contact = np.asarray(simulation["hook_contact"], dtype=bool)
    end_time = data["metrics"]["rigid_free_end_time"]
    mask = (time >= data["metrics"]["rigid_free_start_time"]) & (time <= end_time) & ~contact
    return (
        time[mask],
        np.asarray(simulation["axial_force"], dtype=float)[mask],
        np.asarray(simulation["axial_specific_force"], dtype=float)[mask],
    )


def draw_planned_tension(ax, data):
    time, tension, _ = planner_series(data)
    metrics = data["metrics"]
    ax.plot(time, tension, color=COLOR_PLAN, linewidth=1.2)
    ax.fill_between(time, 0.0, tension, color=COLOR_PLAN, alpha=0.07)
    ax.axhline(0.0, color="#777777", linestyle=(0, (5, 3)), linewidth=0.75)
    ax.axhline(
        metrics["planning_tension_min"], color=COLOR_PLAN,
        linestyle=(0, (1.5, 2.0)), linewidth=0.8,
    )
    ax.axvline(
        metrics["first_payload_contact_time"], color="#777777",
        linestyle=":", linewidth=0.75,
    )
    ax.text(
        0.04, metrics["planning_tension_min"] - 0.035,
        rf"$T_{{\min}}={metrics['planning_tension_min']:.3f}$ N",
        ha="left", va="top", fontsize=6.8, color=COLOR_PLAN,
    )
    ax.text(
        0.035, 0.12, r"$T_{\rm plan}(t)>0,\quad t<t_c$",
        transform=ax.transAxes, ha="left", va="bottom", fontsize=6.7,
        color=COLOR_TEXT,
    )
    ax.text(
        metrics["first_payload_contact_time"] - 0.03, 1.10, r"$t_c$",
        ha="right", va="top", fontsize=6.8, color="#666666",
    )
    ax.set_xlim(0.0, metrics["hook_time"] + 0.02)
    ax.set_ylim(-0.04, 1.12)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(r"Planned tension $T_{\rm plan}$ (N)")
    ax.set_title("Taut-cable surrogate", pad=4.0)
    ax.grid(axis="y", color=COLOR_GRID, linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def draw_specific_force_comparison(ax, data):
    plan_time, _, plan_specific = planner_series(data)
    rigid_time, _, rigid_specific = rigid_free_series(data)
    metrics = data["metrics"]
    ax.plot(
        plan_time, plan_specific, color=COLOR_PLAN, linewidth=1.15,
        label=r"Surrogate $T_{\rm plan}/m_L$",
    )
    ax.plot(
        rigid_time, rigid_specific, color=COLOR_RIGID, linewidth=1.05,
        label=r"Rigid hook $F_{\rm axial}/m_h$",
    )
    ax.axhline(0.0, color="#777777", linestyle=(0, (5, 3)), linewidth=0.75)
    ax.axvline(
        metrics["first_payload_contact_time"], color="#777777",
        linestyle=":", linewidth=0.75,
    )
    ax.text(
        0.035, 0.12,
        rf"$\min(T_{{\rm plan}}/m_L)={metrics['planning_specific_tension_min']:.2f}"
        rf"\ \mathrm{{N\,kg^{{-1}}}}$" + "\n" +
        rf"$\min(F_{{\rm axial}}/m_h)={metrics['rigid_specific_force_min']:.2f}"
        rf"\ \mathrm{{N\,kg^{{-1}}}}$",
        transform=ax.transAxes,
        ha="left", va="bottom", fontsize=6.7, color=COLOR_TEXT,
        linespacing=1.2,
    )
    ax.text(
        metrics["first_payload_contact_time"] - 0.03, 10.98, r"$t_c$",
        ha="right", va="top", fontsize=6.8, color="#666666",
    )
    ax.set_xlim(0.0, metrics["hook_time"] + 0.02)
    ax.set_ylim(-0.35, 11.2)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(r"Specific axial force (N kg$^{-1}$)")
    ax.set_title("Pre-contact tensile-regime consistency", pad=4.0)
    ax.grid(axis="y", color=COLOR_GRID, linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="lower right")


def save_figure(fig, output_stem):
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.025)
    fig.savefig(
        output_stem.with_suffix(".png"), dpi=600, bbox_inches="tight",
        pad_inches=0.025,
    )


def make_composite(data, output_dir):
    fig = plt.figure(figsize=(7.16, 2.40))
    grid = fig.add_gridspec(
        1, 2, left=0.085, right=0.995, bottom=0.24, top=0.92, wspace=0.24,
    )
    axes = [fig.add_subplot(grid[0, index]) for index in range(2)]
    draw_planned_tension(axes[0], data)
    draw_specific_force_comparison(axes[1], data)
    panel_label_y = aligned_panel_label_y(fig, axes)
    for axis, label in zip(axes, ("(a)", "(b)")):
        add_panel_label(fig, axis, label, panel_label_y)
    save_figure(fig, output_dir / OUTPUT_STEM)
    plt.close(fig)


def make_individual_panels(data, output_dir):
    specifications = (
        ("a", draw_planned_tension),
        ("b", draw_specific_force_comparison),
    )
    for suffix, draw in specifications:
        fig, ax = plt.subplots(figsize=(3.55, 2.45))
        fig.subplots_adjust(left=0.19, right=0.98, bottom=0.25, top=0.90)
        draw(ax, data)
        add_panel_label(fig, ax, f"({suffix})", aligned_panel_label_y(fig, [ax]))
        save_figure(fig, output_dir / f"{OUTPUT_STEM}_{suffix}")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--composite-only", action="store_true")
    args = parser.parse_args()

    configure_style()
    data = load_data()
    validate(data)
    make_composite(data, args.output_dir)
    if not args.composite_only:
        make_individual_panels(data, args.output_dir)
    print(f"Saved paper Fig. 3 to {args.output_dir / OUTPUT_STEM}.pdf")


if __name__ == "__main__":
    main()
