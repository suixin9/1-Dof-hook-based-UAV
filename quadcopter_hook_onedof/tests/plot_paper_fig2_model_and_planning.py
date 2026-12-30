"""Generate paper Fig. 2: model, reconstruction pipeline, and tip tracking."""

import argparse
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Arc, FancyArrowPatch, Rectangle
from matplotlib.transforms import Affine2D
import numpy as np


HERE = Path(__file__).resolve().parent
DATA_PATH = HERE / "data" / "simu_phase1_hook_tip_flatness.pickle"
DEFAULT_OUTPUT_DIR = HERE / "results"
OUTPUT_STEM = "fig2_model_hook_tip_planning"

COLOR_BLUE = "#0072B2"
COLOR_ORANGE = "#D55E00"
COLOR_GREEN = "#009E73"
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
        "legend.fontsize": 6.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })


def load_tracking_case():
    with DATA_PATH.open("rb") as stream:
        data = pickle.load(stream)
    index = next(
        index for index, reference in enumerate(data["references"])
        if reference["variant"]["kind"] == "hook_tip_flatness"
    )
    return data["references"][index], data["results"][index]


def validate(reference, result):
    if result["first_contact"] is None:
        raise RuntimeError("Representative hook-tip case has no first contact.")
    for key in ("t", "hook_tip_pos", "hook_pos_ref"):
        if len(result[key]) == 0:
            raise RuntimeError(f"Representative tracking array {key} is empty.")
    if reference["variant"]["kind"] != "hook_tip_flatness":
        raise RuntimeError("Fig. 2 tracking must use the hook-tip flatness case.")


def add_panel_label(fig, axes, label, pad=0.018, include_axis_text=False,
                    y=None):
    if not isinstance(axes, (list, tuple)):
        axes = [axes]
    left = min(axis.get_position().x0 for axis in axes)
    right = max(axis.get_position().x1 for axis in axes)
    if y is None:
        bottom = min(axis.get_position().y0 for axis in axes)
        if include_axis_text:
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            bottom = min(
                axis.get_tightbbox(renderer).transformed(fig.transFigure.inverted()).y0
                for axis in axes
            )
        y = bottom - pad
    fig.text(
        0.5 * (left + right), y, label, ha="center", va="top",
        fontsize=8.5, fontweight="bold", color=COLOR_TEXT,
    )


def arrow(ax, start, end, color="#555555", width=0.8, scale=8):
    ax.add_patch(FancyArrowPatch(
        start, end, transform=ax.transAxes, arrowstyle="-|>", mutation_scale=scale,
        linewidth=width, color=color,
    ))


def draw_geometry(ax):
    ax.set_axis_off()
    ax.set_title("Quadrotor-passive-hook geometry", pad=4.0)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)

    origin = np.array([0.10, 0.12])
    arrow(ax, origin, (0.30, 0.12), COLOR_TEXT, scale=7)
    arrow(ax, origin, (0.10, 0.34), COLOR_TEXT, scale=7)
    ax.text(0.31, 0.10, r"$x_W$", transform=ax.transAxes, fontsize=6.8)
    ax.text(0.075, 0.35, r"$z_W$", transform=ax.transAxes, fontsize=6.8)

    q = np.array([0.39, 0.79])
    body_angle_deg = -9.0
    body = Rectangle(
        (q[0] - 0.17, q[1] - 0.035), 0.34, 0.07,
        facecolor="#DCEAF1", edgecolor=COLOR_BLUE, linewidth=0.9,
    )
    body.set_transform(
        Affine2D().rotate_deg_around(q[0], q[1], body_angle_deg) + ax.transAxes
    )
    ax.add_patch(body)
    angle = np.deg2rad(body_angle_deg)
    body_direction = np.array([np.cos(angle), np.sin(angle)])
    body_normal = np.array([-body_direction[1], body_direction[0]])
    for sign in (-1.0, 1.0):
        center = q + sign * 0.17 * body_direction
        ax.plot(
            [center[0] - 0.055 * body_direction[0], center[0] + 0.055 * body_direction[0]],
            [center[1] - 0.055 * body_direction[1], center[1] + 0.055 * body_direction[1]],
            transform=ax.transAxes, color=COLOR_TEXT, linewidth=1.0,
        )
        ax.plot(
            [center[0] - 0.025 * body_normal[0], center[0] + 0.025 * body_normal[0]],
            [center[1] - 0.025 * body_normal[1], center[1] + 0.025 * body_normal[1]],
            transform=ax.transAxes, color=COLOR_TEXT, linewidth=0.8,
        )
    ax.scatter([q[0]], [q[1]], transform=ax.transAxes, s=16, color=COLOR_BLUE, zorder=4)
    ax.text(q[0] - 0.035, q[1] + 0.055, r"$Q,\ \mathbf{r}_Q$", transform=ax.transAxes)

    joint = q + np.array([0.035, -0.115])
    hook_tip = np.array([0.60, 0.30])
    ax.plot(
        [q[0], joint[0]], [q[1], joint[1]], transform=ax.transAxes,
        color=COLOR_TEXT, linewidth=1.0,
    )
    ax.scatter([joint[0]], [joint[1]], transform=ax.transAxes, s=19,
               facecolor="white", edgecolor=COLOR_TEXT, linewidth=0.8, zorder=4)
    ax.plot(
        [joint[0], hook_tip[0]], [joint[1], hook_tip[1]], transform=ax.transAxes,
        color=COLOR_GREEN, linewidth=2.0,
    )
    ax.scatter([hook_tip[0]], [hook_tip[1]], transform=ax.transAxes, s=22,
               facecolor=COLOR_GREEN, edgecolor="black", linewidth=0.5, zorder=4)
    midpoint = 0.5 * (joint + hook_tip)
    ax.text(midpoint[0] + 0.025, midpoint[1], r"$L$", transform=ax.transAxes)
    ax.text(hook_tip[0] - 0.025, hook_tip[1] + 0.035,
            r"$H,\ \mathbf{p}_H$", transform=ax.transAxes, ha="right")
    ax.plot(
        [joint[0], joint[0]], [joint[1], joint[1] - 0.21], transform=ax.transAxes,
        color="#888888", linestyle=(0, (2, 2)), linewidth=0.7,
    )
    body_down_angle = body_angle_deg - 90.0
    body_down = np.array([
        np.cos(np.deg2rad(body_down_angle)),
        np.sin(np.deg2rad(body_down_angle)),
    ])
    ax.plot(
        [joint[0], joint[0] + 0.20 * body_down[0]],
        [joint[1], joint[1] + 0.20 * body_down[1]],
        transform=ax.transAxes, color=COLOR_BLUE, linestyle=(0, (2, 2)),
        linewidth=0.7,
    )
    rod_angle_deg = np.rad2deg(np.arctan2(
        hook_tip[1] - joint[1], hook_tip[0] - joint[0]
    ))
    ax.add_patch(Arc(
        joint, 0.16, 0.16, angle=0.0, theta1=-90.0, theta2=rod_angle_deg,
        transform=ax.transAxes, color=COLOR_GREEN, linewidth=0.8,
    ))
    ax.text(joint[0] + 0.055, joint[1] - 0.105, r"$\beta$", transform=ax.transAxes,
            color=COLOR_GREEN)
    ax.add_patch(Arc(
        joint, 0.25, 0.25, angle=0.0, theta1=body_down_angle,
        theta2=rod_angle_deg, transform=ax.transAxes, color=COLOR_BLUE,
        linewidth=0.8,
    ))
    ax.text(joint[0] - 0.005, joint[1] - 0.145, r"$\alpha$",
            transform=ax.transAxes, color=COLOR_BLUE)

    payload_center = np.array([0.76, 0.16])
    ax.add_patch(Rectangle(
        (payload_center[0] - 0.13, payload_center[1] - 0.055), 0.26, 0.11,
        transform=ax.transAxes, facecolor="#EEEEEE", edgecolor=COLOR_TEXT,
        linewidth=0.8,
    ))
    payload_hook = np.array([0.76, 0.28])
    ax.plot(
        [payload_center[0], payload_center[0], payload_hook[0] - 0.045, payload_hook[0] - 0.045],
        [payload_center[1] + 0.055, payload_hook[1], payload_hook[1], payload_hook[1] - 0.04],
        transform=ax.transAxes, color=COLOR_ORANGE, linewidth=1.4,
    )
    ax.scatter([payload_hook[0]], [payload_hook[1]], transform=ax.transAxes, s=18,
               facecolor=COLOR_ORANGE, edgecolor="black", linewidth=0.4)
    ax.text(payload_hook[0] + 0.03, payload_hook[1] + 0.035,
            r"$P,\ \mathbf{p}_P$", transform=ax.transAxes, ha="left")
    ax.text(payload_hook[0] + 0.03, payload_hook[1] - 0.005,
            "target point", transform=ax.transAxes, ha="left", va="top",
            fontsize=5.9, color="#555555")
    ax.text(payload_center[0], payload_center[1] - 0.005, "payload",
            transform=ax.transAxes, ha="center", va="center", fontsize=6.4)
    arrow(ax, (0.16, 0.18), (q[0] - 0.025, q[1] - 0.025), COLOR_BLUE, width=0.65)


def add_pipeline_box(ax, xy, width, height, text, facecolor):
    ax.add_patch(Rectangle(
        xy, width, height, transform=ax.transAxes, facecolor=facecolor,
        edgecolor="#4A4A4A", linewidth=0.75,
    ))
    ax.text(
        xy[0] + width / 2.0, xy[1] + height / 2.0, text,
        transform=ax.transAxes, ha="center", va="center", fontsize=6.8,
        color=COLOR_TEXT, linespacing=1.12,
    )


def draw_reconstruction_pipeline(ax):
    ax.set_axis_off()
    ax.set_title("Pre-contact reconstruction", pad=4.0)
    boxes = (
        ((0.13, 0.79), "Hook-tip trajectory\n" + r"$\mathbf{p}_H^d(t)$", "#EAF3F8"),
        ((0.13, 0.57), "Pre-contact tensile surrogate\n" +
         r"$T(t)>0,\ t<t_c$", "#E8F3ED"),
        ((0.08, 0.32), "Quadrotor reference reconstruction\n" +
         r"$\mathbf{r}_Q^d,\dot{\mathbf{r}}_Q^d,\ddot{\mathbf{r}}_Q^d,\psi^d$", "#F2F2F2"),
        ((0.13, 0.09), "Geometric tracking controller", "#F8F1DF"),
    )
    for xy, text, color in boxes:
        width = 0.84 if xy[0] == 0.08 else 0.74
        add_pipeline_box(ax, xy, width, 0.14, text, color)
    arrow(ax, (0.50, 0.79), (0.50, 0.71), COLOR_TEXT)
    arrow(ax, (0.50, 0.57), (0.50, 0.46), COLOR_TEXT)
    arrow(ax, (0.50, 0.32), (0.50, 0.23), COLOR_TEXT)


def draw_tracking(axes, result):
    ax_x, ax_error = axes
    time = np.asarray(result["t"], dtype=float)
    desired = np.asarray(result["hook_pos_ref"], dtype=float)
    actual = np.asarray(result["hook_tip_pos"], dtype=float)
    contact_time = float(result["first_contact"]["time"])
    display_end = min(float(time[-1]), contact_time + 0.03)
    window = (time >= 2.20) & (time <= contact_time)
    error_mm = 1.0e3 * np.linalg.norm(actual - desired, axis=1)

    ax_x.plot(
        time[window], desired[window, 0], color=COLOR_BLUE,
        linestyle=(0, (4, 2)), linewidth=1.05,
    )
    ax_x.plot(time[window], actual[window, 0], color=COLOR_BLUE, linewidth=1.1)
    ax_x.set_ylabel(r"$p_{H,x}$ (m)")
    ax_error.plot(time[window], error_mm[window], color="#555555", linewidth=1.15)
    ax_error.set_ylabel(r"$e_H$ (mm)")

    for axis in (ax_x, ax_error):
        axis.axvline(contact_time, color="#666666", linestyle=":", linewidth=0.75)
        axis.grid(axis="y", color=COLOR_GRID, linewidth=0.5)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.set_xlim(2.20, display_end)
    ax_x.tick_params(labelbottom=False)
    ax_error.set_xlabel("Time (s)", labelpad=1.5)
    ax_x.set_title("Representative hook-tip tracking", pad=4.0)
    ax_x.text(
        contact_time + 0.006, ax_x.get_ylim()[1], r"$t_c$",
        ha="left", va="top", fontsize=6.6, color="#666666",
    )
    ax_x.legend(
        handles=[
            Line2D([0], [0], color="black", linestyle=(0, (4, 2)), label="Desired"),
            Line2D([0], [0], color="black", linestyle="-", label="Actual"),
        ],
        frameon=False, loc="upper left", ncol=2, columnspacing=0.8,
        handlelength=1.7,
    )


def save_figure(fig, output_stem):
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.025)
    fig.savefig(
        output_stem.with_suffix(".png"), dpi=600, bbox_inches="tight",
        pad_inches=0.025,
    )


def make_composite(result, output_dir):
    fig = plt.figure(figsize=(7.16, 2.45))
    grid = fig.add_gridspec(
        1, 3, width_ratios=(1.02, 0.92, 1.28), left=0.025, right=0.995,
        bottom=0.22, top=0.91, wspace=0.30,
    )
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    tracking_grid = grid[0, 2].subgridspec(2, 1, hspace=0.10)
    ax_cx = fig.add_subplot(tracking_grid[0, 0])
    ax_cz = fig.add_subplot(tracking_grid[1, 0])
    draw_geometry(ax_a)
    draw_reconstruction_pipeline(ax_b)
    draw_tracking((ax_cx, ax_cz), result)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    tracking_bottom = min(
        axis.get_tightbbox(renderer).transformed(fig.transFigure.inverted()).y0
        for axis in (ax_cx, ax_cz)
    )
    panel_label_y = tracking_bottom - 0.012
    add_panel_label(fig, ax_a, "(a)", y=panel_label_y)
    add_panel_label(fig, ax_b, "(b)", y=panel_label_y)
    add_panel_label(fig, [ax_cx, ax_cz], "(c)", y=panel_label_y)
    save_figure(fig, output_dir / OUTPUT_STEM)
    plt.close(fig)


def make_individual_panels(result, output_dir):
    for suffix, draw in (("a", draw_geometry), ("b", draw_reconstruction_pipeline)):
        fig, ax = plt.subplots(figsize=(3.25, 2.45))
        fig.subplots_adjust(left=0.06, right=0.98, bottom=0.15, top=0.90)
        draw(ax)
        add_panel_label(fig, ax, f"({suffix})")
        save_figure(fig, output_dir / f"{OUTPUT_STEM}_{suffix}")
        plt.close(fig)

    fig = plt.figure(figsize=(3.55, 2.65))
    grid = fig.add_gridspec(2, 1, left=0.20, right=0.98, bottom=0.22, top=0.90, hspace=0.10)
    axes = [fig.add_subplot(grid[index, 0]) for index in range(2)]
    draw_tracking(axes, result)
    add_panel_label(fig, axes, "(c)", pad=0.012, include_axis_text=True)
    save_figure(fig, output_dir / f"{OUTPUT_STEM}_c")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--composite-only", action="store_true")
    args = parser.parse_args()

    configure_style()
    reference, result = load_tracking_case()
    validate(reference, result)
    make_composite(result, args.output_dir)
    if not args.composite_only:
        make_individual_panels(result, args.output_dir)
    print(f"Saved paper Fig. 2 to {args.output_dir / OUTPUT_STEM}.pdf")


if __name__ == "__main__":
    main()
