"""Generate paper Fig. 4: geometric entry versus sustained retention."""

import argparse
import csv
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np


HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
DEFAULT_OUTPUT_DIR = HERE / "results"
EVENT_ROWS_PATH = DATA_DIR / "phase2b_event_replay_rows.csv"
TRACE_DATA_PATH = DATA_DIR / "simu_phase2_capture_state_analysis.pickle"
OUTPUT_STEM = "fig4_geometric_entry_vs_retention"

COLOR_S = "#009E73"
COLOR_E = "#D55E00"
COLOR_N = "#6F6F6F"
COLOR_BLUE = "#0072B2"
COLOR_TEXT = "#202020"
COLOR_GRID = "#D9D9D9"
LOCK_LOWER_XZ = np.array([0.005, -0.055])
LOCK_UPPER_XZ = np.array([0.045, -0.005])
LOCK_SATURATION_M = 0.03

# Same COM+Offset method; nearest sustained/escape pair in normalized
# pre-contact (p_z, v_n, v_t, alpha, dalpha) coordinates.
SUSTAINED_CASE_ID = "robust_r10_0"
ESCAPE_CASE_ID = "robust_r04_0"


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


def read_csv_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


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


def add_arrow(ax, start, end, color="#555555"):
    ax.add_patch(FancyArrowPatch(
        start, end, transform=ax.transAxes, arrowstyle="-|>", mutation_scale=7,
        linewidth=0.75, color=color,
    ))


def signed_lock_margin(points):
    points_xz = np.asarray(points, dtype=float)[..., [0, 2]]
    outside = np.maximum(
        np.maximum(LOCK_LOWER_XZ - points_xz, points_xz - LOCK_UPPER_XZ),
        0.0,
    )
    margin = -np.linalg.norm(outside, axis=-1)
    inside = np.all(outside == 0.0, axis=-1)
    if np.any(inside):
        margin[inside] = np.min(
            np.minimum(
                points_xz[inside] - LOCK_LOWER_XZ,
                LOCK_UPPER_XZ - points_xz[inside],
            ),
            axis=-1,
        )
    return np.clip(margin, -LOCK_SATURATION_M, LOCK_SATURATION_M)


def first_entry_event(time, margin):
    crossings = np.flatnonzero((margin[:-1] <= 0.0) & (margin[1:] > 0.0))
    if len(crossings) == 0:
        return None
    index = int(crossings[0])
    denominator = margin[index + 1] - margin[index]
    fraction = 0.0 if denominator == 0.0 else -margin[index] / denominator
    return float(time[index] + fraction * (time[index + 1] - time[index]))


def load_representative_traces():
    with TRACE_DATA_PATH.open("rb") as stream:
        records = pickle.load(stream)["records"]
    lookup = {record["features"]["case_id"]: record for record in records}
    result = {}
    for outcome, case_id in (("S", SUSTAINED_CASE_ID), ("E", ESCAPE_CASE_ID)):
        record = lookup[case_id]
        features = record["features"]
        high_rate = record["high_rate"]
        result[outcome] = {
            "record": record,
            "time": np.asarray(high_rate["t"], dtype=float)
            - float(features["first_contact_time"]),
            "margin": signed_lock_margin(high_rate["hook_tip_payload_frame"]),
        }
    return result


def validate(event_rows, traces):
    counts = {
        key: sum(row["event_outcome"] == key for row in event_rows)
        for key in ("N", "E", "S")
    }
    if len(event_rows) != 900 or counts != {"N": 43, "E": 555, "S": 302}:
        raise RuntimeError(f"Unexpected Phase-2B outcome counts: {counts}.")
    expected = {"S": "sustained_capture", "E": "transient_escape"}
    for outcome, trace in traces.items():
        observed = trace["record"]["features"]["outcome"]
        if observed != expected[outcome]:
            raise RuntimeError(f"Representative {outcome} trace has outcome {observed}.")


def draw_outcome_definitions(ax):
    ax.set_axis_off()
    ax.set_title("Outcome definitions", pad=4.0)
    groups = (
        ("N", "No lock-region\nentry", COLOR_N,
         lambda x: -0.56 + 0.04 * np.sin(8.0 * x)),
        ("E", "Entry then\nescape", COLOR_E,
         lambda x: -0.55 + 1.25 * np.exp(-((x - 0.48) / 0.24) ** 2)),
        ("S", "Sustained\ncapture", COLOR_S,
         lambda x: -0.55 + 1.18 / (1.0 + np.exp(-18.0 * (x - 0.34)))),
    )
    for index, (code, name, color, curve) in enumerate(groups):
        left = 0.015 + index * 0.33
        width = 0.30
        bottom = 0.25
        height = 0.55
        ax.text(
            left + 0.5 * width, 0.93, code, transform=ax.transAxes,
            ha="center", va="center", fontsize=9.0, fontweight="bold", color=color,
        )
        ax.text(
            left + 0.5 * width, 0.84, name, transform=ax.transAxes,
            ha="center", va="center", fontsize=6.2, color=COLOR_TEXT,
            linespacing=1.05,
        )
        x = np.linspace(0.0, 1.0, 120)
        y = curve(x)
        x_axes = left + width * x
        y_axes = bottom + height * (0.44 + 0.40 * y)
        ax.plot(
            x_axes, y_axes, transform=ax.transAxes, color=color,
            linewidth=1.25, clip_on=False,
        )
    zero_y = bottom + 0.42 * height
    ax.plot(
        [0.015, 0.975], [zero_y, zero_y], transform=ax.transAxes,
        color="#777777", linestyle=(0, (3, 2)), linewidth=0.7,
        clip_on=False, zorder=0,
    )
    ax.text(
        0.015, zero_y + 0.025, r"$d_{\rm lock}=0$", transform=ax.transAxes,
        ha="left", va="bottom", fontsize=5.9, color="#666666",
    )
    ax.text(
        0.01, 0.17, r"signed lock margin $d_{\rm lock}(t)$",
        transform=ax.transAxes, ha="left", va="center", fontsize=6.7,
        color="#555555",
    )


def draw_transition_funnel(ax, counts):
    ax.set_axis_off()
    ax.set_title("Entry-retention decomposition", pad=4.0)

    boxes = (
        ((0.17, 0.76), 0.66, 0.14, "900 trials", "#EEF3F6", COLOR_BLUE),
        ((0.17, 0.47), 0.66, 0.16,
         "857 lock-region entries\n(95.2% of all trials)", "#E8F1F6", COLOR_BLUE),
        ((0.04, 0.12), 0.43, 0.17,
         "302 sustained\n(35.2% of entries)", "#E3F3ED", COLOR_S),
        ((0.53, 0.12), 0.43, 0.17,
         "555 escape\n(64.8% of entries)", "#F9E8DF", COLOR_E),
    )
    for (xy, width, height, text, facecolor, edgecolor) in boxes:
        ax.add_patch(Rectangle(
            xy, width, height, transform=ax.transAxes, facecolor=facecolor,
            edgecolor=edgecolor, linewidth=0.8,
        ))
        ax.text(
            xy[0] + width / 2.0, xy[1] + height / 2.0, text,
            transform=ax.transAxes, ha="center", va="center", fontsize=6.8,
            color=COLOR_TEXT, linespacing=1.15,
        )
    add_arrow(ax, (0.50, 0.76), (0.50, 0.63), COLOR_BLUE)
    add_arrow(ax, (0.42, 0.47), (0.28, 0.29), COLOR_S)
    add_arrow(ax, (0.58, 0.47), (0.72, 0.29), COLOR_E)
    ax.text(
        0.86, 0.68,
        f"{counts['N']} no\nlock-region entry\n(4.8%)",
        transform=ax.transAxes, ha="center", va="center", fontsize=5.4,
        color=COLOR_N, linespacing=1.1,
    )
    add_arrow(ax, (0.79, 0.77), (0.86, 0.72), COLOR_N)


def draw_representative_traces(ax, traces):
    styles = {
        "S": (COLOR_S, "Sustained capture"),
        "E": (COLOR_E, "Entry then escape"),
    }
    entry_events = {}
    for outcome in ("E", "S"):
        trace = traces[outcome]
        mask = (trace["time"] >= -0.02) & (trace["time"] <= 0.50)
        color, label = styles[outcome]
        ax.plot(
            trace["time"][mask], 1000.0 * trace["margin"][mask],
            color=color, linewidth=1.25, label=label,
        )
        entry_events[outcome] = first_entry_event(
            trace["time"][mask], trace["margin"][mask]
        )
    for outcome, marker in (("E", "o"), ("S", "x")):
        entry_time = entry_events[outcome]
        if entry_time is not None:
            ax.plot(
                entry_time, 0.0, marker=marker, markersize=5.0,
                markerfacecolor="white", markeredgecolor=styles[outcome][0],
                markeredgewidth=1.0, linestyle="none", zorder=5,
            )
    ax.axhline(0.0, color="#555555", linestyle=(0, (3, 2)), linewidth=0.75)
    ax.axvline(0.0, color="#777777", linestyle=":", linewidth=0.7)
    ax.text(
        0.008, 18.3, "first contact", fontsize=6.3,
        color="#666666", ha="left", va="top",
    )
    valid_entry_times = [value for value in entry_events.values() if value is not None]
    if valid_entry_times:
        ax.annotate(
            "lock-region entry", xy=(float(np.mean(valid_entry_times)), 0.0),
            xytext=(0.135, -6.0), fontsize=5.9, color="#555555",
            ha="left", va="center",
            arrowprops={"arrowstyle": "->", "lw": 0.6, "color": "#666666"},
        )
    ax.text(
        0.49, -29.2, "display clipped at -30 mm", fontsize=5.7,
        color="#666666", ha="right", va="bottom",
    )
    ax.set_xlim(-0.02, 0.50)
    ax.set_ylim(-31.5, 19.5)
    ax.set_xlabel(r"Time from first contact $t-t_c$ (s)")
    ax.set_ylabel(r"Lock margin $d_{\rm lock}$ (mm)")
    ax.set_title("Representative post-contact lock trajectories", pad=4.0)
    ax.grid(axis="y", color=COLOR_GRID, linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="center right", bbox_to_anchor=(0.99, 0.43))


def save_figure(fig, output_stem):
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.025)
    fig.savefig(
        output_stem.with_suffix(".png"), dpi=600, bbox_inches="tight",
        pad_inches=0.025,
    )


def make_composite(event_rows, traces, output_dir):
    counts = {
        key: sum(row["event_outcome"] == key for row in event_rows)
        for key in ("N", "E", "S")
    }
    fig = plt.figure(figsize=(7.16, 2.42))
    grid = fig.add_gridspec(
        1, 3, width_ratios=(1.18, 0.92, 1.26), left=0.035, right=0.995,
        bottom=0.25, top=0.92, wspace=0.33,
    )
    axes = [fig.add_subplot(grid[0, index]) for index in range(3)]
    draw_outcome_definitions(axes[0])
    draw_transition_funnel(axes[1], counts)
    draw_representative_traces(axes[2], traces)
    panel_label_y = aligned_panel_label_y(fig, axes)
    for axis, label in zip(axes, ("(a)", "(b)", "(c)")):
        add_panel_label(fig, axis, label, panel_label_y)
    save_figure(fig, output_dir / OUTPUT_STEM)
    plt.close(fig)


def make_individual_panels(event_rows, traces, output_dir):
    counts = {
        key: sum(row["event_outcome"] == key for row in event_rows)
        for key in ("N", "E", "S")
    }
    specifications = (
        ("a", (3.3, 2.35), draw_outcome_definitions),
        ("b", (2.8, 2.35), lambda ax: draw_transition_funnel(ax, counts)),
        ("c", (3.35, 2.35), lambda ax: draw_representative_traces(ax, traces)),
    )
    for suffix, size, draw in specifications:
        fig, ax = plt.subplots(figsize=size)
        fig.subplots_adjust(left=0.18, right=0.98, bottom=0.25, top=0.90)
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
    event_rows = read_csv_rows(EVENT_ROWS_PATH)
    traces = load_representative_traces()
    validate(event_rows, traces)
    make_composite(event_rows, traces, args.output_dir)
    if not args.composite_only:
        make_individual_panels(event_rows, traces, args.output_dir)
    print(f"Saved paper Fig. 4 to {args.output_dir / OUTPUT_STEM}.pdf")


if __name__ == "__main__":
    main()
