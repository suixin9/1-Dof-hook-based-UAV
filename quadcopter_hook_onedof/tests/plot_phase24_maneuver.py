"""Four Phase 2.4 figures, using frozen physical-step samples and MuJoCo frames."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from quadcopter_hook_onedof.planning.phase1_geometry import load_scene
from quadcopter_hook_onedof.tests.plot_phase1_revision import FrameRenderer
from quadcopter_hook_onedof.tests.run_phase21_contact import read_npz
from quadcopter_hook_onedof.tests.run_phase24_maneuver import METHODS, case_id


METHOD_COLORS = {"COM": "#345c82", "HT-PVA": "#b34a2b", "HT-PVAJS": "#237568"}
METHOD_STYLES = {"COM": "-", "HT-PVA": "--", "HT-PVAJS": "-."}
DISTANCE_COLORS = {2.0: "#365d83", 1.5: "#71815a", 1.0: "#bb672b", 0.75: "#8c4780", 0.5: "#676872"}
LOCAL_STYLES = {2.0: ":", 1.0: "-", 0.75: "--"}
GRAY = "#52565d"


def panel(ax, letter, title):
    ax.set_title(f"({letter}) {title}", loc="left", fontsize=9.1, fontweight="semibold")


def save(fig, output, name):
    for suffix in ("pdf", "png"):
        fig.savefig(output / f"{name}.{suffix}", dpi=420, bbox_inches="tight")
    plt.close(fig)


def indexed_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def metric(row, field):
    value = row.get(field, "")
    return float(value) if value else np.nan


def method_legend():
    return [Line2D([], [], color=METHOD_COLORS[key], ls=METHOD_STYLES[key], label=key)
            for key in METHODS]


def figure_motion(output, protocol, tracking):
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 6.2), layout="constrained")
    a, b, c, d = axes.flat
    distances = protocol["a_distances"]
    for distance in distances:
        for method in METHODS:
            key = case_id(distance, 0, method)
            row = tracking[key]
            if row["tracking_ran"] != "True":
                continue
            raw = read_npz(output / "tracking" / f"{key}.npz")
            tp = float(row["tp_s"])
            pre = raw["time"] <= tp + 1e-12
            time = raw["time"][pre] / tp
            kwargs = {"color": DISTANCE_COLORS[distance], "ls": METHOD_STYLES[method],
                      "lw": 1.13, "alpha": 0.90}
            a.plot(time, raw["com_acc"][pre, 0], **kwargs)
            b.plot(time, np.rad2deg(raw["beta"][pre]), **kwargs)

    for method in METHODS:
        style = METHOD_STYLES[method]
        color = METHOD_COLORS[method]
        rows = [tracking[case_id(distance, 0, method)] for distance in distances]
        c.plot(distances, [metric(r, "peak_actual_rod_deg") for r in rows], color=color,
               ls=style, marker="o", ms=3.8, label=method)
        d.plot(distances, [metric(r, "crossing_rod_deg") for r in rows], color=color,
               ls=style, marker="o", ms=3.8)

    a.legend(handles=[Line2D([], [], color=DISTANCE_COLORS[x], label=f"{x:g} m") for x in distances],
             ncol=3, loc="upper left", fontsize=7)
    b.legend(handles=[Line2D([], [], color=GRAY, ls=METHOD_STYLES[m], label=m) for m in METHODS],
             ncol=1, loc="lower left", fontsize=7)
    c.legend(ncol=1, loc="upper right", fontsize=7)
    for ax, letter, title, y in (
        (a, "a", "Measured forward acceleration", "$a_{Q,x}$ (m/s²)"),
        (b, "b", "Measured rod inclination", "$\\beta$ (deg)"),
        (c, "c", "Peak absolute rod inclination", "Peak $|\\beta|$ (deg)"),
        (d, "d", "Rod inclination at plane crossing", "$\\beta$ at crossing (deg)"),
    ):
        panel(ax, letter, title)
        ax.set_ylabel(y)
    for ax in (a, b):
        ax.set(xlabel="Normalized approach time $t/T_a$", xlim=(0, 1))
    for ax in (c, d):
        ax.set(xlabel="Approach distance (m)", xticks=sorted(distances))
    d.axhline(0, color="0.65", lw=0.7, zorder=0)
    save(fig, output, "figure1_effect_of_approach_distance")


def figure_position(output, protocol, tracking):
    fig = plt.figure(figsize=(8.8, 6.1), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=(1.35, 1))
    a = fig.add_subplot(grid[0, :])
    b, c = (fig.add_subplot(grid[1, i]) for i in (0, 1))
    inset = a.inset_axes([0.55, 0.46, 0.41, 0.49])
    radius = 1000 * protocol["target_radius"]
    for distance, style in LOCAL_STYLES.items():
        for method in METHODS:
            key = case_id(distance, 0, method)
            row = tracking[key]
            if row["tracking_ran"] != "True":
                continue
            raw = read_npz(output / "tracking" / f"{key}.npz")
            color = METHOD_COLORS[method]
            last = float(row["tp_s"]) + 0.04
            if row["crossed"] == "True":
                last = max(last, metric(row, "crossing_s") + 0.025)
            valid = raw["time"] <= last
            path = raw["disk_relative_tip"][valid][:, [0, 2]]
            a.plot(*path.T, ls=style, color=color, lw=0.95)
            inset.plot(*(1000 * path).T, ls=style, color=color, lw=0.95)
            if row["crossed"] == "True":
                inset.plot(0, metric(row, "crossing_height_mm"), marker="o", ls="",
                           mfc="white", mec=color, ms=3.1)
    a.plot([0, 0], np.array([-radius, radius]) / 1000, color="#86a188", lw=1.9)
    inset.plot([0, 0], [-radius, radius], color="#86a188", lw=1.9, zorder=0)
    inset.set(xlim=(-28, 33), ylim=(-18, 18), xticks=[-20, 0, 20], yticks=[-15, 0, 15],
              xlabel="Normal (mm)", ylabel="Height (mm)")
    inset.tick_params(labelsize=6.4, pad=1.5)
    inset.xaxis.label.set_size(6.5)
    inset.yaxis.label.set_size(6.5)
    a.set(xlabel="Tip position relative to payload plane (m)", ylabel="Relative height (m)",
          xlim=(-2.06, 0.15), ylim=(-0.052, 0.056))
    handles = [Line2D([], [], color=METHOD_COLORS[k], label=k) for k in METHODS]
    handles += [Line2D([], [], color=GRAY, ls=v, label=f"{k:g} m") for k, v in LOCAL_STYLES.items()]
    a.legend(handles=handles, ncol=3, loc="upper left", fontsize=7)

    distances = protocol["a_distances"]
    for method in METHODS:
        color, style = METHOD_COLORS[method], METHOD_STYLES[method]
        b.plot(distances, [metric(tracking[case_id(d, 0, method)], "crossing_height_mm") for d in distances],
               ls=style, color=color, marker="o", ms=4)
        if method in protocol["b_methods"]:
            values = [metric(tracking[case_id(1, ax, method)], "crossing_radial_mm") for ax in (0, 1, 2)]
            c.plot([0, 1, 2], values, ls=style, color=color, marker="o", ms=4)
    for bound in (-radius, radius):
        b.axhline(bound, color="0.45", lw=0.85, ls=":", zorder=0)
    c.axhline(radius, color="0.45", lw=0.85, ls=":", label="Disk radius", zorder=0)
    b.set(xlabel="Approach distance (m)", ylabel="Signed vertical error (mm)",
          ylim=(-17, 17), xticks=sorted(distances))
    c.set(xlabel="Terminal acceleration of planned point (m/s²)", ylabel="Radial error (mm)",
          ylim=(-0.5, 17), xticks=[0, 1, 2])
    c.legend(loc="upper right", fontsize=7)
    panel(a, "a", "Actual hook-tip paths and target-disk section")
    panel(b, "b", "Vertical error at plane crossing")
    panel(c, "c", "Radial error at 1 m")
    save(fig, output, "figure2_hook_tip_position_accuracy")


def figure_acceleration(output, protocol, tracking):
    fig = plt.figure(figsize=(8.8, 6.05), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=(1.25, 1))
    a = fig.add_subplot(grid[0, :])
    b, c = (fig.add_subplot(grid[1, i]) for i in (0, 1))
    for distance in (2, 1, 0.75):
        key = case_id(distance, 0, "HT-PVA")
        raw = read_npz(output / "tracking" / f"{key}.npz")
        tp = float(tracking[key]["tp_s"])
        use = raw["time"] <= tp + 1e-12
        t = raw["time"][use] / tp
        color = DISTANCE_COLORS[distance]
        a.plot(t, raw["end_acc"][use, 0], color=color, lw=1.2, label=f"{distance:g} m")
        a.plot(t, raw["tip_acc"][use, 0], color=color, lw=1.2, ls="--")
    for method in METHODS:
        distances = protocol["a_distances"]
        rows = [tracking[case_id(distance, 0, method)] for distance in distances]
        for ax, field in ((b, "relative_acc_gap_pct"), (c, "inferred_direction_gap_deg")):
            color, style = METHOD_COLORS[method], METHOD_STYLES[method]
            ax.plot(distances, [metric(row, f"{field}_rms") for row in rows],
                    color=color, ls=style, marker="o", ms=3.6)
            ax.scatter(distances, [metric(row, f"{field}_peak") for row in rows],
                       facecolors="none", edgecolors=color, s=26)
    handles = a.get_legend_handles_labels()[0]
    handles += [Line2D([], [], color=GRAY, label="$a_{E,x}$"),
                Line2D([], [], color=GRAY, ls="--", label="$a_{H,x}$")]
    a.legend(handles=handles, loc="upper left", fontsize=7, ncol=3)
    b.legend(handles=method_legend(), loc="upper right", fontsize=7)
    c.legend(handles=[Line2D([], [], color=GRAY, marker="o", label="RMS"),
                      Line2D([], [], color=GRAY, marker="o", mfc="none", ls="", label="Peak")],
             loc="upper right", fontsize=7)
    a.set(xlabel="Normalized approach time $t/T_a$", ylabel="Forward acceleration (m/s²)", xlim=(0, 1))
    for ax, y in ((b, "Relative acceleration error (%)"), (c, "Direction difference (deg)")):
        ax.set(xlabel="Approach distance (m)", ylabel=y, xticks=sorted(protocol["a_distances"]), ylim=(0, None))
    panel(a, "a", "$a_E$ and $a_H$ measured during HT-PVA approaches")
    panel(b, "b", "Relative acceleration error")
    panel(c, "c", "Angle between the two reconstructed directions")
    save(fig, output, "figure3_acceleration_approximation")


def figure_dynamic(output, protocol, dynamic):
    distance, acceleration = protocol["figure_dynamic_group"]
    methods = METHODS[:2]
    frames_path = output / "frames"
    frames_path.mkdir(exist_ok=True)
    fig = plt.figure(figsize=(8.8, 7.1), layout="constrained")
    grid = fig.add_gridspec(4, 6, height_ratios=(0.9, 0.9, 1.4, 1.55))
    b = fig.add_subplot(grid[2, :3])
    c = fig.add_subplot(grid[2, 3:])
    d = fig.add_subplot(grid[3, :])
    pen = d.twinx()
    pen.spines["right"].set_visible(True)
    renderer = FrameRenderer(load_scene())
    nominal_tp = None
    final_time = None
    try:
        for number, method in enumerate(methods):
            key = case_id(distance, acceleration, method)
            row = dynamic[(key, 0.5)]
            raw = read_npz(output / "dynamic" / f"{key}_0.5ms.npz")
            tp = float(row["tp_s"])
            nominal_tp, final_time = tp, raw["time"][-1]
            color = METHOD_COLORS[method]
            first = metric(row, "first_hook_contact_s")
            actual = float(first) if np.isfinite(first) else tp
            frame_times = [(max(0, actual - 0.10), "Approach"),
                           (actual, "First contact" if np.isfinite(first) else "At $T_a$"),
                           (tp + 1.4, "Lift" if row["success"] == "True" else "Lift command")]
            for i, (time, label) in enumerate(frame_times):
                pane = fig.add_subplot(grid[number, i * 2:i * 2 + 2])
                index = int(np.argmin(abs(raw["time"] - time)))
                rgb = renderer.frame(raw["qpos"][index])
                actual_frame_time = raw["time"][index]
                plt.imsave(frames_path / f"{key}_{i + 1}_{actual_frame_time:.4f}s.png", rgb)
                pane.imshow(rgb)
                prefix = "(a)  " if number == i == 0 else ""
                method_label = f"{method}  " if i == 0 else ""
                pane.set_title(f"{prefix}{method_label}{label}  |  {actual_frame_time:.3f} s", fontsize=7.8)
                pane.set_axis_off()
            t = raw["time"]
            b.plot(t, raw["com_vel"][:, 0], color=color, label=method)
            b.plot(t, raw["tip_vel"][:, 0], color=color, ls="--")
            c.plot(t, raw["load_ground_clearance"], color=color)
            for row_step, line_style in ((0.5, "-"), (0.25, "-.")):
                if (key, row_step) not in dynamic:
                    continue
                series = raw if row_step == 0.5 else read_npz(output / "dynamic" / f"{key}_{row_step:g}ms.npz")
                s = series["time"]
                force = np.linalg.norm(series["contact_force"], axis=1)
                overlap = np.maximum(0, -1000 * np.nan_to_num(series["contact_distance"], nan=0))
                d.plot(s, force, color=color, ls=line_style, alpha=1 if row_step == 0.5 else 0.60)
                pen.plot(s, overlap, color=color, ls=":" if row_step == 0.5 else "--",
                         alpha=0.78 if row_step == 0.5 else 0.50)
    finally:
        renderer.close()
    for ax in (b, c, d):
        ax.axvline(nominal_tp, color=GRAY, ls=":", lw=0.7)
        ax.set_xlabel("Time (s)")
    for ax in (b, c):
        ax.set_xlim(max(0, nominal_tp - 0.55), final_time)
    b.set_ylabel("Forward velocity (m/s)")
    c.set_ylabel("Box-bottom height (m)")
    d.set(xlim=(nominal_tp - 0.055, nominal_tp + 0.50), ylabel="Contact resultant (N)")
    pen.set_ylabel("Maximum penetration (mm)")
    b.legend(handles=b.get_legend_handles_labels()[0] +
             [Line2D([], [], color=GRAY, label="CoM"), Line2D([], [], color=GRAY, ls="--", label="Hook tip")],
             loc="upper right", fontsize=6.9, ncol=2)
    d.legend(handles=[Line2D([], [], color=GRAY, label="Resultant (0.5 ms)"),
                      Line2D([], [], color=GRAY, ls=":", label="Penetration (0.5 ms)"),
                      Line2D([], [], color=GRAY, ls="-.", label="Resultant (0.25 ms)"),
                      Line2D([], [], color=GRAY, ls="--", label="Penetration (0.25 ms)")],
             loc="upper right", fontsize=6.9, ncol=2)
    panel(b, "b", "Actual carrier and hook-tip speeds")
    panel(c, "c", "Payload ground clearance")
    panel(d, "d", f"Pickup force and penetration at {distance:g} m")
    save(fig, output, "figure4_dynamic_grasping_comparison")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    protocol = json.loads((output / "protocol.json").read_text())
    tracking = {r["case"]: r for r in indexed_csv(output / "tracking_summary.csv")}
    dynamic = {(r["case"], float(r["step_ms"])): r for r in indexed_csv(output / "dynamic_summary.csv")
               if r["success"]}
    plt.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8.4,
        "axes.linewidth": 0.65, "lines.linewidth": 1.35, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
    })
    figure_motion(output, protocol, tracking)
    figure_position(output, protocol, tracking)
    figure_acceleration(output, protocol, tracking)
    figure_dynamic(output, protocol, dynamic)


if __name__ == "__main__":
    main()
