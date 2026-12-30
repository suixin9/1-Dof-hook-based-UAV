"""Plot Phase 2.2 from recorded reference and simulation data."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from quadcopter_hook_onedof.tests.run_phase21_contact import read_npz


ODE = "#3e6383"
APPROX = "#b25430"
ALT = "#267969"
MUTED = "#676b74"


def panel(ax, letter, title):
    ax.set_title(f"({letter}) {title}", loc="left", fontsize=9, fontweight="semibold")


def save(fig, output, name):
    for suffix in ("pdf", "png"):
        fig.savefig(output / f"{name}.{suffix}", bbox_inches="tight", dpi=420)
    plt.close(fig)


def acceleration_figure(output):
    fig, axes = plt.subplots(3, 2, figsize=(8.25, 6.2), sharex="col", layout="constrained")
    for col, case in enumerate(("center", "region")):
        x = read_npz(output / f"simulation_short_{case}_ODE.npz")
        ref = read_npz(output / f"reference_short_{case}_ODE.npz")
        t = x["time"]
        for coordinate, index, color in (("x", 0, ODE), ("z", 2, APPROX)):
            axes[0, col].plot(t, x["end_acc"][:, index], color=color, label=f"$a_{{E,{coordinate}}}$")
            axes[0, col].plot(t, x["tip_acc"][:, index], "--", color=color, label=f"$a_{{H,{coordinate}}}$")
        heading = "Center endpoint" if case == "center" else "Region endpoint"
        panel(axes[0, col], "a", heading)
        axes[0, col].set_ylabel("World acceleration (m/s²)")
        if col == 0:
            axes[0, col].legend(ncol=2, fontsize=7)
        ax = axes[1, col]
        ax.plot(t, x["acc_difference_norm"], color=ODE, label="Measured")
        ax.plot(ref["time"], ref["acc_difference_norm"], "--", color=ODE, label="ODE reference")
        percent = ax.twinx()
        percent.spines["right"].set_visible(True)
        percent.plot(t, 100 * x["relative_acc_difference"], color=ALT, alpha=0.8, ls=":")
        percent.set_ylabel("Measured ratio (%)", color=ALT)
        percent.tick_params(axis="y", labelcolor=ALT)
        ax.set(ylim=(0, 0.425), ylabel="Acceleration gap (m/s²)")
        percent.set_ylim(0, 4.3)
        panel(ax, "b", "Acceleration gap")
        if col == 0:
            ax.legend(fontsize=7)
        ax = axes[2, col]
        for key, color, label in (("angle_e_h", ODE, "$E$ vs. $H$ estimates"),
                                  ("angle_e_rod", ALT, "$E$ estimate vs. rod"),
                                  ("angle_h_rod", APPROX, "$H$ estimate vs. rod")):
            ax.plot(t, np.rad2deg(x[key]), color=color, label=label)
        ax.plot(ref["time"], np.rad2deg(ref["angle_e_h"]), "--", color=ODE,
                label="$E$ vs. $H$, ODE reference")
        ax.set(xlabel="Time (s)", ylabel="Angle (deg)", xlim=(0, t[-1]), ylim=(0, 2.3))
        panel(ax, "c", "Taut-direction estimates")
        if col == 0:
            ax.legend(ncol=2, fontsize=7, loc="upper left")
    save(fig, output, "figure1_acceleration_approximation")


def position_error(sim, ref, key, trajectory):
    planned = np.column_stack([np.interp(sim["time"], ref["time"], coordinate)
                               for coordinate in ref[trajectory].T])
    return 1000 * np.linalg.norm(sim[key] - planned, axis=1)


def reconstruction_figure(output, protocol):
    fig, axes = plt.subplots(4, 2, figsize=(8.55, 8.8), layout="constrained")
    short_pairs = [("short_center_ODE", "ODE, center", ODE, "-"),
                   ("short_center_Approx", "Approx, center", APPROX, "-"),
                   ("short_region_ODE", "ODE, region", ODE, "--"),
                   ("short_region_Approx", "Approx, region", APPROX, "--")]
    candidate = protocol["selected_distinct_region_candidate"]
    long_pairs = [("long_center_ODE", "ODE, center", ODE, "--"),
                  ("long_center_Approx", "Approx, center", APPROX, "-"),
                  (f"long_{candidate}_Approx", "Approx, region", ALT, "-.")]
    for col, cases in enumerate((short_pairs, long_pairs)):
        time_limit = protocol["short_tp_s"] if col == 0 else protocol["long_tp_s"]
        forces = axes[3, col].twinx()
        forces.spines["right"].set_visible(True)
        for key, label, color, ls in cases:
            ref = read_npz(output / f"reference_{key}.npz")
            p = ref["com_pos"]
            if "failure" in ref:
                feasible_prefix = np.flatnonzero(
                    (ref["thrust"] > 20) | (ref["tension"] <= 0) |
                    (abs(ref["beta"]) >= np.pi / 2) | (abs(ref["pitch"]) >= np.pi / 2)
                )[0]
                axes[0, col].plot(p[:feasible_prefix, 0], p[:feasible_prefix, 2],
                                  color=color, ls=ls, label=label)
                axes[0, col].plot(p[feasible_prefix - 1:, 0], p[feasible_prefix - 1:, 2],
                                  color=color, ls=":", alpha=0.55)
                axes[0, col].plot(*p[feasible_prefix, [0, 2]], marker="x", color=color, ms=4)
                axes[1, col].axvline(ref["solver_stop_time"], color=MUTED, ls=":", lw=0.8)
                axes[1, col].text(ref["solver_stop_time"] + 0.08, 280, "ODE stops at 0.603 s",
                                  color=MUTED, fontsize=7)
            else:
                axes[0, col].plot(*p[:, [0, 2]].T, color=color, ls=ls, label=label)
            axes[1, col].plot(ref["time"], np.rad2deg(ref["beta"]), color=color, ls=ls)
            path = output / f"simulation_{key}.npz"
            if path.is_file():
                sim = read_npz(path)
                axes[2, col].plot(sim["time"], position_error(sim, ref, "tip", "tip_pos"),
                                  color=color, ls=ls)
                forces.plot(sim["time"], 1000 * sim["tension"], color=color, ls=":", alpha=0.55)
                axes[3, col].plot(ref["time"], 1000 * ref["dynamic_residual"], color=color, ls=ls)
        axes[0, col].legend(fontsize=7, ncol=2, loc="best")
        axes[3, col].set_ylim(bottom=0)
        forces.set_ylabel("Measured tension (mN)")
        forces.set_ylim(12.9, 14.5)
        axes[3, col].legend(handles=[
            Line2D([], [], color=MUTED, label="Reference residual"),
            Line2D([], [], color=MUTED, ls=":", label="Measured tension"),
        ], fontsize=6.8, loc="upper right", ncol=2)
        if col == 1:
            axes[0, col].set(xlim=(-1.22, 1.1), ylim=(0.54, 0.71))
            axes[1, col].set_yscale("symlog", linthresh=6)
            axes[1, col].set(ylim=(-7, 920), yticks=[0, 5, 10, 100, 700],
                             yticklabels=["0", "5", "10", "100", "700"])
        for row, letter, heading, ylabel in (
            (0, "a", "Short approach (0.40 s)" if col == 0 else "Full approach (2.67 s)", "$z_Q$ (m)"),
            (1, "b", "Reference rod inclination", "$\\beta^d$ (deg)"),
            (2, "c", "Measured hook-tip position error", "Tip error (mm)"),
            (3, "d", "Taut-model residual and tension", "Reference residual (mN)"),
        ):
            axes[row, col].set_ylabel(ylabel)
            axes[row, col].set_xlabel("$x_Q$ (m)" if row == 0 else "Time (s)")
            if row > 0:
                axes[row, col].set_xlim(0, time_limit)
            panel(axes[row, col], letter, heading)
    save(fig, output, "figure2_reconstruction_comparison")


def dynamic_figure(output, protocol):
    fig = plt.figure(figsize=(8.4, 7.65), layout="constrained")
    spec = fig.add_gridspec(3, 2, height_ratios=(1.4, 1, 1))
    a, b, c, d = (fig.add_subplot(spec[i, j]) for i, j in ((0, 0), (0, 1), (1, 0), (1, 1)))
    e = fig.add_subplot(spec[2, :])
    peak_ax = e.twinx()
    peak_ax.spines["right"].set_visible(True)
    inset = a.inset_axes((0.45, 0.34, 0.50, 0.48))
    target = protocol["target_center"]
    t_p = protocol["long_tp_s"]
    candidate = protocol["selected_distinct_region_candidate"]
    refined = protocol["timestep_recheck"]
    series = [("center", "0.5", "Center, 0.50 ms", ODE, "-"),
              (candidate, "0.5", "Region, 0.50 ms", APPROX, "-")]
    if refined:
        series.append((refined, "0.25", f"{'Region' if refined == candidate else 'Center'}, 0.25 ms", ALT, "--"))
    for case, step, label, color, style in series:
        key = f"dynamic_{case}_{step}ms"
        ref = read_npz(output / f"command_{key}.npz")
        sim = read_npz(output / f"simulation_{key}.npz")
        t = sim["time"]
        if step == "0.5":
            p = ref["com_pos"][:len(ref["time"])]
            h = ref["tip_pos"]
            a.plot(*p[:, [0, 2]].T, color=color, ls="--")
            a.plot(*h[:, [0, 2]].T, color=color)
            inset.plot(*h[:, [0, 2]].T, color=color)
            inset.plot(*h[-1, [0, 2]], color=color, marker="o", ms=2.6)
        local = (t >= t_p - 0.047) & (t <= t_p + 0.083)
        b.plot(*(sim["tip"][local][:, [0, 2]] - np.array(target)[[0, 2]]).T * 1000,
               color=color, ls=style)
        i = int(np.argmin(abs(t - t_p)))
        b.plot(*(sim["tip"][i, [0, 2]] - np.array(target)[[0, 2]]) * 1000,
               color=color, marker="o", ms=3)
        first = np.flatnonzero(sim["hook_contact"])
        if len(first):
            b.plot(*(sim["tip"][first[0], [0, 2]] - np.array(target)[[0, 2]]) * 1000,
                   color=color, marker="x", ms=4.2)
        c.plot(t, sim["com_vel"][:, 0], color=color, ls=style, label=label)
        d.plot(t, sim["load_com"][:, 2], color=color, ls=style)
        e.plot(t, np.linalg.norm(sim["contact_force"], axis=1), color=color, ls=style)
        penetration = np.maximum(0, -1000 * np.nan_to_num(sim["contact_distance"], nan=0))
        peak_ax.plot(t, penetration, color=color, ls=":", alpha=0.72)
    radius = protocol["target_radius"]
    normal = protocol["target_normal_tolerance"]
    a.plot([target[0], target[0]], [target[2] - radius, target[2] + radius], color=ALT, alpha=0.45, lw=2)
    inset.plot([target[0], target[0]], [target[2] - radius, target[2] + radius], color=ALT, alpha=0.45, lw=2)
    inset.set(xlim=(target[0] - 0.047, target[0] + 0.013),
              ylim=(target[2] - 0.021, target[2] + 0.020))
    inset.tick_params(labelsize=6.5)
    a.legend(handles=[Line2D([], [], color=MUTED, ls="--", label="CoM reference"),
                      Line2D([], [], color=MUTED, label="Hook-tip reference")], loc="center left", fontsize=7)
    b.fill_betweenx(1000 * np.array([-radius, radius]), -1000 * normal, 1000 * normal,
                    facecolor=ALT, alpha=0.13, zorder=-1)
    b.plot([0, 0], 1000 * np.array([-radius, radius]), color=ALT, linewidth=1)
    b.set(xlabel="$x_H-x_{P,0}$ (mm)", ylabel="$z_H-z_{P,0}$ (mm)", xlim=(-50, 118))
    b.legend(handles=[Line2D([], [], color=MUTED, marker="o", ls="", label="$t_p$"),
                      Line2D([], [], color=MUTED, marker="x", ls="", label="First hook contact")],
             loc="lower left", fontsize=7)
    a.set(xlabel="$x$ (m)", ylabel="$z$ (m)")
    for ax, label, caption in ((a, "a", "Full approach reference"), (b, "b", "Actual tip near the disk"),
                               (c, "c", "Forward speed"), (d, "d", "Payload CoM height"),
                               (e, "e", "Contact response near pickup")):
        panel(ax, label, caption)
    c.set(ylabel="$v_{Q,x}$ (m/s)")
    d.set(ylabel="$z_{load}$ (m)")
    c.legend(fontsize=7, loc="upper right")
    for ax in (c, d, e):
        ax.set_xlabel("Time (s)")
        ax.axvline(t_p, color=MUTED, ls=":", lw=0.8)
    e.set(xlim=(t_p - 0.05, t_p + 0.45), ylabel="Force on payload (N)")
    peak_ax.set_ylabel("Max. instantaneous penetration (mm)")
    e.legend(handles=[Line2D([], [], color=MUTED, label="Contact force"),
                      Line2D([], [], color=MUTED, ls=":", label="Penetration")],
             loc="upper right", ncol=2, fontsize=7)
    save(fig, output, "figure3_preliminary_dynamic_grasping")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    protocol = json.loads((output / "protocol.json").read_text())
    plt.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8.4,
        "axes.linewidth": 0.65, "lines.linewidth": 1.35, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
    })
    acceleration_figure(output)
    if protocol["short_gate_passed"]:
        reconstruction_figure(output, protocol)
        dynamic_figure(output, protocol)


if __name__ == "__main__":
    main()
