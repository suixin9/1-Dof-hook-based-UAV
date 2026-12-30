"""Draw the three Phase 2.3 figures from the saved numerical results."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from quadcopter_hook_onedof.tests.run_phase21_contact import read_npz
from quadcopter_hook_onedof.tests.run_phase23_boundary import METHODS, plane_crossing, sample_error


COLORS = {"COM": "#375d81", "HT-PVA": "#af492b", "HT-PVAJS": "#21756a"}
STYLES = {"COM": "-", "HT-PVA": "--", "HT-PVAJS": "-"}
GRAY = "#565b61"


def panel(ax, letter, heading):
    ax.set_title(f"({letter})  {heading}", loc="left", fontsize=9, fontweight="semibold")


def save(fig, output, name):
    for suffix in ("pdf", "png"):
        fig.savefig(output / f"{name}.{suffix}", dpi=420, bbox_inches="tight")
    plt.close(fig)


def reference_figure(output, protocol, references):
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 5.9), layout="constrained")
    a, b, c, d = axes.flat
    com_inset = a.inset_axes([0.43, 0.35, 0.52, 0.39])
    vx_inset = b.inset_axes([0.13, 0.46, 0.43, 0.43])
    beta_rate = d.twinx()
    beta_rate.spines["right"].set_visible(True)
    px, _, pz = protocol["target_center"]
    radius = protocol["target_radius"]
    z0 = references["COM"]["com_pos"][0, 2]
    a.plot([px, px], [pz - radius, pz + radius], "-", color="#92ab91", lw=2)
    for method, ref in references.items():
        color, style = COLORS[method], STYLES[method]
        t = ref["time"]
        a.plot(*ref["com_pos"][:, [0, 2]].T, color=color, ls=style, label=method)
        com_inset.plot(ref["com_pos"][:, 0], 1000 * (ref["com_pos"][:, 2] - z0),
                       color=color, ls=style)
        if "tip_pos" in ref:
            a.plot(*ref["tip_pos"][:, [0, 2]].T, color=color, ls=style, alpha=0.85)
        vx = ref["com_vel"][:, 0]
        b.plot(t, vx, color=color, ls=style)
        vx_inset.plot(t, vx, color=color, ls=style)
        b.plot(t[-1], vx[-1], "o", color=color, ms=2.7)
        c.plot(t, ref["com_acc"][:, 0], color=color, ls=style)
        c.plot(t, ref["com_acc"][:, 2], color=color, ls=":", alpha=0.75)
        if "beta" in ref:
            d.plot(t, np.rad2deg(ref["beta"]), color=color, ls=style)
            beta_rate.plot(t, ref["beta_rate"], color=color, ls=":", alpha=0.65)
            beta_rate.plot(t[-1], ref["beta_rate"][-1], "o", color=color, ms=2.7)
    a.text(-0.97, 0.60, "CoM", fontsize=7.5)
    a.text(-0.97, 0.205, "HT hook tip", fontsize=7.5)
    a.legend(loc="center left", ncol=1, fontsize=7.1)
    com_inset.set(xlim=(0.50, 0.99), ylim=(-0.85, 1.05), xticks=[0.5, 0.7, 0.9],
                  yticks=[-0.5, 0, 0.5], ylabel=r"$\Delta z_Q$ (mm)")
    com_inset.yaxis.label.set_size(6.6)
    com_inset.tick_params(labelsize=6.4)
    vx_inset.set(xlim=(-0.01, 0.32), ylim=(-0.008, 0.14), xticks=[0, 0.15, 0.30],
                 yticks=[0, 0.06, 0.12])
    vx_inset.tick_params(labelsize=6.4)
    beta_rate.set(ylabel="Rod angular rate (rad/s)", ylim=(-0.36, 0.29))
    c.legend(handles=[Line2D([], [], color=GRAY, label="Forward"),
                      Line2D([], [], color=GRAY, ls=":", label="Vertical")],
             loc="upper left", fontsize=7)
    d.legend(handles=[Line2D([], [], color=GRAY, label="Inclination"),
                      Line2D([], [], color=GRAY, ls=":", label="Angular rate")],
             loc="upper left", fontsize=7)
    for ax, letter, heading, y in (
        (a, "a", "CoM and hook-tip references", "$z$ (m)"),
        (b, "b", "CoM forward velocity", "$v_{Q,x}$ (m/s)"),
        (c, "c", "CoM acceleration", "Acceleration (m/s²)"),
        (d, "d", "HT rod inclination and angular rate", "$\\beta$ (deg)"),
    ):
        panel(ax, letter, heading)
        ax.set(ylabel=y, xlabel="$x$ (m)" if ax is a else "Time (s)")
    for ax in (b, c, d):
        ax.set_xlim(0, protocol["tp_s"] + 0.03)
    save(fig, output, "figure1_reference_trajectories")


def tracking_figure(output, protocol, references, tracking):
    fig, axes = plt.subplots(2, 2, figsize=(8.45, 6.1), layout="constrained")
    a, b, c, d = axes.flat
    endpoint = protocol["tp_s"]
    radius = protocol["target_radius"]
    inset = a.inset_axes([0.46, 0.55, 0.49, 0.39])
    for method, sim in tracking.items():
        ref = references[method]
        color, style = COLORS[method], STYLES[method]
        before = sim["time"] <= endpoint + 1e-12
        display = sim["time"] <= endpoint + 0.018
        coordinates = sim["disk_relative_tip"]
        a.plot(*coordinates[display][:, [0, 2]].T, color=color, ls=style)
        inset.plot(*(1000 * coordinates[display][:, [0, 2]]).T, color=color, ls=style)
        crossing = plane_crossing(sim)
        if crossing:
            xz = 1000 * crossing["disk_relative"][[0, 2]]
            inset.plot(*xz, marker="o", ms=3.5, mfc="white", color=color)
        terminal = sim["time"].searchsorted(endpoint - 1e-12)
        if terminal < len(sim["time"]):
            inset.plot(*(1000 * coordinates[terminal, [0, 2]]), marker="x", ms=4, color=color)
        t = sim["time"][before]
        b.plot(t, sample_error(sim, ref, before, "com", "com_pos"), color=color, ls=style, label=method)
        if "tip_pos" in ref:
            c.plot(t, sample_error(sim, ref, before, "tip", "tip_pos"), color=color, ls=style)
            beta_expected = np.interp(t, ref["time"], ref["beta"])
            d.plot(t, np.rad2deg(sim["beta"][before] - beta_expected), color=color, ls=style)
    a.plot([0, 0], [-radius, radius], color="#8aa68d", lw=2)
    inset.plot([0, 0], 1000 * np.array([-radius, radius]), color="#8aa68d", lw=2,
               zorder=0)
    inset.set(xlim=(-25, 34), ylim=(-16.5, 16.5), xticks=[-20, 0, 20], yticks=[-14, 0, 14])
    inset.set(xlabel="Normal (mm)", ylabel="Vertical (mm)")
    inset.xaxis.label.set_size(6.4)
    inset.yaxis.label.set_size(6.4)
    inset.tick_params(labelsize=6.4, pad=1.4)
    a.set(xlim=(-2.05, 0.12), ylim=(-0.030, 0.044),
          xlabel="Relative forward position (m)", ylabel="Relative height (m)")
    a.legend(handles=[Line2D([], [], color=GRAY, marker="o", mfc="white", ls="", label="Plane crossing"),
                      Line2D([], [], color=GRAY, marker="x", ls="", label="$t_p$")],
             fontsize=7, loc="upper left")
    b.legend(ncol=1, fontsize=7, loc="upper right")
    for ax, letter, heading, y in (
        (b, "b", "CoM position error", "Error (mm)"),
        (c, "c", "HT hook-tip position error", "Error (mm)"),
        (d, "d", "HT rod inclination error", "Measured minus reference (deg)"),
    ):
        panel(ax, letter, heading)
        ax.set(xlabel="Time (s)", ylabel=y, xlim=(0, endpoint))
    panel(a, "a", "Measured hook-tip path and disk section")
    save(fig, output, "figure2_trajectory_tracking_performance")


def grasping_figure(output, protocol):
    fig, axes = plt.subplots(2, 2, figsize=(8.5, 5.6), layout="constrained")
    a, b, c, d = axes.flat
    penetration_axis = d.twinx()
    penetration_axis.spines["right"].set_visible(True)
    t_p = protocol["tp_s"]
    series = [(method, "0.5", COLORS[method], STYLES[method], method) for method in METHODS]
    if protocol["fine_recheck_ran"]:
        series.append(("HT-PVAJS", "0.25", "#766397", "-.", "HT-PVAJS, 0.25 ms"))
    for method, step, color, style, label in series:
        sim = read_npz(output / f"grasp_{method}_{step}ms.npz")
        t = sim["time"]
        a.plot(t, sim["com_vel"][:, 0], color=color, ls=style, label=label)
        b.plot(t, sim["load_ground_clearance"], color=color, ls=style)
        c.plot(t, np.rad2deg(sim["alpha"]), color=color, ls=style)
        d.plot(t, np.linalg.norm(sim["contact_force"], axis=1), color=color, ls=style)
        penetration = np.maximum(0, -1000 * np.nan_to_num(sim["contact_distance"], nan=0))
        penetration_axis.plot(t, penetration, color=color, ls=":", alpha=0.68)
    for ax, letter, heading, ylabel in (
        (a, "a", "Actual forward velocity", "$v_{Q,x}$ (m/s)"),
        (b, "b", "Payload ground clearance", "Box bottom height (m)"),
        (c, "c", "Passive hinge angle", "$\\alpha$ (deg)"),
        (d, "d", "Contact force and penetration near pickup", "Contact resultant (N)"),
    ):
        ax.axvline(t_p, color=GRAY, ls=":", lw=0.7, alpha=0.6)
        ax.set(xlabel="Time (s)", ylabel=ylabel, xlim=(0, t[-1]))
        panel(ax, letter, heading)
    a.legend(fontsize=7, loc="upper right")
    d.set(xlim=(t_p - 0.03, t_p + 0.47))
    penetration_axis.set_ylabel("Maximum instantaneous penetration (mm)")
    d.legend(handles=[Line2D([], [], color=GRAY, label="Resultant"),
                      Line2D([], [], color=GRAY, ls=":", label="Penetration")],
             loc="upper right", fontsize=7)
    save(fig, output, "figure3_dynamic_grasping_performance")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    output = parser.parse_args().output
    protocol = json.loads((output / "protocol.json").read_text())
    references = {key: read_npz(output / f"reference_{key}.npz") for key in METHODS}
    tracking = {key: read_npz(output / f"tracking_{key}.npz") for key in METHODS}
    plt.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8.4,
        "axes.linewidth": 0.65, "lines.linewidth": 1.35, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
    })
    reference_figure(output, protocol, references)
    tracking_figure(output, protocol, references, tracking)
    if protocol["tracking_gate_passed"]:
        grasping_figure(output, protocol)


if __name__ == "__main__":
    main()
