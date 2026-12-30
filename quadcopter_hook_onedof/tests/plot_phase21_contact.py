"""Draw the three Phase 2.1 contact diagnostics from saved physical samples."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
import numpy as np
from scipy.spatial import ConvexHull

from quadcopter_hook_onedof.planning.phase1_geometry import load_scene
from quadcopter_hook_onedof.tests.run_phase21_contact import FOCUS, read_npz


COLORS = ["#355e83", "#ba5229", "#257b6e"]
HOOK_BLUE, HOOK_ORANGE = "#367aa0", "#c97a26"
CONTACT = "#3d7250"
phi = np.linspace(0, 2 * np.pi, 48)
CIRCLE = np.column_stack((np.cos(phi), np.sin(phi)))
PROJECTION = np.array([[1.0, 0.30, 0.0], [-0.30, 1.0, 1.95]])
PROJECTION /= np.linalg.norm(PROJECTION, axis=1)[:, None]


def title(ax, letter, text):
    ax.set_title(f"({letter}) {text}", loc="left", fontsize=9, fontweight="semibold")


def save(fig, directory, filename):
    for ext in ("pdf", "png"):
        fig.savefig(directory / f"{filename}.{ext}", dpi=420, bbox_inches="tight")
    plt.close(fig)


def capsules_panel(ax, raw, time, radii, pair=None):
    i = int(np.argmin(abs(raw["pair_time"] - time)))
    instant = raw["pair_time"][i]
    drone = raw["drone_capsule_start"][i], raw["drone_capsule_end"][i]
    payload = raw["payload_capsule_start"][i], raw["payload_capsule_end"][i]
    events = raw["contact_step"] == raw["pair_step"][i]
    if pair is None:
        candidates = np.flatnonzero(events)
        if len(candidates):
            index = candidates[np.argmin(raw["distance"][candidates])]
            g1, g2 = raw["geom_pair"][index]
            pair = (int(np.flatnonzero(raw["hook_geom_ids"] == g1)[0]),
                    int(np.flatnonzero(raw["payload_geom_ids"] == g2)[0]))
        else:
            pair = np.unravel_index(np.argmin(raw["axis_distance"][i]), raw["axis_distance"][i].shape)
    a, b = pair
    origin = (payload[0][5] + payload[1][5]) / 2

    def project(points):
        return 1000 * ((points - origin) @ PROJECTION.T)

    for endpoints, color, selection, radius in (
        (drone, HOOK_BLUE, a, radii[0]), (payload, HOOK_ORANGE, b, radii[1])
    ):
        for n, (start, end) in enumerate(zip(*endpoints)):
            p, q = project(np.vstack((start, end)))
            outline = np.vstack((p + 1000 * radius[n] * CIRCLE, q + 1000 * radius[n] * CIRCLE))
            hull = ConvexHull(outline)
            highlight = n == selection
            ax.add_patch(Polygon(outline[hull.vertices], facecolor=color, edgecolor=color,
                                 alpha=0.25 if highlight else 0.08, lw=0.75))
            ax.plot([p[0], q[0]], [p[1], q[1]], color=color, lw=1.35 if highlight else 0.6,
                    alpha=1 if highlight else 0.30)
            if highlight:
                label_position = p + 0.14 * (q - p)
                ax.annotate(f"{'D' if endpoints is drone else 'P'}{n}", label_position,
                            xytext=(1, 4), textcoords="offset points", color=color, fontsize=8)
    first = raw["closest_drone"][i, a, b]
    second = raw["closest_payload"][i, a, b]
    line = project(np.stack((first, second)))
    ax.plot(*line.T, color="#222836", ls="--", lw=0.85, marker=".", ms=3)
    ids = raw["hook_geom_ids"][a], raw["payload_geom_ids"][b]
    match = np.flatnonzero(events & np.all(raw["geom_pair"] == ids, axis=1))
    if len(match):
        j = match[np.argmin(raw["distance"][match])]
        c = raw["position_world"][j]
        n = raw["normal_on_payload_world"][j]
        start, end = project(np.stack((c, c + 0.012 * n)))
        ax.plot(*start, color=CONTACT, marker="o", ms=3)
        ax.annotate("", end, start, arrowprops={"arrowstyle": "-|>", "color": CONTACT, "lw": 1.25})
    axis_gap = 1000 * raw["axis_distance"][i, a, b]
    surface_gap = 1000 * raw["axis_surface_distance"][i, a, b]
    ax.text(0.04, 0.05, f"$d_{{axis}}$ {axis_gap:.3f} mm   $d_{{surf}}$ {surface_gap:+.3f} mm",
            transform=ax.transAxes, fontsize=7.6,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88, "pad": 1})
    ax.set(xlim=(-25, 35), ylim=(-35, 24), aspect="equal",
           xticks=[-20, 0, 20], yticks=[-30, -15, 0, 15])
    return instant


def geometry_figure(output, soft, hard, protocol):
    one, half = soft[1.0], soft[0.5]
    a, b = FOCUS[0]
    g1, g2 = half["hook_geom_ids"][a], half["payload_geom_ids"][b]
    jumps = half["single_contact_normal_jumps"]
    focus_jumps = jumps[(jumps[:, 1] == g1) & (jumps[:, 2] == g2)]
    flip_time = focus_jumps[0, 0]
    separation = protocol["comparisons"]["original_1_vs_0.5"]["first_relative_hook_divergence_s"]
    t_contact = one["time"][np.flatnonzero(one["hook_contact"])[0]]
    t_hard = hard["time"][np.nanargmin(hard["contact_distance"])]
    model = load_scene()
    radii = (model.geom_size[one["hook_geom_ids"], 0], model.geom_size[one["payload_geom_ids"], 0])
    fig, axes = plt.subplots(2, 3, figsize=(9.8, 6.4), layout="constrained")
    for ax, letter, (raw, time, pair, text) in zip(axes.flat, "abcdef", (
        (one, t_contact, None, "First contact, 1 ms"),
        (half, flip_time - 0.0005, (a, b), "Before flip, 0.5 ms"),
        (half, flip_time, (a, b), "After flip, 0.5 ms"),
        (one, separation, (a, b), "Separated poses, 1 ms"),
        (half, separation, (a, b), "Separated poses, 0.5 ms"),
        (hard, t_hard, None, "5 ms time constant, 0.5 ms step"),
    )):
        sampled = capsules_panel(ax, raw, time, radii, pair)
        title(ax, letter, f"{text}  |  {sampled:.4f} s")
    for ax in axes[-1]:
        ax.set_xlabel("Projected distance (mm)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Projected distance (mm)")
    axes[-1, 1].legend(handles=[
        Line2D([], [], color=HOOK_BLUE, label="Drone capsule axis (D)"),
        Line2D([], [], color=HOOK_ORANGE, label="Payload capsule axis (P)"),
        Line2D([], [], color=CONTACT, marker=">", label="Normal on payload"),
    ], loc="upper center", bbox_to_anchor=(0.5, -0.34), ncol=3, fontsize=8, frameon=False)
    save(fig, output, "figureA_contact_geometry_evolution")


def pair_trace(raw, pair, reference=None):
    a, b = pair
    ids = raw["hook_geom_ids"][a], raw["payload_geom_ids"][b]
    indices = np.flatnonzero(np.all(raw["geom_pair"] == ids, axis=1))
    normals = raw["normal_on_payload_world"]
    if reference is None:
        reference = normals[indices[0]]
    trace = np.full(len(raw["pair_time"]), np.nan)
    # Keep the deepest point when a pair yields more than one manifold contact.
    step = raw["contact_step"][indices]
    ordering = indices[np.lexsort((raw["distance"][indices], step))]
    _, first = np.unique(raw["contact_step"][ordering], return_index=True)
    kept = ordering[first]
    where = np.searchsorted(raw["pair_step"], raw["contact_step"][kept])
    trace[where] = np.rad2deg(np.arccos(np.clip(normals[kept] @ reference, -1, 1)))
    return trace, reference


def numerical_figure(output, soft, protocol):
    fig, ax = plt.subplots(2, 2, figsize=(8.0, 5.65), sharex=True, layout="constrained")
    t_contact = soft[1.0]["time"][np.flatnonzero(soft[1.0]["hook_contact"])[0]]
    end = t_contact + 0.15
    start = t_contact - 0.006
    references = [pair_trace(soft[0.5], pair)[1] for pair in FOCUS]
    for color, (step, raw) in zip(COLORS, soft.items()):
        t = raw["time"]
        trace = np.maximum(0, -1000 * np.nan_to_num(raw["contact_distance"], nan=0))
        ax[0, 0].plot(t, trace, color=color, label=f"{step:g} ms")
        for pair, ref, ls in zip(FOCUS, references, ("-", "--")):
            angle, _ = pair_trace(raw, pair, ref)
            ax[0, 1].plot(raw["pair_time"], angle, color=color, ls=ls, lw=1.15)
        ax[1, 0].plot(t, 1000 * raw["load_com"][:, 2], color=color)
        ax[1, 1].plot(t, np.linalg.norm(raw["contact_force"], axis=1), color=color)
    split = protocol["comparisons"]["original_1_vs_0.5"]["first_force_divergence_0.1N_s"]
    for pane in ax.flat:
        pane.axvline(split, lw=0.75, ls=":", color="0.4")
        pane.set_xlim(start, end)
    ax[0, 0].legend(ncol=3, fontsize=8, loc="upper right")
    ax[0, 1].legend(handles=[
        Line2D([], [], color="0.25", ls="-", label="D2 / P5"),
        Line2D([], [], color="0.25", ls="--", label="D2 / P6"),
    ], fontsize=8, loc="center right")
    ax[0, 1].set_yticks([0, 45, 90, 135, 180])
    lo, hi = start, end
    values = np.concatenate([
        s["load_com"][(s["time"] >= lo) & (s["time"] <= hi), 2] for s in soft.values()
    ]) * 1000
    ax[1, 0].set_ylim(values.min() - 0.005, values.max() + 0.005)
    ax[1, 0].ticklabel_format(axis="y", style="plain", useOffset=False)
    for pane, letter, caption, ylabel in zip(
        ax.flat, "abcd", ("Maximum instantaneous penetration", "Normal rotation from initial contact",
                         "Payload height", "Contact resultant on payload"),
        ("Penetration (mm)", "Normal angle (deg)", "Box CoM height (mm)", "Force (N)"),
    ):
        title(pane, letter, caption)
        pane.set_ylabel(ylabel)
    for pane in ax[-1]:
        pane.set_xlabel("Time (s)")
    save(fig, output, "figureB_contact_numerical_consistency")


def compliance_figure(output, rows, protocol):
    fig, ax = plt.subplots(2, 2, figsize=(7.7, 5.25), layout="constrained")
    settings = protocol["configuration"]["time_constants_ms"]
    tau_selected = protocol["selected_tau_ms"]
    coarse = protocol["configuration"]["compliance_step_ms"]
    fine = protocol["configuration"]["verification_step_ms"]

    def get(mode, dt, tau, field):
        row = next((r for r in rows if r["mode"] == mode and float(r["dt_ms"]) == dt
                    and float(r["tau_ms"]) == tau), None)
        return np.nan if row is None else float(row[field])

    x = np.arange(len(settings))
    for pane, letter, caption, field, ylabel in zip(
        ax.flat, "abcd", ("Maximum dynamic penetration", "Peak dynamic contact force",
                         "Final load height", "Static vertical support"),
        ("max_penetration_mm", "peak_force_N", "end_load_com_m", "settled_vertical_force_N"),
        ("Penetration (mm)", "Force (N)", "Box CoM height (m)", "Mean vertical force (N)"),
    ):
        static = letter == "d"
        mode = "bench" if static else "dynamic"
        y = [get(mode, coarse, tau, field) for tau in settings]
        secondary = [get(mode, fine, tau, field) if tau == tau_selected else np.nan for tau in settings]
        pane.bar(x - 0.15, y, width=0.29, color=COLORS[0], label=f"{coarse:g} ms step")
        pane.bar(x + 0.15, secondary, width=0.29, color=COLORS[2], label=f"{fine:g} ms step")
        pane.set(xticks=x, xticklabels=[f"{tau:g}" for tau in settings],
                 xlabel="Contact time constant (ms)", ylabel=ylabel)
        title(pane, letter, caption)
    ax[0, 0].axhline(1, color="0.33", ls=":", lw=0.9, label="1 mm diagnostic target")
    ax[0, 0].legend(fontsize=7, loc="upper right")
    ax[1, 1].axhline(protocol["payload_weight_N"], color="#962d29", ls="--", lw=1.0,
                     label=f"Weight ({protocol['payload_weight_N']:.4f} N)")
    ax[1, 1].set_ylim(0, 0.71)
    ax[1, 1].legend(fontsize=7, loc="lower right")
    save(fig, output, "figureC_effect_of_contact_compliance")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    output = parser.parse_args().output
    protocol = json.loads((output / "protocol.json").read_text())
    with (output / "summary.csv").open() as source:
        rows = list(csv.DictReader(source))
    soft = {step: read_npz(output / f"tau20_dt{step:g}.npz")
            for step in protocol["configuration"]["steps_ms"]}
    hard = read_npz(output / f"tau{protocol['selected_tau_ms']:g}_dt0.5.npz")
    plt.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8.4,
        "axes.linewidth": 0.65, "lines.linewidth": 1.35, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
    })
    geometry_figure(output, soft, hard, protocol)
    numerical_figure(output, soft, protocol)
    compliance_figure(output, rows, protocol)


if __name__ == "__main__":
    main()
