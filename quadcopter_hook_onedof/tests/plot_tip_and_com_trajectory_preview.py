"""Paper-style preview of the planned hook tip and corresponding COM paths."""

import csv
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


HERE = Path(__file__).resolve().parent
DATA = HERE / "data/simu_phase1_hook_tip_flatness.pickle"
OUT = HERE / "results/tip_com_trajectory_preview_20261125"


def main():
    with DATA.open("rb") as stream:
        saved = pickle.load(stream)
    by_kind = {r["variant"]["kind"]: r for r in saved["references"]}
    tip_case = by_kind["hook_tip_flatness"]
    baseline = by_kind["baseline_com"]
    tip = np.asarray(tip_case["hook_pos_ref"])
    mapped_com = np.asarray(tip_case["pos_ref"])
    baseline_com = np.asarray(baseline["pos_ref"])
    dt = 0.01
    t_contact = float(saved["results"][2]["hook_time"])
    contact_index = int(round(t_contact / dt))
    time = np.arange(contact_index + 1) * dt
    target = np.asarray(tip_case["flatness_debug"]["payload_hook_point_ref"])
    assert len(tip) > contact_index and len(baseline_com) > contact_index
    OUT.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9,
        "axes.labelsize": 10, "axes.titlesize": 10,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    blue, orange, grey = "#17659b", "#cf6d24", "#66717a"
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.15),
                             gridspec_kw={"width_ratios": [1.48, 1.0]},
                             )
    fig.subplots_adjust(left=0.075, right=0.975, bottom=0.21,
                        top=0.89, wspace=0.31)
    for ax in axes:
        ax.plot(tip[:contact_index + 1, 0], tip[:contact_index + 1, 2],
                color=blue, lw=2.0, zorder=3)
        ax.plot(mapped_com[:contact_index + 1, 0], mapped_com[:contact_index + 1, 2],
                color=orange, lw=2.0, zorder=3)
        ax.plot(baseline_com[:contact_index + 1, 0], baseline_com[:contact_index + 1, 2],
                color=grey, lw=1.65, ls=(0, (5, 3)), zorder=2)
        ax.scatter(target[0], target[2], s=65, marker="*", color="#a94242", zorder=6)
        ax.set(xlabel="X (m)", ylabel="Z (m)")
        ax.grid(color="#d9dfe3", lw=0.55, alpha=0.8)
        ax.spines[["top", "right"]].set_visible(False)

    axes[0].set_title("(a) Full approach")
    axes[0].set_xlim(-2.16, 0.15)
    axes[0].set_ylim(-0.055, 0.76)
    axes[1].set_title("(b) Near planned contact")
    axes[1].set_xlim(-0.39, 0.19)
    axes[1].set_ylim(0.07, 0.72)
    axes[1].set_aspect("equal", adjustable="box")

    zoom = axes[1]
    # One thin connector shows the planned geometry at the *same* time.
    zoom.plot([tip[contact_index, 0], mapped_com[contact_index, 0]],
              [tip[contact_index, 2], mapped_com[contact_index, 2]],
              color="#9ca7ad", lw=1.2, ls=":", zorder=1)
    for point, color, marker in ((tip[contact_index], blue, "o"),
                                 (mapped_com[contact_index], orange, "o"),
                                 (baseline_com[contact_index], grey, "s")):
        zoom.scatter(point[0], point[2], s=35, color=color, marker=marker,
                     edgecolor="white", linewidth=0.7, zorder=7)
    zoom.annotate(r"$t_c=3.67$ s", xy=(mapped_com[contact_index, 0],
                  mapped_com[contact_index, 2]), xytext=(-0.31, 0.675),
                  arrowprops={"arrowstyle": "-", "color": "#68727a", "lw": 0.7},
                  color="#333333", fontsize=9)

    handles = [
        Line2D([0], [0], color=blue, lw=2, label="Planned hook-tip path"),
        Line2D([0], [0], color=orange, lw=2, label="Mapped vehicle COM path"),
        Line2D([0], [0], color=grey, lw=1.6, ls=(0, (5, 3)),
               label="COM-only baseline path"),
        Line2D([0], [0], color="#a94242", marker="*", lw=0, ms=9,
               label="Target hook reference"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.035),
               ncol=4, frameon=False, columnspacing=1.5, handlelength=2.2,
               fontsize=8.0)
    for suffix in ("png", "pdf"):
        fig.savefig(OUT / f"hook_tip_mapped_com_vs_com_only.{suffix}",
                    dpi=300, bbox_inches="tight")
    plt.close(fig)

    with (OUT / "planned_trajectories_precontact.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("time_s", "tip_x_m", "tip_z_m", "mapped_com_x_m",
                         "mapped_com_z_m", "com_only_x_m", "com_only_z_m"))
        writer.writerows(zip(time, tip[:contact_index + 1, 0],
                             tip[:contact_index + 1, 2], mapped_com[:contact_index + 1, 0],
                             mapped_com[:contact_index + 1, 2], baseline_com[:contact_index + 1, 0],
                             baseline_com[:contact_index + 1, 2]))
    print(f"Saved preview to {OUT}; planned contact t={t_contact:.2f} s")


if __name__ == "__main__":
    main()
