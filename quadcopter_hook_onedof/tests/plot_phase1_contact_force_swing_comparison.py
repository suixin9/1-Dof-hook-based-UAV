"""Compare true hook-payload contact force and passive hinge angle for Phase-1 plans."""

import csv
import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from quadcopter_hook_onedof.tests.test_hook_tip_flatness_phase1 import _run_reference


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "data/simu_phase1_hook_tip_flatness.pickle"
OUT = HERE / "results/phase1_contact_force_swing_comparison_20261125"


def _write_series(path, columns, arrays):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(zip(*arrays))


def main():
    with SOURCE.open("rb") as stream:
        saved = pickle.load(stream)
    indices = {r["variant"]["kind"]: i for i, r in enumerate(saved["references"])}
    choices = [("baseline_com", "COM-only plan", "#66717a"),
               ("hook_tip_flatness", "Hook-tip plan", "#17659b")]
    OUT.mkdir(parents=True, exist_ok=True)
    plotted = []
    summary = []
    for kind, label, color in choices:
        i = indices[kind]
        result = _run_reference(saved["references"][i], record_contact_force=True)
        previous = saved["results"][i]
        first = float(result["first_contact"]["time"])
        previous_first = float(previous["first_contact"]["time"])
        alpha_error = float(np.max(np.abs(result["alpha"] - previous["alpha"])))
        if abs(first - previous_first) > 0.0011 or alpha_error > 1e-8:
            raise RuntimeError(
                f"{kind}: replay differs from saved Phase-1 run: "
                f"contact {first} vs {previous_first}, alpha {alpha_error} rad"
            )
        force_time = result["hook_contact_time"]
        force = result["hook_contact_force_norm"]
        angle_deg = np.rad2deg(result["alpha"])
        _write_series(OUT / f"{kind}_contact_force_1ms.csv",
                      ("Time(s)", "positive_contact_force_N"),
                      (force_time[force > 0], force[force > 0]))
        _write_series(OUT / f"{kind}_swing_angle_10ms.csv",
                      ("Time(s)", "alpha_deg"),
                      (result["t"], angle_deg))
        plotted.append((kind, label, color, result))
        summary.append({"method": kind, "first_contact_s": first,
                        "saved_first_contact_s": previous_first,
                        "maximum_abs_swing_deg": float(np.max(np.abs(angle_deg))),
                        "peak_contact_force_N": float(np.max(force)),
                        "positive_contact_samples": int(np.count_nonzero(force > 0)),
                        "replay_max_alpha_error_rad": alpha_error})

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, (ax_force, ax_angle) = plt.subplots(1, 2, figsize=(10.3, 3.6))
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.18,
                        top=0.83, wspace=0.25)
    for _, label, color, result in plotted:
        force = result["hook_contact_force_norm"]
        # NaN creates a gap wherever there is no positive physical contact.
        positive = np.where(force > 0, force, np.nan)
        ax_force.plot(result["hook_contact_time"], positive,
                      color=color, lw=1.1, label=label)
        ax_angle.plot(result["t"], np.rad2deg(result["alpha"]),
                      color=color, lw=1.3, label=label)
    ax_force.set(title="(a) Hook–payload contact force",
                 xlabel="Time (s)", ylabel="Contact force (N)", ylim=(0, None))
    ax_angle.set(title="(b) Passive hook swing angle",
                 xlabel="Time (s)", ylabel=r"Swing angle $\alpha$ (deg)")
    for ax in (ax_force, ax_angle):
        ax.set_xlim(0, 11.01)
        ax.grid(color="#dbe0e4", alpha=0.65, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = ax_force.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02),
               ncol=2, frameon=False)
    for suffix in ("pdf", "png"):
        fig.savefig(OUT / f"contact_force_and_swing_comparison.{suffix}",
                    dpi=300, bbox_inches="tight")
    plt.close(fig)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
