"""Replay five rule-selected trials with the frozen closed-loop planner at 0.25 ms."""

import argparse
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np

from export_paper_final_grasping import read_rows, write_rows
from run_antal_hover_paper_trials import OUTPUT as SOURCE, WORKER, AntalInspiredHover, command_plan, setup
from run_g3_disturbed_grasping import metrics
from run_hook_aperture_validation import save
from run_paper_final_grasping import CONTROL_DT, METHODS, sha256, simulate
from quadcopter_hook_onedof.tests.run_phase21_contact import read_npz
from quadcopter_hook_onedof.tests.run_phase22_approx import FINE_STEP, STEP
from render_antal_paper_side import OUTPUT


def pick_trials():
    rows = read_rows(SOURCE / "trials.csv")
    for method in METHODS:
        for successful in ("True", "False"):
            eligible = [row for row in rows if row["condition"] == "noisy" and row["method_key"] == method
                        and row["success"] == successful and row["reference_feasible"] == "True"]
            if eligible:
                yield min(eligible, key=lambda row: int(row["trial"]))


def compare(output, nominal_row, sample):
    trial = int(nominal_row["trial"])
    method = nominal_row["method_key"]
    stem = f"noisy_{trial:02d}_{method}_0p25ms.npz"
    model, geometry, target, initial, nominal = WORKER["scene"]
    np.testing.assert_allclose(model.opt.timestep, STEP, atol=1e-13, rtol=0)
    source = (SOURCE / nominal_row["source_npz"]).resolve()
    coarse = read_npz(source)
    offset = np.array([0., float(sample["estimate_dy_mm"]), float(sample["estimate_dz_mm"])]) / 1000
    np.testing.assert_array_equal(coarse["estimated_target_center_m"], target.center + offset)
    full, _, screen = command_plan("com" if method == "hover" else method, offset)
    hover = None
    if method == "hover":
        hover = AntalInspiredHover(initial, replace(target, center=target.center + offset), WORKER["route"],
                                   full, WORKER["shaping"], WORKER["settings"])
        departure = float(coarse["hover_departure_s"])
        if np.isfinite(departure):
            hold = round(departure / CONTROL_DT)
            expected = np.concatenate((hover.approach[:-1],
                                       np.repeat(hover.approach[-1:], hold - len(hover.approach) + 1, axis=0),
                                       hover.continuation))
        else:
            expected = np.concatenate((hover.approach, np.repeat(hover.approach[-1:],
                                       len(coarse["ref_time"]) - len(hover.approach), axis=0)))
        np.testing.assert_array_equal(expected, np.stack([coarse[f"ref_com_{k}"]
                                                        for k in ("pos", "vel", "acc")], axis=1))
    else:
        assert screen["feasible"]
        for key in ("pos", "vel", "acc"):
            np.testing.assert_array_equal(coarse[f"ref_com_{key}"], full[f"com_{key}"])
    model.opt.timestep = FINE_STEP
    try:
        fine = simulate(model, geometry, nominal, full, hover, WORKER["contact"], sample, record_all_contacts=True)
    finally:
        model.opt.timestep = STEP
    for key in ("initial_qpos", "initial_qvel", "initial_ctrl"):
        np.testing.assert_array_equal(fine[key], coarse[key])
    for key in ("time", "target_center"):
        np.testing.assert_array_equal(fine[key][0], coarse[key][0])
    fine.update(estimated_target_center_m=target.center + offset, true_initial_target_center_m=target.center,
                source_sha256=sha256(source), physics_step_s=FINE_STEP)
    if hover is not None:
        fine["hover_alignment_target"] = hover.align_tip
    save(output / "raw" / stem, fine)
    baseline = metrics(coarse, {"trial": trial}, method, str(source), target, None, STEP)
    refined = metrics(fine, {"trial": trial}, method, stem, target, None, FINE_STEP)
    assert baseline["success"] == (nominal_row["success"] == "True")
    result = {"condition": "noisy", "trial": trial, "method": METHODS[method], "method_key": method,
              "estimate_dy_mm": sample["estimate_dy_mm"], "estimate_dz_mm": sample["estimate_dz_mm"],
              "same_success": baseline["success"] == refined["success"],
              "coarse_npz": nominal_row["source_npz"], "fine_npz": f"raw/{stem}"}
    for label, measured in (("coarse", baseline), ("fine", refined)):
        for key in ("step_ms", "success", "primary_failure", "total_s", "first_hook_contact_s",
                    "max_penetration_full_rollout_mm", "max_payload_clearance_m", "warning_count"):
            result[f"{label}_{key}"] = measured[key]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    output = args.output / "timestep_check"
    (output / "raw").mkdir(parents=True, exist_ok=False)
    setup(SOURCE)
    assert mujoco.__version__ == "2.1.5"
    selected = list(pick_trials())
    keys = ("condition", "trial", "method_key", "success", "source_npz")
    write_rows(output / "selection.csv", [{key: row[key] for key in keys} for row in selected])
    samples = {int(row["trial"]): row for row in read_rows(SOURCE / "paired_samples.csv")}
    results = []
    for row in selected:
        result = compare(output, row, samples[int(row["trial"])])
        results.append(result)
        print(result["method_key"], result["trial"], result["coarse_success"], result["fine_success"], flush=True)
    write_rows(output / "comparison.csv", results)


if __name__ == "__main__":
    main()
