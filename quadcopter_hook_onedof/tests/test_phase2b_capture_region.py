import argparse
import csv
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from quadcopter_hook_onedof.tests.test_hook_capture_boundary_phase2 import (
    _build_boundary_reference,
    _method_name,
    _nominal_contact_basis,
    _write_feature_csv,
    plot_xi_sigma_scatter,
    print_xi_sigma_summary,
)
from quadcopter_hook_onedof.tests.test_hook_capture_phase2 import (
    PHASE2_DATA_DIR,
    print_phase2_summary,
    run_reference_phase2,
)
from quadcopter_hook_onedof.tests.test_hook_tip_flatness_phase1 import (
    _make_initial_perturbation,
)


DESIGN_PATH = os.path.join(PHASE2_DATA_DIR, "phase2b_capture_region_design.csv")
ROWS_PATH = os.path.join(PHASE2_DATA_DIR, "phase2b_capture_region_rows.csv")
PICKLE_PATH = os.path.join(PHASE2_DATA_DIR, "simu_phase2b_capture_region.pickle")
OUTPUT_PREFIX = "phase2b_capture_region"
PERTURBATION_SEED = 20260922
REPEATS_PER_NOMINAL = 10


def _read_design(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    converted = []
    integer_keys = ("nominal_id", "design_seed")
    string_keys = ("sampling_stratum", "selector_dataset")
    for row in rows:
        item = {}
        for key, value in row.items():
            if key in integer_keys:
                item[key] = int(value)
            elif key in string_keys:
                item[key] = value
            else:
                item[key] = float(value)
        converted.append(item)
    return sorted(converted, key=lambda row: row["nominal_id"])


def _all_perturbations(n_nominals, repeats, seed):
    rng = np.random.default_rng(seed)
    return {
        (nominal_id, repeat): _make_initial_perturbation(rng)
        for nominal_id in range(n_nominals)
        for repeat in range(repeats)
    }


def _save(rows, design, seed, repeats):
    rows = sorted(rows, key=lambda row: (int(row["nominal_id"]), int(row["repeat_idx"])))
    _write_feature_csv(rows, ROWS_PATH)
    with open(PICKLE_PATH, "wb") as f:
        pickle.dump({
            "phase": "Phase 2B: independent local capture-region identification",
            "state_features": (
                "xi_sigma_dp_z", "xi_sigma_vn", "xi_sigma_vt", "sigma_beta",
            ),
            "design_path": DESIGN_PATH,
            "perturbation_seed": seed,
            "repeats_per_nominal": repeats,
            "design": design,
            "rows": rows,
        }, f)


def run_phase2b(design_path=DESIGN_PATH, repeats=REPEATS_PER_NOMINAL,
                seed=PERTURBATION_SEED, resume=True):
    design = _read_design(design_path)
    if not design:
        raise RuntimeError(f"No nominal conditions in {design_path}")
    expected_ids = list(range(len(design)))
    if [row["nominal_id"] for row in design] != expected_ids:
        raise ValueError("Phase-2B nominal IDs must be contiguous from zero")

    rows = []
    if resume and os.path.exists(PICKLE_PATH):
        with open(PICKLE_PATH, "rb") as f:
            saved = pickle.load(f)
        if saved.get("perturbation_seed") != seed or saved.get("repeats_per_nominal") != repeats:
            raise ValueError("Existing Phase-2B checkpoint uses different seed or repeat count")
        rows = list(saved.get("rows", []))
    completed = {
        (int(row["nominal_id"]), int(row["repeat_idx"]))
        for row in rows
    }

    normal_world, tangent_world, entry_basis_payload, _ = _nominal_contact_basis()
    perturbations = _all_perturbations(len(design), repeats, seed)
    total = len(design) * repeats
    for design_row in design:
        nominal_id = design_row["nominal_id"]
        reference = _build_boundary_reference(
            design_row["dp_z_cmd"],
            design_row["vn_cmd"],
            design_row["vt_cmd"],
            normal_world,
            tangent_world,
        )
        changed = False
        for repeat_idx in range(repeats):
            if (nominal_id, repeat_idx) in completed:
                continue
            progress = nominal_id * repeats + repeat_idx + 1
            case_id = f"phase2b_n{nominal_id:03d}_r{repeat_idx:02d}"
            print(
                f"phase2b {progress:04d}/{total}: {case_id} "
                f"[{design_row['sampling_stratum']}]",
                flush=True,
            )
            perturbation = perturbations[(nominal_id, repeat_idx)]
            record = run_reference_phase2(
                reference,
                perturbation=perturbation,
                case_id=case_id,
                entry_basis_payload=entry_basis_payload,
            )
            row = record["features"]
            row.update(reference["variant"])
            row.update({
                "method": _method_name(reference["label"]),
                "phase": "phase2b_independent_capture_region",
                "nominal_id": nominal_id,
                "repeat_idx": repeat_idx,
                "sampling_stratum": design_row["sampling_stratum"],
                "selector_probability": design_row["selector_probability"],
                "selector_xi_dp_z": design_row["selector_xi_dp_z"],
                "selector_xi_vn": design_row["selector_xi_vn"],
                "selector_xi_vt": design_row["selector_xi_vt"],
                "selector_xi_beta": design_row["selector_xi_beta"],
                "perturbation_seed": seed,
                "perturb_drone_x": float(perturbation["drone_pos"][0]),
                "perturb_drone_y": float(perturbation["drone_pos"][1]),
                "perturb_drone_z": float(perturbation["drone_pos"][2]),
                "perturb_vel_x": float(perturbation["drone_vel"][0]),
                "perturb_vel_y": float(perturbation["drone_vel"][1]),
                "perturb_vel_z": float(perturbation["drone_vel"][2]),
                "perturb_theta": float(perturbation["theta"]),
                "perturb_alpha": float(perturbation["alpha"]),
            })
            rows.append(row)
            completed.add((nominal_id, repeat_idx))
            changed = True
        if changed:
            _save(rows, design, seed, repeats)

    _save(rows, design, seed, repeats)
    print_phase2_summary(rows, phase_name="Phase 2B")
    print_xi_sigma_summary(rows)
    plot_xi_sigma_scatter(rows, prefix=OUTPUT_PREFIX)
    print(f"Saved Phase-2B rows to: {ROWS_PATH}")
    print(f"Saved Phase-2B checkpoint to: {PICKLE_PATH}")
    return rows


def main():
    parser = argparse.ArgumentParser(description="Run independent Phase-2B rigid-hook trials")
    parser.add_argument("--design", default=DESIGN_PATH)
    parser.add_argument("--repeats", type=int, default=REPEATS_PER_NOMINAL)
    parser.add_argument("--seed", type=int, default=PERTURBATION_SEED)
    parser.add_argument("--fresh", action="store_true", help="Ignore an existing checkpoint")
    args = parser.parse_args()
    run_phase2b(
        design_path=args.design,
        repeats=args.repeats,
        seed=args.seed,
        resume=not args.fresh,
    )
    plt.close("all")


if __name__ == "__main__":
    main()
