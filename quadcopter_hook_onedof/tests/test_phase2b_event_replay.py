import argparse
import csv
import os
import pickle

import numpy as np

from quadcopter_hook_onedof.tests.test_hook_capture_boundary_phase2 import (
    _build_boundary_reference,
    _method_name,
    _nominal_contact_basis,
    _write_feature_csv,
)
from quadcopter_hook_onedof.tests.test_hook_capture_phase2 import (
    PHASE2_DATA_DIR,
    run_reference_phase2,
)
from quadcopter_hook_onedof.tests.test_phase2b_capture_region import (
    DESIGN_PATH,
    PERTURBATION_SEED,
    REPEATS_PER_NOMINAL,
    ROWS_PATH as ORIGINAL_ROWS_PATH,
    _all_perturbations,
    _read_design,
)


ROWS_PATH = os.path.join(PHASE2_DATA_DIR, "phase2b_event_replay_rows.csv")
PICKLE_PATH = os.path.join(PHASE2_DATA_DIR, "simu_phase2b_event_replay.pickle")
SECTION_COORDINATES_M = (0.010, 0.020, 0.025)
LEGACY_SECTION_FIELDS = {
    "xi_sigma_dp_z": "sigma10_dp_z",
    "xi_sigma_vn": "sigma10_vn",
    "xi_sigma_vt": "sigma10_vt",
    "sigma_beta": "sigma10_beta",
    "sigma_dbeta": "sigma10_dbeta",
    "sigma_an": "sigma10_an",
    "sigma_at": "sigma10_at",
}


def _read_original_rows(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return {row["case_id"]: row for row in rows}


def _as_bool(value):
    return value in (True, 1, "1", "True", "true")


def _add_replay_checks(row, original):
    row["replay_outcome_match"] = row["outcome"] == original["outcome"]
    row["replay_capture_mode_match"] = (
        row["capture_mode"] == original["capture_mode"]
    )
    row["replay_lock_label_match"] = (
        bool(row["lock_ever_entered"])
        == _as_bool(original["lock_ever_entered"])
    )
    for old_key, new_key in LEGACY_SECTION_FIELDS.items():
        row[f"replay_delta_{old_key}"] = (
            float(row[new_key]) - float(original[old_key])
        )


def _save(rows, design, seed, repeats):
    rows = sorted(
        rows,
        key=lambda row: (int(row["nominal_id"]), int(row["repeat_idx"])),
    )
    _write_feature_csv(rows, ROWS_PATH)
    with open(PICKLE_PATH, "wb") as f:
        pickle.dump({
            "phase": "Phase 2B instrumentation replay",
            "section_coordinates_m": SECTION_COORDINATES_M,
            "precontact_primary_features": ("dp_z", "vn", "vt", "beta"),
            "precontact_diagnostic_features": ("dbeta", "an", "at"),
            "entry_primary_features": ("vn", "vt", "beta", "dbeta"),
            "design_path": DESIGN_PATH,
            "original_rows_path": ORIGINAL_ROWS_PATH,
            "perturbation_seed": seed,
            "repeats_per_nominal": repeats,
            "design": design,
            "rows": rows,
        }, f)


def _validate_complete_replay(rows, expected_count):
    if len(rows) != expected_count:
        raise RuntimeError(
            f"Replay produced {len(rows)} rows; expected {expected_count}."
        )
    checks = (
        "replay_outcome_match",
        "replay_capture_mode_match",
        "replay_lock_label_match",
        "entry_matches_lock_label",
    )
    for key in checks:
        mismatches = [row["case_id"] for row in rows if not _as_bool(row[key])]
        if mismatches:
            raise RuntimeError(
                f"{key} failed for {len(mismatches)} cases; first: {mismatches[0]}"
            )
    max_delta = max(
        abs(float(row[f"replay_delta_{old_key}"]))
        for row in rows
        for old_key in LEGACY_SECTION_FIELDS
    )
    if max_delta > 1e-12:
        raise RuntimeError(
            f"The replay changed legacy Sigma10 values (max delta {max_delta:.3e})."
        )
    return max_delta


def _print_summary(rows, max_delta):
    counts = {
        outcome: sum(row["event_outcome"] == outcome for row in rows)
        for outcome in ("N", "E", "S")
    }
    print(
        "Event outcomes: "
        + ", ".join(f"{key}={value}" for key, value in counts.items())
    )
    for coordinate in SECTION_COORDINATES_M:
        prefix = f"sigma{int(round(1000.0 * coordinate))}"
        reached = sum(bool(row[f"{prefix}_reached"]) for row in rows)
        before = sum(bool(row[f"{prefix}_before_contact"]) for row in rows)
        print(
            f"{prefix}: reached={reached}/{len(rows)}, "
            f"before_contact={before}/{len(rows)}"
        )
    print(f"Engagement entries: {sum(bool(row['entry_reached']) for row in rows)}")
    print(f"Maximum legacy Sigma10 replay delta: {max_delta:.3e}")


def run_event_replay(design_path=DESIGN_PATH, repeats=REPEATS_PER_NOMINAL,
                     seed=PERTURBATION_SEED, resume=True):
    design = _read_design(design_path)
    if not design:
        raise RuntimeError(f"No nominal conditions in {design_path}")
    expected_ids = list(range(len(design)))
    if [row["nominal_id"] for row in design] != expected_ids:
        raise ValueError("Phase-2B nominal IDs must be contiguous from zero")

    original_rows = _read_original_rows(ORIGINAL_ROWS_PATH)
    expected_count = len(design) * repeats
    if len(original_rows) != expected_count:
        raise ValueError(
            f"Original Phase-2B data contain {len(original_rows)} rows; "
            f"expected {expected_count}."
        )

    rows = []
    if resume and os.path.exists(PICKLE_PATH):
        with open(PICKLE_PATH, "rb") as f:
            saved = pickle.load(f)
        if (
            saved.get("perturbation_seed") != seed
            or saved.get("repeats_per_nominal") != repeats
            or tuple(saved.get("section_coordinates_m", ()))
            != SECTION_COORDINATES_M
        ):
            raise ValueError(
                "Existing replay checkpoint uses different instrumentation settings"
            )
        rows = list(saved.get("rows", []))
    completed = {
        (int(row["nominal_id"]), int(row["repeat_idx"])) for row in rows
    }

    normal_world, tangent_world, entry_basis_payload, _ = _nominal_contact_basis()
    perturbations = _all_perturbations(len(design), repeats, seed)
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
                f"event replay {progress:04d}/{expected_count}: {case_id} "
                f"[{design_row['sampling_stratum']}]",
                flush=True,
            )
            perturbation = perturbations[(nominal_id, repeat_idx)]
            record = run_reference_phase2(
                reference,
                perturbation=perturbation,
                case_id=case_id,
                entry_basis_payload=entry_basis_payload,
                section_coordinates=SECTION_COORDINATES_M,
            )
            row = record["features"]
            row.update(reference["variant"])
            row.update({
                "method": _method_name(reference["label"]),
                "phase": "phase2b_event_replay",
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
            _add_replay_checks(row, original_rows[case_id])
            rows.append(row)
            completed.add((nominal_id, repeat_idx))
            changed = True
        if changed:
            _save(rows, design, seed, repeats)

    _save(rows, design, seed, repeats)
    max_delta = _validate_complete_replay(rows, expected_count)
    _print_summary(rows, max_delta)
    print(f"Saved replay rows to: {ROWS_PATH}")
    print(f"Saved replay checkpoint to: {PICKLE_PATH}")
    return rows


def main():
    parser = argparse.ArgumentParser(
        description="Replay Phase 2B with pre-contact sections and lock-entry logging"
    )
    parser.add_argument("--design", default=DESIGN_PATH)
    parser.add_argument("--repeats", type=int, default=REPEATS_PER_NOMINAL)
    parser.add_argument("--seed", type=int, default=PERTURBATION_SEED)
    parser.add_argument(
        "--fresh", action="store_true", help="Ignore an existing replay checkpoint"
    )
    args = parser.parse_args()
    run_event_replay(
        design_path=args.design,
        repeats=args.repeats,
        seed=args.seed,
        resume=not args.fresh,
    )


if __name__ == "__main__":
    main()
