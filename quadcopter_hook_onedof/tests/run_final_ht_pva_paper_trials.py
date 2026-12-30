"""Run the 100 frozen-input trials for the selected +0.75 m/s² HT-PVA reference."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
from shutil import copyfile

import numpy as np

from export_antal_paper_figures import checked_inputs
from export_paper_final_grasping import read_rows
from run_antal_hover_paper_trials import OUTPUT as ORIGINAL, ROOT
from run_hook_aperture_validation import union_rows
from run_ht_pva_contact_optimization import OUTPUT as OPTIMIZATION, STEP, job, worker_setup
from run_paper_final_grasping import METHODS, sha256


OUTPUT = ROOT / "tests/results/g3_closed_ring_optimized_paper_20261208"
FORMAL = ROOT / "tests/results/g3_closed_ring_paper_release_20261208/formal_default.json"
AX = .75
PROFILE = "original"
NOMINAL = "ax+0.75_t00_0.5ms"


def prepare(output):
    protocol, source_rows, original_nominal, source_hashes = checked_inputs()
    choice = json.loads((OPTIMIZATION / "selected_candidate.json").read_text())
    assert choice["ax_mps2"] == AX and choice["lift_profile"] == PROFILE
    assert protocol["physics_step_s"] == STEP
    official = json.loads(FORMAL.read_text())
    for name, digest in {**{str((ORIGINAL / p).relative_to(ROOT)): h for p,h in
                            official["source_tables_sha256"].items()}, **official["pinned_files_sha256"]}.items():
        if sha256(ROOT / name) != digest:
            raise ValueError(f"Historical paper input changed: {name}")
    output.mkdir(parents=True, exist_ok=False)
    for name in ("raw", "references", "contact_windows"):
        (output / name).mkdir()
    copyfile(ORIGINAL / "paired_samples.csv", output / "paired_samples.csv")
    for folder in ("raw", "references"):
        copyfile(OPTIMIZATION / folder / f"{NOMINAL}.npz", output / folder / f"{NOMINAL}.npz")
    nominal_paths = {k: os.path.relpath(p, output) for k, p in original_nominal.items() if k != "ht"}
    nominal_paths["ht"] = f"raw/{NOMINAL}.npz"
    manifest = {**protocol, "ht_pva_target_plane_ax_mps2": AX, "lift_profile": PROFILE,
                "nominal_sources_relative_to_output": nominal_paths, "previous_full_dataset_sha256": source_hashes,
                "previous_formal_protocol_sha256": sha256(FORMAL), "original_formal_records_retained": 300,
                "reused_com_trials": 200, "executed_ht_pva_trials": 100,
                "optimization_protocol_sha256": sha256(OPTIMIZATION / "protocol.json"),
                "selected_profile_sha256": sha256(OPTIMIZATION / "selected_candidate.json"),
                "nominal_source_hashes": {str((output / path).resolve().relative_to(ROOT)): sha256(output / path)
                                          for path in nominal_paths.values()},
                "planner_sha256": sha256(ROOT / "tests/run_ht_pva_contact_optimization.py")}
    (output / "protocol.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return source_rows


def execute(spec):
    condition, sample = spec
    # Remove only the estimation bias in the clean cohort. Physical initial states are shared.
    applied = {**sample, "estimate_dy_mm": "0", "estimate_dz_mm": "0"} if condition == "clean" else sample
    # The shared runner names archives by trial ID. A separate series ID avoids collisions between cohorts.
    row = job((AX, {**applied, "trial": str(int(sample["trial"]) + (0 if condition == "clean" else 50))},
               STEP, PROFILE))
    if not row["reference_feasible"]:
        raise ValueError(f"Selected reference failed screening for {condition} trial {sample['trial']}")
    return {**row, "condition": condition, "trial": int(sample["trial"]), "child_seed": sample["child_seed"],
            "data_origin": "rerun_optimized_ht_pva"}


def combine(output, old, revised):
    merged = {(r["condition"], int(r["trial"]), r["method_key"]): {**r,
              "source_npz": os.path.relpath((ORIGINAL / r["source_npz"]).resolve(), output),
              "data_origin": "reused_original_com"} for r in old if r["method_key"] != "ht"}
    for row in revised:
        key = (row["condition"], row["trial"], "ht")
        assert key not in merged and row["method_key"] == "ht"
        merged[key] = row
    order = [(condition, trial, method) for condition in ("clean", "noisy")
             for trial in range(1, 51) for method in METHODS]
    assert len(merged) == 300 and set(merged) == set(order)
    for condition, trial, method in order:
        row = merged[condition, trial, method]
        anchor = merged[condition, trial, "com"]
        assert row["child_seed"] == anchor["child_seed"]
        for key in ("estimate_dy_mm", "estimate_dz_mm", "step_ms"):
            assert float(row[key]) == float(anchor[key])
        assert (output / row["source_npz"]).is_file()
        if method == "ht":
            with np.load(output / row["source_npz"]) as new, np.load(output / anchor["source_npz"]) as previous:
                for key in ("initial_qpos", "initial_qvel", "initial_ctrl"):
                    np.testing.assert_array_equal(new[key], previous[key])
                np.testing.assert_array_equal(new["target_center"][0], previous["target_center"][0])
    union_rows(output / "optimized_ht_pva_trials.csv", revised)
    union_rows(output / "trials.csv", [merged[key] for key in order])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    output = args.output.resolve()
    old = prepare(output)
    samples = read_rows(output / "paired_samples.csv")
    assert [int(row["trial"]) for row in samples] == list(range(1, 51))
    with ProcessPoolExecutor(max_workers=args.workers, initializer=worker_setup, initargs=(output,)) as executor:
        revised = []
        for i, row in enumerate(executor.map(execute, [(c, s) for c in ("clean", "noisy") for s in samples]), 1):
            revised.append(row)
            if i % 20 == 0:
                print(f"{i}/100 optimized HT-PVA trials", flush=True)
    combine(output, old, revised)


if __name__ == "__main__":
    main()
