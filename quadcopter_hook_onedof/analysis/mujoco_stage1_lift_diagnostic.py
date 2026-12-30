"""Isolated positive-speed lift-shape diagnostic with a preserved C5 collision prefix."""

import argparse
import json
from pathlib import Path

import numpy as np

from quadcopter_hook_onedof.analysis.mujoco_stage1_validation import DEFAULT_OUTPUT, build_reference, rollout, write_json
from quadcopter_hook_onedof.analysis.trajectory_feasibility import digest
from quadcopter_hook_onedof.planning.post_capture_policy import apply_common_post_capture_policy


METHOD = "c5_lift_shape_diagnostic"


def run(directory=DEFAULT_OUTPUT):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    original = build_reference(manifest["config"], 1.5, "c5_continuous")
    # Existing C3 CoM policy, explicit original completion time and targets.
    # No stop, reverse motion, probe lift, online detection or physical reset.
    ref = apply_common_post_capture_policy(original, dt=.01, preserve_capture_window_s=.10,
                                          lift_total_duration_s=original["durations"][2])
    ref["variant"]["kind"] = METHOD
    splice = ref["common_post_policy"]["splice_index"]
    if np.min(ref["vel_ref"][splice:, 0]) <= 0:
        raise ValueError("Diagnostic must preserve forward motion")
    for key in ("pos_ref", "vel_ref", "acc_ref"):
        if not np.array_equal(original[key][:splice], ref[key][:splice]):
            raise ValueError("Diagnostic changed common prefix")
    info = {"method": METHOD, "policy": ref["common_post_policy"], "reference_vx_min_after_splice_mps": float(ref["vel_ref"][splice:, 0].min()),
            "reference_vx_max_after_splice_mps": float(ref["vel_ref"][splice:, 0].max()),
            "reference_acceleration_norm_peak_mps2": float(np.linalg.norm(ref["acc_ref"], axis=1).max()),
            "model_controller_and_planners_sha256": manifest["source_sha256"],
            "scope": "Diagnostic reference copy only, original capture target and lift endpoint/time retained. Main paired experiment unchanged."}
    write_json(directory / "lift_shape_diagnostic_manifest.json", info)
    np.savez_compressed(str(directory / f"reference_{METHOD}_v1.5.npz"), t=np.arange(len(ref["pos_ref"])) * .01,
        position=ref["pos_ref"], velocity=ref["vel_ref"], acceleration=ref["acc_ref"], hook_position=ref["hook_pos_ref"])
    results = []
    for pair in manifest["pairs"]:
        if pair["speed"] != 1.5:
            continue
        trial_id = pair["pair_id"] + "_" + METHOD
        path = directory / "trials" / (trial_id + ".json")
        trace_path = path.with_suffix(".npz")
        if path.exists():
            raise ValueError("Refusing to overwrite a diagnostic trial")
        result, trace = rollout(ref, pair["perturbation"])
        np.savez_compressed(str(trace_path), **trace)
        result.update(trial_id=trial_id, pair_id=pair["pair_id"], method=METHOD, target_speed_mps=1.5,
            repeat=pair["repeat"], random_seed=pair["random_seed"], perturbation=pair["perturbation"],
            trace_file=str(trace_path.resolve()), trace_sha256=digest(trace_path), diagnostic_policy=ref["common_post_policy"])
        write_json(path, result)
        results.append(result)
        print(trial_id, result["capture"]["outcome"], result["metrics"]["post_contact"]["alpha_peak_rad"], flush=True)
    write_json(directory / "lift_shape_diagnostic_trials.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    run(args.input_dir)
