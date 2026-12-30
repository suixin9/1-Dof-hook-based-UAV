"""Paired MuJoCo checks with the unchanged Phase-1 model/controller harness.

This is a scheduled success-reference comparison, not an event-conditioned
success/failure controller. Actual impact states remain entirely in MuJoCo.
"""

import argparse
import copy
import json
from pathlib import Path

import numpy as np

from quadcopter_hook_onedof.analysis.compare_hook_tip_continuity import DEFAULT_CONFIG, DEFAULT_OUTPUT
from quadcopter_hook_onedof.analysis.trajectory_feasibility import digest, json_safe
from quadcopter_hook_onedof.planning.hook_tip_continuous import construct_hook_tip_reference


def recheck(config, speeds, repeats, seed, output_path):
    # Import the existing simulation harness only when simulation is requested.
    from quadcopter_hook_onedof.tests.test_hook_tip_flatness_phase1 import (
        DT, LOAD_MASS, _make_initial_perturbation, _run_reference,
    )
    if config["planner"]["dt"] != DT or config["planner"]["load_mass"] != LOAD_MASS:
        raise ValueError("Unchanged harness requires dt=0.01 and simulated load_mass=0.1")
    if config.get("continuity", {}).get("timing_mode", "grid_aligned") != "grid_aligned":
        raise ValueError("Index-clock MuJoCo harness requires grid_aligned timing")
    if config.get("continuity", {}).get("post_capture_branch", "success") != "success":
        raise ValueError("This harness compares scheduled success references; failure requires an event-aware harness")
    if repeats < 0:
        raise ValueError("repeats must be nonnegative")
    rng = np.random.default_rng(seed)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    trace_dir = output_path.parent / (output_path.stem + "_traces")
    trace_dir.mkdir(exist_ok=True)
    report = {"config": config, "seed": seed,
              "scope": "Paired rigid-hook MuJoCo rollouts; unchanged model/controller/scheduled mass switch; no physical post-impact state reset. Contact-force duty ratio is a proxy, not a sustained-grasp classification.",
              "simulation_source_sha256": {"tests/test_hook_tip_flatness_phase1.py": digest(Path(__file__).resolve().parents[1] / "tests" / "test_hook_tip_flatness_phase1.py"),
                                           "assets/hook_scenario.xml": digest(Path(__file__).resolve().parents[1] / "assets" / "hook_scenario.xml")},
              "results": []}
    for speed in speeds:
        local = copy.deepcopy(config)
        local["planner"]["target_speed"] = speed
        if local["planner"].get("capture_velocity") is not None:
            raise ValueError("Speed sweep expects target_speed, not an explicit capture_velocity")
        refs = []
        for variant in ("legacy", "c5_continuous"):
            cfg = dict(local, variant=variant)
            p, v, a, yaw, modes, durations, debug = construct_hook_tip_reference(cfg)
            refs.append({"label": f"{variant} at {speed}m/s", "variant": {"kind": variant, "speed": speed},
                         "pos_ref": p, "vel_ref": v, "acc_ref": a, "yaw_ref": yaw, "ctrl_type": modes,
                         "durations": durations, "hook_pos_ref": debug["hook_pos_ref"],
                         "hook_vel_ref": debug["hook_vel_ref"], "hook_acc_ref": debug["hook_acc_ref"],
                         "flatness_debug": debug, "init_pos_load": np.asarray(cfg["planner"]["init_pos_load"]),
                         "init_yaw_load": cfg["planner"]["load_yaw"]})
        perturbations = [{}] + [_make_initial_perturbation(rng) for _ in range(repeats)]
        for repeat, perturbation in enumerate(perturbations):
            for ref in refs:
                print(f"Running {ref['label']}, paired repeat {repeat}", flush=True)
                out = _run_reference(ref, perturbation=perturbation)
                trace_name = f"{ref['variant']['kind']}_speed{speed:g}_repeat{repeat}.npz"
                arrays = {key: out[key] for key in ("t", "err", "alpha", "dalpha", "vel", "thrust", "constraint_force",
                                                   "target_pos", "target_vel", "target_acc", "hook_tip_pos", "hook_pos_ref", "payload_hook_pos")}
                np.savez_compressed(str(trace_dir / trace_name), **arrays)
                result = {"variant": ref["variant"], "repeat": repeat, "perturbation": perturbation,
                          "first_contact": out["first_contact"], "metrics": out["metrics"],
                          "t_samples": len(out["t"]), "trace_npz": str((trace_dir / trace_name).resolve()),
                          "realized_states_finite": bool(all(np.all(np.isfinite(out[k])) for k in ("vel", "alpha", "dalpha")))}
                report["results"].append(result)
                print(f"contact ratio={out['metrics']['first_contact_ratio']:.3f}; "
                      f"first swing peak={out['metrics']['first_alpha_peak']:.6f}rad", flush=True)
    output_path.write_text(json.dumps(json_safe(report), indent=2, allow_nan=False) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--speeds", nargs="+", type=float, default=[1.5])
    parser.add_argument("--repeats", type=int, default=0, help="Paired perturbation repeats per speed, in addition to nominal")
    parser.add_argument("--seed", type=int, default=20260714)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT / "mujoco_nominal_recheck.json")
    args = parser.parse_args()
    recheck(json.loads(args.config.read_text()), args.speeds, args.repeats, args.seed, args.output)
    print("Report:", args.output)


if __name__ == "__main__":
    main()
