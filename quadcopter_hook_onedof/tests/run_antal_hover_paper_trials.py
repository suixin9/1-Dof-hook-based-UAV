"""Complete the 1.4 m closed-ring comparison with the revised hover planner."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
import json
import os
from pathlib import Path
from shutil import copyfile

import mujoco
import numpy as np
from scipy.interpolate import BPoly

from export_paper_final_grasping import read_rows, write_rows
from run_antal_hover_comparison import (
    DISTANCE, OUTPUT as HOVER_RESULTS, SPEED, AntalInspiredHover,
)
from run_closed_ring_cruise_trials import (
    AFTER_PLANE, CONTROL_DT, LIFT_DX, LIFT_DZ, LIFT_TIME, RAMP, ROOT, STEP, TERMS,
    initialize, plan_approach, straight_motion,
)
from run_closed_ring_paper_trials import (
    AMPLITUDE_MM, COUNT, OUTPUT as OLD_PAPER, RING, SEED, summarize,
)
from run_g3_disturbed_grasping import add_lateral, metrics
from run_hook_aperture_validation import contacts, save, union_rows
from run_paper_final_grasping import METHODS, apply_initial, sha256, simulate
from quadcopter_hook_onedof.planning.phase1_geometry import object_id
from quadcopter_hook_onedof.planning.phase1_trajectory import append_lift, reference_grid
from quadcopter_hook_onedof.planning.phase22_approx import reconstruct_approx
from quadcopter_hook_onedof.planning.phase23_boundary import com_higher_derivatives
from quadcopter_hook_onedof.tests.run_phase21_contact import read_npz
from quadcopter_hook_onedof.tests.run_phase24_maneuver import reference_screen


OUTPUT = ROOT / "tests/results/g3_closed_ring_antal_paper_20261208"
PLANE_TIME = RAMP + (DISTANCE - .5 * SPEED * RAMP) / SPEED
LIFT_START = CONTROL_DT * np.ceil((PLANE_TIME + AFTER_PLANE) / CONTROL_DT - 1e-10)
WORKER = {}


def prepare(output):
    hover_protocol = json.loads((HOVER_RESULTS / "protocol.json").read_text())
    dynamic = json.loads((HOVER_RESULTS / "frozen_dynamic_manifest.json").read_text())
    hashes = {**hover_protocol["unchanged_code_sha256"], **dynamic["sha256_by_workspace_path"]}
    for name, expected in hashes.items():
        if sha256(ROOT / name) != expected:
            raise ValueError(f"Frozen source changed: {name}")
    if mujoco.__version__ != hover_protocol["mujoco_version"]:
        raise ValueError("Use the same MuJoCo version as the frozen references and hover results")
    noise_source = OLD_PAPER / "paired_samples.csv"
    samples = read_rows(noise_source)
    initial = read_rows(HOVER_RESULTS / "paired_samples.csv")
    assert [int(row["trial"]) for row in samples] == list(range(1, COUNT + 1))
    assert [{key: row[key] for key in initial[0]} for row in samples] == initial
    offsets = np.array([[float(row[f"estimate_d{axis}_mm"]) for axis in "yz"] for row in samples])
    np.testing.assert_array_equal(offsets, np.random.default_rng(SEED).uniform(-AMPLITUDE_MM, AMPLITUDE_MM,
                                                                              size=(COUNT, 2)))
    output.mkdir(parents=True, exist_ok=False)
    for name in ("raw", "reference", "clean", "noisy"):
        (output / name).mkdir()
    copyfile(noise_source, output / "paired_samples.csv")
    for name in ("antal_hover_settings.json", "preflight/hover_route.json"):
        source = HOVER_RESULTS / name
        copyfile(source, output / source.name)
    copyfile(HOVER_RESULTS / "frozen_dynamic_manifest.json", output / "frozen_dynamic_manifest.json")
    protocol = {
        "distance_m": DISTANCE, "dynamic_cruise_speed_mps": SPEED, "dynamic_ramp_s": RAMP,
        "nominal_plane_crossing_s": PLANE_TIME, "dynamic_lift_start_s": LIFT_START,
        "hover_shaping": hover_protocol["hover_shaping"], "mujoco_version": mujoco.__version__,
        "ring_model": str(RING.relative_to(ROOT)), "ring_sha256": sha256(RING),
        "physics_step_s": STEP, "control_period_s": CONTROL_DT, "trials_per_method_condition": COUNT,
        "nominal_trials": "One per method, excluded from batch counts",
        "noise_seed": SEED, "target_bias_mm_per_axis": [-AMPLITUDE_MM, AMPLITUDE_MM],
        "target_bias_sampling": "Frozen samples from the previous ring paper trial; independent y/z uniform bias",
        "noise_injection": "Only planner target is biased. Both dynamic methods blend each bias from rest through "
                           "the original planned plane time using a degree-13 Bernstein transition with zero first "
                           "through sixth derivatives at both ends. Bias is held through lift. Hover uses the "
                           "biased waypoint, insertion route and lift endpoint.",
        "archive_reuse": "Clean hover (50 plus nominal) and first five clean trials per dynamic method",
        "inputs_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in (
            noise_source, HOVER_RESULTS / "hover_antal_trials.csv", HOVER_RESULTS / "antal_hover_settings.json",
            HOVER_RESULTS / "preflight/hover_route.json", ROOT / "tests/run_antal_hover_comparison.py",
            ROOT / "tests/run_closed_ring_cruise_trials.py", ROOT / "planning/phase22_approx.py",
            ROOT / "tests/results/paper_final_grasping_20261208/protocol.json", Path(__file__).resolve())},
    }
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")


def biased_approach(model, geometry, initial, time, method, offset):
    if not np.any(offset):
        return plan_approach(model, geometry, initial, time, method, SPEED)
    weights = np.repeat([0., 1.], 7)
    coefficients = weights[:, None, None] * offset
    blend = BPoly(coefficients, [0., PLANE_TIME], extrapolate=False)
    clipped = np.minimum(time, PLANE_TIME)
    shift = np.stack([blend(clipped, nu=k) for k in range(7)])
    movement = straight_motion(time, SPEED)
    if method == "com":
        movement += shift
        movement[0] += initial.quad[0]
        return {**{f"com_{key}": movement[k] for k, key in enumerate(TERMS)}, "time": time}
    movement[:, :, 2] += shift[:, :, 2]
    movement[0] += initial.tip[0]
    gravity = -model.opt.gravity[2]
    mass = model.body_mass[object_id(model, "body", "drone")]
    plan = reconstruct_approx(geometry, time, movement[:5], gravity, mass)
    derivative = com_higher_derivatives(geometry, movement, gravity)
    for k, key in enumerate(TERMS[:3]):
        np.testing.assert_allclose(derivative[k], plan[f"com_{key}"], atol=1e-11, rtol=0)
    plan.update(com_jerk=derivative[3], com_snap=derivative[4], tip_all_derivatives=movement)
    lateral = np.zeros_like(shift)
    lateral[:, :, 1] = shift[:, :, 1]
    return add_lateral(plan, lateral)


def command_plan(method, offset):
    model, geometry, target, initial, _ = WORKER["scene"]
    make = partial(biased_approach, model, geometry, initial, method=method, offset=offset)
    sampled = make(reference_grid(LIFT_START, CONTROL_DT))
    dense = make(reference_grid(LIFT_START, STEP))
    full = append_lift(sampled, CONTROL_DT, LIFT_TIME, LIFT_DX, LIFT_DZ)
    i = round(PLANE_TIME / STEP)
    nominal_goal = dense["tip_pos"] if method == "ht" else dense["com_pos"] + initial.tip[0] - initial.quad[0]
    np.testing.assert_allclose(nominal_goal[i], target.center + offset, rtol=0, atol=1e-11)
    for key, value in (("vel", [SPEED, 0., 0.]), ("acc", [0., 0., 0.])):
        prefix = "tip" if method == "ht" else "com"
        expected = np.broadcast_to(value, dense[f"{prefix}_{key}"][i:].shape)
        np.testing.assert_allclose(dense[f"{prefix}_{key}"][i:], expected, rtol=0, atol=1e-11)
    screen = reference_screen(model, dense, sampled, full, {})
    return full, dense, screen


def setup(output):
    protocol = json.loads((output / "protocol.json").read_text())
    archive = {(int(row["trial"]), row["method_key"]): ROOT / row["source_npz"]
               for row in read_rows(HOVER_RESULTS / "frozen_dynamic_trials.csv")}
    archive.update({(int(row["trial"]), "hover"): HOVER_RESULTS / row["source_npz"]
                    for row in read_rows(HOVER_RESULTS / "hover_antal_trials.csv")})
    scene = initialize(DISTANCE)
    WORKER.update(output=output, scene=scene, archive=archive, contact=contacts(), shaping=protocol["hover_shaping"],
                  route=json.loads((output / "hover_route.json").read_text()),
                  settings=json.loads((output / "antal_hover_settings.json").read_text()))


def run_job(job):
    condition, sample, method = job
    w = WORKER
    model, geometry, target, initial, nominal = w["scene"]
    trial = int(sample["trial"]) if sample else 0
    noise_mm = [float(sample[f"estimate_d{axis}_mm"]) for axis in "yz"] if condition == "noisy" else [0., 0.]
    offset = np.r_[0., np.asarray(noise_mm) / 1000]
    estimate = target.center + offset
    row = {"condition": condition, "trial": trial, "child_seed": sample["child_seed"] if sample else "",
           "estimate_dy_mm": noise_mm[0], "estimate_dz_mm": noise_mm[1]}
    archived = w["archive"].get((trial, method)) if condition != "noisy" else None
    stem = f"{condition}_{trial:02d}_{method}"
    if archived is None:
        full, dense, screen = command_plan("com" if method == "hover" else method, offset)
        hover = None
        if method == "hover":
            hover = AntalInspiredHover(initial, replace(target, center=estimate), w["route"], full,
                                       w["shaping"], w["settings"])
            save(w["output"] / "reference" / f"{stem}.npz", {
                "approach_com_pva": hover.approach, "continuation_com_pva": hover.continuation,
                "control_period_s": CONTROL_DT, "estimated_target_center_m": estimate,
            })
        else:
            save(w["output"] / "reference" / f"{stem}.npz", {**dense, "estimated_target_center_m": estimate})
            if not screen["feasible"]:
                return {**row, "method_key": method, "method": METHODS[method], "success": False,
                        "primary_failure": "reference infeasible", "failure_mechanism": screen["reason"],
                        "geometry_entry": None, "reference_feasible": False, "archive_reused": False}
        path = w["output"] / "raw" / f"{stem}.npz"
        raw = simulate(model, geometry, nominal, full, hover, w["contact"], sample, record_all_contacts=True)
        raw.update(estimated_target_center_m=estimate, true_initial_target_center_m=target.center,
                   noise_mm=noise_mm)
        if hover is not None:
            raw.update(hover_alignment_target=hover.align_tip,
                       hover_align_ready_s=(len(hover.approach) - 1) * CONTROL_DT)
        save(path, raw)
    else:
        path = archived
        raw = read_npz(path)
        if method != "hover":
            full, _, screen = command_plan(method, offset)
            assert screen["feasible"]
            for key in TERMS[:3]:
                np.testing.assert_array_equal(raw[f"ref_com_{key}"], full[f"com_{key}"])
    data = mujoco.MjData(model)
    apply_initial(model, data, nominal, sample)
    for key, expected in (("qpos", data.qpos), ("qvel", data.qvel), ("ctrl", data.ctrl)):
        np.testing.assert_array_equal(raw[f"initial_{key}"], expected)
    np.testing.assert_array_equal(raw["target_center"][0], target.center)
    result = metrics(raw, row, method, os.path.relpath(path, w["output"]), target, None, STEP)
    result["archive_reused"] = archived is not None
    if method == "hover":
        departure = result["hover_departure_s"]
        until = departure if departure is not None else raw["time"][-1]
        result["hover_wait_s"] = until - float(raw["hover_align_ready_s"])
        result["contact_before_insertion"] = bool(np.any(raw["hook_contact"][raw["time"] < until - 1e-12]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    output = args.output.resolve()
    prepare(output)
    setup(output)
    nominal = [run_job(("nominal", None, method)) for method in METHODS]
    union_rows(output / "nominal.csv", nominal)
    print("Nominal:", [(row["method_key"], row["success"], row["primary_failure"]) for row in nominal], flush=True)
    samples = read_rows(output / "paired_samples.csv")
    jobs = [(condition, sample, method) for condition in ("clean", "noisy") for sample in samples for method in METHODS]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=setup, initargs=(output,)) as pool:
        for i, row in enumerate(pool.map(run_job, jobs), 1):
            rows.append(row)
            if i % 30 == 0:
                print(f"{i}/{len(jobs)} trials", flush=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    summarize(output, [{key: row.get(key) for key in fields} for row in rows])


if __name__ == "__main__":
    main()
