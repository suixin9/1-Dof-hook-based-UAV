"""Paired MuJoCo sweep of approach duration and hook-tip capture height.

Run from the repository parent with:
python3 -m quadcopter_hook_onedof.tests.run_experiment1_contact_controllability
"""

import csv
import json
from pathlib import Path

import numpy as np

from quadcopter_hook_onedof.planning.hook_tip_flatness import (
    _quintic_segment,
    cable_equivalent_quad_reference,
)
from quadcopter_hook_onedof.planning.post_capture_policy import apply_common_post_capture_policy
from quadcopter_hook_onedof.planning.retention_multispeed import SpeedPreservingCommand
from quadcopter_hook_onedof.tests.test_hook_capture_boundary_phase2 import _nominal_contact_basis
from quadcopter_hook_onedof.tests.test_hook_capture_phase2 import run_reference_phase2
from quadcopter_hook_onedof.tests.test_hook_tip_flatness_phase1 import DT
from quadcopter_hook_onedof.tests.test_phase3_multispeed_training import build_multispeed_reference


OUT = Path(__file__).parent / "results" / "experiment1_contact_controllability"
TIMING_MS = (-20, -10, 0, 10, 20)
HEIGHT_MM = (-20, -10, 0, 10, 20)
ROOT_SEED = 20261110
REPEATS = 10
SPEED_MPS = 1.25


def retime_approach(reference, delta_s):
    """Change only the sampled quintic approach duration; keep its end state fixed."""
    if delta_s == 0:
        return reference
    if not np.isclose(delta_s / DT, round(delta_s / DT), atol=1e-10):
        raise ValueError("Timing shift must be an integer multiple of DT")
    takeoff_end = int(round(reference["durations"][0] / DT))
    event = next(i for i, mode in enumerate(reference["ctrl_type"]) if "geom_load" in mode)
    debug = reference["flatness_debug"]
    duration = float(reference["durations"][1] + delta_s)
    if duration <= 0:
        raise ValueError("Approach duration must be positive")
    pos0 = reference["hook_pos_ref"][takeoff_end]
    vel0 = reference["hook_vel_ref"][takeoff_end]
    acc0 = reference["hook_acc_ref"][takeoff_end]
    p, v, a = _quintic_segment(
        pos0, debug["capture_tip_ref"], vel0, debug["capture_velocity_ref"],
        acc0, debug["capture_acceleration_ref"], duration, DT,
    )
    # The legacy planner uses np.arange and can include one extra endpoint row
    # at exact 10 ms durations because of floating-point rounding.
    sample_count = int(round(duration / DT))
    if len(p) < sample_count:
        raise RuntimeError("Quintic sampler returned too few approach rows")
    p, v, a = p[:sample_count], v[:sample_count], a[:sample_count]
    result = dict(reference)
    for key, segment in (("hook_pos_ref", p), ("hook_vel_ref", v), ("hook_acc_ref", a)):
        original = np.asarray(reference[key])
        result[key] = np.vstack((original[:takeoff_end], segment, original[event:]))
    result["ctrl_type"] = (
        reference["ctrl_type"][:takeoff_end] + ["geom"] * len(p)
        + reference["ctrl_type"][event:]
    )
    result["durations"] = list(reference["durations"])
    result["durations"][1] = duration
    qpos, qvel, qacc, _ = cable_equivalent_quad_reference(
        result["hook_pos_ref"], result["hook_vel_ref"], result["hook_acc_ref"],
        length=debug["effective_length"], dt=DT,
        lateral_offset_world=debug["lateral_offset_world"],
    )
    result["pos_ref"], result["vel_ref"], result["acc_ref"] = qpos, qvel, qacc
    result["yaw_ref"] = np.full(len(qpos), reference["yaw_ref"][0])
    result["flatness_debug"] = dict(debug)
    for key in ("hook_pos_ref", "hook_vel_ref", "hook_acc_ref"):
        result["flatness_debug"][key] = result[key]
    result["label"] += f" dt={delta_s:+.3f}s"
    result["variant"] = dict(reference["variant"], approach_duration_shift_s=delta_s)
    assert len(qpos) == len(result["ctrl_type"])
    assert np.allclose(result["hook_pos_ref"][takeoff_end + len(p)], debug["capture_tip_ref"])
    new_event = next(i for i, mode in enumerate(result["ctrl_type"]) if "geom_load" in mode)
    assert new_event - event == int(round(delta_s / DT))
    return result


def perturbations():
    seeds = np.random.SeedSequence(ROOT_SEED).spawn(REPEATS)
    result = []
    for i, seed in enumerate(seeds):
        trial_seed = int(seed.generate_state(1, dtype=np.uint64)[0])
        rng = np.random.default_rng(trial_seed)
        result.append((i, trial_seed, {
            "drone_pos": rng.uniform(-0.01, 0.01, 3),
            "drone_vel": rng.uniform(-0.03, 0.03, 3),
            "theta": float(rng.uniform(-np.deg2rad(2), np.deg2rad(2))),
            "alpha": float(rng.uniform(-np.deg2rad(3), np.deg2rad(3))),
        }))
    return result


def fixed_velocity(snapshot, basis):
    if snapshot is None:
        return np.nan, np.nan
    normal, tangent = basis
    velocity = snapshot["R_payload_hook"].T @ snapshot["rel_vel"]
    return float(normal @ velocity), float(tangent @ velocity)


def row_from_record(record, timing_ms, height_mm, repeat, seed, basis):
    f = record["features"]
    pre = record["first_pre_snapshot"]
    vn, vt = fixed_velocity(pre, basis)
    return {
        "timing_ms": timing_ms, "height_mm": height_mm,
        "repeat": repeat, "seed": seed,
        "event_outcome": f["event_outcome"],
        "capture_mode": f["capture_mode"],
        "first_contact_kind": f["first_contact_kind"],
        "planned_event_s": f["trajectory_event_time"],
        "first_contact_s": f["first_contact_time"],
        "contact_phase_s": f["contact_phase_from_trajectory_event"],
        "contact_dp_z_m": float(pre["hook_tip_payload_frame"][2]) if pre is not None else np.nan,
        "contact_vn_mps": vn, "contact_vt_mps": vt,
        "contact_alpha_rad": float(pre["alpha"]) if pre is not None else np.nan,
        "contact_dalpha_rad_s": float(pre["dalpha"]) if pre is not None else np.nan,
        "contact_ratio": f["contact_ratio_after_hook"],
        "lock_ever_entered": f["lock_ever_entered"],
        "lock_held_at_window_end": f["lock_held_at_window_end"],
        "first_hold_s": f["first_hold_duration"],
        "contact_break_count": f["contact_break_count"],
        "escape_margin_end_m": f["escape_margin_end"],
    }


def write_csv(path, rows):
    if not rows:
        return
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def read_csv(path):
    if not path.exists():
        return []
    with path.open(newline="") as stream:
        result = []
        for row in csv.DictReader(stream):
            result.append({
                key: (value if key in ("event_outcome", "capture_mode", "first_contact_kind")
                      else int(value) if key in ("timing_ms", "height_mm", "repeat", "seed")
                      else value == "True" if value in ("True", "False")
                      else float(value))
                for key, value in row.items()
            })
        return result


def analyze(rows):
    states = ("contact_dp_z_m", "contact_vn_mps", "contact_vt_mps",
              "contact_alpha_rad", "contact_dalpha_rad_s", "contact_phase_s")
    by_key = {(r["timing_ms"], r["height_mm"], r["repeat"]): r for r in rows}
    grid = []
    for t in TIMING_MS:
        for z in HEIGHT_MM:
            sample = [by_key[(t, z, i)] for i in range(REPEATS)]
            grid.append({"timing_ms": t, "height_mm": z,
                         "contact_n": sum(np.isfinite(r["first_contact_s"]) for r in sample),
                         "sustained_n": sum(r["event_outcome"] == "S" for r in sample),
                         "escaped_n": sum(r["event_outcome"] == "E" for r in sample),
                         "no_entry_n": sum(r["event_outcome"] == "N" for r in sample),
                         **{name + "_mean": float(np.nanmean([r[name] for r in sample]))
                            for name in states}})
    derivatives = {}
    for axis, keys, denominator in (
        ("timing_per_s", ((10, 0), (-10, 0)), 0.020),
        ("height_per_m", ((0, 10), (0, -10)), 0.020),
    ):
        derivatives[axis] = {}
        for name in states:
            paired = np.array([
                (by_key[(*keys[0], i)][name] - by_key[(*keys[1], i)][name]) / denominator
                for i in range(REPEATS)
            ])
            derivatives[axis][name] = {
                "mean": float(np.nanmean(paired)),
                "sd_between_seeds": float(np.nanstd(paired, ddof=1)),
                "n": int(np.isfinite(paired).sum()),
            }
    return grid, derivatives


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "trials.csv"
    rows = read_csv(path)
    complete = {(int(r["timing_ms"]), int(r["height_mm"]), int(r["repeat"])) for r in rows}
    normal, tangent, basis, _ = _nominal_contact_basis()
    cases = {}
    for z in HEIGHT_MM:
        command = SpeedPreservingCommand(SPEED_MPS, z / 1000, 0.0, 0.0)
        original = build_multispeed_reference(command, normal, tangent)
        for t in TIMING_MS:
            cases[(t, z)] = apply_common_post_capture_policy(
                retime_approach(original, t / 1000), dt=DT
            )
    for repeat, seed, perturbation in perturbations():
        for t in TIMING_MS:
            for z in HEIGHT_MM:
                if (t, z, repeat) in complete:
                    continue
                print(f"Trial {len(rows)+1}/{len(TIMING_MS)*len(HEIGHT_MM)*REPEATS}: "
                      f"t={t:+}ms z={z:+}mm seed={repeat}", flush=True)
                record = run_reference_phase2(
                    cases[(t, z)], perturbation=perturbation,
                    case_id=f"exp1_t{t:+}_z{z:+}_r{repeat}", entry_basis_payload=basis,
                )
                rows.append(row_from_record(record, t, z, repeat, seed, basis))
                write_csv(path, rows)
    grid, derivatives = analyze(rows)
    write_csv(OUT / "grid.csv", grid)
    with (OUT / "summary.json").open("w") as stream:
        json.dump({"protocol": {
            "speed_mps": SPEED_MPS, "timing_ms": TIMING_MS,
            "height_mm": HEIGHT_MM, "root_seed": ROOT_SEED, "repeats": REPEATS,
            "timing_method": "retime quintic approach segment with fixed endpoint P/V/A",
            "post_capture_policy": "common_post_capture_policy",
            "success_definition": "phase2 event_outcome S; sustained physical contact",
        }, "derivatives": derivatives}, stream, indent=2)


if __name__ == "__main__":
    main()
