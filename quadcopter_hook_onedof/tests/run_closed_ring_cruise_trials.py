"""Six nominal closed-ring trials with a common accelerate-and-cruise profile."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
from scipy.interpolate import BPoly

from export_paper_final_grasping import read_rows, write_rows
from run_closed_ring_paper_trials import FROZEN_INITIALS, RING
from run_g3_contact_boundaries import rod_rates
from run_g3_disturbed_grasping import metrics, peak_tracking
from run_hook_aperture_validation import OUTPUT as APERTURE, at_rest, contacts, moved_initial, save
from run_paper_final_grasping import sha256, simulate
from quadcopter_hook_onedof.planning.phase1_geometry import HookGeometry, TargetDisk, object_id
from quadcopter_hook_onedof.planning.phase1_trajectory import append_lift, reference_grid
from quadcopter_hook_onedof.planning.phase22_approx import reconstruct_approx
from quadcopter_hook_onedof.planning.phase23_boundary import com_higher_derivatives
from quadcopter_hook_onedof.tests.run_phase1_revision import CONTROL_DT, LIFT_DX, LIFT_DZ, LIFT_TIME
from quadcopter_hook_onedof.tests.run_phase22_approx import STEP, setup_initial
from quadcopter_hook_onedof.tests.run_phase23_boundary import plane_crossing
from quadcopter_hook_onedof.tests.run_phase24_maneuver import reference_screen


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "tests/results/g3_closed_ring_cruise_20261208"
REPEAT_OUTPUT = ROOT / "tests/results/g3_closed_ring_cruise_2m_repeat_20261208"
INTERMEDIATE_OUTPUT = ROOT / "tests/results/g3_closed_ring_cruise_intermediate_repeat_20261208"
DISTANCES = (1., 2., 3.)
SPEED = 1.5
RAMP = 1.10
AFTER_PLANE = .15
TERMS = ("pos", "vel", "acc", "jerk", "snap")


def straight_motion(time, speed):
    """Forward displacement and derivatives through sixth order."""
    ramp = BPoly(np.r_[np.zeros(4), np.full(4, speed)][:, None], [0., RAMP])
    on_ramp = np.minimum(time, RAMP)
    state = np.zeros((7, len(time), 3))
    state[0, :, 0] = ramp.antiderivative()(on_ramp) + speed * np.maximum(0., time - RAMP)
    state[1, :, 0] = ramp(on_ramp)
    for order in range(2, 7):
        state[order, time < RAMP, 0] = ramp(time[time < RAMP], nu=order - 1)
    return state


def plan_approach(model, geometry, initial, time, method, speed):
    movement = straight_motion(time, speed)
    if method == "com":
        movement[0] += initial.quad[0]
        return {**{f"com_{key}": movement[i] for i, key in enumerate(TERMS)}, "time": time}
    movement[0] += initial.tip[0]
    mass = model.body_mass[object_id(model, "body", "drone")]
    gravity = -model.opt.gravity[2]
    plan = reconstruct_approx(geometry, time, movement[:5], gravity, mass)
    derivatives = com_higher_derivatives(geometry, movement, gravity)
    for i, key in enumerate(TERMS[:3]):
        np.testing.assert_allclose(derivatives[i], plan["com_" + key], atol=1e-11, rtol=0)
    plan.update(com_jerk=derivatives[3], com_snap=derivatives[4], tip_all_derivatives=movement)
    return plan


def initialize(distance):
    same_aperture = mujoco.MjModel.from_xml_path(str(APERTURE / "models/G3.xml"))
    target = TargetDisk.measure(same_aperture, at_rest(same_aperture))
    model = mujoco.MjModel.from_xml_path(str(RING))
    geometry = HookGeometry.measure(model)
    base, base_state = setup_initial(model, target, geometry, True)
    initial, nominal = moved_initial(model, target, base, base_state, distance)
    return model, geometry, target, initial, nominal


def crossing_kinematics(model, raw, crossing):
    if crossing is None:
        return {}
    t = crossing["time"]
    time = raw["time"]
    left = int(np.argmin(abs(time - crossing["left_time"])))
    rod_sites = [object_id(model, "site", key) for key in ("hook_joint_center", "rod_end")]
    rates = rod_rates(model, mujoco.MjData(model), raw, [left, left + 1], rod_sites)
    beta = np.interp(t, time, raw["beta"])
    omega = (1 - crossing["fraction"]) * rates[0] + crossing["fraction"] * rates[1]
    com_z = np.interp(t, time, raw["com"][:, 2])
    ref_z = np.interp(t, raw["ref_time"], raw["ref_com_pos"][:, 2])
    forward = np.interp(t, time, raw["com_vel"][:, 0])
    world_tip_height = crossing["position"][2] - crossing["target_center"][2]
    return {"crossing_beta_deg": np.degrees(beta), "crossing_beta_rate_rad_s": omega,
            "crossing_com_vertical_tracking_error_mm": 1000 * (com_z - ref_z),
            "crossing_world_tip_height_from_target_mm": 1000 * world_tip_height,
            "crossing_tip_height_remainder_after_com_tracking_mm": 1000 * (world_tip_height - (com_z - ref_z)),
            "actual_com_vx_at_real_crossing_mps": forward,
            "crossing_tip_minus_com_vx_mps": crossing["velocity"][0] - forward}


def run_one(args):
    return run_case(*args)


def run_case(output, method, distance, sample=None, speed=SPEED):
    model, geometry, target, initial, nominal = initialize(distance)
    nominal_cross = RAMP + (distance - .5 * speed * RAMP) / speed
    end = CONTROL_DT * np.ceil((nominal_cross + AFTER_PLANE) / CONTROL_DT - 1e-10)
    sampled = plan_approach(model, geometry, initial, reference_grid(end, CONTROL_DT), method, speed)
    dense = plan_approach(model, geometry, initial, reference_grid(end, STEP), method, speed)
    main_goal = (sampled["tip_pos"] if method == "ht" else
                 sampled["com_pos"] + initial.tip[0] - initial.quad[0])
    crossing = np.interp(target.center[0], main_goal[:, 0], sampled["time"])
    np.testing.assert_allclose(crossing, nominal_cross, atol=1e-12, rtol=0)
    cruise = dense["time"] >= RAMP - 1e-12
    np.testing.assert_allclose(dense["com_vel"][cruise, 0], speed, atol=1e-12, rtol=0)
    np.testing.assert_allclose(dense["com_acc"][cruise], 0., atol=1e-12, rtol=0)
    # Both planned vehicle velocities stay within the requested ramp range.
    assert dense["com_vel"][:, 0].min() >= -1e-10 and dense["com_vel"][:, 0].max() <= speed + 1e-10
    assert np.min(dense["com_acc"][:, 0]) >= -1e-10
    full = append_lift(sampled, CONTROL_DT, LIFT_TIME, LIFT_DX, LIFT_DZ)
    metadata = {"distance_m": distance, "ref_cruise_speed_mps": speed,
                "ref_plane_time_s": nominal_cross, "ref_cruise_start_s": RAMP,
                "nominal_cruise_m_before_plane": distance - .5 * speed * RAMP,
                "ref_lift_start_s": end, "ref_cruise_time_before_plane_s": nominal_cross - RAMP}
    screening = reference_screen(model, dense, sampled, full, {})
    trial = int(sample["trial"]) if sample else 0
    stem = f"{distance:g}m_{method}" if sample is None else f"{distance:g}m_{trial:02d}_{method}"
    save(output / "reference" / f"{stem}_commands.npz", full)
    save(output / "reference" / f"{stem}_approach.npz", dense)
    if not screening["feasible"]:
        return {**metadata, "method_key": method, "success": None, "run": False, **screening}
    raw = simulate(model, geometry, nominal, full, None, contacts(), sample, record_all_contacts=True)
    file = output / "raw" / f"{stem}.npz"
    save(file, raw)
    nominal_start = target.normal @ (raw["target_center"][0] - raw["tip"][0])
    m = metrics(raw, {**metadata, "trial": trial, "experiment": "cruise",
                      "child_seed": sample["child_seed"] if sample is not None else "",
                      "actual_initial_tip_to_plane_m": nominal_start}, method,
                f"raw/{file.name}", target, None, STEP)
    first = m["first_hook_contact_s"]
    t = raw["time"]
    before = t <= min(end, first if first is not None else end) + 1e-12
    steady = (t >= RAMP - 1e-12) & before
    vx = raw["com_vel"][steady, 0]
    measured_cross = plane_crossing(raw)
    m.update(
        run=True,
        first_contact_during_reference_cruise=RAMP <= first <= end if first is not None else None,
        actual_precontact_cruise_com_vx_min_mps=vx.min() if len(vx) else None,
        actual_precontact_cruise_com_vx_max_mps=vx.max() if len(vx) else None,
        actual_precontact_cruise_com_vx_mean_mps=vx.mean() if len(vx) else None,
        actual_peak_forward_com_speed_before_contact_mps=raw["com_vel"][before, 0].max(),
        precontact_com_rmse_mm=peak_tracking(raw, min(end, first if first is not None else end)),
        peak_reference_forward_com_acc_mps2=dense["com_acc"][:, 0].max(),
        peak_reference_thrust_N=screening["peak_approach_thrust_N"],
        peak_reference_pitch_torque_Nm=screening["peak_approach_pitch_torque_Nm"],
        **crossing_kinematics(model, raw, measured_cross),
    )
    return m


def main(output, workers, repeat_distances=(), speed=SPEED):
    if not np.isfinite(speed) or speed <= 0:
        raise ValueError("Cruise speed must be finite and positive")
    runs = repeat_distances or DISTANCES
    if len(set(runs)) != len(runs) or any(not np.isfinite(d) or d <= .5 * speed * RAMP for d in runs):
        raise ValueError("Use distinct approach distances longer than the acceleration ramp displacement")
    output.mkdir(parents=True, exist_ok=False)
    (output / "raw").mkdir()
    (output / "reference").mkdir()
    samples = read_rows(FROZEN_INITIALS)[:5] if repeat_distances else [None]
    if repeat_distances:
        assert [int(row["trial"]) for row in samples] == list(range(1, 6))
        write_rows(output / "paired_samples.csv", samples)
    protocol = {
        "geometry": "G3 closed ring, 20 mm clear bore and 5 mm effective tip radius",
        "ring_model_sha256": sha256(RING), "distances_m": runs, "mujoco_version": mujoco.__version__,
        "initial_conditions": ("First five frozen paper initial-state samples, with identical reference "
                               "and no target noise or external disturbance" if repeat_distances else
                               "Nominal natural trim, from rest, no noise or external disturbance"),
        "speed_mps": speed, "ramp_time_s": RAMP, "ramp_displacement_m": .5 * speed * RAMP,
        "ramp_velocity": "Seventh-degree time polynomial with Bernstein coefficients [0,0,0,0,v,v,v,v]",
        "distance_definition": "Initial physical hook tip to the target plane, along its positive forward normal",
        "cruise": "Maintain the prescribed forward speed through the target, then for at least "
                  "0.15 s past its planned crossing. Round lift start upward to a control tick.",
        "lift": "Same three-second quintic PVA continuation and unchanged paper task success criterion",
        "step_s": STEP, "control_period_s": CONTROL_DT,
    }
    if repeat_distances:
        protocol["sample_source"] = str(FROZEN_INITIALS.relative_to(ROOT))
        protocol["paired_samples_sha256"] = sha256(output / "paired_samples.csv")
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    settings = [(output, m, d, s, speed) for d in runs for s in samples for m in ("com", "ht")]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(run_one, settings):
            rows.append(result)
            print({k: result.get(k) for k in ("distance_m", "trial", "method_key", "success", "real_crossing_radial_mm",
                                               "first_contact_com_vx_mps", "first_contact_tip_speed_mps")}, flush=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    write_rows(output / "comparison.csv", [{k: r.get(k) for k in fields} for r in rows])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--speed", type=float, default=SPEED, help="Reference cruise speed in m/s")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--repeat-2m", action="store_true",
                       help="Use the first five frozen paper initial states for two matched 2 m methods")
    group.add_argument("--repeat-distances", nargs="+", type=float, metavar="METRES",
                       help="Run both methods with the first five frozen initial states at each distance")
    args = parser.parse_args()
    distances = (2.,) if args.repeat_2m else tuple(args.repeat_distances or ())
    default_output = REPEAT_OUTPUT if args.repeat_2m else INTERMEDIATE_OUTPUT if distances else OUTPUT
    if args.speed != SPEED:
        default_output = default_output.with_name(f"{default_output.name}_v{args.speed:g}")
    main(args.output or default_output, args.workers, distances, args.speed)
