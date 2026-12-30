"""Freeze the 1.4 m cruise results and evaluate CoM hovering with matched initial states."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from shutil import copyfile

import mujoco
import numpy as np

from export_paper_final_grasping import read_rows, write_rows
from run_closed_ring_cruise_trials import CONTROL_DT, FROZEN_INITIALS, RING, ROOT, initialize
from run_g3_disturbed_grasping import metrics
from run_hook_aperture_validation import (
    APPROACH_TIME, GATE_POS, GATE_SPEED, GATE_TIMEOUT, GOAL_OFFSET, CorrectedHover, contacts, geometry_path,
    hover_shaping, save, xyz_geometry,
)
from run_paper_final_grasping import sha256, simulate
from quadcopter_hook_onedof.tests.run_phase21_contact import read_npz


DISTANCE = 1.4
SPEED = 1.0
RESULTS = ROOT / "tests/results"
SOURCE = RESULTS / "g3_closed_ring_cruise_short_v1_repeat_20261208"
OUTPUT = RESULTS / "g3_closed_ring_antal_hover_20261208"
WORKER = {}
PREVIOUS_ROUTE_DISTANCE = 1.0


def axial_clearance(model, data):
    """Signed separation between the complete airborne hook assembly and ring along +x."""
    begin, end, radius = xyz_geometry(model, data)
    ring_begin, ring_end, ring_radius = xyz_geometry(model, data, carrier=False)
    return ((np.minimum(ring_begin[:, 0], ring_end[:, 0]) - ring_radius).min()
            - (np.maximum(begin[:, 0], end[:, 0]) + radius).max())


def phase_settings(model, target, nominal, initial):
    data = mujoco.MjData(model)
    data.qpos[:] = nominal["qpos"]
    mujoco.mj_kinematics(model, data)
    travel = target.center[0] - GOAL_OFFSET - initial.tip[0][0]
    rest_gap = axial_clearance(model, data) - travel
    if rest_gap <= 0:
        raise ValueError("The complete hook assembly must fit upstream of the ring at the alignment waypoint")
    # On a fixed rest-to-rest polynomial x path, acceleration scales as distance / duration squared.
    duration = APPROACH_TIME * np.sqrt(travel / (PREVIOUS_ROUTE_DISTANCE - GOAL_OFFSET))
    return {"unshaped_approach_s": CONTROL_DT * np.ceil(duration / CONTROL_DT),
            "nominal_waypoint_axial_clearance_m": rest_gap,
            "forward_error_limit_m": .25 * rest_gap,
            "transverse_error_limit_m": .50 * target.radius,
            "tip_speed_limit_mps": GATE_SPEED, "timeout_s": GATE_TIMEOUT}


class AntalInspiredHover(CorrectedHover):
    """CoM waypoint alignment followed by a separate low-speed approach and attachment."""

    def __init__(self, initial, target, route, full, shaping, settings):
        super().__init__(initial, target, route, full, duration=settings["unshaped_approach_s"], shaping=shaping)
        self.settings = settings

    def update(self, tick, tip, tip_speed):
        edge = len(self.approach) - 1
        if tick < edge:
            return self.approach[tick], False
        if self.departure is None:
            error = tip - self.align_tip
            aligned = (abs(error[0]) <= self.settings["forward_error_limit_m"]
                       and np.linalg.norm(error[1:]) <= self.settings["transverse_error_limit_m"])
            if aligned and tip_speed <= self.settings["tip_speed_limit_mps"]:
                self.departure = tick
                self.lift_start = (tick + self.lift_index) * CONTROL_DT
            else:
                self.timeout = tick >= edge + round(self.settings["timeout_s"] / CONTROL_DT)
                return self.approach[-1], self.timeout
        i = tick - self.departure
        return self.continuation[i], i == len(self.continuation) - 1


def prepare(output):
    source = json.loads((SOURCE / "protocol.json").read_text())
    assert sha256(RING) == source["ring_model_sha256"]
    assert sha256(SOURCE / "paired_samples.csv") == source["paired_samples_sha256"]
    assert source["speed_mps"] == SPEED and DISTANCE in source["distances_m"]
    rows = [r for r in read_rows(SOURCE / "comparison.csv") if float(r["distance_m"]) == DISTANCE]
    assert sorted((int(r["trial"]), r["method_key"]) for r in rows) == [
        (i, method) for i in range(1, 6) for method in ("com", "ht")]
    samples = read_rows(FROZEN_INITIALS)
    assert len(samples) == 50 and samples[:5] == read_rows(SOURCE / "paired_samples.csv")
    output.mkdir(parents=True, exist_ok=False)
    for folder in ("raw", "preflight"):
        (output / folder).mkdir()
    copyfile(FROZEN_INITIALS, output / "paired_samples.csv")
    paths = [RING, SOURCE / "protocol.json", SOURCE / "paired_samples.csv", SOURCE / "comparison.csv"]
    for row in rows:
        raw_path = SOURCE / row["source_npz"]
        paths.append(raw_path)
        paths.extend(SOURCE / "reference" / f"{raw_path.stem}_{kind}.npz"
                     for kind in ("approach", "commands"))
    write_rows(output / "frozen_dynamic_trials.csv", [
        {**row, "source_npz": str((SOURCE / row["source_npz"]).relative_to(ROOT))} for row in rows
    ])
    manifest = {"distance_m": DISTANCE, "cruise_speed_mps": SPEED, "dynamic_trials": len(rows),
                "sha256_by_workspace_path": {str(p.relative_to(ROOT)): sha256(p) for p in paths}}
    (output / "frozen_dynamic_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    model, geometry, target, initial, nominal = initialize(DISTANCE)
    fitted = geometry_path(model, target, nominal, output / "preflight", "ring")
    if fitted is None:
        raise RuntimeError("The ring failed its capsule-level insertion and seating path check")
    route, _ = fitted
    (output / "preflight/hover_route.json").write_text(json.dumps(route, indent=2) + "\n")
    protocol = {
        "distance_m": DISTANCE, "ring_effective_radius_m": float(target.radius),
        "physics_step_s": float(model.opt.timestep), "control_period_s": CONTROL_DT,
        "mujoco_version": mujoco.__version__, "hover_trial_count_per_method": len(samples),
        "hover_pairing": "All 50 frozen initial perturbations, plus a separate unperturbed trial per planner",
        "target_estimate_noise": None, "external_force": None,
        "hover_shaping": hover_shaping(model, geometry),
        "lift_endpoint_source": str((SOURCE / "reference/1.4m_01_com_commands.npz").relative_to(ROOT)),
        "unchanged_code_sha256": {str((ROOT / p).relative_to(ROOT)): sha256(ROOT / p) for p in (
            "ctrl/GeomControl.py", "ctrl/RobustGeomControl.py", "tests/run_paper_final_grasping.py",
            "tests/export_paper_final_grasping.py", "tests/run_hook_aperture_validation.py",
            "planning/phase1_trajectory.py")},
        "paired_samples_sha256": sha256(output / "paired_samples.csv"),
    }
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")


def setup_worker(output):
    protocol = json.loads((output / "protocol.json").read_text())
    model, geometry, target, initial, nominal = initialize(DISTANCE)
    route = json.loads((output / "preflight/hover_route.json").read_text())
    plan = read_npz(ROOT / protocol["lift_endpoint_source"])
    settings = json.loads((output / "antal_hover_settings.json").read_text())
    WORKER.update(output=output, model=model, geometry=geometry, target=target, initial=initial,
                  nominal=nominal, route=route, commands=plan, shaping=protocol["hover_shaping"],
                  contact_baseline=contacts(), settings=settings)


def run_trial(job):
    method, sample = job
    w = WORKER
    trial = int(sample["trial"]) if sample else 0
    if method == "antal":
        hover = AntalInspiredHover(w["initial"], w["target"], w["route"], w["commands"],
                                   w["shaping"], w["settings"])
    else:
        hover = CorrectedHover(w["initial"], w["target"], w["route"], w["commands"], shaping=w["shaping"])
    model = w["model"]
    raw = simulate(model, w["geometry"], w["nominal"], w["commands"], hover,
                   w["contact_baseline"], sample, record_all_contacts=True)
    name = f"raw/{method}_{trial:02d}.npz"
    ready = (len(hover.approach) - 1) * CONTROL_DT
    departure = float(raw["hover_departure_s"])
    terminal = departure if np.isfinite(departure) else raw["time"][-1]
    gate = (raw["time"] >= ready - 1e-12) & (raw["time"] <= terminal + 1e-12)
    tip_error = raw["tip"][gate] - hover.align_tip
    tip_speed = np.linalg.norm(raw["tip_vel"][gate], axis=1)
    data = mujoco.MjData(model)
    stride = round(CONTROL_DT / model.opt.timestep)
    pre_departure = np.arange(0, np.searchsorted(raw["time"], terminal + 1e-12, side="right"), stride)
    clearance = []
    for i in pre_departure:
        data.qpos[:] = raw["qpos"][i]
        mujoco.mj_kinematics(model, data)
        clearance.append(axial_clearance(model, data))
    raw.update(hover_alignment_target=hover.align_tip, hover_align_ready_s=ready,
               predeparture_clearance_time_s=raw["time"][pre_departure], predeparture_axial_clearance_m=clearance)
    save(w["output"] / name, raw)
    result = metrics(raw, {"trial": trial, "variant": method,
                           "child_seed": sample["child_seed"] if sample else ""},
                     "hover", name, w["target"], None, model.opt.timestep)
    result.update(hover_ready_s=ready, hover_wait_s=terminal - ready,
                  gate_tip_error_mm=1000 * np.linalg.norm(tip_error[-1]), gate_tip_speed_mps=tip_speed[-1],
                  gate_tip_forward_error_mm=1000 * tip_error[-1, 0],
                  gate_tip_transverse_error_mm=1000 * np.linalg.norm(tip_error[-1, 1:]),
                  minimum_gate_tip_error_mm=1000 * np.min(np.linalg.norm(tip_error, axis=1)),
                  minimum_gate_tip_speed_mps=np.min(tip_speed),
                  minimum_predeparture_axial_clearance_mm=1000 * min(clearance),
                  peak_approach_ax_mps2=np.max(np.abs(hover.approach[:, 2, 0])),
                  contact_before_departure=bool(np.any(raw["hook_contact"][raw["time"] < terminal - 1e-12])))
    return result


def summarize(output):
    runs = {key: {int(row["trial"]): row for row in read_rows(output / f"hover_{key}_trials.csv")}
            for key in ("previous", "antal")}
    dynamic = {(int(row["trial"]), row["method_key"]): row
               for row in read_rows(output / "frozen_dynamic_trials.csv")}
    rows = []
    gate_replays = []
    settings = json.loads((output / "antal_hover_settings.json").read_text())
    for trial, old in runs["previous"].items():
        new = runs["antal"][trial]
        assert old["child_seed"] == new["child_seed"]
        keys = ("initial_qpos", "initial_qvel", "initial_ctrl")
        with np.load(output / old["source_npz"]) as baseline, np.load(output / new["source_npz"]) as revised:
            for key in keys:
                np.testing.assert_array_equal(baseline[key], revised[key])
            if old["hover_departure_s"] and new["hover_departure_s"]:
                starts = [round(float(row["hover_departure_s"]) / CONTROL_DT) for row in (old, new)]
                for key in ("ref_com_pos", "ref_com_vel", "ref_com_acc"):
                    np.testing.assert_array_equal(baseline[key][starts[0]:], revised[key][starts[1]:])
            for method in ("com", "ht"):
                case = dynamic.get((trial, method))
                if case:
                    with np.load(ROOT / case["source_npz"]) as archived:
                        for key in keys:
                            np.testing.assert_array_equal(baseline[key], archived[key])
            if bool(baseline["alignment_timeout"]):
                gate_replays.append(replay_gate(trial, baseline, settings))
        rows.append({"trial": trial, "child_seed": old["child_seed"],
                     "previous_hover_success": old["success"], "antal_hover_success": new["success"],
                     "previous_hover_task_s": old["total_s"], "antal_hover_task_s": new["total_s"],
                     "frozen_dynamic_com_success": dynamic.get((trial, "com"), {}).get("success", ""),
                     "frozen_dynamic_ht_success": dynamic.get((trial, "ht"), {}).get("success", "")})
    write_rows(output / "paired_comparison.csv", rows)
    if gate_replays:
        write_rows(output / "preflight/previous_timeout_gate_replay.csv", gate_replays)


def replay_gate(trial, raw, settings):
    """Evaluate departure conditions on logged previous hover states without running physics."""
    time = raw["time"]
    mask = (time >= raw["hover_align_ready_s"] - 1e-12) & np.isclose(
        time / CONTROL_DT, np.rint(time / CONTROL_DT), rtol=0, atol=1e-9)
    error = raw["tip"][mask] - raw["hover_alignment_target"]
    speed = np.linalg.norm(raw["tip_vel"][mask], axis=1)
    transverse = np.linalg.norm(error[:, 1:], axis=1)
    previous = (np.linalg.norm(error, axis=1) <= GATE_POS) & (speed <= GATE_SPEED)
    assert not np.any(previous)
    candidates = np.flatnonzero((abs(error[:, 0]) <= settings["forward_error_limit_m"])
                               & (transverse <= settings["transverse_error_limit_m"])
                               & (speed <= settings["tip_speed_limit_mps"]))
    row = {"trial": trial, "would_depart_under_new_gate": bool(len(candidates)),
           "first_eligible_time_s": None, "forward_error_mm": None,
           "transverse_error_mm": None, "tip_speed_mps": None}
    if len(candidates):
        i = candidates[0]
        row.update(first_eligible_time_s=time[mask][i], forward_error_mm=1000 * error[i, 0],
                   transverse_error_mm=1000 * transverse[i], tip_speed_mps=speed[i])
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--variant", choices=("previous", "antal"), nargs="+", default=("previous", "antal"))
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.exists():
        prepare(output)
    samples = [None, *read_rows(output / "paired_samples.csv")]
    protocol = json.loads((output / "protocol.json").read_text())
    hashes = json.loads((output / "frozen_dynamic_manifest.json").read_text())["sha256_by_workspace_path"]
    for path, digest in {**hashes, **protocol["unchanged_code_sha256"]}.items():
        if sha256(ROOT / path) != digest:
            raise ValueError(f"Recorded input has changed: {path}")
    assert sha256(output / "paired_samples.csv") == protocol["paired_samples_sha256"]
    assert mujoco.__version__ == protocol["mujoco_version"] == "2.1.5"
    model, _, target, initial, nominal = initialize(DISTANCE)
    settings_path = output / "antal_hover_settings.json"
    settings = phase_settings(model, target, nominal, initial)
    encoded = json.dumps(settings, indent=2) + "\n"
    if settings_path.exists() and settings_path.read_text() != encoded:
        raise ValueError("The Antal-inspired hover settings changed within the same experiment")
    if not settings_path.exists():
        settings_path.write_text(encoded)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=setup_worker, initargs=(output,)) as executor:
        for variant in args.variant:
            path = output / f"hover_{variant}_trials.csv"
            if path.exists():
                continue
            rows = list(executor.map(run_trial, [(variant, sample) for sample in samples]))
            write_rows(path, rows)
            print(f"{variant}: {sum(r['success'] for r in rows[1:])}/{len(samples)-1}; nominal={rows[0]['success']}",
                  flush=True)
    if all((output / f"hover_{key}_trials.csv").exists() for key in ("previous", "antal")):
        summarize(output)


if __name__ == "__main__":
    main()
