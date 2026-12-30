"""Frozen 0.75 m paper comparison. Run paired trials or prepare their manifest."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from quadcopter_hook_onedof.ctrl.RobustGeomControl import RobustGeomControl
from quadcopter_hook_onedof.planning.hook_tip_continuous import HermiteSegment
from quadcopter_hook_onedof.planning.phase1_geometry import HookGeometry, REVISED_SCENE, load_scene, object_id
from quadcopter_hook_onedof.planning.phase1_trajectory import append_lift, reference_grid
from quadcopter_hook_onedof.tests.run_phase1_revision import CONTACT_RATIO, CONTROL_DT, LIFT_TIME, SPEED
from quadcopter_hook_onedof.tests.run_phase21_contact import Recorder, pair_model, read_npz
from quadcopter_hook_onedof.tests.run_phase22_approx import PHASE21, STEP, TAU, measured_hook


HERE = Path(__file__).resolve().parent
PHASE24 = HERE / "results/phase24_maneuver_20261206"
GEOMETRY_SOURCE = HERE / "results/phase1_revised_20261206/geometry.npz"
OUTPUT = HERE / "results/paper_final_grasping_20261208"
METHODS = {
    "hover": "CoM with hovering",
    "com": "CoM without hovering",
    "ht": "Hook tip without hovering",
}
ARCHIVED_METHODS = {"com": "COM", "ht": "HT-PVA"}
ROOT_SEED = 20261110
TRIALS = 50
HEIGHT = 0.10
LIFT_ONSET = 0.001
ALIGNMENT_TIMEOUT = 2.
ALIGNMENT_POSITION = 0.005
ALIGNMENT_SPEED = 0.03
HOVER_SPEEDS = {"approach": SPEED / 2, "insert": 0.20, "engage": 0.10}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def archived_file(method, kind):
    suffix = "_0.5ms.npz" if kind == "dynamic" else ".npz"
    return PHASE24 / kind / f"d0.75_a0_{ARCHIVED_METHODS[method]}{suffix}"


def protocol_inputs():
    root = HERE.parent
    sources = {"scene": REVISED_SCENE, "controller": root / "ctrl/GeomControl.py",
               "robust_controller": root / "ctrl/RobustGeomControl.py",
               "approx_reconstruction": root / "planning/phase22_approx.py",
               "phase21_protocol": PHASE21 / "protocol.json", "phase24_protocol": PHASE24 / "protocol.json",
               "initial": PHASE24 / "initial/d0.75.npz", "hover_geometry": GEOMETRY_SOURCE,
               "ht_no_contact": PHASE24 / "tracking/d0.75_a0_HT-PVA.npz",
               "ht_reference": PHASE24 / "reference/d0.75_a0_HT-PVA.npz"}
    for method in ARCHIVED_METHODS:
        for kind in ("dynamic", "command"):
            sources[f"{method}_{kind}"] = archived_file(method, kind)
    return {key: {"path": str(path.relative_to(root)), "sha256": sha256(path)} for key, path in sources.items()}


def prepare(output):
    source_protocol = json.loads((PHASE24 / "protocol.json").read_text())
    sources = protocol_inputs()
    for key, old_key in (("scene", "scene"), ("controller", "base_controller"),
                         ("robust_controller", "robust_controller"),
                         ("phase21_protocol", "phase21_protocol"),
                         ("approx_reconstruction", "approx_reconstruction")):
        if sources[key]["sha256"] != source_protocol["frozen_sha256"][old_key]:
            raise ValueError(f"Phase 2.4 frozen hash mismatch for {key}")
    output.mkdir(parents=True, exist_ok=False)
    (output / "raw").mkdir()
    protocol = {
        "model": "Phase 2.4 rigid hook", "distance_m": 0.75, "nominal_dynamic_speed_mps": SPEED,
        "terminal_acceleration_mps2": 0., "physics_step_s": STEP, "control_period_s": CONTROL_DT,
        "mujoco_version": source_protocol["mujoco"], "solref": [TAU, 1.],
        "payload_mass_kg": source_protocol["payload_mass_kg"],
        "target_center_m": source_protocol["target_center"], "target_radius_m": source_protocol["target_radius"],
        "methods": METHODS, "root_seed": ROOT_SEED, "paired_trials": TRIALS,
        "protocol_source": "run_experiment1_contact_controllability.py:perturbations (extended to 50 child seeds)",
        "perturbations": {
            "distribution": "independent uniform components; SeedSequence.spawn; uint64 child seed; default_rng",
            "drone_position_xyz_m": [-.01, .01], "drone_velocity_xyz_mps": [-.03, .03],
            "pitch_offset_deg": [-2., 2.], "relative_joint_angle_offset_deg": [-3., 3.],
            "other_states": "Frozen Phase 2.4. The payload stays stationary and unchanged.",
            "references": "Follow nominal inputs with no replanning for random initial perturbations.",
        },
        "hover": {
            "path": "rest-to-rest horizontal approach to Phase 1 certified path entrance, stop and align, "
                    "rest-to-rest horizontal insertion through center, vertical seating to Phase 1 engagement pose",
            "speed_caps_mps": HOVER_SPEEDS, "alignment_timeout_s": ALIGNMENT_TIMEOUT,
            "alignment_tip_position_tolerance_m": ALIGNMENT_POSITION,
            "alignment_tip_speed_tolerance_mps": ALIGNMENT_SPEED,
            "departure_rule": "First 10 ms control tick satisfying both tolerances; no minimum dwell.",
            "post_grasp": "Phase 2.4 lift quintic and duration, with unchanged archived CoM final goal; "
                          "initial PVA is the end of the seating reference.",
        },
        "success": {
            "physical_payload_clearance_m": HEIGHT, "reference_lift_duration_s": LIFT_TIME,
            "clearance_source": "Existing 0.10 m physical load-lift milestone in plot_manuscript_simulation.py",
            "lift_start_clearance_m": LIFT_ONSET, "contact_window_after_planned_lift_start_s": 2.,
            "contact_ratio_min": CONTACT_RATIO, "end_confirmation_window_s": .5,
            "end_contact_ratio_strictly_greater_than": CONTACT_RATIO,
            "end_height_rule": "Box bottom >= target throughout final 0.5 s. "
                               "Completion is the first threshold crossing of the final uninterrupted lift.",
            "clock": "t=0 first control update. Lifting starts at the final sustained 1 mm ground-clearance "
                     "crossing preceding completion.",
            "metric_window": "Through completion for a success; through planned end/timeout for a failure.",
            "crossing": "First forward zero of signed distance to the live target plane; "
                        "interpolate the adjacent physics steps.",
        },
        "nominal": "Separate figure-only pair, using archived dynamic traces and one simulated hover trace.",
        "source_files": sources,
    }
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    fields = ("trial", "child_seed", "dx_m", "dy_m", "dz_m", "dvx_mps", "dvy_mps", "dvz_mps",
              "pitch_rad", "joint_rad")
    with (output / "paired_samples.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        for i, child in enumerate(np.random.SeedSequence(ROOT_SEED).spawn(TRIALS)):
            seed = int(child.generate_state(1, dtype=np.uint64)[0])
            rng = np.random.default_rng(seed)
            writer.writerow((i + 1, seed, *rng.uniform(-.01, .01, 3), *rng.uniform(-.03, .03, 3),
                             rng.uniform(-np.deg2rad(2), np.deg2rad(2)),
                             rng.uniform(-np.deg2rad(3), np.deg2rad(3))))


def segment(start, goal, speed):
    # Rest-to-rest quintic peaks at (15/8) * distance / duration.
    bins = int(np.ceil(1.875 * np.linalg.norm(goal - start) / (speed * CONTROL_DT)))
    duration = bins * CONTROL_DT
    polynomial = HermiteSegment("hover", duration, np.stack((start, np.zeros(3), np.zeros(3))),
                                np.stack((goal, np.zeros(3), np.zeros(3))))
    return polynomial.evaluate(reference_grid(duration, CONTROL_DT), order=2).transpose(1, 0, 2)


class HoverCommand:
    def __init__(self, nominal, target, dynamic_com):
        prior = read_npz(GEOMETRY_SOURCE)
        start = nominal["qpos"][:3]
        com_at_center = dynamic_com["com_pos"][len(dynamic_com["time"]) - 1]
        self.align_tip = target + [prior["passage_offset"][0], 0., 0.]
        align = com_at_center + [prior["passage_offset"][0], 0., 0.]
        inserted = com_at_center + [prior["passage_offset"][-1], 0., 0.]
        engaged = inserted + [0., 0., float(prior["engagement_lift"])]
        self.approach = segment(start, align, HOVER_SPEEDS["approach"])
        self.insert = segment(align, inserted, HOVER_SPEEDS["insert"])
        self.engage = segment(inserted, engaged, HOVER_SPEEDS["engage"])
        goal = dynamic_com["com_pos"][-1]
        delta = goal - engaged
        np.testing.assert_allclose(delta[1], 0., rtol=0, atol=1e-13)
        start_plan = {f"com_{k}": self.engage[-1:, i] for i, k in enumerate(("pos", "vel", "acc"))}
        common = append_lift(start_plan, CONTROL_DT, LIFT_TIME, delta[0], delta[2])
        self.lift = np.stack([common[f"com_{k}"] for k in ("pos", "vel", "acc")], axis=1)
        np.testing.assert_allclose(self.lift[-1, 0], goal, rtol=0, atol=1e-12)
        self.departure = None
        self.lift_start = None
        self.timeout = False
        self.continuation = np.concatenate((self.insert, self.engage[1:], self.lift[1:]))

    def update(self, tick, tip, tip_speed):
        edge = len(self.approach) - 1
        if tick < edge:
            return self.approach[tick], False
        if self.departure is None:
            if np.linalg.norm(tip - self.align_tip) <= ALIGNMENT_POSITION and tip_speed <= ALIGNMENT_SPEED:
                self.departure = tick
                self.lift_start = (tick + len(self.insert) + len(self.engage) - 2) * CONTROL_DT
            else:
                self.timeout = tick >= edge + round(ALIGNMENT_TIMEOUT / CONTROL_DT)
                return self.approach[-1], self.timeout
        relative = tick - self.departure
        return self.continuation[relative], relative == len(self.continuation) - 1


def apply_initial(model, data, nominal, sample):
    data.qpos[:], data.qvel[:], data.ctrl[:] = (nominal[k] for k in ("qpos", "qvel", "control"))
    if sample is None:
        return
    data.qpos[:3] += [float(sample[f"d{axis}_m"]) for axis in "xyz"]
    data.qvel[:3] += [float(sample[f"dv{axis}_mps"]) for axis in "xyz"]
    pitch = float(sample["pitch_rad"])
    np.testing.assert_array_equal(data.qpos[3:7], [1., 0., 0., 0.])
    data.qpos[3:7] = [np.cos(pitch / 2), 0., np.sin(pitch / 2), 0.]
    hinge = model.jnt_qposadr[object_id(model, "joint", "hook_hinge")]
    data.qpos[hinge] += float(sample["joint_rad"])


def simulate(model, geometry, nominal, plan, hover, baseline, sample, *,
             force_pulse=None, record_all_contacts=False):
    data = mujoco.MjData(model)
    apply_initial(model, data, nominal, sample)
    initial = {f"initial_{key}": np.copy(getattr(data, key)) for key in ("qpos", "qvel", "ctrl")}
    controller = RobustGeomControl(model, data, drone_type="large_quad")
    drone = object_id(model, "body", "drone")
    sites = [object_id(model, "site", key)
             for key in ("hook_joint_center", "rod_end", "hook0_tip", "capture_center")]
    bodies = [object_id(model, "body", key) for key in ("rod", "hook1")]
    dt = float(model.opt.timestep)
    stride = round(CONTROL_DT / dt)
    np.testing.assert_allclose(stride * dt, CONTROL_DT, atol=1e-12, rtol=0)
    approach = float(plan["time"][-1]) if hover is None else None
    commands = []
    samples = {}
    # Record per-contact details around the planned capture for dynamics,
    # or the original hovering controller's entire approach and engagement.
    detail = ((approach - .15, approach + .40) if hover is None and not record_all_contacts
              else (-np.inf, np.inf))
    recorder = Recorder(model, detail, measure_axes=False)
    object_velocity = np.empty(6)
    if force_pulse is not None:
        pulse_start, pulse_end, force = force_pulse
        start_step = int(round(pulse_start / dt))
        end_step = int(round(pulse_end / dt))
        np.testing.assert_allclose(np.array([start_step, end_step]) * dt, [pulse_start, pulse_end],
                                   atol=1e-12, rtol=0)
        force_trace = []
    step = 0
    while True:
        t = step * dt
        if force_pulse is not None:
            active = start_step <= step < end_step
            data.xfrc_applied[drone, :3] = force if active else 0.
        stop = False
        if step % stride == 0:
            tick = step // stride
            mujoco.mj_forward(model, data)
            if hover is None:
                command = np.stack([plan[f"com_{k}"][tick] for k in ("pos", "vel", "acc")])
                stop = tick == len(plan["com_pos"]) - 1
            else:
                mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_SITE, sites[2], object_velocity, 0)
                command, stop = hover.update(tick, data.site_xpos[sites[2]], np.linalg.norm(object_velocity[3:]))
            commands.append(command)
            data.ctrl[:] = controller.compute_pos_control(
                data.xipos[drone], data.xquat[drone], data.qvel[:3], data.sensordata[:3],
                command[0], target_vel=command[1], target_acc=command[2])
        mujoco.mj_forward(model, data)
        if abs(data.time - t) > 1e-10 or not np.isfinite(data.qpos).all():
            stop = False
            break
        recorder.capture(data, t, step)
        if force_pulse is not None:
            force_trace.append(data.xfrc_applied[drone].copy())
        measurement = measured_hook(model, data, sites, bodies, geometry, beta_only=True)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_SITE, sites[2], object_velocity, 0)
        Recorder.append(samples, **measurement, tip_vel=object_velocity[3:])
        if stop:
            break
        mujoco.mj_step(model, data)
        step += 1
    raw = recorder.arrays()
    raw.update({key: np.asarray(v) for key, v in samples.items()})
    resolved = {}
    for pair, params in recorder.parameters.items():
        if pair[0] in recorder.hook_geoms and pair[1] in recorder.payload_geoms:
            for key in ("solimp", "friction", "condim", "margin", "gap", "includemargin"):
                np.testing.assert_array_equal(params[key], baseline[key])
            np.testing.assert_array_equal(params["solref"], [TAU, baseline["solref"][1]])
            resolved[str(pair)] = params
    ref = np.asarray(commands)
    raw.update(initial, ref_time=np.arange(len(ref)) * CONTROL_DT, ref_com_pos=ref[:, 0],
               ref_com_vel=ref[:, 1], ref_com_acc=ref[:, 2],
               warnings=np.asarray([x.number for x in data.warning]),
               completed_rollout=stop, planned_lift_start_s=np.nan if hover is not None and hover.lift_start is None
               else (approach if hover is None else hover.lift_start),
               alignment_timeout=hover is not None and hover.timeout,
               hover_departure_s=np.nan if hover is None or hover.departure is None else hover.departure * CONTROL_DT,
               contact_params_json=json.dumps(resolved))
    if force_pulse is not None:
        raw["external_wrench_world_at_drone_com"] = np.asarray(force_trace)
    return raw


_WORKER = {}


def worker_init(output):
    phase = json.loads((output / "protocol.json").read_text())
    if mujoco.__version__ != phase["mujoco_version"]:
        raise ValueError("Use the frozen MuJoCo 2.1.5 environment")
    sources = protocol_inputs()
    if phase["source_files"] != sources:
        raise ValueError("A frozen source changed after preparing the protocol")
    model = load_scene()
    baseline = json.loads((PHASE21 / "protocol.json").read_text())["baseline_observed_parameters"]
    simulator = pair_model(STEP, model, baseline, tau=TAU)
    nominal = read_npz(PHASE24 / "initial/d0.75.npz")
    _WORKER.update(output=output, simulator=simulator, geometry=HookGeometry.measure(model),
                   nominal=nominal, baseline=baseline, target=np.asarray(phase["target_center_m"]),
                   plans={m: read_npz(archived_file(m, "command")) for m in ARCHIVED_METHODS})


def worker(job):
    method, seed = job
    w = _WORKER
    trial = "nominal" if seed is None else f"trial_{int(seed['trial']):02d}"
    path = w["output"] / "raw" / f"{trial}_{method}.npz"
    if path.exists():
        return path.name
    plans = w["plans"]
    plan = plans["com"] if method == "hover" else plans[method]
    hover = HoverCommand(w["nominal"], w["target"], plans["com"]) if method == "hover" else None
    result = simulate(w["simulator"], w["geometry"], w["nominal"], plan, hover, w["baseline"], seed)
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, **result)
    temp.replace(path)
    return path.name


def run(output, workers):
    with (output / "paired_samples.csv").open() as handle:
        samples = list(csv.DictReader(handle))
    assert [int(row["trial"]) for row in samples] == list(range(1, TRIALS + 1))
    jobs = [("hover", None)] + [(m, seed) for seed in samples for m in METHODS]
    with ProcessPoolExecutor(max_workers=workers, initializer=worker_init, initargs=(output,)) as pool:
        for i, filename in enumerate(pool.map(worker, jobs), start=1):
            print(f"{i}/{len(jobs)} {filename}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.output)
    else:
        run(args.output, args.workers)


if __name__ == "__main__":
    main()
