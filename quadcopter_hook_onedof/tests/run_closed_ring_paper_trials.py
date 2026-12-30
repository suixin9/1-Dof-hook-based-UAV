"""Matched paper trials on the 20 mm closed ring, with and without target noise."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.stats import binomtest

from export_paper_final_grasping import paper_tables, read_rows, write_rows
from run_g3_disturbed_grasping import estimated_references, metrics
from run_g3_closed_ring_quickcheck import OUTPUT as QUICKCHECK
from run_hook_aperture_validation import (
    OUTPUT as APERTURE, PREVIOUS, TP, CorrectedHover, at_rest, contacts, geometry_path,
    hover_shaping, moved_initial, save, setup_initial,
)
from run_paper_final_grasping import METHODS, sha256, simulate
from quadcopter_hook_onedof.planning.phase1_geometry import HookGeometry, TargetDisk
from quadcopter_hook_onedof.tests.run_phase21_contact import read_npz
from quadcopter_hook_onedof.tests.run_phase22_approx import STEP


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "tests/results/g3_closed_ring_paper_20261208"
RING = QUICKCHECK / "G3_payload_ring.xml"
FROZEN_INITIALS = PREVIOUS / "paired_samples.csv"
CONDITIONS = ("clean", "noisy")
SEED = 20261208
AMPLITUDE_MM = 3.0
COUNT = 50


def setup():
    source = APERTURE / "models/G3.xml"
    open_model = mujoco.MjModel.from_xml_path(str(source))
    target = TargetDisk.measure(open_model, at_rest(open_model))
    model = mujoco.MjModel.from_xml_path(str(RING))
    geometry = HookGeometry.measure(model)
    initial, nominal = setup_initial(model, target, geometry, True)
    initial, nominal = moved_initial(model, target, initial, nominal, 1.)
    old = read_npz(APERTURE / "reference/G3_initial.npz")
    for key in old:
        np.testing.assert_array_equal(nominal[key], old[key])
    return model, geometry, target, initial, nominal, {}, {}, {}


def prepare(output):
    output.mkdir(parents=True, exist_ok=False)
    for name in ("raw", "clean", "noisy", "preflight"):
        (output / name).mkdir()
    samples = read_rows(FROZEN_INITIALS)
    if len(samples) != COUNT:
        raise ValueError("The frozen paper cohort must contain exactly 50 samples")
    rng = np.random.default_rng(SEED)
    noise = rng.uniform(-AMPLITUDE_MM, AMPLITUDE_MM, size=(COUNT, 2))
    rows = [{**sample, "estimate_dy_mm": y, "estimate_dz_mm": z}
            for sample, (y, z) in zip(samples, noise)]
    path = output / "paired_samples.csv"
    write_rows(path, rows)
    protocol = {
        "ring_xml": str(RING.relative_to(ROOT)), "ring_sha256": sha256(RING),
        "initial_samples_sha256": sha256(FROZEN_INITIALS), "all_samples_sha256": sha256(path),
        "mujoco_version": mujoco.__version__, "approach_distance_m": 1.,
        "dynamic_approach_duration_s": TP, "dynamic_terminal_speed_mps": 1.5,
        "dynamic_terminal_ax_mps2": 0., "physics_step_s": STEP, "ring_bore_mm": 20.,
        "effective_disk_radius_mm": 5., "pairs_per_condition": COUNT, "noise_seed": SEED,
        "noise_distribution": "Per-trial independent uniform world y,z target estimate bias in [-3,3] mm",
        "conditions": ["Frozen initial perturbations with a correct target estimate",
                       "Same initial perturbations, same y,z target estimate bias for all three methods"],
        "analysis": "Primary results use all 50 frozen initial states; nominal checks are excluded. "
                    "Formal tables use the unmodified success and metric definitions from the paper trial runner.",
        "hover_baseline": "Existing corrected ZVD-shaped approach, alignment, insertion and seating technique; "
                          "the nominal route is generated geometrically on the true ring once, before outcomes. "
                          "In noisy runs the hover reference uses the same estimated target as both dynamic methods.",
        "success_protocol_sha256": sha256(PREVIOUS / "protocol.json"),
        "reference_code_sha256": sha256(ROOT / "planning/phase22_approx.py"),
        "controller_sha256": sha256(ROOT / "ctrl/GeomControl.py"),
        "robust_controller_sha256": sha256(ROOT / "ctrl/RobustGeomControl.py"),
    }
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    s = setup()
    result = geometry_path(s[0], s[2], s[4], output / "preflight", "ring")
    if result is None:
        raise RuntimeError("The existing straight-in and vertical-seat hover strategy lacks a verified ring path")
    route, _ = result
    (output / "preflight/hover_route.json").write_text(json.dumps(route, indent=2) + "\n")
    print("Verified hover route", route, flush=True)


_WORKER = {}


def initialize(output):
    protocol = json.loads((output / "protocol.json").read_text())
    if mujoco.__version__ != protocol["mujoco_version"] or mujoco.__version__ != "2.1.5":
        raise ValueError("The trial requires frozen MuJoCo 2.1.5")
    for path, expected in (
        (RING, "ring_sha256"), (FROZEN_INITIALS, "initial_samples_sha256"),
        (output / "paired_samples.csv", "all_samples_sha256"),
        (PREVIOUS / "protocol.json", "success_protocol_sha256"),
        (ROOT / "planning/phase22_approx.py", "reference_code_sha256"),
        (ROOT / "ctrl/GeomControl.py", "controller_sha256"),
        (ROOT / "ctrl/RobustGeomControl.py", "robust_controller_sha256"),
    ):
        if sha256(path) != protocol[expected]:
            raise ValueError(f"Frozen source changed: {path}")
    s = setup()
    _WORKER.update(output=output, setup=s, route=json.loads((output / "preflight/hover_route.json").read_text()),
                   shaping=hover_shaping(s[0], s[1]), contacts=contacts())


def job(args):
    condition, sample, method = args
    w = _WORKER
    s = w["setup"]
    model, geometry, target, initial, nominal, *_ = s
    trial = int(sample["trial"]) if sample else 0
    offset = ([float(sample["estimate_dy_mm"]), float(sample["estimate_dz_mm"])]
              if condition == "noisy" else [0., 0.])
    estimate, plans, _, screens = estimated_references(s, np.asarray(offset) / 1000)
    hover = None
    if method == "hover":
        hover = CorrectedHover(initial, replace(target, center=estimate), w["route"],
                               plans["com"], shaping=w["shaping"])
    key = "com" if hover is not None else method
    if not screens[key]["feasible"]:
        raise ValueError(f"Original reference screening failed: {screens[key]['reason']}")
    raw = simulate(model, geometry, nominal, plans[key], hover, w["contacts"], sample,
                   record_all_contacts=True)
    raw.update(true_initial_target_center_m=target.center, estimated_target_center_m=estimate,
               noise_mm=offset)
    if hover is not None:
        raw["hover_alignment_target"] = hover.align_tip
    stem = f"{condition}_{trial:02d}_{method}"
    path = w["output"] / "raw" / f"{stem}.npz"
    save(path, raw)
    common = {"condition": condition, "estimate_dy_mm": offset[0], "estimate_dz_mm": offset[1],
              "trial": trial, "seed": sample["child_seed"] if sample else ""}
    result = metrics(raw, common, method, f"raw/{path.name}", target, None, STEP)
    if hover is not None:
        start = float(raw["hover_departure_s"])
        first = result["first_hook_contact_s"]
        precontact = np.isfinite(start) and first is not None and first < start
        result["hover_contact_before_insertion"] = bool(precontact)
        result["hover_departure_s"] = start if np.isfinite(start) else None
    else:
        result["hover_contact_before_insertion"] = None
    return result


def nominal(output):
    initialize(output)
    rows = [job(("nominal", None, m)) for m in METHODS]
    write_rows(output / "nominal.csv", rows)
    print([(r["method_key"], r["success"], r["primary_failure"]) for r in rows], flush=True)


def paired_confidence(left, right):
    n10 = sum(l and not r for l, r in zip(left, right))
    n01 = sum(not l and r for l, r in zip(left, right))
    p = binomtest(n10, n10 + n01, .5).pvalue if n10 + n01 else 1.
    return {"both_success": sum(l and r for l, r in zip(left, right)), "left_only": n10,
            "right_only": n01, "both_fail": sum(not l and not r for l, r in zip(left, right)),
            "paired_exact_p": p}


def summarize(output, rows):
    write_rows(output / "trials.csv", rows)
    cells = {(level, m): [r for r in rows if (r["condition"], r["method_key"]) == (level, m)]
             for level in CONDITIONS for m in METHODS}
    paired, findings = [], []
    for level in CONDITIONS:
        assert all([r["trial"] for r in cells[level, m]] == list(range(1, COUNT + 1)) for m in METHODS)
        paper_tables(output / level, {method: cells[level, method] for method in METHODS})
        for method in METHODS:
            cohort = cells[level, method]
            outcomes = [r["success"] for r in cohort]
            reasons = Counter(r["primary_failure"] for r in cohort if not r["success"])
            flags = Counter(r["failure_mechanism"] for r in cohort if not r["success"])
            n = sum(outcomes)
            bounds = binomtest(n, COUNT).proportion_ci(confidence_level=.95)
            findings.append({
                "condition": level, "method_key": method, "method": METHODS[method],
                "n": COUNT, "success_n": n, "success_pct": 100 * n / COUNT,
                "success_ci95_lower_pct": 100 * bounds.low, "success_ci95_upper_pct": 100 * bounds.high,
                "crossings_n": sum(r["geometry_entry"] is not None for r in cohort),
                "inside_disk_n": sum(bool(r["geometry_entry"]) for r in cohort),
                "primary_failure_counts": json.dumps(reasons, sort_keys=True),
                "failure_mechanism_counts": json.dumps(flags, sort_keys=True),
            })
        for other in ("hover", "ht"):
            a, b = ("com", other)
            left = [r["success"] for r in cells[level, a]]
            right = [r["success"] for r in cells[level, b]]
            paired.append({"comparison": level, "left": a, "right": b, **paired_confidence(left, right)})
    for m in METHODS:
        left = [r["success"] for r in cells["clean", m]]
        right = [r["success"] for r in cells["noisy", m]]
        paired.append({"comparison": m, "left": "clean", "right": "noisy", **paired_confidence(left, right)})
    write_rows(output / "success_summary.csv", findings)
    write_rows(output / "paired_comparison.csv", paired)


def run(output, workers):
    if not (output / "nominal.csv").exists():
        raise ValueError("Run the nominal verification first")
    samples = read_rows(output / "paired_samples.csv")
    jobs = [(condition, sample, method) for condition in CONDITIONS for sample in samples for method in METHODS]
    rows = []
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize, initargs=(output,)) as pool:
        for index, r in enumerate(pool.map(job, jobs), 1):
            rows.append(r)
            if index % 15 == 0:
                print(f"{index}/{len(jobs)} paired paper trials", flush=True)
    summarize(output, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "nominal", "run"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=12)
    a = parser.parse_args()
    {"prepare": prepare, "nominal": nominal, "run": lambda p: run(p, a.workers)}[a.action](a.output)
