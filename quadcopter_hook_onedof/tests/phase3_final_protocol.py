import csv
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


TESTS_DIR = Path(__file__).resolve().parent
PACKAGE_DIR = TESTS_DIR.parent
REPO_DIR = PACKAGE_DIR.parent
DATA_DIR = TESTS_DIR / "data"
RESULTS_DIR = TESTS_DIR / "results"

PROTOCOL_ID = "phase3_independent_final_v2"
APPROACH_SPEEDS = (1.25, 1.50, 1.75)
METHOD_ORDER = (
    "COM+Offset",
    "HT-Point",
    "HT-Offset",
    "HT-Retention",
)
TRIALS_PER_SPEED = 40
FINAL_ROOT_SEED = 20261118
ROLLOUT_HORIZON_S = 0.39
SCORE_TOLERANCE = 0.01
TENSION_FLOOR_N = 0.05
THRUST_LIMIT_N = 20.0
FIXED_HT_OFFSET_M = 0.010

MODEL_PATH = DATA_DIR / "simu_phase3_multispeed_retention_scorer.pickle"
CANDIDATE_MAP_PATH = DATA_DIR / "phase3_multispeed_candidate_map.csv"
PERTURBATIONS_PATH = DATA_DIR / "phase3_final_perturbations.csv"
MANIFEST_PATH = RESULTS_DIR / "final_protocol.json"
CHECKPOINT_PATH = DATA_DIR / "simu_phase3_final_evaluation.pickle"
ROLLOUT_ROWS_PATH = DATA_DIR / "phase3_final_rollouts.csv"
SELECTION_ROWS_PATH = DATA_DIR / "phase3_final_selections.csv"
OUTCOME_ROWS_PATH = DATA_DIR / "phase3_final_outcomes.csv"


FROZEN_SOURCE_PATHS = (
    MODEL_PATH,
    CANDIDATE_MAP_PATH,
    PACKAGE_DIR / "assets" / "hook.stl",
    PACKAGE_DIR / "assets" / "hook_scenario.xml",
    PACKAGE_DIR / "assets" / "logger.py",
    PACKAGE_DIR / "assets" / "quad_model.stl",
    PACKAGE_DIR / "ctrl" / "GeomControl.py",
    PACKAGE_DIR / "ctrl" / "RobustGeomControl.py",
    PACKAGE_DIR / "planning" / "fast_hook_trajectory.py",
    PACKAGE_DIR / "planning" / "hook_tip_flatness.py",
    PACKAGE_DIR / "planning" / "post_capture_policy.py",
    PACKAGE_DIR / "planning" / "retention_multispeed.py",
    PACKAGE_DIR / "planning" / "retention_selector.py",
    TESTS_DIR / "test_hook_capture_boundary_phase2.py",
    TESTS_DIR / "test_hook_capture_phase2.py",
    TESTS_DIR / "test_hook_tip_flatness_phase1.py",
    TESTS_DIR / "test_phase3_multispeed_training.py",
    TESTS_DIR / "test_phase3_retention_selector.py",
    TESTS_DIR / "test_preimpact_state_transportation.py",
    TESTS_DIR / "phase3_final_protocol.py",
    TESTS_DIR / "run_phase3_final_evaluation.py",
)


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value):
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def generate_perturbation_rows(root_seed=FINAL_ROOT_SEED):
    children = np.random.SeedSequence(int(root_seed)).spawn(
        len(APPROACH_SPEEDS) * TRIALS_PER_SPEED
    )
    rows = []
    child_index = 0
    for speed in APPROACH_SPEEDS:
        for repeat_index in range(TRIALS_PER_SPEED):
            trial_seed = int(children[child_index].generate_state(
                1, dtype=np.uint64
            )[0])
            child_index += 1
            rng = np.random.default_rng(trial_seed)
            position = rng.uniform(-0.01, 0.01, size=3)
            velocity = rng.uniform(-0.03, 0.03, size=3)
            rows.append({
                "task_approach_speed": float(speed),
                "repeat_index": int(repeat_index),
                "trial_seed": trial_seed,
                "drone_pos_x": float(position[0]),
                "drone_pos_y": float(position[1]),
                "drone_pos_z": float(position[2]),
                "drone_vel_x": float(velocity[0]),
                "drone_vel_y": float(velocity[1]),
                "drone_vel_z": float(velocity[2]),
                "theta": float(rng.uniform(-np.deg2rad(2.0), np.deg2rad(2.0))),
                "alpha": float(rng.uniform(-np.deg2rad(3.0), np.deg2rad(3.0))),
            })
    return rows


def perturbation_from_row(row):
    return {
        "drone_pos": np.array([
            float(row["drone_pos_x"]),
            float(row["drone_pos_y"]),
            float(row["drone_pos_z"]),
        ]),
        "drone_vel": np.array([
            float(row["drone_vel_x"]),
            float(row["drone_vel_y"]),
            float(row["drone_vel_z"]),
        ]),
        "theta": float(row["theta"]),
        "alpha": float(row["alpha"]),
    }


def write_csv_atomic(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({key for row in rows for key in row})
    temporary = path.with_suffix(path.suffix + ".tmp")
    with open(temporary, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def read_perturbation_rows(path=PERTURBATIONS_PATH):
    with open(path, newline="") as stream:
        raw = list(csv.DictReader(stream))
    rows = []
    for row in raw:
        rows.append({
            key: (
                int(value) if key in ("repeat_index", "trial_seed")
                else float(value)
            )
            for key, value in row.items()
        })
    return rows


def _relative_path(path):
    return str(Path(path).resolve().relative_to(REPO_DIR))


def build_manifest(perturbation_rows):
    source_hashes = {
        _relative_path(path): file_sha256(path) for path in FROZEN_SOURCE_PATHS
    }
    payload = {
        "protocol_id": PROTOCOL_ID,
        "status": "frozen_before_final_outcome_generation",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "design": {
            "approach_speeds_mps": list(APPROACH_SPEEDS),
            "methods": list(METHOD_ORDER),
            "trials_per_speed": TRIALS_PER_SPEED,
            "paired_methods_within_speed_trial": True,
            "total_outcome_rows": (
                len(APPROACH_SPEEDS) * len(METHOD_ORDER) * TRIALS_PER_SPEED
            ),
        },
        "methods": {
            "COM+Offset": {
                "description": "vehicle-level fixed x offset",
                "x_offset_m": -0.04,
            },
            "HT-Point": {
                "description": "hook-tip point planning",
                "dp_z_m": 0.0,
                "pitch_deg": 0.0,
                "yaw_deg": 0.0,
            },
            "HT-Offset": {
                "description": "hook-tip planning with frozen geometric offset",
                "dp_z_m": FIXED_HT_OFFSET_M,
                "pitch_deg": 0.0,
                "yaw_deg": 0.0,
            },
            "HT-Retention": {
                "description": "per-trial rigid-hook rollout and frozen score selection",
                "adaptive": True,
            },
        },
        "retention_scorer": {
            "path": _relative_path(MODEL_PATH),
            "sha256": source_hashes[_relative_path(MODEL_PATH)],
            "state": ["entry_vn", "entry_vt", "entry_beta", "entry_dbeta"],
            "trees": 400,
            "calibrated_probability": False,
            "score_tolerance": SCORE_TOLERANCE,
            "tie_break": ["minimum_precontact_hook_jerk_cost", "maximum_score", "candidate_index"],
            "retraining_permitted": False,
        },
        "candidate_protocol": {
            "candidate_map_path": _relative_path(CANDIDATE_MAP_PATH),
            "dp_z_m": [-0.010, -0.005, 0.0, 0.005, 0.010],
            "pitch_deg": [0.0, -10.0, -15.0, -20.0, -30.0, -40.0],
            "yaw_deg": [-8.0, 0.0, 8.0],
            "speed_preserving": True,
            "rigid_hook_rollout_horizon_after_first_contact_s": ROLLOUT_HORIZON_S,
            "precontact_tension_floor_n": TENSION_FLOOR_N,
            "precontact_reference_thrust_limit_n": THRUST_LIMIT_N,
            "feasibility_interval": "strictly_before_first_geom_load_sample",
        },
        "common_post_contact_policy": {
            "preserve_capture_window_s": 0.70,
            "lift_total_duration_s": 3.00,
            "lift_distance_m": 2.0,
            "lift_height_m": 1.0,
            "cruise_speed_mps": 2.0,
            "cruise_duration_s": 6.19,
            "continuity": "C3_seventh_order_completion",
        },
        "capture_criterion": {
            "primary_label": "event_outcome == S",
            "contact_ratio_threshold": 0.8,
            "contact_ratio_window_after_trajectory_event_s": 2.0,
            "held_at_end_window_s": 0.5,
            "held_at_end_contact_ratio_threshold": 0.8,
            "engagement_window_after_first_contact_s": 0.6,
        },
        "controller": {
            "type": "RobustGeomControl(large_quad)",
            "position_gain": 6.0,
            "velocity_gain": 3.0,
            "attitude_gain": 1.7,
            "angular_velocity_gain": 0.2,
            "integral_gain": 0.0,
            "delta_r": 0.0,
            "delta_R": 0.0,
            "c1": 0.1,
            "c2": 0.1,
            "tau": 3.0,
            "eps_r": 0.01,
            "eps_R": 0.01,
            "nominal_mass_kg": 0.605,
            "payload_mass_kg": 0.1,
        },
        "simulation": {
            "reference_dt_s": 0.01,
            "mujoco_timestep_s": 0.001,
            "model_path": _relative_path(PACKAGE_DIR / "assets" / "hook_scenario.xml"),
        },
        "perturbations": {
            "root_seed": FINAL_ROOT_SEED,
            "generator": "numpy.SeedSequence.spawn then numpy.default_rng",
            "position_m": "independent uniform[-0.01,0.01] per axis",
            "velocity_mps": "independent uniform[-0.03,0.03] per axis",
            "theta_rad": "uniform[-2deg,2deg]",
            "alpha_rad": "uniform[-3deg,3deg]",
            "rows": perturbation_rows,
        },
        "primary_analysis": {
            "endpoint": "sustained_capture_rate",
            "interval": "two_sided_95_percent_Wilson",
            "strata": "per_speed_and_pooled",
            "paired_focus": "HT-Offset_vs_HT-Retention",
        },
        "secondary_analysis": {
            "successful_trials_only": ["s_win", "force_peak"],
            "selection_histogram": ["dp_z_m", "pitch_deg", "yaw_deg"],
        },
        "frozen_file_sha256": source_hashes,
    }
    payload["perturbation_csv_sha256"] = file_sha256(PERTURBATIONS_PATH)
    payload["protocol_sha256"] = canonical_sha256(payload)
    return payload


def freeze_protocol(overwrite=False):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if MANIFEST_PATH.exists() and not overwrite:
        raise FileExistsError(
            f"Frozen manifest already exists: {MANIFEST_PATH}"
        )
    rows = generate_perturbation_rows()
    write_csv_atomic(rows, PERTURBATIONS_PATH)
    manifest = build_manifest(rows)
    temporary = MANIFEST_PATH.with_suffix(".json.tmp")
    with open(temporary, "w") as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, MANIFEST_PATH)
    return manifest


def load_and_verify_manifest():
    with open(MANIFEST_PATH) as stream:
        manifest = json.load(stream)
    expected_protocol_hash = manifest.get("protocol_sha256")
    hash_payload = dict(manifest)
    hash_payload.pop("protocol_sha256", None)
    actual_protocol_hash = canonical_sha256(hash_payload)
    if actual_protocol_hash != expected_protocol_hash:
        raise RuntimeError("Final protocol manifest hash mismatch")
    if file_sha256(PERTURBATIONS_PATH) != manifest["perturbation_csv_sha256"]:
        raise RuntimeError("Final perturbation CSV hash mismatch")
    for relative, expected in manifest["frozen_file_sha256"].items():
        path = REPO_DIR / relative
        actual = file_sha256(path)
        if actual != expected:
            raise RuntimeError(
                f"Frozen protocol file changed: {relative} ({actual} != {expected})"
            )
    rows = read_perturbation_rows()
    if canonical_sha256(rows) != canonical_sha256(
        manifest["perturbations"]["rows"]
    ):
        raise RuntimeError("Manifest and perturbation CSV contain different trials")
    return manifest
