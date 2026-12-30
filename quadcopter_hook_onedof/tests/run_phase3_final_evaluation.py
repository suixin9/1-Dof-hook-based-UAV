import argparse
import os
import pickle
from pathlib import Path

import numpy as np

from quadcopter_hook_onedof.planning.post_capture_policy import (
    apply_common_post_capture_policy,
)
from quadcopter_hook_onedof.planning.retention_multispeed import (
    SpeedPreservingCommand,
)
from quadcopter_hook_onedof.planning.retention_selector import (
    RETENTION_STATE_FEATURES,
    select_ranked_candidate,
)
from quadcopter_hook_onedof.tests.phase3_final_protocol import (
    APPROACH_SPEEDS,
    CHECKPOINT_PATH,
    FIXED_HT_OFFSET_M,
    MANIFEST_PATH,
    METHOD_ORDER,
    MODEL_PATH,
    OUTCOME_ROWS_PATH,
    PERTURBATIONS_PATH,
    PROTOCOL_ID,
    ROLLOUT_HORIZON_S,
    ROLLOUT_ROWS_PATH,
    SCORE_TOLERANCE,
    SELECTION_ROWS_PATH,
    TRIALS_PER_SPEED,
    freeze_protocol,
    load_and_verify_manifest,
    perturbation_from_row,
    read_perturbation_rows,
    write_csv_atomic,
)
from quadcopter_hook_onedof.tests.test_hook_capture_boundary_phase2 import (
    _nominal_contact_basis,
)
from quadcopter_hook_onedof.tests.test_hook_capture_phase2 import (
    run_reference_phase2,
)
from quadcopter_hook_onedof.tests.test_hook_tip_flatness_phase1 import (
    DT,
    _build_phase1_references,
)
from quadcopter_hook_onedof.tests.test_phase3_multispeed_training import (
    _read_candidate_map,
    build_multispeed_reference,
)
from quadcopter_hook_onedof.tests.test_phase3_retention_selector import (
    rollout_to_lock_entry,
)


SMOKE_SEED = 20261116


def _pickle_atomic(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with open(temporary, "wb") as stream:
        pickle.dump(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _scalar_rows(rows):
    return [
        {
            key: value
            for key, value in row.items()
            if np.isscalar(value) or isinstance(value, str)
        }
        for row in rows
    ]


def _load_scorer():
    with open(MODEL_PATH, "rb") as stream:
        payload = pickle.load(stream)
    scorer = payload["scorer"]
    metadata = payload["metadata"]
    if len(scorer.trees) != 400:
        raise RuntimeError("Frozen scorer does not contain 400 trees")
    if not np.isclose(
        metadata["rollout_horizon_after_contact_s"],
        ROLLOUT_HORIZON_S,
        atol=1e-12,
    ):
        raise RuntimeError("Scorer and final protocol use different horizons")
    return scorer


def _checkpoint_template(protocol_hash):
    return {
        "protocol_id": PROTOCOL_ID,
        "protocol_sha256": protocol_hash,
        "rollout_rows": [],
        "selection_rows": [],
        "outcome_rows": [],
    }


def _load_checkpoint(protocol_hash):
    if not CHECKPOINT_PATH.exists():
        return _checkpoint_template(protocol_hash)
    with open(CHECKPOINT_PATH, "rb") as stream:
        saved = pickle.load(stream)
    if (
        saved.get("protocol_id") != PROTOCOL_ID
        or saved.get("protocol_sha256") != protocol_hash
    ):
        raise RuntimeError("Final checkpoint belongs to another protocol")
    return saved


def _save_checkpoint(saved):
    _pickle_atomic(saved, CHECKPOINT_PATH)
    write_csv_atomic(_scalar_rows(saved["rollout_rows"]), ROLLOUT_ROWS_PATH)
    write_csv_atomic(_scalar_rows(saved["selection_rows"]), SELECTION_ROWS_PATH)
    write_csv_atomic(_scalar_rows(saved["outcome_rows"]), OUTCOME_ROWS_PATH)


def _trial_key(speed, repeat_index):
    return round(float(speed), 8), int(repeat_index)


def _outcome_key(row):
    return (
        round(float(row["task_approach_speed"]), 8),
        int(row["repeat_index"]),
        row["method"],
    )


def _candidate_command(row):
    return SpeedPreservingCommand(
        approach_speed=float(row["task_approach_speed"]),
        dp_z=float(row["dp_z_cmd"]),
        pitch_deg=float(row["pitch_cmd_deg"]),
        yaw_deg=float(row["yaw_cmd_deg"]),
    )


def _command_key(command):
    return tuple(round(value, 12) for value in command.key())


def _perturbation_metadata(row):
    return {
        key: row[key]
        for key in (
            "trial_seed",
            "drone_pos_x",
            "drone_pos_y",
            "drone_pos_z",
            "drone_vel_x",
            "drone_vel_y",
            "drone_vel_z",
            "theta",
            "alpha",
        )
    }


def _candidate_reference_cache(candidates, normal_world, tangent_world):
    references = {}
    for row in candidates:
        if row["feasible"]:
            references[int(row["candidate_index"])] = build_multispeed_reference(
                _candidate_command(row), normal_world, tangent_world
            )
    return references


def _run_rollout_trial(speed, repeat_index, perturbation_row, candidates,
                       references, scorer):
    perturbation = perturbation_from_row(perturbation_row)
    rows = []
    for local_index, candidate in enumerate(candidates):
        if local_index % 15 == 0:
            print(
                f"  rollout candidate {local_index + 1:02d}/{len(candidates)}",
                flush=True,
            )
        row = {
            "task_approach_speed": float(speed),
            "repeat_index": int(repeat_index),
            "candidate_index": int(candidate["candidate_index"]),
            "dp_z_cmd": float(candidate["dp_z_cmd"]),
            "pitch_cmd_deg": float(candidate["pitch_cmd_deg"]),
            "yaw_cmd_deg": float(candidate["yaw_cmd_deg"]),
            "capture_speed_cmd": float(candidate["capture_speed_cmd"]),
            "feasible": bool(candidate["feasible"]),
            "planning_tension_min": float(candidate["planning_tension_min"]),
            "reference_thrust_max": float(candidate["reference_thrust_max"]),
            "hook_jerk_cost": float(candidate["hook_jerk_cost"]),
            **_perturbation_metadata(perturbation_row),
        }
        if candidate["feasible"]:
            rollout = rollout_to_lock_entry(
                references[int(candidate["candidate_index"])],
                ENTRY_BASIS_PAYLOAD,
                perturbation=perturbation,
                horizon_after_contact=ROLLOUT_HORIZON_S,
            )
        else:
            rollout = {
                "status": "infeasible_reference",
                "entry_state": None,
                "entry_time": np.nan,
                "first_contact_time": np.nan,
                "entry_delay": np.nan,
                "entry_lock_margin": np.nan,
                "simulated_until": np.nan,
                "simulation_steps": 0,
            }
        state = rollout["entry_state"]
        values = state.as_array() if state is not None else np.full(4, np.nan)
        row.update({
            "rollout_status": rollout["status"],
            "retention_score": (
                scorer.score_state(values) if state is not None else -1.0
            ),
            "entry_time": float(rollout["entry_time"]),
            "first_contact_time": float(rollout["first_contact_time"]),
            "entry_delay": float(rollout["entry_delay"]),
            "entry_lock_margin": float(rollout["entry_lock_margin"]),
            "simulated_until": float(rollout["simulated_until"]),
            "simulation_steps": int(rollout["simulation_steps"]),
            **{
                feature: float(value)
                for feature, value in zip(RETENTION_STATE_FEATURES, values)
            },
        })
        rows.append(row)
    selected = select_ranked_candidate(
        rows, score_tolerance=SCORE_TOLERANCE
    )
    if selected is None:
        raise RuntimeError(
            f"No selectable candidate at {speed:.2f} m/s trial {repeat_index}"
        )
    selection = {
        key: selected[key]
        for key in (
            "task_approach_speed",
            "repeat_index",
            "trial_seed",
            "candidate_index",
            "dp_z_cmd",
            "pitch_cmd_deg",
            "yaw_cmd_deg",
            "capture_speed_cmd",
            "retention_score",
            "hook_jerk_cost",
            *RETENTION_STATE_FEATURES,
        )
    }
    selection["selectable_candidate_count"] = sum(
        row["feasible"] and row["rollout_status"] == "lock_entry"
        for row in rows
    )
    return rows, selection


def _run_rollout_phase(saved, perturbation_rows, candidate_map,
                       normal_world, tangent_world, scorer):
    complete = {
        _trial_key(row["task_approach_speed"], row["repeat_index"])
        for row in saved["selection_rows"]
    }
    for speed in APPROACH_SPEEDS:
        candidates = sorted(
            [
                row for row in candidate_map
                if np.isclose(row["task_approach_speed"], speed)
            ],
            key=lambda row: int(row["candidate_index"]),
        )
        if len(candidates) != 90:
            raise RuntimeError(
                f"Expected 90 frozen candidates at {speed:.2f}, got {len(candidates)}"
            )
        references = _candidate_reference_cache(
            candidates, normal_world, tangent_world
        )
        speed_trials = [
            row for row in perturbation_rows
            if np.isclose(row["task_approach_speed"], speed)
        ]
        for perturbation_row in speed_trials:
            repeat_index = int(perturbation_row["repeat_index"])
            key = _trial_key(speed, repeat_index)
            if key in complete:
                continue
            print(
                f"FINAL selection v={speed:.2f} trial="
                f"{repeat_index + 1:02d}/{TRIALS_PER_SPEED}",
                flush=True,
            )
            rows, selection = _run_rollout_trial(
                speed,
                repeat_index,
                perturbation_row,
                candidates,
                references,
                scorer,
            )
            saved["rollout_rows"].extend(rows)
            saved["selection_rows"].append(selection)
            complete.add(key)
            _save_checkpoint(saved)
    return saved


def _method_commands(speed, selection):
    return {
        "HT-Point": SpeedPreservingCommand(speed, 0.0, 0.0, 0.0),
        "HT-Offset": SpeedPreservingCommand(
            speed, FIXED_HT_OFFSET_M, 0.0, 0.0
        ),
        "HT-Retention": _candidate_command(selection),
    }


def _realized_entry_score(features, scorer):
    values = np.asarray([
        float(features.get(name, np.nan)) for name in RETENTION_STATE_FEATURES
    ])
    if not np.isfinite(values).all():
        return np.nan
    return scorer.score_state(values)


def _build_full_reference(method, speed, command, normal_world, tangent_world):
    if method == "COM+Offset":
        reference = _build_phase1_references(target_speed=speed)[1]
    else:
        reference = build_multispeed_reference(
            command, normal_world, tangent_world
        )
    reference["label"] = method
    return apply_common_post_capture_policy(reference, dt=DT)


def _run_outcome_phase(saved, perturbation_rows, normal_world, tangent_world,
                       scorer):
    complete = {_outcome_key(row) for row in saved["outcome_rows"]}
    selections = {
        _trial_key(row["task_approach_speed"], row["repeat_index"]): row
        for row in saved["selection_rows"]
    }
    for perturbation_row in perturbation_rows:
        speed = float(perturbation_row["task_approach_speed"])
        repeat_index = int(perturbation_row["repeat_index"])
        trial_key = _trial_key(speed, repeat_index)
        selection = selections[trial_key]
        commands = _method_commands(speed, selection)
        perturbation = perturbation_from_row(perturbation_row)
        simulation_cache = {}
        for method in METHOD_ORDER:
            key = (round(speed, 8), repeat_index, method)
            if key in complete:
                continue
            command = commands.get(method)
            cache_key = (
                ("COM+Offset", round(speed, 8))
                if command is None else ("HT", *_command_key(command))
            )
            if cache_key not in simulation_cache:
                command_text = (
                    "x=-40mm" if command is None
                    else f"dz={1000.0 * command.dp_z:+.0f}mm "
                    f"pitch={command.pitch_deg:+.0f} yaw={command.yaw_deg:+.0f}"
                )
                print(
                    f"FINAL outcome v={speed:.2f} trial="
                    f"{repeat_index + 1:02d}/{TRIALS_PER_SPEED} "
                    f"{method}: {command_text}",
                    flush=True,
                )
                reference = _build_full_reference(
                    method, speed, command, normal_world, tangent_world
                )
                simulation_cache[cache_key] = run_reference_phase2(
                    reference,
                    perturbation=perturbation,
                    case_id=(
                        f"final_v{int(round(100 * speed)):03d}_"
                        f"r{repeat_index:02d}_{method.lower().replace('+', 'p').replace('-', '_')}"
                    ),
                    entry_basis_payload=ENTRY_BASIS_PAYLOAD,
                )["features"]
            features = dict(simulation_cache[cache_key])
            row = {
                **features,
                "method": method,
                "task_approach_speed": speed,
                "repeat_index": repeat_index,
                "protocol_id": PROTOCOL_ID,
                "protocol_sha256": saved["protocol_sha256"],
                "post_capture_policy": "preserve_then_c3_lift_completion",
                "selected_candidate_index": int(selection["candidate_index"]),
                "selected_dp_z_cmd": float(selection["dp_z_cmd"]),
                "selected_pitch_cmd_deg": float(selection["pitch_cmd_deg"]),
                "selected_yaw_cmd_deg": float(selection["yaw_cmd_deg"]),
                "selected_retention_score": float(selection["retention_score"]),
                "realized_entry_score": _realized_entry_score(features, scorer),
                **_perturbation_metadata(perturbation_row),
            }
            if command is None:
                row.update({
                    "dp_z_cmd": np.nan,
                    "pitch_cmd_deg": np.nan,
                    "yaw_cmd_deg": np.nan,
                    "capture_speed_cmd": speed,
                    "com_x_offset_m": -0.04,
                })
            else:
                row.update({
                    "dp_z_cmd": command.dp_z,
                    "pitch_cmd_deg": command.pitch_deg,
                    "yaw_cmd_deg": command.yaw_deg,
                    "capture_speed_cmd": float(np.linalg.norm(
                        command.capture_velocity()
                    )),
                    "com_x_offset_m": np.nan,
                })
            saved["outcome_rows"].append(row)
            complete.add(key)
        _save_checkpoint(saved)
    return saved


def run_final():
    manifest = load_and_verify_manifest()
    scorer = _load_scorer()
    perturbation_rows = read_perturbation_rows(PERTURBATIONS_PATH)
    candidate_map = _read_candidate_map()
    global ENTRY_BASIS_PAYLOAD
    normal_world, tangent_world, ENTRY_BASIS_PAYLOAD, _ = (
        _nominal_contact_basis()
    )
    saved = _load_checkpoint(manifest["protocol_sha256"])
    saved = _run_rollout_phase(
        saved,
        perturbation_rows,
        candidate_map,
        normal_world,
        tangent_world,
        scorer,
    )
    saved = _run_outcome_phase(
        saved,
        perturbation_rows,
        normal_world,
        tangent_world,
        scorer,
    )
    expected_selections = len(APPROACH_SPEEDS) * TRIALS_PER_SPEED
    expected_outcomes = expected_selections * len(METHOD_ORDER)
    if len(saved["selection_rows"]) != expected_selections:
        raise RuntimeError("Final selection table is incomplete")
    if len(saved["outcome_rows"]) != expected_outcomes:
        raise RuntimeError("Final outcome table is incomplete")
    _save_checkpoint(saved)
    print(
        f"Final dataset complete: {expected_outcomes} paired method outcomes; "
        f"manifest={MANIFEST_PATH}",
        flush=True,
    )
    from quadcopter_hook_onedof.tests.analyze_phase3_final_evaluation import (
        analyze_and_write,
    )
    analyze_and_write()


def smoke_test():
    scorer = _load_scorer()
    candidate_map = _read_candidate_map()
    global ENTRY_BASIS_PAYLOAD
    normal_world, tangent_world, ENTRY_BASIS_PAYLOAD, _ = (
        _nominal_contact_basis()
    )
    speed = 1.50
    rng = np.random.default_rng(SMOKE_SEED)
    position = rng.uniform(-0.01, 0.01, size=3)
    velocity = rng.uniform(-0.03, 0.03, size=3)
    perturbation_row = {
        "task_approach_speed": speed,
        "repeat_index": 0,
        "trial_seed": SMOKE_SEED,
        "drone_pos_x": position[0],
        "drone_pos_y": position[1],
        "drone_pos_z": position[2],
        "drone_vel_x": velocity[0],
        "drone_vel_y": velocity[1],
        "drone_vel_z": velocity[2],
        "theta": rng.uniform(-np.deg2rad(2.0), np.deg2rad(2.0)),
        "alpha": rng.uniform(-np.deg2rad(3.0), np.deg2rad(3.0)),
    }
    candidates = [
        row for row in candidate_map
        if np.isclose(row["task_approach_speed"], speed)
    ]
    references = _candidate_reference_cache(
        candidates, normal_world, tangent_world
    )
    rows, selected = _run_rollout_trial(
        speed, 0, perturbation_row, candidates, references, scorer
    )
    if len(rows) != 90 or not np.isfinite(selected["retention_score"]):
        raise RuntimeError("Smoke selection failed")
    command = _candidate_command(selected)
    reference = _build_full_reference(
        "HT-Retention", speed, command, normal_world, tangent_world
    )
    result = run_reference_phase2(
        reference,
        perturbation=perturbation_from_row(perturbation_row),
        case_id="phase3_final_engineering_smoke",
        entry_basis_payload=ENTRY_BASIS_PAYLOAD,
    )["features"]
    print(
        "Engineering smoke PASS: "
        f"selected dz={1000.0 * command.dp_z:+.0f} mm, "
        f"pitch={command.pitch_deg:+.0f}, yaw={command.yaw_deg:+.0f}, "
        f"score={selected['retention_score']:.3f}, "
        f"outcome={result['event_outcome']}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Freeze or run the independent Phase-3 final dataset"
    )
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--verify", action="store_true")
    action.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        manifest = freeze_protocol()
        print(
            f"Frozen {PROTOCOL_ID}: {manifest['protocol_sha256']}\n"
            f"Manifest: {MANIFEST_PATH}",
            flush=True,
        )
    elif args.verify:
        manifest = load_and_verify_manifest()
        print(f"Protocol verified: {manifest['protocol_sha256']}")
    elif args.smoke:
        smoke_test()
    else:
        run_final()


ENTRY_BASIS_PAYLOAD = None


if __name__ == "__main__":
    main()
