from collections import Counter

import numpy as np

from quadcopter_hook_onedof.tests.analyze_phase3_final_evaluation import (
    _capture_rates,
    _paired_transitions,
)
from quadcopter_hook_onedof.tests.phase3_final_protocol import (
    APPROACH_SPEEDS,
    METHOD_ORDER,
    TRIALS_PER_SPEED,
    generate_perturbation_rows,
)


def test_common_policy_keeps_com_hook_reference_aligned():
    from quadcopter_hook_onedof.planning.post_capture_policy import (
        apply_common_post_capture_policy,
    )
    from quadcopter_hook_onedof.tests.test_hook_tip_flatness_phase1 import (
        DT,
        _build_phase1_references,
    )

    reference = _build_phase1_references(target_speed=1.25)[1]
    common = apply_common_post_capture_policy(reference, dt=DT)
    assert len(common["hook_pos_ref"]) == len(common["pos_ref"])
    splice_index = common["common_post_policy"]["splice_index"]
    np.testing.assert_allclose(
        common["hook_pos_ref"][:splice_index],
        reference["hook_pos_ref"][:splice_index],
        atol=0.0,
        rtol=0.0,
    )


def test_final_perturbations_are_deterministic_unique_and_in_bounds():
    first = generate_perturbation_rows()
    second = generate_perturbation_rows()
    assert first == second
    assert len(first) == len(APPROACH_SPEEDS) * TRIALS_PER_SPEED
    assert len({row["trial_seed"] for row in first}) == len(first)
    assert Counter(row["task_approach_speed"] for row in first) == {
        speed: TRIALS_PER_SPEED for speed in APPROACH_SPEEDS
    }
    for row in first:
        assert all(
            -0.01 <= row[key] <= 0.01
            for key in ("drone_pos_x", "drone_pos_y", "drone_pos_z")
        )
        assert all(
            -0.03 <= row[key] <= 0.03
            for key in ("drone_vel_x", "drone_vel_y", "drone_vel_z")
        )
        assert -np.deg2rad(2.0) <= row["theta"] <= np.deg2rad(2.0)
        assert -np.deg2rad(3.0) <= row["alpha"] <= np.deg2rad(3.0)


def test_paired_transition_direction_and_wilson_tables():
    rows = []
    for speed in APPROACH_SPEEDS:
        for repeat_index in range(TRIALS_PER_SPEED):
            offset_success = repeat_index >= 10
            retention_success = repeat_index >= 5
            outcomes = {
                "COM+Offset": "E",
                "HT-Point": "S" if repeat_index >= 20 else "E",
                "HT-Offset": "S" if offset_success else "E",
                "HT-Retention": "S" if retention_success else "E",
            }
            for method in METHOD_ORDER:
                rows.append({
                    "task_approach_speed": str(speed),
                    "repeat_index": str(repeat_index),
                    "method": method,
                    "event_outcome": outcomes[method],
                })
    rates = _capture_rates(rows)
    pooled_retention = next(
        row for row in rates
        if row["speed"] == "pooled" and row["method"] == "HT-Retention"
    )
    assert pooled_retention["sustained_S"] == 105
    assert 0.0 <= pooled_retention["wilson_low"] < 0.875
    assert 0.875 < pooled_retention["wilson_high"] <= 1.0

    paired = _paired_transitions(rows)
    focus = next(
        row for row in paired
        if row["speed"] == "pooled"
        and row["method_a"] == "HT-Offset"
        and row["method_b"] == "HT-Retention"
    )
    assert focus["n01_a_fail_b_success"] == 15
    assert focus["n10_a_success_b_fail"] == 0
    assert np.isclose(focus["success_rate_difference_b_minus_a"], 0.125)
