import numpy as np

from quadcopter_hook_onedof.planning.retention_multispeed import (
    APPROACH_SPEEDS,
    SpeedPreservingCommand,
)
from quadcopter_hook_onedof.planning.retention_selector import reference_quality
from quadcopter_hook_onedof.planning.post_capture_policy import (
    _septic_segment,
    apply_common_post_capture_policy,
)


def test_reference_quality_excludes_first_loaded_sample():
    reference = {
        "hook_acc_ref": np.array([
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [100.0, 0.0, 0.0],
            [100.0, 0.0, 0.0],
        ]),
        "acc_ref": np.array([
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [100.0, 0.0, 0.0],
            [100.0, 0.0, 0.0],
        ]),
        "ctrl_type": (
            "geom",
            "geom",
            "geom_load0.100",
            "geom_load0.100",
        ),
        "flatness_debug": {"tension_ref": np.ones(4)},
    }

    quality = reference_quality(reference, dt=0.01, thrust_limit=20.0)

    assert quality["feasible"]
    assert np.isclose(quality["reference_thrust_max"], 0.605 * 9.81)
    assert quality["reference_thrust_max_full"] > 20.0
    assert np.isclose(quality["hook_jerk_cost"], 0.0)


def test_multispeed_commands_preserve_capture_speed():
    for speed in APPROACH_SPEEDS:
        command = SpeedPreservingCommand(
            approach_speed=speed,
            dp_z=0.01,
            pitch_deg=-40.0,
            yaw_deg=8.0,
        )
        assert np.isclose(np.linalg.norm(command.capture_velocity()), speed)


def test_septic_segment_matches_position_through_jerk_boundaries():
    boundaries = {
        "p0": np.array([0.0, 0.2, -0.1]),
        "p1": np.array([2.0, -0.1, 1.0]),
        "v0": np.array([1.2, 0.0, 0.1]),
        "v1": np.array([2.0, 0.0, 0.0]),
        "a0": np.array([0.1, -0.2, 0.3]),
        "a1": np.zeros(3),
        "j0": np.array([-0.4, 0.2, 0.1]),
        "j1": np.zeros(3),
    }
    position, velocity, acceleration, jerk = _septic_segment(
        **boundaries, duration=1.5, dt=0.01, include_endpoint=True
    )

    for values, start_key, end_key in (
        (position, "p0", "p1"),
        (velocity, "v0", "v1"),
        (acceleration, "a0", "a1"),
        (jerk, "j0", "j1"),
    ):
        assert np.allclose(values[0], boundaries[start_key], atol=1e-10)
        assert np.allclose(values[-1], boundaries[end_key], atol=1e-9)


def test_common_post_policy_preserves_capture_window_exactly():
    dt = 0.01
    sample_count = 500
    event_index = 100
    time = np.arange(sample_count) * dt
    position = np.column_stack((1.25 * time, np.zeros(sample_count),
                                0.7 * np.ones(sample_count)))
    velocity = np.tile(np.array([1.25, 0.0, 0.0]), (sample_count, 1))
    acceleration = np.zeros_like(position)
    reference = {
        "pos_ref": position,
        "vel_ref": velocity,
        "acc_ref": acceleration,
        "yaw_ref": np.zeros(sample_count),
        "ctrl_type": (
            ["geom"] * event_index
            + ["geom_load0.100"] * (sample_count - event_index)
        ),
        "variant": {},
    }

    common = apply_common_post_capture_policy(reference, dt=dt)
    splice_index = event_index + 70

    assert common["common_post_policy"]["splice_index"] == splice_index
    assert np.array_equal(common["pos_ref"][:splice_index],
                          position[:splice_index])
    assert np.array_equal(common["vel_ref"][:splice_index],
                          velocity[:splice_index])
    assert np.array_equal(common["acc_ref"][:splice_index],
                          acceleration[:splice_index])
    assert next(
        index for index, mode in enumerate(common["ctrl_type"])
        if "geom_load" in mode
    ) == event_index
    assert len(common["pos_ref"]) == len(common["ctrl_type"])
