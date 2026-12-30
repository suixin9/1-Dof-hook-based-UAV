"""Analytic, legacy-regression and target-preservation tests for C5 planning."""

import copy
import json
import unittest

import numpy as np

from quadcopter_hook_onedof.analysis.compare_hook_tip_continuity import (
    DEFAULT_CONFIG, legacy_boundary_audit, revision_table,
)
from quadcopter_hook_onedof.planning.export_hook_tip_reference import build_reference
from quadcopter_hook_onedof.planning.hook_tip_continuous import (
    HermiteSegment, construct_continuous_hook_tip_reference, construct_hook_tip_reference,
    make_segments, reconstruct_analytic, sample_segments,
)
from quadcopter_hook_onedof.planning.hook_tip_flatness import (
    _cubic_segment, _quintic_segment, construct_cable_equivalent_hook_tip_reference,
)


class ContinuousHookTipTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads(DEFAULT_CONFIG.read_text())
        self.p = self.config["planner"]

    def test_bernstein_hermite_matches_legacy_quintic_and_cubic(self):
        rng = np.random.default_rng(17)
        for order in (1, 2):
            start, end = rng.normal(size=(2, order + 1, 3))
            segment = HermiteSegment("test", 1.3, start, end)
            times = np.arange(0, 1.305, 0.01)
            values = segment.evaluate(times)
            if order == 2:
                old = _quintic_segment(start[0], end[0], start[1], end[1], start[2], end[2], 1.3, 0.01, True)
            else:
                old = _cubic_segment(start[0], end[0], start[1], end[1], 1.3, 0.01, True)
            for i in range(3):
                np.testing.assert_allclose(values[i], old[i], atol=2e-10)

    def test_high_order_boundary_values_and_interior_derivatives(self):
        rng = np.random.default_rng(29)
        start, end = rng.normal(size=(2, 6, 3))
        segment = HermiteSegment("test", 1.7, start, end)
        np.testing.assert_array_equal(segment.evaluate([0])[:, 0], start)
        np.testing.assert_array_equal(segment.evaluate([1.7])[:, 0], end)
        t, step = 0.71, 1e-6
        center = segment.evaluate([t])[:, 0]
        finite = (segment.evaluate([t + step])[:, 0] - segment.evaluate([t - step])[:, 0]) / (2 * step)
        np.testing.assert_allclose(finite[:5], center[1:], rtol=2e-8, atol=2e-6)

    def test_analytic_reconstruction_derivatives_and_unit_vector_identities(self):
        segments, p, debug = make_segments(self.p)
        segment = segments[2]
        t, step = 0.61, 1e-6
        def evaluate(time):
            return reconstruct_analytic(segment.evaluate([time]), p["effective_length"], debug["lateral_offset_world"])
        q, cable, specific = evaluate(t)
        plus, minus = evaluate(t + step)[0], evaluate(t - step)[0]
        np.testing.assert_allclose((plus[:3, 0] - minus[:3, 0]) / (2 * step), q[1:, 0], rtol=1e-7, atol=1e-6)
        self.assertAlmostEqual(float(np.linalg.norm(cable[0, 0])), 1)
        self.assertAlmostEqual(float(np.dot(cable[0, 0], cable[1, 0])), 0, places=12)
        self.assertAlmostEqual(float(np.dot(cable[0, 0], cable[2, 0]) + np.dot(cable[1, 0], cable[1, 0])), 0, places=11)
        self.assertGreater(specific[0], 0)

    def test_capture_geometry_position_velocity_acceleration_are_preserved(self):
        old = construct_cable_equivalent_hook_tip_reference(**self.p)
        new = construct_hook_tip_reference(self.config)
        debug, old_debug = new[-1], old[-1]
        k = debug["capture_index"]
        for name in ("capture_tip_ref", "capture_velocity_ref", "capture_acceleration_ref", "payload_hook_point_ref"):
            np.testing.assert_array_equal(debug[name], old_debug[name])
        np.testing.assert_array_equal(debug["hook_pos_ref"][k], old_debug["capture_tip_ref"])
        np.testing.assert_array_equal(debug["hook_vel_ref"][k], [1.5, 0, 0])
        np.testing.assert_array_equal(debug["hook_acc_ref"][k], [0, 0, 0])
        np.testing.assert_array_equal(new[1][k], [1.5, 0, 0])
        np.testing.assert_array_equal(new[2][k], [0, 0, 0])
        self.assertEqual(debug["capture_time_s"], 3.67)
        self.assertLess(np.max(np.linalg.norm(new[2][:k + 1], axis=1)), 2)

    def test_analytic_stage_boundaries_and_near_boundary_limits(self):
        new = construct_hook_tip_reference(self.config)
        for boundary in new[-1]["boundary_states"]:
            np.testing.assert_array_equal(boundary["jump_norm_hook_0_to_5"], np.zeros(6))
            np.testing.assert_array_equal(boundary["jump_norm_quad_0_to_3"], np.zeros(4))
        segments, p, debug = make_segments(self.p)
        sample_segments(segments, p["dt"], "grid_aligned")
        for left, right in zip(segments[:-1], segments[1:]):
            ql = reconstruct_analytic(left.evaluate([left.duration - 1e-8]), p["effective_length"], debug["lateral_offset_world"])[0]
            qr = reconstruct_analytic(right.evaluate([1e-8]), p["effective_length"], debug["lateral_offset_world"])[0]
            np.testing.assert_allclose(ql, qr, atol=2e-4)

    def test_success_and_failure_have_identical_precontact_references(self):
        success = construct_continuous_hook_tip_reference(self.p, post_capture_branch="success")
        failure = construct_continuous_hook_tip_reference(self.p, post_capture_branch="failure")
        k = success[-1]["capture_index"]
        for i in range(4):
            np.testing.assert_array_equal(success[i][:k + 1], failure[i][:k + 1])
        np.testing.assert_array_equal(success[-1]["hook_derivatives_ref"][:, :k + 1], failure[-1]["hook_derivatives_ref"][:, :k + 1])
        for i in (1, 2):
            np.testing.assert_array_equal(failure[i][-1], [0, 0, 0])
        self.assertAlmostEqual(failure[0][-1, 2], failure[0][k, 2])
        self.assertTrue(all(m == "geom" for m in failure[4]))

    def test_sampling_clock_modes_preserve_exact_boundaries_without_duplicates(self):
        for dt in (0.01, 0.02, 0.013):
            p = dict(self.p, dt=dt)
            for timing in ("grid_aligned", "exact_boundaries"):
                output = construct_continuous_hook_tip_reference(p, timing_mode=timing)
                debug = output[-1]
                t = debug["t_ref"]
                self.assertTrue(np.all(np.diff(t) > 0))
                self.assertEqual(t[-1], debug["phase_knots_s"][-1])
                for knot in debug["phase_knots_s"]:
                    self.assertEqual(np.count_nonzero(t == knot), 1)
                if timing == "grid_aligned":
                    np.testing.assert_allclose(np.diff(t), dt, atol=1e-14)
                    changes = np.asarray(output[-2]) - debug["legacy_nominal_durations_s"]
                    self.assertTrue(np.all(changes >= -1e-12))
                    self.assertTrue(np.all(changes < dt + 1e-12))
                else:
                    np.testing.assert_array_equal(output[-2], debug["legacy_nominal_durations_s"])
                np.testing.assert_allclose(debug["hook_vel_ref"][debug["capture_index"]], [1.5, 0, 0], atol=0)

    def test_legacy_switch_and_exact_polynomial_boundary_audit(self):
        config = dict(self.config, variant="legacy")
        selected = construct_hook_tip_reference(config)
        original = construct_cable_equivalent_hook_tip_reference(**self.p)
        for i in range(4):
            np.testing.assert_array_equal(selected[i], original[i])
        self.assertEqual(selected[4:6], original[4:6])
        audit = legacy_boundary_audit(self.p)
        for boundary in audit:
            np.testing.assert_allclose(boundary["jump_norm_hook_0_to_5"][:3], 0, atol=0)
            self.assertEqual(boundary["jump_norm_cable_0_to_3"][0], 0)
            self.assertGreater(boundary["jump_norm_quad_0_to_3"][1], 0.06)

    def test_hold_phase_and_frame_export_keep_capture_targets(self):
        config = copy.deepcopy(self.config)
        config["planner"]["capture_hold_duration"] = 0.2
        config["frame"] = {"enu_yaw_deg": 90, "enu_offset_m": [1, 2, 3]}
        old_data, old_meta = build_reference({"planner": config["planner"], "frame": config["frame"]})
        output = construct_hook_tip_reference(config)
        data, meta = revision_table(output, config, old_meta)
        k = meta["planned_capture"]["row"]
        np.testing.assert_allclose(data[k, 11:20], old_data[old_meta["planned_capture"]["row"], 11:20], atol=1e-13)
        self.assertEqual(meta["sampling"]["phases"][2]["name"], "hook_tip_lock_hold")
        self.assertEqual(len(meta["columns"]), data.shape[1])

    def test_rejects_singular_and_incompatible_inputs(self):
        bad = np.zeros((6, 1, 3)); bad[2, 0, 2] = -9.81
        with self.assertRaises(ValueError):
            reconstruct_analytic(bad, 0.509)
        for mode in ("position", "position_velocity"):
            with self.assertRaises(ValueError):
                construct_continuous_hook_tip_reference(dict(self.p, terminal_mode=mode))
        with self.assertRaises(ValueError):
            construct_continuous_hook_tip_reference(self.p, timing_mode="unknown")
        with self.assertRaises(ValueError):
            construct_continuous_hook_tip_reference(dict(self.p, capture_hold_duration=0.1), post_capture_branch="failure")


if __name__ == "__main__":
    unittest.main()
