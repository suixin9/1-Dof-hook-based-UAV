"""Analytic and data-integrity checks for the read-only feasibility analyzer."""

import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from quadcopter_hook_onedof.analysis.trajectory_feasibility import (
    DEFAULT_CONFIG, DEFAULT_INPUT, analyze_files, boundary_analysis,
    check_integrity, constraints_report, derivative, json_safe, load_csv,
    phase_derivative, validate_config,
)


class TrajectoryFeasibilityTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads(DEFAULT_CONFIG.read_text())
        self.metadata = json.loads((DEFAULT_INPUT / "hook_tip_reference.metadata.json").read_text())
        self.columns, _ = load_csv(DEFAULT_INPUT / "hook_tip_reference.csv")

    def integrity(self, columns, metadata=None):
        meta = copy.deepcopy(metadata or self.metadata)
        meta["files"] = {}
        info = {"errors": [], "columns": list(columns), "path": "/tmp/test_reference.csv", "sha256": "test"}
        return check_integrity(columns, info, meta, "full", self.config["analysis"])

    def test_nonuniform_second_order_derivatives_include_file_edges(self):
        t = np.array([0.0, 0.03, 0.09, 0.12, 0.2, 0.31])
        p = np.column_stack([t ** 2, 3 * t, np.ones(len(t))])
        expected = np.column_stack([2 * t, np.full(len(t), 3), np.zeros(len(t))])
        np.testing.assert_allclose(derivative(p, t), expected, atol=1e-13)
        np.testing.assert_allclose(derivative(expected, t), np.tile([2, 0, 0], (len(t), 1)), atol=1e-13)

    def test_phase_derivatives_do_not_bridge_position_jump(self):
        t = np.arange(12) * 0.1
        values = np.column_stack([t, t * 0, t * 0])
        values[6:, 0] += 5
        phase = np.r_[np.zeros(6), np.ones(6)]
        global_result = derivative(values, t)
        local_result = phase_derivative(values, t, phase)
        self.assertGreater(global_result[6, 0], 20)
        np.testing.assert_allclose(local_result[:, 0], 1, atol=1e-13)
        short = phase_derivative(values[:7], t[:7], phase[:7])
        self.assertTrue(np.all(np.isnan(short[-1])))

    def test_integrity_detects_time_phase_capture_and_metadata_corruption(self):
        self.assertEqual(self.integrity(self.columns)["status"], "pass")
        for column, index, value in (("t", 5, self.columns["t"][4]), ("t", 5, 0.051),
                                      ("phase_id", 100, 0), ("is_planned_capture", 0, 1),
                                      ("t_contact", 0, 3.8), ("x", 367, 8.0)):
            corrupted = {k: v.copy() for k, v in self.columns.items()}
            corrupted[column][index] = value
            self.assertEqual(self.integrity(corrupted)["status"], "fail", column)
        meta = copy.deepcopy(self.metadata)
        meta["sampling"]["phases"][1]["start_row"] += 1
        self.assertEqual(self.integrity(self.columns, meta)["status"], "fail")
        meta = copy.deepcopy(self.metadata)
        meta["sampling"]["dt_s"] = float("nan")
        self.assertEqual(self.integrity(self.columns, meta)["status"], "fail")

    def test_missing_values_malformed_rows_and_duplicate_headers_are_reported(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bad.csv"
            path.write_text("t,x,x\n0,1,2\n0.01,,NaN\n0.02,1\n")
            _, info = load_csv(path)
            self.assertIn("duplicate column names", info["errors"])
            self.assertIn("malformed row lengths", info["errors"])
            self.assertGreaterEqual(len(info["invalid_cells"]), 3)
            self.assertTrue(any("missing required columns" in e for e in info["errors"]))

    def test_clock_quantization_is_separated_from_segment_velocity_jump(self):
        # The first segment ends at nominal 0.65 s but next CSV row is 0.7 s.
        # Nominal position is continuous; velocity changes from 1 to 2 m/s.
        t = np.arange(14) * 0.1
        x = np.r_[t[:7], 0.65 + 2 * (t[7:] - 0.7)]
        columns = {"t": t, "phase_id": np.r_[np.zeros(7), np.ones(7)]}
        for name, values in (("x", x), ("y", t * 0), ("z", t * 0),
                             ("vx", np.r_[np.ones(7), np.ones(7) * 2]),
                             ("vy", t * 0), ("vz", t * 0), ("ax", t * 0), ("ay", t * 0), ("az", t * 0)):
            columns[name] = values
        meta = {"sampling": {"dt_s": 0.1, "phases": [
            {"phase_id": 0, "name": "left", "start_row": 0, "row_count": 7, "start_nominal_s": 0},
            {"phase_id": 1, "name": "right", "start_row": 7, "row_count": 7,
             "start_nominal_s": 0.65, "start_csv_s": 0.7}]}}
        boundary = boundary_analysis(columns, meta, self.config["analysis"])[0]
        physical = boundary["one_sided_estimates"]["nominal_phase_clock"]["jump_norm_pva"]
        execution = boundary["one_sided_estimates"]["csv_clock"]["jump_norm_pva"]
        self.assertLess(physical[0], 1e-12)
        self.assertAlmostEqual(physical[1], 1)
        self.assertAlmostEqual(execution[0], 0.05)
        self.assertIn("estimated_velocity_segment_connection_jump", boundary["classification"])
        self.assertIn("segment_clock_quantization", boundary["classification"])

    def test_actual_data_context_distinguishes_truncation_from_inconsistency(self):
        report, _, _, _ = analyze_files(DEFAULT_INPUT / "hook_tip_reference.csv",
            DEFAULT_INPUT / "hook_tip_precontact_reference.csv", DEFAULT_INPUT / "hook_tip_reference.metadata.json", self.config)
        full, pre = report["trajectories"]["full"], report["trajectories"]["precontact"]
        self.assertTrue(report["precontact_prefix_check"]["identical_prefix"])
        self.assertTrue(full["contact_window"]["covers_at_least_0_2s_each_side"])
        self.assertFalse(pre["contact_window"]["covers_at_least_0_2s_each_side"])
        for key in ("velocity_from_position", "acceleration_from_velocity"):
            self.assertEqual(full["derivative_consistency"][key]["global_csv_clock"]["status"], "pass")
            self.assertEqual(pre["derivative_consistency"][key]["global_csv_clock"]["status"], "fail")
            self.assertEqual(pre["paired_full_context_derivative_consistency"][key]["status"], "pass")
        self.assertEqual(pre["phase_boundaries"][-1]["classification"], ["insufficient_right_or_left_samples"])
        self.assertEqual([p["t_s"] for p in report["conclusion"]["priority_repairs"]], [4.82, 3.67, 1.0])
        self.assertFalse(report["conclusion"]["direct_px4_sitl_ready"])

    def test_unknown_hardware_is_not_assumed_and_known_violations_fail(self):
        a = np.column_stack([self.columns[n] for n in ("ax", "ay", "az")])
        jerk = derivative(a, self.columns["t"])
        result = constraints_report(self.columns, jerk, self.config)
        self.assertEqual(result["status"], "pending_measurement")
        self.assertIsNone(result["ideal_unloaded_point_mass"]["thrust_peak_n"])
        self.assertTrue(all(c["status"] == "pending_measurement" for c in result["checks"]))
        self.config["vehicle_limits"]["acceleration_norm_mps2"] = 5
        result = constraints_report(self.columns, jerk, self.config)
        self.assertEqual(result["status"], "fail")
        check = next(c for c in result["checks"] if c["name"] == "acceleration_norm_mps2")
        self.assertIn(482, check["violation_rows"])

    def test_supplied_model_and_limits_support_pass_and_phase_mass_override(self):
        self.config["model"]["total_mass_kg"] = 0.7  # Synthetic test parameter, not a real vehicle claim.
        self.config["vehicle_limits"].update(speed_norm_mps=3, speed_axis_mps=[3, 3, 3],
            acceleration_norm_mps2=50, acceleration_axis_mps2=[50, 50, 50], jerk_norm_mps3=5000,
            tilt_deg=85, thrust_min_n=0.1, thrust_max_n=40)
        self.config["space"] = {"min_xyz_m": [-5, -5, 0], "max_xyz_m": [20, 5, 3], "clearance_margin_m": 0}
        a = np.column_stack([self.columns[n] for n in ("ax", "ay", "az")])
        jerk = derivative(a, self.columns["t"])
        result = constraints_report(self.columns, jerk, self.config)
        self.assertEqual(result["status"], "pass_necessary_point_mass_checks")
        self.assertAlmostEqual(result["ideal_unloaded_point_mass"]["thrust_peak_n"],
                               0.7 * result["ideal_unloaded_point_mass"]["specific_thrust_peak_mps2"])
        self.config["model"]["mass_by_phase_kg"] = {"3": 1.4}
        self.assertEqual(constraints_report(self.columns, jerk, self.config)["status"], "fail")

    def test_configuration_and_json_are_explicit_about_unknowns(self):
        config = copy.deepcopy(self.config)
        config["analysis"]["contact_half_window_s"] = 0.19
        with self.assertRaises(ValueError):
            validate_config(config)
        config = copy.deepcopy(self.config)
        config["space"]["min_xyz_m"][0] = 10
        config["space"]["max_xyz_m"][0] = 1
        with self.assertRaises(ValueError):
            validate_config(config)
        cleaned = json_safe({"missing": np.nan, "array": np.array([np.inf, 1.0]), "flag": np.bool_(True)})
        self.assertEqual(json.loads(json.dumps(cleaned, allow_nan=False)),
                         {"missing": None, "array": [None, 1.0], "flag": True})


if __name__ == "__main__":
    unittest.main()
