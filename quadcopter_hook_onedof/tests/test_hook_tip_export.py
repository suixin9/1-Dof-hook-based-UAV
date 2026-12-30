"""Offline export checks; no simulator, ROS, optimizer or plotting required."""

import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from quadcopter_hook_onedof.planning.export_hook_tip_reference import (
    COLUMNS, DEFAULT_CONFIG, build_reference, export_reference,
)
from quadcopter_hook_onedof.planning.hook_tip_flatness import (
    construct_cable_equivalent_hook_tip_reference,
)


class HookTipExportTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads(DEFAULT_CONFIG.read_text())

    def test_preserves_original_quad_and_hook_references(self):
        data, metadata = build_reference(self.config)
        pos, vel, acc, yaw, modes, durations, debug = (
            construct_cable_equivalent_hook_tip_reference(**self.config["planner"])
        )
        np.testing.assert_array_equal(data[:, 1:4], pos)
        np.testing.assert_array_equal(data[:, 4:7], vel)
        np.testing.assert_array_equal(data[:, 7:10], acc)
        np.testing.assert_array_equal(data[:, 10], yaw)
        np.testing.assert_array_equal(data[:, 11:14], debug["hook_pos_ref"])
        np.testing.assert_array_equal(data[:, 14:17], debug["hook_vel_ref"])
        np.testing.assert_array_equal(data[:, 17:20], debug["hook_acc_ref"])
        index = next(i for i, mode in enumerate(modes) if mode.startswith("geom_load"))
        self.assertEqual(metadata["planned_capture"]["row"], index)
        self.assertAlmostEqual(metadata["planned_capture"]["t_nominal_s"], sum(durations[:2]))
        self.assertGreater(metadata["diagnostics"]["full"]["max_acceleration_mps2"], 30)

    def test_enu_rotation_and_translation_apply_to_all_vectors(self):
        original, _ = build_reference(self.config)
        self.config["frame"] = {"enu_yaw_deg": 90, "enu_offset_m": [10, -4, 2]}
        rotated, meta = build_reference(self.config)
        # A quarter turn maps x to y and y to -x. Translation affects positions only.
        for start in (1, 4, 7, 11, 14, 17, 20):
            expected = original[:, start:start + 3][:, [1, 0, 2]].copy()
            expected[:, 0] *= -1
            if start in (1, 11):
                expected += [10, -4, 2]
            np.testing.assert_allclose(rotated[:, start:start + 3], expected, atol=1e-13)
        np.testing.assert_allclose(rotated[:, 10], np.pi / 2)
        point = meta["planned_capture"]["payload_hook_point_enu_m"]
        np.testing.assert_allclose(point, [10, -4.011, 2.159])

    def test_nondivisible_sampling_and_hold_phase_capture(self):
        for dt in (0.01, 0.02, 0.013):
            config = copy.deepcopy(self.config)
            config["planner"].update(dt=dt, capture_hold_duration=0.137)
            data, meta = build_reference(config)
            capture = meta["planned_capture"]
            self.assertEqual(capture["row"], len(np.arange(0, 1, dt)) + len(np.arange(0, 4 / 1.5, dt)))
            self.assertAlmostEqual(capture["t_csv_s"], capture["row"] * dt)
            self.assertEqual(meta["sampling"]["phases"][2]["name"], "hook_tip_lock_hold")
            self.assertEqual(int(np.sum(data[:, -1])), 1)
            self.assertEqual(data[capture["row"], -1], 1)
            np.testing.assert_allclose(data[:, -2], capture["t_csv_s"])
            np.testing.assert_allclose(np.diff(data[:, 0]), dt, atol=1e-14)

    def test_csv_roundtrip_and_precontact_cut(self):
        data, metadata = build_reference(self.config)
        with tempfile.TemporaryDirectory() as folder:
            path = export_reference(data, metadata, folder)
            saved = json.loads(path.read_text())
            full = Path(folder) / "hook_tip_reference.csv"
            self.assertEqual(full.read_text().splitlines()[0], ",".join(COLUMNS))
            np.testing.assert_array_equal(np.loadtxt(str(full), delimiter=",", skiprows=1), data)
            pre = np.loadtxt(str(Path(folder) / "hook_tip_precontact_reference.csv"), delimiter=",", skiprows=1)
            index = saved["planned_capture"]["row"]
            np.testing.assert_array_equal(pre, data[:index + 1])
            self.assertEqual(pre[-1, 0], saved["planned_capture"]["t_csv_s"])
            self.assertEqual(saved["files"][full.name]["sha256"], hashlib.sha256(full.read_bytes()).hexdigest())

    def test_rejects_invalid_input(self):
        for field, value in (("dt", 0), ("target_speed", -1), ("load_mass", 0),
                             ("capture_velocity", [0, 0, 1]), ("travel_axis", "z"),
                             ("init_pos_load", [0, 1]), ("capture_acceleration", [0, np.nan, 0])):
            config = copy.deepcopy(self.config)
            config["planner"][field] = value
            with self.assertRaises(ValueError):
                build_reference(config)

    def test_cli_has_no_simulation_ros_or_solver_dependency(self):
        with tempfile.TemporaryDirectory() as folder:
            code = """
import sys
for name in ('mujoco', 'glfw', 'scipy', 'mosek', 'cvxopt', 'rospy', 'matplotlib'):
    sys.modules[name] = None
from quadcopter_hook_onedof.planning.export_hook_tip_reference import main
sys.argv = ['export', '--output-dir', sys.argv[1]]
main()
"""
            completed = subprocess.run([sys.executable, "-c", code, folder],
                                       capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertTrue((Path(folder) / "hook_tip_reference.csv").is_file())


if __name__ == "__main__":
    unittest.main()
