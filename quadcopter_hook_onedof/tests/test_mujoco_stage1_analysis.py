"""Tests of offline outcome semantics, pairing, statistics and reference isolation."""

import json
import unittest

import numpy as np

from quadcopter_hook_onedof.analysis.analyze_mujoco_stage1 import wilson, paired_outcomes
from quadcopter_hook_onedof.analysis.mujoco_stage1_validation import (
    DEFAULT_CONFIG, boolean_episodes, build_reference, capture_classification,
)


class Stage1AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(.01, 4.0001, .01)
        self.present = self.t >= 1
        self.margin = np.where(self.t >= 1.1, .01, -.01)

    def test_contact_episode_duration_uses_integration_intervals(self):
        episodes = boolean_episodes(np.array([.01, .02, .03, .04]), [True, True, False, True], .01)
        self.assertEqual([e['duration_s'] for e in episodes], [.02, .01])

    def test_high_contact_fraction_without_lock_is_not_sustained(self):
        result = capture_classification(self.t, self.present, self.margin * 0 - .01, 1, .9, .01)
        self.assertEqual(result['phase2_contact_outcome'], 'sustained_capture')
        self.assertEqual(result['outcome'], 'transient_escape')

    def test_short_breaks_and_recontact_are_explicit_not_uninterrupted(self):
        self.present[(self.t >= 1.2) & (self.t <= 1.22)] = False
        result = capture_classification(self.t, self.present, self.margin, 1, 2, .01)
        self.assertEqual(result['outcome'], 'sustained_capture')
        self.assertFalse(result['continuous_contact_entire_observation'])
        self.assertTrue(result['allows_breaks_and_recontacts'])
        self.assertEqual(result['contact_break_count_after_first'], 1)
        self.assertEqual(result['observation_start_s'], 1)  # actual, not planned 2.

    def test_no_contact_and_early_escape_remain_distinct(self):
        result = capture_classification(self.t, np.zeros(len(self.t), bool), self.margin, None, 1, .01)
        self.assertEqual(result['outcome'], 'no_contact')
        self.margin[self.t > 1.5] = -.01
        result = capture_classification(self.t, self.present, self.margin, 1, 1, .01)
        self.assertEqual(result['outcome'], 'transient_escape')

    def test_wilson_interval_is_valid_for_extreme_rates(self):
        zero = wilson(0, 15); full = wilson(15, 15)
        self.assertAlmostEqual(zero[1], .20388330103584862)
        self.assertEqual(zero[0], 0)
        self.assertAlmostEqual(full[0], 1 - zero[1])
        self.assertAlmostEqual(full[1], 1)
        self.assertEqual(wilson(0, 0), [None, None])

    def test_pairing_is_by_pair_id_not_array_order(self):
        rows = []
        metrics = ['first_contact_delay_s', 'relative_velocity_normal_mps', 'relative_velocity_tangent_mps', 'pre_alpha', 'pre_dalpha', 'pre_quad_pitch_rad',
            'first_step_dalpha_change_radps', 'immediate_contact_impulse_vector_norm_ns', 'post_contact_contact_force_peak_n', 'immediate_alpha_peak_rad',
            'early_lift_alpha_peak_rad', 'late_lift_alpha_peak_rad', 'post_contact_alpha_peak_rad', 'post_contact_alpha_peak_time_after_contact_s',
            'position_rms_norm_m', 'thrust_peak_n', 'saturation_pitch_fraction']
        for pair, sa, sb in [('a', True, False), ('b', False, True), ('c', True, True), ('d', False, False)]:
            for method, success in [('legacy', sa), ('c5_continuous', sb)]:
                row = dict.fromkeys(metrics, 0)
                row.update(pair_id=pair, method=method, target_speed_mps=1.5, repeat=0,
                           outcome='sustained_capture' if success else 'transient_escape')
                rows.append(row)
        counts, paired = paired_outcomes(rows[::-1])
        self.assertEqual(set(counts.values()), {1})
        self.assertEqual(len(paired), 4)

    def test_diagnostic_is_copy_only_and_preserves_control_reference_prefix(self):
        config = json.loads(DEFAULT_CONFIG.read_text())
        original = json.dumps(config, sort_keys=True)
        c5 = build_reference(config, 1.5, 'c5_continuous')
        diagnostic = build_reference(config, 1.5, 'c5_late_lift_ablation')
        splice = diagnostic['common_post_policy']['splice_index']
        for key in ('pos_ref', 'vel_ref', 'acc_ref'):
            np.testing.assert_array_equal(c5[key][:splice], diagnostic[key][:splice])
        self.assertEqual(original, json.dumps(config, sort_keys=True))
        self.assertGreater(splice, next(i for i, mode in enumerate(c5['ctrl_type']) if 'geom_load' in mode))


if __name__ == '__main__':
    unittest.main()
