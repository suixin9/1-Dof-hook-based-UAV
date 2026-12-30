"""Scientific semantics: clock alignment, future confirmation and surface gaps."""
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from quadcopter_hook_onedof.analysis.capture_diagnosis import (
    engagement_events,local_velocity,rank_correlation,threshold_rows,
)
from quadcopter_hook_onedof.analysis.replay_capture_contacts import capsule_surface_gaps


class CaptureDiagnosisTests(unittest.TestCase):
    def trace(self):
        t=np.arange(0,.501,.001)
        return dict(state_t=t,contact_present=np.ones(len(t)),lock_margin=np.where(t>=.1,.01,-.01))

    def test_engagement_has_future_confirmation_and_separate_first_contact(self):
        result=engagement_events(self.trace(),0,.05)
        self.assertAlmostEqual(result['t_eng_candidate_s'],.1)
        self.assertAlmostEqual(result['t_eng_confirmation_s'],.3)
        self.assertAlmostEqual(result['tc_detected_s'],.001)
        self.assertAlmostEqual(result['lift_delay_s'],.05)

    def test_short_joint_contact_is_censored_not_first_contact_engagement(self):
        tr=self.trace();tr['contact_present'][tr['state_t']>=.299]=0
        result=engagement_events(tr,0,.05)
        self.assertIsNone(result['t_eng_candidate_s'])
        self.assertAlmostEqual(result['t_lock_s'],.1)

    def test_true_gap_changes_candidate_and_gap_duration(self):
        tr=self.trace();tr['contact_present'][(tr['state_t']>=.15)&(tr['state_t']<.16)]=0
        result=engagement_events(tr,0,.05)
        self.assertAlmostEqual(result['t_eng_candidate_s'],.16)
        self.assertAlmostEqual(result['contact_gaps_geometry_clock'][0]['duration_s'],.01)
        self.assertAlmostEqual(result['t_recontacts_s'][0],.16)

    def test_five_ms_float_edge_is_explicit(self):
        rows=[dict(repeat=1,success=False,et_detected_s=-.0050000000003,et_geometry_s=-.0060000000003)]
        result=threshold_rows(rows)
        lookup={(r['convention'],r['subset'],r['within_5ms']):r for r in result}
        self.assertEqual(lookup['recorded_raw_strict','all_descriptive',True]['trials'],0)
        self.assertEqual(lookup['detected_1ms_resolution','all_descriptive',True]['trials'],1)
        self.assertEqual(lookup['solver_geometry_1ms_resolution','all_descriptive',True]['trials'],0)

    def test_constant_outcome_has_undefined_correlation(self):
        rows=[dict(x=i,y=True)for i in range(4)]
        self.assertIsNone(rank_correlation(rows,'x','y'))

    def test_local_velocity_uses_pre_step_rotation(self):
        trace=dict(state_t=np.arange(3),qpos=np.zeros((3,15)),relative_velocity_world_before=np.tile([1.,0.,0.],(3,1)))
        qs=Rotation.from_euler('z',[0,np.pi/2,np.pi]).as_quat()
        trace['qpos'][:,11:15]=np.roll(qs,1,axis=1)
        t,v=local_velocity(trace)
        r0=Rotation.from_euler('z',-1.57).as_matrix();r1=Rotation.from_euler('z',np.pi/2-1.57).as_matrix()
        np.testing.assert_allclose(v,[r0.T@[1,0,0],r1.T@[1,0,0]],atol=1e-12)
        np.testing.assert_array_equal(t,[1,2])

    def capsules(self,position,axes=None):
        sizes=np.array([[.005,.02,0],[.005,.02,0]])
        rotations=np.tile(np.eye(3),(2,1,1)) if axes is None else axes
        return SimpleNamespace(geom_size=sizes),SimpleNamespace(geom_xpos=np.array(position,dtype=float),geom_xmat=rotations.reshape(2,9))

    def test_parallel_capsule_surface_separation(self):
        model,data=self.capsules([[0,0,0],[.025,0,0]])
        self.assertAlmostEqual(capsule_surface_gaps(model,data,[0],[1]),.015)

    def test_capsule_interior_crossing_and_endpoint_gap(self):
        rotations=np.array([np.eye(3),Rotation.from_euler('y',np.pi/2).as_matrix()])
        model,data=self.capsules([[0,0,0],[0,0,0]],rotations)
        self.assertAlmostEqual(capsule_surface_gaps(model,data,[0],[1]),-.01)
        model,data=self.capsules([[0,0,0],[0,0,.06]])
        self.assertAlmostEqual(capsule_surface_gaps(model,data,[0],[1]),.01)


if __name__=='__main__':unittest.main()
