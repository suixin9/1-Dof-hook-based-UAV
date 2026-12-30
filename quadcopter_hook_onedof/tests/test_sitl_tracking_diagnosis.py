import unittest
import numpy as np
from quadcopter_hook_onedof.sitl.initialization import InitialSteadyGate
from quadcopter_hook_onedof.sitl.diagnose_tracking import nearest_matches, enu
from quadcopter_hook_onedof.sitl.setpoint_policy import position_target_policy


class TrackingDiagnosisTests(unittest.TestCase):
    def test_feedforward_masks_and_initialization_isolation(self):
        mask,a=position_target_policy('none',2,[1,2,3]);self.assertEqual(mask,2496);np.testing.assert_equal(a,[0,0,0])
        mask,a=position_target_policy('horizontal',-1,[1,2,3]);self.assertEqual(mask,2496);np.testing.assert_equal(a,[0,0,0])
        mask,a=position_target_policy('horizontal',2,[1,2,3]);self.assertEqual(mask,2304);np.testing.assert_equal(a,[1,2,0])
        self.assertEqual(mask&512,0) # acceleration, never force mode
        self.assertEqual(mask&63,0) # position and velocity all enabled
        self.assertEqual(mask&256,256) # vertical AF remains ignored
        with self.assertRaises(ValueError):position_target_policy('all',0,[1,2,3])

    def test_hold_requires_fresh_both_streams(self):
        g=InitialSteadyGate(.04,.05,2)
        self.assertFalse(g.update(0,[0,0,0],[0,0,0],0,0))
        self.assertFalse(g.update(2,[0,0,0],[0,0,0],0,0))
        for i in range(1,22):
            ready=g.update(i*.1,[0,0,.02],[.01,0,0],i*.1,i*.1)
        self.assertTrue(ready)

    def test_excursion_restarts_sustained_window(self):
        g=InitialSteadyGate(.04,.05,.2)
        g.update(0,[0,0,0],[0,0,0],0,0)
        self.assertFalse(g.update(.1,[0,0,.05],[0,0,0],.1,.1))
        self.assertFalse(g.update(.2,[0,0,0],[0,0,0],.2,.2))
        self.assertFalse(g.update(.3,[0,0,0],[0,0,0],.3,.3))
        self.assertTrue(g.update(.41,[0,0,0],[0,0,0],.41,.41))

    def test_gap_and_timestamp_rollback_restart(self):
        g=InitialSteadyGate(.04,.05,.2)
        g.update(0,[0,0,0],[0,0,0],3,3)
        self.assertFalse(g.update(.6,[0,0,0],[0,0,0],3.6,3.6))
        self.assertFalse(g.update(.7,[0,0,0],[0,0,0],2,2))
        self.assertFalse(g.update(.8,[0,0,0],[0,0,0],2.1,2.1))
        self.assertTrue(g.update(.91,[0,0,0],[0,0,0],2.21,2.21))

    def test_nonfinite_and_invalid_parameters_rejected(self):
        g=InitialSteadyGate(.04,.05,2)
        self.assertFalse(g.update(0,[np.nan,0,0],[0,0,0],0,0))
        with self.assertRaises(ValueError):InitialSteadyGate(.04,.05,float('nan'))

    def test_clock_identity_matching_excludes_static_ambiguity(self):
        target=np.array([[0,0],[0,0],[1,2],[2,4]])
        result=nearest_matches(np.array([[0,0],[1,2]]),target,np.array([1,2]),np.array([10,11,12,13]))
        np.testing.assert_allclose(result,[[2,12,0]])

    def test_ned_enu_transform(self):
        d=dict(x=np.array([1.]),y=np.array([2.]),z=np.array([-3.]),vx=np.array([4.]),vy=np.array([5.]),vz=np.array([-6.]))
        np.testing.assert_equal(enu(d),[[2,1,3]])
        np.testing.assert_equal(enu(d,'v'),[[5,4,6]])


if __name__=='__main__':unittest.main()
