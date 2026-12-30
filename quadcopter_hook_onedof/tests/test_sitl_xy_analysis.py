import unittest
import numpy as np

from quadcopter_hook_onedof.sitl.xy_tracking_analysis import (
    project, integrate_native, consistency, quaternion_observables, GRAVITY, R_EARTH)


class XYAnalysisTests(unittest.TestCase):
    def test_geographic_origins_preserve_true_initial_error(self):
        ne=project([47.397742],[8.545594],47.397742,8.5455939)[0]
        self.assertAlmostEqual(ne[0],0,places=7)
        self.assertAlmostEqual(ne[1],.0075268399,places=8)
        true_enu=np.array([0,.05,1])+[ne[1],ne[0],.083465576]
        self.assertAlmostEqual(true_enu[1],.05)
        self.assertAlmostEqual(true_enu[2],1.083465576)

    def test_projection_north_scale(self):
        ne=project([.000001],[0],0,0)[0]
        self.assertAlmostEqual(ne[0],R_EARTH*np.deg2rad(.000001),places=8)
        self.assertAlmostEqual(ne[1],0)

    def test_native_integral_exact_subinterval_no_resampling_bias(self):
        t=np.array([0,.1,.4,1.]);v=np.c_[2*t+1,-t,np.zeros(4)]
        np.testing.assert_allclose(integrate_native(t,v,.05,.8),[1.3875,-.31875,0],atol=1e-12)
        with self.assertRaises(ValueError):integrate_native(t,v,-.1,.8)

    def test_constant_velocity_and_independent_position_correction(self):
        t=np.linspace(0,4,17);v=np.tile([.1,-.05,0],(17,1))
        p=t[:,None]*[.1,.03,0]+[2,3,4]
        r=consistency(t,p,t,v,0,4)
        np.testing.assert_allclose(r['residual'],[0,.32,0],atol=1e-12)

    def test_bias_decomposition_without_erasing_initial_bias(self):
        t=np.linspace(0,4,41);true_v=np.tile([.1,.02,0],(41,1));true_p=t[:,None]*[.1,.02,0]
        bias0=np.array([.03,-.02,.01]);bias_rate=np.array([.01,-.01,0]);vel_bias=np.array([-.01,-.08,0])
        ep=true_p+bias0+t[:,None]*bias_rate;ev=true_v+vel_bias
        r=np.asarray(consistency(t,ep,t,ev,0,4)['residual'])
        np.testing.assert_allclose(r,4*bias_rate-4*vel_bias,atol=1e-12)
        np.testing.assert_allclose(ep[0]-true_p[0],bias0)

    def test_quaternion_tilt_y_and_sign_in_ned_enu(self):
        a=np.deg2rad(.8)/2;c=np.cos(a)/np.sqrt(2);s=np.sin(a)/np.sqrt(2)
        angles,tilt=quaternion_observables(np.array([[c,s,s,c]]))
        np.testing.assert_allclose(angles,[[.8,0,90]],atol=1e-10)
        np.testing.assert_allclose(tilt,[[0,-GRAVITY*np.tan(2*a),0]],atol=1e-12)


if __name__=='__main__':unittest.main()
