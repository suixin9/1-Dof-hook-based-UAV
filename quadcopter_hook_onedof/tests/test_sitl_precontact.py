"""ROS-independent trajectory, braking and SITL health/identity regression."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as N
import unittest

import numpy as np

from quadcopter_hook_onedof.sitl.reference import PrecontactReference,DEFAULT_CONFIG,Segment
from quadcopter_hook_onedof.sitl.guard import health_error,verify_sitl,SafetyError
from quadcopter_hook_onedof.analysis.margin_c5_pilot import historical_label
from quadcopter_hook_onedof.sitl.analyze_tracking import interpolate_samples,metric


class SITLPrecontactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.ref=PrecontactReference()

    def test_virtual_contact_preserves_speed_and_no_loaded_lift(self):
        ref=self.ref;x=ref.evaluate(ref.contact)
        np.testing.assert_allclose(x['velocity'],[1.5,0,0],atol=1e-10)
        self.assertEqual(len(ref.t),368)
        self.assertAlmostEqual(x['position'][2],1.138)
        self.assertAlmostEqual(ref.evaluate(ref.duration)['position'][2],1.138)

    def test_virtual_marker_configuration_does_not_change_flight_or_braking(self):
        cfg=json.loads(DEFAULT_CONFIG.read_text());cfg['virtual_contact_time_s']=3.235
        cfg['virtual_contact_position_enu_m']=[1.23,.1,1.1]
        custom=PrecontactReference(config=cfg)
        self.assertEqual(custom.validation['virtual_contact_time_s'],3.235)
        self.assertEqual(custom.validation['virtual_contact_position_enu'],[1.23,.1,1.1])
        self.assertEqual(custom.brake_start,self.ref.brake_start)
        for t in(0.,1.533,3.235,3.67,4.455,6.):
            for key in('position','velocity','acceleration'):
                np.testing.assert_array_equal(custom.evaluate(t)[key],self.ref.evaluate(t)[key])

    def test_interpolated_velocity_is_position_derivative(self):
        for t in(.534,1.647,3.655,3.714,4.279):
            eps=1e-5;p1=self.ref.evaluate(t+eps)['position'];p0=self.ref.evaluate(t-eps)['position']
            np.testing.assert_allclose((p1-p0)/(2*eps),self.ref.evaluate(t)['velocity'],atol=2e-7)

    def test_braking_is_forward_and_c3_at_both_junctions(self):
        for t in np.linspace(self.ref.brake_start,self.ref.duration,101):
            self.assertGreaterEqual(self.ref.evaluate(t)['velocity'][0],-1e-12)
        for t in(self.ref.contact,self.ref.brake_start,self.ref.duration):
            for key in('position','velocity','acceleration','jerk'):
                np.testing.assert_allclose(self.ref.evaluate(t-1e-7)[key],self.ref.evaluate(t+1e-7)[key],atol=1e-5)
        self.assertAlmostEqual(self.ref.validation['stopping_displacement_enu'][0],1.35)

    def test_deceleration_space_must_fit_before_playback(self):
        cfg=json.loads(DEFAULT_CONFIG.read_text());cfg['simulation_limits']['xyz_max_m'][0]=3.0
        with self.assertRaisesRegex(ValueError,'space'):PrecontactReference(config=cfg)

    def test_speed_acceleration_limits_are_enforced(self):
        cfg=json.loads(DEFAULT_CONFIG.read_text());cfg['simulation_limits']['acceleration_mps2']=1
        with self.assertRaisesRegex(ValueError,'constraint'):PrecontactReference(config=cfg)

    def healthy(self):
        est=N(attitude_status_flag=True,velocity_horiz_status_flag=True,velocity_vert_status_flag=True,
            pos_horiz_abs_status_flag=True,pos_horiz_rel_status_flag=False,pos_vert_abs_status_flag=True,
            pos_vert_agl_status_flag=False,gps_glitch_status_flag=False,accel_error_status_flag=False,const_pos_mode_status_flag=False)
        s=dict(state=N(connected=True,armed=True,mode='OFFBOARD'),estimator=est,pose=N(),velocity=N(),
               position=np.array([0,0,1.]),linear_velocity=np.zeros(3),quaternion=np.array([0,0,0,1.]))
        for key in('state','pose','velocity','estimator'):s[key+'_received']=10.
        return s

    def test_health_rejects_stale_or_invalid_position_and_mode(self):
        cfg=self.ref.config;s=self.healthy();self.assertIsNone(health_error(s,10,cfg,True))
        s['pose_received']=9;self.assertIn('pose',health_error(s,10,cfg,True))
        s=self.healthy();s['estimator'].pos_horiz_abs_status_flag=False
        self.assertIn('invalid',health_error(s,10,cfg,True))
        s=self.healthy();s['state'].mode='POSCTL';self.assertIn('OFFBOARD',health_error(s,10,cfg,True))

    def test_health_rejects_actual_space_speed_and_nonfinite(self):
        cfg=self.ref.config
        for value,key,reason in([6,0,1],'position','space'),([4,0,0],'linear_velocity','speed'),([np.nan,0,1],'position','invalid'):
            s=self.healthy();s[key]=np.array(value);self.assertIn(reason,health_error(s,10,cfg,True))

    def test_hardware_and_unknown_identity_fail_closed(self):
        # URL parsing alone cannot grant SITL permission: a real live manifest
        # must be loaded first. Missing manifest always refuses any endpoint.
        with self.assertRaises((FileNotFoundError,SafetyError)):
            verify_sitl('/tmp/no_hook_tip_manifest.json','/dev/ttyACM0:57600','http://127.0.0.1:11411')
        with tempfile.TemporaryDirectory()as tmp:
            path=Path(tmp)/'manifest.json';path.write_text('{}')
            for endpoint in('/dev/ttyACM0:57600','udp://:14540@192.168.1.2:14580','tcp://127.0.0.1:14580'):
                with self.assertRaisesRegex(SafetyError,'localhost'):verify_sitl(path,endpoint,'http://127.0.0.1:11411')

    def test_telemetry_interpolation_does_not_extrapolate_or_bridge_dropouts(self):
        actual,valid=interpolate_samples([-.1,.05,.5,1.15],[0,.1,1.,1.1],[[0,0,0],[.1,0,0],[1,0,0],[1.1,0,0]],.2)
        np.testing.assert_array_equal(valid,[False,True,False,False])
        self.assertAlmostEqual(actual[1,0],.05)

    def test_three_axis_rmse_norm_is_not_mean_axis_rmse(self):
        m=metric(np.array([[3.,4.,0.],[-3.,-4.,0.]]))
        self.assertAlmostEqual(m['rmse_norm'],5.)
        self.assertAlmostEqual(m['max_norm'],5.)

    def test_historical_and_stage1_time_anchor_not_substituted(self):
        t=np.arange(0,3.001,.001);contact=np.zeros(len(t));contact[t>=1]=1;contact[(t>1.5)&(t<1.8)]=0
        tr=dict(t=t,contact_present=contact)
        # Different planned clocks must be honored exactly, not replaced by tc.
        a=historical_label(tr,{},0);b=historical_label(tr,{},1)
        self.assertNotEqual(a['outcome'],b['outcome'])


if __name__=='__main__':unittest.main()
