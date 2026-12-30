import copy
import unittest
import numpy as np
from quadcopter_hook_onedof.sitl.magnetic_preflight import summarize
from quadcopter_hook_onedof.sitl.run_estimator_validation import require_magnetic_preflight
from quadcopter_hook_onedof.sitl.estimator_validation_analysis import local_position_in_origin,unproject
from quadcopter_hook_onedof.sitl.xy_tracking_analysis import project


class MagneticValidationTests(unittest.TestCase):
    def test_distant_hil_origin_requires_inverse_projection(self):
        ne=project([47.397742],[8.545594],0,0)
        data=dict(x=ne[:,0],y=ne[:,1],z=np.array([-488.]),ref_lat=np.array([0.]),ref_lon=np.array([0.]),ref_alt=np.array([0.]))
        actual=local_position_in_origin(data,[47.397742,8.545594,488.])
        np.testing.assert_allclose(actual,0,atol=1e-8)

    def test_inverse_projection_at_native_zero(self):
        lat,lon=unproject(np.array([0.]),np.array([0.]),np.array([47.]),np.array([8.]))
        np.testing.assert_allclose(lat,[47.],atol=1e-12)
        np.testing.assert_allclose(lon,[8.],atol=1e-12)

    def test_runtime_gate_accepts_target_but_rejects_legacy_declination(self):
        def vector(decl):
            d,i=np.deg2rad([decl,63.0993042]);return [.4807801247*np.cos(i)*np.cos(d),.4807801247*np.cos(i)*np.sin(d),.4807801247*np.sin(i)]
        target=dict(declination_deg=2.88828969,inclination_deg=63.0993042,strength_gauss=.4807801247)
        limits=dict(declination_deg=.12,inclination_deg=.12,strength_gauss=.0006)
        _,checks=summarize([vector(2.88828969)]*100,target,limits)
        self.assertTrue(all(checks.values()))
        _,checks=summarize([vector(2.563678265)]*100,target,limits)
        self.assertFalse(checks['declination_deg'])

    def test_failed_or_armed_magnetic_gate_cannot_start_player(self):
        manifest=dict(processes=dict(px4=123),magnetic_variant=dict(sha256='digest'))
        report=dict(passed=True,armed_seen=False,process_identity=dict(px4=123),mapped=dict(sha256='digest'))
        require_magnetic_preflight(manifest,report)
        for key,value in [('passed',False),('armed_seen',True)]:
            bad=copy.deepcopy(report);bad[key]=value
            with self.assertRaises(RuntimeError):require_magnetic_preflight(manifest,bad)

    def test_foreign_instance_or_plugin_cannot_reuse_ground_check(self):
        manifest=dict(processes=dict(px4=123),magnetic_variant=dict(sha256='digest'))
        for process,digest in [(124,'digest'),(123,'other')]:
            report=dict(passed=True,armed_seen=False,process_identity=dict(px4=process),mapped=dict(sha256=digest))
            with self.assertRaises(RuntimeError):require_magnetic_preflight(manifest,report)


if __name__=='__main__':unittest.main()
