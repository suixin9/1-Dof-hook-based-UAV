import ast
import copy
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from quadcopter_hook_onedof.sitl.launch_sitl import prepare_diagnostic_etc
from quadcopter_hook_onedof.sitl.estimator_validation_analysis import gazebo_quaternion_to_ned,local_position_in_origin
from quadcopter_hook_onedof.sitl.xy_tracking_analysis import quaternion_observables,project
from quadcopter_hook_onedof.sitl.reference import PrecontactReference,DEFAULT_CONFIG


class EstimatorValidationTests(unittest.TestCase):
    def test_private_logger_never_mutates_shared_etc(self):
        with tempfile.TemporaryDirectory()as temp:
            p=Path(temp);build=p/'build';work=p/'work';build.mkdir();work.mkdir();(build/'logging').mkdir()
            (build/'logging/logger_topics.txt').write_text('old');(build/'init').write_text('startup')
            topic=p/'topics';topic.write_text('vehicle_local_position 10 0\n')
            prepare_diagnostic_etc(build,work,topic)
            self.assertFalse((work/'etc').is_symlink());self.assertFalse((work/'etc/logging').is_symlink())
            self.assertEqual((build/'logging/logger_topics.txt').read_text(),'old')
            self.assertEqual((work/'etc/logging/logger_topics.txt').read_text(),topic.read_text())
            self.assertTrue((work/'etc/init').is_symlink())

    def test_existing_shared_symlink_is_rejected(self):
        with tempfile.TemporaryDirectory()as temp:
            p=Path(temp);b=p/'build';w=p/'work';b.mkdir();w.mkdir();(w/'etc').symlink_to(b,target_is_directory=True)
            topic=p/'topics';topic.write_text('x')
            with self.assertRaises(RuntimeError):prepare_diagnostic_etc(b,w,topic)
            self.assertEqual(list(b.iterdir()),[])

    def test_gazebo_flu_enu_to_px4_frd_ned(self):
        angles,_=quaternion_observables(gazebo_quaternion_to_ned(np.array([[0,0,0,1],[0,0,np.sin(.1),np.cos(.1)]])))
        np.testing.assert_allclose(angles[:,0:2],0,atol=1e-10)
        np.testing.assert_allclose(angles[:,2],[90,90-np.rad2deg(.2)],atol=1e-10)

    def test_per_sample_origin_and_unknown_origin(self):
        delta=project([.000001],[0],0,0)[0,0]
        data=dict(x=np.array([0.,-delta,0]),y=np.zeros(3),z=np.array([0.,2.,0]),
            ref_lat=np.array([0.,.000001,np.nan]),ref_lon=np.zeros(3),ref_alt=np.array([0.,2.,0.]))
        actual=local_position_in_origin(data,[0,0,0])
        np.testing.assert_allclose(actual[:2],0,atol=1e-8);self.assertTrue(np.isnan(actual[2]).all())

    def test_truth_recorder_has_only_read_service_and_diagnostic_publishers(self):
        source=Path(__file__).resolve().parents[1]/'sitl/record_gazebo_truth.py';tree=ast.parse(source.read_text())
        services=[];publishers=[]
        for x in ast.walk(tree):
            if isinstance(x,ast.Call)and isinstance(x.func,ast.Attribute)and x.func.attr in ('ServiceProxy','Publisher'):
                self.assertIsInstance(x.args[0],ast.Constant)
                (services if x.func.attr=='ServiceProxy'else publishers).append(x.args[0].value)
        self.assertEqual(services,['/gazebo/get_model_state']);self.assertTrue(publishers)
        self.assertTrue(all(x.startswith('/hook_tip_diagnostics/')for x in publishers))
        player=ast.parse(source.with_name('player.py').read_text())
        subscribers=[x.args[0].value for x in ast.walk(player)if isinstance(x,ast.Call)and isinstance(x.func,ast.Attribute)and x.func.attr=='Subscriber']
        self.assertFalse(any('gazebo'in x or 'truth'in x for x in subscribers))

    def test_observation_config_does_not_change_c5_reference(self):
        config=json.loads(DEFAULT_CONFIG.read_text());extended=copy.deepcopy(config);extended['estimator_observation_hover_s']=30
        a,b=PrecontactReference(config=config),PrecontactReference(config=extended)
        for t in np.linspace(0,7.37,41):
            for field in ['position','velocity','acceleration','jerk']:
                np.testing.assert_array_equal(a.evaluate(t)[field],b.evaluate(t)[field])
        self.assertAlmostEqual(b.evaluate(3.67)['velocity'][0],1.5)


if __name__=='__main__':unittest.main()
