import ast
import copy
import json
from pathlib import Path
import unittest
import numpy as np
from .bridge import validate,simulate,next_capture_ns
from .runtime import scalar,vector
from .analysis import quaternion_distance_deg

ROOT=Path(__file__).resolve().parents[1]


class MocapTests(unittest.TestCase):
    def setUp(self):self.config=json.loads((ROOT/'configs/ideal.json').read_text())

    def test_noiseless_fixed_origin_and_orientation(self):
        p,q=simulate([1.,2.,3.],[0.,0.,0.,1.],self.config,np.random.default_rng(1))
        np.testing.assert_allclose(p,np.array([1.,2.,3.])+self.config['world_to_map_enu_translation_m'])
        np.testing.assert_array_equal(q,[0,0,0,1])

    def test_reproducible_noise_and_unit_quaternion(self):
        cfg={**self.config,'position_std_m':.002,'attitude_std_deg':.1}
        a=simulate([0,0,0],[0,0,0,1],cfg,np.random.default_rng(2))
        b=simulate([0,0,0],[0,0,0,1],cfg,np.random.default_rng(2))
        for x,y in zip(a,b):np.testing.assert_array_equal(x,y)
        self.assertAlmostEqual(np.linalg.norm(a[1]),1)
        self.assertGreater(np.linalg.norm(a[0]-cfg['world_to_map_enu_translation_m']),0)

    def test_invalid_latency_rate_noise_rejected(self):
        for key,value in [('rate_hz',0),('delay_s',.2),('position_std_m',-.1),('attitude_std_deg',float('nan'))]:
            cfg=copy.deepcopy(self.config);cfg[key]=value
            with self.assertRaises(ValueError):validate(cfg)

    def test_nonideal_variants_are_single_factor(self):
        expected=dict(rate_50hz=['rate_hz'],delay_30ms=['delay_s'],noise_only=['position_std_m','attitude_std_deg'])
        for name,keys in expected.items():
            cfg=json.loads((ROOT/'configs'/f'{name}.json').read_text())
            self.assertEqual(sorted(k for k in cfg if cfg[k]!=self.config[k]),sorted(keys))

    def test_bridge_cannot_override_state_or_arm(self):
        source=ast.parse(Path(__file__).with_name('bridge.py').read_text())
        services=[];publishers=[]
        for node in ast.walk(source):
            if isinstance(node,ast.Call)and isinstance(node.func,ast.Attribute)and node.func.attr in ['Publisher','ServiceProxy']:
                self.assertIsInstance(node.args[0],ast.Constant)
                (services if node.func.attr=='ServiceProxy'else publishers).append(node.args[0].value)
        self.assertEqual(services,['/gazebo/get_model_state'])
        self.assertEqual(sorted(publishers),['/mavros/vision_pose/pose_cov','/sim_mocap/measurement'])
        self.assertIn('msg.header.stamp=truth.header.stamp',Path(__file__).with_name('bridge.py').read_text())

    def test_player_control_ast_identical_to_validated_player(self):
        original=ROOT.parents[2]/'sitl/player.py'
        class Normalize(ast.NodeTransformer):
            def visit_ImportFrom(self,node):
                if node.module.split('.')[-1]in ['reference','guard','initialization','setpoint_policy']:
                    node.module=node.module.split('.')[-1];node.level=0
                return node
            def visit_Constant(self,node):
                if isinstance(node.value,str)and(node.value.startswith('Fixed original C5 start;')or node.value.startswith('Original C5 start;')):node.value='OBSERVATION_NOTE'
                return node
        first=Normalize().visit(ast.parse(original.read_text()));second=Normalize().visit(ast.parse(Path(__file__).with_name('player.py').read_text()))
        self.assertEqual(ast.dump(first),ast.dump(second))

    def test_listener_parser(self):
        text=' timestamp: 1000000\n control_mode_flags: 28675 (0x7003)\n q: [0.7071, 0, 0, 0.7071]\n'
        self.assertEqual(scalar(text,'control_mode_flags'),28675)
        self.assertEqual(vector(text,'q'),[.7071,0,0,.7071])

    def test_quaternion_roundoff_is_not_attitude_error(self):
        target=np.array([np.sqrt(.5),0,0,np.sqrt(.5)])
        self.assertLess(quaternion_distance_deg(target.astype(np.float32),target),1e-9)

    def test_quaternion_distance_resolves_small_rotation(self):
        half=np.deg2rad(.01)/2
        self.assertAlmostEqual(quaternion_distance_deg([np.cos(half),0,0,np.sin(half)],[1,0,0,0]),.01,places=10)

    def test_integer_slot_avoids_float_boundary_extra_capture(self):
        self.assertEqual(next_capture_ns(65_360_000_000,100),65_370_000_000)
        self.assertEqual(next_capture_ns(65_360_000_000,50),65_380_000_000)

    def test_sampling_lattice_on_250hz_physics_clock(self):
        for rate in [50,100]:
            next_ns=0;captures=[]
            for source in range(65_000_000_000,75_000_000_001,4_000_000):
                if source>=next_ns:captures.append(source);next_ns=next_capture_ns(source,rate)
            self.assertAlmostEqual((len(captures)-1)*1e9/(captures[-1]-captures[0]),rate)


if __name__=='__main__':unittest.main()
