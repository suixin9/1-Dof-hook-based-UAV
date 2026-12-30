"""Reproduce exact-epoch initialization audit without changing any dataset."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from pyulog import ULog
from quadcopter_hook_onedof.sitl.estimator_validation_analysis import local_position_in_origin
from quadcopter_hook_onedof.sitl.xy_tracking_analysis import sample
from quadcopter_hook_onedof.sitl.diagnose_tracking import enu


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise RuntimeError('Refuse to overwrite audit')
    root=Path(__file__).resolve().parent
    result={}
    for label,source,folder in [('baseline',root.parent/'px4_estimator_validation_20261015',root/'baseline_checked'),('matched',root,root/'analysis_checked')]:
        a=json.loads((folder/'estimator_validation.json').read_text())
        status=json.loads((source/'flight/execution_status.json').read_text())
        epoch=status['trajectory_epoch_ros'];query=np.array([epoch]);u=ULog(a['ulog'])
        lp=next(x.data for x in u.data_list if x.name=='vehicle_local_position')
        stamp=lp['timestamp']/1e6+a['clocks']['ros_minus_hrt_s']
        ep=sample(stamp,local_position_in_origin(lp,a['coordinates']['fixed_ekf_geographic_origin']),query)[0]
        ev=sample(stamp,enu(lp,'v'),query)[0]
        with(source/'flight/gazebo_truth.csv').open()as fp:rows=list(csv.DictReader(fp))
        t=np.array([float(x['source_ros_s'])for x in rows])
        tp=sample(t,np.array([[float(x['p_'+d])for d in'xyz']for x in rows]),query)[0]+a['coordinates']['world_to_fixed_ekf_enu_translation']
        tv=sample(t,np.array([[float(x['v_'+d])for d in'xyz']for x in rows]),query)[0]
        rp=np.array([0.,0.,1.])
        result[label]=dict(epoch_ros=epoch,reference_p=rp.tolist(),reference_v=[0.,0.,0.],estimate_position_error=(ep-rp).tolist(),truth_position_error=(tp-rp).tolist(),estimate_velocity_error=ev.tolist(),truth_velocity_error=tv.tolist(),truth_x_error_change_to_virtual=float(a['marker']['truth_p'][0]-2-tp[0]),strict_gate_last_sample=status['initial_steady_confirmation'])
    args.output.write_text(json.dumps(result,indent=2)+'\n')
