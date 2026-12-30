"""Reproduce both native magnetic-channel late-hover checks with true attitude."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from pyulog import ULog
from quadcopter_hook_onedof.sitl.estimator_validation_analysis import gazebo_quaternion_to_ned
from quadcopter_hook_onedof.sitl.xy_tracking_analysis import sample
from quadcopter_hook_onedof.sitl.audit_estimator_inputs import rotate


if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise RuntimeError('Refuse to overwrite audit')
    root=Path(__file__).resolve().parent;out={}
    for label,source,folder in [('baseline',root.parent/'px4_estimator_validation_20261015',root/'baseline_checked'),('matched',root,root/'analysis_checked')]:
        a=json.loads((folder/'estimator_validation.json').read_text());u=ULog(a['ulog'])
        with(source/'flight/gazebo_truth.csv').open()as fp:rows=list(csv.DictReader(fp))
        gt=np.array([float(x['source_ros_s'])for x in rows])
        q=gazebo_quaternion_to_ned(np.array([[float(x['q_'+d])for d in'xyzw']for x in rows]))
        lo=a['windows']['hover_late']['ros_start_s'];hi=a['windows']['hover_late']['ros_end_s'];out[label]={}
        for topic in u.data_list:
            if topic.name!='sensor_mag':continue
            v=topic.data;t=v['timestamp']/1e6+a['clocks']['ros_minus_hrt_s'];hit=(t>=lo)&(t<=hi)
            world=rotate(sample(gt,q,t[hit]),np.c_[v['x'][hit],v['y'][hit],v['z'][hit]])
            decl=np.rad2deg(np.arctan2(world[:,1],world[:,0]));incl=np.rad2deg(np.arctan2(world[:,2],np.linalg.norm(world[:,:2],axis=1)))
            out[label][str(topic.multi_id)]=dict(device_id=int(v['device_id'][0]),samples=int(hit.sum()),mean_declination_deg=float(decl.mean()),std_declination_deg=float(decl.std()),mean_inclination_deg=float(incl.mean()),mean_strength_gauss=float(np.linalg.norm(world,axis=1).mean()))
    args.output.write_text(json.dumps(out,indent=2)+'\n')
