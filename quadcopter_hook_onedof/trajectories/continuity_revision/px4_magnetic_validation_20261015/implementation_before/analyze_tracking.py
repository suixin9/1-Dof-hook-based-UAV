"""Timestamp-aligned ROS playback/bag analysis, no synthetic flight results."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def interpolate_samples(query,stamps,values,max_gap=.5):
    stamps=np.asarray(stamps);values=np.asarray(values);query=np.asarray(query)
    order=np.argsort(stamps);stamps=stamps[order];values=values[order]
    unique=np.r_[True,np.diff(stamps)>0];stamps=stamps[unique];values=values[unique]
    if len(stamps)<2:raise ValueError('Not enough distinct telemetry stamps')
    right=np.clip(np.searchsorted(stamps,query,side='right'),1,len(stamps)-1);left=right-1
    valid=(query>=stamps[0])&(query<=stamps[-1])&(stamps[right]-stamps[left]<=max_gap)
    return np.column_stack([np.interp(query,stamps,values[:,i])for i in range(3)]),valid


def metric(error):
    return dict(rmse_xyz=np.sqrt(np.mean(error**2,axis=0)).tolist(),
                rmse_norm=float(np.sqrt(np.mean(np.sum(error**2,axis=1)))),
                max_abs_xyz=np.max(abs(error),axis=0).tolist(),max_norm=float(np.linalg.norm(error,axis=1).max()))


def analyze(path):
    path=Path(path);status=json.loads((path/'execution_status.json').read_text())
    with(path/'playback.csv').open()as f:rows=list(csv.DictReader(f))
    trajectory=[r for r in rows if float(r['trajectory_time'])>=0 and r['phase']in('c5_precontact','forward_coast','continuous_brake','terminal_hold','complete')]
    t=np.array([float(r['trajectory_time'])for r in trajectory]);stamps=np.array([float(r['ros_stamp'])for r in trajectory])
    wall=np.array([float(r['monotonic_stamp'])for r in trajectory]);gaps=np.diff(wall)
    result=dict(actual_flight=status['actual_flight'],completed=status['completed'],abort_reason=status['abort_reason'],
        requested_frequency_hz=status['rate_hz'],observed_mean_frequency_hz=float(1/np.mean(gaps))if len(gaps)else None,
        observed_median_frequency_hz=float(1/np.median(gaps))if len(gaps)else None,
        max_publish_gap_s=float(gaps.max())if len(gaps)else None,
        execution_time_error_s=status.get('execution_time_error_s'),position=None,velocity=None,
        virtual_contact_position_error=None,virtual_contact_velocity_error=None,
        modes=sorted({r['mode']for r in rows}),acceleration_feedforward=status['reference'].get('acceleration_feedforward',False),
        acceleration_feedforward_axes=status['reference'].get('acceleration_feedforward_axes','none'))
    if status['actual_flight']and len(trajectory)>2:
        # Prefer raw bag telemetry rather than repeated last-value snapshots.
        if(path/'flight.bag').exists():
            import rosbag
            ps=[];vs=[];p=[];v=[]
            with rosbag.Bag(str(path/'flight.bag'))as bag:
                for topic,msg,_ in bag.read_messages(topics=['/mavros/local_position/pose','/mavros/local_position/velocity_local']):
                    if topic.endswith('/pose'):
                        xyz=msg.pose.position;ps.append(msg.header.stamp.to_sec());p.append([xyz.x,xyz.y,xyz.z])
                    else:
                        xyz=msg.twist.linear;vs.append(msg.header.stamp.to_sec());v.append([xyz.x,xyz.y,xyz.z])
            result['telemetry_source']='rosbag header timestamps'
        else:
            pr=[r for r in rows if r['pose_stamp']];vr=[r for r in rows if r['velocity_stamp']]
            ps=[float(r['pose_stamp'])for r in pr];vs=[float(r['velocity_stamp'])for r in vr]
            p=[[float(r['actual_p_'+a])for a in'xyz']for r in pr];v=[[float(r['actual_v_'+a])for a in'xyz']for r in vr]
            result['telemetry_source']='CSV unique telemetry header timestamps'
        pos,pvalid=interpolate_samples(stamps,ps,p);vel,vvalid=interpolate_samples(stamps,vs,v)
        desired_p=np.array([[float(r['ref_p_'+a])for a in'xyz']for r in trajectory]);desired_v=np.array([[float(r['ref_v_'+a])for a in'xyz']for r in trajectory])
        valid=pvalid&vvalid;result['valid_aligned_samples']=int(valid.sum())
        result['position']=metric(pos[valid]-desired_p[valid]);result['velocity']=metric(vel[valid]-desired_v[valid])
        pre_end=status['reference'].get('precontact_end_time_s',status['reference']['virtual_contact_time_s'])
        pre=valid&(t<=pre_end+1e-9)
        result['c5_only_position']=metric(pos[pre]-desired_p[pre]);result['c5_only_velocity']=metric(vel[pre]-desired_v[pre])
        tc=status['reference']['virtual_contact_time_s']
        if t.min()<=tc<=t.max():
            stamp_tc=float(np.interp(tc,t,stamps));actual_p,pok=interpolate_samples([stamp_tc],ps,p);actual_v,vok=interpolate_samples([stamp_tc],vs,v)
            if pok[0]and vok[0]:
                result['virtual_contact_position_error']=(actual_p[0]-status['reference']['virtual_contact_position_enu']).tolist()
                result['virtual_contact_velocity_error']=(actual_v[0]-status['reference']['virtual_contact_velocity_enu']).tolist()
                result['virtual_marker_ros_stamp']=stamp_tc
                result['virtual_marker_ros_execution_time_error_s']=stamp_tc-status['trajectory_epoch_ros']-tc
        with(path/'aligned_tracking.csv').open('w',newline='')as f:
            writer=csv.writer(f);writer.writerow(['trajectory_time','ros_stamp','valid']+[k+'_'+a for k in('ref_p','actual_p','ref_v','actual_v')for a in'xyz'])
            writer.writerows([tt,ss,bool(ok),*dp,*ap,*dv,*av]for tt,ss,ok,dp,ap,dv,av in zip(t,stamps,valid,desired_p,pos,desired_v,vel))
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            fig,axes=plt.subplots(3,2,figsize=(12,9))
            for i,a in enumerate('xyz'):
                axes[i,0].plot(t,desired_p[:,i],label='reference');axes[i,0].plot(t[valid],pos[valid,i],label='PX4 estimate');axes[i,0].set_ylabel(a+' m')
                axes[i,1].plot(t,desired_v[:,i],label='reference');axes[i,1].plot(t[valid],vel[valid,i],label='PX4 estimate');axes[i,1].set_ylabel('v'+a+' m/s')
            for ax in axes.flat:ax.axvline(tc,color='grey',ls=':',label='virtual marker');ax.set_xlabel('trajectory time s');ax.legend(fontsize=7)
            fig.tight_layout();fig.savefig(path/'tracking.png',dpi=170);plt.close(fig)
        except ImportError:result['plot_status']='matplotlib unavailable; aligned CSV saved'
    (path/'tracking_metrics.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2));return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);analyze(p.parse_args().directory)
