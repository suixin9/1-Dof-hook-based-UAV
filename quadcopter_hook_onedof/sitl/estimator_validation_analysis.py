"""Offline extended-hover validation using stamped full-precision Gazebo data.

Truth only enters this analysis, never the player or FCU. Fixed clock mapping
uses sent/received setpoint identity, cross-checked with MAVROS timesync status.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

from .diagnose_tracking import enu,array,nearest_matches
from .xy_tracking_analysis import project,sample,consistency,quaternion_observables,export_csv,dump,R_EARTH
from .analyze_tracking import metric


def quaternion_product(a,b):
    a,b=np.broadcast_arrays(np.asarray(a),np.asarray(b));w,x,y,z=a.T;v,i,j,k=b.T
    return np.c_[w*v-x*i-y*j-z*k,w*i+x*v+y*k-z*j,w*j-x*k+y*v+z*i,w*k+x*j-y*i+z*v]


def gazebo_quaternion_to_ned(q_xyzw):
    q=np.asarray(q_xyzw)[:,[3,0,1,2]]
    q=quaternion_product([0,1/np.sqrt(2),1/np.sqrt(2),0],q)
    return quaternion_product(q,[0,1,0,0])


def unproject(north,east,latitude,longitude):
    """Inverse spherical azimuthal-equidistant projection, including far origins."""
    north,east,latitude,longitude=np.broadcast_arrays(north,east,latitude,longitude)
    p0,l0=np.deg2rad(latitude),np.deg2rad(longitude)
    radius=np.hypot(north,east);c=radius/R_EARTH
    ratio=np.ones_like(radius,dtype=float)/R_EARTH
    np.divide(np.sin(c),radius,out=ratio,where=radius>0)
    p=np.arcsin(np.clip(np.cos(c)*np.sin(p0)+north*ratio*np.cos(p0),-1,1))
    l=l0+np.arctan2(east*ratio,np.cos(p0)*np.cos(c)-north*ratio*np.sin(p0))
    return np.rad2deg(p),np.rad2deg(l)


def local_position_in_origin(data,origin):
    valid=np.isfinite(array(data,['ref_lat','ref_lon','ref_alt'])).all(axis=1)
    result=np.full((len(valid),3),np.nan)
    lat,lon=unproject(data['x'][valid],data['y'][valid],data['ref_lat'][valid],data['ref_lon'][valid])
    ne=project(lat,lon,origin[0],origin[1])
    result[valid]=np.c_[ne[:,1],ne[:,0],data['ref_alt'][valid]-origin[2]-data['z'][valid]]
    return result


def stats(error):
    out=metric(error);out['mean_xyz']=np.mean(error,axis=0).tolist();return out


def analyze(root,output=None):
    import rosbag
    from pyulog import ULog
    root=Path(root).resolve();out=root/'analysis'if output is None else Path(output).resolve();out.mkdir(exist_ok=True)
    if(out/'estimator_validation.json').exists():raise ValueError('Completed analysis exists')
    flight=root/'flight';status=json.loads((flight/'execution_status.json').read_text())
    if not status.get('completed'):raise ValueError('No completed trajectory; report aborted experiment separately')
    ulg=next((root/'sitl_instance/rootfs/log').rglob('*.ulg'));u=ULog(str(ulg))
    d={a.name:a.data for a in u.data_list if a.multi_id==0}
    def tm(name):return d[name]['timestamp'].astype(float)/1e6
    raw=[];sync=[];bag_topics={}
    with rosbag.Bag(str(flight/'flight.bag'))as bag:
        for topic,m,tb in bag.read_messages():
            bag_topics[topic]=bag_topics.get(topic,0)+1
            if topic=='/mavros/setpoint_raw/local':
                p,v=m.position,m.velocity;raw.append([m.header.stamp.to_sec(),p.x,p.y,p.z,v.x,v.y,v.z])
            if topic=='/mavros/timesync_status':sync.append([tb.to_sec(),m.estimated_offset_ns/1e9,m.round_trip_time_ms])
    raw,sync=map(np.asarray,(raw,sync));sp=d['trajectory_setpoint']
    move=np.linalg.norm(enu(sp,'v'),axis=1)>.05
    matched=nearest_matches(np.c_[enu(sp),enu(sp,'v')][move],raw[:,1:7],tm('trajectory_setpoint')[move],raw[:,0])
    if len(matched)<10:raise ValueError('Clock mapping underdetermined')
    offset=float(np.median(matched[:,1]-matched[:,0]))
    with(flight/'playback.csv').open()as f:rows=list(csv.DictReader(f))
    pr=np.array([float(x['ros_stamp'])for x in rows]);pt=np.array([float(x['trajectory_time'])for x in rows])
    rp=np.array([[float(x['ref_p_'+a])for a in'xyz']for x in rows]);rv=np.array([[float(x['ref_v_'+a])for a in'xyz']for x in rows]);ra=np.array([[float(x['ref_a_'+a])for a in'xyz']for x in rows])
    with(flight/'gazebo_truth.csv').open()as f:g=list(csv.DictReader(f))
    gr=np.array([float(x['source_ros_s'])for x in g]);gp=np.array([[float(x['p_'+a])for a in'xyz']for x in g]);gv=np.array([[float(x['v_'+a])for a in'xyz']for x in g]);gq=np.array([[float(x['q_'+a])for a in'xyzw']for x in g])
    keep=np.r_[np.diff(gr)>0,True];gr,gp,gv,gq=gr[keep],gp[keep],gv[keep],gq[keep]
    epoch=status['trajectory_epoch_ros'];hover=status['estimator_observation_hover'];hs=hover['ros_start_s'];he=hover['ros_end_s']
    tr=pr[pt>=0];tt=pt[pt>=0];marker=float(np.interp(3.67,tt,tr))
    lp=d['vehicle_local_position'];ik=np.searchsorted(tm('vehicle_local_position'),epoch-offset)
    origin=[float(lp[k][ik])for k in ['ref_lat','ref_lon','ref_alt']]
    manifest=json.loads((root/'sitl_instance/sitl_manifest.json').read_text());env=manifest['diagnostic_environment']
    home=[float(env.get('PX4_HOME_LAT') or 47.397742),float(env.get('PX4_HOME_LON') or 8.545594),float(env.get('PX4_HOME_ALT') or 488.0)]
    ne=project([home[0]],[home[1]],origin[0],origin[1])[0];translation=np.array([ne[1],ne[0],home[2]-origin[2]])
    gp=gp+translation;estimate_native=local_position_in_origin(lp,origin)
    finite=np.isfinite(estimate_native).all(axis=1);lp_t=tm('vehicle_local_position')[finite]+offset;ep=estimate_native[finite];ev=enu(lp,'v')[finite]
    # A physical-time grid (100Hz) spans all observation plus C5; source native
    # rows are also exported, and consistency uses their own sampling knots.
    qs=max(hs-6,gr[0],lp_t[0],pr[0]);qe=min(float(tr[-1]),gr[-1],lp_t[-1]);q=np.arange(qs,qe,.01)
    est=sample(lp_t,ep,q);est_v=sample(lp_t,ev,q);true=sample(gr,gp,q);true_v=sample(gr,gv,q)
    rpos=sample(pr,rp,q);rvel=sample(pr,rv,q);racc=sample(pr,ra,q)
    eat,etilt=quaternion_observables(array(d['vehicle_attitude'],['q['+str(i)+']'for i in range(4)]))
    gat,gtilt=quaternion_observables(gazebo_quaternion_to_ned(gq))
    estimate_angles=sample(tm('vehicle_attitude')+offset,eat,q);true_angles=sample(gr,gat,q)
    # These frames are identical NED/FRD; wrap yaw to avoid a ±360 artifact.
    attitude_error=(estimate_angles-true_angles+180)%360-180
    windows=dict(hover_all=[hs,he],hover_early=[hs+5,hs+10],hover_middle=[hs+10,hs+20],hover_late=[hs+20,he],
        strict_initial_last2=[epoch-2,epoch],c5_vertical=[epoch,float(np.interp(1,tt,tr))],
        c5_acceleration=[float(np.interp(1,tt,tr)),marker],c5_precontact=[epoch,marker])
    summaries={}
    selector=d['estimator_selector_status'];selector_ros=tm('estimator_selector_status')+offset
    for name,(lo,hi)in windows.items():
        m=(q>=lo)&(q<=hi)
        selected=selector['primary_instance'][np.clip(np.searchsorted(selector_ros,q[m],side='right')-1,0,len(selector_ros)-1)]
        summaries[name]=dict(ros_start_s=lo,ros_end_s=hi,samples=int(m.sum()),
            position_bias=stats((est-true)[m]),velocity_bias=stats((est_v-true_v)[m]),attitude_bias_deg=stats(attitude_error[m]),
            estimated_position_error=stats((est-rpos)[m]),true_position_error=stats((true-rpos)[m]),
            estimate_consistency=consistency(lp_t,ep,lp_t,ev,lo,hi),truth_consistency=consistency(gr,gp,gr,gv,lo,hi),
            estimator_instances=np.unique(selected).astype(int).tolist(),
            true_velocity_mean=np.mean(true_v[m],axis=0).tolist(),estimate_velocity_mean=np.mean(est_v[m],axis=0).tolist())
    # High-precision service truth vs HIL truth from the SAME physical model.
    gt=d['vehicle_local_position_groundtruth'];gtp=local_position_in_origin(gt,origin);gtros=tm('vehicle_local_position_groundtruth')+offset
    hit=(gtros>=hs)&(gtros<=qe)
    gt_compare=dict(position=stats(gtp[hit]-sample(gr,gp,gtros[hit])),velocity=stats(enu(gt,'v')[hit]-sample(gr,gv,gtros[hit])))
    gt_compare['local_origin_note']='Exact inverse native projection then forward fixed-origin projection; far native origins amplify float32 local-position quantization.'
    gt_compare['local_origin_ranges']={k:[float(np.min(gt[k][hit])),float(np.max(gt[k][hit]))]for k in ['ref_lat','ref_lon','ref_alt','ref_timestamp']}
    if 'vehicle_global_position_groundtruth'in d:
        global_gt=d['vehicle_global_position_groundtruth'];global_t=tm('vehicle_global_position_groundtruth')+offset
        global_hit=(global_t>=hs)&(global_t<=qe)
        ne=project(global_gt['lat'][global_hit],global_gt['lon'][global_hit],origin[0],origin[1])
        global_position=np.c_[ne[:,1],ne[:,0],global_gt['alt'][global_hit]-origin[2]]
        gt_compare['global_position']=stats(global_position-sample(gr,gp,global_t[global_hit]))
    aq,atilt=quaternion_observables(array(d['vehicle_attitude_groundtruth'],['q['+str(i)+']'for i in range(4)]))
    aq_t=tm('vehicle_attitude_groundtruth')+offset;aq_hit=(aq_t>=hs)&(aq_t<=qe)
    gt_compare['attitude_deg']=stats((aq[aq_hit]-sample(gr,gat,aq_t[aq_hit])+180)%360-180)
    events=[]
    for i in np.r_[0,np.flatnonzero(np.diff(selector['primary_instance']))+1]:
        events.append(dict(ros_s=float(selector_ros[i]),relative_hover_s=float(selector_ros[i]-hs),
            relative_c5_s=float(selector_ros[i]-epoch),primary=int(selector['primary_instance'][i])))
    ekf={};rawdir=out/'native_px4';rawdir.mkdir(exist_ok=True)
    # Keep raw selected fields and ALL EKF instances in independent CSVs. Never
    # infer a velocity integrator from a rate-controller status topic.
    interested=['vehicle_local_position','vehicle_local_position_setpoint','trajectory_setpoint','vehicle_attitude','vehicle_attitude_setpoint',
        'actuator_controls_0','actuator_outputs','vehicle_rates_setpoint','rate_ctrl_status','sensor_gps','vehicle_gps_position','sensor_combined',
        'sensor_accel','sensor_gyro','sensor_mag','estimator_status','estimator_selector_status','estimator_states','estimator_sensor_bias',
        'estimator_innovations','estimator_innovation_test_ratios','estimator_local_position','ekf2_timestamps']
    for data in u.data_list:
        if data.name not in interested:continue
        v=data.data;keys=list(v);mask=(v['timestamp']/1e6+offset>=qs)&(v['timestamp']/1e6+offset<=qe)
        with(rawdir/(data.name+'_'+str(data.multi_id)+'.csv')).open('w',newline='')as f:
            w=csv.writer(f);w.writerow(keys)
            w.writerows(zip(*(v[k][mask]for k in keys)))
        if data.name in ('estimator_innovations','estimator_status'):
            topic={}
            for win,(lo,hi)in windows.items():
                stamps=v['timestamp']/1e6+offset;primary=selector['primary_instance'][np.clip(np.searchsorted(selector_ros,stamps,side='right')-1,0,len(selector_ros)-1)]
                sel=(stamps>=lo)&(stamps<=hi)&(primary==data.multi_id)
                if not sel.any():continue
                want=['gps_hvel[0]','gps_hvel[1]','gps_hpos[0]','gps_hpos[1]']if data.name=='estimator_innovations'else['filter_fault_flags','innovation_check_flags','output_tracking_error[1]','output_tracking_error[2]']
                topic[win]={k:dict(mean=float(np.mean(v[k][sel])),max_abs=float(np.max(abs(v[k][sel]))))for k in want}
            ekf[data.name+'_'+str(data.multi_id)]=topic
    cp=d['vehicle_local_position_setpoint'];control_v=sample(tm('vehicle_local_position_setpoint')+offset,enu(cp,'v'),q)
    control_a=sample(tm('vehicle_local_position_setpoint')+offset,array(cp,['acceleration[1]','acceleration[0]','acceleration[2]'])*[1,1,-1],q)
    matrices=dict(reference_p=rpos,reference_v=rvel,reference_a=racc,estimate_p=est,estimate_v=est_v,truth_p=true,truth_v=true_v,
        estimate_rpy_ned_deg=estimate_angles,truth_rpy_ned_deg=true_angles,attitude_error_deg=attitude_error,
        position_bias=est-true,velocity_bias=est_v-true_v,internal_v=control_v,internal_a=control_a)
    export_csv(out/'aligned_observation_and_flight.csv',np.c_[q,q-hs,q-epoch],['ros_s','relative_hover_s','relative_c5_s'],matrices)
    export_csv(out/'gazebo_native_common_origin.csv',gr[:,None],['source_ros_s'],dict(position_enu=gp,velocity_enu=gv,rpy_ned_deg=gat))
    old_params=json.loads((root.parent/'px4_tracking_diagnosis_20261015/analysis_horizontal_ff/px4_parameters.json').read_text())
    paramdiff={k:[old_params.get(k),u.initial_parameters.get(k)]for k in old_params.keys()|u.initial_parameters.keys()if old_params.get(k)!=u.initial_parameters.get(k)}
    marker_values=dict(reference_p=status['reference']['virtual_contact_position_enu'],reference_v=status['reference']['virtual_contact_velocity_enu'],
        estimate_p=sample(lp_t,ep,[marker])[0].tolist(),estimate_v=sample(lp_t,ev,[marker])[0].tolist(),
        truth_p=sample(gr,gp,[marker])[0].tolist(),truth_v=sample(gr,gv,[marker])[0].tolist())
    rates={}
    for a in u.data_list:
        if a.name not in ['vehicle_local_position','trajectory_setpoint','vehicle_local_position_setpoint','vehicle_attitude','vehicle_attitude_groundtruth','actuator_controls_0','sensor_combined','sensor_gps','estimator_status']:continue
        ts=a.data['timestamp']/1e6;ts=ts[(ts>=hs-offset)&(ts<=qe-offset)]
        if len(ts)>1:
            dif=np.diff(ts);rates[a.name+'_'+str(a.multi_id)]=dict(samples=len(ts),effective_hz=float(1/np.mean(dif)),median_gap_s=float(np.median(dif)),max_gap_s=float(dif.max()))
    pc=(q>=epoch)&(q<=marker)
    result=dict(ulog=str(ulg),completed=status['completed'],armed_at_exit=status['armed_at_exit'],hover=hover,strict_confirmation=status['initial_steady_confirmation'],
        clocks=dict(ros_minus_hrt_s=offset,identity_matches=len(matched),match_range_s=float(np.ptp(matched[:,1]-matched[:,0])),
            timesync_offset_median_s=float(np.median(sync[:,1])),max_timesync_roundtrip_ms=float(np.max(sync[:,2])),
            gazebo_source='GetModelState server header stamp; full request/response bounds in original CSV',truth_comparison=gt_compare),
        coordinates=dict(fixed_ekf_geographic_origin=origin,gazebo_home_lat_lon_alt=home,world_to_fixed_ekf_enu_translation=translation.tolist(),
            position_origin_handling='Each PX4/HIL sample inverse-projected from its recorded native origin then projected into fixed C5-start origin; no bias anchoring'),
        windows=summaries,selected_ekf=ekf,selector_events=events,parameter_differences=paramdiff,initial_parameter_count=len(u.initial_parameters),
        marker=marker_values,bag_topics=bag_topics,ulog_topic_counts={a.name+'_'+str(a.multi_id):len(a.data['timestamp'])for a in u.data_list},
        logging_quality=dict(effective_rates=rates,ulog_dropouts=[dict(timestamp=int(x.timestamp),duration_ms=int(x.duration))for x in u.dropouts]),
        c5_estimated_position_error=stats((est-rpos)[pc]),c5_true_position_error=stats((true-rpos)[pc]),
        c5_estimated_velocity_error=stats((est_v-rvel)[pc]),c5_true_velocity_error=stats((true_v-rvel)[pc]),
        execution_time_error_s=status.get('execution_time_error_s'),source_csv_sha256=status['reference']['csv_sha256'],
        limitations=['One independent boot; not a noise-paired causal success-rate study.',
            'Gazebo service stamp is server ROS sim time; substep latency is bounded/cross-checked, not exact physics acquisition timestamp.',
            'Position-controller velocity integral/filtered derivative is not directly published by this v1.12 binary.',
            'Logger rate changed only diagnostic sampling; effective gaps/dropout must be audited before interpreting precision.'])
    dump(out/'estimator_validation.json',result);dump(out/'clock_identity_matches.json',matched.tolist())
    dump(out/'px4_parameters.json',u.initial_parameters);dump(out/'parameter_changes.json',u.changed_parameters)
    dump(out/'ulog_inventory.json',[dict(name=a.name,instance=a.multi_id,count=len(a.data['timestamp']),fields=list(a.data))for a in u.data_list])
    make_plots(out,q-hs,matrices,epoch-hs,marker-hs)
    print(json.dumps({k:result[k]for k in ['clocks','parameter_differences','marker']},indent=2))
    for name,w in summaries.items():print(name,'roll/pitch/yaw bias',w['attitude_bias_deg']['mean_xyz'],'velocity bias',w['velocity_bias']['mean_xyz'])
    return result


def make_plots(out,t,m,c5,contact):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,2,figsize=(14,10))
    for i,a in enumerate('xyz'):
        for label,key in [('reference','reference'),('estimate','estimate'),('Gazebo full precision','truth')]:
            axes[i,0].plot(t,m[key+'_p'][:,i],label=label);axes[i,1].plot(t,m[key+'_v'][:,i],label=label)
        axes[i,0].set_ylabel(a+' position m');axes[i,1].set_ylabel(a+' velocity m/s')
    decorate(axes,c5,contact);fig.tight_layout();fig.savefig(out/'hover_and_c5_xyz.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(3,2,figsize=(14,10))
    for i,a in enumerate(['roll','pitch','yaw']):
        axes[i,0].plot(t,m['attitude_error_deg'][:,i],label=a+' estimate - truth');axes[i,0].set_ylabel(a+' bias deg')
        axes[i,1].plot(t,m['velocity_bias'][:,i],label='velocity '+str(i)+' estimate - truth');axes[i,1].set_ylabel('velocity bias m/s')
    decorate(axes,c5,contact);fig.tight_layout();fig.savefig(out/'attitude_and_velocity_bias.png',dpi=160);plt.close(fig)


def decorate(axes,c5,contact):
    for ax in axes.flat:
        ax.axvspan(5,10,color='green',alpha=.08,label='early hover');ax.axvspan(20,30,color='orange',alpha=.08,label='late hover')
        ax.axvline(c5,color='k',ls=':',label='C5 starts');ax.axvline(c5+1,color='grey',ls=':',label='acceleration starts');ax.axvline(contact,color='red',ls=':',label='virtual contact')
        ax.grid(alpha=.2);ax.legend(fontsize=6);ax.set_xlabel('time relative to observation hover s')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('--analysis-output',type=Path)
    args=p.parse_args();analyze(args.directory,args.analysis_output)
