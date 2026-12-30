"""Read-only external-pose link and physical-motion evaluation. No fitted shift."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from quadcopter_hook_onedof.sitl.diagnose_tracking import array,enu,nearest_matches
from quadcopter_hook_onedof.sitl.estimator_validation_analysis import gazebo_quaternion_to_ned,local_position_in_origin,stats
from quadcopter_hook_onedof.sitl.xy_tracking_analysis import sample,consistency,quaternion_observables,export_csv,dump


def quaternion_distance_deg(a,b):
    a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float)
    a=a/np.linalg.norm(a);b=b/np.linalg.norm(b)
    if a@b<0:b=-b
    return float(np.rad2deg(4*np.arctan2(np.linalg.norm(a-b),np.linalg.norm(a+b))))


def read_bag(path):
    import rosbag
    outgoing=[];vision=[];sync=[];states=[];counts={}
    with rosbag.Bag(str(path))as bag:
        for topic,m,receipt in bag.read_messages():
            counts[topic]=counts.get(topic,0)+1
            if topic=='/mavros/setpoint_raw/local':
                p,v=m.position,m.velocity;outgoing.append([m.header.stamp.to_sec(),p.x,p.y,p.z,v.x,v.y,v.z])
            elif topic=='/mavros/vision_pose/pose_cov':
                p,q=m.pose.pose.position,m.pose.pose.orientation
                vision.append([m.header.stamp.to_sec(),p.y,p.x,-p.z,q.x,q.y,q.z,q.w])
            elif topic=='/mavros/timesync_status':sync.append([receipt.to_sec(),m.observed_offset_ns/1e9,m.estimated_offset_ns/1e9,m.round_trip_time_ms])
            elif topic=='/mavros/state':states.append([receipt.to_sec(),m.armed,m.mode])
    return dict(outgoing=np.array(outgoing),vision=np.array(vision),sync=np.array(sync),states=states,counts=counts)


def external_link(u,bag,offset,lo=-np.inf,hi=np.inf):
    v=next(d.data for d in u.data_list if d.name=='vehicle_visual_odometry')
    raw=bag['vision'];expected=gazebo_quaternion_to_ned(raw[:,4:8]);stamps=v['timestamp_sample']/1e6
    qt=np.column_stack([v['q['+str(j)+']']for j in range(4)])
    errors=[]
    for i,t in enumerate(stamps):
        if not lo<=v['timestamp'][i]/1e6+offset<=hi:continue
        k=int(np.argmin(abs(raw[:,0]-offset-t)));dt=raw[k,0]-offset-t
        if abs(dt)>.006:continue
        p=np.array([v[name][i]for name in ['x','y','z']])
        errors.append([dt,np.linalg.norm(p-raw[k,1:4]),quaternion_distance_deg(qt[i],expected[k])])
    errors=np.array(errors)
    if not len(errors):raise ValueError('No externally timestamped pose matches')
    hit=(v['timestamp']/1e6+offset>=lo)&(v['timestamp']/1e6+offset<=hi)
    age=(v['timestamp'][hit].astype(float)-v['timestamp_sample'][hit])/1e6
    return dict(matched_samples=len(errors),received_samples=int(hit.sum()),max_capture_stamp_error_s=float(abs(errors[:,0]).max()),
                max_position_transform_error_m=float(errors[:,1].max()),max_quaternion_transform_error_deg=float(errors[:,2].max()),
                sample_age_median_s=float(np.median(age)),sample_age_min_s=float(age.min()),sample_age_max_s=float(age.max()),
                received_pose_position_variance=[float(v['pose_covariance['+str(i)+']'][-1])for i in [0,6,11]],
                received_pose_yaw_variance=float(v['pose_covariance[20]'][-1]))


def interface(run):
    from pyulog import ULog
    out=run/'interface_analysis';out.mkdir(exist_ok=False)
    u=ULog(str(next((run/'sitl_instance/rootfs/log').rglob('*.ulg'))));bag=read_bag(run/'data/flight.bag')
    gate=json.loads((run/'data/preflight_validation.json').read_text())
    lo=gate['observations'][0].get('ros_s',0);sync=bag['sync'];recent=sync[sync[:,0]>=lo]
    if len(recent)<5:recent=sync[-10:]
    offset=float(np.median(recent[:,2]));link=external_link(u,bag,offset)
    baseline=json.loads((run.parents[2]/'px4_estimator_validation_20261015/analysis_final/px4_parameters.json').read_text())
    changes={k:[baseline[k],v]for k,v in u.initial_parameters.items()if k in baseline and baseline[k]!=v}
    all_unarmed=not any(x[1]for x in bag['states'])
    armed=next(d.data for d in u.data_list if d.name=='actuator_armed')
    all_unarmed=all_unarmed and not bool(np.any(armed['armed']))
    passed=all_unarmed and bag['counts'].get('/mavros/setpoint_raw/local',0)==0 and link['matched_samples']>100 and link['max_position_transform_error_m']<1e-5 and link['max_quaternion_transform_error_deg']<.001
    result=dict(passed=passed,all_unarmed=all_unarmed,offboard_messages=bag['counts'].get('/mavros/setpoint_raw/local',0),link=link,
                ros_minus_hrt_s=offset,stable_fusion_s=gate['stable_s'],last_fusion=gate['observations'][-1]['active'],parameter_changes=changes,ulog_dropout_count=len(u.dropouts))
    dump(out/'INTERFACE_VALIDATION.json',result);dump(out/'px4_parameters.json',u.initial_parameters)
    print(json.dumps(result,indent=2))
    if not passed:raise RuntimeError('Offline unarmed link/time check did not pass')


def flight(run,gps=False,output=None):
    from pyulog import ULog
    root=Path(__file__).resolve().parents[1]
    data=run/('flight'if gps else'data');out=Path(output)if output else run/'analysis';out.mkdir(exist_ok=False)
    status=json.loads((data/'execution_status.json').read_text())
    if not status['completed']:raise RuntimeError('Aborted trajectory; do not report complete reference metrics')
    ulg=next((run/'sitl_instance/rootfs/log').rglob('*.ulg'));u=ULog(str(ulg));d={x.name:x.data for x in u.data_list if x.multi_id==0}
    bag=read_bag(data/'flight.bag');sp=d['trajectory_setpoint'];moving=np.linalg.norm(enu(sp,'v'),axis=1)>.05
    matches=nearest_matches(np.c_[enu(sp),enu(sp,'v')][moving],bag['outgoing'][:,1:7],sp['timestamp'][moving]/1e6,bag['outgoing'][:,0])
    if len(matches)<10:raise RuntimeError('Input-identity time mapping insufficient')
    offset=float(np.median(matches[:,1]-matches[:,0]));epoch=status['trajectory_epoch_ros'];hover=status['estimator_observation_hover'];hs,he=hover['ros_start_s'],hover['ros_end_s']
    with(data/'playback.csv').open()as fp:rows=list(csv.DictReader(fp))
    pr=np.array([float(x['ros_stamp'])for x in rows]);pt=np.array([float(x['trajectory_time'])for x in rows])
    rp=np.array([[float(x['ref_p_'+a])for a in'xyz']for x in rows]);rv=np.array([[float(x['ref_v_'+a])for a in'xyz']for x in rows]);ra=np.array([[float(x['ref_a_'+a])for a in'xyz']for x in rows])
    keep=(pt>=0)&np.array([x['phase']not in ['landing_handoff']for x in rows]);tr=pr[keep];tt=pt[keep]
    marker=float(np.interp(3.67,tt,tr));accel=float(np.interp(1,tt,tr));end=float(tr[-1])
    start=float(next(x['ros_stamp']for x in rows if x['phase']=='setup_takeoff'))
    with(data/'gazebo_truth.csv').open()as fp:truth=list(csv.DictReader(fp))
    gr=np.array([float(x['source_ros_s'])for x in truth]);gp=np.array([[float(x['p_'+a])for a in'xyz']for x in truth]);gv=np.array([[float(x['v_'+a])for a in'xyz']for x in truth]);gq=np.array([[float(x['q_'+a])for a in'xyzw']for x in truth])
    valid=np.r_[np.diff(gr)>0,True];gr,gp,gv,gq=gr[valid],gp[valid],gv[valid],gq[valid]
    cfg=json.loads((root/'configs/ideal.json').read_text());translation=np.array(cfg['world_to_map_enu_translation_m']);gp+=translation
    lp=d['vehicle_local_position'];lt=lp['timestamp']/1e6+offset;ev=enu(lp,'v')
    if gps:
        k=np.searchsorted(lt,epoch);origin=[float(lp[name][k])for name in ['ref_lat','ref_lon','ref_alt']];ep=local_position_in_origin(lp,origin)
    else:origin='fixed external ENU map; geographic ref_lat/lon not used';ep=enu(lp)
    finite=np.isfinite(ep).all(axis=1);lt,ep,ev=lt[finite],ep[finite],ev[finite]
    lo=max(start,gr[0],lt[0],pr[0]);hi=min(end,gr[-1],lt[-1]);q=np.arange(lo,hi,.01)
    rpos,rvel,racc=sample(pr,rp,q),sample(pr,rv,q),sample(pr,ra,q)
    estimate,estimate_v=sample(lt,ep,q),sample(lt,ev,q);true,true_v=sample(gr,gp,q),sample(gr,gv,q)
    true_acc=np.gradient(true_v,q,axis=0,edge_order=2)
    eat,_=quaternion_observables(array(d['vehicle_attitude'],['q['+str(i)+']'for i in range(4)]));gat,_=quaternion_observables(gazebo_quaternion_to_ned(gq))
    est_angles=sample(d['vehicle_attitude']['timestamp']/1e6+offset,eat,q);true_angles=sample(gr,gat,q)
    attitude_bias=(est_angles-true_angles+180)%360-180
    asp=d['vehicle_attitude_setpoint'];angles_sp,_=quaternion_observables(array(asp,['q_d['+str(i)+']'for i in range(4)]));target_angles=sample(asp['timestamp']/1e6+offset,angles_sp,q)
    response=(true_angles-target_angles+180)%360-180
    cp=d['vehicle_local_position_setpoint'];cp_t=cp['timestamp']/1e6+offset
    internal_v=sample(cp_t,enu(cp,'v'),q);internal_a=sample(cp_t,array(cp,['acceleration[1]','acceleration[0]','acceleration[2]'])*[1,1,-1],q)
    thrust=sample(cp_t,array(cp,['thrust[0]','thrust[1]','thrust[2]']),q);thrust_norm=np.linalg.norm(thrust,axis=1)
    tilt=np.rad2deg(np.arccos(np.clip(np.cos(np.deg2rad(true_angles[:,0]))*np.cos(np.deg2rad(true_angles[:,1])),-1,1)))
    windows=dict(hover_early=[hs+5,hs+10],hover_middle=[hs+10,hs+20],hover_late=[hs+20,he],strict_last2=[epoch-2,epoch],
                 c5_precontact=[epoch,marker],c5_acceleration=[accel,marker],c5_complete=[epoch,end],all_offboard_flight=[start,end])
    selector=d['estimator_selector_status'];sel_t=selector['timestamp']/1e6+offset
    summaries={}
    for name,(a,b)in windows.items():
        hit=(q>=a)&(q<=b)
        selected=selector['primary_instance'][np.clip(np.searchsorted(sel_t,q[hit],side='right')-1,0,len(sel_t)-1)]
        fusion_counts={key:[]for key in ['ev_position','ev_yaw','ev_height','gps','mag_heading','mag_3d']};faults=[]
        for record in u.data_list:
            if record.name!='estimator_status':continue
            v=record.data;t=v['timestamp']/1e6+offset
            primary=selector['primary_instance'][np.clip(np.searchsorted(sel_t,t,side='right')-1,0,len(sel_t)-1)]
            mask=(t>=a)&(t<=b)&(primary==record.multi_id);flags=v['control_mode_flags'][mask]
            for key,bit in [('ev_position',12),('ev_yaw',13),('ev_height',14),('gps',2),('mag_heading',4),('mag_3d',5)]:fusion_counts[key].extend((flags&(1<<bit))!=0)
            faults.extend(v['filter_fault_flags'][mask])
        summaries[name]=dict(ros_start_s=a,ros_end_s=b,position_error_truth=stats((true-rpos)[hit]),velocity_error_truth=stats((true_v-rvel)[hit]),
            position_error_estimate=stats((estimate-rpos)[hit]),velocity_error_estimate=stats((estimate_v-rvel)[hit]),
            estimation_position_bias=stats((estimate-true)[hit]),estimation_velocity_bias=stats((estimate_v-true_v)[hit]),attitude_bias_deg=stats(attitude_bias[hit]),
            attitude_response_error_deg=stats(response[hit]),instances=np.unique(selected).astype(int).tolist(),
            fusion_fraction={key:float(np.mean(value))for key,value in fusion_counts.items()},max_filter_fault_flags=int(max(faults,default=0)),
            estimate_consistency=consistency(lt,ep,lt,ev,a,b),truth_consistency=consistency(gr,gp,gr,gv,a,b),
            true_y_min_m=float(true[hit,1].min()),true_y_max_m=float(true[hit,1].max()),true_y_rms_m=float(np.sqrt(np.mean(true[hit,1]**2))))
    markers={}
    for name,t in [('initial',epoch),('virtual_contact',marker)]:
        r_p=np.array([0,0,1.])if name=='initial'else np.array(status['reference']['virtual_contact_position_enu'])
        r_v=np.zeros(3)if name=='initial'else np.array(status['reference']['virtual_contact_velocity_enu'])
        markers[name]=dict(ros_s=t,reference_p=r_p.tolist(),reference_v=r_v.tolist())
        for source,times,p,v in [('truth',gr,gp,gv),('estimate',lt,ep,ev)]:
            p0,v0=sample(times,p,[t])[0],sample(times,v,[t])[0]
            markers[name][source]=dict(position=p0.tolist(),velocity=v0.tolist(),position_error=(p0-r_p).tolist(),velocity_error=(v0-r_v).tolist(),
                                      position_error_norm=float(np.linalg.norm(p0-r_p)),velocity_error_norm=float(np.linalg.norm(v0-r_v)))
    phase=[x for x in rows if x['phase']=='c5_precontact'];wall=np.array([float(x['monotonic_stamp'])for x in phase]);gaps=np.diff(wall)
    c5=(q>=epoch)&(q<=end);params=u.initial_parameters;thrmax=params['MPC_THR_MAX'];tiltmax=params['MPC_TILTMAX_AIR']
    actuator=d['actuator_controls_0'];at=actuator['timestamp']/1e6+offset;am=(at>=epoch)&(at<=end);collective=actuator['control[3]'][am]
    constraints=dict(thrust_setpoint_norm_max=float(thrust_norm[c5].max()),normalized_collective_min=float(collective.min()),normalized_collective_max=float(collective.max()),
        configured_MPC_THR_MAX=thrmax,configured_MPC_TILTMAX_AIR_deg=tiltmax,thrust_upper_limit_fraction=float(np.mean(thrust_norm[c5]>=thrmax-.001)),
        max_true_tilt_deg=float(tilt[c5].max()),tilt_above_configured_limit_fraction=float(np.mean(tilt[c5]>tiltmax)),units='normalized command; no measured newton thrust or real hardware capability claim')
    if 'multirotor_motor_limits'in d:
        sat=d['multirotor_motor_limits'];tm=sat['timestamp']/1e6+offset;sm=(tm>=epoch)&(tm<=end)
        constraints['raw_mixer_saturation_status_values']=np.unique(sat['saturation_status'][sm]).astype(int).tolist()
    events=[dict(ros_s=float(sel_t[i]),relative_c5_s=float(sel_t[i]-epoch),primary=int(selector['primary_instance'][i]))for i in np.r_[0,np.flatnonzero(np.diff(selector['primary_instance']))+1]]
    link=None if gps else external_link(u,bag,offset,epoch,end)
    baseline=json.loads((root.parent/'px4_estimator_validation_20261015/analysis_final/px4_parameters.json').read_text())
    changes={key:[baseline[key],value]for key,value in params.items()if key in baseline and baseline[key]!=value}
    matrices=dict(reference_p=rpos,reference_v=rvel,reference_a=racc,truth_p=true,truth_v=true_v,truth_a_difference=true_acc,estimate_p=estimate,estimate_v=estimate_v,
                  truth_rpy=true_angles,estimate_rpy=est_angles,attitude_target_rpy=target_angles,attitude_bias_deg=attitude_bias,internal_v=internal_v,internal_a=internal_a)
    export_csv(out/'aligned.csv',np.c_[q,q-hs,q-epoch],['ros_s','relative_hover_s','relative_c5_s'],matrices)
    rawdir=out/'native_px4';rawdir.mkdir()
    interested=['vehicle_visual_odometry','vehicle_local_position','vehicle_attitude','vehicle_attitude_setpoint','trajectory_setpoint','vehicle_local_position_setpoint',
                'vehicle_rates_setpoint','rate_ctrl_status','actuator_controls_0','actuator_outputs','multirotor_motor_limits','estimator_selector_status','estimator_status',
                'estimator_status_flags','estimator_innovations','estimator_sensor_bias','sensor_combined','timesync_status']
    for record in u.data_list:
        if record.name not in interested:continue
        value=record.data;hit=(value['timestamp']/1e6+offset>=lo)&(value['timestamp']/1e6+offset<=hi);keys=list(value)
        with(rawdir/(record.name+'_'+str(record.multi_id)+'.csv')).open('w',newline='')as fp:
            writer=csv.writer(fp);writer.writerow(keys);writer.writerows(zip(*(value[key][hit]for key in keys)))
    result=dict(kind='GPS'if gps else'pose-only simulated mocap',source_run=str(run),ulog=str(ulg),source_csv_sha256=status['reference']['csv_sha256'],
        completed=status['completed'],armed_at_exit=status['armed_at_exit'],abort_reason=status['abort_reason'],strict_initialization=status['initial_steady_confirmation'],
        hover=hover,clocks=dict(ros_minus_hrt_s=offset,input_identity_matches=len(matches),match_span_s=float(np.ptp(matches[:,1]-matches[:,0])),timesync_offset_median_s=float(np.median(bag['sync'][-30:,2]))),
        coordinates=dict(world_to_map_enu_translation_m=translation.tolist(),native_estimate_origin=origin,attitude='NED/FRD; pose input FLU/ENU; no first-state anchoring'),
        windows=summaries,markers=markers,external_link=link,constraints=constraints,selector_events=events,
        parameter_changes_vs_gps_baseline=changes,ulog_dropout_count=len(u.dropouts),publish_mean_hz=float(1/gaps.mean()),publish_max_gap_s=float(gaps.max()),
        execution_error_s=status['execution_time_error_s'],bag_counts=bag['counts'],
        limitations=['One independent cold boot per measurement setting; not a noise-paired causal ranking.',
            'Ideal synthetic pose is not perfect EKF: inherited EV noise floors and IMU prediction remain.',
            'Truth acceleration is a finite difference of independent native-motion velocity on the explicit 100Hz grid.',
            'Full C5 includes precontact,continuous braking,terminal hold; all_offboard_flight additionally includes takeoff/hover/init, excludes autonomous landing.'])
    dump(out/'report.json',result);dump(out/'px4_parameters.json',params);dump(out/'parameter_events.json',u.changed_parameters)
    dump(out/'input_clock_matches.json',matches.tolist());make_plots(out,q,matrices,epoch,hs,marker,thrust_norm,tilt)
    print(json.dumps(dict(markers=markers,constraints=constraints,parameter_changes=changes),indent=2));return result


def make_plots(out,t,m,epoch,hover,contact,thrust,tilt):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    def decorate(axes,clock,show_hover=False):
        for ax in axes.flat:
            ax.axvline(epoch-clock,color='k',ls=':',label='C5 start');ax.axvline(epoch+1-clock,color='gray',ls=':',label='acceleration');ax.axvline(contact-clock,color='red',ls=':',label='virtual contact')
            if show_hover:ax.axvspan(5,10,color='green',alpha=.06);ax.axvspan(20,30,color='orange',alpha=.06)
            ax.grid(alpha=.2);ax.legend(fontsize=6);ax.set_xlabel('actual sim time relative to '+('hover'if show_hover else'C5')+' start s')
    fig,axes=plt.subplots(3,2,figsize=(14,10))
    for i,a in enumerate('xyz'):
        for j,key in enumerate(['p','v']):
            for label in ['reference','estimate','truth']:axes[i,j].plot(t-hover,m[label+'_'+key][:,i],label=label)
            axes[i,j].set_ylabel(a+(' position m ENU'if j==0 else' velocity m/s ENU'))
    decorate(axes,hover,True);fig.tight_layout();fig.savefig(out/'full_xyz.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(3,2,figsize=(14,10))
    for i in range(3):
        axes[i,0].plot(t-hover,m['attitude_bias_deg'][:,i],label=['roll','pitch','yaw'][i]+' estimate-truth deg')
        axes[i,1].plot(t-hover,(m['estimate_v']-m['truth_v'])[:,i],label='velocity '+'xyz'[i]+' estimate-truth m/s')
    decorate(axes,hover,True);fig.tight_layout();fig.savefig(out/'estimator_bias.png',dpi=150);plt.close(fig)
    c5=t>=epoch;fig,axes=plt.subplots(3,2,figsize=(14,10))
    for label,key in [('input','reference_v'),('internal target','internal_v'),('estimate','estimate_v'),('truth','truth_v')]:axes[0,0].plot(t[c5]-epoch,m[key][c5,0],label=label)
    for label,key in [('input','reference_a'),('internal target','internal_a'),('truth velocity difference','truth_a_difference')]:axes[0,1].plot(t[c5]-epoch,m[key][c5,0],label=label)
    axes[0,0].set_ylabel('X velocity m/s');axes[0,1].set_ylabel('X acceleration m/s2')
    for i in [0,1]:
        for label,key in [('attitude target','attitude_target_rpy'),('estimate','estimate_rpy'),('truth','truth_rpy')]:axes[1,i].plot(t[c5]-epoch,m[key][c5,i],label=label)
        axes[1,i].set_ylabel(['roll','pitch'][i]+' deg NED/FRD')
    axes[2,0].plot(t[c5]-epoch,thrust[c5],label='normalized thrust target');axes[2,1].plot(t[c5]-epoch,tilt[c5],label='true tilt deg')
    decorate(axes,epoch);fig.tight_layout();fig.savefig(out/'control_chain.png',dpi=150);plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['interface','flight','gps']);p.add_argument('run',type=Path);p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.mode=='interface':interface(a.run.resolve())
    else:flight(a.run.resolve(),a.mode=='gps',a.output)
