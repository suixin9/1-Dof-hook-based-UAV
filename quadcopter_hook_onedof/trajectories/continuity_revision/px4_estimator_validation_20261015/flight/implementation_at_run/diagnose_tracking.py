"""Read-only bag/ULog diagnosis; every derived artifact goes to a NEW directory.

Use system Python (ROS Noetic + pyulog). Clock mapping uses identical received
setpoints and identical telemetry samples, never a fit minimizing tracking error.
ULog logging decimates setpoints (5 Hz) and states (10 Hz) on this v1.12 build;
the 100 Hz outgoing bag is retained, not mistaken for 100 Hz internal logging.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .analyze_tracking import interpolate_samples, metric


def array(data, keys):
    return np.column_stack([data[k] for k in keys])


def enu(data, kind='p'):
    keys = ['y', 'x', 'z'] if kind == 'p' else ['vy', 'vx', 'vz']
    values = array(data, keys).astype(float)
    values[:, 2] *= -1
    return values


def nearest_matches(source, target, source_t, target_t, threshold=2e-6):
    """Full vector identity matches, excluding static/repeated targets."""
    result = []
    for stamp, value in zip(source_t, source):
        if not np.all(np.isfinite(value)):
            continue
        distance = np.linalg.norm(target - value, axis=1)
        k = np.argmin(distance)
        if distance[k] < threshold:
            ties = np.flatnonzero(distance < threshold)
            if target_t[ties].ptp() < .025:
                result.append([stamp, target_t[k], distance[k]])
    return np.asarray(result).reshape(-1, 3)


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def analyze(flight, ulg, output):
    import rosbag
    from pyulog import ULog
    flight, ulg, output = map(Path, (flight, ulg, output))
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'diagnosis.json').exists():
        raise ValueError('Use a new analysis output directory')
    status = json.loads((flight / 'execution_status.json').read_text())
    with (flight / 'playback.csv').open() as f:
        all_rows = list(csv.DictReader(f))
    rows = [r for r in all_rows if float(r['trajectory_time']) >= 0 and r['phase'] in
            ('c5_precontact', 'forward_coast', 'continuous_brake', 'terminal_hold', 'complete')]
    t = np.array([float(r['trajectory_time']) for r in rows])
    ros = np.array([float(r['ros_stamp']) for r in rows])
    wall = np.array([float(r['monotonic_stamp']) for r in rows])
    rp = np.array([[float(r['ref_p_' + a]) for a in 'xyz'] for r in rows])
    rv = np.array([[float(r['ref_v_' + a]) for a in 'xyz'] for r in rows])
    ra = np.array([[float(r['ref_a_' + a]) for a in 'xyz'] for r in rows])
    u = ULog(str(ulg))
    topics = {d.name: d.data for d in u.data_list if d.multi_id == 0}
    write_json(output / 'ulog_inventory.json', [dict(name=d.name, instance=d.multi_id,
        count=len(d.data['timestamp']), fields=list(d.data)) for d in u.data_list])
    write_json(output / 'px4_parameters.json', u.initial_parameters)
    write_json(output / 'px4_parameter_changes.json', u.changed_parameters)
    write_json(output / 'px4_messages.json', [dict(hrt_s=m.timestamp/1e6, message=m.message) for m in u.logged_messages])
    bagdata = {}
    bagtopics = ['/hook_tip/reference', '/mavros/setpoint_raw/local', '/mavros/setpoint_raw/target_local',
                 '/mavros/local_position/pose', '/mavros/local_position/velocity_local']
    with rosbag.Bag(str(flight / 'flight.bag')) as bag:
        for name, m, receipt in bag.read_messages(topics=bagtopics):
            if hasattr(m, 'pose'):
                p = m.pose.position
                value = [p.x, p.y, p.z]
            elif hasattr(m, 'twist'):
                v = m.twist.linear
                value = [v.x, v.y, v.z]
            else:
                p, v, a = m.position, m.velocity, m.acceleration_or_force
                value = [p.x,p.y,p.z,v.x,v.y,v.z,a.x,a.y,a.z,m.yaw,m.type_mask,m.coordinate_frame]
            bagdata.setdefault(name, []).append([m.header.stamp.to_sec(), receipt.to_sec(), *value])
    bagdata = {k: np.array(v) for k, v in bagdata.items()}
    raw = bagdata['/mavros/setpoint_raw/local']; original = bagdata['/hook_tip/reference']
    sp = topics['trajectory_setpoint']; lp = topics['vehicle_local_position']; cp = topics['vehicle_local_position_setpoint']
    sp_t = sp['timestamp']/1e6; lp_t = lp['timestamp']/1e6; cp_t = cp['timestamp']/1e6
    motion = np.linalg.norm(enu(sp,'v'),axis=1) > .05
    matches = nearest_matches(np.c_[enu(sp),enu(sp,'v')][motion],raw[:,2:8],sp_t[motion],raw[:,0])
    if len(matches)<5:
        raise ValueError('Not enough exact input-setpoint identities to establish clocks')
    offset = np.median(matches[:,1]-matches[:,0])
    telemetry = bagdata['/mavros/local_position/pose']
    tm = nearest_matches(enu(lp),telemetry[:,2:5],lp_t,telemetry[:,0],1e-8)
    write_json(output / 'clock_matches.json',dict(input_setpoint_matches=matches.tolist(),
        telemetry_identity_matches=tm.tolist(), method='Identical six-component received P/V vectors; no error-minimizing lag fit',
        ros_minus_hrt_s=float(offset),setpoint_offset_range_s=np.ptp(matches[:,1]-matches[:,0]).item(),
        telemetry_offset_median_s=np.median(tm[:,1]-tm[:,0]).item() if len(tm) else None,
        telemetry_offset_range_s=np.ptp(tm[:,1]-tm[:,0]).item() if len(tm) else None,
        telemetry_match_note='No identical decimated log sample' if not len(tm) else 'Exact identity cross-check'))
    # ROS header time to hrt mapping is shared by incoming and outgoing data.
    query = ros - offset
    p,pok = interpolate_samples(ros,telemetry[:,0],telemetry[:,2:5])
    vt = bagdata['/mavros/local_position/velocity_local']
    v,vok = interpolate_samples(ros,vt[:,0],vt[:,2:5])
    valid = pok & vok
    ulp,ulk = interpolate_samples(query,lp_t,enu(lp))
    ulv,_ = interpolate_samples(query,lp_t,enu(lp,'v'))
    ula,_ = interpolate_samples(query,lp_t,array(lp,['ay','ax','az'])*[1,1,-1])
    cps,_ = interpolate_samples(query,cp_t,enu(cp,'v'))
    cap,_ = interpolate_samples(query,cp_t,array(cp,['acceleration[1]','acceleration[0]','acceleration[2]'])*[1,1,-1])
    tc = status['reference']['virtual_contact_time_s']; end = status['reference'].get('precontact_end_time_s',tc)
    pre = valid & (t <= end + 1e-9)
    pe,ve = p-rp,v-rv
    marker_ros = float(np.interp(tc,t,ros))
    mp,_=interpolate_samples([marker_ros],telemetry[:,0],telemetry[:,2:5])
    mv,_=interpolate_samples([marker_ros],vt[:,0],vt[:,2:5])
    points=[]
    for at in [0,1,1.5,2,2.5,3,tc,tc+.1,5.37,6,7.37]:
        if at > t[-1]+1e-4: continue
        i=int(np.argmin(abs(t-at)))
        points.append(dict(time_s=float(t[i]),position_error=pe[i].tolist(),velocity_error=ve[i].tolist(),
                           reference_position=rp[i].tolist(),actual_position=p[i].tolist(),reference_velocity=rv[i].tolist(),actual_velocity=v[i].tolist(),
                           internal_velocity_control_setpoint=cps[i].tolist(),internal_acceleration_control_setpoint=cap[i].tolist()))
    # Discrete integral decomposition covers the full C5 window; no removal of initial errors.
    it=t[pre]; integ=np.trapz(ve[pre],it,axis=0); displacement=pe[pre][-1]-pe[pre][0]
    x_onsets={str(level):float(t[np.flatnonzero(pre & (abs(pe[:,0])>level))[0]])
              if np.any(pre & (abs(pe[:,0])>level)) else None for level in (.05,.1,.2,.4)}
    mask=(lp_t>=query[0])&(lp_t<=query[-1])
    selector=topics['estimator_selector_status']; ids=np.r_[0,np.flatnonzero(np.diff(selector['primary_instance']))+1]
    switches=[]
    for i in ids:
        hr=float(selector['timestamp'][i]/1e6);rs=hr+offset
        switches.append(dict(hrt_s=hr,ros_s=rs,trajectory_s=rs-status['trajectory_epoch_ros'],primary_instance=int(selector['primary_instance'][i])))
    resets=[]
    for key in ['xy_reset_counter','z_reset_counter','vxy_reset_counter','vz_reset_counter','heading_reset_counter','ref_timestamp']:
        for i in np.flatnonzero(np.diff(lp[key]))+1:
            hr=float(lp_t[i]);rs=hr+offset
            resets.append(dict(field=key,hrt_s=hr,ros_s=rs,trajectory_s=rs-status['trajectory_epoch_ros'],
                value=float(lp[key][i]),delta={k:float(lp[k][i]) for k in lp if k.startswith('delta_')}))
    spwin=(sp_t>=query[0])&(sp_t<=query[-1]); cpwin=(cp_t>=query[0])&(cp_t<=query[-1])
    applied_matches=nearest_matches(np.c_[enu(sp),enu(sp,'v')][spwin],raw[:,2:8],sp_t[spwin],raw[:,0])
    expected=rv+(rp-ulp)*[u.initial_parameters['MPC_XY_P'],u.initial_parameters['MPC_XY_P'],u.initial_parameters['MPC_Z_P']]
    motor=topics['multirotor_motor_limits'];motorwin=(motor['timestamp']/1e6>=query[0])&(motor['timestamp']/1e6<=query[-1])
    saturation=motor['saturation_status'][motorwin]
    att=topics['vehicle_attitude_setpoint'];attwin=(att['timestamp']/1e6>=query[0])&(att['timestamp']/1e6<=query[-1])
    tilt=np.rad2deg(np.arccos(np.clip(np.cos(att['roll_body'][attwin])*np.cos(att['pitch_body'][attwin]),-1,1)))
    thrust=np.linalg.norm(array(cp,['thrust[0]','thrust[1]','thrust[2]'])[cpwin],axis=1)
    actuator=topics['actuator_controls_0'];awin=(actuator['timestamp']/1e6>=query[0])&(actuator['timestamp']/1e6<=query[-1])
    outputs=topics['actuator_outputs'];owin=(outputs['timestamp']/1e6>=query[0])&(outputs['timestamp']/1e6<=query[-1])
    hover=topics.get('hover_thrust_estimate');hover_events=[]
    if hover is not None:
        for i in np.r_[0,np.flatnonzero(np.diff(hover['valid'].astype(int)))+1]:
            rs=float(hover['timestamp'][i]/1e6+offset)
            value=float(hover['hover_thrust'][i])
            hover_events.append(dict(ros_s=rs,trajectory_s=rs-status['trajectory_epoch_ros'],valid=bool(hover['valid'][i]),hover_thrust=value if np.isfinite(value)else None))
    ground=topics.get('vehicle_local_position_groundtruth')
    if ground is not None:
        gp,_=interpolate_samples(query,ground['timestamp']/1e6,enu(ground))
        gv,_=interpolate_samples(query,ground['timestamp']/1e6,enu(ground,'v'))
    else: gp=gv=np.full_like(p,np.nan)
    # Groundtruth local origin differs from EKF. Only start-anchored drift is reported.
    result=dict(flight=str(flight.resolve()),ulog=str(ulg.resolve()),completed=status['completed'],
        clock_offset_ros_minus_hrt_s=float(offset),original_vs_outgoing_exact=bool(np.array_equal(original[:,np.r_[0,2:14]],raw[:,np.r_[0,2:14]])),
        outgoing_type_masks=np.unique(raw[:,12]).astype(int).tolist(),outgoing_frames=np.unique(raw[:,13]).astype(int).tolist(),
        outgoing_input_identity_count=len(applied_matches),outgoing_input_max_identity_error=float(applied_matches[:,2].max()),
        ignored_internal_acceleration_all_nan=bool(np.all(np.isnan(array(sp,['acceleration[0]','acceleration[1]','acceleration[2]'])[spwin]))),
        internal_acceleration_finite_xyz=np.sum(np.isfinite(array(sp,['acceleration[0]','acceleration[1]','acceleration[2]'])[spwin]),axis=0).astype(int).tolist(),
        start=points[0],snapshots=points,c5_position=metric(pe[pre]),c5_velocity=metric(ve[pre]),total_position=metric(pe[valid]),total_velocity=metric(ve[valid]),
        marker_position_error=(mp[0]-status['reference']['virtual_contact_position_enu']).tolist(),
        marker_velocity_error=(mv[0]-status['reference']['virtual_contact_velocity_enu']).tolist(),
        x_error_first_threshold_s=x_onsets,velocity_error_integral_xyz=integ.tolist(),position_error_change_xyz=displacement.tolist(),
        integral_residual_xyz=(displacement-integ).tolist(),
        stop_overshoot_x_m=float(p[:,0].max()-rp[-1,0]),stop_peak_time_s=float(t[np.argmax(p[:,0])]),
        internal_control_velocity_peak_xyz=np.max(abs(enu(cp,'v')[cpwin]),axis=0).tolist(),
        internal_control_formula_residual=metric(cps-expected),
        ulog_vs_bag_state_position=metric(ulp-p),ulog_vs_bag_state_velocity=metric(ulv-v),
        mixer_status_values=np.unique(saturation).astype(int).tolist(),
        mixer_saturation_sample_count=int(np.sum((saturation & ~1)!=0)),mixer_logged_sample_count=len(saturation),
        peak_commanded_tilt_deg=float(tilt.max()),peak_normalized_thrust=float(thrust.max()),
        actuator_control_peak_abs_roll_pitch_yaw_throttle=np.max(abs(array(actuator,['control[0]','control[1]','control[2]','control[3]'])[awin]),axis=0).tolist(),
        motor_output_range=[np.min(array(outputs,['output[0]','output[1]','output[2]','output[3]'])[owin],axis=0).tolist(),np.max(array(outputs,['output[0]','output[1]','output[2]','output[3]'])[owin],axis=0).tolist()],
        hover_thrust_estimate_validity_changes=hover_events,
        selector_changes=switches,estimator_resets=resets,
        local_origin_ref_timestamp_values=np.unique(lp['ref_timestamp'][mask]).astype(int).tolist(),
        local_origin_ref_lat_range=float(np.ptp(lp['ref_lat'][mask])),local_origin_ref_lon_range=float(np.ptp(lp['ref_lon'][mask])),
        local_origin_ref_alt_range_m=float(np.ptp(lp['ref_alt'][mask])),
        estimator_minus_truth_velocity=metric(v-gv) if ground is not None else None,
        estimator_minus_truth_start_anchored_position_drift=metric((p-gp)-(p-gp)[0]) if ground is not None else None,
        observed_frequency_hz=float(1/np.mean(np.diff(wall))),max_publish_gap_s=float(np.diff(wall).max()),
        execution_time_error_s=status.get('execution_time_error_s'),marker_ros_execution_time_error_s=marker_ros-status['trajectory_epoch_ros']-tc,
        limitations=['ULog setpoint/state decimation prevents packet-by-packet latency proof.',
                     'Processed velocity includes position feedback, not just input feedforward.',
                     'PX4 groundtruth and EKF origins are distinct; anchored drift is not absolute true-position error.',
                     'Sparse mixer status cannot exclude sub-log-interval saturation.'])
    # Save original timestamps alongside mapped hrt and all raw/derived comparisons.
    with (output/'time_series.csv').open('w',newline='')as f:
        w=csv.writer(f);groups=['ref_p','ref_v','ref_a','actual_p','actual_v','p_error','v_error','ulog_p','ulog_v','control_v','control_a','truth_p','truth_v','ulog_a']
        w.writerow(['trajectory_time','ros_time','mapped_hrt_time','valid']+[g+'_'+a for g in groups for a in'xyz'])
        for i in range(len(t)):
            w.writerow([t[i],ros[i],query[i],bool(valid[i]),*[z for ar in [rp,rv,ra,p,v,pe,ve,ulp,ulv,cps,cap,gp,gv,ula] for z in ar[i]]])
    with (output/'logged_input_vs_outgoing.csv').open('w',newline='')as f:
        w=csv.writer(f);w.writerow(['hrt_time','ros_outgoing_time','p_v_identity_error']+[k+'_'+a for k in('input_p','input_v','input_a','outgoing_p','outgoing_v','outgoing_a')for a in'xyz'])
        for hr,rs,error in applied_matches:
            i=np.argmin(abs(sp_t-hr));k=np.argmin(abs(raw[:,0]-rs))
            w.writerow([hr,rs,error,*enu(sp)[i],*enu(sp,'v')[i],*(array(sp,['acceleration[1]','acceleration[0]','acceleration[2]'])[i]*[1,1,-1]),*raw[k,2:11]])
    # Feedback target matches the PROCESSED setpoint, rather than raw trajectory input.
    feedback=bagdata['/mavros/setpoint_raw/target_local']
    fm=nearest_matches(np.c_[enu(cp),enu(cp,'v')],feedback[:,2:8],cp_t,feedback[:,0])
    result['feedback_processed_identity_matches']=len(fm)
    result['feedback_processed_max_identity_error']=float(fm[:,2].max()) if len(fm) else None
    fq=feedback[:,0]-offset
    fwindow=(fq>=query[0])&(fq<=query[-1])
    fcp,fvalid=interpolate_samples(fq,cp_t,enu(cp))
    fcv,_=interpolate_samples(fq,cp_t,enu(cp,'v'))
    fca,_=interpolate_samples(fq,cp_t,array(cp,['acceleration[1]','acceleration[0]','acceleration[2]'])*[1,1,-1])
    keep=fwindow&fvalid
    result['feedback_processed_position_interpolated_error']=metric(feedback[keep,2:5]-fcp[keep])
    result['feedback_processed_velocity_interpolated_error']=metric(feedback[keep,5:8]-fcv[keep])
    result['feedback_processed_acceleration_interpolated_error']=metric(feedback[keep,8:11]-fca[keep])
    with (output/'mavros_feedback_vs_internal.csv').open('w',newline='')as f:
        w=csv.writer(f);w.writerow(['ros_time','hrt_time']+[k+'_'+a for k in ('feedback_p','feedback_v','feedback_a','internal_p','internal_v','internal_a')for a in'xyz'])
        for i in np.flatnonzero(keep):w.writerow([feedback[i,0],fq[i],*feedback[i,2:11],*fcp[i],*fcv[i],*fca[i]])
    write_json(output/'feedback_matches.json',fm.tolist())
    write_json(output/'diagnosis.json',result)
    plot(output,t,rp,rv,ra,p,v,pe,ve,cps,cap,tc,end,result)
    print(json.dumps({k:result[k]for k in ['clock_offset_ros_minus_hrt_s','start','c5_position','c5_velocity','marker_position_error',
        'x_error_first_threshold_s','velocity_error_integral_xyz','integral_residual_xyz','stop_overshoot_x_m',
        'mixer_status_values','peak_commanded_tilt_deg','peak_normalized_thrust']},indent=2))
    return result


def plot(output,t,rp,rv,ra,p,v,pe,ve,cps,cap,tc,end,result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,3,figsize=(15,10))
    for i,a in enumerate('xyz'):
        axes[i,0].plot(t,rp[:,i],label='reference');axes[i,0].plot(t,p[:,i],label='PX4 estimate')
        axes[i,1].plot(t,rv[:,i],label='input velocity FF');axes[i,1].plot(t,cps[:,i],label='internal velocity target');axes[i,1].plot(t,v[:,i],label='estimate')
        axes[i,2].plot(t,ra[:,i],label='planned acceleration');axes[i,2].plot(t,cap[:,i],label='internal acceleration target')
        for j,unit in enumerate([' m',' m/s',' m/s²']):axes[i,j].set_ylabel(a+unit)
    decorate(axes,tc,end);fig.tight_layout();fig.savefig(output/'internal_external.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(3,2,figsize=(12,9))
    for i,a in enumerate('xyz'):
        axes[i,0].plot(t,pe[:,i],label='position error '+a);axes[i,1].plot(t,ve[:,i],label='velocity error '+a)
    decorate(axes,tc,end);fig.tight_layout();fig.savefig(output/'errors.png',dpi=160);plt.close(fig)


def decorate(axes,tc,end):
    for ax in axes.flat:
        for time,label in [(1,'C5 approach starts'),(tc,'virtual marker'),(end+.1,'brake starts'),(end+1.7,'reference stopped')]:
            ax.axvline(time,color='grey',ls=':',lw=.7,label=label)
        ax.grid(alpha=.2);ax.set_xlabel('trajectory time s');ax.legend(fontsize=6)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--flight',type=Path,required=True)
    parser.add_argument('--ulog',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();analyze(args.flight,args.ulog,args.output)
