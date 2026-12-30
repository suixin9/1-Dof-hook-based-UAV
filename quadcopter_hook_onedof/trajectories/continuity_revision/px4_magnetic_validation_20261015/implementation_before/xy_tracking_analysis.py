"""Offline common-origin kinematic/control-chain audit of the saved XY trial.

No ROS node, setpoint publication, parameter update or new flight. All times
come from message identity/recorded clocks; no response-minimizing time shift.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from .analyze_tracking import interpolate_samples, metric
from .diagnose_tracking import array, enu, nearest_matches

R_EARTH=6371000.0
GRAVITY=9.80665


def project(lat,lon,origin_lat,origin_lon):
    """PX4 spherical azimuthal-equidistant map projection, N/E metres."""
    lat,lon=np.deg2rad(lat),np.deg2rad(lon)
    p0,l0=np.deg2rad([origin_lat,origin_lon]);dl=lon-l0
    arg=np.clip(np.sin(p0)*np.sin(lat)+np.cos(p0)*np.cos(lat)*np.cos(dl),-1,1)
    c=np.arccos(arg);k=np.ones_like(c);np.divide(c,np.sin(c),out=k,where=abs(c)>1e-12)
    n=R_EARTH*k*(np.cos(p0)*np.sin(lat)-np.sin(p0)*np.cos(lat)*np.cos(dl))
    e=R_EARTH*k*np.cos(lat)*np.sin(dl)
    return np.column_stack([n,e])


def sample(t,values,query):
    t=np.asarray(t,dtype=float);query=np.atleast_1d(query)
    if query.min()<t[0]-1e-8 or query.max()>t[-1]+1e-8:raise ValueError('No extrapolation')
    values=np.asarray(values)
    return np.column_stack([np.interp(query,t,values[:,i])for i in range(values.shape[1])])


def cumulative(t,value):
    return np.vstack([np.zeros(value.shape[1]),np.cumsum(np.diff(t)[:,None]*(value[:-1]+value[1:])/2,axis=0)])


def integrate_native(t,value,start,end):
    if end<=start:raise ValueError('Invalid integration interval')
    nodes=np.r_[start,t[(t>start)&(t<end)],end]
    return np.trapz(sample(t,value,nodes),nodes,axis=0)


def consistency(pt,p,vt,v,start,end):
    delta=sample(pt,p,[end])[0]-sample(pt,p,[start])[0]
    integral=integrate_native(vt,v,start,end)
    return dict(delta_position=delta.tolist(),velocity_integral=integral.tolist(),residual=(delta-integral).tolist())


def quaternion_observables(q):
    q=np.asarray(q,dtype=float);q=q/np.linalg.norm(q,axis=1)[:,None]
    w,x,y,z=q.T
    roll=np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y))
    pitch=np.arcsin(np.clip(2*(w*y-z*x),-1,1))
    yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
    body_z_ned=np.column_stack([2*(x*z+w*y),2*(y*z-w*x),1-2*(x*x+y*y)])
    # Gravity-based tilt acceleration proxy: assumes almost steady vertical force;
    # not an accelerometer measurement and not a calibrated thrust conversion.
    tilt=np.column_stack([-GRAVITY*body_z_ned[:,1]/body_z_ned[:,2],
                          -GRAVITY*body_z_ned[:,0]/body_z_ned[:,2],np.zeros(len(q))])
    return np.rad2deg(np.c_[roll,pitch,yaw]),tilt


def dump(path,data):path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def analyze(source,output):
    import rosbag
    from pyulog import ULog
    source,output=Path(source).resolve(),Path(output).resolve()
    output.mkdir(parents=True,exist_ok=True)
    if(output/'xy_analysis.json').exists():raise ValueError('Completed output exists; choose a new directory')
    flight=source/'horizontal_ff_flight';old=json.loads((source/'analysis_horizontal_ff/diagnosis.json').read_text())
    status=json.loads((flight/'execution_status.json').read_text());u=ULog(old['ulog'])
    d={x.name:x.data for x in u.data_list if x.multi_id==0}
    def tm(name):return d[name]['timestamp'].astype(float)/1e6
    lp=d['vehicle_local_position'];gt=d['vehicle_local_position_groundtruth'];gg=d['vehicle_global_position_groundtruth']
    cp=d['vehicle_local_position_setpoint'];sp=d['trajectory_setpoint']
    raw=[];pos=[];vel=[];sync=[]
    with rosbag.Bag(str(flight/'flight.bag'))as bag:
        for topic,m,receipt in bag.read_messages(topics=['/mavros/setpoint_raw/local','/mavros/local_position/pose','/mavros/local_position/velocity_local','/mavros/timesync_status']):
            if topic.endswith('/local'):
                p,v=m.position,m.velocity;raw.append([m.header.stamp.to_sec(),p.x,p.y,p.z,v.x,v.y,v.z])
            elif topic.endswith('/pose'):
                p=m.pose.position;pos.append([m.header.stamp.to_sec(),p.x,p.y,p.z])
            elif topic.endswith('/velocity_local'):
                v=m.twist.linear;vel.append([m.header.stamp.to_sec(),v.x,v.y,v.z])
            else:sync.append([receipt.to_sec(),m.estimated_offset_ns/1e9,m.round_trip_time_ms])
    raw,pos,vel,sync=map(np.asarray,(raw,pos,vel,sync))
    motion=np.linalg.norm(enu(sp,'v'),axis=1)>.05
    matches=nearest_matches(np.c_[enu(sp),enu(sp,'v')][motion],raw[:,1:7],tm('trajectory_setpoint')[motion],raw[:,0])
    offset=float(np.median(matches[:,1]-matches[:,0]))
    rows=list(csv.DictReader((flight/'playback.csv').open()))
    rows=[r for r in rows if float(r['trajectory_time'])>=0 and r['phase'] in ('c5_precontact','forward_coast','continuous_brake','terminal_hold','complete')]
    t=np.array([float(r['trajectory_time'])for r in rows]);ros=np.array([float(r['ros_stamp'])for r in rows]);hrt=ros-offset
    rp=np.array([[float(r['ref_p_'+a])for a in'xyz']for r in rows]);rv=np.array([[float(r['ref_v_'+a])for a in'xyz']for r in rows]);ra=np.array([[float(r['ref_a_'+a])for a in'xyz']for r in rows])
    contact=status['reference']['virtual_contact_time_s'];contact_ros=float(np.interp(contact,t,ros));contact_hrt=contact_ros-offset
    start,end=float(hrt[0]),float(hrt[-1])
    # A fixed common origin from recorded geographic references, never matching
    # first positions to conceal initial estimation bias.
    k=np.searchsorted(tm('vehicle_local_position'),start)
    origin=[float(lp[key][k])for key in ['ref_lat','ref_lon','ref_alt']]
    gk=np.searchsorted(tm('vehicle_local_position_groundtruth'),start)
    gt_origin=[float(gt[key][gk])for key in ['ref_lat','ref_lon','ref_alt']]
    origin_ne=project([gt_origin[0]],[gt_origin[1]],origin[0],origin[1])[0]
    translation=[float(origin_ne[1]),float(origin_ne[0]),gt_origin[2]-origin[2]]
    common_gt=enu(gt)+translation
    geographic_ne=project(gg['lat'],gg['lon'],origin[0],origin[1])
    geographic_gt=np.c_[geographic_ne[:,1],geographic_ne[:,0],gg['alt']-origin[2]]
    global_check=sample(tm('vehicle_global_position_groundtruth'),geographic_gt,tm('vehicle_local_position_groundtruth'))-common_gt
    estimate=sample(tm('vehicle_local_position'),enu(lp),hrt);estimate_v=sample(tm('vehicle_local_position'),enu(lp,'v'),hrt)
    true=sample(tm('vehicle_local_position_groundtruth'),common_gt,hrt);true_v=sample(tm('vehicle_local_position_groundtruth'),enu(gt,'v'),hrt)
    bag_p=sample(pos[:,0],pos[:,1:],ros);bag_v=sample(vel[:,0],vel[:,1:],ros)
    control_v=sample(tm('vehicle_local_position_setpoint'),enu(cp,'v'),hrt)
    control_a=sample(tm('vehicle_local_position_setpoint'),array(cp,['acceleration[1]','acceleration[0]','acceleration[2]'])*[1,1,-1],hrt)
    native_gt_v=enu(gt,'v');native_gt_a=np.gradient(native_gt_v,tm('vehicle_local_position_groundtruth'),axis=0,edge_order=2)
    # 0.2-second symmetric differences at the recorded ~10Hz rate. Quantized
    # velocities give a conservative ~0.1m/s² error scale. No trajectory smoothing.
    true_a=sample(tm('vehicle_local_position_groundtruth'),native_gt_a,hrt)
    attitudes={};tilt={}
    for name,label,prefix in [('vehicle_attitude','estimate','q'),('vehicle_attitude_groundtruth','truth','q'),('vehicle_attitude_setpoint','target','q_d')]:
        angles,proxy=quaternion_observables(array(d[name],[prefix+'['+str(i)+']'for i in range(4)]))
        attitudes[label]=sample(tm(name),angles,hrt);tilt[label]=sample(tm(name),proxy,hrt)
    rate_integral=sample(tm('rate_ctrl_status'),array(d['rate_ctrl_status'],['rollspeed_integ','pitchspeed_integ','yawspeed_integ']),hrt)
    thrust=sample(tm('vehicle_local_position_setpoint'),array(cp,['thrust[0]','thrust[1]','thrust[2]']),hrt)
    # Numerical proxy only: native position-controller derivative and velocity
    # integrator were NOT logged. Do not call this the actual internal integrator.
    native_est_derivative=np.gradient(enu(lp,'v'),tm('vehicle_local_position'),axis=0,edge_order=2)
    estimate_derivative=sample(tm('vehicle_local_position'),native_est_derivative,hrt)
    p_gain=np.array([u.initial_parameters['MPC_XY_VEL_P_ACC']]*2+[u.initial_parameters['MPC_Z_VEL_P_ACC']])
    d_gain=np.array([u.initial_parameters['MPC_XY_VEL_D_ACC']]*2+[u.initial_parameters['MPC_Z_VEL_D_ACC']])
    integral_proxy=control_a-ra*np.array([1,1,0])-p_gain*(control_v-estimate_v)+d_gain*estimate_derivative
    last_pre=np.flatnonzero(t<=contact)[-1]
    previous=dict(position_error_change_xyz=(bag_p[last_pre]-rp[last_pre]-bag_p[0]+rp[0]).tolist(),
        velocity_error_integral_xyz=np.trapz((bag_v-rv)[:last_pre+1],t[:last_pre+1],axis=0).tolist())
    previous['residual_xyz']=(np.array(previous['position_error_change_xyz'])-previous['velocity_error_integral_xyz']).tolist()
    # Compare every native data source using its real timestamp clock and an
    # identical interval, including the precise marker endpoint.
    native={}
    for name,pt,p,vt,v in [('px4_estimate',tm('vehicle_local_position'),enu(lp),tm('vehicle_local_position'),enu(lp,'v')),
        ('truth',tm('vehicle_local_position_groundtruth'),common_gt,tm('vehicle_local_position_groundtruth'),enu(gt,'v')),
        ('ros_estimate',pos[:,0]-offset,pos[:,1:],vel[:,0]-offset,vel[:,1:]),
        ('reference',hrt,rp,hrt,rv)]:
        native[name]={window:consistency(pt,p,vt,v,start,finish)for window,finish in [('precontact',contact_hrt),('full_playback',end)]}
    bias_p0=sample(tm('vehicle_local_position'),enu(lp),[start])[0]-sample(tm('vehicle_local_position_groundtruth'),common_gt,[start])[0]
    bias_p1=sample(tm('vehicle_local_position'),enu(lp),[contact_hrt])[0]-sample(tm('vehicle_local_position_groundtruth'),common_gt,[contact_hrt])[0]
    iv_est=np.array(native['px4_estimate']['precontact']['velocity_integral']);iv_true=np.array(native['truth']['precontact']['velocity_integral'])
    decomposed=np.array(native['truth']['precontact']['residual'])+(bias_p1-bias_p0)-(iv_est-iv_true)
    # Pointwise acceleration chain is a telescoping identity. Weighted integrals
    # expose compensation, attitude response and unmodelled-force contributions;
    # these are diagnostics, not isolated causal interventions.
    nodes=np.r_[hrt[hrt<contact_hrt],contact_hrt];tau=nodes-start;duration=contact_hrt-start
    pieces={'reference_minus_internal':ra-control_a,'internal_minus_target_tilt':control_a-tilt['target'],
        'target_minus_estimated_tilt':tilt['target']-tilt['estimate'],
        'estimated_minus_true_tilt':tilt['estimate']-tilt['truth'],'true_tilt_minus_true_acceleration':tilt['truth']-true_a}
    integrals={k:np.trapz((duration-tau)[:,None]*sample(hrt,v,nodes),nodes,axis=0).tolist()for k,v in pieces.items()}
    pre=(hrt<=contact_hrt);approach=pre&(t>=1)
    # Source-grounded drag proxy: fit ONE drag coefficient against logged true
    # attitude/velocity, with clock fixed; report data residual and assumptions.
    valid_drag=approach&(true_v[:,0]>.2)
    drag_residual=tilt['truth'][:,0]-true_a[:,0]
    coeff=float(np.dot(true_v[valid_drag,0],drag_residual[valid_drag])/np.dot(true_v[valid_drag,0],true_v[valid_drag,0]))
    drag_fit=metric((drag_residual[valid_drag]-coeff*true_v[valid_drag,0])[:,None])
    selector=d['estimator_selector_status'];selector_at_start=int(selector['primary_instance'][np.searchsorted(tm('estimator_selector_status'),start,side='right')-1])
    selected={a.name:a.data for a in u.data_list if a.multi_id==selector_at_start}
    ekf_summary={}
    for name,keys in [('estimator_innovations',['gps_hvel[0]','gps_hvel[1]','gps_hpos[0]','gps_hpos[1]']),
        ('estimator_status',['filter_fault_flags','innovation_check_flags','output_tracking_error[1]','output_tracking_error[2]']),
        ('estimator_sensor_bias',['accel_bias[0]','accel_bias[1]','accel_bias[2]'])]:
        dat=selected[name];mask=(dat['timestamp']/1e6>=start)&(dat['timestamp']/1e6<=contact_hrt)
        ekf_summary[name]={k:dict(mean=float(np.mean(dat[k][mask])),min=float(np.min(dat[k][mask])),max=float(np.max(dat[k][mask])))for k in keys}
    gps=d['vehicle_gps_position'];gps_t=tm('vehicle_gps_position');gps_v=array(gps,['vel_e_m_s','vel_n_m_s','vel_d_m_s'])*[1,1,-1]
    gps_pre=(gps_t>=start)&(gps_t<=contact_hrt)
    gps_vs_truth=gps_v[gps_pre]-sample(tm('vehicle_local_position_groundtruth'),enu(gt,'v'),gps_t[gps_pre])
    marker={}
    for label,values in [('reference_p',rp),('reference_v',rv),('estimated_p',estimate),('estimated_v',estimate_v),('truth_p',true),('truth_v',true_v),('control_v',control_v),('control_a',control_a)]:marker[label]=sample(hrt,values,[contact_hrt])[0].tolist()
    for key,label in [('estimate','estimated_p'),('truth','truth_p')]:marker[key+'_position_error']=(np.array(marker[label])-np.array(marker['reference_p'])).tolist()
    result=dict(source=str(source),flight=str(flight),ulog=old['ulog'],no_new_flight=True,clock=dict(ros_minus_hrt_s=offset,
        input_identity_matches=len(matches),offset_range_s=float(np.ptp(matches[:,1]-matches[:,0])),start_hrt_s=start,contact_hrt_s=contact_hrt,
        contact_ros_s=contact_ros,previous_quoted_last_precontact_s=float(t[last_pre]),wall_precontact_duration_s=float(t[last_pre]-t[0]),
        physical_precontact_duration_s=float(hrt[last_pre]-hrt[0]),
        sync_offset_median_s=float(np.median(sync[:,1])),sync_roundtrip_max_ms=float(np.max(sync[:,2]))),
        common_origin=dict(ekf_lat_lon_alt=origin,groundtruth_lat_lon_alt=gt_origin,truth_enu_translation_to_ekf=translation,
            method='Recorded geographic origins; no start-position anchoring; NE map projection cross-checked against global groundtruth',
            local_vs_global_truth_common_origin=metric(global_check)),
        marker=marker,reproduced_previous_wall_statistics=previous,native_consistency=native,
        consistency_decomposition=dict(truth_kinematic_residual=native['truth']['precontact']['residual'],
            position_estimation_bias_start=bias_p0.tolist(),position_estimation_bias_contact=bias_p1.tolist(),
            position_bias_change=(bias_p1-bias_p0).tolist(),velocity_bias_integral=(iv_est-iv_true).tolist(),
            residual_reconstructed=decomposed.tolist(),residual_observed=native['px4_estimate']['precontact']['residual']),
        bag_vs_ulog_position=metric(bag_p-estimate),bag_vs_ulog_velocity=metric(bag_v-estimate_v),
        estimate_minus_truth_position_precontact=metric((estimate-true)[pre]),estimate_minus_truth_velocity_precontact=metric((estimate_v-true_v)[pre]),
        attitude_estimate_minus_truth_deg_precontact=metric((attitudes['estimate']-attitudes['truth'])[pre]),
        attitude_target_minus_estimate_deg_approach=metric((attitudes['target']-attitudes['estimate'])[approach]),
        attitude_bias_mean_deg_precontact=np.mean((attitudes['estimate']-attitudes['truth'])[pre],axis=0).tolist(),
        gravity_tilt_estimate_minus_truth_mean_precontact=np.mean((tilt['estimate']-tilt['truth'])[pre],axis=0).tolist(),
        acceleration_chain_weighted_integrals_m=integrals,
        drag_proxy=dict(fitted_coefficient_per_s=coeff,fit_error_mps2=drag_fit,window='1s..contact and truth vx>0.2; no time shift',
            assumptions='g-based tilt proxy, no vertical-force correction; aerodynamic/model/sampling residual, not directly measured drag'),
        active_estimator_instance=selector_at_start,selected_ekf=ekf_summary,gps_minus_truth_velocity_at_receipt=metric(gps_vs_truth),
        rate_controller_integral_peak_abs=np.max(abs(rate_integral),axis=0).tolist(),
        inherited_actuator_checks={k:old[k]for k in ['peak_commanded_tilt_deg','peak_normalized_thrust','mixer_status_values','mixer_logged_sample_count','motor_output_range']},
        data_limits=['ULog groundtruth local/global position comes from HIL geographical integer fields, ~1.11cm north,~0.75cm east; speed truncated to1cm/s.',
            'No Gazebo model_states/joint speed bag or .state world recording in this flight; no exact rotor force reconstruction.',
            'Groundtruth timestamp_sample is0; use timestamp (PX4 receive HRT). Sub-update inter-source latency not independently logged.',
            'Native truth acceleration from velocity central difference at~10Hz: ~0.1m/s² quantization uncertainty; shape/trend only.',
            'Actual translational velocity integrator and filtered derivative are not logged. Integral proxy is not a measured internal state.'])
    dump(output/'xy_analysis.json',result);dump(output/'clock_identity_matches.json',matches.tolist())
    dump(output/'ulog_inventory.json',[dict(name=x.name,instance=x.multi_id,fields=list(x.data),count=len(x.data['timestamp']))for x in u.data_list])
    matrices=dict(reference_p=rp,reference_v=rv,reference_a=ra,estimate_p=estimate,estimate_v=estimate_v,
        truth_p=true,truth_v=true_v,truth_a_native_difference=true_a,control_v=control_v,control_a=control_a,
        target_rpy_ned_deg=attitudes['target'],estimate_rpy_ned_deg=attitudes['estimate'],truth_rpy_ned_deg=attitudes['truth'],
        target_tilt_proxy=tilt['target'],estimate_tilt_proxy=tilt['estimate'],truth_tilt_proxy=tilt['truth'],
        rate_integral=rate_integral,velocity_integral_proxy=integral_proxy,thrust_ned=thrust)
    export_csv(output/'aligned_full_playback.csv',np.c_[t,ros,hrt],['trajectory_time_s','ros_time_s','hrt_time_s'],matrices)
    for name,tt,pp,vv in [('truth',tm('vehicle_local_position_groundtruth'),common_gt,enu(gt,'v')),('estimate',tm('vehicle_local_position'),enu(lp),enu(lp,'v'))]:
        mask=(tt>=start-.2)&(tt<=end+.2)
        export_csv(output/(name+'_native_samples.csv'),tt[mask,None],['hrt_time_s'],dict(position_enu=pp[mask],velocity_enu=vv[mask]))
    integral_est=cumulative(hrt,estimate_v);integral_true=cumulative(hrt,true_v)
    export_csv(output/'kinematic_residual_timeseries.csv',np.c_[t,hrt],['trajectory_time_s','hrt_time_s'],
        dict(estimate_displacement=estimate-estimate[0],estimate_velocity_integral=integral_est,
            estimate_residual=estimate-estimate[0]-integral_est,truth_displacement=true-true[0],truth_velocity_integral=integral_true,
            truth_residual=true-true[0]-integral_true,position_bias_change=(estimate-true)-(estimate-true)[0],velocity_bias_integral=integral_est-integral_true))
    make_plots(output,t,matrices,contact,integral_est,integral_true)
    print(json.dumps({k:result[k]for k in ['common_origin','marker','consistency_decomposition','attitude_bias_mean_deg_precontact','drag_proxy','acceleration_chain_weighted_integrals_m']},indent=2))
    return result


def export_csv(path,t,fields,groups):
    with path.open('w',newline='')as f:
        w=csv.writer(f);w.writerow(fields+[k+'_'+a for k in groups for a in'xyz'])
        for i in range(len(t)):w.writerow([*t[i],*[v for group in groups.values()for v in group[i]]])


def make_plots(out,t,m,tc,ie,it):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    def decorate(axes):
        for ax in np.asarray(axes).flat:
            for x,label in [(1,'approach'),(tc,'virtual contact'),(3.77,'brake'),(5.37,'stop')]:ax.axvline(x,color='grey',ls=':',lw=.7,label=label)
            ax.grid(alpha=.25);ax.legend(fontsize=6);ax.set_xlabel('trajectory time s')
    fig,axes=plt.subplots(3,2,figsize=(13,10))
    for i,a in enumerate('xyz'):
        for label,key in [('reference','reference'),('PX4 estimate','estimate'),('Gazebo via HIL, common origin','truth')]:
            axes[i,0].plot(t,m[key+'_p'][:,i],label=label);axes[i,1].plot(t,m[key+'_v'][:,i],label=label)
        axes[i,0].set_ylabel(a+' position m');axes[i,1].set_ylabel(a+' velocity m/s')
    decorate(axes);fig.tight_layout();fig.savefig(out/'xyz_reference_estimate_truth.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(3,1,figsize=(12,10));i=1
    for label,key in [('reference','reference'),('estimate','estimate'),('true common-origin','truth')]:
        axes[0].plot(t,m[key+'_p'][:,i],label=label);axes[1].plot(t,m[key+'_v'][:,i],label=label)
    axes[2].plot(t,m['estimate_p'][:,i]-m['estimate_p'][0,i]-ie[:,i],label='estimate dp - integral(v)')
    axes[2].plot(t,m['truth_p'][:,i]-m['truth_p'][0,i]-it[:,i],label='truth dp - integral(v), quantized')
    axes[0].set_ylabel('Y position m');axes[1].set_ylabel('Y velocity m/s');axes[2].set_ylabel('kinematic residual m')
    decorate(axes);fig.tight_layout();fig.savefig(out/'y_motion_and_consistency.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(3,1,figsize=(12,10))
    for label,key in [('reference FF','reference_v'),('internal target','control_v'),('estimate','estimate_v'),('truth','truth_v')]:axes[0].plot(t,m[key][:,0],label=label)
    for label,key in [('reference','reference_a'),('internal target','control_a'),('true speed difference (~0.1 m/s² quantization)','truth_a_native_difference'),('true attitude tilt proxy','truth_tilt_proxy')]:axes[1].plot(t,m[key][:,0],label=label)
    for label,key in [('target','target_rpy_ned_deg'),('estimate','estimate_rpy_ned_deg'),('truth','truth_rpy_ned_deg')]:axes[2].plot(t,m[key][:,1],label=label)
    axes[0].set_ylabel('X velocity m/s');axes[1].set_ylabel('X acceleration m/s²');axes[2].set_ylabel('body pitch in NED deg')
    decorate(axes);fig.tight_layout();fig.savefig(out/'x_control_chain.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(3,2,figsize=(13,10))
    for i,a in enumerate(['roll','pitch','yaw']):
        for label,key in [('target','target_rpy_ned_deg'),('estimate','estimate_rpy_ned_deg'),('truth','truth_rpy_ned_deg')]:axes[i,0].plot(t,m[key][:,i],label=label)
        axes[i,0].set_ylabel(a+' deg, NED/FRD')
    axes[0,1].plot(t,np.linalg.norm(m['thrust_ned'],axis=1),label='normalized thrust command')
    for i,a in enumerate('xyz'):axes[1,1].plot(t,m['rate_integral'][:,i],label='rate integral '+a)
    for i,a in enumerate('xy'):axes[2,1].plot(t,m['velocity_integral_proxy'][:,i],label='velocity I/D residual proxy '+a+' (not logged I)')
    decorate(axes);fig.tight_layout();fig.savefig(out/'attitude_thrust_integral.png',dpi=160);plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--source',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();analyze(args.source,args.output)
