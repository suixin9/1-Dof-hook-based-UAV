"""One-pair magnetic-reference comparison; no error-fitted time/bias shifts."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from .audit_estimator_inputs import rotate
from .estimator_validation_analysis import gazebo_quaternion_to_ned
from .xy_tracking_analysis import sample,dump


def get_run(root,analysis_name='analysis_final'):
    from pyulog import ULog
    result=json.loads((root/analysis_name/'estimator_validation.json').read_text())
    with(root/analysis_name/'aligned_observation_and_flight.csv').open()as f:table=list(csv.DictReader(f))
    data={k:np.array([float(r[k])for r in table])for k in table[0]}
    windows={}
    for name,w in result['windows'].items():
        t=data['ros_s'];lo,hi=w['ros_start_s'],w['ros_end_s'];mask=(t>=lo)&(t<=hi)
        y=data['truth_p_y'];yr=sample(t,y[:,None],[lo,hi])[:,0]
        windows[name]=dict(ros_start_s=lo,ros_end_s=hi,attitude=w['attitude_bias_deg'],velocity_bias=w['velocity_bias'],
            true_position_error=w['true_position_error'],estimated_position_error=w['estimated_position_error'],
            true_y=dict(start_m=float(yr[0]),end_m=float(yr[1]),change_m=float(yr[1]-yr[0]),mean_m=float(y[mask].mean()),max_abs_m=float(abs(y[mask]).max()),min_m=float(y[mask].min()),max_m=float(y[mask].max()),range_m=float(np.ptp(y[mask])),rms_m=float(np.sqrt(np.mean(y[mask]**2)))),
            estimated_y_consistency=w['estimate_consistency'],true_y_consistency=w['truth_consistency'],instances=w['estimator_instances'])
    marker={}
    for source in ['estimate','truth']:
        pe=np.array(result['marker'][source+'_p'])-result['marker']['reference_p']
        ve=np.array(result['marker'][source+'_v'])-result['marker']['reference_v']
        marker[source]=dict(position_error_xyz=pe.tolist(),position_error_norm=float(np.linalg.norm(pe)),velocity_error_xyz=ve.tolist(),velocity_error_norm=float(np.linalg.norm(ve)))
    u=ULog(result['ulog']);offset=result['clocks']['ros_minus_hrt_s']
    selectors=next(a.data for a in u.data_list if a.name=='estimator_selector_status');st=selectors['timestamp']/1e6+offset
    # Raw magnetic samples converted with TRUE attitude, never estimated attitude.
    mag=next(a.data for a in u.data_list if a.name=='sensor_mag'and a.multi_id==0)
    with(root/'flight/gazebo_truth.csv').open()as f:gt=list(csv.DictReader(f))
    gr=np.array([float(r['source_ros_s'])for r in gt]);gq=gazebo_quaternion_to_ned(np.array([[float(r['q_'+a])for a in'xyzw']for r in gt]))
    mt=mag['timestamp']/1e6+offset
    overlap=(mt>=gr[0])&(mt<=gr[-1]);mt=mt[overlap]
    world=rotate(sample(gr,gq,mt),np.c_[mag['x'],mag['y'],mag['z']][overlap])
    magnetic=np.c_[np.rad2deg(np.arctan2(world[:,1],world[:,0])),np.rad2deg(np.arctan2(world[:,2],np.linalg.norm(world[:,:2],axis=1))),np.linalg.norm(world,axis=1)]
    magstats={};fusion={}
    bits=dict(gps=2,mag_heading=4,mag_3d=5,mag_declination=6,baro_height=9,range_height=10,gps_height=11,mag_fault=18)
    for name,w in result['windows'].items():
        lo,hi=w['ros_start_s'],w['ros_end_s'];mask=(mt>=lo)&(mt<=hi)
        magstats[name]=dict(samples=int(mask.sum()),mean_decl_incl_strength=np.mean(magnetic[mask],axis=0).tolist(),std_decl_incl_strength=np.std(magnetic[mask],axis=0).tolist())
        flags=[];faults=[];innovation=[];devices={k:set()for k in ['accel_device_id','gyro_device_id','mag_device_id','baro_device_id']}
        for topic in u.data_list:
            if topic.name!='estimator_status':continue
            v=topic.data;t=v['timestamp']/1e6+offset
            primary=selectors['primary_instance'][np.clip(np.searchsorted(st,t,side='right')-1,0,len(st)-1)]
            hit=(t>=lo)&(t<=hi)&(primary==topic.multi_id)
            flags.extend(v['control_mode_flags'][hit]);faults.extend(v['filter_fault_flags'][hit]);innovation.extend(v['innovation_check_flags'][hit])
            for k in devices:devices[k].update(int(value)for value in v[k][hit])
        flags=np.array(flags,dtype=np.uint32)
        fusion[name]=dict(active_fraction={k:float(((flags&(1<<b))!=0).mean())for k,b in bits.items()},primary_devices={k:sorted(v)for k,v in devices.items()},max_fault_flags=int(max(faults,default=0)),max_innovation_check_flags=int(max(innovation,default=0)))
    gps=next(a.data for a in u.data_list if a.name=='vehicle_gps_position')
    return dict(windows=windows,marker=marker,magnetic=magstats,fusion=fusion,clocks=result['clocks'],coordinates=result['coordinates'],
        selector_events=result['selector_events'],strict_confirmation=result['strict_confirmation'],hover=result['hover'],
        c5_true_position_error=result['c5_true_position_error'],c5_true_velocity_error=result['c5_true_velocity_error'],
        completed=result['completed'],armed_at_exit=result['armed_at_exit'],gps_median_period_s=float(np.median(np.diff(gps['timestamp']))/1e6),
        source_csv_sha256=result['source_csv_sha256'],ulog_dropout_count=len(u.dropouts)),data


def compare(root,baseline,analysis_name='analysis_final',baseline_analysis='analysis_final'):
    out=root/'comparison';out.mkdir(exist_ok=False)
    runs={};tables={}
    for label,path,folder in [('baseline',baseline,baseline_analysis),('matched',root,analysis_name)]:runs[label],tables[label]=get_run(path,folder)
    pa=json.loads((baseline/baseline_analysis/'px4_parameters.json').read_text());pb=json.loads((root/analysis_name/'px4_parameters.json').read_text())
    common_changes={k:[pa[k],pb[k]]for k in pa.keys()&pb.keys()if pa[k]!=pb[k]}
    coverage={k:[pa.get(k),pb.get(k)]for k in pa.keys()^pb.keys()}
    output=dict(runs=runs,common_recorded_parameter_changes=common_changes,parameter_coverage_difference=coverage,
        same_reference=runs['baseline']['source_csv_sha256']==runs['matched']['source_csv_sha256'],
        limitations=['One independent startup each; distinct EKF selection and stochastic timing are confounders.',
            'Magnetic declination, inclination and strength lookup changed together as one reference-model factor; not an isolated declination perturbation.',
            'Same per-run geographic-origin conversion and input-identity clock mapping; no fitted phase or position alignment.',
            'Extra unarmed magnetic verification changes boot-to-arm history; durations recorded, not claimed identical noise realizations.'])
    dump(out/'magnetic_comparison.json',output)
    with(out/'window_summary.csv').open('w',newline='')as f:
        writer=csv.writer(f);writer.writerow(['run','window','roll_mean_deg','pitch_mean_deg','yaw_mean_deg','roll_rms_deg','pitch_rms_deg','yaw_rms_deg','vy_bias_mean_mps','vy_bias_rms_mps','true_y_start_m','true_y_end_m','true_y_max_abs_m','estimated_y_residual_m','true_y_residual_m','ekf_instances'])
        for label,run in runs.items():
            for name,w in run['windows'].items():
                writer.writerow([label,name,*w['attitude']['mean_xyz'],*w['attitude']['rmse_xyz'],w['velocity_bias']['mean_xyz'][1],w['velocity_bias']['rmse_xyz'][1],w['true_y']['start_m'],w['true_y']['end_m'],w['true_y']['max_abs_m'],w['estimated_y_consistency']['residual'][1],w['true_y_consistency']['residual'][1],str(w['instances'])])
    plots(out,tables,runs)
    print(json.dumps(dict(parameter_changes=common_changes,coverage=coverage,marker={k:v['marker']for k,v in runs.items()}),indent=2))


def plots(out,tables,runs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for kind in ['position','velocity','attitude']:
        fig,axes=plt.subplots(3,2,figsize=(15,10))
        for col,label in enumerate(['baseline','matched']):
            d=tables[label];t=d['relative_hover_s'];run=runs[label];c5=run['windows']['c5_precontact']['ros_start_s']-run['hover']['ros_start_s']
            end=run['windows']['c5_precontact']['ros_end_s']-run['hover']['ros_start_s']
            for i,a in enumerate('xyz'):
                ax=axes[i,col]
                if kind=='attitude':
                    for source in ['estimate','truth']:ax.plot(t,d[source+'_rpy_ned_deg_'+a],label=source)
                    unit=['roll','pitch','yaw'][i]+' deg NED/FRD'
                else:
                    suffix='p'if kind=='position'else'v'
                    for source in ['reference','estimate','truth']:ax.plot(t,d[source+'_'+suffix+'_'+a],label=source)
                    unit=a+(' m ENU'if kind=='position'else' m/s ENU')
                ax.axvspan(5,10,color='green',alpha=.07);ax.axvspan(20,30,color='orange',alpha=.07)
                ax.axvline(c5,color='k',ls=':',label='C5 start');ax.axvline(c5+1,color='gray',ls=':',label='acceleration');ax.axvline(end,color='red',ls=':',label='virtual contact')
                for event in run['selector_events']:
                    x=event['relative_hover_s']
                    if t[0]<=x<=t[-1]:ax.axvline(x,color='purple',lw=.7,alpha=.6)
                ax.set_title(label+' '+unit);ax.set_xlabel('actual sim time relative to observation start s');ax.grid(alpha=.2);ax.legend(fontsize=7)
        fig.tight_layout();fig.savefig(out/('full_'+kind+'.png'),dpi=150);plt.close(fig)
    fig,axes=plt.subplots(4,2,figsize=(15,12))
    for col,label in enumerate(['baseline','matched']):
        d=tables[label];run=runs[label];c5=run['windows']['c5_precontact']['ros_start_s']-run['hover']['ros_start_s']
        for i in range(4):
            ax=axes[i,col];key='attitude_error_deg_'+'xyz'[i]if i<3 else'velocity_bias_y'
            ax.plot(d['relative_hover_s'],d[key]);ax.axvline(c5,color='k',ls=':');ax.axvline(c5+3.67,color='red',ls=':')
            for e in run['selector_events']:
                if -6<=e['relative_hover_s']<=d['relative_hover_s'][-1]:ax.axvline(e['relative_hover_s'],color='purple',alpha=.5)
            ax.set_title(label+' '+(['Roll bias deg','Pitch bias deg','Yaw bias deg','Vy bias m/s'][i]));ax.set_xlabel('actual sim time relative to observation start s');ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'full_estimation_bias.png',dpi=150);plt.close(fig)
    plot_c5_errors(out,tables,runs)


def plot_c5_errors(out,tables,runs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,2,figsize=(14,10))
    for label,d in tables.items():
        t=d['relative_c5_s'];hit=(t>=0)&(t<=7.37)
        for i,a in enumerate('xyz'):
            for j,suffix in enumerate(['p','v']):
                ax=axes[i,j]
                for source,style in [('truth','-'),('estimate','--')]:
                    error=d[source+'_'+suffix+'_'+a]-d['reference_'+suffix+'_'+a]
                    ax.plot(t[hit],error[hit],ls=style,label=label+' '+source)
                ax.set_ylabel(a+(' position error m'if j==0 else' velocity error m/s'))
    for ax in axes.flat:
        ax.axvline(1,color='gray',ls=':',label='C5 acceleration');ax.axvline(3.67,color='red',ls=':',label='virtual contact')
        ax.axvline(3.77,color='orange',ls=':',label='braking starts');ax.axvline(5.37,color='green',ls=':',label='terminal hold')
        ax.set_xlabel('actual sim time relative to each recorded C5 start s');ax.grid(alpha=.2);ax.legend(fontsize=6)
    fig.tight_layout();fig.savefig(out/'c5_tracking_errors.png',dpi=150);plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--analysis-name',default='analysis_final');p.add_argument('--baseline-analysis',default='analysis_final')
    a=p.parse_args();compare(a.directory.resolve(),a.baseline.resolve(),a.analysis_name,a.baseline_analysis)
