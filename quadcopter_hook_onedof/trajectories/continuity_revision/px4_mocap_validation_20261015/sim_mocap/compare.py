"""Compare the frozen GPS baseline and four independent measurement settings."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from quadcopter_hook_onedof.sitl.xy_tracking_analysis import dump


def measurements(run,result):
    with(run/'data/bridge/measurements.csv').open()as fp:rows=list(csv.DictReader(fp))
    cfg=json.loads((run/'data/implementation_at_run/measurement_config.json').read_text())
    times=np.array([float(x['source_ros_s'])for x in rows]);age=np.array([float(x['delivery_age_s'])for x in rows])
    true=np.array([[float(x['truth_p_'+a])for a in'xyz']for x in rows])+cfg['world_to_map_enu_translation_m']
    observed=np.array([[float(x['measured_p_'+a])for a in'xyz']for x in rows]);error=observed-true
    bounds=result['windows']['c5_complete'];hit=(times>=bounds['ros_start_s'])&(times<=bounds['ros_end_s']);c5=times[hit]
    return dict(config=cfg,samples=len(rows),source_mean_hz=float(1/np.mean(np.diff(times))),max_source_gap_s=float(np.diff(times).max()),
                c5_source_mean_hz=float(1/np.mean(np.diff(c5))),c5_source_samples=len(c5),c5_source_gap_values_s=np.unique(np.round(np.diff(c5),6)).tolist(),
                delivery_age_median_s=float(np.median(age)),delivery_age_max_s=float(age.max()),
                injected_position_std_xyz_m=np.std(error,axis=0).tolist(),injected_position_rmse_norm_m=float(np.sqrt(np.mean(np.sum(error**2,axis=1)))))


def compare(root,output=None):
    out=Path(output)if output else root/'comparison';out.mkdir(exist_ok=False)
    sources=dict(GPS=root/'gps_baseline_analysis',ideal=root/'runs/ideal/analysis',rate_50hz=root/'runs/rate_50hz/analysis',delay_30ms=root/'runs/delay_30ms/analysis',noise_only=root/'runs/noise_only/analysis')
    results={};tables={}
    for name,path in sources.items():
        result=json.loads((path/'report.json').read_text());results[name]=result
        with(path/'aligned.csv').open()as fp:rows=list(csv.DictReader(fp))
        tables[name]={k:np.array([float(r[k])for r in rows])for k in rows[0]}
        if name!='GPS':result['measurement_quality']=measurements(root/'runs'/name,result)
        a,b=result['markers']['initial'],result['markers']['virtual_contact']
        result['x_error_formation']=dict(initial_truth_error_m=a['truth']['position_error'][0],virtual_truth_error_m=b['truth']['position_error'][0],
            dynamic_truth_error_increment_m=b['truth']['position_error'][0]-a['truth']['position_error'][0],
            initial_estimation_bias_m=a['estimate']['position'][0]-a['truth']['position'][0],virtual_estimation_bias_m=b['estimate']['position'][0]-b['truth']['position'][0])
        t=tables[name]['ros_s'];start=result['windows']['c5_precontact']['ros_start_s'];end=result['windows']['c5_precontact']['ros_end_s'];mask=(t>=start)&(t<=end);d=tables[name]
        result['x_control_chain']=dict(input_vs_internal_velocity_rmse_mps=float(np.sqrt(np.mean((d['reference_v_x'][mask]-d['internal_v_x'][mask])**2))),
            internal_vs_estimated_velocity_rmse_mps=float(np.sqrt(np.mean((d['internal_v_x'][mask]-d['estimate_v_x'][mask])**2))),
            internal_vs_true_velocity_rmse_mps=float(np.sqrt(np.mean((d['internal_v_x'][mask]-d['truth_v_x'][mask])**2))),
            mean_position_feedback_velocity_mps=float(np.mean(d['internal_v_x'][mask]-d['reference_v_x'][mask])),
            peak_internal_acceleration_x_mps2=float(d['internal_a_x'][mask].max()),peak_reference_acceleration_x_mps2=float(d['reference_a_x'][mask].max()),
            final_internal_velocity_x_mps=float(np.interp(end,t,d['internal_v_x'])),final_internal_acceleration_x_mps2=float(np.interp(end,t,d['internal_a_x'])),
            true_pitch_response_rmse_deg=result['windows']['c5_precontact']['attitude_response_error_deg']['rmse_xyz'][1])
    dump(out/'comparison.json',dict(runs=results,limitations=['One independent cold boot per setting; not a statistically powered or noise-paired ranking.',
        'Measurement-rate/delivery-delay/noise cases each vary only the declared measurement-source factor; EKF noise floors unchanged.',
        'No actual motion-capture hardware, hook contact or real FCU was involved.']))
    fields=['case','virtual_true_x_m','virtual_true_y_m','virtual_true_z_m','virtual_true_position_norm_m','virtual_true_velocity_norm_mps','precontact_true_position_rmse_m',
            'full_c5_true_position_rmse_m','all_offboard_true_position_rmse_m','precontact_estimation_position_rmse_m','precontact_estimation_velocity_rmse_mps','publish_hz','completed','armed_at_exit']
    with(out/'summary.csv').open('w',newline='')as fp:
        w=csv.writer(fp);w.writerow(fields)
        for name,result in results.items():
            marker=result['markers']['virtual_contact']['truth'];pre=result['windows']['c5_precontact']
            w.writerow([name,*marker['position_error'],marker['position_error_norm'],marker['velocity_error_norm'],pre['position_error_truth']['rmse_norm'],
                        result['windows']['c5_complete']['position_error_truth']['rmse_norm'],result['windows']['all_offboard_flight']['position_error_truth']['rmse_norm'],
                        pre['estimation_position_bias']['rmse_norm'],pre['estimation_velocity_bias']['rmse_norm'],result['publish_mean_hz'],result['completed'],result['armed_at_exit']])
    plots(out,tables)
    print((out/'summary.csv').read_text())


def plots(out,tables):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,2,figsize=(15,10))
    for name,d in tables.items():
        t=d['relative_c5_s'];mask=(t>=0)&(t<=7.37)
        for i,a in enumerate('xyz'):
            for j,k in enumerate(['p','v']):
                axes[i,j].plot(t[mask],(d['truth_'+k+'_'+a]-d['reference_'+k+'_'+a])[mask],label=name)
                axes[i,j].set_ylabel(a+(' real position error m'if j==0 else' real velocity error m/s'))
    decorate(axes);fig.tight_layout();fig.savefig(out/'physical_tracking_errors.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(3,2,figsize=(15,10))
    for name,d in tables.items():
        t=d['relative_c5_s'];mask=(t>=0)&(t<=3.67)
        for i,a in enumerate('xyz'):
            for j,k in enumerate(['p','v']):
                axes[i,j].plot(t[mask],(d['estimate_'+k+'_'+a]-d['truth_'+k+'_'+a])[mask],label=name)
                axes[i,j].set_ylabel(a+(' estimation position bias m'if j==0 else' estimation velocity bias m/s'))
    decorate(axes);fig.tight_layout();fig.savefig(out/'estimation_bias.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(3,2,figsize=(15,10))
    for col,name in enumerate(['GPS','ideal']):
        d=tables[name];t=d['relative_c5_s'];mask=(t>=0)&(t<=7.37)
        for label,key in [('reference','reference_v_x'),('PX4 internal target','internal_v_x'),('estimate','estimate_v_x'),('truth','truth_v_x')]:axes[0,col].plot(t[mask],d[key][mask],label=label)
        for label,key in [('reference','reference_a_x'),('PX4 internal target','internal_a_x'),('true velocity difference','truth_a_difference_x')]:axes[1,col].plot(t[mask],d[key][mask],label=label)
        for label,key in [('attitude target','attitude_target_rpy_y'),('estimate','estimate_rpy_y'),('truth','truth_rpy_y')]:axes[2,col].plot(t[mask],d[key][mask],label=label)
        axes[0,col].set_title(name+' X velocity m/s');axes[1,col].set_title(name+' X acceleration m/s2');axes[2,col].set_title(name+' Pitch deg NED/FRD')
    decorate(axes);fig.tight_layout();fig.savefig(out/'gps_vs_ideal_control_chain.png',dpi=150);plt.close(fig)


def decorate(axes):
    for ax in axes.flat:
        ax.axvline(1,color='gray',ls=':',label='C5 acceleration');ax.axvline(3.67,color='red',ls=':',label='virtual contact');ax.axvline(3.77,color='orange',ls=':',label='continuous brake')
        ax.set_xlabel('actual sim time relative to recorded C5 epoch s');ax.grid(alpha=.2);ax.legend(fontsize=6)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--output',type=Path);a=p.parse_args();compare(a.root.resolve(),a.output)
