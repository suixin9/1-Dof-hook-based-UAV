"""Read-only historical/capture diagnosis. No trajectory or plant changes.

Run with python -m quadcopter_hook_onedof.analysis.capture_diagnosis.
The separate replay_contacts module supplements missing contact surface logs.
"""
import argparse
import csv
import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import spearmanr

from quadcopter_hook_onedof.analysis.mujoco_stage1_validation import (
    DEFAULT_OUTPUT as INPUT, boolean_episodes, build_reference, write_json,
)
from quadcopter_hook_onedof.analysis.trajectory_feasibility import digest

OUTPUT = INPUT.parent / 'capture_diagnosis_20261014'
METHODS = ('legacy', 'c5_continuous')
SPEEDS = (1., 1.25, 1.5, 1.75)


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def wilson(k, n):
    if not n:
        return [None, None]
    z = 1.959963984540054
    d = 1 + z*z/n
    c = (k/n + z*z/(2*n))/d
    a = z*np.sqrt(k/n*(1-k/n)/n + z*z/(4*n*n))/d
    return [float(c-a), float(c+a)]


def threshold_rows(rows):
    """Preserve the recorded comparison, also expose floating-point edge effects."""
    result = []
    for convention, key, tolerance in (
        ('recorded_raw_strict', 'et_detected_s', 0),
        ('detected_1ms_resolution', 'et_detected_s', 1e-9),
        ('solver_geometry_1ms_resolution', 'et_geometry_s', 1e-9),
    ):
        for subset in ('all_descriptive', 'random_only'):
            for near in (True, False):
                a = [r for r in rows if (subset != 'random_only' or r['repeat'] > 0)
                     and (abs(r[key]) <= .005+tolerance) == near]
                k = sum(r['success'] for r in a)
                result.append(dict(convention=convention, subset=subset, within_5ms=near,
                                   successes=k, trials=len(a), wilson_marginal=wilson(k, len(a)),
                                   dependence_note='two methods within a pair are dependent; marginal CI only'))
    return result


def engagement_events(trace, first, planned, window=.2):
    """Offline joint contact + projected-lock persistence, no change to success.

    Contact geometry and lock use the same pre-step state clock. Samples support
    [state_t[i], state_t[i]+dt); future confirmation occurs at start+window.
    This local episode condition may also occur in ultimately failed trials.
    """
    dt = float(np.median(np.diff(trace['state_t'])))
    t = trace['state_t']
    contact = trace['contact_present'].astype(bool)
    lock = trace['lock_margin'] > 0
    after = t >= first - 1e-9
    ce = boolean_episodes(t[after], contact[after], dt)
    le = boolean_episodes(t[after], lock[after], dt)
    joint = boolean_episodes(t[after], (contact & lock)[after], dt)
    eligible = [e for e in joint if e['duration_s'] >= window - 1e-9]
    candidate = eligible[0]['start_s'] if eligible else None
    gaps = [dict(start_s=a['end_s']+dt, end_s=b['start_s'],
                 duration_s=max(0., b['start_s']-a['end_s']-dt)) for a,b in zip(ce,ce[1:])]
    return dict(tc_geometry_s=first, tc_detected_s=first+dt,
                t_lock_s=le[0]['start_s'] if le else None,
                t_recontacts_s=[e['start_s'] for e in ce[1:]],
                t_eng_candidate_s=candidate,
                t_eng_confirmation_s=None if candidate is None else candidate+window,
                t_lift_planned_s=planned, t_lift_command_applied_s=planned+.001,
                lock_delay_s=None if not le else le[0]['start_s']-first,
                engagement_delay_s=None if candidate is None else candidate-first,
                lift_delay_s=planned-first, contact_episodes_geometry_clock=ce,
                contact_gaps_geometry_clock=gaps, lock_episodes_state_clock=le,
                joint_episodes_state_clock=joint,
                longest_contact_duration_s=max((e['duration_s'] for e in ce), default=0.),
                engagement_definition='contact AND projected XZ lock margin >0 continuously for 0.200 s; offline, not outcome',
                sample_resolution_s=dt)


def local_velocity(trace):
    # qpos rows are END states. Site arrays are BEGIN states. Shift quaternion
    # by one sample to obtain exactly the saved pre-state, then fixed hook yaw.
    q = trace['qpos'][:-1, 11:15]
    rot = Rotation.from_quat(np.roll(q, -1, axis=1)).as_matrix()
    hook_rot = rot @ Rotation.from_euler('z', -1.57).as_matrix()
    local = np.einsum('nji,nj->ni', hook_rot, trace['relative_velocity_world_before'][1:])
    # Rotated relative world velocity is NOT derivative of rotating coordinates.
    return trace['state_t'][1:], local


def trial_row(record):
    f = record['first_contact']; pre = f['pre']; metrics = record['metrics']
    pitch = Rotation.from_quat(np.roll(pre['quad_quat_wxyz'], -1)).as_euler('xyz')[1]
    return dict(trial_id=record['trial_id'], pair_id=record['pair_id'], method=record['method'],
        speed=record['target_speed_mps'], repeat=record['repeat'],
        success=record['capture']['outcome']=='sustained_capture',
        planned_s=record['planned_contact_time_s'], tc_detected_s=f['detected_time_s'],
        tc_geometry_s=f['solver_geometry_time_s'], et_detected_s=metrics['first_contact_delay_s'],
        et_geometry_s=f['solver_geometry_time_s']-record['planned_contact_time_s'],
        alpha_pre=pre['alpha'], dalpha_pre=pre['dalpha'], pitch_pre=pitch,
        vn_pre=f['relative_velocity_normal_mps'], vt_pre=f['relative_velocity_tangent_mps'],
        vt_magnitude_pre=f['relative_velocity_tangent_magnitude_mps'],
        first_impulse_ns=float(np.linalg.norm(f['first_step_impulse_world_ns'])),
        impulse_50ms_ns=metrics['immediate']['contact_impulse_vector_norm_ns'],
        impulse_2s_ns=metrics['post_contact']['contact_impulse_vector_norm_ns'],
        alpha_peak=metrics['post_contact']['alpha_peak_rad'],
        alpha_peak_delay_s=metrics['post_contact']['alpha_peak_time_after_contact_s'],
        hook_tip_vx_pre=pre['hook_tip_vel'][0],
        local_x_pre=pre['hook_tip_payload_frame'][0], local_y_pre=pre['hook_tip_payload_frame'][1],
        local_z_pre=pre['hook_tip_payload_frame'][2])


def rank_correlation(rows, x, y):
    a=np.array([r[x] for r in rows],dtype=float); b=np.array([r[y] for r in rows],dtype=float)
    if len(rows)<3 or np.ptp(a)==0 or np.ptp(b)==0:
        return None
    return float(spearmanr(a,b)[0])


def speed_statistics(rows):
    rows=[dict(r, abs_et_detected_s=abs(r['et_detected_s']), abs_et_geometry_s=abs(r['et_geometry_s'])) for r in rows]
    result={'threshold_groups':threshold_rows(rows), 'correlations':[], 'outcome_groups':[]}
    # No pooling of speeds. Within-speed combined data remain descriptive;
    # random-only bootstrap draws whole legacy/C5 pairs, preserving dependence.
    rng=np.random.default_rng(20261014)
    random=[r for r in rows if r['repeat']>0]; ids=sorted({r['pair_id'] for r in random})
    for method in ('within_speed_both_methods',)+METHODS:
        a=[r for r in rows if method=='within_speed_both_methods' or r['method']==method]
        ar=[r for r in random if method=='within_speed_both_methods' or r['method']==method]
        blocks={i:[r for r in ar if r['pair_id']==i] for i in ids}
        draws=rng.integers(0,len(ids),size=(400,len(ids)))
        for x in ('et_detected_s','abs_et_detected_s','et_geometry_s','abs_et_geometry_s'):
            for y in ('success','alpha_peak','vn_pre','vt_pre','alpha_pre','dalpha_pre','pitch_pre','first_impulse_ns'):
                estimates=[rank_correlation([r for j in draw for r in blocks[ids[j]]],x,y) for draw in draws]
                estimates=[v for v in estimates if v is not None and np.isfinite(v)]
                result['correlations'].append(dict(method=method,x=x,y=y,
                    spearman_all_descriptive=rank_correlation(a,x,y),
                    spearman_random_only=rank_correlation(ar,x,y),
                    random_pair_bootstrap_95_percentile=np.percentile(estimates,[2.5,97.5]).tolist() if estimates else None,
                    bootstrap_valid=len(estimates), bootstrap_draws=400,
                    note='exploratory multiple comparisons; no causal inference or universal cutoff'))
        for outcome in (True,False):
            b=[r for r in a if r['success']==outcome]
            result['outcome_groups'].append(dict(method=method,success=outcome,n=len(b),
                summaries={k:dict(median=float(np.median([r[k] for r in b])),
                    min=float(min(r[k] for r in b)), max=float(max(r[k] for r in b))) for k in
                    ('et_detected_s','abs_et_detected_s','alpha_pre','dalpha_pre','vn_pre','pitch_pre','alpha_peak')}
                    if b else {}))
    return result


def save(fig, out, name):
    fig.tight_layout();fig.savefig(out/'figures'/(name+'.png'),dpi=170);plt.close(fig)


def scatter_plots(rows,out):
    for speed in SPEEDS:
        a=[r for r in rows if r['speed']==speed]
        fig, axes=plt.subplots(3,3,figsize=(13,10))
        variables=('alpha_peak','vn_pre','vt_pre','alpha_pre','dalpha_pre','pitch_pre','first_impulse_ns','local_z_pre','success')
        for ax,y in zip(axes.flat,variables):
            for method,mark in zip(METHODS,('o','^')):
                for success,col in [(True,'#007c51'),(False,'#c53938')]:
                    b=[r for r in a if r['method']==method and r['success']==success]
                    ax.scatter([1000*abs(r['et_detected_s']) for r in b],[r[y] for r in b],
                               c=col,marker=mark,label=f'{method} {"S" if success else "E"}',alpha=.8)
            ax.axvline(5,color='grey',ls=':',label='5 ms exploratory')
            ax.set(xlabel='abs recorded detected timing error (ms)',ylabel=y)
        axes[0,0].legend(fontsize=7);fig.suptitle(f'{speed:g} m/s: outcome colors, method markers; nominal included')
        save(fig,out,f'speed_{speed:g}_timing_joint_states')
        fig,axes=plt.subplots(2,3,figsize=(12,7))
        for ax,(x,y) in zip(axes.flat,[('et_detected_s','alpha_peak'),('alpha_pre','dalpha_pre'),
            ('vn_pre','vt_pre'),('pitch_pre','dalpha_pre'),('first_impulse_ns','alpha_peak'),('local_y_pre','local_z_pre')]):
            for r in a:
                ax.scatter(r[x]*(1000 if x=='et_detected_s'else 1),r[y],
                    c='#007c51'if r['success']else'#c53938',marker='o'if r['method']=='legacy'else'^',alpha=.8)
            ax.set(xlabel=x+(' (ms)'if x=='et_detected_s'else''),ylabel=y)
        fig.suptitle(f'{speed:g} m/s: signed timing and joint pre-contact distributions')
        save(fig,out,f'speed_{speed:g}_signed_and_joint')
        fig,axes=plt.subplots(2,3,figsize=(12,7))
        for ax,key in zip(axes.flat,('et_detected_s','alpha_pre','dalpha_pre','vn_pre','first_impulse_ns','alpha_peak')):
            for pid in sorted({r['pair_id'] for r in a}):
                b={r['method']:r for r in a if r['pair_id']==pid};l,c=b['legacy'],b['c5_continuous']
                factor=1000 if key=='et_detected_s'else 1
                col='#007c51'if l['success']and c['success']else '#c53938'if not(l['success']or c['success'])else'#9967b6'
                ax.plot([0,1],[l[key]*factor,c[key]*factor],color=col,alpha=.65,marker='o',ms=3)
            ax.set(xticks=[0,1],xticklabels=['legacy','C5'],ylabel=key)
        fig.suptitle(f'{speed:g} m/s paired changes; purple = outcome flip')
        save(fig,out,f'speed_{speed:g}_paired_changes')


def reference_audit(config,out):
    result=[]
    for speed in SPEEDS:
        for method in METHODS:
            ref=build_reference(config,speed,method);d=ref['flatness_debug']
            cap=next(i for i,m in enumerate(ref['ctrl_type'])if'geom_load'in m)
            result.append(dict(speed=speed,method=method,durations_theoretical=ref['durations'],
                sampled_boundary_times_s=[i*.01 for i in range(1,len(ref['ctrl_type']))if ref['ctrl_type'][i]!=ref['ctrl_type'][i-1]],
                planned_contact_s=cap*.01,start_quad=ref['pos_ref'][0],start_hook=d['hook_pos_ref'][0],
                end_quad=ref['pos_ref'][-1],capture_hook=d['capture_tip_ref'],capture_hook_velocity=d['capture_velocity_ref'],
                capture_quad_velocity_sample=ref['vel_ref'][cap],capture_quad_acceleration_sample=ref['acc_ref'][cap],
                max_quad_acceleration=float(np.linalg.norm(ref['acc_ref'],axis=1).max()),
                peak_virtual_cable_horizontal=float(np.linalg.norm(d['cable_dir_ref'][:,:2],axis=1).max())))
    write_json(out/'reference_parameter_audit.json',result)
    refs=[build_reference(config,1.5,m)for m in METHODS]
    fig,axes=plt.subplots(4,3,figsize=(14,11))
    for ref,method,col in zip(refs,METHODS,('tab:blue','tab:orange')):
        t=np.arange(len(ref['pos_ref']))*.01;d=ref['flatness_debug']
        for i,key in enumerate(('hook_pos_ref','hook_vel_ref','hook_acc_ref','cable_dir_ref')):
            for j in range(3):axes[i,j].plot(t,d[key][:,j],label=method,color=col);axes[i,j].set(ylabel=key+' xyz'[j+1])
    for ax in axes.flat:
        for t in (1,3.67,4.82):ax.axvline(t,color='grey',ls=':',lw=.8)
        ax.set_xlim(0,5.2);ax.set_xlabel('planned sample time (s)')
    axes[0,0].legend();save(fig,out,'c5_hook_and_virtual_cable')
    fig,axes=plt.subplots(3,3,figsize=(14,9))
    for ref,method,col in zip(refs,METHODS,('tab:blue','tab:orange')):
        t=np.arange(len(ref['pos_ref']))*.01
        for i,key in enumerate(('pos_ref','vel_ref','acc_ref')):
            for j in range(3):axes[i,j].plot(t,ref[key][:,j],label=method,color=col);axes[i,j].set(ylabel=key+' xyz'[j+1])
    for ax in axes.flat:
        for t in (1,3.67,4.82):ax.axvline(t,color='grey',ls=':',lw=.8)
        ax.set_xlim(0,5.2);ax.set_xlabel('planned sample time (s)')
    axes[0,0].legend();save(fig,out,'c5_quad_reference')


def actual_audit(out):
    fig,axes=plt.subplots(3,2,figsize=(13,10))
    summary=[]
    for method,col in zip(METHODS,('tab:blue','tab:orange')):
        r=json.loads((INPUT/'trials'/f'v1.5_r00_{method}.json').read_text())
        with np.load(INPUT/'trials'/f'v1.5_r00_{method}.npz') as tr:
            t=tr['state_t'];mask=(t>=3.35)&(t<=3.9)
            pre_alpha=np.r_[0,tr['alpha'][:-1]];pre_dalpha=np.r_[0,tr['dalpha'][:-1]]
            quat=np.roll(tr['quad_quat_wxyz'],-1,axis=1)
            pitch=Rotation.from_quat(quat).as_euler('xyz')[:,1]
            pre_pitch=np.r_[0,pitch[:-1]]
            ys=[pre_alpha,pre_dalpha,pre_pitch,tr['controller_command'][:,2],tr['hook_tip_vel_before'][:,0],tr['reference_acceleration'][:,0]]
            for ax,y,label in zip(axes.flat,ys,('pre alpha rad','pre dalpha rad/s','pre pitch rad','command pitch torque Nm','actual H vx m/s','reference Q ax m/s2')):
                ax.plot(t[mask],y[mask],c=col,label=method);ax.set(xlabel='absolute state/geometry time (s)',ylabel=label)
                ax.axvline(r['first_contact']['solver_geometry_time_s'],c=col,ls='--')
                ax.axvline(3.67,c='black',ls=':')
            zero=np.flatnonzero(tr['contact_present']>0)[0]
            pre_mask=t<r['first_contact']['solver_geometry_time_s']-1e-9
            saturation=tr['saturation'][pre_mask,2]>0
            summary.append(dict(method=method,first_contact=r['first_contact'],
                precontact_pitch_saturation_steps=int(saturation.sum()),
                precontact_pitch_saturation_times_s=t[pre_mask][saturation],
                last_precontact_10ms_alpha=pre_alpha[max(0,zero-10):zero+1],
                last_precontact_10ms_dalpha=pre_dalpha[max(0,zero-10):zero+1]))
    axes[0,0].legend();save(fig,out,'c5_actual_precontact_and_response')
    write_json(out/'nominal_precontact_response.json',summary)


def history_audit(out):
    package=INPUT.parents[2]; final=json.loads((package/'tests/results/final_protocol.json').read_text())
    hashes={k:dict(frozen=v,current=digest(Path(k)),matches=digest(Path(k))==v) for k,v in final['frozen_file_sha256'].items()}
    write_json(out/'historical_frozen_source_verification.json',dict(protocol=final,source_comparison=hashes))
    histories=[]
    for name in ('phase2c_four_method_rows','phase3_final_outcomes'):
        rows=list(csv.DictReader((package/'tests/data'/(name+'.csv')).open()))
        groups=sorted({(r.get('method_key',r.get('method')),float(r.get('task_approach_speed',r['speed'])))for r in rows})
        for method,speed in groups:
            b=[r for r in rows if r.get('method_key',r.get('method'))==method and float(r.get('task_approach_speed',r['speed']))==speed]
            histories.append(dict(source=name,method=method,speed=speed,n=len(b),successes=sum(r['outcome']=='sustained_capture'for r in b),
                locked_successes=sum(r.get('capture_mode')=='sustained_locked'for r in b),
                min_planned_contact_s=min(float(r.get('trajectory_event_time',r.get('hook_time','nan')))for r in b)))
    write_csv(out/'historical_capture_rates.csv',histories)
    old=pickle.load((package/'tests/data/simu_phase1_hook_tip_supplements.pickle').open('rb'))
    compact=old['robustness']['compact_results'][::3]
    manifest=json.loads((INPUT/'manifest.json').read_text())
    matched=[]
    for v in SPEEDS:
        pairs=[p for p in manifest['pairs']if p['speed']==v and p['repeat']>0]
        n=sum(all(np.array_equal(np.asarray(p['perturbation'][k]),np.asarray(c['perturbation'][k]))
            for k in c['perturbation'])for p,c in zip(pairs,compact))
        matched.append(dict(current_speed=v,old_speed=1.5,identical_draw_vectors_at_corresponding_repeat=n,total=15))
    old_ref=pickle.load((package/'tests/data/simu_phase1_hook_tip_flatness.pickle').open('rb'))['references'][2]
    current=build_reference(manifest['config'],1.5,'legacy')
    write_json(out/'phase1_reference_and_rng_audit.json',dict(
        corresponding_repeat_vector_matches=matched,
        nominal_flat_reference_bitwise_equal={k:bool(np.array_equal(old_ref[k],current[k]))for k in('pos_ref','vel_ref','acc_ref')},
        nominal_flat_reference_max_absolute_error={k:float(np.max(np.abs(old_ref[k]-current[k])))for k in('pos_ref','vel_ref','acc_ref')},
        phase1_robustness_summary=old['robustness']['summary'],
        phase1_speed_sweep=old['speed_sweep']['rows'],
        note='Same seed is not same perturbation: Stage-1 consumes successive 15-draw blocks across speeds'))


def analyze(out=OUTPUT):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);(out/'figures').mkdir(exist_ok=True)
    records=[json.loads(p.read_text())for p in sorted((INPUT/'trials').glob('*.json'))]
    records=[r for r in records if r['method']in METHODS]
    assert len(records)==128 and len({r['pair_id']for r in records})==64
    rows=[trial_row(r)for r in records];events=[];details=[]
    for r,row in zip(records,rows):
        path=INPUT/'trials'/(r['trial_id']+'.npz')
        if digest(path)!=r['trace_sha256']:raise ValueError('Archived trace checksum mismatch')
        with np.load(path)as tr:
            e=engagement_events(tr,row['tc_geometry_s'],row['planned_s']);e['trial_id']=r['trial_id'];e['outcome']=r['capture']['outcome']
            # displacement/following proxies, not proof of departure from a stand
            base=tr['qpos'][np.argmin(abs(tr['t']-row['tc_detected_s'])),10]
            tail=tr['t']>=tr['t'][-1]-.5
            e['payload_root_z_at_contact_m']=float(base)
            e['payload_root_z_peak_rise_m']=float(tr['qpos'][:,10].max()-base)
            e['payload_root_z_terminal_rise_m']=float(np.mean(tr['qpos'][tail,10])-base)
            e['terminal_relative_world_speed_rms_mps']=float(np.sqrt(np.mean(np.sum(tr['relative_velocity_world_before'][tail]**2,axis=1))))
            e['terminal_projected_lock_fraction']=float(np.mean(tr['lock_margin'][tail]>0))
            events.append({k:v for k,v in e.items()if not isinstance(v,(list,dict))});details.append(e)
    write_csv(out/'main_trial_joint_states.csv',rows);write_csv(out/'event_times.csv',events)
    write_json(out/'event_episodes.json',details)
    stats={f'{v:g}':speed_statistics([r for r in rows if r['speed']==v])for v in SPEEDS}
    write_json(out/'timing_sensitivity.json',stats)
    boundaries=[r for r in rows if abs(abs(r['et_detected_s'])-.005)<1e-9]
    write_json(out/'threshold_boundary_samples.json',boundaries)
    config=json.loads((INPUT/'manifest.json').read_text())['config']
    history_audit(out);reference_audit(config,out);actual_audit(out);scatter_plots(rows,out)
    write_json(out/'analysis_manifest.json',dict(input_dir=str(INPUT),main_trials=128,paired_cases=64,
        main_json_files=[r['trial_id']for r in records],extra_simulations_in_this_script=0,
        event_window_s=.2,bootstrap_seed=20261014,bootstrap_replicates=400,
        note='Original outcomes retained; engagement diagnostic does not replace capture success'))
    print('Diagnosis tables and plots:',out,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output-dir',type=Path,default=OUTPUT)
    analyze(parser.parse_args().output_dir)
