"""Small frozen 2x2 native-reference pilot; independent historical replays.

No change to planners, controller, plant, selector or historical classification.
The four native references deliberately retain their own full postcontact shape.
"""
import copy
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from quadcopter_hook_onedof.analysis.mujoco_stage1_validation import (
    DEFAULT_OUTPUT as STAGE1,build_reference,rollout,write_json,boolean_episodes,
)
from quadcopter_hook_onedof.analysis.capture_diagnosis import engagement_events,trial_row,write_csv
from quadcopter_hook_onedof.analysis.trajectory_feasibility import digest

OUT=STAGE1.parent/'margin_c5_pilot_20261014'
CASES=('v1.5_r00','v1.5_r04','v1.75_r00','v1.75_r02')
CELLS={'A1':('legacy',0.),'A2':('c5_continuous',0.),'B1':('legacy',.01),'B2':('c5_continuous',.01)}


def historical_label(trace,first,planned):
    """Exactly preserve Phase-3 time comparisons and contact-only S definition."""
    from quadcopter_hook_onedof.tests.test_hook_capture_phase2 import _classify_outcome
    t=trace['t'];mask=(t>=planned)&(t<=planned+2.)
    tail=t>=max(t[-1]-.5,t[0])
    ratio=float(np.mean(trace['contact_present'][mask]))
    held=bool(np.mean(trace['contact_present'][tail])>.8)
    return dict(outcome=_classify_outcome(first,ratio,held),contact_fraction=ratio,held_at_end=held,
                definition='first contact exists AND planned-event +2s geometric fraction>=.8 AND last .5s fraction>.8')


def observe_rollout(ref,perturbation):
    original=mujoco.mj_step;logs=[];ground=[];times=[];ids={}
    cap=next(i for i,m in enumerate(ref['ctrl_type'])if'geom_load'in m)*.01
    def observed(model,data,*args,**kwargs):
        if not ids:
            ids.update({n:mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,n)for n in('hook0','hook1','load1')})
            ids['site']=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_SITE,'payload_hook_point')
        before=float(data.time);result=original(model,data,*args,**kwargs)
        times.append(before);ground_contact=False;contacts=[]
        for i in range(data.ncon):
            c=data.contact[i];a,b=[int(model.geom_bodyid[g])for g in(c.geom1,c.geom2)]
            if (a==0 and b in(ids['hook1'],ids['load1']))or(b==0 and a in(ids['hook1'],ids['load1'])):ground_contact=True
            if not cap-.1<=before<=cap+2.1:continue
            if not((a==ids['hook0']and b in(ids['hook1'],ids['load1']))or(b==ids['hook0']and a in(ids['hook1'],ids['load1']))):continue
            rot=data.xmat[ids['hook1']].reshape(3,3);origin=data.site_xpos[ids['site']]
            normal=c.frame.reshape(3,3)[0]*(1 if a==ids['hook0']else-1)
            force=np.zeros(6);mujoco.mj_contactForce(model,data,i,force)
            contacts.append(dict(geom_ids=[int(c.geom1),int(c.geom2)],point_world=c.pos.copy(),
                point_payload=rot.T@(c.pos-origin),normal_world=normal,normal_payload=rot.T@normal,
                distance_m=float(c.dist),wrench_contact=force))
        ground.append(ground_contact)
        if cap-.1<=before<=cap+2.1:logs.append(dict(geometry_time_s=before,detected_time_s=float(data.time),contacts=contacts))
        return result
    mujoco.mj_step=observed
    try:r,tr=rollout(ref,perturbation)
    finally:mujoco.mj_step=original
    # The unchanged rollout starts with one initialization mj_step.
    tr['payload_ground_contact']=np.asarray(ground[1:],dtype=bool)
    assert len(tr['payload_ground_contact'])==len(tr['t'])
    return r,tr,logs


def run_trial(tid,ref,pair,cell,policy):
    jp=OUT/'trials'/(tid+'.json');npz=jp.with_suffix('.npz')
    if jp.exists():
        r=json.loads(jp.read_text())
        if digest(npz)!=r['trace_sha256']:raise ValueError('Checkpoint trace changed')
        return r
    pert={k:np.asarray(v)if isinstance(v,list)else v for k,v in pair['perturbation'].items()}
    r,tr,logs=observe_rollout(ref,pert)
    r.update(trial_id=tid,pair_id=pair['pair_id'],method=CELLS[cell][0],
             target_speed_mps=pair['speed'],repeat=pair['repeat'],random_seed=pair['random_seed'],
             perturbation=pair['perturbation'],cell=cell,dp_z_m=CELLS[cell][1],post_policy=policy)
    r['historical_criterion']=historical_label(tr,r['first_contact'],r['planned_contact_time_s'])
    first=r['first_contact']
    r['events']=engagement_events(tr,first['solver_geometry_time_s'],r['planned_contact_time_s'])if first else None
    if first:
        mask=tr['state_t']>=first['solver_geometry_time_s']-1e-9
        e=boolean_episodes(tr['state_t'][mask],~tr['payload_ground_contact'][mask],.001)
        durable=[x for x in e if x['duration_s']>=.05-1e-9]
        r['ground_departure']=dict(candidate_s=durable[0]['start_s']if durable else None,
            confirmation_s=durable[0]['start_s']+.05 if durable else None,
            terminal_ground_contact_fraction=float(np.mean(tr['payload_ground_contact'][tr['t']>=tr['t'][-1]-.5])),
            note='ground-plane contact absence >=50ms; not a physical stand departure sensor')
    d=ref['flatness_debug'];cap=int(round(r['planned_contact_time_s']/.01))
    r['reference_audit']=dict(capture_hook_position=d['capture_tip_ref'],capture_hook_velocity=d['capture_velocity_ref'],
        capture_hook_acceleration=d['capture_acceleration_ref'],capture_quad_position=ref['pos_ref'][cap],
        min_native_vx=float(ref['vel_ref'][cap:,0].min()),durations=ref['durations'],
        source_post_policy=ref.get('common_post_policy'),start=ref['pos_ref'][0],end=ref['pos_ref'][-1])
    np.savez_compressed(npz,**tr);r['trace_file']=str(npz.resolve());r['trace_sha256']=digest(npz)
    if policy=='native'and cell in('A1','A2'):
        with np.load(STAGE1/'trials'/(pair['pair_id']+'_'+r['method']+'.npz'))as old:
            checks={k:bool(np.array_equal(tr[k],old[k]))for k in old.files}
        if not all(checks.values()):raise RuntimeError('Native Point differs from archived paired experiment')
        r['archived_point_trace_bitwise_match']=checks
    write_json(OUT/'contacts'/(tid+'.json'),logs);write_json(jp,r)
    print(tid,r['historical_criterion']['outcome'],r['capture']['outcome'],flush=True)
    return r


def reproduce_history():
    from quadcopter_hook_onedof.tests.run_phase3_final_evaluation import _build_full_reference
    from quadcopter_hook_onedof.tests.test_hook_capture_boundary_phase2 import ENTRY_NORMAL_PAYLOAD,ENTRY_TANGENT_PAYLOAD
    from quadcopter_hook_onedof.planning.retention_multispeed import SpeedPreservingCommand
    from quadcopter_hook_onedof.tests.phase3_final_protocol import perturbation_from_row
    from quadcopter_hook_onedof.tests.test_hook_capture_phase2 import run_reference_phase2
    package=STAGE1.parents[2];rows=list(csv.DictReader((package/'tests/data/phase3_final_outcomes.csv').open()))
    results=[]
    rotation=json.loads((STAGE1/'trials/v1.5_r00_legacy.json').read_text())['first_contact']['pre']['R_payload_hook']
    n=ENTRY_NORMAL_PAYLOAD/np.linalg.norm(ENTRY_NORMAL_PAYLOAD)
    tang=ENTRY_TANGENT_PAYLOAD-n*np.dot(ENTRY_TANGENT_PAYLOAD,n);tang/=np.linalg.norm(tang)
    basis=(n,tang);normal,tangent=[np.asarray(rotation)@v for v in basis]
    for v in(1.5,1.75):
        old=next(r for r in rows if float(r['task_approach_speed'])==v and r['method']=='HT-Offset'and int(r['repeat_index'])==0)
        path=OUT/'history'/f'v{v:g}_r00.json'
        if path.exists():results.append(json.loads(path.read_text()));continue
        ref=_build_full_reference('HT-Offset',v,SpeedPreservingCommand(v,.01,0,0),normal,tangent)
        features=run_reference_phase2(ref,perturbation=perturbation_from_row(old),case_id='history_reproduction',entry_basis_payload=basis)['features']
        keys=('first_contact_time','alpha_pre','dalpha_pre','alpha_peak','contact_ratio_after_hook','time_to_lock','escape_margin_end')
        delta={k:dict(historical=float(old[k]),current=float(features[k]),difference=float(features[k])-float(old[k]))for k in keys}
        result=dict(speed=v,saved_row=old,current_features=features,differences=delta,
            historical_outcome=old['outcome'],current_outcome=features['outcome'],runtime_mujoco=mujoco.__version__,
            post_policy=ref['common_post_policy'],entry='_build_full_reference -> run_reference_phase2',
            historical_runtime_unknown=True)
        write_json(path,result);results.append(result)
        print('Historical reproduction',v,old['outcome'],features['outcome'],flush=True)
    return results


def analyze(records,history):
    rows=[]
    for r in records:
        row=trial_row(r);row.update(cell=r['cell'],dp_z_m=r['dp_z_m'],post_policy=r['post_policy'],
            historical_outcome=r['historical_criterion']['outcome'],stage1_outcome=r['capture']['outcome'],
            lock_delay_s=r['events']['lock_delay_s'],eng_candidate_delay_s=r['events']['engagement_delay_s'],
            eng_confirmation_s=r['events']['t_eng_confirmation_s'],ground_departure_candidate_s=r['ground_departure']['candidate_s'],
            alpha_peak=r['metrics']['post_contact']['alpha_peak_rad'],
            thrust_peak_n=r['metrics']['thrust_peak_n'],pitch_saturation_s=r['metrics']['saturation_seconds_per_actuator'][2])
        rows.append(row)
    write_csv(OUT/'pilot_trials.csv',rows)
    for pid in CASES:
        fig,axes=plt.subplots(3,2,figsize=(13,10))
        for r in records:
            if r['pair_id']!=pid:continue
            with np.load(r['trace_file'])as tr:
                tc=r['first_contact']['solver_geometry_time_s'];x=tr['state_t']-tc;end=tr['t']-tc
                label=r['cell']+(' historical post'if r['post_policy']!='native'else'')
                axes[0,0].plot(end,tr['alpha'],label=label)
                axes[0,1].step(x,tr['contact_present'],where='post',label=label)
                axes[1,0].plot(x,tr['lock_margin'],label=label)
                axes[1,1].plot(end,tr['qpos'][:,10],label=label)
                axes[2,0].plot(x,tr['controller_command'][:,0],label=label)
                axes[2,1].plot(x,tr['actuator_force'][:,2],label=label)
        for ax,label in zip(axes.flat,('alpha rad','geometric contact','XZ lock margin m','payload root z m','thrust N','actual pitch torque Nm')):
            ax.set(xlim=(-.05,2.1),xlabel='time after first solver geometry s',ylabel=label);ax.legend(fontsize=6);ax.grid(alpha=.2)
        fig.suptitle(pid+'; full native plans, not isolated precontact factor')
        fig.tight_layout();fig.savefig(OUT/'figures'/(pid+'.png'),dpi=170);plt.close(fig)
    table=[]
    for pid in CASES:
        for r in records:
            if r['pair_id']!=pid:continue
            e=r['events'];table.append(f'| {pid} | {r["cell"]} | {r["post_policy"]} | {r["historical_criterion"]["outcome"]} | {r["capture"]["outcome"]} | {r["first_contact"]["solver_geometry_time_s"]:.3f} / {r["first_contact"]["detected_time_s"]:.3f} | {"未满足"if e["engagement_delay_s"]is None else format(e["engagement_delay_s"]*1000,".0f")} | {r["metrics"]["post_contact"]["alpha_peak_rad"]:.3f} |')
    (OUT/'pilot_table.md').write_text('| case | cell | post | 历史判据 | Stage1判据 | 几何/检测tc s | eng候选延迟ms | alpha峰rad |\n|---|---|---|---|---|---|---:|---:|\n'+'\n'.join(table)+'\n')
    write_json(OUT/'results.json',dict(records=records,historical_reproductions=history,
        native_trials=16,legacy_margin_post_policy_checks=4,historical_original_entry_cases=2,
        historical_original_entry_integrations=4,random_trials_started=0))


def main():
    for folder in('trials','contacts','history','figures'):(OUT/folder).mkdir(exist_ok=True,parents=True)
    source=json.loads((STAGE1/'manifest.json').read_text());pairs=[p for p in source['pairs']if p['pair_id']in CASES]
    hashes={str(p):digest(p)for p in [*Path('quadcopter_hook_onedof/planning').glob('*.py'),
        *Path('quadcopter_hook_onedof/ctrl').glob('*.py'),Path('quadcopter_hook_onedof/assets/hook_scenario.xml'),Path(__file__)]}
    manifest=dict(cases=pairs,cells=CELLS,mujoco=mujoco.__version__,source_sha256=hashes,
        policy='native full plans first; historical policy applied ONLY to legacy Margin in separate comparisons',
        no_retention=True,no_speed_reduction=True,seed_is_not_used_to_regenerate_perturbations=True)
    path=OUT/'manifest.json'
    if path.exists()and json.loads(path.read_text())!=json.loads(json.dumps(manifest)):raise RuntimeError('Manifest changed')
    write_json(path,manifest)
    history=reproduce_history();records=[]
    from quadcopter_hook_onedof.planning.post_capture_policy import apply_common_post_capture_policy
    for pair in pairs:
        for cell,(method,dz)in CELLS.items():
            config=copy.deepcopy(source['config']);config['planner']['capture_z_offset']=dz
            config['planner']['capture_velocity']=[pair['speed'],0,0]
            ref=build_reference(config,pair['speed'],method)
            assert np.linalg.norm(ref['flatness_debug']['capture_velocity_ref'])==pair['speed']
            records.append(run_trial(pair['pair_id']+'_'+cell,ref,pair,cell,'native'))
        # Separate policy comparison uses existing historical legacy construction.
        config=copy.deepcopy(source['config']);config['planner']['capture_z_offset']=.01
        ref=apply_common_post_capture_policy(build_reference(config,pair['speed'],'legacy'))
        records.append(run_trial(pair['pair_id']+'_B1_historical_post',ref,pair,'B1','historical_common_0.7_3.0'))
    analyze(records,history)


if __name__=='__main__':main()
