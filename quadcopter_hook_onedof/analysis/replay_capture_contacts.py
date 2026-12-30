"""Six deterministic independent replays, read-only contact instrumentation.

The existing rollout function executes unchanged. A process-local mj_step wrapper
observes solved contacts after each step; it restores mj_step in a finally block.
Every archived state, control, and force array must match bitwise before the
supplemental logs are accepted. Does not overwrite any Stage-1 file.
"""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from quadcopter_hook_onedof.analysis.mujoco_stage1_validation import (
    DEFAULT_OUTPUT as INPUT, build_reference, rollout, write_json,
)
from quadcopter_hook_onedof.analysis.capture_diagnosis import OUTPUT, local_velocity, save, write_csv
from quadcopter_hook_onedof.analysis.mujoco_stage1_validation import boolean_episodes

CASES=('v1.5_r00_legacy','v1.5_r00_c5_continuous',
       'v1.5_r04_legacy','v1.5_r04_c5_continuous',
       'v1.75_r00_legacy','v1.75_r00_c5_continuous')


def capsule_surface_gaps(model,data,hook_ids,payload_ids):
    """Exact capsule surface distance using finite segment closest points.

    Min of four endpoint projections and an interior/interior stationary point;
    parallel segments are covered by endpoint candidates. No collision solver.
    """
    a=np.repeat(hook_ids,len(payload_ids));b=np.tile(payload_ids,len(hook_ids))
    def endpoints(ids):
        axis=data.geom_xmat[ids].reshape(-1,3,3)[:,:,2]
        half=model.geom_size[ids,1,None]*axis
        return data.geom_xpos[ids]-half,data.geom_xpos[ids]+half
    p,p1=endpoints(a);q,q1=endpoints(b);u=p1-p;v=q1-q;w=p-q
    dot=lambda x,y:np.sum(x*y,axis=1)
    aa=dot(u,u);bb=dot(u,v);cc=dot(v,v);dd=dot(u,w);ee=dot(v,w)
    candidates=[]
    for point in (p,p1):
        frac=np.clip(dot(point-q,v)/cc,0,1)
        candidates.append(np.linalg.norm(point-(q+frac[:,None]*v),axis=1))
    for point in (q,q1):
        frac=np.clip(dot(point-p,u)/aa,0,1)
        candidates.append(np.linalg.norm(point-(p+frac[:,None]*u),axis=1))
    den=aa*cc-bb*bb;safe=np.where(abs(den)>1e-16,den,1.)
    s=(bb*ee-cc*dd)/safe;t=(aa*ee-bb*dd)/safe
    interior=np.linalg.norm(w+s[:,None]*u-t[:,None]*v,axis=1)
    interior[(abs(den)<=1e-16)|(s<0)|(s>1)|(t<0)|(t>1)]=np.inf
    candidates.append(interior)
    distances=np.min(candidates,axis=0)-model.geom_size[a,0]-model.geom_size[b,0]
    return float(distances.min())


def replay_one(trial_id,out):
    source=json.loads((INPUT/'trials'/(trial_id+'.json')).read_text())
    config=json.loads((INPUT/'manifest.json').read_text())['config']
    ref=build_reference(config,source['target_speed_mps'],source['method'])
    pert={k:np.asarray(v)if isinstance(v,list)else v for k,v in source['perturbation'].items()}
    planned=source['planned_contact_time_s'];logs=[];original_step=mujoco.mj_step
    ids={};geomids={};j1=j2=None

    def observed_step(model,data,*args,**kwargs):
        nonlocal j1,j2
        if not ids:
            ids.update({n:mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,n)for n in('hook0','hook1','load1')})
            ids['site']=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_SITE,'payload_hook_point')
            for n in('hook0','hook1'):geomids[n]=np.flatnonzero(model.geom_bodyid==ids[n])
            j1=np.empty((3,model.nv));j2=np.empty((3,model.nv))
        pre_t=float(data.time);pre_v=data.qvel.copy()
        result=original_step(model,data,*args,**kwargs)
        if pre_t<planned-.25 or pre_t>planned+2.1:return result
        # mj_step retains the solved pre-step geometry in xmat/site_xpos.
        rot=data.xmat[ids['hook1']].reshape(3,3).copy();origin=data.site_xpos[ids['site']].copy()
        contacts=[];ground=[]
        for i in range(data.ncon):
            c=data.contact[i];b1,b2=[int(model.geom_bodyid[g])for g in(c.geom1,c.geom2)]
            if (b1==0 and b2 in(ids['load1'],ids['hook1']))or(b2==0 and b1 in(ids['load1'],ids['hook1'])):
                ground.append(dict(geom_ids=[int(c.geom1),int(c.geom2)],distance_m=float(c.dist)))
            if not((b1==ids['hook0']and b2 in(ids['hook1'],ids['load1']))or
                   (b2==ids['hook0']and b1 in(ids['hook1'],ids['load1']))):continue
            hook_first=b1==ids['hook0'];normal=c.frame.reshape(3,3)[0].copy()*(1 if hook_first else-1)
            wrench=np.zeros(6);mujoco.mj_contactForce(model,data,i,wrench)
            force=c.frame.reshape(3,3).T@wrench[:3]*(-1 if hook_first else 1)
            hook_body=ids['hook0'];payload_body=b2 if hook_first else b1
            mujoco.mj_jac(model,data,j1,None,c.pos,hook_body)
            mujoco.mj_jac(model,data,j2,None,c.pos,payload_body)
            rel=(j1-j2)@pre_v;vn=float(rel@normal);tangent=rel-vn*normal
            contacts.append(dict(geom_ids=[int(c.geom1),int(c.geom2)],
                point_world=c.pos.copy(),point_payload=rot.T@(c.pos-origin),normal_payload=rot.T@normal,
                relative_surface_velocity_payload=rot.T@rel,relative_normal_speed=vn,
                tangential_relative_speed=float(np.linalg.norm(tangent)),distance_m=float(c.dist),
                world_force_on_hook=force,wrench_contact=wrench,impulse_world_ns=force*model.opt.timestep))
        logs.append(dict(geometry_time_s=pre_t,detected_time_s=float(data.time),contacts=contacts,
            ground_payload_contacts=ground,
            min_hook_hook_surface_distance_m=capsule_surface_gaps(model,data,geomids['hook0'],geomids['hook1'])))
        return result
    mujoco.mj_step=observed_step
    try:record,trace=rollout(ref,pert)
    finally:mujoco.mj_step=original_step
    with np.load(INPUT/'trials'/(trial_id+'.npz'))as archived:
        checks={k:bool(np.array_equal(trace[k],archived[k]))for k in trace}
    if not all(checks.values()):raise RuntimeError(f'Replay changed archived dynamics: {trial_id}: {checks}')
    payload=dict(trial_id=trial_id,runtime_mujoco=mujoco.__version__,
        matched_all_trace_arrays_bitwise=True,trace_match=checks,logs=logs,
        contact_point_note='geometric contact location is not a tracked material surface point')
    write_json(out/'replays'/(trial_id+'.json'),payload)
    return payload


def analyze_replay(payload,out):
    tid=payload['trial_id'];r=json.loads((INPUT/'trials'/(tid+'.json')).read_text());tc=r['first_contact']['solver_geometry_time_s']
    logs=payload['logs'];t=np.array([l['geometry_time_s']for l in logs]);contact=np.array([bool(l['contacts'])for l in logs])
    gaps=np.array([l['min_hook_hook_surface_distance_m']for l in logs]);points=[]
    for log in logs:
        for c in log['contacts']:points.append(dict(trial_id=tid,time_s=log['geometry_time_s'],
            geom_pair='-'.join(map(str,c['geom_ids'])),point_x=c['point_payload'][0],point_y=c['point_payload'][1],point_z=c['point_payload'][2],
            normal_x=c['normal_payload'][0],normal_y=c['normal_payload'][1],normal_z=c['normal_payload'][2],
            vt_contact_mps=c['tangential_relative_speed'],vn_contact_mps=c['relative_normal_speed'],
            force_norm_n=float(np.linalg.norm(c['world_force_on_hook'])),distance_m=c['distance_m']))
    write_csv(out/'replays'/(tid+'_contact_points.csv'),points)
    active=[p for p in points if p['force_norm_n']>.001]
    summary=dict(trial_id=tid,outcome=r['capture']['outcome'],
        archived_dynamics_match=True,first_contact_points=logs[np.flatnonzero(contact)[0]]['contacts'],
        early_gaps_peak_hook_surface_distance_m=float(np.max(gaps[(~contact)&(t>=tc)&(t<=tc+.2)]))
            if np.any((~contact)&(t>=tc)&(t<=tc+.2))else None,
        active_contact_tangent_speed_median_mps=float(np.median([p['vt_contact_mps']for p in active]))if active else None,
        contact_geom_pairs=sorted({p['geom_pair']for p in points}),
        same_pair_contact_paths=[])
    ground_free=np.array([not l['ground_payload_contacts']for l in logs])
    free_episodes=boolean_episodes(t[t>=tc-1e-9],ground_free[t>=tc-1e-9],.001)
    ground_departures=[e for e in free_episodes if e['duration_s']>=.05-1e-9]
    summary['ground_contact_absence_candidate_s']=ground_departures[0]['start_s']if ground_departures else None
    summary['ground_contact_absence_confirmation_s']=ground_departures[0]['start_s']+.05 if ground_departures else None
    summary['ground_departure_note']='absence of load/hook1-plane contacts for 50 ms; model has ground plane, no stand or sensor; may be a transient bounce'
    # Fragment same-pair paths at gaps, rather than joining unrelated contacts.
    for pair in summary['contact_geom_pairs']:
        ps=[p for p in points if p['geom_pair']==pair and p['time_s']<=tc+.25]
        segments=[];segment=[]
        for p in ps:
            if segment and p['time_s']-segment[-1]['time_s']>.0015:
                segments.append(segment);segment=[]
            segment.append(p)
        if segment:segments.append(segment)
        for seg in segments:
            if len(seg)<3:continue
            xyz=np.array([[p['point_x'],p['point_y'],p['point_z']]for p in seg])
            summary['same_pair_contact_paths'].append(dict(pair=pair,start_s=seg[0]['time_s'],end_s=seg[-1]['time_s'],
                samples=len(seg),point_path_length_m=float(np.linalg.norm(np.diff(xyz,axis=0),axis=1).sum()),
                net_point_displacement_m=float(np.linalg.norm(xyz[-1]-xyz[0])),
                median_tangential_relative_speed_mps=float(np.median([p['vt_contact_mps']for p in seg]))))
    with np.load(INPUT/'trials'/(tid+'.npz'))as tr:
        state=tr['state_t'];mask=(state>=tc-.04)&(state<=tc+.65)
        fig,axes=plt.subplots(3,2,figsize=(13,11));p=tr['relative_position_payload_before'][mask]
        axes[0,0].plot(p[:,0]*1000,p[:,2]*1000,c='black',lw=1,label='H-tip trajectory')
        axes[0,0].scatter(p[tr['contact_present'][mask]>0,0]*1000,p[tr['contact_present'][mask]>0,2]*1000,s=8,c='green',label='contact samples')
        axes[0,0].add_patch(Rectangle((5,-55),40,50,fill=False,ls='--',edgecolor='purple',label='projected analysis lock box'))
        axes[0,0].set(xlabel='payload-hook local x (mm)',ylabel='local z (mm)');axes[0,0].legend(fontsize=7)
        for pair in summary['contact_geom_pairs']:
            ps=[p for p in points if p['geom_pair']==pair and p['time_s']<=tc+.25]
            if not ps:continue
            axes[0,1].scatter([p['point_x']*1000 for p in ps],[p['point_z']*1000 for p in ps],s=8,label=pair)
        axes[0,1].set(xlabel='contact local x (mm)',ylabel='contact local z (mm)');axes[0,1].legend(fontsize=6)
        for i,axis in enumerate('xyz'):axes[1,0].plot(state[mask]-tc,tr['relative_position_payload_before'][mask,i]*1000,label=axis)
        axes[1,0].set(xlabel='time after first geometry (s)',ylabel='local H-tip position (mm)');axes[1,0].legend()
        tv,vl=local_velocity(tr);mv=(tv>=tc-.04)&(tv<=tc+.65)
        for i,axis in enumerate('xyz'):axes[1,1].plot(tv[mv]-tc,vl[mv,i],label=axis)
        axes[1,1].set(xlabel='time after first geometry (s)',ylabel='R_L^T (v_H-v_payload) m/s');axes[1,1].legend()
        axes[2,0].plot(tr['t'][mask]-tc,tr['alpha'][mask],label='alpha rad')
        axes[2,0].plot(tr['t'][mask]-tc,tr['dalpha'][mask],label='dalpha rad/s');axes[2,0].legend()
        axes[2,1].plot(state[mask]-tc,np.linalg.norm(tr['contact_force_world_on_hook'][mask],axis=1),label='net force N')
        axes[2,1].plot(state[mask]-tc,tr['contact_present'][mask],label='geometry contact')
        axes[2,1].plot(state[mask]-tc,(tr['lock_margin'][mask]>0)*.5,label='projected lock x0.5');axes[2,1].legend(fontsize=7)
        for ax in axes.flat[2:]:ax.axvline(r['planned_contact_time_s']-tc,color='grey',ls=':')
        fig.suptitle(f'{tid}: {r["capture"]["outcome"]}; points are geometric, not material markers')
        save(fig,out,tid+'_contact_evolution')
        fig,axes=plt.subplots(4,1,figsize=(12,10),sharex=True)
        axes[0].step(state-tc,tr['contact_present'],where='post',label='contact')
        axes[0].step(state-tc,tr['lock_margin']>0,where='post',label='projected lock');axes[0].legend()
        axes[1].plot(tr['t']-tc,tr['alpha'],label='alpha');axes[1].plot(tr['t']-tc,tr['dalpha'],label='dalpha');axes[1].legend()
        axes[2].plot(state-tc,np.linalg.norm(tr['contact_force_world_on_hook'],axis=1),label='net contact force N');axes[2].legend()
        axes[3].plot(tr['t']-tc,tr['qpos'][:,10],label='payload root z m')
        axes[3].plot(tr['t']-tc,tr['quad_pos'][:,2],label='quad z m');axes[3].legend()
        for ax in axes:
            ax.axvline(r['planned_contact_time_s']-tc,color='grey',ls=':');ax.grid(alpha=.2)
        axes[-1].set(xlim=(-.05,2.1),xlabel='time after first geometry (s)')
        save(fig,out,tid+'_hold_and_lift')
        # Early timeline includes normals and true capsule surface separation.
        fig,axes=plt.subplots(3,1,figsize=(11,8),sharex=True)
        early=(t>=tc-.02)&(t<=tc+.25)
        axes[0].step(t[early]-tc,contact[early],where='post',label='hook-payload contact');axes[0].legend()
        axes[1].plot(t[early]-tc,gaps[early]*1000,label='min hook0-hook1 capsule surface gap mm');axes[1].axhline(0,color='black');axes[1].legend()
        ps=[p for p in points if tc<=p['time_s']<=tc+.25]
        for key in ('normal_x','normal_y','normal_z'):
            axes[2].scatter([p['time_s']-tc for p in ps],[p[key]for p in ps],s=6,label=key)
        axes[2].legend();axes[2].set_xlabel('time after first geometry (s)')
        save(fig,out,tid+'_gap_and_normals')
        fig=plt.figure(figsize=(10,8));ax=fig.add_subplot(111,projection='3d')
        p=tr['relative_position_payload_before'][mask]*1000
        ax.plot(p[:,0],p[:,1],p[:,2],color='black',label='actual H-tip')
        early_points=[p for p in points if tc<=p['time_s']<=tc+.25]
        for pair in summary['contact_geom_pairs']:
            ps=[p for p in early_points if p['geom_pair']==pair]
            if ps:ax.scatter([p['point_x']*1000 for p in ps],[p['point_y']*1000 for p in ps],
                              [p['point_z']*1000 for p in ps],s=8,label=pair)
        for point in early_points[::max(1,len(early_points)//12)]:
            ax.quiver(point['point_x']*1000,point['point_y']*1000,point['point_z']*1000,
                      point['normal_x']*8,point['normal_y']*8,point['normal_z']*8,color='grey',alpha=.5)
        ax.set(xlabel='local x mm',ylabel='local y mm',zlabel='local z mm',title=tid+'; normals on sampled geometric points')
        ax.legend(fontsize=7);save(fig,out,tid+'_local_3d')
    return summary


def main(out):
    out=Path(out);(out/'replays').mkdir(parents=True,exist_ok=True);(out/'figures').mkdir(exist_ok=True)
    results=[]
    for tid in CASES:
        path=out/'replays'/(tid+'.json')
        payload=json.loads(path.read_text())if path.exists()else replay_one(tid,out)
        results.append(analyze_replay(payload,out));print('Replay verified:',tid,flush=True)
    write_json(out/'contact_replay_summary.json',dict(extra_simulations=6,kind='deterministic replays, no new parameter trials',
        cases=results,mujoco_version=mujoco.__version__,point_tracking_limitation='geom pairs can change; contact.pos is not a material marker'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output-dir',type=Path,default=OUTPUT);main(p.parse_args().output_dir)
