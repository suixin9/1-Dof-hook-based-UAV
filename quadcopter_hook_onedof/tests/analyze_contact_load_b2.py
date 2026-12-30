"""B2 contact-force audit from saved B0/B1 states and applied controls.

The replay covers only the first 200 ms after the already observed physical
contact. It uses saved 10 ms controller outputs, and checks the reproduced
trajectory against the saved full-horizon traces at every recorded time.

Run from /home/sx/quadrotor-hook-1DoF:
    /home/sx/hook_env/bin/python -m quadcopter_hook_onedof.tests.analyze_contact_load_b2
"""

import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from quadcopter_hook_onedof.tests.audit_hook_geometry import _contacts, _fresh


OUT=Path(__file__).parent/"results"/"contact_load_b2_20261110"
B0=Path(__file__).parent/"results"/"local_contact_phase_20261110"
B1=Path(__file__).parent/"results"/"postcontact_recovery_b1_20261110"
WINDOW_S=.2
IMPACT_WINDOW_S=.05


def _write_csv(path,rows):
    if not rows:return
    with path.open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def _saved_rows(path):
    with path.open() as handle:return list(csv.DictReader(handle))


def _force_metrics(contacts):
    all_vectors=np.asarray([c["force_on_payload_world_n"] for c in contacts],dtype=float)
    hook=[c for c in contacts if c["kind"]=="hook_hook"]
    hook_vectors=np.asarray([c["force_on_payload_world_n"] for c in hook],dtype=float)
    total=all_vectors.sum(axis=0) if len(all_vectors) else np.zeros(3)
    hook_total=hook_vectors.sum(axis=0) if len(hook_vectors) else np.zeros(3)
    return {"resultant_force_n":float(np.linalg.norm(total)),
            "force_x_n":float(total[0]),"force_y_n":float(total[1]),
            "force_z_n":float(total[2]),
            "normal_force_sum_n":float(sum(c["normal_force_n"] for c in contacts)),
            "tangential_force_sum_n":float(sum(c["tangential_force_n"] for c in contacts)),
            "hook_hook_resultant_force_n":float(np.linalg.norm(hook_total)),
            "hook_hook_normal_sum_n":float(sum(c["normal_force_n"] for c in hook)),
            "hook_hook_contact_count":len(hook),
            "hook_load_contact_count":len(contacts)-len(hook),
            "hook_hook_pairs":";".join(f"{c['hook_geom_id']}/{c['payload_geom_id']}" for c in hook),
            "max_contact_penetration_mm":max((max(0.,-c["distance_m"]*1000)
                                               for c in contacts),default=0.)}


def _source_trials():
    contact={r["trial"]:r for r in _saved_rows(B0/"first_contact_states.csv")}
    b0_summary={r["trial"]:r for r in _saved_rows(B0/"eighteen_trial_summary.csv")}
    trials=[]
    for name,summary in b0_summary.items():
        if name not in contact:raise RuntimeError(f"Missing B0 contact checkpoint: {name}")
        trials.append({"trial":name,"source":"B0_P1","original_dir":B0,
                       "checkpoint":contact[name],"summary":summary,
                       "seed_index":int(summary["seed_index"]),
                       "requested_offset_ms":int(summary["requested_time_offset_ms"]),
                       "physics_timestep_s":float(summary["physics_timestep_s"])})
    for paired in _saved_rows(B1/"paired_summary.csv"):
        seed=int(paired["seed_index"]);offset=int(paired["requested_offset_ms"])
        name=f"p2_shift{offset:+d}_seed{seed}_dt500us"
        p1=f"shift{offset:+d}_seed{seed}_dt500us"
        with (B1/f"{name}_summary.json").open() as handle:summary=json.load(handle)
        trials.append({"trial":name,"source":"B1_P2","original_dir":B1,
                       "checkpoint":contact[p1],"summary":summary,
                       "seed_index":seed,"requested_offset_ms":offset,
                       "physics_timestep_s":.0005})
    if len(trials)!=24:raise RuntimeError(f"Expected 18 B0 + 6 B1 trials, got {len(trials)}")
    return trials


def _trace_lookup(path,start_s,end_s):
    lookup={}
    with path.open() as handle:
        for row in csv.DictReader(handle):
            t=round(float(row["time_s"]),6)
            if start_s-1e-8<=t<end_s-1e-8:
                lookup[t]=row
    return lookup


def _trace_force(row):
    contacts=json.loads(row["contact_details"])
    return _force_metrics(contacts)


def _replay(trial,model_path):
    checkpoint=trial["checkpoint"]
    name=trial["trial"]
    source=trial["original_dir"]
    dt=trial["physics_timestep_s"]
    model=mujoco.MjModel.from_xml_path(str(model_path));model.opt.timestep=dt
    first=float(checkpoint["actual_first_physical_contact_s"])
    expected=float(trial["summary"]["first_physical_hook_contact_s"])
    if abs(first-expected)>1e-9:raise RuntimeError(f"First contact mismatch: {name}")
    data=_fresh(model,np.asarray(json.loads(checkpoint["preimpact_qpos"]),dtype=float),
                np.asarray(json.loads(checkpoint["preimpact_qvel"]),dtype=float),
                first,np.asarray(json.loads(checkpoint["raw_control"]),dtype=float))
    control={round(float(row["time_s"]),6):np.asarray([float(row[key]) for key in (
        "raw_thrust_n","raw_roll_nm","raw_pitch_nm","raw_yaw_nm")])
        for row in _saved_rows(source/f"{name}_controls.csv")}
    trace=_trace_lookup(source/f"{name}_trace.csv",first,first+WINDOW_S)
    n_steps=int(round(WINDOW_S/dt))
    if abs(n_steps*dt-WINDOW_S)>1e-9:raise RuntimeError("Window not divisible by physics timestep")
    rows=[];fidelity=[]
    for step in range(n_steps):
        t=round(float(data.time),6)
        if step and t in control:data.ctrl[:]=control[t]
        original=trace.get(t)
        qpos_diff=qvel_diff=np.nan
        if original:
            qpos_diff=float(np.max(np.abs(data.qpos-np.asarray(json.loads(original["qpos"])))))
            qvel_diff=float(np.max(np.abs(data.qvel-np.asarray(json.loads(original["qvel"])))))
        mujoco.mj_step(model,data)
        contacts=_contacts(model,data)
        force=_force_metrics(contacts)
        row={"trial":name,"source":trial["source"],"seed_index":trial["seed_index"],
             "requested_offset_ms":trial["requested_offset_ms"],
             "physics_timestep_s":dt,"interval_start_s":t,
             "time_since_first_contact_s":step*dt,
             "interval_end_s":float(data.time),**force}
        rows.append(row)
        if original:
            saved_force=_trace_force(original)
            fidelity.append({"time_s":t,"qpos_max_abs_error":qpos_diff,
                             "qvel_max_abs_error":qvel_diff,
                             "hook_resultant_force_abs_error_n":abs(
                                 force["hook_hook_resultant_force_n"]-
                                 saved_force["hook_hook_resultant_force_n"]),
                             "hook_normal_sum_abs_error_n":abs(
                                 force["hook_hook_normal_sum_n"]-
                                 saved_force["hook_hook_normal_sum_n"])})
    if not fidelity:raise RuntimeError(f"No saved trace samples in replay: {name}")
    maxq=max(r["qpos_max_abs_error"] for r in fidelity)
    maxv=max(r["qvel_max_abs_error"] for r in fidelity)
    maxf=max(r["hook_resultant_force_abs_error_n"] for r in fidelity)
    maxn=max(r["hook_normal_sum_abs_error_n"] for r in fidelity)
    if maxq>1e-7 or maxv>1e-6 or maxf>1e-5 or maxn>1e-5:
        raise RuntimeError(f"Replay fidelity failed for {name}: q={maxq},v={maxv},F={maxf},N={maxn}")
    return rows,{"trial":name,"source":trial["source"],
                 "seed_index":trial["seed_index"],"requested_offset_ms":trial["requested_offset_ms"],
                 "physics_timestep_s":dt,"sampled_comparisons":len(fidelity),
                 "max_qpos_abs_error":maxq,"max_qvel_abs_error":maxv,
                 "max_hook_resultant_force_abs_error_n":maxf,
                 "max_hook_normal_sum_abs_error_n":maxn}


def _window_stats(rows,seconds,dt):
    count=int(round(seconds/dt))
    segment=rows[:count]
    force=np.asarray([r["resultant_force_n"] for r in segment])
    normal=np.asarray([r["normal_force_sum_n"] for r in segment])
    tangent=np.asarray([r["tangential_force_sum_n"] for r in segment])
    vector=np.asarray([[r["force_x_n"],r["force_y_n"],r["force_z_n"]] for r in segment])
    peak_index=int(np.argmax(force));normal_peak=int(np.argmax(normal))
    return {"resultant_peak_n":float(force[peak_index]),
            "resultant_peak_time_since_contact_ms":peak_index*dt*1000,
            "resultant_peak_pairs":segment[peak_index]["hook_hook_pairs"],
            "normal_sum_peak_n":float(normal[normal_peak]),
            "normal_peak_time_since_contact_ms":normal_peak*dt*1000,
            "tangential_sum_peak_n":float(np.max(tangent)),
            "resultant_magnitude_impulse_ns":float(np.sum(force)*dt),
            "net_vector_impulse_magnitude_ns":float(np.linalg.norm(np.sum(vector,axis=0)*dt)),
            "normal_sum_impulse_ns":float(np.sum(normal)*dt),
            "tangential_sum_impulse_ns":float(np.sum(tangent)*dt),
            "positive_force_steps":int(np.count_nonzero(force>0))}


def _summary(trial,rows,fidelity):
    dt=trial["physics_timestep_s"]
    contact_t=float(trial["summary"]["first_physical_hook_contact_s"])
    entry_t=float(trial["summary"]["first_inner_region_s"])
    fifty=_window_stats(rows,IMPACT_WINDOW_S,dt)
    two_hundred=_window_stats(rows,WINDOW_S,dt)
    entry_count=min(len(rows),int(np.ceil((entry_t-contact_t)/dt)))
    entry_segment=rows[:entry_count]
    after_entry_segment=rows[entry_count:]
    max_pen=max((r["max_contact_penetration_mm"] for r in entry_segment),default=0.)
    checkpoint=trial["checkpoint"]
    result={"trial":trial["trial"],"source":trial["source"],
            "seed_index":trial["seed_index"],
            "requested_offset_ms":trial["requested_offset_ms"],
            "physics_timestep_s":dt,"planned_event_s":4.2,
            "first_physical_contact_s":contact_t,
            "contact_minus_planned_event_ms":(contact_t-4.2)*1000,
            "first_contact_normal_relative_velocity_mps":float(
                checkpoint["normal_relative_velocity_mps"]),
            "first_contact_tangential_speed_mps":float(
                checkpoint["tangential_relative_speed_mps"]),
            "first_force_step_resultant_n":rows[0]["resultant_force_n"],
            "first_force_step_normal_sum_n":rows[0]["normal_force_sum_n"],
            "first_inner_region_s":entry_t,
            "contact_to_inner_entry_ms":(entry_t-contact_t)*1000,
            "max_penetration_until_inner_entry_mm":max_pen,
            "max_penetration_after_inner_within_200ms_mm":max(
                (r["max_contact_penetration_mm"] for r in after_entry_segment),default=0.),
            "max_penetration_first_200ms_mm":max(r["max_contact_penetration_mm"] for r in rows),
            "hook_load_contact_steps_first_200ms":sum(
                r["hook_load_contact_count"]>0 for r in rows),
            "phase2_label":trial["summary"]["phase2_event_label"],
            "a3_label":trial["summary"]["a3_full_horizon_label"],
            **fidelity}
    for prefix,stats in (("first_50ms",fifty),("first_200ms",two_hundred)):
        for key,value in stats.items():result[f"{prefix}_{key}"]=value
    result["first_200ms_resultant_peak_minus_inner_entry_ms"]=(
        two_hundred["resultant_peak_time_since_contact_ms"]-
        result["contact_to_inner_entry_ms"])
    return result


def _pair_tables(summaries):
    lookup={(r["source"],r["seed_index"],r["requested_offset_ms"],
            r["physics_timestep_s"]):r for r in summaries}
    metrics=("first_50ms_resultant_peak_n",
             "first_50ms_resultant_magnitude_impulse_ns",
             "first_50ms_normal_sum_peak_n",
             "first_50ms_normal_sum_impulse_ns",
             "first_200ms_resultant_peak_n",
             "contact_to_inner_entry_ms",
             "max_penetration_first_200ms_mm")
    phase=[];timestep=[];policy=[]
    for seed in (0,1,2):
        for dt in (.0005,.00025):
            a=lookup["B0_P1",seed,-10,dt]
            b=lookup["B0_P1",seed,10,dt]
            row={"seed_index":seed,"physics_timestep_s":dt,
                 "early_contact_s":a["first_physical_contact_s"],
                 "late_contact_s":b["first_physical_contact_s"]}
            for key in metrics:
                row[f"early_{key}"]=a[key]
                row[f"late_{key}"]=b[key]
                row[f"early_minus_late_{key}"]=a[key]-b[key]
            phase.append(row)
        for offset in (-10,0,10):
            a=lookup["B0_P1",seed,offset,.0005]
            b=lookup["B0_P1",seed,offset,.00025]
            row={"seed_index":seed,"requested_offset_ms":offset}
            for key in metrics:
                row[f"dt500_{key}"]=a[key]
                row[f"dt250_{key}"]=b[key]
                row[f"dt500_minus_dt250_{key}"]=a[key]-b[key]
            timestep.append(row)
    for seed in (0,1):
        for offset in (-10,0,10):
            a=lookup["B0_P1",seed,offset,.0005]
            b=lookup["B1_P2",seed,offset,.0005]
            row={"seed_index":seed,"requested_offset_ms":offset,
                 "same_first_contact":a["first_physical_contact_s"]==b["first_physical_contact_s"]}
            for key in metrics:
                row[f"P1_{key}"]=a[key]
                row[f"P2_{key}"]=b[key]
                row[f"P2_minus_P1_{key}"]=b[key]-a[key]
            policy.append(row)
    return phase,timestep,policy


def _sampled_peak_comparison(trial,summary):
    name=trial["trial"];source=trial["original_dir"]
    first=summary["first_physical_contact_s"]
    relevant=_trace_lookup(source/f"{name}_trace.csv",first,first+WINDOW_S)
    sampled=[]
    for t,record in sorted(relevant.items()):
        f=_trace_force(record)
        sampled.append((t,f["hook_hook_resultant_force_n"],f["hook_hook_normal_sum_n"]))
    result={"trial":name,"source":trial["source"],"seed_index":trial["seed_index"],
            "requested_offset_ms":trial["requested_offset_ms"],
            "physics_timestep_s":trial["physics_timestep_s"]}
    for window_s,label in ((IMPACT_WINDOW_S,"first_50ms"),(WINDOW_S,"first_200ms")):
        sub=[x for x in sampled if x[0]<first+window_s-1e-8]
        result[f"{label}_sample_count"]=len(sub)
        result[f"{label}_sampled_resultant_peak_n"]=max(x[1] for x in sub)
        result[f"{label}_sampled_normal_peak_n"]=max(x[2] for x in sub)
        result[f"{label}_replay_minus_sampled_resultant_peak_n"]=(
            summary[f"{label}_resultant_peak_n"]-result[f"{label}_sampled_resultant_peak_n"])
        result[f"{label}_replay_minus_sampled_normal_peak_n"]=(
            summary[f"{label}_normal_sum_peak_n"]-result[f"{label}_sampled_normal_peak_n"])
    return result


def _plots(summaries,series):
    colors={-10:"tab:blue",0:"black",10:"tab:orange"}
    styles={"B0_P1":("o","P1"),"B1_P2":("s","P2")}
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for row in summaries:
        color=colors[row["requested_offset_ms"]]
        marker,label=styles[row["source"]]
        if row["physics_timestep_s"]==.00025:marker="^"
        x=row["contact_minus_planned_event_ms"]
        for ax,key in zip(axes,("first_50ms_resultant_peak_n",
                                "first_200ms_resultant_peak_n")):
            ax.scatter(x,row[key],color=color,marker=marker,
                       edgecolor="white",linewidth=.4,s=65,zorder=3)
        if row["source"]=="B0_P1" and row["physics_timestep_s"]==.0005:
            axes[0].annotate(f"{abs(row['first_contact_normal_relative_velocity_mps']):.2f}",
                             (x,row["first_50ms_resultant_peak_n"]),
                             xytext=(3,4),textcoords="offset points",fontsize=6)
    for ax,title in zip(axes,("First 50 ms", "First 200 ms")):
        ax.axvline(0,color="gray",ls=":",lw=.8);ax.grid(alpha=.3)
        ax.set_xlabel("actual first contact minus fixed 4.20 s event (ms)")
        ax.set_ylabel("peak resultant hook contact force (N)")
        ax.set_title(title)
    from matplotlib.lines import Line2D
    phase=[Line2D([],[],marker="o",ls="",color=colors[x],label=f"{x:+d} ms command")
           for x in (-10,0,10)]
    policy=[Line2D([],[],marker="o",ls="",color="gray",label="P1, 0.5 ms"),
            Line2D([],[],marker="^",ls="",color="gray",label="P1, 0.25 ms"),
            Line2D([],[],marker="s",ls="",color="gray",label="P2, 0.5 ms")]
    axes[1].legend(handles=phase+policy,fontsize=7,ncol=2)
    axes[0].text(.98,.98,"Numbers: |normal closing speed| (m/s), P1 0.5 ms",
                 transform=axes[0].transAxes,ha="right",va="top",fontsize=7)
    fig.tight_layout();fig.savefig(OUT/"contact_phase_vs_force_peaks.png",dpi=180);plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for row in summaries:
        marker,_=styles[row["source"]]
        if row["physics_timestep_s"]==.00025:marker="^"
        x=row["first_50ms_resultant_magnitude_impulse_ns"]
        y=row["contact_to_inner_entry_ms"]
        axes[0].scatter(x,y,color=colors[row["requested_offset_ms"]],marker=marker,
                        edgecolor="white",linewidth=.4,s=65)
        axes[1].scatter(row["first_50ms_normal_sum_impulse_ns"],y,
                        color=colors[row["requested_offset_ms"]],marker=marker,
                        edgecolor="white",linewidth=.4,s=65)
    axes[0].set_xlabel("first 50 ms integral of resultant force magnitude (N·s)")
    axes[1].set_xlabel("first 50 ms integral of normal-force sum (N·s)")
    for ax in axes:
        ax.set_ylabel("first contact to inner entry (ms)");ax.grid(alpha=.3)
    axes[1].legend(handles=phase+policy,fontsize=7,ncol=2)
    fig.tight_layout();fig.savefig(OUT/"impulse_vs_inner_entry_time.png",dpi=180);plt.close(fig)

    fig,axes=plt.subplots(2,2,figsize=(12,7),sharex=True)
    for seed in (0,1):
        for offset in (-10,0,10):
            for source,ls in (("B0_P1","--"),("B1_P2","-")):
                name=(f"shift{offset:+d}_seed{seed}_dt500us" if source=="B0_P1" else
                      f"p2_shift{offset:+d}_seed{seed}_dt500us")
                values=series[name]
                x=[r["time_since_first_contact_s"]*1000 for r in values]
                label=f"{offset:+d} ms {source[-2:]}"
                axes[seed,0].plot(x,[r["resultant_force_n"] for r in values],
                                  color=colors[offset],ls=ls,lw=.9,label=label)
                axes[seed,1].plot(x,[r["normal_force_sum_n"] for r in values],
                                  color=colors[offset],ls=ls,lw=.9,label=label)
        for ax in axes[seed]:ax.grid(alpha=.3);ax.axvline(50,color="gray",ls=":",lw=.8)
        axes[seed,0].set_ylabel(f"seed {seed}: resultant (N)")
        axes[seed,1].set_ylabel(f"seed {seed}: normal sum (N)")
    axes[0,0].legend(fontsize=7,ncol=3)
    for ax in axes[-1]:ax.set_xlabel("time since first contact (ms)")
    fig.tight_layout();fig.savefig(OUT/"contact_force_timeline.png",dpi=180);plt.close(fig)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    model_path=OUT/"consistent_mass_harder.xml"
    model_path.write_bytes((B0/"consistent_mass_harder.xml").read_bytes())
    if hashlib.sha256(model_path.read_bytes()).digest()!=hashlib.sha256(
            (B1/"consistent_mass_harder.xml").read_bytes()).digest():
        raise RuntimeError("B0 and B1 model copies differ")
    trials=_source_trials()
    summaries=[];fidelities=[];sampling=[];series={}
    for trial in trials:
        print("force replay",trial["trial"],flush=True)
        rows,fidelity=_replay(trial,model_path)
        summary=_summary(trial,rows,fidelity)
        summaries.append(summary);fidelities.append(fidelity)
        sampling.append(_sampled_peak_comparison(trial,summary))
        series[trial["trial"]]=rows
        _write_csv(OUT/f"{trial['trial']}_force_0p2s.csv",rows)
    _write_csv(OUT/"force_summary.csv",summaries)
    _write_csv(OUT/"replay_fidelity.csv",fidelities)
    _write_csv(OUT/"sampling_peak_comparison.csv",sampling)
    phase,timestep,policy=_pair_tables(summaries)
    _write_csv(OUT/"phase_pair_comparison.csv",phase)
    _write_csv(OUT/"timestep_pair_comparison.csv",timestep)
    _write_csv(OUT/"P1_P2_force_comparison.csv",policy)
    _plots(summaries,series)
    with (OUT/"protocol.json").open("w") as handle:
        json.dump({"B0_source":str(B0),"B1_source":str(B1),
                   "model_sha256":hashlib.sha256(model_path.read_bytes()).hexdigest(),
                   "replay":"Saved preimpact qpos/qvel and applied 10 ms controls; no new trajectory/controller conditions",
                   "primary_force":"Magnitude of vector sum of all positive-force drone-hook contacts on payload assembly",
                   "normal_force":"Sum of nonnegative per-contact normal forces",
                   "tangential_force":"Sum of per-contact tangential force magnitudes",
                   "impulse_scalar":"Time integral of the magnitude of the net contact force vector",
                   "impulse_vector":"Magnitude of the time integral of the net contact force vector",
                   "first_contact_event":"Positive-force hook-hook contact; timestamp is start of first force-bearing physics step",
                   "impact_window_s":"[first_contact,first_contact+0.05)",
                   "entry_window_s":"[first_contact,first_contact+0.20)",
                   "force_replay_trials":len(summaries),"new_full_closed_loop_runs":0,
                   "planned_event_s":4.2},handle,indent=2)


if __name__=="__main__":main()
