"""B3: local X-reference speed identifiability on frozen A3-Extended model.

Run from /home/sx/quadrotor-hook-1DoF:
    /home/sx/hook_env/bin/python -m quadcopter_hook_onedof.tests.validate_contact_speed_b3
"""

import copy
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from quadcopter_hook_onedof.tests import analyze_contact_load_b2 as b2
from quadcopter_hook_onedof.tests import validate_dynamic_inner_entry_full_horizon as extended
from quadcopter_hook_onedof.tests import validate_local_contact_phase as b0
from quadcopter_hook_onedof.tests.audit_hook_geometry import _body, _fresh
from quadcopter_hook_onedof.tests.run_experiment1_contact_controllability import perturbations
from quadcopter_hook_onedof.tests.test_hook_tip_flatness_phase1 import DT
from quadcopter_hook_onedof.tests.validate_dynamic_inner_entry import (
    OUT as A3_OUT, _reference, _repair_reference,
)


OUT=Path(__file__).parent/"results"/"contact_speed_b3_narrow_20261110"
EVENT_S=4.2
LEFT_S=3.95
RIGHT_S=4.55
SPEEDS=(1.2,1.3,1.4)
SEEDS=(0,1,2)
GATE_MIN_ADJACENT_NORMAL_SPEED_MPS=.01


def _write_csv(path,rows):
    if not rows:return
    with path.open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def _quintic(p0,v0,a0,p1,v1,a1,duration):
    coeff=np.zeros(6)
    coeff[:3]=[p0,v0*duration,.5*a0*duration**2]
    matrix=np.asarray([[1,1,1],[3,4,5],[6,12,20]],dtype=float)
    residual=np.asarray([p1-sum(coeff[:3]),
                         v1*duration-coeff[1]-2*coeff[2],
                         a1*duration**2-2*coeff[2]])
    coeff[3:]=np.linalg.solve(matrix,residual)
    return coeff


def _evaluate(coeff,u,duration):
    power=np.asarray([u**k for k in range(6)])
    p=float(coeff@power)
    v=float(sum(k*coeff[k]*u**(k-1) for k in range(1,6))/duration)
    a=float(sum(k*(k-1)*coeff[k]*u**(k-2) for k in range(2,6))/duration**2)
    return p,v,a


def _speed_reference(base,planned_speed_mps):
    result=copy.deepcopy(base)
    base_speed=float(base["vel_ref"][int(round(EVENT_S/DT)),0])
    delta=planned_speed_mps-base_speed
    left_t=EVENT_S-LEFT_S;right_t=RIGHT_S-EVENT_S
    left=_quintic(0,0,0,0,delta,0,left_t)
    right=_quintic(0,delta,0,0,0,0,right_t)
    grid=np.arange(len(base["pos_ref"]))*DT
    adjustment=np.zeros((len(grid),3))
    for index,t in enumerate(grid):
        if LEFT_S<t<EVENT_S:
            adjustment[index]=_evaluate(left,(t-LEFT_S)/left_t,left_t)
        elif abs(t-EVENT_S)<1e-9:
            adjustment[index]=[0,delta,0]
        elif EVENT_S<t<RIGHT_S:
            adjustment[index]=_evaluate(right,(t-EVENT_S)/right_t,right_t)
    for key,component in (("pos_ref",0),("vel_ref",1),("acc_ref",2)):
        value=np.asarray(base[key]).copy()
        value[:,0]+=adjustment[:,component]
        result[key]=value
    result["phase_requested_ms"]=0  # Required only by B0's contact-state recorder.
    event=int(round(EVENT_S/DT))
    mask=(grid>=LEFT_S)&(grid<=RIGHT_S)
    info={"planned_x_speed_mps":planned_speed_mps,
          "baseline_x_speed_at_event_mps":base_speed,
          "commanded_x_speed_change_mps":delta,
          "start_s":LEFT_S,"event_s":EVENT_S,"end_s":RIGHT_S,
          "reference_x_position_at_event_m":float(result["pos_ref"][event,0]),
          "reference_x_speed_at_event_mps":float(result["vel_ref"][event,0]),
          "reference_x_acceleration_at_event_mps2":float(result["acc_ref"][event,0]),
          "max_abs_x_position_change_mm":float(np.max(np.abs(adjustment[:,0]))*1000),
          "max_abs_x_velocity_change_mps":float(np.max(np.abs(adjustment[:,1]))),
          "max_abs_x_acceleration_change_mps2":float(np.max(np.abs(adjustment[:,2]))),
          "local_max_abs_x_speed_mps":float(np.max(np.abs(result["vel_ref"][mask,0]))),
          "local_max_abs_x_acceleration_mps2":float(np.max(np.abs(result["acc_ref"][mask,0]))),
          "YZ_PVA_identical":all(np.array_equal(result[key][:,1:],base[key][:,1:])
                                 for key in ("pos_ref","vel_ref","acc_ref")),
          "yaw_identical":bool(np.array_equal(result["yaw_ref"],base["yaw_ref"])),
          "mode_sequence_identical":list(result["ctrl_type"])==list(base["ctrl_type"])}
    if abs(info["reference_x_position_at_event_m"]-base["pos_ref"][event,0])>1e-12:
        raise RuntimeError("Event X position changed")
    if abs(info["reference_x_speed_at_event_mps"]-planned_speed_mps)>1e-12:
        raise RuntimeError("Event X speed not achieved")
    if not all(info[key] for key in ("YZ_PVA_identical","yaw_identical","mode_sequence_identical")):
        raise RuntimeError("Forbidden reference component changed")
    return result,info,left,right


def _continuity_rows(refs,coefficients):
    rows=[]
    for speed,ref in refs.items():
        left,right=coefficients[speed]
        for knot in (LEFT_S,EVENT_S,RIGHT_S):
            eps=1e-9
            def delta_at(t):
                if t<=LEFT_S or t>=RIGHT_S:return np.zeros(3)
                if t<=EVENT_S:return np.asarray(_evaluate(left,(t-LEFT_S)/(EVENT_S-LEFT_S),
                                                            EVENT_S-LEFT_S))
                return np.asarray(_evaluate(right,(t-EVENT_S)/(RIGHT_S-EVENT_S),
                                            RIGHT_S-EVENT_S))
            gap=np.abs(delta_at(knot+eps)-delta_at(knot-eps))
            rows.append({"planned_x_speed_mps":speed,"knot_s":knot,
                         "position_delta_one_sided_gap_m":gap[0],
                         "velocity_delta_one_sided_gap_mps":gap[1],
                         "acceleration_delta_one_sided_gap_mps2":gap[2]})
    return rows


def _plot_references(base,refs):
    grid=np.arange(len(base["pos_ref"]))*DT
    mask=(grid>=LEFT_S-.05)&(grid<=RIGHT_S+.05)
    fig,axes=plt.subplots(3,1,figsize=(10,7),sharex=True)
    colors={1.2:"tab:blue",1.3:"black",1.4:"tab:orange"}
    for speed,ref in refs.items():
        for ax,key in zip(axes,("pos_ref","vel_ref","acc_ref")):
            ax.plot(grid[mask],ref[key][mask,0],color=colors[speed],lw=1,
                    label=f"X v_ref(4.20)={speed:.2f} m/s")
    for ax,label in zip(axes,("X position (m)","X velocity (m/s)",
                              "X acceleration (m/s²)")):
        ax.set_ylabel(label);ax.grid(alpha=.3)
        ax.axvline(EVENT_S,color="gray",ls="--",lw=.8)
    axes[0].legend(fontsize=8)
    axes[-1].set_xlabel("time (s)")
    fig.tight_layout();fig.savefig(OUT/"local_speed_reference_PVA.png",dpi=180)
    plt.close(fig)


def _paired_contact_differences(contacts):
    lookup={(r["seed_index"],r["physics_timestep_s"],r["planned_x_speed_mps"]):r
            for r in contacts}
    rows=[]
    for row in contacts:
        base=lookup[row["seed_index"],row["physics_timestep_s"],1.3]
        p=np.asarray(row["contact_point_world_m"])
        p0=np.asarray(base["contact_point_world_m"])
        n=np.asarray(row["contact_normal_hook_to_payload_world"])
        n0=np.asarray(base["contact_normal_hook_to_payload_world"])
        rows.append({"trial":row["trial"],"seed_index":row["seed_index"],
                     "physics_timestep_s":row["physics_timestep_s"],
                     "planned_x_speed_mps":row["planned_x_speed_mps"],
                     "first_contact_time_change_ms":(row["actual_first_physical_contact_s"]-
                                                       base["actual_first_physical_contact_s"])*1000,
                     "first_contact_point_shift_mm":float(np.linalg.norm(p-p0)*1000),
                     "first_contact_normal_rotation_deg":float(np.rad2deg(np.arccos(
                         np.clip(n@n0,-1,1)))),
                     "normal_velocity_change_mps":row["normal_relative_velocity_mps"]-
                         base["normal_relative_velocity_mps"],
                     "tangential_speed_change_mps":row["tangential_relative_speed_mps"]-
                         base["tangential_relative_speed_mps"],
                     "hinge_angle_change_deg":float(np.rad2deg(row["hook_hinge_angle_rad"]-
                         base["hook_hinge_angle_rad"])),
                     "hinge_rate_change_deg_s":float(np.rad2deg(row["hook_hinge_rate_rad_s"]-
                         base["hook_hinge_rate_rad_s"]))})
    return rows


def _plot_contact(contacts):
    fig,axes=plt.subplots(1,3,figsize=(12,4))
    colors={0:"tab:blue",1:"tab:orange",2:"tab:green"}
    for seed in SEEDS:
        for dt in sorted({r["physics_timestep_s"] for r in contacts}):
            group=sorted((r for r in contacts if r["seed_index"]==seed and
                          r["physics_timestep_s"]==dt),
                         key=lambda r:r["planned_x_speed_mps"])
            style="-" if dt==.0005 else "--"
            for ax,key in zip(axes,("normal_relative_velocity_mps",
                                    "tangential_relative_speed_mps",
                                    "actual_first_physical_contact_s")):
                ax.plot([r["planned_x_speed_mps"] for r in group],[r[key] for r in group],
                        marker="o",color=colors[seed],ls=style,
                        label=f"seed {seed}, {dt*1000:g} ms")
    for ax,label in zip(axes,("actual normal velocity (m/s)",
                              "actual tangential speed (m/s)",
                              "actual first contact time (s)")):
        ax.set_xlabel("planned X speed at 4.20 s (m/s)")
        ax.set_ylabel(label);ax.grid(alpha=.3)
    axes[0].legend(fontsize=7)
    fig.tight_layout();fig.savefig(OUT/"planned_vs_actual_contact_speed.png",dpi=180)
    plt.close(fig)


def _plot_force_summary(rows):
    fig,axes=plt.subplots(2,2,figsize=(11,8))
    colors={0:"tab:blue",1:"tab:orange",2:"tab:green"}
    panels=(("F50_resultant_peak_n","F50 resultant peak (N)"),
            ("J50_resultant_magnitude_ns","J50 resultant integral (N·s)"),
            ("Jentry_minus10_plus30ms_resultant_ns","Jentry resultant integral (N·s)"),
            ("contact_to_inner_entry_ms","contact to inner entry (ms)"))
    for seed in SEEDS:
        group=sorted((r for r in rows if r["seed_index"]==seed),
                     key=lambda r:r["planned_x_speed_mps"])
        for ax,(key,label) in zip(axes.ravel(),panels):
            ax.plot([r["actual_normal_closing_speed_mps"] for r in group],
                    [r[key] for r in group],color=colors[seed],marker="o",
                    label=f"seed {seed}")
            ax.set_xlabel("actual normal closing speed (m/s)")
            ax.set_ylabel(label);ax.grid(alpha=.3)
            for row in group:
                ax.annotate(f"{row['planned_x_speed_mps']:.2f}",
                            (row["actual_normal_closing_speed_mps"],row[key]),
                            xytext=(3,3),textcoords="offset points",fontsize=6)
    axes[0,0].legend(fontsize=8)
    fig.tight_layout();fig.savefig(OUT/"actual_speed_vs_load_entry.png",dpi=180)
    plt.close(fig)


def _initial_setup():
    OUT.mkdir(parents=True,exist_ok=True)
    model_path=OUT/"consistent_mass_harder.xml"
    shutil.copy2(A3_OUT/"consistent_mass_harder.xml",model_path)
    if hashlib.sha256(model_path.read_bytes()).digest()!=hashlib.sha256(
            (b0.OUT/"consistent_mass_harder.xml").read_bytes()).digest():
        raise RuntimeError("A3 and B0 frozen models differ")
    base,_=_repair_reference(_reference())
    with np.load(A3_OUT/"reference_repaired.npz") as saved:
        for key in ("pos_ref","vel_ref","acc_ref","yaw_ref"):
            if not np.array_equal(base[key],saved[key]):
                raise RuntimeError(f"A3 reference mismatch: {key}")
    refs={};info=[];coeff={}
    for speed in SPEEDS:
        refs[speed],item,left,right=_speed_reference(base,speed)
        info.append(item);coeff[speed]=(left,right)
        np.savez_compressed(OUT/f"reference_vx{speed:.2f}.npz",
                            pos_ref=refs[speed]["pos_ref"],
                            vel_ref=refs[speed]["vel_ref"],
                            acc_ref=refs[speed]["acc_ref"],
                            yaw_ref=refs[speed]["yaw_ref"],
                            ctrl_type=np.asarray(refs[speed]["ctrl_type"]))
    _write_csv(OUT/"reference_feasibility.csv",info)
    _write_csv(OUT/"reference_continuity.csv",_continuity_rows(refs,coeff))
    _plot_references(base,refs)
    return model_path,base,refs


def _pilot(model_path,refs):
    contacts=[]
    for seed in SEEDS:
        _,trial_seed,disturbance=perturbations()[seed]
        for speed in SPEEDS:
            name=f"vx{speed:.2f}_seed{seed}_dt500us"
            print("first-contact pilot",name,flush=True)
            row=b0._short_first_contact(name,model_path,refs[speed],disturbance,
                                        trial_seed,seed,.0005)
            row.pop("requested_time_offset_ms")
            row["planned_x_speed_mps"]=speed
            row["actual_normal_closing_speed_mps"]=-row["normal_relative_velocity_mps"]
            contacts.append(row)
    _write_csv(OUT/"first_contact_states.csv",[
        {key:(json.dumps(value) if isinstance(value,list) else value)
         for key,value in row.items()} for row in contacts])
    _write_csv(OUT/"paired_first_contact_differences.csv",
               _paired_contact_differences(contacts))
    _plot_contact(contacts)
    failures=[];separation=[]
    for seed in SEEDS:
        group=sorted((r for r in contacts if r["seed_index"]==seed),
                     key=lambda r:r["planned_x_speed_mps"])
        changes=[]
        for a,b in zip(group,group[1:]):
            change=b["actual_normal_closing_speed_mps"]-a["actual_normal_closing_speed_mps"]
            changes.append(change)
            if abs(change)<GATE_MIN_ADJACENT_NORMAL_SPEED_MPS:
                failures.append({"seed_index":seed,"low_speed":a["planned_x_speed_mps"],
                                 "high_speed":b["planned_x_speed_mps"],
                                 "actual_closing_speed_change_mps":change})
        if np.sign(changes[0])!=np.sign(changes[1]):
            failures.append({"seed_index":seed,"reason":"Actual normal-speed ordering is not monotonic",
                             "adjacent_changes_mps":changes})
        pair_identical=len({r["contact_pair"] for r in group})==1
        hinge_span=float(np.rad2deg(max(r["hook_hinge_angle_rad"] for r in group)-
                                        min(r["hook_hinge_angle_rad"] for r in group)))
        separation.append({"seed_index":seed,"actual_normal_closing_speed_adjacent_changes_mps":changes,
                           "first_contact_pair_identical":pair_identical,
                           "first_contact_time_span_ms":(max(r["actual_first_physical_contact_s"]
                              for r in group)-min(r["actual_first_physical_contact_s"] for r in group))*1000,
                           "hinge_angle_span_deg":hinge_span})
        if not pair_identical:
            failures.append({"seed_index":seed,"reason":"First physical contact geom pair changed"})
    gate={"passed":not failures,
          "criterion":"For each seed, adjacent planned speeds produce at least 0.01 m/s distinct actual normal closing speeds, in a monotonic order, with the same first-contact geom pair",
          "direction_is_prespecified":False,
          "independent_geometry_match_required_for_causal_claim":True,
          "separation":separation,"failures":failures,"pilot_trials":len(contacts)}
    with (OUT/"speed_gate.json").open("w") as handle:json.dump(gate,handle,indent=2)
    return contacts,gate


def main():
    model_path,base,refs=_initial_setup()
    contacts,gate=_pilot(model_path,refs)
    if not gate["passed"]:
        print("Actual contact speed gate failed; full tasks stopped",flush=True)
        return
    if sys.argv[1:]==["--pilot-only"]:return
    extended.OUT=OUT
    summaries=[];force_summaries=[]
    for seed in SEEDS:
        _,trial_seed,disturbance=perturbations()[seed]
        for speed in SPEEDS:
            name=f"vx{speed:.2f}_seed{seed}_dt500us"
            print("full task",name,flush=True)
            summary,rows=extended._run(name,model_path,refs[speed],seed,trial_seed,
                                        disturbance,.0005)
            first=next(r for r in contacts if r["trial"]==name)
            if abs(summary["first_physical_hook_contact_s"]-
                   first["actual_first_physical_contact_s"])>1e-9:
                raise RuntimeError(f"Pilot/full first contact mismatch: {name}")
            control_rows=list(csv.DictReader((OUT/f"{name}_controls.csv").open()))
            fractions=[]
            for record in control_rows:
                v=[float(record[key]) for key in ("raw_thrust_n","raw_roll_nm",
                                              "raw_pitch_nm","raw_yaw_nm")]
                fractions.append(max(abs(v[0])/20.,*(abs(x)/.3 for x in v[1:])))
            summary.update({"planned_x_speed_at_event_mps":speed,
                            "actual_normal_relative_speed_mps":first["normal_relative_velocity_mps"],
                            "actual_tangential_relative_speed_mps":first["tangential_relative_speed_mps"],
                            "actual_contact_pair":first["contact_pair"],
                            "actual_contact_point_world_m":first["contact_point_world_m"],
                            "actual_contact_normal_world":first["contact_normal_hook_to_payload_world"],
                            "actual_hinge_angle_at_contact_rad":first["hook_hinge_angle_rad"],
                            "actual_hinge_rate_at_contact_rad_s":first["hook_hinge_rate_rad_s"],
                            "max_raw_control_fraction_of_limit":max(fractions),
                            "raw_control_updates_exceeding_limit":sum(f>1+1e-10 for f in fractions)})
            with (OUT/f"{name}_summary.json").open("w") as handle:
                json.dump(summary,handle,indent=2)
            if summary["raw_control_updates_exceeding_limit"]:
                raise RuntimeError(f"Frozen actuator limits exceeded: {name}")
            summaries.append(summary)
            replay_checkpoint={key:(json.dumps(value) if key in (
                "preimpact_qpos","preimpact_qvel","raw_control") else value)
                for key,value in first.items()}
            replay_trial={"trial":name,"source":"B3","original_dir":OUT,
                          "checkpoint":replay_checkpoint,"summary":summary,"seed_index":seed,
                          "requested_offset_ms":0,"physics_timestep_s":.0005}
            force_rows,fidelity=b2._replay(replay_trial,model_path)
            if len(force_rows)!=400:raise RuntimeError("Incomplete 200 ms force replay")
            _write_csv(OUT/f"{name}_force_0p2s.csv",[
                dict({key:value for key,value in row.items() if key!="requested_offset_ms"},
                     planned_x_speed_mps=speed) for row in force_rows])
            f50=b2._window_stats(force_rows,.05,.0005)
            f200=b2._window_stats(force_rows,.2,.0005)
            entry=float(summary["first_inner_region_s"])
            if np.isfinite(entry):
                entry_window=[r for r in force_rows
                              if entry-.01-1e-9<=r["interval_start_s"]<entry+.03-1e-9]
                j_entry=sum(r["resultant_force_n"] for r in entry_window)*.0005
                n_entry=sum(r["normal_force_sum_n"] for r in entry_window)*.0005
                peak_entry=max(r["resultant_force_n"] for r in entry_window)
                pen_until=max(r["max_contact_penetration_mm"] for r in force_rows
                              if r["interval_start_s"]<entry)
            else:
                j_entry=n_entry=peak_entry=pen_until=np.nan
            force_summaries.append({"trial":name,"seed_index":seed,
                "planned_x_speed_mps":speed,"physics_timestep_s":.0005,
                "first_physical_contact_s":summary["first_physical_hook_contact_s"],
                "actual_normal_closing_speed_mps":-first["normal_relative_velocity_mps"],
                "actual_tangential_speed_mps":first["tangential_relative_speed_mps"],
                "first_inner_region_s":entry,
                "contact_to_inner_entry_ms":(entry-summary["first_physical_hook_contact_s"])*1000,
                "F50_resultant_peak_n":f50["resultant_peak_n"],
                "F50_normal_sum_peak_n":f50["normal_sum_peak_n"],
                "J50_resultant_magnitude_ns":f50["resultant_magnitude_impulse_ns"],
                "J50_normal_sum_ns":f50["normal_sum_impulse_ns"],
                "F200_resultant_peak_n":f200["resultant_peak_n"],
                "F200_peak_minus_inner_entry_ms":f200["resultant_peak_time_since_contact_ms"]-
                    (entry-summary["first_physical_hook_contact_s"])*1000,
                "Jentry_minus10_plus30ms_resultant_ns":j_entry,
                "Jentry_minus10_plus30ms_normal_ns":n_entry,
                "Fentry_minus10_plus30ms_resultant_peak_n":peak_entry,
                "max_penetration_until_inner_mm":pen_until,
                "max_penetration_first200_mm":max(r["max_contact_penetration_mm"]
                                               for r in force_rows),
                "phase2_label":summary["phase2_event_label"],
                "a3_label":summary["a3_full_horizon_label"],
                "max_replay_qpos_error":fidelity["max_qpos_abs_error"],
                "max_replay_force_error_n":fidelity["max_hook_resultant_force_abs_error_n"]})
            _write_csv(OUT/"nine_trial_force_summary.csv",force_summaries)
    _write_csv(OUT/"nine_trial_full_summary.csv",[
        {key:(json.dumps(value) if isinstance(value,(dict,list)) else value)
         for key,value in item.items()} for item in summaries])
    _plot_force_summary(force_summaries)
    with (OUT/"protocol.json").open("w") as handle:
        json.dump({"model":"A3-Extended consistent_mass_harder.xml",
                   "planned_contact_event_s":EVENT_S,"X_speed_targets_mps":SPEEDS,
                   "local_reference_window_s":[LEFT_S,EVENT_S,RIGHT_S],
                   "fixed_event_X_position_m":float(base["pos_ref"][int(round(EVENT_S/DT)),0]),
                   "contact_speed_gate":gate,"full_0p5ms_runs":len(summaries),
                   "force_replay_window_s":.2,"end_time_s":13.39},handle,indent=2)


def dtcheck():
    model_path,base,refs=_initial_setup()
    selected=((0,1.2),(0,1.3),(0,1.4),(2,1.3))
    rows=[];contacts=[];paired=[]
    original={int(r["seed_index"]):{} for r in csv.DictReader(
        (OUT/"nine_trial_force_summary.csv").open())}
    with (OUT/"nine_trial_force_summary.csv").open() as handle:
        for r in csv.DictReader(handle):
            original[int(r["seed_index"])][float(r["planned_x_speed_mps"])]=r
    extended.OUT=OUT
    for seed,speed in selected:
        _,trial_seed,disturbance=perturbations()[seed]
        name=f"vx{speed:.2f}_seed{seed}_dt250us"
        print("dt check",name,flush=True)
        first=b0._short_first_contact(name,model_path,refs[speed],disturbance,
                                      trial_seed,seed,.00025)
        first.pop("requested_time_offset_ms")
        first["planned_x_speed_mps"]=speed
        contacts.append({key:(json.dumps(value) if isinstance(value,list) else value)
                         for key,value in first.items()})
        summary,_=extended._run(name,model_path,refs[speed],seed,trial_seed,
                                disturbance,.00025)
        if abs(summary["first_physical_hook_contact_s"]-
               first["actual_first_physical_contact_s"])>1e-9:
            raise RuntimeError(f"Dt-check first contact mismatch: {name}")
        controls=list(csv.DictReader((OUT/f"{name}_controls.csv").open()))
        max_fraction=0.
        for record in controls:
            v=[float(record[key]) for key in ("raw_thrust_n","raw_roll_nm",
                                          "raw_pitch_nm","raw_yaw_nm")]
            max_fraction=max(max_fraction,abs(v[0])/20.,*(abs(x)/.3 for x in v[1:]))
        if max_fraction>1+1e-10:raise RuntimeError(f"Actuator command limit: {name}")
        checkpoint={key:(json.dumps(value) if key in (
            "preimpact_qpos","preimpact_qvel","raw_control") else value)
            for key,value in first.items()}
        trial={"trial":name,"source":"B3_dtcheck","original_dir":OUT,
               "checkpoint":checkpoint,"summary":summary,"seed_index":seed,
               "requested_offset_ms":0,"physics_timestep_s":.00025}
        force,fidelity=b2._replay(trial,model_path)
        _write_csv(OUT/f"{name}_force_0p2s.csv",[
            dict({key:value for key,value in r.items() if key!="requested_offset_ms"},
                 planned_x_speed_mps=speed) for r in force])
        f50=b2._window_stats(force,.05,.00025)
        f200=b2._window_stats(force,.2,.00025)
        entry=float(summary["first_inner_region_s"])
        entry_window=[r for r in force if entry-.01-1e-9<=r["interval_start_s"]<
                      entry+.03-1e-9]
        result={"trial":name,"seed_index":seed,"planned_x_speed_mps":speed,
                "physics_timestep_s":.00025,
                "first_contact_s":summary["first_physical_hook_contact_s"],
                "actual_normal_closing_speed_mps":-first["normal_relative_velocity_mps"],
                "actual_tangential_speed_mps":first["tangential_relative_speed_mps"],
                "hinge_angle_at_contact_rad":first["hook_hinge_angle_rad"],
                "contact_to_inner_entry_ms":(entry-summary["first_physical_hook_contact_s"])*1000,
                "F50_resultant_peak_n":f50["resultant_peak_n"],
                "J50_resultant_magnitude_ns":f50["resultant_magnitude_impulse_ns"],
                "F200_resultant_peak_n":f200["resultant_peak_n"],
                "Jentry_minus10_plus30ms_resultant_ns":sum(
                    r["resultant_force_n"] for r in entry_window)*.00025,
                "phase2_label":summary["phase2_event_label"],
                "a3_label":summary["a3_full_horizon_label"],
                "max_raw_control_fraction_of_limit":max_fraction,
                "max_replay_qpos_error":fidelity["max_qpos_abs_error"],
                "max_replay_force_error_n":fidelity["max_hook_resultant_force_abs_error_n"]}
        rows.append(result)
        baseline=original[seed][speed]
        comparison={"seed_index":seed,"planned_x_speed_mps":speed,
                    "dt500_trial":baseline["trial"],"dt250_trial":name}
        for field in ("actual_normal_closing_speed_mps","actual_tangential_speed_mps",
                      "contact_to_inner_entry_ms","F50_resultant_peak_n",
                      "J50_resultant_magnitude_ns","F200_resultant_peak_n",
                      "Jentry_minus10_plus30ms_resultant_ns"):
            comparison[f"dt500_{field}"]=float(baseline[field])
            comparison[f"dt250_{field}"]=result[field]
            comparison[f"dt250_minus_dt500_{field}"]=result[field]-float(baseline[field])
        paired.append(comparison)
        _write_csv(OUT/"dt250_force_summary.csv",rows)
        _write_csv(OUT/"dt250_first_contact_states.csv",contacts)
        _write_csv(OUT/"dt250_pair_comparison.csv",paired)
    protocol_path=OUT/"protocol.json"
    with protocol_path.open() as handle:
        protocol=json.load(handle)
    protocol["representative_0p25ms_runs"]=len(rows)
    protocol["representative_0p25ms_cases"]=[{"seed_index":seed,
                                               "planned_x_speed_mps":speed}
                                              for seed,speed in selected]
    with protocol_path.open("w") as handle:
        json.dump(protocol,handle,indent=2)


def analyze_contact_velocity():
    model=mujoco.MjModel.from_xml_path(str(OUT/"consistent_mass_harder.xml"))
    result=[]
    sources=[(OUT/"first_contact_states.csv",.0005)]
    if (OUT/"dt250_first_contact_states.csv").exists():
        sources.append((OUT/"dt250_first_contact_states.csv",.00025))
    for path,dt in sources:
        model.opt.timestep=dt
        with path.open() as handle:
            for row in csv.DictReader(handle):
                data=_fresh(model,np.asarray(json.loads(row["preimpact_qpos"])),
                            np.asarray(json.loads(row["preimpact_qvel"])),
                            float(row["actual_first_physical_contact_s"]),
                            np.asarray(json.loads(row["raw_control"])))
                point=np.asarray(json.loads(row["contact_point_world_m"]))
                normal=np.asarray(json.loads(row["contact_normal_hook_to_payload_world"]))
                hook_j=np.zeros((3,model.nv));hook_r=np.zeros_like(hook_j)
                load_j=np.zeros_like(hook_j);load_r=np.zeros_like(hook_j)
                mujoco.mj_jac(model,data,hook_j,hook_r,point,_body(model,"hook0"))
                mujoco.mj_jac(model,data,load_j,load_r,point,_body(model,"hook1"))
                jac=load_j-hook_j
                component={}
                for label,sl in (("drone_translation",slice(0,3)),
                                 ("drone_rotation",slice(3,6)),
                                 ("passive_hinge",slice(6,7)),
                                 ("payload_translation",slice(7,10)),
                                 ("payload_rotation",slice(10,13))):
                    component[label+"_normal_mps"]=float(normal@jac[:,sl]@data.qvel[sl])
                total=sum(component.values())
                if abs(total-float(row["normal_relative_velocity_mps"]))>1e-9:
                    raise RuntimeError(f"Contact velocity decomposition mismatch: {row['trial']}")
                result.append({"trial":row["trial"],"seed_index":int(row["seed_index"]),
                               "planned_x_speed_mps":float(row["planned_x_speed_mps"]),
                               "physics_timestep_s":dt,"actual_normal_relative_velocity_mps":total,
                               "actual_normal_closing_speed_mps":-total,**component})
    _write_csv(OUT/"contact_velocity_decomposition.csv",result)
    fig,axes=plt.subplots(1,3,figsize=(13,4),sharey=True)
    columns=(("drone_translation_normal_mps","drone translation"),
             ("drone_rotation_normal_mps","drone body rotation"),
             ("passive_hinge_normal_mps","passive hinge"),
             ("actual_normal_relative_velocity_mps","total normal velocity"))
    for seed in SEEDS:
        group=sorted((r for r in result if r["seed_index"]==seed and
                      r["physics_timestep_s"]==.0005),
                     key=lambda r:r["planned_x_speed_mps"])
        for key,label in columns:
            axes[seed].plot([r["planned_x_speed_mps"] for r in group],
                            [r[key] for r in group],marker="o",label=label)
        axes[seed].set_title(f"Seed {seed}")
        axes[seed].set_xlabel("planned X speed at 4.20 s (m/s)")
        axes[seed].grid(alpha=.3)
    axes[0].set_ylabel("normal velocity contribution (m/s)")
    axes[0].legend(fontsize=7)
    fig.tight_layout();fig.savefig(OUT/"contact_velocity_decomposition.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    if sys.argv[1:]==["--wide-pilot"]:
        OUT=Path(__file__).parent/"results"/"contact_speed_b3_20261110"
        LEFT_S=3.6;RIGHT_S=4.8
        sys.argv=[sys.argv[0],"--pilot-only"]
    if sys.argv[1:]==["--dtcheck-only"]:
        dtcheck()
        analyze_contact_velocity()
    elif sys.argv[1:]==["--analyze-only"]:
        analyze_contact_velocity()
    else:
        main()
        if sys.argv[1:]!=["--pilot-only"]:
            analyze_contact_velocity()
