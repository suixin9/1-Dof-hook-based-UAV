"""Small local-X contact phase operation on the frozen A3-Extended model.

Run from /home/sx/quadrotor-hook-1DoF:
    /home/sx/hook_env/bin/python -m quadcopter_hook_onedof.tests.validate_local_contact_phase
"""

import copy
import csv
import json
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from quadcopter_hook_onedof.ctrl.RobustGeomControl import RobustGeomControl
from quadcopter_hook_onedof.tests import validate_dynamic_inner_entry_full_horizon as extended
from quadcopter_hook_onedof.tests.audit_hook_geometry import _body, _contacts, _fresh
from quadcopter_hook_onedof.tests.run_experiment1_contact_controllability import perturbations
from quadcopter_hook_onedof.tests.test_hook_tip_flatness_phase1 import DT
from quadcopter_hook_onedof.tests.validate_dynamic_inner_entry import (
    OUT as A3_OUT, _reference, _repair_reference,
)


OUT=Path(__file__).parent/"results"/"local_contact_phase_20261110"
PLANNED_EVENT_S=4.2
REQUESTED_OFFSETS_MS=(-10,0,10)
START_S=3.60
RISE_END_S=4.00
FALL_START_S=4.24
END_S=4.55
PHASE_RESOLUTION_GATE_S=.003


def _write_csv(path,rows):
    if not rows:return
    with path.open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def _smootherstep(u):
    value=10*u**3-15*u**4+6*u**5
    d1=30*u**2-60*u**3+30*u**4
    d2=60*u-180*u**2+120*u**3
    return value,d1,d2


def _pulse_at(time_s):
    """C2 compact pulse with a flat plateau around the fixed event."""
    t=float(time_s)
    if t<=START_S or t>=END_S:return 0.,0.,0.
    if t<RISE_END_S:
        duration=RISE_END_S-START_S;u=(t-START_S)/duration
        value,d1,d2=_smootherstep(u)
        return value,d1/duration,d2/duration**2
    if t<=FALL_START_S:return 1.,0.,0.
    duration=END_S-FALL_START_S;u=(t-FALL_START_S)/duration
    value,d1,d2=_smootherstep(u)
    return 1-value,-d1/duration,-d2/duration**2


def _phase_reference(base,requested_ms):
    result=copy.deepcopy(base)
    local_v=float(base["vel_ref"][int(round(PLANNED_EVENT_S/DT)),0])
    amplitude=-local_v*requested_ms/1000
    time=np.arange(len(base["pos_ref"]))*DT
    pulse=np.asarray([_pulse_at(t) for t in time])
    p=np.asarray(base["pos_ref"]).copy()
    v=np.asarray(base["vel_ref"]).copy()
    a=np.asarray(base["acc_ref"]).copy()
    p[:,0]+=amplitude*pulse[:,0]
    v[:,0]+=amplitude*pulse[:,1]
    a[:,0]+=amplitude*pulse[:,2]
    result["pos_ref"]=p;result["vel_ref"]=v;result["acc_ref"]=a
    limits={"requested_time_offset_ms":requested_ms,
            "local_x_speed_for_initial_conversion_mps":local_v,
            "x_plateau_shift_mm":amplitude*1000,
            "start_s":START_S,"rise_end_s":RISE_END_S,
            "fall_start_s":FALL_START_S,"end_s":END_S,
            "max_abs_position_change_mm":float(np.max(np.abs(p[:,0]-base["pos_ref"][:,0]))*1000),
            "max_abs_velocity_change_mps":float(np.max(np.abs(v[:,0]-base["vel_ref"][:,0]))),
            "max_abs_acceleration_change_mps2":float(np.max(np.abs(a[:,0]-base["acc_ref"][:,0]))),
            "local_max_x_speed_mps":float(np.max(np.abs(v[(time>=START_S)&(time<=END_S),0]))),
            "local_max_x_acceleration_mps2":float(np.max(np.abs(a[(time>=START_S)&(time<=END_S),0]))),
            "yz_position_identical":bool(np.array_equal(p[:,1:],base["pos_ref"][:,1:])),
            "yz_velocity_identical":bool(np.array_equal(v[:,1:],base["vel_ref"][:,1:])),
            "yz_acceleration_identical":bool(np.array_equal(a[:,1:],base["acc_ref"][:,1:])),
            "mode_sequence_identical":list(result["ctrl_type"])==list(base["ctrl_type"]),
            "planned_event_s":PLANNED_EVENT_S,
            "analytic_C2_at_pulse_knots":True}
    if not all(limits[k] for k in ("yz_position_identical","yz_velocity_identical",
                                     "yz_acceleration_identical","mode_sequence_identical")):
        raise RuntimeError("Local phase reference changed forbidden components")
    return result,limits


def _contact_point_velocity(model,data,point,body):
    jac=np.zeros((3,model.nv));rot=np.zeros((3,model.nv))
    mujoco.mj_jac(model,data,jac,rot,np.asarray(point),body)
    return jac@data.qvel


def _short_first_contact(name,model_path,reference,perturbation,trial_seed,seed_index,timestep_s):
    model=mujoco.MjModel.from_xml_path(str(model_path));model.opt.timestep=timestep_s
    data=mujoco.MjData(model);mujoco.mj_step(model,data)
    controller=RobustGeomControl(model,data,drone_type="large_quad")
    base_mass=controller.mass
    pos,vel,acc=(reference[key] for key in ("pos_ref","vel_ref","acc_ref"))
    yaw,modes=reference["yaw_ref"],reference["ctrl_type"]
    quat=np.roll(Rotation.from_euler("xyz",[0,perturbation["theta"],yaw[0]]).as_quat(),1)
    data.qpos[:8]=np.hstack((pos[0]+perturbation["drone_pos"],quat,perturbation["alpha"]))
    data.qpos[8:]=np.hstack((reference["init_pos_load"][:2],0.,
                            np.roll(Rotation.from_euler("xyz",[0,0,reference["init_yaw_load"]]).as_quat(),1)))
    data.qvel[:]=0.;data.qvel[:3]=perturbation["drone_vel"]
    data.time=0.;mujoco.mj_forward(model,data)
    stride=int(round(DT/timestep_s))
    max_raw_fraction=0.;violation_count=0
    for step in range(int(round(4.65/timestep_s))):
        index=min(step//stride,len(pos)-1)
        mode=modes[index]
        if step%stride==0:
            controller.mass=base_mass+(float(mode[-5:]) if "geom_load" in mode else 0.)
            data.ctrl[:]=controller.compute_pos_control(
                data.qpos[:3].copy(),data.xquat[1].copy(),data.qvel[:3].copy(),
                data.sensordata[:3].copy(),pos[index],target_vel=vel[index],
                target_acc=acc[index],target_rpy=np.array([0.,0.,yaw[index]]))
            ranges=model.actuator_ctrlrange
            fractions=[abs(float(data.ctrl[k]))/max(abs(ranges[k,0]),abs(ranges[k,1]))
                       for k in range(model.nu)]
            max_raw_fraction=max(max_raw_fraction,max(fractions))
            violation_count+=int(any(f>1+1e-10 for f in fractions))
        pre_qpos=data.qpos.copy();pre_qvel=data.qvel.copy();pre_t=float(data.time)
        pre_ctrl=data.ctrl.copy()
        mujoco.mj_step(model,data)
        candidates=[c for c in _contacts(model,data) if c["kind"]=="hook_hook"]
        if not candidates:continue
        fresh=_fresh(model,pre_qpos,pre_qvel,pre_t,pre_ctrl)
        exact=[c for c in _contacts(model,fresh) if c["kind"]=="hook_hook"]
        if not exact:continue
        contact=max(exact,key=lambda c:c["normal_force_n"])
        point=np.asarray(contact["point_m"])
        normal=np.asarray(contact["normal_geom1_to_geom2_world"])
        if int(model.geom_bodyid[contact["geom1_id"]])!=_body(model,"hook0"):
            normal=-normal
        vh=_contact_point_velocity(model,fresh,point,_body(model,"hook0"))
        vp=_contact_point_velocity(model,fresh,point,_body(model,"hook1"))
        relative=vp-vh
        normal_speed=float(normal@relative)
        tangent_speed=float(np.linalg.norm(relative-normal_speed*normal))
        return {"trial":name,"seed_index":seed_index,"random_seed":trial_seed,
                "requested_time_offset_ms":reference["phase_requested_ms"],
                "physics_timestep_s":timestep_s,
                "planned_contact_event_s":PLANNED_EVENT_S,
                "actual_first_physical_contact_s":pre_t,
                "actual_contact_minus_event_ms":(pre_t-PLANNED_EVENT_S)*1000,
                "contact_before_mass_switch":pre_t<PLANNED_EVENT_S-1e-10,
                "contact_at_mass_switch":abs(pre_t-PLANNED_EVENT_S)<=timestep_s/2,
                "contact_pair":f"{contact['hook_geom_id']}/{contact['payload_geom_id']}",
                "contact_point_world_m":point.tolist(),
                "contact_normal_hook_to_payload_world":normal.tolist(),
                "contact_force_on_payload_world_n":contact["force_on_payload_world_n"],
                "contact_normal_force_n":contact["normal_force_n"],
                "contact_tangential_force_n":contact["tangential_force_n"],
                "contact_penetration_mm":max(0.,-contact["distance_m"]*1000),
                "payload_relative_velocity_world_mps":relative.tolist(),
                "normal_relative_velocity_mps":normal_speed,
                "tangential_relative_speed_mps":tangent_speed,
                "hook_hinge_angle_rad":float(pre_qpos[7]),
                "hook_hinge_rate_rad_s":float(pre_qvel[6]),
                "drone_tracking_position_error_m":float(np.linalg.norm(pre_qpos[:3]-pos[index])),
                "drone_tracking_velocity_error_mps":float(np.linalg.norm(pre_qvel[:3]-vel[index])),
                "raw_control":pre_ctrl.tolist(),
                "max_raw_control_fraction_before_contact":max_raw_fraction,
                "raw_control_violations_before_contact":violation_count,
                "preimpact_qpos":pre_qpos.tolist(),"preimpact_qvel":pre_qvel.tolist()}
    raise RuntimeError(f"No positive-force hook-hook contact before 4.65 s: {name}")


def _plot_references(base,refs):
    time=np.arange(len(base["pos_ref"]))*DT
    mask=(time>=START_S-.05)&(time<=END_S+.05)
    fig,axes=plt.subplots(3,1,figsize=(9,7),sharex=True)
    for requested,color in ((-10,"tab:blue"),(0,"black"),(10,"tab:orange")):
        ref=refs[requested]
        for ax,key in zip(axes,("pos_ref","vel_ref","acc_ref")):
            ax.plot(time[mask],np.asarray(ref[key])[mask,0],color=color,
                    label=f"requested {requested:+d} ms",lw=1)
    for ax,label in zip(axes,("X position (m)","X velocity (m/s)","X acceleration (m/s²)")):
        ax.set_ylabel(label);ax.grid(alpha=.3);ax.axvline(PLANNED_EVENT_S,color="gray",ls="--",lw=.8)
    axes[0].legend(fontsize=8)
    axes[-1].set_xlabel("time (s)")
    fig.tight_layout();fig.savefig(OUT/"local_x_reference_pva.png",dpi=180);plt.close(fig)


def _continuity_rows(refs):
    rows=[]
    for requested,ref in refs.items():
        for knot in (START_S,RISE_END_S,PLANNED_EVENT_S,FALL_START_S,END_S):
            index=int(round(knot/DT));count=6
            row={"requested_time_offset_ms":requested,"knot_s":knot,
                 "fit_samples_per_side":count}
            for key,label in (("pos_ref","position_m"),("vel_ref","velocity_mps"),
                              ("acc_ref","acceleration_mps2")):
                values=np.asarray(ref[key]);left=np.arange(index-count,index)
                right=np.arange(index,index+count)
                lc=np.polynomial.polynomial.polyfit((left-index)*DT,values[left],3)
                rc=np.polynomial.polynomial.polyfit((right-index)*DT,values[right],3)
                row[f"{label}_fitted_boundary_gap_norm"]=float(np.linalg.norm(rc[0]-lc[0]))
            amplitude=-float(ref["vel_ref"][int(round(PLANNED_EVENT_S/DT)),0])*requested/1000
            left=np.asarray(_pulse_at(knot-1e-9))*amplitude
            right=np.asarray(_pulse_at(knot+1e-9))*amplitude
            for i,label in enumerate(("position_m","velocity_mps","acceleration_mps2")):
                row[f"{label}_pulse_one_sided_gap"]=float(abs(right[i]-left[i]))
            rows.append(row)
    return rows


def _plot_contact_phase(contact_rows):
    fig,axes=plt.subplots(2,2,figsize=(11,7))
    grouped={}
    for row in contact_rows:
        key=(row["seed_index"],row["physics_timestep_s"])
        grouped.setdefault(key,[]).append(row)
    colors={0:"tab:blue",1:"tab:orange",2:"tab:green"}
    for (seed,dt),rows in grouped.items():
        rows=sorted(rows,key=lambda x:x["requested_time_offset_ms"])
        x=[r["requested_time_offset_ms"] for r in rows]
        style="-" if dt==.0005 else "--"
        label=f"seed {seed}, {dt*1000:g} ms"
        values=([r["actual_contact_shift_vs_baseline_ms"] for r in rows],
                [r["normal_relative_velocity_mps"] for r in rows],
                [np.rad2deg(r["hook_hinge_angle_rad"]) for r in rows],
                [r["contact_penetration_mm"] for r in rows])
        for ax,y in zip(axes.ravel(),values):
            ax.plot(x,y,marker="o",ls=style,color=colors[seed],label=label)
    for ax,label in zip(axes.ravel(),("actual contact shift (ms)",
                                         "normal relative velocity (m/s)",
                                         "hook hinge angle (deg)","first-contact penetration (mm)")):
        ax.set_ylabel(label);ax.set_xlabel("requested offset (ms)");ax.grid(alpha=.3)
        ax.set_xticks(REQUESTED_OFFSETS_MS)
    axes[0,0].plot(REQUESTED_OFFSETS_MS,REQUESTED_OFFSETS_MS,color="gray",ls=":",label="ideal shift")
    axes[0,0].legend(fontsize=7,ncol=2)
    fig.tight_layout();fig.savefig(OUT/"actual_contact_phase_vs_requested.png",dpi=180);plt.close(fig)


def _contact_state_differences(contact_rows):
    baselines={(r["seed_index"],r["physics_timestep_s"]):r for r in contact_rows
               if r["requested_time_offset_ms"]==0}
    results=[]
    for row in contact_rows:
        base=baselines[row["seed_index"],row["physics_timestep_s"]]
        p=np.asarray(row["contact_point_world_m"]);p0=np.asarray(base["contact_point_world_m"])
        n=np.asarray(row["contact_normal_hook_to_payload_world"])
        n0=np.asarray(base["contact_normal_hook_to_payload_world"])
        results.append({"trial":row["trial"],"seed_index":row["seed_index"],
                        "physics_timestep_s":row["physics_timestep_s"],
                        "requested_time_offset_ms":row["requested_time_offset_ms"],
                        "actual_contact_shift_ms":row["actual_contact_shift_vs_baseline_ms"],
                        "contact_point_shift_world_mm":float(np.linalg.norm(p-p0)*1000),
                        "contact_normal_angle_shift_deg":float(np.rad2deg(np.arccos(
                            np.clip(n@n0,-1,1)))),
                        "normal_relative_speed_change_mps":row["normal_relative_velocity_mps"]-
                            base["normal_relative_velocity_mps"],
                        "tangential_relative_speed_change_mps":row["tangential_relative_speed_mps"]-
                            base["tangential_relative_speed_mps"],
                        "hook_hinge_angle_change_deg":float(np.rad2deg(row["hook_hinge_angle_rad"]-
                            base["hook_hinge_angle_rad"])),
                        "hook_hinge_rate_change_deg_s":float(np.rad2deg(row["hook_hinge_rate_rad_s"]-
                            base["hook_hinge_rate_rad_s"])),
                        "first_contact_penetration_change_mm":row["contact_penetration_mm"]-
                            base["contact_penetration_mm"]})
    return results


def _plot_entry_process(traces,contact_rows):
    contact_lookup={r["trial"]:r for r in contact_rows}
    fig,axes=plt.subplots(3,2,figsize=(12,9),sharex=True)
    colors={-10:"tab:blue",0:"black",10:"tab:orange"}
    for seed in (0,1,2):
        for requested in REQUESTED_OFFSETS_MS:
            for dt,style in ((500,"-"),(250,"--")):
                name=f"shift{requested:+d}_seed{seed}_dt{dt}us"
                rows=traces[name]
                contact_t=contact_lookup[name]["actual_first_physical_contact_s"]
                focus=[r for r in rows if contact_t-.03<=r["time_s"]<=contact_t+.45]
                relative_t=[r["time_s"]-contact_t for r in focus]
                label=f"{requested:+d} ms, {dt} μs"
                axes[seed,0].plot(relative_t,[r["inside_depth_mm"] for r in focus],
                                  color=colors[requested],ls=style,label=label,lw=1)
                axes[seed,1].plot(relative_t,[r["max_capsule_penetration_mm"] for r in focus],
                                  color=colors[requested],ls=style,label=label,lw=1)
        axes[seed,0].set_ylabel(f"seed {seed}: depth (mm)")
        axes[seed,1].set_ylabel(f"seed {seed}: penetration (mm)")
        for ax in axes[seed]:
            ax.grid(alpha=.3);ax.axvline(0,color="gray",ls=":",lw=.8)
    axes[0,0].legend(fontsize=7,ncol=3)
    axes[-1,0].set_xlabel("time since actual first contact (s)")
    axes[-1,1].set_xlabel("time since actual first contact (s)")
    fig.tight_layout();fig.savefig(OUT/"inner_entry_after_contact.png",dpi=180);plt.close(fig)


def _entry_comparison(summaries,traces):
    baselines={(r["seed_index"],r["physics_timestep_s"]):r for r in summaries
               if r["requested_time_offset_ms"]==0}
    rows=[]
    for item in summaries:
        base=baselines[item["seed_index"],item["physics_timestep_s"]]
        current=traces[item["trial"]];reference=traces[base["trial"]]
        def curve(source,key,grid,origin=0.):
            t=np.asarray([r["time_s"]-origin for r in source])
            y=np.asarray([r[key] for r in source])
            return np.interp(grid,t,y)
        absolute_grid=np.arange(4.2,4.6001,.001)
        relative_grid=np.arange(0.,.3501,.001)
        actual_contact=item["first_physical_hook_contact_s"]
        baseline_contact=base["first_physical_hook_contact_s"]
        r={"trial":item["trial"],"seed_index":item["seed_index"],
           "physics_timestep_s":item["physics_timestep_s"],
           "requested_time_offset_ms":item["requested_time_offset_ms"],
           "actual_contact_shift_ms":item["actual_contact_shift_vs_baseline_ms"],
           "first_inner_absolute_shift_ms":(item["first_inner_region_s"]-
                                            base["first_inner_region_s"])*1000,
           "contact_to_inner_lag_change_ms":item["contact_to_inner_entry_ms"]-
                                           base["contact_to_inner_entry_ms"],
           "max_penetration_after_contact_change_mm":item["max_penetration_after_contact_mm"]-
                                              base["max_penetration_after_contact_mm"],
           "depth_at_4p40_change_mm":float(curve(current,"inside_depth_mm",[4.4])[0]-
                                           curve(reference,"inside_depth_mm",[4.4])[0]),
           "depth_at_4p50_change_mm":float(curve(current,"inside_depth_mm",[4.5])[0]-
                                           curve(reference,"inside_depth_mm",[4.5])[0])}
        for key,label in (("inside_depth_mm","depth"),
                          ("max_capsule_penetration_mm","penetration")):
            a=curve(current,key,absolute_grid)
            b=curve(reference,key,absolute_grid)
            r[f"absolute_time_{label}_rms_difference_mm"]=float(np.sqrt(np.mean((a-b)**2)))
            a=curve(current,key,relative_grid,actual_contact)
            b=curve(reference,key,relative_grid,baseline_contact)
            r[f"contact_aligned_{label}_rms_difference_mm"]=float(np.sqrt(np.mean((a-b)**2)))
        rows.append(r)
    return rows


def _plot_entry_clock(summaries):
    baselines={(r["seed_index"],r["physics_timestep_s"]):r for r in summaries
               if r["requested_time_offset_ms"]==0}
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    colors={0:"tab:blue",1:"tab:orange",2:"tab:green"}
    for seed in (0,1,2):
        for dt,style in ((.0005,"-"),(.00025,"--")):
            group=sorted((r for r in summaries if r["seed_index"]==seed and
                          r["physics_timestep_s"]==dt),
                         key=lambda r:r["requested_time_offset_ms"])
            baseline=baselines[seed,dt]
            x=[r["requested_time_offset_ms"] for r in group]
            axes[0].plot(x,[(r["first_inner_region_s"]-
                             baseline["first_inner_region_s"])*1000 for r in group],
                         marker="o",color=colors[seed],ls=style,
                         label=f"seed {seed}, {dt*1000:g} ms")
            axes[1].plot(x,[r["contact_to_inner_entry_ms"] for r in group],
                         marker="o",color=colors[seed],ls=style)
    for ax,label in zip(axes,("first inner entry shift from baseline (ms)",
                              "contact to inner entry (ms)")):
        ax.set_xlabel("requested offset (ms)");ax.set_ylabel(label)
        ax.set_xticks(REQUESTED_OFFSETS_MS);ax.grid(alpha=.3)
    axes[0].axhline(0,color="gray",ls=":",lw=.8)
    axes[0].legend(fontsize=7,ncol=2)
    fig.tight_layout();fig.savefig(OUT/"inner_entry_timing.png",dpi=180);plt.close(fig)


def analyze_existing():
    """Rebuild aggregate tables from saved trial files without rerunning physics."""
    summaries=[];traces={}
    for seed in (0,1,2):
        for dt_us in (500,250):
            for requested in REQUESTED_OFFSETS_MS:
                name=f"shift{requested:+d}_seed{seed}_dt{dt_us}us"
                with (OUT/f"{name}_summary.json").open() as handle:
                    summary=json.load(handle)
                trace=[];first_inner=None
                with (OUT/f"{name}_trace.csv").open() as handle:
                    for record in csv.DictReader(handle):
                        if first_inner is None and record["inner_region"]=="True":
                            first_inner=record
                        trace.append({key:float(record[key]) for key in (
                            "time_s","inside_depth_mm","max_capsule_penetration_mm")})
                fractions=[]
                with (OUT/f"{name}_controls.csv").open() as handle:
                    for record in csv.DictReader(handle):
                        values=[float(record[key]) for key in (
                            "raw_thrust_n","raw_roll_nm","raw_pitch_nm","raw_yaw_nm")]
                        fractions.append(max(abs(values[0])/20.,
                                             *(abs(value)/.3 for value in values[1:])))
                summary.update({
                    "first_inner_depth_mm":float(first_inner["inside_depth_mm"]) if first_inner else np.nan,
                    "first_inner_contact_pairs":first_inner["hook_contact_pairs"] if first_inner else "",
                    "first_inner_force_n":float(first_inner["inner_force_sum_n"]) if first_inner else np.nan,
                    "first_inner_penetration_mm":float(first_inner["max_capsule_penetration_mm"])
                        if first_inner else np.nan,
                    "max_raw_control_fraction_of_limit":max(fractions),
                    "raw_control_updates_exceeding_limit":sum(f>1+1e-10 for f in fractions),
                })
                with (OUT/f"{name}_summary.json").open("w") as handle:
                    json.dump(summary,handle,indent=2)
                summaries.append(summary);traces[name]=trace
    _write_csv(OUT/"eighteen_trial_summary.csv",[
        {key:(json.dumps(value) if isinstance(value,(list,dict)) else value)
         for key,value in summary.items()} for summary in summaries])
    _write_csv(OUT/"inner_entry_comparison.csv",_entry_comparison(summaries,traces))
    _plot_entry_clock(summaries)



def main():
    OUT.mkdir(parents=True,exist_ok=True)
    model_path=OUT/"consistent_mass_harder.xml"
    shutil.copy2(A3_OUT/"consistent_mass_harder.xml",model_path)
    base,_=_repair_reference(_reference())
    with np.load(A3_OUT/"reference_repaired.npz") as saved:
        for key in ("pos_ref","vel_ref","acc_ref","yaw_ref"):
            if not np.array_equal(np.asarray(base[key]),saved[key]):
                raise RuntimeError(f"A3 frozen reference mismatch: {key}")
    refs={};modifications=[]
    for requested in REQUESTED_OFFSETS_MS:
        ref,info=_phase_reference(base,requested)
        ref["phase_requested_ms"]=requested
        refs[requested]=ref;modifications.append(info)
        np.savez_compressed(OUT/f"reference_shift{requested:+d}ms.npz",
                            pos_ref=ref["pos_ref"],vel_ref=ref["vel_ref"],
                            acc_ref=ref["acc_ref"],yaw_ref=ref["yaw_ref"],
                            ctrl_type=np.asarray(ref["ctrl_type"]))
    _write_csv(OUT/"reference_modification.csv",modifications)
    _write_csv(OUT/"reference_continuity_checks.csv",_continuity_rows(refs))
    _plot_references(base,refs)
    seeds=perturbations()
    contact_rows=[]
    for seed in (0,1,2):
        _,trial_seed,perturbation=seeds[seed]
        for dt in (.0005,.00025):
            for requested in REQUESTED_OFFSETS_MS:
                name=f"shift{requested:+d}_seed{seed}_dt{int(dt*1e6)}us"
                print("phase pilot",name,flush=True)
                row=_short_first_contact(name,model_path,refs[requested],perturbation,
                                         trial_seed,seed,dt)
                contact_rows.append(row)
    baselines={(r["seed_index"],r["physics_timestep_s"]):r["actual_first_physical_contact_s"]
               for r in contact_rows if r["requested_time_offset_ms"]==0}
    for row in contact_rows:
        base_t=baselines[row["seed_index"],row["physics_timestep_s"]]
        row["actual_contact_shift_vs_baseline_ms"]=(row["actual_first_physical_contact_s"]-base_t)*1000
        row["phase_direction_correct"]=(row["requested_time_offset_ms"]==0 or
            np.sign(row["actual_contact_shift_vs_baseline_ms"])==
            np.sign(row["requested_time_offset_ms"]))
        row["phase_shift_resolved"]=(row["requested_time_offset_ms"]==0 or
            abs(row["actual_contact_shift_vs_baseline_ms"])>=PHASE_RESOLUTION_GATE_S*1000)
    _write_csv(OUT/"first_contact_states.csv",[
        {k:(json.dumps(v) if isinstance(v,list) else v) for k,v in row.items()}
        for row in contact_rows])
    _write_csv(OUT/"paired_first_contact_differences.csv",_contact_state_differences(contact_rows))
    _plot_contact_phase(contact_rows)
    gate=all(r["phase_direction_correct"] and r["phase_shift_resolved"] for r in contact_rows)
    with (OUT/"phase_gate.json").open("w") as handle:
        json.dump({"passed":gate,"resolution_threshold_ms":PHASE_RESOLUTION_GATE_S*1000,
                   "planned_event_s":PLANNED_EVENT_S,"checks":len(contact_rows),
                   "failure_trials":[r["trial"] for r in contact_rows
                                     if not (r["phase_direction_correct"] and r["phase_shift_resolved"])]},
                  handle,indent=2)
    if not gate:
        print("Phase operation failed the physical timing gate; full runs stopped",flush=True)
        return
    extended.OUT=OUT
    summaries=[];traces={}
    for seed in (0,1,2):
        _,trial_seed,perturbation=seeds[seed]
        for dt in (.0005,.00025):
            for requested in REQUESTED_OFFSETS_MS:
                name=f"shift{requested:+d}_seed{seed}_dt{int(dt*1e6)}us"
                print("full task",name,flush=True)
                summary,rows=extended._run(name,model_path,refs[requested],seed,
                                            trial_seed,perturbation,dt)
                first=next(r for r in contact_rows if r["trial"]==name)
                if abs(summary["first_physical_hook_contact_s"]-
                       first["actual_first_physical_contact_s"])>dt+1e-9:
                    raise RuntimeError(f"Pilot/full first contact mismatch: {name}")
                late=[r for r in rows if r["time_s"]>=8.2]
                after_first=[r for r in rows if r["time_s"]>=first["actual_first_physical_contact_s"]]
                first_inner=next((r for r in rows if r["inner_region"]),None)
                control_rows=list(csv.DictReader((OUT/f"{name}_controls.csv").open()))
                ranges=np.asarray([[0,20],[-.3,.3],[-.3,.3],[-.3,.3]])
                fractions=[]
                for control_row in control_rows:
                    values=np.asarray([float(control_row[key]) for key in (
                        "raw_thrust_n","raw_roll_nm","raw_pitch_nm","raw_yaw_nm")])
                    fractions.append(max(abs(values[k])/max(abs(ranges[k])) for k in range(4)))
                summary.update({"requested_time_offset_ms":requested,
                                "actual_contact_shift_vs_baseline_ms":first["actual_contact_shift_vs_baseline_ms"],
                                "contact_before_mass_switch":first["contact_before_mass_switch"],
                                "contact_to_inner_entry_ms":(summary["first_inner_region_s"]-
                                    first["actual_first_physical_contact_s"])*1000,
                                "max_penetration_after_contact_mm":max(r["max_capsule_penetration_mm"]
                                    for r in after_first),
                                "first_inner_depth_mm":first_inner["inside_depth_mm"] if first_inner else np.nan,
                                "first_inner_contact_pairs":first_inner["hook_contact_pairs"] if first_inner else "",
                                "first_inner_force_n":first_inner["inner_force_sum_n"] if first_inner else np.nan,
                                "first_inner_penetration_mm":first_inner["max_capsule_penetration_mm"]
                                    if first_inner else np.nan,
                                "max_raw_control_fraction_of_limit":max(fractions),
                                "raw_control_updates_exceeding_limit":sum(f>1+1e-10 for f in fractions),
                                "max_tracking_error_around_contact_m":max(r["tracking_position_error_m"]
                                    for r in rows if 4.0<=r["time_s"]<=4.8)})
                with (OUT/f"{name}_summary.json").open("w") as handle:json.dump(summary,handle,indent=2)
                summaries.append(summary);traces[name]=rows
    _write_csv(OUT/"eighteen_trial_summary.csv",[
        {k:(json.dumps(v) if isinstance(v,(list,dict)) else v) for k,v in row.items()}
        for row in summaries])
    _write_csv(OUT/"inner_entry_comparison.csv",_entry_comparison(summaries,traces))
    _plot_entry_clock(summaries)
    _plot_entry_process(traces,contact_rows)
    with (OUT/"protocol.json").open("w") as handle:
        json.dump({"planned_event_s":PLANNED_EVENT_S,
                   "requested_offsets_ms":REQUESTED_OFFSETS_MS,
                   "pulse_window_s":[START_S,RISE_END_S,FALL_START_S,END_S],
                   "pulse_type":"C2 smootherstep rise, constant plateau, C2 smootherstep fall",
                   "fixed_model":"A3-Extended consistent_mass_harder.xml",
                   "reference":"A3 repaired CoM P/V/A plus local X pulse only",
                   "controller":"original RobustGeomControl with unchanged 4.20 s mode switch",
                   "phase_gate_threshold_ms":PHASE_RESOLUTION_GATE_S*1000,
                   "end_time_s":(len(base["pos_ref"])-1)*DT},handle,indent=2)


if __name__=="__main__":
    if sys.argv[1:]==["--analyze-only"]:
        analyze_existing()
    else:
        main()
