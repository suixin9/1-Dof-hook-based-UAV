"""B1: paired post-contact X-reference recovery on the frozen B0/A3 model.

Run from /home/sx/quadrotor-hook-1DoF:
    /home/sx/hook_env/bin/python -m quadcopter_hook_onedof.tests.validate_postcontact_recovery
"""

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

from quadcopter_hook_onedof.tests import validate_dynamic_inner_entry_full_horizon as extended
from quadcopter_hook_onedof.tests import validate_local_contact_phase as b0
from quadcopter_hook_onedof.tests.audit_hook_geometry import _body, _contacts, _fresh
from quadcopter_hook_onedof.tests.run_experiment1_contact_controllability import perturbations
from quadcopter_hook_onedof.tests.test_hook_tip_flatness_phase1 import DT
from quadcopter_hook_onedof.tests.validate_dynamic_inner_entry import (
    OUT as A3_OUT, _reference, _repair_reference,
)


OUT=Path(__file__).parent/"results"/"postcontact_recovery_b1_20261110"
SOURCE=b0.OUT
RECOVERY_DURATION_S=.31
OFFSETS_MS=(-10,0,10)
SEEDS=(0,1)
TIMESTEP_S=.0005


def _csv(path,rows):
    if not rows:return
    with path.open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def _load_b0():
    contacts={r["trial"]:r for r in csv.DictReader((SOURCE/"first_contact_states.csv").open())}
    summaries={r["trial"]:r for r in csv.DictReader((SOURCE/"eighteen_trial_summary.csv").open())}
    return contacts,summaries


def _fade(time_s,trigger_s):
    """Position/velocity/acceleration multiplier for a C2 quintic return."""
    u=(time_s-trigger_s)/RECOVERY_DURATION_S
    if u<=0:return 1.,0.,0.
    if u>=1:return 0.,0.,0.
    s,ds,d2s=b0._smootherstep(u)
    return 1-s,-ds/RECOVERY_DURATION_S,-d2s/RECOVERY_DURATION_S**2


def _apply_recovery(reference,baseline,amplitude_m,trigger_s):
    """Replace future X samples only after the detected physical contact."""
    if not b0.RISE_END_S<trigger_s<b0.FALL_START_S:
        raise RuntimeError(f"Contact {trigger_s} s was outside B0's flat pulse plateau")
    grid=np.arange(len(reference["pos_ref"]))*DT
    start=int(np.ceil((trigger_s-1e-12)/DT))
    for index in range(start,len(grid)):
        p,v,a=_fade(float(grid[index]),trigger_s)
        reference["pos_ref"][index,0]=baseline["pos_ref"][index,0]+amplitude_m*p
        reference["vel_ref"][index,0]=baseline["vel_ref"][index,0]+amplitude_m*v
        reference["acc_ref"][index,0]=baseline["acc_ref"][index,0]+amplitude_m*a
    return {"trigger_poststep_s":trigger_s,
            "first_changed_control_sample_s":float(grid[start]),
            "recovery_duration_s":RECOVERY_DURATION_S,
            "recovery_end_s":trigger_s+RECOVERY_DURATION_S,
            "initial_delta_position_mm":amplitude_m*1000,
            "initial_delta_velocity_mps":0.,
            "initial_delta_acceleration_mps2":0.,
            "max_abs_reference_x_speed_mps":float(np.max(np.abs(reference["vel_ref"][:,0]))),
            "max_abs_reference_x_acceleration_mps2":float(np.max(np.abs(reference["acc_ref"][:,0]))),
            "max_abs_extra_x_speed_mps":float(np.max(np.abs(reference["vel_ref"][:,0]-baseline["vel_ref"][:,0]))),
            "max_abs_extra_x_acceleration_mps2":float(np.max(np.abs(reference["acc_ref"][:,0]-baseline["acc_ref"][:,0])))}


def _contact_state(model,data,contact):
    point=np.asarray(contact["point_m"],dtype=float)
    normal=np.asarray(contact["normal_geom1_to_geom2_world"],dtype=float)
    if int(model.geom_bodyid[contact["geom1_id"]])!=_body(model,"hook0"):
        normal=-normal
    hook_v=b0._contact_point_velocity(model,data,point,_body(model,"hook0"))
    payload_v=b0._contact_point_velocity(model,data,point,_body(model,"hook1"))
    relative=payload_v-hook_v
    normal_speed=float(normal@relative)
    return {"physics_state_time_s":float(data.time),
            "qpos":data.qpos.copy().tolist(),"qvel":data.qvel.copy().tolist(),
            "contact_pair":f"{contact['hook_geom_id']}/{contact['payload_geom_id']}",
            "point_world_m":point.tolist(),"normal_hook_to_payload_world":normal.tolist(),
            "normal_relative_velocity_mps":normal_speed,
            "tangential_relative_speed_mps":float(np.linalg.norm(relative-normal_speed*normal)),
            "normal_force_n":float(contact["normal_force_n"]),
            "hinge_angle_rad":float(data.qpos[7]),"hinge_rate_rad_s":float(data.qvel[6])}


def _b0_postcontact_state(model_path,contact_row):
    model=mujoco.MjModel.from_xml_path(str(model_path));model.opt.timestep=TIMESTEP_S
    data=_fresh(model,np.asarray(json.loads(contact_row["preimpact_qpos"])),
                np.asarray(json.loads(contact_row["preimpact_qvel"])),
                float(contact_row["actual_first_physical_contact_s"]),
                np.asarray(json.loads(contact_row["raw_control"])))
    mujoco.mj_step(model,data)
    contacts=[c for c in _contacts(model,data) if c["kind"]=="hook_hook"]
    if not contacts:raise RuntimeError("B0 precontact checkpoint produced no physical hook contact")
    return _contact_state(model,data,max(contacts,key=lambda c:c["normal_force_n"]))


def _compare_contact(p1,p2):
    fields=("physics_state_time_s","normal_relative_velocity_mps",
            "tangential_relative_speed_mps","normal_force_n","hinge_angle_rad",
            "hinge_rate_rad_s")
    result={"same_contact_pair":p1["contact_pair"]==p2["contact_pair"]}
    for field in fields:
        result[f"abs_{field}_difference"]=abs(float(p1[field])-float(p2[field]))
    for field in ("qpos","qvel","point_world_m","normal_hook_to_payload_world"):
        result[f"max_abs_{field}_difference"]=float(np.max(np.abs(
            np.asarray(p1[field])-np.asarray(p2[field]))))
    result["passed"]=(result["same_contact_pair"] and
                      result["abs_physics_state_time_s_difference"]<=1e-9 and
                      result["max_abs_qpos_difference"]<=1e-9 and
                      result["max_abs_qvel_difference"]<=1e-9 and
                      result["max_abs_point_world_m_difference"]<=1e-9 and
                      result["max_abs_normal_hook_to_payload_world_difference"]<=1e-9 and
                      result["abs_normal_relative_velocity_mps_difference"]<=1e-9 and
                      result["abs_tangential_relative_speed_mps_difference"]<=1e-9 and
                      result["abs_hinge_angle_rad_difference"]<=1e-9 and
                      result["abs_hinge_rate_rad_s_difference"]<=1e-9)
    return result


def _trace_columns(path):
    rows=[]
    with path.open() as handle:
        for r in csv.DictReader(handle):
            rows.append({"time_s":float(r["time_s"]),
                         "inside_depth_mm":float(r["inside_depth_mm"]),
                         "max_capsule_penetration_mm":float(r["max_capsule_penetration_mm"]),
                         "weighted_tangential_slip_mps":float(r["weighted_tangential_slip_mps"]),
                         "hook_contact_pairs":r["hook_contact_pairs"],
                         "inner_region":r["inner_region"]=="True"})
    return rows


def _interp(rows,key,grid,origin):
    x=np.asarray([r["time_s"]-origin for r in rows])
    y=np.asarray([r[key] for r in rows])
    return np.interp(grid,x,y)


def _plot(pairs,traces):
    fig,axes=plt.subplots(2,2,figsize=(11,7),sharex=True)
    colors={-10:"tab:blue",0:"black",10:"tab:orange"}
    for seed in SEEDS:
        for offset in OFFSETS_MS:
            row=next(r for r in pairs if r["seed_index"]==seed and
                     r["requested_offset_ms"]==offset)
            for policy,style in (("P1","--"),("P2","-")):
                data=traces[(seed,offset,policy)]
                first=row[f"{policy}_first_contact_s"]
                focus=[r for r in data if first-.025<=r["time_s"]<=first+.35]
                x=[r["time_s"]-first for r in focus]
                label=f"{offset:+d} ms {policy}"
                axes[seed,0].plot(x,[r["inside_depth_mm"] for r in focus],
                                  color=colors[offset],ls=style,lw=1,label=label)
                axes[seed,1].plot(x,[r["max_capsule_penetration_mm"] for r in focus],
                                  color=colors[offset],ls=style,lw=1,label=label)
        for ax in axes[seed]:ax.grid(alpha=.3);ax.axvline(0,color="gray",ls=":",lw=.8)
        axes[seed,0].set_ylabel(f"seed {seed}: inner depth (mm)")
        axes[seed,1].set_ylabel(f"seed {seed}: penetration (mm)")
    axes[0,0].legend(fontsize=7,ncol=2)
    axes[-1,0].set_xlabel("time since physical first contact (s)")
    axes[-1,1].set_xlabel("time since physical first contact (s)")
    fig.tight_layout();fig.savefig(OUT/"paired_entry_depth_penetration.png",dpi=180);plt.close(fig)


def analyze_existing():
    """Audit saved P2 references and draw paired slip/reference plots."""
    pairs=list(csv.DictReader((OUT/"paired_summary.csv").open()))
    recoveries=list(csv.DictReader((OUT/"recovery_feasibility.csv").open()))
    baseline,_=_repair_reference(_reference())
    grid=np.arange(len(baseline["pos_ref"]))*DT
    checks=[];comparison=[];control_differences=[]
    fig_ref,axs=plt.subplots(2,3,figsize=(13,7),sharex=True)
    fig_slip,slip_axes=plt.subplots(2,1,figsize=(10,6),sharex=True)
    colors={-10:"tab:blue",0:"black",10:"tab:orange"}
    for recovery in recoveries:
        seed=int(recovery["seed_index"]);offset=int(recovery["requested_offset_ms"])
        p2_name=recovery["trial"]
        p1_name=f"shift{offset:+d}_seed{seed}_dt500us"
        trigger=float(recovery["trigger_poststep_s"])
        amplitude=float(recovery["initial_delta_position_mm"])/1000
        with np.load(OUT/f"{p2_name}_reference.npz") as saved:
            p2={key:saved[key].copy() for key in ("pos_ref","vel_ref","acc_ref")}
        with np.load(SOURCE/f"reference_shift{offset:+d}ms.npz") as saved:
            p1={key:saved[key].copy() for key in ("pos_ref","vel_ref","acc_ref")}
        pre=grid<=trigger+1e-12
        mask=(grid>=4.0)&(grid<=4.6)
        check={"trial":p2_name,"seed_index":seed,"requested_offset_ms":offset,
               "contact_trigger_s":trigger,"recovery_end_s":trigger+RECOVERY_DURATION_S,
               "precontact_PVA_exact":all(np.array_equal(p2[key][pre],p1[key][pre])
                                          for key in ("pos_ref","vel_ref","acc_ref")),
               "YZ_PVA_exact":all(np.array_equal(p2[key][:,1:],p1[key][:,1:])
                                  for key in ("pos_ref","vel_ref","acc_ref"))}
        for knot_name,knot in (("trigger",trigger),("end",trigger+RECOVERY_DURATION_S)):
            left=np.asarray(_fade(knot-1e-9,trigger))*amplitude
            right=np.asarray(_fade(knot+1e-9,trigger))*amplitude
            for index,key in enumerate(("position_m","velocity_mps","acceleration_mps2")):
                check[f"{knot_name}_{key}_one_sided_gap"]=abs(right[index]-left[index])
        active=grid>=float(recovery["first_changed_control_sample_s"])-1e-12
        expected=np.asarray([_fade(t,trigger) for t in grid[active]])*amplitude
        for index,key in enumerate(("pos_ref","vel_ref","acc_ref")):
            error=p2[key][active,0]-baseline[key][active,0]-expected[:,index]
            check[f"max_{key}_analytic_delta_error"]=float(np.max(np.abs(error)))
            check[f"max_P2_minus_P1_{key}_local_x"]=float(np.max(np.abs(
                p2[key][mask,0]-p1[key][mask,0])))
        check["local_max_P2_x_speed_mps"]=float(np.max(np.abs(p2["vel_ref"][mask,0])))
        check["local_max_P2_x_acceleration_mps2"]=float(np.max(np.abs(p2["acc_ref"][mask,0])))
        if not check["precontact_PVA_exact"] or not check["YZ_PVA_exact"]:
            raise RuntimeError(f"P2 reference equivalence failed: {p2_name}")
        checks.append(check)
        for col,key in enumerate(("pos_ref","vel_ref","acc_ref")):
            axs[seed,col].plot(grid[mask],p1[key][mask,0],color=colors[offset],ls="--",
                               lw=1,label=f"{offset:+d} ms P1")
            axs[seed,col].plot(grid[mask],p2[key][mask,0],color=colors[offset],
                               lw=1,label=f"{offset:+d} ms P2")
        t1=_trace_columns(SOURCE/f"{p1_name}_trace.csv")
        t2=_trace_columns(OUT/f"{p2_name}_trace.csv")
        paired=next(r for r in pairs if int(r["seed_index"])==seed and
                    int(r["requested_offset_ms"])==offset)
        first=float(paired["P1_first_contact_s"])
        for policy,data in (("P1",t1),("P2",t2)):
            inner=next((r for r in data if r["inner_region"]),None)
            if inner:
                paired[f"{policy}_first_inner_depth_mm"]=inner["inside_depth_mm"]
                paired[f"{policy}_first_inner_penetration_mm"]=inner["max_capsule_penetration_mm"]
                paired[f"{policy}_first_inner_slip_mps"]=inner["weighted_tangential_slip_mps"]
            slips=[r["weighted_tangential_slip_mps"] for r in data
                   if first<=r["time_s"]<=first+.35 and
                   np.isfinite(r["weighted_tangential_slip_mps"])]
            paired[f"{policy}_entry_slip_mean_mps"]=float(np.mean(slips))
            paired[f"{policy}_entry_slip_max_mps"]=float(np.max(slips))
        for policy,data,ls in (("P1",t1,"--"),("P2",t2,"-")):
            focus=[r for r in data if first-.01<=r["time_s"]<=first+.35]
            slip_axes[seed].plot([r["time_s"]-first for r in focus],
                                 [r["weighted_tangential_slip_mps"] for r in focus],
                                 color=colors[offset],ls=ls,lw=.9,
                                 label=f"{offset:+d} ms {policy}")
        comparison.append({"trial":p2_name,"seed_index":seed,"requested_offset_ms":offset,
                           "max_P2_minus_P1_X_position_mm":check["max_P2_minus_P1_pos_ref_local_x"]*1000,
                           "max_P2_minus_P1_X_velocity_mps":check["max_P2_minus_P1_vel_ref_local_x"],
                           "max_P2_minus_P1_X_acceleration_mps2":check["max_P2_minus_P1_acc_ref_local_x"]})
        controls1={round(float(r["time_s"]),6):r for r in csv.DictReader(
            (SOURCE/f"{p1_name}_controls.csv").open())}
        controls2={round(float(r["time_s"]),6):r for r in csv.DictReader(
            (OUT/f"{p2_name}_controls.csv").open())}
        if controls1.keys()!=controls2.keys():
            raise RuntimeError(f"P1/P2 control clocks differ: {p2_name}")
        control_row={"trial":p2_name,"seed_index":seed,"requested_offset_ms":offset}
        local_times=[t for t in controls1 if trigger<=t<=4.60]
        for key in ("raw_thrust_n","raw_roll_nm","raw_pitch_nm","raw_yaw_nm"):
            control_row[f"max_abs_P2_minus_P1_{key}_postcontact"]=max(
                abs(float(controls2[t][key])-float(controls1[t][key]))
                for t in local_times)
        control_differences.append(control_row)
    _csv(OUT/"P2_reference_continuity.csv",checks)
    _csv(OUT/"P2_vs_P1_reference_difference.csv",comparison)
    _csv(OUT/"P2_vs_P1_control_difference.csv",control_differences)
    _csv(OUT/"paired_summary.csv",pairs)
    spread=[]
    for seed in SEEDS:
        for policy in ("P1","P2"):
            relevant={offset:next(r for r in pairs if int(r["seed_index"])==seed and
                                  int(r["requested_offset_ms"])==offset)
                      for offset in (-10,10)}
            curves={}
            for offset in (-10,10):
                name=f"shift{offset:+d}_seed{seed}_dt500us"
                source=(SOURCE/f"{name}_trace.csv" if policy=="P1" else
                        OUT/f"p2_{name}_trace.csv")
                trace=_trace_columns(source)
                first=float(relevant[offset][f"{policy}_first_contact_s"])
                grid_relative=np.arange(0,.3501,.001)
                curves[offset]={key:_interp(trace,key,grid_relative,first)
                                for key in ("inside_depth_mm","max_capsule_penetration_mm")}
            depth_difference=curves[-10]["inside_depth_mm"]-curves[10]["inside_depth_mm"]
            penetration_difference=(curves[-10]["max_capsule_penetration_mm"]-
                                    curves[10]["max_capsule_penetration_mm"])
            spread.append({"seed_index":seed,"policy":policy,
                           "early_minus_late_entry_lag_ms":float(
                               relevant[-10][f"{policy}_contact_to_inner_ms"])-float(
                               relevant[10][f"{policy}_contact_to_inner_ms"]),
                           "early_vs_late_contact_aligned_depth_RMS_mm":float(
                               np.sqrt(np.mean(depth_difference**2))),
                           "early_vs_late_contact_aligned_penetration_RMS_mm":float(
                               np.sqrt(np.mean(penetration_difference**2)))})
    _csv(OUT/"phase_spread_by_policy.csv",spread)
    for seed in SEEDS:
        for col,label in enumerate(("X position (m)","X velocity (m/s)","X acceleration (m/s²)")):
            axs[seed,col].grid(alpha=.3);axs[seed,col].set_ylabel(f"seed {seed}: {label}")
        slip_axes[seed].grid(alpha=.3)
        slip_axes[seed].set_ylabel(f"seed {seed}: slip (m/s)")
        slip_axes[seed].axvline(0,color="gray",ls=":",lw=.8)
    axs[0,0].legend(fontsize=7,ncol=2)
    for ax in axs[-1]:ax.set_xlabel("absolute time (s)")
    slip_axes[0].legend(fontsize=7,ncol=3)
    slip_axes[-1].set_xlabel("time since physical first contact (s)")
    fig_ref.tight_layout();fig_ref.savefig(OUT/"paired_X_reference_PVA.png",dpi=180)
    fig_slip.tight_layout();fig_slip.savefig(OUT/"paired_entry_slip.png",dpi=180)
    plt.close(fig_ref);plt.close(fig_slip)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    model_path=OUT/"consistent_mass_harder.xml"
    shutil.copy2(SOURCE/"consistent_mass_harder.xml",model_path)
    if hashlib.sha256(model_path.read_bytes()).digest()!=hashlib.sha256(
            (A3_OUT/"consistent_mass_harder.xml").read_bytes()).digest():
        raise RuntimeError("Frozen model differs from A3")
    baseline,_=_repair_reference(_reference())
    with np.load(A3_OUT/"reference_repaired.npz") as frozen:
        for key in ("pos_ref","vel_ref","acc_ref","yaw_ref"):
            if not np.array_equal(baseline[key],frozen[key]):
                raise RuntimeError(f"A3 reference mismatch: {key}")
    b0_contacts,b0_summaries=_load_b0()
    extended.OUT=OUT
    pairs=[];checks=[];traces={};recovery_info=[]
    for seed in SEEDS:
        _,trial_seed,disturbance=perturbations()[seed]
        for offset in OFFSETS_MS:
            p1_name=f"shift{offset:+d}_seed{seed}_dt500us"
            p2_name=f"p2_shift{offset:+d}_seed{seed}_dt500us"
            p1=b0_summaries[p1_name];contact_row=b0_contacts[p1_name]
            if int(p1["random_seed"])!=trial_seed:
                raise RuntimeError("Seed differs from B0")
            reference,_=b0._phase_reference(baseline,offset)
            with np.load(SOURCE/f"reference_shift{offset:+d}ms.npz") as saved:
                for key in ("pos_ref","vel_ref","acc_ref","yaw_ref"):
                    if not np.array_equal(reference[key],saved[key]):
                        raise RuntimeError(f"P1/P2 precontact reference mismatch: {key}")
            initial_pos=reference["pos_ref"].copy()
            initial_vel=reference["vel_ref"].copy()
            initial_acc=reference["acc_ref"].copy()
            amplitude=-float(baseline["vel_ref"][int(round(4.2/DT)),0])*offset/1000
            state={}
            original=extended._contacts
            def trigger_contacts(model,data):
                contacts=original(model,data)
                if not state and any(c["kind"]=="hook_hook" for c in contacts):
                    c=max((item for item in contacts if item["kind"]=="hook_hook"),
                          key=lambda item:item["normal_force_n"])
                    state["contact"]=_contact_state(model,data,c)
                    state["recovery"]=_apply_recovery(reference,baseline,amplitude,float(data.time))
                return contacts
            extended._contacts=trigger_contacts
            print("P2 full task",p2_name,flush=True)
            try:
                summary,_=extended._run(p2_name,model_path,reference,seed,trial_seed,
                                        disturbance,TIMESTEP_S)
            finally:
                extended._contacts=original
            if not state:raise RuntimeError(f"P2 lacked physical hook contact: {p2_name}")
            b0_state=_b0_postcontact_state(model_path,contact_row)
            check=_compare_contact(b0_state,state["contact"])
            check.update({"trial":p2_name,"seed_index":seed,"requested_offset_ms":offset,
                          "B0_first_physical_contact_s":float(p1["first_physical_hook_contact_s"]),
                          "P2_first_physical_contact_s":summary["first_physical_hook_contact_s"]})
            if abs(check["B0_first_physical_contact_s"]-
                   check["P2_first_physical_contact_s"])>1e-9:
                check["passed"]=False
            checks.append(check)
            if not check["passed"]:
                _csv(OUT/"precontact_equivalence.csv",checks)
                raise RuntimeError(f"P1/P2 first contact state mismatch: {p2_name}: {check}")
            # At contact the B0 pulse is flat; replacement begins no earlier than
            # the first control sample after the physical event.
            changed_start=state["recovery"]["first_changed_control_sample_s"]
            n=int(round(changed_start/DT))
            for key,before in (("pos_ref",initial_pos),("vel_ref",initial_vel),
                               ("acc_ref",initial_acc)):
                if not np.array_equal(reference[key][:n],before[:n]):
                    raise RuntimeError("P2 modified a precontact reference sample")
            if not all(np.array_equal(reference[key][:,1:],baseline[key][:,1:])
                       for key in ("pos_ref","vel_ref","acc_ref")):
                raise RuntimeError("P2 changed Y/Z reference")
            np.savez_compressed(OUT/f"{p2_name}_reference.npz",
                                pos_ref=reference["pos_ref"],vel_ref=reference["vel_ref"],
                                acc_ref=reference["acc_ref"],yaw_ref=reference["yaw_ref"],
                                ctrl_type=np.asarray(reference["ctrl_type"]))
            with (OUT/f"{p2_name}_first_contact_state.json").open("w") as handle:
                json.dump(state["contact"],handle,indent=2)
            control_rows=list(csv.DictReader((OUT/f"{p2_name}_controls.csv").open()))
            raw_fraction=[]
            for row in control_rows:
                v=[float(row[key]) for key in ("raw_thrust_n","raw_roll_nm",
                                              "raw_pitch_nm","raw_yaw_nm")]
                raw_fraction.append(max(abs(v[0])/20.,*(abs(x)/.3 for x in v[1:])))
            state["recovery"]["max_raw_control_fraction_of_limit"]=max(raw_fraction)
            state["recovery"]["raw_control_updates_exceeding_limit"]=sum(
                x>1+1e-10 for x in raw_fraction)
            state["recovery"].update({"trial":p2_name,"seed_index":seed,
                                      "requested_offset_ms":offset})
            recovery_info.append(state["recovery"])
            if state["recovery"]["raw_control_updates_exceeding_limit"]:
                _csv(OUT/"recovery_feasibility.csv",recovery_info)
                raise RuntimeError(f"P2 actuator command exceeded frozen XML bounds: {p2_name}")
            p1_trace=_trace_columns(SOURCE/f"{p1_name}_trace.csv")
            p2_trace=_trace_columns(OUT/f"{p2_name}_trace.csv")
            traces[(seed,offset,"P1")]=p1_trace
            traces[(seed,offset,"P2")]=p2_trace
            first_p1=float(p1["first_physical_hook_contact_s"])
            first_p2=float(summary["first_physical_hook_contact_s"])
            grid=np.arange(0,.3501,.001)
            depth1=_interp(p1_trace,"inside_depth_mm",grid,first_p1)
            depth2=_interp(p2_trace,"inside_depth_mm",grid,first_p2)
            pen1=_interp(p1_trace,"max_capsule_penetration_mm",grid,first_p1)
            pen2=_interp(p2_trace,"max_capsule_penetration_mm",grid,first_p2)
            slip1=_interp(p1_trace,"weighted_tangential_slip_mps",grid,first_p1)
            slip2=_interp(p2_trace,"weighted_tangential_slip_mps",grid,first_p2)
            valid=np.isfinite(slip1)&np.isfinite(slip2)
            inner1=next((r for r in p1_trace if r["inner_region"]),None)
            inner2=next((r for r in p2_trace if r["inner_region"]),None)
            pair={"seed_index":seed,"random_seed":trial_seed,
                  "requested_offset_ms":offset,"physics_timestep_s":TIMESTEP_S,
                  "planned_event_s":4.2,
                  "contact_before_event":first_p2<4.2,
                  "P1_first_contact_s":first_p1,"P2_first_contact_s":first_p2,
                  "P1_first_inner_s":float(p1["first_inner_region_s"]),
                  "P2_first_inner_s":float(summary["first_inner_region_s"]),
                  "P1_contact_to_inner_ms":(float(p1["first_inner_region_s"])-first_p1)*1000,
                  "P2_contact_to_inner_ms":(float(summary["first_inner_region_s"])-first_p2)*1000,
                  "P2_minus_P1_entry_lag_ms":(float(summary["first_inner_region_s"])-
                                              float(p1["first_inner_region_s"]))*1000,
                  "P1_first_inner_pairs":inner1["hook_contact_pairs"] if inner1 else "",
                  "P2_first_inner_pairs":inner2["hook_contact_pairs"] if inner2 else "",
                  "P1_max_physics_penetration_mm":float(p1["max_physics_step_contact_penetration_mm"]),
                  "P2_max_physics_penetration_mm":float(summary["max_physics_step_contact_penetration_mm"]),
                  "P1_late_max_physics_penetration_mm":float(p1["late_max_physics_step_contact_penetration_mm"]),
                  "P2_late_max_physics_penetration_mm":float(summary["late_max_physics_step_contact_penetration_mm"]),
                  "entry_depth_RMS_P2_minus_P1_mm":float(np.sqrt(np.mean((depth2-depth1)**2))),
                  "entry_penetration_RMS_P2_minus_P1_mm":float(np.sqrt(np.mean((pen2-pen1)**2))),
                  "entry_slip_RMS_P2_minus_P1_mps":float(np.sqrt(np.mean((slip2[valid]-slip1[valid])**2)))
                    if np.any(valid) else np.nan,
                  "P1_phase2_label":p1["phase2_event_label"],
                  "P2_phase2_label":summary["phase2_event_label"],
                  "P1_a3_label":p1["a3_full_horizon_label"],
                  "P2_a3_label":summary["a3_full_horizon_label"],
                  "P2_late_inner_region_ratio":summary["late_inner_region_ratio"],
                  "P2_late_physical_contact_ratio":summary["late_physical_contact_ratio"],
                  "P2_late_normal_flips":summary["late_abrupt_normal_flip_count"],
                  "P2_final_inside_depth_mm":summary["final_inside_depth_mm"]}
            pairs.append(pair)
            _csv(OUT/"paired_summary.csv",pairs)
            _csv(OUT/"precontact_equivalence.csv",checks)
            _csv(OUT/"recovery_feasibility.csv",recovery_info)
    _plot(pairs,traces)
    with (OUT/"protocol.json").open("w") as handle:
        json.dump({"source_P1_dir":str(SOURCE),"P2_frozen_model":"consistent_mass_harder.xml",
                   "recovery_duration_s":RECOVERY_DURATION_S,
                   "trigger":"first positive-force hook-hook contact after physics step",
                   "recovery":"C2 smootherstep from current B0 delta P/V/A to zero, X only",
                   "control_period_s":DT,"physics_timestep_s":TIMESTEP_S,
                   "planned_event_s":4.2,"end_time_s":13.39,
                   "P1_reused_trials":len(pairs),"P2_new_full_runs":len(pairs)},handle,indent=2)
    analyze_existing()


if __name__=="__main__":
    if sys.argv[1:]==["--analyze-only"]:
        analyze_existing()
    else:
        main()
