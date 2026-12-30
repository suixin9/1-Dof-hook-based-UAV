"""Full-horizon extension of the frozen A3 dynamic inner-entry experiment.

Run from /home/sx/quadrotor-hook-1DoF with
    /home/sx/hook_env/bin/python -m quadcopter_hook_onedof.tests.validate_dynamic_inner_entry_full_horizon
"""

import csv
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from quadcopter_hook_onedof.ctrl.RobustGeomControl import RobustGeomControl
from quadcopter_hook_onedof.tests.audit_hook_geometry import (
    _body, _contacts, _fresh, _record, _plot_snapshot, _site,
)
from quadcopter_hook_onedof.tests.run_experiment1_contact_controllability import perturbations
from quadcopter_hook_onedof.tests.test_hook_capture_phase2 import _escape_margin_from_payload_frame
from quadcopter_hook_onedof.tests.test_hook_tip_flatness_phase1 import DT
from quadcopter_hook_onedof.tests.test_preimpact_state_transportation import (
    CONTACT_SUCCESS_RATIO, FIRST_PEAK_WINDOW_S,
)
from quadcopter_hook_onedof.tests.validate_dynamic_inner_entry import (
    OUT as A3_OUT, _longest_true_span, _reference, _repair_reference, _sample,
)


OUT=Path(__file__).parent/"results"/"dynamic_inner_entry_full_horizon_20261110"


def _write_csv(path,rows):
    if not rows:return
    with path.open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def _frozen_inputs():
    source=A3_OUT/"consistent_mass_harder.xml"
    dest=OUT/"consistent_mass_harder.xml"
    shutil.copy2(source,dest)
    baseline=_reference()
    repaired,repair_info=_repair_reference(baseline)
    with np.load(A3_OUT/"reference_repaired.npz") as saved:
        for key in ("pos_ref","vel_ref","acc_ref","yaw_ref"):
            if not np.array_equal(np.asarray(repaired[key]),saved[key]):
                raise RuntimeError(f"A3 frozen reference differs: {key}")
        if list(repaired["ctrl_type"])!=list(saved["ctrl_type"]):
            raise RuntimeError("A3 frozen control mode sequence differs")
    np.savez_compressed(OUT/"frozen_reference.npz",
                        pos_ref=repaired["pos_ref"],vel_ref=repaired["vel_ref"],
                        acc_ref=repaired["acc_ref"],yaw_ref=repaired["yaw_ref"],
                        ctrl_type=np.asarray(repaired["ctrl_type"]))
    return dest,baseline,repaired,repair_info


def _reference_debug_audit(baseline,repaired,repair_info):
    hook={key:np.asarray(baseline[f"hook_{key}_ref"])
          for key in ("pos","vel","acc")}
    old={key:np.asarray(baseline[f"{key}_ref"])
         for key in ("pos","vel","acc")}
    new={key:np.asarray(repaired[f"{key}_ref"])
         for key in ("pos","vel","acc")}
    rows=[]
    for index in range(int(round(4.0/DT)),int(round(4.4/DT))+1):
        row={"time_s":index*DT}
        for key,unit in (("pos","m"),("vel","mps"),("acc","mps2")):
            row[f"old_hook_debug_{key}_xyz_{unit}"]=json.dumps(hook[key][index].tolist())
            row[f"old_quad_{key}_xyz_{unit}"]=json.dumps(old[key][index].tolist())
            row[f"repaired_quad_{key}_xyz_{unit}"]=json.dumps(new[key][index].tolist())
            row[f"repaired_minus_old_quad_{key}_norm_{unit}"]=float(
                np.linalg.norm(new[key][index]-old[key][index]))
            row[f"repaired_quad_minus_old_hook_{key}_norm_{unit}"]=float(
                np.linalg.norm(new[key][index]-hook[key][index]))
        rows.append(row)
    _write_csv(OUT/"reference_hook_debug_difference.csv",rows)
    summary={"repair_window_s":[4.05,4.35],
             "old_hook_debug_recomputed":False,
             "warning":"Hook-tip debug and quadrotor CoM references are different physical points. The local quadrotor splice is not a full flatness-trajectory reconstruction.",
             "repair_info":repair_info}
    for key,unit in (("pos","m"),("vel","mps"),("acc","mps2")):
        summary[f"max_repaired_minus_old_quad_{key}_{unit}"]=max(
            x[f"repaired_minus_old_quad_{key}_norm_{unit}"] for x in rows)
        summary[f"max_repaired_quad_minus_old_hook_{key}_{unit}"]=max(
            x[f"repaired_quad_minus_old_hook_{key}_norm_{unit}"] for x in rows)
    with (OUT/"reference_hook_debug_audit.json").open("w") as handle:
        json.dump(summary,handle,indent=2)
    fig,axes=plt.subplots(3,2,figsize=(12,7),sharex=True)
    t=[r["time_s"] for r in rows]
    for row,(key,unit) in enumerate((("pos","m"),("vel","mps"),("acc","mps2"))):
        axes[row,0].plot(t,[r[f"repaired_minus_old_quad_{key}_norm_{unit}"] for r in rows],
                         color="tab:blue")
        axes[row,1].plot(t,[r[f"repaired_quad_minus_old_hook_{key}_norm_{unit}"] for r in rows],
                         color="tab:orange")
        axes[row,0].set_ylabel(f"{key} difference ({unit})")
    axes[0,0].set_title("repaired CoM vs old CoM")
    axes[0,1].set_title("repaired CoM vs old hook-tip debug")
    axes[2,0].set_xlabel("reference time (s)")
    axes[2,1].set_xlabel("reference time (s)")
    for ax in axes.ravel():ax.grid(alpha=.3);ax.axvline(4.2,color="gray",ls="--",lw=.8)
    fig.tight_layout();fig.savefig(OUT/"reference_hook_debug_difference.png",dpi=180);plt.close(fig)
    return summary


def _contact_detection(model,data):
    hook=_body(model,"hook0")
    payload={_body(model,"hook1"),_body(model,"load1")}
    return any((int(model.geom_bodyid[c.geom1])==hook and
                int(model.geom_bodyid[c.geom2]) in payload) or
               (int(model.geom_bodyid[c.geom2])==hook and
                int(model.geom_bodyid[c.geom1]) in payload)
               for c in data.contact[:data.ncon])


def _contact_penetration(model,data):
    hook=_body(model,"hook0");payload=_body(model,"hook1")
    distances=[-float(c.dist)*1000 for c in data.contact[:data.ncon]
               if {int(model.geom_bodyid[c.geom1]),int(model.geom_bodyid[c.geom2])}=={hook,payload}]
    return max(0.,max(distances,default=0.))


def _canonical_normals(model,data):
    hook=_body(model,"hook0")
    result={}
    for item in _contacts(model,data):
        if item["kind"]!="hook_hook":continue
        normal=np.asarray(item["normal_geom1_to_geom2_world"],dtype=float)
        if int(model.geom_bodyid[item["geom1_id"]])!=hook:normal=-normal
        result[(item["hook_geom_id"],item["payload_geom_id"])]=(
            normal,float(item["normal_force_n"]),float(item["distance_m"])*1000)
    return result


def _relative_hook_rates(model,data):
    """Relative hook-origin translation and rotation rates in hook0 coordinates."""
    h=_body(model,"hook0");p=_body(model,"hook1")
    point_h=data.xpos[h].copy();point_p=data.xpos[p].copy()
    jac_h=np.zeros((3,model.nv));rot_h=np.zeros((3,model.nv))
    jac_p=np.zeros((3,model.nv));rot_p=np.zeros((3,model.nv))
    mujoco.mj_jac(model,data,jac_h,rot_h,point_h,h)
    mujoco.mj_jac(model,data,jac_p,rot_p,point_p,p)
    velocity_h=jac_h@data.qvel;velocity_p=jac_p@data.qvel
    omega_h=rot_h@data.qvel;omega_p=rot_p@data.qvel
    R_h=data.xmat[h].reshape(3,3)
    translation_rate=R_h.T@(velocity_p-velocity_h-np.cross(omega_h,point_p-point_h))
    angular_rate=R_h.T@(omega_p-omega_h)
    return translation_rate,angular_rate


def _run(name,model_path,reference,seed_index,trial_seed,perturbation,timestep_s):
    model=mujoco.MjModel.from_xml_path(str(model_path))
    model.opt.timestep=timestep_s
    data=mujoco.MjData(model)
    mujoco.mj_step(model,data)
    controller=RobustGeomControl(model,data,drone_type="large_quad")
    base_mass=controller.mass
    pos,vel,acc=(reference[key] for key in ("pos_ref","vel_ref","acc_ref"))
    yaw,modes=reference["yaw_ref"],reference["ctrl_type"]
    drone_quat=np.roll(Rotation.from_euler("xyz",[0,perturbation["theta"],yaw[0]]).as_quat(),1)
    data.qpos[:8]=np.hstack((pos[0]+perturbation["drone_pos"],drone_quat,perturbation["alpha"]))
    data.qpos[8:]=np.hstack((reference["init_pos_load"][:2],0.,
                            np.roll(Rotation.from_euler("xyz",[0,0,reference["init_yaw_load"]]).as_quat(),1)))
    data.qvel[:]=0.;data.qvel[:3]=perturbation["drone_vel"]
    data.time=0.;mujoco.mj_forward(model,data)
    initial_load=data.qpos[8:15].copy()
    control_stride=int(round(DT/timestep_s))
    if abs(control_stride*timestep_s-DT)>1e-12:raise RuntimeError("Control period not commensurate")
    end_time=(len(pos)-1)*DT
    n_steps=int(round(end_time/timestep_s))
    event_time=next(i for i,m in enumerate(modes) if "geom_load" in m)*DT
    lift_completion=event_time+float(reference["common_post_policy"]["lift_total_duration_s"])
    physics_t=[];detected_hist=[];physical_hist=[];margin_hist=[];contact_pen_hist=[];flip_hist=[]
    rows=[];controls=[];flip_events=[];snapshots={}
    first_detect=np.nan;first_force=np.nan;prev_normals={}
    late_max_contact_pen=0.;all_max_contact_pen=0.
    for step in range(n_steps+1):
        t=step*timestep_s
        index=min(step//control_stride,len(pos)-1)
        mode=modes[index]
        if step%control_stride==0 and step<n_steps:
            controller.mass=base_mass+(float(mode[-5:]) if "geom_load" in mode else 0.)
            data.ctrl[:]=controller.compute_pos_control(
                data.qpos[:3].copy(),data.xquat[1].copy(),data.qvel[:3].copy(),
                data.sensordata[:3].copy(),pos[index],target_vel=vel[index],
                target_acc=acc[index],target_rpy=np.array([0.,0.,yaw[index]]))
            controls.append({"time_s":t,"mode":mode,
                             "raw_thrust_n":float(data.ctrl[0]),"raw_roll_nm":float(data.ctrl[1]),
                             "raw_pitch_nm":float(data.ctrl[2]),"raw_yaw_nm":float(data.ctrl[3])})
        sample=(step%control_stride==0 or
                (4.1<=t<=4.8 and step%int(round(.001/timestep_s))==0) or
                (4.8<t<=end_time and step%int(round(.005/timestep_s))==0))
        if sample:
            fresh=_fresh(model,data.qpos.copy(),data.qvel.copy(),float(data.time),data.ctrl.copy())
            row=_sample(model,fresh,t,mode)
            relative_rate,relative_angular_rate=_relative_hook_rates(model,fresh)
            row.update({"drone_x_m":float(data.qpos[0]),"drone_y_m":float(data.qpos[1]),
                        "drone_z_m":float(data.qpos[2]),
                        "load_x_m":float(data.qpos[8]),"load_y_m":float(data.qpos[9]),
                        "load_z_m":float(data.qpos[10]),
                        "drone_vx_mps":float(data.qvel[0]),"drone_vy_mps":float(data.qvel[1]),
                        "drone_vz_mps":float(data.qvel[2]),
                        "load_vx_mps":float(data.qvel[7]),"load_vy_mps":float(data.qvel[8]),
                        "load_vz_mps":float(data.qvel[9]),
                        "tracking_position_error_m":float(np.linalg.norm(data.qpos[:3]-pos[index])),
                        "tracking_velocity_error_mps":float(np.linalg.norm(data.qvel[:3]-vel[index])),
                        "relative_hook_translation_rate_mps":json.dumps(relative_rate.tolist()),
                        "relative_hook_angular_rate_rad_s":json.dumps(relative_angular_rate.tolist()),
                        "relative_hook_translation_speed_mps":float(np.linalg.norm(relative_rate)),
                        "relative_hook_angular_speed_rad_s":float(np.linalg.norm(relative_angular_rate)),
                        "phase2_contact_detected":_contact_detection(model,fresh)})
            rows.append(row)
            if name=="seed0_dt500us" and (abs(t-4.5)<timestep_s/2 or
                                          abs(t-lift_completion)<timestep_s/2 or
                                          abs(t-8.2)<timestep_s/2 or step==n_steps):
                label=f"t{t:.2f}"
                snapshots[label]=_record(model,data.qpos.copy(),data.qvel.copy(),
                                         float(data.time),data.ctrl.copy(),label)
            if name=="seed0_dt500us" and row["inner_region"] and "first_inner" not in snapshots:
                snapshots["first_inner"]=_record(model,data.qpos.copy(),data.qvel.copy(),
                                                  float(data.time),data.ctrl.copy(),"first_inner")
        if step==n_steps:break
        pre_qpos=data.qpos.copy();pre_qvel=data.qvel.copy();pre_t=float(data.time);pre_control=data.ctrl.copy()
        mujoco.mj_step(model,data)
        detected=_contact_detection(model,data)
        contacts=_contacts(model,data)
        physical=any(item["kind"]=="hook_hook" for item in contacts)
        if detected and np.isnan(first_detect):first_detect=float(data.time)
        if physical and np.isnan(first_force):
            first_force=pre_t
            if name=="seed0_dt500us":
                snapshots["first_force"]=_record(model,pre_qpos,pre_qvel,pre_t,pre_control,"first_force")
        target_R=data.xmat[_body(model,"hook1")].reshape(3,3)
        tip_delta=target_R.T@(data.site_xpos[_site(model,"hook0_tip")]-
                              data.site_xpos[_site(model,"payload_hook_point")])
        margin=_escape_margin_from_payload_frame(tip_delta)
        pen=_contact_penetration(model,data)
        all_max_contact_pen=max(all_max_contact_pen,pen)
        if pre_t>=8.2-1e-8:late_max_contact_pen=max(late_max_contact_pen,pen)
        normals=_canonical_normals(model,data)
        flips_this_step=0
        for pair,(normal,force,distance) in normals.items():
            if pair not in prev_normals:continue
            dot=float(normal@prev_normals[pair])
            if dot<-.5:
                flips_this_step+=1
                flip_events.append({"time_s":pre_t,"hook_geom_id":pair[0],
                                    "payload_geom_id":pair[1],"previous_to_current_dot":dot,
                                    "normal_force_n":force,"contact_distance_mm":distance,
                                    "late_window":pre_t>=8.2})
        prev_normals={pair:value[0] for pair,value in normals.items()}
        physics_t.append(float(data.time));detected_hist.append(detected)
        physical_hist.append(physical);margin_hist.append(margin)
        contact_pen_hist.append(pen);flip_hist.append(flips_this_step)
    _write_csv(OUT/f"{name}_trace.csv",rows)
    _write_csv(OUT/f"{name}_controls.csv",controls)
    flip_path=OUT/f"{name}_normal_flip_events.csv"
    if flip_events:
        _write_csv(flip_path,flip_events)
    else:
        with flip_path.open("w",newline="") as handle:
            csv.writer(handle).writerow(("time_s","hook_geom_id","payload_geom_id",
                                         "previous_to_current_dot","normal_force_n",
                                         "contact_distance_mm","late_window"))
    np.savez_compressed(OUT/f"{name}_physics_events.npz",
                        time_s=np.asarray(physics_t),contact_detected=np.asarray(detected_hist),
                        physical_hook_contact=np.asarray(physical_hist),
                        legacy_site_lock_margin_m=np.asarray(margin_hist),
                        hook_hook_contact_penetration_mm=np.asarray(contact_pen_hist),
                        abrupt_normal_flip_count=np.asarray(flip_hist))
    if snapshots:
        with (OUT/f"{name}_snapshots.json").open("w") as handle:json.dump(snapshots,handle,indent=2)
        for label,snapshot in snapshots.items():_plot_snapshot(snapshot,OUT/f"{name}_{label}_3d.png")
    times=np.asarray(physics_t);detected=np.asarray(detected_hist,dtype=bool)
    physical=np.asarray(physical_hist,dtype=bool);margins=np.asarray(margin_hist)
    first_window=(times>=event_time)&(times<=event_time+FIRST_PEAK_WINDOW_S)
    end_window=times>=times[-1]-.5
    phase2_first_ratio=float(np.mean(detected[first_window]))
    phase2_end_ratio=float(np.mean(detected[end_window]))
    phase2_held=phase2_end_ratio>.8
    lock_ever=bool(np.any(margins[(times>=first_detect)&(times<=first_detect+.6)]>0)) if np.isfinite(first_detect) else False
    phase2_label=("S" if np.isfinite(first_detect) and
                  phase2_first_ratio>=CONTACT_SUCCESS_RATIO and phase2_held else
                  "E" if lock_ever else "N")
    inner_times=[x["time_s"] for x in rows if x["inner_region"]]
    last_half=[x for x in rows if x["time_s"]>=end_time-.5-1e-8]
    late=[x for x in rows if x["time_s"]>=8.2-1e-8]
    lift_row=min(rows,key=lambda x:abs(x["time_s"]-lift_completion))
    last_region_ratio=float(np.mean([x["inner_region"] for x in last_half]))
    last_contact_ratio=float(np.mean([x["hook_contact_count"]>0 for x in last_half]))
    max_pen=max(x["max_capsule_penetration_mm"] for x in rows)
    longest=_longest_true_span(rows)
    a3_label=bool(longest>=.2 and last_region_ratio>.8 and last_contact_ratio>.8 and
                  rows[-1]["load_z_m"]>.2 and max_pen<8)
    summary={
        "trial":name,"seed_index":seed_index,"random_seed":trial_seed,
        "physics_timestep_s":timestep_s,"end_time_s":end_time,
        "initial_disturbance":{key:(value.tolist() if isinstance(value,np.ndarray) else value)
                               for key,value in perturbation.items()},
        "initial_load_pose_wxyz":initial_load.tolist(),
        "model_box_mass_kg":float(model.body_mass[_body(model,"load1")]),
        "model_box_inertia_kg_m2":model.body_inertia[_body(model,"load1")].tolist(),
        "hook_solref_time_constant_s":.01,
        "planned_event_s":event_time,"planned_lift_completion_s":lift_completion,
        "first_detected_contact_s":first_detect,"first_physical_hook_contact_s":first_force,
        "first_inner_region_s":min(inner_times) if inner_times else np.nan,
        "phase2_first_2s_detection_ratio":phase2_first_ratio,
        "phase2_final_0p5s_detection_ratio":phase2_end_ratio,
        "phase2_held_at_end":phase2_held,"phase2_lock_ever_entered":lock_ever,
        "phase2_event_label":phase2_label,
        "a3_longest_inner_region_span_s":longest,
        "a3_final_0p5s_region_ratio":last_region_ratio,
        "a3_final_0p5s_physical_contact_ratio":last_contact_ratio,
        "a3_full_horizon_label":a3_label,
        "label_agreement":(phase2_label=="S")==a3_label,
        "lift_completion_load_z_m":lift_row["load_z_m"],
        "lift_completion_inside_depth_mm":lift_row["inside_depth_mm"],
        "lift_completion_inner_force_n":lift_row["inner_force_sum_n"],
        "final_load_z_m":rows[-1]["load_z_m"],
        "final_inside_depth_mm":rows[-1]["inside_depth_mm"],
        "final_contact_pairs":rows[-1]["hook_contact_pairs"],
        "final_inner_force_n":rows[-1]["inner_force_sum_n"],
        "max_sampled_capsule_penetration_mm":max_pen,
        "max_physics_step_contact_penetration_mm":all_max_contact_pen,
        "late_max_sampled_capsule_penetration_mm":max(x["max_capsule_penetration_mm"] for x in late),
        "late_max_physics_step_contact_penetration_mm":late_max_contact_pen,
        "late_min_inside_depth_mm":min(x["inside_depth_mm"] for x in late),
        "late_physical_contact_ratio":float(np.mean([x["hook_contact_count"]>0 for x in late])),
        "late_inner_region_ratio":float(np.mean([x["inner_region"] for x in late])),
        "late_abrupt_normal_flip_count":sum(x["late_window"] for x in flip_events),
        "all_abrupt_normal_flip_count":len(flip_events),
        "late_max_weighted_slip_mps":float(np.nanmax([x["weighted_tangential_slip_mps"] for x in late])),
        "late_mean_weighted_slip_mps":float(np.nanmean([x["weighted_tangential_slip_mps"] for x in late])),
        "late_max_tracking_position_error_m":max(x["tracking_position_error_m"] for x in late),
        "late_mean_tracking_position_error_m":float(np.mean([x["tracking_position_error_m"] for x in late])),
        "late_mean_relative_hook_translation_speed_mps":float(np.mean(
            [x["relative_hook_translation_speed_mps"] for x in late])),
        "late_max_relative_hook_translation_speed_mps":max(
            x["relative_hook_translation_speed_mps"] for x in late),
        "late_mean_relative_hook_angular_speed_rad_s":float(np.mean(
            [x["relative_hook_angular_speed_rad_s"] for x in late])),
    }
    with (OUT/f"{name}_summary.json").open("w") as handle:json.dump(summary,handle,indent=2)
    return summary,rows


def _pair(seed_index,rows500,rows250):
    lookup={round(row["time_s"],6):row for row in rows250}
    results=[]
    for a in rows500:
        b=lookup.get(round(a["time_s"],6))
        if b is None:continue
        qa=np.asarray(json.loads(a["qpos"]));qb=np.asarray(json.loads(b["qpos"]))
        va=np.asarray(json.loads(a["qvel"]));vb=np.asarray(json.loads(b["qvel"]))
        ra=np.asarray(json.loads(a["relative_hook_position_m"]))
        rb=np.asarray(json.loads(b["relative_hook_position_m"]))
        rva=np.asarray(json.loads(a["relative_hook_translation_rate_mps"]))
        rvb=np.asarray(json.loads(b["relative_hook_translation_rate_mps"]))
        rota=Rotation.from_quat(np.roll(json.loads(a["relative_hook_quaternion_wxyz"]),-1))
        rotb=Rotation.from_quat(np.roll(json.loads(b["relative_hook_quaternion_wxyz"]),-1))
        results.append({"time_s":a["time_s"],"seed_index":seed_index,
                        "drone_position_difference_m":float(np.linalg.norm(qa[:3]-qb[:3])),
                        "load_position_difference_m":float(np.linalg.norm(qa[8:11]-qb[8:11])),
                        "drone_velocity_difference_mps":float(np.linalg.norm(va[:3]-vb[:3])),
                        "load_velocity_difference_mps":float(np.linalg.norm(va[7:10]-vb[7:10])),
                        "relative_hook_position_difference_m":float(np.linalg.norm(ra-rb)),
                        "relative_hook_translation_rate_difference_mps":float(np.linalg.norm(rva-rvb)),
                        "relative_hook_attitude_difference_deg":float(np.rad2deg((rota.inv()*rotb).magnitude())),
                        "hinge_angle_difference_deg":float(abs(np.rad2deg(qa[7]-qb[7]))),
                        "hinge_rate_difference_deg_s":float(abs(np.rad2deg(va[6]-vb[6]))),
                        "inside_depth_difference_mm":float(abs(a["inside_depth_mm"]-b["inside_depth_mm"])),
                        "capsule_penetration_difference_mm":float(abs(a["max_capsule_penetration_mm"]-
                                                                  b["max_capsule_penetration_mm"])),
                        "inner_force_difference_n":float(abs(a["inner_force_sum_n"]-b["inner_force_sum_n"])),
                        "weighted_slip_difference_mps":float(abs(a["weighted_tangential_slip_mps"]-
                                                               b["weighted_tangential_slip_mps"])) if
                         np.isfinite(a["weighted_tangential_slip_mps"]) and
                         np.isfinite(b["weighted_tangential_slip_mps"]) else np.nan})
    _write_csv(OUT/f"paired_seed{seed_index}_continuous_difference.csv",results)
    summary={"seed_index":seed_index,"aligned_sample_count":len(results)}
    for start,label in ((4.2,"post_contact"),(8.2,"late")):
        subset=[r for r in results if r["time_s"]>=start-1e-8]
        for key in results[0]:
            if key in ("time_s","seed_index"):continue
            values=np.asarray([r[key] for r in subset],dtype=float)
            summary[f"{label}_{key}_rms"]=float(np.sqrt(np.nanmean(values**2)))
            summary[f"{label}_{key}_max"]=float(np.nanmax(values))
    return summary,results


def _plot(results,paired):
    fig,axes=plt.subplots(5,1,figsize=(11,11),sharex=True)
    colors=("tab:blue","tab:orange","tab:green")
    for seed in (0,1,2):
        for dt,style in ((500,"-"),(250,"--")):
            name=f"seed{seed}_dt{dt}us";rows=results[name]
            t=[r["time_s"] for r in rows]
            values=([r["inside_depth_mm"] for r in rows],
                    [r["inner_force_sum_n"] for r in rows],
                    [r["max_capsule_penetration_mm"] for r in rows],
                    [r["weighted_tangential_slip_mps"] for r in rows],
                    [r["tracking_position_error_m"] for r in rows])
            for ax,y in zip(axes,values):
                ax.plot(t,y,color=colors[seed],ls=style,lw=.9,label=f"seed {seed}, {dt} μs")
    for ax,label in zip(axes,("inside depth (mm)","inner force (N)","max capsule penetration (mm)",
                              "weighted slip (m/s)","drone tracking error (m)")):
        ax.set_ylabel(label);ax.grid(alpha=.3);ax.axvline(8.2,color="gray",ls="--",lw=.7)
    axes[0].axhline(15,color="black",ls=":",lw=.8)
    axes[0].set_ylim(-15,45)
    axes[2].axhline(3,color="black",ls=":",lw=.8)
    axes[0].legend(ncol=3,fontsize=7)
    axes[-1].set(xlabel="time (s)",xlim=(4.1,13.39))
    fig.tight_layout();fig.savefig(OUT/"full_horizon_states.png",dpi=180);plt.close(fig)

    fig,axes=plt.subplots(3,1,figsize=(10,7),sharex=True)
    for seed in (0,1,2):
        rows=paired[seed];t=[r["time_s"] for r in rows]
        for ax,key in zip(axes,("load_position_difference_m","relative_hook_position_difference_m",
                                "inside_depth_difference_mm")):
            ax.plot(t,[r[key] for r in rows],color=colors[seed],label=f"seed {seed}",lw=1)
    for ax,label in zip(axes,("load position difference (m)","relative hook position difference (m)",
                              "inside depth difference (mm)")):
        ax.set_ylabel(label);ax.grid(alpha=.3);ax.axvline(8.2,color="gray",ls="--",lw=.7)
    axes[0].legend(fontsize=8)
    axes[-1].set(xlabel="time (s)",xlim=(4.1,13.39))
    fig.tight_layout();fig.savefig(OUT/"paired_timestep_continuous_difference.png",dpi=180);plt.close(fig)

    fig,axes=plt.subplots(4,2,figsize=(13,10),sharex=True)
    for seed in (0,1,2):
        for dt,style in ((500,"-"),(250,"--")):
            rows=[r for r in results[f"seed{seed}_dt{dt}us"] if r["time_s"]>=8.2-1e-8]
            t=[r["time_s"] for r in rows]
            rel=[np.asarray(json.loads(r["relative_hook_position_m"])) for r in rows]
            values=([r["load_z_m"] for r in rows],
                    [float(v[0]) for v in rel],
                    [np.rad2deg(r["hook_hinge_angle_rad"]) for r in rows],
                    [np.rad2deg(r["hook_hinge_rate_rad_s"]) for r in rows],
                    [r["tracking_position_error_m"] for r in rows],
                    [r["tracking_velocity_error_mps"] for r in rows],
                    [r["control_thrust_n"] for r in rows],
                    [r["control_pitch_nm"] for r in rows])
            for ax,y in zip(axes.ravel(),values):
                ax.plot(t,y,color=colors[seed],ls=style,lw=.8,
                        label=f"seed {seed}, {dt} μs")
    labels=("load height (m)","relative hook X (m)","hinge angle (deg)",
            "hinge rate (deg/s)","tracking position error (m)",
            "tracking velocity error (m/s)","applied thrust (N)",
            "applied pitch torque (N·m)")
    for ax,label in zip(axes.ravel(),labels):ax.set_ylabel(label);ax.grid(alpha=.3)
    axes[0,0].legend(ncol=2,fontsize=7)
    axes[-1,0].set_xlabel("time (s)");axes[-1,1].set_xlabel("time (s)")
    fig.tight_layout();fig.savefig(OUT/"late_kinematics_controls.png",dpi=180);plt.close(fig)

    fig,axes=plt.subplots(4,1,figsize=(10,8),sharex=True)
    for seed in (0,1,2):
        for dt,style in ((500,"-"),(250,"--")):
            rows=[r for r in results[f"seed{seed}_dt{dt}us"] if r["time_s"]>=8.2-1e-8]
            t=[r["time_s"] for r in rows]
            for ax,y in zip(axes,([r["inside_depth_mm"] for r in rows],
                                  [r["inner_force_sum_n"] for r in rows],
                                  [r["max_capsule_penetration_mm"] for r in rows],
                                  [r["weighted_tangential_slip_mps"] for r in rows])):
                ax.plot(t,y,color=colors[seed],ls=style,lw=.8,label=f"seed {seed}, {dt} μs")
    for ax,label in zip(axes,("inside depth (mm)","inner force (N)",
                              "max penetration (mm)","weighted slip (m/s)")):
        ax.set_ylabel(label);ax.grid(alpha=.3)
    axes[0].legend(ncol=3,fontsize=7)
    axes[-1].set_xlabel("time (s)")
    fig.tight_layout();fig.savefig(OUT/"late_contact_geometry.png",dpi=180);plt.close(fig)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    model_path,baseline,reference,repair_info=_frozen_inputs()
    debug_audit=_reference_debug_audit(baseline,reference,repair_info)
    seeds=perturbations()
    summaries=[];results={};paired={};pair_summaries=[]
    for seed in (0,1,2):
        _,trial_seed,perturbation=seeds[seed]
        for timestep in (.0005,.00025):
            name=f"seed{seed}_dt{int(timestep*1e6)}us"
            print("running",name,flush=True)
            summary,rows=_run(name,model_path,reference,seed,trial_seed,perturbation,timestep)
            summaries.append(summary);results[name]=rows
        pair_summary,differences=_pair(seed,results[f"seed{seed}_dt500us"],
                                        results[f"seed{seed}_dt250us"])
        paired[seed]=differences;pair_summaries.append(pair_summary)
    _write_csv(OUT/"six_trial_summary.csv",[
        {key:(json.dumps(value) if isinstance(value,(dict,list)) else value) for key,value in row.items()}
        for row in summaries])
    _write_csv(OUT/"paired_timestep_summary.csv",pair_summaries)
    _plot(results,paired)
    with (OUT/"protocol.json").open("w") as handle:
        json.dump({"frozen_model_copy":str(model_path),
                   "end_time_s":(len(reference["pos_ref"])-1)*DT,
                   "seed_indices":[0,1,2],"timesteps_s":[.0005,.00025],
                   "phase2_label":{"contact_detection":"any hook0 vs hook1/load1 MuJoCo contact",
                                   "first_window_s":[4.2,6.2],"threshold":CONTACT_SUCCESS_RATIO,
                                   "final_window_s":.5,"final_threshold_strictly_greater_than":.8,
                                   "E_N_legacy_site_margin":"same Phase-2 payload-frame site margin"},
                   "a3_label":{"inner_region":"depth >=15 mm, inner pair force >=0.2 N, instantaneous penetration <=3 mm",
                               "longest_region_span_min_s":.2,"last_half_region_ratio_gt":.8,
                               "last_half_physical_contact_ratio_gt":.8,"final_load_z_gt_m":.2,
                               "whole_run_penetration_lt_mm":8},
                   "reference_debug_warning":debug_audit["warning"]},handle,indent=2)


if __name__=="__main__":main()
