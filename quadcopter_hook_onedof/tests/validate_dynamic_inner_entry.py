"""A3: dynamic reachability of an inner bearing region with an unforced payload.

Run from the repository parent:
    /home/sx/hook_env/bin/python -m quadcopter_hook_onedof.tests.validate_dynamic_inner_entry

The original XML and previous result directories are never modified.
"""

import copy
import csv
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from quadcopter_hook_onedof.ctrl.RobustGeomControl import RobustGeomControl
from quadcopter_hook_onedof.planning.post_capture_policy import _septic_segment
from quadcopter_hook_onedof.tests.audit_hook_geometry import (
    _body, _capsule_gaps, _capsules, _contact_slip, _contacts, _fresh,
    _mouth_section_metrics, _plot_snapshot, _record, _reference,
)
from quadcopter_hook_onedof.tests.run_experiment1_contact_controllability import perturbations
from quadcopter_hook_onedof.tests.test_hook_capture_phase2 import _asset_path
from quadcopter_hook_onedof.tests.test_hook_tip_flatness_phase1 import DT
from quadcopter_hook_onedof.tests.test_preimpact_state_transportation import LOAD_MASS


OUT = Path(__file__).parent / "results" / "dynamic_inner_entry_a3_20261110"
END_TIME_S = 8.2
INNER_HOOK_GEOMS = {6, 7}
INNER_PAYLOAD_GEOMS = {14, 15}


def _write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _model_copy(consistent_mass):
    source = Path(_asset_path("hook_scenario.xml"))
    tree = ET.parse(source)
    root = tree.getroot()
    for mesh in root.findall("./asset/mesh"):
        mesh.set("file", str((source.parent / mesh.get("file")).resolve()))
    if consistent_mass:
        box = root.find("./worldbody/body[@name='load1']/geom[@type='box']")
        box.set("mass", str(LOAD_MASS))
    for name in ("hook0", "hook1"):
        body = root.find(f".//body[@name='{name}']")
        for geom in body.findall("geom"):
            if geom.get("type") == "capsule":
                geom.set("solref", "0.01 1")
    root.find("option").set("timestep", "0.0005")
    path = OUT / ("consistent_mass_harder.xml" if consistent_mass else "legacy_mass_harder.xml")
    tree.write(path, encoding="unicode", xml_declaration=True)
    return path


def _load_model(path, timestep_s, consistent_mass):
    model = mujoco.MjModel.from_xml_path(str(path))
    model.opt.timestep = timestep_s
    if not consistent_mass:
        model.body_mass[_body(model, "load1")] = LOAD_MASS
    return model


def _reference_boundary(reference, time_s=4.2, samples=6):
    index = int(round(time_s / DT))
    result = {"time_s": time_s, "fit_samples_per_side": samples}
    position=np.asarray(reference["pos_ref"])
    left_indices=np.arange(index-samples,index)
    right_indices=np.arange(index,index+samples)
    left_poly=np.polynomial.polynomial.polyfit((left_indices-index)*DT,
                                               position[left_indices],3)
    right_poly=np.polynomial.polynomial.polyfit((right_indices-index)*DT,
                                                position[right_indices],3)
    result["position_derived_velocity_gap_mps"]=float(np.linalg.norm(right_poly[1]-left_poly[1]))
    result["position_derived_acceleration_gap_mps2"]=float(np.linalg.norm(2*(right_poly[2]-left_poly[2])))
    for key, name in (("pos_ref", "position"), ("vel_ref", "velocity"),
                      ("acc_ref", "acceleration")):
        values = np.asarray(reference[key])
        left_t = (np.arange(index-samples, index) - index) * DT
        right_t = (np.arange(index, index+samples) - index) * DT
        left = np.array([np.polyval(np.polyfit(left_t, values[index-samples:index, axis], 3), 0)
                         for axis in range(3)])
        right = np.array([np.polyval(np.polyfit(right_t, values[index:index+samples, axis], 3), 0)
                          for axis in range(3)])
        result[f"{name}_boundary_gap_norm"] = float(np.linalg.norm(right-left))
        result[f"{name}_boundary_gap_xyz"] = (right-left).tolist()
    return result


def _repair_reference(reference, event_time_s=4.2):
    """Local C3 splice of commanded P/V/A around the planned event."""
    result = copy.deepcopy(reference)
    p = np.asarray(reference["pos_ref"]).copy()
    v = np.asarray(reference["vel_ref"]).copy()
    a = np.asarray(reference["acc_ref"]).copy()
    event_time_s = float(event_time_s)
    left = int(round((event_time_s - 0.15) / DT))
    right = int(round((event_time_s + 0.15) / DT))
    jerk_left = (a[left] - a[left-1]) / DT
    jerk_right = (a[right+1] - a[right]) / DT
    bridge_p, bridge_v, bridge_a, _ = _septic_segment(
        p[left], p[right], v[left], v[right], a[left], a[right],
        jerk_left, jerk_right, (right-left)*DT, DT, include_endpoint=True)
    p[left:right+1] = bridge_p
    v[left:right+1] = bridge_v
    a[left:right+1] = bridge_a
    result["pos_ref"] = p
    result["vel_ref"] = v
    result["acc_ref"] = a
    info = {
        "method": "local_septic_command_splice",
        "start_s": left*DT, "end_s": right*DT,
        "event_time_s": event_time_s,
        "event_index_unchanged": next(i for i, mode in enumerate(result["ctrl_type"])
                                      if "geom_load" in mode) == int(round(event_time_s/DT)),
        "max_position_change_m": float(np.max(np.linalg.norm(p-reference["pos_ref"], axis=1))),
        "max_velocity_change_mps": float(np.max(np.linalg.norm(v-reference["vel_ref"], axis=1))),
        "max_acceleration_change_mps2": float(np.max(np.linalg.norm(a-reference["acc_ref"], axis=1))),
        "local_acceleration_peak_mps2": float(np.max(np.linalg.norm(a[left:right+1], axis=1))),
        "local_speed_peak_mps": float(np.max(np.linalg.norm(v[left:right+1], axis=1))),
        "note": "Only the quadrotor command arrays are spliced; stored hook-tip debug arrays remain nominal.",
    }
    return result, info


def _save_reference(name, reference):
    np.savez_compressed(OUT / f"reference_{name}.npz",
                        pos_ref=reference["pos_ref"], vel_ref=reference["vel_ref"],
                        acc_ref=reference["acc_ref"], yaw_ref=reference["yaw_ref"],
                        ctrl_type=np.asarray(reference["ctrl_type"]))


def _plot_reference(baseline, repaired):
    fig,axes=plt.subplots(3,1,figsize=(9,7),sharex=True)
    for reference,label,color in ((baseline,"legacy","tab:red"),
                                  (repaired,"repaired","tab:blue")):
        time=np.arange(len(reference["pos_ref"]))*DT
        for ax,key in zip(axes,("pos_ref","vel_ref","acc_ref")):
            ax.plot(time,np.asarray(reference[key])[:,0],color=color,label=label,lw=1)
    for ax,label in zip(axes,("X position (m)","X velocity (m/s)","X acceleration (m/s²)")):
        ax.set_ylabel(label);ax.grid(alpha=.3);ax.axvline(4.2,color="black",ls="--",lw=.8)
        ax.axvspan(4.05,4.35,color="gray",alpha=.1)
        local=np.hstack([line.get_ydata()[(time>=3.95)&(time<=4.45)]
                         for line in ax.lines if line.get_label() in ("legacy","repaired")])
        pad=max(.05*(float(np.max(local))-float(np.min(local))),.005)
        ax.set_ylim(float(np.min(local))-pad,float(np.max(local))+pad)
    axes[0].legend(fontsize=8)
    axes[-1].set(xlabel="reference time (s)",xlim=(3.95,4.45))
    fig.tight_layout();fig.savefig(OUT/"reference_pva_repair.png",dpi=180);plt.close(fig)


def _sample(model, data, time_s, mode):
    hook = _capsules(model, data, _body(model, "hook0"))
    payload = _capsules(model, data, _body(model, "hook1"))
    gaps = _capsule_gaps(hook, payload)
    minimum = min(row["surface_gap_m"] for row in gaps)*1000
    contacts = _contacts(model, data)
    hook_contacts = [item for item in contacts if item["kind"] == "hook_hook"]
    with_slip = _contact_slip(model, data, hook_contacts)
    inner = [item for item in hook_contacts if
             item["hook_geom_id"] in INNER_HOOK_GEOMS and
             item["payload_geom_id"] in INNER_PAYLOAD_GEOMS]
    total_force = sum(item["normal_force_n"] for item in hook_contacts)
    inner_force = sum(item["normal_force_n"] for item in inner)
    depth = _mouth_section_metrics(model, data)["upper_bar_min_signed_mouth_depth_mm"]
    R_h = data.xmat[_body(model, "hook0")].reshape(3, 3)
    R_p = data.xmat[_body(model, "hook1")].reshape(3, 3)
    rel = R_h.T @ (data.xpos[_body(model, "hook1")] - data.xpos[_body(model, "hook0")])
    rel_rot = R_h.T @ R_p
    rel_quat = np.roll(Rotation.from_matrix(rel_rot).as_quat(), 1)
    force_weighted_slip = (sum(item["normal_force_n"]*item["slip_speed_mps"]
                               for item in with_slip)/total_force) if total_force>0 else np.nan
    region = bool(depth >= 15 and inner_force >= 0.2 and max(0, -minimum) <= 3.0)
    return {
        "time_s": time_s, "mode": mode,
        "inside_depth_mm": depth, "min_capsule_gap_mm": minimum,
        "max_capsule_penetration_mm": max(0., -minimum),
        "hook_contact_count": len(hook_contacts),
        "hook_contact_pairs": ";".join(f"{x['hook_geom_id']}/{x['payload_geom_id']}" for x in hook_contacts),
        "normal_force_sum_n": total_force, "inner_force_sum_n": inner_force,
        "inner_force_fraction": inner_force/total_force if total_force>0 else np.nan,
        "weighted_tangential_slip_mps": force_weighted_slip,
        "load_z_m": float(data.qpos[10]),
        "hook_hinge_angle_rad": float(data.qpos[7]),
        "hook_hinge_rate_rad_s": float(data.qvel[6]),
        "relative_hook_position_m": json.dumps(rel.tolist()),
        "relative_hook_quaternion_wxyz": json.dumps(rel_quat.tolist()),
        "inner_region": region,
        "control_thrust_n": float(data.ctrl[0]),
        "control_roll_nm": float(data.ctrl[1]),
        "control_pitch_nm": float(data.ctrl[2]),
        "control_yaw_nm": float(data.ctrl[3]),
        "qpos": json.dumps(data.qpos.tolist()),
        "qvel": json.dumps(data.qvel.tolist()),
        "contact_details": json.dumps(with_slip, separators=(",", ":")),
    }


def _longest_true_span(rows):
    best = 0.; start = None; last = None
    for row in rows:
        t = float(row["time_s"])
        if row["inner_region"]:
            if start is None: start = t
            last = t
        elif start is not None:
            best = max(best, last-start)
            start = None
    if start is not None: best = max(best, last-start)
    return best


def _simulate(name, reference, perturbation, trial_seed, seed_index, model_path,
              consistent_mass, timestep_s, plot_geometry=False):
    model = _load_model(model_path, timestep_s, consistent_mass)
    data = mujoco.MjData(model)
    mujoco.mj_step(model, data)
    controller = RobustGeomControl(model, data, drone_type="large_quad")
    base_mass = controller.mass
    pos, vel, acc = (reference[key] for key in ("pos_ref", "vel_ref", "acc_ref"))
    yaw, modes = reference["yaw_ref"], reference["ctrl_type"]
    q_drone = np.roll(Rotation.from_euler("xyz", [0, perturbation["theta"], yaw[0]]).as_quat(), 1)
    data.qpos[:8] = np.hstack((pos[0]+perturbation["drone_pos"], q_drone, perturbation["alpha"]))
    data.qpos[8:] = np.hstack((reference["init_pos_load"][:2], 0.,
        np.roll(Rotation.from_euler("xyz", [0, 0, reference["init_yaw_load"]]).as_quat(), 1)))
    data.qvel[:] = 0
    data.qvel[:3] = perturbation["drone_vel"]
    data.time = 0.
    mujoco.mj_forward(model, data)
    initial_load = data.qpos[8:15].copy()
    steps_per_control = int(round(DT/timestep_s))
    assert abs(steps_per_control*timestep_s-DT)<1e-12
    steps = int(round(END_TIME_S/timestep_s))
    rows=[];controls=[];snapshots={};first_force=np.nan;max_control_fraction=0.
    for step in range(steps+1):
        t = step*timestep_s
        index = min(step//steps_per_control, len(pos)-1)
        mode = modes[index]
        if step%steps_per_control==0:
            controller.mass = base_mass+(float(mode[-5:]) if "geom_load" in mode else 0.)
            data.ctrl[:] = controller.compute_pos_control(
                data.qpos[:3].copy(), data.xquat[1].copy(), data.qvel[:3].copy(),
                data.sensordata[:3].copy(), pos[index], target_vel=vel[index],
                target_acc=acc[index], target_rpy=np.array([0.,0.,yaw[index]]))
            ranges=model.actuator_ctrlrange
            fractions=[abs(float(data.ctrl[k]))/max(abs(ranges[k,0]),abs(ranges[k,1]))
                       for k in range(model.nu)]
            max_control_fraction=max(max_control_fraction,max(fractions))
            controls.append({"time_s":t,"mode":mode,"thrust_raw_n":float(data.ctrl[0]),
                             "roll_raw_nm":float(data.ctrl[1]),
                             "pitch_raw_nm":float(data.ctrl[2]),
                             "yaw_raw_nm":float(data.ctrl[3]),
                             "max_abs_fraction_of_limit":max(fractions),
                             "any_command_outside_limit":bool(any(f>1+1e-10 for f in fractions))})
        sample = (step%steps_per_control==0 or
                  (4.1<=t<=4.8 and step%int(round(.001/timestep_s))==0) or
                  (4.8<t<=END_TIME_S and step%int(round(.005/timestep_s))==0))
        if sample:
            fresh = _fresh(model, data.qpos.copy(), data.qvel.copy(), float(data.time), data.ctrl.copy())
            row = _sample(model, fresh, t, mode)
            rows.append(row)
            if plot_geometry and row["inner_region"] and "first_inner" not in snapshots:
                snapshots["first_inner"] = _record(model, data.qpos.copy(), data.qvel.copy(),
                                                    float(data.time), data.ctrl.copy(), "first_inner")
            if plot_geometry and step in (int(round(4.5/timestep_s)),
                                           int(round(7.2/timestep_s)), steps):
                label=f"t{t:.2f}"
                snapshots[label] = _record(model, data.qpos.copy(), data.qvel.copy(),
                                            float(data.time), data.ctrl.copy(), label)
        if step==steps:break
        pre_qpos=data.qpos.copy();pre_qvel=data.qvel.copy();pre_t=float(data.time);control=data.ctrl.copy()
        mujoco.mj_step(model, data)
        if np.isnan(first_force) and 4.1<=pre_t<=5.0:
            if any(item["kind"]=="hook_hook" for item in _contacts(model,data)):
                first_force=pre_t
                if plot_geometry:
                    snapshots["first_force"]=_record(model,pre_qpos,pre_qvel,pre_t,control,"first_force")
    _write_csv(OUT/f"{name}_trace.csv", rows)
    _write_csv(OUT/f"{name}_controls.csv",controls)
    if plot_geometry:
        with (OUT/f"{name}_snapshots.json").open("w") as handle:
            json.dump(snapshots,handle,indent=2)
        for label,snapshot in snapshots.items():
            _plot_snapshot(snapshot,OUT/f"{name}_{label}_3d.png")
    inner_times=[float(x["time_s"]) for x in rows if x["inner_region"]]
    last_half=[x for x in rows if x["time_s"]>=END_TIME_S-.5-1e-8]
    after_lift=[x for x in rows if x["time_s"]>=7.2-1e-8]
    max_pen=max(x["max_capsule_penetration_mm"] for x in rows)
    peak_pen_row=max(rows,key=lambda x:x["max_capsule_penetration_mm"])
    contact_rows=[x for x in rows if x["hook_contact_count"]>0]
    over_3=[x for x in rows if x["max_capsule_penetration_mm"]>3]
    last_contact_ratio=float(np.mean([x["hook_contact_count"]>0 for x in last_half]))
    last_inner_ratio=float(np.mean([x["inner_region"] for x in last_half]))
    end=rows[-1]
    summary={
        "trial":name,"seed_index":seed_index,"random_seed":trial_seed,
        "physics_timestep_s":timestep_s,"consistent_mass_inertia":consistent_mass,
        "repaired_reference":reference.get("a3_repaired",False),
        "load_initial_pose_wxyz":initial_load.tolist(),
        "initial_disturbance":{k:(v.tolist() if isinstance(v,np.ndarray) else v)
                                for k,v in perturbation.items()},
        "load_box_mass_kg":float(model.body_mass[_body(model,"load1")]),
        "load_box_inertia_kg_m2":model.body_inertia[_body(model,"load1")].tolist(),
        "load_hook_mass_kg":float(model.body_mass[_body(model,"hook1")]),
        "contact_solref_time_constant_s":.01,
        "first_positive_hook_contact_s":first_force,
        "first_inner_region_s":min(inner_times) if inner_times else np.nan,
        "longest_inner_region_span_s":_longest_true_span(rows),
        "max_inside_depth_during_contact_mm":max((x["inside_depth_mm"] for x in contact_rows),
                                                   default=np.nan),
        "max_capsule_penetration_mm":max_pen,
        "peak_penetration_time_s":peak_pen_row["time_s"],
        "sampled_states_penetration_over_3mm":len(over_3),
        "near_complete_penetration":max_pen>=8,
        "max_control_fraction_of_limit":max_control_fraction,
        "control_updates_exceeding_limit":sum(x["any_command_outside_limit"] for x in controls),
        "control_update_count":len(controls),
        "after_lift_contact_ratio":float(np.mean([x["hook_contact_count"]>0 for x in after_lift])),
        "last_half_contact_ratio":last_contact_ratio,
        "last_half_inner_region_ratio":last_inner_ratio,
        "last_half_min_inside_depth_mm":min(x["inside_depth_mm"] for x in last_half),
        "last_half_max_penetration_mm":max(x["max_capsule_penetration_mm"] for x in last_half),
        "last_half_mean_weighted_slip_mps":float(np.nanmean(
            [x["weighted_tangential_slip_mps"] for x in last_half])),
        "end_inside_depth_mm":end["inside_depth_mm"],
        "end_inner_force_n":end["inner_force_sum_n"],
        "end_load_z_m":end["load_z_m"],
        "peak_load_z_m":max(x["load_z_m"] for x in rows),
        "end_contact_pairs":end["hook_contact_pairs"],
        "qualified_dynamic_reach":bool(_longest_true_span(rows)>=.2 and last_inner_ratio>.8 and
                                       last_contact_ratio>.8 and end["load_z_m"]>.2 and max_pen<8),
    }
    return summary,rows


def _plot_traces(results):
    fig,axes=plt.subplots(4,1,figsize=(10,10),sharex=True)
    colors={"legacy":"tab:gray","mass":"tab:purple","ref":"tab:orange","frozen":"tab:blue"}
    for name,rows in results.items():
        if "seed0" not in name or "500us" not in name:continue
        cohort=name.split("_")[0]
        t=[x["time_s"] for x in rows]
        values=([x["inside_depth_mm"] for x in rows],
                [x["inner_force_sum_n"] for x in rows],
                [x["max_capsule_penetration_mm"] for x in rows],
                [x["weighted_tangential_slip_mps"] for x in rows])
        for ax,y in zip(axes,values):
            ax.plot(t,y,color=colors[cohort],label=cohort,lw=1)
    for ax,label in zip(axes,("inside depth (mm)","inner contact force (N)",
                              "max capsule penetration (mm)","weighted slip (m/s)")):
        ax.set_ylabel(label);ax.grid(alpha=.3)
        ax.axvline(4.2,color="gray",ls="--",lw=.7)
    axes[0].axhline(15,color="black",ls=":",lw=.8)
    axes[0].set_ylim(-15,45)
    axes[2].axhline(3,color="black",ls=":",lw=.8)
    axes[0].legend(ncol=4,fontsize=8)
    axes[-1].set_xlabel("time (s)")
    axes[-1].set_xlim(4.15,8.2)
    fig.tight_layout();fig.savefig(OUT/"seed0_ablation_trace.png",dpi=180);plt.close(fig)

    fig,axes=plt.subplots(3,1,figsize=(10,8),sharex=True)
    for name,rows in results.items():
        if not name.startswith("frozen"):continue
        t=[x["time_s"] for x in rows]
        label=name.replace("frozen_","")
        for ax,y in zip(axes,([x["inside_depth_mm"] for x in rows],
                              [x["inner_force_sum_n"] for x in rows],
                              [x["max_capsule_penetration_mm"] for x in rows])):
            ax.plot(t,y,label=label,lw=1)
    for ax,label in zip(axes,("inside depth (mm)","inner force (N)","max penetration (mm)")):
        ax.set_ylabel(label);ax.grid(alpha=.3);ax.axvline(4.2,color="gray",ls="--",lw=.7)
    axes[0].axhline(15,color="black",ls=":",lw=.8)
    axes[0].set_ylim(-15,45)
    axes[2].axhline(3,color="black",ls=":",lw=.8)
    axes[0].legend(ncol=3,fontsize=8)
    axes[-1].set(xlabel="time (s)",xlim=(4.15,8.2))
    fig.tight_layout();fig.savefig(OUT/"frozen_seed_timestep_trace.png",dpi=180);plt.close(fig)

    fig,axes=plt.subplots(3,1,figsize=(10,7),sharex=True)
    for step_us,color in ((500,"tab:blue"),(250,"tab:orange")):
        rows=results[f"frozen_seed0_dt{step_us}us"]
        focus=[x for x in rows if 4.18<=x["time_s"]<=4.55]
        t=[x["time_s"] for x in focus]
        for ax,y in zip(axes,([x["inside_depth_mm"] for x in focus],
                              [x["inner_force_sum_n"] for x in focus],
                              [x["max_capsule_penetration_mm"] for x in focus])):
            ax.plot(t,y,color=color,label=f"{step_us} μs",lw=1)
    axes[0].axhline(15,color="black",ls=":",lw=.8)
    axes[2].axhline(3,color="black",ls=":",lw=.8)
    for ax,label in zip(axes,("inside depth (mm)","inner contact force (N)",
                              "max penetration (mm)")):
        ax.set_ylabel(label);ax.grid(alpha=.3)
        ax.axvline(4.2,color="gray",ls="--",lw=.7)
        ax.axvline(4.222,color="tab:green",ls="--",lw=.7)
        ax.axvline(4.334,color="tab:red",ls="--",lw=.7)
    axes[0].legend(fontsize=8)
    axes[-1].set_xlabel("time (s)")
    fig.tight_layout();fig.savefig(OUT/"seed0_entry_transition_zoom.png",dpi=180);plt.close(fig)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    legacy_xml=_model_copy(False)
    consistent_xml=_model_copy(True)
    baseline=_reference()
    repaired,repair_info=_repair_reference(baseline)
    repaired["a3_repaired"]=True
    _save_reference("legacy",baseline)
    _save_reference("repaired",repaired)
    _plot_reference(baseline,repaired)
    boundary=[{"reference":"legacy",**_reference_boundary(baseline)},
              {"reference":"repaired",**_reference_boundary(repaired)}]
    _write_csv(OUT/"reference_boundary.csv",boundary)
    with (OUT/"reference_repair.json").open("w") as handle:json.dump(repair_info,handle,indent=2)
    seeds=perturbations()
    conditions=[("legacy",baseline,legacy_xml,False,.0005,0),
                ("mass",baseline,consistent_xml,True,.0005,0),
                ("ref",repaired,legacy_xml,False,.0005,0),
                ("frozen",repaired,consistent_xml,True,.0005,0),
                ("frozen",repaired,consistent_xml,True,.00025,0),
                ("frozen",repaired,consistent_xml,True,.0005,1),
                ("frozen",repaired,consistent_xml,True,.00025,1),
                ("frozen",repaired,consistent_xml,True,.0005,2),
                ("frozen",repaired,consistent_xml,True,.00025,2)]
    summaries=[];traces={}
    for cohort,reference,model_path,consistent,h,seed_index in conditions:
        _,trial_seed,perturbation=seeds[seed_index]
        name=f"{cohort}_seed{seed_index}_dt{int(h*1e6)}us"
        print("running",name,flush=True)
        summary,rows=_simulate(name,reference,perturbation,trial_seed,seed_index,
                               model_path,consistent,h,
                               plot_geometry=(cohort=="frozen" and seed_index==0 and h==.0005))
        summaries.append(summary);traces[name]=rows
        with (OUT/f"{name}_summary.json").open("w") as handle:json.dump(summary,handle,indent=2)
    compact=[]
    for item in summaries:
        row={key:(json.dumps(value) if isinstance(value,(dict,list)) else value)
             for key,value in item.items()}
        compact.append(row)
    _write_csv(OUT/"trial_summary.csv",compact)
    _plot_traces(traces)
    with (OUT/"protocol.json").open("w") as handle:
        json.dump({"end_time_s":END_TIME_S,"inner_region_definition":{
            "section_depth_min_mm":15,"inner_pair_force_min_n":.2,
            "instantaneous_max_penetration_mm":3,
            "bearing_pairs":["6/14","6/15","7/14","7/15"]},
            "dynamic_reach_definition":{
                "longest_inner_region_span_min_s":.2,
                "last_half_inner_region_ratio_min":.8,
                "last_half_hook_contact_ratio_min":.8,
                "end_load_z_min_m":.2,
                "whole_run_max_penetration_mm_below":8},
            "target_trajectory":"free rigid body; never prescribed after initialization",
            "controller":"existing RobustGeomControl and post capture mode schedule",
            "seed_indices":[0,1,2],"physics_timesteps_s":[.0005,.00025],
            "hook_solref":[.01,1]},handle,indent=2)


if __name__=="__main__":
    main()
