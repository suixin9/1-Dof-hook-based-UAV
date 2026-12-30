"""Single-case audit of controller timing and hook transport divergence.

Run from the repository parent:
    /home/sx/hook_env/bin/python -m quadcopter_hook_onedof.tests.diagnose_transport_divergence

The baseline reproduces the earlier loop.  The only comparison intervention is
to call mj_forward immediately before each 10 ms controller update, refreshing
pose and gyro derived data at the current state.  Model, reference, gains,
initial condition and physics integration remain the same.
"""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from quadcopter_hook_onedof.ctrl.RobustGeomControl import RobustGeomControl
from quadcopter_hook_onedof.planning.post_capture_policy import apply_common_post_capture_policy
from quadcopter_hook_onedof.planning.retention_multispeed import SpeedPreservingCommand
from quadcopter_hook_onedof.tests.run_experiment1_contact_controllability import perturbations
from quadcopter_hook_onedof.tests.run_contact_physics_gate import _body_id, _site_id
from quadcopter_hook_onedof.tests.test_hook_capture_boundary_phase2 import _nominal_contact_basis
from quadcopter_hook_onedof.tests.test_hook_capture_phase2 import _asset_path, _escape_margin_from_payload_frame
from quadcopter_hook_onedof.tests.test_hook_tip_flatness_phase1 import DT
from quadcopter_hook_onedof.tests.test_phase3_multispeed_training import build_multispeed_reference
from quadcopter_hook_onedof.tests.test_preimpact_state_transportation import CONTACT_SUCCESS_RATIO, FIRST_PEAK_WINDOW_S, LOAD_MASS


OUT = Path(__file__).parent / "results" / "transport_divergence_seed0_z10_20261110"
TIMESTEPS = (0.001, 0.0005, 0.00025)
FOCUS_START, FOCUS_END = 7.15, 7.45
FORCE_EPS_N = 1e-6


def _write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _fresh_data(model, qpos, qvel, time_s, control):
    result = mujoco.MjData(model)
    result.qpos[:] = qpos
    result.qvel[:] = qvel
    result.time = time_s
    result.ctrl[:] = control
    mujoco.mj_forward(model, result)
    return result


def _quat_distance_deg(a, b):
    return float(np.rad2deg((Rotation.from_quat(np.roll(a, -1)).inv()
                             * Rotation.from_quat(np.roll(b, -1))).magnitude()))


def _contact_diagnostics(model, data, pre_qpos, pre_qvel, pre_time, control, hook_body, payload_hook_body, load_body):
    pairs = []
    active = []
    for index in range(data.ncon):
        contact = data.contact[index]
        g1, g2 = int(contact.geom1), int(contact.geom2)
        b1, b2 = int(model.geom_bodyid[g1]), int(model.geom_bodyid[g2])
        if not ((b1 == hook_body and b2 in (payload_hook_body, load_body)) or
                (b2 == hook_body and b1 in (payload_hook_body, load_body))):
            continue
        force = np.zeros(6)
        mujoco.mj_contactForce(model, data, index, force)
        if force[0] <= FORCE_EPS_N:
            continue
        payload_body = b2 if b1 == hook_body else b1
        hook_geom = g1 if b1 == hook_body else g2
        payload_geom = g2 if b1 == hook_body else g1
        active.append((index, contact, force, hook_geom, payload_geom, payload_body))
    fresh = _fresh_data(model, pre_qpos, pre_qvel, pre_time, control) if active else None
    normal_total = tangential_total = slip_weighted = 0.0
    for index, contact, force, hook_geom, payload_geom, payload_body in active:
        point = np.asarray(contact.pos).copy()
        normal = np.asarray(contact.frame).reshape(3, 3)[0].copy()
        jp_h = np.zeros((3, model.nv)); jr_h = np.zeros((3, model.nv))
        jp_l = np.zeros((3, model.nv)); jr_l = np.zeros((3, model.nv))
        mujoco.mj_jac(model, fresh, jp_h, jr_h, point, hook_body)
        mujoco.mj_jac(model, fresh, jp_l, jr_l, point, payload_body)
        relative = (jp_h - jp_l) @ pre_qvel
        slip = relative - normal * float(normal @ relative)
        normal_force = float(force[0])
        tangential_force = float(np.linalg.norm(force[1:3]))
        normal_total += normal_force
        tangential_total += tangential_force
        slip_weighted += normal_force * float(np.linalg.norm(slip))
        pairs.append({
            "hook_geom_id": hook_geom, "payload_geom_id": payload_geom,
            "kind": "hook_hook" if payload_body == payload_hook_body else "hook_load",
            "contact_point_world_m": point.tolist(),
            "normal_world": normal.tolist(),
            "normal_force_n": normal_force, "tangential_force_n": tangential_force,
            "slip_speed_mps": float(np.linalg.norm(slip)),
            "normal_relative_speed_mps": float(normal @ relative),
            "contact_distance_m": float(contact.dist),
        })
    return {
        "contact_pair_count": len(pairs),
        "contact_pairs": json.dumps(pairs, separators=(",", ":")),
        "contact_geom_pairs": ";".join(f"{p['hook_geom_id']}/{p['payload_geom_id']}" for p in pairs),
        "contact_normal_force_sum_n": normal_total,
        "contact_tangential_force_sum_n": tangential_total,
        "contact_slip_speed_weighted_mps": slip_weighted / normal_total if normal_total > 0 else np.nan,
        "contact_max_slip_speed_mps": max((p["slip_speed_mps"] for p in pairs), default=np.nan),
    }


def _state_record(model, data, pre_qpos, pre_qvel, pre_time, pre_control,
                  ref_index, mode, hook_site, payload_site, hook_body, payload_hook_body, load_body):
    R_L = data.xmat[payload_hook_body].reshape(3, 3)
    point_L = R_L.T @ (data.site_xpos[hook_site] - data.site_xpos[payload_site])
    load_euler = Rotation.from_quat(np.roll(pre_qpos[11:15], -1)).as_euler("xyz", degrees=True)
    drone_euler = Rotation.from_quat(np.roll(pre_qpos[3:7], -1)).as_euler("xyz", degrees=True)
    result = {
        "time_s": pre_time, "reference_index": ref_index, "control_mode": mode,
        "loaded_mass_compensation_kg": float(mode[-5:]) if "geom_load" in mode else 0.0,
        "drone_x_m":pre_qpos[0], "drone_y_m":pre_qpos[1], "drone_z_m":pre_qpos[2],
        "drone_vx_mps":pre_qvel[0], "drone_vy_mps":pre_qvel[1], "drone_vz_mps":pre_qvel[2],
        "drone_roll_deg":drone_euler[0], "drone_pitch_deg":drone_euler[1], "drone_yaw_deg":drone_euler[2],
        "load_x_m":pre_qpos[8], "load_y_m":pre_qpos[9], "load_z_m":pre_qpos[10],
        "load_vx_mps":pre_qvel[7], "load_vy_mps":pre_qvel[8], "load_vz_mps":pre_qvel[9],
        "load_roll_deg":load_euler[0], "load_pitch_deg":load_euler[1], "load_yaw_deg":load_euler[2],
        "hook_alpha_deg":np.rad2deg(pre_qpos[7]), "hook_rate_deg_s":np.rad2deg(pre_qvel[6]),
        "lock_margin_m":_escape_margin_from_payload_frame(point_L),
        "control_thrust_n":pre_control[0], "control_roll_nm":pre_control[1],
        "control_pitch_nm":pre_control[2], "control_yaw_nm":pre_control[3],
    }
    result.update(_contact_diagnostics(model, data, pre_qpos, pre_qvel, pre_time,
                                       pre_control, hook_body, payload_hook_body, load_body))
    return result


def simulate(reference, perturbation, timestep_s, refresh_derived, contact_time_constant_s=None):
    model = mujoco.MjModel.from_xml_path(_asset_path("hook_scenario.xml"))
    model.opt.timestep = timestep_s
    model.body_mass[_body_id(model, "load1")] = LOAD_MASS
    if contact_time_constant_s is not None:
        for geom_id in range(model.ngeom):
            if int(model.geom_bodyid[geom_id]) in (_body_id(model,"hook0"),_body_id(model,"hook1")):
                model.geom_solref[geom_id,0] = contact_time_constant_s
    data = mujoco.MjData(model)
    mujoco.mj_step(model, data)
    controller = RobustGeomControl(model, data, drone_type="large_quad")
    base_mass = controller.mass
    pos_ref, vel_ref, acc_ref = (reference[k] for k in ("pos_ref", "vel_ref", "acc_ref"))
    yaw_ref, modes = reference["yaw_ref"], reference["ctrl_type"]
    q0 = np.roll(Rotation.from_euler("xyz", [0, perturbation["theta"], yaw_ref[0]]).as_quat(), 1)
    data.qpos[:8] = np.hstack((pos_ref[0] + perturbation["drone_pos"], q0, perturbation["alpha"]))
    data.qpos[8:] = np.hstack((reference["init_pos_load"][:2], 0.0,
        np.roll(Rotation.from_euler("xyz", [0, 0, reference["init_yaw_load"]]).as_quat(), 1)))
    data.qvel[:] = 0
    data.qvel[:3] = perturbation["drone_vel"]
    data.time = 0.0  # common physical clock for all three step sizes
    mujoco.mj_forward(model, data)
    hook_body = _body_id(model, "hook0")
    payload_hook_body = _body_id(model, "hook1")
    load_body = _body_id(model, "load1")
    hook_site = _site_id(model, "hook0_tip")
    payload_site = _site_id(model, "payload_hook_point")
    steps_per_control = int(round(DT / timestep_s))
    assert abs(steps_per_control * timestep_s - DT) < 1e-12
    n_steps = int(round((len(pos_ref)-1)*DT/timestep_s))
    controls, focus, broad = [], [], []
    event_times, detected, margins = [], [], []
    first_contact = last_contact = np.nan
    for step in range(n_steps):
        idx = min(step // steps_per_control, len(pos_ref)-1)
        mode = modes[idx]
        if step % steps_per_control == 0:
            before_quat = data.xquat[1].copy()
            before_gyro = data.sensordata[:3].copy()
            fresh = _fresh_data(model, data.qpos, data.qvel, float(data.time), data.ctrl)
            stale_quat_deg = _quat_distance_deg(before_quat, fresh.xquat[1])
            stale_gyro_norm = float(np.linalg.norm(before_gyro-fresh.sensordata[:3]))
            if refresh_derived:
                mujoco.mj_forward(model, data)
            controller.mass = base_mass + (float(mode[-5:]) if "geom_load" in mode else 0.0)
            data.ctrl[:] = controller.compute_pos_control(
                data.qpos[:3].copy(), data.xquat[1].copy(), data.qvel[:3].copy(),
                data.sensordata[:3].copy(), pos_ref[idx], target_vel=vel_ref[idx],
                target_acc=acc_ref[idx], target_rpy=np.array([0.,0.,yaw_ref[idx]]))
            controls.append({
                "time_s":float(data.time), "step":step, "reference_index":idx, "mode":mode,
                "controller_mass_kg":float(controller.mass), "controller_k_i":float(controller.k_i),
                "controller_internal_dt_s":float(controller.dt),
                "controller_integral_error_norm":float(np.linalg.norm(controller.int_pos_e)),
                "stale_quaternion_angle_deg":stale_quat_deg,
                "stale_gyro_difference_rad_s":stale_gyro_norm,
                "control_thrust_n":float(data.ctrl[0]), "control_roll_nm":float(data.ctrl[1]),
                "control_pitch_nm":float(data.ctrl[2]), "control_yaw_nm":float(data.ctrl[3]),
            })
        pre_qpos, pre_qvel = data.qpos.copy(), data.qvel.copy()
        pre_time = float(data.time)
        pre_control = data.ctrl.copy()
        mujoco.mj_step(model, data)
        # mj_step contact/force/kinematics belong to the pre-integration state.
        has_pair = False
        for ci in range(data.ncon):
            c = data.contact[ci]
            b1, b2 = int(model.geom_bodyid[c.geom1]), int(model.geom_bodyid[c.geom2])
            if (b1 == hook_body and b2 in (payload_hook_body, load_body)) or (b2 == hook_body and b1 in (payload_hook_body, load_body)):
                has_pair = True
                break
        if has_pair:
            if np.isnan(first_contact): first_contact = pre_time
            last_contact = pre_time
        R_L = data.xmat[payload_hook_body].reshape(3,3)
        point_L = R_L.T @ (data.site_xpos[hook_site]-data.site_xpos[payload_site])
        event_times.append(pre_time); detected.append(has_pair)
        margins.append(_escape_margin_from_payload_frame(point_L))
        if (FOCUS_START - 1e-9 <= pre_time <= FOCUS_END + 1e-9) or step % steps_per_control == 0:
            record = _state_record(model,data,pre_qpos,pre_qvel,pre_time,pre_control,
                                   idx,mode,hook_site,payload_site,hook_body,payload_hook_body,load_body)
            if FOCUS_START - 1e-9 <= pre_time <= FOCUS_END + 1e-9:
                focus.append(record)
            if step % steps_per_control == 0:
                broad.append(record)
    times=np.asarray(event_times); detected=np.asarray(detected,dtype=bool); margins=np.asarray(margins)
    window=(times>=4.2)&(times<=4.2+FIRST_PEAK_WINDOW_S)
    ratio=float(np.mean(detected[window]))
    end_ratio=float(np.mean(detected[times>=times[-1]-0.5]))
    entered=bool(np.any(margins[(times>=first_contact)&(times<=first_contact+0.6)]>0))
    outcome="S" if not np.isnan(first_contact) and ratio>=CONTACT_SUCCESS_RATIO and end_ratio>0.8 else "E" if entered else "N"
    return {"timestep_s":timestep_s,"refresh_derived":refresh_derived,
            "hook_solref_time_constant_s":contact_time_constant_s if contact_time_constant_s is not None else 0.02,
            "control_period_s":DT,"control_updates":len(controls),
            "control_mode_change_times_s":[r["time_s"] for i,r in enumerate(controls) if i and r["mode"]!=controls[i-1]["mode"]],
            "first_contact_s":first_contact,"last_contact_s":last_contact,
            "contact_ratio_4p2_to_6p2":ratio,"final_half_second_contact_ratio":end_ratio,
            "outcome":outcome,"focus":focus,"broad":broad,"controls":controls}


def _paired_differences(results, cohort):
    base=results[(cohort,0.001)]
    rows=[]
    keys=("drone_x_m","drone_z_m","drone_vx_mps","drone_vz_mps","drone_pitch_deg",
          "load_x_m","load_z_m","load_vx_mps","load_vz_mps","load_pitch_deg","load_yaw_deg",
          "hook_alpha_deg","hook_rate_deg_s","lock_margin_m","contact_normal_force_sum_n",
          "contact_tangential_force_sum_n","contact_slip_speed_weighted_mps",
          "control_thrust_n","control_pitch_nm")
    for h in (0.0005,0.00025):
        other=results[(cohort,h)]
        lookup={round(float(r["time_s"]),6):r for r in other["focus"]}
        for a in base["focus"]:
            t=round(float(a["time_s"]),6)
            if t not in lookup: continue
            b=lookup[t]
            row={"time_s":t,"cohort":cohort,"other_timestep_s":h,
                 "contact_pair_count_1ms":a["contact_pair_count"],
                 "contact_pair_count_other":b["contact_pair_count"],
                 "contact_geom_pairs_1ms":a["contact_geom_pairs"],
                 "contact_geom_pairs_other":b["contact_geom_pairs"]}
            for key in keys:
                va,vb=float(a[key]),float(b[key])
                row[f"delta_{key}"]=vb-va if np.isfinite(va) and np.isfinite(vb) else np.nan
            rows.append(row)
    return rows


def _plot(results, cohort):
    fig,axes=plt.subplots(5,1,figsize=(11,11),sharex=True)
    for h,label,color in ((.001,"1 ms","tab:blue"),(.0005,"0.5 ms","tab:orange"),(.00025,"0.25 ms","tab:green")):
        records=results[(cohort,h)]["focus"]
        t=np.array([r["time_s"] for r in records])
        for ax,key,scale in zip(axes,
            ("lock_margin_m","contact_normal_force_sum_n","contact_slip_speed_weighted_mps","load_pitch_deg","control_thrust_n"),
            (1000,1,1,1,1)):
            y=np.array([r[key] for r in records],dtype=float)*scale
            ax.plot(t,y,label=label,color=color,lw=1)
    for ax,label in zip(axes,("lock margin (mm)","normal force sum (N)",
                              "contact slip speed (m/s)","load pitch (deg)","thrust (N)")):
        ax.axvline(7.20,color="gray",lw=.8,ls="--")
        ax.set_ylabel(label);ax.grid(alpha=.3)
    axes[0].ticklabel_format(axis="y",style="plain",useOffset=False)
    axes[0].legend(ncol=3,fontsize=8)
    axes[-1].set_xlabel("physical time (s)")
    fig.suptitle(f"Seed 0, +10 mm: {cohort}; high-density transport window")
    fig.tight_layout();fig.savefig(OUT/f"transport_{cohort}.png",dpi=180);plt.close(fig)


def _normal_flip_events(focus, cohort, timestep_s):
    rows=[]
    previous=None
    for record in focus:
        contact=next((item for item in json.loads(record["contact_pairs"])
                      if item["hook_geom_id"]==7 and item["payload_geom_id"]==14),None)
        if contact is None:
            previous=None
            continue
        normal=np.asarray(contact["normal_world"])
        angle=(float(np.rad2deg(np.arccos(np.clip(normal@previous,-1,1))))
               if previous is not None else np.nan)
        rows.append({"cohort":cohort,"physics_timestep_s":timestep_s,
                     "time_s":record["time_s"],
                     "contact_distance_mm":1000*contact["contact_distance_m"],
                     "normal_z":normal[2],"normal_angle_step_deg":angle,
                     "normal_force_n":contact["normal_force_n"],
                     "tangential_force_n":contact["tangential_force_n"],
                     "slip_speed_mps":contact["slip_speed_mps"],
                     "lock_margin_mm":1000*record["lock_margin_m"],
                     "control_thrust_n":record["control_thrust_n"]})
        previous=normal
    return rows


def _normal_flip_plot(rows):
    fig,axes=plt.subplots(4,1,figsize=(10,9),sharex=True)
    for cohort,style in (("baseline","-"),("fresh_derived","--"),("stiffer_contact",":")):
        for h,color in ((.001,"tab:blue"),(.0005,"tab:orange"),(.00025,"tab:green")):
            sample=[r for r in rows if r["cohort"]==cohort and r["physics_timestep_s"]==h]
            if not sample:continue
            time=np.array([r["time_s"] for r in sample],dtype=float)
            for ax,key in zip(axes,("contact_distance_mm","normal_z","normal_force_n","slip_speed_mps")):
                ax.plot(time,[r[key] for r in sample],color=color,ls=style,lw=1,
                        label=f"{cohort}, {h*1000:g} ms")
    for ax,label in zip(axes,("geom 7/14 distance (mm)","geom 7/14 normal z",
                              "geom 7/14 normal force (N)","geom 7/14 slip (m/s)")):
        ax.grid(alpha=.3);ax.set_ylabel(label)
    axes[0].axhline(-10,color="black",ls="--",lw=.8,label="sum of capsule radii")
    axes[0].legend(fontsize=6,ncol=3)
    axes[-1].set_xlabel("physical time (s)");axes[-1].set_xlim(7.29,7.34)
    fig.suptitle("Contact normal reversal at near-full capsule overlap")
    fig.tight_layout();fig.savefig(OUT/"contact_normal_reversal.png",dpi=180);plt.close(fig)


def _event_sequence(results, flip_rows):
    rows=[]
    def first_time(records,condition):
        return next((float(r["time_s"]) for r in records if condition(r)),np.nan)
    for (cohort,h),run in results.items():
        focus=[r for r in run["focus"] if float(r["time_s"])>=7.25]
        flips=[r for r in flip_rows if r["cohort"]==cohort and r["physics_timestep_s"]==h]
        baseline={round(float(r["time_s"]),6):r for r in results[(cohort,.001)]["controls"]}
        input_diff=[]
        for r in run["controls"]:
            t=round(float(r["time_s"]),6)
            if 7.25<=t<=FOCUS_END and t in baseline:
                input_diff.append((t,abs(float(r["control_thrust_n"])-float(baseline[t]["control_thrust_n"]))))
        rows.append({
            "cohort":cohort,"physics_timestep_s":h,
            "geom7_14_normal_flip_time_s":first_time(flips,lambda r:np.isfinite(r["normal_angle_step_deg"]) and r["normal_angle_step_deg"]>150),
            "geom7_14_min_distance_mm":min((r["contact_distance_mm"] for r in flips),default=np.nan),
            "first_weighted_slip_gt_0p03_mps_s":first_time(focus,lambda r:float(r["contact_slip_speed_weighted_mps"])>0.03),
            "first_normal_force_sum_lt_2n_s":first_time(focus,lambda r:float(r["contact_normal_force_sum_n"])<2),
            "first_pair_count_lt_4_s":first_time(focus,lambda r:int(r["contact_pair_count"])<4),
            "first_lock_margin_lt_10mm_s":first_time(focus,lambda r:float(r["lock_margin_m"])<.01),
            "first_no_contact_s":first_time(focus,lambda r:int(r["contact_pair_count"])==0),
            "first_thrust_delta_gt_0p01n_vs_1ms_s":next((t for t,d in input_diff if d>.01),np.nan),
            "last_contact_s":run["last_contact_s"],"outcome":run["outcome"],
        })
    return rows


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    normal,tangent,_,_=_nominal_contact_basis()
    reference=apply_common_post_capture_policy(
        build_multispeed_reference(SpeedPreservingCommand(1.25,.010,0.0,0.0),normal,tangent),dt=DT)
    perturbation=perturbations()[0][2]
    results={}
    summary=[]
    flip_rows=[]
    for cohort,refresh,contact_time_constant in (
            ("baseline",False,None),("fresh_derived",True,None),
            ("stiffer_contact",False,0.01)):
        for h in TIMESTEPS:
            print(f"diagnosis {cohort}, h={h*1000:g} ms",flush=True)
            result=simulate(reference,perturbation,h,refresh,contact_time_constant)
            results[(cohort,h)]=result
            stem=f"{cohort}_dt{int(round(h*1e6))}us"
            _write_csv(OUT/f"{stem}_focus.csv",result["focus"])
            _write_csv(OUT/f"{stem}_broad.csv",result["broad"])
            _write_csv(OUT/f"{stem}_controls.csv",result["controls"])
            flip_rows.extend(_normal_flip_events(result["focus"],cohort,h))
            summary.append({k:v for k,v in result.items() if k not in ("focus","broad","controls")})
        _write_csv(OUT/f"{cohort}_paired_differences.csv",_paired_differences(results,cohort))
        _plot(results,cohort)
    _write_csv(OUT/"run_summary.csv",summary)
    _write_csv(OUT/"contact_normal_reversal.csv",flip_rows)
    _normal_flip_plot(flip_rows)
    _write_csv(OUT/"event_sequence.csv",_event_sequence(results,flip_rows))
    with (OUT/"protocol.json").open("w") as stream:
        json.dump({"seed":perturbations()[0][1],"perturbation":{
            k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in perturbation.items()},
            "height_offset_mm":10,"speed_command_mps":1.25,"planned_contact_event_s":4.2,
            "planned_lift_completion_s":7.2,"high_density_window_s":[FOCUS_START,FOCUS_END],
            "common_controller_period_s":DT,"physics_timesteps_s":TIMESTEPS,
            "separate_single_factor_interventions":[
                "mj_forward before each control update to refresh pose/gyro",
                "hook geom solref time constant 0.02 s to 0.01 s"],
            "clock_reset_to_zero_for_all":True},stream,indent=2)


if __name__=="__main__":
    main()
