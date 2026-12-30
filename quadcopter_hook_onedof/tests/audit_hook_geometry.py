"""Actual capsule geometry, entry clearance, and static hold audit.

Run from the repository parent:
    /home/sx/hook_env/bin/python -m quadcopter_hook_onedof.tests.audit_hook_geometry
All model changes are made on independent in-memory copies.
"""

import csv
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import mujoco
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Slerp
from scipy.spatial.transform import Rotation

from quadcopter_hook_onedof.ctrl.RobustGeomControl import RobustGeomControl
from quadcopter_hook_onedof.planning.post_capture_policy import apply_common_post_capture_policy
from quadcopter_hook_onedof.planning.retention_multispeed import SpeedPreservingCommand
from quadcopter_hook_onedof.tests.run_experiment1_contact_controllability import perturbations
from quadcopter_hook_onedof.tests.test_hook_capture_boundary_phase2 import _nominal_contact_basis
from quadcopter_hook_onedof.tests.test_hook_capture_phase2 import _asset_path, _escape_margin_from_payload_frame
from quadcopter_hook_onedof.tests.test_hook_tip_flatness_phase1 import DT
from quadcopter_hook_onedof.tests.test_phase3_multispeed_training import build_multispeed_reference
from quadcopter_hook_onedof.tests.test_preimpact_state_transportation import LOAD_MASS


OUT = Path(__file__).parent / "results" / "hook_geometry_feasibility_20261110"
FORCE_EPS = 1e-6


def _id(model, kind, name):
    return mujoco.mj_name2id(model,kind,name)


def _body(model,name):
    return _id(model,mujoco.mjtObj.mjOBJ_BODY,name)


def _site(model,name):
    return _id(model,mujoco.mjtObj.mjOBJ_SITE,name)


def _model(timestep_s, solref_time_s):
    model=mujoco.MjModel.from_xml_path(_asset_path("hook_scenario.xml"))
    model.opt.timestep=timestep_s
    model.body_mass[_body(model,"load1")]=LOAD_MASS
    if solref_time_s != .02:
        for gid in range(model.ngeom):
            if int(model.geom_bodyid[gid]) in (_body(model,"hook0"),_body(model,"hook1")):
                model.geom_solref[gid,0]=solref_time_s
    return model


def _fresh(model,qpos,qvel,time_s,control):
    data=mujoco.MjData(model)
    data.qpos[:]=qpos;data.qvel[:]=qvel;data.time=time_s;data.ctrl[:]=control
    mujoco.mj_forward(model,data)
    return data


def _capsules(model,data,body):
    result=[]
    for gid in range(model.ngeom):
        if int(model.geom_bodyid[gid])!=body or model.geom_type[gid]!=mujoco.mjtGeom.mjGEOM_CAPSULE:
            continue
        center=data.geom_xpos[gid].copy()
        axis=data.geom_xmat[gid].reshape(3,3)[:,2]
        half=float(model.geom_size[gid,1]); radius=float(model.geom_size[gid,0])
        result.append({"id":gid,"radius_m":radius,
                       "a_m":(center-half*axis).tolist(),"b_m":(center+half*axis).tolist()})
    return result


def _segment_closest(a,b,c,d):
    # Closest points on two finite segments, including endpoint cases.
    u=b-a;v=d-c;w=a-c
    uu=float(u@u);uv=float(u@v);vv=float(v@v);uw=float(u@w);vw=float(v@w)
    denom=uu*vv-uv*uv
    if denom<1e-16:
        s=0.0;t=np.clip(vw/vv,0,1)
    else:
        s=np.clip((uv*vw-vv*uw)/denom,0,1)
        t=np.clip((uu*vw-uv*uw)/denom,0,1)
    # Re-solve after either parameter was clamped.
    s=np.clip((uv*t-uw)/uu,0,1)
    t=np.clip((uv*s+vw)/vv,0,1)
    s=np.clip((uv*t-uw)/uu,0,1)
    p=a+s*u;q=c+t*v
    return float(np.linalg.norm(p-q)),p,q


def _capsule_gaps(hook,payload):
    rows=[]
    for h in hook:
        a,b=np.asarray(h["a_m"]),np.asarray(h["b_m"])
        for l in payload:
            c,d=np.asarray(l["a_m"]),np.asarray(l["b_m"])
            centerline,p,q=_segment_closest(a,b,c,d)
            rows.append({"hook_geom_id":h["id"],"payload_geom_id":l["id"],
                         "centerline_distance_m":centerline,
                         "surface_gap_m":centerline-h["radius_m"]-l["radius_m"],
                         "closest_hook_centerline_point_m":p.tolist(),
                         "closest_payload_centerline_point_m":q.tolist()})
    return rows


def _contacts(model,data):
    hook=_body(model,"hook0");target=_body(model,"hook1");load=_body(model,"load1")
    result=[]
    for ci in range(data.ncon):
        c=data.contact[ci];g1=int(c.geom1);g2=int(c.geom2)
        b1=int(model.geom_bodyid[g1]);b2=int(model.geom_bodyid[g2])
        if not ((b1==hook and b2 in (target,load)) or (b2==hook and b1 in (target,load))):continue
        force=np.zeros(6);mujoco.mj_contactForce(model,data,ci,force)
        if force[0]<=FORCE_EPS:continue
        frame=np.asarray(c.frame).reshape(3,3)
        world=frame.T@force[:3]
        result.append({"geom1_id":g1,"geom2_id":g2,
                       "hook_geom_id":g1 if b1==hook else g2,
                       "payload_geom_id":g2 if b1==hook else g1,
                       "kind":"hook_hook" if target in (b1,b2) else "hook_load",
                       "distance_m":float(c.dist),"point_m":np.asarray(c.pos).tolist(),
                       "normal_geom1_to_geom2_world":frame[0].tolist(),
                       "normal_force_n":float(force[0]),
                       "tangential_force_n":float(np.linalg.norm(force[1:3])),
                       "force_on_geom2_world_n":world.tolist(),
                       "force_on_payload_world_n":(world if b2 in (target,load) else -world).tolist()})
    return result


def _record(model,qpos,qvel,time_s,control,label):
    data=_fresh(model,qpos,qvel,time_s,control)
    hook=_capsules(model,data,_body(model,"hook0"))
    target=_capsules(model,data,_body(model,"hook1"))
    gaps=_capsule_gaps(hook,target)
    contacts=_contacts(model,data)
    R_H=data.xmat[_body(model,"hook0")].reshape(3,3).copy()
    R_T=data.xmat[_body(model,"hook1")].reshape(3,3).copy()
    hook_origin=data.xpos[_body(model,"hook0")].copy()
    target_origin=data.xpos[_body(model,"hook1")].copy()
    tip=data.site_xpos[_site(model,"hook0_tip")].copy()
    target_site=data.site_xpos[_site(model,"payload_hook_point")].copy()
    tip_L=R_T.T@(tip-target_site)
    return {"label":label,"time_s":time_s,"qpos":qpos.tolist(),"qvel":qvel.tolist(),
            "control":control.tolist(),"hook_capsules":hook,"payload_capsules":target,
            "all_capsule_pairs":gaps,"effective_contacts":contacts,
            "max_hook_hook_penetration_mm":max(0.,-min(g["surface_gap_m"] for g in gaps)*1000),
            "min_hook_hook_gap_mm":min(g["surface_gap_m"] for g in gaps)*1000,
            "hook_origin_world_m":hook_origin.tolist(),"hook_rotation_world":R_H.tolist(),
            "payload_origin_world_m":target_origin.tolist(),"payload_rotation_world":R_T.tolist(),
            "hook_tip_world_m":tip.tolist(),"payload_site_world_m":target_site.tolist(),
            "legacy_site_lock_margin_m":float(_escape_margin_from_payload_frame(tip_L))}


def _reference():
    normal,tangent,_,_=_nominal_contact_basis()
    return apply_common_post_capture_policy(build_multispeed_reference(
        SpeedPreservingCommand(1.25,.010,0.0,0.0),normal,tangent),dt=DT)


def replay(timestep_s,solref_time_s,record_path=False):
    model=_model(timestep_s,solref_time_s)
    reference=_reference()
    perturbation=perturbations()[0][2]
    data=mujoco.MjData(model);mujoco.mj_step(model,data)
    controller=RobustGeomControl(model,data,drone_type="large_quad")
    base_mass=controller.mass
    pos_ref,vel_ref,acc_ref=(reference[k] for k in ("pos_ref","vel_ref","acc_ref"))
    yaw_ref,modes=reference["yaw_ref"],reference["ctrl_type"]
    q0=np.roll(Rotation.from_euler("xyz",[0,perturbation["theta"],yaw_ref[0]]).as_quat(),1)
    data.qpos[:8]=np.hstack((pos_ref[0]+perturbation["drone_pos"],q0,perturbation["alpha"]))
    data.qpos[8:]=np.hstack((reference["init_pos_load"][:2],0.0,
        np.roll(Rotation.from_euler("xyz",[0,0,reference["init_yaw_load"]]).as_quat(),1)))
    data.qvel[:]=0;data.qvel[:3]=perturbation["drone_vel"]
    data.time=0;mujoco.mj_forward(model,data)
    steps_per_control=int(round(DT/timestep_s))
    n_steps=int(round((len(pos_ref)-1)*DT/timestep_s))
    key_times=(4.22,4.5,7.2,7.3,7.306,7.30625,7.317,7.3175,7.318,7.35)
    snapshots=[];path=[];penetration_trace=[];first_force=False
    for step in range(n_steps):
        idx=min(step//steps_per_control,len(pos_ref)-1)
        if step%steps_per_control==0:
            mode=modes[idx]
            controller.mass=base_mass+(float(mode[-5:]) if "geom_load" in mode else 0.)
            data.ctrl[:]=controller.compute_pos_control(
                data.qpos[:3].copy(),data.xquat[1].copy(),data.qvel[:3].copy(),
                data.sensordata[:3].copy(),pos_ref[idx],target_vel=vel_ref[idx],
                target_acc=acc_ref[idx],target_rpy=np.array([0.,0.,yaw_ref[idx]]))
        pre_qpos=data.qpos.copy();pre_qvel=data.qvel.copy();pre_time=float(data.time)
        control=data.ctrl.copy()
        mujoco.mj_step(model,data)
        if (not first_force) and 4.15<pre_time<4.4:
            for c in _contacts(model,data):
                if c["kind"]=="hook_hook":
                    snapshots.append(_record(model,data.qpos.copy(),data.qvel.copy(),float(data.time),
                                             data.ctrl.copy(),"first_force"))
                    first_force=True;break
        if any(abs(pre_time-t)<timestep_s/3 for t in key_times):
            snapshots.append(_record(model,pre_qpos,pre_qvel,pre_time,control,f"t{pre_time:.5f}"))
        if record_path and 4.15<=pre_time<=4.55 and step%steps_per_control==0:
            r=_record(model,pre_qpos,pre_qvel,pre_time,control,f"path{pre_time:.3f}")
            path.append({k:r[k] for k in ("time_s","qpos","hook_origin_world_m","hook_rotation_world",
                       "payload_origin_world_m","payload_rotation_world","min_hook_hook_gap_mm",
                       "max_hook_hook_penetration_mm","legacy_site_lock_margin_m")})
        if 4.2<=pre_time<=7.45 and (step%steps_per_control==0 or 7.29<=pre_time<=7.34):
            hook=_capsules(model,data,_body(model,"hook0"))
            target=_capsules(model,data,_body(model,"hook1"))
            gaps=_capsule_gaps(hook,target)
            focus=next(g for g in gaps if g["hook_geom_id"]==7 and g["payload_geom_id"]==14)
            penetration_trace.append({"time_s":pre_time,
                "max_penetration_mm":max(0.,-min(g["surface_gap_m"] for g in gaps)*1000),
                "geom7_14_centerline_distance_mm":focus["centerline_distance_m"]*1000,
                "geom7_14_surface_gap_mm":focus["surface_gap_m"]*1000})
    return model,snapshots,path,penetration_trace


def _set_equal_3d(ax,points,center=None,span=.13):
    if center is None:center=np.mean(points,axis=0)
    for axis,value in zip((ax.set_xlim,ax.set_ylim,ax.set_zlim),center):axis(value-span,value+span)
    ax.set_box_aspect((1,1,1))


def _capsule_surface(ax,item,color,alpha=.3,show_id=True):
    a=np.asarray(item["a_m"]);b=np.asarray(item["b_m"]);r=item["radius_m"]
    axis=(b-a)/np.linalg.norm(b-a)
    trial=np.array([1.,0.,0.]) if abs(axis[0])<.9 else np.array([0.,1.,0.])
    e1=np.cross(axis,trial);e1/=np.linalg.norm(e1);e2=np.cross(axis,e1)
    theta=np.linspace(0,2*np.pi,13)
    z=np.linspace(0,1,3)
    T,Z=np.meshgrid(theta,z)
    surf=a[None,None,:]+Z[:,:,None]*(b-a)[None,None,:]+r*(np.cos(T)[:,:,None]*e1+np.sin(T)[:,:,None]*e2)
    ax.plot_surface(surf[:,:,0],surf[:,:,1],surf[:,:,2],color=color,alpha=alpha,
                    linewidth=0,shade=False)
    for end in (a,b):
        u=np.linspace(0,np.pi,7);v=np.linspace(0,2*np.pi,11)
        U,V=np.meshgrid(u,v)
        X=end[0]+r*np.sin(U)*np.cos(V)
        Y=end[1]+r*np.sin(U)*np.sin(V)
        Zs=end[2]+r*np.cos(U)
        ax.plot_surface(X,Y,Zs,color=color,alpha=alpha,linewidth=0,shade=False)
    ax.plot(*np.stack((a,b)).T,color=color,lw=1.5)
    if show_id:
        center=(a+b)/2
        ax.text(*center,str(item["id"]),color=color,fontsize=8)


def _plot_snapshot(record,path,clean_presentation=False):
    fig=plt.figure(figsize=(12,5.5))
    hook=record["hook_capsules"];target=record["payload_capsules"]
    origin=np.asarray(record["hook_origin_world_m"])
    allpts=np.array([v for c in hook+target for v in (c["a_m"],c["b_m"])])
    center=np.mean(allpts,axis=0)
    R=np.asarray(record["hook_rotation_world"]);origin=np.asarray(record["hook_origin_world_m"])
    local_y=lambda p:float((R.T@(np.asarray(p)-origin))[1])
    free=min((x for x in hook if x["id"]==7),key=lambda c:0)
    stem=min((x for x in hook if x["id"]==4),key=lambda c:0)
    mouth_tip=min((np.asarray(free["a_m"]),np.asarray(free["b_m"])),key=local_y)
    mouth_stem=min((np.asarray(stem["a_m"]),np.asarray(stem["b_m"])),key=local_y)
    for k,(elev,azim) in enumerate(((22,-58),(15,26))):
        ax=fig.add_subplot(1,2,k+1,projection="3d")
        for c in hook:
            _capsule_surface(ax,c,"tab:blue",.25 if c["id"] not in (6,7) else .42,
                             show_id=not clean_presentation)
        for c in target:
            _capsule_surface(ax,c,"tab:orange",.26,show_id=not clean_presentation)
        contacts=record["effective_contacts"]
        if clean_presentation and contacts:
            # A presentation figure needs one unambiguous load path, rather
            # than overlapping normals and force arrows from every solver
            # contact.  Use the contact carrying the largest normal force.
            contacts=[max(contacts,key=lambda c:c["normal_force_n"])]
        for c in contacts:
            pt=np.asarray(c["point_m"]);n=np.asarray(c["normal_geom1_to_geom2_world"])
            force=np.asarray(c["force_on_payload_world_n"])
            ax.scatter(*pt,color="red",s=18,depthshade=False)
            if not clean_presentation:
                ax.quiver(*pt,*n,length=.017,color="black",normalize=True,linewidth=1)
            if np.linalg.norm(force)>1e-9:
                ax.quiver(*pt,*(force/np.linalg.norm(force)),length=.02,color="red",normalize=True,linewidth=1.5)
        if not clean_presentation:
            ax.scatter(*record["hook_tip_world_m"],color="blue",marker="x",s=35)
            ax.plot(*np.stack((mouth_tip,mouth_stem)).T,color="green",ls="--",lw=1.5)
            ax.text(*(mouth_tip+.006),"opening / #7 free tip",color="green",fontsize=7)
            ax.text(*(np.asarray(hook[0]["a_m"])+.004),"#3 connector",color="blue",fontsize=7)
            bend=np.mean([np.asarray(c["a_m"]) for c in hook if c["id"] in (6,7)],axis=0)
            ax.text(*(bend+.004),"inner bend #6/#7",color="blue",fontsize=7)
        _set_equal_3d(ax,allpts,center=center,span=.105)
        # Keep world-X labels readable when the geometry is translated several
        # metres during transport.  Automatic 3-D ticks otherwise produce a
        # dense row of three-decimal labels in the A3 stage comparison.
        ax.xaxis.set_major_locator(MaxNLocator(nbins=3 if clean_presentation else 4))
        if clean_presentation:
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
        ax.view_init(elev=elev,azim=azim)
        ax.set(xlabel="world x (m)",ylabel="world y (m)",zlabel="world z (m)")
        if not clean_presentation:
            ax.set_title("oblique" if k==0 else "opening-side view")
    if not clean_presentation:
        fig.suptitle(f"{record['label']}  |  max capsule penetration {record['max_hook_hook_penetration_mm']:.2f} mm\n"
                     "blue: drone hook (#3 connector, #7 free tip); orange: payload hook; black: normal; red: force on payload")
    fig.tight_layout();fig.savefig(path,dpi=170);plt.close(fig)


def _write_csv(path,rows):
    if not rows:return
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def _static_fixture_xml(solref_time_s,drone_pose):
    """Write a model copy with fixed drone and physically consistent box inertia."""
    source=Path(_asset_path("hook_scenario.xml"))
    tree=ET.parse(source);root=tree.getroot()
    for mesh in root.findall("./asset/mesh"):
        mesh.set("file",str((source.parent/mesh.get("file")).resolve()))
    drone=root.find("./worldbody/body[@name='drone']")
    free=next(j for j in drone.findall("joint") if j.get("type")=="free")
    drone.remove(free)
    drone.set("pos"," ".join(f"{x:.17g}" for x in drone_pose[:3]))
    drone.set("quat"," ".join(f"{x:.17g}" for x in drone_pose[3:7]))
    box=root.find("./worldbody/body[@name='load1']/geom[@type='box']")
    box.set("mass","0.1")
    if solref_time_s!=.02:
        for hook_name in ("hook0","hook1"):
            body=root.find(f".//body[@name='{hook_name}']")
            for geom in body.findall("geom"):
                if geom.get("type")=="capsule":geom.set("solref",f"{solref_time_s:.8g} 1")
    root.find("option").set("timestep","0.0005")
    name="static_fixture_original.xml" if solref_time_s==.02 else "static_fixture_harder.xml"
    path=OUT/name
    tree.write(path,encoding="unicode",xml_declaration=True)
    return path


def _static_data(model,hinge,load_pose):
    data=mujoco.MjData(model)
    # The rod joint is unnamed in the XML; find its body and hinge type.
    hinge_id=next(i for i in range(model.njnt) if int(model.jnt_bodyid[i])==_body(model,"rod"))
    load_id=next(i for i in range(model.njnt) if int(model.jnt_bodyid[i])==_body(model,"load1"))
    data.qpos[int(model.jnt_qposadr[hinge_id])]=hinge
    adr=int(model.jnt_qposadr[load_id]);data.qpos[adr:adr+7]=load_pose
    data.qvel[:]=0
    mujoco.mj_forward(model,data)
    return data


def _pose_from_dynamic(qpos,drone_fixed_pose):
    dyn_pos=np.asarray(qpos[:3]);dyn_rot=Rotation.from_quat(np.roll(qpos[3:7],-1))
    fix_pos=np.asarray(drone_fixed_pose[:3]);fix_rot=Rotation.from_quat(np.roll(drone_fixed_pose[3:7],-1))
    load_pos=np.asarray(qpos[8:11]);load_rot=Rotation.from_quat(np.roll(qpos[11:15],-1))
    relative_pos=dyn_rot.inv().apply(load_pos-dyn_pos)
    relative_rot=dyn_rot.inv()*load_rot
    static_pos=fix_pos+fix_rot.apply(relative_pos)
    static_rot=fix_rot*relative_rot
    return np.hstack((static_pos,np.roll(static_rot.as_quat(),1)))


def _static_gap(model,hinge,load_pose):
    data=_static_data(model,hinge,load_pose)
    hook=_capsules(model,data,_body(model,"hook0"))
    target=_capsules(model,data,_body(model,"hook1"))
    gap=min(g["surface_gap_m"] for g in _capsule_gaps(hook,target))
    return float(gap),data


def _cross_body_contacts(model,data):
    drone_bodies={_body(model,name) for name in ("drone","rod","hook0")}
    load_bodies={_body(model,name) for name in ("load1","hook1")}
    result=[]
    for i in range(data.ncon):
        c=data.contact[i]
        a=int(model.geom_bodyid[c.geom1]);b=int(model.geom_bodyid[c.geom2])
        if ((a in drone_bodies and b in load_bodies) or
                (b in drone_bodies and a in load_bodies)) and c.dist < -1e-8:
            result.append({"geom1_id":int(c.geom1),"geom2_id":int(c.geom2),
                           "distance_m":float(c.dist)})
    return result


def _project_translation(model,hinge,pose,previous_mm=None,clearance_mm=.1):
    """Find a nearby translation with a real 0.1 mm capsule surface gap."""
    previous=np.zeros(3) if previous_mm is None else np.asarray(previous_mm)
    def all_gaps(mm):
        trial=pose.copy();trial[:3]+=np.asarray(mm)/1000
        data=_static_data(model,hinge,trial)
        return np.array([g["surface_gap_m"]*1000 for g in _capsule_gaps(
            _capsules(model,data,_body(model,"hook0")),
            _capsules(model,data,_body(model,"hook1")))])
    if min(all_gaps(previous))>=clearance_mm:
        return previous.copy()
    best=None
    starts=(previous,np.zeros(3),np.array([3.,0.,0.]),np.array([0.,0.,3.]),
            np.array([0.,0.,-3.]),np.array([-3.,0.,0.]))
    for initial in starts:
        solution=minimize(lambda x:float(x@x+.01*np.sum((x-previous)**2)),initial,
            method="SLSQP",bounds=[(-15,15)]*3,
            constraints={"type":"ineq","fun":lambda x:all_gaps(x)-clearance_mm},
            options={"maxiter":150,"ftol":1e-10})
        if min(all_gaps(solution.x))>=clearance_mm-.001:
            if best is None or np.linalg.norm(solution.x)<np.linalg.norm(best):best=solution.x
    if best is None:
        raise RuntimeError("No collision-free translation found within 15 mm")
    return best


def _mouth_section_metrics(model,data):
    """A 2D section proxy, not a topological capture certificate."""
    hook=_capsules(model,data,_body(model,"hook0"))
    target=_capsules(model,data,_body(model,"hook1"))
    R=data.xmat[_body(model,"hook0")].reshape(3,3)
    origin=data.xpos[_body(model,"hook0")]
    local=lambda p:R.T@(np.asarray(p)-origin)
    h={x["id"]:(local(x["a_m"]),local(x["b_m"])) for x in hook}
    p={x["id"]:(local(x["a_m"]),local(x["b_m"])) for x in target}
    free_tip=min(h[7],key=lambda x:x[1])[1:]
    stem_edge=min(h[4],key=lambda x:x[1])[1:]
    vec=stem_edge-free_tip
    inside_ref=(h[5][0][1:]+h[5][1][1:])/2
    def signed(pt):return float(np.linalg.det(np.stack((vec,pt[1:]-free_tip)))/np.linalg.norm(vec))
    inside_sign=np.sign(signed(np.array([0.,*inside_ref])))
    crosses=[]
    for gid in (14,15):
        a,b=p[gid]
        t=np.clip(-a[0]/(b[0]-a[0]),0,1) if abs(b[0]-a[0])>1e-12 else 0.
        point=a+t*(b-a)
        crosses.append({"payload_geom_id":gid,"centerline_plane_offset_mm":point[0]*1000,
                        "section_point_yz_mm":(point[1:]*1000).tolist(),
                        "signed_mouth_depth_mm":inside_sign*signed(point)*1000})
    return {"mouth_chord_centerline_width_mm":float(np.linalg.norm(vec)*1000),
            "mouth_clearance_width_after_radii_mm":float((np.linalg.norm(vec)-.010)*1000),
            "mouth_chord_tip_yz_mm":(free_tip*1000).tolist(),
            "mouth_chord_stem_yz_mm":(stem_edge*1000).tolist(),
            "target_upper_bar_section_crossings":crosses,
            "upper_bar_min_signed_mouth_depth_mm":min(x["signed_mouth_depth_mm"] for x in crosses)}


def _candidate(model,dynamic_record,drone_fixed_pose,name):
    qpos=np.asarray(dynamic_record["qpos"])
    pose=_pose_from_dynamic(qpos,drone_fixed_pose)
    correction=_project_translation(model,qpos[7],pose)
    pose[:3]+=correction/1000
    gap,data=_static_gap(model,qpos[7],pose)
    other=_cross_body_contacts(model,data)
    if gap<.000099 or other:
        raise RuntimeError(f"Candidate {name} overlaps: gap={gap}, other={other}")
    return {"name":name,"source_time_s":dynamic_record["time_s"],
            "hinge_angle_rad":float(qpos[7]),"load_pose_wxyz":pose.tolist(),
            "translation_correction_mm":correction.tolist(),
            "initial_min_hook_hook_gap_mm":gap*1000,
            "initial_other_body_penetrations":other,
            "section_geometry":_mouth_section_metrics(model,data)}


def _entry_channel(model,dynamic_path,drone_fixed_pose):
    waypoints=[];previous=np.zeros(3)
    for item in dynamic_path:
        if item["time_s"]>4.5000001:continue
        qpos=np.asarray(item["qpos"]);pose=_pose_from_dynamic(qpos,drone_fixed_pose)
        correction=_project_translation(model,qpos[7],pose,previous)
        pose[:3]+=correction/1000
        gap,data=_static_gap(model,qpos[7],pose)
        waypoints.append({"source_time_s":item["time_s"],"hinge_angle_rad":float(qpos[7]),
                          "load_pose_wxyz":pose.tolist(),"translation_correction_mm":correction.tolist(),
                          "min_hook_hook_gap_mm":gap*1000,
                          "other_body_penetrations":_cross_body_contacts(model,data)})
        previous=correction
    checks=[]
    for left,right in zip(waypoints[:-1],waypoints[1:]):
        p0=np.asarray(left["load_pose_wxyz"]);p1=np.asarray(right["load_pose_wxyz"])
        rot=Slerp([0,1],Rotation.from_quat([np.roll(p0[3:],-1),np.roll(p1[3:],-1)]))
        for frac in np.linspace(0,1,11):
            pose=np.hstack(((1-frac)*p0[:3]+frac*p1[:3],
                            np.roll(rot([frac]).as_quat()[0],1)))
            alpha=(1-frac)*left["hinge_angle_rad"]+frac*right["hinge_angle_rad"]
            gap,data=_static_gap(model,alpha,pose)
            checks.append({"source_time_s":left["source_time_s"]+frac*(right["source_time_s"]-left["source_time_s"]),
                           "min_hook_hook_gap_mm":gap*1000,
                           "other_body_penetrations":_cross_body_contacts(model,data)})
    return waypoints,checks


def _plot_penetration(traces):
    fig,axes=plt.subplots(2,1,figsize=(9,6),sharex=True)
    for label,style,color in (("original_500us","-","tab:red"),
                              ("harder_500us","-","tab:blue"),
                              ("original_250us","--","tab:orange")):
        rows=traces[label]
        t=[r["time_s"] for r in rows]
        axes[0].plot(t,[r["max_penetration_mm"] for r in rows],color=color,ls=style,
                     label=label.replace("_"," "),lw=1)
        axes[1].plot(t,[r["geom7_14_centerline_distance_mm"] for r in rows],
                     color=color,ls=style,lw=1)
    axes[0].set_ylabel("maximum hook-hook penetration (mm)")
    axes[1].set_ylabel("#7/#14 centerline distance (mm)")
    axes[1].set_xlabel("physical time (s)")
    for ax in axes:
        ax.axvline(7.2,color="gray",ls="--",lw=.8)
        ax.grid(alpha=.3)
    axes[0].legend(fontsize=8)
    axes[1].set_xlim(4.2,7.45)
    fig.tight_layout();fig.savefig(OUT/"penetration_comparison.png",dpi=180);plt.close(fig)


def _contact_slip(model,data,contacts):
    if not contacts:return []
    hook_body=_body(model,"hook0")
    result=[]
    for item in contacts:
        body=int(model.geom_bodyid[item["payload_geom_id"]])
        point=np.asarray(item["point_m"])
        normal=np.asarray(item["normal_geom1_to_geom2_world"])
        jh=np.zeros((3,model.nv));rh=np.zeros((3,model.nv))
        jl=np.zeros((3,model.nv));rl=np.zeros((3,model.nv))
        mujoco.mj_jac(model,data,jh,rh,point,hook_body)
        mujoco.mj_jac(model,data,jl,rl,point,body)
        relative=(jh-jl)@data.qvel
        slip=relative-normal*(normal@relative)
        result.append({**item,"slip_speed_mps":float(np.linalg.norm(slip))})
    return result


def _static_hold(model,candidate,timestep_s,duration_s=1.0):
    model.opt.timestep=timestep_s
    pose=np.asarray(candidate["load_pose_wxyz"])
    data=_static_data(model,candidate["hinge_angle_rad"],pose)
    load_id=next(i for i in range(model.njnt) if int(model.jnt_bodyid[i])==_body(model,"load1"))
    adr=int(model.jnt_qposadr[load_id])
    initial_load=data.qpos[adr:adr+3].copy()
    initial_R_H=data.xmat[_body(model,"hook0")].reshape(3,3)
    initial_relative=initial_R_H.T@(initial_load-data.xpos[_body(model,"hook0")])
    n_steps=int(round(duration_s/timestep_s))
    every=int(round(.001/timestep_s))
    rows=[];all_contact=[];max_pen=0.;max_slip=0.
    for step in range(n_steps):
        mujoco.mj_step(model,data)
        contacts=_contacts(model,data)
        hook_contacts=[c for c in contacts if c["kind"]=="hook_hook"]
        all_contact.append(bool(hook_contacts))
        for ci in range(data.ncon):
            c=data.contact[ci]
            b1=int(model.geom_bodyid[c.geom1]);b2=int(model.geom_bodyid[c.geom2])
            if set((b1,b2))==set((_body(model,"hook0"),_body(model,"hook1"))):
                max_pen=max(max_pen,-float(c.dist)*1000)
        if step%every!=0:continue
        with_slip=_contact_slip(model,data,hook_contacts)
        if with_slip:max_slip=max(max_slip,max(c["slip_speed_mps"] for c in with_slip))
        section=_mouth_section_metrics(model,data)
        R_H=data.xmat[_body(model,"hook0")].reshape(3,3)
        load_position=data.qpos[adr:adr+3].copy()
        relative=R_H.T@(load_position-data.xpos[_body(model,"hook0")])
        hook=_capsules(model,data,_body(model,"hook0"))
        target=_capsules(model,data,_body(model,"hook1"))
        min_gap=min(g["surface_gap_m"] for g in _capsule_gaps(hook,target))*1000
        rows.append({"time_s":float(data.time),
                     "load_x_m":load_position[0],"load_y_m":load_position[1],"load_z_m":load_position[2],
                     "load_world_displacement_m":float(np.linalg.norm(load_position-initial_load)),
                     "load_relative_to_hook_displacement_m":float(np.linalg.norm(relative-initial_relative)),
                     "load_relative_hook_x_m":relative[0],"load_relative_hook_y_m":relative[1],
                     "load_relative_hook_z_m":relative[2],
                     "hinge_angle_rad":float(data.qpos[0]),"hinge_rate_rad_s":float(data.qvel[0]),
                     "hook_hook_contact_count":len(hook_contacts),
                     "contact_pairs":";".join(f"{c['hook_geom_id']}/{c['payload_geom_id']}" for c in hook_contacts),
                     "contact_details":json.dumps(with_slip,separators=(",",":")),
                     "normal_force_sum_n":sum(c["normal_force_n"] for c in hook_contacts),
                     "tangential_force_sum_n":sum(c["tangential_force_n"] for c in hook_contacts),
                     "weighted_slip_speed_mps":(sum(c["normal_force_n"]*c["slip_speed_mps"] for c in with_slip)/
                                                 sum(c["normal_force_n"] for c in with_slip)) if with_slip else np.nan,
                     "min_capsule_surface_gap_mm":min_gap,
                     "upper_bar_mouth_depth_mm":section["upper_bar_min_signed_mouth_depth_mm"]})
    recent=all_contact[int(.8*len(all_contact)):]
    ratio=float(np.mean(recent))
    end_disp=rows[-1]["load_relative_to_hook_displacement_m"]
    end_force=rows[-1]["normal_force_sum_n"]
    held=ratio>.8 and end_disp<.05 and end_force>.01
    summary={"candidate":candidate["name"],"physics_timestep_s":timestep_s,
             "solref_time_constant_s":float(model.geom_solref[next(g for g in range(model.ngeom) if int(model.geom_bodyid[g])==_body(model,"hook0")),0]),
             "load_mass_kg":float(model.body_mass[_body(model,"load1")]),
             "load_box_inertia_kg_m2":model.body_inertia[_body(model,"load1")].tolist(),
             "duration_s":duration_s,"held_at_end":bool(held),
             "last_0p2s_contact_ratio":ratio,"end_normal_force_n":end_force,
             "end_relative_to_hook_displacement_m":end_disp,
             "end_world_displacement_m":rows[-1]["load_world_displacement_m"],
             "max_hook_hook_penetration_mm":max_pen,"max_sampled_slip_speed_mps":max_slip,
             "end_upper_bar_mouth_depth_mm":rows[-1]["upper_bar_mouth_depth_mm"],
             "end_contact_pairs":rows[-1]["contact_pairs"]}
    return summary,rows


def _plot_static(rows_by_run):
    fig,axes=plt.subplots(3,2,figsize=(12,8),sharex="col")
    for (candidate,solref,h),rows in rows_by_run.items():
        time=[float(r["time_s"]) for r in rows]
        column=0 if candidate=="A" else 1
        color="tab:red" if solref==.02 else "tab:blue"
        style="-" if solref==.01 else "--"
        alpha=.5 if h==.00025 else 1.
        label=f"solref={solref:g}, {h*1000:g} ms"
        for row,key in enumerate(("load_relative_to_hook_displacement_m","normal_force_sum_n","min_capsule_surface_gap_mm")):
            axes[row,column].plot(time,[float(r[key]) for r in rows],color=color,ls=style,
                                  alpha=alpha,lw=1,label=label)
    for column,name in enumerate(("A: shallow entry","B: inner bearing")):
        axes[0,column].set_title(name)
        axes[2,column].set_xlabel("time after release (s)")
        axes[0,column].legend(fontsize=7,ncol=2)
    for row,label in enumerate(("load-to-hook displacement (m)","hook contact normal force (N)",
                                "minimum capsule gap (mm)")):
        axes[row,0].set_ylabel(label)
    for ax in axes.ravel():ax.grid(alpha=.3)
    fig.tight_layout();fig.savefig(OUT/"static_hold_comparison.png",dpi=180);plt.close(fig)


def _plot_entry_channel(waypoints,checks):
    fig,axes=plt.subplots(2,1,figsize=(9,5),sharex=True)
    axes[0].plot([x["source_time_s"] for x in checks],
                 [x["min_hook_hook_gap_mm"] for x in checks],color="tab:green",lw=1)
    axes[0].axhline(0,color="black",lw=.8)
    axes[0].set_ylabel("minimum capsule gap (mm)")
    axes[1].plot([x["source_time_s"] for x in waypoints],
                 [np.linalg.norm(x["translation_correction_mm"]) for x in waypoints],
                 color="tab:purple",marker=".",ms=3)
    axes[1].set_ylabel("position correction (mm)")
    axes[1].set_xlabel("source approach time (s)")
    for ax in axes:ax.grid(alpha=.3)
    fig.tight_layout();fig.savefig(OUT/"entry_channel_clearance.png",dpi=180);plt.close(fig)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    summary=[]
    all_snapshots={};all_paths={};traces={}
    for label,solref,h in (("original_500us",.02,.0005),
                           ("harder_500us",.01,.0005),
                           ("original_250us",.02,.00025)):
        print("replaying",label,flush=True)
        model,snapshots,path,trace=replay(h,solref,record_path=(h==.0005))
        all_snapshots[label]=snapshots;all_paths[label]=path;traces[label]=trace
        with (OUT/f"{label}_snapshots.json").open("w") as f:json.dump(snapshots,f,indent=2)
        _write_csv(OUT/f"{label}_penetration_trace.csv",trace)
        if path:
            with (OUT/f"{label}_entry_path.json").open("w") as f:json.dump(path,f,indent=2)
        for r in snapshots:
            summary.append({"run":label,"time_s":r["time_s"],"label":r["label"],
                            "effective_contact_pairs":";".join(f"{c['hook_geom_id']}/{c['payload_geom_id']}" for c in r["effective_contacts"]),
                            "max_capsule_penetration_mm":r["max_hook_hook_penetration_mm"],
                            "min_centerline_distance_mm":min(g["centerline_distance_m"] for g in r["all_capsule_pairs"])*1000,
                            "site_lock_margin_mm":r["legacy_site_lock_margin_m"]*1000})
            if r["label"] in ("first_force","t4.50000","t7.20000","t7.30000","t7.31700","t7.31750"):
                _plot_snapshot(r,OUT/f"{label}_{r['label']}_3d.png")
    _write_csv(OUT/"dynamic_geometry_summary.csv",summary)
    _plot_penetration(traces)

    harder=all_snapshots["harder_500us"]
    b_dynamic=next(r for r in harder if r["label"]=="t4.50000")
    a_dynamic=next(r for r in harder if r["label"]=="t4.22000")
    b_qpos=np.asarray(b_dynamic["qpos"])
    fixed_drone=np.hstack((b_qpos[:3]+np.array([0.,0.,10.]),b_qpos[3:7]))
    fixture_path=_static_fixture_xml(.01,fixed_drone)
    fixture=mujoco.MjModel.from_xml_path(str(fixture_path))
    waypoints,checks=_entry_channel(fixture,all_paths["harder_500us"],fixed_drone)
    with (OUT/"entry_channel_waypoints.json").open("w") as f:json.dump(waypoints,f,indent=2)
    _write_csv(OUT/"entry_channel_checks.csv",checks)
    _plot_entry_channel(waypoints,checks)
    channel_clear=bool(checks and min(x["min_hook_hook_gap_mm"] for x in checks)>=-.001
                       and not any(x["other_body_penetrations"] for x in checks))
    A=_candidate(fixture,a_dynamic,fixed_drone,"A")
    last=waypoints[-1]
    pose=np.asarray(last["load_pose_wxyz"])
    gap,b_data=_static_gap(fixture,last["hinge_angle_rad"],pose)
    B={"name":"B","source_time_s":last["source_time_s"],
       "hinge_angle_rad":last["hinge_angle_rad"],"load_pose_wxyz":last["load_pose_wxyz"],
       "translation_correction_mm":last["translation_correction_mm"],
       "initial_min_hook_hook_gap_mm":gap*1000,
       "initial_other_body_penetrations":_cross_body_contacts(fixture,b_data),
       "section_geometry":_mouth_section_metrics(fixture,b_data)}
    candidates={"A":A,"B":B}
    with (OUT/"candidates.json").open("w") as f:json.dump(candidates,f,indent=2)
    for item in candidates.values():
        data=_static_data(fixture,item["hinge_angle_rad"],np.asarray(item["load_pose_wxyz"]))
        candidate_record=_record(fixture,data.qpos.copy(),data.qvel.copy(),0.,data.ctrl.copy(),
                                 f"candidate_{item['name']}")
        _plot_snapshot(candidate_record,OUT/f"candidate_{item['name']}_3d.png")
    geometry_passed=channel_clear and all(c["initial_min_hook_hook_gap_mm"]>=.099 and
                                           not c["initial_other_body_penetrations"] for c in candidates.values())
    gate={"geometry_passed":geometry_passed,
          "entry_channel_min_gap_mm":min((x["min_hook_hook_gap_mm"] for x in checks),default=np.nan),
          "entry_channel_checks":len(checks),
          "entry_channel_max_position_correction_mm":max((float(np.linalg.norm(x["translation_correction_mm"])) for x in waypoints),default=np.nan),
          "entry_channel_nonhook_penetration_count":sum(bool(x["other_body_penetrations"]) for x in checks),
          "candidate_initial_min_gaps_mm":{name:c["initial_min_hook_hook_gap_mm"] for name,c in candidates.items()}}
    with (OUT/"geometry_gate.json").open("w") as f:json.dump(gate,f,indent=2)
    if not geometry_passed:
        print("Geometry gate failed; static tests stopped",flush=True)
        return
    static_summary=[];rows_by_run={}
    for name,candidate in candidates.items():
        for solref in (.02,.01):
            for h in (.0005,.00025):
                print(f"static {name}, solref={solref:g}, dt={h:g}",flush=True)
                model=mujoco.MjModel.from_xml_path(str(_static_fixture_xml(solref,fixed_drone)))
                result,rows=_static_hold(model,candidate,h)
                static_summary.append(result);rows_by_run[(name,solref,h)]=rows
                _write_csv(OUT/f"static_{name}_solref{int(solref*1000)}_dt{int(h*1e6)}us.csv",rows)
    _write_csv(OUT/"static_hold_summary.csv",static_summary)
    _plot_static(rows_by_run)


if __name__=="__main__":
    main()
