"""HookTrans Phase 0: isolated, free-contact post-engagement transport experiments.

Run from the repository root with python -m quadcopter_hook_onedof.tests.run_hooktrans_phase0.
The seed is an archived engaged pose, independent of the earlier capture pipeline.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from quadcopter_hook_onedof.ctrl.RobustGeomControl import RobustGeomControl
from quadcopter_hook_onedof.planning.phase1_geometry import object_id


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / 'tests/results/hook_aperture_validation_20261208/models/G3.xml'
SEED = ROOT / 'tests/config/hooktrans_phase0_seed.json'
OUTPUT = ROOT / 'tests/results/hooktrans_phase0_20261230'
DT, CONTROL_DT, SAMPLE_DT = 0.0005, 0.01, 0.005
GOAL = np.array([0., 0., 1.2])
DISTANCE, LEAD, HOLD = 2., .5, 2.
ACCEL_COEFF = 10. / np.sqrt(3.)  # max |d²(10s³-15s⁴+6s⁵)/ds²|
MASS_FACTORS = (.75, 1., 1.25)
G = np.array([0., 0., -9.81])


@dataclass(frozen=True)
class Case:
    name: str
    accel: float = 2.
    heading: float = 0.
    path: str = 'straight'
    yaw_mode: str = 'fixed'
    dt: float = DT
    mass_factor: float = 1.
    swing_deg: float = 0.
    group: str = 'scan'
    profile: str = 'quintic'

    @property
    def duration(self):
        if self.profile == 'speed_matched':
            # Round each ramp to the controller clock; solve resulting fixed-distance cruise.
            return round((DISTANCE / .7 + self.ramp_duration) / CONTROL_DT) * CONTROL_DT
        return round(np.sqrt(ACCEL_COEFF * DISTANCE / self.accel) / CONTROL_DT) * CONTROL_DT

    @property
    def ramp_duration(self):
        return round((np.pi * .7 / (2 * self.accel)) / CONTROL_DT) * CONTROL_DT


def dump_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def model_for(case, obstacle=None):
    if obstacle is None:
        model = mujoco.MjModel.from_xml_path(str(MODEL))
    else:
        x, y, height = obstacle
        xml = ET.parse(MODEL).getroot()
        xml.find('compiler').set('meshdir', '.')
        ET.SubElement(xml.find('worldbody'), 'geom', name='phase0_obstacle', type='box',
                      pos=f'{x} {y} {height / 2}', size=f'0.10 0.10 {height / 2}',
                      contype='1', conaffinity='1', rgba='.7 .2 .2 1')
        assets = {p.name: p.read_bytes() for p in (ROOT / 'assets').glob('*.stl')}
        model = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding='unicode'), assets)
    model.opt.timestep = case.dt
    assert model.neq == 0 and model.nq == 15 and model.nv == 13
    for body in ('load1', 'hook1'):
        idx = object_id(model, 'body', body)
        model.body_mass[idx] *= case.mass_factor
        model.body_inertia[idx] *= case.mass_factor
    mujoco.mj_setConst(model, mujoco.MjData(model))
    return model


def command(case, t):
    """C2 rest-to-rest path with paired world endpoints and clock."""
    duration = case.duration
    u = np.clip((t - LEAD) / duration, 0., 1.)
    s = u**3 * (10. - 15. * u + 6. * u**2)
    ds = 30. * u**2 * (1. - u)**2 / duration
    dds = 60. * u * (1. - u) * (1. - 2. * u) / duration**2
    if case.profile == 'speed_matched':
        ramp = case.ramp_duration
        speed = DISTANCE / (duration - ramp)
        elapsed = np.clip(t - LEAD, 0., duration)
        edge = min(elapsed, duration - elapsed)
        if edge < ramp:
            # Half-cosine velocity rise, mirrored at braking. Both ends have zero acceleration.
            theta = np.pi * edge / ramp
            traveled = speed * (edge - ramp / np.pi * np.sin(theta)) / 2
            s = (traveled if elapsed < duration / 2 else DISTANCE - traveled) / DISTANCE
            ds = speed * (1 - np.cos(theta)) / (2 * DISTANCE)
            dds = speed * np.pi * np.sin(theta) / (2 * ramp * DISTANCE)
            if elapsed > duration / 2:
                dds = -dds
        else:
            s = speed * (elapsed - ramp / 2) / DISTANCE
            ds, dds = speed / DISTANCE, 0.
    position = GOAL + np.array([DISTANCE * s, 0., 0.])
    velocity = np.array([DISTANCE * ds, 0., 0.])
    acceleration = np.array([DISTANCE * dds, 0., 0.])
    yaw, yaw_rate = np.deg2rad(case.heading), 0.
    if case.path == 'curve':
        b = .35 * np.pi
        position[1] += .35 * np.sin(np.pi * s)
        velocity[1] = b * np.cos(np.pi * s) * ds
        acceleration[1] = b * (np.cos(np.pi * s) * dds - np.pi * np.sin(np.pi * s) * ds**2)
        if case.yaw_mode == 'velocity':
            yaw = np.arctan2(b * np.cos(np.pi * s), DISTANCE)
            yaw_rate = -DISTANCE * b * np.pi * np.sin(np.pi * s) * ds / (DISTANCE**2 + (b * np.cos(np.pi * s))**2)
    elif case.path == 'vertical':
        position = GOAL + [0., 0., .5 * np.sin(np.pi * s)]
        velocity = np.array([0., 0., .5 * np.pi * np.cos(np.pi * s) * ds])
        acceleration = np.array([0., 0., .5 * np.pi * (np.cos(np.pi * s) * dds - np.pi * np.sin(np.pi * s) * ds**2)])
    if case.yaw_mode == 'turn':
        yaw += np.deg2rad(90.) * s
        yaw_rate = np.deg2rad(90.) * ds
    return position, velocity, acceleration, yaw, yaw_rate


def rotate_pose(qpos, qvel, rotation, anchor, payload_only=False):
    """Rotate free-body world positions/orientations and world linear velocities."""
    bodies = [(8, 7)] if payload_only else [(0, 0), (8, 7)]
    for q, v in bodies:
        qpos[q:q+3] = anchor + rotation.apply(qpos[q:q+3] - anchor)
        orientation = Rotation.from_quat(np.roll(qpos[q+3:q+7], -1))
        qpos[q+3:q+7] = np.roll((rotation * orientation).as_quat(), 1)
        qvel[v:v+3] = rotation.apply(qvel[v:v+3])


def initial_for(case, initial):
    qpos, qvel = np.array(initial['qpos']), np.array(initial['qvel'])
    r = Rotation.from_quat(np.roll(qpos[3:7], -1))
    if case.swing_deg:
        da = np.deg2rad(case.swing_deg)
        # Rotate the entire hinged assembly about its actual body-y pivot, retaining contact geometry.
        rotate_pose(qpos, qvel, Rotation.from_rotvec(r.apply([0., da, 0.])), qpos[:3].copy(), True)
        qpos[7] += da
    initial_yaw = command(case, 0.)[3]
    yaw = r.as_euler('xyz')[2]
    rotate_pose(qpos, qvel, Rotation.from_rotvec([0., 0., initial_yaw - yaw]), qpos[:3].copy())
    return qpos, qvel


def contact_metrics(model, data, hook, load, payload, obstacle_id):
    """Sum forces on the load from active hook-hook pairs in world coordinates."""
    force = np.zeros(3)
    normal_sum, penetration, count, obstacle_count, ground_count = 0., 0., 0, 0, 0
    obstacle_parts = np.zeros(5)
    local = np.zeros(6)
    for i in range(data.ncon):
        contact = data.contact[i]
        g1, g2 = int(contact.geom1), int(contact.geom2)
        b1, b2 = model.geom_bodyid[[g1, g2]]
        if obstacle_id >= 0 and obstacle_id in (g1, g2):
            obstacle_count += 1
            other_body = b2 if g1 == obstacle_id else b1
            if 1 <= other_body <= 5:
                obstacle_parts[other_body-1] += 1
        if 0 in (g1, g2) and (b1 in (payload, load) or b2 in (payload, load)):
            ground_count += 1
        if not ((b1 == hook and b2 == payload) or (b2 == hook and b1 == payload)):
            continue
        mujoco.mj_contactForce(model, data, i, local)
        if local[0] <= 0.:
            continue
        count += 1
        force += (1. if b2 == payload else -1.) * contact.frame.reshape(3, 3).T @ local[:3]
        normal_sum += local[0]
        penetration = max(penetration, -contact.dist)
    return np.r_[force, normal_sum, penetration, count, obstacle_count, ground_count, obstacle_parts]


def body_velocity(model, data, body):
    velocity = np.empty(6)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, body, velocity, 0)
    return velocity


def rollout(case, initial, settle=None, obstacle=None):
    model = model_for(case, obstacle)
    data = mujoco.MjData(model)
    if settle is not None:
        data.qpos[:], data.qvel[:] = initial['qpos'], initial['qvel']
    else:
        data.qpos[:], data.qvel[:] = initial_for(case, initial)
    controller = RobustGeomControl(model, data, drone_type='large_quad')
    controller.mass = float(sum(model.body_mass))  # known mass, common controller/gains
    controller.dt = CONTROL_DT
    data.ctrl[0] = controller.mass * -G[2]
    drone, rod, hook, load, payload = [object_id(model, 'body', name) for name in ('drone','rod','hook0','load1','hook1')]
    joint, end, tip, capture = [object_id(model, 'site', name) for name in ('hook_joint_center','rod_end','hook0_tip','capture_center')]
    obstacle_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'phase0_obstacle')
    box = int(np.flatnonzero(model.geom_bodyid == load)[0])
    moving_geoms = np.flatnonzero(model.geom_bodyid != 0)
    stop = settle if settle is not None else LEAD + case.duration + HOLD
    count = round(stop / case.dt) + 1
    stride, sample_stride = round(CONTROL_DT/case.dt), round(SAMPLE_DT/case.dt)
    times = np.arange(count) * case.dt
    contacts = np.zeros((count, 13))
    records = {}
    def record(**kwargs):
        for key, value in kwargs.items():
            records.setdefault(key, []).append(np.copy(value))
    for k, t in enumerate(times):
        mujoco.mj_forward(model, data)
        if k % stride == 0:
            ref = (GOAL, np.zeros(3), np.zeros(3), 0., 0.) if settle is not None else command(case, t)
            pos, vel, acc, yaw, yaw_rate = ref
            requested = controller.compute_pos_control(data.xipos[drone], data.xquat[drone], data.qvel[:3],
                data.sensordata[:3], pos, target_vel=vel, target_acc=acc,
                target_rpy=np.array([0.,0.,yaw]), target_rpy_rates=np.array([0.,0.,yaw_rate]))
            data.ctrl[:] = np.clip(requested, model.actuator_ctrlrange[:,0], model.actuator_ctrlrange[:,1])
            mujoco.mj_forward(model, data)
        contacts[k] = contact_metrics(model, data, hook, load, payload, obstacle_id)
        if k % sample_stride == 0 or k == count - 1:
            Rq = data.xmat[drone].reshape(3,3)
            Rh = data.xmat[hook].reshape(3,3)
            Rl = data.xmat[load].reshape(3,3)
            # Carrier hook plane is local yz. A fixed point on the load hook crown (top arc) is a proxy.
            crown = data.xpos[payload] + data.xmat[payload].reshape(3,3) @ np.array([0.,0.,.09004])
            crown_local = Rh.T @ (crown - data.xpos[hook])
            capture_local = Rh.T @ (data.site_xpos[capture] - data.xpos[hook])
            mouth_tip = (Rh.T @ (data.site_xpos[tip] - data.xpos[hook]))[1:]
            mouth_stem = np.array([0.,.04])
            chord = mouth_tip - mouth_stem
            inward = np.array([chord[1],-chord[0]]) / np.linalg.norm(chord)
            if inward @ (np.array([0.,.07]) - mouth_stem) < 0:
                inward = -inward
            rod_direction = (data.site_xpos[end] - data.site_xpos[joint]) / .4
            load_v = body_velocity(model, data, load)
            # Body origin and inertial COM coincide for the payload box.
            box_bottom = data.geom_xpos[box,2] - abs(data.geom_xmat[box,6:]) @ model.geom_size[box]
            ref = (GOAL, np.zeros(3), np.zeros(3), 0., 0.) if settle is not None else command(case, t)
            record(time=t, qpos=data.qpos, qvel=data.qvel, q=data.xipos[drone], qv=data.qvel[:3],
                qa=data.qacc[:3], Rq=Rq, omega=data.sensordata[:3], load=data.xipos[load],
                load_v=load_v[3:], load_omega=load_v[:3], Rl=Rl, alpha=data.qpos[7], alpha_rate=data.qvel[6],
                beta=np.arccos(np.clip(-rod_direction[2],-1,1)),
                load_tilt=np.arccos(np.clip(Rl[2,2],-1,1)), relative=capture_local,
                relative_R=Rh.T @ Rl, crown=crown_local, mouth=inward @ (crown_local[1:] - mouth_stem),
                bottom=box_bottom, ctrl=data.ctrl, request=requested, ref=ref[0], ref_v=ref[1], ref_a=ref[2],
                yaw_ref=ref[3], geom_pos=data.geom_xpos[moving_geoms],
                geom_R=data.geom_xmat[moving_geoms].reshape(-1,3,3))
        if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
            raise RuntimeError(f'{case.name}: non-finite state at {t}')
        if k < count-1:
            mujoco.mj_step(model, data)
    raw = {key: np.asarray(values) for key,values in records.items()}
    raw.update(contact_time=times, contacts=contacts, warnings=np.array([w.number for w in data.warning]),
               geom_ids=moving_geoms, box_index=np.flatnonzero(moving_geoms == box)[0])
    snapshot = {'qpos':data.qpos.tolist(),'qvel':data.qvel.tolist()}
    return raw, snapshot


def longest_true(mask, dt):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return float(np.max(edges[1::2] - edges[::2], initial=0) * dt)


def pendulum_predictions(raw):
    """Two open-loop point-load predictions conditioned on measured carrier motion.

    Free 3D spherical pendulum and a fixed-length pendulum constrained to the
    measured rotating body x-z plane. Neither model receives future payload data.
    """
    t, q, Rq, omega = (raw[key] for key in ('time','q','Rq','omega'))
    a = raw['qa']
    omega_dot = np.gradient(omega, t, axis=0, edge_order=2)
    offset = raw['load'][0]-q[0]
    length = np.linalg.norm(offset)
    u = offset / length
    dv = raw['load_v'][0]-raw['qv'][0]
    v = (dv-u*(u@dv))/length
    local = Rq[0].T @ u
    alpha = np.arctan2(-local[0], -local[2])
    tangent = np.array([-np.cos(alpha),0.,np.sin(alpha)])
    alpha_rate = tangent @ (Rq[0].T @ (dv/length) - np.cross(omega[0],local))
    sphere = np.empty_like(q)
    plane = np.empty_like(q)
    y = np.r_[u,v,alpha,alpha_rate]
    gravity_body = np.einsum('nji,nj->ni', Rq, G-a)
    def rhs(state, acc, gb, w, wd):
        direction, rate, ang, ad = state[:3],state[3:6],state[6],state[7]
        gravity = G-acc
        udotdot = (gravity-direction*(direction @ gravity))/length - (rate@rate)*direction
        body = np.array([-np.sin(ang),0.,-np.cos(ang)])
        tangent = np.array([-np.cos(ang),0.,np.sin(ang)])
        add = tangent @ (gb/length - np.cross(wd,body) - np.cross(w,np.cross(w,body)))
        return np.r_[rate,udotdot,ad,add]
    inputs = np.column_stack((a,gravity_body,omega,omega_dot))
    def deriv(state, inp):
        return rhs(state,*np.split(inp,4))
    for k in range(len(t)):
        sphere[k] = q[k] + length*y[:3]
        plane[k] = q[k] + length*Rq[k] @ np.array([-np.sin(y[6]),0.,-np.cos(y[6])])
        if k == len(t)-1:
            break
        h = t[k+1]-t[k]
        mid = (inputs[k]+inputs[k+1])/2
        a1 = deriv(y,inputs[k]); a2=deriv(y+h*a1/2,mid)
        a3=deriv(y+h*a2/2,mid); a4=deriv(y+h*a3,inputs[k+1])
        y += h*(a1+2*a2+2*a3+a4)/6
        y[:3] /= np.linalg.norm(y[:3]); y[3:6] -= y[:3]*(y[:3]@y[3:6])
    return q+np.array([0.,0.,-length]), sphere, plane


def summarize(case, raw):
    t = raw['time']; active = (t >= LEAD-1e-9) & (t <= LEAD+case.duration+1e-9)
    end = t >= t[-1]-.5-1e-9
    contacts = raw['contacts']; engaged = contacts[:,5]>0
    weight = .0608*case.mass_factor*9.81
    relative = np.linalg.norm(raw['relative']-raw['relative'][0],axis=1)
    relative_rotation = Rotation.from_matrix(np.einsum('ij,njk->nik',raw['relative_R'][0].T,raw['relative_R'])).magnitude()
    distance = np.linalg.norm(raw['load']-raw['q'],axis=1)
    if 'vertical' not in raw:
        raw['vertical'],raw['sphere'],raw['plane'] = pendulum_predictions(raw)
    errors = {name:np.linalg.norm(raw[name]-raw['load'],axis=1) for name in ('vertical','sphere','plane')}
    gap = longest_true(~engaged,case.dt)
    # A sustained force loss plus separation, or ground support after force loss, is observed loss.
    contact_edges = np.flatnonzero(np.diff(np.r_[False, ~engaged, False]))
    distance_at_contact = np.interp(raw['contact_time'],t,distance)
    separated = any((right-left)*case.dt >= .2 and
                    (np.max(distance_at_contact[left:right])-distance[0] >= .05 or
                     np.any(contacts[left:right,7]>0))
                    for left,right in zip(contact_edges[::2],contact_edges[1::2]))
    obs = np.flatnonzero(contacts[:,6]>0)
    nominal_end = np.argmin(abs(t-LEAD-case.duration))
    return dict(asdict(case),duration_s=case.duration,reference_peak_speed_mps=float(np.max(np.linalg.norm(raw['ref_v'],axis=1))),
        reference_peak_accel_mps2=float(np.max(np.linalg.norm(raw['ref_a'],axis=1))),
        actual_peak_accel_mps2=float(np.max(np.linalg.norm(raw['qa'],axis=1))),
        q_tracking_rmse_mm=float(1000*np.sqrt(np.mean(np.sum((raw['q']-raw['ref'])**2,axis=1)))),
        alpha_peak_deg=float(np.rad2deg(np.max(abs(raw['alpha'])))), beta_peak_deg=float(np.rad2deg(raw['beta'].max())),
        load_tilt_peak_deg=float(np.rad2deg(raw['load_tilt'].max())),
        load_relative_xy_peak_mm=float(1000*np.linalg.norm((raw['load']-raw['q'])[:,:2],axis=1).max()),
        relative_shift_peak_mm=float(1000*relative.max()), relative_rotation_peak_deg=float(np.rad2deg(relative_rotation.max())),
        crown_offplane_peak_mm=float(1000*abs(raw['crown'][:,0]).max()),mouth_min_mm=float(1000*raw['mouth'].min()),
        mouth_initial_mm=float(1000*raw['mouth'][0]),relative_speed_peak_mps=float(np.linalg.norm(np.gradient(raw['relative'],t,axis=0),axis=1).max()),
        support_min_N=float(contacts[:,2].min()),support_min_weight_ratio=float(contacts[:,2].min()/weight),
        support_max_N=float(contacts[:,2].max()),normal_peak_N=float(contacts[:,3].max()),
        normal_min_N=float(contacts[:,3].min()), resultant_min_N=float(np.linalg.norm(contacts[:,:3],axis=1).min()),
        low_vertical_support_duration_s=float(np.count_nonzero(contacts[:,2]<.1*weight)*case.dt),
        penetration_peak_mm=float(1000*contacts[:,4].max()),contact_fraction=float(engaged.mean()),
        longest_no_contact_s=gap,observed_loss=separated,ground_contact_steps=int(np.count_nonzero(contacts[:,7])),
        box_bottom_min_m=float(raw['bottom'].min()), box_bottom_end_m=float(raw['bottom'][-1]),
        end_payload_speed_mps=float(np.linalg.norm(raw['load_v'][nominal_end])),
        settled_payload_speed_max_mps=float(np.linalg.norm(raw['load_v'][end],axis=1).max()),
        end_beta_deg=float(np.rad2deg(raw['beta'][nominal_end])),
        end_payload_position_error_mm=float(1000*np.linalg.norm(raw['load'][nominal_end]-(raw['load'][0]+raw['ref'][nominal_end]-raw['ref'][0]))),
        thrust_peak_N=float(raw['ctrl'][:,0].max()),torque_peak_Nm=float(abs(raw['ctrl'][:,1:]).max()),
        saturated_samples=int(np.count_nonzero(np.any(abs(raw['ctrl']-raw['request'])>1e-9,axis=1))),
        obstacle_contact_steps=int(len(obs)), first_obstacle_contact_s=float(raw['contact_time'][obs[0]]) if len(obs) else None,
        obstacle_drone_steps=int(np.count_nonzero(contacts[:,8])),obstacle_rod_steps=int(np.count_nonzero(contacts[:,9])),
        obstacle_hook_steps=int(np.count_nonzero(contacts[:,10])),obstacle_payload_box_steps=int(np.count_nonzero(contacts[:,11])),
        obstacle_payload_hook_steps=int(np.count_nonzero(contacts[:,12])),
        warning_count=int(raw['warnings'].sum()),
        **{k+'_rmse_mm':float(1000*np.sqrt(np.mean(v[active]**2))) for k,v in errors.items()},
        **{k+'_max_mm':float(1000*v[active].max()) for k,v in errors.items()})


def save_series(path, raw):
    """100 Hz compact pose history; physics-step contact extrema are in the summary and local NPZ."""
    idx = np.arange(0,len(raw['time']),2)
    contacts = raw['contacts'][np.rint(raw['time'][idx]/(raw['contact_time'][1]-raw['contact_time'][0])).astype(int)]
    columns = {'time_s':raw['time'][idx]}
    for key in ('ref','q','load','vertical','sphere','plane','relative','crown','ref_a'):
        for axis,j in zip('xyz',range(3)):
            columns[f'{key}_{axis}']=raw[key][idx,j]
    for key in ('alpha','beta','load_tilt','mouth','bottom','yaw_ref'):
        columns[key]=raw[key][idx]
    columns['support_z_N']=contacts[:,2]; columns['penetration_m']=contacts[:,4]; columns['active_contacts']=contacts[:,5]
    np.savetxt(path,np.column_stack(list(columns.values())),delimiter=',',header=','.join(columns),comments='',fmt='%.8g')


def run_job(args):
    case, initial, out, obstacle = args
    raw,_=rollout(case,initial,obstacle=obstacle)
    row=summarize(case,raw)
    np.savez_compressed(out/'raw'/f'{case.name}.npz',**raw)
    save_series(out/'series'/f'{case.name}.csv',raw)
    return row


def box_sat(center, rotation, half, obstacle_center, obstacle_half):
    """Signed max separating-axis gap for OBB-AABB, exact overlap sign.

    A positive value is a lower bound on Euclidean clearance. Negative values
    describe projection overlap, not Euclidean penetration depth.
    """
    delta = center-obstacle_center
    axes = [np.broadcast_to(np.eye(3)[j],center.shape) for j in range(3)]
    axes += [rotation[:,:,j] for j in range(3)]
    axes += [np.cross(rotation[:,:,i],np.eye(3)[j]) for i in range(3) for j in range(3)]
    gaps=[]
    for axis in axes:
        norm=np.linalg.norm(axis,axis=1)
        axis=axis/np.maximum(norm[:,None],1e-12)
        gap=abs(np.sum(delta*axis,axis=1))-abs(np.einsum('nji,nj->ni',rotation,axis))@half-abs(axis)@obstacle_half
        gaps.append(np.where(norm>1e-10,gap,-np.inf))
    return np.max(gaps,axis=0)


def local_bound(model, gid):
    typ, size=model.geom_type[gid],model.geom_size[gid]
    if typ==mujoco.mjtGeom.mjGEOM_MESH:
        mesh=model.geom_dataid[gid]; start=model.mesh_vertadr[mesh]
        vertices=model.mesh_vert[start:start+model.mesh_vertnum[mesh]]
        lo,hi=vertices.min(axis=0),vertices.max(axis=0)
        return (lo+hi)/2,(hi-lo)/2
    if typ==mujoco.mjtGeom.mjGEOM_CAPSULE:
        return np.zeros(3),np.array([size[0],size[0],size[1]+size[0]])
    if typ==mujoco.mjtGeom.mjGEOM_CYLINDER:
        return np.zeros(3),np.array([size[0],size[0],size[1]])
    if typ==mujoco.mjtGeom.mjGEOM_BOX:
        return np.zeros(3),size.copy()
    raise ValueError(typ)


def obstacle_metrics(raw, obstacle, model, whole=False):
    x,y,h=obstacle
    center=np.array([x,y,h/2]); half=np.array([.1,.1,h/2]); box=int(raw['box_index'])
    box_half=model.geom_size[int(raw['geom_ids'][box])]
    n=len(raw['time']); level=np.broadcast_to(np.eye(3),(n,3,3))
    actual=box_sat(raw['geom_pos'][:,box],raw['geom_R'][:,box],box_half,center,half)
    vertical=box_sat(raw['vertical'],level,box_half,center,half)
    # The reference center is a point. A drone mesh bounding OBB is also checked separately.
    q=raw['q']; d=abs(q-center)-half
    point=np.linalg.norm(np.maximum(d,0),axis=1)+np.minimum(np.max(d,axis=1),0)
    row={'obstacle_x_m':x,'obstacle_y_m':y,'obstacle_height_m':h,
         'com_point_min_m':float(point.min()),'vertical_payload_gap_m':float(vertical.min()),
         'actual_payload_gap_m':float(actual.min()),'actual_payload_overlap':bool(actual.min()<0),
         'vertical_payload_overlap':bool(vertical.min()<0),
         'actual_min_time_s':float(raw['time'][actual.argmin()]),'vertical_min_time_s':float(raw['time'][vertical.argmin()])}
    if whole:
        names=('drone','rod','hook0','load1','hook1')
        gaps={name:np.full(n,np.inf) for name in names}
        for j,gid in enumerate(raw['geom_ids']):
            body=mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_BODY,model.geom_bodyid[gid])
            offset,extent=local_bound(model,gid); rot=raw['geom_R'][:,j]
            pos=raw['geom_pos'][:,j]+np.einsum('nij,j->ni',rot,offset)
            gaps[body]=np.minimum(gaps[body],box_sat(pos,rot,extent,center,half))
        row.update({f'{name}_bound_gap_m':float(gap.min()) for name,gap in gaps.items()})
        row['whole_bound_gap_m']=min(float(v.min()) for v in gaps.values())
    return row


def make_cases():
    cases=[Case(f'a{a:g}_yaw{yaw:+g}',a,yaw) for a in (.5,1.,2.,3.,4.) for yaw in (0.,-45.,-90.,-135.,180.,90.)]
    curve_start=np.rad2deg(np.arctan2(.35*np.pi,DISTANCE))
    cases += [Case('curve_fixed',heading=curve_start,path='curve',group='direction'),
              Case('curve_velocity',path='curve',yaw_mode='velocity',group='direction'),
              Case('straight_turn',yaw_mode='turn',group='direction'),
              Case('vertical_excursion',path='vertical',group='direction')]
    cases += [Case(f'speed_matched_a{a:g}_yaw{yaw:+g}',a,yaw,group='speed_matched',profile='speed_matched')
              for a in (.5,1.,2.,3.,4.) for yaw in (0.,-90.)]
    cases += [Case(f'dt{dt*1000:g}_a{a:g}_yaw{yaw:+g}',a,yaw,dt=dt,group='timestep')
              for dt in (.001,.00025) for a in (2.,4.) for yaw in (0.,-90.,180.)]
    cases += [Case(f'dt{dt*1000:g}_speed_matched_a4_yaw-90',4.,-90.,dt=dt,group='timestep',profile='speed_matched')
              for dt in (.001,.00025)]
    cases += [Case(f'mass{mass:g}_a{a:g}_yaw{yaw:+g}',a,yaw,mass_factor=mass,group='mass')
              for mass in (.75,1.25) for a in (2.,4.) for yaw in (0.,-90.)]
    cases += [Case(f'swing{swing:+g}_yaw{yaw:+g}',heading=yaw,swing_deg=swing,group='swing')
              for swing in (-10.,10.) for yaw in (0.,-90.)]
    return cases


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args(); out=args.output.resolve()
    for folder in (out,out/'raw',out/'series'):
        folder.mkdir(parents=True,exist_ok=True)
    cases=make_cases()
    metadata={'mujoco':mujoco.__version__,'model':str(MODEL.relative_to(ROOT)),
        'model_sha256':hashlib.sha256(MODEL.read_bytes()).hexdigest(),'seed':str(SEED.relative_to(ROOT)),
        'seed_sha256':hashlib.sha256(SEED.read_bytes()).hexdigest(),
        'controller_sha256':{name:hashlib.sha256((ROOT/'ctrl'/name).read_bytes()).hexdigest() for name in ('GeomControl.py','RobustGeomControl.py')},
        'control_dt_s':CONTROL_DT,'pose_sample_dt_s':SAMPLE_DT,'lead_s':LEAD,'post_motion_hold_s':HOLD,
        'distance_m':DISTANCE,'settle_s':24.,'mass_variant_settle_s':24.,'nominal_payload_mass_kg':.0608,
        'case_design':[dict(asdict(c),duration_s=c.duration) for c in cases],
        'controller':'Existing geometric controller, nominal total mass feedforward (known load mass for mass sensitivity), fixed gains; direct wrench actuators.',
        'loss_rule':'Continuous force-free hook contact gap >=0.2 s plus >0.05 m increase in carrier-payload distance or payload ground contact. Shorter gaps reported separately.',
        'timestep_speed_matched':'The speed-matched 4 m/s² lateral condition was added to the 1 and 0.25 ms rechecks after a one-step force-free interval appeared at 0.5 ms.',
        'speed_matched':'Supplemental fixed distance and approximately 0.7 m/s peak speed, half-cosine velocity ramp with cruise, phase duration varies with acceleration.',
        'obstacle_grid':'Predefined boxes, halfwidth x/y=0.10 m, x=0.6,1.0,1.4; y=0,0.10,0.16; heights=0.48,0.51,0.54,0.57 m. No-contact trajectories screened; strongest false-safe and false-blocked sign mismatches and one consensus collision independently executed with physical contact. Diagnostic selection, not population estimates.',
        'obstacle_refinement':'After the coarse screen found near-threshold false-safe predictions at 0.51 m, a separate diagnostic height scan (0.500, 0.503, 0.505, 0.507, 0.510 m) at x=1,y=0 for a2_yaw-90 tests >2 mm margins on both signs. Re-execute strongest mismatch with physical contacts at 0.5 and 0.25 ms.'}
    dump_json(out/'protocol.json',metadata)
    seed=json.loads(SEED.read_text())
    initial={}; hover_rows=[]
    for mass in MASS_FACTORS:
        case=Case(f'hover_mass{mass:g}',mass_factor=mass)
        # Each mass is independently settled from the same already-engaged seed.
        raw,snapshot=rollout(case,seed,settle=24.)
        idx=raw['time']>=raw['time'][-1]-1.
        contacts=raw['contacts'][raw['contact_time']>=raw['contact_time'][-1]-1.]
        row=dict(mass_factor=mass,contact_fraction=float(np.mean(contacts[:,5]>0)),
                 q_speed_max_mps=float(np.linalg.norm(raw['qv'][idx],axis=1).max()),
                 load_speed_max_mps=float(np.linalg.norm(raw['load_v'][idx],axis=1).max()),
                 hinge_rate_max_radps=float(abs(raw['alpha_rate'][idx]).max()),
                 beta_max_deg=float(np.rad2deg(raw['beta'][idx].max())),
                 support_min_N=float(contacts[:,2].min()),support_max_N=float(contacts[:,2].max()),
                 box_bottom_min_m=float(raw['bottom'][idx].min()),warnings=int(raw['warnings'].sum()))
        row['certified']=bool(row['contact_fraction']>=.99 and row['q_speed_max_mps']<.01 and row['load_speed_max_mps']<.015 and row['hinge_rate_max_radps']<.05 and row['support_min_N']>.9*.0608*mass*9.81 and row['box_bottom_min_m']>.3 and row['warnings']==0)
        hover_rows.append(row); initial[mass]=snapshot
        np.savez_compressed(out/'raw'/f'{case.name}.npz',**raw)
        print('hover',row,flush=True)
    dump_json(out/'initial_states.json',{str(key):value for key,value in initial.items()})
    write_csv(out/'hover_validation.csv',hover_rows)
    if not all(row['certified'] for row in hover_rows):
        raise RuntimeError('Hover initial-state gate failed; see hover_validation.csv')
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(run_job,[(case,initial[case.mass_factor],out,None) for case in cases]):
            rows.append(row); print(row['name'], 'beta',round(row['beta_peak_deg'],2),'shift mm',round(row['relative_shift_peak_mm'],2),'gap',row['longest_no_contact_s'],flush=True)
    write_csv(out/'case_metrics.csv',rows)
    model=model_for(Case('geometry'))
    grid=[]
    candidate_names=['a2_yaw+0','a2_yaw-90','a4_yaw+0','a4_yaw-90','curve_fixed','curve_velocity']
    for name in candidate_names:
        with np.load(out/'raw'/f'{name}.npz') as raw:
            for x in (.6,1.,1.4):
                for y in (0.,.10,.16):
                    for h in (.48,.51,.54,.57):
                        grid.append(dict(case=name,**obstacle_metrics(raw,(x,y,h),model)))
    write_csv(out/'obstacle_grid.csv',grid)
    refined=[]
    with np.load(out/'raw'/'a2_yaw-90.npz') as raw:
        for h in (.500,.503,.505,.507,.510):
            refined.append(dict(case='a2_yaw-90',**obstacle_metrics(raw,(1.,0.,h),model)))
    write_csv(out/'obstacle_refinement.csv',refined)
    safe=[r for r in grid if r['vertical_payload_gap_m']>.002 and r['actual_payload_gap_m']<-.002]
    blocked=[r for r in grid if r['vertical_payload_gap_m']<-.002 and r['actual_payload_gap_m']>.002]
    consensus=[r for r in grid if r['vertical_payload_gap_m']<-.002 and r['actual_payload_gap_m']<-.002]
    selected=[]
    for category,items,score in [('false_safe',safe,lambda r:r['vertical_payload_gap_m']-r['actual_payload_gap_m']),
                                 ('false_blocked',blocked,lambda r:r['actual_payload_gap_m']-r['vertical_payload_gap_m']),
                                 ('both_overlap',consensus,lambda r:min(-r['actual_payload_gap_m'],-r['vertical_payload_gap_m']))]:
        if items:
            selected.append((category,max(items,key=score)))
    refined_safe=[r for r in refined if r['vertical_payload_gap_m']>.002 and r['actual_payload_gap_m']<-.002]
    if refined_safe:
        strongest=max(refined_safe,key=lambda r:min(r['vertical_payload_gap_m'],-r['actual_payload_gap_m']))
        selected.append(('refined_false_safe',strongest))
        selected.append(('refined_false_safe_025ms',strongest))
    validation=[]
    for category,row in selected:
        case=next(c for c in cases if c.name==row['case'])
        obstacle=tuple(row[k] for k in ('obstacle_x_m','obstacle_y_m','obstacle_height_m'))
        source_name='dt0.25_a2_yaw-90' if category.endswith('025ms') else case.name
        with np.load(out/'raw'/f'{source_name}.npz') as raw:
            clearance=obstacle_metrics(raw,obstacle,model,True)
        physical=Case(**dict(asdict(case),name=f'obstacle_{category}',group='obstacle',
                             dt=.00025 if category.endswith('025ms') else case.dt))
        result=run_job((physical,initial[physical.mass_factor],out,obstacle))
        validation.append(dict(category=category,source_case=source_name,**clearance,**result))
        print('obstacle',category,case.name,result['obstacle_contact_steps'],flush=True)
    write_csv(out/'obstacle_validation.csv',validation)
    dump_json(out/'run_summary.json',{'cases':len(rows),'hover_cases':len(hover_rows),'grid_cases':len(grid),
        'false_safe_grid_count':len(safe),'false_blocked_grid_count':len(blocked),'refined_false_safe_count':len(refined_safe),'physical_obstacle_cases':len(validation),
        'observed_transport_losses':sum(r['observed_loss'] for r in rows),'transport_warning_count':sum(r['warning_count'] for r in rows)})


if __name__=='__main__':
    main()
