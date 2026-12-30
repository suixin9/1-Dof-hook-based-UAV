"""Offline model-based force audit; does not modify plant or issue commands.

Rotor speed is reconstructed from logged PWM through the actual simulator
mapping and SDF motor filter. It is NOT an independently measured rotor speed.
Root-model velocity/axis approximates each rotor link's velocity/axis. The
native truth velocity increment supplies a separate kinematic observation.
"""
import argparse
import csv
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from quadcopter_hook_onedof.sitl.xy_tracking_analysis import sample,dump


def model_mass(model_path,models):
    model=ET.parse(model_path).getroot().find('model')
    mass=sum(float(x.text)for x in model.findall('link/inertial/mass'))
    for inc in model.findall('include'):
        uri=inc.findtext('uri')
        if not uri.startswith('model://'):raise ValueError('Unknown included mass source')
        mass+=model_mass(models/uri[len('model://'):]/'model.sdf',models)if(models/uri[len('model://'):]/'model.sdf').exists()else model_mass(models/uri[len('model://'):]/(uri[len('model://'):]+'.sdf'),models)
    return mass


def world_up_axis(q):
    q=q/np.linalg.norm(q,axis=1)[:,None];x,y,z,w=q.T
    return np.c_[2*(x*z+w*y),2*(y*z-w*x),1-2*(x*x+y*y)]


def audit(run,models):
    from pyulog import ULog
    analysis=run/'analysis';result=json.loads((analysis/'report.json').read_text());u=ULog(result['ulog']);offset=result['clocks']['ros_minus_hrt_s']
    model=ET.parse(models/'iris/iris.sdf').getroot().find('model');mass=model_mass(models/'iris/iris.sdf',models)
    motors=[x for x in model.findall('plugin')if x.get('filename')=='libgazebo_motor_model.so']
    motors.sort(key=lambda x:int(x.findtext('motorNumber')))
    k=np.array([float(m.findtext('motorConstant'))for m in motors]);drag=np.array([float(m.findtext('rotorDragCoefficient'))for m in motors])
    up=np.array([float(m.findtext('timeConstantUp'))for m in motors]);down=np.array([float(m.findtext('timeConstantDown'))for m in motors])
    channels=model.findall('.//control_channels/channel')[:4];scale=np.array([float(x.findtext('input_scaling'))for x in channels]);idle=np.array([float(x.findtext('zero_position_armed'))for x in channels])
    limit=np.array([float(x.findtext('maxRotVelocity'))for x in motors])
    outputs=next(x.data for x in u.data_list if x.name=='actuator_outputs');armed=next(x.data for x in u.data_list if x.name=='actuator_armed')
    times=outputs['timestamp']/1e6+offset;pwm=np.column_stack([outputs[f'output[{i}]']for i in range(4)])
    armed_state=armed['armed'][np.clip(np.searchsorted(armed['timestamp']/1e6+offset,times,side='right')-1,0,len(armed['timestamp'])-1)]
    command=np.clip((pwm-1000)/1000,0,1)*scale+idle;command[~armed_state]=0;command=np.minimum(command,limit)
    omega=np.zeros_like(command,dtype=float)
    for i in range(1,len(times)):
        tau=np.where(command[i]>omega[i-1],up,down);factor=np.exp(-(times[i]-times[i-1])/tau)
        omega[i]=factor*omega[i-1]+(1-factor)*command[i]
    with(run/'data/gazebo_truth.csv').open()as fp:truth=list(csv.DictReader(fp))
    gt=np.array([float(x['source_ros_s'])for x in truth]);velocity=np.array([[float(x['v_'+a])for a in'xyz']for x in truth]);quat=np.array([[float(x['q_'+a])for a in'xyzw']for x in truth])
    with(analysis/'aligned.csv').open()as fp:rows=list(csv.DictReader(fp))
    aligned_t=np.array([float(x['ros_s'])for x in rows])
    epoch=result['markers']['initial']['ros_s'];marker=result['markers']['virtual_contact']['ros_s'];end=min(result['windows']['c5_complete']['ros_end_s'],aligned_t[-1])
    q=np.arange(epoch,end,.01);v=sample(gt,velocity,q);axis=world_up_axis(sample(gt,quat,q));speed=sample(times,omega,q)
    parallel=np.sum(v*axis,axis=1);perp=v-parallel[:,None]*axis
    thrust=np.sum(k[None,:]*speed**2,axis=1)*np.clip(1-abs(parallel)/25,0,1)
    thrust_a=thrust[:,None]*axis/mass;drag_a=-np.sum(speed*drag[None,:],axis=1)[:,None]*perp/mass
    gravity=np.array([float(x)for x in ET.parse(models.parent/'worlds/empty.world').getroot().find('.//gravity').text.split()])
    predicted=thrust_a+drag_a+gravity;actual=np.gradient(v,q,axis=0,edge_order=2)
    internal=sample(aligned_t,np.array([[float(x['internal_a_'+a])for a in'xyz']for x in rows]),q)
    window=(q>=marker-.1)&(q<=marker)
    actual_mean=(sample(gt,velocity,[marker])[0]-sample(gt,velocity,[marker-.1])[0])/.1
    report=dict(method='SDF/link and source-based approximation using reconstructed motor speeds, zero ambient wind, common rotor axis and root linear velocity; not measured forces',
        mass_kg=mass,declared_gravity_world_mps2=gravity.tolist(),motor_constant=k.tolist(),rotor_drag_coefficient=drag.tolist(),motor_time_constant_up_s=up.tolist(),motor_time_constant_down_s=down.tolist(),
        last100ms=dict(internal_acceleration_mean_xyz=np.mean(internal[window],axis=0).tolist(),true_velocity_increment_acceleration_xyz=actual_mean.tolist(),
            model_thrust_acceleration_xyz=np.mean(thrust_a[window],axis=0).tolist(),model_drag_acceleration_xyz=np.mean(drag_a[window],axis=0).tolist(),
            model_net_acceleration_xyz=np.mean(predicted[window],axis=0).tolist(),reconstructed_motor_speed_mean_radps=np.mean(speed[window],axis=0).tolist()),
        full_c5_model_residual_rmse_xyz_mps2=np.sqrt(np.mean((predicted-actual)**2,axis=0)).tolist(),
        limits=['No rotor RPM or link-force measurement was recorded; reconstruction and common-axis approximations are explicitly separate from native kinematics.',
                'Values describe this Gazebo model only, not physical UAV thrust/drag capability.'])
    out=run/'dynamics_audit';out.mkdir(exist_ok=False);dump(out/'X_DYNAMICS_AUDIT.json',report)
    with(out/'force_balance.csv').open('w',newline='')as fp:
        writer=csv.writer(fp);writer.writerow(['ros_s','relative_c5_s']+[name+'_'+a for name in ['internal_a','truth_a_difference','model_thrust_a','model_drag_a','model_net_a']for a in'xyz'])
        writer.writerows(np.c_[q,q-epoch,internal,actual,thrust_a,drag_a,predicted])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,1,figsize=(12,9))
    for i,a in enumerate('xyz'):
        for label,value in [('PX4 internal target',internal),('independent true velocity difference',actual),('model net',predicted),('model drag component',drag_a)]:axes[i].plot(q-epoch,value[:,i],label=label)
        axes[i].axvline(3.67,color='red',ls=':');axes[i].set_ylabel(a+' acceleration m/s2');axes[i].set_xlabel('actual sim time from C5 epoch s');axes[i].legend(fontsize=7);axes[i].grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'model_force_balance.png',dpi=150);plt.close(fig);print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--models',type=Path,default=Path('/home/sx/PX4-Autopilot/Tools/sitl_gazebo/models'))
    a=p.parse_args();audit(a.run.resolve(),a.models.resolve())
