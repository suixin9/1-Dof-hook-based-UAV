"""ROS Noetic player: dry-run default, explicit verified local SITL only.

Run as module from the repository. No hardware
mode exists. Optional horizontal acceleration FF is an explicit SITL diagnostic
configuration; default remains P+V. Offboard/arming proxies are created after the
local PX4/Gazebo/MAVROS process and UDP identities have been verified.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import signal
import time

import numpy as np

from quadcopter_hook_onedof.sitl.reference import PrecontactReference,Segment,DEFAULT_CSV,DEFAULT_CONFIG,OUTPUT
from quadcopter_hook_onedof.sitl.guard import SafetyError,health_error,verify_sitl
from quadcopter_hook_onedof.sitl.initialization import InitialSteadyGate
from quadcopter_hook_onedof.sitl.setpoint_policy import position_target_policy,validate_feedforward


def run(args):
    import rospy
    from geometry_msgs.msg import PoseStamped,TwistStamped
    from mavros_msgs.msg import PositionTarget,State,EstimatorStatus,ExtendedState
    from std_msgs.msg import String,Float64

    cfg=json.loads(args.config.read_text());ref=PrecontactReference(args.csv,cfg)
    ff=cfg.get('acceleration_feedforward','none');validate_feedforward(ff)
    gate=InitialSteadyGate(cfg['health']['position_start_tolerance_m'],
        cfg['health']['velocity_start_tolerance_mps'],cfg['health'].get('initial_steady_duration_s',0),
        min(cfg['health']['pose_timeout_s'],cfg['health']['velocity_timeout_s']))
    settle_timeout=cfg['health'].get('initial_settle_timeout_s',8)
    if not np.isfinite(settle_timeout)or settle_timeout<=gate.hold_s:raise ValueError('Invalid initial settling timeout')
    observation_s=cfg.get('estimator_observation_hover_s',0.)
    if not np.isfinite(observation_s)or observation_s<0:raise ValueError('Invalid observation hover duration')
    ref.validation['acceleration_feedforward']=ff!='none'
    ref.validation['acceleration_feedforward_axes']='xy' if ff=='horizontal' else 'none'
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'reference_validation.json').write_text(json.dumps(ref.validation,indent=2)+'\n')
    if args.validate_only:return
    if args.mode=='sitl':
        if args.sitl_manifest is None:raise SafetyError('Explicit SITL launch manifest required')
        identity=verify_sitl(args.sitl_manifest,args.fcu_url,os.environ.get('ROS_MASTER_URI',''))
        from mavros_msgs.srv import SetMode,CommandBool
    rospy.init_node('hook_tip_precontact_player',anonymous=True,disable_signals=True)
    if args.mode=='sitl'and rospy.get_param('/mavros/fcu_url')!=args.fcu_url:raise SafetyError('MAVROS ROS parameter endpoint mismatch')
    # Dry-run never advertises any MAVROS setpoint or creates any FCU service.
    pub=rospy.Publisher('/hook_tip/reference',PositionTarget,queue_size=10)
    clock_pub=rospy.Publisher('/hook_tip/trajectory_time',Float64,queue_size=10)
    event_pub=rospy.Publisher('/hook_tip/event',String,queue_size=10,latch=True)
    snapshot={};stop=[False];armed_by_us=[False]
    def received(key,msg):snapshot.update({key:msg,key+'_received':time.monotonic()})
    def pose_cb(msg):
        p=msg.pose.position;q=msg.pose.orientation
        snapshot.update(pose=msg,pose_received=time.monotonic(),position=np.array([p.x,p.y,p.z]),quaternion=np.array([q.x,q.y,q.z,q.w]))
    def vel_cb(msg):
        v=msg.twist.linear;snapshot.update(velocity=msg,velocity_received=time.monotonic(),linear_velocity=np.array([v.x,v.y,v.z]))
    rospy.Subscriber('/mavros/state',State,lambda m:received('state',m),queue_size=1)
    rospy.Subscriber('/mavros/local_position/pose',PoseStamped,pose_cb,queue_size=1)
    rospy.Subscriber('/mavros/local_position/velocity_local',TwistStamped,vel_cb,queue_size=1)
    rospy.Subscriber('/mavros/estimator_status',EstimatorStatus,lambda m:received('estimator',m),queue_size=1)
    rospy.Subscriber('/mavros/extended_state',ExtendedState,lambda m:received('extended',m),queue_size=1)
    raw_pub=None;mode_service=None;arm_service=None
    if args.mode=='sitl':
        raw_pub=rospy.Publisher('/mavros/setpoint_raw/local',PositionTarget,queue_size=1)
        rospy.wait_for_service('/mavros/set_mode',timeout=10);rospy.wait_for_service('/mavros/cmd/arming',timeout=10)
        mode_service=rospy.ServiceProxy('/mavros/set_mode',SetMode)
        arm_service=rospy.ServiceProxy('/mavros/cmd/arming',CommandBool)
    def interrupt(signum,frame):stop[0]=True
    signal.signal(signal.SIGINT,interrupt);signal.signal(signal.SIGTERM,interrupt)
    interval=1./args.rate;last_publish=[None];start_wall=time.monotonic();last_ros=[None]
    fields=['ros_stamp','monotonic_stamp','trajectory_time','phase','mode','armed','publish_interval_s',
            'pose_stamp','velocity_stamp','type_mask']+[kind+'_'+axis for kind in('ref_p','ref_v','ref_a','actual_p','actual_v')for axis in'xyz']
    fp=(args.output/'playback.csv').open('w',newline='');writer=csv.DictWriter(fp,fieldnames=fields);writer.writeheader()
    status=dict(mode=args.mode,rate_hz=args.rate,actual_flight=False,completed=False,abort_reason=None,
                reference=ref.validation,virtual_contact_kind='planned virtual marker, not actual contact')
    if args.mode=='sitl':status['sitl_identity']=identity

    def publish(r,traj_time,phase,check=False):
        now=time.monotonic();stamp=rospy.Time.now()
        if last_ros[0]is not None and stamp.to_sec()<last_ros[0]:raise SafetyError('ROS clock moved backwards')
        last_ros[0]=stamp.to_sec()
        gap=0 if last_publish[0]is None else now-last_publish[0]
        if check and gap>cfg['health']['publish_gap_timeout_s']:raise SafetyError('Communication/publication deadline missed')
        if check:
            err=health_error(snapshot,now,cfg,True)
            if err:raise SafetyError(err)
            lim=cfg['simulation_limits']
            if np.linalg.norm(r['velocity'])>lim['speed_mps']+1e-8 or np.linalg.norm(r['acceleration'])>lim['acceleration_mps2']+1e-8:
                raise SafetyError('Live reference speed/acceleration limit exceeded')
            if np.any(r['position']<np.asarray(lim['xyz_min_m']))or np.any(r['position']>np.asarray(lim['xyz_max_m'])):
                raise SafetyError('Live reference outside experiment space')
            for key in('pose','velocity'):
                age=stamp.to_sec()-snapshot[key].header.stamp.to_sec()
                if not -0.05<=age<=cfg['health'][key+'_timeout_s']:raise SafetyError(key+' source timestamp stale')
            if np.linalg.norm(snapshot['position']-r['position'])>cfg['health']['tracking_error_abort_m']:raise SafetyError('Tracking error limit exceeded')
        if stop[0]or rospy.is_shutdown():raise SafetyError('Interrupted')
        msg=PositionTarget();msg.header.stamp=stamp;msg.header.frame_id='map'
        msg.coordinate_frame=PositionTarget.FRAME_LOCAL_NED
        msg.type_mask,feedforward=position_target_policy(ff,traj_time,r['acceleration'])
        msg.acceleration_or_force.x,msg.acceleration_or_force.y,msg.acceleration_or_force.z=feedforward
        msg.position.x,msg.position.y,msg.position.z=r['position']
        msg.velocity.x,msg.velocity.y,msg.velocity.z=r['velocity'];msg.yaw=r['yaw']
        pub.publish(msg);clock_pub.publish(Float64(traj_time))
        if raw_pub is not None:raw_pub.publish(msg)
        event_pub.publish(String(json.dumps(dict(phase=phase,trajectory_time=traj_time,virtual_contact_time=ref.marker_time))))
        state=snapshot.get('state');row=dict(ros_stamp=stamp.to_sec(),monotonic_stamp=now,trajectory_time=traj_time,
            phase=phase,mode=state.mode if state else'unknown',armed=state.armed if state else False,publish_interval_s=gap,type_mask=msg.type_mask,
            pose_stamp=snapshot['pose'].header.stamp.to_sec()if'pose'in snapshot else'',
            velocity_stamp=snapshot['velocity'].header.stamp.to_sec()if'velocity'in snapshot else'')
        for kind,array in [('ref_p',r['position']),('ref_v',r['velocity']),('ref_a',r['acceleration']),
                           ('actual_p',snapshot.get('position',[np.nan]*3)),('actual_v',snapshot.get('linear_velocity',[np.nan]*3))]:
            for axis,value in zip('xyz',array):row[kind+'_'+axis]=value
        writer.writerow(row);last_publish[0]=now

    def wait_tick(deadline):
        wait=deadline-time.monotonic()
        if wait>0:time.sleep(min(wait,interval))

    try:
        if args.mode=='sitl':
            deadline=time.monotonic()+cfg['health']['setup_timeout_s']
            while health_error(snapshot,time.monotonic(),cfg):
                if time.monotonic()>deadline:raise SafetyError('Preflight health timeout: '+str(health_error(snapshot,time.monotonic(),cfg)))
                if stop[0]:raise SafetyError('Interrupted during health wait')
                time.sleep(.05)
            if snapshot['state'].armed:raise SafetyError('Refuse pre-existing armed vehicle')
            p0=snapshot['position'].copy();initial=ref.evaluate(0)
            if np.linalg.norm((p0-initial['position'])[:2])>.15:raise SafetyError('SITL spawn XY differs from configured trajectory origin')
            hold=dict(position=p0,velocity=np.zeros(3),acceleration=np.zeros(3),yaw=ref.yaw)
            until=time.monotonic()+2.0
            while time.monotonic()<until:
                err=health_error(snapshot,time.monotonic(),cfg)
                if err:raise SafetyError(err)
                publish(hold,-1,'prestream');time.sleep(interval)
            verify_sitl(args.sitl_manifest,args.fcu_url,os.environ['ROS_MASTER_URI'])
            if not mode_service(custom_mode='OFFBOARD').mode_sent:raise SafetyError('OFFBOARD request rejected')
            until=time.monotonic()+5
            while snapshot['state'].mode!='OFFBOARD':
                if time.monotonic()>until:raise SafetyError('OFFBOARD was not confirmed')
                publish(hold,-1,'mode_wait');time.sleep(interval)
            if not arm_service(value=True).success:raise SafetyError('Arming rejected; health gates remain enabled')
            armed_by_us[0]=True
            until=time.monotonic()+5
            while not snapshot['state'].armed:
                if time.monotonic()>until:raise SafetyError('Arming not confirmed')
                publish(hold,-1,'arm_wait');time.sleep(interval)
            status['actual_flight']=True
            setup=Segment.hermite(p0,np.zeros(3),np.zeros(3),initial['position'],np.zeros(3),np.zeros(3),cfg['setup_duration_s'],np.zeros(3),np.zeros(3))
            origin=time.monotonic()
            while time.monotonic()-origin<setup.duration:
                elapsed=time.monotonic()-origin;p,v,a,j=setup.evaluate(elapsed)
                publish(dict(position=p,velocity=v,acceleration=a,yaw=ref.yaw),-1,'setup_takeoff',True);wait_tick(time.monotonic()+interval)
            if observation_s>0:
                observation_start=time.monotonic();observation_ros=rospy.Time.now().to_sec();count=0
                while time.monotonic()-observation_start<observation_s:
                    if time.monotonic()-start_wall>cfg['health']['execution_timeout_s']:raise SafetyError('Observation execution timeout')
                    publish(initial,-1,'estimator_observation_hover',True);count+=1
                    wait_tick(observation_start+count*interval)
                status['estimator_observation_hover']=dict(requested_s=observation_s,
                    duration_wall_s=time.monotonic()-observation_start,ros_start_s=observation_ros,
                    ros_end_s=rospy.Time.now().to_sec(),samples=count,
                    note='Original C5 start; PX4 EKF uses synthetic external pose. Independent evaluator truth is not directly consumed by the player.')
            settle_started=time.monotonic();until=settle_started+settle_timeout
            while True:
                if time.monotonic()>until:raise SafetyError('Initial reference tracking did not settle')
                publish(initial,-1,'initial_settle',True)
                ready=gate.update(time.monotonic(),snapshot['position']-initial['position'],
                    snapshot['linear_velocity']-initial['velocity'],snapshot['pose'].header.stamp.to_sec(),
                    snapshot['velocity'].header.stamp.to_sec())
                if ready:break
                time.sleep(interval)
            status['initial_steady_confirmation']=dict(wait_s=time.monotonic()-settle_started,
                sustained_s=time.monotonic()-gate.since,fresh_samples=gate.samples,
                position_error_enu=(snapshot['position']-initial['position']).tolist(),
                velocity_error_enu=(snapshot['linear_velocity']-initial['velocity']).tolist(),
                pose_stamp=snapshot['pose'].header.stamp.to_sec(),velocity_stamp=snapshot['velocity'].header.stamp.to_sec(),
                position_tolerance_m=gate.position_tolerance,velocity_tolerance_mps=gate.velocity_tolerance,
                required_duration_s=gate.hold_s)
        epoch=time.monotonic();epoch_ros=rospy.Time.now().to_sec();status['trajectory_epoch_ros']=epoch_ros
        total=ref.duration+cfg['terminal_hold_s'];count=0
        while True:
            elapsed=time.monotonic()-epoch
            if elapsed>total:break
            if time.monotonic()-start_wall>cfg['health']['execution_timeout_s']:raise SafetyError('Trajectory execution timeout')
            r=ref.evaluate(elapsed);publish(r,elapsed,r['phase'],args.mode=='sitl');count+=1
            wait_tick(epoch+count*interval)
        publish(ref.evaluate(ref.duration),total,'complete',args.mode=='sitl')
        status['completed']=True;status['execution_time_error_s']=time.monotonic()-epoch-total
        if args.mode=='sitl':
            verify_sitl(args.sitl_manifest,args.fcu_url,os.environ['ROS_MASTER_URI'])
            if not mode_service(custom_mode='AUTO.LAND').mode_sent:raise SafetyError('Normal landing request rejected')
            # Maintain the final continuous zero-velocity endpoint while waiting
            # for AUTO.LAND acknowledgement; never disarm in the air.
            until=time.monotonic()+4
            while snapshot['state'].mode=='OFFBOARD'and time.monotonic()<until:
                publish(ref.evaluate(ref.duration),total,'landing_handoff',True);time.sleep(interval)
            if snapshot['state'].mode=='OFFBOARD':raise SafetyError('Landing handoff unconfirmed')
            until=time.monotonic()+25
            while snapshot['state'].armed and time.monotonic()<until:time.sleep(.1)
            status['landing_mode']=snapshot['state'].mode;status['armed_at_exit']=snapshot['state'].armed
    except Exception as exc:
        status['abort_reason']=str(exc);status['completed']=False
        # Only a verified still-local instance armed by this player may receive
        # an abort LAND request. Do not synthesize stale-pose or zero-velocity
        # setpoints while airborne; loss of communication invokes PX4 failsafe.
        if args.mode=='sitl'and armed_by_us[0]and snapshot.get('state')and snapshot['state'].connected:
            try:
                verify_sitl(args.sitl_manifest,args.fcu_url,os.environ['ROS_MASTER_URI'])
                status['abort_land_requested']=bool(mode_service(custom_mode='AUTO.LAND').mode_sent)
                if status['abort_land_requested']:
                    until=time.monotonic()+25
                    while snapshot['state'].armed and time.monotonic()<until:time.sleep(.1)
                    status['landing_mode']=snapshot['state'].mode;status['armed_at_exit']=snapshot['state'].armed
            except Exception as landing_error:status['abort_land_error']=str(landing_error)
        raise
    finally:
        fp.close();(args.output/'execution_status.json').write_text(json.dumps(status,indent=2)+'\n')
        rospy.signal_shutdown('player exit')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=('dry-run','sitl'),default='dry-run')
    parser.add_argument('--csv',type=Path,default=DEFAULT_CSV);parser.add_argument('--config',type=Path,default=DEFAULT_CONFIG)
    parser.add_argument('--rate',type=int,choices=(50,100),default=100);parser.add_argument('--output',type=Path,default=OUTPUT/'ros_dry_run')
    parser.add_argument('--sitl-manifest',type=Path);parser.add_argument('--fcu-url',default='udp://:14540@127.0.0.1:14580')
    parser.add_argument('--validate-only',action='store_true');run(parser.parse_args())


if __name__=='__main__':main()
