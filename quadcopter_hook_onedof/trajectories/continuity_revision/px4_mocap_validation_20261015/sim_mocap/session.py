"""Unarmed external-pose gate followed by at most one guarded local SITL flight.

Runs the unchanged control algorithm in a copied player; watchdog loss causes
SIGINT so its existing guarded LAND path runs. Never writes flight state.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time
import numpy as np
from quadcopter_hook_onedof.sitl.guard import verify_sitl
from quadcopter_hook_onedof.sitl.reference import DEFAULT_CSV
from quadcopter_hook_onedof.sitl.estimator_validation_analysis import gazebo_quaternion_to_ned
from quadcopter_hook_onedof.sitl.xy_tracking_analysis import quaternion_observables
from .runtime import fusion,heartbeat,topic,scalar,vector


def main():
    import rospy
    from mavros_msgs.msg import State,TimesyncStatus
    from gazebo_msgs.srv import GetModelState
    parser=argparse.ArgumentParser();parser.add_argument('--sitl-manifest',type=Path,required=True)
    parser.add_argument('--measurement-config',type=Path,required=True);parser.add_argument('--player-config',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--interface-only',action='store_true')
    a=parser.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    manifest=json.loads(a.sitl_manifest.read_text());verify_sitl(a.sitl_manifest,manifest['fcu_url'],manifest['ros_master_uri'])
    env=os.environ.copy();env.update(ROS_MASTER_URI=manifest['ros_master_uri'],ROS_IP='127.0.0.1',ROS_LOG_DIR=str(a.output.resolve()/'ros_logs'))
    os.environ.update(ROS_MASTER_URI=manifest['ros_master_uri'],ROS_IP='127.0.0.1',ROS_LOG_DIR=env['ROS_LOG_DIR'])
    rospy.init_node('sim_mocap_trial_guard',anonymous=True,disable_signals=True);state=[None];stop=[False];sync=[]
    rospy.Subscriber('/mavros/state',State,lambda m:state.__setitem__(0,m),queue_size=1)
    rospy.Subscriber('/mavros/timesync_status',TimesyncStatus,lambda m:sync.append(dict(monotonic_s=time.monotonic(),ros_s=rospy.Time.now().to_sec(),estimated_s=m.estimated_offset_ns/1e9,observed_s=m.observed_offset_ns/1e9,rtt_ms=m.round_trip_time_ms)),queue_size=100)
    for sig in [signal.SIGINT,signal.SIGTERM]:signal.signal(sig,lambda *_:stop.__setitem__(0,True))
    rospy.wait_for_service('/gazebo/get_model_state',timeout=20);truth_query=rospy.ServiceProxy('/gazebo/get_model_state',GetModelState,persistent=True)
    config=json.loads(a.measurement_config.read_text());player_cfg=json.loads(a.player_config.read_text())
    if player_cfg['acceleration_feedforward']!='horizontal'or player_cfg['estimator_observation_hover_s']!=30:raise RuntimeError('Frozen flight protocol mismatch')
    snap=a.output/'implementation_at_run';snap.mkdir()
    for path in Path(__file__).parent.glob('*.py'):shutil.copy2(path,snap/path.name)
    for src,name in [(a.player_config,'player_config.json'),(a.measurement_config,'measurement_config.json'),(DEFAULT_CSV,'reference.csv')]:shutil.copy2(src,snap/name)
    (snap/'source_sha256.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest()for p in snap.iterdir()},indent=2)+'\n')
    children=[];streams=[];player=None;monitor=[];session_error=None
    def start(name,command):
        fp=(a.output/(name+'.log')).open('w');streams.append(fp)
        process=subprocess.Popen(command,env=env,stdout=fp,stderr=subprocess.STDOUT,start_new_session=True);children.append(process);return process
    def interrupt_player():
        if player is not None and player.poll()is None:
            os.killpg(player.pid,signal.SIGINT)
            try:player.wait(timeout=35)
            except subprocess.TimeoutExpired:pass
    topics=['/clock','/mavros/state','/mavros/extended_state','/mavros/estimator_status','/mavros/local_position/pose','/mavros/local_position/velocity_local','/mavros/local_position/odom',
            '/mavros/setpoint_raw/local','/mavros/setpoint_raw/target_local','/mavros/setpoint_raw/target_attitude','/mavros/target_actuator_control','/mavros/timesync_status',
            '/mavros/vision_pose/pose_cov','/sim_mocap/measurement','/gazebo/model_states','/hook_tip/reference','/hook_tip/trajectory_time','/hook_tip/event',
            '/hook_tip_diagnostics/gazebo_pose','/hook_tip_diagnostics/gazebo_velocity','/mavros/imu/data','/mavros/imu/data_raw','/mavros/imu/mag',
            '/mavros/global_position/raw/fix','/mavros/global_position/raw/gps_vel']
    try:
        bag=start('rosbag',['/opt/ros/noetic/bin/rosbag','record','--buffsize=512','-O',str((a.output/'flight.bag').resolve()),*topics])
        collector=start('truth_recorder',['/usr/bin/python3','-m','quadcopter_hook_onedof.sitl.record_gazebo_truth','--sitl-manifest',str(a.sitl_manifest),'--output',str(a.output),'--rate','100'])
        # PX4 v1.12 clock sync requires 500 good samples at its 10Hz link rate.
        # Await both cold-boot time and a stable observed/filtered offset; never
        # substitute receipt stamps for old captures in a delayed measurement.
        sync_deadline=time.monotonic()+120
        while True:
            if stop[0]or( state[0]is not None and state[0].armed):raise RuntimeError('Unsafe/interrupted unarmed clock validation')
            recent=[x for x in sync if x['monotonic_s']>time.monotonic()-2]
            stable=len(recent)>=15 and max(abs(x['estimated_s'])for x in recent)<5 and max(abs(x['estimated_s']-x['observed_s'])for x in recent)<.005 and max(x['estimated_s']for x in recent)-min(x['estimated_s']for x in recent)<.002
            try:attitude_clock=scalar(topic(manifest,'vehicle_attitude'),'timestamp')/1e6
            except (RuntimeError,subprocess.SubprocessError):attitude_clock=0.
            if stable and attitude_clock>=65:break
            if time.monotonic()>sync_deadline:raise RuntimeError('Clock synchronization did not converge; no bridge/flight')
            time.sleep(.5)
        (a.output/'timesync_preflight.json').write_text(json.dumps(dict(minimum_px4_clock_s=65,px4_clock_s=attitude_clock,observations=sync),indent=2)+'\n')
        bridge=start('bridge',['/usr/bin/python3','-m','sim_mocap.bridge','--sitl-manifest',str(a.sitl_manifest),'--config',str(a.measurement_config),'--output',str(a.output/'bridge')])
        deadline=time.monotonic()+45;stable=None;observations=[]
        while True:
            if any(p.poll()is not None for p in [bag,collector,bridge]):raise RuntimeError('Preflight diagnostic process exited')
            if stop[0]:raise RuntimeError('Unarmed validation interrupted')
            if state[0]is not None and state[0].armed:raise RuntimeError('Pre-existing armed vehicle; refuse')
            try:
                heartbeat(a.output/'bridge/heartbeat.json')
                observed=fusion(manifest)
                position=topic(manifest,'vehicle_local_position');attitude=topic(manifest,'vehicle_attitude')
                truth=truth_query(model_name='iris',relative_entity_name='world')
                p,q=truth.pose.position,truth.pose.orientation
                target=np.array([p.x,p.y,p.z])+config['world_to_map_enu_translation_m']
                actual=np.array([scalar(position,'y'),scalar(position,'x'),-scalar(position,'z')])
                raw_vision=observed['vision_text'];received=np.array([scalar(raw_vision,'y'),scalar(raw_vision,'x'),-scalar(raw_vision,'z')])
                true_angles,_=quaternion_observables(gazebo_quaternion_to_ned(np.array([[q.x,q.y,q.z,q.w]])))
                estimate_angles,_=quaternion_observables(np.array([vector(attitude,'q')]))
                yaw_error=float((estimate_angles[0,2]-true_angles[0,2]+180)%360-180)
                observed.update(ros_s=rospy.Time.now().to_sec(),armed=state[0].armed if state[0]else None,
                                estimated_position_error=(actual-target).tolist(),received_position_error=(received-target).tolist(),yaw_error_deg=yaw_error)
                good=observed['valid']and observed['armed']is False and np.linalg.norm(actual-target)<.05 and np.linalg.norm(received-target)<.03 and abs(yaw_error)<2
            except Exception as exc:observed=dict(monotonic_s=time.monotonic(),error=str(exc));good=False
            observations.append(observed)
            if good:
                if stable is None:stable=time.monotonic()
            else:stable=None
            if stable is not None and time.monotonic()-stable>=5 and(a.output/'diagnostic_ready.json').exists():break
            if time.monotonic()>deadline:
                (a.output/'preflight_failed.json').write_text(json.dumps(observations,indent=2)+'\n');raise RuntimeError('External pose unarmed fusion gate timeout')
            time.sleep(.5)
        report=dict(passed=True,unarmed_only=True,stable_s=time.monotonic()-stable,process_identity=manifest['processes'],observations=observations,
                    interface_only=a.interface_only,config=config,control_path='Gazebo -> synthetic pose -> MAVROS -> vehicle_visual_odometry -> EKF2 -> PX4 controller; evaluator truth is separate')
        (a.output/'preflight_validation.json').write_text(json.dumps(report,indent=2)+'\n')
        print('Unarmed external pose position/height/yaw fusion verified',flush=True)
        if a.interface_only:return
        verify_sitl(a.sitl_manifest,manifest['fcu_url'],manifest['ros_master_uri'])
        player=start('player',['/usr/bin/python3','-m','sim_mocap.player','--mode','sitl','--sitl-manifest',str(a.sitl_manifest),'--fcu-url',manifest['fcu_url'],
                               '--config',str(a.player_config),'--rate','100','--output',str(a.output)])
        next_check=0.;failed=0
        while player.poll()is None:
            if stop[0]or any(p.poll()is not None for p in [bag,collector,bridge]):raise RuntimeError('Trial interrupted or measurement/recorder process lost')
            heartbeat(a.output/'bridge/heartbeat.json')
            if time.monotonic()>=next_check:
                try:
                    data=fusion(manifest);monitor.append(data);failed=0 if data['valid']else failed+1
                except Exception as exc:monitor.append(dict(error=str(exc),monotonic_s=time.monotonic()));failed+=1
                if failed>=2:raise RuntimeError('External fusion health lost twice')
                next_check=time.monotonic()+1
            time.sleep(.05)
        (a.output/'fusion_monitor.json').write_text(json.dumps(monitor,indent=2)+'\n')
        if player.returncode:raise RuntimeError('Flight player aborted; inspect preserved status')
    except Exception as exc:
        session_error=str(exc);raise
    finally:
        interrupt_player()
        for process in reversed(children):
            if process is player:continue
            if process.poll()is None:os.killpg(process.pid,signal.SIGINT)
            try:process.wait(timeout=10)
            except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGTERM)
        for fp in streams:fp.close()
        if not(a.output/'fusion_monitor.json').exists():(a.output/'fusion_monitor.json').write_text(json.dumps(monitor,indent=2)+'\n')
        (a.output/'session_status.json').write_text(json.dumps(dict(error=session_error,interface_only=a.interface_only,player_exit_code=player.returncode if player else None),indent=2)+'\n')
        rospy.signal_shutdown('Trial session finished')


if __name__=='__main__':main()
