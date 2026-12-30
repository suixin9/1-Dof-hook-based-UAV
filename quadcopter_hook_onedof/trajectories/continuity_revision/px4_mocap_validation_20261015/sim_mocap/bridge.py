"""Gazebo -> simulated pose measurement -> MAVROS -> PX4 EKF2.

Only this measurement branch uses ground truth as an estimator input. It does
not publish estimated state, offboard setpoints, mode or arming commands.
Capture timestamps are retained across configured delivery latency.
"""
import argparse
from collections import deque
import csv
import json
import os
from pathlib import Path
import signal
import time
import numpy as np
from quadcopter_hook_onedof.sitl.guard import verify_sitl


def validate(config):
    for key in ['rate_hz','delay_s','position_std_m','attitude_std_deg','stale_timeout_s']:
        if not np.isfinite(config[key]):raise ValueError('Nonfinite '+key)
    if not 30<=config['rate_hz']<=100:raise ValueError('Measurement rate outside frozen test envelope')
    if not 0<=config['delay_s']<=.06:raise ValueError('Delivery delay outside frozen envelope')
    if min(config['position_std_m'],config['attitude_std_deg'])<0:raise ValueError('Negative noise')
    if config['delay_s']>=config['stale_timeout_s']:raise ValueError('Stale deadline shorter than intentional delay')
    if not np.isfinite(config['world_to_map_enu_translation_m']).all():raise ValueError('Invalid origin')


def simulate(position,quaternion_xyzw,config,rng):
    p=np.asarray(position)+config['world_to_map_enu_translation_m']
    p=p+rng.normal(0,config['position_std_m'],3)
    q=np.asarray(quaternion_xyzw,dtype=float);q=q/np.linalg.norm(q)
    rv=rng.normal(0,np.deg2rad(config['attitude_std_deg']),3)
    angle=np.linalg.norm(rv)
    dq=np.r_[rv*(np.sin(angle/2)/angle if angle else .5),np.cos(angle/2)]
    v,w=q[:3],q[3];u,z=dq[:3],dq[3]
    q=np.r_[w*u+z*v+np.cross(v,u),w*z-v@u]
    return p,q/np.linalg.norm(q)


def next_capture_ns(source_ns,rate_hz):
    period_ns=int(round(1e9/rate_hz))
    return (int(source_ns)//period_ns+1)*period_ns


def main():
    import rospy
    from gazebo_msgs.srv import GetModelState
    from geometry_msgs.msg import PoseWithCovarianceStamped
    parser=argparse.ArgumentParser();parser.add_argument('--sitl-manifest',type=Path,required=True)
    parser.add_argument('--config',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();cfg=json.loads(args.config.read_text());validate(cfg)
    manifest=json.loads(args.sitl_manifest.read_text());verify_sitl(args.sitl_manifest,manifest['fcu_url'],os.environ.get('ROS_MASTER_URI',''))
    args.output.mkdir(parents=True,exist_ok=False)
    rospy.init_node('simulated_mocap_pose_bridge',anonymous=True,disable_signals=True)
    stop=[False]
    for sig in [signal.SIGINT,signal.SIGTERM]:signal.signal(sig,lambda *_:stop.__setitem__(0,True))
    rospy.wait_for_service('/gazebo/get_model_state',timeout=20)
    query=rospy.ServiceProxy('/gazebo/get_model_state',GetModelState,persistent=True)
    pub=rospy.Publisher('/mavros/vision_pose/pose_cov',PoseWithCovarianceStamped,queue_size=100)
    diagnostic=rospy.Publisher('/sim_mocap/measurement',PoseWithCovarianceStamped,queue_size=100)
    rng=np.random.default_rng(cfg['seed']);pending=deque();captures=0;published=0;last_source=None
    columns=['source_ros_s','request_ros_s','response_ros_s','publish_ros_s','capture_monotonic_s','publish_monotonic_s','delivery_age_s']
    columns += [kind+'_'+axis for kind in ['truth_p','measured_p']for axis in'xyz']
    columns += [kind+'_'+axis for kind in ['truth_q','measured_q']for axis in'xyzw']
    errors=[];max_age=0.;start=time.monotonic();last_publish=None
    def heartbeat():
        value=dict(pid=os.getpid(),monotonic_s=time.monotonic(),last_publish_monotonic_s=last_publish,published=published,captures=captures,
                   max_delivery_age_s=max_age,config=cfg,manifest=str(args.sitl_manifest.resolve()),errors=errors,
                   interface='/mavros/vision_pose/pose_cov',source='independent GetModelState(iris,world) pose; body FLU -> map ENU')
        temp=args.output/'heartbeat.tmp';temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(args.output/'heartbeat.json')
    try:
        with(args.output/'measurements.csv').open('w',newline='')as fp:
            writer=csv.writer(fp);writer.writerow(columns)
            next_capture=0;next_beat=time.monotonic()
            while not stop[0]and not rospy.is_shutdown():
                now=rospy.Time.now().to_sec()
                if rospy.Time.now().to_nsec()>=next_capture:
                    request=now;wall=time.monotonic();truth=query(model_name='iris',relative_entity_name='world');response=rospy.Time.now().to_sec()
                    if not truth.success:raise RuntimeError(truth.status_message)
                    source=truth.header.stamp.to_sec()
                    if last_source is not None and source<last_source:raise RuntimeError('Simulation clock reversed')
                    if source!=last_source and source>0:
                        p,q=truth.pose.position,truth.pose.orientation
                        raw_p=np.array([p.x,p.y,p.z]);raw_q=np.array([q.x,q.y,q.z,q.w])
                        measured_p,measured_q=simulate(raw_p,raw_q,cfg,rng)
                        msg=PoseWithCovarianceStamped();msg.header.stamp=truth.header.stamp;msg.header.frame_id='map'
                        msg.pose.pose.position.x,msg.pose.pose.position.y,msg.pose.pose.position.z=measured_p
                        msg.pose.pose.orientation.x,msg.pose.pose.orientation.y,msg.pose.pose.orientation.z,msg.pose.pose.orientation.w=measured_q
                        covariance=np.zeros((6,6));covariance[:3,:3]=np.eye(3)*cfg['pose_cov_position_std_m']**2
                        covariance[3:,3:]=np.eye(3)*np.deg2rad(cfg['pose_cov_attitude_std_deg'])**2
                        msg.pose.covariance=covariance.ravel().tolist()
                        pending.append((source+cfg['delay_s'],msg,[source,request,response,wall,raw_p,raw_q,measured_p,measured_q]))
                        captures+=1;last_source=source
                    # Fixed sim-time sampling lattice; missed slots are not fabricated.
                    next_capture=next_capture_ns(truth.header.stamp.to_nsec(),cfg['rate_hz'])
                now=rospy.Time.now().to_sec()
                while pending and pending[0][0]<=now+1e-9:
                    _,msg,raw=pending.popleft();source,request,response,wall,raw_p,raw_q,mp,mq=raw
                    age=now-source
                    if age>cfg['stale_timeout_s']:raise RuntimeError('Synthetic measurement delivery deadline missed')
                    pub.publish(msg);diagnostic.publish(msg);published+=1;last_publish=time.monotonic();max_age=max(max_age,age)
                    writer.writerow([source,request,response,now,wall,last_publish,age,*raw_p,*mp,*raw_q,*mq]);fp.flush()
                if time.monotonic()>=next_beat:heartbeat();next_beat=time.monotonic()+.1
                time.sleep(.001)
    except Exception as exc:
        errors.append(str(exc));raise
    finally:
        heartbeat();(args.output/'status.json').write_text(json.dumps(dict(captures=captures,published=published,errors=errors,duration_wall_s=time.monotonic()-start,max_delivery_age_s=max_age),indent=2)+'\n')
        rospy.signal_shutdown('Simulated mocap bridge exit')


if __name__=='__main__':main()
