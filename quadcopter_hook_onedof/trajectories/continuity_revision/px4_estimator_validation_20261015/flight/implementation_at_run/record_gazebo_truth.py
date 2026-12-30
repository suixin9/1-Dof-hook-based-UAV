"""Read-only Gazebo service recorder, gated to the verified local SITL instance.

Publishes diagnostic PoseStamped/TwistStamped only. It cannot request FCU modes/arming and its
truth stream is never consumed by the player. CSV retains server source stamp,
client send/receive ROS/monotonic clocks and latest /clock receipt metadata.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import signal
import time

from .guard import verify_sitl


def main():
    import rospy
    from gazebo_msgs.srv import GetModelState
    from geometry_msgs.msg import PoseStamped,TwistStamped
    from rosgraph_msgs.msg import Clock
    from mavros_msgs.msg import State
    p=argparse.ArgumentParser();p.add_argument('--sitl-manifest',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--rate',type=int,default=100)
    a=p.parse_args();m=json.loads(a.sitl_manifest.read_text())
    verify_sitl(a.sitl_manifest,m['fcu_url'],os.environ.get('ROS_MASTER_URI',''))
    a.output.mkdir(parents=True,exist_ok=True)
    path=a.output/'gazebo_truth.csv'
    if path.exists():raise RuntimeError('Refuse to overwrite diagnostic data')
    rospy.init_node('hook_tip_passive_truth_recorder',anonymous=True,disable_signals=True)
    stop=[False];latest_clock=[None,None];state=[None]
    signal.signal(signal.SIGINT,lambda *_:stop.__setitem__(0,True));signal.signal(signal.SIGTERM,lambda *_:stop.__setitem__(0,True))
    rospy.Subscriber('/clock',Clock,lambda x:latest_clock.__setitem__(slice(None),[x.clock.to_sec(),time.monotonic()]),queue_size=1)
    rospy.Subscriber('/mavros/state',State,lambda x:state.__setitem__(0,x),queue_size=1)
    pose_pub=rospy.Publisher('/hook_tip_diagnostics/gazebo_pose',PoseStamped,queue_size=100)
    twist_pub=rospy.Publisher('/hook_tip_diagnostics/gazebo_velocity',TwistStamped,queue_size=100)
    rospy.wait_for_service('/gazebo/get_model_state',timeout=20)
    service=rospy.ServiceProxy('/gazebo/get_model_state',GetModelState,persistent=True)
    fields=['request_ros_s','source_ros_s','response_ros_s','request_monotonic_s','response_monotonic_s',
        'latest_clock_s','clock_received_monotonic_s','server_seq','mode','armed']+[k+'_'+axis for k in('p','v','q','omega')for axis in('xyzw'if k=='q'else'xyz')]
    samples=0;errors=[];latency=[];stamp_outside=0;origin=time.monotonic()
    try:
        with path.open('w',newline='')as fp:
            w=csv.writer(fp);w.writerow(fields)
            while not stop[0]and not rospy.is_shutdown():
                begin=time.monotonic();rs=rospy.Time.now().to_sec()
                answer=service(model_name='iris',relative_entity_name='world')
                finish=time.monotonic();re=rospy.Time.now().to_sec();stamp=answer.header.stamp.to_sec()
                if not answer.success:raise RuntimeError(answer.status_message)
                if not rs-.012<=stamp<=re+.012:stamp_outside+=1
                xyz=answer.pose.position;v=answer.twist.linear;q=answer.pose.orientation;omega=answer.twist.angular;s=state[0]
                w.writerow([rs,stamp,re,begin,finish,*latest_clock,answer.header.seq,s.mode if s else'unknown',s.armed if s else False,
                    xyz.x,xyz.y,xyz.z,v.x,v.y,v.z,q.x,q.y,q.z,q.w,omega.x,omega.y,omega.z]);fp.flush()
                pose=PoseStamped();pose.header=answer.header;pose.header.frame_id='gazebo_world_enu';pose.pose=answer.pose
                twist=TwistStamped();twist.header=answer.header;twist.header.frame_id='gazebo_world_enu';twist.twist=answer.twist
                pose_pub.publish(pose);twist_pub.publish(twist);samples+=1;latency.append(finish-begin)
                if samples>=20 and s is not None and not(a.output/'diagnostic_ready.json').exists():
                    (a.output/'diagnostic_ready.json').write_text(json.dumps(dict(samples=samples,
                        first_phase_armed=s.armed if s else None,mode=s.mode if s else'unknown',
                        source='GetModelState(iris,world) response.header.stamp; world ENU pose/twist, FLU quaternion',
                        source_stamp_outside_request_bounds_count=stamp_outside),indent=2)+'\n')
                wait=origin+samples/a.rate-time.monotonic()
                if wait>0:time.sleep(min(wait,1/a.rate))
    except Exception as exc:
        errors.append(str(exc));raise
    finally:
        (a.output/'gazebo_recording_status.json').write_text(json.dumps(dict(samples=samples,errors=errors,
            max_call_wall_s=max(latency)if latency else None,source_stamp_outside_request_bounds_count=stamp_outside,
            source_time='Gazebo ROS API server stamp (sim time); not a client receipt stamp',
            accuracy='Server callback state read; source/physics substep latency checked against ULog HIL truth offline',
            pose_frame='Gazebo world ENU, iris root model origin',quaternion='world ENU <- body FLU, xyzw',
            linear_and_angular_velocity_frame='Gazebo world ENU',
            no_fcu_commands=True),indent=2)+'\n');rospy.signal_shutdown('diagnostic recorder exit')


if __name__=='__main__':main()
