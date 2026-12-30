"""Unarmed-only, read-only runtime magnetic model gate. No FCU services.

MAVROS magnetic_field is FLU Tesla. Gazebo's model quaternion maps FLU to
world ENU. Rotate and permute to NED Gauss, using true attitude, never the EKF
attitude being tested. Keep all timestamps/request bounds and raw messages.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import threading
import time
import numpy as np
from .audit_estimator_inputs import rotate
from .guard import verify_sitl


def loaded_library(manifest):
    variant=manifest['magnetic_variant'];library=Path(variant['library']).resolve()
    maps=Path('/proc')/str(manifest['processes']['gazebo']['pid'])/'maps'
    text=maps.read_text()
    paths=sorted(set(line.split()[-1]for line in text.splitlines()if 'libgazebo_magnetometer_plugin.so'in line))
    if paths != [str(library)]:raise RuntimeError('Unexpected loaded magnetometer libraries: '+str(paths))
    digest=hashlib.sha256(library.read_bytes()).hexdigest()
    if digest!=variant['sha256']:raise RuntimeError('Mapped library no longer matches build')
    return dict(mapped_library_paths=paths,sha256=digest,gazebo_maps=text)


def summarize(fields, expected, limits):
    fields=np.asarray(fields)
    decl=np.rad2deg(np.arctan2(fields[:,1],fields[:,0]))
    incl=np.rad2deg(np.arctan2(fields[:,2],np.linalg.norm(fields[:,:2],axis=1)))
    strength=np.linalg.norm(fields,axis=1)
    result={name:dict(mean=float(x.mean()),std=float(x.std()),samples=len(x))for name,x in [('declination_deg',decl),('inclination_deg',incl),('strength_gauss',strength)]}
    checks={name:abs(result[name]['mean']-expected[name])<=tolerance for name,tolerance in limits.items()}
    return result,checks


def main():
    import rospy
    import rosbag
    from gazebo_msgs.srv import GetModelState
    from geometry_msgs.msg import PoseStamped
    from sensor_msgs.msg import MagneticField
    from mavros_msgs.msg import State
    p=argparse.ArgumentParser();p.add_argument('--sitl-manifest',type=Path,required=True)
    p.add_argument('--protocol',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();m=json.loads(args.sitl_manifest.read_text());verify_sitl(args.sitl_manifest,m['fcu_url'],os.environ.get('ROS_MASTER_URI',''))
    args.output.mkdir(parents=True,exist_ok=False)
    mapped=loaded_library(m);(args.output/'gazebo_maps_before.txt').write_text(mapped.pop('gazebo_maps'))
    build=json.loads(Path(m['magnetic_variant']['build_manifest']).read_text());expected=build['static_values']['matched']
    protocol=json.loads(args.protocol.read_text())['ground_verification']
    rospy.init_node('hook_tip_unarmed_magnetic_validation',anonymous=True)
    state=[None];rows=[];errors=[];lock=threading.Lock()
    rospy.Subscriber('/mavros/state',State,lambda x:state.__setitem__(0,x),queue_size=10)
    rospy.wait_for_service('/gazebo/get_model_state',timeout=20)
    service=rospy.ServiceProxy('/gazebo/get_model_state',GetModelState,persistent=True)
    fields=['request_ros_s','mag_header_ros_s','truth_header_ros_s','response_ros_s','receive_monotonic_s','response_monotonic_s','armed','mode']
    fields += ['mag_flu_tesla_'+a for a in 'xyz']+['q_flu_to_enu_'+a for a in 'xyzw']+['mag_ned_gauss_'+a for a in 'xyz']
    fp=(args.output/'ground_magnetic.csv').open('w',newline='');writer=csv.writer(fp);writer.writerow(fields)
    bag=rosbag.Bag(str(args.output/'ground_magnetic.bag'),'w')
    origin=time.monotonic()
    def callback(message):
        with lock:
            s=state[0]
            if s is None:return
            if s.armed:errors.append('Armed state seen during unarmed validation');return
            if not s.connected:return
            try:
                begin=time.monotonic();request=rospy.Time.now()
                truth=service(model_name='iris',relative_entity_name='world')
                end=time.monotonic();receive=rospy.Time.now()
                if not truth.success:raise RuntimeError(truth.status_message)
                q=truth.pose.orientation;mag=message.magnetic_field
                v=np.array([[mag.x,mag.y,mag.z]])*1e4
                world=rotate(np.array([[q.w,q.x,q.y,q.z]]),v)[0]
                ned=world[[1,0,2]]*[1,1,-1]
                row=[request.to_sec(),message.header.stamp.to_sec(),truth.header.stamp.to_sec(),receive.to_sec(),begin,end,s.armed,s.mode,mag.x,mag.y,mag.z,q.x,q.y,q.z,q.w,*ned]
                writer.writerow(row);fp.flush();rows.append(row)
                pose=PoseStamped();pose.header=truth.header;pose.header.frame_id='gazebo_world_enu';pose.pose=truth.pose
                bag.write('/mavros/imu/mag',message,receive);bag.write('/mavros/state',s,receive);bag.write('/diagnostics/true_pose',pose,receive)
            except Exception as exc:errors.append(str(exc))
    subscriber=rospy.Subscriber('/mavros/imu/mag',MagneticField,callback,queue_size=100)
    try:
        while time.monotonic()-origin<protocol['duration_wall_s']:
            if errors:raise RuntimeError(errors[0])
            time.sleep(.1)
    finally:
        subscriber.unregister()
        with lock:fp.close();bag.close()
    valid=[r for r in rows if r[4]>=origin+protocol['skip_initial_s']]
    if len(valid)<protocol['min_samples']:raise RuntimeError('Too few magnetic samples')
    limits=dict(declination_deg=protocol['declination_tolerance_deg'],inclination_deg=protocol['inclination_tolerance_deg'],strength_gauss=protocol['strength_tolerance_gauss'])
    values,checks=summarize([r[-3:]for r in valid],expected,limits)
    errors_at_stamp=[abs(r[2]-r[1])for r in valid]
    checkmap=loaded_library(m)
    (args.output/'gazebo_maps_after.txt').write_text(checkmap.pop('gazebo_maps'))
    passed=all(checks.values())and not errors and not any(r[6]for r in rows)
    result=dict(passed=passed,sitl_manifest=str(args.sitl_manifest.resolve()),process_identity=m['processes'],mapped=mapped,
        expected=expected,observed=values,checks=checks,limits=limits,samples=len(rows),analyzed_samples=len(valid),errors=errors,
        max_mag_truth_stamp_difference_s=max(errors_at_stamp),armed_seen=any(r[6]for r in rows),
        frames='MAVROS FLU Tesla -> true FLU-to-world ENU quaternion -> NED Gauss',
        no_mode_or_arm_commands=True,source='independent unarmed ROS bag and true pose; not estimated attitude')
    (args.output/'preflight_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    if not passed:raise RuntimeError('Magnetic runtime check failed; no flight permitted')


if __name__=='__main__':main()
