"""Record one explicit verified SITL playback; bag children owned by this run."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from .reference import OUTPUT
from .guard import verify_sitl


def main():
    p=argparse.ArgumentParser();p.add_argument('--sitl-manifest',type=Path,required=True)
    p.add_argument('--rate',type=int,choices=(50,100),default=100);p.add_argument('--output',type=Path,default=OUTPUT/'flight_100hz')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if(a.output/'execution_status.json').exists():raise RuntimeError('Use a new flight output directory; do not overwrite runs')
    m=json.loads(a.sitl_manifest.read_text());env=os.environ.copy();env.update(ROS_MASTER_URI=m['ros_master_uri'],ROS_IP='127.0.0.1')
    verify_sitl(a.sitl_manifest,m['fcu_url'],m['ros_master_uri'])
    log=(a.output/'rosbag.log').open('w')
    topics=['/mavros/state','/mavros/local_position/pose','/mavros/local_position/velocity_local',
        '/mavros/estimator_status','/mavros/extended_state','/mavros/setpoint_raw/local','/mavros/setpoint_raw/target_local',
        '/hook_tip/reference','/hook_tip/trajectory_time','/hook_tip/event','/clock']
    bag=subprocess.Popen(['/opt/ros/noetic/bin/rosbag','record','-O',str((a.output/'flight.bag').resolve()),*topics],
        env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    try:
        time.sleep(1)
        result=subprocess.run(['/usr/bin/python3','-m','quadcopter_hook_onedof.sitl.player','--mode','sitl',
            '--sitl-manifest',str(a.sitl_manifest),'--fcu-url',m['fcu_url'],'--rate',str(a.rate),'--output',str(a.output)],env=env)
        if result.returncode:raise RuntimeError('SITL player aborted; inspect execution_status.json')
    finally:
        if bag.poll()is None:os.killpg(bag.pid,signal.SIGINT)
        try:bag.wait(timeout=10)
        except subprocess.TimeoutExpired:os.killpg(bag.pid,signal.SIGTERM)
        log.close()


if __name__=='__main__':main()
