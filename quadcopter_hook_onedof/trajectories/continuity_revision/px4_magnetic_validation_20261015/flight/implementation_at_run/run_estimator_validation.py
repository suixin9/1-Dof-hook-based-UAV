"""One verified-local-SITL trial, with passive diagnostics ready before arming.

The separate collector only reads Gazebo. PX4 internal data are recorded by the
private logger topic list; this wrapper never changes PX4 parameters.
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
from .guard import verify_sitl
from .reference import DEFAULT_CSV


def require_magnetic_preflight(manifest,report):
    if not report.get('passed')or report.get('armed_seen')is not False:raise RuntimeError('Unarmed magnetic validation did not pass')
    if report.get('process_identity')!=manifest['processes']:raise RuntimeError('Magnetic check belongs to a different SITL instance')
    if report.get('mapped',{}).get('sha256')!=manifest['magnetic_variant']['sha256']:raise RuntimeError('Magnetic check belongs to a different plugin')


def main():
    p=argparse.ArgumentParser();p.add_argument('--sitl-manifest',type=Path,required=True)
    p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--magnetic-preflight',type=Path,help='Required passing same-instance unarmed check for magnetic variant')
    p.add_argument('--csv',type=Path,default=DEFAULT_CSV);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    if(a.output/'implementation_at_run').exists():raise RuntimeError('Use a new output directory')
    m=json.loads(a.sitl_manifest.read_text());verify_sitl(a.sitl_manifest,m['fcu_url'],m['ros_master_uri'])
    if'diagnostic_logger'not in m:raise RuntimeError('Diagnostic ULog configuration required before flight')
    if 'magnetic_variant'in m:
        if not a.magnetic_preflight:raise RuntimeError('Magnetic variant needs independent unarmed validation before any player')
        require_magnetic_preflight(m,json.loads(a.magnetic_preflight.read_text()))
        from .magnetic_preflight import loaded_library
        loaded_library(m)
    cfg=json.loads(a.config.read_text())
    if cfg.get('estimator_observation_hover_s')!=30. or cfg.get('acceleration_feedforward')!='horizontal':raise RuntimeError('This protocol requires 30s observation and unchanged horizontal FF')
    env=os.environ.copy();env.update(ROS_MASTER_URI=m['ros_master_uri'],ROS_IP='127.0.0.1')
    snap=a.output/'implementation_at_run';snap.mkdir()
    for src in Path(__file__).parent.glob('*.py'):shutil.copy2(src,snap/src.name)
    shutil.copy2(a.config,snap/'precontact_config.json');shutil.copy2(a.csv,snap/'reference.csv')
    shutil.copy2(m['diagnostic_logger']['path'],snap/'logger_topics.txt')
    if a.magnetic_preflight:shutil.copy2(a.magnetic_preflight,snap/'magnetic_preflight.json')
    (snap/'source_sha256.json').write_text(json.dumps({x.name:hashlib.sha256(x.read_bytes()).hexdigest()for x in snap.iterdir()},indent=2)+'\n')
    topics=['/clock','/mavros/state','/mavros/extended_state','/mavros/estimator_status',
        '/mavros/local_position/pose','/mavros/local_position/velocity_local','/mavros/local_position/odom',
        '/mavros/setpoint_raw/local','/mavros/setpoint_raw/target_local','/mavros/setpoint_raw/target_attitude',
        '/mavros/target_actuator_control','/mavros/imu/data','/mavros/imu/data_raw','/mavros/imu/mag',
        '/mavros/global_position/raw/fix','/mavros/global_position/raw/gps_vel','/mavros/timesync_status','/mavros/time_reference',
        '/gazebo/model_states','/hook_tip/reference','/hook_tip/trajectory_time','/hook_tip/event',
        '/hook_tip_diagnostics/gazebo_pose','/hook_tip_diagnostics/gazebo_velocity']
    processes=[];streams=[];player=None
    def start(name,cmd):
        fp=(a.output/(name+'.log')).open('w');streams.append(fp)
        child=subprocess.Popen(cmd,env=env,stdout=fp,stderr=subprocess.STDOUT,start_new_session=True);processes.append(child);return child
    try:
        bag=start('rosbag',['/opt/ros/noetic/bin/rosbag','record','--buffsize=512','-O',str((a.output/'flight.bag').resolve()),*topics])
        collector=start('truth_recorder',['/usr/bin/python3','-m','quadcopter_hook_onedof.sitl.record_gazebo_truth',
            '--sitl-manifest',str(a.sitl_manifest),'--output',str(a.output),'--rate','100'])
        deadline=time.monotonic()+25
        while not(a.output/'diagnostic_ready.json').exists():
            if collector.poll()is not None or bag.poll()is not None:raise RuntimeError('Diagnostic recorder failed before flight')
            if time.monotonic()>deadline:raise RuntimeError('Diagnostic readiness timeout')
            time.sleep(.1)
        ready=json.loads((a.output/'diagnostic_ready.json').read_text())
        if ready['first_phase_armed']is not False:raise RuntimeError('Pre-existing armed state or unknown state; no flight')
        # Stage 1: acquire five seconds of ground diagnostics before any player.
        start_observe=time.monotonic()
        while time.monotonic()-start_observe<5:
            if collector.poll()is not None or bag.poll()is not None:raise RuntimeError('Diagnostic recorder failed')
            time.sleep(.1)
        (a.output/'phase1_recording_validation.json').write_text(json.dumps(dict(
            verified_before_any_player=True,unarmed_at_diagnostic_ready=True,ground_recording_s=time.monotonic()-start_observe,
            diagnostic_logger=m['diagnostic_logger'],truth_used_for_control=False,topics_requested=topics),indent=2)+'\n')
        player=start('player',['/usr/bin/python3','-m','quadcopter_hook_onedof.sitl.player','--mode','sitl',
            '--sitl-manifest',str(a.sitl_manifest),'--fcu-url',m['fcu_url'],'--config',str(a.config),'--csv',str(a.csv),
            '--rate','100','--output',str(a.output)])
        while player.poll()is None:
            if collector.poll()is not None or bag.poll()is not None:
                os.killpg(player.pid,signal.SIGINT);player.wait(timeout=35)
                raise RuntimeError('Diagnostics lost; player interrupted for guarded landing')
            time.sleep(.1)
        if player.returncode:raise RuntimeError('Player aborted; inspect execution_status and logs')
    finally:
        if player is not None and player.poll()is None:
            os.killpg(player.pid,signal.SIGINT)
            try:player.wait(timeout=35)
            except subprocess.TimeoutExpired:pass
        for child in reversed(processes):
            if child is player:continue
            if child.poll()is None:os.killpg(child.pid,signal.SIGINT)
            try:child.wait(timeout=12)
            except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGTERM)
        for fp in streams:fp.close()


if __name__=='__main__':main()
