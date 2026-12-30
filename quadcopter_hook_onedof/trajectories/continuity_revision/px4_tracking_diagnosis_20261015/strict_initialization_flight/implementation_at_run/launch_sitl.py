"""Launch an isolated headless PX4 v1.12/Gazebo/ROS instance using built files.

Creates logs/rootfs only under --output. Never kills unrelated processes, builds
PX4, changes PX4 parameters or connects serial/remote endpoints. Ctrl-C stops
only the child process groups created here. Manifest verifies UDP ownership.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time

from .reference import OUTPUT,sha256
from .guard import process_start,owned_udp_ports


def require_free(port,kind):
    s=socket.socket(socket.AF_INET,kind)
    try:s.bind(('127.0.0.1',port))
    finally:s.close()


def main():
    p=argparse.ArgumentParser();p.add_argument('--px4',type=Path,default=Path('/home/sx/PX4-Autopilot'))
    p.add_argument('--output',type=Path,default=OUTPUT/'sitl_instance');a=p.parse_args()
    root=a.px4.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    build=root/'build/px4_sitl_default';binary=build/'bin/px4';world=root/'Tools/sitl_gazebo/worlds/empty.world'
    model=root/'Tools/sitl_gazebo/models/iris/iris.sdf'
    for file in(binary,world,model,build/'build_gazebo/libgazebo_mavlink_interface.so'):
        if not file.is_file():raise RuntimeError('Missing built SITL asset '+str(file))
    version=subprocess.check_output(['git','-C',str(root),'describe','--tags','--always'],text=True).strip()
    if not version.startswith('v1.12'):raise RuntimeError('This launcher is validated for PX4 v1.12 only')
    for port in(11411,11346,4560):require_free(port,socket.SOCK_STREAM)
    for port in(14540,14580):require_free(port,socket.SOCK_DGRAM)
    work=out/'rootfs';work.mkdir(exist_ok=True)
    if not(work/'etc').exists():(work/'etc').symlink_to(build/'etc',target_is_directory=True)
    env=os.environ.copy();env.update(ROS_MASTER_URI='http://127.0.0.1:11411',ROS_IP='127.0.0.1',
        ROS_LOG_DIR=str(out/'ros_logs'),GAZEBO_MASTER_URI='http://127.0.0.1:11346',
        GAZEBO_MODEL_DATABASE_URI='',GAZEBO_IP='127.0.0.1',PX4_SIM_MODEL='iris',PX4_ESTIMATOR='ekf2',
        GAZEBO_MODEL_PATH=str(root/'Tools/sitl_gazebo/models')+':/usr/share/gazebo-11/models',
        GAZEBO_RESOURCE_PATH=str(root/'Tools/sitl_gazebo')+':/usr/share/gazebo-11',
        GAZEBO_PLUGIN_PATH=str(build/'build_gazebo')+':/opt/ros/noetic/lib',
        GAZEBO_LOG_PATH=str(out/'gazebo_logs'),XDG_CACHE_HOME=str(out/'cache'),LIBGL_ALWAYS_SOFTWARE='1')
    processes={};streams=[];stop=[False]
    def start(key,cmd,cwd=None):
        f=(out/(key+'.log')).open('a');streams.append(f)
        proc=subprocess.Popen(cmd,cwd=str(cwd or out),env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        processes[key]=proc;return proc
    def handle(signum,frame):stop[0]=True
    signal.signal(signal.SIGINT,handle);signal.signal(signal.SIGTERM,handle)
    try:
        start('roscore',['/opt/ros/noetic/bin/roscore','-p','11411'])
        # Each short startup wait has a bounded deadline and exits on interruption.
        deadline=time.monotonic()+15
        while True:
            try:
                subprocess.run(['/opt/ros/noetic/bin/rosparam','set','/use_sim_time','true'],env=env,check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=2);break
            except(subprocess.SubprocessError,OSError):
                if stop[0]or time.monotonic()>deadline:raise RuntimeError('ROS master startup failed')
                time.sleep(.1)
        start('gazebo',['/usr/bin/gzserver','--verbose','-s','libgazebo_ros_api_plugin.so',str(world)])
        start('px4',[str(binary),str(build/'etc'),'-s','etc/init.d-posix/rcS','-d'],work)
        spawn=start('spawn',['/opt/ros/noetic/lib/gazebo_ros/spawn_model','-sdf','-file',str(model),'-model','iris','-x','0','-y','0','-z','.2'])
        try:
            if spawn.wait(timeout=35)!=0:raise RuntimeError('Gazebo iris spawn failed; inspect spawn.log')
        except subprocess.TimeoutExpired:raise RuntimeError('Gazebo iris spawn timeout')
        for name in('px4_config.yaml','px4_pluginlists.yaml'):
            subprocess.run(['/opt/ros/noetic/bin/rosparam','load','/opt/ros/noetic/share/mavros/launch/'+name,'/mavros'],env=env,check=True)
        fcu='udp://:14540@127.0.0.1:14580'
        start('mavros',['/opt/ros/noetic/lib/mavros/mavros_node','__name:=mavros','__ns:=/',
                        '_fcu_url:='+fcu,'_gcs_url:=','_target_system_id:=1','_target_component_id:=1'])
        deadline=time.monotonic()+20
        while 14580 not in owned_udp_ports(processes['px4'].pid)or 14540 not in owned_udp_ports(processes['mavros'].pid):
            if any(processes[k].poll()is not None for k in('px4','gazebo','mavros')):raise RuntimeError('SITL child exited; inspect logs')
            if stop[0]or time.monotonic()>deadline:raise RuntimeError('SITL MAVLink port ownership not confirmed')
            time.sleep(.1)
        info={k:dict(pid=processes[k].pid,start_ticks=process_start(processes[k].pid),
            executable=str((Path('/proc')/str(processes[k].pid)/'exe').resolve()))for k in('px4','gazebo','mavros')}
        manifest=dict(ros_master_uri=env['ROS_MASTER_URI'],gazebo_master_uri=env['GAZEBO_MASTER_URI'],fcu_url=fcu,
            px4_version=version,processes=info,px4_work_dir=str(work),world=str(world),model=str(model),
            source_hashes={str(f):sha256(f)for f in(binary,world,model)},no_capture_objects=True,
            output_root=str(out),parameters_changed=False)
        (out/'sitl_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        print('Verified isolated SITL ready:',out/'sitl_manifest.json',flush=True)
        while not stop[0]:
            if any(processes[k].poll()is not None for k in('px4','gazebo','mavros','roscore')):raise RuntimeError('SITL child exited')
            time.sleep(.2)
    finally:
        for proc in reversed(list(processes.values())):
            if proc.poll()is None:
                try:os.killpg(proc.pid,signal.SIGINT)
                except ProcessLookupError:pass
        for proc in processes.values():
            try:proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:os.killpg(proc.pid,signal.SIGTERM)
                except ProcessLookupError:pass
        for f in streams:f.close()


if __name__=='__main__':main()
