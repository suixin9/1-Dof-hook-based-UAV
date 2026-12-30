"""Launch isolated PX4 v1.12/Gazebo with three frozen EV interface parameters.

Changes only this private rootfs startup configuration, never firmware/shared
assets, control gains or sensor noise. No serial/remote endpoint is accepted.
Ctrl-C stops only owned child groups. Manifest verifies local UDP ownership.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
import shutil

from quadcopter_hook_onedof.sitl.reference import OUTPUT,sha256
from quadcopter_hook_onedof.sitl.guard import process_start,owned_udp_ports


def require_free(port,kind):
    s=socket.socket(socket.AF_INET,kind)
    if kind==socket.SOCK_STREAM:s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
    try:s.bind(('127.0.0.1',port))
    finally:s.close()


def prepare_diagnostic_etc(build_etc,work,topic_file):
    """Private logging override; never follow the shared build/etc symlink."""
    target=work/'etc'
    if target.exists()or target.is_symlink():raise RuntimeError('Diagnostic logger needs a new instance directory')
    target.mkdir()
    for child in build_etc.iterdir():
        if child.name!='logging':(target/child.name).symlink_to(child,target_is_directory=child.is_dir())
    (target/'logging').mkdir()
    shutil.copy2(topic_file,target/'logging/logger_topics.txt')


def main():
    p=argparse.ArgumentParser();p.add_argument('--px4',type=Path,default=Path('/home/sx/PX4-Autopilot'))
    p.add_argument('--output',type=Path,default=OUTPUT/'sitl_instance')
    p.add_argument('--logger-topics',type=Path,help='Optional logging-only topic file in this isolated rootfs')
    p.add_argument('--magnetic-build-manifest',type=Path,help='Private magnetic-lookup-only plugin build; original model/firmware unchanged')
    p.add_argument('--fusion-parameters',type=Path,required=True)
    a=p.parse_args()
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
    if a.logger_topics:
        # A private etc directory prevents writing into the shared PX4 build.
        prepare_diagnostic_etc(build/'etc',work,a.logger_topics)
    elif not(work/'etc').exists():(work/'etc').symlink_to(build/'etc',target_is_directory=True)
    overrides=json.loads(a.fusion_parameters.read_text())
    if overrides!={'EKF2_AID_MASK':24,'EKF2_HGT_MODE':3,'EKF2_EV_DELAY':0}:raise RuntimeError('Only frozen EV interface parameters allowed')
    if not a.logger_topics:raise RuntimeError('Private diagnostic etc required')
    init=work/'etc/init.d-posix'
    if not init.is_symlink():raise RuntimeError('Expected untouched private startup symlink')
    init.unlink();init.mkdir()
    original_init=build/'etc/init.d-posix'
    for child in original_init.iterdir():
        if child.name=='px4-rc.params':
            (init/child.name).write_text(child.read_text()+'\n# Isolated SITL external-pose interface; no controller/noise edits.\n'+''.join('param set '+key+' '+str(value)+'\n'for key,value in overrides.items()))
        else:(init/child.name).symlink_to(child,target_is_directory=child.is_dir())
    env=os.environ.copy();env.update(ROS_MASTER_URI='http://127.0.0.1:11411',ROS_IP='127.0.0.1',
        ROS_LOG_DIR=str(out/'ros_logs'),GAZEBO_MASTER_URI='http://127.0.0.1:11346',
        GAZEBO_MODEL_DATABASE_URI='',GAZEBO_IP='127.0.0.1',PX4_SIM_MODEL='iris',PX4_ESTIMATOR='ekf2',
        GAZEBO_MODEL_PATH=str(root/'Tools/sitl_gazebo/models')+':/usr/share/gazebo-11/models',
        GAZEBO_RESOURCE_PATH=str(root/'Tools/sitl_gazebo')+':/usr/share/gazebo-11',
        GAZEBO_PLUGIN_PATH=str(build/'build_gazebo')+':/opt/ros/noetic/lib',
        GAZEBO_LOG_PATH=str(out/'gazebo_logs'),XDG_CACHE_HOME=str(out/'cache'),LIBGL_ALWAYS_SOFTWARE='1')
    magnetic=None
    if a.magnetic_build_manifest:
        magnetic=json.loads(a.magnetic_build_manifest.read_text())
        library=Path(magnetic['library']).resolve()
        if sha256(library)!=magnetic['library_sha256']:raise RuntimeError('Private magnetic library hash mismatch')
        if library.name!='libgazebo_magnetometer_plugin.so':raise RuntimeError('Unexpected magnetic plugin filename')
        if list(library.parent.glob('*.so'))!=[library]:raise RuntimeError('Private plugin overlay must contain only the magnetic library')
        if sha256(build/'build_gazebo'/library.name)!=magnetic['original_library_sha256']:raise RuntimeError('Original magnetic plugin changed since preparation')
        env['GAZEBO_PLUGIN_PATH']=str(library.parent)+':'+env['GAZEBO_PLUGIN_PATH']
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
        # A valid sim clock must exist before MAVROS initializes its synchronizer.
        clock_ready=subprocess.check_output(['/opt/ros/noetic/bin/rostopic','echo','-n','1','/clock'],env=env,text=True,timeout=20)
        (out/'clock_before_mavros.txt').write_text(clock_ready)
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
            output_root=str(out),parameters_changed=True,external_localization_parameters=overrides,private_params_sha256=sha256(init/'px4-rc.params'))
        manifest['diagnostic_environment']={k:env.get(k)for k in('PX4_HOME_LAT','PX4_HOME_LON','PX4_HOME_ALT','PX4_SIM_SPEED_FACTOR')}
        if magnetic:manifest['magnetic_variant']=dict(build_manifest=str(a.magnetic_build_manifest.resolve()),library=magnetic['library'],sha256=magnetic['library_sha256'])
        if a.logger_topics:manifest['diagnostic_logger']=dict(path=str(work/'etc/logging/logger_topics.txt'),sha256=sha256(work/'etc/logging/logger_topics.txt'))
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
