"""SITL identity and health checks. Never accepts serial or remote FCU URLs."""
import json
import math
import os
from pathlib import Path
import re
import time
from urllib.parse import urlparse

import numpy as np


class SafetyError(RuntimeError):pass


def process_start(pid):
    text=Path('/proc')/str(pid)/'stat'
    return text.read_text().rsplit(')',1)[1].split()[19]


def owned_udp_ports(pid):
    inodes=set()
    for fd in(Path('/proc')/str(pid)/'fd').iterdir():
        try:
            target=os.readlink(str(fd))
            if target.startswith('socket:['):inodes.add(target[8:-1])
        except OSError:pass
    ports=set()
    for line in Path('/proc/net/udp').read_text().splitlines()[1:]:
        parts=line.split()
        if parts[9]in inodes:ports.add(int(parts[1].split(':')[1],16))
    return ports


def verify_sitl(manifest_path,fcu_url,master_uri):
    m=json.loads(Path(manifest_path).read_text())
    match=re.fullmatch(r'udp://:(\d+)@127\.0\.0\.1:(\d+)',fcu_url)
    if not match:raise SafetyError('Only explicit localhost UDP PX4 SITL is accepted')
    parsed=urlparse(master_uri)
    if parsed.hostname!='127.0.0.1'or master_uri!=m['ros_master_uri']:raise SafetyError('ROS master is not this isolated SITL instance')
    if fcu_url!=m['fcu_url']:raise SafetyError('FCU URL differs from launch manifest')
    for key,expected in [('px4','px4'),('gazebo','gzserver'),('mavros','mavros_node')]:
        process=m['processes'][key];pid=process['pid']
        if process_start(pid)!=process['start_ticks']:raise SafetyError('SITL process exited or PID was reused')
        exe=Path('/proc')/str(pid)/'exe'
        if str(exe.resolve())!=process['executable']:raise SafetyError('Unexpected executable for '+key)
        if expected not in exe.resolve().name:raise SafetyError('Unexpected SITL process '+key)
    px4=m['processes']['px4'];pid=px4['pid']
    if str((Path('/proc')/str(pid)/'cwd').resolve())!=m['px4_work_dir']:raise SafetyError('PX4 does not run in isolated rootfs')
    if int(match.group(2))not in owned_udp_ports(pid):raise SafetyError('Remote FCU port is not owned by verified local PX4')
    if int(match.group(1))not in owned_udp_ports(m['processes']['mavros']['pid']):raise SafetyError('MAVROS bind port owner mismatch')
    return m


def health_error(snapshot,now,config,require_offboard=False):
    h=config['health'];limits=config['simulation_limits']
    for key,timeout in [('state',h['state_timeout_s']),('pose',h['pose_timeout_s']),
                        ('velocity',h['velocity_timeout_s']),('estimator',h['estimator_timeout_s'])]:
        if key not in snapshot or now-snapshot[key+'_received']>timeout:return key+' unavailable or timed out'
    state=snapshot['state'];est=snapshot['estimator']
    if not state.connected:return 'MAVROS disconnected'
    if require_offboard and(not state.armed or state.mode!='OFFBOARD'):return 'armed/OFFBOARD state lost'
    if not(est.attitude_status_flag and est.velocity_horiz_status_flag and est.velocity_vert_status_flag
           and(est.pos_horiz_abs_status_flag or est.pos_horiz_rel_status_flag)
           and(est.pos_vert_abs_status_flag or est.pos_vert_agl_status_flag)):
        return 'estimator position/attitude/velocity invalid'
    if est.gps_glitch_status_flag or est.accel_error_status_flag or est.const_pos_mode_status_flag:return 'estimator error flag'
    p=snapshot['position'];v=snapshot['linear_velocity'];q=snapshot['quaternion']
    if not np.all(np.isfinite(np.r_[p,v,q]))or abs(np.linalg.norm(q)-1)>.1:return 'invalid pose or velocity values'
    if np.any(p<np.asarray(limits['xyz_min_m']))or np.any(p>np.asarray(limits['xyz_max_m'])):return 'actual position outside space envelope'
    if np.linalg.norm(v)>limits['speed_mps']:return 'actual speed exceeds experiment limit'
    return None
