"""Read-only uORB inspection on an already verified local SITL instance."""
import json
from pathlib import Path
import re
import subprocess
import time


def scalar(text,name):
    match=re.search(r'^\s*'+re.escape(name)+r':\s*([-+\deE.]+)',text,re.M)
    if not match:raise RuntimeError('No field '+name+' in uORB listener output')
    return float(match.group(1))


def vector(text,name):
    match=re.search(r'^\s*'+re.escape(name)+r':\s*\[([^]]+)\]',text,re.M)
    if not match:raise RuntimeError('No vector '+name)
    return [float(x.strip())for x in match.group(1).split(',')]


def topic(manifest,name,instance=None):
    binary=Path(manifest['processes']['px4']['executable']).parent/'px4-listener'
    command=[str(binary),name,'-n','1']
    if instance is not None:command += ['-i',str(instance)]
    result=subprocess.run(command,cwd=manifest['px4_work_dir'],text=True,capture_output=True,timeout=3,check=True)
    if 'never published'in result.stdout:raise RuntimeError(name+' not published')
    return result.stdout


def fusion(manifest):
    selector=topic(manifest,'estimator_selector_status');primary=int(scalar(selector,'primary_instance'))
    status=topic(manifest,'estimator_status',primary);flags=int(scalar(status,'control_mode_flags'))
    vision=topic(manifest,'vehicle_visual_odometry')
    active={key:bool(flags&(1<<bit))for key,bit in [('ev_position',12),('ev_yaw',13),('ev_height',14),('gps',2),('mag_heading',4),('mag_3d',5)]}
    ok=all(active[k]for k in ['ev_position','ev_yaw','ev_height'])and not active['gps']
    age=(scalar(status,'timestamp')-scalar(vision,'timestamp_sample'))/1e6
    ok=ok and -.03<=age<=.2
    return dict(monotonic_s=time.monotonic(),primary=primary,flags=flags,active=active,vision_sample_age_s=age,valid=ok,
                selector_text=selector,status_text=status,vision_text=vision)


def heartbeat(path,maximum_age=.5):
    data=json.loads(Path(path).read_text());now=time.monotonic()
    if data['errors']:raise RuntimeError('Mocap bridge reported an error')
    if now-data['monotonic_s']>maximum_age:raise RuntimeError('Mocap bridge heartbeat stale')
    last=data['last_publish_monotonic_s']
    if last is None or now-last>maximum_age:raise RuntimeError('Mocap measurement stream stale')
    return data
