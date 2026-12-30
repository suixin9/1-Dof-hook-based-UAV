"""Stop only this manifest's launcher, after a recorded unarmed safe endpoint."""
import argparse
import json
import os
from pathlib import Path
import signal
import time
from quadcopter_hook_onedof.sitl.guard import verify_sitl,process_start


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--sitl-manifest',type=Path,required=True);p.add_argument('--data',type=Path,required=True)
    p.add_argument('--allow-unarmed-failure',action='store_true');a=p.parse_args()
    m=json.loads(a.sitl_manifest.read_text());verify_sitl(a.sitl_manifest,m['fcu_url'],m['ros_master_uri'])
    status=a.data/'execution_status.json'
    if status.exists():
        s=json.loads(status.read_text());assert s.get('armed_at_exit')is False,'No disarmed endpoint; preserve instance for inspection'
    elif(a.data/'preflight_validation.json').exists():
        s=json.loads((a.data/'preflight_validation.json').read_text());assert s['interface_only']and s['unarmed_only']and s['passed']
        assert not any(x.get('armed',False)for x in s['observations'])
    else:
        assert a.allow_unarmed_failure
        session=json.loads((a.data/'session_status.json').read_text());assert session['player_exit_code']is None
        import rospy
        from mavros_msgs.msg import State
        os.environ.update(ROS_MASTER_URI=m['ros_master_uri'],ROS_IP='127.0.0.1',ROS_LOG_DIR=str(a.data.resolve()/'cleanup_ros_logs'))
        rospy.init_node('unarmed_sitl_cleanup_check',anonymous=True)
        state=rospy.wait_for_message('/mavros/state',State,timeout=5);assert not state.armed
        (a.data/'unarmed_failure_cleanup.json').write_text(json.dumps(dict(confirmed_unarmed=True,mode=state.mode,player_never_started=True),indent=2)+'\n')
    pid=m['processes']['px4']['pid'];parent=int((Path('/proc')/str(pid)/'stat').read_text().rsplit(')',1)[1].split()[1])
    argv=(Path('/proc')/str(parent)/'cmdline').read_bytes().split(b'\0')
    assert b'sim_mocap.launcher'in argv
    output=Path(argv[argv.index(b'--output')+1].decode()).resolve();assert output==Path(m['output_root'])
    os.kill(parent,signal.SIGINT)
    deadline=time.monotonic()+15
    while time.monotonic()<deadline:
        active=[]
        for process in m['processes'].values():
            try:active.append(process_start(process['pid'])==process['start_ticks'])
            except FileNotFoundError:active.append(False)
        if not any(active):print('Only this disarmed SITL stopped');break
        time.sleep(.1)
    else:raise RuntimeError('SITL shutdown did not complete')
