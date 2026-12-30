"""Bounded protocol: one cold SITL instance per selected frozen variant.

Stops the protocol on any failure. Never retries a flight or edits parameters.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--variants',nargs='+',choices=['ideal','rate_50hz','delay_30ms','noise_only'],default=['ideal','rate_50hz','delay_30ms','noise_only'])
    args=parser.parse_args();root=Path(__file__).resolve().parents[1]
    assert len(args.variants)==len(set(args.variants)),'No repeated trials'
    gate=json.loads((root/'runs/interface_check/interface_analysis/INTERFACE_VALIDATION.json').read_text())
    assert gate['passed']and gate['all_unarmed']and gate['offboard_messages']==0
    results=[]
    for variant in args.variants:
        run=root/'runs'/variant;run.mkdir(exist_ok=False)
        launch_log=(run/'runner_launcher.log').open('w');session_log=(run/'runner_session.log').open('w')
        launcher=subprocess.Popen(['/usr/bin/python3','-m','sim_mocap.launcher','--output',str(run/'sitl_instance'),'--logger-topics',str(root/'logger_topics.txt'),'--fusion-parameters',str(root/'fusion_parameters.json')],stdout=launch_log,stderr=subprocess.STDOUT,start_new_session=True)
        manifest=run/'sitl_instance/sitl_manifest.json';deadline=time.monotonic()+50
        while not manifest.exists():
            if launcher.poll()is not None:raise RuntimeError('Launcher failed; no flight')
            if time.monotonic()>deadline:raise RuntimeError('Manifest startup timeout; inspect this instance')
            time.sleep(.1)
        print('Starting single trial:',variant,flush=True)
        session=subprocess.run(['/usr/bin/python3','-m','sim_mocap.session','--sitl-manifest',str(manifest),'--measurement-config',str(root/'configs'/f'{variant}.json'),'--player-config',str(root/'player_config.json'),'--output',str(run/'data')],stdout=session_log,stderr=subprocess.STDOUT)
        status_path=run/'data/execution_status.json'
        if status_path.exists():
            status=json.loads(status_path.read_text())
            if status.get('armed_at_exit')is False:
                subprocess.run(['/usr/bin/python3','-m','sim_mocap.stop','--sitl-manifest',str(manifest),'--data',str(run/'data')],check=True)
                launcher.wait(timeout=20)
            else:raise RuntimeError('No disarmed endpoint; leave isolated instance available for inspection')
            results.append(dict(variant=variant,completed=status['completed'],abort_reason=status['abort_reason'],armed_at_exit=status['armed_at_exit']))
        else:
            subprocess.run(['/usr/bin/python3','-m','sim_mocap.stop','--sitl-manifest',str(manifest),'--data',str(run/'data'),'--allow-unarmed-failure'],check=True)
            launcher.wait(timeout=20)
            raise RuntimeError('No flight status; stop protocol and inspect preserved unarmed stage')
        launch_log.close();session_log.close()
        (root/'PROTOCOL_EXECUTION.json').write_text(json.dumps(results,indent=2)+'\n')
        print('Completed:',results[-1],flush=True)
        if session.returncode or not status['completed']:raise RuntimeError('Trial did not pass; no additional variants run')
