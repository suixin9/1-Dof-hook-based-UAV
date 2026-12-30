"""Offline-only check of frozen Point/Margin commands with both constructors.

No simulation, search, score training, selection change or trajectory export.
Also summarizes observed historical W_cap(v) support, not a universal region.
"""
import copy
import csv
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from quadcopter_hook_onedof.analysis.capture_diagnosis import OUTPUT, INPUT, save
from quadcopter_hook_onedof.analysis.mujoco_stage1_validation import build_reference,write_json
from quadcopter_hook_onedof.planning.retention_multispeed import SpeedPreservingCommand


def audit(out=OUTPUT):
    cfg=json.loads((INPUT/'manifest.json').read_text())['config'];package=INPUT.parents[2]
    selections=list(csv.DictReader((package/'tests/data/phase3_final_selections.csv').open()))
    commands=sorted({(float(r['task_approach_speed']),float(r['dp_z_cmd']),float(r['pitch_cmd_deg']),float(r['yaw_cmd_deg']))for r in selections})
    # Frozen HT-Margin definition: fixed +10 mm, NOT the adaptive scorer.
    commands=sorted(set(commands)|{(v,dz,0.,0.)for v in(1.,1.25,1.5,1.75)for dz in(0.,.01)})
    rows=[]
    for v,dz,pitch,yaw in commands:
        command=SpeedPreservingCommand(v,dz,pitch,yaw)
        local=copy.deepcopy(cfg);local['planner']['capture_z_offset']+=dz
        local['planner']['capture_velocity']=command.capture_velocity().tolist()
        refs=[build_reference(local,v,m)for m in('legacy','c5_continuous')]
        debug=[r['flatness_debug']for r in refs]
        errors={key:float(np.max(np.abs(debug[0][key]-debug[1][key])))for key in
                ('capture_tip_ref','capture_velocity_ref','capture_acceleration_ref')}
        assert max(errors.values())<1e-12
        assert abs(np.linalg.norm(debug[1]['capture_velocity_ref'])-v)<1e-12
        rows.append(dict(speed=v,dp_z_m=dz,pitch_deg=pitch,yaw_deg=yaw,
            capture_target_errors=errors,capture_hook_position=debug[1]['capture_tip_ref'],
            capture_hook_velocity=debug[1]['capture_velocity_ref'],
            actual_entry_prediction_equivalence='not implied; C5 changes realized trajectories and score distribution',
            selection_policy='fixed +10 mm for HT-Margin; adaptive commands from frozen saved selections only'))
    write_json(out/'factorization_compatibility.json',dict(offline_commands_checked=len(rows),simulation_count=0,commands=rows,
        note='Mathematical command compatibility verified; no re-selection or C5 retention-rate claim'))
    rows=list(csv.DictReader((package/'tests/data/phase3_multispeed_training_rows.csv').open()))
    fig,axes=plt.subplots(2,3,figsize=(14,8));support=[]
    for j,v in enumerate((1.25,1.5,1.75)):
        rs=[r for r in rows if float(r['task_approach_speed'])==v and r.get('entry_reached')=='True']
        for success,col in ((True,'#007c51'),(False,'#c53938')):
            a=[r for r in rs if (r['event_outcome']=='S')==success]
            axes[0,j].scatter([float(r['entry_vn'])for r in a],[float(r['entry_vt'])for r in a],s=10,c=col,label='S'if success else'E')
            axes[1,j].scatter([float(r['entry_beta'])for r in a],[float(r['entry_dbeta'])for r in a],s=10,c=col)
        axes[0,j].set(title=f'{v:g} m/s historical development',xlabel='realized entry vn m/s',ylabel='entry vt m/s')
        axes[1,j].set(xlabel='entry beta rad',ylabel='entry dbeta rad/s');axes[0,j].legend()
        a=[r for r in rs if r['event_outcome']=='S']
        support.append(dict(speed=v,entered_cases=len(rs),successful_cases=len(a),
            observed_success_support_ranges={k:[min(float(r[k])for r in a),max(float(r[k])for r in a)]for k in
                ('entry_vn','entry_vt','entry_beta','entry_dbeta')}if a else {},
            warning='min/max ranges are NOT a rectangular acceptance region; development data, overlap remains'))
    save(fig,out,'historical_speed_conditioned_capture_support')
    write_json(out/'historical_speed_conditioned_support.json',support)
    old=json.loads((INPUT.parent/'continuity_comparison.json').read_text())
    write_json(out/'boundary_state_source_audit.json',dict(
        source='../continuity_comparison.json',legacy_boundaries=old['legacy_analytic_boundaries_by_mode'],
        revised_boundary_states=old['cases']['revised_success']['quad_boundary_states']))
    print('Offline factorization:',len(commands),'commands, no simulations',flush=True)


if __name__=='__main__':audit()
