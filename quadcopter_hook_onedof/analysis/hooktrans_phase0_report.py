"""Create Phase 0 diagnostic figures and evaluate an ideal-reference-driven load model."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation

from quadcopter_hook_onedof.tests.run_hooktrans_phase0 import (
    Case, G, LEAD, OUTPUT, box_sat, model_for, pendulum_predictions, write_csv,
)


COLORS = ('#25679b', '#db6b32', '#27897e', '#6a5689')


def read_csv(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def ideal_reference_predictions(raw):
    """Only the planned carrier position, PVA, heading and initial load state are used."""
    z = raw['ref_a'] - G
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    heading = np.column_stack((np.cos(raw['yaw_ref']),np.sin(raw['yaw_ref']),np.zeros(len(z))))
    y = np.cross(z,heading)
    y /= np.linalg.norm(y,axis=1,keepdims=True)
    R = np.stack((np.cross(y,z),y,z),axis=2)
    dt = np.diff(raw['time'])
    increments = Rotation.from_matrix(np.einsum('nji,njk->nik',R[:-1],R[1:])).as_rotvec()/dt[:,None]
    omega=np.vstack((increments[0],(increments[:-1]+increments[1:])/2,increments[-1]))
    inputs=dict(time=raw['time'],q=raw['ref'],qv=raw['ref_v'],qa=raw['ref_a'],Rq=R,omega=omega,
                load=raw['load'][:1],load_v=raw['load_v'][:1])
    return pendulum_predictions(inputs)


def predict_job(args):
    row, path=args
    with np.load(path) as raw:
        predictions=ideal_reference_predictions(raw)
        active=(raw['time']>=LEAD-1e-9)&(raw['time']<=LEAD+float(row['duration_s'])+1e-9)
        errors={}
        for name,pred in zip(('vertical','sphere','plane'),predictions):
            error=np.linalg.norm(pred[active]-raw['load'][active],axis=1)
            errors[f'reference_{name}_rmse_mm']=float(1000*np.sqrt(np.mean(error**2)))
            errors[f'reference_{name}_max_mm']=float(1000*error.max())
        return dict(name=row['name'],group=row['group'],heading=row['heading'],accel=row['accel'],
                    **{k:row[k] for k in ('vertical_rmse_mm','sphere_rmse_mm','plane_rmse_mm')},**errors)


def save(fig,path):
    fig.savefig(path.with_suffix('.png'),dpi=190,bbox_inches='tight',facecolor='white')
    fig.savefig(path.with_suffix('.pdf'),bbox_inches='tight',facecolor='white')
    plt.close(fig)


def direction_grid(rows,figures):
    angles=[0.,-45.,-90.,-135.,180.,90.]
    speeds=[.5,1.,2.,3.,4.]
    lookup={(float(r['accel']),float(r['heading'])):r for r in rows if r['group']=='scan'}
    panels=[('beta_peak_deg','Peak rod tilt (deg)','YlOrRd'),('load_tilt_peak_deg','Peak load tilt (deg)','YlOrRd'),
            ('relative_shift_peak_mm','Peak relative shift (mm)','YlGnBu'),('relative_rotation_peak_deg','Peak relative rotation (deg)','YlGnBu'),
            ('support_min_weight_ratio','Minimum vertical force / weight','viridis'),('plane_rmse_mm','1-DoF model RMSE (mm)','magma')]
    fig,axes=plt.subplots(2,3,figsize=(13.7,7.7),layout='constrained')
    for ax,(key,title,cmap) in zip(axes.flat,panels):
        matrix=np.array([[float(lookup[a,y][key]) for y in angles] for a in speeds])
        im=ax.imshow(matrix,origin='lower',aspect='auto',cmap=cmap)
        ax.set_xticks(range(len(angles)),['0','45','90','135','180','−90'])
        ax.set_yticks(range(len(speeds)),[f'{a:g}' for a in speeds]); ax.set_title(title,loc='left',weight='bold')
        ax.set_xlabel('Travel direction relative to heading (deg)'); ax.set_ylabel('Nominal acceleration (m/s²)')
        for i,j in np.ndindex(matrix.shape):
            rgb=np.array(im.cmap(im.norm(matrix[i,j]))[:3])
            luminance=rgb @ np.array([.2126,.7152,.0722])
            color='white' if luminance<.48 else 'black'
            ax.text(j,i,f'{matrix[i,j]:.2f}' if key=='support_min_weight_ratio' or key=='relative_shift_peak_mm' else f'{matrix[i,j]:.1f}',ha='center',va='center',fontsize=8,color=color)
        fig.colorbar(im,ax=ax,shrink=.8)
    fig.suptitle('G3 open-hook transport | paired 2 m straight trajectories',fontsize=15,weight='bold')
    save(fig,figures/'01_direction_acceleration')


def speed_comparison(rows,figures):
    fig,axes=plt.subplots(2,3,figsize=(12.6,7),layout='constrained')
    panels=[('beta_peak_deg','Peak rod tilt (deg)'),('load_tilt_peak_deg','Peak load tilt (deg)'),
            ('relative_rotation_peak_deg','Peak relative rotation (deg)'),('relative_shift_peak_mm','Peak relative shift (mm)'),
            ('support_min_weight_ratio','Minimum vertical force / weight'),('reference_peak_speed_mps','Reference peak speed (m/s)')]
    for ax,(key,title) in zip(axes.flat,panels):
        for g,linestyle in [('scan','--'),('speed_matched','-')]:
            for heading,color,label in [(0,COLORS[0],'forward'),(-90,COLORS[1],'lateral')]:
                subset=sorted((r for r in rows if r['group']==g and float(r['heading'])==heading),key=lambda r:float(r['accel']))
                ax.plot([float(r['reference_peak_accel_mps2']) for r in subset],[float(r[key]) for r in subset],ls=linestyle,marker='o',ms=4,color=color,label=f'{label}, {"fixed speed" if g=="speed_matched" else "quintic"}')
        ax.set_title(title,loc='left',weight='bold');ax.set_xlabel('Reference peak acceleration (m/s²)');ax.grid(alpha=.25)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=4,loc='outside lower center' if matplotlib.__version__.startswith('3.8') else 'lower center',bbox_to_anchor=(.5,-.04),frameon=False)
    fig.suptitle('Acceleration sensitivity at matched 0.7 m/s speed',fontsize=15,weight='bold')
    save(fig,figures/'02_fixed_speed_comparison')


def model_comparison(rows,figures):
    scans=[r for r in rows if r['group']=='scan']
    fig,axes=plt.subplots(2,2,figsize=(11,7.3),layout='constrained',sharex=True)
    for i,(heading,label) in enumerate([(0.,'Forward'),(-90.,'Lateral')]):
        subset=sorted((r for r in scans if float(r['heading'])==heading),key=lambda r:float(r['accel']))
        x=[float(r['accel']) for r in subset]
        for j,(prefix,subtitle) in enumerate([('','Measured carrier input'),('reference_','Planned carrier input')]):
            ax=axes[i,j]
            for key,c,name in zip(('vertical','sphere','plane'),COLORS,('Vertical','3-D pendulum','Rotating 1-DoF plane')):
                ax.plot(x,[float(r[f'{prefix}{key}_rmse_mm']) for r in subset],color=c,marker='o',ms=4,label=name)
            ax.set_title(f'{label} | {subtitle}',loc='left',weight='bold');ax.set_ylabel('Payload position RMSE (mm)');ax.set_yscale('log');ax.grid(alpha=.22,which='both')
            ax.set_xlabel('Nominal reference acceleration (m/s²)')
    axes[0,0].legend(loc='best',fontsize=8,frameon=False)
    fig.suptitle('Reduced-model prediction accuracy during the transport interval',fontsize=14,weight='bold')
    save(fig,figures/'03_model_prediction')


def trajectory_comparison(out,figures):
    fig,axes=plt.subplots(3,2,figsize=(11.6,9),layout='constrained')
    for col,name in enumerate(('a2_yaw+0','a2_yaw-90')):
        with np.load(out/'raw'/f'{name}.npz') as d:
            t=d['time'];q=d['q'];load=d['load']
            for key,c,label in [('load','black','MuJoCo load'),('q',COLORS[0],'Carrier CoM'),('vertical','#888888','Vertical'),('sphere',COLORS[1],'3-D pendulum'),('plane',COLORS[2],'1-DoF plane')]:
                p=d[key];axes[0,col].plot(p[:,0],p[:,2],label=label,color=c,ls='--' if key in ('vertical','sphere','plane') else '-',lw=1.5)
            axes[0,col].set_title('Forward' if col==0 else 'Lateral',loc='left',weight='bold');axes[0,col].set_xlabel('World x (m)');axes[0,col].set_ylabel('World z (m)');axes[0,col].set_aspect('equal',adjustable='box')
            axes[1,col].plot(t,np.rad2deg(d['beta']),label='Rod tilt',color=COLORS[0]);axes[1,col].plot(t,np.rad2deg(d['load_tilt']),label='Load tilt',color=COLORS[1]);axes[1,col].plot(t,np.rad2deg(abs(d['alpha'])),label='Hinge angle |α|',color=COLORS[2])
            axes[1,col].set_ylabel('Angle (deg)');axes[1,col].set_xlabel('Time (s)')
            relative=np.linalg.norm(d['relative']-d['relative'][0],axis=1)*1000
            axes[2,col].plot(t,relative,color=COLORS[1],label='Relative shift');axes[2,col].set_ylabel('Relative shift (mm)',color=COLORS[1]);axes[2,col].set_xlabel('Time (s)')
            ax=axes[2,col].twinx();ax.plot(d['contact_time'],d['contacts'][:,2]/(.0608*9.81),color=COLORS[0],alpha=.8,label='Vertical contact force / weight');ax.set_ylabel('Vertical force / weight',color=COLORS[0])
            for a in axes[1:,col]:a.axvspan(LEAD,LEAD+2.4,color='#dadde2',alpha=.25);a.grid(alpha=.25)
    axes[0,0].legend(fontsize=8,frameon=False,ncol=2);axes[1,0].legend(fontsize=8,frameon=False,ncol=2)
    fig.suptitle('Same 2 m / 2.40 s command, body heading changed by 90°',fontsize=15,weight='bold')
    save(fig,figures/'04_paired_trajectories')


def obstacle_comparison(out,figures):
    model=model_for(Case('geometry'))
    rows=read_csv(out/'obstacle_validation.csv')
    selected=[next(r for r in rows if r['category']==name) for name in ('refined_false_safe','false_blocked','both_overlap')]
    fig,axes=plt.subplots(2,len(selected),figsize=(14,6.8),layout='constrained')
    summaries=[]
    for j,row in enumerate(selected):
        x,y,h=[float(row[k]) for k in ('obstacle_x_m','obstacle_y_m','obstacle_height_m')]
        center=np.array([x,y,h/2]);half=np.array([.1,.1,h/2])
        with np.load(out/'raw'/f'{row["source_case"]}.npz') as free, np.load(out/'raw'/f'{row["name"]}.npz') as physical:
            box=int(free['box_index']); extent=model.geom_size[int(free['geom_ids'][box])];n=len(free['time'])
            level=np.broadcast_to(np.eye(3),(n,3,3))
            vertical=box_sat(free['vertical'],level,extent,center,half)
            actual=box_sat(free['geom_pos'][:,box],free['geom_R'][:,box],extent,center,half)
            physical_gap=box_sat(physical['geom_pos'][:,box],physical['geom_R'][:,box],extent,center,half)
            nominal_vertical=free['ref']+[0,0,-np.linalg.norm(free['load'][0]-free['q'][0])]
            nominal_gap=box_sat(nominal_vertical,level,extent,center,half)
            summaries.append({'category':row['category'],'nominal_reference_vertical_gap_m':float(nominal_gap.min()),'physical_run_payload_gap_m':float(physical_gap.min()),'physical_contact_count':int(row['obstacle_contact_steps'])})
            ax=axes[0,j];ax.plot(free['q'][:,0],free['q'][:,2],color=COLORS[0],label='CoM');ax.plot(free['load'][:,0],free['load'][:,2],color=COLORS[1],label='Free load center');ax.plot(free['vertical'][:,0],free['vertical'][:,2],ls='--',color='#777777',label='Vertical prediction');ax.plot(physical['load'][:,0],physical['load'][:,2],ls=':',color=COLORS[2],label='Physical obstacle run');ax.add_patch(plt.Rectangle((x-.1,0),.2,h,color='#aab0bc',alpha=.6));ax.set_xlim(-.15,2.35);ax.set_ylim(0,1.35);ax.set_xlabel('World x (m)');ax.set_ylabel('World z (m)');ax.set_title(row['category'].replace('_',' ').title()+f' | y={y:.2f} m',loc='left',weight='bold')
            ax=axes[1,j];ax.plot(free['time'],1000*vertical,color='#777777',ls='--',label='Vertical');ax.plot(free['time'],1000*actual,color=COLORS[1],label='Free actual OBB');ax.plot(physical['time'],1000*physical_gap,color=COLORS[2],ls=':',label='Physical OBB')
            hit=physical['contacts'][:,6]>0
            if np.any(hit):ax.scatter(physical['contact_time'][hit],np.zeros(hit.sum()),color='#b62525',s=7,label='MuJoCo collision',zorder=5)
            ax.axhline(0,color='black',lw=.7);ax.set_ylim((-15,80) if row['category']=='refined_false_safe' else (-120,360));ax.set_xlabel('Time (s)');ax.set_ylabel('Payload SAT gap (mm)');ax.grid(alpha=.25)
    axes[0,0].legend(fontsize=7,frameon=False);axes[1,0].legend(fontsize=7,frameon=False)
    fig.suptitle('Low obstacle: geometric prediction and independent physical-contact replay',fontsize=14,weight='bold')
    save(fig,figures/'05_obstacle_validation');write_csv(out/'obstacle_reference_check.csv',summaries)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,default=OUTPUT);parser.add_argument('--workers',type=int,default=8);args=parser.parse_args();out=args.output.resolve()
    figures=out/'figures';figures.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    rows=read_csv(out/'case_metrics.csv')
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        preds=list(pool.map(predict_job,[(r,out/'raw'/f'{r["name"]}.npz') for r in rows]))
    write_csv(out/'reference_model_metrics.csv',preds)
    direction_grid(rows,figures);speed_comparison(rows,figures);model_comparison(preds,figures)
    trajectory_comparison(out,figures);obstacle_comparison(out,figures)
    print(f'Wrote {len(preds)} reference-model comparisons and 5 figures to {out}',flush=True)


if __name__=='__main__':
    main()
