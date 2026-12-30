"""Read-only magnetic-model and logged-input consistency at this trial's site.

No build, model edit, parameter write or flight. Interpolation reproduces the
four source-table corners at this positive latitude/longitude site; does not
claim a general implementation of the two libraries' boundary behaviour.
"""
import argparse
import csv
import json
from pathlib import Path
import re
import numpy as np
from .xy_tracking_analysis import sample,dump
from .estimator_validation_analysis import gazebo_quaternion_to_ned


def lookup(source,lat,lon):
    if not(0<=lat<50 and 0<=lon<170):raise ValueError('Site audit limited to positive interior coordinates')
    text=re.sub(r'/\*.*?\*/|//[^\n]*','',source.read_text(),flags=re.S);values={}
    for name in ['declination','inclination','strength']:
        block=re.search(name+r'_table\[[^;]*?\{(.*?)\};',text,re.S).group(1)
        table=np.array([int(x)for x in re.findall(r'-?\d+',block)]).reshape(-1,37)
        origin=-60 if len(table)==13 else -90
        lowerlat=np.floor(lat/10)*10;lowerlon=np.floor(lon/10)*10
        i=int((lowerlat-origin)/10);j=int((lowerlon+180)/10);a=(lat-lowerlat)/10;b=(lon-lowerlon)/10
        values[name]=float((1-a)*((1-b)*table[i,j]+b*table[i,j+1])+a*((1-b)*table[i+1,j]+b*table[i+1,j+1]))
    if len(table)==19:
        return dict(declination_deg=float(np.rad2deg(values['declination']*1e-4)),inclination_deg=float(np.rad2deg(values['inclination']*1e-4)),strength_gauss=values['strength']*1e-4)
    return dict(declination_deg=values['declination'],inclination_deg=values['inclination'],strength_gauss=values['strength']*.01)


def rotate(q,v):
    q=q/np.linalg.norm(q,axis=1)[:,None];u=q[:,1:]
    return v+2*np.cross(u,np.cross(u,v)+q[:,0,None]*v)


def analyze(root,px4):
    from pyulog import ULog
    root,px4=Path(root),Path(px4);result=json.loads((root/'analysis_final/estimator_validation.json').read_text())
    lat,lon,_=result['coordinates']['gazebo_home_lat_lon_alt']
    source1=px4/'Tools/sitl_gazebo/src/geo_mag_declination.cpp';source2=px4/'src/lib/ecl/geo_lookup/geo_magnetic_tables.hpp'
    values=dict(gazebo=lookup(source1,lat,lon),px4_ecl=lookup(source2,lat,lon),site_lat_lon=[lat,lon])
    values['declination_lookup_difference_deg']=values['px4_ecl']['declination_deg']-values['gazebo']['declination_deg']
    rows=list(csv.DictReader((root/'flight/gazebo_truth.csv').open()));gt=np.array([float(r['source_ros_s'])for r in rows])
    gq=gazebo_quaternion_to_ned(np.array([[float(r['q_'+k])for k in'xyzw']for r in rows]))
    u=ULog(result['ulog']);mag=next(a.data for a in u.data_list if a.name=='sensor_mag'and a.multi_id==0)
    attitude=next(a.data for a in u.data_list if a.name=='vehicle_attitude');bias=next(a.data for a in u.data_list if a.name=='estimator_sensor_bias'and a.multi_id==1)
    offset=result['clocks']['ros_minus_hrt_s'];lo,hi=[result['windows']['hover_late'][k]for k in ['ros_start_s','ros_end_s']]
    t=mag['timestamp']/1e6+offset;mask=(t>=lo)&(t<=hi);t=t[mask]
    measured=np.c_[mag['x'][mask],mag['y'][mask],mag['z'][mask]]
    trueq=sample(gt,gq,t);estimatedq=sample(attitude['timestamp']/1e6+offset,np.column_stack([attitude['q['+str(i)+']']for i in range(4)]),t)
    mbias=sample(bias['timestamp']/1e6+offset,np.column_stack([bias['mag_bias['+str(i)+']']for i in range(3)]),t)
    for label,q,m in [('true_attitude_raw_mag',trueq,measured),('estimated_attitude_raw_mag',estimatedq,measured),('estimated_attitude_corrected_mag',estimatedq,measured-mbias)]:
        world=rotate(q,m);decl=np.rad2deg(np.arctan2(world[:,1],world[:,0]));incl=np.rad2deg(np.arctan2(world[:,2],np.linalg.norm(world[:,:2],axis=1)))
        values[label]=dict(samples=len(t),declination_mean_deg=float(decl.mean()),declination_std_deg=float(decl.std()),inclination_mean_deg=float(incl.mean()),strength_mean_gauss=float(np.linalg.norm(world,axis=1).mean()))
    values['mag_device_id']=int(mag['device_id'][0]);values['active_ekf_mag_device_id']=int(bias['mag_device_id'][0])
    values['limits']='Source-table discrepancy and logged-input support only; does not identify the whole yaw, roll or Vy bias. Nothing was changed.'
    dump(root/'MAGNETIC_INPUT_AUDIT.json',values);print(json.dumps(values,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('--px4',type=Path,default=Path('/home/sx/PX4-Autopilot'))
    a=p.parse_args();analyze(a.directory,a.px4)
