"""Named-column C5 CSV playback, consistent Hermite p/v/a, separate braking.

NumPy only, usable with ROS Noetic's system Python. Does not alter source CSV.
All configurable limits are SITL experiment limits, never hardware ratings.
"""
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

PACKAGE=Path(__file__).resolve().parents[1]
DEFAULT_CSV=PACKAGE/'trajectories/continuity_revision/revised_success/hook_tip_reference.csv'
DEFAULT_CONFIG=Path(__file__).with_name('precontact_config.json')
OUTPUT=PACKAGE/'trajectories/continuity_revision/px4_precontact_20261014'
REQUIRED=('t','x','y','z','vx','vy','vz','ax','ay','az','yaw')


def sha256(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Segment:
    """Normalized polynomial coefficients; all returned derivatives use seconds."""
    def __init__(self,coefficients,duration):
        self.c=np.asarray(coefficients,dtype=float);self.duration=float(duration)
        if self.duration<=0 or not np.all(np.isfinite(self.c)):raise ValueError('Invalid segment')

    @classmethod
    def hermite(cls,p0,v0,a0,p1,v1,a1,duration,j0=None,j1=None):
        T=float(duration);known=[np.asarray(p0),T*np.asarray(v0),T*T*np.asarray(a0)/2]
        if j0 is not None and j1 is not None:known.append(T**3*np.asarray(j0)/6)
        order=len(known);degree=2*order-1
        target=np.array([p1,T*np.asarray(v1),T*T*np.asarray(a1)]+([T**3*np.asarray(j1)]if order==4 else[]))
        matrix=np.array([[math.factorial(k)/math.factorial(k-d)for k in range(order,degree+1)]for d in range(order)])
        residual=target.copy()
        for d in range(order):
            for k in range(d,order):residual[d]-=math.factorial(k)/math.factorial(k-d)*known[k]
        return cls(np.vstack((known,np.linalg.solve(matrix,residual))),T)

    def evaluate(self,time):
        u=np.clip(np.asarray(time,dtype=float)/self.duration,0,1)
        values=[];c=self.c.copy()
        for d in range(4):
            value=np.zeros(u.shape+(3,))
            for coeff in c[::-1]:value=value*u[...,None]+coeff
            values.append(value/self.duration**d)
            c=np.arange(1,len(c))[:,None]*c[1:]
        return values

    def critical_times(self):
        """Axis position extrema and vector speed/acceleration extrema."""
        candidates=[0.,1.]
        for axis in range(3):
            c=self.c[:,axis];d=np.arange(1,len(c))*c[1:]
            candidates.extend(self.real_roots(d))
        for order in(1,2):
            c=self.c.copy()
            for _ in range(order):c=np.arange(1,len(c))[:,None]*c[1:]
            if len(c)==0:continue
            squared=np.zeros(2*len(c)-1)
            for axis in range(3):
                product=np.polynomial.polynomial.polymul(c[:,axis],c[:,axis]);squared[:len(product)]+=product
            candidates.extend(self.real_roots(np.arange(1,len(squared))*squared[1:]))
        return np.unique(np.r_[candidates,np.linspace(0,1,21)])*self.duration

    @staticmethod
    def real_roots(c):
        if not np.any(c):return []
        roots=np.polynomial.polynomial.polyroots(c)
        return [float(r.real)for r in roots if abs(r.imag)<1e-7 and 0<r.real<1]


class PrecontactReference:
    def __init__(self,csv_path=DEFAULT_CSV,config=None):
        self.path=Path(csv_path);self.config=json.loads(DEFAULT_CONFIG.read_text())if config is None else config
        with self.path.open(newline='')as f:
            reader=csv.DictReader(f)
            if not set(REQUIRED)<=set(reader.fieldnames or[]):raise ValueError('Missing named CoM columns')
            rows=list(reader)
        self.rows=rows;data=np.array([[float(r[k])for k in REQUIRED]for r in rows])
        if not np.all(np.isfinite(data))or len(data)<3:raise ValueError('Nonfinite or insufficient samples')
        t=data[:,0]
        if t[0]!=0 or np.any(np.diff(t)<=0):raise ValueError('CSV time must start at zero and strictly increase')
        contact_values=np.array([float(r['t_contact'])for r in rows])if 't_contact'in rows[0]else np.array([self.config['virtual_contact_time_s']])
        # Playback cutoff and virtual analysis marker are independent. Moving
        # the marker must never move the braking splice or reduce capture speed.
        self.contact=float(self.config.get('precontact_end_time_s')or contact_values[0])
        self.marker_time=float(self.config.get('virtual_contact_time_s')if self.config.get('virtual_contact_time_s')is not None else self.contact)
        if not 0<=self.marker_time<=self.contact:raise ValueError('Virtual marker must be within the precontact interval')
        if np.ptp(contact_values)>1e-9:raise ValueError('Inconsistent planned contact metadata')
        index=int(np.argmin(abs(t-self.contact)))
        if abs(t[index]-self.contact)>1e-8:raise ValueError('Precontact end must match a source sample')
        if 'phase_id'in rows[0]and any(int(r['phase_id'])>1 for r in rows[:index]):raise ValueError('Precontact includes loaded phase')
        self.t=t[:index+1];self.source=data[:index+1]
        yaw=data[:index+1,10]
        if np.ptp(np.unwrap(yaw))>1e-8:raise ValueError('First release supports fixed yaw only')
        angle=math.radians(self.config['enu_yaw_deg']);self.rotation=np.array([[math.cos(angle),-math.sin(angle),0],[math.sin(angle),math.cos(angle),0],[0,0,1.]])
        self.offset=np.asarray(self.config['enu_offset_m'],dtype=float);self.yaw=float(yaw[0]+angle)
        p=data[:index+1,1:4];v=data[:index+1,4:7];a=data[:index+1,7:10]
        jerk=np.array([[float(r[k])for k in('jx','jy','jz')]for r in rows[:index+1]])if all(k in rows[0]for k in('jx','jy','jz'))else None
        self.segments=[]
        for i,T in enumerate(np.diff(self.t)):
            seg=Segment.hermite(p[i],v[i],a[i],p[i+1],v[i+1],a[i+1],T,
                                None if jerk is None else jerk[i],None if jerk is None else jerk[i+1])
            self.segments.append(seg)
        # Separate deceleration: retain 1.5m/s at virtual contact, then coast,
        # brake with C3 junctions to stationary endpoint. No lifting reference.
        if np.linalg.norm(a[-1])>1e-7 or(jerk is not None and np.linalg.norm(jerk[-1])>1e-6):
            raise ValueError('Braking splice requires zero acceleration/jerk; no implicit smoothing')
        coast=float(self.config['coast_after_virtual_contact_s']);T=float(self.config['brake_duration_s'])
        if coast<=0 or T<=0:raise ValueError('Positive forward coast and brake duration required')
        if v[-1,0]<=0:raise ValueError('Expected forward capture reference')
        self.coast=Segment(np.vstack([p[-1],v[-1]*coast]),coast)
        # Integral of v0*(1-10u^3+15u^4-6u^5), endpoint displacement=v0*T/2.
        c=np.zeros((7,3));c[0]=p[-1]+v[-1]*coast;c[1]=v[-1]*T
        c[4]=-2.5*v[-1]*T;c[5]=3*v[-1]*T;c[6]=-v[-1]*T
        self.brake=Segment(c,T);self.brake_start=self.contact+coast
        self.duration=self.brake_start+T
        self.marker_position=self.config.get('virtual_contact_position_enu_m')
        if self.marker_position is not None:
            self.marker_position=np.asarray(self.marker_position,dtype=float)
            if self.marker_position.shape!=(3,)or not np.all(np.isfinite(self.marker_position)):raise ValueError('Invalid virtual marker position')
        self.validation=self.validate()

    def evaluate(self,time):
        time=float(time)
        if not math.isfinite(time):raise ValueError('Nonfinite playback time')
        if time<=self.contact:
            i=min(len(self.segments)-1,max(0,np.searchsorted(self.t,time,side='right')-1))
            values=self.segments[i].evaluate(time-self.t[i]);phase='c5_precontact'
        elif time<self.brake_start:values=self.coast.evaluate(time-self.contact);phase='forward_coast'
        elif time<self.duration:values=self.brake.evaluate(time-self.brake_start);phase='continuous_brake'
        else:
            values=self.brake.evaluate(self.brake.duration);values[1:]=[np.zeros(3)for _ in range(3)];phase='terminal_hold'
        p,v,a,j=[self.rotation@x for x in values];p+=self.offset
        return dict(position=p,velocity=v,acceleration=a,jerk=j,yaw=self.yaw,phase=phase)

    def validate(self):
        limits=self.config['simulation_limits'];all_values=[]
        for seg in [*self.segments,self.coast,self.brake]:
            values=np.array(seg.evaluate(seg.critical_times()))
            values=np.einsum('ij,dnj->dni',self.rotation,values);values[0]+=self.offset
            all_values.append(values)
        arr=np.concatenate(all_values,axis=1);p,v,a,j=arr
        lower=np.asarray(limits['xyz_min_m']);upper=np.asarray(limits['xyz_max_m'])
        if np.any(p<lower-1e-8)or np.any(p>upper+1e-8):raise ValueError('Reference/deceleration exceeds simulation space')
        vmax=float(np.linalg.norm(v,axis=1).max());amax=float(np.linalg.norm(a,axis=1).max())
        if vmax>limits['speed_mps']+1e-8 or amax>limits['acceleration_mps2']+1e-8:raise ValueError('Simulation speed/acceleration constraint exceeded')
        knot_errors=[]
        for left,right in zip([*self.segments,self.coast,self.brake],[*self.segments[1:],self.coast,self.brake]):
            x=left.evaluate(left.duration);y=right.evaluate(0)
            knot_errors.append([float(np.linalg.norm(xx-yy))for xx,yy in zip(x,y)])
        if np.max(np.array(knot_errors)[:,:3])>1e-7:raise ValueError('PVA discontinuity')
        contact=self.evaluate(self.contact);terminal=self.evaluate(self.duration);marker=self.evaluate(self.marker_time)
        marker_position=marker['position']if self.marker_position is None else self.marker_position
        return dict(csv_sha256=sha256(self.path),source_rows=len(self.rows),used_rows=len(self.t),
            source_dt_min_s=float(np.diff(self.source[:,0]).min()),source_dt_max_s=float(np.diff(self.source[:,0]).max()),
            precontact_end_time_s=self.contact,virtual_contact_time_s=self.marker_time,virtual_contact_position_enu=marker_position.tolist(),
            virtual_contact_velocity_enu=marker['velocity'].tolist(),duration_s=self.duration,
            xyz_min_m=p.min(axis=0).tolist(),xyz_max_m=p.max(axis=0).tolist(),
            peak_speed_mps=vmax,peak_acceleration_mps2=amax,peak_jerk_mps3=float(np.linalg.norm(j,axis=1).max()),
            boundary_jump_max_pvaj=np.max(knot_errors,axis=0).tolist(),
            stopping_displacement_enu=(terminal['position']-contact['position']).tolist(),
            interpolation='septic Hermite p/v/a/j when available, quintic p/v/a otherwise; velocity is derivative of interpolated position',
            limits_kind='explicit SITL experiment envelope, not measured real-UAV capability',
            acceleration_feedforward=False)


def export_dry_run(out=OUTPUT,rate=100):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);ref=PrecontactReference()
    times=np.arange(int(np.floor(ref.duration*rate))+1)/rate
    if abs(times[-1]-ref.duration)>1e-10:times=np.r_[times,ref.duration]
    with(out/f'dry_run_{rate}hz.csv').open('w',newline='')as f:
        w=csv.writer(f);w.writerow(['trajectory_time','x','y','z','vx','vy','vz','ax','ay','az','yaw','phase'])
        for t in times:
            r=ref.evaluate(t);w.writerow([t,*r['position'],*r['velocity'],*r['acceleration'],r['yaw'],r['phase']])
    (out/'reference_validation.json').write_text(json.dumps(ref.validation,indent=2)+'\n')
    return ref


if __name__=='__main__':
    for rate in(50,100):export_dry_run(rate=rate)
