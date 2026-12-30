"""Sustained fresh-sample initial-state confirmation, independent of ROS."""
import math
import numpy as np


class InitialSteadyGate:
    def __init__(self, position_tolerance, velocity_tolerance, hold_s, max_sample_gap_s=.5):
        values = [position_tolerance,velocity_tolerance,hold_s,max_sample_gap_s]
        if not all(math.isfinite(x) for x in values) or min(values)<0 or max_sample_gap_s<=0:
            raise ValueError('Invalid steady-state gate settings')
        self.position_tolerance=position_tolerance;self.velocity_tolerance=velocity_tolerance
        self.hold_s=hold_s;self.max_gap=max_sample_gap_s
        self.since=None;self.last_stamps=None;self.last_update=None;self.samples=0

    def update(self,now,position_error,velocity_error,pose_stamp,velocity_stamp):
        if not math.isfinite(now) or not all(math.isfinite(s)for s in (pose_stamp,velocity_stamp)):
            self.since=None;self.samples=0;return False
        good=(np.all(np.isfinite(position_error)) and np.all(np.isfinite(velocity_error)) and
              np.linalg.norm(position_error)<=self.position_tolerance and
              np.linalg.norm(velocity_error)<=self.velocity_tolerance)
        if not good:
            self.since=None;self.samples=0;return False
        stamps=(pose_stamp,velocity_stamp)
        if self.last_stamps is not None:
            if min(stamps[i]-self.last_stamps[i] for i in (0,1))<0:
                self.since=None;self.samples=0;self.last_stamps=None
            elif not all(stamps[i]>self.last_stamps[i] for i in (0,1)):
                # Repeated cached telemetry never completes a hold interval.
                return False
        if self.last_update is not None and now-self.last_update>self.max_gap:
            self.since=None;self.samples=0
        self.last_stamps=stamps;self.last_update=now
        if self.since is None:self.since=now
        self.samples+=1
        return now-self.since>=self.hold_s
