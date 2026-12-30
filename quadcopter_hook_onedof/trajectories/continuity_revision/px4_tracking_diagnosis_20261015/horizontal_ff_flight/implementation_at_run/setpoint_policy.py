"""Optional horizontal acceleration FF for a separate verified SITL diagnosis.

Default is unchanged P+V (mask2496). Only playback, not initialization, can
enable XY acceleration (mask2304). No force mode or vertical acceleration FF.
"""
import numpy as np


def validate_feedforward(mode):
    if mode not in ('none','horizontal'):
        raise ValueError('Acceleration feedforward must be none or horizontal')


def position_target_policy(mode,trajectory_time,acceleration):
    validate_feedforward(mode)
    enabled=mode=='horizontal' and trajectory_time>=0
    return (2304,np.asarray(acceleration)*[1,1,0]) if enabled else (2496,np.zeros(3))
