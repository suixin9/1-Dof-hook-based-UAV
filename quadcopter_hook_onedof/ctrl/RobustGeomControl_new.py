import numpy as np
from scipy.spatial.transform import Rotation

from quadcopter_hook_onedof.ctrl.RobustGeomControl import RobustGeomControl


class RobustGeomControlNew(RobustGeomControl):
    """Robust geometric controller with layered force compensation."""

    def __init__(self, model, data, drone_type='cf2', force_lpf_cutoff_hz=5.0, force_clip_n=np.inf):
        super().__init__(model, data, drone_type=drone_type)
        self.force_lpf_cutoff_hz = float(force_lpf_cutoff_hz)
        self.force_clip_n = float(force_clip_n)
        self.ctrl_dt = 0.01
        self.force_ff_gain_xy = 0.35
        self.force_ff_gain_z = 0.0

        self.bias_alpha = 0.002
        self.force_bias = np.zeros(3)

        # Keep a simple ramp-in to avoid abrupt transient at hook-up.
        self.mount_force_threshold_n = 0.05
        self.comp_delay_s = 0.0
        self.comp_ramp_s = 0.15
        self._mount_timer_s = 0.0

        self._force_est_filt = np.zeros(3)
        self.enable_z_comp = True
        self.k_theta = 2.0
        self.k_thetad = 0.4
        self.last_force_used = np.zeros(3)
        self.last_force_comp = np.zeros(3)
        self.last_swing_comp = np.zeros(3)
        self.last_comp_scale = 0.0

    def reset(self):
        super().reset()
        self._force_est_filt = np.zeros(3)
        self.force_bias = np.zeros(3)
        self._mount_timer_s = 0.0
        self.last_force_used = np.zeros(3)
        self.last_force_comp = np.zeros(3)
        self.last_swing_comp = np.zeros(3)
        self.last_comp_scale = 0.0

    def _lowpass_force(self, f_est):
        if self.force_lpf_cutoff_hz <= 0:
            return f_est
        tau = 1.0 / (2.0 * np.pi * self.force_lpf_cutoff_hz)
        alpha = self.ctrl_dt / (tau + self.ctrl_dt)
        self._force_est_filt = self._force_est_filt + alpha * (f_est - self._force_est_filt)
        return self._force_est_filt

    def _compute_comp_scale(self, f_est):
        if np.linalg.norm(f_est) > self.mount_force_threshold_n:
            self._mount_timer_s += self.ctrl_dt
        else:
            self._mount_timer_s = max(0.0, self._mount_timer_s - self.ctrl_dt)

        if self._mount_timer_s <= self.comp_delay_s:
            return 0.0
        return np.clip((self._mount_timer_s - self.comp_delay_s) / self.comp_ramp_s, 0.0, 1.0)

    def process_force(self, f_raw, phase="transport", theta=None, theta_dot=None, vel=None):
        f = self._lowpass_force(np.asarray(f_raw, dtype=float).reshape(3))

        stable = True
        if theta is not None:
            stable = stable and abs(theta) < np.deg2rad(3.0)
        if theta_dot is not None:
            stable = stable and abs(theta_dot) < 0.2
        if vel is not None:
            stable = stable and np.linalg.norm(vel) < 0.3

        if phase in ("free_flight", "pre_contact") and stable:
            self.force_bias = self.force_bias + self.bias_alpha * (f - self.force_bias)

        f_dyn = f - self.force_bias

        if phase in ("lift", "transport") and self.enable_z_comp:
            f_used = np.array([f_dyn[0], 0.0, f_dyn[2]])
        else:
            f_used = np.array([f_dyn[0], 0.0, 0.0])

        if np.isfinite(self.force_clip_n):
            return np.clip(f_used, -self.force_clip_n, self.force_clip_n)
        return f_used

    def compute_pos_control(self,
                            cur_pos,
                            cur_quat,
                            cur_vel,
                            cur_ang_vel,
                            target_pos,
                            target_rpy=np.zeros(3),
                            target_vel=np.zeros(3),
                            target_acc=np.zeros(3),
                            target_rpy_rates=np.zeros(3),
                            estimated_external_force=None,
                            theta=None,
                            theta_dot=None,
                            phase="transport"):
        pos_e = cur_pos - target_pos
        vel_e = cur_vel - target_vel
        target_yaw = target_rpy[2]
        self.int_pos_e = self.int_pos_e + self.dt * pos_e
        self.int_pos_e = np.clip(self.int_pos_e, -0.5, 0.5)

        A_pos = -self.k_r * pos_e - self.k_v * vel_e - self.k_i * self.int_pos_e + \
            self.mass * self.gravity * np.array([0, 0, 1]) + self.mass * target_acc + self._mu_r(pos_e, vel_e)

        A_force = np.zeros(3)

        if estimated_external_force is not None:
            f_used = self.process_force(
                estimated_external_force,
                phase=phase,
                theta=theta,
                theta_dot=theta_dot,
                vel=cur_vel,
            )
            scale = self._compute_comp_scale(f_used)
            gain = np.array([self.force_ff_gain_xy, self.force_ff_gain_xy, self.force_ff_gain_z])
            A_force = -scale * gain * f_used
            self.last_force_used = f_used
            self.last_comp_scale = scale

        A_swing = np.zeros(3)
        if theta is not None and theta_dot is not None and phase in ("lift", "transport"):
            A_swing[0] = -self.k_theta * theta - self.k_thetad * theta_dot

        self.last_force_comp = A_force
        self.last_swing_comp = A_swing
        A = A_pos + A_force + A_swing

        r3 = A / np.linalg.norm(A)
        if np.abs(target_yaw) < 1e-3:
            cross_temp = self._my_cross(r3)
            r2 = cross_temp / np.linalg.norm(cross_temp)
            r1 = self._my_cross_2(r2, r3)
        else:
            cross_temp = np.cross(r3, np.array([np.cos(target_yaw), np.sin(target_yaw), 0]))
            r2 = cross_temp / np.linalg.norm(cross_temp)
            r1 = np.cross(r2, r3)
        target_rotation = np.array([r1, r2, r3]).transpose()

        cur_quat = np.roll(cur_quat, -1)
        cur_rotation = Rotation.from_quat(cur_quat).as_matrix()
        rot_e = 0.5 * self._veemap(np.dot(target_rotation.transpose(), cur_rotation)
                                   - np.dot(cur_rotation.transpose(), target_rotation))
        if np.isnan(np.sum(rot_e)):
            rot_e = np.zeros(3)
        ang_vel_e = cur_ang_vel - np.dot(np.dot(cur_rotation.transpose(), target_rotation), target_rpy_rates)
        target_torques = -self.k_R * rot_e - self.k_w * ang_vel_e + np.cross(cur_ang_vel,
                                                                              np.dot(self.inertia, cur_ang_vel)) \
                         - self.inertia @ self._mu_R(cur_quat, cur_ang_vel, rot_e, ang_vel_e)
        thrust = np.dot(A, np.dot(cur_rotation, np.array([0, 0, 1])))

        ctrl = np.zeros(4)
        ctrl[0] = np.clip(thrust, 0, self.model.actuator_ctrlrange[0, 1])
        ctrl[1:4] = target_torques
        return ctrl


# Backward-friendly class name for direct imports
class RobustGeomControl(RobustGeomControlNew):
    pass
