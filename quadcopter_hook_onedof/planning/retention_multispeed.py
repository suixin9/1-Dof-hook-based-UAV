from dataclasses import dataclass

import numpy as np


APPROACH_SPEEDS = (1.25, 1.50, 1.75)
DP_Z_LEVELS = tuple(np.linspace(-0.010, 0.010, 5))
PITCH_LEVELS_DEG = (0.0, -10.0, -15.0, -20.0, -30.0, -40.0)
YAW_LEVELS_DEG = (-8.0, 0.0, 8.0)
TRAIN_NOMINALS_PER_SPEED = 20
TRAIN_REPEATS = 8
TRAINING_PERTURBATION_SEED = 20261008


@dataclass(frozen=True)
class SpeedPreservingCommand:
    approach_speed: float
    dp_z: float
    pitch_deg: float
    yaw_deg: float

    def capture_velocity(self):
        pitch = np.deg2rad(self.pitch_deg)
        yaw = np.deg2rad(self.yaw_deg)
        direction = np.array([
            np.cos(pitch) * np.cos(yaw),
            np.cos(pitch) * np.sin(yaw),
            np.sin(pitch),
        ])
        return float(self.approach_speed) * direction

    def key(self):
        return (
            round(float(self.approach_speed), 8),
            round(float(self.dp_z), 8),
            round(float(self.pitch_deg), 8),
            round(float(self.yaw_deg), 8),
        )


def generate_speed_preserving_candidates():
    return [
        SpeedPreservingCommand(speed, dp_z, pitch, yaw)
        for speed in APPROACH_SPEEDS
        for dp_z in DP_Z_LEVELS
        for pitch in PITCH_LEVELS_DEG
        for yaw in YAW_LEVELS_DEG
    ]
