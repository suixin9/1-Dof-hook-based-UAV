"""Legacy 3D command window used by the Phase-2C baseline experiment.

The realized capture state is defined separately as the 4D descriptor in
``planning.capture_region``. These command bounds are not a capture-state model.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CaptureCommand:
    dp_z: float
    vn: float
    vt: float

    def as_array(self):
        return np.array([self.dp_z, self.vn, self.vt], dtype=float)


@dataclass(frozen=True)
class CaptureWindow:
    dp_z_bounds: tuple = (-0.010, 0.010)
    vn_bounds: tuple = (0.5, 0.9)
    vt_bounds: tuple = (0.13, 0.17)

    def __post_init__(self):
        for name, bounds in (
            ("dp_z", self.dp_z_bounds),
            ("vn", self.vn_bounds),
            ("vt", self.vt_bounds),
        ):
            if len(bounds) != 2 or not np.isfinite(bounds).all() or bounds[0] >= bounds[1]:
                raise ValueError(f"Invalid {name} capture-window bounds: {bounds}")

    @property
    def lower(self):
        return np.array([self.dp_z_bounds[0], self.vn_bounds[0], self.vt_bounds[0]], dtype=float)

    @property
    def upper(self):
        return np.array([self.dp_z_bounds[1], self.vn_bounds[1], self.vt_bounds[1]], dtype=float)

    def center(self):
        values = 0.5 * (self.lower + self.upper)
        return CaptureCommand(dp_z=float(values[0]), vn=float(values[1]), vt=float(values[2]))

    def contains(self, command):
        values = command.as_array()
        return bool(np.all(values >= self.lower) and np.all(values <= self.upper))

    def clip(self, command):
        values = np.clip(command.as_array(), self.lower, self.upper)
        return CaptureCommand(dp_z=float(values[0]), vn=float(values[1]), vt=float(values[2]))

    def normalized_margin(self, command):
        """Minimum distance to a window face, normalized to 1 at the center."""
        values = command.as_array()
        half_width = 0.5 * (self.upper - self.lower)
        center = 0.5 * (self.lower + self.upper)
        margin = float(np.min(1.0 - np.abs(values - center) / half_width))
        return 0.0 if abs(margin) < 1e-12 else margin


PHASE2C_CAPTURE_WINDOW = CaptureWindow()


def capture_velocity_from_command(command, normal_world, tangent_world):
    normal_world = np.asarray(normal_world, dtype=float)
    tangent_world = np.asarray(tangent_world, dtype=float)
    normal_world /= max(np.linalg.norm(normal_world), 1e-9)
    tangent_world = tangent_world - np.dot(tangent_world, normal_world) * normal_world
    tangent_world /= max(np.linalg.norm(tangent_world), 1e-9)
    return command.vn * normal_world + command.vt * tangent_world
