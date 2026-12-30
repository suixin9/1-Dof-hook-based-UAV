from dataclasses import dataclass

import numpy as np


CAPTURE_STATE_FEATURES = (
    "xi_sigma_dp_z",
    "xi_sigma_vn",
    "xi_sigma_vt",
    "sigma_beta",
)

CAPTURE_STATE_LABELS = (
    r"$\Delta p_{z,\Sigma}$",
    r"$v_{n,\Sigma}$",
    r"$v_{t,\Sigma}$",
    r"$\beta_\Sigma$",
)


@dataclass(frozen=True)
class CaptureState4D:
    dp_z: float
    vn: float
    vt: float
    beta: float

    def as_array(self):
        return np.array([self.dp_z, self.vn, self.vt, self.beta], dtype=float)

    @classmethod
    def from_mapping(cls, values, require_finite=True):
        state = cls(*(float(values[key]) for key in CAPTURE_STATE_FEATURES))
        if require_finite and not np.isfinite(state.as_array()).all():
            raise ValueError(f"Non-finite realized capture state: {state}")
        return state

