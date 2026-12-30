"""Asymmetric seventh-degree boundaries and analytic derivative diagnostics."""
from math import comb

import numpy as np
from scipy.interpolate import BPoly

from quadcopter_hook_onedof.planning.phase1_geometry import VERTICAL
from quadcopter_hook_onedof.planning.phase22_approx import row_dot


def rest_to_terminal_tip(duration, initial_position, terminal_pva):
    """Build a degree-seven Bernstein polynomial with start PVAJS and end PVA."""
    initial_position = np.asarray(initial_position, dtype=float)
    terminal_pva = np.asarray(terminal_pva, dtype=float)
    if (initial_position.shape != (3,) or terminal_pva.shape != (3, 3) or
            not np.all(np.isfinite(initial_position)) or not np.all(np.isfinite(terminal_pva)) or
            not np.isfinite(duration) or duration <= 0):
        raise ValueError("Provide a finite start position, terminal PVA and positive duration")
    start = np.vstack((initial_position, np.zeros((4, 3))))
    return BPoly.from_derivatives([0, duration], [start, terminal_pva], extrapolate=False)


def polynomial_derivatives(polynomial, time, order=6):
    """Evaluate analytic derivatives from position through the requested order."""
    return np.stack([polynomial(time, nu=i) for i in range(order + 1)])


def com_higher_derivatives(geometry, tip_derivatives, gravity):
    """Differentiate the full Approx displacement through CoM snap.

    Tip derivatives through order six supply w=a_H+g*e_z and its first four
    derivatives. Differentiate |w|²=r² and w=-r*l recursively.
    """
    w = np.asarray(tip_derivatives[2:7], dtype=float).copy()
    if w.ndim != 3 or w.shape[0] != 5 or w.shape[2] != 3 or not np.all(np.isfinite(w)):
        raise ValueError("Finite tip derivatives through order six are required")
    w[0] += gravity * VERTICAL
    norm = np.linalg.norm(w[0], axis=1)
    if np.any(norm <= 1e-7):
        raise ValueError("Rod direction is undefined at near-zero apparent acceleration")
    r = [norm]
    rod = [-w[0] / norm[:, None]]
    for order in range(1, 5):
        square = sum(comb(order, k) * row_dot(w[k], w[order - k]) for k in range(order + 1))
        lower = sum(comb(order, k) * r[k] * r[order - k] for k in range(1, order))
        r.append((square - lower) / (2 * norm))
        product = sum(comb(order, k) * r[k][:, None] * rod[order - k] for k in range(1, order + 1))
        rod.append((-w[order] - product) / norm[:, None])
    l = np.asarray(rod)
    tangent = np.stack((-l[..., 2], np.zeros_like(l[..., 0]), l[..., 0]), axis=-1)
    dx, _, dz = geometry.tip_offset
    return tip_derivatives[:5] - (geometry.length - dz) * l - dx * tangent
