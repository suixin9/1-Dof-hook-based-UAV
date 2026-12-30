"""Integrate planar HT-PVA rod error models using the frozen Phase 2.4 reference."""

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from scipy.integrate import solve_ivp, trapezoid
from scipy.linalg import eigvalsh
from scipy.optimize import minimize_scalar

from analyze_ht_pva_stability import (
    DISTANCES, OUTPUT as STAGE1, ROOT, SOURCE, evaluate_reference, plt,
    reference_coefficients, sha256,
)
from quadcopter_hook_onedof.planning.hook_tip_continuous import HermiteSegment
from quadcopter_hook_onedof.planning.phase1_geometry import HookGeometry


OUTPUT = ROOT / "tests/results/ht_pva_stability_stage2_20261207"
EPSILON = 0.27400455
PRIMARY = 0.75
MODELS = ("M1", "M2", "M3")
SOLVER_SETTINGS = (
    (0.04, 1e-8, 1e-10),
    (0.04, 1e-12, 1e-14),
    (0.02, 1e-12, 1e-14),
    (0.01, 1e-12, 1e-14),
)


@dataclass
class Reference:
    distance: float
    time: np.ndarray
    segment: HermiteSegment
    geometry: HookGeometry
    audit: dict
    drone_mass: float

    @classmethod
    def load(cls, row, geometry, audit, drone_mass):
        path = SOURCE / row["source_file"]
        if sha256(path) != row["source_sha256"]:
            raise ValueError(f"Phase 2.4 archive hash mismatch for {path}")
        with np.load(path) as data:
            time = data["time"]
            tip = data["tip_all_derivatives"]
            segment = HermiteSegment("HT-PVA", time[-1], tip[:3, 0], tip[:3, -1])
            reference = cls(float(row["distance_m"]), time, segment, geometry, audit, drone_mass)
            actual = reference.evaluate(time)
            for key in ("beta", "beta_rate", "beta_acc"):
                np.testing.assert_allclose(actual[key], -data[key], atol=1e-11, rtol=0)
            np.testing.assert_allclose(actual["com_acc"], data["com_acc"], atol=1e-11, rtol=0)
            np.testing.assert_allclose(actual["tip_pos"], data["tip_pos"], atol=1e-11, rtol=0)
        stage1 = np.genfromtxt(STAGE1 / f"d{reference.distance:.2f}_reference.csv",
                              names=True, delimiter=",")
        np.testing.assert_array_equal(stage1["time_s"], time)
        for key, historic, sign in (
                ("kp", "k_p_kinematic_per_s2", 1),
                ("kp_dot", "k_p_dot_per_s3", 1),
                ("rho", "reference_equation_residual_rad_per_s2", -1)):
            np.testing.assert_allclose(actual[key], sign * stage1[historic], atol=1e-11, rtol=0)
        initial_geometry = actual["com_pos"] + reference.tip_arm(actual["beta"])
        np.testing.assert_allclose(initial_geometry, actual["tip_pos"], atol=1e-11, rtol=0)
        return reference

    def evaluate(self, time):
        kd, g, length = (self.audit[key] for key in ("k_d_per_s", "gravity_mps2", "l_m"))
        plan = evaluate_reference(self.segment, time, self.geometry, self.drone_mass, self.audit)
        coeff = reference_coefficients(plan, self.audit)
        beta, beta_rate, beta_acc = (-plan[key] for key in ("beta", "beta_rate", "beta_acc"))
        ax, az = plan["com_acc"][:, [0, 2]].T
        a, b = (g + az) / length, ax / length
        f = a * np.sin(beta) - b * np.cos(beta)
        kp = a * np.cos(beta) + b * np.sin(beta)
        theta_rate = coeff["theta_m_dot_rad_per_s"]
        rho = beta_acc + kd * (beta_rate - theta_rate) + f
        kp_dot = coeff["k_p_dot_per_s3"]
        return {**plan, "beta": beta, "beta_rate": beta_rate, "beta_acc": beta_acc,
                "f": f, "kp": kp, "kp_dot": kp_dot, "theta_rate": theta_rate,
                "rho": rho, "a": a, "b": b, "margin": EPSILON * kp - kp_dot / 2}

    def at(self, time):
        # The shared analytic reference evaluator needs two increasing nodes.
        duration = self.time[-1]
        if time < duration:
            nodes, index = np.array([time, duration]), 0
        else:
            nodes, index = np.array([0., duration]), 1
        return {key: value[index] for key, value in self.evaluate(nodes).items()
                if key in ("beta", "beta_rate", "beta_acc", "f", "kp", "kp_dot",
                           "theta_rate", "rho", "a", "b", "margin")}

    def tip_arm(self, beta):
        x, y, z = self.geometry.tip_offset - [0., 0., self.geometry.length]
        sin_beta, cos_beta = np.sin(beta), np.cos(beta)
        return np.stack((x * cos_beta + z * sin_beta, y + np.zeros_like(beta),
                         -x * sin_beta + z * cos_beta), axis=-1)


def perturbations(distance):
    def case(name, family, angle_deg, rate):
        return {"case": name, "family": family, "initial_angle_deg": angle_deg,
                "initial_rate_rad_per_s": rate}

    cases = [case("zero", "zero", 0, 0.)]
    if distance == PRIMARY:
        cases.extend(case(f"angle_{angle:+d}", "angle", angle, 0.) for angle in (-5, -3, -1, 1, 3, 5))
        cases.extend(case(f"rate_{rate:+.1f}", "rate", 0, rate) for rate in (-.5, -.3, -.1, .1, .3, .5))
    return cases


def initial_values(cases):
    return np.array([[np.radians(c["initial_angle_deg"]), c["initial_rate_rad_per_s"]] for c in cases])


def integrate(ref, cases, resolution, envelope=None):
    """Integrate Models 1–2 in error coordinates and Model 3 in absolute coordinates."""
    initial = initial_values(cases)
    endpoints = ref.at(0.)
    absolute_initial = initial + [endpoints["beta"], endpoints["beta_rate"]]
    n = len(cases)
    sizes = (len(MODELS), n, 2)
    rod_size = np.prod(sizes)
    y0 = np.stack((initial, initial, absolute_initial)).ravel()
    kd = ref.audit["k_d_per_s"]
    if envelope is not None:
        # Both comparison integrals have zero initial value. A third integral records rho squared.
        y0 = np.r_[y0, 0., 0., 0.]

    def rhs(time, y):
        e, rate = y[:rod_size].reshape(sizes).transpose(2, 0, 1)
        ref_t = ref.at(time)
        accel = np.array([
            -kd * rate[0] - ref_t["kp"] * e[0],
            -kd * rate[1] - ref_t["kp"] * e[1] - ref_t["rho"],
            -kd * (rate[2] - ref_t["theta_rate"]) - ref_t["a"] * np.sin(e[2]) + ref_t["b"] * np.cos(e[2]),
        ])
        derivative = np.stack((rate, accel), axis=-1).ravel()
        if envelope is not None:
            rho2 = ref_t["rho"]**2
            derivative = np.r_[derivative, envelope["gain"] * rho2 - envelope["decay"] * y[-3:-1], rho2]
        return derivative

    max_step, rtol, atol = SOLVER_SETTINGS[resolution]
    solution = solve_ivp(rhs, (0., ref.time[-1]), y0, method="DOP853", dense_output=True,
                         max_step=max_step, rtol=rtol, atol=atol)
    if not solution.success:
        raise RuntimeError(solution.message)
    return solution


def values(solution, cases, time, reference):
    raw = solution.sol(time)
    rod_size = 2 * len(MODELS) * len(cases)
    error = raw[:rod_size].reshape(len(MODELS), len(cases), 2, len(time))
    error[2, :, 0] -= reference["beta"]
    error[2, :, 1] -= reference["beta_rate"]
    return error, raw[rod_size:]


def numerical_max(ref, key, time, array):
    """Refine grid maxima from the same analytic reference, including both endpoints."""
    indices = np.flatnonzero((array[1:-1] > array[:-2]) & (array[1:-1] >= array[2:])) + 1
    peaks = [array[0], array[-1]]
    for i in indices:
        result = minimize_scalar(lambda t: -key(ref.at(t)), bounds=(time[i-1], time[i+1]),
                                 method="bounded", options={"xatol": 1e-13})
        peaks.append(-result.fun)
    return max(peaks)


def bound_parameters(ref):
    fine = np.linspace(0., ref.time[-1], 10 * (len(ref.time) - 1) + 1)
    sample = ref.evaluate(fine)
    diagnostics = {}
    for name, transform, field in (
            ("kp_min", lambda d: -d["kp"], "-kp"), ("kp_max", lambda d: d["kp"], "kp"),
            ("margin_min", lambda d: -d["margin"], "-margin"), ("f_abs_max", lambda d: abs(d["f"]), "f")):
        y = -sample[field[1:]] if field.startswith("-") else sample[field]
        if field == "f":
            y = abs(y)
        extrema = [numerical_max(ref, transform, fine[::step], y[::step]) for step in (5, 1)]
        np.testing.assert_allclose(*extrema, atol=1e-8, rtol=0)
        diagnostics[name] = -extrema[-1] if name.endswith("_min") else extrema[-1]

    # Use outward rounded constants for the primary case and a generous rho^2 budget.
    kmin, kmax, smin, fmax, r, budget = 23.37, 25.04, 4.10, 2.28, 0.24, 0.133
    if not (diagnostics["kp_min"] > kmin and diagnostics["kp_max"] < kmax
            and diagnostics["margin_min"] > smin and diagnostics["f_abs_max"] < fmax):
        raise ValueError("Analytic coefficient extrema fall outside the comparison constants")
    kd = ref.audit["k_d_per_s"]
    q = kd - EPSILON
    d = np.diag([smin, q])
    pmax = np.array([[kmax + EPSILON * kd, EPSILON], [EPSILON, 1.]])
    mu = eigvalsh(d, pmax)[0]
    mmin = kmin + EPSILON * kd - EPSILON**2
    sensitivity = 1 / q + EPSILON**2 / smin
    h = (fmax * r / 2 + kmax * r**2 / 6) * np.sqrt(sensitivity / smin)
    eta = np.array([0.5, 0.375])
    decay = 2 * (1 - eta - [0., h]) * mu
    gain = sensitivity / (4 * eta)
    if np.any(decay <= 0):
        raise ValueError("Young absorption leaves no strict decay coefficient")
    return {"k_p_lower": kmin, "k_p_upper": kmax, "margin_lower": smin, "f_abs_upper": fmax,
            "neighborhood_rad": r, "rho_squared_integral_upper": budget, "q": q, "mu": mu,
            "m_lower": mmin, "h": h, "eta": eta, "decay": decay, "gain": gain,
            "extrema_numeric": diagnostics}


def metrics(time, series):
    return np.sqrt(trapezoid(series**2, time, axis=-1) / time[-1])


def lyapunov(reference, error, kd):
    e, v = error[:, :, 0, :], error[:, :, 1, :]
    w = v + EPSILON * e
    stiffness = reference["kp"] + EPSILON * kd - EPSILON**2
    v2 = (w**2 + stiffness * e**2) / 2
    # f(beta_d + e) - f(beta_d) - kp * e, expressed without subtracting near-equal f values.
    remainder = -2 * reference["f"] * np.sin(e[2] / 2)**2 + reference["kp"] * (np.sin(e[2]) - e[2])
    input_force = np.stack((np.zeros_like(e[0]), np.broadcast_to(-reference["rho"], e[1].shape),
                            -reference["rho"] - remainder))
    derivative = -(kd - EPSILON) * v**2 - reference["margin"] * e**2 + w * input_force
    return v2, derivative, remainder


def save_columns(path, columns):
    np.savetxt(path, np.column_stack(list(columns.values())), delimiter=",",
               header=",".join(columns), comments="", fmt="%.17g")


def save_records(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analytic_archive(ref, output):
    t = ref.time
    p = ref.evaluate(t)
    series = {"time_s": t, "normalized_time": t / t[-1], "beta_d_rad": p["beta"],
              "beta_d_dot_rad_per_s": p["beta_rate"], "beta_d_ddot_rad_per_s2": p["beta_acc"],
              "a_q_x_mps2": p["com_acc"][:, 0], "a_q_z_mps2": p["com_acc"][:, 2],
              "theta_d_rad": p["pitch"], "theta_d_dot_rad_per_s": p["theta_rate"],
              "alpha_d_rad": p["alpha"], "rho_d_rad_per_s2": p["rho"],
              "k_p_per_s2": p["kp"], "k_p_dot_per_s3": p["kp_dot"],
              "lyapunov_margin_per_s3": p["margin"]}
    save_columns(output / f"d{ref.distance:.2f}_reference.csv", series)
    return p


def run_distance(ref, reference, output):
    time = ref.time
    kd = ref.audit["k_d_per_s"]
    cases = perturbations(ref.distance)
    bound = bound_parameters(ref) if ref.distance == PRIMARY else None
    fine = np.linspace(0., time[-1], 2 * (len(time) - 1) + 1)
    ref_fine = ref.evaluate(fine)
    solutions = [integrate(ref, cases, level, bound) for level in range(len(SOLVER_SETTINGS))]
    fine_values = [values(sol, cases, fine, ref_fine) for sol in solutions]
    error_fine, integrated_fine = fine_values[-1]
    convergence = []
    for level, ((lo, aux_lo), (hi, aux_hi)) in enumerate(zip(fine_values, fine_values[1:])):
        step_lo, rtol_lo, atol_lo = SOLVER_SETTINGS[level]
        step_hi, rtol_hi, atol_hi = SOLVER_SETTINGS[level + 1]
        for i, model in enumerate(MODELS):
            delta = np.max(abs(hi[i] - lo[i]), axis=(0, 2))
            if (delta > [1e-8, 1e-8]).any():
                raise ValueError(f"Tolerance/step convergence check failed for {ref.distance} m {model}")
            convergence.append({"distance_m": ref.distance, "model": model,
                                "max_step_lo_s": step_lo, "max_step_hi_s": step_hi,
                                "rtol_lo": rtol_lo, "rtol_hi": rtol_hi,
                                "atol_lo": atol_lo, "atol_hi": atol_hi,
                                "max_angle_difference_rad": delta[0], "max_rate_difference_rad_per_s": delta[1],
                                "max_aux_difference": np.max(abs(aux_hi - aux_lo)) if aux_hi.size else ""})
    error = error_fine[..., ::2]
    v2, v2_dot, remainder = lyapunov(reference, error, kd)
    v2_fine, v2_dot_fine, _ = lyapunov(ref_fine, error_fine, kd)
    fd = np.gradient(v2, time, axis=-1, edge_order=2)
    fd_fine = np.gradient(v2_fine, fine, axis=-1, edge_order=2)
    if abs(error[0, 0]).max() > 1e-12:
        raise ValueError("The homogeneous zero solution drifted")
    perturb = error - error[:, :1, :, :]
    np.testing.assert_allclose(perturb[1], error[0], rtol=0, atol=1e-10)
    if ref.distance == PRIMARY and np.max(np.diff(v2_fine[0], axis=-1)) > 1e-12:
        raise ValueError("Homogeneous Lyapunov energy increased")

    beta = reference["beta"] + error[:, :, 0]
    delta_tip = ref.tip_arm(beta) - ref.tip_arm(reference["beta"])
    tip_error = np.linalg.norm(delta_tip, axis=-1)
    tip_upper = (ref.geometry.length + np.linalg.norm(ref.geometry.tip_offset)) * abs(error[:, :, 0])
    if np.max(tip_error - tip_upper) > 1e-12:
        raise ValueError("Hook-tip geometric estimate exceeded its angular upper bound")

    envelopes, caps = None, None
    if bound is not None:
        if integrated_fine[-1, -1] >= bound["rho_squared_integral_upper"]:
            raise ValueError("Reference forcing exceeds the comparison integral budget")
        b0 = v2[:, :, 0][1:]
        envelopes_fine = (np.exp(-bound["decay"][:, None, None] * fine) * b0[:, :, None]
                          + integrated_fine[:2, None])
        if np.max(v2_fine[1:] - envelopes_fine) > 1e-10:
            raise ValueError("Lyapunov comparison envelope does not bound the solution")
        envelopes = envelopes_fine[..., ::2]
        caps = np.sqrt(2 * (b0 + bound["gain"][:, None] * bound["rho_squared_integral_upper"])
                       / bound["m_lower"])
        if np.max(caps[1]) >= bound["neighborhood_rad"]:
            raise ValueError("Nonlinear first-exit comparison did not close")
        bound["integral_rho_squared"] = integrated_fine[-1, -1]
        bound["max_first_exit_angle_bound_rad"] = np.max(caps[1])

    omega = np.sqrt(reference["kp"].min())
    stats = []
    for j, case in enumerate(cases):
        columns = {"time_s": time}
        for i, model in enumerate(MODELS):
            e, v = error[i, j]
            de, dv = perturb[i, j]
            prefix = model.lower() + "_"
            fields = {"beta_rad": beta[i, j], "beta_dot_rad_per_s": reference["beta_rate"] + v,
                      "angle_error_rad": e, "rate_error_rad_per_s": v,
                      "angle_increment_from_zero_rad": de, "rate_increment_from_zero_rad_per_s": dv,
                      "tip_error_x_m": delta_tip[i, j, :, 0], "tip_error_y_m": delta_tip[i, j, :, 1],
                      "tip_error_z_m": delta_tip[i, j, :, 2], "tip_error_norm_m": tip_error[i, j],
                      "tip_error_bound_m": tip_upper[i, j], "v2": v2[i, j], "v2_dot_analytic": v2_dot[i, j],
                      "v2_dot_fd": fd[i, j]}
            if envelopes is not None and i > 0:
                fields["v2_upper"] = envelopes[i-1, j]
                fields["angle_upper_rad"] = np.sqrt(2 * envelopes[i-1, j] / bound["m_lower"])
                fields["rate_upper_rad_per_s"] = np.sqrt(2 * envelopes[i-1, j]
                                                         * (1 + EPSILON**2 / bound["m_lower"]))
            columns.update({prefix + key: val for key, val in fields.items()})
            weighted = np.hypot(de, dv / omega)
            discrepancy = error[1, j] - error[2, j]
            perturb_discrepancy = perturb[1, j] - perturb[2, j]
            initial_v2, final_v2 = v2[i, j, [0, -1]]
            stats.append({
                "distance_m": ref.distance, "duration_s": time[-1], **case, "model": model,
                "angle_rms_deg": np.degrees(metrics(time, e)), "angle_abs_peak_deg": np.degrees(abs(e).max()),
                "angle_terminal_deg": np.degrees(e[-1]), "rate_rms_rad_per_s": metrics(time, v),
                "rate_abs_peak_rad_per_s": abs(v).max(), "rate_terminal_rad_per_s": v[-1],
                "tip_rms_mm": 1000 * metrics(time, tip_error[i, j]), "tip_peak_mm": 1000 * tip_error[i, j].max(),
                "tip_terminal_mm": 1000 * tip_error[i, j, -1], "tip_bound_peak_mm": 1000 * tip_upper[i, j].max(),
                "perturb_angle_abs_peak_deg": np.degrees(abs(de).max()),
                "perturb_angle_terminal_deg": np.degrees(de[-1]),
                "perturb_rate_abs_peak_rad_per_s": abs(dv).max(), "perturb_rate_terminal_rad_per_s": dv[-1],
                "perturb_angle_equivalent_frequency_rad_per_s": omega,
                "perturb_angle_equivalent_peak_ratio": weighted.max() / weighted[0] if weighted[0] else "",
                "perturb_angle_equivalent_terminal_ratio": weighted[-1] / weighted[0] if weighted[0] else "",
                "m2_minus_m3_angle_rms_deg": np.degrees(metrics(time, discrepancy[0])) if i == 2 else "",
                "m2_minus_m3_angle_abs_peak_deg": np.degrees(abs(discrepancy[0]).max()) if i == 2 else "",
                "m2_minus_m3_rate_rms_rad_per_s": metrics(time, discrepancy[1]) if i == 2 else "",
                "m2_minus_m3_rate_abs_peak_rad_per_s": abs(discrepancy[1]).max() if i == 2 else "",
                "m2_minus_m3_perturb_angle_abs_peak_deg": np.degrees(abs(perturb_discrepancy[0]).max()) if i == 2 else "",
                "m2_minus_m3_perturb_rate_abs_peak_rad_per_s": abs(perturb_discrepancy[1]).max() if i == 2 else "",
                "v2_initial": initial_v2, "v2_terminal": final_v2, "v2_peak": np.max(v2[i, j]),
                "v2_terminal_over_initial": final_v2 / initial_v2 if initial_v2 > 1e-24 else "",
                "v2_peak_over_initial": np.max(v2[i, j]) / initial_v2 if initial_v2 > 1e-24 else "",
                "v2_positive_steps_fine": np.count_nonzero(np.diff(v2_fine[i, j]) > 1e-12),
                "v2_dot_fd_error_max_0p5ms": abs(v2_dot[i, j] - fd[i, j]).max(),
                "v2_dot_fd_error_max_0p25ms": abs(v2_dot_fine[i, j] - fd_fine[i, j]).max(),
                "v2_upper_peak": fields["v2_upper"].max() if "v2_upper" in fields else "",
                "v2_upper_peak_over_actual_peak": fields["v2_upper"].max() / np.max(v2[i, j]) if "v2_upper" in fields else "",
                "angle_upper_peak_deg": np.degrees(fields["angle_upper_rad"].max()) if "angle_upper_rad" in fields else "",
                "angle_upper_peak_over_actual_peak": fields["angle_upper_rad"].max() / abs(e).max() if "angle_upper_rad" in fields else "",
                "rate_upper_peak_rad_per_s": fields["rate_upper_rad_per_s"].max() if "rate_upper_rad_per_s" in fields else "",
                "rate_upper_peak_over_actual_peak": fields["rate_upper_rad_per_s"].max() / abs(v).max() if "rate_upper_rad_per_s" in fields else "",
                "uniform_angle_cap_deg": np.degrees(caps[i-1, j]) if caps is not None and i > 0 else "",
            })
        columns["m3_nonlinear_remainder_rad_per_s2"] = remainder[j]
        save_columns(output / f"d{ref.distance:.2f}_{case['case']}.csv", columns)
    return {"time": time, "reference": reference, "cases": cases, "error": error,
            "perturb": perturb, "v2": v2, "envelopes": envelopes, "tip_error": tip_error,
            "tip_upper": tip_upper}, stats, convergence, bound


def plots(output, references, runs):
    plt.style.use("default")
    primary = runs[PRIMARY]
    t = primary["time"]
    p = primary["reference"]
    errors = primary["error"]

    def begin(ylabel, xlabel="Time (s)"):
        fig, ax = plt.subplots()
        ax.set(xlabel=xlabel, ylabel=ylabel)
        return fig, ax

    def save(name, fig, ax):
        ax.legend()
        for extension in ("pdf", "png"):
            fig.savefig(output / f"{name}.{extension}")
        plt.close(fig)

    fig, ax = begin("Rod inclination (deg)")
    ax.plot(t, np.degrees(p["beta"]), label="Reference")
    ax.plot(t, np.degrees(p["beta"] + errors[2, 0, 0]), label="Nonlinear model")
    save("a_reference_and_nonlinear_angle", fig, ax)

    fig, ax = begin("Rod angle error (deg)")
    for i, name in enumerate(("M1: homogeneous", "M2: forced linear", "M3: nonlinear")):
        ax.plot(t, np.degrees(errors[i, 0, 0]), label=name)
    save("b_zero_initial_error", fig, ax)

    for family, filename, field, unit, decimals in (
            ("angle", "c_initial_angle_perturbations", "initial_angle_deg", "deg", 0),
            ("rate", "d_initial_rate_perturbations", "initial_rate_rad_per_s", "rad/s", 1)):
        fig, ax = begin("Rod-angle increment over baseline (deg)")
        for case_index, case in enumerate(primary["cases"]):
            if case["family"] != family:
                continue
            angle = primary["perturb"][:, case_index, 0]
            ax.plot(t, np.degrees(angle[2]), label=f"{case[field]:+.{decimals}f} {unit}")
        # Model 1 and the zero-response-subtracted Model 2 coincide. Draw their
        # common result using the same color as the nonlinear curve.
        for curve, case_index in zip(ax.lines[:], [i for i, c in enumerate(primary["cases"])
                                                  if c["family"] == family]):
            ax.plot(t, np.degrees(primary["perturb"][0, case_index, 0]),
                    color=curve.get_color(), linestyle="--")
        ax.plot([], [], color=".3", label="M3")
        ax.plot([], [], color=".3", linestyle="--", label="M1 / M2")
        save(filename, fig, ax)

    fig, ax = begin(r"Normalized Lyapunov function $V_2(t)/V_2(0)$")
    # For the homogeneous system sign and magnitude cancel within each family.
    for family, name in (("angle", "Angle perturbations"), ("rate", "Rate perturbations")):
        indices = [i for i, case in enumerate(primary["cases"]) if case["family"] == family]
        v = primary["v2"][0, indices]
        ratio = v / v[:, :1]
        np.testing.assert_allclose(ratio, np.broadcast_to(ratio[0], ratio.shape), atol=1e-10, rtol=0)
        ax.plot(t, ratio[0], label=name)
    save("e_homogeneous_lyapunov_decay", fig, ax)

    fig, ax = begin(r"Lyapunov function $V_2$ (rad$^2$/s$^2$)")
    for i, name in ((1, "M2"), (2, "M3")):
        line, = ax.plot(t, primary["v2"][i, 0], label=name)
        ax.plot(t, primary["envelopes"][i-1, 0], "--", color=line.get_color(), label=f"{name} bound")
    save("f_forced_lyapunov_bounds", fig, ax)

    fig, ax = begin("Hook-tip position error (mm)")
    ax.plot(t, 1000 * primary["tip_error"][2, 0], label="M3 geometric error")
    ax.plot(t, 1000 * primary["tip_upper"][2, 0], "--", label="Geometric upper bound")
    save("g_hook_tip_geometric_bound", fig, ax)

    fig, ax = begin(r"Reference residual $\rho_d$ (rad/s$^2$)")
    for distance in sorted(runs):
        ax.plot(runs[distance]["time"], runs[distance]["reference"]["rho"], label=f"{distance:.2f} m")
    save("h_reference_residual", fig, ax)

    fig, ax = begin(r"Lyapunov margin $\epsilon k_p-\dot{k}_p/2$ (s$^{-3}$)",
                    r"Normalized approach time $t/T_a$")
    for distance in sorted(references):
        time, series = references[distance]
        ax.plot(time / time[-1], series["margin"], label=f"{distance:.2f} m")
    ax.axhline(0, color=".4", linestyle="--")
    save("i_lyapunov_margin_all_distances", fig, ax)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT, help="New output directory")
    args = parser.parse_args()
    audit = json.loads((STAGE1 / "model_audit.json").read_text())
    scene = ROOT / "assets/hook_scenario_phase1.xml"
    for key, path in (("scene", scene), ("approx_reconstruction", ROOT / "planning/phase22_approx.py")):
        if sha256(path) != audit["source_verified_sha256"][key]:
            raise ValueError(f"Frozen Phase 2.4 hash mismatch for {path}")
    # Use the compiled measurements from Stage 1. Read the explicit drone
    # mass only to supply the original reference function's thrust diagnostic.
    inertial = ElementTree.parse(scene).find("./worldbody/body[@name='drone']/inertial")
    drone_mass = float(inertial.attrib["mass"])
    geometry = HookGeometry(audit["l_m"], np.asarray(audit["hinge_minus_drone_com_m"]),
                            np.asarray(audit["tip_minus_rod_end_at_zero_angles_m"]),
                            np.asarray(audit["hinge_axis_body"]), audit["m_e_kg"])
    with (STAGE1 / "summary.csv").open() as stream:
        inputs = {float(row["distance_m"]): row for row in csv.DictReader(stream)}

    args.output.mkdir(parents=True, exist_ok=False)
    references, runs = {}, {}
    statistics, convergence, distance_stats = [], [], []
    for distance in DISTANCES:
        ref = Reference.load(inputs[distance], geometry, audit, drone_mass)
        plan = analytic_archive(ref, args.output)
        references[distance] = (ref.time, plan)
        i = np.argmin(plan["margin"])
        distance_stats.append({
            "distance_m": distance, "approach_time_s": ref.time[-1], "epsilon_per_s": EPSILON,
            "rho_rms_rad_per_s2": metrics(ref.time, plan["rho"]),
            "rho_abs_peak_rad_per_s2": abs(plan["rho"]).max(),
            "rho_initial_rad_per_s2": plan["rho"][0], "rho_terminal_rad_per_s2": plan["rho"][-1],
            "min_margin_on_archive_per_s3": plan["margin"][i], "min_margin_time_s": ref.time[i],
            "min_margin_normalized_time": ref.time[i] / ref.time[-1],
            "phase1_epsilon_min_per_s": inputs[distance]["epsilon_min_per_s"],
            "fixed_epsilon_feasible": (max(0., float(inputs[distance]["epsilon_min_per_s"]))
                                       < EPSILON < audit["k_d_per_s"]),
            "source_file": inputs[distance]["source_file"], "source_sha256": inputs[distance]["source_sha256"],
        })
        if distance in (PRIMARY, 2.0, 0.5):
            run, stats, conv, bound = run_distance(ref, plan, args.output)
            runs[distance] = run
            statistics.extend(stats)
            convergence.extend(conv)
            if bound is not None:
                constants = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in bound.items()}
                constants.update(epsilon_per_s=EPSILON, k_d_per_s=audit["k_d_per_s"])
                (args.output / "young_constants.json").write_text(json.dumps(constants, indent=2) + "\n")
    save_records(args.output / "summary.csv", statistics)
    save_records(args.output / "distance_summary.csv", distance_stats)
    save_records(args.output / "convergence.csv", convergence)
    plots(args.output, references, runs)


if __name__ == "__main__":
    main()
