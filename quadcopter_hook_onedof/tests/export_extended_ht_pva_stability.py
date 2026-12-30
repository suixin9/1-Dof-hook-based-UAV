"""Extend the archived homogeneous rod error system with its terminal stiffness."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from matplotlib.lines import Line2D
from scipy.integrate import solve_ivp

from export_final_ht_pva_paper import (
    PERTURBATIONS, STIFFNESS, STIFFNESS_RATE, columns, figure, finish, legend,
    plot_horizontal_compensation, plt,
)
from run_antal_hover_paper_trials import RING
from run_final_ht_pva_paper_trials import NOMINAL, OUTPUT
from run_paper_final_grasping import sha256
from quadcopter_hook_onedof.planning.phase1_geometry import HookGeometry, object_id


END = 20.
CASES = ("angle_minus3deg", "angle_plus3deg", "rate_minus0p3radps", "rate_plus0p3radps")
PERTURBATION_LABELS = (r"$e_\beta(0)=\pm3^\circ$", r"$\dot e_\beta(0)=\pm0.3$ rad/s")
FIXED_ALPHA = .56


def csv_data(output, name):
    return np.genfromtxt(output / "raw_data" / f"{name}.csv", delimiter=",", names=True)


def audit_beta(output, previous):
    model = mujoco.MjModel.from_xml_path(str(RING))
    geometry = HookGeometry.measure(model)
    hinge = object_id(model, "joint", "hook_hinge")
    damping = model.dof_damping[model.jnt_dofadr[hinge]]
    np.testing.assert_allclose(damping / (geometry.hanging_mass * geometry.length**2), previous["k_d_per_s"],
                               rtol=0, atol=1e-12)
    data = mujoco.MjData(model)
    root = object_id(model, "site", "hook_joint_center")
    end = object_id(model, "site", "rod_end")
    saved = csv_data(output, "rod_angle_tracking")
    n = len(saved)
    directions = np.empty((n, 3))
    with np.load(output / "raw" / f"{NOMINAL}.npz") as actual:
        np.testing.assert_array_equal(saved["time_s"], actual["time"][:n])
        for i, pose in enumerate(actual["qpos"][:n]):
            data.qpos[:] = pose
            mujoco.mj_kinematics(model, data)
            directions[i] = (data.site_xpos[end] - data.site_xpos[root]) / geometry.length
    with np.load(output / "references" / f"{NOMINAL}.npz") as desired:
        np.testing.assert_array_equal(saved["time_s"], desired["time"][:n])
        ax, az = desired["approach_tip_derivatives"][2, :n, [0, 2]]
    actual_beta = np.rad2deg(np.arctan2(-directions[:, 0], -directions[:, 2]))
    desired_beta = np.rad2deg(np.arctan2(ax, -model.opt.gravity[2] + az))
    for plot_values, check in ((saved["actual_beta_deg"], actual_beta), (saved["reference_beta_deg"], desired_beta)):
        np.testing.assert_allclose(plot_values, check, atol=1e-10, rtol=0)
    return {"definition": "l=[-sin(beta), 0, -cos(beta)]; rearward positive",
            "actual_beta_max_abs_discrepancy_deg": float(np.max(abs(saved["actual_beta_deg"] - actual_beta))),
            "reference_beta_max_abs_discrepancy_deg": float(np.max(abs(saved["reference_beta_deg"] - desired_beta))),
            "last_actual_beta_deg": float(actual_beta[-1]), "last_reference_beta_deg": float(desired_beta[-1]),
            "last_actual_rod_direction_x": float(directions[-1, 0])}


def integrate_extension(coefficients, cutoff, kd):
    ref_time, kp_trace = coefficients["time_s"], coefficients[STIFFNESS]
    assert np.all(np.diff(ref_time) > 0.)
    assert ref_time[-1] == np.nextafter(cutoff, 0.)
    terminal_kp = kp_trace[-1]
    initial = np.array([[np.deg2rad(a), v] for a, v in PERTURBATIONS]).ravel()
    first_time = np.linspace(0., cutoff, round(cutoff / .005) + 1)
    second_time = np.linspace(cutoff, END, round((END - cutoff) / .005) + 1)

    def equation(y, kp):
        error, rate = y.reshape(-1, 2).T
        return np.column_stack((rate, -kd * rate - kp * error)).ravel()

    first = solve_ivp(lambda t, y: equation(y, np.interp(t, ref_time, kp_trace)), (0., cutoff), initial,
                      t_eval=first_time, dense_output=True, method="DOP853", max_step=.004,
                      rtol=2e-12, atol=5e-15)
    if not first.success:
        raise RuntimeError(first.message)
    second = solve_ivp(lambda t, y: equation(y, terminal_kp), (cutoff, END), first.y[:, -1],
                       t_eval=second_time, method="DOP853", max_step=.01, rtol=2e-12, atol=5e-15)
    if not second.success:
        raise RuntimeError(second.message)
    np.testing.assert_array_equal(first.y[:, -1], second.y[:, 0])

    # Independent constant-coefficient check for the underdamped frozen terminal model.
    decay = kd / 2
    omega = np.sqrt(terminal_kp - decay**2)
    tau = second_time - cutoff
    e0, rate0 = first.y[:, -1].reshape(-1, 2).T
    a, b = e0, (rate0 + decay * e0) / omega
    cos, sin = np.cos(omega * tau)[:, None], np.sin(omega * tau)[:, None]
    oscillation = a * cos + b * sin
    scale = np.exp(-decay * tau)[:, None]
    analytic = np.stack((scale * oscillation, scale * (omega * (-a * sin + b * cos) - decay * oscillation)), axis=-1)
    np.testing.assert_allclose(second.y.T.reshape(analytic.shape), analytic, rtol=1e-9, atol=1e-12)
    timeline = np.r_[first.t[:-1], second.t]
    state = np.column_stack((first.y[:, :-1], second.y)).T.reshape(len(timeline), -1, 2)
    return timeline, state, first.sol, float(terminal_kp), float(omega)


def plot_extension(output, stem, time, values, cutoff, ylabel, angle):
    fig, ax = figure()
    ax.axvline(cutoff, color=".35", linestyle="--", linewidth=1.)
    join = np.searchsorted(time, cutoff)
    for series, color in zip(values, ("C0", "C0", "C1", "C1") if angle else ("C0", "C1")):
        ax.plot(time[:join+1], series[:join+1], color=color)
        ax.plot(time[join:], series[join:], color=color, alpha=FIXED_ALPHA)
    handles = (Line2D([], [], color="C0", label=PERTURBATION_LABELS[0]),
               Line2D([], [], color=".15", label=r"Reference $k_p$"),
               Line2D([], [], color="C1", label=PERTURBATION_LABELS[1]),
               Line2D([], [], color=".15", alpha=FIXED_ALPHA, label="Fixed after 1.955 s"))
    ax.set(xlabel="Time (s)", ylabel=ylabel, xlim=(0., END))
    if not angle:
        ax.set_ylim(bottom=0.)
    legend(ax, handles=handles)
    finish(output / "figures", stem, fig)


def extend(output):
    coefficient_file = output / "raw_data/stability_reference.csv"
    previous_file = output / "stability.json"
    previous = json.loads(previous_file.read_text())
    cutoff, kd, epsilon = (previous[key] for key in ("first_contact_s", "k_d_per_s", "epsilon_used_per_s"))
    assert cutoff == 1.955 and previous["sufficient_condition_holds"]
    beta_audit = audit_beta(output, previous)
    coefficients = csv_data(output, "stability_reference")
    time, state, pre_solution, terminal_kp, omega = integrate_extension(coefficients, cutoff, kd)
    error, rate = state.transpose(2, 0, 1)
    previous_error = csv_data(output, "angular_error")
    previous_state = pre_solution(previous_error["time_s"]).T.reshape(len(previous_error), -1, 2)
    for i, case in enumerate(CASES):
        np.testing.assert_allclose(previous_state[:, i, 0], np.deg2rad(previous_error[f"{case}_error_deg"]),
                                   rtol=0, atol=1e-8)
        np.testing.assert_allclose(previous_state[:, i, 1], previous_error[f"{case}_error_rate_radps"],
                                   rtol=0, atol=1e-8)
    fixed = time >= cutoff
    kp = np.interp(time, coefficients["time_s"], coefficients[STIFFNESS])
    kdot = np.where(fixed, 0., np.interp(time, coefficients["time_s"], coefficients[STIFFNESS_RATE]))
    margin = epsilon * kp - .5 * kdot
    assert kd > epsilon > 0. and np.all(kp > 0.) and np.all(margin > 0.)
    np.testing.assert_array_equal(kp[fixed], terminal_kp)
    v = .5 * (rate**2 + (kp[:, None] + epsilon * kd) * error**2) + epsilon * error * rate
    vdot = (epsilon - kd) * rate**2 - margin[:, None] * error**2
    np.testing.assert_allclose(v[:, ::2], v[:, 1::2], atol=1e-12, rtol=0)
    assert np.all(vdot < 0.) and np.all(np.diff(v, axis=0) < 0.)
    fields = {"time_s": time, "fixed_terminal_coefficients": fixed.astype(int),
              "k_p_per_s2": kp, "k_p_dot_per_s3": kdot}
    angular, lyapunov = dict(fields), dict(fields)
    cases = []
    for i, case in enumerate(CASES):
        angular[f"{case}_error_deg"] = np.rad2deg(error[:, i])
        angular[f"{case}_error_rate_radps"] = rate[:, i]
        lyapunov[f"{case}_V_rad2_per_s2"] = v[:, i]
        lyapunov[f"{case}_Vdot_rad2_per_s3"] = vdot[:, i]
        cases.append({"case": case, "final_angular_error_deg": float(np.rad2deg(error[-1, i])),
                      "final_rate_error_rad_per_s": float(rate[-1, i]), "V_initial": float(v[0, i]),
                      "V_final": float(v[-1, i]), "V_final_over_initial": float(v[-1, i] / v[0, i]),
                      "V_strictly_decreasing_on_export_grid": bool(np.all(np.diff(v[:, i]) < 0.))})
    columns(output / "raw_data/angular_error_extended.csv", angular)
    columns(output / "raw_data/lyapunov_function_extended.csv", lyapunov)
    plot_extension(output, "angular_error_extended", time, np.rad2deg(error.T), cutoff, "Angular error (deg)", True)
    plot_extension(output, "lyapunov_function_extended", time, v.T[::2], cutoff, r"$V$ (rad$^2$/s$^2$)", False)
    horizontal = csv_data(output, "horizontal_reconstruction")
    plot_horizontal_compensation(output, horizontal["time_s"], horizontal["reference_compensation_mm"],
                                 horizontal["actual_relative_displacement_mm"])
    result = {
        "model": "Homogeneous equivalent rod error model with frozen stiffness after reference ends",
        "precontact_reference_end_s": cutoff, "integration_end_s": END,
        "k_p_terminal_left_limit_per_s2": terminal_kp, "k_d_per_s": kd,
        "frozen_pole_real_part_per_s": -kd / 2, "frozen_pole_abs_imaginary_part_per_s": omega,
        "epsilon_per_s": epsilon, "whole_interval_epsilon_open_interval_per_s": previous["epsilon_interval_open_per_s"],
        "frozen_margin_per_s3": epsilon * terminal_kp, "frozen_coefficients_hurwitz": terminal_kp > 0. and kd > 0.,
        "largest_sampled_vdot_rad2_per_s3": float(np.max(vdot)), "cases": cases,
        "archived_coefficient_sha256": sha256(coefficient_file),
        "archived_precontact_summary_sha256": sha256(previous_file), "beta_sign_audit": beta_audit,
    }
    (output / "stability_extended.json").write_text(json.dumps(result, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    plt.style.use("default")
    plt.rcParams.update({"figure.figsize": (3.55, 2.55), "pdf.fonttype": 42})
    extend(args.output.resolve())


if __name__ == "__main__":
    main()
