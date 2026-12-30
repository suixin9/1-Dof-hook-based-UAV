"""Check the planar HT-PVA stability certificate using archived references."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
import mujoco
import numpy as np
from scipy.optimize import brentq

from quadcopter_hook_onedof.planning.hook_tip_continuous import HermiteSegment
from quadcopter_hook_onedof.planning.phase1_geometry import (
    HookGeometry, REVISED_SCENE, object_id,
)
from quadcopter_hook_onedof.planning.phase22_approx import reconstruct_approx
from quadcopter_hook_onedof.planning.phase23_boundary import com_higher_derivatives


matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tests/results/phase24_maneuver_20261206"
OUTPUT = ROOT / "tests/results/ht_pva_stability_20261207"
DISTANCES = (2.0, 1.5, 1.0, 0.75, 0.5)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def model_parameters():
    model = mujoco.MjModel.from_xml_path(str(REVISED_SCENE))
    geometry = HookGeometry.measure(model)
    state = mujoco.MjData(model)
    mujoco.mj_kinematics(model, state)
    joint = object_id(model, "joint", "hook_hinge")
    drone = object_id(model, "body", "drone")
    rod = object_id(model, "body", "rod")
    hook = object_id(model, "body", "hook0")
    gravity = -model.opt.gravity[2]
    damping = model.dof_damping[model.jnt_dofadr[joint]]
    offset = state.xanchor[joint] - state.xipos[drone]
    np.testing.assert_allclose(offset, geometry.pivot_offset, atol=1e-12, rtol=0)
    axis = state.xaxis[joint]
    moving = [rod, hook]
    body_offsets = state.xipos[moving] - state.xanchor[joint]
    axis_in_inertial = state.ximat[moving].reshape(-1, 3, 3).transpose(0, 2, 1) @ axis
    body_masses = model.body_mass[moving]
    pivot_inertia = np.sum(model.body_inertia[moving] * axis_in_inertial**2)
    pivot_inertia += body_masses @ np.sum(np.cross(body_offsets, axis)**2, axis=1)
    rigid_com = body_masses @ body_offsets / geometry.hanging_mass
    audit = {
        "mujoco_version": mujoco.__version__, "gravity_mps2": gravity,
        "m_e_kg": geometry.hanging_mass, "l_m": geometry.length,
        "c_n_m_s_per_rad": damping, "k_d_per_s": damping / (geometry.hanging_mass * geometry.length**2),
        "hinge_axis_body": geometry.axis.tolist(), "hinge_minus_drone_com_m": offset.tolist(),
        "tip_minus_rod_end_at_zero_angles_m": geometry.tip_offset.tolist(),
        "rod_and_hook_masses_kg": body_masses.tolist(), "rigid_com_from_hinge_m": rigid_com.tolist(),
        "rigid_inertia_about_hinge_kg_m2": pivot_inertia,
        "point_mass_inertia_about_hinge_kg_m2": geometry.hanging_mass * geometry.length**2,
        "rigid_gravity_trim_beta_deg": np.degrees(np.arctan2(-rigid_com[0], -rigid_com[2])),
    }
    return model.body_mass[drone], geometry, audit


def reference_coefficients(plan, audit):
    length, mass = audit["l_m"], audit["m_e_kg"]
    gravity, kd = audit["gravity_mps2"], audit["k_d_per_s"]
    beta, rate, angular_acc = (plan[key] for key in ("beta", "beta_rate", "beta_acc"))
    ax, az = plan["com_acc"][:, [0, 2]].T
    jx, jz = plan["com_jerk"][:, [0, 2]].T
    sx, sz = plan["com_snap"][:, [0, 2]].T
    gravity_az = gravity + az
    sin_beta, cos_beta = np.sin(beta), np.cos(beta)
    stiffness = (gravity_az * cos_beta - ax * sin_beta) / length
    tangent = (gravity_az * sin_beta + ax * cos_beta) / length
    stiffness_rate = (jz * cos_beta - jx * sin_beta) / length - rate * tangent
    stiffness_acc = ((sz * cos_beta - sx * sin_beta) / length
                     - 2 * rate * (jz * sin_beta + jx * cos_beta) / length
                     - angular_acc * tangent - rate**2 * stiffness)
    pitch_rate = (gravity_az * jx - ax * jz) / (ax**2 + gravity_az**2)
    return {
        "k_p_kinematic_per_s2": stiffness,
        "k_p_tension_per_s2": plan["tension"] / (mass * length) - rate**2,
        "k_p_written_using_unconverted_beta_per_s2": (gravity_az * cos_beta + ax * sin_beta) / length,
        "k_p_dot_per_s3": stiffness_rate,
        "k_p_ddot_per_s4": stiffness_acc,
        "epsilon_required_per_s": stiffness_rate / (2 * stiffness),
        "epsilon_required_dot_per_s2": (stiffness_acc * stiffness - stiffness_rate**2) / (2 * stiffness**2),
        "t_d_dot_n_per_s": mass * length * (stiffness_rate + 2 * rate * angular_acc),
        "theta_m_dot_rad_per_s": pitch_rate,
        "reference_equation_residual_rad_per_s2": angular_acc + kd * (rate + pitch_rate) + tangent,
    }


def evaluate_reference(segment, nodes, geometry, drone_mass, audit):
    gravity = audit["gravity_mps2"]
    tip = segment.evaluate(nodes, order=6)
    plan = reconstruct_approx(geometry, nodes, tip[:5], gravity, drone_mass)
    com = com_higher_derivatives(geometry, tip, gravity)
    plan.update(tip_all_derivatives=tip, com_jerk=com[3], com_snap=com[4])
    return plan


def extrema_times(grid, deriv, evaluate_derivative):
    """Include the one-sided approach endpoints and bracket stationary points."""
    changes = np.flatnonzero(np.signbit(deriv[:-1]) != np.signbit(deriv[1:]))
    roots = [brentq(evaluate_derivative, grid[i], grid[i + 1], xtol=1e-14) for i in changes]
    return np.unique(np.r_[grid[0], grid[deriv == 0], roots, grid[-1]])


def rms(values):
    return np.sqrt(np.mean(values**2))


def derivative_check(time, coeff):
    error = np.gradient(coeff["k_p_kinematic_per_s2"], time, edge_order=2) - coeff["k_p_dot_per_s3"]
    return np.max(abs(error[1:-1])), np.max(abs(error[[0, -1]]))


def analyze_case(source, output, distance, geometry, drone_mass, audit):
    path = source / "reference" / f"d{distance:.2f}_a0_HT-PVA.npz"
    with np.load(path) as data:
        plan = dict(data)
    time = plan["time"]
    duration = time[-1]
    step = time[1] - time[0]
    np.testing.assert_allclose(np.diff(time), step, rtol=0, atol=1e-12)
    np.testing.assert_allclose(time[0], 0, atol=1e-12)
    tip = plan["tip_all_derivatives"]
    np.testing.assert_allclose(tip[0, -1, 0] - tip[0, 0, 0], distance, atol=1e-12)
    np.testing.assert_allclose(tip[1:3, -1], [[1.5, 0, 0], [0, 0, 0]], rtol=0, atol=1e-12)
    np.testing.assert_allclose(plan["alpha"], -plan["beta"] - plan["pitch"], rtol=0, atol=1e-12)
    ell = np.column_stack((np.sin(plan["beta"]), np.zeros(len(time)), -np.cos(plan["beta"])))
    apparent_e = plan["end_acc"] + [0, 0, audit["gravity_mps2"]]
    np.testing.assert_allclose(plan["tension"], -geometry.hanging_mass * np.sum(ell * apparent_e, axis=1),
                               rtol=0, atol=1e-13)

    segment = HermiteSegment("HT-PVA", duration, tip[:3, 0], tip[:3, -1])
    sampled = evaluate_reference(segment, time, geometry, drone_mass, audit)
    checked = ("tip_all_derivatives", "com_acc", "com_jerk", "com_snap", "beta", "beta_rate",
               "beta_acc", "pitch", "alpha", "end_acc", "tension", "tension_approx")
    archive_max_difference = max(np.max(abs(sampled[key] - plan[key])) for key in checked)
    for key in checked:
        np.testing.assert_allclose(sampled[key], plan[key], rtol=0, atol=1e-10, err_msg=key)

    coeff = reference_coefficients(plan, audit)

    def evaluate(nodes):
        current = evaluate_reference(segment, nodes, geometry, drone_mass, audit)
        return {**reference_coefficients(current, audit), "t_d_n": current["tension"]}

    def scalar(time_point, key):
        # The reference routine requires two increasing times. Both stay in approach.
        if time_point < duration:
            return evaluate(np.array([time_point, duration]))[key][0]
        return evaluate(np.array([0.0, duration]))[key][-1]

    def limits(grid, fields, key, deriv_key):
        candidates = extrema_times(grid, fields[deriv_key], lambda t: scalar(t, deriv_key))
        values = evaluate(candidates)[key]
        return values.min(), values.max(), candidates[np.argmax(values)]

    fine = np.linspace(0, duration, 10 * (len(time) - 1) + 1)
    fine_fields = evaluate(fine)
    quantities = {
        "k_p": ("k_p_kinematic_per_s2", "k_p_dot_per_s3"),
        "k_p_dot": ("k_p_dot_per_s3", "k_p_ddot_per_s4"),
        "tension": ("t_d_n", "t_d_dot_n_per_s"),
    }
    k_positive = limits(fine, fine_fields, *quantities["k_p"])[0] > 0
    if k_positive:
        quantities["epsilon"] = ("epsilon_required_per_s", "epsilon_required_dot_per_s2")
    intervals = {key: limits(fine, fine_fields, *fields) for key, fields in quantities.items()}
    coarse = fine[::5]
    coarse_fields = {key: array[::5] for key, array in fine_fields.items()}
    for key, fields in quantities.items():
        np.testing.assert_allclose(limits(coarse, coarse_fields, *fields)[:2], intervals[key][:2],
                                   rtol=0, atol=1e-9, err_msg=key)
    fd_interior, fd_endpoints = derivative_check(time, coeff)
    fd_half_interior, fd_half_endpoints = derivative_check(coarse, coarse_fields)

    kd = audit["k_d_per_s"]
    epsilon_min, epsilon_time, gap = None, None, None
    if k_positive:
        _, epsilon_min, epsilon_time = intervals["epsilon"]
        lower = max(0, epsilon_min)
        gap = kd - lower
    feasible = k_positive and gap > 0
    epsilon_used = (lower + kd) / 2 if feasible else kd
    coeff["lyapunov_margin_per_s3"] = (epsilon_used * coeff["k_p_kinematic_per_s2"]
                                      - 0.5 * coeff["k_p_dot_per_s3"])
    difference = coeff["k_p_kinematic_per_s2"] - coeff["k_p_tension_per_s2"]
    literal_difference = coeff["k_p_written_using_unconverted_beta_per_s2"] - coeff["k_p_tension_per_s2"]
    residual = coeff["reference_equation_residual_rad_per_s2"]
    summary = {
        "distance_m": distance, "approach_time_s": duration, "archive_dt_s": step,
        **{key: audit[key] for key in ("m_e_kg", "l_m", "c_n_m_s_per_rad", "k_d_per_s")},
        "min_t_d_n": intervals["tension"][0],
        "min_k_p_per_s2": intervals["k_p"][0], "max_k_p_per_s2": intervals["k_p"][1],
        "max_k_p_dot_per_s3": intervals["k_p_dot"][1],
        "epsilon_min_per_s": epsilon_min, "epsilon_min_time_s": epsilon_time,
        "epsilon_gap_to_k_d_per_s": gap,
        "epsilon_open_lower_per_s": lower if feasible else None,
        "epsilon_open_upper_per_s": kd if feasible else None,
        "sufficient_condition_holds": feasible,
        "epsilon_used_per_s": epsilon_used, "epsilon_used_diagnostic_only": not feasible,
        "min_margin_on_archive_per_s3": coeff["lyapunov_margin_per_s3"].min(),
        "kp_dot_fd_archive_interior_max_abs_per_s3": fd_interior,
        "kp_dot_fd_archive_endpoints_max_abs_per_s3": fd_endpoints,
        "kp_dot_fd_half_grid_interior_max_abs_per_s3": fd_half_interior,
        "kp_dot_fd_half_grid_endpoints_max_abs_per_s3": fd_half_endpoints,
        "k_p_agreement_max_abs_per_s2": np.max(abs(difference)), "k_p_agreement_rms_per_s2": rms(difference),
        "k_p_unconverted_max_abs_per_s2": np.max(abs(literal_difference)),
        "k_p_unconverted_rms_per_s2": rms(literal_difference),
        "reference_residual_rms_rad_per_s2": rms(residual),
        "reference_residual_peak_abs_rad_per_s2": np.max(abs(residual)),
        "archive_reproduction_max_abs_mixed_units": archive_max_difference,
        "source_file": str(path.relative_to(source)), "source_sha256": sha256(path),
    }
    series = {
        "time_s": time, "a_q_x_mps2": plan["com_acc"][:, 0], "a_q_y_mps2": plan["com_acc"][:, 1],
        "a_q_z_mps2": plan["com_acc"][:, 2], "j_q_x_mps3": plan["com_jerk"][:, 0],
        "j_q_z_mps3": plan["com_jerk"][:, 2], "beta_rad": plan["beta"],
        "beta_dot_rad_per_s": plan["beta_rate"], "beta_ddot_rad_per_s2": plan["beta_acc"],
        "theta_m_rad": plan["pitch"], "alpha_m_rad": plan["alpha"], "t_d_n": plan["tension"],
        "tip_proxy_tension_n": plan["tension_approx"], **coeff,
    }
    np.savetxt(output / f"d{distance:.2f}_reference.csv", np.column_stack(list(series.values())),
               delimiter=",", header=",".join(series), comments="", fmt="%.17g")
    return summary, series


def plot_primary(output, summary, data):
    def save(name, ylabel, curves):
        fig, ax = plt.subplots()
        for field, label, style in curves:
            ax.plot(data["time_s"], data[field], linestyle=style, label=label)
        ax.set(xlabel="Time (s)", ylabel=ylabel)
        if len(curves) > 1 or curves[0][1]:
            ax.legend()
        for extension in ("pdf", "png"):
            fig.savefig(output / f"{name}.{extension}")
        plt.close(fig)

    plt.style.use("default")
    save("a_reference_tension", r"Reference axial tension $T_d$ (N)", [("t_d_n", None, "-")])
    save("b_stiffness_coefficient", r"Stiffness coefficient $k_p$ (s$^{-2}$)", [
        ("k_p_kinematic_per_s2", "From CoM acceleration and rod angle", "-"),
        ("k_p_tension_per_s2", "From reference tension and rod rate", "--"),
    ])
    save("c_stiffness_rate", r"Stiffness rate $\dot{k}_p$ (s$^{-3}$)", [("k_p_dot_per_s3", None, "-")])
    label = rf"$\epsilon={summary['epsilon_used_per_s']:.6f}$ s$^{{-1}}$"
    if summary["epsilon_used_diagnostic_only"]:
        label += " (diagnostic only)"
    save("d_lyapunov_margin", r"$\epsilon k_p - \dot{k}_p/2$ (s$^{-3}$)", [
        ("lyapunov_margin_per_s3", label, "-"),
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT, help="New output directory")
    args = parser.parse_args()
    protocol = json.loads((SOURCE / "protocol.json").read_text())
    frozen = {"scene": REVISED_SCENE, "approx_reconstruction": ROOT / "planning/phase22_approx.py"}
    for key, path in frozen.items():
        if sha256(path) != protocol["frozen_sha256"][key]:
            raise ValueError(f"Archived Phase 2.4 hash does not match {path}")
    drone_mass, geometry, audit = model_parameters()
    audit["source_verified_sha256"] = {key: sha256(path) for key, path in frozen.items()}
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "model_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    rows = []
    for distance in DISTANCES:
        summary, series = analyze_case(SOURCE, args.output, distance, geometry, drone_mass, audit)
        rows.append(summary)
        if distance == 0.75:
            plot_primary(args.output, summary, series)
    with (args.output / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
