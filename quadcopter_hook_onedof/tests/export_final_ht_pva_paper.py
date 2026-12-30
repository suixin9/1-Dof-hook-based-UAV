"""Export the final booktabs tables, standalone paper plots and velocity audit."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import mujoco
import numpy as np
from scipy.integrate import solve_ivp

from analyze_ht_pva_stability import extrema_times, reference_coefficients
from export_antal_paper_figures import (
    CONDITIONS, PREVIOUS_EPSILON, TASK, acceleration, booktabs, columns, first_contact, float_or_missing,
)
from export_paper_final_grasping import aggregate, read_rows, uncertainty, write_rows
from run_antal_hover_paper_trials import DISTANCE, LIFT_START, PLANE_TIME, RING, ROOT, biased_approach, initialize
from run_closed_ring_cruise_trials import RAMP
from run_final_ht_pva_paper_trials import AX, NOMINAL, OUTPUT
from run_g3_contact_boundaries import rod_rates
from run_ht_pva_contact_optimization import PATCH_START, local_patch, reconstructed
from run_paper_final_grasping import METHODS, sha256
from quadcopter_hook_onedof.planning.phase1_geometry import HookGeometry, object_id
from quadcopter_hook_onedof.tests.run_phase21_contact import read_npz
from quadcopter_hook_onedof.tests.run_phase23_boundary import plane_crossing


POSITION_ERROR = "crossing_radial_mm"
STIFFNESS = "k_p_kinematic_per_s2"
STIFFNESS_RATE = "k_p_dot_per_s3"
RATIO = "epsilon_required_per_s"
RESIDUAL = "reference_equation_residual_rad_per_s2"
PERTURBATIONS = ((-3., 0.), (3., 0.), (0., -.3), (0., .3))


def final_tables(output, records):
    cells = {(c, m): [] for c in CONDITIONS for m in METHODS}
    for row in records:
        assert row["success"] in ("True", "False")
        values = {key: float_or_missing(row[key]) for key in (*TASK, POSITION_ERROR)}
        cells[row["condition"], row["method_key"]].append({**row, **values, "success": row["success"] == "True"})
    for rows in cells.values():
        assert [int(r["trial"]) for r in rows] == list(range(1, 51))

    items = (
        ("table_I_grasping_success_rate", "Grasping success rate", (),
         ("Method", "Successful trials", "Total trials", r"Success rate (\%)"),
         "Counts include all 50 paired trials per method and condition. Successful trials meet the original "
         "sustained engagement and lift criterion."),
        ("table_II_task_completion_time", "Task completion time", TASK,
         ("Method", r"\shortstack{Approach and\\grasping time (s)}", "Lifting time (s)", "Total task time (s)"),
         r"Mean $\pm$ sample standard deviation over successful trials. The approach and grasping time starts "
         "at task initiation and includes any hovering. Lifting starts at sustained 1 mm clearance, with "
         "completion at sustained 0.10 m clearance."),
        ("table_III_hook_tip_position_error", "Hook tip position error", (POSITION_ERROR,),
         ("Method", r"\shortstack{Radial error at the target plane (mm)}", "Valid / successful trials"),
         r"Mean $\pm$ sample standard deviation across successful trials with a measured forward crossing "
         "of the true target plane by task completion. The first crossing is interpolated between physical "
         "steps. Trials without a crossing count toward task outcomes but have no position-error observation."),
    )
    folder = output / "tables"
    for stem, title, keys, headers, notes in items:
        groups = {c: [] for c in CONDITIONS}
        csv_rows = []
        for (condition, method_key), rows in cells.items():
            method = METHODS[method_key]
            n_success = sum(r["success"] for r in rows)
            common = {"condition": condition, "method": method, "success_n": n_success, "trials_n": len(rows)}
            if not keys:
                pct = 100 * n_success / len(rows)
                groups[condition].append([method, str(n_success), str(len(rows)), f"{pct:.0f}"])
                csv_rows.append({**common, "success_rate_pct": pct})
                continue
            measured = aggregate(rows, keys)
            csv_rows.append({**common, **measured})
            if keys == TASK:
                groups[condition].append([method, *[uncertainty(measured, key) for key in keys]])
            else:
                n = measured[f"{POSITION_ERROR}_n"]
                groups[condition].append([method, uncertainty(measured, POSITION_ERROR), f"{n}/{n_success}"])
        write_rows(folder / f"{stem}.csv", csv_rows)
        booktabs(folder / f"{stem}.tex", title, stem, headers, groups, notes)


def figure():
    fig = plt.figure()
    fig.subplots_adjust(left=.20, right=.96, bottom=.21, top=.76)
    return fig, fig.gca()


def legend(ax, *, handles=None, ncol=2):
    if handles is None:
        handles, _ = ax.get_legend_handles_labels()
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.02), ncol=ncol,
              fontsize=8.5, frameon=False, borderaxespad=0, handlelength=1.8, columnspacing=1.05)


def finish(figures, stem, fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in fig.axes:
        bounds = ax.get_tightbbox(renderer)
        if not all(fig.bbox.contains(x, y) for x, y in ((bounds.x0, bounds.y0), (bounds.x1, bounds.y1))):
            raise ValueError(f"A legend or axis label is outside the canvas for {stem}")
    fig.savefig(figures / f"{stem}.pdf")
    fig.savefig(figures / f"{stem}.png", dpi=300)
    plt.close(fig)


def acceleration_figures(output, model, geometry, nominal):
    cutoff = acceleration(model, geometry, nominal, output, plot=False)
    for axis in "xz":
        stem = f"acceleration_{axis}"
        time, end, tip, _ = np.loadtxt(output / "raw_data" / f"{stem}.csv", skiprows=1, delimiter=",").T
        fig, ax = figure()
        ax.plot(time, end, label=rf"$a_{{E,{axis}}}$")
        ax.plot(time, tip, label=rf"$a_{{H,{axis}}}$")
        ax.set(xlabel="Time (s)", ylabel=r"Acceleration (m/s$^2$)")
        legend(ax)
        finish(output / "figures", stem, fig)
    return cutoff


def precontact_trajectories(raw, ref, cutoff):
    saved_t = raw["time"]
    indices = np.flatnonzero(saved_t < cutoff)
    time = saved_t[indices]
    np.testing.assert_array_equal(time, ref["time"][indices])
    tip_ref = ref["approach_tip_derivatives"][0, indices]
    com_ref = ref["com_derivatives"][0, indices]
    for i, quantity in enumerate(("pos", "vel", "acc")):
        tick_indices = np.rint(raw["ref_time"] / (saved_t[1] - saved_t[0])).astype(int)
        np.testing.assert_array_equal(ref["com_derivatives"][i, tick_indices], raw[f"ref_com_{quantity}"])
    return indices, time, tip_ref, com_ref, raw["tip"][indices], raw["com"][indices]


def plot_horizontal_compensation(output, time, reference, actual):
    fig, ax = figure()
    ax.plot(time, reference, "--", label="Reference compensation")
    ax.plot(time, actual, label="Actual displacement")
    ax.set(xlabel="Time (s)", ylabel="Horizontal compensation (mm)")
    legend(ax, ncol=1)
    finish(output / "figures", "horizontal_reconstruction", fig)


def revised_reconstruction_figures(output, raw, ref, cutoff):
    indices, time, tip_ref, com_ref, tip, com = precontact_trajectories(raw, ref, cutoff)
    reference_offset = com_ref[:, 0] - tip_ref[:, 0]
    actual_offset = com[:, 0] - tip[:, 0]
    reference = 1000 * (reference_offset - reference_offset[0])
    actual = 1000 * (actual_offset - actual_offset[0])
    columns(output / "raw_data/horizontal_reconstruction.csv", {
        "time_s": time, "reference_com_minus_tip_x_m": reference_offset, "actual_com_minus_tip_x_m": actual_offset,
        "reference_compensation_mm": reference, "actual_relative_displacement_mm": actual,
    })
    plot_horizontal_compensation(output, time, reference, actual)

    # The paper uses positive rearward inclination. Both archives store positive forward tilt.
    beta_ref = -np.rad2deg(ref["approach_beta_rad"][indices])
    beta = -np.rad2deg(raw["beta"][indices])
    columns(output / "raw_data/rod_angle_tracking.csv", {
        "time_s": time, "reference_beta_deg": beta_ref, "actual_beta_deg": beta,
        "actual_minus_reference_beta_deg": beta - beta_ref,
    })
    fig, ax = figure()
    ax.plot(time, beta_ref, "--", label="Reference")
    ax.plot(time, beta, label="Actual")
    ax.set(xlabel="Time (s)", ylabel="Rod angle (deg)")
    legend(ax)
    finish(output / "figures", "rod_angle_tracking", fig)


def tracking_error_figure(output, raw, ref, cutoff):
    _, time, tip_ref, com_ref, tip, com = precontact_trajectories(raw, ref, cutoff)
    tip_error = 1000 * np.linalg.norm(tip - tip_ref, axis=1)
    com_error = 1000 * np.linalg.norm(com - com_ref, axis=1)
    columns(output / "raw_data/tracking_error.csv", {"time_s": time, "hook_tip_error_mm": tip_error, "com_error_mm": com_error})
    fig, ax = figure()
    ax.plot(time, tip_error, label="Hook tip")
    ax.plot(time, com_error, label="CoM")
    ax.set(xlabel="Time (s)", ylabel="Position error (mm)")
    legend(ax)
    finish(output / "figures", "tracking_error", fig)
    return {"hook_tip_rms_mm": float(np.sqrt(np.mean(tip_error ** 2))), "hook_tip_peak_mm": float(tip_error.max()),
            "com_rms_mm": float(np.sqrt(np.mean(com_error ** 2))), "com_peak_mm": float(com_error.max())}


def velocity_audit(output, nominal, com_source, ht_ref):
    com_ref = read_npz(com_source.parent.parent / "reference" / f"{com_source.stem}.npz")
    records = []
    model = mujoco.MjModel.from_xml_path(str(RING))
    geometry = HookGeometry.measure(model)
    rod_sites = [object_id(model, "site", name) for name in ("hook_joint_center", "rod_end")]
    dx, _, dz = geometry.tip_offset
    end = max(first_contact(raw) for raw in nominal.values()) + .25
    for key, raw in nominal.items():
        time = raw["time"]
        if key == "com":
            ref_time = np.r_[com_ref["time"], com_ref["lift_time"][1:]]
            velocity = np.r_[com_ref["com_vel"][:, 0], com_ref["lift_com_derivatives"][1, 1:, 0]]
            acceleration_x = np.r_[com_ref["com_acc"][:, 0], com_ref["lift_com_derivatives"][2, 1:, 0]]
        else:
            ref_time = ht_ref["time"]
            velocity = ht_ref["com_derivatives"][1, :, 0]
            acceleration_x = ht_ref["com_derivatives"][2, :, 0]
        np.testing.assert_allclose(time, ref_time, rtol=0, atol=1e-12)
        ticks = np.rint(raw["ref_time"] / (time[1] - time[0])).astype(int)
        np.testing.assert_allclose(velocity[ticks], raw["ref_com_vel"][:, 0], rtol=0, atol=1e-12)
        np.testing.assert_allclose(acceleration_x[ticks], raw["ref_com_acc"][:, 0], rtol=0, atol=1e-12)

        cutoff = first_contact(raw)
        selected = np.flatnonzero(time <= end + 1e-12)
        t = time[selected]
        com, tip = raw["com_vel"][selected, 0], raw["tip_vel"][selected, 0]
        beta_f = raw["beta"][selected]
        beta_rate_f = rod_rates(model, mujoco.MjData(model), raw, selected, rod_sites)
        relative = tip - com
        from_rod = ((geometry.length - dz) * np.cos(beta_f) - dx * np.sin(beta_f)) * beta_rate_f
        precontact = t < cutoff
        np.testing.assert_allclose(relative[precontact], from_rod[precontact], rtol=0, atol=1e-9)
        fields = {"reference_com_vx_mps": velocity[selected], "reference_com_ax_mps2": acceleration_x[selected],
                  "actual_com_vx_mps": com, "actual_tip_vx_mps": tip, "tip_minus_com_vx_mps": relative,
                  "tip_minus_com_vx_from_rod_mps": from_rod, "beta_deg": -np.rad2deg(beta_f),
                  "beta_rate_radps": -beta_rate_f}
        if key == "ht":
            tip_ref = ht_ref["approach_tip_derivatives"]
            for index, name in ((1, "reference_tip_vx_mps"), (2, "reference_tip_ax_mps2")):
                fields[name] = np.full(len(t), np.nan)
                valid = selected < tip_ref.shape[1]
                fields[name][valid] = tip_ref[index, selected[valid], 0]
        columns(output / f"raw_data/velocity_audit_{key}.csv", {"time_s": t, **fields})
        impact = np.searchsorted(t, cutoff)
        peak = int(np.argmax(tip[:impact]))
        trough = peak + int(np.argmin(tip[peak:impact]))
        crossing = plane_crossing(raw)
        if crossing is None:
            raise ValueError(f"The archived nominal {key} run has no forward crossing")
        event_times = {"base_acceleration_ramp_end": RAMP, "precontact_tip_speed_maximum": t[peak],
                       "following_precontact_tip_speed_minimum": t[trough], "nominal_target_plane": PLANE_TIME,
                       "actual_first_forward_crossing": crossing["time"], "first_contact": cutoff,
                       "planned_lift_start": float(raw["planned_lift_start_s"])}
        for event, ts in event_times.items():
            records.append({"method": METHODS[key], "event": event, "time_s": ts,
                            "relative_to_first_contact_s": ts - cutoff,
                            **{name: np.interp(ts, t, values) for name, values in fields.items()}})
    fields = list(dict.fromkeys(name for record in records for name in record))
    write_rows(output / "raw_data/velocity_audit_events.csv", [{name: record.get(name) for name in fields}
                                                             for record in records])


def comparison_figures(output, raw_com, raw_ht):
    pairs = (("com", "C0", raw_com), ("ht", "C1", raw_ht))
    contacts = {key: first_contact(raw) for key, _, raw in pairs}
    assert all(t is not None for t in contacts.values())
    # Fixed display rule: the full approach plus the first 250 ms after the later nominal impact.
    end = max(contacts.values()) + .25
    entries = []
    times = {}
    for key, color, raw in pairs:
        use = raw["time"] <= end + 1e-12
        t = raw["time"][use]
        actual, velocity = raw["tip"][use], raw["tip_vel"][use]
        i = np.searchsorted(t, contacts[key])
        np.testing.assert_allclose(t[i], contacts[key], atol=1e-12, rtol=0)
        times[key] = (color, t, actual, velocity, i)
        entries.extend({"method": METHODS[key], "time_s": a, "x_m": p[0], "z_m": p[2], "forward_speed_mps": v[0],
                        "phase": "precontact" if j < i else ("at_contact" if j == i else "after_contact")}
                       for j, (a, p, v) in enumerate(zip(t, actual, velocity)))
    target = raw_ht["target_center"][0]
    np.testing.assert_array_equal(target, raw_com["target_center"][0])
    write_rows(output / "raw_data/hook_tip_comparison.csv",
               [{k: r[k] for k in ("method", "time_s", "x_m", "z_m", "phase")} for r in entries]
               + [{"method": "Target center", "time_s": None, "x_m": target[0], "z_m": target[2], "phase": "target"}])
    write_rows(output / "raw_data/velocity_comparison.csv",
               [{k: r[k] for k in ("method", "time_s", "forward_speed_mps", "phase")} for r in entries])
    events = []
    for key, _, raw in pairs:
        _, t, pos, vel, i = times[key]
        plane = plane_crossing(raw)
        j = max(0, i - 1)
        events.append({"method": METHODS[key], "first_contact_s": t[i], "first_contact_x_m": pos[i, 0],
                       "first_contact_z_m": pos[i, 2], "first_contact_tip_vx_mps": vel[i, 0],
                       "last_precontact_tip_vx_mps": vel[j, 0],
                       "target_center_x_m": target[0], "target_center_z_m": target[2],
                       "first_forward_target_plane_crossing_s": plane["time"] if plane else None,
                       "first_forward_target_plane_crossing_vx_mps": plane["velocity"][0] if plane else None,
                       "window_end_s": t[-1]})
    write_rows(output / "raw_data/nominal_events.csv", events)

    fig, ax = figure()
    fig.subplots_adjust(top=.715)
    labels = {"com": "CoM", "ht": "Hook tip"}
    for key, (color, _, pos, _, i) in times.items():
        ax.plot(pos[:i+1, 0], pos[:i+1, 2], color=color, label=labels[key])
        ax.plot(pos[i:, 0], pos[i:, 2], color=color, alpha=.48)
        ax.plot(pos[i, 0], pos[i, 2], "o", color=color, markerfacecolor="white", markersize=4, zorder=4)
    ax.plot(target[0], target[2], "+", color="black", label="Target", zorder=5)
    handles, _ = ax.get_legend_handles_labels()
    handles.extend((Line2D([], [], marker="o", color=".35", markerfacecolor="white", linestyle="None",
                           markersize=4, label="First contact"),
                    Line2D([], [], color=".35", alpha=.48, label="After contact")))
    ax.set(xlabel="x (m)", ylabel="z (m)")
    legend(ax, handles=handles)
    finish(output / "figures", "hook_tip_comparison", fig)

    fig, ax = figure()
    for key, (color, time, _, vel, i) in times.items():
        ax.plot(time[:i+1], vel[:i+1, 0], color=color, label=labels[key])
        ax.plot(time[i:], vel[i:, 0], color=color, alpha=.48)
        ax.axvline(time[i], color=color, linestyle="--", linewidth=1)
    handles, _ = ax.get_legend_handles_labels()
    handles.extend((Line2D([], [], color=".35", linestyle="--", linewidth=1, label="First contact"),
                    Line2D([], [], color=".35", alpha=.48, label="After contact")))
    ax.set(xlabel="Time (s)", ylabel="Forward velocity (m/s)")
    legend(ax, handles=handles)
    finish(output / "figures", "velocity_comparison", fig)
    return events


class Reference:
    """Analytic nominal inputs and one-sided extrema across the frozen polynomial joins."""

    def __init__(self, model, geometry, initial, cutoff):
        self.model, self.geometry, self.initial = model, geometry, initial
        self.cutoff = cutoff
        hinge = object_id(model, "joint", "hook_hinge")
        damping = model.dof_damping[model.jnt_dofadr[hinge]]
        self.kd = float(damping / (geometry.hanging_mass * geometry.length**2))
        self.audit = {"l_m": float(geometry.length), "m_e_kg": float(geometry.hanging_mass),
                      "gravity_mps2": float(-model.opt.gravity[2]), "c_n_m_s_per_rad": float(damping),
                      "k_d_per_s": self.kd, "pivot_offset_m": geometry.pivot_offset.tolist()}
        np.testing.assert_allclose(geometry.pivot_offset, 0., atol=1e-12, rtol=0)

    def plan(self, time):
        base = biased_approach(self.model, self.geometry, self.initial, time, "ht", np.zeros(3))
        return reconstructed(self.model, self.geometry, base, time, local_patch(time, AX))

    def evaluate(self, time):
        plan = self.plan(time)
        return {**reference_coefficients(plan, self.audit), "reference_axial_tension_N": plan["tension"],
                "beta_d_paper_rad": -plan["beta"], "beta_d_rate_paper_rad_s": -plan["beta_rate"],
                "a_Qx_mps2": plan["com_acc"][:, 0], "a_Qz_mps2": plan["com_acc"][:, 2]}

    def scalar(self, t, key):
        if t == 0.:
            return self.evaluate(np.array([0., self.cutoff]))[key][0]
        return self.evaluate(np.array([0., t]))[key][-1]

    def grid_and_limits(self, spacing):
        boundaries = [0., *[t for t in (PATCH_START, RAMP, PLANE_TIME) if t < self.cutoff], self.cutoff]
        intervals = [np.linspace(left, np.nextafter(right, left), int(np.ceil((right-left)/spacing))+1)
                     for left, right in zip(boundaries[:-1], boundaries[1:])]
        selected = {
            STIFFNESS: STIFFNESS_RATE, STIFFNESS_RATE: "k_p_ddot_per_s4", RATIO: "epsilon_required_dot_per_s2",
            "reference_axial_tension_N": "t_d_dot_n_per_s",
        }
        limits = {key: [] for key in selected}
        for t in intervals:
            values = self.evaluate(t)
            for key, derivative in selected.items():
                roots = extrema_times(t, values[derivative], lambda x: self.scalar(x, derivative))
                samples = self.evaluate(roots)[key]
                limits[key].extend((float(samples.min()), float(samples.max())))
        return np.concatenate(intervals), {k: (min(v), max(v)) for k, v in limits.items()}


def integrate(reference, time, meshes):
    x0 = np.array([[np.deg2rad(a), v] for a, v in PERTURBATIONS]).ravel()
    states = []
    for mesh, step, rtol, atol in zip(meshes, (.008, .004), (2e-10, 2e-12), (5e-13, 5e-15)):
        stiffness = reference.evaluate(mesh)[STIFFNESS]

        def dynamics(t, y):
            pairs = y.reshape(-1, 2)
            e, omega = pairs.T
            kp = np.interp(t, mesh, stiffness)
            return np.column_stack((omega, -reference.kd * omega - kp * e)).ravel()

        solution = solve_ivp(dynamics, (0., reference.cutoff), x0, t_eval=time, method="DOP853",
                             rtol=rtol, atol=atol, max_step=step)
        assert solution.success
        states.append(solution.y.T.reshape(len(time), -1, 2))
    np.testing.assert_allclose(*states, atol=1e-7, rtol=0)
    return states[-1], float(np.max(abs(states[0] - states[1])))


def plot_lyapunov(output, time, angle_v, rate_v):
    fig, ax = figure()
    ax.plot(time, angle_v, label=r"$e_\beta(0)=\pm3^\circ$")
    ax.plot(time, rate_v, label=r"$\dot e_\beta(0)=\pm0.3$ rad/s")
    ax.set(xlabel="Time (s)", ylabel=r"$V$ (rad$^2$/s$^2$)")
    ax.set_ylim(bottom=0.)
    legend(ax)
    finish(output / "figures", "lyapunov_function", fig)


def stability_figures(output, model, geometry, initial, raw, frozen, cutoff):
    ref = Reference(model, geometry, initial, cutoff)
    archived_t = frozen["time"][:frozen["approach_tip_derivatives"].shape[1]]
    plan = ref.plan(archived_t)
    np.testing.assert_array_equal(plan["tip_all_derivatives"], frozen["approach_tip_derivatives"])
    for i, key in enumerate(("pos", "vel", "acc", "jerk", "snap")):
        stop = len(archived_t) if i < 3 else len(archived_t) - 1
        np.testing.assert_allclose(plan[f"com_{key}"][:stop], frozen["com_derivatives"][i, :stop], atol=1e-11, rtol=0)
    coarse, limits_coarse = ref.grid_and_limits(.00025)
    mesh, limits = ref.grid_and_limits(.00005)
    for key in limits:
        np.testing.assert_allclose(limits[key], limits_coarse[key], atol=1e-7, rtol=0, err_msg=key)
    fields = ref.evaluate(mesh)
    lower = max(0., limits[RATIO][1])
    feasible = limits[STIFFNESS][0] > 0. and lower < ref.kd
    # Keep the archived epsilon if certified, otherwise use a feasible midpoint, or a fixed diagnostic value.
    if feasible:
        epsilon = PREVIOUS_EPSILON if lower < PREVIOUS_EPSILON < ref.kd else (lower + ref.kd) / 2
    else:
        epsilon = ref.kd / 2
    time = raw["time"][raw["time"] < cutoff]
    values = ref.evaluate(time)
    state, convergence = integrate(ref, time, (coarse, mesh))
    error, rate = state.transpose(2, 0, 1)
    kp = values[STIFFNESS]
    margin = epsilon * kp - .5 * values[STIFFNESS_RATE]
    v = .5 * (rate**2 + (kp[:, None] + epsilon * ref.kd) * error**2) + epsilon * error * rate
    vdot = (epsilon - ref.kd) * rate**2 - margin[:, None] * error**2
    dense_margin = epsilon * fields[STIFFNESS] - .5 * fields[STIFFNESS_RATE]
    alpha, beta = {}, {}
    labels = (r"$e_\beta(0)=\pm3^\circ$", r"$\dot e_\beta(0)=\pm0.3$ rad/s")
    cases = ("angle_minus3deg", "angle_plus3deg", "rate_minus0p3radps", "rate_plus0p3radps")
    summary_cases = []
    fig, ax = figure()
    for i, name in enumerate(cases):
        values_deg = np.rad2deg(error[:, i])
        pair = i // 2
        ax.plot(time, values_deg, color=f"C{pair}", label=labels[pair] if i % 2 == 0 else None)
        alpha[f"{name}_error_deg"] = values_deg
        alpha[f"{name}_error_rate_radps"] = rate[:, i]
        beta[f"{name}_V_rad2_per_s2"] = v[:, i]
        beta[f"{name}_Vdot_rad2_per_s3"] = vdot[:, i]
        summary_cases.append({"case": name, "angular_error_peak_deg": float(np.max(abs(values_deg))),
                              "angular_error_last_deg": float(values_deg[-1]), "V_initial": float(v[0, i]),
                              "V_last": float(v[-1, i]), "Vdot_peak": float(np.max(vdot[:, i]))})
    ax.set(xlabel="Time (s)", ylabel="Angular error (deg)")
    legend(ax)
    finish(output / "figures", "angular_error", fig)
    columns(output / "raw_data/angular_error.csv", {"time_s": time, **alpha})
    np.testing.assert_allclose(v[:, 0], v[:, 1], atol=1e-12, rtol=0)
    np.testing.assert_allclose(v[:, 2], v[:, 3], atol=1e-12, rtol=0)
    plot_lyapunov(output, time, v[:, 1], v[:, 3])
    columns(output / "raw_data/lyapunov_function.csv", {"time_s": time, **beta})
    columns(output / "raw_data/stability_reference.csv", {"time_s": mesh, **fields,
                                                           "margin_for_plotted_epsilon_per_s3": dense_margin})
    return {**ref.audit, "first_contact_s": cutoff, "integration_endpoint_is_contact_left_limit": True,
            "last_plotted_precontact_sample_s": float(time[-1]),
            "kp_min_max_per_s2": limits[STIFFNESS], "kpdot_min_max_per_s3": limits[STIFFNESS_RATE],
            "minimum_reference_tension_N": limits["reference_axial_tension_N"][0],
            "epsilon_required_max_per_s": limits[RATIO][1],
            "sufficient_condition_holds": feasible, "epsilon_interval_open_per_s": [lower, ref.kd] if feasible else None,
            "epsilon_used_per_s": epsilon, "epsilon_used_diagnostic_only": not feasible,
            "minimum_sampled_margin_per_s3": float(min(dense_margin)),
            "reference_residual_rms_rad_per_s2": float(np.sqrt(np.trapz(fields[RESIDUAL]**2, mesh) / cutoff)),
            "reference_residual_peak_rad_per_s2": float(max(abs(fields[RESIDUAL]))),
            "kp_identity_max_difference_per_s2": float(max(abs(fields[STIFFNESS] - fields["k_p_tension_per_s2"]))),
            "integration_grid_convergence_max_rad_or_radps": convergence, "perturbations": summary_cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--figure-revision-only", action="store_true",
                        help="Replace the reconstruction figure, add rod tracking, replot V and audit archived velocities")
    args = parser.parse_args()
    output = args.output.resolve()
    protocol = json.loads((output / "protocol.json").read_text())
    assert protocol["ht_pva_target_plane_ax_mps2"] == AX
    method_paths = {k: (output / p).resolve() for k, p in protocol["nominal_sources_relative_to_output"].items()}
    for source in method_paths.values():
        assert sha256(source) == protocol["nominal_source_hashes"][str(source.relative_to(ROOT))]
    for name in ("figures", "raw_data"):
        (output / name).mkdir(exist_ok=True)
    plt.style.use("default")
    plt.rcParams.update({"figure.figsize": (3.55, 2.55), "pdf.fonttype": 42})
    nominal = {k: read_npz(method_paths[k]) for k in ("com", "ht")}
    for key in ("initial_qpos", "initial_qvel", "initial_ctrl"):
        np.testing.assert_array_equal(nominal["ht"][key], nominal["com"][key])
    ref = read_npz(output / "references" / f"{NOMINAL}.npz")
    velocity_audit(output, nominal, method_paths["com"], ref)
    cutoff = first_contact(nominal["ht"])
    assert cutoff is not None
    revised_reconstruction_figures(output, nominal["ht"], ref, cutoff)
    if args.figure_revision_only:
        saved = np.genfromtxt(output / "raw_data/lyapunov_function.csv", delimiter=",", names=True)
        plot_lyapunov(output, saved["time_s"], saved["angle_plus3deg_V_rad2_per_s2"],
                       saved["rate_plus0p3radps_V_rad2_per_s2"])
        for suffix in ("pdf", "png"):
            (output / "figures" / f"trajectory_reconstruction.{suffix}").unlink(missing_ok=True)
        return
    (output / "tables").mkdir(exist_ok=True)
    records = read_rows(output / "trials.csv")
    assert len(records) == 300
    final_tables(output, records)
    model, geometry, _, initial, _ = initialize(DISTANCE)
    cutoff = acceleration_figures(output, model, geometry, nominal["ht"])
    tracking = tracking_error_figure(output, nominal["ht"], ref, cutoff)
    events = comparison_figures(output, nominal["com"], nominal["ht"])
    stability = stability_figures(output, model, geometry, initial, nominal["ht"], ref, cutoff)
    stability["minimum_actual_precontact_axial_tension_N"] = float(
        min(nominal["ht"]["tension"][nominal["ht"]["time"] < cutoff]))
    (output / "stability.json").write_text(json.dumps(stability, indent=2) + "\n")
    (output / "nominal_summary.json").write_text(json.dumps({"tracking": tracking, "events": events}, indent=2) + "\n")


if __name__ == "__main__":
    main()
