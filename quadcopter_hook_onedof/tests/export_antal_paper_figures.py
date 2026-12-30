"""Export the three formal tables, six standalone plots and precontact stability audit."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from shutil import copyfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
import mujoco
import numpy as np

from analyze_ht_pva_stability import extrema_times, reference_coefficients, rms
from export_paper_final_grasping import aggregate, read_rows, uncertainty, write_rows
from render_antal_paper_side import OUTPUT
from run_antal_hover_paper_trials import LIFT_START, OUTPUT as SOURCE, RAMP, ROOT, RING, SPEED, initialize
from run_closed_ring_cruise_trials import plan_approach
from run_paper_final_grasping import CONTACT_RATIO, CONTROL_DT, HEIGHT, METHODS, sha256
from quadcopter_hook_onedof.planning.phase1_geometry import capsules, object_id
from quadcopter_hook_onedof.tests.run_phase21_contact import read_npz
from quadcopter_hook_onedof.tests.run_phase22_approx import TAU, measured_hook, validate_site_state
from quadcopter_hook_onedof.tests.run_phase23_boundary import plane_crossing


CONDITIONS = {"clean": "Accurate target position", "noisy": r"Target position error ($\pm 3$ mm per axis)"}
TASK = ("approach_grasp_s", "lifting_s", "total_s")
PERFORMANCE = ("crossing_radial_mm", "peak_contact_force_N", "peak_joint_deg", "com_rmse_mm")
PREVIOUS_EPSILON = .27400455


def float_or_missing(value):
    return float(value) if value != "" else None


def checked_inputs():
    protocol = json.loads((SOURCE / "protocol.json").read_text())
    earlier = json.loads((SOURCE / "frozen_dynamic_manifest.json").read_text())
    for path, digest in {**earlier["sha256_by_workspace_path"], **protocol["inputs_sha256"]}.items():
        if sha256(ROOT / path) != digest:
            raise ValueError(f"Frozen file has changed: {path}")
    assert sha256(RING) == protocol["ring_sha256"] and mujoco.__version__ == protocol["mujoco_version"]
    trials = read_rows(SOURCE / "trials.csv")
    samples = {int(row["trial"]): row for row in read_rows(SOURCE / "paired_samples.csv")}
    expected = {(condition, trial, method) for condition in CONDITIONS for trial in samples for method in METHODS}
    assert len(trials) == len(expected) == 300 and set(samples) == set(range(1, 51))
    sources = {name: sha256(SOURCE / name) for name in ("protocol.json", "paired_samples.csv", "trials.csv",
                                                       "nominal.csv", "frozen_dynamic_manifest.json")}
    for row in trials:
        key = (row["condition"], int(row["trial"]), row["method_key"])
        expected.remove(key)
        assert row["child_seed"] == samples[key[1]]["child_seed"]
        for axis in "yz":
            source = samples[key[1]][f"estimate_d{axis}_mm"] if key[0] == "noisy" else "0"
            assert float(row[f"estimate_d{axis}_mm"]) == float(source)
        assert row["success"] in ("True", "False") and row["method"] == METHODS[key[2]]
    nominal = {r["method_key"]: (SOURCE / r["source_npz"]).resolve() for r in read_rows(SOURCE / "nominal.csv")}
    assert not expected and set(nominal) == set(METHODS)
    return protocol, trials, nominal, sources


def freeze(output, protocol, trials, nominal, sources):
    archives = {(SOURCE / row["source_npz"]).resolve() for row in trials} | set(nominal.values())
    pinned = [ROOT / "ctrl/GeomControl.py", ROOT / "ctrl/RobustGeomControl.py", RING,
              ROOT / "assets/quad_model.stl", ROOT / "assets/hook.stl",
              SOURCE / "antal_hover_settings.json", SOURCE / "hover_route.json",
              SOURCE / "reference/nominal_00_ht.npz"]
    config = {"purpose": "Formal paper default simulation", "source": str(SOURCE.relative_to(ROOT)),
              **protocol, "hook_contact_time_constant_s": TAU, "control_period_s": CONTROL_DT,
              "ring_clear_bore_mm": 20., "effective_opening_radius_mm": 5.,
              "hook_pair_solref": [TAU, 1.], "nominal_dynamic_terminal_acceleration_mps2": [0., 0., 0.],
              "success": {"minimum_payload_ground_clearance_m": HEIGHT, "contact_fraction_threshold": CONTACT_RATIO,
                          "planned_lift_contact_window_s": 2., "final_hold_window_s": .5},
              "formal_record_count": len(trials), "source_tables_sha256": sources,
              "pinned_files_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in pinned},
              "representative_trial_rule": "Use the unperturbed nominal record of each method; excludes formal trials",
              "representative_sources": {method: str(p.relative_to(ROOT)) for method, p in nominal.items()},
              "archive_manifest": "archive_sha256.csv"}
    (output / "formal_default.json").write_text(json.dumps(config, indent=2) + "\n")
    write_rows(output / "archive_sha256.csv", [{"workspace_path": str(p.relative_to(ROOT)), "sha256": sha256(p)}
                                              for p in sorted(archives)])
    for name in ("trials.csv", "paired_samples.csv", "nominal.csv"):
        copyfile(SOURCE / name, output / "raw_data" / name)


def booktabs(path, caption, label, headers, groups, note):
    ncol = len(headers)
    row_end = r" \\"
    lines = [r"\begin{table*}[t]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{tab:{label}}}",
             r"\begin{tabular}{l" + "r" * (ncol - 1) + "}", r"\toprule", " & ".join(headers) + row_end,
             r"\midrule"]
    for index, (condition, rows) in enumerate(groups.items()):
        if index:
            lines.append(r"\addlinespace")
        lines.append(rf"\multicolumn{{{ncol}}}{{l}}{{\textit{{{CONDITIONS[condition]}}}}}" + row_end)
        lines += [" & ".join(row) + row_end for row in rows]
    lines += [r"\bottomrule", r"\end{tabular}", r"\par\smallskip{\footnotesize " + note + "}", r"\end{table*}"]
    path.write_text("\n".join(lines) + "\n")


def tables(folder, trials):
    cells = {(c, m): [{**r, "success": r["success"] == "True",
                         **{key: float_or_missing(r[key]) for key in (*TASK, *PERFORMANCE)}}
                        for r in trials if (r["condition"], r["method_key"]) == (c, m)]
             for c in CONDITIONS for m in METHODS}
    titles = ("Grasping success rate", "Task completion time", "Performance comparison")
    stems = ("table_I_grasping_success_rate", "table_II_task_completion_time", "table_III_performance_comparison")
    headers = (("Method", "Successful trials", "Total trials", r"Success rate (\%)"),
               ("Method", r"\shortstack{Approach and\\grasping time (s)}", "Lifting time (s)", "Total task time (s)"),
               ("Method", r"\shortstack{Hook tip position error at\\the target plane (mm) ($n$)}",
                r"\shortstack{Peak contact\\force (N)}", r"\shortstack{Peak joint\\angle (deg)}",
                r"\shortstack{CoM tracking\\RMSE (mm)}"))
    notes = ("Counts include all 50 paired trials per method in each condition. Success requires sustained physical "
             "engagement and the prescribed lift.",
             r"Mean $\pm$ sample standard deviation across successful trials. Time starts at task initiation. "
             r"Approach and grasping ends at sustained 1 mm lift onset. Completion requires 0.10 m of sustained lift.",
             r"Mean $\pm$ sample standard deviation across successful trials. The hook tip position error is radial "
             r"in the true target plane. Its $n$ counts trials with a measured crossing. Missing crossings are excluded "
             r"from that metric. The remaining metrics are evaluated from task initiation to completion.")
    for i, (title, stem, header, note) in enumerate(zip(titles, stems, headers, notes)):
        data, text = [], {condition: [] for condition in CONDITIONS}
        for (condition, key), rows in cells.items():
            method = METHODS[key]
            common = {"condition": condition, "success_n": sum(r["success"] for r in rows), "trials_n": len(rows)}
            if i == 0:
                rate = 100 * common["success_n"] / common["trials_n"]
                data.append({**common, "method": method, "success_rate_pct": rate})
                text[condition].append([method, str(common["success_n"]), str(common["trials_n"]), f"{rate:.0f}"])
            else:
                metrics = TASK if i == 1 else PERFORMANCE
                row = aggregate(rows, metrics)
                data.append({**common, **row})
                text[condition].append([method, *[uncertainty(row, metric, count=metric == "crossing_radial_mm")
                                                   for metric in metrics]])
        write_rows(folder / f"{stem}.csv", data)
        booktabs(folder / f"{stem}.tex", title, stem, header, text, note)


def finish(figures, stem, fig):
    fig.savefig(figures / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(figures / f"{stem}.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def columns(path, fields):
    np.savetxt(path, np.column_stack(list(fields.values())), delimiter=",", header=",".join(fields), comments="")


def first_contact(archive):
    events = archive["contact_time"] if "contact_time" in archive else np.array([])
    forces = archive["contact_force_local"][:, 0] if len(events) else np.array([])
    loaded = events[forces > 0.]
    return float(loaded.min()) if len(loaded) else None


def acceleration(model, geometry, trace, output, *, plot=True):
    # Restore logged states and applied controls, then recompute world accelerations at their exact times.
    data = mujoco.MjData(model)
    sites = [object_id(model, "site", name) for name in ("hook_joint_center", "rod_end", "hook0_tip", "capture_center")]
    bodies = [object_id(model, "body", name) for name in ("rod", "hook1")]
    drone = object_id(model, "body", "drone")
    end_geom = replace(geometry, tip_offset=np.zeros(3))
    cutoff = first_contact(trace)
    assert cutoff is not None
    count = np.searchsorted(trace["time"], cutoff, side="left")
    time = trace["time"][:count]
    ends, tips = np.empty((2, count, 3))
    for i, t in enumerate(time):
        data.time = t
        data.qpos[:] = trace["qpos"][i]
        data.qvel[:] = trace["qvel"][i]
        data.ctrl[:] = trace["control"][i]
        data.qacc_warmstart[:] = 0.
        mujoco.mj_forward(model, data)
        measured = measured_hook(model, data, sites, bodies, geometry)
        validate_site_state(model, data, geometry, end_geom, drone, measured)
        np.testing.assert_allclose(measured["tip_vel"], trace["tip_vel"][i], atol=1e-11, rtol=0)
        ends[i], tips[i] = measured["end_acc"], measured["tip_acc"]
    difference = tips - ends
    delta = np.linalg.norm(difference, axis=1)
    relative = delta / np.linalg.norm(ends - model.opt.gravity, axis=1)
    data_folder = output / "raw_data"
    columns(data_folder / "precontact_acceleration_xyz.csv", {"time_s": time,
            **{f"a_{point}_{axis}_mps2": arr[:, j] for point, arr in (("E", ends), ("H", tips), ("H_minus_E", difference))
               for j, axis in enumerate("xyz")}, "difference_norm_mps2": delta, "relative_error": relative})
    entries = [(axis, component) for axis, component in zip("xyz", difference.T)]
    entries += [("vector_norm", delta), ("relative_percent", 100 * relative)]
    write_rows(data_folder / "precontact_acceleration_statistics.csv", [
        {"quantity": name, "rms": rms(values), "peak_abs": np.max(abs(values)),
         "n": count, "last_sample_s": time[-1], "first_contact_s": cutoff} for name, values in entries])
    for axis, i in (("x", 0), ("z", 2)):
        stem = f"acceleration_{axis}"
        columns(data_folder / f"{stem}.csv", {"time_s": time, "a_E_mps2": ends[:, i], "a_H_mps2": tips[:, i],
                                                "a_H_minus_E_mps2": difference[:, i]})
        if not plot:
            continue
        fig = plt.figure()
        ax = fig.gca()
        ax.plot(time, ends[:, i], label="Rod end E")
        ax.plot(time, tips[:, i], label="Hook tip H")
        ax.set(xlabel="Time (s)", ylabel=rf"{axis}-acceleration (m/s$^2$)")
        ax.legend()
        finish(output / "figures", stem, fig)
    return cutoff


def nominal_plots(model, traces, output):
    fig = plt.figure()
    ax = fig.gca()
    tip_rows, angle_rows = [], []
    colors = dict(zip(METHODS, plt.rcParams["axes.prop_cycle"].by_key()["color"]))
    for method in ("com", "ht"):
        raw = traces[method]
        t = raw["time"]
        upto = t < first_contact(raw)
        pos = raw["tip"][upto]
        ax.plot(pos[:, 0], pos[:, 2], color=colors[method], label=METHODS[method])
        tip_rows.extend({"series": METHODS[method], "time_s": ts, "x_m": xyz[0], "z_m": xyz[2]}
                        for ts, xyz in zip(t[upto], pos))
    raw = traces["ht"]
    state = mujoco.MjData(model)
    state.qpos[:] = raw["qpos"][0]
    mujoco.mj_kinematics(model, state)
    hook = object_id(model, "body", "hook1")
    a, b, radii = capsules(model, state, hook)
    geoms = np.flatnonzero((model.geom_bodyid == hook) & (model.geom_type == mujoco.mjtGeom.mjGEOM_CAPSULE))
    ring = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(g)).startswith("payload_ring_") for g in geoms]
    assert sum(ring) == 16
    lo = np.min(np.minimum(a[ring, 2], b[ring, 2]) - radii[ring])
    hi = np.max(np.maximum(a[ring, 2], b[ring, 2]) + radii[ring])
    x = raw["target_center"][0, 0]
    ax.plot([x, x], [lo, hi], color="black", label="Payload ring")
    tip_rows.extend({"series": "Payload ring", "time_s": None, "x_m": x, "z_m": z} for z in (lo, hi))
    ax.set(xlabel="x (m)", ylabel="z (m)")
    ax.legend()
    write_rows(output / "raw_data/hook_tip_trajectory.csv", tip_rows)
    finish(output / "figures", "hook_tip_trajectory", fig)
    fig = plt.figure()
    ax = fig.gca()
    for method, raw in traces.items():
        time, angle = raw["time"], np.degrees(raw["alpha"])
        ax.plot(time, angle, label=METHODS[method])
        angle_rows.extend({"method": METHODS[method], "time_s": t, "joint_angle_deg": alpha}
                          for t, alpha in zip(time, angle))
    ax.set(xlabel="Time (s)", ylabel="Joint angle (deg)")
    ax.legend()
    write_rows(output / "raw_data/passive_joint_angle.csv", angle_rows)
    finish(output / "figures", "passive_joint_angle", fig)


def crossing_plots(trials, target, output):
    gathered = {condition: [] for condition in CONDITIONS}
    for row in trials:
        path = (SOURCE / row["source_npz"]).resolve()
        with np.load(path) as archive:
            cross = plane_crossing(archive)
            contact = first_contact(archive)
        expected = float_or_missing(row["real_crossing_time_s"])
        assert (cross is None) == (expected is None)
        if cross is not None:
            np.testing.assert_allclose(cross["time"], expected, atol=1e-12, rtol=0)
        t = None if cross is None else cross["time"]
        if cross is None:
            phase = "no_crossing"
        elif contact is None or t < contact - 1e-12:
            phase = "before_contact"
        elif t > contact + 1e-12:
            phase = "after_contact"
        else:
            phase = "at_contact"
        yz = [None, None] if cross is None else 1000 * cross["disk_relative"][1:]
        gathered[row["condition"]].append({"trial": int(row["trial"]), "method": row["method"],
                                           "method_key": row["method_key"], "task_success": row["success"] == "True",
                                           "first_crossing_s": t, "first_carrier_payload_contact_s": contact,
                                           "crossing_phase": phase, "y_error_mm": yz[0], "z_error_mm": yz[1],
                                           "inside_effective_aperture": None if cross is None else
                                           np.linalg.norm(yz) <= 1000 * target.radius})
    counts = []
    palette = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    z_points = [r["z_error_mm"] for rows in gathered.values() for r in rows if r["z_error_mm"] is not None]
    radius = 1000 * target.radius
    z_limits = min(-radius, min(z_points)), max(radius, max(z_points))
    z_margin = .05 * (z_limits[1] - z_limits[0])
    for condition, rows in gathered.items():
        stem = f"target_plane_crossings_{condition}"
        write_rows(output / "raw_data" / f"{stem}.csv", rows)
        fig = plt.figure()
        ax = fig.gca()
        aperture = Circle((0., 0.), radius, fill=False, color="black", label="Effective opening")
        ax.add_patch(aperture)
        legends = []
        for (key, name), color in zip(METHODS.items(), palette):
            samples = [r for r in rows if r["method_key"] == key]
            counts.append({"condition": condition, "method": name, "trials": len(samples),
                           **{p: sum(r["crossing_phase"] == p for r in samples)
                              for p in ("before_contact", "at_contact", "after_contact", "no_crossing")}})
            legends.append(Line2D([], [], linestyle="None", marker="o", color=color, label=name))
            for success in (True, False):
                for phases, marker in (({"before_contact"}, "o"), ({"at_contact", "after_contact"}, "^")):
                    group = [r for r in samples if r["task_success"] == success and r["crossing_phase"] in phases]
                    if group:
                        ax.scatter([r["y_error_mm"] for r in group], [r["z_error_mm"] for r in group], marker=marker, s=15,
                                   facecolors=color if success else "none", edgecolors=color)
        for label, marker, face in (("Success", "o", "black"), ("Failure", "o", "none"),
                                     ("Before contact", "o", "black"), ("At or after contact", "^", "black")):
            legends.append(Line2D([], [], linestyle="None", marker=marker, color="black", markerfacecolor=face,
                                  label=label))
        ax.set(xlabel="y error (mm)", ylabel="z error (mm)")
        ax.set_ylim(z_limits[0] - z_margin, z_limits[1] + z_margin)
        ax.set_aspect("equal", adjustable="datalim")
        ax.legend(handles=[*legends, aperture], loc="upper left", bbox_to_anchor=(1.02, 1.))
        finish(output / "figures", stem, fig)
    write_rows(output / "raw_data/target_plane_crossing_counts.csv", counts)


def stability(model, geometry, initial, cutoff, output):
    audit = {"l_m": geometry.length, "m_e_kg": geometry.hanging_mass, "gravity_mps2": -model.opt.gravity[2]}
    hinge = object_id(model, "joint", "hook_hinge")
    c = model.dof_damping[model.jnt_dofadr[hinge]]
    kd = c / (geometry.hanging_mass * geometry.length**2)
    audit.update(c_n_m_s_per_rad=c, k_d_per_s=kd, hinge_minus_drone_com_m=geometry.pivot_offset.tolist())
    assert not np.any(abs(geometry.pivot_offset) > 1e-12)
    stored = read_npz(SOURCE / "reference/nominal_00_ht.npz")
    evaluated = plan_approach(model, geometry, initial, stored["time"], "ht", SPEED)
    for key in ("com_acc", "com_jerk", "com_snap", "beta", "beta_rate", "beta_acc", "tension"):
        np.testing.assert_array_equal(evaluated[key], stored[key])

    def evaluate(nodes):
        plan = plan_approach(model, geometry, initial, nodes, "ht", SPEED)
        return {**reference_coefficients(plan, audit), "tension_n": plan["tension"]}

    def scalar(t, key):
        nodes = np.array([0., t]) if t > 0 else np.array([0., cutoff])
        return evaluate(nodes)[key][int(t > 0)]

    def peaks(end, dt):
        grid = np.unique(np.r_[np.linspace(0, end, int(np.ceil(end / dt)) + 1), RAMP])
        values = evaluate(grid)
        limits = {}
        for key, slope in (("k_p_kinematic_per_s2", "k_p_dot_per_s3"),
                           ("k_p_dot_per_s3", "k_p_ddot_per_s4"), ("tension_n", "t_d_dot_n_per_s"),
                           ("epsilon_required_per_s", "epsilon_required_dot_per_s2")):
            times = extrema_times(grid, values[slope], lambda t: scalar(t, slope))
            series = evaluate(times)[key]
            limits[key] = (min(series), max(series))
        return grid, values, limits

    grid, values, limits = peaks(cutoff, .00005)
    _, _, coarse = peaks(cutoff, .00025)
    for key in limits:
        np.testing.assert_allclose(coarse[key], limits[key], atol=1e-8, rtol=0)
    _, _, entire_approach = peaks(float(LIFT_START), .00005)
    lower = max(0., limits["epsilon_required_per_s"][1])
    kp_min, kp_max = limits["k_p_kinematic_per_s2"]
    feasible = bool(kp_min > 0. and lower < kd)
    kp = values["k_p_kinematic_per_s2"]
    kpd = values["k_p_dot_per_s3"]
    margin = PREVIOUS_EPSILON * kp - .5 * kpd
    residual = values["reference_equation_residual_rad_per_s2"]
    agreement = np.max(abs(kp - values["k_p_tension_per_s2"]))
    summary = {**audit, "precontact_time_s": [0., cutoff], "endpoint_represents_left_limit": True,
               "planned_approach_end_s": float(LIFT_START), "kp_min_per_s2": kp_min, "kp_max_per_s2": kp_max,
               "kpdot_max_per_s3": limits["k_p_dot_per_s3"][1], "minimum_reference_tension_n": limits["tension_n"][0],
               "epsilon_required_max_per_s": limits["epsilon_required_per_s"][1],
               "epsilon_interval_open_per_s": [lower, kd] if feasible else None,
               "sufficient_condition_holds": feasible, "previous_epsilon_per_s": PREVIOUS_EPSILON,
               "previous_epsilon_min_sampled_margin_per_s3": min(margin),
               "reference_residual_rms_rad_per_s2": float(np.sqrt(np.trapz(residual**2, grid) / cutoff)),
               "reference_residual_peak_abs_rad_per_s2": np.max(abs(residual)),
               "max_kp_identity_abs_error_per_s2": agreement,
               "full_planned_approach_limits": entire_approach}
    (output / "stability.json").write_text(json.dumps(summary, indent=2) + "\n")
    columns(output / "raw_data/stability_reference.csv", {"time_s": grid, **values,
                                                           "previous_epsilon_margin_per_s3": margin})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    options = parser.parse_args()
    output = options.output
    protocol, trials, nominal, sources = checked_inputs()
    for folder in ("figures", "raw_data", "tables"):
        (output / folder).mkdir(parents=True, exist_ok=False)
    freeze(output, protocol, trials, nominal, sources)
    tables(output / "tables", trials)
    plt.style.use("default")
    model, geometry, target, initial, _ = initialize(protocol["distance_m"])
    traces = {method: read_npz(path) for method, path in nominal.items()}
    cutoff = acceleration(model, geometry, traces["ht"], output)
    nominal_plots(model, traces, output)
    crossing_plots(trials, target, output)
    stability(model, geometry, initial, cutoff, output)


if __name__ == "__main__":
    main()
