"""Audit original stage boundaries and export/compare the C5 planning revision."""

import argparse
import copy
import csv
import json
from pathlib import Path

import numpy as np

from quadcopter_hook_onedof.analysis.trajectory_feasibility import (
    derivative, digest, json_safe, peaks,
)
from quadcopter_hook_onedof.planning.export_hook_tip_reference import (
    COLUMNS, build_reference, export_reference,
)
from quadcopter_hook_onedof.planning.hook_tip_continuous import (
    construct_hook_tip_reference, make_segments, planner_parameters, reconstruct_analytic,
)


PACKAGE = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PACKAGE / "planning" / "config" / "hook_tip_continuous.json"
DEFAULT_OUTPUT = PACKAGE / "trajectories" / "continuity_revision"
EXTRA_COLUMNS = ("jx", "jy", "jz", "hook_jx", "hook_jy", "hook_jz",
                 "hook_sx", "hook_sy", "hook_sz", "hook_cx", "hook_cy", "hook_cz")


def legacy_boundary_audit(parameters):
    """Evaluate the actual cubic/quintic boundary polynomials, not CSV fits."""
    mode = parameters.get("terminal_mode", "position_velocity_acceleration")
    order = 1 if mode == "position_velocity" else 2
    segments, p, debug = make_segments(parameters, derivative_order=order)
    entries, time = [], 0.0
    for i in range(1, len(segments)):
        time += segments[i - 1].duration
        sides = []
        for segment, local in ((segments[i - 1], segments[i - 1].duration), (segments[i], 0)):
            h = segment.evaluate([local], order=5)
            q, cable, _ = reconstruct_analytic(h, p["effective_length"], debug["lateral_offset_world"])
            sides.append({"hook_derivatives_0_to_5": h[:, 0].tolist(),
                          "quad_derivatives_0_to_3": q[:, 0].tolist(),
                          "cable_derivatives_0_to_3": cable[:, 0].tolist()})
        entries.append({"t_nominal_s": time, "from_phase": segments[i - 1].name, "to_phase": segments[i].name,
                        "left": sides[0], "right": sides[1],
                        "jump_norm_hook_0_to_5": np.linalg.norm(np.asarray(sides[1]["hook_derivatives_0_to_5"]) - sides[0]["hook_derivatives_0_to_5"], axis=1).tolist(),
                        "jump_norm_cable_0_to_3": np.linalg.norm(np.asarray(sides[1]["cable_derivatives_0_to_3"]) - sides[0]["cable_derivatives_0_to_3"], axis=1).tolist(),
                        "jump_norm_quad_0_to_3": np.linalg.norm(np.asarray(sides[1]["quad_derivatives_0_to_3"]) - sides[0]["quad_derivatives_0_to_3"], axis=1).tolist()})
    return entries


def revision_table(reference, config, baseline_metadata):
    p, v, a, yaw, modes, durations, debug = reference
    metadata = copy.deepcopy(baseline_metadata)
    frame = config["frame"]
    angle = np.deg2rad(frame["enu_yaw_deg"])
    rotation = np.asarray(metadata["coordinate_frame"]["R_enu_from_planner"])
    offset = np.asarray(frame["enu_offset_m"])

    def transform(values, position=False):
        return np.asarray(values) @ rotation.T + (offset if position else 0)

    t, phase = debug["t_ref"], debug["phase_id_ref"]
    k, tc = debug["capture_index"], debug["capture_time_s"]
    flag = np.zeros(len(t)); flag[k] = 1
    h = debug["hook_derivatives_ref"]
    data = np.column_stack((t, transform(p, True), transform(v), transform(a),
        (yaw + angle + np.pi) % (2 * np.pi) - np.pi,
        transform(h[0], True), transform(h[1]), transform(h[2]),
        transform(debug["cable_dir_ref"]), debug["specific_tension_ref"], phase,
        np.full(len(t), tc), flag, transform(debug["quad_jerk_ref"]),
        transform(h[3]), transform(h[4]), transform(h[5])))
    if not np.all(np.isfinite(data)) or not np.all(np.diff(t) > 0):
        raise ValueError("Invalid revised reference data")
    columns = list(COLUMNS) + list(EXTRA_COLUMNS)
    phases = []
    for i, name in enumerate(debug["phase_names"]):
        rows = np.flatnonzero(phase == i)
        if not len(rows):
            raise ValueError("Sampling leaves an empty phase")
        phases.append({"phase_id": i, "name": name, "start_row": int(rows[0]), "row_count": len(rows),
                       "duration_nominal_s": durations[i], "start_nominal_s": float(debug["phase_knots_s"][i]),
                       "start_csv_s": float(t[rows[0]]), "last_csv_s": float(t[rows[-1]]),
                       "controller_mode": modes[rows[0]]})
    metadata.update({"planner_function": "hook_tip_continuous.construct_continuous_hook_tip_reference",
        "parameter_basis": "Legacy capture targets/geometry retained; shared derivative boundaries 0..5",
        "config": config, "columns": columns,
        "source_sha256": {"planning/hook_tip_continuous.py": digest(PACKAGE / "planning" / "hook_tip_continuous.py"),
                          "planning/hook_tip_flatness.py": digest(PACKAGE / "planning" / "hook_tip_flatness.py")},
        "sampling": {"dt_s": config["planner"]["dt"], "clock": "global index * dt" if debug["timing_mode"] == "grid_aligned" else "explicit timestamps with exact phase boundaries",
            "rows": len(t), "end_csv_s": float(t[-1]), "total_nominal_duration_s": float(sum(durations)),
            "phases": phases, "timing_mode": debug["timing_mode"],
            "legacy_nominal_durations_s": debug["legacy_nominal_durations_s"],
            "duration_changes_s": (np.asarray(durations) - debug["legacy_nominal_durations_s"]).tolist()},
        "analytic_boundary_states_planner_world": debug["boundary_states"],
        "derivatives": "Analytic Hook-tip 0..5; analytic normalized cable 0..3; analytic quad 0..3. jx/jy/jz are analytic CoM jerk.",
        "limitations": ["Planning reference only; actual contact/impact states are not reset or prescribed.",
            "Success/failure branches are offline alternatives, not an implemented event detector or physical load model.",
            "C5 continuity does not establish vehicle thrust/acceleration limits or grasp success.",
            "Success branch still ends at nonzero cruise velocity; future stop/continuation policy is required.",
            "Capture targets are preserved, but trajectory shape and pre-impact CoM state change; revalidate in MuJoCo.",
            "Exact-boundary timing mode requires timestamp-aware consumers, not index-only legacy simulation code."],
        "files": {}, "diagnostics": {}})
    metadata["planned_capture"] = {
        "row": k, "t_csv_s": tc, "t_nominal_s": tc, "sampling_delay_s": 0.0,
        "legacy_t_nominal_s": baseline_metadata["planned_capture"]["t_nominal_s"],
        "legacy_t_csv_s": baseline_metadata["planned_capture"]["t_csv_s"],
        "quad_position_enu_m": data[k, 1:4].tolist(), "quad_velocity_enu_mps": data[k, 4:7].tolist(),
        "quad_acceleration_enu_mps2": data[k, 7:10].tolist(), "yaw_enu_rad": float(data[k, 10]),
        "hook_position_enu_m": data[k, 11:14].tolist(), "hook_velocity_enu_mps": data[k, 14:17].tolist(),
        "hook_acceleration_enu_mps2": data[k, 17:20].tolist(),
        "payload_hook_point_enu_m": transform(debug["payload_hook_point_ref"], True).tolist(),
        "meaning": "Planned endpoint, not a measured physical impact state"}
    return data, metadata


def write_revision(data, metadata, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    k = metadata["planned_capture"]["row"]
    for name, rows in (("hook_tip_reference.csv", data), ("hook_tip_precontact_reference.csv", data[:k + 1])):
        path = directory / name
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(metadata["columns"])
            writer.writerows([[format(float(x), ".17g") for x in row] for row in rows])
        restored = np.loadtxt(str(path), delimiter=",", skiprows=1, ndmin=2)
        if not np.array_equal(restored, rows):
            raise ValueError("Revised CSV round trip failed")
        metadata["files"][name] = {"rows": len(rows), "sha256": digest(path), "round_trip_verified": True}
    (directory / "hook_tip_reference.metadata.json").write_text(json.dumps(json_safe(metadata), indent=2, allow_nan=False) + "\n")


def plot_comparison(cases, output_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    files = []
    for view in ("full", "precontact", "capture", "lift_cruise"):
        fig, axes = plt.subplots(4, 2, figsize=(13, 12), sharex=True)
        base_meta = cases["legacy"]["metadata"]
        capture_times = [c["metadata"]["planned_capture"]["t_csv_s"] for c in cases.values()]
        lift_times = [p["start_csv_s"] for c in cases.values() for p in c["metadata"]["sampling"]["phases"] if p["name"] == "hook_tip_cruise"]
        center = max(capture_times)
        lift_center = max(lift_times) if lift_times else center
        bounds = {"full": (0, max(c["data"][-1, 0] for c in cases.values())), "precontact": (0, center),
                  "capture": (min(capture_times) - 0.25, center + 0.25),
                  "lift_cruise": ((min(lift_times) if lift_times else lift_center) - 0.25, lift_center + 0.25)}[view]
        for name, case in cases.items():
            data, meta = case["data"], case["metadata"]
            t = data[:, 0]
            selected = (t >= bounds[0] - 1e-8) & (t <= bounds[1] + 1e-8)
            if view == "lift_cruise" and name == "revised_failure":
                continue
            jerk = data[:, 27:30] if data.shape[1] > len(COLUMNS) else derivative(data[:, 7:10], t)
            for row, (start, label) in enumerate(((1, "p (m)"), (4, "v (m/s)"), (7, "a (m/s^2)"), (None, "jerk (m/s^3)"))):
                values = jerk if start is None else data[:, start:start + 3]
                axes[row, 0].plot(t[selected], values[selected, 0], label=name)
                axes[row, 1].plot(t[selected], np.linalg.norm(values[selected], axis=1), label=name)
                axes[row, 0].set_ylabel(label + " x")
                axes[row, 1].set_ylabel(label + " norm")
        for ax in axes.flat:
            for p in cases["legacy"]["metadata"]["sampling"]["phases"][1:]:
                ax.axvline(p["start_csv_s"], color="0.5", linestyle=":", linewidth=0.8)
            if "revised_success" in cases:
                for phase in cases["revised_success"]["metadata"]["sampling"]["phases"][1:]:
                    if all(abs(phase["start_csv_s"] - p["start_csv_s"]) > 1e-9 for p in base_meta["sampling"]["phases"]):
                        ax.axvline(phase["start_csv_s"], color="green", linestyle="-.", linewidth=0.8)
            ax.axvline(cases["legacy"]["metadata"]["planned_capture"]["t_csv_s"], color="red", linestyle="--", linewidth=0.8)
            ax.set_xlim(bounds)
            ax.grid(alpha=0.25)
            ax.legend(fontsize=8)
        for ax in axes[-1]:
            ax.set_xlabel("Reference time (s); revised jerk analytic, legacy jerk finite-difference")
        fig.suptitle(f"Hook-tip planning revision: {view} (no CSV smoothing)")
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        path = Path(output_dir) / f"comparison_{view}.png"
        fig.savefig(str(path), dpi=150)
        plt.close(fig)
        files.append(path.name)
    return files


def compare(config, output_dir):
    directory = Path(output_dir)
    original_dir = PACKAGE / "trajectories"
    protected = [PACKAGE / "planning" / name for name in ("hook_tip_flatness.py", "fast_hook_trajectory.py", "export_hook_tip_reference.py")]
    protected += [original_dir / name for name in ("hook_tip_reference.csv", "hook_tip_precontact_reference.csv", "hook_tip_reference.metadata.json")]
    before = {str(path.resolve()): digest(path) for path in protected}
    for sub in ("legacy", "revised_success", "revised_failure", "selected_legacy"):
        for filename in ("hook_tip_reference.csv", "hook_tip_precontact_reference.csv", "hook_tip_reference.metadata.json"):
            if str((directory / sub / filename).resolve()) in before:
                raise ValueError("Output must not overwrite original inputs")
    baseline_cfg = {"planner": config["planner"], "frame": config["frame"]}
    base_data, base_meta = build_reference(baseline_cfg)
    directory.mkdir(parents=True, exist_ok=True)
    export_reference(base_data, base_meta, directory / "legacy")
    cases = {"legacy": {"data": base_data, "metadata": base_meta}}
    variant = config.get("variant", "c5_continuous")
    for branch in (("success", "failure") if variant == "c5_continuous" and config["planner"].get("capture_hold_duration", 0) == 0 else ("success",)):
        local = copy.deepcopy(config)
        local["variant"] = variant
        local.setdefault("continuity", {})["post_capture_branch"] = branch
        result = construct_hook_tip_reference(local)
        if variant == "legacy":
            data, meta = build_reference(baseline_cfg)
            name = "selected_legacy"
            export_reference(data, meta, directory / name)
        else:
            data, meta = revision_table(result, local, base_meta)
            name = "revised_" + branch
            write_revision(data, meta, directory / name)
        cases[name] = {"data": data, "metadata": meta}
    parameters = planner_parameters(config["planner"])
    report = {"schema_version": 1, "config": config, "cases": {},
        "legacy_analytic_boundaries_by_mode": {},
        "method": "Audit exact legacy polynomials and analytic normalized-vector derivatives; revised task-space C5 polynomials, analytic CoM derivatives, explicit phase timing. No CSV filtering/deletion.",
        "physical_contact": "No simulated/measured post-impact state is reset; offline branch references require future measured-state/event-conditioned execution.",
        "deployment_status": "Not certified for real flight; hardware limits unmeasured, grasp outcomes need revalidation"}
    for mode in ("position", "position_velocity", "position_velocity_acceleration"):
        audit_parameters = dict(parameters, terminal_mode=mode)
        report["legacy_analytic_boundaries_by_mode"][mode] = legacy_boundary_audit(audit_parameters)
    for name, case in cases.items():
        data, meta = case["data"], case["metadata"]
        t, k = data[:, 0], meta["planned_capture"]["row"]
        finite_jerk = derivative(data[:, 7:10], t)
        analytic_jerk = data[:, 27:30] if data.shape[1] > len(COLUMNS) else None
        entry = {"sampling": meta["sampling"], "capture": meta["planned_capture"],
                 "full_peaks": {}, "precontact_peaks": {},
                 "quad_boundary_states": meta.get("analytic_boundary_states_planner_world"),
                 "capture_target_delta_from_legacy": {key: (np.asarray(meta["planned_capture"][key]) - base_meta["planned_capture"][key]).tolist()
                    for key in ("hook_position_enu_m", "hook_velocity_enu_mps", "hook_acceleration_enu_mps2", "payload_hook_point_enu_m")},
                 "finite_difference_consistency": {}, "xyz_range_m": {"min": data[:, 1:4].min(axis=0).tolist(), "max": data[:, 1:4].max(axis=0).tolist()}}
        for label, values in (("velocity_mps", data[:, 4:7]), ("acceleration_mps2", data[:, 7:10]),
                               ("jerk_finite_difference_mps3", finite_jerk), ("jerk_analytic_mps3", analytic_jerk)):
            if values is not None:
                entry["full_peaks"][label] = peaks(values, t)
                entry["precontact_peaks"][label] = peaks(values[:k + 1], t[:k + 1])
        for label, values, derivative_source in (("velocity_from_position", data[:, 4:7], data[:, 1:4]),
                                                ("acceleration_from_velocity", data[:, 7:10], data[:, 4:7])):
            residual = values - derivative(derivative_source, t)
            entry["finite_difference_consistency"][label] = {
                "max_norm": float(np.linalg.norm(residual, axis=1).max()),
                "max_abs_xyz": np.max(np.abs(residual), axis=0).tolist(),
                "rmse_xyz": np.sqrt(np.mean(residual ** 2, axis=0)).tolist()}
        # Dense analytic sampling screens for missed between-grid extrema.
        if name.startswith("revised"):
            dense_cfg = copy.deepcopy(config)
            dense_cfg.setdefault("continuity", {})["post_capture_branch"] = name.split("_", 1)[1]
            segments, p, debug = make_segments(dense_cfg["planner"], dense_cfg["continuity"]["post_capture_branch"])
            for segment, duration in zip(segments, meta["sampling"]["phases"]):
                segment.duration = duration["duration_nominal_s"]
                segment.__post_init__()
            dense = [reconstruct_analytic(s.evaluate(np.linspace(0, s.duration, 1001)), p["effective_length"], debug["lateral_offset_world"])[0] for s in segments]
            entry["dense_per_phase_peaks"] = [{"name": s.name, "acceleration_norm_mps2": float(np.linalg.norm(q[2], axis=1).max()),
                "jerk_norm_mps3": float(np.linalg.norm(q[3], axis=1).max())} for s, q in zip(segments, dense)]
        report["cases"][name] = entry
    if "revised_success" in cases and "revised_failure" in cases:
        k = cases["revised_success"]["metadata"]["planned_capture"]["row"]
        report["branch_precontact_exactly_identical"] = bool(np.array_equal(cases["revised_success"]["data"][:k + 1], cases["revised_failure"]["data"][:k + 1]))
    report["png_files"] = plot_comparison(cases, directory)
    report["originals_preserved"] = {"before_sha256": before, "all_unchanged": all(digest(path) == sha for path, sha in before.items())}
    if not report["originals_preserved"]["all_unchanged"]:
        raise RuntimeError("Original inputs changed")
    (directory / "continuity_comparison.json").write_text(json.dumps(json_safe(report), indent=2, allow_nan=False) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    report = compare(json.loads(args.config.read_text()), args.output_dir)
    for name, case in report["cases"].items():
        print(name, "acceleration peak:", case["full_peaks"]["acceleration_mps2"]["norm_peak"], "m/s^2")
    print("Report:", args.output_dir / "continuity_comparison.json")


if __name__ == "__main__":
    main()
