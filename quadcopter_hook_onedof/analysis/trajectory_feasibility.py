"""Read-only CSV feasibility screening, independent of the planner and PX4.

NumPy computes diagnostics; Matplotlib writes figures. Unknown vehicle/space
parameters stay unknown. This module never produces or modifies trajectories.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


PACKAGE = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PACKAGE / "trajectories"
DEFAULT_CONFIG = PACKAGE / "planning" / "config" / "trajectory_feasibility.json"
REQUIRED = ["t", "x", "y", "z", "vx", "vy", "vz", "ax", "ay", "az",
            "yaw", "phase_id", "t_contact", "is_planned_capture"]
PX4_SOURCE = "https://github.com/PX4/PX4-Autopilot/blob/v1.15.0/src/modules/mc_pos_control/PositionControl/PositionControl.cpp"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def validate_config(config):
    template = json.loads(DEFAULT_CONFIG.read_text())
    if set(config) != set(template):
        raise ValueError("Configuration sections must match the provided template")
    for section, fields in template.items():
        if set(config[section]) != set(fields):
            raise ValueError(f"Unknown or missing keys in {section}")
    settings = config["analysis"]
    for name, value in settings.items():
        if not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
            raise ValueError(f"analysis.{name} must be finite and positive")
    if settings["contact_half_window_s"] < 0.2:
        raise ValueError("contact_half_window_s must be at least 0.2")
    for key, minimum in (("boundary_halo_rows", 2), ("boundary_fit_rows", 4)):
        if int(settings[key]) != settings[key] or settings[key] < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
    for section in ("model", "vehicle_limits", "space"):
        for name, value in config[section].items():
            values = value.values() if isinstance(value, dict) else value if isinstance(value, list) else [value]
            if isinstance(value, list) and len(value) != 3:
                raise ValueError(f"{section}.{name} needs three entries")
            for number in values:
                if number is not None and (not isinstance(number, (int, float)) or not np.isfinite(number)):
                    raise ValueError(f"{section}.{name} must be finite or null")
                if number is not None and section != "space" and number <= 0:
                    raise ValueError(f"{section}.{name} must be positive or null")
    if config["model"]["gravity_mps2"] is None:
        raise ValueError("gravity_mps2 must be specified")
    if config["vehicle_limits"]["tilt_deg"] is not None and config["vehicle_limits"]["tilt_deg"] >= 90:
        raise ValueError("tilt_deg must be below 90 for this upright flight screening model")
    limits = config["vehicle_limits"]
    if limits["thrust_min_n"] is not None and limits["thrust_max_n"] is not None:
        if limits["thrust_min_n"] > limits["thrust_max_n"]:
            raise ValueError("thrust_min_n exceeds thrust_max_n")
    space = config["space"]
    if space["clearance_margin_m"] is not None and space["clearance_margin_m"] < 0:
        raise ValueError("clearance_margin_m must be nonnegative")
    for lo, hi in zip(space["min_xyz_m"], space["max_xyz_m"]):
        if lo is not None and hi is not None and lo >= hi:
            raise ValueError("Space minima must be below maxima")
    for key in config["model"]["mass_by_phase_kg"]:
        try:
            if str(int(key)) != str(key):
                raise ValueError("noninteger phase ID")
        except (ValueError, TypeError):
            raise ValueError("mass_by_phase_kg keys must be integer phase IDs")


def load_csv(path):
    """Retain invalid cells in the integrity report; never silently drop rows."""
    issues = []
    with Path(path).open(newline="", encoding="utf-8") as stream:
        reader = csv.reader(stream)
        header = next(reader, [])
        if len(set(header)) != len(header):
            issues.append("duplicate column names")
        missing = sorted(set(REQUIRED) - set(header))
        if missing:
            issues.append("missing required columns: " + ", ".join(missing))
        rows, bad_cells, malformed = [], [], []
        for i, row in enumerate(reader):
            if len(row) != len(header):
                malformed.append({"row": i, "field_count": len(row)})
                row = (row + [""] * len(header))[:len(header)]
            parsed = []
            for name, cell in zip(header, row):
                try:
                    value = float(cell)
                except ValueError:
                    value = np.nan
                if not np.isfinite(value):
                    bad_cells.append({"row": i, "column": name, "value": cell})
                parsed.append(value)
            rows.append(parsed)
    if len(rows) < 3:
        issues.append("at least three rows are required")
    if bad_cells:
        issues.append("missing, nonnumeric or nonfinite cells")
    if malformed:
        issues.append("malformed row lengths")
    array = np.asarray(rows, dtype=float).reshape(len(rows), len(header))
    columns = {name: array[:, i] for i, name in enumerate(header)}
    return columns, {"path": str(Path(path).resolve()), "sha256": digest(path),
                     "rows": len(rows), "columns": header, "errors": issues,
                     "invalid_cells": bad_cells, "malformed_rows": malformed}


def check_integrity(columns, info, metadata, role, settings):
    errors = info["errors"]
    if errors:
        info["status"] = "fail"
        return info
    t = columns["t"]
    tol = settings["time_tolerance_s"]
    delta = np.diff(t)
    monotonic = bool(np.all(delta > 0))
    info["time"] = {"strictly_increasing": monotonic,
                    "nonincreasing_after_rows": np.flatnonzero(delta <= 0).tolist(),
                    "dt_min_s": float(delta.min()), "dt_max_s": float(delta.max()),
                    "dt_median_s": float(np.median(delta))}
    if not monotonic:
        errors.append("timestamps are not strictly increasing")
    try:
        expected_dt = float(metadata["sampling"]["dt_s"])
        phases = metadata["sampling"]["phases"]
        event = metadata["planned_capture"]
        row = int(event["row"])
        tc = float(event["t_csv_s"])
        full_rows = int(metadata["sampling"]["rows"])
        if not np.all(np.isfinite([expected_dt, tc, event["t_nominal_s"]])) or expected_dt <= 0 or not phases or not (0 <= row < full_rows):
            raise ValueError("invalid metadata sampling or contact row")
        if row != event["row"] or full_rows != metadata["sampling"]["rows"]:
            raise ValueError("metadata row counts must be integers")
        expected_rows = full_rows if role == "full" else row + 1
        if len(t) != expected_rows:
            errors.append(f"row count differs from metadata ({expected_rows})")
        if len(delta):
            irregular = np.flatnonzero(np.abs(delta - expected_dt) > tol)
            info["time"].update(expected_dt_s=expected_dt, irregular_after_rows=irregular.tolist())
            if len(irregular):
                errors.append("sample intervals differ from metadata")
        clock_error = float(np.max(np.abs(t - np.arange(len(t)) * expected_dt)))
        info["time"]["index_clock_max_error_s"] = clock_error
        if clock_error > tol:
            errors.append("timestamps differ from metadata's index clock")
        expected_phase = np.full(len(t), -1, dtype=int)
        cursor, ids, nominal_cursor = 0, set(), 0.0
        for phase in phases:
            start, count, pid = (int(phase[key]) for key in ("start_row", "row_count", "phase_id"))
            if any(phase[key] != int(phase[key]) for key in ("start_row", "row_count", "phase_id")):
                raise ValueError("phase rows and IDs must be integers")
            if start != cursor or count < 1 or pid in ids:
                raise ValueError("metadata phase coverage is not contiguous or IDs repeat")
            duration = float(phase["duration_nominal_s"])
            if not np.all(np.isfinite([duration, phase["start_nominal_s"], phase["start_csv_s"], phase["last_csv_s"]])):
                raise ValueError("metadata phase times must be finite")
            if duration <= 0 or abs(phase["start_nominal_s"] - nominal_cursor) > tol:
                raise ValueError("metadata nominal phase clock is inconsistent")
            if abs(phase["start_csv_s"] - start * expected_dt) > tol:
                raise ValueError("metadata phase start timestamp is inconsistent")
            if abs(phase["last_csv_s"] - (start + count - 1) * expected_dt) > tol:
                raise ValueError("metadata phase end timestamp is inconsistent")
            expected_phase[start:min(start + count, len(t))] = pid
            cursor += count
            nominal_cursor += duration
            ids.add(pid)
        if cursor != full_rows or np.any(expected_phase < 0):
            raise ValueError("metadata phases do not cover all expected rows")
        if abs(metadata["sampling"]["end_csv_s"] - (full_rows - 1) * expected_dt) > tol:
            raise ValueError("metadata final timestamp is inconsistent")
        mismatches = np.flatnonzero(columns["phase_id"] != expected_phase)
        info["phase_mismatch_rows"] = mismatches.tolist()
        if len(mismatches):
            errors.append("phase labels differ from metadata")
        if row >= len(t) or abs(t[row] - tc) > tol:
            errors.append("contact row/time differs from metadata")
        if abs(tc - row * expected_dt) > tol or not any(p["start_row"] == row for p in phases):
            errors.append("contact does not coincide with a metadata phase start")
        contact_phase = next((p for p in phases if p["start_row"] == row), None)
        if contact_phase is not None and abs(event["t_nominal_s"] - contact_phase["start_nominal_s"]) > tol:
            errors.append("nominal contact time differs from metadata phase start")
        if abs(event["sampling_delay_s"] - (tc - event["t_nominal_s"])) > tol:
            errors.append("metadata sampling delay is inconsistent")
        if info["columns"] != metadata["columns"]:
            errors.append("CSV columns differ from metadata column schema")
        flag = columns["is_planned_capture"]
        indices = np.flatnonzero(flag == 1)
        if np.any((flag != 0) & (flag != 1)) or indices.tolist() != [row]:
            errors.append("planned capture flag is not unique or is at the wrong row")
        if not np.allclose(columns["t_contact"], tc, rtol=0, atol=tol):
            errors.append("t_contact column differs from metadata")
        if row < len(t):
            for key, names in (("quad_position_enu_m", ["x", "y", "z"]),
                               ("quad_velocity_enu_mps", ["vx", "vy", "vz"]),
                               ("quad_acceleration_enu_mps2", ["ax", "ay", "az"])):
                if not np.allclose([columns[name][row] for name in names], event[key], rtol=0, atol=1e-9):
                    errors.append(f"contact state differs from metadata: {key}")
            if abs(columns["yaw"][row] - event["yaw_enu_rad"]) > 1e-9:
                errors.append("contact yaw differs from metadata")
        info["contact"] = {"row": row, "t_csv_s": tc, "t_nominal_s": event["t_nominal_s"],
                           "sampling_delay_s": tc - event["t_nominal_s"]}
        recorded = metadata.get("files", {}).get(Path(info["path"]).name)
        info["metadata_sha256_matches"] = None if recorded is None else info["sha256"] == recorded["sha256"]
        if info["metadata_sha256_matches"] is False:
            errors.append("CSV SHA256 differs from metadata")
        if recorded is not None and recorded["rows"] != len(t):
            errors.append("file row count differs from metadata files entry")
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        errors.append(f"invalid or incomplete metadata: {exc}")
    info["status"] = "fail" if errors else "pass"
    return info


def vectors(columns, names):
    return np.column_stack([columns[name] for name in names])


def derivative(values, t):
    return np.gradient(values, t, axis=0, edge_order=2 if len(t) >= 3 else 1)


def runs(phase):
    bounds = np.r_[0, np.flatnonzero(np.diff(phase) != 0) + 1, len(phase)]
    return [(int(start), int(end)) for start, end in zip(bounds[:-1], bounds[1:])]


def phase_derivative(values, t, phase):
    result = np.full_like(values, np.nan)
    for start, end in runs(phase):
        if end - start >= 2:
            result[start:end] = derivative(values[start:end], t[start:end])
    return result


def peaks(values, t, source_rows=None):
    finite = np.all(np.isfinite(values), axis=1)
    if not np.any(finite):
        return {"available": False, "rows": 0}
    indices = np.flatnonzero(finite)
    source_rows = np.arange(len(t)) if source_rows is None else np.asarray(source_rows)
    valid = values[finite]
    norm = np.linalg.norm(valid, axis=1)
    idx = int(np.argmax(norm))
    axes = {}
    for i, name in enumerate("xyz"):
        j = int(np.argmax(np.abs(valid[:, i])))
        axes[name] = {"min": float(valid[:, i].min()), "max": float(valid[:, i].max()),
                      "abs_peak": float(abs(valid[j, i])), "signed_at_abs_peak": float(valid[j, i]),
                      "row": int(source_rows[indices[j]]), "t_s": float(t[indices[j]])}
    return {"available": True, "rows": len(indices), "axes": axes,
            "norm_peak": float(norm[idx]), "norm_peak_row": int(source_rows[indices[idx]]),
            "norm_peak_t_s": float(t[indices[idx]])}


def errors_summary(residual, t, mask, tolerance):
    mask = mask & np.all(np.isfinite(residual), axis=1)
    if not np.any(mask):
        return {"status": "insufficient_data", "rows": 0}
    valid = residual[mask]
    indices = np.flatnonzero(mask)
    norm = np.linalg.norm(valid, axis=1)
    exceeded = indices[norm > tolerance]
    return {"status": "pass" if not len(exceeded) else "fail", "rows": len(indices),
            "tolerance_norm": tolerance, "max_abs_xyz": np.max(np.abs(valid), axis=0).tolist(),
            "rmse_xyz": np.sqrt(np.mean(valid ** 2, axis=0)).tolist(),
            "max_norm": float(norm.max()), "rms_norm": float(np.sqrt(np.mean(norm ** 2))),
            "max_norm_at_s": float(t[indices[int(np.argmax(norm))]]),
            "exceeded_rows": exceeded.tolist()}


def seam_estimate(pos, clock, start, left_start, right_end, target, n):
    left_idx = np.arange(max(left_start, start - n), start)
    right_idx = np.arange(start, min(right_end, start + n))
    if min(len(left_idx), len(right_idx)) < 4:
        return {"status": "insufficient_data", "left_rows": len(left_idx), "right_rows": len(right_idx)}
    estimates = []
    for indices in (left_idx, right_idx):
        # Local cubic fit for diagnostic one-sided limits; never written as a trajectory.
        coef = np.polynomial.polynomial.polyfit(clock[indices] - target, pos[indices], 3)
        estimates.append(np.array([coef[0], coef[1], 2 * coef[2]]))
    return {"status": "estimated", "fit_rows_left": len(left_idx), "fit_rows_right": len(right_idx),
            "left_limit_pva": estimates[0].tolist(), "right_limit_pva": estimates[1].tolist(),
            "right_minus_left_pva": (estimates[1] - estimates[0]).tolist(),
            "jump_norm_pva": np.linalg.norm(estimates[1] - estimates[0], axis=1).tolist()}


def boundary_analysis(columns, metadata, settings):
    t = columns["t"]
    pos = vectors(columns, ["x", "y", "z"])
    phase = columns["phase_id"]
    phases = metadata["sampling"]["phases"]
    nominal_clock = t.copy()
    for p in phases:
        start = p["start_row"]
        end = min(start + p["row_count"], len(t))
        if start < len(t):
            nominal_clock[start:end] = p["start_nominal_s"] + np.arange(end - start) * metadata["sampling"]["dt_s"]
    output = []
    n = int(settings["boundary_fit_rows"])
    for i, p in enumerate(phases[1:], 1):
        k = p["start_row"]
        if k >= len(t):
            continue
        previous = phases[i - 1]
        right_end = min(len(t), k + p["row_count"])
        estimates = {}
        for label, clock, target in (("csv_clock", t, t[k]),
                                     ("nominal_phase_clock", nominal_clock, p["start_nominal_s"])):
            estimate = seam_estimate(pos, clock, k, previous["start_row"], right_end, target, n)
            sensitivity = seam_estimate(pos, clock, k, previous["start_row"], right_end, target, n + 2)
            if estimate["status"] == "estimated" and sensitivity["status"] == "estimated":
                estimate["fit_sensitivity_n_vs_n_plus_2_pva_norm"] = np.linalg.norm(
                    np.asarray(estimate["right_minus_left_pva"]) - np.asarray(sensitivity["right_minus_left_pva"]), axis=1).tolist()
            estimates[label] = estimate
        evidence, classification = [], []
        physical = estimates["nominal_phase_clock"]
        if physical["status"] == "estimated":
            jumps = physical["jump_norm_pva"]
            sensitivity = physical.get("fit_sensitivity_n_vs_n_plus_2_pva_norm", [0, 0, 0])
            for j, name, limit in ((0, "position", settings["position_seam_tolerance_m"]),
                                    (1, "velocity", settings["velocity_seam_tolerance_mps"]),
                                    (2, "acceleration", settings["acceleration_seam_tolerance_mps2"])):
                if jumps[j] > max(limit, 3 * sensitivity[j]):
                    classification.append(f"estimated_{name}_segment_connection_jump")
                elif jumps[j] > limit:
                    classification.append(f"uncertain_{name}_seam_fit")
            if abs(t[k] - p["start_nominal_s"]) > settings["time_tolerance_s"]:
                classification.append("segment_clock_quantization")
            estimated_acc = np.asarray([physical["left_limit_pva"][2], physical["right_limit_pva"][2]])
            local_acc = vectors(columns, ["ax", "ay", "az"])[max(0, k - 2):min(len(t), k + 3)]
            peak = float(np.linalg.norm(local_acc, axis=1).max())
            smooth_peak = float(np.linalg.norm(estimated_acc, axis=1).max())
            if peak > smooth_peak + settings["acceleration_step_screen_mps2"]:
                classification.append("cross_boundary_finite_difference_spike")
            evidence.append({"exported_nearby_acceleration_norm_peak": peak,
                             "one_sided_position_fit_acceleration_norm_peak": smooth_peak})
        else:
            classification.append("insufficient_right_or_left_samples")
        output.append({"row": k, "t_csv_s": float(t[k]), "t_nominal_s": p["start_nominal_s"],
                       "from_phase": previous["name"], "to_phase": p["name"],
                       "phase_ids": [int(phase[k - 1]), int(phase[k])],
                       "delta_position_xyz_m": (pos[k] - pos[k - 1]).tolist(),
                       "delta_velocity_xyz_mps": [float(columns[c][k] - columns[c][k - 1]) for c in ("vx", "vy", "vz")],
                       "delta_acceleration_xyz_mps2": [float(columns[c][k] - columns[c][k - 1]) for c in ("ax", "ay", "az")],
                       "one_sided_estimates": estimates, "classification": classification,
                       "evidence": evidence,
                       "interpretation": "Finite samples support diagnostic inference, not proof of analytic continuity; fit sensitivity is reported."})
    return output


def anomaly_samples(columns, jerk, metadata, settings):
    t = columns["t"]
    vel = vectors(columns, ["vx", "vy", "vz"])
    acc = vectors(columns, ["ax", "ay", "az"])
    steps_v = np.r_[0.0, np.linalg.norm(np.diff(vel, axis=0), axis=1)]
    steps_a = np.r_[0.0, np.linalg.norm(np.diff(acc, axis=0), axis=1)]
    interval_j = np.r_[0.0, np.linalg.norm(np.diff(acc, axis=0) / np.diff(t)[:, None], axis=1)]
    norm_j = np.linalg.norm(jerk, axis=1)
    phase_map = {p["phase_id"]: p["name"] for p in metadata["sampling"]["phases"]}
    boundaries = metadata["sampling"]["phases"][1:]
    flagged = ((steps_v > settings["velocity_step_screen_mps"]) |
               (steps_a > settings["acceleration_step_screen_mps2"]) |
               (norm_j > settings["jerk_screen_mps3"]) | (interval_j > settings["jerk_screen_mps3"]))
    output = []
    for k in np.flatnonzero(flagged):
        reasons = []
        for name, value, limit in (("velocity_step", steps_v[k], settings["velocity_step_screen_mps"]),
                                    ("acceleration_step", steps_a[k], settings["acceleration_step_screen_mps2"]),
                                    ("centered_jerk", norm_j[k], settings["jerk_screen_mps3"]),
                                    ("interval_jerk", interval_j[k], settings["jerk_screen_mps3"])):
            if value > limit:
                reasons.append(name)
        boundary = min(boundaries, key=lambda p: abs(p["start_csv_s"] - t[k])) if boundaries else None
        near = boundary is not None and abs(k - boundary["start_row"]) <= settings["boundary_halo_rows"] + 1
        output.append({"row": int(k), "t_s": float(t[k]), "phase_id": int(columns["phase_id"][k]),
                       "phase_name": phase_map[int(columns["phase_id"][k])], "reasons": reasons,
                       "velocity_step_norm_mps": float(steps_v[k]), "acceleration_step_norm_mps2": float(steps_a[k]),
                       "jerk_norm_mps3": float(norm_j[k]), "interval_jerk_norm_mps3": float(interval_j[k]),
                       "boundary": None if not near else {"row": boundary["start_row"],
                           "t_s": boundary["start_csv_s"], "to_phase": boundary["name"],
                           "distance_rows": int(k - boundary["start_row"])},
                       "classification": "boundary_connection_and_or_differencing" if near else "within_phase_variation_or_differencing"})
    return output


def constraints_report(columns, jerk, config):
    t = columns["t"]
    pos = vectors(columns, ["x", "y", "z"])
    vel = vectors(columns, ["vx", "vy", "vz"])
    acc = vectors(columns, ["ax", "ay", "az"])
    model, limits, space = (config[k] for k in ("model", "vehicle_limits", "space"))
    specific = acc + [0.0, 0.0, model["gravity_mps2"]]
    specific_norm = np.linalg.norm(specific, axis=1)
    tilt = np.degrees(np.arctan2(np.linalg.norm(specific[:, :2], axis=1), specific[:, 2]))
    masses = np.full(len(t), np.nan if model["total_mass_kg"] is None else model["total_mass_kg"])
    for phase, mass in model["mass_by_phase_kg"].items():
        if mass is not None:
            masses[columns["phase_id"] == int(phase)] = mass
    thrust = masses * specific_norm
    checks = []

    def check(name, values, limit, lower=False, extra_unknown=False):
        finite = np.isfinite(values)
        unknown = limit is None or extra_unknown or not np.all(finite)
        bad = np.zeros(len(values), dtype=bool) if limit is None else finite & (values < limit - 1e-9 if lower else values > limit + 1e-9)
        indices = np.flatnonzero(bad)
        status = "fail" if len(indices) else "pending_measurement" if unknown else "pass"
        checks.append({"name": name, "status": status, "limit": limit,
                       "observed_min": float(np.min(values[finite])) if np.any(finite) else None,
                       "observed_max": float(np.max(values[finite])) if np.any(finite) else None,
                       "violation_rows": indices.tolist(), "violation_times_s": t[indices].tolist(),
                       "unknown_rows": np.flatnonzero(~finite).tolist(),
                       "reason": "Configure the measured/SITL limit and required model/clearance parameters" if unknown else None})

    for name, values in (("speed_norm_mps", np.linalg.norm(vel, axis=1)),
                          ("acceleration_norm_mps2", np.linalg.norm(acc, axis=1)),
                          ("jerk_norm_mps3", np.linalg.norm(jerk, axis=1)), ("tilt_deg", tilt)):
        check(name, values, limits[name])
    for name, values in (("speed_axis_mps", vel), ("acceleration_axis_mps2", acc)):
        for j, axis in enumerate("xyz"):
            check(name + "." + axis, np.abs(values[:, j]), limits[name][j])
    check("thrust_min_n", thrust, limits["thrust_min_n"], lower=True)
    check("thrust_max_n", thrust, limits["thrust_max_n"])
    margin = space["clearance_margin_m"]
    for j, axis in enumerate("xyz"):
        lo, hi = space["min_xyz_m"][j], space["max_xyz_m"][j]
        # Zero-margin CoM violations remain definite even if clearance is unknown.
        check("space_min." + axis, pos[:, j], None if lo is None else lo + (margin or 0), lower=True, extra_unknown=margin is None)
        check("space_max." + axis, pos[:, j], None if hi is None else hi - (margin or 0), extra_unknown=margin is None)
    vertical_bad = np.flatnonzero(specific[:, 2] <= 0)
    status = "fail" if len(vertical_bad) or any(c["status"] == "fail" for c in checks) else (
        "pending_measurement" if any(c["status"] == "pending_measurement" for c in checks) else "pass_necessary_point_mass_checks")
    return {"status": status, "checks": checks,
            "upright_specific_force_nonpositive_rows": vertical_bad.tolist(),
            "ideal_unloaded_point_mass": {
                "equations": "f_specific=a+[0,0,g]; tilt=atan2(norm(f_xy),f_z); thrust=mass*norm(f_specific)",
                "tilt_peak_deg": float(tilt.max()), "tilt_peak_at_s": float(t[int(np.argmax(tilt))]),
                "specific_thrust_peak_mps2": float(specific_norm.max()),
                "thrust_peak_n": float(np.nanmax(thrust)) if np.any(np.isfinite(thrust)) else None,
                "mass_known_all_rows": bool(np.all(np.isfinite(masses))),
            },
            "limitations": [
                "Necessary reference-demand estimate only; drag, hook/contact loads, tracking error and feedback reserve are omitted.",
                "Total mass and thrust in newtons are not inferred from the MuJoCo model or normalized PX4 throttle.",
                "PX4 v1.15 acceleration allocation includes tilt/thrust saturation and configurable horizontal/vertical decoupling; this is not a controller simulation.",
                "Space checks use CoM plus the configured margin; entire hook/vehicle swept-volume clearance requires a suitable margin or a separate geometry audit.",
            ], "px4_source": PX4_SOURCE}


def analyze_trajectory(columns, metadata, config):
    t, phase = columns["t"], columns["phase_id"]
    p, v, a = [vectors(columns, names) for names in (["x", "y", "z"], ["vx", "vy", "vz"], ["ax", "ay", "az"])]
    settings = config["analysis"]
    jerk = derivative(a, t)
    phase_jerk = phase_derivative(a, t, phase)
    global_v, global_a = derivative(p, t), derivative(v, t)
    local_v, local_a = phase_derivative(p, t, phase), phase_derivative(v, t, phase)
    interior = np.ones(len(t), dtype=bool)
    halo = int(settings["boundary_halo_rows"])
    for start, end in runs(phase):
        interior[start:min(end, start + halo)] = False
        interior[max(start, end - halo):end] = False
    consistency = {}
    for name, actual, global_estimate, local_estimate, tolerance in (
            ("velocity_from_position", v, global_v, local_v, settings["velocity_consistency_tolerance_mps"]),
            ("acceleration_from_velocity", a, global_a, local_a, settings["acceleration_consistency_tolerance_mps2"])):
        consistency[name] = {
            "global_csv_clock": errors_summary(actual - global_estimate, t, np.ones(len(t), dtype=bool), tolerance),
            "within_phase_one_sided_edges": errors_summary(actual - local_estimate, t, np.ones(len(t), dtype=bool), tolerance),
            "phase_interior": errors_summary(actual - local_estimate, t, interior, tolerance),
            "boundary_and_file_edges": errors_summary(actual - local_estimate, t, ~interior, tolerance),
        }
    event = metadata["planned_capture"]
    half = settings["contact_half_window_s"]
    selected = np.flatnonzero(np.abs(t - event["t_csv_s"]) <= half + settings["time_tolerance_s"])
    contact = None
    if len(selected):
        contact = {"requested_half_window_s": half, "start_s": float(t[selected[0]]), "end_s": float(t[selected[-1]]),
                   "available_before_s": float(event["t_csv_s"] - t[selected[0]]),
                   "available_after_s": float(t[selected[-1]] - event["t_csv_s"]),
                   "covers_at_least_0_2s_each_side": bool(event["t_csv_s"] - t[selected[0]] >= 0.2 - 1e-8 and t[selected[-1]] - event["t_csv_s"] >= 0.2 - 1e-8),
                   "samples": [{"row": int(i), "t_s": float(t[i]), "phase_id": int(phase[i]),
                                "position_xyz_m": p[i].tolist(), "velocity_xyz_mps": v[i].tolist(),
                                "acceleration_xyz_mps2": a[i].tolist(), "jerk_xyz_mps3": jerk[i].tolist()} for i in selected],
                   "peaks": {name: peaks(values[selected], t[selected], selected) for name, values in
                             (("position_m", p), ("velocity_mps", v), ("acceleration_mps2", a), ("jerk_mps3", jerk))}}

    def state(index):
        return {"row": index, "t_s": float(t[index]), "phase_id": int(phase[index]),
                "position_xyz_m": p[index].tolist(), "velocity_xyz_mps": v[index].tolist(),
                "acceleration_xyz_mps2": a[index].tolist(), "jerk_xyz_mps3": jerk[index].tolist(),
                "yaw_rad": float(columns["yaw"][index])}

    boundaries = boundary_analysis(columns, metadata, settings)
    anomalies = anomaly_samples(columns, jerk, metadata, settings)
    if contact is not None:
        contact["capture_boundary_continuity"] = next((b for b in boundaries if b["row"] == event["row"]), None)
        contact["adjacent_sample_steps"] = {
            name: peaks(np.diff(values[selected], axis=0), t[selected[1:]], selected[1:])
            for name, values in (("position_m", p), ("velocity_mps", v), ("acceleration_mps2", a))
        }
        indices = selected[1:]
        durations = np.diff(t[selected])[:, None]
        contact["trapezoid_position_defect_m"] = peaks(
            np.diff(p[selected], axis=0) - 0.5 * (v[selected[1:]] + v[selected[:-1]]) * durations,
            t[indices], indices)
        contact["trapezoid_velocity_defect_mps"] = peaks(
            np.diff(v[selected], axis=0) - 0.5 * (a[selected[1:]] + a[selected[:-1]]) * durations,
            t[indices], indices)
        contact["sample_steps_interpretation"] = "Adjacent finite steps include ordinary motion; one-sided seam estimates distinguish connection defects from regular increments. Trapezoid defects are consistency diagnostics, not position jumps."
    output = {
        "peaks": {name: peaks(values, t) for name, values in (("position_m", p), ("velocity_mps", v),
                  ("acceleration_mps2", a), ("jerk_mps3", jerk), ("within_phase_jerk_mps3", phase_jerk))},
        "xyz_range_m": {"min": p.min(axis=0).tolist(), "max": p.max(axis=0).tolist(),
                        "extent": np.ptp(p, axis=0).tolist()},
        "states": {"start": state(0), "planned_capture": state(int(event["row"])), "terminal": state(len(t) - 1)},
        "terminal_stop_required": bool(np.linalg.norm(v[-1]) > settings["terminal_stop_speed_tolerance_mps"]),
        "derivative_consistency": consistency, "phase_boundaries": boundaries,
        "anomaly_samples": anomalies, "anomaly_count": len(anomalies), "contact_window": contact,
        "constraints": constraints_report(columns, jerk, config),
    }
    jerk_interior = phase_jerk.copy()
    for start, end in runs(phase):
        jerk_interior[start:min(end, start + halo + 1)] = np.nan
        jerk_interior[max(start, end - halo - 1):end] = np.nan
    output["peaks"]["phase_interior_jerk_mps3"] = peaks(jerk_interior, t)
    if all(name in columns for name in ("hook_x", "hook_y", "hook_z")):
        hook = vectors(columns, ["hook_x", "hook_y", "hook_z"])
        output["hook_tip_xyz_range_m"] = {"min": hook.min(axis=0).tolist(), "max": hook.max(axis=0).tolist()}
    signals = {"p": p, "v": v, "a": a, "j": jerk, "phase_j": phase_jerk,
               "velocity_residual": v - local_v, "acceleration_residual": a - local_a}
    return output, signals


def analyze_files(full_path, pre_path, metadata_path, config):
    validate_config(config)
    metadata = json.loads(Path(metadata_path).read_text())
    report = {"schema_version": 1, "config": config, "metadata_path": str(Path(metadata_path).resolve()),
              "analysis_source_sha256": digest(__file__),
              "units": {"position": "m", "velocity": "m/s", "acceleration": "m/s^2", "jerk": "m/s^3",
                        "time": "s", "tilt": "deg", "thrust": "N"},
              "metadata_sha256": digest(metadata_path), "trajectories": {}, "input_integrity": {},
              "method": {
                  "derivatives": "Second-order central differences on actual timestamps; second-order one-sided file/phase edges (first order for two-row phases). No differentiation across phase edges for phase-local checks.",
                  "jerk": "d(exported acceleration)/dt on CSV clock, plus separate within-phase estimates; no finite jerk physically resolves a true velocity/acceleration jump.",
                  "seam_estimation": "One-sided local cubic fits to positions on CSV and nominal phase clocks; p/v/a limits and sensitivity to n vs n+2 samples. Diagnostic fits are never exported as trajectories.",
                  "thresholds": "Analysis thresholds screen sampled variation; they are not assumed drone capabilities or proof of analytic continuity.",
                  "prefix_end": "Truncated precontact endpoint lacks future samples; report standalone derivatives and paired full-context derivatives separately.",
              }}
    inputs, signals = {}, {}
    for role, path in (("full", full_path), ("precontact", pre_path)):
        cols, info = load_csv(path)
        inputs[role] = cols
        report["input_integrity"][role] = check_integrity(cols, info, metadata, role, config["analysis"])
        if info["status"] == "pass":
            report["trajectories"][role], signals[role] = analyze_trajectory(cols, metadata, config)
    prefix = None
    if all(role in signals for role in ("full", "precontact")):
        full, pre = inputs["full"], inputs["precontact"]
        same_header = list(full) == list(pre)
        equal = same_header and all(np.array_equal(values, full[name][:len(values)]) for name, values in pre.items())
        prefix = {"status": "pass" if equal else "fail", "identical_prefix": equal}
        if equal:
            n = len(pre["t"])
            paired = {}
            for name, actual, source, tolerance in (
                    ("velocity_from_position", signals["precontact"]["v"], signals["full"]["p"], config["analysis"]["velocity_consistency_tolerance_mps"]),
                    ("acceleration_from_velocity", signals["precontact"]["a"], signals["full"]["v"], config["analysis"]["acceleration_consistency_tolerance_mps2"])):
                paired[name] = errors_summary(actual - derivative(source, full["t"])[:n], pre["t"], np.ones(n, dtype=bool), tolerance)
            report["trajectories"]["precontact"]["paired_full_context_derivative_consistency"] = paired
            report["trajectories"]["precontact"]["paired_full_context_capture_boundary"] = next(
                (b for b in report["trajectories"]["full"]["phase_boundaries"] if b["row"] == metadata["planned_capture"]["row"]), None)
            prefix["jerk_endpoint_standalone_xyz_mps3"] = signals["precontact"]["j"][-1].tolist()
            prefix["jerk_endpoint_full_context_xyz_mps3"] = signals["full"]["j"][n - 1].tolist()
    report["precontact_prefix_check"] = prefix
    valid = all(r["status"] == "pass" for r in report["input_integrity"].values()) and prefix is not None and prefix["status"] == "pass"
    priorities = []
    if "full" in report["trajectories"]:
        full_result = report["trajectories"]["full"]
        for b in full_result["phase_boundaries"]:
            if any("connection_jump" in c or "uncertain" in c or "spike" in c for c in b["classification"]):
                priorities.append({"row": b["row"], "t_s": b["t_csv_s"], "transition": b["from_phase"] + " -> " + b["to_phase"],
                                   "causes": b["classification"],
                                   "nearby_peak_acceleration_mps2": b["evidence"][0]["exported_nearby_acceleration_norm_peak"] if b["evidence"] else None,
                                   "action": "Review reconstructed CoM derivative continuity and segment timing, then cross-boundary differencing; preserve originals in this analysis."})
        priorities.sort(key=lambda p: p["nearby_peak_acceleration_mps2"] or 0, reverse=True)
    has_anomaly = any(r["anomaly_count"] or r["terminal_stop_required"] for r in report["trajectories"].values())
    constraint_fail = any(r["constraints"]["status"] == "fail" for r in report["trajectories"].values())
    constraint_unknown = any(r["constraints"]["status"] == "pending_measurement" for r in report["trajectories"].values())
    consistency_fail = any(
        checks["phase_interior"]["status"] == "fail"
        for result in report["trajectories"].values() for checks in result["derivative_consistency"].values())
    if "full" in report["trajectories"]:
        consistency_fail |= any(c["global_csv_clock"]["status"] == "fail" for c in report["trajectories"]["full"]["derivative_consistency"].values())
    context_short = "full" in report["trajectories"] and not report["trajectories"]["full"]["contact_window"]["covers_at_least_0_2s_each_side"]
    status = ("invalid_inputs" if not valid else "not_ready_for_direct_sitl_tracking" if priorities or has_anomaly or constraint_fail or consistency_fail or context_short
              else "pending_vehicle_and_space_parameters" if constraint_unknown else "candidate_for_controlled_sitl_validation")
    report["conclusion"] = {"status": status, "direct_px4_sitl_ready": status == "candidate_for_controlled_sitl_validation",
                            "priority_repairs": priorities,
                            "vehicle_and_space_parameters_pending": constraint_unknown,
                            "derivative_consistency_failure_outside_expected_truncation": consistency_fail,
                            "full_contact_window_insufficient": context_short,
                            "terminal_handling": "Both exports must have an explicit continuation/stop policy if terminal speed is nonzero; precontact ends at planned capture, not hover.",
                            "scope": "Offline screening only; no real vehicle capability is assumed and no PX4 tracking test or trajectory modification has been performed.",
                            "px4_reference": PX4_SOURCE}
    return report, inputs, signals, metadata


def plot_reports(output_dir, inputs, signals, metadata, config):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files = []

    def mark(axis):
        lo, hi = axis.get_xlim()
        for phase in metadata["sampling"]["phases"][1:]:
            time = phase["start_csv_s"]
            if lo <= time <= hi:
                axis.axvline(time, color="0.4", linestyle=":", linewidth=1)
                axis.text(time, 0.99, phase["name"].replace("hook_tip_", ""),
                          transform=axis.get_xaxis_transform(), rotation=90, va="top", fontsize=8)
        contact = metadata["planned_capture"]["t_csv_s"]
        if lo <= contact <= hi:
            axis.axvline(contact, color="red", linestyle="--", linewidth=1.1, label="Planned capture")
        axis.grid(alpha=0.25)
        axis.legend(loc="upper left", fontsize=8, ncol=5)

    for role, values in signals.items():
        t = inputs[role]["t"]
        tc, half = metadata["planned_capture"]["t_csv_s"], config["analysis"]["contact_half_window_s"]
        for suffix, bounds in (("overview", (t[0], t[-1])), ("contact", (tc - half, tc + half))):
            fig, axes = plt.subplots(4, 1, figsize=(12, 12), sharex=True)
            selected = (t >= bounds[0] - 1e-8) & (t <= bounds[1] + 1e-8)
            for axis, key, label in zip(axes, ("p", "v", "a", "j"),
                                        ("Position (m)", "Velocity (m/s)", "Acceleration (m/s^2)", "Jerk (m/s^3)")):
                for j, name in enumerate("xyz"):
                    axis.plot(t[selected], values[key][selected, j], label=name, linewidth=1)
                axis.plot(t[selected], np.linalg.norm(values[key][selected], axis=1), color="black", alpha=0.65, label="3D norm")
                if key == "j":
                    axis.plot(t[selected], np.linalg.norm(values["phase_j"][selected], axis=1), color="purple", alpha=0.6, linestyle="--", label="Phase-local norm")
                axis.set(ylabel=label, xlim=bounds)
                mark(axis)
            if suffix == "contact" and t[-1] < tc + 0.2 - 1e-8:
                for axis in axes:
                    axis.axvspan(t[-1], tc + half, color="0.9")
                axes[0].text(0.7, 0.4, "Post-capture data absent\nSee full contact figure", transform=axes[0].transAxes)
            axes[-1].set_xlabel("CSV reference time (s)")
            fig.suptitle(f"{role}: {suffix} (original CSV; no smoothing)")
            fig.tight_layout(rect=(0, 0, 1, 0.97))
            filename = f"{role}_{suffix}.png"
            fig.savefig(str(Path(output_dir) / filename), dpi=150)
            plt.close(fig)
            files.append(filename)
        fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
        for axis, key, label in zip(axes, ("velocity_residual", "acceleration_residual"),
                                    ("v - phase-local dp/dt (m/s)", "a - phase-local dv/dt (m/s^2)")):
            for j, name in enumerate("xyz"):
                axis.plot(t, values[key][:, j], label=name)
            axis.set(ylabel=label, xlim=(t[0], t[-1]))
            mark(axis)
        axes[-1].set_xlabel("CSV reference time (s)")
        fig.tight_layout()
        filename = f"{role}_consistency.png"
        fig.savefig(str(Path(output_dir) / filename), dpi=150)
        plt.close(fig)
        files.append(filename)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-csv", type=Path, default=DEFAULT_INPUT / "hook_tip_reference.csv")
    parser.add_argument("--precontact-csv", type=Path, default=DEFAULT_INPUT / "hook_tip_precontact_reference.csv")
    parser.add_argument("--metadata", type=Path, default=DEFAULT_INPUT / "hook_tip_reference.metadata.json")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_INPUT / "feasibility")
    args = parser.parse_args()
    protected = [args.full_csv, args.precontact_csv, args.metadata, args.config,
                 PACKAGE / "planning" / "hook_tip_flatness.py", PACKAGE / "planning" / "fast_hook_trajectory.py"]
    before = {str(path.resolve()): digest(path) for path in protected}
    targets = ["trajectory_feasibility.json"] + [f"{role}_{suffix}.png" for role in ("full", "precontact") for suffix in ("overview", "contact", "consistency")]
    if any(str((args.output_dir / name).resolve()) in before for name in targets):
        parser.error("output files must not overwrite input/config/planner files")
    config = json.loads(args.config.read_text())
    report, inputs, signals, metadata = analyze_files(args.full_csv, args.precontact_csv, args.metadata, config)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report["png_files"] = plot_reports(args.output_dir, inputs, signals, metadata, config)
    report["input_immutability"] = {"before_sha256": before,
                                    "all_unchanged": all(digest(path) == sha for path, sha in before.items())}
    if not report["input_immutability"]["all_unchanged"]:
        raise RuntimeError("An input changed during analysis")
    output = args.output_dir / "trajectory_feasibility.json"
    output.write_text(json.dumps(json_safe(report), indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print("Conclusion:", report["conclusion"]["status"])
    for role, result in report["trajectories"].items():
        print(f"{role}: a_peak={result['peaks']['acceleration_mps2']['norm_peak']:.3f} m/s^2; "
              f"jerk_peak={result['peaks']['jerk_mps3']['norm_peak']:.3f} m/s^3; "
              f"constraints={result['constraints']['status']}")
    print("Report:", output)


if __name__ == "__main__":
    main()
