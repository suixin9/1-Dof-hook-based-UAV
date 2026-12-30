"""Export the existing hook-tip planner, requiring only NumPy and stdlib.

Run from the repository root with python3 -m
quadcopter_hook_onedof.planning.export_hook_tip_reference --plot.
"""

import argparse
import csv
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np

from quadcopter_hook_onedof.planning import fast_hook_trajectory, hook_tip_flatness


PACKAGE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = Path(__file__).parent / "config" / "hook_tip_export.json"
DEFAULT_OUTPUT = PACKAGE_DIR / "trajectories"
COLUMNS = (
    "t", "x", "y", "z", "vx", "vy", "vz", "ax", "ay", "az", "yaw",
    "hook_x", "hook_y", "hook_z", "hook_vx", "hook_vy", "hook_vz",
    "hook_ax", "hook_ay", "hook_az", "cable_dx", "cable_dy", "cable_dz",
    "specific_tension", "phase_id", "t_contact", "is_planned_capture",
)


def _vector(value, name):
    vector = np.asarray(value, dtype=float)
    if vector.shape != (3,) or not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must contain three finite numbers")
    return vector


def build_reference(config):
    """Return CSV data and provenance without importing simulation or ROS code."""
    if set(config) != {"planner", "frame"}:
        raise ValueError("Configuration must contain planner and frame objects")
    planner = dict(config["planner"])
    signature = inspect.signature(
        hook_tip_flatness.construct_cable_equivalent_hook_tip_reference
    )
    bound = signature.bind(**planner)
    bound.apply_defaults()
    planner = dict(bound.arguments)
    for name in ("init_pos_load", "capture_velocity", "capture_acceleration",
                 "capture_hold_velocity", "capture_hold_position_offset"):
        if planner[name] is not None:
            _vector(planner[name], name)
    for name, value in planner.items():
        if value is not None and not isinstance(value, str):
            if not np.all(np.isfinite(np.asarray(value, dtype=float))):
                raise ValueError(f"{name} must be finite")
    for name in ("dt", "target_speed", "cruise_speed", "approach_distance", "load_mass"):
        if planner[name] <= 0:
            raise ValueError(f"{name} must be positive")
    if planner["effective_length"] is not None and planner["effective_length"] <= 0:
        raise ValueError("effective_length must be positive")
    if planner["cruise_extra_s"] < 0 or planner["capture_hold_duration"] < 0:
        raise ValueError("cruise_extra_s and capture_hold_duration must be nonnegative")
    if planner["travel_axis"] not in ("x", "y"):
        raise ValueError("travel_axis must be x or y")
    if planner["capture_velocity"] is not None:
        if np.linalg.norm(np.asarray(planner["capture_velocity"])[:2]) <= 1e-6:
            raise ValueError("capture_velocity must have a nonzero horizontal component")

    frame = config["frame"]
    if set(frame) != {"enu_yaw_deg", "enu_offset_m"}:
        raise ValueError("frame must contain enu_yaw_deg and enu_offset_m")
    offset = _vector(frame["enu_offset_m"], "enu_offset_m")
    angle = float(np.deg2rad(frame["enu_yaw_deg"]))
    if not np.isfinite(angle):
        raise ValueError("enu_yaw_deg must be finite")
    rotation = fast_hook_trajectory._rot_z(angle)

    pos, vel, acc, yaw, modes, durations, debug = (
        hook_tip_flatness.construct_cable_equivalent_hook_tip_reference(**planner)
    )
    dt = float(planner["dt"])
    # Preserve the original controller's array-index clock (index * dt).
    # Each segment starts its own arange; nominal durations need not divide dt.
    counts = [len(np.arange(0.0, duration + (0.5 * dt if i == len(durations) - 1 else 0), dt))
              for i, duration in enumerate(durations)]
    if sum(counts) != len(pos) or min(counts) < 3:
        raise ValueError("Sampling requires at least three rows per phase; reduce dt")
    starts = np.cumsum([0] + counts[:-1])
    capture_index = int(starts[2])
    if not modes[capture_index].startswith("geom_load"):
        raise ValueError("Planner capture boundary does not match the expected load phase")
    times = np.arange(len(pos)) * dt
    capture_time = float(times[capture_index])
    phase_names = ["hook_tip_takeoff", "hook_tip_approach"]
    if debug["capture_hold_duration"] > 0:
        phase_names.append("hook_tip_lock_hold")
    phase_names.extend(["hook_tip_lift", "hook_tip_cruise"])
    phase_ids = np.repeat(np.arange(len(counts)), counts)
    capture_flags = np.zeros(len(pos))
    capture_flags[capture_index] = 1

    def transform(values, position=False):
        return np.asarray(values) @ rotation.T + (offset if position else 0.0)

    data = np.column_stack((
        times, transform(pos, True), transform(vel), transform(acc),
        (yaw + angle + np.pi) % (2 * np.pi) - np.pi,
        transform(debug["hook_pos_ref"], True), transform(debug["hook_vel_ref"]),
        transform(debug["hook_acc_ref"]), transform(debug["cable_dir_ref"]),
        debug["specific_tension_ref"], phase_ids,
        np.full(len(pos), capture_time), capture_flags,
    ))
    if not np.all(np.isfinite(data)) or not np.all(np.diff(times) > 0):
        raise ValueError("Planner produced nonfinite data or invalid timestamps")
    if np.min(debug["specific_tension_ref"]) <= 1e-7:
        raise ValueError("Cable-equivalent reconstruction approaches its singularity")

    phases = []
    for i, (name, count, start, duration) in enumerate(zip(phase_names, counts, starts, durations)):
        start = int(start)
        phases.append({
            "phase_id": i, "name": name, "start_row": start,
            "row_count": count, "duration_nominal_s": float(duration),
            "start_nominal_s": float(sum(durations[:i])),
            "start_csv_s": float(times[start]),
            "last_csv_s": float(times[start + count - 1]),
            "controller_mode": modes[start],
        })

    def diagnostics(rows):
        result = {}
        for name, column in (("position", 1), ("velocity", 4), ("acceleration", 7)):
            values = rows[:, column:column + 3]
            step = np.linalg.norm(np.diff(values, axis=0), axis=1)
            index = int(np.argmax(step)) + 1
            result[f"max_{name}_step"] = float(step[index - 1])
            result[f"max_{name}_step_at_s"] = float(rows[index, 0])
        for name, column in (("speed_mps", 4), ("acceleration_mps2", 7)):
            magnitude = np.linalg.norm(rows[:, column:column + 3], axis=1)
            index = int(np.argmax(magnitude))
            result[f"max_{name}"] = float(magnitude[index])
            result[f"max_{name}_at_s"] = float(rows[index, 0])
        result["min_z_m"] = float(np.min(rows[:, 3]))
        result["min_specific_tension_mps2"] = float(np.min(rows[:, 23]))
        return result

    source_paths = [Path(__file__), Path(hook_tip_flatness.__file__),
                    Path(fast_hook_trajectory.__file__)]
    metadata = {
        "schema_version": 1,
        "planner_function": "hook_tip_flatness.construct_cable_equivalent_hook_tip_reference",
        "parameter_basis": "Phase 1 nominal hook-tip flatness experiment; configurable via JSON",
        "config": {"planner": planner, "frame": frame},
        "source_sha256": {str(path.relative_to(PACKAGE_DIR)): hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in source_paths},
        "columns": list(COLUMNS),
        "units": {"time": "s", "position": "m", "velocity": "m/s",
                  "acceleration": "m/s^2", "yaw": "rad", "cable_direction": "unit vector",
                  "specific_tension": "m/s^2"},
        "coordinate_frame": {
            "source": "planner_world: right-handed, z up; horizontal compass alignment unspecified",
            "output": "local ENU by explicit user-configurable alignment assumption",
            "alignment": "Rz(enu_yaw_deg) maps planner axes into local ENU; offset maps origins",
            "identity_assumption": "At zero rotation, planner +x is East, +y is North, +z is Up",
            "R_enu_from_planner": rotation.tolist(), "offset_enu_m": offset.tolist(),
            "yaw_convention": "counterclockwise from output +x about +z, wrapped to [-pi, pi)",
        },
        "sampling": {
            "dt_s": dt, "clock": "Original simulation reference clock: row_index * dt",
            "rows": len(data), "end_csv_s": float(times[-1]),
            "total_nominal_duration_s": float(sum(durations)),
            "phases": phases,
        },
        "planned_capture": {
            "row": capture_index, "t_csv_s": capture_time,
            "t_nominal_s": float(sum(durations[:2])),
            "sampling_delay_s": capture_time - float(sum(durations[:2])),
            "quad_position_enu_m": data[capture_index, 1:4].tolist(),
            "quad_velocity_enu_mps": data[capture_index, 4:7].tolist(),
            "quad_acceleration_enu_mps2": data[capture_index, 7:10].tolist(),
            "yaw_enu_rad": float(data[capture_index, 10]),
            "hook_position_enu_m": data[capture_index, 11:14].tolist(),
            "hook_velocity_enu_mps": data[capture_index, 14:17].tolist(),
            "hook_acceleration_enu_mps2": data[capture_index, 17:20].tolist(),
            "payload_hook_point_enu_m": transform(debug["payload_hook_point_ref"], True).tolist(),
            "meaning": "Planned approach endpoint; actual first collision is not predicted or measured",
        },
        "diagnostics": {
            "full": diagnostics(data), "precontact": diagnostics(data[:capture_index + 1]),
            "boundary_steps": [
                {"t_s": float(times[start]),
                 "delta_position_m": (data[start, 1:4] - data[start - 1, 1:4]).tolist(),
                 "delta_velocity_mps": (data[start, 4:7] - data[start - 1, 4:7]).tolist(),
                 "delta_acceleration_mps2": (data[start, 7:10] - data[start - 1, 7:10]).tolist()}
                for start in starts[1:]
            ],
        },
        "limitations": [
            "Nominal cable-equivalent reference, not measured motion of the rigid 1DoF hook.",
            "Quad velocity/acceleration are the original global finite differences; boundary spikes are preserved.",
            "A C2 hook polynomial does not ensure continuous derivatives of the reconstructed quad position.",
            "Precontact export includes the planned capture row and uses full-reference derivatives, including adjacent postcontact samples.",
            "CSV export does not establish PX4 tracking feasibility; the trajectory ends at nonzero cruise velocity.",
            "init_pos_load[2] is ignored by the existing geometry helper, which sets load_root z=0.",
        ],
    }
    return data, metadata


def export_reference(data, metadata, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    index = metadata["planned_capture"]["row"]
    metadata["files"] = {}
    for name, rows in (("hook_tip_reference.csv", data),
                       ("hook_tip_precontact_reference.csv", data[:index + 1])):
        path = output_dir / name
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(COLUMNS)
            writer.writerows([[format(float(value), ".17g") for value in row] for row in rows])
        restored = np.loadtxt(str(path), delimiter=",", skiprows=1, ndmin=2)
        if restored.shape != rows.shape or not np.array_equal(restored, rows):
            raise ValueError(f"CSV round-trip verification failed: {path}")
        metadata["files"][name] = {
            "rows": len(rows), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "round_trip_verified": True,
        }
    path = output_dir / "hook_tip_reference.metadata.json"
    path.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return path


def plot_reference(data, metadata, output_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    capture = metadata["planned_capture"]["row"]
    axes[0, 0].plot(data[:, 1], data[:, 3], label="Quad CoM")
    axes[0, 0].plot(data[:, 11], data[:, 13], label="Hook tip")
    axes[0, 0].scatter(data[capture, [1, 11]], data[capture, [3, 13]], c="red", s=20)
    axes[0, 0].set(xlabel="ENU x (m)", ylabel="ENU z (m)", title="Full planned path")
    for axis, start, label in ((axes[0, 1], 1, "Position (m)"),
                               (axes[1, 0], 4, "Velocity (m/s)"),
                               (axes[1, 1], 7, "Acceleration (m/s^2)")):
        for i, name in enumerate("xyz"):
            axis.plot(data[:, 0], data[:, start + i], label=name)
        axis.axvline(data[capture, 0], color="red", linestyle="--", label="Planned capture")
        axis.set(xlabel="Time (s)", ylabel=label)
    for axis in axes.flat:
        axis.grid(alpha=0.3)
        axis.legend()
    fig.tight_layout()
    fig.savefig(str(Path(output_dir) / "hook_tip_reference.png"), dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dt", type=float, help="Override planner timestep in seconds")
    parser.add_argument("--enu-yaw-deg", type=float, help="Yaw rotation from planner to local ENU")
    parser.add_argument("--enu-offset", nargs=3, type=float, metavar=("X", "Y", "Z"))
    parser.add_argument("--plot", action="store_true", help="Also produce a PNG; requires Matplotlib")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.dt is not None:
        config["planner"]["dt"] = args.dt
    if args.enu_yaw_deg is not None:
        config["frame"]["enu_yaw_deg"] = args.enu_yaw_deg
    if args.enu_offset is not None:
        config["frame"]["enu_offset_m"] = args.enu_offset
    data, metadata = build_reference(config)
    path = export_reference(data, metadata, args.output_dir)
    if args.plot:
        plot_reference(data, metadata, args.output_dir)
    print(f"Exported {len(data)} rows; dt={metadata['sampling']['dt_s']:.6g}s")
    event = metadata["planned_capture"]
    print(f"Planned capture: nominal={event['t_nominal_s']:.9f}s, CSV={event['t_csv_s']:.9f}s")
    for name in ("full", "precontact"):
        report = metadata["diagnostics"][name]
        print(f"{name}: max speed={report['max_speed_mps']:.3f}m/s, "
              f"max acceleration={report['max_acceleration_mps2']:.3f}m/s^2")
    print(f"Metadata: {path}")


if __name__ == "__main__":
    main()
