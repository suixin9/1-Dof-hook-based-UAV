"""Export individual default-style plots from the Phase 2.4 archive."""
import argparse
import csv
from itertools import zip_longest
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT / "tests/results/phase24_maneuver_20261206"
SCENE = ROOT / "assets/hook_scenario_phase1.xml"
METHODS = {"COM": "COM", "Hook Tip": "HT-PVA"}
APPROXIMATION = "dynamic_approximation"
PLANNING = "trajectory_planning"
GRASPING = "dynamic_grasping"
FORCE_WINDOW = (0.95, 2.70)


def load(path):
    with np.load(path) as archive:
        return dict(archive)


def export(output, group, name, axes, xlabel, ylabel, columns):
    plt.figure()
    for x, y, label in axes:
        plt.plot(x, y, label=label)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    if len(axes) > 1:
        plt.legend()
    for suffix in ("pdf", "png"):
        plt.savefig(output / group / f"{name}.{suffix}")
    plt.close()
    with (output / "raw_data" / f"{name}.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(zip_longest(*columns.values(), fillvalue=""))


def precontact_exports(output, source, tracking, dynamic):
    label = "Hook Tip"
    history = tracking[label]
    pickup = dynamic[label]
    first = int(np.flatnonzero(pickup["hook_contact"])[0])
    selection = history["time"] < pickup["time"][first]
    for state in ("time", "qpos", "qvel"):
        np.testing.assert_array_equal(history[state][selection], pickup[state][:first])

    t = history["time"][selection]
    h_acc = history["tip_acc"][selection]
    e_acc = history["end_acc"][selection]
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    rod = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "rod")
    rigid = 1000 * history["tension"][selection]
    estimate = 1000 * model.body_subtreemass[rod] * np.linalg.norm(h_acc - model.opt.gravity, axis=1)
    export(output, APPROXIMATION, "01_axial_tension",
           [(t, rigid, "Rigid model"), (t, estimate, "Taut-link estimate")],
           "Time (s)", "Axial tension (mN)",
           {"time_s": t, "rigid_axial_tension_mN": rigid, "taut_estimate_mN": estimate})

    lines = [
        (t, data[:, index], f"{point}, {component}")
        for point, data in (("Rod end E", e_acc), ("Hook tip H", h_acc))
        for index, component in ((0, "X"), (2, "Z"))
    ]
    export(output, APPROXIMATION, "02_acceleration_comparison", lines, "Time (s)", "Acceleration (m/s²)",
           {"time_s": t, "end_x_mps2": e_acc[:, 0], "end_z_mps2": e_acc[:, 2],
            "tip_x_mps2": h_acc[:, 0], "tip_z_mps2": h_acc[:, 2]})

    distances = np.array([0.75, 1.0, 1.5, 2.0])
    with (source / "tracking_summary.csv").open(newline="") as stream:
        rows = {float(row["distance_m"]): row for row in csv.DictReader(stream)
                if row["method"] == METHODS[label] and float(row["terminal_ax_mps2"]) == 0}
    rms, peak = (np.array([float(rows[d][col]) for d in distances])
                 for col in ("relative_acc_gap_pct_rms", "relative_acc_gap_pct_peak"))
    export(output, APPROXIMATION, "03_approximation_error",
           [(distances, rms, "RMS"), (distances, peak, "Peak")],
           "Approach distance (m)", "Relative acceleration error (%)",
           {"approach_distance_m": distances, "rms_pct": rms, "peak_pct": peak})


def planning_exports(output, source, tracking):
    label = "Hook Tip"
    com, ht = tracking.values()
    desired = load(source / "reference/d0.75_a0_HT-PVA.npz")
    t = com["time"]
    np.testing.assert_array_equal(t, ht["time"])
    np.testing.assert_array_equal(t[:len(desired["time"])], desired["time"])
    records = [
        ("com_actual_com", com["com"], "COM actual CoM"),
        ("com_actual_tip", com["tip"], "COM actual hook tip"),
        ("ht_actual_com", ht["com"], f"{label} actual CoM"),
        ("ht_actual_tip", ht["tip"], f"{label} actual hook tip"),
        ("ht_reference_tip", desired["tip_pos"], f"{label} reference hook tip"),
    ]
    columns = {"time_s": t}
    for key, points, _ in records:
        columns[f"{key}_x_m"] = points[:, 0]
        columns[f"{key}_z_m"] = points[:, 2]
    export(output, PLANNING, "04_spatial_trajectory",
           [(points[:, 0], points[:, 2], desc) for _, points, desc in records],
           "X position (m)", "Z position (m)", columns)
    forward_com = com["com_acc"][:, 0]
    forward_ht = ht["com_acc"][:, 0]
    export(output, PLANNING, "05_forward_acceleration",
           [(t, forward_com, "COM"), (t, forward_ht, label)],
           "Time (s)", "Quadrotor forward acceleration (m/s²)",
           {"time_s": t, "com_forward_acc_mps2": forward_com, "ht_forward_acc_mps2": forward_ht})
    beta_com = np.rad2deg(com["beta"])
    beta_ht = np.rad2deg(ht["beta"])
    export(output, PLANNING, "06_rod_inclination",
           [(t, beta_com, "COM"), (t, beta_ht, label)], "Time (s)", "Inertial rod inclination β (deg)",
           {"time_s": t, "com_beta_deg": beta_com, "ht_beta_deg": beta_ht})
    ref_t = desired["time"]
    measured = ht["tip"][:len(ref_t)]
    reference = desired["tip_pos"]
    error = 1000 * np.linalg.norm(measured - reference, axis=1)
    columns = {"time_s": ref_t}
    for index, axis in enumerate("xyz"):
        columns[f"ht_actual_{axis}_m"] = measured[:, index]
        columns[f"ht_reference_{axis}_m"] = reference[:, index]
    columns["tracking_error_mm"] = error
    export(output, PLANNING, "07_hook_tip_tracking",
           [(ref_t, error, label)], "Time (s)", "3D hook-tip tracking error (mm)", columns)


def grasping_exports(output, dynamic):
    label = "Hook Tip"
    com, ht = dynamic.values()
    t = com["time"]
    np.testing.assert_array_equal(t, ht["time"])
    speed_columns = {"time_s": t}
    speed_curves = []
    for slug, method, raw in (("com", "COM", com), ("ht", label, ht)):
        for field, kind in (("com_vel", "CoM"), ("tip_vel", "hook tip")):
            speed = raw[field][:, 0]
            speed_columns[f"{slug}_{field}_x_mps"] = speed
            speed_curves.append((t, speed, f"{method} {kind}"))
    export(output, GRASPING, "08_forward_velocity", speed_curves, "Time (s)", "Forward velocity (m/s)",
           speed_columns)
    com_z = com["load_ground_clearance"]
    ht_z = ht["load_ground_clearance"]
    export(output, GRASPING, "09_payload_height", [(t, com_z, "COM"), (t, ht_z, label)],
           "Time (s)", "Payload ground clearance (m)",
           {"time_s": t, "com_clearance_m": com_z, "ht_clearance_m": ht_z})
    impact = (t >= FORCE_WINDOW[0]) & (t <= FORCE_WINDOW[1])
    com_force, ht_force = (np.linalg.norm(raw["contact_force"], axis=1) for raw in (com, ht))
    for force in (com_force, ht_force):
        assert impact[np.argmax(force)], "Contact window excludes a recorded peak"
    export(output, GRASPING, "10_contact_force",
           [(t[impact], com_force[impact], "COM"), (t[impact], ht_force[impact], label)],
           "Time (s)", "Resultant contact force on payload (N)",
           {"time_s": t[impact], "com_resultant_N": com_force[impact], "ht_resultant_N": ht_force[impact]})
    com_alpha, ht_alpha = (np.rad2deg(raw["alpha"]) for raw in (com, ht))
    export(output, GRASPING, "11_passive_joint_angle",
           [(t, com_alpha, "COM"), (t, ht_alpha, label)], "Time (s)", "Passive joint angle α (deg)",
           {"time_s": t, "com_alpha_deg": com_alpha, "ht_alpha_deg": ht_alpha})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=HERE)
    options = parser.parse_args()
    plt.rcdefaults()
    for name in (APPROXIMATION, PLANNING, GRASPING, "raw_data"):
        (options.output / name).mkdir(parents=True, exist_ok=True)
    tracking = {label: load(options.source / "tracking" / f"d0.75_a0_{key}.npz")
                for label, key in METHODS.items()}
    dynamic = {label: load(options.source / "dynamic" / f"d0.75_a0_{key}_0.5ms.npz")
               for label, key in METHODS.items()}
    precontact_exports(options.output, options.source, tracking, dynamic)
    planning_exports(options.output, options.source, tracking)
    grasping_exports(options.output, dynamic)


if __name__ == "__main__":
    main()
