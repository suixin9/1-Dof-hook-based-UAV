"""C0b: refine the true-target Z-offset contact/capture boundary from C0.

Run from the repository parent:
    /home/sx/hook_env/bin/python -m quadcopter_hook_onedof.tests.validate_target_z_boundary_c0b
"""

import csv
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from quadcopter_hook_onedof.tests import validate_target_position_c0 as c0


OUT = Path(__file__).parent / "results" / "target_z_boundary_c0b_20261112"
C0_OUT = Path(__file__).parent / "results" / "target_position_uncertainty_c0_20261112"
SEEDS = (2, 3, 4)
COARSE_Z_MM = (-20., -15., -10., -5., 0., 5., 10.)
NEW_Z_MM = (-15., -5., 5.)


def _write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _tag(value):
    return c0._offset_tag(value)


def _support_xml(frozen_model, z_mm):
    path = OUT/f"support_z{_tag(z_mm)}mm.xml"
    tree = ET.parse(frozen_model)
    plane = tree.getroot().find("./worldbody/geom[@type='plane']")
    if plane is None:
        raise RuntimeError("Missing support plane")
    plane.set("pos", f"0 0 {z_mm/1000.:.9f}")
    tree.write(path, encoding="unicode", xml_declaration=True)
    model = mujoco.MjModel.from_xml_path(str(path))
    plane_id = next(i for i in range(model.ngeom)
                    if model.geom_type[i] == mujoco.mjtGeom.mjGEOM_PLANE)
    data = mujoco.MjData(model); mujoco.mj_forward(model, data)
    if abs(float(data.geom_xpos[plane_id, 2])-z_mm/1000.) > 1e-12:
        raise RuntimeError(f"Support plane compile check failed: {z_mm} mm")
    return path


def _summary_path(seed, z_mm):
    return OUT/f"seed{seed}_x+0mm_z{_tag(z_mm)}mm_summary.json"


def _run_offsets(offsets):
    c0.OUT = OUT
    frozen_model, reference = c0._initial_setup()
    for z_mm in offsets:
        support = _support_xml(frozen_model, z_mm)
        for seed in SEEDS:
            path = _summary_path(seed, z_mm)
            if path.exists():
                print("reuse", path.stem, flush=True)
                continue
            print(f"C0b short seed{seed} Z{z_mm:+g} mm", flush=True)
            result = c0._run_short(seed, 0., z_mm, support, reference)
            actual_z = result["load_at_3p9"]["qpos_xyz_m"][2]
            if abs(actual_z-(.05+z_mm/1000.)) > .001:
                raise RuntimeError(f"Target Z did not persist: seed {seed}, Z={z_mm}: {actual_z}")


def _load_rows(z_values):
    rows = []
    for z in z_values:
        for seed in SEEDS:
            if z in NEW_Z_MM or _summary_path(seed, z).exists():
                path = _summary_path(seed, z)
                source = "C0b_new_or_refined"
            else:
                path = C0_OUT/f"seed{seed}_x+0mm_z{int(z):+d}mm_summary.json"
                source = "C0_existing"
            if not path.exists():
                raise RuntimeError(f"Missing boundary trial: {path}")
            row = json.loads(path.read_text())
            row["data_source"] = source
            rows.append(row)
    return rows


def _normal_angle(a, b):
    na = np.asarray(a["first_contact_normal_target_hook"])
    nb = np.asarray(b["first_contact_normal_target_hook"])
    return float(np.rad2deg(np.arccos(np.clip(na@nb, -1., 1.))))


def _analyze(z_values):
    rows = _load_rows(z_values)
    derived = []
    for seed in SEEDS:
        nominal = next(r for r in rows if r["seed_index"] == seed and
                       abs(r["target_dz_mm"]) < 1e-12)
        p0 = np.asarray(nominal["first_contact_point_target_hook_m"])
        for row in [r for r in rows if r["seed_index"] == seed]:
            record = dict(row)
            record["first_normal_rotation_from_nominal_deg"] = _normal_angle(row, nominal)
            record["first_point_shift_from_nominal_mm"] = float(np.linalg.norm(
                np.asarray(row["first_contact_point_target_hook_m"])-p0)*1000)
            record["capture_binary"] = int(row["short_window_inner_held"])
            record["first_contact_local_x_mm"] = row["first_contact_point_target_hook_m"][0]*1000
            record["first_contact_local_y_mm"] = row["first_contact_point_target_hook_m"][1]*1000
            record["first_contact_local_z_mm"] = row["first_contact_point_target_hook_m"][2]*1000
            normal = np.asarray(row["first_contact_normal_target_hook"])
            record["first_normal_target_x"] = float(normal[0])
            record["first_normal_target_y"] = float(normal[1])
            record["first_normal_target_z"] = float(normal[2])
            actual_z = ((row["load_at_3p9"]["qpos_xyz_m"][2]-
                         nominal["load_at_3p9"]["qpos_xyz_m"][2])*1000)
            record["actual_target_dz_at_3p9_mm"] = actual_z
            record["target_dz_realization_error_mm"] = actual_z-row["target_dz_mm"]
            derived.append(record)
    if max(abs(r["target_dz_realization_error_mm"]) for r in derived) > .001:
        raise RuntimeError("Target Z offset was not maintained to 3.9 s")
    if max(r["max_control_fraction_of_limit"] for r in derived) > 1+1e-10:
        raise RuntimeError("A saved boundary trial exceeded actuator limits")
    flat = [{k: json.dumps(v) if isinstance(v, (list, dict)) else v
             for k, v in row.items()} for row in derived]
    _write_csv(OUT/"z_boundary_trials.csv", flat)
    conditions = []
    for z in sorted(z_values):
        group = [r for r in derived if abs(r["target_dz_mm"]-z) < 1e-12]
        def bounds(key):
            values = [float(r[key]) for r in group if r.get(key) is not None and
                      np.isfinite(r.get(key, np.nan))]
            return min(values), max(values)
        conditions.append({"target_dz_mm": z, "trial_count": len(group),
                           "inner_held_count": sum(r["short_window_inner_held"] for r in group),
                           "first_contact_pairs": ";".join(sorted({r["first_contact_pair"] for r in group})),
                           "normal_closing_speed_min_mps": bounds(
                               "first_contact_normal_closing_speed_mps")[0],
                           "normal_closing_speed_max_mps": bounds(
                               "first_contact_normal_closing_speed_mps")[1],
                           "normal_rotation_min_deg": bounds(
                               "first_normal_rotation_from_nominal_deg")[0],
                           "normal_rotation_max_deg": bounds(
                               "first_normal_rotation_from_nominal_deg")[1],
                           "point_shift_min_mm": bounds("first_point_shift_from_nominal_mm")[0],
                           "point_shift_max_mm": bounds("first_point_shift_from_nominal_mm")[1],
                           "normal_target_x_min": bounds("first_normal_target_x")[0],
                           "normal_target_x_max": bounds("first_normal_target_x")[1],
                           "normal_target_y_min": bounds("first_normal_target_y")[0],
                           "normal_target_y_max": bounds("first_normal_target_y")[1],
                           "normal_target_z_min": bounds("first_normal_target_z")[0],
                           "normal_target_z_max": bounds("first_normal_target_z")[1],
                           "contact_to_entry_min_ms": bounds("contact_to_inner_entry_ms")[0]
                               if any(np.isfinite(r["contact_to_inner_entry_ms"]) for r in group) else np.nan,
                           "contact_to_entry_max_ms": bounds("contact_to_inner_entry_ms")[1]
                               if any(np.isfinite(r["contact_to_inner_entry_ms"]) for r in group) else np.nan})
    _write_csv(OUT/"z_condition_summary.csv", conditions)

    pairs = sorted({r["first_contact_pair"] for r in derived})
    pair_index = {pair: i for i, pair in enumerate(pairs)}
    colors = {2: "tab:blue", 3: "tab:orange", 4: "tab:green"}
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharex=True)
    panels = (("capture_binary", "inner bearing held by 4.8 s"),
              ("first_contact_pair", "first contact branch"),
              ("first_contact_normal_closing_speed_mps", "normal closing speed (m/s)"),
              ("first_normal_rotation_from_nominal_deg", "normal rotation from nominal (deg)"),
              ("first_point_shift_from_nominal_mm", "target-local point shift (mm)"),
              ("contact_to_inner_entry_ms", "contact to inner entry (ms)"))
    for ax, (key, label) in zip(axes.ravel(), panels):
        for seed in SEEDS:
            group = sorted((r for r in derived if r["seed_index"] == seed),
                           key=lambda r: r["target_dz_mm"])
            x = [r["target_dz_mm"] for r in group]
            y = [pair_index[r[key]] if key == "first_contact_pair" else r[key] for r in group]
            ax.plot(x, y, marker="o", color=colors[seed], label=f"Seed {seed}")
        ax.set_ylabel(label); ax.set_xlabel("true target Z offset (mm)"); ax.grid(alpha=.3)
        if key == "capture_binary":
            ax.set_yticks((0, 1), ("no", "yes")); ax.set_ylim(-.15, 1.15)
        if key == "first_contact_pair":
            ax.set_yticks(range(len(pairs)), pairs)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT/"z_capture_boundary.png", dpi=180); plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for ax, seed in zip(axes, SEEDS):
        group = sorted((r for r in derived if r["seed_index"] == seed),
                       key=lambda r: r["target_dz_mm"])
        for row in group:
            y = row["first_contact_local_y_mm"]
            z = row["first_contact_local_z_mm"]
            ny = row["first_normal_target_y"]
            nz = row["first_normal_target_z"]
            color = "tab:green" if row["short_window_inner_held"] else "tab:red"
            ax.scatter(y, z, color=color, s=28)
            ax.quiver(y, z, ny, nz, angles="xy", scale_units="xy", scale=.06,
                      color=color, width=.006)
            ax.annotate(f"{row['target_dz_mm']:+g}\n{row['first_contact_pair']}",
                        (y, z), xytext=(4, 4), textcoords="offset points", fontsize=6)
        ax.set_title(f"Seed {seed}")
        ax.set_xlabel("target-hook local y (mm)")
        ax.set_ylabel("target-hook local z (mm)")
        ax.grid(alpha=.3)
    fig.suptitle("First-contact point and projected normal (green: held; red: not held)")
    fig.tight_layout(); fig.savefig(OUT/"contact_point_normal_map.png", dpi=180); plt.close(fig)

    changes = []
    ordered = sorted(z_values)
    for low, high in zip(ordered, ordered[1:]):
        a = [r for r in derived if abs(r["target_dz_mm"]-low) < 1e-12]
        b = [r for r in derived if abs(r["target_dz_mm"]-high) < 1e-12]
        for seed in SEEDS:
            x = next(r for r in a if r["seed_index"] == seed)
            y = next(r for r in b if r["seed_index"] == seed)
            if (x["short_window_inner_held"] != y["short_window_inner_held"] or
                    x["first_contact_pair"] != y["first_contact_pair"]):
                changes.append({"seed_index": seed, "low_z_mm": low, "high_z_mm": high,
                                "low_pair": x["first_contact_pair"],
                                "high_pair": y["first_contact_pair"],
                                "low_inner_held": x["short_window_inner_held"],
                                "high_inner_held": y["short_window_inner_held"]})
    _write_csv(OUT/"adjacent_branch_or_capture_changes.csv", changes)
    return rows, conditions, changes


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    _run_offsets(NEW_Z_MM)
    _, _, coarse_changes = _analyze(COARSE_Z_MM)
    _write_csv(OUT/"coarse_adjacent_branch_or_capture_changes.csv", coarse_changes)
    fine_z = tuple(sorted({(row["low_z_mm"]+row["high_z_mm"])/2
                           for row in coarse_changes}))
    _run_offsets(fine_z)
    all_z = tuple(sorted(set(COARSE_Z_MM+fine_z)))
    rows, conditions, changes = _analyze(all_z)
    with (OUT/"z_boundary_trials.csv").open(newline="") as handle:
        trial_records = list(csv.DictReader(handle))
    with (OUT/"protocol.json").open("w") as handle:
        json.dump({"source_experiment": "C0", "physical_timestep_s": c0.STEP_S,
                   "short_end_s": c0.SHORT_END_S, "seeds": SEEDS,
                   "coarse_z_offsets_mm": COARSE_Z_MM,
                   "new_coarse_offsets_mm": NEW_Z_MM,
                   "bisection_offsets_mm": fine_z,
                   "all_analyzed_z_offsets_mm": all_z,
                   "new_short_trials": (len(NEW_Z_MM)+len(fine_z))*len(SEEDS),
                   "combined_boundary_trials": len(rows),
                   "max_target_z_realization_error_mm": max(
                       abs(float(row["target_dz_realization_error_mm"]))
                       for row in trial_records),
                   "max_control_fraction_of_limit": max(
                       float(row["max_control_fraction_of_limit"])
                       for row in trial_records),
                   "adjacent_branch_or_capture_changes": changes}, handle, indent=2)


if __name__ == "__main__":
    main()
