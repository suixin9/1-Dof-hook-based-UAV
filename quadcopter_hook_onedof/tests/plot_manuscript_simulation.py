"""Produce manuscript Figures 3–5 from recorded MuJoCo trajectories."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
import mujoco
import numpy as np
from scipy.spatial import ConvexHull

from quadcopter_hook_onedof.planning.phase1_geometry import capsules, load_scene, object_id
from quadcopter_hook_onedof.tests.plot_phase1_revision import CIRCLE, FrameRenderer
from quadcopter_hook_onedof.tests.run_phase21_contact import PHASE1, read_npz
from quadcopter_hook_onedof.tests.run_phase23_boundary import plane_crossing


SOURCE = PHASE1.with_name("phase24_maneuver_20261206")
FONT_DIR = Path.home() / ".local/share/fonts/microsoft-corefonts"
METHODS = ("COM", "Hook Tip")
COLORS = dict(zip(METHODS, ("#BD5B21", "#235C91")))
ARCHIVED_METHODS = dict(zip(METHODS, ("COM", "HT-PVA")))
DISK = "#91B793"
GRAY = "#51555B"
WIDTH = 180 / 25.4
DPI = 600


def configure_type(font_dir):
    if font_dir.is_dir():
        for font in font_dir.glob("*.ttf"):
            font_manager.fontManager.addfont(str(font))
    regular = font_manager.findfont("Times New Roman", fallback_to_default=False)
    plt.rcParams.update({
        "font.family": "Times New Roman", "font.size": 8.4,
        "mathtext.fontset": "custom", "mathtext.rm": "Times New Roman",
        "mathtext.it": "Times New Roman:italic", "mathtext.bf": "Times New Roman:bold",
        "mathtext.fallback": "stix", "font.cursive": ["Times New Roman"],
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.65, "lines.linewidth": 1.2,
        "legend.frameon": False, "legend.handlelength": 1.7,
        "xtick.major.size": 2.6, "ytick.major.size": 2.6,
        "xtick.major.width": 0.65, "ytick.major.width": 0.65,
    })
    return Path(regular)


def title(ax, label, heading):
    ax.set_title(f"({label})  {heading}", loc="left", fontsize=9, fontweight="bold")


def method_handles():
    return [Line2D([], [], color=COLORS[name], label=name) for name in METHODS]


def save(fig, output, name):
    fig.savefig(output / f"{name}.pdf", dpi=DPI)
    fig.savefig(output / f"{name}.png", dpi=DPI)
    plt.close(fig)


def article_data(source):
    """Select and verify only the finalized quintic center-endpoint trials."""
    measurements = {}
    for method in METHODS:
        name = ARCHIVED_METHODS[method]
        key = f"d0.75_a0_{name}"
        files = {
            "tracking": source / "tracking" / f"{key}.npz",
            "reference": source / "reference" / f"{key}.npz",
            "dynamic": source / "dynamic" / f"{key}_0.5ms.npz",
            "fine": source / "dynamic" / f"{key}_0.25ms.npz",
        }
        data = {k: read_npz(path) for k, path in files.items()}
        first = int(np.flatnonzero(data["dynamic"]["hook_contact"])[0])
        # Replaying the same command without hook contact gives the same approach state.
        np.testing.assert_array_equal(data["tracking"]["qpos"][:first], data["dynamic"]["qpos"][:first])
        np.testing.assert_array_equal(data["tracking"]["qvel"][:first], data["dynamic"]["qvel"][:first])
        measurements[method] = {
            **data, "file_paths": files, "first_contact_index": first,
            "crossing": plane_crossing(data["tracking"]),
        }
    return measurements


def disk_section(ax, radius, x=0, z=0):
    ax.plot([x, x], [z - radius, z + radius], color=DISK, lw=2.0, solid_capstyle="round",
            zorder=1, label="Target disk section")


def force_norm(raw):
    return np.linalg.norm(raw["contact_force"], axis=1)


def approximation_figure(output, source, cases, equivalent_mass, gravity, tp):
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(WIDTH, 2.10), layout="constrained")
    proposed = cases["Hook Tip"]
    raw = proposed["tracking"]
    stop = proposed["first_contact_index"]
    t = raw["time"][:stop]
    color = COLORS["Hook Tip"]
    tip = raw["tip_acc"][:stop]
    end = raw["end_acc"][:stop]
    rigid_force = 1000 * raw["tension"][:stop]
    equivalent_force = 1000 * equivalent_mass * np.linalg.norm(tip + [0, 0, gravity], axis=1)
    a.plot(t, rigid_force, color=color, label="Rigid-body measurement")
    a.plot(t, equivalent_force, color=GRAY, ls="--", label="Taut estimate")
    a.set(ylabel="Axial tension (mN)", xlabel="Time (s)", xlim=(0, t[-1]))
    a.legend(fontsize=7, loc="best")
    title(a, "a", "Pre-contact tension")

    # Encode the two measured points by color and mark horizontal/vertical components.
    for accel, label, shade in ((end, "$E$", GRAY), (tip, "$H$", color)):
        b.plot(t, accel[:, 0], color=shade, label=f"{label}, forward")
        b.plot(t, accel[:, 2], color=shade, lw=0.87, alpha=0.74,
               marker=".", markevery=222, ms=1.9, label=f"{label}, vertical")
    b.set(ylabel="Acceleration (m/s²)", xlabel="Time (s)", xlim=(0, t[-1]))
    b.legend(fontsize=6.6, loc="upper left", labelspacing=0.27)
    title(b, "b", "Rod-end and tip acceleration")

    distances = (0.75, 1.0, 1.5, 2.0)
    summary = []
    distance_data = {}
    for method in METHODS:
        values = []
        for distance in distances:
            tbl = read_npz(source / "tracking" / f"d{distance:.2f}_a0_{ARCHIVED_METHODS[method]}.npz")
            duration = round(2 * distance / 1.50 / 0.01) * 0.01
            mask = tbl["time"] <= duration + 1e-12
            ratio = 100 * tbl["relative_acc_difference"][mask]
            slug = "com" if method == "COM" else "ht"
            distance_data[f"fig3_{slug}_{distance:.2f}m_time_s"] = tbl["time"][mask]
            distance_data[f"fig3_{slug}_{distance:.2f}m_relative_error_pct"] = ratio
            row = {"method": method, "approach_distance_m": distance,
                   "relative_error_rms_pct": np.sqrt(np.mean(ratio ** 2)),
                   "relative_error_peak_pct": max(ratio)}
            summary.append(row)
            values.append(row)
        color = COLORS[method]
        c.plot(distances, [r["relative_error_rms_pct"] for r in values],
               color=color, marker="o", ms=3, label=method.replace(" (Proposed)", ""))
        c.plot(distances, [r["relative_error_peak_pct"] for r in values],
               ls="none", color=color, marker="o", mfc="white", mew=0.85, ms=3.4)
    c.legend(handles=[
        Line2D([], [], color=COLORS["COM"], label="COM"),
        Line2D([], [], color=COLORS["Hook Tip"], label="Hook Tip"),
        Line2D([], [], color=GRAY, marker="o", label="RMS", ms=3),
        Line2D([], [], color=GRAY, ls="none", marker="o", mfc="white", label="Peak", ms=3.4),
    ], fontsize=6.5, ncol=1, loc="upper right", labelspacing=0.25)
    c.set(xlabel="Approach distance (m)", ylabel="Relative acceleration error (%)",
          ylim=(-0.12, 7.65), xticks=distances, xticklabels=["0.75", "1", "1.5", "2"])
    title(c, "c", "Approximation error")
    for ax in (a, b):
        ax.axvline(tp, color="0.65", lw=0.7, ls=":")
    save(fig, output, "figure3_dynamic_approximation")
    return summary, {"fig3_time_s": t, "fig3_rigid_tension_mN": rigid_force,
                     "fig3_taut_tension_mN": equivalent_force, "fig3_end_acc_mps2": end,
                     "fig3_tip_acc_mps2": tip, **distance_data}


def outline(ax, points, color, alpha, solid=False):
    projection = points[:, [0, 2]]
    hull = ConvexHull(projection)
    ax.add_patch(Polygon(projection[hull.vertices], closed=True, lw=0.55,
                         facecolor=color if solid else "none", edgecolor=color,
                         alpha=alpha, zorder=1))


def carrier_outline(ax, model, data, origin, color):
    """Orthographic outlines of the archived aircraft mesh and hook colliders."""
    drone, rod, hook = (object_id(model, "body", k) for k in ("drone", "rod", "hook0"))
    for geom in np.flatnonzero(np.isin(model.geom_bodyid, [drone, rod])):
        kind = model.geom_type[geom]
        center = data.geom_xpos[geom] - origin
        orientation = data.geom_xmat[geom].reshape(3, 3)
        if kind == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = model.geom_dataid[geom]
            i = model.mesh_vertadr[mesh]
            vertices = model.mesh_vert[i:i + model.mesh_vertnum[mesh]]
            outline(ax, center + vertices @ orientation.T, color, 0.23)
        elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
            radius, half_length = model.geom_size[geom, :2]
            lower = np.column_stack((radius * CIRCLE, np.full(len(CIRCLE), -half_length)))
            upper = lower.copy()
            upper[:, 2] *= -1
            polygon = np.vstack((lower, upper)) @ orientation.T
            outline(ax, center + polygon, color, 0.29)
    starts, ends, radii = capsules(model, data, hook)
    circle = np.column_stack((CIRCLE[:, 0], np.zeros(len(CIRCLE)), CIRCLE[:, 1]))
    for start, end, radius in zip(starts, ends, radii):
        shape = np.vstack((start + radius * circle, end + radius * circle))
        outline(ax, shape - origin, color, 0.32, solid=True)


def planning_figure(output, cases, center, radius, tp):
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 5.1), layout="constrained")
    a, b, c, d = axes.flat
    inset = a.inset_axes([0.57, 0.29, 0.40, 0.30])
    target = np.array([center[0], center[1], center[2]])
    color = COLORS["Hook Tip"]
    display_end = max(tp, *(trial["crossing"]["time"] for trial in cases.values())) + 0.022
    chosen = cases["Hook Tip"]["tracking"]
    pre = chosen["time"] <= tp + 1e-12
    x = chosen["com"][pre, 0]
    samples = [int(np.argmin(abs(x - val))) for val in np.linspace(x[0] + 0.020, x[-1] - 0.040, 4)]
    model = load_scene()
    pose = mujoco.MjData(model)
    for sample in samples:
        pose.qpos[:] = chosen["qpos"][sample]
        mujoco.mj_kinematics(model, pose)
        carrier_outline(a, model, pose, target, color)
        q = chosen["com"][sample] - target
        a.plot(q[0], q[2], ".", ms=2.5, color=color, zorder=3)

    for method, trial in cases.items():
        raw = trial["tracking"]
        t = raw["time"]
        keep = t <= display_end
        color = COLORS[method]
        cpos = raw["com"][keep] - target
        tip = raw["disk_relative_tip"][keep]
        a.plot(*cpos[:, [0, 2]].T, color=color)
        a.plot(*tip[:, [0, 2]].T, color=color)
        b.plot(t[keep], raw["com_acc"][keep, 0], color=color, label=method)
        beta = np.rad2deg(raw["beta"][keep])
        c.plot(t[keep], beta, color=color)
        end = np.searchsorted(t, tp + 1e-12, "right")
        peak = int(np.argmax(abs(beta[:end])))
        c.plot(t[peak], beta[peak], "o", color=color, ms=3.1)
        shift = (0, -10) if method == "COM" else (-1, 6)
        c.annotate(f"{abs(beta[peak]):.2f}°", (t[peak], beta[peak]), textcoords="offset points",
                   xytext=shift, ha="center", color=color, fontsize=7)
        event = trial["crossing"]
        angle = np.interp(event["time"], t, np.rad2deg(raw["beta"]))
        c.plot(event["time"], angle, marker="o", mfc="white", mec=color, mew=1, ms=4)
        c.annotate(f"{angle:.2f}°", (event["time"], angle), xytext=(-6, 5 if method == "Hook Tip" else -8),
                   textcoords="offset points", ha="right", fontsize=6.6, color=color)
        local = 1000 * tip[:, [0, 2]]
        inset.plot(*local.T, color=color)
        d.plot(*local.T, color=color)
        crossing = (0, 1000 * event["disk_relative"][2])
        for ax in (d, inset):
            ax.plot(*crossing, marker="o", mfc="white", mec=color, mew=1, ms=3.8, zorder=4)

    reference = cases["Hook Tip"]["reference"]["tip_pos"] - target
    a.plot(*reference[:, [0, 2]].T, ls="--", color=COLORS["Hook Tip"], lw=1.0)
    inset.plot(*(1000 * reference[:, [0, 2]]).T, ls="--", color=COLORS["Hook Tip"], lw=0.9)
    disk_section(a, radius)
    disk_section(inset, 1000 * radius)
    disk_section(d, 1000 * radius)
    inset.set(xlim=(-22, 19), ylim=(-16, 16), xticks=[-20, 0, 15], yticks=[-12, 0, 12])
    inset.tick_params(labelsize=6.0, pad=1.3)
    inset.set_title("Tip detail (mm)", loc="left", fontsize=6.5)
    a.set(xlim=(-0.89, 0.17), ylim=(-0.035, 0.59), xlabel="$x-x_P$ (m)", ylabel="$z-z_P$ (m)")
    a.text(-0.86, 0.51, "CoM", fontsize=7.1, color=GRAY)
    a.text(-0.86, 0.035, "Hook tip", fontsize=7.1, color=GRAY)
    a.legend(handles=[Line2D([], [], color=COLORS["Hook Tip"], ls="--", label="Hook Tip reference")],
             loc="lower left", bbox_to_anchor=(0.0, 0.14), fontsize=6.8)
    title(a, "a", "Spatial trajectories")

    for ax in (b, c):
        ax.axvline(tp, color="0.65", ls=":", lw=0.8)
        ax.set(xlabel="Time (s)", xlim=(0, display_end))
    b.set_ylabel("Forward acceleration (m/s²)")
    c.set(ylabel="Rod inclination (deg)", ylim=(-29, 3.0))
    b.legend(loc="upper left", fontsize=7)
    title(b, "b", "Forward acceleration")
    c.legend(handles=[Line2D([], [], color=GRAY, marker="o", ms=3.7, ls="", mfc="white",
                             label="Plane crossing")], loc="lower left", fontsize=7)
    title(c, "c", "Inertial rod inclination")
    d.set(xlim=(-62, 53), ylim=(-16.5, 16.5), xlabel="Plane-normal position (mm)",
          ylabel="Height relative to center (mm)")
    d.legend(handles=[
        Line2D([], [], color=DISK, lw=1.9, label="Target disk section"),
        Line2D([], [], color=GRAY, marker="o", ms=3.7, ls="", mfc="white", label="Measured crossing"),
    ], loc="upper left", fontsize=7)
    title(d, "d", "Hook-tip motion near target")
    save(fig, output, "figure4_trajectory_planning")
    return samples


class PaperFrames(FrameRenderer):
    """Render the saved poses with a common side-view camera and a close view."""

    def __init__(self, model):
        model.vis.global_.offwidth = 1152
        model.vis.global_.offheight = 720
        super().__init__(model)
        self.viewport = mujoco.MjrRect(0, 0, 1152, 700)
        self.hook = object_id(model, "body", "hook0")
        self.tip = object_id(model, "site", "hook0_tip")
        self.center = object_id(model, "site", "capture_center")
        payload_hook = object_id(model, "body", "hook1")
        model.geom_rgba[model.geom_bodyid == payload_hook] = [0.60, 0.49, 0.24, 1]

    def render(self, qpos, color, close=False):
        self.data.qpos[:] = qpos
        mujoco.mj_forward(self.model, self.data)
        rgb = matplotlib.colors.to_rgb(color)
        self.model.geom_rgba[self.model.geom_bodyid == self.hook] = [*rgb, 1]
        h, p = self.data.site_xpos[[self.tip, self.center]]
        self.camera.lookat[:] = (h + p) / 2
        self.camera.lookat[2] += 0.012 if close else 0.265
        self.camera.azimuth = 117 if close else 99
        self.camera.elevation = -20 if close else -24
        self.camera.distance = 0.25 if close else 1.03
        mujoco.mjv_updateScene(self.model, self.data, self.options, None, self.camera,
                               mujoco.mjtCatBit.mjCAT_ALL, self.scene)
        mujoco.mjr_render(self.viewport, self.scene, self.context)
        pixels = np.empty((self.viewport.height, self.viewport.width, 3), dtype=np.uint8)
        mujoco.mjr_readPixels(pixels, None, self.viewport, self.context)
        return pixels[::-1]


def dynamic_figure(output, cases, tp):
    fig = plt.figure(figsize=(WIDTH, 6.05), layout="constrained")
    grid = fig.add_gridspec(4, 5, height_ratios=(0.85, 0.85, 1.35, 1.35))
    b = fig.add_subplot(grid[2, :2])
    c = fig.add_subplot(grid[2, 2:])
    d = fig.add_subplot(grid[3, :2])
    e = fig.add_subplot(grid[3, 2:])
    frames = []
    renderer = PaperFrames(load_scene())
    frame_folder = output / "frames"
    frame_folder.mkdir(exist_ok=True)
    try:
        for row_number, (method, trial) in enumerate(cases.items()):
            raw = trial["dynamic"]
            t = raw["time"]
            color = COLORS[method]
            slug = "COM" if method == "COM" else "HT"
            force = force_norm(raw)
            first = trial["first_contact_index"]
            lift = int(np.flatnonzero(raw["load_ground_clearance"] >= 0.10)[0])
            carry = int(np.flatnonzero((raw["load_ground_clearance"] >= 0.45) &
                                        (raw["com_vel"][:, 0] > 0))[0])
            detail = int(np.argmax(force))
            stages = (("Approach", int(np.argmin(abs(t - 0.90)))), ("Contact", first),
                      ("Lift", lift), ("Transport", carry), ("Contact detail", detail))
            for col, (stage, index) in enumerate(stages):
                pane = fig.add_subplot(grid[row_number, col])
                rgb = renderer.render(raw["qpos"][index], color, close=col == 4)
                filename = f"{slug}_{stage.lower().replace(' ', '_')}_{t[index]:.4f}s.png"
                plt.imsave(frame_folder / filename, rgb, dpi=DPI)
                pane.imshow(rgb)
                if row_number == 0:
                    name = f"(a)  {stage}" if col == 0 else stage
                    pane.set_title(name, fontsize=8.0, fontweight="bold" if col == 0 else "normal")
                pane.text(0.96, 0.065, f"{t[index]:.4f} s", transform=pane.transAxes,
                          ha="right", fontsize=7.4, color="black",
                          bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 1.1})
                if col == 0:
                    pane.text(0.04, 0.93, method, transform=pane.transAxes, fontsize=7.1, va="top",
                              color=color, fontweight="bold",
                              bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.80, "pad": 1})
                pane.set_axis_off()
                frames.append({"method": method, "stage": stage, "time_s": float(t[index]),
                               "physics_sample": index, "file": f"frames/{filename}"})
            b.plot(t, raw["load_ground_clearance"], color=color)
            c.plot(t, force, color=color)
            c.plot(t[detail], force[detail], "o", color=color, ms=2.9)
            c.annotate(f"{force[detail]:.3f} N", (t[detail], force[detail]),
                       xytext=(5, 5), textcoords="offset points", fontsize=7.2, color=color)
            hinge = np.rad2deg(raw["alpha"])
            d.plot(t, hinge, color=color)
            peak = first + int(np.argmax(abs(hinge[first:])))
            d.plot(t[peak], hinge[peak], "o", color=color, ms=2.8)
            d.annotate(f"{abs(hinge[peak]):.2f}°", (t[peak], hinge[peak]),
                       xytext=(4, 7 if method == "COM" else -9), textcoords="offset points",
                       fontsize=7, color=color)
            e.plot(t, raw["com_vel"][:, 0], color=color, label=method)
            e.plot(t[first], raw["com_vel"][first, 0], marker="o", mfc="white", mec=color, ms=4)
    finally:
        renderer.close()
    for ax, label, heading, ylabel in (
        (b, "b", "Payload height", "Box-bottom height (m)"),
        (c, "c", "Contact force", "Resultant on payload (N)"),
        (d, "d", "Passive joint motion", "Joint angle (deg)"),
        (e, "e", "Forward velocity", "CoM forward velocity (m/s)"),
    ):
        ax.axvline(tp, color="0.66", lw=0.7, ls=":")
        ax.set(xlabel="Time (s)", ylabel=ylabel)
        title(ax, label, heading)
    for ax in (b, d, e):
        ax.set_xlim(0.63, 4.0)
    c.set(xlim=(0.98, 1.47), ylim=(-0.10, 6.18))
    d.set_ylim(-32, 52)
    e.legend(fontsize=7.1, loc="upper right")
    save(fig, output, "figure5_dynamic_grasping")
    return frames


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def comparison_table(source):
    tracking = {r["method"]: r for r in read_csv(source / "tracking_summary.csv")
                if r["distance_m"] == "0.75" and r["terminal_ax_mps2"] == "0.0"}
    dynamic = {(r["method"], r["step_ms"]): r for r in read_csv(source / "dynamic_summary.csv")
               if r["distance_m"] == "0.75" and r["terminal_ax_mps2"] == "0.0"}
    baseline = {m: dynamic[(m, "0.5")] for m in ARCHIVED_METHODS.values()}
    fine = {m: dynamic[(m, "0.25")] for m in ARCHIVED_METHODS.values()}
    items = [
        ("Peak approach forward acceleration", "m/s²", tracking, "peak_actual_forward_acc_mps2", False),
        ("Peak approach rod inclination", "deg", tracking, "peak_actual_rod_deg", False),
        ("Absolute rod inclination at plane crossing", "deg", tracking, "crossing_rod_deg", True),
        ("Plane crossing delay", "ms", tracking, "crossing_minus_tp_ms", False),
        ("Radial crossing error", "mm", tracking, "crossing_radial_mm", False),
        ("Peak contact resultant, 0.5 ms", "N", baseline, "peak_contact_force_N", False),
        ("Peak post-contact joint angle, 0.5 ms", "deg", baseline, "peak_post_hinge_deg", False),
        ("Peak penetration, 0.5 ms", "mm", baseline, "max_penetration_mm", False),
        ("CoM forward speed at contact, 0.5 ms", "m/s", baseline, "actual_com_vx_at_pickup_mps", False),
        ("Hook-tip forward speed at contact, 0.5 ms", "m/s", baseline, "actual_tip_vx_at_pickup_mps", False),
        ("Confirmed lift time, 0.5 ms", "s", baseline, "confirmed_lift_s", False),
        ("Peak contact resultant, 0.25 ms", "N", fine, "peak_contact_force_N", False),
        ("Peak penetration, 0.25 ms", "mm", fine, "max_penetration_mm", False),
    ]
    result = []
    for label, unit, group, field, absolute in items:
        a, b = [float(group[method][field]) for method in ARCHIVED_METHODS.values()]
        if absolute:
            a, b = abs(a), abs(b)
        result.append({"metric": label, "unit": unit, "COM": a, "Hook Tip": b,
                       "HT_relative_to_COM_pct": 100 * (b - a) / a})
    for label, group in (("Pickup and lift, 0.5 ms", baseline), ("Pickup and lift, 0.25 ms", fine)):
        result.append({"metric": label, "unit": "", "COM": group["COM"]["success"],
                       "Hook Tip": group["HT-PVA"]["success"], "HT_relative_to_COM_pct": ""})
    return result


def export_data(output, cases, validation, summaries, pose_indices, frames, regular, source):
    data = dict(validation)
    provenance = {
        "font_family": "Times New Roman", "regular_font_sha256": hashlib.sha256(regular.read_bytes()).hexdigest(),
        "figure_width_mm": 180, "png_dpi": DPI, "source": source.name, "inputs": {},
    }
    for method, trial in cases.items():
        slug = "com" if method == "COM" else "ht"
        provenance["inputs"][method] = {}
        for key, path in trial["file_paths"].items():
            provenance["inputs"][method][key] = {
                "path": str(path.relative_to(source)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        for prefix, keys in (
            ("tracking", ("time", "com", "tip", "beta", "com_acc", "disk_relative_tip", "qpos")),
            ("dynamic", ("time", "load_ground_clearance", "contact_force", "alpha", "com_vel",
                         "tip_vel", "qpos", "hook_contact", "contact_distance")),
            ("fine", ("time", "load_ground_clearance", "contact_force", "alpha", "com_vel",
                      "tip_vel", "qpos", "hook_contact", "contact_distance")),
        ):
            for key in keys:
                data[f"{slug}_{prefix}_{key}"] = trial[prefix][key]
        data[f"{slug}_crossing_time_s"] = trial["crossing"]["time"]
        data[f"{slug}_crossing_disk_relative_m"] = trial["crossing"]["disk_relative"]
        data[f"{slug}_first_contact_index"] = trial["first_contact_index"]
    data["ht_reference_time_s"] = cases["Hook Tip"]["reference"]["time"]
    data["ht_reference_tip_m"] = cases["Hook Tip"]["reference"]["tip_pos"]
    data["ht_outline_sample_indices"] = np.asarray(pose_indices)
    np.savez_compressed(output / "figure_source_data.npz", **data)
    write_csv(output / "approximation_by_distance.csv", summaries)
    write_csv(output / "representative_case_metrics.csv", comparison_table(source))
    write_csv(output / "frame_index.csv", frames)
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--font-dir", type=Path, default=FONT_DIR)
    args = parser.parse_args()
    regular = configure_type(args.font_dir)
    args.output.mkdir(parents=True, exist_ok=True)
    cases = article_data(args.source)
    protocol = json.loads((args.source / "protocol.json").read_text())
    model = load_scene()
    rod = object_id(model, "body", "rod")
    equivalent_mass = float(model.body_subtreemass[rod])
    gravity = -float(model.opt.gravity[2])
    tp = 1.0
    radius = protocol["target_radius"]
    summary, validation = approximation_figure(args.output, args.source, cases, equivalent_mass, gravity, tp)
    poses = planning_figure(args.output, cases, protocol["target_center"], radius, tp)
    frames = dynamic_figure(args.output, cases, tp)
    export_data(args.output, cases, validation, summary, poses, frames, regular, args.source)


if __name__ == "__main__":
    main()
