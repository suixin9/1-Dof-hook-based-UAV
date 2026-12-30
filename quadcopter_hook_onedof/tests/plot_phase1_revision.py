"""Plot saved Phase 1 evidence and render the recorded MuJoCo poses."""
import argparse
import csv
import json
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
import mujoco
import numpy as np
from scipy.spatial import ConvexHull

from quadcopter_hook_onedof.planning.phase1_geometry import LEGACY_SCENE, capsules, load_scene, object_id
from quadcopter_hook_onedof.tests.run_phase1_revision import CONTROL_DT


COLORS = {"COM": "#36566f", "HT-Center": "#ab4829", "HT-Region": "#18766c"}
CANDIDATES = {"center": COLORS["HT-Center"], "lower": "#6a5c9b", "upper": COLORS["HT-Region"]}
CARRIER, LOAD, DISK = "#37779b", "#d28b37", "#287a62"
TOP, SIDE = np.eye(3)[:2], np.eye(3)[[0, 2]]
ISO = np.array([[2, 1, 0], [-1, 2, 4]], dtype=float)
ISO /= np.linalg.norm(ISO, axis=1)[:, None]
ANGLES = np.linspace(0, 2 * np.pi, 45)
CIRCLE = np.column_stack((np.cos(ANGLES), np.sin(ANGLES)))
CORNERS = np.array(list(product((-1, 1), repeat=3)))


def panel(ax, letter, title):
    ax.set_title(f"({letter})  {title}", loc="left", fontweight="semibold")


def save(fig, output, name):
    fig.savefig(output / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(output / f"{name}.png", dpi=420, bbox_inches="tight")
    plt.close(fig)


def load(directory, name):
    with np.load(directory / f"{name}.npz") as stream:
        return dict(stream)


def polygon(ax, points, color, alpha=1.0):
    hull = ConvexHull(points)
    ax.add_patch(Polygon(points[hull.vertices], facecolor=color, edgecolor="none", alpha=alpha))


def draw_scene(ax, model, data, plane, origin, disk=None, units=1):
    def project(points):
        return units * ((points - origin) @ plane.T)

    for body_name, color in (("hook0", CARRIER), ("hook1", LOAD)):
        body = object_id(model, "body", body_name)
        start, end, radii = capsules(model, data, body)
        for a, b, radius in zip(project(start), project(end), radii):
            points = np.vstack((a + units * radius * CIRCLE, b + units * radius * CIRCLE))
            polygon(ax, points, color)
    for i, geom_type in enumerate(model.geom_type):
        center = data.geom_xpos[i]
        frame = data.geom_xmat[i].reshape(3, 3)
        if geom_type == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = model.geom_dataid[i]
            start = model.mesh_vertadr[mesh]
            vertices = model.mesh_vert[start:start + model.mesh_vertnum[mesh]]
            polygon(ax, project(center + vertices @ frame.T), CARRIER, 0.22)
        elif geom_type == mujoco.mjtGeom.mjGEOM_BOX:
            vertices = (CORNERS * model.geom_size[i]) @ frame.T
            polygon(ax, project(center + vertices), LOAD, 0.25)
        elif geom_type == mujoco.mjtGeom.mjGEOM_CYLINDER:
            radius, half_length = model.geom_size[i, :2]
            low = np.column_stack((radius * CIRCLE, np.full(len(CIRCLE), -half_length)))
            high = low.copy()
            high[:, 2] *= -1
            polygon(ax, project(center + np.vstack((low, high)) @ frame.T), CARRIER, 0.75)
    if disk is not None:
        outline = project(np.asarray(disk["center"]) +
                          disk["radius"] * CIRCLE @ np.asarray(disk["basis"]).T)
        ax.fill(*outline.T, facecolor=DISK, alpha=0.12, linewidth=0)
        ax.plot(*outline.T, color=DISK, lw=1.0)
    ax.set_aspect("equal")
    return project


def scene_data(model, position, hinge_deg=0):
    data = mujoco.MjData(model)
    data.qpos[:3] = position
    data.qpos[7] = np.deg2rad(hinge_deg)
    mujoco.mj_forward(model, data)
    return data


def label_point(ax, location, label, offset):
    ax.plot(*location, marker="o", ms=2.4, color="#18212a")
    ax.annotate(label, location, xytext=offset, textcoords="offset points",
                arrowprops={"arrowstyle": "-", "lw": 0.55}, va="center")


def geometry_figures(output, protocol):
    model = load_scene()
    old = mujoco.MjModel.from_xml_path(str(LEGACY_SCENE))
    disk, geometry = protocol["disk"], protocol["geometry"]
    center = np.asarray(disk["center"])
    pose = center + [-0.28, 0, geometry["length"]] - geometry["tip_offset"]
    origin = np.array([center[0], center[1], 0])
    old_state, new_state = scene_data(old, pose), scene_data(model, pose)
    local = mujoco.MjData(model)
    local.qpos[:] = load(output, "geometry")["engagement_qpos"]
    mujoco.mj_forward(model, local)
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 5.5), layout="constrained")
    for ax, letter, title, mdl, state, projection in (
        (axes[0, 0], "a", "Original top view", old, old_state, TOP),
        (axes[0, 1], "b", "Revised top view", model, new_state, TOP),
        (axes[1, 0], "c", "Revised side view", model, new_state, SIDE),
    ):
        p = draw_scene(ax, mdl, state, projection, origin, disk if mdl is model else None)
        ax.set(xlabel="$x-x_P$ (m)", ylabel="$y$ (m)" if projection is TOP else "$z$ (m)",
               xlim=(-0.52, 0.15))
        if projection is TOP:
            ax.set_ylim(-0.20, 0.20)
        else:
            ax.set_ylim(-0.015, 0.77)
            names = ("hook_joint_center", "rod_end", "hook0_tip", "capture_center")
            j, e, h, payload = (p(state.site_xpos[object_id(model, "site", name)]) for name in names)
            label_point(ax, j, "$x_Q=x_J$", (-43, 9))
            label_point(ax, e, "$x_E$", (-26, 1))
            label_point(ax, h, "$x_H$", (-18, -12))
            label_point(ax, payload, "$x_P$", (-4, 17))
            k = j[0] - 0.10
            ax.annotate("", (k, e[1]), (k, j[1]), arrowprops={"arrowstyle": "<->", "lw": 0.7})
            ax.text(k - 0.027, (j[1] + e[1]) / 2, "$L$")
        panel(ax, letter, title)
    ax = axes[1, 1]
    p = draw_scene(ax, model, local, ISO, center, disk, units=1000)
    for name, letter, offset in (
        ("hook0_tip", "$x_H$", (20, -10)), ("capture_center", "$x_P$", (-30, -17)),
    ):
        label_point(ax, p(local.site_xpos[object_id(model, "site", name)]), letter, offset)
    a, b = p(np.vstack((center, center + disk["radius"] * np.asarray(disk["basis"])[:, 0])))
    ax.annotate("", b, a, arrowprops={"arrowstyle": "->", "lw": 0.8, "color": DISK})
    ax.annotate("$r_{cap}$", b, xytext=(18, -3), textcoords="offset points", color=DISK,
                arrowprops={"arrowstyle": "-", "lw": 0.55, "color": DISK})
    ax.set(xlim=(-65, 67), ylim=(-59, 107), xlabel="Projected distance (mm)",
           ylabel="Projected distance (mm)")
    panel(ax, "d", "First supporting contact")
    save(fig, output, "figure1_revised_system_geometry")

    j = object_id(model, "site", "hook_joint_center")
    hook = object_id(model, "body", "hook0")
    lever = new_state.xipos[hook] - new_state.site_xpos[j]
    natural = np.rad2deg(np.arctan2(lever[0], -lever[2]))
    fig, axes = plt.subplots(2, 3, figsize=(7.16, 5.2), layout="constrained")
    views = [
        ("Original side view", old, old_state), ("Revised side view", model, new_state),
        (rf"Natural hang ($\alpha={natural:.2f}^\circ$)", model, scene_data(model, pose, natural)),
    ]
    views += [(rf"$\alpha={angle:+d}^\circ$", model, scene_data(model, pose, angle))
              for angle in (-15, 0, 15)]
    for ax, letter, (title, mdl, state) in zip(axes.flat, "abcdef", views):
        draw_scene(ax, mdl, state, SIDE, origin)
        if letter == "c":
            ax.set(xlim=(-0.336, -0.225), ylim=(0.13, 0.315), xticks=[-0.32, -0.28, -0.24])
        else:
            ax.set(xlim=(-0.51, 0.12), ylim=(-0.015, 0.77))
        ax.set(xlabel="$x-x_P$ (m)", ylabel="$z$ (m)")
        panel(ax, letter, title)
    save(fig, output, "supplement_model_views")


def kinematics_figure(output):
    raw = load(output, "kinematics")
    truth, exact = raw["truth"], raw["analytic"]
    n = np.arange(1, len(truth) + 1)
    fig, axes = plt.subplots(3, 1, figsize=(7.16, 5.4), sharex=True, layout="constrained")
    for value, (coordinate, color) in enumerate(zip("xyz", COLORS.values())):
        axes[0].plot(n, exact[:, 0, value], color=color, label=f"${coordinate}_H$")
        axes[0].plot(n, truth[:, 0, value], ls="none", marker="o", ms=3,
                     mfc="none", mec=color, mew=0.55)
        for derivative in (0, 1):
            axes[derivative + 1].plot(n, 1e15 * (exact[:, derivative, value] -
                                                 truth[:, derivative, value]),
                                      marker=".", ms=2, color=color)
    axes[0].legend(handles=[*axes[0].lines[::2],
                            Line2D([], [], color="black", ls="", marker="o",
                                   mfc="none", ms=3, label="MuJoCo")], ncol=4)
    for ax, letter, title, ylabel in zip(
        axes, "abc", ("Hook-tip position", "Position residual", "Velocity residual"),
        ("Position (m)", r"$\Delta x_H$ ($10^{-15}$ m)", r"$\Delta v_H$ ($10^{-15}$ m/s)"),
    ):
        ax.set_ylabel(ylabel)
        panel(ax, letter, title)
    axes[-1].set(xlabel="Pose and velocity sample", xticks=[1, 5, 10, 15, 20])
    save(fig, output, "figure2_kinematic_model_validation")


def tracking_figure(output, protocol):
    t_p = protocol["approach_time_s"]
    fig = plt.figure(figsize=(7.16, 6.8), layout="constrained")
    grid = fig.add_gridspec(3, 2, height_ratios=[1.4, 1, 1])
    ax = fig.add_subplot(grid[0, :])
    axes = [fig.add_subplot(grid[row, col]) for row, col in product((1, 2), (0, 1))]
    target = protocol["disk"]["center"]
    inset = ax.inset_axes([0.51, 0.32, 0.31, 0.41])
    for method in ("COM", "HT-Center"):
        color = COLORS[method]
        sim = load(output, f"B_{method}_1ms")
        ref = load(output, f"reference_{method}")
        mask = sim["time"] <= t_p + 1e-10
        t = sim["time"][mask]
        rt = CONTROL_DT * np.arange(len(ref["com_pos"]))
        for key, ref_key, physical, error_ax in (
            ("com", "com_pos", "CoM", axes[0]), ("tip", "tip_pos", "tip", axes[1])
        ):
            actual = sim[key][mask]
            ax.plot(actual[:, 0], actual[:, 2], color=color, label=f"{method} {physical}")
            if key == "tip":
                inset.plot(actual[:, 0], actual[:, 2], color=color)
            if ref_key in ref:
                p = ref[ref_key][:round(t_p / CONTROL_DT) + 1]
                ax.plot(p[:, 0], p[:, 2], "--", color=color)
                if key == "tip":
                    inset.plot(p[:, 0], p[:, 2], "--", color=color)
                desired = np.column_stack([np.interp(t, rt[:len(p)], c) for c in p.T])
                error_ax.plot(t, 1000 * np.linalg.norm(actual - desired, axis=1), color=color)
        axes[2].plot(t, np.rad2deg(sim["beta"][mask]), color=color)
        axes[3].plot(t, 1000 * sim["tension"][mask], color=color)
        if "beta" in ref:
            axes[2].plot(ref["time"], np.rad2deg(ref["beta"]), "--", color=color)
            axes[3].plot(ref["time"], 1000 * ref["tension"], "--", color=color)
    radius = protocol["disk"]["radius"]
    for view in (ax, inset):
        view.plot([target[0], target[0]], [target[2] - radius, target[2] + radius],
                  color=DISK, lw=2.2, alpha=0.5)
    inset.set(xlim=(0.955, 1.025), ylim=(target[2] - 0.02, target[2] + 0.022),
              xticks=[0.96, 1.0, 1.02], yticks=[0.16, 0.18])
    inset.tick_params(labelsize=6)
    ax.indicate_inset_zoom(inset, edgecolor="#7d8489", linewidth=0.6)
    ax.set(xlabel="$x$ (m)", ylabel="$z$ (m)")
    ax.legend(handles=[*ax.get_legend_handles_labels()[0],
                       Line2D([], [], color="black", ls="--", label="Reference")],
              loc="upper left", ncol=3, fontsize=6.5)
    panel(ax, "a", "Planar approach with pickup contacts disabled")
    for small, letter, title, ylabel in zip(
        axes, "bcde", ("CoM position error", "Hook-tip position error", "Rod inclination",
                       "Pre-contact axial force"),
        ("Error (mm)", "Error (mm)", r"$\beta$ (deg)", "Tension (mN)"),
    ):
        small.set(xlabel="Time (s)", ylabel=ylabel, xlim=(0, t_p))
        panel(small, letter, title)
    save(fig, output, "figure3_hook_tip_and_com_reconstruction")


def candidates_figure(output, protocol):
    disk = protocol["disk"]
    center = np.asarray(disk["center"])
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 5.0), layout="constrained")
    chosen = protocol["selected_candidate"]
    outline = 1000 * disk["radius"] * CIRCLE
    axes[0, 0].fill(*outline.T, color=DISK, alpha=0.10)
    axes[0, 0].plot(*outline.T, color=DISK)
    axes[0, 0].axvline(0, color="0.68", ls=":", lw=0.9)
    for index, (candidate, color) in enumerate(CANDIDATES.items()):
        path = output / f"candidate_{candidate}.npz"
        if not path.exists():
            continue
        data = load(output, path.stem)
        endpoint = data["tip_pos"][-1] - center
        axes[0, 0].plot(*(1000 * endpoint[1:]), marker="*" if candidate == chosen else "o",
                        ms=9 if candidate == chosen else 4, color=color)
        axes[0, 0].annotate(candidate, 1000 * endpoint[1:], xytext=(6, -2),
                            textcoords="offset points", color=color)
        for ax, key in zip((axes[0, 1], axes[1, 0]), ("tip_pos", "com_pos")):
            p = data[key]
            ax.plot(p[:, 0], p[:, 2], color=color, ls="-" if candidate == chosen else "--")
            ax.plot(p[-1, 0], p[-1, 2], marker="o", ms=3, color=color)
        value = float(data["score"])
        bar = axes[1, 1].bar(index, value, color=color, alpha=1 if candidate == chosen else 0.66)
        axes[1, 1].bar_label(bar, labels=[f"{value:.4f}"], fontsize=7, padding=2)
    axes[0, 0].set(xlabel="$y-y_P$ (mm)", ylabel="$z-z_P$ (mm)", aspect="equal")
    for ax in (axes[0, 1], axes[1, 0]):
        ax.set(xlabel="$x$ (m)", ylabel="$z$ (m)")
    axes[1, 1].set(ylabel=r"$\int \|a_Q\|^2\,dt$ (m$^2$/s$^3$)",
                   xticks=list(range(3)), xticklabels=list(CANDIDATES))
    axes[1, 1].set_ylim(0, axes[1, 1].get_ylim()[1] * 1.12)
    for ax, letter, title in zip(axes.flat, "abcd", ("Disk and planar slice", "Hook-tip references",
                                                   "CoM references", f"Cost (selected: {chosen})")):
        panel(ax, letter, title)
    save(fig, output, "figure4_target_region_planning")


class FrameRenderer:
    def __init__(self, model):
        self.model = model
        self.data = mujoco.MjData(model)
        self.gl = mujoco.GLContext(640, 480)
        self.gl.make_current()
        self.context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_100)
        self.scene = mujoco.MjvScene(model, 200)
        self.camera = mujoco.MjvCamera()
        self.options = mujoco.MjvOption()
        self.viewport = mujoco.MjrRect(0, 0, 600, 310)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self.context)
        floor = np.flatnonzero(model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE)
        model.geom_matid[floor] = -1
        model.geom_rgba[floor] = [0.75, 0.79, 0.83, 1]
        for name, color in (("hook0", [0.20, 0.53, 0.73, 1]),
                            ("hook1", [0.90, 0.56, 0.16, 1]),
                            ("load1", [0.83, 0.57, 0.28, 1])):
            body = object_id(model, "body", name)
            model.geom_rgba[model.geom_bodyid == body] = color

    def frame(self, qpos):
        self.data.qpos[:] = qpos
        mujoco.mj_forward(self.model, self.data)
        h = object_id(self.model, "site", "hook0_tip")
        p = object_id(self.model, "site", "capture_center")
        self.camera.lookat[:] = 0.5 * (self.data.site_xpos[h] + self.data.site_xpos[p])
        self.camera.lookat[2] += 0.24
        self.camera.azimuth = 112
        self.camera.elevation = -24
        self.camera.distance = 1.05
        mujoco.mjv_updateScene(self.model, self.data, self.options, None, self.camera,
                               mujoco.mjtCatBit.mjCAT_ALL, self.scene)
        mujoco.mjr_render(self.viewport, self.scene, self.context)
        pixels = np.empty((self.viewport.height, self.viewport.width, 3), dtype=np.uint8)
        mujoco.mjr_readPixels(pixels, None, self.viewport, self.context)
        return pixels[::-1]

    def close(self):
        self.context.free()
        self.gl.free()


def dynamics_figure(output, protocol):
    fig = plt.figure(figsize=(7.16, 7.8), layout="constrained")
    grid = fig.add_gridspec(5, 6, height_ratios=[1, 1, 1, 1.3, 1.3])
    axes = [fig.add_subplot(grid[i, j:j + 3]) for i in (3, 4) for j in (0, 3)]
    with (output / "summary.csv").open() as stream:
        rows = [row for row in csv.DictReader(stream) if row["test"] == "C"]
    signals = {"com_vel": lambda x: x[:, 0], "load_com": lambda x: x[:, 2],
               "alpha": np.rad2deg, "contact_force": lambda x: np.linalg.norm(x, axis=1)}
    frames_path = output / "frames"
    frames_path.mkdir(exist_ok=True)
    renderer = FrameRenderer(load_scene())
    try:
        for index, row in enumerate(rows):
            method, step = row["method"], row["step_ms"]
            nominal = step == "1.0"
            sim = load(output, f"C_{method}_{'1' if nominal else step}ms")
            t = sim["time"]
            for ax, (key, convert) in zip(axes, signals.items()):
                label = method if nominal else f"{method} ({step} ms)"
                ax.plot(t, convert(sim[key]), color=COLORS[method],
                        ls="-" if nominal else "--", label=label)
            if not nominal:
                continue
            contact = float(row["first_hook_hook_contact_s"] or protocol["approach_time_s"])
            capture = "First hook contact" if row["first_hook_hook_contact_s"] else "At $t_p$"
            lift_time = protocol["approach_time_s"] + 1.5
            frames = [(max(0, contact - 0.13), "Approach"), (contact, capture),
                      (lift_time, "Lift" if row["success"] == "True" else "Lift command")]
            for col, (time, event) in enumerate(frames):
                ax = fig.add_subplot(grid[index, 2 * col:2 * col + 2])
                i = int(np.argmin(abs(t - time)))
                rgb = renderer.frame(sim["qpos"][i])
                plt.imsave(frames_path / f"{method}_{col + 1}_{t[i]:.3f}s.png", rgb)
                ax.imshow(rgb)
                heading = "(a)  " if index == 0 and col == 0 else ""
                prefix = f"{method} · " if col == 0 else ""
                ax.set_title(f"{heading}{prefix}{event} · {t[i]:.3f} s", fontsize=7)
                ax.set_axis_off()
    finally:
        renderer.close()
    for ax, letter, title, ylabel in zip(
        axes, "bcde", ("Forward velocity", "Payload height", "Hinge angle", "Payload contact force"),
        ("$v_{Q,x}$ (m/s)", "$z_{P,CoM}$ (m)", r"$\alpha$ (deg)", "Resultant norm (N)"),
    ):
        ax.axvline(protocol["approach_time_s"], color="0.60", ls=":", lw=0.8)
        ax.set(xlabel="Time (s)", ylabel=ylabel)
        panel(ax, letter, title)
    axes[1].legend(loc="upper left", ncol=2, fontsize=6.3)
    save(fig, output, "figure5_preliminary_dynamic_pickup")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    protocol = json.loads((output / "protocol.json").read_text())
    plt.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8,
        "axes.titlesize": 8.5, "axes.labelsize": 8, "axes.linewidth": 0.65,
        "lines.linewidth": 1.2, "legend.frameon": False, "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    geometry_figures(output, protocol)
    kinematics_figure(output)
    tracking_figure(output, protocol)
    candidates_figure(output, protocol)
    dynamics_figure(output, protocol)


if __name__ == "__main__":
    main()
