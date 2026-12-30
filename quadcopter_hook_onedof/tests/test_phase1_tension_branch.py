import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from quadcopter_hook_onedof.planning.hook_tip_flatness import (
    construct_cable_equivalent_hook_tip_reference,
)


DT = 0.01
SIMULATION_STEP = 0.001
LOAD_MASS = 0.1
DRONE_MASS = 0.605
GRAVITY = 9.81
BASELINE_HOOK_SPEED = 1.5
CRUISE_SPEED = 2.0
BASELINE_APPROACH_DISTANCE = 2.0
HOOK_HEIGHT_MARGIN = -0.03
HOOK_Y_OFFSET = -0.03
LIFT_HEIGHT = 1.0
CRUISE_EXTRA_S = 5.69
PHASE1_FIXED_X_OFFSET = -0.04
PHASE1_CAPTURE_Z_OFFSET = 0.0
TERMINAL_MODE = "position_velocity_acceleration"

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


def _asset_path(name):
    return os.path.join(os.path.dirname(__file__), "..", "assets", name)


def _quat_wxyz_from_yaw(yaw):
    half_yaw = 0.5 * float(yaw)
    return np.array([np.cos(half_yaw), 0.0, 0.0, np.sin(half_yaw)])


def _rotmat_from_quat_wxyz(quat):
    quat = np.asarray(quat, dtype=float)
    quat = quat / max(np.linalg.norm(quat), 1e-12)
    w, x, y, z = quat
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ])


def _veemap(mat):
    return np.array([mat[2, 1], mat[0, 2], mat[1, 0]])


def _my_cross(r3):
    return np.array([0.0, r3[2], -r3[1]])


def _my_cross_2(a, b):
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0], -a[1] * b[0]])


class _NumpyGeomControl:
    """Numpy-only copy of the large-quad geometric position controller."""

    def __init__(self, model):
        self.model = model
        self.mass = DRONE_MASS
        self.k_r = 6.0
        self.k_v = 3.0
        self.k_R = 1.7
        self.k_w = 0.2
        self.inertia = np.diag([1.5e-3, 1.45e-3, 2.66e-3])

    def compute_pos_control(self,
                            cur_pos,
                            cur_quat,
                            cur_vel,
                            cur_ang_vel,
                            target_pos,
                            target_vel,
                            target_acc,
                            target_yaw):
        pos_e = cur_pos - target_pos
        vel_e = cur_vel - target_vel

        A = (
            -self.k_r * pos_e
            - self.k_v * vel_e
            + self.mass * GRAVITY * np.array([0.0, 0.0, 1.0])
            + self.mass * target_acc
        )
        r3 = A / max(np.linalg.norm(A), 1e-12)
        if abs(target_yaw) < 1e-3:
            cross_temp = _my_cross(r3)
            r2 = cross_temp / max(np.linalg.norm(cross_temp), 1e-12)
            r1 = _my_cross_2(r2, r3)
        else:
            cross_temp = np.cross(r3, np.array([np.cos(target_yaw), np.sin(target_yaw), 0.0]))
            r2 = cross_temp / max(np.linalg.norm(cross_temp), 1e-12)
            r1 = np.cross(r2, r3)
        target_rotation = np.array([r1, r2, r3]).T

        cur_rotation = _rotmat_from_quat_wxyz(cur_quat)
        rot_e = 0.5 * _veemap(target_rotation.T @ cur_rotation - cur_rotation.T @ target_rotation)
        if np.isnan(np.sum(rot_e)):
            rot_e = np.zeros(3)
        ang_vel_e = cur_ang_vel
        target_torques = (
            -self.k_R * rot_e
            - self.k_w * ang_vel_e
            + np.cross(cur_ang_vel, self.inertia @ cur_ang_vel)
        )
        thrust = float(np.dot(A, cur_rotation @ np.array([0.0, 0.0, 1.0])))

        ctrl = np.zeros(4)
        ctrl[0] = np.clip(thrust, 0.0, self.model.actuator_ctrlrange[0, 1])
        ctrl[1:4] = target_torques
        return ctrl


def _contact_flags(model, data, hook_body_id, payload_body_ids):
    hook_contact = False
    hook_payload_contact = False
    hook_ground_contact = False
    for contact_idx in range(data.ncon):
        contact = data.contact[contact_idx]
        body1 = int(model.geom_bodyid[int(contact.geom1)])
        body2 = int(model.geom_bodyid[int(contact.geom2)])
        if body1 != hook_body_id and body2 != hook_body_id:
            continue
        hook_contact = True
        other = body2 if body1 == hook_body_id else body1
        if other in payload_body_ids:
            hook_payload_contact = True
        if other == 0:
            hook_ground_contact = True
    return hook_contact, hook_payload_contact, hook_ground_contact


def _subtree_mass(model, root_body_id):
    total_mass = 0.0
    for body_id in range(model.nbody):
        current = body_id
        while current != 0:
            if current == root_body_id:
                total_mass += float(model.body_mass[body_id])
                break
            current = int(model.body_parentid[current])
    return total_mass


def _build_hook_tip_flatness_reference():
    init_pos_load = np.array([0.0, 0.0, 0.64])
    init_yaw_load = 0.0
    pos_ref, vel_ref, acc_ref, yaw_ref, ctrl_type, durations, debug = (
        construct_cable_equivalent_hook_tip_reference(
            init_pos_load=init_pos_load,
            load_yaw=init_yaw_load,
            load_mass=LOAD_MASS,
            target_speed=BASELINE_HOOK_SPEED,
            cruise_speed=CRUISE_SPEED,
            dt=DT,
            approach_distance=BASELINE_APPROACH_DISTANCE,
            capture_x_offset=PHASE1_FIXED_X_OFFSET,
            capture_y_offset=HOOK_Y_OFFSET,
            capture_z_offset=PHASE1_CAPTURE_Z_OFFSET,
            hook_height_margin=HOOK_HEIGHT_MARGIN,
            capture_acceleration=np.zeros(3),
            lift_height=LIFT_HEIGHT,
            cruise_extra_s=CRUISE_EXTRA_S,
            terminal_mode=TERMINAL_MODE,
            travel_axis="x",
        )
    )
    return {
        "label": "hook-tip flatness tension-branch validation",
        "pos_ref": pos_ref,
        "vel_ref": vel_ref,
        "acc_ref": acc_ref,
        "yaw_ref": yaw_ref,
        "ctrl_type": ctrl_type,
        "durations": durations,
        "debug": debug,
        "init_pos_load": init_pos_load,
        "init_yaw_load": init_yaw_load,
    }


def _run_rigid_hook_simulation(reference):
    model = mujoco.MjModel.from_xml_path(_asset_path("hook_scenario.xml"))
    data = mujoco.MjData(model)
    model.body_mass[4] = LOAD_MASS

    controller = _NumpyGeomControl(model)
    pos_ref = reference["pos_ref"]
    vel_ref = reference["vel_ref"]
    acc_ref = reference["acc_ref"]
    yaw_ref = reference["yaw_ref"]
    ctrl_type = reference["ctrl_type"]

    drone_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "drone")
    rod_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "rod")
    hook_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hook0")
    load_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "load1")
    payload_hook_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hook1")
    rod_end_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "rod_end")
    payload_body_ids = {body_id for body_id in (load_body_id, payload_hook_body_id) if body_id >= 0}
    hook_subtree_mass = _subtree_mass(model, rod_body_id)

    data.qpos[0:8] = np.hstack((pos_ref[0], _quat_wxyz_from_yaw(yaw_ref[0]), 0.0))
    data.qpos[8:] = np.hstack((
        reference["init_pos_load"][0:2],
        0.0,
        _quat_wxyz_from_yaw(reference["init_yaw_load"]),
    ))
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    hook_idx = next((idx for idx, mode in enumerate(ctrl_type) if "geom_load" in mode), len(ctrl_type) - 1)
    hook_time = hook_idx * DT
    run_until_idx = min(len(pos_ref), hook_idx + int(0.80 / DT))
    steps_per_ctrl = int(DT / SIMULATION_STEP)

    t_hist = []
    axial_force_hist = []
    axial_specific_hist = []
    alpha_hist = []
    hook_contact_hist = []
    hook_payload_contact_hist = []
    hook_ground_contact_hist = []
    hook_tip_pos_hist = []
    first_payload_contact_time = np.nan

    for idx in range(run_until_idx):
        cur_pos = data.qpos[0:3].copy()
        cur_quat = data.xquat[drone_body_id].copy()
        cur_vel = data.qvel[0:3].copy()
        cur_ang_vel = data.sensordata[0:3].copy()

        ctrl_mode = ctrl_type[min(idx, len(ctrl_type) - 1)]
        payload_mass = float(ctrl_mode[-5:]) if "geom_load" in ctrl_mode else 0.0
        controller.mass = DRONE_MASS + payload_mass
        data.ctrl[:] = controller.compute_pos_control(
            cur_pos,
            cur_quat,
            cur_vel,
            cur_ang_vel,
            pos_ref[idx],
            vel_ref[idx],
            acc_ref[idx],
            yaw_ref[idx],
        )

        for _ in range(steps_per_ctrl):
            mujoco.mj_step(model, data, 1)
            _, hook_payload_contact, _ = _contact_flags(model, data, hook_body_id, payload_body_ids)
            if hook_payload_contact and not np.isfinite(first_payload_contact_time):
                first_payload_contact_time = float(data.time)

        mujoco.mj_rnePostConstraint(model, data)
        rod_axis_down = data.site_xpos[rod_end_site_id] - data.xpos[drone_body_id]
        rod_axis_down = rod_axis_down / max(np.linalg.norm(rod_axis_down), 1e-12)
        tensile_direction = -rod_axis_down
        axial_force = float(np.dot(data.cfrc_int[rod_body_id, 3:], tensile_direction))
        hook_contact, hook_payload_contact, hook_ground_contact = _contact_flags(
            model,
            data,
            hook_body_id,
            payload_body_ids,
        )

        t_hist.append(float(data.time))
        axial_force_hist.append(axial_force)
        axial_specific_hist.append(axial_force / max(hook_subtree_mass, 1e-12))
        alpha_hist.append(float(data.qpos[7]))
        hook_contact_hist.append(bool(hook_contact))
        hook_payload_contact_hist.append(bool(hook_payload_contact))
        hook_ground_contact_hist.append(bool(hook_ground_contact))
        hook_tip_pos_hist.append(data.site_xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "hook0_tip")].copy())

    return {
        "t": np.asarray(t_hist),
        "axial_force": np.asarray(axial_force_hist),
        "axial_specific_force": np.asarray(axial_specific_hist),
        "alpha": np.asarray(alpha_hist),
        "hook_contact": np.asarray(hook_contact_hist, dtype=bool),
        "hook_payload_contact": np.asarray(hook_payload_contact_hist, dtype=bool),
        "hook_ground_contact": np.asarray(hook_ground_contact_hist, dtype=bool),
        "hook_tip_pos": np.asarray(hook_tip_pos_hist),
        "hook_time": float(hook_time),
        "first_payload_contact_time": float(first_payload_contact_time),
        "hook_subtree_mass": float(hook_subtree_mass),
    }


def _free_hook_mask(sim):
    pre_end = sim["hook_time"]
    if np.isfinite(sim["first_payload_contact_time"]):
        pre_end = min(pre_end, sim["first_payload_contact_time"])
    return (sim["t"] <= pre_end) & (~sim["hook_contact"])


def _metrics(reference, sim):
    hook_idx = next(
        (idx for idx, mode in enumerate(reference["ctrl_type"]) if "geom_load" in mode),
        len(reference["ctrl_type"]) - 1,
    )
    hook_time = hook_idx * DT
    plan_t = np.arange(len(reference["debug"]["tension_ref"])) * DT
    plan_mask = plan_t <= hook_time
    free_mask = _free_hook_mask(sim)

    metrics = {
        "hook_time": float(hook_time),
        "planning_tension_min": float(np.min(reference["debug"]["tension_ref"][plan_mask])),
        "planning_tension_max": float(np.max(reference["debug"]["tension_ref"][plan_mask])),
        "planning_specific_tension_min": float(np.min(reference["debug"]["specific_tension_ref"][plan_mask])),
        "planning_specific_tension_max": float(np.max(reference["debug"]["specific_tension_ref"][plan_mask])),
        "first_payload_contact_time": float(sim["first_payload_contact_time"]),
        "hook_subtree_mass": float(sim["hook_subtree_mass"]),
    }
    if np.any(free_mask):
        metrics.update({
            "rigid_free_start_time": float(np.min(sim["t"][free_mask])),
            "rigid_free_end_time": float(np.max(sim["t"][free_mask])),
            "rigid_axial_force_min": float(np.min(sim["axial_force"][free_mask])),
            "rigid_axial_force_max": float(np.max(sim["axial_force"][free_mask])),
            "rigid_specific_force_min": float(np.min(sim["axial_specific_force"][free_mask])),
            "rigid_specific_force_max": float(np.max(sim["axial_specific_force"][free_mask])),
        })
    else:
        metrics.update({
            "rigid_free_start_time": np.nan,
            "rigid_free_end_time": np.nan,
            "rigid_axial_force_min": np.nan,
            "rigid_axial_force_max": np.nan,
            "rigid_specific_force_min": np.nan,
            "rigid_specific_force_max": np.nan,
        })
    return metrics


def _plot(reference, sim, metrics):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    plan_t = np.arange(len(reference["debug"]["tension_ref"])) * DT
    plan_mask = plan_t <= metrics["hook_time"]
    free_mask = _free_hook_mask(sim)

    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    axes[0].plot(plan_t[plan_mask], reference["debug"]["tension_ref"][plan_mask], color="tab:blue")
    axes[0].axhline(0.0, color="k", linewidth=0.8, alpha=0.35)
    axes[0].axhline(
        metrics["planning_tension_min"],
        color="tab:blue",
        linestyle="--",
        linewidth=1.0,
        alpha=0.75,
        label=r"$T_{\min}=%.4f$ N" % metrics["planning_tension_min"],
    )
    axes[0].set_ylabel(r"$T_{plan}$ (N)")
    axes[0].legend(fontsize=9)

    axes[1].plot(
        plan_t[plan_mask],
        reference["debug"]["specific_tension_ref"][plan_mask],
        color="tab:blue",
        label=r"$T_{plan}/m_L$",
    )
    if np.any(free_mask):
        axes[1].plot(
            sim["t"][free_mask],
            sim["axial_specific_force"][free_mask],
            color="tab:green",
            linewidth=1.0,
            label=r"$F_{axial}/m_{hook}$ (rigid-hook)",
        )
    axes[1].axhline(0.0, color="k", linewidth=0.8, alpha=0.35)
    axes[1].set_ylabel("specific force (N/kg)")
    axes[1].legend(fontsize=9)

    if np.any(free_mask):
        axes[2].plot(
            sim["t"][free_mask],
            1e3 * sim["axial_force"][free_mask],
            color="tab:green",
            linewidth=1.4,
            label="hook-contact-free pre-impact",
        )
        axes[2].axhline(
            1e3 * metrics["rigid_axial_force_min"],
            color="tab:green",
            linestyle="--",
            linewidth=1.0,
            alpha=0.75,
            label=r"$F_{axial,min}=%.2f$ mN" % (1e3 * metrics["rigid_axial_force_min"]),
        )
        y_top = 1e3 * metrics["rigid_axial_force_max"] * 1.12
        axes[2].set_ylim(0.0, max(y_top, 1.0))
    axes[2].axhline(0.0, color="k", linewidth=0.8, alpha=0.35)
    axes[2].set_ylabel(r"$F_{axial}$ (mN)")
    axes[2].set_xlabel("time (s)")
    axes[2].legend(fontsize=9)

    for ax in axes:
        ax.axvline(metrics["hook_time"], color="k", linestyle=":", linewidth=0.9, alpha=0.55)
        if np.isfinite(metrics["first_payload_contact_time"]):
            ax.axvline(metrics["first_payload_contact_time"], color="tab:red", linestyle="--", linewidth=0.9, alpha=0.55)
        ax.grid(True, alpha=0.35)

    fig.suptitle("Phase 1 tension-branch validation before hook-payload contact")
    fig.tight_layout()
    path = os.path.join(RESULTS_DIR, "phase1_tension_branch_validation.png")
    fig.savefig(path, dpi=180)
    print(f"Saved tension-branch validation plot to: {path}")
    return path


def run_tension_branch_experiment():
    reference = _build_hook_tip_flatness_reference()
    sim = _run_rigid_hook_simulation(reference)
    metrics = _metrics(reference, sim)
    plot_path = _plot(reference, sim, metrics)

    os.makedirs(DATA_DIR, exist_ok=True)
    data_path = os.path.join(DATA_DIR, "simu_phase1_tension_branch_validation.pickle")
    with open(data_path, "wb") as f:
        pickle.dump(
            {
                "reference": reference,
                "simulation": sim,
                "metrics": metrics,
                "plot_path": plot_path,
            },
            f,
        )

    print("\n=== Phase 1 tension-branch validation ===")
    print(f"planning interval: [0.000, {metrics['hook_time']:.3f}] s")
    print(
        "planned T_min = {:.6f} N, planned (T/m)_min = {:.6f} N/kg".format(
            metrics["planning_tension_min"],
            metrics["planning_specific_tension_min"],
        )
    )
    print(
        "rigid-hook free interval: [{:.3f}, {:.3f}] s".format(
            metrics["rigid_free_start_time"],
            metrics["rigid_free_end_time"],
        )
    )
    print(
        "rigid F_axial_min = {:.6f} N, rigid (F_axial/m_hook)_min = {:.6f} N/kg".format(
            metrics["rigid_axial_force_min"],
            metrics["rigid_specific_force_min"],
        )
    )
    print(f"first hook-payload contact time: {metrics['first_payload_contact_time']:.4f} s")
    print(f"Saved tension-branch validation data to: {data_path}")
    plt.close("all")
    return {
        "reference": reference,
        "simulation": sim,
        "metrics": metrics,
        "plot_path": plot_path,
        "data_path": data_path,
    }


def main():
    run_tension_branch_experiment()


if __name__ == "__main__":
    main()
