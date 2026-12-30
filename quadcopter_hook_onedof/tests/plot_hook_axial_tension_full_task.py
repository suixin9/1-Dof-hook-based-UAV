"""Reproduce the 35 g, 1.5 m/s video run and plot signed axial hook load."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from quadcopter_hook_onedof.ctrl.RobustGeomControl import RobustGeomControl
from quadcopter_hook_onedof.tests.render_latest_planner_side_video import _make_reference
from quadcopter_hook_onedof.tests.test_hook_tip_flatness_phase1 import DT


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "results/smooth35g_v150_side_video_20261116"
OUT = ROOT / "results/hook_axial_tension_v150_20261125"


def _axial_contact_load(model, data, hook_id, payload_ids, rod_id):
    """Axial reaction at the hook, positive along the rod toward the drone."""
    hook_to_drone = data.xpos[rod_id] - data.xpos[hook_id]
    hook_to_drone /= np.linalg.norm(hook_to_drone)
    total = np.zeros(3)
    contact_count = 0
    for idx in range(data.ncon):
        contact = data.contact[idx]
        b1 = int(model.geom_bodyid[contact.geom1])
        b2 = int(model.geom_bodyid[contact.geom2])
        if not ((b1 == hook_id and b2 in payload_ids) or
                (b2 == hook_id and b1 in payload_ids)):
            continue
        local = np.zeros(6)
        mujoco.mj_contactForce(model, data, idx, local)
        if local[0] <= 0:
            continue
        # MuJoCo contact-frame force acts on geom2. Its frame vectors are rows.
        force_on_geom2 = np.asarray(contact.frame).reshape(3, 3).T @ local[:3]
        total += -force_on_geom2 if b1 == hook_id else force_on_geom2
        contact_count += 1
    # The payload pushes down on the hook; the rod's tensile reaction on that
    # same hook points upward. This is the contact-based transmitted load
    # estimate, not a direct measurement of force inside the rod.
    return float(-total @ hook_to_drone), contact_count


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    reference, command = _make_reference(1.5)
    model = mujoco.MjModel.from_xml_path(str(SOURCE / "smooth35g_harder_damped.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_step(model, data)
    controller = RobustGeomControl(model, data, drone_type="large_quad")
    base_mass = controller.mass
    pos_ref, vel_ref, acc_ref = (reference[key] for key in ("pos_ref", "vel_ref", "acc_ref"))
    yaw_ref, ctrl_type = reference["yaw_ref"], reference["ctrl_type"]
    q0 = np.roll(Rotation.from_euler("xyz", [0, 0, yaw_ref[0]]).as_quat(), 1)
    data.qpos[0:8] = np.hstack((pos_ref[0], q0, 0.0))
    data.qpos[8:] = np.hstack((
        reference["init_pos_load"][0:2], 0.0,
        np.roll(Rotation.from_euler("xyz", [0, 0, reference["init_yaw_load"]]).as_quat(), 1),
    ))
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    obj = mujoco.mjtObj.mjOBJ_BODY
    hook_id = mujoco.mj_name2id(model, obj, "hook0")
    rod_id = mujoco.mj_name2id(model, obj, "rod")
    payload_ids = {mujoco.mj_name2id(model, obj, name) for name in ("hook1", "load1")}
    dt = float(model.opt.timestep)
    ctrl_steps = int(round(DT / dt))
    total_steps = int((len(pos_ref) - 1) * DT / dt)
    values = np.empty((total_steps + 1, 3))
    values[0] = (0.0, 0.0, 0.0)
    first_contact_s = None
    for step in range(total_steps):
        if step % ctrl_steps == 0:
            i = min(step // ctrl_steps, len(pos_ref) - 1)
            mode = ctrl_type[min(i, len(ctrl_type) - 1)]
            controller.mass = base_mass + (float(mode[-5:]) if "geom_load" in mode else 0.0)
            data.ctrl = controller.compute_pos_control(
                data.qpos[0:3].copy(), data.xquat[mujoco.mj_name2id(model, obj, "drone")].copy(),
                data.qvel[0:3].copy(), data.sensordata[0:3].copy(),
                pos_ref[i], target_vel=vel_ref[i], target_acc=acc_ref[i],
                target_rpy=np.array([0.0, 0.0, yaw_ref[i]]),
            )
        mujoco.mj_step(model, data, 1)
        tension, count = _axial_contact_load(model, data, hook_id, payload_ids, rod_id)
        values[step + 1] = (data.time, tension, count)
        if count and first_contact_s is None:
            first_contact_s = float(data.time)

    expected = json.loads((SOURCE / "video_metadata.json").read_text())
    expected_first = expected["actual_first_positive_hook_contact"]["time_s"]
    if first_contact_s is None or abs(first_contact_s - expected_first) > dt + 1e-9:
        raise RuntimeError(f"First contact differs from video: {first_contact_s} vs {expected_first}")
    if not np.isclose(values[-1, 0], expected["duration_s"], atol=dt + 1e-9):
        raise RuntimeError("Full task duration does not match video")

    with (OUT / "hook_axial_tension_500us.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("Time(s)", "T(N)", "effective_hook_payload_contact_count"))
        writer.writerows(values)

    # Keep the signed raw record above; the requested paper plot omits every
    # negative sample instead of clipping it to zero and inventing zero load.
    nonnegative = values[values[:, 1] >= 0]
    with (OUT / "hook_axial_tension_nonnegative.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("Time(s)", "T(N)", "effective_hook_payload_contact_count"))
        writer.writerows(nonnegative)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, ax = plt.subplots(figsize=(7.2, 3.8), layout="constrained")
    plotted_tension = np.where(values[:, 1] >= 0, values[:, 1], np.nan)
    ax.plot(values[:, 0], plotted_tension, color="#17659b", lw=0.75)
    ax.set(xlabel="Time (s)", ylabel="T (N)",
           xlim=(0, expected["duration_s"]), ylim=(0, None))
    ax.grid(alpha=0.18, lw=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    for extension in ("png", "pdf"):
        fig.savefig(OUT / f"hook_axial_tension_full_task.{extension}",
                    dpi=300, bbox_inches="tight")
    plt.close(fig)

    metadata = {
        "source_video_metadata": str(SOURCE / "video_metadata.json"),
        "source_model": str(SOURCE / "smooth35g_harder_damped.xml"),
        "approach_speed_mps": command.approach_speed,
        "sampling_interval_s": dt,
        "duration_s": float(values[-1, 0]),
        "first_positive_hook_payload_contact_s": first_contact_s,
        "sign_convention": "positive toward drone along rod, opposite the axial component of net payload-on-drone-hook contact force",
        "quantity": "contact-based estimate of axial tensile reaction on the hook, not a direct rod or tip force sensor reading",
        "negative_value_meaning": "opposite axial reaction direction; no-contact samples are zero",
        "paper_plot": "negative samples omitted as gaps; y-axis begins at 0 N",
        "omitted_negative_samples": int(np.count_nonzero(values[:, 1] < 0)),
        "maximum_n": float(values[:, 1].max()),
        "minimum_n": float(values[:, 1].min()),
    }
    (OUT / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
