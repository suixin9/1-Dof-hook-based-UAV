"""Audit Phase 1 HT-Region contacts with MuJoCo 2.1.5."""
import argparse
import csv
import hashlib
import json
from itertools import product
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from quadcopter_hook_onedof.ctrl.RobustGeomControl import RobustGeomControl
from quadcopter_hook_onedof.planning.phase1_geometry import (
    ASSETS, REVISED_SCENE, HookGeometry, TargetDisk, capsules, load_scene, object_id,
)
from quadcopter_hook_onedof.tests.run_phase1_revision import (
    APPROACH_TIME, CONTACT_RATIO, CONTROL_DT, TASK_TIME, set_state,
)


HERE = Path(__file__).resolve().parent
CONFIG = HERE / "config/phase21_contact.json"
PHASE1 = HERE / "results/phase1_revised_20261206"
FOCUS = ((2, 5), (2, 6))


def read_npz(path):
    with np.load(path) as source:
        return dict(source)


def scalar_list(values):
    return " ".join(map(str, values))


def name(model, kind, index):
    return mujoco.mj_id2name(model, getattr(mujoco.mjtObj, f"mjOBJ_{kind}"), index)


def pair_model(timestep, original, baseline, tau=None, fixture=None):
    if tau is None and fixture is None:
        return load_scene(timestep=timestep)
    xml = ET.parse(REVISED_SCENE).getroot()
    if fixture is not None:
        drone = xml.find(".//body[@name='drone']")
        drone.remove(drone.find("./joint[@name='drone_free']"))
        drone.set("pos", scalar_list(fixture[:3]))
        drone.set("quat", scalar_list(fixture[3:7]))
    if tau is not None:
        contact = ET.SubElement(xml, "contact")
        names = [[geom.get("name") for geom in xml.find(f".//body[@name='{body}']").findall("geom")]
                 for body in ("hook0", "hook1")]
        ids = [object_id(original, "geom", key) for group in names for key in group]
        for field in ("geom_solref", "geom_solimp", "geom_friction", "geom_margin",
                      "geom_gap", "geom_condim", "geom_priority"):
            vals = getattr(original, field)[ids]
            np.testing.assert_array_equal(vals, np.broadcast_to(vals[0], vals.shape))
        for first, second in product(*names):
            ET.SubElement(
                contact, "pair", geom1=first, geom2=second,
                solref=scalar_list([tau, baseline["solref"][1]]),
                solimp=scalar_list(baseline["solimp"]), friction=scalar_list(baseline["friction"]),
                condim=str(baseline["condim"]), gap=str(baseline["gap"]),
                margin=str(baseline["margin"]),
            )
    assets = {p.name: p.read_bytes() for p in ASSETS.glob("*.stl")}
    tested = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"), assets)
    tested.opt.timestep = timestep
    for field in ("body_mass", "body_inertia", "geom_size", "geom_pos", "geom_quat",
                  "geom_solref", "geom_solimp", "geom_friction", "geom_margin", "geom_gap",
                  "geom_condim", "geom_contype", "geom_conaffinity"):
        np.testing.assert_array_equal(getattr(tested, field), getattr(original, field))
    return tested


def compiled_parameters(model, contact):
    g1, g2 = contact.geom1, contact.geom2
    for pair in range(model.npair):
        if {model.pair_geom1[pair], model.pair_geom2[pair]} == {g1, g2}:
            margin, gap = model.pair_margin[pair], model.pair_gap[pair]
            break
    else:
        margin = max(model.geom_margin[g1], model.geom_margin[g2])
        gap = max(model.geom_gap[g1], model.geom_gap[g2])
    np.testing.assert_allclose(contact.includemargin, margin - gap, atol=1e-12, rtol=0)
    return {
        "solref": contact.solref.tolist(), "solimp": contact.solimp.tolist(),
        "friction": contact.friction.tolist(), "condim": int(contact.dim),
        "margin": float(margin), "gap": float(gap), "includemargin": float(contact.includemargin),
    }


def options(model):
    opt = model.opt
    return {
        "solver": mujoco.mjtSolver(opt.solver).name, "iterations": int(opt.iterations),
        "integrator": mujoco.mjtIntegrator(opt.integrator).name, "tolerance": opt.tolerance,
        "cone": mujoco.mjtCone(opt.cone).name,
        "refsafe": not (opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_REFSAFE)),
        "disableflags": int(opt.disableflags), "enableflags": int(opt.enableflags),
    }


def closest_axes(drone, payload):
    """Closest points on each finite axis pair, and signed skew-axis separation."""
    a, b, r = drone
    c, d, s = payload
    a, b = a[:, None, :], b[:, None, :]
    c, d = c[None, :, :], d[None, :, :]
    u, v, w = b - a, d - c, a - c
    uu, vv = np.sum(u * u, axis=-1), np.sum(v * v, axis=-1)
    uv = np.sum(u * v, axis=-1)
    uw, vw = np.sum(u * w, axis=-1), np.sum(v * w, axis=-1)
    zero, one = np.zeros_like(uv), np.ones_like(uv)
    determinant = uu * vv - uv ** 2
    skew = determinant > 1e-10 * uu * vv
    safe = np.where(skew, determinant, 1)
    p = (uv * vw - vv * uw) / safe
    q = (uu * vw - uv * uw) / safe
    interior = skew & (0 < p) & (p < 1) & (0 < q) & (q < 1)
    p = np.stack((zero, one, np.clip(-uw / uu, 0, 1), np.clip((uv - uw) / uu, 0, 1), p))
    q = np.stack((np.clip(vw / vv, 0, 1), np.clip((vw + uv) / vv, 0, 1), zero, one, q))
    first = a + p[..., None] * u
    second = c + q[..., None] * v
    distance = np.linalg.norm(first - second, axis=-1)
    distance[-1, ~interior] = np.inf
    selected = np.argmin(distance, axis=0)[None, ..., None]
    first = np.take_along_axis(first, selected, axis=0)[0]
    second = np.take_along_axis(second, selected, axis=0)[0]
    axis_distance = np.linalg.norm(first - second, axis=-1)
    cross = np.cross(u, v)
    signed = np.sum(-w * cross, axis=-1) / np.where(skew, np.linalg.norm(cross, axis=-1), 1)
    return axis_distance, axis_distance - r[:, None] - s, first, second, np.where(interior, signed, np.nan)


class Recorder:
    def __init__(self, model, window, measure_axes=True):
        self.model = model
        self.window = window
        self.measure_axes = measure_axes
        self.drone, self.rod, self.hook, self.load, self.payload = [
            object_id(model, "body", key) for key in ("drone", "rod", "hook0", "load1", "hook1")
        ]
        self.tip = object_id(model, "site", "hook0_tip")
        self.alpha = model.jnt_qposadr[object_id(model, "joint", "hook_hinge")]
        self.load_joint = object_id(model, "joint", "payload_free")
        self.box = np.flatnonzero(model.geom_bodyid == self.load)[0]
        self.hook_geoms, self.payload_geoms = [
            tuple(np.flatnonzero(model.geom_bodyid == body)) for body in (self.hook, self.payload)
        ]
        self.state, self.detail, self.events, self.parameters = {}, {}, {}, {}
        self.last = {}
        self.normal_jumps = []

    @staticmethod
    def append(record, **values):
        for key, value in values.items():
            record.setdefault(key, []).append(np.copy(value))

    def capture(self, data, time, step):
        model = self.model
        detailed = self.window[0] - 1e-12 <= time <= self.window[1] + 1e-12
        pose = data.xmat[self.hook].reshape(3, 3)
        payload_pose = data.xmat[self.payload].reshape(3, 3)
        relative_position = payload_pose.T @ (data.xpos[self.hook] - data.xpos[self.payload])
        relative_rotation = payload_pose.T @ pose
        lowest_box = data.geom_xpos[self.box, 2] - abs(data.geom_xmat[self.box, 6:]) @ model.geom_size[self.box]
        axes_available = detailed and self.measure_axes
        if axes_available:
            drone = capsules(model, data, self.hook)
            payload = capsules(model, data, self.payload)
            axis, surface, first, second, signed = closest_axes(drone, payload)
            self.append(self.detail, pair_time=time, pair_step=step, axis_distance=axis,
                        axis_surface_distance=surface, closest_drone=first, closest_payload=second,
                        signed_axis_separation=signed, drone_capsule_start=drone[0],
                        drone_capsule_end=drone[1], payload_capsule_start=payload[0],
                        payload_capsule_end=payload[1])
        resultant, ground = np.zeros((2, 3))
        min_dist = np.nan
        hook_contact = False
        force = np.zeros(6)
        active_normals = {}
        load_bodies = (self.load, self.payload)
        carrier_bodies = (self.drone, self.rod, self.hook)
        for i in range(data.ncon):
            c = data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            b1, b2 = model.geom_bodyid[[g1, g2]]
            if b2 in load_bodies:
                carrier, load = b1, b2
                geom_a, geom_b, sign = g1, g2, 1
            elif b1 in load_bodies:
                carrier, load = b2, b1
                geom_a, geom_b, sign = g2, g1, -1
            else:
                continue
            frame = c.frame.reshape(3, 3)
            mujoco.mj_contactForce(model, data, i, force)
            world = sign * (frame.T @ force[:3])
            if carrier == 0:
                ground += world
            if carrier not in carrier_bodies:
                continue
            pair = (geom_a, geom_b)
            if pair not in self.parameters:
                self.parameters[pair] = compiled_parameters(model, c)
            if force[0] > 0:
                min_dist = np.fmin(min_dist, c.dist)
                resultant += world
            hook_pair = carrier == self.hook and load == self.payload
            hook_contact |= hook_pair and force[0] > 0
            normal = sign * frame[0]
            tangent = world - force[0] * normal
            if hook_pair:
                active_normals.setdefault(pair, []).append(normal.copy())
            if detailed:
                centerline_distance = np.nan
                if hook_pair and axes_available:
                    ia, ib = self.hook_geoms.index(geom_a), self.payload_geoms.index(geom_b)
                    centerline_distance = axis[ia, ib]
                self.append(
                    self.events, contact_time=time, contact_step=step, contact_index=i,
                    geom_pair=pair, distance=c.dist, centerline_distance=centerline_distance,
                    position_world=c.pos, normal_on_payload_world=normal,
                    force_on_payload_world=world, friction_on_payload_world=tangent,
                    contact_force_local=force, contact_frame=frame, contact_efc_address=c.efc_address,
                )
        for pair in set(active_normals) & set(self.last):
            before, after = self.last[pair], active_normals[pair]
            if len(before) == len(after) == 1:
                dot = float(np.clip(before[0] @ after[0], -1, 1))
                if dot < 0:
                    self.normal_jumps.append((time, *pair, dot))
        self.last = active_normals
        self.append(
            self.state, time=time, qpos=data.qpos, qvel=data.qvel, control=data.ctrl,
            load_com=data.xipos[self.load], load_ground_clearance=lowest_box,
            com=data.xipos[self.drone], com_vel=data.qvel[:3], tip=data.site_xpos[self.tip],
            alpha=data.qpos[self.alpha], contact_force=resultant, ground_force=ground,
            contact_distance=min_dist, hook_contact=hook_contact,
            hook_relative_position=relative_position, hook_relative_rotation=relative_rotation,
            solver_iterations=data.solver_iter, solver_nefc=data.nefc,
        )

    def arrays(self):
        data = {k: np.asarray(v) for k, v in {**self.state, **self.detail, **self.events}.items()}
        data["single_contact_normal_jumps"] = np.asarray(self.normal_jumps).reshape(-1, 4)
        data["geom_names"] = np.asarray([name(self.model, "GEOM", i) or f"geom#{i}"
                                          for i in range(self.model.ngeom)])
        data["hook_geom_ids"] = np.asarray(self.hook_geoms)
        data["payload_geom_ids"] = np.asarray(self.payload_geoms)
        data["load_velocity_address"] = self.model.jnt_dofadr[self.load_joint]
        return data


def rollout(model, protocol, initial, plan=None, playback=None, fixture=None):
    data = mujoco.MjData(model)
    timestep = model.opt.timestep
    window = [protocol["diagnostic_window_s"][0], protocol["plot_contact_window_end_s"]]
    start, stop = 0.0, TASK_TIME
    if fixture is not None:
        data.qpos[0] = fixture[7]
        data.qpos[1:] = fixture[8:]
        stop = protocol["bench_duration_s"]
        window = [0, stop]
    elif playback is not None:
        start, stop = window = protocol["diagnostic_window_s"]
        index = round(start / 0.001)
        data.qpos[:] = playback["qpos"][index]
        data.qvel[:] = playback["qvel"][index]
        data.time = start
    else:
        geometry, target = initial
        set_state(model, data, target, geometry)
        controller = RobustGeomControl(model, data, drone_type="large_quad")
    recorder = Recorder(model, window, measure_axes=fixture is None)
    latch = round(CONTROL_DT / timestep)
    assert np.isclose(latch * timestep, CONTROL_DT)
    nsteps = round((stop - start) / timestep)
    for step in range(nsteps + 1):
        time = start + step * timestep
        if step % latch == 0 and fixture is None:
            if playback is not None:
                data.ctrl[:] = playback["control"][round(time / 0.001)]
            else:
                index = step // latch
                mujoco.mj_forward(model, data)
                data.ctrl[:] = controller.compute_pos_control(
                    data.xipos[recorder.drone], data.xquat[recorder.drone], data.qvel[:3],
                    data.sensordata[:3], plan["com_pos"][index],
                    target_vel=plan["com_vel"][index], target_acc=plan["com_acc"][index],
                )
        mujoco.mj_forward(model, data)
        if abs(data.time - time) > 5e-12:
            raise RuntimeError("Simulation clock is inconsistent with the physical sample")
        recorder.capture(data, time, step)
        if step < nsteps:
            mujoco.mj_step(model, data)
    result = recorder.arrays()
    result["warnings"] = np.asarray([warning.number for warning in data.warning])
    if not np.isfinite(result["qpos"]).all():
        raise RuntimeError("Non-finite position in contact run")
    params = {f"{result['geom_names'][a]} / {result['geom_names'][b]}": value
              for (a, b), value in recorder.parameters.items()}
    return result, params


def metrics(raw):
    t, distances = raw["time"], raw["contact_distance"]
    n = np.linalg.norm(raw["contact_force"], axis=1)
    event = np.flatnonzero(raw["hook_contact"])
    penetration = -min(0, np.nanmin(distances)) if np.isfinite(distances).any() else 0.0
    near = (t >= 0.4 - 1e-12) & (t <= 0.55 + 1e-12) & np.isfinite(distances)
    jumps = raw["single_contact_normal_jumps"]
    return {
        "max_penetration_mm": 1000 * penetration,
        "window_penetration_mm": -1000 * min(0, np.min(distances[near])) if np.any(near) else 0.0,
        "peak_force_N": float(max(n)), "end_load_com_m": raw["load_com"][-1, 2],
        "end_ground_clearance_m": raw["load_ground_clearance"][-1],
        "first_hook_contact_s": float(t[event[0]]) if len(event) else None,
        "last_hook_contact_s": float(t[event[-1]]) if len(event) else None,
        "normal_jump_count": len(jumps),
        "max_normal_jump_deg": float(np.rad2deg(np.arccos(min(jumps[:, 3])))) if len(jumps) else 0,
        "warnings": int(sum(raw["warnings"])),
        "max_solver_iterations": int(max(raw["solver_iterations"])),
    }


def compare(a, b, threshold, window):
    """Sample both rollouts at the coarser physical ticks."""
    indices_a = np.flatnonzero((a["time"] >= window[0] - 1e-12) & (a["time"] <= window[1] + 1e-12))
    t = a["time"][indices_a]
    indices_b = np.rint((t - b["time"][0]) / (b["time"][1] - b["time"][0])).astype(int)
    np.testing.assert_allclose(t, b["time"][indices_b], atol=1e-12, rtol=0)
    items = {
        "relative_hook_separation_mm": 1000 * np.linalg.norm(
            a["hook_relative_position"][indices_a] - b["hook_relative_position"][indices_b], axis=1),
        "load_separation_mm": 1000 * np.linalg.norm(
            a["load_com"][indices_a] - b["load_com"][indices_b], axis=1),
        "hook_angle_difference_deg": np.rad2deg(abs(a["alpha"][indices_a] - b["alpha"][indices_b])),
        "contact_force_difference_N": np.linalg.norm(
            a["contact_force"][indices_a] - b["contact_force"][indices_b], axis=1),
    }
    cut = np.flatnonzero(items["load_separation_mm"] > threshold * 1000)
    pose_cut = np.flatnonzero(items["relative_hook_separation_mm"] > threshold * 1000)
    force_cut = np.flatnonzero(items["contact_force_difference_N"] > 0.1)
    before = np.flatnonzero(t < 0.427)
    return {
        "first_load_divergence_s": float(t[cut[0]]) if len(cut) else None,
        "first_relative_hook_divergence_s": float(t[pose_cut[0]]) if len(pose_cut) else None,
        "first_force_divergence_0.1N_s": float(t[force_cut[0]]) if len(force_cut) else None,
        "max_load_separation_mm": float(max(items["load_separation_mm"])),
        "max_force_difference_N": float(max(items["contact_force_difference_N"])),
        "threshold_mm": 1000 * threshold,
        "max_load_separation_before_0_427_mm": float(max(items["load_separation_mm"][before])),
        "time": t, **items,
    }


def audit_pair_overlay(original, baseline, archive, window):
    """Check equal-tau explicit pairs against implicit pairs on frozen states."""
    overlay = pair_model(0.0005, original, baseline, tau=baseline["solref"][0])
    implicit = load_scene(timestep=0.0005)
    data = [mujoco.MjData(model) for model in (implicit, overlay)]
    recorders = [Recorder(model, (0, -1)) for model in (implicit, overlay)]
    for i in np.flatnonzero((archive["time"] >= window[0]) & (archive["time"] <= window[1])):
        for recorder, sample in zip(recorders, data):
            sample.qpos[:] = archive["qpos"][i]
            sample.qvel[:] = archive["qvel"][i]
            sample.ctrl[:] = archive["control"][i]
            sample.qacc_warmstart[:] = 0
            sample.time = archive["time"][i]
            mujoco.mj_forward(recorder.model, sample)
            recorder.capture(sample, sample.time, int(i))
    original_state, paired_state = map(lambda r: r.arrays(), recorders)
    diff = original_state["contact_force"] - paired_state["contact_force"]
    np.testing.assert_allclose(original_state["contact_distance"], paired_state["contact_distance"],
                               atol=1e-12, rtol=0)
    np.testing.assert_array_equal(original_state["hook_contact"], paired_state["hook_contact"])
    np.testing.assert_allclose(diff, 0, atol=1e-8, rtol=0)
    return {"state_count": len(diff), "max_load_force_difference_N": float(np.max(np.linalg.norm(diff, axis=1)))}


def numeric_choice(dynamic, bench):
    """Choose on penetration, force balance and solver warnings, before fine-step replay."""
    return min(dynamic, key=lambda tau: (
        dynamic[tau]["warnings"] + bench[tau]["warnings"],
        not bench[tau]["suspended"],
        dynamic[tau]["max_penetration_mm"], bench[tau]["relative_force_error"],
    ))


def run(output, phase1, protocol):
    output.mkdir(parents=True, exist_ok=False)
    frozen_paths = {
        "scene": REVISED_SCENE, "reference": phase1 / "reference_HT-Region.npz",
        "original_1ms": phase1 / "C_HT-Region_1ms.npz",
        "original_0.5ms": phase1 / "C_HT-Region_0.5ms.npz",
        "fixture_pose": phase1 / "geometry.npz",
        "controller": ASSETS.parent / "ctrl/RobustGeomControl.py",
        "controller_base": ASSETS.parent / "ctrl/GeomControl.py",
    }
    hashes = {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in frozen_paths.items()}
    plan = read_npz(frozen_paths["reference"])
    prior = {step: read_npz(frozen_paths[f"original_{step:g}ms"]) for step in (1.0, 0.5)}
    original = load_scene()
    d = mujoco.MjData(original)
    i = round(0.445 / 0.001)
    d.qpos[:], d.qvel[:], d.ctrl[:] = (prior[1.0][k][i] for k in ("qpos", "qvel", "control"))
    mujoco.mj_forward(original, d)
    a, b = [object_id(original, "geom", n) for n in ("drone_hook_2", "payload_hook_6")]
    contact = next(d.contact[j] for j in range(d.ncon)
                   if {d.contact[j].geom1, d.contact[j].geom2} == {a, b})
    baseline = compiled_parameters(original, contact)
    overlay_audit = audit_pair_overlay(original, baseline, prior[0.5], protocol["diagnostic_window_s"])
    tau_ms, *harder = protocol["time_constants_ms"]
    np.testing.assert_allclose(baseline["solref"], [tau_ms / 1000, 1])
    mujoco.mj_resetData(original, d)
    mujoco.mj_forward(original, d)
    initial = HookGeometry.measure(original), TargetDisk.measure(original, d)
    initial_pose = read_npz(frozen_paths["fixture_pose"])["engagement_qpos"].copy()
    initial_pose[[2, 10]] += protocol["bench_elevation_m"]
    weight = original.body_subtreemass[object_id(original, "body", "load1")] * -original.opt.gravity[2]
    consistency, metadata, rows = {}, {}, []

    def execute(step_ms, constant, mode, source=None):
        prefix = {"dynamic": "", "bench": "static_", "fixed": "fixed_"}[mode]
        key = f"{prefix}tau{constant:g}_dt{step_ms:g}"
        tau = None if constant == tau_ms else constant / 1000
        fixture = initial_pose if mode == "bench" else None
        model = pair_model(step_ms / 1000, original, baseline, tau=tau, fixture=fixture)
        raw, params = rollout(model, protocol, initial, plan, playback=source, fixture=fixture)
        for pair, used in params.items():
            expected = constant if pair.startswith("drone_hook_") and " / payload_hook_" in pair else tau_ms
            np.testing.assert_allclose(used["solref"], [expected / 1000, 1])
            for field in ("solimp", "friction", "condim", "margin", "gap", "includemargin"):
                np.testing.assert_array_equal(used[field], baseline[field])
        info = metrics(raw)
        if mode == "dynamic":
            if constant == tau_ms and step_ms in prior:
                for field in ("qpos", "qvel", "control", "contact_distance", "contact_force"):
                    np.testing.assert_allclose(raw[field], prior[step_ms][field], atol=1e-10, rtol=0)
            # Use the frozen Phase 1 contact windows and lift criterion.
            t = raw["time"]
            sustain = (t >= APPROACH_TIME) & (t < APPROACH_TIME + 2)
            final = t >= TASK_TIME - 0.5
            info["pickup_and_lift"] = bool(np.mean(raw["hook_contact"][sustain]) >= CONTACT_RATIO and
                                           np.mean(raw["hook_contact"][final]) > CONTACT_RATIO and
                                           np.min(raw["load_ground_clearance"][final]) > 0.001)
        elif mode == "bench":
            last = raw["time"] >= protocol["bench_duration_s"] - protocol["bench_measurement_window_s"]
            z = raw["contact_force"][last, 2]
            free_body = raw["qvel"][last, int(raw["load_velocity_address"]):]
            info.update({
                "weight_N": float(weight), "settled_vertical_force_N": float(np.mean(z)),
                "settled_vertical_force_std_N": float(np.std(z)),
                "relative_force_error": float(abs(np.mean(z) - weight) / weight),
                "settled_max_hinge_speed_rad_s": float(max(abs(raw["qvel"][last, 0]))),
                "settled_max_load_speed_mps": float(max(np.linalg.norm(free_body[:, :3], axis=1))),
                "settled_max_load_angular_speed_rad_s": float(max(np.linalg.norm(free_body[:, 3:], axis=1))),
                "settled_max_penetration_mm": float(max(0, -1000 * np.nanmin(raw["contact_distance"][last])))
                    if np.isfinite(raw["contact_distance"][last]).any() else 0.0,
                "suspended": bool(np.min(raw["load_ground_clearance"][last]) > 0.001 and
                                  np.max(np.abs(raw["ground_force"][last])) < 1e-6 and
                                  abs(np.mean(z) - weight) < 0.05 * weight),
            })
        rows.append({"id": key, "mode": mode, "dt_ms": step_ms, "tau_ms": constant, **info})
        metadata[key] = {"solver_options": options(model), "observed_pair_parameters": params,
                         "predefined_pair_count": int(model.npair)}
        np.savez_compressed(output / f"{key}.npz", **raw)
        print(key, info, flush=True)
        return raw, info

    dynamic = {step: execute(step, tau_ms, "dynamic")[0] for step in protocol["steps_ms"]}
    compliance_step, fine = protocol["compliance_step_ms"], protocol["verification_step_ms"]
    compliance = {tau_ms: metrics(dynamic[compliance_step])}
    for tau in harder:
        _, compliance[tau] = execute(compliance_step, tau, "dynamic")
    bench = {tau: execute(compliance_step, tau, "bench")[1] for tau in protocol["time_constants_ms"]}
    chosen = numeric_choice(compliance, bench)
    if chosen != tau_ms:
        fine_raw = execute(fine, chosen, "dynamic")[0]
        execute(fine, chosen, "bench")
    else:
        fine_raw = dynamic[fine]
    fixed = {step: execute(step, tau_ms, "fixed", prior[1.0])[0] for step in (1.0, 0.5)}
    comparison_pairs = {
        "original_1_vs_0.5": (dynamic[1.0], dynamic[0.5]),
        "original_0.5_vs_0.25": (dynamic[0.5], dynamic[0.25]),
        "fixed_1_vs_0.5": (fixed[1.0], fixed[0.5]),
        "selected_0.5_vs_0.25": (
            read_npz(output / f"tau{chosen:g}_dt{compliance_step:g}.npz"), fine_raw
        ),
    }
    for key, (first, second) in comparison_pairs.items():
        compare_data = compare(first, second, protocol["separation_displacement_m"],
                               protocol["diagnostic_window_s"])
        consistency[key] = {k: v for k, v in compare_data.items() if not isinstance(v, np.ndarray)}
        np.savez_compressed(output / f"compare_{key}.npz", **compare_data)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (output / "summary.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (output / "protocol.json").write_text(json.dumps({
        "configuration": protocol, "frozen_inputs_sha256": hashes, "mujoco": mujoco.__version__,
        "control_dt_s": CONTROL_DT, "baseline_observed_parameters": baseline, "runs": metadata,
        "selected_tau_ms": chosen, "comparisons": consistency, "static_fixture_qpos": initial_pose.tolist(),
        "equal_tau_overlay_audit": overlay_audit,
        "payload_weight_N": float(weight),
    }, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase1", type=Path, default=PHASE1)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if mujoco.__version__ != "2.1.5":
        parser.error("This protocol audits MuJoCo 2.1.5")
    run(args.output, args.phase1, json.loads(args.config.read_text()))


if __name__ == "__main__":
    main()
