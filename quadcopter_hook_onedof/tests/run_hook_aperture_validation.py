"""Small matched Phase 2.4 aperture and corrected hover experiment."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import os
from pathlib import Path
from xml.etree import ElementTree as ET
from itertools import product

import mujoco
import numpy as np
from scipy.optimize import brentq

from export_paper_final_grasping import read_rows, trial_metrics, write_rows
from run_paper_final_grasping import segment, sha256, simulate
from quadcopter_hook_onedof.ctrl.RobustGeomControl import RobustGeomControl
from quadcopter_hook_onedof.planning.hook_tip_continuous import HermiteSegment
from quadcopter_hook_onedof.planning.phase1_geometry import (
    ASSETS, REVISED_SCENE, HookGeometry, TargetDisk, capsules, load_scene, object_id,
)
from quadcopter_hook_onedof.planning.phase1_trajectory import append_lift, reference_grid
from quadcopter_hook_onedof.tests.run_phase1_revision import CONTROL_DT, LIFT_DX, LIFT_DZ, LIFT_TIME, SPEED
from quadcopter_hook_onedof.tests.run_phase21_contact import closest_axes, read_npz, rollout as fixture_rollout
from quadcopter_hook_onedof.tests.run_phase22_approx import PHASE21, STEP, TAU, rollout, setup_initial
from quadcopter_hook_onedof.tests.run_phase23_boundary import plane_crossing, reference_plans
from quadcopter_hook_onedof.tests.run_phase24_maneuver import moved_initial, reference_screen, tracking_metrics


HERE = Path(__file__).resolve().parent
PREVIOUS = HERE / "results/paper_final_grasping_20261208"
OUTPUT = HERE / "results/hook_aperture_validation_20261208"
RADII = {"G1": None, "G2": .010, "G3": .005}
DYNAMIC = {"com": "COM", "ht": "HT-PVA"}
TP = round((2 / SPEED) / CONTROL_DT) * CONTROL_DT
GOAL_OFFSET = .100
APPROACH_TIME = 4.0
INSERT_SPEED = .12
SEAT_SPEED = .065
GATE_POS = .005
GATE_SPEED = .030
GATE_TIMEOUT = 2.0
STATIC_MAX_PENETRATION_MM = 1.0
PREFLIGHT_CLEARANCE = .00025


def save(path, values):
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **values)
    tmp.replace(path)


def format_vector(values):
    return " ".join(format(float(x), ".17g") for x in np.atleast_1d(values))


def contacts():
    return json.loads((PHASE21 / "protocol.json").read_text())["baseline_observed_parameters"]


def tree():
    root = ET.parse(REVISED_SCENE).getroot()
    root.find("option").set("timestep", str(STEP))
    root.find("compiler").set("meshdir", "")
    for mesh in root.findall("asset/mesh"):
        mesh.set("file", Path(mesh.get("file")).name)
    return root


def compile_tree(root, mode="dynamic", fixture=None):
    # Clone before adding temporary physics variants. Model XML on disk stays independent.
    root = ET.fromstring(ET.tostring(root))
    root.find("compiler").set("meshdir", "")
    if mode == "no_contact":
        group = root.find("contact")
        if group is not None:
            root.remove(group)
        group = ET.SubElement(root, "contact")
        for carrier, payload in product(("rod", "hook0"), ("hook1", "load1")):
            ET.SubElement(group, "exclude", body1=carrier, body2=payload)
    if fixture is not None:
        drone = root.find(".//body[@name='drone']")
        drone.remove(drone.find("joint"))
        drone.set("pos", format_vector(fixture[:3]))
        drone.set("quat", format_vector(fixture[3:7]))
    assets = {path.name: path.read_bytes() for path in ASSETS.glob("*.stl")}
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"), assets)


def add_contact_pairs(root):
    baseline = contacts()
    group = ET.SubElement(root, "contact")
    names = [[g.get("name") for g in root.findall(f".//body[@name='{body}']/geom")]
             for body in ("hook0", "hook1")]
    for a, b in product(*names):
        ET.SubElement(group, "pair", geom1=a, geom2=b, condim=str(baseline["condim"]),
                      solref=format_vector([TAU, baseline["solref"][1]]),
                      **{key: format_vector(baseline[key]) for key in ("solimp", "friction", "gap", "margin")})


def at_rest(model):
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return data


def geometry_versions(output):
    raw = load_scene()
    state = at_rest(raw)
    disk = TargetDisk.measure(raw, state)
    hook = object_id(raw, "body", "hook1")
    a, b, radii = capsules(raw, state, hook)
    a, b = a - state.xpos[hook], b - state.xpos[hook]
    center = disk.center - state.xpos[hook]

    def resize(scale, delta=0.):
        root = tree()
        body = root.find(".//body[@name='hook1']")
        # Keep the original body's compiled mass, center and spatial inertia.
        ET.SubElement(body, "inertial", mass=format_vector(raw.body_mass[hook]),
                      pos=format_vector(raw.body_ipos[hook]), quat=format_vector(raw.body_iquat[hook]),
                      diaginertia=format_vector(raw.body_inertia[hook]))
        endpoints = []
        start = center + scale * (a - center) + [0., 0., delta]
        end = center + scale * (b - center) + [0., 0., delta]
        # The mounting stem still starts on the original box face. Its top
        # follows the lower arc junction so the collision chain stays joined.
        start[0] = a[0]
        end[0, 2] = min(start[1, 2], end[1, 2]) + scale * (b[0, 2] - min(a[1, 2], b[1, 2]))
        for element, lo, hi, radius in zip(body.findall("geom"), start, end, radii):
            for attr in ("pos", "euler"):
                element.attrib.pop(attr, None)
            element.set("fromto", format_vector(np.r_[lo, hi]))
            element.set("size", format_vector(radius))
            endpoints.append(np.r_[lo, hi, radius])
        return root, np.asarray(endpoints)

    def measure(root):
        model = compile_tree(root)
        return TargetDisk.measure(model, at_rest(model))

    rows, capsule_rows = [], []
    for label, radius in RADII.items():
        if radius is None:
            root = tree()
            scale, shift = 1., 0.
            endpoints = np.column_stack((a, b, radii))
        else:
            scale = brentq(lambda s: measure(resize(s)[0]).radius - radius, .5, 1.)
            candidate = resize(scale)[0]
            shift = disk.center[2] - measure(candidate).center[2]
            root, endpoints = resize(scale, shift)
        fitted = measure(root)
        np.testing.assert_allclose(fitted.center, disk.center, atol=1e-11, rtol=0)
        if radius is not None:
            np.testing.assert_allclose(fitted.radius, radius, atol=1e-11, rtol=0)
        site = root.find(".//site[@name='capture_center']")
        site.set("pos", format_vector(fitted.center - state.xpos[hook]))
        site.set("size", format_vector([fitted.radius, .00005]))
        add_contact_pairs(root)
        check_model = compile_tree(root)
        np.testing.assert_allclose(check_model.body_mass, raw.body_mass, atol=1e-13, rtol=0)
        np.testing.assert_allclose(check_model.body_ipos, raw.body_ipos, atol=1e-13, rtol=0)
        np.testing.assert_allclose(check_model.body_inertia, raw.body_inertia, atol=1e-13, rtol=0)
        np.testing.assert_allclose(check_model.body_iquat, raw.body_iquat, atol=1e-13, rtol=0)
        path = output / "models" / f"{label}.xml"
        root.find("compiler").set("meshdir", os.path.relpath(ASSETS, path.parent))
        ET.ElementTree(root).write(path, encoding="unicode")
        delivered = mujoco.MjModel.from_xml_path(str(path))
        np.testing.assert_array_equal(delivered.geom_size, check_model.geom_size)
        save(output / f"{label}_geometry.npz", {
            "capsule_segments_body": endpoints, "target_center": fitted.center,
            "payload_subtree_mass_kg": check_model.body_subtreemass[object_id(check_model, "body", "load1")],
            "body_mass": check_model.body_mass, "body_ipos": check_model.body_ipos,
            "body_iquat": check_model.body_iquat, "body_inertia": check_model.body_inertia})
        rows.append({"geometry": label, "requested_radius_mm": 1000 * (radius or disk.radius),
                     "effective_radius_mm": 1000 * fitted.radius,
                     "opening_radius_mm": 1000 * fitted.opening_radius, "tip_radius_mm": 1000 * fitted.tip_radius,
                     "capsule_section_radius_mm": 1000 * max(radii), "arc_centerline_scale": scale,
                     "arc_recentering_z_mm": 1000 * shift, "stem_height_mm": 1000 * endpoints[0, 5],
                     "target_x_m": fitted.center[0], "target_y_m": fitted.center[1], "target_z_m": fitted.center[2],
                     "payload_mass_kg": check_model.body_subtreemass[object_id(check_model, "body", "load1")],
                     "xml_sha256": sha256(path)})
        capsule_rows.extend(capsule_parameters(label, endpoints))
    write_rows(output / "geometry_parameters.csv", rows)
    write_rows(output / "capsule_parameters.csv", capsule_rows)


def capsule_parameters(label, endpoints):
    fields = ("start_x_m", "start_y_m", "start_z_m", "end_x_m", "end_y_m", "end_z_m", "radius_m")
    return [{"geometry": label, "capsule": f"payload_hook_{i}", **dict(zip(fields, values))}
            for i, values in enumerate(endpoints)]


def open_version(output, label):
    return ET.parse(output / "models" / f"{label}.xml").getroot()


def xyz_geometry(model, data, carrier=True):
    body = object_id(model, "body", "hook0" if carrier else "hook1")
    a, b, r = capsules(model, data, body)
    if carrier:
        a = np.vstack((a, data.site_xpos[object_id(model, "site", "hook_joint_center")]))
        b = np.vstack((b, data.site_xpos[object_id(model, "site", "rod_end")]))
        radius = np.flatnonzero(
            model.geom_bodyid == object_id(model, "body", "rod"))[0]
        r = np.r_[r, model.geom_size[radius, 0]]
    return a, b, r


def gap(airborne, payload, offset):
    _, surface, p, q, _ = closest_axes(
        (airborne[0] + offset, airborne[1] + offset, airborne[2]), payload)
    return surface, p, q


def translation_gaps(airborne, payload, offsets):
    # Batch the same exact segment minimization by flattening shifted capsules.
    a, b, r = airborne
    n = len(a)
    translated = ((a[None] + offsets[:, None]).reshape(-1, 3),
                  (b[None] + offsets[:, None]).reshape(-1, 3), np.tile(r, len(offsets)))
    _, surface, _, _, _ = closest_axes(translated, payload)
    return surface.reshape(len(offsets), n, -1).min(axis=(1, 2))


def geometry_path(model, target, nominal, output, label):
    state = mujoco.MjData(model)
    state.qpos[:] = nominal["qpos"]
    mujoco.mj_forward(model, state)
    world_tip = state.site_xpos[object_id(model, "site", "hook0_tip")].copy()
    center_shift = target.center - world_tip
    airborne, payload = xyz_geometry(model, state), xyz_geometry(model, state, False)
    x = np.linspace(-GOAL_OFFSET, .060, 321)
    vertical = np.linspace(0., .075, 301)
    z = target.radius * np.array([0., -.35, .35, -.70, .70, -.90, .90])
    gaps, bearing, options = [], [], []
    for dz in z:
        line = center_shift + np.column_stack((x, np.zeros_like(x), np.full_like(x, dz)))
        entry_gap = translation_gaps(airborne, payload, line)
        prefix = np.minimum.accumulate(entry_gap)
        gaps.append(entry_gap)
        for i in np.flatnonzero((x >= .012) & (x <= .049) & (prefix >= PREFLIGHT_CLEARANCE))[::2]:
            offsets = line[i] + np.column_stack((np.zeros_like(vertical), np.zeros_like(vertical), vertical))
            dz_gap = translation_gaps(airborne, payload, offsets)
            hit = np.flatnonzero(dz_gap <= 0.)
            if not len(hit):
                continue
            j = hit[0]
            if j == 0:
                continue
            root = brentq(lambda k: gap(airborne, payload, line[i] + [0., 0., k])[0].min(),
                          vertical[j-1], vertical[j], xtol=1e-13)
            offset = line[i] + [0., 0., root + .00005]
            surface, p, q = gap(airborne, payload, offset)
            contact = surface <= 0.
            directions = (q[contact] - p[contact])
            normals = directions / np.linalg.norm(directions, axis=1)[:, None]
            strength = normals[:, 2].min()
            bearing.append([x[i], dz, root, prefix[i], strength])
            if np.any(contact[-1]) or strength < .5:
                continue
            # Match the previously verified deep-side G1 depth before favoring
            # clearance. Close-at-center entries are preferred at all apertures.
            key = (abs(dz), abs(x[i] - .0285784), -prefix[i])
            options.append((key, i, dz, root, prefix[i], strength, offset, surface.min()))
    save(output / f"{label}_path_scan.npz", {"x": x, "z_offsets": z, "entry_clearances": gaps,
                                           "bearing_candidates": np.asarray(bearing).reshape(-1, 5)})
    if not options:
        return None
    _, i, dz, root, min_gap, strength, offset, signed_gap = min(options, key=lambda row: row[0])
    pose = nominal["qpos"].copy()
    pose[:3] += offset
    route = {"insertion_depth_m": x[i], "entry_z_offset_m": dz,
             "seat_rise_m": root, "min_entry_capsule_gap_m": min_gap,
             "min_upward_contact_normal": strength, "seed_pose_gap_m": signed_gap}
    save(output / f"{label}_bearing_pose.npz", {"qpos": pose, **route})
    return route, pose


class CorrectedHover:
    def __init__(self, initial, target, route, full, duration=APPROACH_TIME, shaping=None):
        rest_arm = initial.tip[0] - initial.quad[0]
        center = target.center + [0., 0., route["entry_z_offset_m"]]
        self.align_tip = center + [-GOAL_OFFSET, 0., 0.]
        align = self.align_tip - rest_arm
        inserted = center + [route["insertion_depth_m"], 0., 0.] - rest_arm
        seated = inserted + [0., 0., route["seat_rise_m"]]
        if shaping is not None:
            correction = [0., 0., shaping["static_vertical_reference_correction_m"]]
            align += correction
            inserted += correction
            seated += correction
        start = np.zeros((4, 3))
        stop = np.zeros_like(start)
        start[0], stop[0] = initial.quad[0], align
        approach = HermiteSegment("hover approach", duration, start, stop)
        if shaping is None:
            self.approach = approach.evaluate(reference_grid(duration, CONTROL_DT), order=2).transpose(1, 0, 2)
            insert = segment(align, inserted, INSERT_SPEED)
        else:
            self.approach = shaped(approach, shaping)
            zero = np.zeros(3)
            insert_time = (len(segment(align, inserted, INSERT_SPEED)) - 1) * CONTROL_DT
            insertion = HermiteSegment("hover insertion", insert_time, np.stack((align, zero, zero)),
                                       np.stack((inserted, zero, zero)))
            insert = shaped(insertion, shaping)
        seat = segment(inserted, seated, SEAT_SPEED)
        command = {f"com_{k}": seat[-1:, i] for i, k in enumerate(("pos", "vel", "acc"))}
        delta = full["com_pos"][-1] - seated
        np.testing.assert_allclose(delta[1], 0., atol=1e-13, rtol=0)
        carry = append_lift(command, CONTROL_DT, LIFT_TIME, delta[0], delta[2])
        lift = np.stack([carry[f"com_{k}"] for k in ("pos", "vel", "acc")], axis=1)
        self.continuation = np.concatenate((insert, seat[1:], lift[1:]))
        self.lift_index = len(insert) + len(seat) - 2
        self.departure = None
        self.lift_start = None
        self.timeout = False

    def update(self, tick, tip, tip_speed):
        edge = len(self.approach) - 1
        if tick < edge:
            return self.approach[tick], False
        if self.departure is None:
            if np.linalg.norm(tip - self.align_tip) <= GATE_POS and tip_speed <= GATE_SPEED:
                self.departure = tick
                self.lift_start = (tick + self.lift_index) * CONTROL_DT
            else:
                self.timeout = tick >= edge + round(GATE_TIMEOUT / CONTROL_DT)
                return self.approach[-1], self.timeout
        i = tick - self.departure
        return self.continuation[i], i == len(self.continuation) - 1


def shaped(polynomial, config):
    delays, weights = config["delays_s"], config["weights"]
    duration = np.ceil((polynomial.duration + delays[-1]) / CONTROL_DT) * CONTROL_DT
    time = reference_grid(duration, CONTROL_DT)
    # Boundary PVA is at rest, so clipping implements a hold before and after
    # each delayed copy with continuous position, velocity and acceleration.
    combined = sum(weight * polynomial.evaluate(np.clip(time - delay, 0, polynomial.duration), order=2)
                   for delay, weight in zip(delays, weights))
    return combined.transpose(1, 0, 2)


def hover_shaping(model, geometry):
    audit = json.loads((HERE / "results/ht_pva_stability_20261207/model_audit.json").read_text())
    inertia = audit["rigid_inertia_about_hinge_kg_m2"]
    mass = geometry.hanging_mass
    gravity = -model.opt.gravity[2]
    radius = np.linalg.norm(audit["rigid_com_from_hinge_m"])
    natural = np.sqrt(mass * gravity * radius / inertia)
    damping_ratio = audit["c_n_m_s_per_rad"] / (2 * inertia * natural)
    phase = np.pi / (natural * np.sqrt(1 - damping_ratio**2))
    decay = np.exp(-damping_ratio * np.pi / np.sqrt(1 - damping_ratio**2))
    controller = RobustGeomControl(model, mujoco.MjData(model), drone_type="large_quad")
    compensation = mass * gravity / controller.k_r
    return {"weights": (np.array([1, 2 * decay, decay**2]) / (1 + decay)**2).tolist(),
            "delays_s": [0., phase, 2 * phase], "static_vertical_reference_correction_m": compensation,
            "rigid_hook_natural_frequency_rad_per_s": natural, "damping_ratio": damping_ratio}


def experiment_setup(root):
    model = compile_tree(root)
    geometry = HookGeometry.measure(model)
    target = TargetDisk.measure(model, at_rest(model))
    initial, nominal = setup_initial(model, target, geometry, True)
    initial, nominal = moved_initial(model, target, initial, nominal, 1.)
    commands, dense, _ = reference_plans(model, initial, geometry, target, duration=TP,
                                         terminal_ax=0., methods=tuple(DYNAMIC.values()))
    full, screen = {}, {}
    for method, key in DYNAMIC.items():
        sampled, analytic = commands[key], dense[key]
        full[method] = append_lift(sampled, CONTROL_DT, LIFT_TIME, LIFT_DX, LIFT_DZ)
        screen[method] = reference_screen(model, analytic, sampled, full[method], {"method": method})
    return model, geometry, target, initial, nominal, full, dense, screen


def static_test(root, fixture, output, label, duration=6.):
    protocol = json.loads((HERE / "config/phase21_contact.json").read_text())
    protocol["bench_duration_s"] = duration
    fixture = fixture.copy()
    fixture[[2, 10]] += protocol["bench_elevation_m"]
    model = compile_tree(root, fixture=fixture)
    raw, used = fixture_rollout(model, protocol, None, fixture=fixture)
    save(output / "raw" / f"{label}_static_{duration:g}s.npz", raw)
    end = raw["time"] >= raw["time"][-1] - .5
    weight = model.body_subtreemass[object_id(model, "body", "load1")] * -model.opt.gravity[2]
    force = np.mean(raw["contact_force"][end, 2])
    ratio = np.mean(raw["hook_contact"][end])
    gap_active = raw["contact_distance"]
    penetration = 1000 * max(0., -np.nanmin(gap_active)) if np.isfinite(gap_active).any() else 0.
    speed = np.linalg.norm(raw["qvel"][end, 1:4], axis=1).max()
    for pair, params in used.items():
        if pair.startswith("drone_hook_") and " / payload_hook_" in pair:
            np.testing.assert_array_equal(params["solref"], [TAU, 1])
            for key in ("solimp", "friction", "condim", "margin", "gap", "includemargin"):
                np.testing.assert_array_equal(used[pair][key], contacts()[key])
    return {"static_pass": bool(ratio > .8 and abs(force - weight) <= .05 * weight
                                and raw["load_ground_clearance"][end].min() > .19
                                and speed < .01 and penetration <= STATIC_MAX_PENETRATION_MM
                                and np.sum(raw["warnings"]) == 0),
            "static_duration_s": duration, "static_contact_ratio": ratio, "static_mean_vertical_N": force, "weight_N": weight,
            "static_peak_penetration_mm": penetration, "static_load_speed_peak_mps": speed,
            "static_min_box_clearance_m": raw["load_ground_clearance"][end].min()}


def replay_clearance(model, raw, until):
    data = mujoco.MjData(model)
    t = raw["time"]
    indices = np.flatnonzero(t <= until + 1e-12)
    airborne, payload = [], []
    for i in indices:
        data.qpos[:] = raw["qpos"][i]
        mujoco.mj_kinematics(model, data)
        airborne.append(xyz_geometry(model, data))
        payload.append(xyz_geometry(model, data, False))
    a, b, r = (np.stack(v) for v in zip(*airborne))
    c, d, s = (np.stack(v) for v in zip(*payload))
    frontier = np.maximum(a[..., 0], b[..., 0]) + r
    toward_carrier = np.minimum(c[..., 0], d[..., 0]) - s
    front = toward_carrier.min(axis=1) - frontier.max(axis=1)
    distance = np.empty(len(indices))
    for i in range(len(indices)):
        _, surface, *_ = closest_axes((a[i], b[i], r[i]), (c[i], d[i], s[i]))
        distance[i] = surface.min()
    return {"time": t[indices], "capsule_gap_m": distance, "full_hook_forward_separation_m": front}


def hover_run(setup, route, output, label, sample=None, duration=APPROACH_TIME, shaping=None):
    model, geometry, target, initial, nominal, full, _, _ = setup
    hover = CorrectedHover(initial, target, route, full["com"], duration, shaping)
    raw = simulate(model, geometry, nominal, full["com"], hover, contacts(), sample)
    trial = int(sample["trial"]) if sample else 0
    mode = "zvd" if shaping is not None else "unshaped"
    name = f"{label}_hover_{trial:02d}_{duration:.2f}_{mode}.npz"
    departure = float(raw["hover_departure_s"])
    until = float(departure if np.isfinite(departure) else raw["time"][-1])
    clearance = replay_clearance(model, raw, until)
    raw.update(hover_alignment_target=hover.align_tip, hover_com_position=hover.approach[-1, 0],
               **{f"pre_insertion_{key}": val for key, val in clearance.items()})
    save(output / "raw" / name, raw)
    result = trial_metrics(raw, trial, "hover", name)
    index = np.argmin(abs(raw["time"] - until))
    first = result["first_hook_contact_s"]
    approach = (len(hover.approach) - 1) * CONTROL_DT
    result.update(geometry=label, approach_strategy=mode, approach_duration_s=approach, hover_duration_s=until - approach,
                  hover_tip_x_m=hover.align_tip[0], hover_tip_y_m=hover.align_tip[1], hover_tip_z_m=hover.align_tip[2],
                  hover_com_x_m=hover.approach[-1, 0, 0], hover_com_y_m=hover.approach[-1, 0, 1],
                  hover_com_z_m=hover.approach[-1, 0, 2], hover_actual_tip_x_m=raw["tip"][index, 0],
                  alignment_tip_error_mm=np.linalg.norm(raw["tip"][index] - hover.align_tip) * 1000,
                  alignment_tip_speed_mps=np.linalg.norm(raw["tip_vel"][index]),
                  pre_insertion_peak_rod_angle_deg=np.max(abs(np.degrees(raw["beta"][:index + 1]))),
                  pre_insertion_min_capsule_gap_mm=1000 * clearance["capsule_gap_m"].min(),
                  pre_insertion_min_full_hook_forward_separation_mm=1000 *
                  clearance["full_hook_forward_separation_m"].min(),
                  no_pre_insertion_carrier_contact=bool((first is None or first > until + 1e-12)
                                                        and clearance["capsule_gap_m"].min() > 0.
                                                        and clearance["full_hook_forward_separation_m"].min() > 0.))
    return result


def audit_past_hover(model, output):
    candidates = {x["source_npz"]: x for x in read_rows(PREVIOUS / "trials.csv")}
    old_geom = read_npz(HERE / "results/phase1_revised_20261206/geometry.npz")
    rows = []
    for filename in sorted((PREVIOUS / "raw").glob("*_hover.npz")):
        raw = read_npz(filename)
        end = raw["hover_departure_s"].item()
        if not np.isfinite(end):
            end = raw["time"][-1]
        contact = np.flatnonzero(raw["hook_contact"])
        nominal_gate_start = 1.74
        fixed = int(round(nominal_gate_start / CONTROL_DT))
        waypoint = raw["ref_com_pos"][fixed]
        align_tip = raw["target_center"][0] + [old_geom["passage_offset"][0], 0., 0.]
        row = {"source_npz": filename.name, "hover_command_start_s": nominal_gate_start,
               "hover_command_end_s": end, "hover_com_x_m": waypoint[0], "hover_com_y_m": waypoint[1],
               "hover_com_z_m": waypoint[2], "hover_tip_x_m": align_tip[0], "hover_tip_z_m": align_tip[2],
               "first_hook_contact_s": float(raw["time"][contact[0]]) if len(contact) else None,
               "early_contact_before_hover": bool(len(contact) and raw["time"][contact[0]] < nominal_gate_start),
               "peak_pre_hover_tip_x_m": float(raw["tip"][raw["time"] <= nominal_gate_start, 0].max()),
               "peak_pre_hover_tip_vx_mps": float(raw["tip_vel"][raw["time"] <= nominal_gate_start, 0].max()),
               "timeout": bool(raw["alignment_timeout"])}
        previous = candidates.get(filename.name)
        if previous:
            for key in ("hover_gate_position_reached", "hover_gate_speed_reached", "hover_gate_both_reached"):
                row[key] = previous[key]
        else:
            ctrl = np.flatnonzero((raw["time"] >= nominal_gate_start - 1e-12) &
                                  (np.arange(len(raw["time"])) % round(CONTROL_DT / STEP) == 0))
            aligned = np.linalg.norm(raw["tip"][ctrl] - align_tip, axis=1) <= .005
            slow = np.linalg.norm(raw["tip_vel"][ctrl], axis=1) <= .03
            row.update(hover_gate_position_reached=np.any(aligned), hover_gate_speed_reached=np.any(slow),
                       hover_gate_both_reached=np.any(aligned & slow))
            save(output / "raw" / "old_nominal_hover_clearance.npz", replay_clearance(model, raw, end))
        rows.append(row)
    write_rows(output / "previous_hover_audit.csv", rows)


def union_rows(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    write_rows(path, [{key: row.get(key) for key in keys} for row in rows])


def preflight(output):
    if mujoco.__version__ != "2.1.5":
        raise ValueError("Use the original MuJoCo 2.1.5 environment")
    output.mkdir(parents=True, exist_ok=False)
    for name in ("raw", "models", "reference"):
        (output / name).mkdir()
    protocol = {
        "range_m": 1., "speed_mps": SPEED, "terminal_acceleration_mps2": 0.,
        "approach_duration_s": TP, "step_s": STEP, "control_dt_s": CONTROL_DT, "solref": [TAU, 1],
        "source_scene_sha256": sha256(REVISED_SCENE), "sample_sha256": sha256(PREVIOUS / "paired_samples.csv"),
        "success_protocol": str(PREVIOUS.relative_to(HERE.parent) / "protocol.json"),
        "random_pairs": list(range(1, 11)), "hover_pair_subset": list(range(1, 6)),
        "hover_nominal_approach_s": APPROACH_TIME, "hover_nominal_standoff_m": GOAL_OFFSET,
        "hover_insert_speed_cap_mps": INSERT_SPEED, "hover_seat_speed_cap_mps": SEAT_SPEED,
        "hover_gate": [GATE_POS, GATE_SPEED, GATE_TIMEOUT],
        "minimum_sampled_horizontal_capsule_gap_m": PREFLIGHT_CLEARANCE,
        "maximum_static_and_nominal_hover_penetration_mm": STATIC_MAX_PENETRATION_MM,
        "geometry_path_family": "straight x entry at fixed natural trim and z, then vertical seat; "
                                "seven z offsets, 0.5 mm x entry sampling, root-refined bearing onset",
    }
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    write_rows(output / "paired_samples.csv", read_rows(PREVIOUS / "paired_samples.csv")[:10])
    geometry_versions(output)
    audit_past_hover(compile_tree(open_version(output, "G1")), output)
    geometry_rows, hover_rows = [], []
    for label in RADII:
        print(f"Checking {label}", flush=True)
        root = open_version(output, label)
        setup = experiment_setup(root)
        model, _, target, initial, nominal, full, dense, screen = setup
        found = geometry_path(model, target, nominal, output, label)
        row = {"geometry": label, "entry_bearing_path_found": found is not None,
               "static_pass": False, "nominal_hover_success": False, "geometry_pass": False, "reason": ""}
        if found is None:
            row["reason"] = "No clear entry and upward bearing pose in the checked planar family"
        else:
            route, fixture = found
            row.update(route)
            static = static_test(root, fixture, output, label)
            row.update(static)
            if not static["static_pass"]:
                row["reason"] = "Static support or penetration gate failed"
            else:
                nominal_hover = hover_run(setup, route, output, label)
                hover_rows.append(nominal_hover)
                row["nominal_hover_success"] = nominal_hover["success"]
                row["geometry_pass"] = (nominal_hover["success"] and
                                        nominal_hover["no_pre_insertion_carrier_contact"] and
                                        nominal_hover["max_penetration_full_rollout_mm"] <= STATIC_MAX_PENETRATION_MM)
                if not row["geometry_pass"]:
                    row["reason"] = "Low-speed physical pickup or nominal penetration gate failed"
        geometry_rows.append(row)
        print(row, flush=True)
        save(output / "reference" / f"{label}_initial.npz", nominal)
        for method, key in DYNAMIC.items():
            save(output / "reference" / f"{label}_{method}_dense.npz", dense[key])
            save(output / "reference" / f"{label}_{method}_command.npz", full[method])
    union_rows(output / "geometry_checks.csv", geometry_rows)
    if hover_rows:
        write_rows(output / "hover_nominal.csv", hover_rows)


def repair_hover(output):
    path = output / "geometry_checks.csv"
    original = read_rows(path)
    write_rows(output / "geometry_preflight_initial.csv", original)
    calls = read_rows(output / "hover_nominal.csv")
    configuration = json.loads((output / "protocol.json").read_text())
    g1 = experiment_setup(open_version(output, "G1"))
    shaping = hover_shaping(g1[0], g1[1])
    configuration["revised_hover"] = {"approach_base_duration_s": APPROACH_TIME, **shaping}
    configuration["static_extended_settling_s"] = 9.
    configuration["repair_reason"] = ("The first 4 s trajectory reached the safe waypoint region but retained hook "
                                      "oscillation and a 2.29 mm static vertical tracking drop; modal "
                                      "cancellation is implemented by a three-pulse ZVD shaper.")
    (output / "protocol.json").write_text(json.dumps(configuration, indent=2) + "\n")
    for stored in original:
        label = stored["geometry"]
        if stored["entry_bearing_path_found"] != "True":
            continue
        root = open_version(output, label)
        setup = g1 if label == "G1" else experiment_setup(root)
        if stored["static_pass"] != "True":
            fixture = read_npz(output / f"{label}_bearing_pose.npz")["qpos"]
            stored.update(static_test(root, fixture, output, label, duration=9.))
        if str(stored["static_pass"]) != "True":
            print(f"{label}: static gate remains unresolved", flush=True)
            continue
        result = hover_run(setup, route_from_check(output, label), output, label, shaping=shaping)
        calls.append(result)
        stored["nominal_hover_success"] = result["success"]
        stored["geometry_pass"] = (result["success"] and result["no_pre_insertion_carrier_contact"]
                                   and result["max_penetration_full_rollout_mm"] <= STATIC_MAX_PENETRATION_MM)
        stored["reason"] = "" if stored["geometry_pass"] else (
            result["primary_failure"] or "Safe entry or nominal penetration gate failed")
        print(label, {k: result[k] for k in ("success", "primary_failure", "hover_duration_s",
                     "alignment_tip_error_mm", "first_hook_contact_s", "max_penetration_full_rollout_mm",
                     "pre_insertion_min_full_hook_forward_separation_mm", "total_s")}, flush=True)
        if label == "G1" and stored["geometry_pass"]:
            configuration["accepted_G1_hover_duration_s"] = APPROACH_TIME
        union_rows(path, original)
        union_rows(output / "hover_nominal.csv", calls)
        (output / "protocol.json").write_text(json.dumps(configuration, indent=2) + "\n")


def dynamic_diagnostics(raw, target, result):
    crossing = plane_crossing(raw)
    first = result["first_hook_contact_s"]
    phi = raw["disk_relative_tip"]
    contact_indices = np.flatnonzero(raw["hook_contact"])
    if first is not None:
        k = int(contact_indices[0])
        radial_first = 1000 * np.linalg.norm(phi[k, 1:])
    else:
        radial_first = None
    radial = float(1000 * np.linalg.norm(crossing["disk_relative"][1:])) if crossing else None
    inside = radial <= 1000 * target.radius if crossing else None
    if result["success"]:
        diagnosis = ""
    elif first is None:
        diagnosis = "No hook contact, no measured plane crossing" if crossing is None else (
            "Plane crossing outside effective opening with no hook contact" if not inside
            else "Crossed inside target disk with no hook contact")
    elif crossing is None:
        diagnosis = "Hook collision occurred without a forward target-plane crossing"
    elif not inside and (first is None or crossing["time"] <= first):
        diagnosis = "Outside the effective opening on first crossing before contact"
    elif not inside:
        diagnosis = "Contact preceded the measured crossing outside the effective opening"
    elif result["contact_fraction_final"] <= .8:
        diagnosis = "Crossed inside the target disk, contact lost or intermittent at the end"
    elif not result["height_target_held_final_window"]:
        diagnosis = "Crossed inside the target disk, sustained lift height not achieved"
    else:
        diagnosis = "Crossed inside the target disk, early contact duty or numerical completion insufficient"
    return {
        "observed_mechanism": diagnosis,
        "first_contact_radial_mm": radial_first,
        "first_contact_signed_plane_mm": 1000 * phi[contact_indices[0], 0] if len(contact_indices) else None,
        "any_crossing_time_s": crossing["time"] if crossing else None,
        "any_crossing_radial_mm": radial, "crossed_inside_effective_disk": inside,
        "crossing_before_first_contact": crossing["time"] <= first if crossing and first is not None else None,
        "peak_force_full_rollout_N": np.linalg.norm(raw["contact_force"], axis=1).max(),
        "peak_abs_joint_full_rollout_deg": np.max(abs(np.degrees(raw["alpha"]))),
        "peak_abs_inertial_rod_full_rollout_deg": np.max(abs(np.degrees(raw["beta"]))),
        "cleared_0p10m_any_time": bool(np.max(raw["load_ground_clearance"]) >= .10),
        "final_sustained_hook_contact": result["contact_fraction_final"] > .8,
    }


def route_from_check(output, label):
    r = read_npz(output / f"{label}_bearing_pose.npz")
    return {key: float(r[key]) for key in ("insertion_depth_m", "entry_z_offset_m", "seat_rise_m")}


_WORKER = {}


def batch_init(output):
    protocol = json.loads((output / "protocol.json").read_text())
    if (sha256(REVISED_SCENE) != protocol["source_scene_sha256"] or
            sha256(PREVIOUS / "paired_samples.csv") != protocol["sample_sha256"]):
        raise ValueError("Frozen source changed since preflight")
    _WORKER.update(output=output, cases={}, protocol=protocol,
                   samples={int(r["trial"]): r for r in read_rows(output / "paired_samples.csv")})


def batch_data(label):
    w = _WORKER
    if label not in w["cases"]:
        root = open_version(w["output"], label)
        w["cases"][label] = (experiment_setup(root), root)
    return w["cases"][label]


def dynamic_job(job):
    label, method, number = job
    w = _WORKER
    output = w["output"]
    setup, _ = batch_data(label)
    if method == "hover":
        route = route_from_check(output, label)
        duration = w["protocol"]["accepted_G1_hover_duration_s"]
        return hover_run(setup, route, output, label, w["samples"][number], duration,
                         w["protocol"].get("revised_hover"))
    model, geometry, target, _, nominal, full, _, screen = setup
    identifier = f"{label}_{method}_{number:02d}_dynamic.npz"
    raw = simulate(model, geometry, nominal, full[method], None, contacts(), w["samples"].get(number))
    save(output / "raw" / identifier, raw)
    result = trial_metrics(raw, number, method, identifier)
    result.update(dynamic_diagnostics(raw, target, result),
                  geometry=label, effective_radius_mm=1000 * target.radius,
                  nominal_com_terminal_vx_mps=full[method]["com_vel"][len(full[method]["time"])-1, 0],
                  reference_feasible=screen[method]["feasible"],
                  paired_trial_seed=w["samples"][number]["child_seed"] if number else "")
    return result


def nominal_tracking_job(job):
    label, method, _ = job
    setup, root = batch_data(label)
    _, geometry, target, _, nominal, full, dense, _ = setup
    model = compile_tree(root, mode="no_contact")
    full_plan = full[method]
    count = round((TP + .15) / CONTROL_DT) + 1
    plan = {**full_plan, **{f"com_{k}": full_plan[f"com_{k}"][:count] for k in ("pos", "vel", "acc")}}
    raw = rollout(model, geometry, nominal, plan, False)
    name = f"{label}_{method}_00_tracking.npz"
    save(_WORKER["output"] / "raw" / name, raw)
    measures = tracking_metrics(raw, dense[DYNAMIC[method]], full_plan,
                                {"geometry": label, "method": method, "tp_s": TP,
                                 "source": name, "effective_radius_mm": 1000 * target.radius})
    measures["crossing_inside_effective_disk"] = (measures["crossing_radial_mm"] <= 1000 * target.radius
                                                 if measures["crossed"] else None)
    if measures["crossed"]:
        measures["crossing_tip_speed_mps"] = np.linalg.norm(plane_crossing(raw)["velocity"])
    return measures


def run_batch(output, workers):
    geometry = {r["geometry"]: r for r in read_rows(output / "geometry_checks.csv")}
    protocol = json.loads((output / "protocol.json").read_text())
    checks, run = [], []
    batch_init(output)
    for label, entry in geometry.items():
        setup, _ = batch_data(label)
        for method, screen in setup[-1].items():
            allowed = entry["geometry_pass"] == "True" and screen["feasible"]
            checks.append({"geometry": label, **screen, "run": allowed,
                           "skip_reason": "" if allowed else entry["reason"] or screen["reason"]})
            if allowed:
                run.append((label, method))
    union_rows(output / "reference_screen.csv", checks)
    if not run:
        return
    jobs = [(label, method, 0) for label, method in run]
    paired = [(label, method, i) for label, method in run for i in range(1, 11)]
    hover = ([("G1", "hover", i) for i in range(1, 6)] if geometry["G1"]["geometry_pass"] == "True"
             and protocol.get("accepted_G1_hover_duration_s") is not None else [])
    with ProcessPoolExecutor(max_workers=workers, initializer=batch_init, initargs=(output,)) as pool:
        nominal_tracking = list(pool.map(nominal_tracking_job, jobs))
        union_rows(output / "nominal_tracking.csv", nominal_tracking)
        nominal_dynamic = list(pool.map(dynamic_job, jobs))
        write_rows(output / "nominal_dynamic.csv", nominal_dynamic)
        print(f"{len(jobs)} nominal no-contact and dynamic pairs complete", flush=True)
        paired_rows = list(pool.map(dynamic_job, paired))
        write_rows(output / "paired_dynamic.csv", paired_rows)
        if hover:
            hover_rows = list(pool.map(dynamic_job, hover))
            write_rows(output / "hover_paired.csv", hover_rows)
    print(f"{len(paired)} paired dynamic and {len(hover)} hover runs complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("action", choices=("preflight", "hover-repair", "trials"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.action == "preflight":
        preflight(args.output)
    elif args.action == "hover-repair":
        repair_hover(args.output)
    else:
        run_batch(args.output, args.workers)
