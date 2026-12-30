"""Replace only the G3 payload hook with a ring and replay two CoM references."""

import argparse
from copy import deepcopy
from pathlib import Path
from xml.etree import ElementTree as ET
import os

import mujoco
import numpy as np

from export_paper_final_grasping import read_rows, write_rows
from run_g3_disturbed_grasping import OUTPUT as DISTURBED, metrics
from run_hook_aperture_validation import (
    OUTPUT as APERTURE, at_rest, contacts, format_vector, open_version, save,
)
from run_paper_final_grasping import simulate
from quadcopter_hook_onedof.planning.phase1_geometry import (
    ASSETS, HookGeometry, TargetDisk, capsules, object_id,
)
from quadcopter_hook_onedof.tests.run_phase21_contact import read_npz


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "tests/results/g3_closed_ring_quickcheck_20261208"
SECTIONS = 16
TUBE_RADIUS = .005
INNER_RADIUS = .010


def ring_model(output, target):
    root = open_version(APERTURE, "G3")
    root.set("model", "G3_payload_closed_ring")
    body = root.find(".//body[@name='hook1']")
    center = np.fromstring(body.find("site").get("pos"), sep=" ")
    stem, *arc = body.findall("geom")
    for geom in arc:
        body.remove(geom)
    angle = np.arange(SECTIONS + 1) * (2 * np.pi / SECTIONS)
    # Choose the vertex radius so the capsule chords leave a 20 mm clear bore.
    radius = (INNER_RADIUS + TUBE_RADIUS) / np.cos(np.pi / SECTIONS)
    points = center + radius * np.column_stack((np.zeros_like(angle), np.sin(angle), -np.cos(angle)))
    points[-1] = points[0]
    stem.set("fromto", format_vector(np.r_[0., 0., 0., points[0]]))
    ring_names = [f"payload_ring_{i:02d}" for i in range(SECTIONS)]
    for name, a, b in zip(ring_names, points, points[1:]):
        ET.SubElement(body, "geom", name=name, type="capsule", size=str(TUBE_RADIUS),
                      mass="0", fromto=format_vector(np.r_[a, b]))
    group = root.find("contact")
    carrier_names = [g.get("name") for g in root.findall(".//body[@name='hook0']/geom")]
    template = {p.get("geom1"): deepcopy(p) for p in group if p.get("geom2") == stem.get("name")}
    for pair in list(group):
        if pair.get("geom2") != stem.get("name"):
            group.remove(pair)
    for craft in carrier_names:
        for ring in ring_names:
            pair = deepcopy(template[craft])
            pair.set("geom2", ring)
            group.append(pair)
    root.find("compiler").set("meshdir", os.path.relpath(ASSETS, output))
    if hasattr(ET, "indent"):
        ET.indent(root)
    path = output / "G3_payload_ring.xml"
    ET.ElementTree(root).write(path, encoding="unicode")
    model = mujoco.MjModel.from_xml_path(str(path))
    state = at_rest(model)
    center_world = state.site_xpos[object_id(model, "site", "capture_center")]
    np.testing.assert_array_equal(center_world, target.center)
    start, stop, radii = capsules(model, state, object_id(model, "body", "hook1"))
    edge = stop - start
    t = np.clip(np.sum((center_world - start) * edge, axis=1) / np.sum(edge**2, axis=1), 0., 1.)
    inner = np.min(np.linalg.norm(start + edge * t[:, None] - center_world, axis=1) - radii)
    np.testing.assert_allclose(inner, INNER_RADIUS, atol=1e-13, rtol=0)
    return model


def main(output):
    output.mkdir(parents=True, exist_ok=False)
    original = mujoco.MjModel.from_xml_path(str(APERTURE / "models/G3.xml"))
    target = TargetDisk.measure(original, at_rest(original))
    model = ring_model(output, target)
    for field in ("body_mass", "body_ipos", "body_iquat", "body_inertia", "dof_damping", "qpos0"):
        np.testing.assert_array_equal(getattr(model, field), getattr(original, field))
    np.testing.assert_array_equal(model.pair_solref, np.tile(original.pair_solref[0], (model.npair, 1)))
    geometry = HookGeometry.measure(model)
    samples = [
        ("A3_05", DISTURBED / "raw/A3_05_com_0.5ms.npz", DISTURBED / "references/A3_05_com.npz"),
        ("nominal", APERTURE / "raw/G3_com_00_dynamic.npz", APERTURE / "reference/G3_com_command.npz"),
    ]
    result = []
    for case, trace, plan in samples:
        before = read_npz(trace)
        initial = {name: before[f"initial_{key}"] for name, key in
                   (("qpos", "qpos"), ("qvel", "qvel"), ("control", "ctrl"))}
        ref = read_npz(plan)
        after = simulate(model, geometry, initial, ref, None, contacts(), None, record_all_contacts=True)
        np.testing.assert_array_equal(before["qpos"][0], after["qpos"][0])
        np.testing.assert_array_equal(before["qvel"][0], after["qvel"][0])
        for key in ("com_pos", "com_vel", "com_acc"):
            np.testing.assert_array_equal(before[f"ref_{key}"], after[f"ref_{key}"])
        path = output / f"ring_{case}_com.npz"
        save(path, after)
        for shape, raw, source in (("open_G3", before, trace), ("closed_ring", after, path)):
            r = metrics(raw, {"trial": 5 if case == "A3_05" else 0}, "com",
                        str(source.relative_to(ROOT)), target, None, model.opt.timestep)
            result.append({"case": case, "shape": shape, **r})
            print(case, shape, r["success"], r["max_payload_clearance_m"], r["failure_flags"], flush=True)
    write_rows(output / "comparison.csv", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    main(parser.parse_args().output.resolve())
