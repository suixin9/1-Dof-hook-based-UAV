"""Geometry and forward kinematics for the Phase 1 MuJoCo scene."""
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import linprog
from scipy.spatial.transform import Rotation


ASSETS = Path(__file__).resolve().parents[1] / "assets"
REVISED_SCENE = ASSETS / "hook_scenario_phase1.xml"
LEGACY_SCENE = ASSETS / "hook_scenario.xml"
VERTICAL = np.array([0.0, 0.0, 1.0])


def object_id(model, kind, name):
    obj_type = getattr(mujoco.mjtObj, f"mjOBJ_{kind.upper()}")
    index = mujoco.mj_name2id(model, obj_type, name)
    if index < 0:
        raise ValueError(f"Missing MuJoCo {kind} {name}")
    return index


def load_scene(collisions=True, timestep=0.001):
    if collisions:
        model = mujoco.MjModel.from_xml_path(str(REVISED_SCENE))
    else:
        # Body-pair exclusions preserve hook–floor and load–floor collision.
        exclusions = "".join(
            f'<exclude body1="{hook}" body2="{load}"/>'
            for hook in ("rod", "hook0") for load in ("hook1", "load1")
        )
        xml = REVISED_SCENE.read_text().replace(
            "</mujoco>", f"<contact>{exclusions}</contact></mujoco>"
        )
        meshes = {file.name: file.read_bytes() for file in ASSETS.glob("*.stl")}
        model = mujoco.MjModel.from_xml_string(xml, meshes)
    model.opt.timestep = timestep
    return model


def capsules(model, data, body_id):
    """Return world-space [endpoint 0, endpoint 1, radius] for the compiled capsules."""
    geom_ids = np.flatnonzero(
        (model.geom_bodyid == body_id) & (model.geom_type == mujoco.mjtGeom.mjGEOM_CAPSULE)
    )
    axes = data.geom_xmat[geom_ids].reshape(-1, 3, 3)[:, :, 2]
    radii, half_lengths = model.geom_size[geom_ids, :2].T
    offsets = half_lengths[:, None] * axes
    return data.geom_xpos[geom_ids] - offsets, data.geom_xpos[geom_ids] + offsets, radii


def tip_velocity(model, data, site):
    jacobian = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jacobian, None, site)
    return jacobian @ data.qvel


@dataclass(frozen=True)
class HookGeometry:
    length: float
    pivot_offset: np.ndarray
    tip_offset: np.ndarray
    axis: np.ndarray
    hanging_mass: float

    @classmethod
    def measure(cls, model):
        q = object_id(model, "site", "drone_cog")
        j = object_id(model, "site", "hook_joint_center")
        e = object_id(model, "site", "rod_end")
        h = object_id(model, "site", "hook0_tip")
        hinge = object_id(model, "joint", "hook_hinge")
        rod, hook = object_id(model, "body", "rod"), object_id(model, "body", "hook0")
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        drone = object_id(model, "body", "drone")
        body_frame = data.xmat[drone].reshape(3, 3)
        joint_to_end = body_frame.T @ (data.site_xpos[e] - data.site_xpos[j])
        if not np.allclose(joint_to_end, -np.linalg.norm(joint_to_end) * VERTICAL):
            raise ValueError("The zero-angle rod must point along body -z")
        np.testing.assert_allclose(data.site_xpos[q], data.xipos[drone], atol=1e-12)
        return cls(
            np.linalg.norm(joint_to_end),
            body_frame.T @ (data.site_xpos[j] - data.xipos[drone]),
            body_frame.T @ (data.site_xpos[h] - data.site_xpos[e]),
            body_frame.T @ data.xaxis[hinge],
            float(sum(model.body_mass[[rod, hook]])),
        )

    def tip_state(self, position, rotation, velocity, acceleration, omega, omega_dot,
                  alpha, alpha_dot, alpha_ddot):
        """Tip position, velocity, acceleration. Angular derivatives are body-frame."""
        r = Rotation.from_rotvec(self.axis * alpha).apply(
            -self.length * VERTICAL + self.tip_offset
        )
        r_alpha = np.cross(self.axis, r)
        relative_velocity = r_alpha * alpha_dot
        relative_acceleration = (
            r_alpha * alpha_ddot + np.cross(self.axis, r_alpha) * alpha_dot ** 2
        )
        offset = self.pivot_offset + r
        return (
            position + rotation @ offset,
            velocity + rotation @ (np.cross(omega, offset) + relative_velocity),
            acceleration + rotation @ (
                np.cross(omega_dot, offset) + np.cross(omega, np.cross(omega, offset))
                + 2 * np.cross(omega, relative_velocity) + relative_acceleration
            ),
        )


@dataclass(frozen=True)
class TargetDisk:
    center: np.ndarray
    basis: np.ndarray
    normal: np.ndarray
    radius: float
    normal_tolerance: float
    opening_radius: float
    tip_radius: float

    @classmethod
    def measure(cls, model, data):
        """Inscribed disk of the aperture formed by capsule axes and a mouth chord."""
        body = object_id(model, "body", "hook1")
        frame = data.xmat[body].reshape(3, 3)
        normal, *axes = frame.T
        basis = np.column_stack(axes)
        origin = data.xpos[body]
        start, end, radii = capsules(model, data, body)
        tip_radius = model.geom_size[object_id(model, "geom", "drone_hook_4"), 0]
        a, b = (start - origin) @ basis, (end - origin) @ basis
        # The mouth chord joins the exposed arc end to the top of the stem.
        # Capsule 2 overlaps capsule 1. Its physical clearance is checked below.
        arc = [1, 3, 4, 5, 6, 7]
        mouth_end = a[-1] if a[-1, 0] < b[-1, 0] else b[-1]
        chord_start = a[0] if a[0, 1] > b[0, 1] else b[0]
        left = np.vstack((a[arc], mouth_end))
        right = np.vstack((b[arc], chord_start))
        tangents = right - left
        outward = tangents[:, [1, 0]] * np.array([1.0, -1.0])
        outward /= np.linalg.norm(outward, axis=1, keepdims=True)
        interior = np.mean(np.vstack((a[arc], b[arc])), axis=0)
        outward *= np.where(np.sum(outward * (interior - left), axis=1) > 0, -1, 1)[:, None]
        bounds = np.sum(outward * left, axis=1)
        # Keep the center in the payload's y=0 plane for the planar pickup.
        fit = linprog([0, -1], A_ub=np.column_stack((outward[:, 1], np.ones(len(bounds)))),
                      b_ub=bounds - max(radii), bounds=[(None, None), (0, None)],
                      method="highs")
        if not fit.success:
            raise ValueError(f"No inscribed aperture disk: {fit.message}")
        local = np.array([0.0, fit.x[0]])
        edges = b - a
        fractions = np.clip(np.sum((local - a) * edges, axis=1) /
                            np.sum(edges * edges, axis=1), 0, 1)
        clearance = np.linalg.norm(local - (a + fractions[:, None] * edges), axis=1) - radii
        opening_radius = min(float(fit.x[1]), float(min(clearance)))
        if opening_radius <= tip_radius:
            raise ValueError("The rounded drone tip does not fit in the payload aperture")
        return cls(origin + basis @ local, basis, normal, opening_radius - tip_radius,
                   float(min(min(radii), tip_radius)), opening_radius, float(tip_radius))

    def candidates(self, initial_tip, travel_axis):
        """Intersect the disk with the vertical flight plane and sample its interior."""
        flight_normal = np.cross(VERTICAL, travel_axis)
        flight_normal /= np.linalg.norm(flight_normal)
        if abs(flight_normal @ (self.center - initial_tip)) > 1e-10:
            raise ValueError("The center is outside the planar hook workspace")
        direction = np.cross(self.normal, flight_normal)
        norm = np.linalg.norm(direction)
        if norm < 1e-10:
            direction = VERTICAL
        else:
            direction /= norm
        return self.center + np.array([0, -0.5, 0.5])[:, None] * self.radius * direction
