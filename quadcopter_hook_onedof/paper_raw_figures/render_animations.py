"""Render two full-speed camera views from saved MuJoCo poses."""
import argparse
import csv
from itertools import product
from pathlib import Path
import shutil
import subprocess

import mujoco
import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ARCHIVE = ROOT / "tests/results/phase24_maneuver_20261206/dynamic/d0.75_a0_HT-PVA_0.5ms.npz"
MODEL = ROOT / "assets/hook_scenario_phase1.xml"
WIDTH, HEIGHT, FPS = 1920, 1080, 60
VIEWS = {"side_view": (90.0, -3.0), "perspective_view": (119.0, -10.0)}
CORNERS = np.array(list(product((-1, 1), repeat=3)))


def encoder(explicit):
    if explicit is not None:
        return str(explicit)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        return ffmpeg
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
    except ImportError as error:
        raise RuntimeError("Provide FFmpeg on PATH, via --ffmpeg, or install imageio-ffmpeg") from error
    return get_ffmpeg_exe()


def sample_frames(time):
    last_frame = round((time[-1] - time[0]) * FPS)
    playback = np.arange(last_frame + 1) / FPS
    wanted = time[0] + playback
    right = np.clip(np.searchsorted(time, wanted), 1, len(time) - 1)
    left = right - 1
    indices = np.where(wanted - time[left] <= time[right] - wanted, left, right)
    assert indices[0] == 0 and indices[-1] == len(time) - 1
    return playback, indices


def configure_visuals(model):
    model.vis.global_.offwidth = WIDTH
    model.vis.global_.offheight = HEIGHT
    model.vis.global_.fovy = 34
    floor = model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE
    floor_materials = model.geom_matid[floor].copy()
    model.geom_matid[:] = -1
    model.geom_rgba[:] = [0.095, 0.095, 0.095, 1]
    model.geom_matid[floor] = floor_materials
    model.geom_rgba[floor] = [1, 1, 1, 1]
    for material in np.unique(floor_materials[floor_materials >= 0]):
        texture = model.mat_texid[material]
        if texture >= 0:
            start = model.tex_adr[texture]
            size = 3 * model.tex_width[texture] * model.tex_height[texture]
            pixels = model.tex_rgb[start:start + size].reshape(-1, 3)
            intensity = pixels.mean(axis=1)
            pixels[:] = np.where(intensity > intensity.mean(), 168, 138)[:, None]
    for texture in np.flatnonzero(model.tex_type == mujoco.mjtTexture.mjTEXTURE_SKYBOX):
        start = model.tex_adr[texture]
        size = 3 * model.tex_width[texture] * model.tex_height[texture]
        model.tex_rgb[start:start + size] = 255
    model.vis.headlight.ambient[:] = 0.26
    model.vis.headlight.diffuse[:] = 0.36
    model.vis.headlight.specular[:] = 0.12
    model.light_directional[:] = 1
    model.light_ambient[:] = 0.10
    model.light_diffuse[:] = 0.55
    model.light_specular[:] = 0.18


def local_geometry_corners(model):
    """Conservative bounds for all rendered non-floor geometry."""
    local = {}
    for geom, kind in enumerate(model.geom_type):
        size = model.geom_size[geom]
        if kind == mujoco.mjtGeom.mjGEOM_PLANE:
            continue
        if kind == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = model.geom_dataid[geom]
            start = model.mesh_vertadr[mesh]
            vertices = model.mesh_vert[start:start + model.mesh_vertnum[mesh]]
            lo, hi = vertices.min(axis=0), vertices.max(axis=0)
            local[geom] = (lo + hi) / 2 + CORNERS * (hi - lo) / 2
        elif kind == mujoco.mjtGeom.mjGEOM_BOX:
            local[geom] = CORNERS * size
        elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
            local[geom] = CORNERS * [size[0], size[0], size[1]]
        elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
            local[geom] = CORNERS * [size[0], size[0], size[1] + size[0]]
        else:
            raise ValueError(f"Unexpected rendered geom type: {kind}")
    return local


class Replay:
    def __init__(self, model_path):
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        configure_visuals(self.model)
        self.data = mujoco.MjData(self.model)
        self.options = mujoco.MjvOption()
        self.options.sitegroup[:] = 0
        self.options.frame = mujoco.mjtFrame.mjFRAME_NONE
        self.scene = mujoco.MjvScene(self.model, maxgeom=256)
        self.rect = mujoco.MjrRect(0, 0, WIDTH, HEIGHT)
        self.context_gl = mujoco.GLContext(WIDTH, HEIGHT)
        self.context_gl.make_current()
        self.context_mjr = mujoco.MjrContext(self.model, mujoco.mjtFontScale.mjFONTSCALE_100)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self.context_mjr)
        self.pixels = np.empty((HEIGHT, WIDTH, 3), dtype=np.uint8)

    def close(self):
        self.context_mjr.free()
        self.context_gl.free()

    def set_pose(self, qpos):
        self.data.qpos[:] = qpos
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_camlight(self.model, self.data)

    def update(self, camera):
        mujoco.mjv_updateScene(self.model, self.data, self.options, None, camera,
                               mujoco.mjtCatBit.mjCAT_ALL, self.scene)
        for flag in (mujoco.mjtRndFlag.mjRND_FOG, mujoco.mjtRndFlag.mjRND_HAZE,
                     mujoco.mjtRndFlag.mjRND_REFLECTION):
            self.scene.flags[flag] = 0
        self.scene.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = 1

    def swept_points(self, poses):
        local = local_geometry_corners(self.model)
        snapshots = []
        for pose in poses:
            self.set_pose(pose)
            corners = np.concatenate([
                self.data.geom_xpos[g] + vertices @ self.data.geom_xmat[g].reshape(3, 3).T
                for g, vertices in local.items()
            ])
            snapshots.append(corners)
        return np.stack(snapshots)

    def projection(self, camera):
        self.update(camera)
        view = self.scene.camera[0]
        forward = np.array(view.forward, dtype=float)
        up = np.array(view.up, dtype=float)
        right = np.cross(forward, up)
        basis = np.column_stack((right, up, forward))
        half_fov_y = (view.frustum_top - view.frustum_bottom) / (2 * view.frustum_near)
        half_fov = half_fov_y * np.array([WIDTH / HEIGHT, 1.0])
        return basis, half_fov

    def fixed_camera(self, points, azimuth, elevation):
        points = points.reshape(-1, 3)
        camera = mujoco.MjvCamera()
        camera.azimuth, camera.elevation = azimuth, elevation
        center = (points.min(axis=0) + points.max(axis=0)) / 2
        camera.lookat[:] = center
        camera.distance = 3
        basis, half_fov = self.projection(camera)
        local = (points - center) @ basis
        offset = (local[:, :2].min(axis=0) + local[:, :2].max(axis=0)) / 2
        camera.lookat[:] = center + basis[:, :2] @ offset
        offset_points = local[:, :2] - offset
        required = abs(offset_points) / (0.88 * half_fov) - local[:, 2:3]
        camera.distance = float(required.max())
        self.update(camera)
        eye = np.mean([self.scene.camera[i].pos for i in (0, 1)], axis=0)
        projected = (points - eye) @ basis
        assert np.all(projected[:, 2] > 0)
        filled = abs(projected[:, :2] / projected[:, 2:3]) / half_fov
        assert filled.max() < 0.90, "Saved geometry would approach the frame boundary"
        return camera

    def perspective_camera(self, points, azimuth, elevation):
        camera = mujoco.MjvCamera()
        camera.azimuth, camera.elevation = azimuth, elevation
        camera.distance = 3
        basis, _ = self.projection(camera)
        local = points @ basis
        centers = ((local.min(axis=1) + local.max(axis=1)) / 2) @ basis.T
        camera = self.fixed_camera(points - centers[:, None, :], azimuth, elevation)
        return camera, centers + camera.lookat

    def raster(self, qpos, camera):
        self.set_pose(qpos)
        self.update(camera)
        mujoco.mjr_render(self.rect, self.scene, self.context_mjr)
        mujoco.mjr_readPixels(self.pixels, None, self.rect, self.context_mjr)
        return self.pixels[::-1]

    def movie(self, path, poses, camera, ffmpeg, lookats=None, *, crop=None):
        left, top, right, bottom = (0, 0, WIDTH, HEIGHT) if crop is None else crop
        temp = path.with_name(f"{path.stem}.partial.mp4")
        command = [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
            "-pixel_format", "rgb24", "-video_size", f"{right - left}x{bottom - top}", "-framerate", str(FPS),
            "-i", "-", "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "17",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temp),
        ]
        try:
            with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
                for index, pose in enumerate(poses):
                    if lookats is not None:
                        camera.lookat[:] = lookats[index]
                    frame = self.raster(pose, camera)[top:bottom, left:right]
                    process.stdin.write(frame.tobytes())
                    if (index + 1) % FPS == 0:
                        print(f"{path.stem}: {index + 1}/{len(poses)} frames", flush=True)
                process.stdin.close()
                code = process.wait()
                if code:
                    raise RuntimeError(f"FFmpeg exited with code {code}")
            temp.replace(path)
        finally:
            if temp.exists():
                temp.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ARCHIVE)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--ffmpeg", type=Path)
    options = parser.parse_args()
    ffmpeg = encoder(options.ffmpeg)
    with np.load(options.source) as recording:
        time = recording["time"]
        playback, indices = sample_frames(time)
        poses = recording["qpos"][indices]
    for directory in ("animations", "raw_data"):
        (options.output / directory).mkdir(parents=True, exist_ok=True)
    replay = Replay(options.model)
    try:
        points = replay.swept_points(poses)
        for view, angles in VIEWS.items():
            if view == "side_view":
                camera, lookats = replay.fixed_camera(points, *angles), None
            else:
                camera, lookats = replay.perspective_camera(points, *angles)
            replay.movie(options.output / "animations" / f"ht_{view}.mp4", poses, camera, ffmpeg, lookats)
        assert replay.data.time == 0.0
    finally:
        replay.close()
    with (options.output / "raw_data" / "animation_frame_times.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("frame_index", "video_time_s", "saved_sample_index", "simulation_time_s"))
        writer.writerows(zip(range(len(indices)), playback, indices, time[indices]))


if __name__ == "__main__":
    main()
