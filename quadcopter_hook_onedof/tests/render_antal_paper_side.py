"""Render fixed-camera MP4s and lossless frames from the three nominal paper trials."""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image

from export_paper_final_grasping import read_rows
from run_antal_hover_paper_trials import OUTPUT as SOURCE, RING, ROOT
from run_paper_final_grasping import sha256
from quadcopter_hook_onedof.paper_raw_figures.render_animations import FPS, HEIGHT, WIDTH, VIEWS, Replay, encoder


OUTPUT = ROOT / "tests/results/g3_closed_ring_paper_release_20261208"
METHOD_FILES = {"hover": "com_with_hovering", "com": "com_without_hovering", "ht": "hook_tip_without_hovering"}


def frame_indices(times):
    playback = np.arange(int(np.ceil(times[-1] * FPS - 1e-9)) + 1) / FPS
    wanted = np.minimum(playback, times[-1])
    right = np.clip(np.searchsorted(times, wanted), 1, len(times) - 1)
    left = right - 1
    indices = np.where(wanted - times[left] <= times[right] - wanted, left, right)
    assert indices[0] == 0 and indices[-1] == len(times) - 1
    return playback, indices


def save_frame(path, pixels):
    Image.fromarray(pixels).save(path, compress_level=2)


def render(replay, camera, ffmpeg, path, poses, mapping):
    folder = path.parent / "frames" / path.stem
    folder.mkdir(parents=True, exist_ok=False)
    partial = path.with_suffix(".partial.mp4")
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
               "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(FPS), "-i", "-", "-an",
               "-c:v", "libx264", "-threads", "4", "-preset", "fast", "-crf", "17", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(partial)]
    pending = []
    with subprocess.Popen(command, stdin=subprocess.PIPE) as movie, ThreadPoolExecutor(max_workers=4) as writers:
        for index, pose in enumerate(poses):
            frame = replay.raster(pose, camera).copy()
            movie.stdin.write(frame.tobytes())
            pending.append(writers.submit(save_frame, folder / f"{index:06d}.png", frame))
            if len(pending) >= 8:
                pending.pop(0).result()
            if (index + 1) % 120 == 0:
                print(f"{path.stem}: {index+1}/{len(poses)}", flush=True)
        movie.stdin.close()
        if movie.wait():
            raise RuntimeError(f"FFmpeg failed while creating {path.name}")
        for task in pending:
            task.result()
    partial.replace(path)
    with (folder / "frame_times.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("frame_file", "frame_index", "video_time_s", "saved_sample_index", "simulation_time_s"))
        writer.writerows((f"{i:06d}.png", i, *row) for i, row in enumerate(zip(*mapping)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--ffmpeg", type=Path)
    options = parser.parse_args()
    ffmpeg = encoder(options.ffmpeg)
    protocol = json.loads((SOURCE / "protocol.json").read_text())
    assert sha256(RING) == protocol["ring_sha256"]
    videos = options.output / "animations"
    videos.mkdir(parents=True, exist_ok=False)
    recordings = {}
    for row in read_rows(SOURCE / "nominal.csv"):
        source = (SOURCE / row["source_npz"]).resolve()
        with np.load(source) as archive:
            time = archive["time"]
            playback, indices = frame_indices(time)
            poses = archive["qpos"][indices]
        recordings[row["method_key"]] = (poses, (playback, indices, time[indices]), source)
    replay = Replay(RING)
    try:
        points = replay.swept_points(np.concatenate([entry[0] for entry in recordings.values()]))
        camera = replay.fixed_camera(points, *VIEWS["side_view"])
        settings = {"resolution": [WIDTH, HEIGHT], "fps": FPS, "field_of_view_deg": replay.model.vis.global_.fovy,
                    "camera_distance_m": camera.distance, "camera_lookat_m": camera.lookat.tolist(),
                    "camera_azimuth_deg": camera.azimuth, "camera_elevation_deg": camera.elevation,
                    "source_rule": "The archived unperturbed nominal run for each method"}
        for key, (poses, mapping, source) in recordings.items():
            target = videos / f"{METHOD_FILES[key]}_side.mp4"
            render(replay, camera, ffmpeg, target, poses, mapping)
            settings[key] = {"source": str(source.relative_to(ROOT)), "source_sha256": sha256(source),
                             "frames": len(poses), "simulation_end_s": float(mapping[2][-1])}
        assert replay.data.time == 0.
    finally:
        replay.close()
    (videos / "camera_and_sources.json").write_text(json.dumps(settings, indent=2) + "\n")


if __name__ == "__main__":
    main()
