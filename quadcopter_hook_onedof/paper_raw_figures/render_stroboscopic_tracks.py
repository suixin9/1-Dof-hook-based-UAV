"""Project the measured Phase 2.4 tracks onto the archived side-view montage."""

from io import BytesIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import patheffects, pyplot as plt
import numpy as np
from PIL import Image

from render_animations import ARCHIVE, HEIGHT, MODEL, VIEWS, WIDTH, Replay, sample_frames


DIRECTORY = Path(__file__).resolve().parent / "animations"
SOURCE = DIRECTORY / "ht_side_stroboscopic_10frames_even_spacing.png"
OUTPUT = SOURCE.with_name(SOURCE.stem + "_with_tracks")
TRACKS = (("com", "#086bb5"), ("tip", "#d8600e"))


def project_tracks():
    with np.load(ARCHIVE) as archive:
        _, samples = sample_frames(archive["time"])
        poses = archive["qpos"][samples]
        xyz = np.stack([archive[key] for key, _ in TRACKS])
    replay = Replay(MODEL)
    try:
        camera = replay.fixed_camera(replay.swept_points(poses), *VIEWS["side_view"])
        basis, half_fov = replay.projection(camera)
        eye = np.mean([replay.scene.camera[i].pos for i in (0, 1)], axis=0)
        view = (xyz - eye) @ basis
        if np.any(view[..., 2] <= 0.):
            raise ValueError("Part of a measured trajectory is behind the archived camera")
        normalized = view[..., :2] / (view[..., 2:3] * half_fov)
        if np.any(np.abs(normalized) >= 1.):
            raise ValueError("Part of a measured trajectory lies outside the archived image")
        return (1. + normalized * [1., -1.]) * [WIDTH / 2, HEIGHT / 2]
    finally:
        replay.close()


def main():
    with Image.open(SOURCE) as background:
        if background.size != (WIDTH, HEIGHT):
            raise ValueError("The original montage must match the archived camera viewport")
        image = np.asarray(background.convert("RGB"))
    tracks = project_tracks()
    width_in = 88. / 25.4
    with matplotlib.rc_context({"path.simplify": False}):
        figure = plt.figure(figsize=(width_in, width_in * HEIGHT / WIDTH), frameon=False)
        axes = figure.add_axes([0., 0., 1., 1.])
        backdrop = axes.imshow(image, extent=(0, WIDTH, HEIGHT, 0), interpolation="none")
        axes.set(xlim=(0, WIDTH), ylim=(HEIGHT, 0))
        axes.set_axis_off()
        for xy, (_, color) in zip(tracks, TRACKS):
            line, = axes.plot(*xy.T, lw=1.05, color=color, solid_capstyle="round", zorder=3)
            line.set_path_effects([patheffects.Stroke(linewidth=1.8, foreground="white"), patheffects.Normal()])
        figure.savefig(OUTPUT.with_suffix(".pdf"))
        backdrop.set_visible(False)
        strokes = BytesIO()
        figure.savefig(strokes, format="png", transparent=True, dpi=(WIDTH + .001) / width_in)
        with Image.open(strokes) as overlay:
            Image.alpha_composite(Image.fromarray(image).convert("RGBA"), overlay.convert("RGBA")).convert(
                "RGB").save(OUTPUT.with_suffix(".png"))
        plt.close(figure)


if __name__ == "__main__":
    main()
