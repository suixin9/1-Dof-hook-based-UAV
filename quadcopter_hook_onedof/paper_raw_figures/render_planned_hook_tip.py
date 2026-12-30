"""Draw the nominal Phase 2.4 hook-tip path on the initial airborne frame."""

import matplotlib
matplotlib.use("Agg")
from matplotlib import patheffects, pyplot as plt
import numpy as np

from render_animations import ARCHIVE, HEIGHT, MODEL, VIEWS, WIDTH, Replay, sample_frames


REFERENCE = ARCHIVE.parents[1] / "reference" / "d0.75_a0_HT-PVA.npz"
OUTPUT = MODEL.parents[1] / "paper_raw_figures" / "animations" / "ht_planned_hook_tip_side_closeup"


def nominal_tip_path():
    with np.load(REFERENCE) as reference:
        approach = reference["tip_pos"]
        lift_com = reference["lift_com_derivatives"][0]
        np.testing.assert_allclose(lift_com[0], reference["com_pos"][-1], rtol=0., atol=1e-11)
        # The archive commands CoM during lift. Show its nominal tip by retaining the
        # planned terminal hook-to-CoM offset, rather than using the measured tip.
        lift_tip = lift_com + (approach[-1] - lift_com[0])
        return np.vstack((approach, lift_tip[1:]))


def render():
    path = nominal_tip_path()
    with np.load(ARCHIVE) as raw:
        _, samples = sample_frames(raw["time"])
        poses = raw["qpos"][samples]
    replay = Replay(MODEL)
    try:
        camera = replay.fixed_camera(replay.swept_points(poses), *VIEWS["side_view"])
        initial_bounds = replay.swept_points(poses[:1]).reshape(-1, 3)
        basis, half_fov = replay.projection(camera)
        eye = np.mean([replay.scene.camera[i].pos for i in (0, 1)], axis=0)

        def project(points):
            view = (points - eye) @ basis
            if np.any(view[:, 2] <= 0.):
                raise ValueError("The initial frame and planned path must face the side camera")
            normalized = view[:, :2] / (view[:, 2:3] * half_fov)
            return (1. + normalized * [1., -1.]) * [WIDTH / 2, HEIGHT / 2]

        xy = project(path)
        combined = np.vstack((xy, project(initial_bounds)))
        if np.any(combined < 0.) or np.any(combined > [WIDTH, HEIGHT]):
            raise ValueError("The original side view clips the initial frame or planned path")
        padding = [54, 46]
        left, top = np.maximum(np.floor(combined.min(axis=0) - padding), 0).astype(int)
        right, bottom = np.minimum(np.ceil(combined.max(axis=0) + padding), [WIDTH, HEIGHT]).astype(int)
        image = replay.raster(poses[0], camera)[top:bottom, left:right].copy()
        return image, xy - [left, top]
    finally:
        replay.close()


def main():
    image, xy = render()
    height, width = image.shape[:2]
    width_inches = 88. / 25.4
    fig = plt.figure(figsize=(width_inches, width_inches * height / width), facecolor="white")
    ax = fig.add_axes([0., 0., 1., 1.])
    ax.imshow(image, extent=(0, width, height, 0), interpolation="none")
    line, = ax.plot(*xy.T, color="#d8600e", linestyle=(0, (4, 2.6)), linewidth=1.25, zorder=3)
    line.set_path_effects([patheffects.Stroke(linewidth=2.0, foreground="white"), patheffects.Normal()])
    ax.set(xlim=(0, width), ylim=(height, 0))
    ax.set_axis_off()
    fig.savefig(OUTPUT.with_suffix(".pdf"), dpi=600)
    fig.savefig(OUTPUT.with_suffix(".png"), dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    main()
