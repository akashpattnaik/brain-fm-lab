"""Where the recording adds to the electrode map: model rank minus spatial-null rank, on the brain.

Per contact, `gain` is how much higher the Universal Brain Model ranks it than the spatial null
model (electrode region and density, no EEG), within its subject, signed so that positive always
means the model was closer to the clinicians: onset contacts count as model - null, contacts left
in place as null - model. Gains are averaged over nearby contacts on the fsaverage surface with a
Gaussian kernel; surface points with too few subjects nearby are left grey.

Scores come from `pediatric_maps.pediatric_scores` (checked against the committed per-subject
AUROC) and are cached under data/derived/pediatric/.

Usage: uv run python scripts/residual_map.py experiment=headtohead
"""

import sys
from pathlib import Path

import hydra
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyvista as pv
from brainfm.eval.figures import brain, style
from brainfm.eval.settings import check_pediatric
from matplotlib.colors import LinearSegmentedColormap
from omegaconf import DictConfig
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
from pediatric_maps import mapped, pediatric_scores

CACHE = "scores.parquet"
SIGMA = 9.0  # mm, kernel width
REACH = 18.0  # mm, radius in which subjects are counted
MIN_SUBJECTS = 6
# grey in the middle, the model's blue where the recording helped, orange where the map alone did
CMAP = LinearSegmentedColormap.from_list("gain", ["#d9731a", "#eeeeee", style.ACCENT])
LIMIT = 0.25  # of a subject's ranking, i.e. 25 percentile points


def add_gain(frame: pd.DataFrame) -> pd.DataFrame:
    sign = np.where(frame["soz"], 1.0, -1.0)
    return frame.assign(gain=(frame["model"] - frame["null_conrad"]) * sign)


def smooth(
    contacts: pd.DataFrame, vertices: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """(kernel-weighted mean gain, number of subjects within REACH) at each vertex, in mm."""
    at = contacts[["x", "y", "z"]].to_numpy() * 1000
    gain = contacts["gain"].to_numpy()
    code = pd.factorize(contacts["subject"])[0]
    tree = cKDTree(at)
    near = tree.query_ball_point(vertices, 3 * SIGMA)
    value = np.full(len(vertices), np.nan)
    count = np.zeros(len(vertices), dtype=int)
    for i, idx in enumerate(near):
        if not idx:
            continue
        d2 = ((at[idx] - vertices[i]) ** 2).sum(axis=1)
        w = np.exp(-d2 / (2 * SIGMA**2))
        value[i] = (w * gain[idx]).sum() / w.sum()
        count[i] = len(set(code[np.array(idx)[d2 <= REACH**2]]))
    return value, count


def render(surface, values: np.ndarray, view: str, size: int = 900) -> np.ndarray:
    plotter = pv.Plotter(off_screen=True, window_size=(size, int(size * 0.85)))
    plotter.set_background(style.SURFACE)
    start = 0
    for vertices, triangles in surface:
        faces = np.column_stack([np.full(len(triangles), 3), triangles]).ravel()
        mesh = pv.PolyData(vertices, faces)
        mesh["gain"] = values[start : start + len(vertices)]
        start += len(vertices)
        plotter.add_mesh(
            mesh,
            scalars="gain",
            cmap=CMAP,
            clim=(-LIMIT, LIMIT),
            nan_color="#d4d6da",
            smooth_shading=True,
            specular=0.1,
            show_scalar_bar=False,
        )
    middle = brain.middle_of(surface)
    direction, up = brain.CAMERAS[view]
    plotter.camera_position = [middle + 600 * np.array(direction), middle, up]
    plotter.camera.parallel_projection = True
    plotter.camera.parallel_scale = brain.HALF_HEIGHT
    image = plotter.screenshot(return_img=True)
    plotter.close()
    return image


def trim(image: np.ndarray, pad: int = 12) -> np.ndarray:
    """Crop a render to its non-background pixels, plus `pad`."""
    content = (image[..., :3] < 250).any(axis=2)
    rows, cols = np.where(content.any(axis=1))[0], np.where(content.any(axis=0))[0]
    top, bottom = max(rows[0] - pad, 0), rows[-1] + pad
    left, right = max(cols[0] - pad, 0), cols[-1] + pad
    return image[top:bottom, left:right]


def figure(contacts: pd.DataFrame, surface, n_subjects: int):
    vertices = np.vstack([v for v, _ in surface])
    value, count = smooth(contacts, vertices)
    value[count < MIN_SUBJECTS] = np.nan
    views = [("left", "Left side"), ("top", "From above"), ("right", "Right side")]
    with mpl.rc_context(style.RC):
        images = [trim(render(surface, value, view)) for view, _ in views]
        ratios = [im.shape[1] / im.shape[0] for im in images]
        fig, axes = plt.subplots(
            1, 3, figsize=(11, 3.3), gridspec_kw={"width_ratios": ratios, "wspace": 0.04}
        )
        fig.subplots_adjust(left=0.0, right=1.0, top=0.86, bottom=0.17)
        for ax, image, (_, title) in zip(axes, images, views, strict=True):
            ax.imshow(image)
            ax.set_title(title, color=style.MUTED, fontsize=11, pad=4)
            ax.axis("off")
        fig.suptitle(
            "Where the EEG helps beyond the electrode map",
            x=0.0, y=1.06, ha="left", fontsize=17, fontweight="bold",
        )  # fmt: skip
        bar = fig.add_axes((0.36, 0.11, 0.28, 0.035))
        bar.imshow(np.linspace(0, 1, 256)[None], cmap=CMAP, aspect="auto")
        bar.set_yticks([])
        ticks = [0, 63.75, 127.5, 191.25, 255]
        bar.set_xticks(ticks, [f"{v:+d}".replace("+0", "0") for v in (-25, -12, 0, 12, 25)])
        bar.set_xlabel(
            "Percentile points: how far closer to the clinicians' call the model puts a contact than the "
            "electrode map alone\n(+20 = a true onset contact sits 20 points higher in the child's ranking; "
            "a preserved contact, 20 points lower)",
            fontsize=9, color=style.MUTED, labelpad=6,
        )  # fmt: skip
        bar.tick_params(length=0, labelsize=9)
        for spine in bar.spines.values():
            spine.set_visible(False)
        fig.text(
            0.0, -0.17,
            f"{n_subjects} children, {len(contacts)} contacts (clinicians' onset zone and contacts left in place). "
            "Electrode map = spatial null model (region and density, no EEG). Averaged over nearby\n"
            f"contacts (9 mm); grey where fewer than {MIN_SUBJECTS} children contribute.",
            fontsize=8.5, color=style.MUTED, va="bottom",
        )  # fmt: skip
    return fig


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    root = Path(hydra.utils.get_original_cwd())
    ped = root / "data/derived/pediatric"
    check_pediatric(cfg, ped)
    if (ped / CACHE).exists():
        frame = pd.read_parquet(ped / CACHE)
    else:
        frame = pediatric_scores(root, list(cfg.experiment.cs), cfg.experiment.n_jobs)
        frame.to_parquet(ped / CACHE)
    contacts = add_gain(mapped(frame))
    print(contacts.groupby("soz")["gain"].agg(["mean", "count"]))
    fig = figure(contacts, brain.fsaverage_surface(), contacts["subject"].nunique())
    style.save(fig, root / "docs/figures/residual-map-children.png", dpi=150)


if __name__ == "__main__":
    main()
