"""Per-patient 3D brain maps: the clinicians' onset contacts beside each method's scores.

Takes a contact table with `subject`, `x`, `y`, `z` (MNI, metres), `soz` and one score
column per method. The surface is fsaverage's pial surface, drawn see-through; contacts are
drawn flat on top of it, so none is hidden by depth. Positions on it are approximate.
"""

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import mne
import nibabel as nib
import numpy as np
import pandas as pd
import pyvista as pv
from matplotlib.lines import Line2D
from matplotlib.patheffects import withStroke

from brainfm.eval import metrics
from brainfm.eval.figures import style

BRAIN = "#c9ccd1"
# camera direction and which way is up
CAMERAS = {"left": ((-1, 0, 0), (0, 0, 1)), "right": ((1, 0, 0), (0, 0, 1)),
           "top": ((0, 0, 1), (0, 1, 0))}  # fmt: skip
Surface = list[tuple[np.ndarray, np.ndarray]]  # (vertices in mm, triangles) per hemisphere
HALF_HEIGHT = 93  # mm from the centre of the image to its top edge, in every view


def fsaverage_surface() -> Surface:
    folder = Path(mne.datasets.fetch_fsaverage(verbose=False)) / "surf"
    return [nib.freesurfer.read_geometry(folder / f"{side}.pial") for side in ("lh", "rh")]


def percentile_rank(scores) -> np.ndarray:
    """0 for a patient's lowest contact, 1 for the highest. AUROC depends only on this order."""
    ranks = pd.Series(np.asarray(scores, dtype=float)).rank()
    return ((ranks - 1) / max(len(ranks) - 1, 1)).to_numpy()


def top_picks(scores, k: int) -> np.ndarray:
    """True for the `k` highest-scoring contacts."""
    picked = np.zeros(len(scores), dtype=bool)
    picked[np.argsort(-np.asarray(scores, dtype=float), kind="stable")[:k]] = True
    return picked


def middle_of(surface: Surface) -> np.ndarray:
    points = np.vstack([v for v, _ in surface])
    return (points.min(axis=0) + points.max(axis=0)) / 2


def render(surface: Surface, view: str, size=900) -> np.ndarray:
    """One view of the see-through brain, as an RGB image."""
    plotter = pv.Plotter(off_screen=True, window_size=(size, int(size * 0.85)))
    plotter.set_background(style.SURFACE)
    plotter.enable_depth_peeling(12)
    for vertices, triangles in surface:
        faces = np.column_stack([np.full(len(triangles), 3), triangles]).ravel()
        plotter.add_mesh(
            pv.PolyData(vertices, faces),
            color=BRAIN,
            opacity=0.16,
            smooth_shading=True,
            specular=0.1,
        )
    middle = middle_of(surface)
    direction, up = CAMERAS[view]
    plotter.camera_position = [middle + 600 * np.array(direction), middle, up]
    plotter.camera.parallel_projection = True
    plotter.camera.parallel_scale = HALF_HEIGHT
    image = plotter.screenshot(return_img=True)
    plotter.close()
    return image


def project(surface: Surface, xyz_mm: np.ndarray, view: str, shape: tuple) -> np.ndarray:
    """Pixel (column, row) of each contact in a `render` image of the given shape."""
    direction, up = (np.array(a, dtype=float) for a in CAMERAS[view])
    right = np.cross(-direction, up)
    offset = xyz_mm - middle_of(surface)
    height, width = shape[:2]
    scale = height / (2 * HALF_HEIGHT)
    return np.column_stack(
        [width / 2 + scale * (offset @ right), height / 2 - scale * (offset @ up)]
    )


def draw_contacts(ax, at: np.ndarray, picked: np.ndarray, ringed: np.ndarray) -> None:
    """Blue fill for the method's picks, black ring for the clinicians' onset zone."""
    halo = [withStroke(linewidth=4.4, foreground=style.SURFACE)]
    ring = {"edgecolors": style.INK, "linewidths": 2.4, "path_effects": halo}
    other = ~picked & ~ringed
    ax.scatter(*at[other].T, s=14, c=style.SURFACE, edgecolors=style.OTHER, linewidths=0.6)
    # later layers sit on top, so that a crowded neighbour never hides a pick
    ax.scatter(*at[ringed & ~picked].T, s=135, facecolors="none", **ring)
    ax.scatter(*at[picked & ~ringed].T, s=90, c=style.HIT, edgecolors=style.SURFACE, linewidths=0.8)
    ax.scatter(*at[picked & ringed].T, s=135, c=style.HIT, **ring)


def side_of_onset(xyz_mm: np.ndarray, soz: np.ndarray) -> str:
    """The hemisphere with most onset contacts, so that the side view faces them."""
    x = xyz_mm[soz, 0] if soz.any() else xyz_mm[:, 0]
    return "left" if (x < 0).sum() >= (x >= 0).sum() else "right"


def patient_figure(
    contacts: pd.DataFrame,
    subject: str,
    methods: Sequence[str],
    title: str | None = None,
    surface: Surface | None = None,
):
    """Columns: the clinical labels, then each method. Rows: side view and top view."""
    rows = contacts[contacts["subject"] == subject]
    if rows.empty:
        raise ValueError(f"no contacts for {subject}")
    surface = surface or fsaverage_surface()
    xyz = rows[["x", "y", "z"]].to_numpy(float) * 1000
    soz = rows["soz"].to_numpy(bool)
    k = int(soz.sum())
    nothing = np.zeros(len(soz), dtype=bool)
    columns = [("Clinicians' onset zone", f"{k} of {len(soz)} contacts", nothing)]
    for method in methods:
        picked = top_picks(rows[method], k)
        auroc = metrics.per_patient(rows, rows[method].to_numpy(), "soz")["auroc"].iloc[0]
        name = style.label(method).split("\n(")[0].replace("\n", " ")
        columns.append((name, f"{(picked & soz).sum()} of {k} found, AUROC {auroc:.2f}", picked))
    views = [side_of_onset(xyz, soz), "top"]
    brains = [render(surface, view, size=1100) for view in views]
    keys = [
        (style.SURFACE, style.INK, 2.6, "Black ring: clinicians' onset zone"),
        (style.HIT, style.HIT, 1.0, "Blue fill: picked by the method"),
        (style.HIT, style.INK, 2.6, "Both: correct"),
    ]
    with style.context():
        figure, axes = plt.subplots(
            2, len(columns), figsize=(4.6 * len(columns), 9.2), squeeze=False
        )
        figure.subplots_adjust(left=0.0, right=1.0, top=0.85, bottom=0.08, wspace=0, hspace=0)
        for j, (name, note, picked) in enumerate(columns):
            for i, (view, image) in enumerate(zip(views, brains, strict=True)):
                axes[i, j].imshow(image)
                draw_contacts(axes[i, j], project(surface, xyz, view, image.shape), picked, soz)
                axes[i, j].axis("off")
            box = axes[0, j].get_position()
            middle = (box.x0 + box.x1) / 2
            figure.text(middle, 0.89, name, ha="center", fontsize=16, fontweight="bold")
            figure.text(middle, 0.86, note, ha="center", fontsize=13, color=style.MUTED)
        handles = [
            Line2D(
                [],
                [],
                marker="o",
                color="none",
                markerfacecolor=face,
                markeredgecolor=edge,
                markeredgewidth=width,
                markersize=13,
                label=text,
            )  # fmt: skip
            for face, edge, width, text in keys
        ]
        figure.legend(
            handles=handles,
            loc="lower center",
            ncols=len(handles),
            frameon=False,
            fontsize=13,
            bbox_to_anchor=(0.5, 0.025),
        )
        figure.text(0.015, 0.955, title or subject, fontsize=18, fontweight="bold")
        figure.text(
            0.015,
            0.005,
            f"Top row: {views[0]} sagittal view. "
            "Bottom row: axial view from above (left hemisphere on the left). "
            "Each method picks as many contacts as the clinicians marked.",
            fontsize=10,
            color=style.MUTED,
        )
    return figure


def choose_patients(
    auroc: pd.DataFrame, reference: str = "model", other: str = "spikes"
) -> pd.DataFrame:
    """Examples picked by a stated rule, from a patients-by-models AUROC table.

    High, middle and low are the patients nearest the 90th, 50th and 10th percentile of the
    reference's AUROC, so that no figure shows only the best case.
    """
    values = auroc[[reference, other]].dropna()
    picked: list[tuple[str, str]] = []
    taken: set[str] = set()

    def take(name: str, order: pd.Series) -> None:
        subject = next(s for s in order.index if s not in taken)
        taken.add(subject)
        picked.append((name, subject))

    for name, q in (("works well", 0.9), ("typical", 0.5), ("works poorly", 0.1)):
        take(name, (values[reference] - values[reference].quantile(q)).abs().sort_values())
    gain = values[reference] - values[other]
    take("largest gain over spikes", gain.sort_values(ascending=False))
    take("largest loss to spikes", gain.sort_values())
    return pd.DataFrame(picked, columns=["case", "subject"])
